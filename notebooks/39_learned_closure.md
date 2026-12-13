# 学習した閉包: Cumulant の高次の緩和率を節点ごとの小さなネットワークで決める (issue #55)

Phase 8(機械学習との融合)の3段目。#54 で作った強制 Kolmogorov 流れの参照データ(1024² の Cumulant を
64² へ粗視化したもの)を使い、粗い格子 64² の Cumulant 衝突の **3次と4次の cumulant の緩和率**
(`ω₃`、`ω₄`)を、節点ごとの小さな MLP で決める閉包を a-posteriori に学習する。せん断の緩和率(粘性)と
対角和の緩和率 `ωb` は固定する。

1. 設計: 演算子 `LearnedCumulant`、入力の不変量、出力の範囲、パッケージと scripts の切り分け
2. 勾配の求め方: 既存の離散随伴(`adjoint_gradient` と `EnzymeVJP`)。足した機能と差分による確認
3. データと入力の尺度
4. 学習(短い展開、少ない反復)
5. 評価: 相関が 0.95 を切る時刻をベースライン(`Cumulant` の定数の緩和率)と比べる
6. GPU(Metal)で動くか

**再生成**: `include("scripts/39_learned_closure.jl")`(`scripts` 環境)。参照データは `scripts/36` が作る
`data/kolmogorov/`(または環境変数 `LBM_REFERENCE_DIR` の場所)の `train`、`val`、`test` を使う。学習の結果は
出力先の `cache/` に置き、2回目からは読み直す(学習を変えたら `cache/learned_*.jls` を消す)。
学習 1 回(120 反復)は CPU で約 1 分、学習率を変えた 8 回と評価を合わせて約 10 分(CPU 4 スレッドで計った目安)。

````julia
using LatticeBoltzmann
using LatticeBoltzmann: SVector
using Enzyme
using Lux
using Optimisers
using Metal
using Printf
using Random
using Serialization

const DATA_DIR = get(ENV, "LBM_REFERENCE_DIR", joinpath(pkgdir(LatticeBoltzmann), "data", "kolmogorov"))
const CACHE_DIR = joinpath(DATA_DIR, "cache")
const TIMINGS = Pair{String,Float64}[]

function cached(f, name)
    path = joinpath(CACHE_DIR, name * ".jls")
    isfile(path) && return deserialize(path)
    t = @elapsed result = f()
    push!(TIMINGS, name => t)
    mkpath(CACHE_DIR)
    serialize(path, result)
    return result
end
````

`scripts/36` の定義(単位の換算 `lattice_params`、粗い格子の計算 `coarse_sim`、メタデータからの設定の復元、
ベースラインの展開 `rollout`、`t95`)を、重い解析を走らせずに読む。ファイルの最上位の式のうち、関数・構造体・
定数の定義だけを評価する。評価の手順を `scripts/36` と完全に同じにするため(写すと食い違う恐れがある)。

````julia
module Ref36
function load!(path)
    for e in Meta.parseall(read(path, String); filename = path).args
        e isa Expr || continue
        keep = e.head in (:using, :import, :struct, :function, :const) ||
               (e.head == :macrocall && e.args[1] == Expr(:., :Base, QuoteNode(Symbol("@kwdef")))) ||
               (e.head == :(=) && e.args[1] isa Expr && e.args[1].head in (:call, :where))
        keep || continue
        try
            Core.eval(@__MODULE__, e)
        catch
            # 解析の結果に依存する定数(`DT_SNAP` など)は飛ばす
        end
    end
end
end
Ref36.load!(joinpath(pkgdir(LatticeBoltzmann), "scripts", "36_reference_data.jl"))
````

## 1. 設計

**演算子**(`src/learned.jl`): `LearnedCumulant(; ν, model, scale, ωb = 1, bounds = (0.05, 1.95))`。
`Cumulant` と同じ変換(`to_moments`、`from_moments`)を使い、緩和の段で

1. 衝突前の cumulant `x` から、正方格子の対称性(90° の回転と鏡映、D4)で不変な4つの量を作る:
   応力の非平衡部分の対角和 `k₂₀ + k₀₂`、偏差の大きさの2乗 `(k₂₀ - k₀₂)²/4 + k₁₁²`、3次の大きさの2乗
   `k₂₁² + k₁₂²`、4次の cumulant `C₂₂`。密度と固定の尺度 `scale` で無次元にし、`asinh` で桁を詰める。
   連続の回転(SO(2))でなく D4 にしたのは、格子が D4 の対称性しか持たないため(3次と4次の基底がもともと
   回転で混ざらない)。
2. ネットワーク `z = model(x)`(`StaticMLP`: 重みが `SMatrix` の isbits な MLP、隠れ層は `tanh`)の出力を
   `ω = a + (b - a)(1 + tanh(z/2))/2` で区間 `(a, b) = (0.05, 1.95)` に写す。`tanh` で書いたロジスティック関数
   は単精度でもあふれず、区間の中点が `z = 0` なので、**最後の層を 0 にすると `ω₃ = ω₄ = 1`、つまり
   `Cumulant` の既定と同じ衝突になる**(ビット単位で一致することをテストで確かめた)。
3. 3次の cumulant を `ω₃`、4次を `ω₄` で緩和する。2次(せん断の `ω` と対角和の `ωb`、Galilei 補正)は
   `Cumulant` の式そのままで、ネットワークは粘性に触れない(衝突後の応力が `Cumulant` と一致することをテストで
   確かめた)。

**パッケージと scripts の切り分け**: 演算子と isbits な MLP はパッケージに入れ、Lux への依存は入れない。
Lux の `Chain` の `Dense` 層のパラメータ `ps`(層ごとの `weight` と `bias` の `NamedTuple`)を
`StaticMLP(ps)` がそのまま受け取る。拡張(weakdep)にしなかったのは、パッケージの依存を変えると
Manifest の解決が要るためと、変換が `NamedTuple` を読むだけで Lux の型を使わないため。学習のループ
(Lux でのモデルの定義と初期化、Optimisers の Adam、データの扱い)はこの scripts に置く。

Lux のモデルは `tanh` の隠れ層2つ(幅 8)と線形の出力層(2出力)。重みは 130 個。

````julia
const NETWORK = Chain(Dense(4 => 8, tanh), Dense(8 => 8, tanh), Dense(8 => 2))
````

````
Chain(
    layer_1 = Dense(4 => 8, tanh),                # 40 parameters
    layer_2 = Dense(8 => 8, tanh),                # 72 parameters
    layer_3 = Dense(8 => 2),                      # 18 parameters
)         # Total: 130 parameters,
          #        plus 0 states.
````

Lux のパラメータを倍精度にし、出力層を 0 にする(学習の出発点がベースラインそのものになる)

````julia
function initial_parameters(rng)
    ps, _ = Lux.setup(rng, NETWORK)
    ps = map(l -> (weight = Float64.(l.weight), bias = Float64.(l.bias)), ps)
    return merge(ps, (layer_3 = (weight = zero(ps.layer_3.weight), bias = zero(ps.layer_3.bias)),))
end
````

````
initial_parameters (generic function with 1 method)
````

平たい勾配(`network_parameters` の並び)を `ps` と同じ形に戻す

````julia
function unflatten(ps, g)
    k = Ref(0)
    return map(ps) do l
        nW, nb = length(l.weight), length(l.bias)
        W = reshape(g[k[]+1:k[]+nW], size(l.weight))
        b = g[k[]+nW+1:k[]+nW+nb]
        k[] += nW + nb
        (weight = W, bias = b)
    end
end

let rng = Xoshiro(1)
    ps = map(l -> (weight = randn(rng, size(l.weight)), bias = randn(rng, size(l.bias))), initial_parameters(rng))
    st = Lux.setup(rng, NETWORK)[2]
    x = randn(rng, 4)
    @printf("Lux のモデルと StaticMLP の出力の差: %.1e、重みの数 %d\n",
            maximum(abs, NETWORK(x, ps, st)[1] .- StaticMLP(ps; T = Float64)(SVector{4}(x))),
            length(network_parameters(StaticMLP(ps))))
end
````

````
Lux のモデルと StaticMLP の出力の差: 8.9e-16、重みの数 130

````

## 2. 勾配の求め方

a-posteriori の損失は、粗い格子で `n` ステップ展開した速度と、粗視化した参照の速度の差の2乗和
(`VelocityMisfit` の複数時刻の形。スナップショットの間隔 16 ステップごと)。重み `θ` についての勾配の
求め方として次を比べた。

| 方法 | 1回の勾配の費用 | 備考 |
|---|---|---|
| 離散随伴(`adjoint_gradient`)+ 衝突の VJP を Enzyme で | 順方向 1回 + 逆方向 1回(VJP は節点ごと) | **採用**。重みの数によらない |
| 展開全体を Enzyme で微分 | テープが全ステップの全節点 | カーネル(KernelAbstractions)ごとの微分が要り、未検証 |
| 差分(中心差分) | 順方向 `2 × 130` 回 | 確認用。カオスな流れでも 32〜128 ステップなら使えるが重い |
| 確率的な差分(SPSA) | 順方向 2 回 | 雑音が大きい |

既存の随伴は節点ごとの衝突だけを Enzyme で微分し、streaming の転置は手で書いてある(issue #48)。
`relaxation_rates(op)` の並びに演算子の持つスカラーを置けば、その感度が節点ごとに `relaxation_field` に
足し込まれる(Smagorinsky の定数と同じ仕組み、#53)。`LearnedCumulant` では並びを
`(ω, ωb, 重み...)` にしたので、**節点と時刻について足した重みの感度がそのまま勾配**になる。Enzyme の拡張
(`ext/`)は変えていない。

そのままでは Kolmogorov 流れに使えなかった点(この issue で随伴に足した):

- **節点ごとの外力**: 随伴は一様な外力しか受け付けなかった(`sin(4y)` の力は節点ごと)。カーネルと同じ
  `node_force(F, I)` で節点の力を読むようにした。
- **`VelocityMisfit` と `brinkman` の併用**: 線形の摩擦 `-0.1u` を `brinkman`(一様な逆透過率)で入れて
  いるが、`VelocityMisfit` は多孔度つきの計算に対応していなかった。速度の補正 `1/(1 - α/2)` と、
  逆透過率への陽な依存を足した。
- 32 個を超える長さのタプル: `map` は 32 個を超えると型が決まらなくなるので、随伴の中のマスクを `ntuple`
  にした(重みが 130 個)。

随伴は CPU の `Array` でだけ動くので、学習は CPU で行う。

格子単位の `(ρ, u)` から、精度 `T` の粗い格子の計算を作る(`Ref36.coarse_sim` に精度の指定を足したもの)

````julia
function closure_sim(ρ, u, op; setup = Ref36.KOLMOGOROV, T = Float64, backend = CPU())
    n = size(ρ, 1)
    p = Ref36.lattice_params(n, setup)
    return Simulation(D2Q9(), (n, n); collision = op, T, backend, nonequilibrium = true, density = ρ,
                      force = kolmogorov_force(n; k = setup.k, amplitude = p.amplitude, T = Float32), brinkman = p.γ,
                      velocity = (i, j) -> (u[i, j, 1], u[i, j, 2]))
end

const NU = Ref36.lattice_params(64).ν
const ALPHA = Ref36.lattice_params(64).γ   # 摩擦の係数(格子単位)
closure(ps, scale) = LearnedCumulant(ν = NU, model = StaticMLP(ps; T = Float64), scale = scale)
````

学習の1標本: 軌道 `data` のスナップショット `k0` から `nsnap × 16` ステップ展開し、各スナップショットの
速度を参照と比べる。損失は参照の速度の2乗和で割った相対誤差(標本によらず大きさが揃う)。

````julia
function sample_problem(data, k0, nsnap)
    ρ0, u0 = Float64.(data[:, :, 1, k0]), Float64.(data[:, :, 2:3, k0])
    targets = [Float64.(data[:, :, 2:3, k0+j]) for j in 1:nsnap]
    norm = sum(t -> sum(abs2, t), targets) / 2
    return (; ρ0, u0, obj = VelocityMisfit(targets, collect(16 .* (1:nsnap))), norm, nsteps = 16nsnap)
end

function loss_and_gradient(op, prob)
    sim = closure_sim(prob.ρ0, prob.u0, op)
    r = adjoint_gradient(sim, prob.obj, prob.nsteps; vjp = EnzymeVJP())
    return r.value / prob.norm, closure_gradient(op, r.relaxation) ./ prob.norm
end

function loss_only(op, prob; T = Float64)
    sim = closure_sim(prob.ρ0, prob.u0, op; T)
    return forward_objective(sim, prob.obj, prob.nsteps) / prob.norm
end
````

## 3. データと入力の尺度

````julia
split_files(split) = sort([splitext(f)[1] for f in readdir(joinpath(DATA_DIR, split)) if endswith(f, ".json")])
load(split, name) = read_fields(joinpath(DATA_DIR, split, name))
const TRAIN = [load("train", n)[1] for n in split_files("train")]
const VAL = [load("val", n) for n in split_files("val")]
const TEST = [load("test", n) for n in split_files("test")]
@printf("学習用 %d 本、検証用 %d 本、試験用 %d 本(各 %d スナップショット、64²)\n", length(TRAIN), length(VAL),
        length(TEST), size(TRAIN[1], 4))
````

````
学習用 8 本、検証用 2 本、試験用 2 本(各 321 スナップショット、64²)

````

入力の尺度 `scale = (s₂, s₃, s₄)`: 学習用の軌道の初期状態から Cumulant(ベースライン)で 32 ステップ進めた
状態で、衝突前の cumulant(2次の偏差の大きさ、3次の大きさ、4次)の二乗平均の平方根を取る。
(ここでは摩擦による速度の補正 `1/(1 + α/2)` を省いている。`α` は `ALPHA` で 1e-4 程度なので、尺度の
目安としては差が無い。尺度は入力を 1 程度にするための定数で、値そのものに意味は無い。)

````julia
function cumulant_rms(sim)
    lat, f = D2Q9(), LatticeBoltzmann._state(sim)
    base = Cumulant(ν = NU)
    s = zeros(3)
    for I in CartesianIndices(sim.flags)
        fl = LatticeBoltzmann.pull(f, sim.flags, lat, I)
        F = LatticeBoltzmann.node_force(sim.force, I)
        δρ, u = LatticeBoltzmann.moments(fl, lat, F)
        x = LatticeBoltzmann.to_relaxed(base, LatticeBoltzmann.to_moments(base, fl, δρ, u, lat, F), u, 1 / (1 + δρ))
        ρ = 1 + δρ
        s .+= ((((x[3] - x[7])^2 / 4 + x[5]^2) / ρ^2), (x[6]^2 + x[8]^2) / ρ^2, (x[9] / ρ)^2)
    end
    return sqrt.(s ./ length(sim.flags))
end

const SCALE = cached("learned_scale_v1") do
    rms = map(TRAIN) do data
        sim = closure_sim(Float64.(data[:, :, 1, 1]), Float64.(data[:, :, 2:3, 1]), Cumulant(ν = NU))
        step!(sim, 32)
        cumulant_rms(sim)
    end
    Tuple(sum(rms) ./ length(rms))
end
@printf("入力の尺度: s₂ = %.2e、s₃ = %.2e、s₄ = %.2e\n", SCALE...)
````

````
入力の尺度: s₂ = 1.57e-03、s₃ = 3.31e-05、s₄ = 2.59e-05

````

## 勾配の確認(差分)

学習用の1本目の時刻 0 から 32 ステップ(2 スナップショット)。重みを乱数にした閉包で、随伴の勾配の
方向微分を中心差分と比べる。

````julia
gradcheck = cached("learned_gradcheck_v2") do
    rng = Xoshiro(2)
    ps = map(l -> (weight = 0.3 .* randn(rng, size(l.weight)), bias = 0.1 .* randn(rng, size(l.bias))),
             initial_parameters(rng))
    prob = sample_problem(TRAIN[1], 1, 2)
    t = @elapsed (L, g) = loss_and_gradient(closure(ps, SCALE), prob)
    t2 = minimum(@elapsed(loss_and_gradient(closure(ps, SCALE), prob)) for _ in 1:3)
    tf = minimum(@elapsed(loss_only(closure(ps, SCALE), prob)) for _ in 1:3)
    θ0 = collect(network_parameters(StaticMLP(ps; T = Float64)))
    c = gradient_check(θ -> loss_only(closure(unflatten(ps, θ), SCALE), prob), θ0, g; steps = 10.0 .^ (-1:-1:-6))
    (; L, check = c, seconds = t, seconds_compiled = t2, forward = tf)
end
@printf("損失 %.4g、随伴の勾配 1 回 %.1f 秒(初回、コンパイルを含む)、2 回目から %.2f 秒(順方向だけなら %.2f 秒。3 回の最良)\n",
        gradcheck.L, gradcheck.seconds, gradcheck.seconds_compiled, gradcheck.forward)
show(stdout, MIME("text/plain"), gradcheck.check)
println()
````

````
損失 0.0001784、随伴の勾配 1 回 0.2 秒(初回、コンパイルを含む)、2 回目から 0.08 秒(順方向だけなら 0.02 秒。3 回の最良)
GradientCheck: 随伴の方向微分 = 1.1264495706462758e-5
         h          中心差分          相対誤差
  0.1        1.1262120371362104e-5     0.00021086919135591235
  0.010000000000000002  1.1264471892911063e-5     2.114036199667347e-6
  0.001      1.1264495468018589e-5     2.1167762434514824e-8
  0.0001     1.1264495700417324e-5     5.366803400954372e-10
  1.0e-5     1.1264495712343546e-5     5.220641000451096e-10
  1.0e-6     1.1264495494147861e-5     1.884814928557381e-8
  最小の相対誤差 = 5.220641000451096e-10

````

## 4. 学習

学習用の 8 本から、開始のスナップショット `k0 ∈ 1:10:291` を選んで標本にする(8 × 30 = 240 標本)。
1 回の更新で `B = 4` 標本の勾配を平均し、Adam(学習率は最初 `1e-3`。下で検証用の損失で選び直す)で重みを更新する。展開の長さは 32 ステップ
(2 スナップショット)から始め、後半は 64 ステップに伸ばす。検証用(2 本 × 開始 8 時刻、64 ステップ)の損失を
10 回ごとに測り、最も小さいときの重みを残す。反復の数や長さは、検証用の損失だけを見て決めた。試験用は
学習率 `1e-3` の結果で一度見ており、そのあと学習率を検証用の損失で選び直した(下の「経緯」)。

````julia
const STARTS_TRAIN = 1:10:291
const VAL_PROBLEMS = [sample_problem(d, k0, 4) for (d, _) in VAL for k0 in 1:40:281]
const SCHEDULE = vcat(fill(2, 60), fill(4, 60))   # 更新ごとの展開の長さ(スナップショットの数)
const BATCH = 4

val_loss(ps) = sum(p -> loss_only(closure(ps, SCALE), p), VAL_PROBLEMS) / length(VAL_PROBLEMS)
````

````
val_loss (generic function with 1 method)
````

学習は途中経過を `cache/learned_training_v1_partial.jls` に 10 回ごとに保存し、`include` し直すと続きから
再開する(1 回の `julia_eval` の時間の上限に収めるため。環境変数 `LBM_TRAIN_BUDGET` 秒を超えたら止める)。
乱数の状態も保存するので、分けて走らせても一度に走らせても同じ結果になる。

````julia
function train(name; schedule = SCHEDULE, lr = 1e-3, mask = nothing,
               budget = parse(Float64, get(ENV, "LBM_TRAIN_BUDGET", "Inf")))
    partial = joinpath(CACHE_DIR, name * "_partial.jls")
    t0 = time()
    s = if isfile(partial)
        deserialize(partial)
    else
        rng = Xoshiro(55)
        ps = initial_parameters(rng)
        v0 = val_loss(ps)
        @printf("  反復   0: 検証用の損失 %.5e(ベースライン)\n", v0)
        (; it = 0, rng, ps, state = Optimisers.setup(Optimisers.Adam(lr), ps),
         history = (; iteration = Int[], train = Float64[], val = [v0], val_iteration = [0]),
         best = (; val = v0, ps, iteration = 0))
    end
    (; rng, ps, state, history, best) = s
    for it in s.it+1:length(schedule)
        nsnap = schedule[it]
        g = zeros(length(network_parameters(StaticMLP(ps))))
        L = 0.0
        for _ in 1:BATCH
            data = TRAIN[rand(rng, eachindex(TRAIN))]
            l, gs = loss_and_gradient(closure(ps, SCALE), sample_problem(data, rand(rng, STARTS_TRAIN), nsnap))
            L += l / BATCH
            g .+= gs ./ BATCH
        end
        mask === nothing || (g .*= mask)
        state, ps = Optimisers.update(state, ps, unflatten(ps, g))
        push!(history.iteration, it)
        push!(history.train, L)
        if it % 10 == 0
            v = val_loss(ps)
            push!(history.val, v)
            push!(history.val_iteration, it)
            v < best.val && (best = (; val = v, ps, iteration = it))
            @printf("  反復 %3d: 学習用の損失 %.5e(展開 %d ステップ)、検証用の損失 %.5e\n", it, L, 16nsnap, v)
            flush(stdout)
            mkpath(CACHE_DIR)
            serialize(partial, (; it, rng, ps, state, history, best))
            it < length(schedule) && time() - t0 > budget &&
                error("training stopped at iteration $it (budget $budget s); include the script again to resume")
        end
    end
    return (; history, best)
end

training = cached(() -> train("learned_training_v1"), "learned_training_v1")

@printf("検証用の損失: ベースライン %.5e → 学習後 %.5e(反復 %d の重み、%.2f%% 減)\n", training.history.val[1],
        training.best.val, training.best.iteration, 100 * (1 - training.best.val / training.history.val[1]))
````

````
検証用の損失: ベースライン 1.96666e-04 → 学習後 1.22060e-04(反復 120 の重み、37.94% 減)

````

学習の経過(学習用の損失は標本ごとの揺らぎが大きいので 10 回の移動平均)

````julia
let h = training.history
    smooth = [sum(h.train[max(1, i - 9):i]) / (i - max(1, i - 9) + 1) for i in eachindex(h.train)]
    for i in 10:10:length(smooth)
        @printf("  反復 %3d: 学習用の損失(移動平均)%.5e\n", i, smooth[i])
    end
end
````

````
  反復  10: 学習用の損失(移動平均)1.43505e-04
  反復  20: 学習用の損失(移動平均)1.49265e-04
  反復  30: 学習用の損失(移動平均)1.35806e-04
  反復  40: 学習用の損失(移動平均)1.39537e-04
  反復  50: 学習用の損失(移動平均)1.30855e-04
  反復  60: 学習用の損失(移動平均)1.13597e-04
  反復  70: 学習用の損失(移動平均)1.55963e-04
  反復  80: 学習用の損失(移動平均)1.51330e-04
  反復  90: 学習用の損失(移動平均)1.44121e-04
  反復 100: 学習用の損失(移動平均)1.37853e-04
  反復 110: 学習用の損失(移動平均)1.30537e-04
  反復 120: 学習用の損失(移動平均)1.30410e-04

````

**対照: 定数の緩和率**。学習した閉包が節点ごとに緩和率を変えることに意味があるかを見るため、同じ手順
(同じ乱数、同じ標本、同じ反復)で、出力層のバイアス2つだけを学習する。出力層の重みは 0 のままなので、
`ω₃`、`ω₄` はどの節点でも同じ定数になる(`Cumulant` の `ωh` を次数ごとに分けて調整したものにあたる)。
Adam は1回の更新でどの重みもおよそ学習率だけ動かすので、2つのバイアスだけでは学習率 `1e-3` で 120 回動かしても
出力は 0.1 程度しか変わらない。学習率を `1e-3`、`1e-2`、`3e-2`、`1e-1` から検証用の損失で選ぶ。

(経緯: 最初は学習率 `1e-3` のネットワークだけを学習し、試験用まで評価した。そのあと、この対照で学習率を
上げると定数の緩和率のほうが検証用の損失が小さいことが分かったので、ネットワークの学習率も `1e-3`、`3e-3`、
`1e-2`、`3e-2` から検証用の損失で選ぶことにした。下の評価には、最初の学習率 `1e-3` のネットワークも残す。)

````julia
const CONSTANT_MASK = let n = length(network_parameters(StaticMLP(initial_parameters(Xoshiro(0)))))
    [i > n - 2 ? 1.0 : 0.0 for i in 1:n]
end
constant_rates(ps) = let op = closure(ps, SCALE)
    Tuple(op.lo + (op.hi - op.lo) * (1 + tanh(z / 2)) / 2 for z in ps.layer_3.bias)
end
constant_runs = map((1e-3, 1e-2, 3e-2, 1e-1)) do lr
    name = @sprintf("learned_constant_lr%.0e_v1", lr)
    lr => cached(() -> train(name; lr, mask = CONSTANT_MASK), name)
end
for (lr, run) in constant_runs
    @printf("定数の緩和率(学習率 %.0e): 検証用の損失 %.5e(反復 %d)、ω₃ = %.3f、ω₄ = %.3f\n", lr, run.best.val,
            run.best.iteration, constant_rates(run.best.ps)...)
end
constant_lr, constant_training = argmin(r -> last(r).best.val, constant_runs)
````

````
0.1 => (history = (iteration = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120], train = [0.00014134298609011628, 0.00014188327946463688, 0.00014423288187764605, 0.00013430650755208358, 0.00010065683904379398, 0.0001149541313389806, 0.00012162699491001327, 0.00010705790581770877, 7.764908914328096e-5, 0.00011818925253081125, 7.794384531310282e-5, 9.702978576345031e-5, 0.00011465090438412241, 9.18290158379131e-5, 9.715327898757825e-5, 9.980683043115285e-5, 8.64218424362661e-5, 7.981119356619024e-5, 8.064522013163469e-5, 7.341818531615459e-5, 7.269760609358043e-5, 6.338521508566529e-5, 7.214051691309573e-5, 7.030021903807552e-5, 5.921513418972175e-5, 5.300694547699251e-5, 6.876069156142241e-5, 5.47825085426441e-5, 5.5975341582109676e-5, 5.924494692244936e-5, 5.078473721460949e-5, 5.037953436906864e-5, 5.637005762514578e-5, 5.7388064747041855e-5, 5.344230700444947e-5, 4.76736542172787e-5, 5.241159053413939e-5, 4.543745580607063e-5, 6.573201348717046e-5, 5.4325710047055744e-5, 4.9187873736784884e-5, 4.904595959220207e-5, 4.122539424728778e-5, 4.423535679251407e-5, 4.195168197889193e-5, 4.448868097002835e-5, 5.293019283731608e-5, 4.468595998109106e-5, 4.171032718725621e-5, 4.527555462050545e-5, 4.227658055878758e-5, 3.68082308549135e-5, 4.048013723098502e-5, 3.7254835400832766e-5, 3.316431042167481e-5, 4.32256248862712e-5, 4.297642075721157e-5, 3.533430408641993e-5, 3.195304816894064e-5, 3.304907949983898e-5, 5.3716989591231996e-5, 5.9226936187223655e-5, 5.651413315441159e-5, 4.594947113855017e-5, 6.801890816629881e-5, 6.028736115720852e-5, 6.070933473513058e-5, 5.285599731599348e-5, 4.7942472020449944e-5, 6.556129687169097e-5, 6.32173783233124e-5, 5.4186092661724674e-5, 4.8697341677762165e-5, 6.136162790369143e-5, 4.62376714340291e-5, 5.367166768687218e-5, 5.654667613428098e-5, 6.373899371435923e-5, 5.867672646671022e-5, 5.645190411478137e-5, 4.96650994232254e-5, 5.134479344591561e-5, 5.5987893506612934e-5, 5.2306089402781426e-5, 6.400969201959719e-5, 5.055273518964865e-5, 5.839379783981355e-5, 5.7563883239782315e-5, 5.0272598717879076e-5, 5.77138796868548e-5, 5.396181628677189e-5, 5.4386793045780484e-5, 4.751832382465847e-5, 4.8955213384635185e-5, 5.822798654807859e-5, 5.177662946983162e-5, 5.8954692244231276e-5, 5.337685441373106e-5, 6.721241444015382e-5, 5.1567685651804053e-5, 5.30125309943668e-5, 5.0310354226082377e-5, 5.339283681161319e-5, 6.195824722925915e-5, 5.5341014415143515e-5, 5.780801103185165e-5, 4.3021808067498196e-5, 4.7035339958503364e-5, 4.953713111960284e-5, 6.004876391284703e-5, 7.377414008216455e-5, 6.222418055860212e-5, 4.901106549324902e-5, 3.8328481872213447e-5, 4.714385855828186e-5, 5.4815543648037215e-5, 5.5709130726544916e-5, 5.2564633304638623e-5, 5.786158605399305e-5, 6.054359946662301e-5], val = [0.00019666569959185805, 0.00012602386434477418, 9.126611534285756e-5, 7.271301205195607e-5, 6.25637495186818e-5, 5.717455893433758e-5, 5.441641440957905e-5, 5.281036388698143e-5, 5.175130950947009e-5, 5.102899640613467e-5, 5.051165141767678e-5, 5.013065659852924e-5, 4.9837088869034694e-5], val_iteration = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]), best = (val = 4.9837088869034694e-5, ps = (layer_1 = (weight = [-0.14172446727752686 -1.312079906463623 0.6257951259613037 -0.7697613835334778; 0.22448128461837769 0.6844650506973267 0.3550553321838379 0.31336891651153564; -0.06910374015569687 0.961040198802948 0.07676436007022858 1.3439533710479736; 1.2209291458129883 0.3017742335796356 1.0623548030853271 0.44320395588874817; -0.43011489510536194 1.0656899213790894 0.5905777812004089 0.8612508177757263; 0.9692390561103821 0.5587518215179443 -1.0890921354293823 -0.864448070526123; 1.05278480052948 -0.6716967225074768 -0.9548646807670593 -0.4499146044254303; 0.019673427566885948 -0.798103392124176 -0.5015982389450073 1.1065877676010132], bias = [-0.1744813323020935, -0.4305037260055542, 0.3497348427772522, -0.03734844923019409, 0.2756218910217285, 0.37813013792037964, -0.11538898944854736, 0.07141107320785522]), layer_2 = (weight = [-0.6504893898963928 -0.2684829831123352 0.14941653609275818 -0.43722397089004517 -0.08705805987119675 -0.6467456817626953 0.4776730537414551 -0.8666914105415344; 0.29328393936157227 -0.515599250793457 -0.7135010957717896 -0.14246943593025208 -0.7259061932563782 -0.48991668224334717 0.06614208966493607 -0.21517305076122284; -0.5478581786155701 -0.019152771681547165 -0.27126261591911316 0.7002810835838318 0.8482990264892578 0.2865021824836731 -0.5153437256813049 0.059297073632478714; -0.8831455707550049 -0.36060717701911926 -0.8589451909065247 0.946986198425293 -0.15380531549453735 -0.3012170195579529 -0.7619116306304932 -0.9697173237800598; 0.2952640652656555 -0.314814954996109 -0.028622880578041077 0.8016104698181152 0.4612251818180084 -0.08197479695081711 0.7398356795310974 -0.5877436399459839; -0.4898099899291992 0.31914934515953064 -0.46914196014404297 0.23543299734592438 0.46137022972106934 0.6945602893829346 0.8854819536209106 0.6553552746772766; -0.5442291498184204 1.0161594152450562 0.28532615303993225 0.804071843624115 0.870972752571106 -0.6550670266151428 -0.8691652417182922 0.5227376818656921; 0.49025967717170715 -0.4288812279701233 -0.9538025259971619 0.9659605026245117 0.9752471446990967 -0.6720770001411438 0.4823349714279175 -0.27228131890296936], bias = [0.032002270221710205, 0.3331405818462372, 0.055854227393865585, -0.35285598039627075, -0.007253008894622326, -0.21329504251480103, 0.3052855134010315, 0.18310293555259705]), layer_3 = (weight = [0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0], bias = [-5.3018209070111695, 3.6802299013345388])), iteration = 120))
````

ネットワークの学習率の選択(学習率 `1e-3` は上の `training` と同じもの)

````julia
network_runs = vcat([1e-3 => training], map([3e-3, 1e-2, 3e-2]) do lr
    name = @sprintf("learned_training_lr%.0e_v1", lr)
    lr => cached(() -> train(name; lr), name)
end)
for (lr, run) in network_runs
    @printf("ネットワーク(学習率 %.0e): 検証用の損失 %.5e(反復 %d)\n", lr, run.best.val, run.best.iteration)
end
network_lr, network_training = argmin(r -> last(r).best.val, network_runs)
@printf("選んだ学習率: 定数 %.0e、ネットワーク %.0e\n", constant_lr, network_lr)
````

````
ネットワーク(学習率 1e-03): 検証用の損失 1.22060e-04(反復 120)
ネットワーク(学習率 3e-03): 検証用の損失 6.96595e-05(反復 120)
ネットワーク(学習率 1e-02): 検証用の損失 4.98502e-05(反復 120)
ネットワーク(学習率 3e-02): 検証用の損失 4.80727e-05(反復 120)
選んだ学習率: 定数 1e-01、ネットワーク 3e-02

````

**学習した閉包の緩和率の分布**: 試験用の1本目の時刻 2 から 32 ステップ進めた状態で、節点ごとの `ω₃`、`ω₄` と、
有界にする前のネットワークの出力 `z`(`ω = lo + (hi - lo)(1 + tanh(z/2))/2`)。`ω` が区間の端に近いと tanh が
飽和し、`z` が節点ごとに違っても `ω` はほとんど変わらない(勾配も小さくなる)ので、両方を見る。

````julia
function node_rates(sim, op)
    lat, f = D2Q9(), LatticeBoltzmann._state(sim)
    base = Cumulant(ν = NU)
    rates = map(CartesianIndices(sim.flags)) do I
        fl = LatticeBoltzmann.pull(f, sim.flags, lat, I)
        F = LatticeBoltzmann.node_force(sim.force, I)
        δρ, u = LatticeBoltzmann.moments(fl, lat, F)
        # 衝突と同じく、摩擦(`brinkman = α`)を含めた速度と力に直す(src/porosity.jl の `BrinkmanNode`)
        u = u / (1 + ALPHA / 2)
        F = F - ALPHA * (1 + δρ) * u
        x = LatticeBoltzmann.to_relaxed(base, LatticeBoltzmann.to_moments(base, fl, δρ, u, lat, F), u, 1 / (1 + δρ))
        (closure_rates(op, x, 1 / (1 + δρ)), op.model(closure_features(op, x, 1 / (1 + δρ))))
    end
    return [r[1][1] for r in rates], [r[1][2] for r in rates], [r[2][1] for r in rates], [r[2][2] for r in rates]
end

let (data, _) = TEST[1], op = closure(network_training.best.ps, SCALE)
    sim = closure_sim(Float64.(data[:, :, 1, 65]), Float64.(data[:, :, 2:3, 65]), op)
    step!(sim, 32)
    q(v) = join([@sprintf("%.3f", sort(vec(v))[max(1, round(Int, p * length(v)))]) for p in (0.01, 0.1, 0.5, 0.9, 0.99)], "  ")
    r3, r4, z3, z4 = node_rates(sim, op)
    println("節点ごとの緩和率の分位点(1, 10, 50, 90, 99 %)")
    println("  ω₃: ", q(r3), "(平均 ", @sprintf("%.3f", sum(r3) / length(r3)), ")")
    println("  ω₄: ", q(r4), "(平均 ", @sprintf("%.3f", sum(r4) / length(r4)), ")")
    println("  z₃: ", q(z3))
    println("  z₄: ", q(z4))
end
````

````
節点ごとの緩和率の分位点(1, 10, 50, 90, 99 %)
  ω₃: 0.051  0.051  0.051  0.051  0.051(平均 0.051)
  ω₄: 1.945  1.945  1.945  1.945  1.945(平均 1.945)
  z₃: -7.264  -7.264  -7.264  -7.255  -7.203
  z₄: 5.883  5.926  5.934  5.934  5.934

````

## 5. 評価: 相関が 0.95 を切る時刻

`scripts/36` のベースラインと同じ手順(`Ref36.rollout`: 単精度、CPU、保存したスナップショットから `eq+neq` で
始め、渦度の相関を各スナップショットで測る)で、開始の時刻 0、2、4(スナップショット 1、65、129)から展開する。
学習した閉包は検証用の損失が最も小さかった重み。ベースラインは同じ手順で計算し直した `Cumulant`(`ωh = 1`)。

````julia
Core.eval(Ref36, :(const DT_SNAP = $(Ref36.snapshot_dt(VAL[1][2]))))
const EVAL_STARTS = (1, 65, 129)
learned_make(ps) = ν -> LearnedCumulant(ν = ν, model = StaticMLP(ps; T = Float32), scale = SCALE)
const OPERATORS = [("Cumulant(ωh = 1)", ν -> Cumulant(ν = ν)),
                   ("定数の緩和率", learned_make(constant_training.best.ps)),
                   ("ネットワーク(lr 1e-3)", learned_make(training.best.ps)),
                   ("ネットワーク(選択)", learned_make(network_training.best.ps))]

evaluation = cached("learned_evaluation_v5") do
    res = Dict{Any,Any}()
    for (split, set) in (("val", VAL), ("test", TEST)), (k, (data, meta)) in enumerate(set),
        (name, make) in OPERATORS, k0 in EVAL_STARTS
        res[(split, k, name, k0)] = Ref36.rollout(data, meta, make, k0)
    end
    res
end

reference_spectrum(set) = sum(sum(energy_spectrum(Float64.(d[:, :, 2:3, k]))[2] for k in axes(d, 4)) ./ size(d, 4)
                              for (d, _) in set) ./ length(set)

for (split, set) in (("val", VAL), ("test", TEST))
    Eref = reference_spectrum(set)
    println("\n", split == "val" ? "検証用" : "試験用", "(2 本 × 開始 3 時刻)")
    @printf("  %-20s %-24s %-6s %s\n", "演算子", "t(相関 < 0.95)", "発散", "スペクトルの比 k = 8, 16, 24, 31")
    for (name, _) in OPERATORS
        rs = [evaluation[(split, k, name, k0)] for k in eachindex(set) for k0 in EVAL_STARTS]
        ts = [Ref36.t95(r.corr) for r in rs]
        spec = sum(r.spec for r in rs if r.finite) ./ count(r -> r.finite, rs)
        @printf("  %-20s %-24s %d/%d   %s\n", name, Ref36.fmt_t95(ts), count(r -> !r.finite, rs), length(rs),
                join([@sprintf("%.2f", spec[k+1] / Eref[k+1]) for k in (8, 16, 24, 31)], "  "))
    end
    println("  組ごとの t(上の表の演算子の順):")
    for k in eachindex(set), k0 in EVAL_STARTS
        ts = [Ref36.t95(evaluation[(split, k, name, k0)].corr)[1] for (name, _) in OPERATORS]
        @printf("    本 %d、開始 t = %.0f: %s\n", k, (k0 - 1) * Ref36.DT_SNAP, join([@sprintf("%.2f", t) for t in ts], "  "))
    end
    a, b = OPERATORS[2][1], OPERATORS[4][1]
    @printf("  「%s」と「%s」の相関の差の最大値: %.1e\n", a, b,
            maximum(maximum(abs, evaluation[(split, k, a, k0)].corr .- evaluation[(split, k, b, k0)].corr)
                    for k in eachindex(set), k0 in EVAL_STARTS))
end
````

````

検証用(2 本 × 開始 3 時刻)
  演算子               t(相関 < 0.95)           発散   スペクトルの比 k = 8, 16, 24, 31
  Cumulant(ωh = 1)     3.56(2.64〜4.15)         0/6   0.92  0.57  0.11  0.02
  定数の緩和率         4.46(3.64〜5.31)         0/6   0.96  0.98  0.79  0.44
  ネットワーク(lr 1e-3) 3.86(2.83〜4.49)         0/6   0.93  0.73  0.25  0.05
  ネットワーク(選択)   4.49(3.64〜5.37)         0/6   0.97  0.99  0.82  0.49
  組ごとの t(上の表の演算子の順):
    本 1、開始 t = 0: 2.64  3.74  2.83  3.83
    本 1、開始 t = 2: 3.90  4.78  4.30  4.78
    本 1、開始 t = 4: 4.15  5.31  4.49  5.37
    本 2、開始 t = 0: 3.64  4.68  4.02  4.68
    本 2、開始 t = 2: 3.90  4.59  4.12  4.62
    本 2、開始 t = 4: 3.14  3.64  3.39  3.64
  「定数の緩和率」と「ネットワーク(選択)」の相関の差の最大値: 1.1e-02

試験用(2 本 × 開始 3 時刻)
  演算子               t(相関 < 0.95)           発散   スペクトルの比 k = 8, 16, 24, 31
  Cumulant(ωh = 1)     3.04(2.80〜3.33)         0/6   0.96  0.58  0.12  0.02
  定数の緩和率         3.90(3.52〜4.24)         0/6   1.00  0.98  0.82  0.46
  ネットワーク(lr 1e-3) 3.34(3.05〜3.68)         0/6   0.98  0.73  0.25  0.05
  ネットワーク(選択)   3.91(3.52〜4.24)         0/6   1.00  0.99  0.86  0.51
  組ごとの t(上の表の演算子の順):
    本 1、開始 t = 0: 3.17  4.24  3.42  4.24
    本 1、開始 t = 2: 3.11  4.21  3.68  4.21
    本 1、開始 t = 4: 2.98  4.08  3.27  4.08
    本 2、開始 t = 0: 2.80  3.55  3.11  3.58
    本 2、開始 t = 2: 3.33  3.52  3.49  3.52
    本 2、開始 t = 4: 2.83  3.77  3.05  3.80
  「定数の緩和率」と「ネットワーク(選択)」の相関の差の最大値: 5.5e-02

````

試験用の6組で平均した渦度の相関(発散した組は無い)

````julia
let n = minimum(length(evaluation[("test", k, name, k0)].corr) for k in eachindex(TEST), (name, _) in OPERATORS, k0 in EVAL_STARTS)
    t = (0:n-1) .* Ref36.DT_SNAP
    series = [(name, collect(t),
               [sum(evaluation[("test", k, name, k0)].corr[i] for k in eachindex(TEST), k0 in EVAL_STARTS) / (2length(EVAL_STARTS))
                for i in 1:n], Ref36.COLORS[j]) for (j, (name, _)) in enumerate(OPERATORS)]
    Ref36.write_lines_svg(Ref36.figure_path("39_correlation.svg"), series; xlabel = "t(物理時間)",
                          ylabel = "渦度の相関(試験用 6 組の平均)", ylim = (0.5, 1.0), hline = 0.95)
end
````

![渦度の相関](figures/39_correlation.svg)

**結果のまとめ**(上の出力):

- 随伴の勾配は差分と相対誤差 5e-10 で一致する(重み 130 個、64²、32 ステップ)。1 回の勾配は順方向と逆方向の
  1 回ずつで、重みの数によらない(64² の 32 ステップで 0.08 秒。順方向だけなら 0.02 秒)。
- 最初に決めた条件(学習率 `1e-3`、120 回)では、検証用の損失が 38% 減り、試験用の相関が 0.95 を切る時刻が
  3.04 → 3.34 に延びた(6 組すべてで延びた)。
- ところが、同じ手順で緩和率を定数にした対照(出力層のバイアス2つだけを学習)でも、学習率を上げると検証用の
  損失はもっと小さくなった。ネットワークの学習率も検証用の損失で選ぶと(`3e-2`)、**ネットワークは定数を
  学んだ**: 試験用の1本・1時刻で見ると、節点ごとの `ω₃` は 0.051、`ω₄` は 1.945 で一様、有界にする前の
  出力 `z` もほぼ一様(`z₃ ≈ -7.26`、`z₄ ≈ 5.93`、1〜99 % の幅は 0.07 以下)で、区間 `(0.05, 1.95)` の端に
  張り付いている。評価の数値は定数の対照とほぼ同じ(試験用の時刻 3.91 と 3.90)。
- つまり、今回試した学習の条件では、ネットワークは区間の端のほぼ一様な緩和率に収束し、定数の対照と同じ
  程度の予測になった。節点ごとに緩和率を変えることによる上乗せは確認できなかった。tanh が飽和するので、
  端では隠れ層に届く勾配も小さく、節点ごとの違いを学ぶ余地は少ない。区間を広げたとき(`ω₃ → 0`、`ω₄ → 2`)の
  振る舞い(安定性を含む)と、別の Re や流れへの汎化は #56 で調べる。
- 学習率はどちらも試した範囲の最大で選ばれ、検証用の損失は 120 回目でもまだ(わずかに)下がっていた。
- 学習した定数(`ω₃ ≈ 0.05`、`ω₄ ≈ 1.9`)で、試験用の時刻は **3.04 → 3.90**(6 組すべてで延びた。範囲
  3.52〜4.24)、検証用は 3.56 → 4.46。解像度を上げた参照の頭打ち(約 6.0、#54)までの差の 3 割ほどを埋める。
  スペクトルは高い波数で大きく改善する(`k = 24` で参照の 0.12 倍 → 定数 0.82 倍、ネットワーク 0.86 倍、
  `k = 31` で 0.02 → 0.46、0.51)。`ωh = 1` の Cumulant の高い波数の不足は、高次の cumulant を毎ステップ
  捨てる散逸によるところが大きいと読める(`ω₃` と `ω₄` を同時に変えているので、どちらが効いたかは分けていない)。
- 時刻は 6 組の平均と範囲(`Ref36.fmt_t95`)。
- 記録の終わり(約 5000 ステップ)まで、どの演算子も発散しなかった。

## 6. GPU(Metal)

`LearnedCumulant` は重みを `SMatrix` に持つ isbits な型なので、そのままカーネルに渡る。単精度で CPU と
Metal を 160 ステップ進め、速度を比べる。随伴(学習)は CPU だけ。

````julia
if Metal.functional()
    data, meta = TEST[1]
    ρ0, u0 = Float64.(data[:, :, 1, 1]), Float64.(data[:, :, 2:3, 1])
    op = LearnedCumulant(ν = NU, model = StaticMLP(network_training.best.ps; T = Float32), scale = SCALE)
    cpu = closure_sim(ρ0, u0, op; T = Float32)
    gpu = closure_sim(ρ0, u0, op; T = Float32, backend = MetalBackend())
    step!(cpu, 160)
    step!(gpu, 160)
    ucpu, ugpu = velocity(cpu), velocity(gpu)
    @printf("Metal と CPU の速度の相対差(160 ステップ、単精度): %.1e\n",
            sqrt(sum(abs2, ucpu .- ugpu) / sum(abs2, ucpu)))
    # 1 ステップの時間。64² は GPU には小さすぎるので目安。ほかの計算と同じ機械で測っているので、2つの演算子を
    # 交互に 5 回ずつ測り、中央値と最良を出す
    for (label, backend) in (("CPU", CPU()), ("Metal", MetalBackend()))
        sims = [(name, closure_sim(ρ0, u0, o; T = Float32, backend)) for (name, o) in (("Cumulant", Cumulant(ν = NU)), ("学習した閉包", op))]
        foreach(((_, s),) -> step!(s, 10), sims)
        ts = Dict(name => Float64[] for (name, _) in sims)
        for _ in 1:5, (name, s) in sims
            push!(ts[name], (@elapsed step!(s, 200)) / 200)
        end
        for (name, _) in sims
            v = sort(ts[name])
            @printf("  %-6s %-12s 1 ステップ: 中央値 %.3f ms、最良 %.3f ms\n", label, name, 1e3 * v[3], 1e3 * v[1])
        end
    end
else
    println("Metal が使えないので GPU の確認は飛ばした")
end
````

````
Metal と CPU の速度の相対差(160 ステップ、単精度): 5.3e-07
  CPU    Cumulant     1 ステップ: 中央値 0.017 ms、最良 0.017 ms
  CPU    学習した閉包 1 ステップ: 中央値 0.096 ms、最良 0.095 ms
  Metal  Cumulant     1 ステップ: 中央値 0.014 ms、最良 0.012 ms
  Metal  学習した閉包 1 ステップ: 中央値 0.034 ms、最良 0.033 ms

````

## 計測

````julia
println("\n所要時間(秒、このセッションで計算した部分)")
for (name, t) in TIMINGS
    @printf("  %-34s %8.1f\n", name, t)
end
````

````

所要時間(秒、このセッションで計算した部分)

````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

