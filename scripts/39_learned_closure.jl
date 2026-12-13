# # 学習した閉包: Cumulant の高次の緩和率を節点ごとの小さなネットワークで決める (issue #55)
#
# Phase 8(機械学習との融合)の3段目。#54 で作った強制 Kolmogorov 流れの参照データ(1024² の Cumulant を
# 64² へ粗視化したもの)を使い、粗い格子 64² の Cumulant 衝突の **3次と4次の cumulant の緩和率**
# (`ω₃`、`ω₄`)を、節点ごとの小さな MLP で決める閉包を a-posteriori に学習する。せん断の緩和率(粘性)と
# 対角和の緩和率 `ωb` は固定する。
#
# 1. 設計: 演算子 `LearnedCumulant`、入力の不変量、出力の範囲、パッケージと scripts の切り分け
# 2. 勾配の求め方: 既存の離散随伴(`adjoint_gradient` と `EnzymeVJP`)。足した機能と差分による確認
# 3. データと入力の尺度
# 4. 学習(短い展開、少ない反復)
# 5. 評価: 相関が 0.95 を切る時刻をベースライン(`Cumulant` の定数の緩和率)と比べる
# 6. GPU(Metal)で動くか
#
# **再生成**: `include("scripts/39_learned_closure.jl")`(`scripts` 環境)。参照データは `scripts/36` が作る
# `data/kolmogorov/`(または環境変数 `LBM_REFERENCE_DIR` の場所)の `train`、`val`、`test` を使う。学習の結果は
# 出力先の `cache/` に置き、2回目からは読み直す(学習を変えたら `cache/learned_*.jls` を消す)。
# 学習 1 回(120 反復)は CPU で約 1 分、学習率を変えた 8 回と評価を合わせて約 10 分(CPU 4 スレッドで計った目安)。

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
nothing #hide

# `scripts/36` の定義(単位の換算 `lattice_params`、粗い格子の計算 `coarse_sim`、メタデータからの設定の復元、
# ベースラインの展開 `rollout`、`t95`)を、重い解析を走らせずに読む。ファイルの最上位の式のうち、関数・構造体・
# 定数の定義だけを評価する。評価の手順を `scripts/36` と完全に同じにするため(写すと食い違う恐れがある)。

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
            ## 解析の結果に依存する定数(`DT_SNAP` など)は飛ばす
        end
    end
end
end
Ref36.load!(joinpath(pkgdir(LatticeBoltzmann), "scripts", "36_reference_data.jl"))
nothing #hide

# ## 1. 設計
#
# **演算子**(`src/learned.jl`): `LearnedCumulant(; ν, model, scale, ωb = 1, bounds = (0.05, 1.95))`。
# `Cumulant` と同じ変換(`to_moments`、`from_moments`)を使い、緩和の段で
#
# 1. 衝突前の cumulant `x` から、正方格子の対称性(90° の回転と鏡映、D4)で不変な4つの量を作る:
#    応力の非平衡部分の対角和 `k₂₀ + k₀₂`、偏差の大きさの2乗 `(k₂₀ - k₀₂)²/4 + k₁₁²`、3次の大きさの2乗
#    `k₂₁² + k₁₂²`、4次の cumulant `C₂₂`。密度と固定の尺度 `scale` で無次元にし、`asinh` で桁を詰める。
#    連続の回転(SO(2))でなく D4 にしたのは、格子が D4 の対称性しか持たないため(3次と4次の基底がもともと
#    回転で混ざらない)。
# 2. ネットワーク `z = model(x)`(`StaticMLP`: 重みが `SMatrix` の isbits な MLP、隠れ層は `tanh`)の出力を
#    `ω = a + (b - a)(1 + tanh(z/2))/2` で区間 `(a, b) = (0.05, 1.95)` に写す。`tanh` で書いたロジスティック関数
#    は単精度でもあふれず、区間の中点が `z = 0` なので、**最後の層を 0 にすると `ω₃ = ω₄ = 1`、つまり
#    `Cumulant` の既定と同じ衝突になる**(ビット単位で一致することをテストで確かめた)。
# 3. 3次の cumulant を `ω₃`、4次を `ω₄` で緩和する。2次(せん断の `ω` と対角和の `ωb`、Galilei 補正)は
#    `Cumulant` の式そのままで、ネットワークは粘性に触れない(衝突後の応力が `Cumulant` と一致することをテストで
#    確かめた)。
#
# **パッケージと scripts の切り分け**: 演算子と isbits な MLP はパッケージに入れ、Lux への依存は入れない。
# Lux の `Chain` の `Dense` 層のパラメータ `ps`(層ごとの `weight` と `bias` の `NamedTuple`)を
# `StaticMLP(ps)` がそのまま受け取る。拡張(weakdep)にしなかったのは、パッケージの依存を変えると
# Manifest の解決が要るためと、変換が `NamedTuple` を読むだけで Lux の型を使わないため。学習のループ
# (Lux でのモデルの定義と初期化、Optimisers の Adam、データの扱い)はこの scripts に置く。
#
# Lux のモデルは `tanh` の隠れ層2つ(幅 8)と線形の出力層(2出力)。重みは 130 個。

const NETWORK = Chain(Dense(4 => 8, tanh), Dense(8 => 8, tanh), Dense(8 => 2))

# Lux のパラメータを倍精度にし、出力層を 0 にする(学習の出発点がベースラインそのものになる)
function initial_parameters(rng)
    ps, _ = Lux.setup(rng, NETWORK)
    ps = map(l -> (weight = Float64.(l.weight), bias = Float64.(l.bias)), ps)
    return merge(ps, (layer_3 = (weight = zero(ps.layer_3.weight), bias = zero(ps.layer_3.bias)),))
end

# 平たい勾配(`network_parameters` の並び)を `ps` と同じ形に戻す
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

# ## 2. 勾配の求め方
#
# a-posteriori の損失は、粗い格子で `n` ステップ展開した速度と、粗視化した参照の速度の差の2乗和
# (`VelocityMisfit` の複数時刻の形。スナップショットの間隔 16 ステップごと)。重み `θ` についての勾配の
# 求め方として次を比べた。
#
# | 方法 | 1回の勾配の費用 | 備考 |
# |---|---|---|
# | 離散随伴(`adjoint_gradient`)+ 衝突の VJP を Enzyme で | 順方向 1回 + 逆方向 1回(VJP は節点ごと) | **採用**。重みの数によらない |
# | 展開全体を Enzyme で微分 | テープが全ステップの全節点 | カーネル(KernelAbstractions)ごとの微分が要り、未検証 |
# | 差分(中心差分) | 順方向 `2 × 130` 回 | 確認用。カオスな流れでも 32〜128 ステップなら使えるが重い |
# | 確率的な差分(SPSA) | 順方向 2 回 | 雑音が大きい |
#
# 既存の随伴は節点ごとの衝突だけを Enzyme で微分し、streaming の転置は手で書いてある(issue #48)。
# `relaxation_rates(op)` の並びに演算子の持つスカラーを置けば、その感度が節点ごとに `relaxation_field` に
# 足し込まれる(Smagorinsky の定数と同じ仕組み、#53)。`LearnedCumulant` では並びを
# `(ω, ωb, 重み...)` にしたので、**節点と時刻について足した重みの感度がそのまま勾配**になる。Enzyme の拡張
# (`ext/`)は変えていない。
#
# そのままでは Kolmogorov 流れに使えなかった点(この issue で随伴に足した):
#
# - **節点ごとの外力**: 随伴は一様な外力しか受け付けなかった(`sin(4y)` の力は節点ごと)。カーネルと同じ
#   `node_force(F, I)` で節点の力を読むようにした。
# - **`VelocityMisfit` と `brinkman` の併用**: 線形の摩擦 `-0.1u` を `brinkman`(一様な逆透過率)で入れて
#   いるが、`VelocityMisfit` は多孔度つきの計算に対応していなかった。速度の補正 `1/(1 - α/2)` と、
#   逆透過率への陽な依存を足した。
# - 32 個を超える長さのタプル: `map` は 32 個を超えると型が決まらなくなるので、随伴の中のマスクを `ntuple`
#   にした(重みが 130 個)。
#
# 随伴は CPU の `Array` でだけ動くので、学習は CPU で行う。

# 格子単位の `(ρ, u)` から、精度 `T` の粗い格子の計算を作る(`Ref36.coarse_sim` に精度の指定を足したもの)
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
nothing #hide

# 学習の1標本: 軌道 `data` のスナップショット `k0` から `nsnap × 16` ステップ展開し、各スナップショットの
# 速度を参照と比べる。損失は参照の速度の2乗和で割った相対誤差(標本によらず大きさが揃う)。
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
nothing #hide

# ## 3. データと入力の尺度

split_files(split) = sort([splitext(f)[1] for f in readdir(joinpath(DATA_DIR, split)) if endswith(f, ".json")])
load(split, name) = read_fields(joinpath(DATA_DIR, split, name))
const TRAIN = [load("train", n)[1] for n in split_files("train")]
const VAL = [load("val", n) for n in split_files("val")]
const TEST = [load("test", n) for n in split_files("test")]
@printf("学習用 %d 本、検証用 %d 本、試験用 %d 本(各 %d スナップショット、64²)\n", length(TRAIN), length(VAL),
        length(TEST), size(TRAIN[1], 4))

# 入力の尺度 `scale = (s₂, s₃, s₄)`: 学習用の軌道の初期状態から Cumulant(ベースライン)で 32 ステップ進めた
# 状態で、衝突前の cumulant(2次の偏差の大きさ、3次の大きさ、4次)の二乗平均の平方根を取る。
# (ここでは摩擦による速度の補正 `1/(1 + α/2)` を省いている。`α` は `ALPHA` で 1e-4 程度なので、尺度の
# 目安としては差が無い。尺度は入力を 1 程度にするための定数で、値そのものに意味は無い。)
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

# ## 勾配の確認(差分)
#
# 学習用の1本目の時刻 0 から 32 ステップ(2 スナップショット)。重みを乱数にした閉包で、随伴の勾配の
# 方向微分を中心差分と比べる。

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

# ## 4. 学習
#
# 学習用の 8 本から、開始のスナップショット `k0 ∈ 1:10:291` を選んで標本にする(8 × 30 = 240 標本)。
# 1 回の更新で `B = 4` 標本の勾配を平均し、Adam(学習率は最初 `1e-3`。下で検証用の損失で選び直す)で重みを更新する。展開の長さは 32 ステップ
# (2 スナップショット)から始め、後半は 64 ステップに伸ばす。検証用(2 本 × 開始 8 時刻、64 ステップ)の損失を
# 10 回ごとに測り、最も小さいときの重みを残す。反復の数や長さは、検証用の損失だけを見て決めた。試験用は
# 学習率 `1e-3` の結果で一度見ており、そのあと学習率を検証用の損失で選び直した(下の「経緯」)。

const STARTS_TRAIN = 1:10:291
const VAL_PROBLEMS = [sample_problem(d, k0, 4) for (d, _) in VAL for k0 in 1:40:281]
const SCHEDULE = vcat(fill(2, 60), fill(4, 60))   # 更新ごとの展開の長さ(スナップショットの数)
const BATCH = 4

val_loss(ps) = sum(p -> loss_only(closure(ps, SCALE), p), VAL_PROBLEMS) / length(VAL_PROBLEMS)

# 学習は途中経過を `cache/learned_training_v1_partial.jls` に 10 回ごとに保存し、`include` し直すと続きから
# 再開する(1 回の `julia_eval` の時間の上限に収めるため。環境変数 `LBM_TRAIN_BUDGET` 秒を超えたら止める)。
# 乱数の状態も保存するので、分けて走らせても一度に走らせても同じ結果になる。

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

# 学習の経過(学習用の損失は標本ごとの揺らぎが大きいので 10 回の移動平均)
let h = training.history
    smooth = [sum(h.train[max(1, i - 9):i]) / (i - max(1, i - 9) + 1) for i in eachindex(h.train)]
    for i in 10:10:length(smooth)
        @printf("  反復 %3d: 学習用の損失(移動平均)%.5e\n", i, smooth[i])
    end
end

# **対照: 定数の緩和率**。学習した閉包が節点ごとに緩和率を変えることに意味があるかを見るため、同じ手順
# (同じ乱数、同じ標本、同じ反復)で、出力層のバイアス2つだけを学習する。出力層の重みは 0 のままなので、
# `ω₃`、`ω₄` はどの節点でも同じ定数になる(`Cumulant` の `ωh` を次数ごとに分けて調整したものにあたる)。
# Adam は1回の更新でどの重みもおよそ学習率だけ動かすので、2つのバイアスだけでは学習率 `1e-3` で 120 回動かしても
# 出力は 0.1 程度しか変わらない。学習率を `1e-3`、`1e-2`、`3e-2`、`1e-1` から検証用の損失で選ぶ。
#
# (経緯: 最初は学習率 `1e-3` のネットワークだけを学習し、試験用まで評価した。そのあと、この対照で学習率を
# 上げると定数の緩和率のほうが検証用の損失が小さいことが分かったので、ネットワークの学習率も `1e-3`、`3e-3`、
# `1e-2`、`3e-2` から検証用の損失で選ぶことにした。下の評価には、最初の学習率 `1e-3` のネットワークも残す。)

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

# ネットワークの学習率の選択(学習率 `1e-3` は上の `training` と同じもの)
network_runs = vcat([1e-3 => training], map([3e-3, 1e-2, 3e-2]) do lr
    name = @sprintf("learned_training_lr%.0e_v1", lr)
    lr => cached(() -> train(name; lr), name)
end)
for (lr, run) in network_runs
    @printf("ネットワーク(学習率 %.0e): 検証用の損失 %.5e(反復 %d)\n", lr, run.best.val, run.best.iteration)
end
network_lr, network_training = argmin(r -> last(r).best.val, network_runs)
@printf("選んだ学習率: 定数 %.0e、ネットワーク %.0e\n", constant_lr, network_lr)

# **学習した閉包の緩和率の分布**: 試験用の1本目の時刻 2 から 32 ステップ進めた状態で、節点ごとの `ω₃`、`ω₄` と、
# 有界にする前のネットワークの出力 `z`(`ω = lo + (hi - lo)(1 + tanh(z/2))/2`)。`ω` が区間の端に近いと tanh が
# 飽和し、`z` が節点ごとに違っても `ω` はほとんど変わらない(勾配も小さくなる)ので、両方を見る。

function node_rates(sim, op)
    lat, f = D2Q9(), LatticeBoltzmann._state(sim)
    base = Cumulant(ν = NU)
    rates = map(CartesianIndices(sim.flags)) do I
        fl = LatticeBoltzmann.pull(f, sim.flags, lat, I)
        F = LatticeBoltzmann.node_force(sim.force, I)
        δρ, u = LatticeBoltzmann.moments(fl, lat, F)
        ## 衝突と同じく、摩擦(`brinkman = α`)を含めた速度と力に直す(src/porosity.jl の `BrinkmanNode`)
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

# ## 5. 評価: 相関が 0.95 を切る時刻
#
# `scripts/36` のベースラインと同じ手順(`Ref36.rollout`: 単精度、CPU、保存したスナップショットから `eq+neq` で
# 始め、渦度の相関を各スナップショットで測る)で、開始の時刻 0、2、4(スナップショット 1、65、129)から展開する。
# 学習した閉包は検証用の損失が最も小さかった重み。ベースラインは同じ手順で計算し直した `Cumulant`(`ωh = 1`)。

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
nothing #hide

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

# 試験用の6組で平均した渦度の相関(発散した組は無い)

let n = minimum(length(evaluation[("test", k, name, k0)].corr) for k in eachindex(TEST), (name, _) in OPERATORS, k0 in EVAL_STARTS)
    t = (0:n-1) .* Ref36.DT_SNAP
    series = [(name, collect(t),
               [sum(evaluation[("test", k, name, k0)].corr[i] for k in eachindex(TEST), k0 in EVAL_STARTS) / (2length(EVAL_STARTS))
                for i in 1:n], Ref36.COLORS[j]) for (j, (name, _)) in enumerate(OPERATORS)]
    Ref36.write_lines_svg(Ref36.figure_path("39_correlation.svg"), series; xlabel = "t(物理時間)",
                          ylabel = "渦度の相関(試験用 6 組の平均)", ylim = (0.5, 1.0), hline = 0.95)
end
nothing #hide

# ![渦度の相関](figures/39_correlation.svg)
#
# **結果のまとめ**(上の出力):
#
# - 随伴の勾配は差分と相対誤差 5e-10 で一致する(重み 130 個、64²、32 ステップ)。1 回の勾配は順方向と逆方向の
#   1 回ずつで、重みの数によらない(64² の 32 ステップで 0.08 秒。順方向だけなら 0.02 秒)。
# - 最初に決めた条件(学習率 `1e-3`、120 回)では、検証用の損失が 38% 減り、試験用の相関が 0.95 を切る時刻が
#   3.04 → 3.34 に延びた(6 組すべてで延びた)。
# - ところが、同じ手順で緩和率を定数にした対照(出力層のバイアス2つだけを学習)でも、学習率を上げると検証用の
#   損失はもっと小さくなった。ネットワークの学習率も検証用の損失で選ぶと(`3e-2`)、**ネットワークは定数を
#   学んだ**: 試験用の1本・1時刻で見ると、節点ごとの `ω₃` は 0.051、`ω₄` は 1.945 で一様、有界にする前の
#   出力 `z` もほぼ一様(`z₃ ≈ -7.26`、`z₄ ≈ 5.93`、1〜99 % の幅は 0.07 以下)で、区間 `(0.05, 1.95)` の端に
#   張り付いている。評価の数値は定数の対照とほぼ同じ(試験用の時刻 3.91 と 3.90)。
# - つまり、今回試した学習の条件では、ネットワークは区間の端のほぼ一様な緩和率に収束し、定数の対照と同じ
#   程度の予測になった。節点ごとに緩和率を変えることによる上乗せは確認できなかった。tanh が飽和するので、
#   端では隠れ層に届く勾配も小さく、節点ごとの違いを学ぶ余地は少ない。区間を広げたとき(`ω₃ → 0`、`ω₄ → 2`)の
#   振る舞い(安定性を含む)と、別の Re や流れへの汎化は #56 で調べる。
# - 学習率はどちらも試した範囲の最大で選ばれ、検証用の損失は 120 回目でもまだ(わずかに)下がっていた。
# - 学習した定数(`ω₃ ≈ 0.05`、`ω₄ ≈ 1.9`)で、試験用の時刻は **3.04 → 3.90**(6 組すべてで延びた。範囲
#   3.52〜4.24)、検証用は 3.56 → 4.46。解像度を上げた参照の頭打ち(約 6.0、#54)までの差の 3 割ほどを埋める。
#   スペクトルは高い波数で大きく改善する(`k = 24` で参照の 0.12 倍 → 定数 0.82 倍、ネットワーク 0.86 倍、
#   `k = 31` で 0.02 → 0.46、0.51)。`ωh = 1` の Cumulant の高い波数の不足は、高次の cumulant を毎ステップ
#   捨てる散逸によるところが大きいと読める(`ω₃` と `ω₄` を同時に変えているので、どちらが効いたかは分けていない)。
# - 時刻は 6 組の平均と範囲(`Ref36.fmt_t95`)。
# - 記録の終わり(約 5000 ステップ)まで、どの演算子も発散しなかった。

# ## 6. GPU(Metal)
#
# `LearnedCumulant` は重みを `SMatrix` に持つ isbits な型なので、そのままカーネルに渡る。単精度で CPU と
# Metal を 160 ステップ進め、速度を比べる。随伴(学習)は CPU だけ。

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
    ## 1 ステップの時間。64² は GPU には小さすぎるので目安。ほかの計算と同じ機械で測っているので、2つの演算子を
    ## 交互に 5 回ずつ測り、中央値と最良を出す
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

# ## 計測

println("\n所要時間(秒、このセッションで計算した部分)")
for (name, t) in TIMINGS
    @printf("  %-34s %8.1f\n", name, t)
end
