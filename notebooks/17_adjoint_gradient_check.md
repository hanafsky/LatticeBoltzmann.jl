# 随伴LBMの基盤: 勾配チェック (issue #48)

トポロジー最適化と形状最適化(フェーズ7)の土台になる離散随伴を作った。ここではその勾配を
有限差分と比べ、計算コストを測る。

順方向の1ステップは、節点ごとの衝突 `C` と線形の streaming `P`(pull と halfway bounce-back、
端は周期)の合成 `f^{n+1} = C(P f^n; θ)`。離散随伴は

    λ^n = Pᵀ C'(P f^n)ᵀ λ^{n+1} + ∂J/∂f^n,      dJ/dθ = Σ_n (∂C/∂θ)ᵀ λ^{n+1} + ∂J/∂θ

- 微分が要るのは節点ごとの衝突だけ。手書きのヤコビアンの転置(`AnalyticVJP`、BGK と TRT)か、
  Enzyme の逆モード(`EnzymeVJP`、パッケージ拡張。どの衝突演算子でも)で求める
- `Pᵀ` は逆向きのシフトと bounce-back の転置で、手で書いてある
- 非定常は順方向の状態を全ステップ保存して逆向きに掃く(`adjoint_gradient`)。
  定常は固定点での随伴の反復(`steady_adjoint`)

Enzyme は弱い依存なので、`using Enzyme` で拡張が読み込まれる。

## 結論

計測は Apple M2、Julia 1.12.5(4スレッド)、Enzyme 0.13.221、倍精度。数字は末尾の「計測」の出力。

1. **局所VJP**: 手書き(BGK、TRT)と Enzyme は丸め誤差(1e-15 台)で一致し、中心差分とは
   1e-11 台で一致する。Enzyme 版は Regularized と RecursiveRegularized でも同じ精度で、
   型が確定していてアロケーションが無い。
2. **streaming の転置**: 内積のテストは壁あり・周期とも丸め誤差で成り立つ。
3. **非定常の勾配**: 16×12 の障害物つき流路、40ステップで(衝突演算子6種類)、初期状態・外力・緩和率・粘性の
   どれについても中心差分との相対誤差は 1e-9 以下(目標は 1e-6)。64×48、400ステップでも 1e-7 以下。
4. **定常随伴**: Poiseuille 流れの流量の粘性についての感度は解析解 `-Q/ν` と 1e-9 以下で一致。
   障害物まわりの流れの抗力・流量・運動エネルギーの感度は、定常状態まで計算し直した差分と
   1e-7 以下で一致。
5. **コスト**: 随伴の1ステップは、手書きのVJPで順方向の1ステップの約3〜7倍(計るたびに動く)。
   Enzyme のVJPはホストのループなので、D2Q9 で約10倍、D3Q19 で約35〜50倍。メモリは作業配列が
   順方向の約1.7倍、非定常ではそれに全ステップの状態が加わる。

````julia
using LatticeBoltzmann
using LatticeBoltzmann: SVector, node_collide, equilibrium, pull, adjoint_stream!
using Enzyme
using Printf

const ENZYME_EXT = Base.get_extension(LatticeBoltzmann, :LatticeBoltzmannEnzymeExt) !== nothing
ENZYME_EXT || @warn "パッケージ拡張 LatticeBoltzmannEnzymeExt が読み込まれていません(scripts の環境を resolve してください)"
````

````
true
````

再現できる擬似乱数([-1, 1] の一様)。

````julia
pseudo(seed, dims...) =
    reshape([2 * mod(sin(seed + 12.9898 * k) * 43758.5453, 1) - 1 for k in 1:prod(dims)], dims)

with_rates(op, rates) = typeof(op)(rates...)
function with_viscosity(op::TRT, ν)
    Λ = (1 / op.ωp - 0.5) * (1 / op.ωm - 0.5)
    return TRT(; ν, Λ)
end
with_viscosity(op, ν) = typeof(op).name.wrapper(; ν)
````

````
with_viscosity (generic function with 2 methods)
````

## 1. 衝突の局所VJP

節点1つ分の衝突 `h′ = node_collide(op, hl, lattice, F)` について、`λ·h′` の勾配
(`hl`、緩和率、外力 `F` についての)を3通りに求めて比べる。数字は最大の差を、勾配の最大の成分で
割ったもの。

````julia
function local_state(lat, seed)
    D, Q = spacedim(lat), nq(lat)
    u = SVector{D}(0.05 .* pseudo(seed, D))
    fl = equilibrium(0.03, u, lat) .+ Tuple(0.01 .* pseudo(seed + 1, Q))
    F = SVector{D}(0.01 .* pseudo(seed + 2, D))
    return fl, F, Tuple(pseudo(seed + 3, Q))
end

function fd_vjp(op, fl::NTuple{Q}, lat, F::SVector{D}, λ; h = 1e-6) where {Q,D}
    value(op, fl, F) = sum(λ .* node_collide(op, fl, lat, F))
    bump(x, k, s) = Base.setindex(x, x[k] + s, k)
    dfl = ntuple(k -> (value(op, bump(fl, k, h), F) - value(op, bump(fl, k, -h), F)) / 2h, Q)
    rates = relaxation_rates(op)
    dω = ntuple(k -> (value(with_rates(op, bump(rates, k, h)), fl, F) -
                      value(with_rates(op, bump(rates, k, -h)), fl, F)) / 2h, length(rates))
    dF = ntuple(k -> (value(op, fl, SVector{D}(bump(Tuple(F), k, h))) -
                      value(op, fl, SVector{D}(bump(Tuple(F), k, -h)))) / 2h, D)
    return (dfl..., dω..., dF...)
end

flat(r) = (r[1]..., r[2]..., r[3]...)
reldiff(a, b) = maximum(abs.(collect(a) .- collect(b))) / maximum(abs.(collect(b)))

function compare_local_vjp(io = stdout)
    println(io, "格子    演算子                 手書き-差分   Enzyme-差分   Enzyme-手書き")
    for lat in (D2Q9(), D3Q19(), D3Q27()),
        op in (BGK(τ = 0.8), TRT(τ = 0.8, Λ = 0.1), Regularized(τ = 0.8), RecursiveRegularized(τ = 0.8))

        e = fill(NaN, 3)
        for seed in 1:5
            fl, F, λ = local_state(lat, seed)
            fd = fd_vjp(op, fl, lat, F, λ)
            analytic = op isa Union{BGK,TRT} ? flat(collision_vjp(AnalyticVJP(), op, fl, lat, F, λ)) : nothing
            enzyme = ENZYME_EXT ? flat(collision_vjp(EnzymeVJP(), op, fl, lat, F, λ)) : nothing
            analytic === nothing || (e[1] = max(reldiff(analytic, fd), isnan(e[1]) ? 0 : e[1]))
            enzyme === nothing || (e[2] = max(reldiff(enzyme, fd), isnan(e[2]) ? 0 : e[2]))
            (analytic === nothing || enzyme === nothing) ||
                (e[3] = max(reldiff(enzyme, analytic), isnan(e[3]) ? 0 : e[3]))
        end
        @printf(io, "%-6s  %-20s   %9.1e     %9.1e     %9.1e\n", nameof(typeof(lat)), nameof(typeof(op)), e...)
    end
end
````

````
compare_local_vjp (generic function with 2 methods)
````

局所VJPの1回あたりの時間とアロケーション。

````julia
function time_local_vjp(io = stdout)
    println(io, "格子    演算子                 衝突 [ns]  手書きVJP [ns]  EnzymeVJP [ns]  アロケーション")
    for lat in (D2Q9(), D3Q19()), op in (BGK(τ = 0.8), TRT(τ = 0.8), Regularized(τ = 0.8), RecursiveRegularized(τ = 0.8))
        fl, F, λ = local_state(lat, 1)
        n = 200_000
        loop_collide(n) = (s = 0.0; for k in 1:n; s += node_collide(op, fl .+ 1e-9 * k, lat, F)[1]; end; s)
        loop_vjp(vjp, n) = (s = 0.0; for k in 1:n; s += collision_vjp(vjp, op, fl .+ 1e-9 * k, lat, F, λ)[1][1]; end; s)
        best(f) = (f(); minimum(@elapsed(f()) for _ in 1:5) / n * 1e9)
        tc = best(() -> loop_collide(n))
        ta = op isa Union{BGK,TRT} ? best(() -> loop_vjp(AnalyticVJP(), n)) : NaN
        te = ENZYME_EXT ? best(() -> loop_vjp(EnzymeVJP(), n)) : NaN
        alloc = ENZYME_EXT ? @allocated(loop_vjp(EnzymeVJP(), n)) : -1
        @printf(io, "%-6s  %-20s   %7.1f    %9.1f       %9.1f      %d\n", nameof(typeof(lat)),
                nameof(typeof(op)), tc, ta, te, alloc)
    end
end
````

````
time_local_vjp (generic function with 2 methods)
````

## 2. streaming の転置

内積のテスト `⟨P a, b⟩ = ⟨a, Pᵀ b⟩`。壁、孤立した固体節点、角を含む配置で調べる。

````julia
function transpose_test(lat; walls)
    D, Q = spacedim(lat), nq(lat)
    dims = ntuple(d -> 6 + d, D)
    flags = zeros(UInt8, dims)
    if walls
        flags[ntuple(_ -> :, D - 1)..., 1] .= 0x01
        flags[2, ntuple(_ -> 3, D - 1)...] = 0x01
        flags[1, ntuple(_ -> :, D - 1)...] .= 0x01
    end
    a, b = pseudo(1, dims..., Q), pseudo(2, dims..., Q)
    Pa, Ptb = similar(a), similar(b)
    for I in CartesianIndices(flags)
        Pa[I, :] .= pull(a, flags, lat, I)
        adjoint_stream!(Ptb, b, flags, lat, I)
    end
    return abs(sum(Pa .* b) - sum(a .* Ptb)) / abs(sum(Pa .* b))
end
````

````
transpose_test (generic function with 1 method)
````

## 3. 非定常の勾配

上下が壁、流れ方向が周期の流路に四角い障害物を置き、一様でない初期場から数十ステップ進める。
目的関数 `J` の、初期状態(衝突後の分布 `f^0` の全成分)、外力、緩和率、粘性についての勾配を、
ランダムな方向の中心差分と比べる。

````julia
function obstacle_channel(; nx = 16, ny = 12, collision, force = (2e-5, 0.0), kwargs...)
    block = (i, j) -> 3nx ÷ 8 <= i <= nx ÷ 2 && 5ny ÷ 12 <= j <= 7ny ÷ 12
    solid = (i, j) -> j == 1 || j == ny || block(i, j)
    sim = Simulation(D2Q9(), (nx, ny); collision, T = Float64, force, solid, kwargs...)
    return sim, block
end

function unsteady_case(collision; nx = 16, ny = 12)
    velocity = (i, j) -> (0.03 * sin(2π * j / ny) + 0.01, 0.02 * cos(2π * i / nx))
    density = (i, j) -> 1 + 0.01 * sin(2π * i / nx)
    sim, block = obstacle_channel(; nx, ny, collision, force = (3e-4, -1e-4), velocity, density)
    step!(sim, 5)
    return sim, block
end
````

````
unsteady_case (generic function with 1 method)
````

4種類の設計変数についての勾配チェックをまとめて行う。戻り値は `GradientCheck` の組。

````julia
function check_unsteady(sim, obj, nsteps; time, vjp = LatticeBoltzmann.default_vjp(sim.collision))
    op, F = sim.collision, sim.force
    f0 = LatticeBoltzmann._state(sim)
    r = adjoint_gradient(sim, obj, nsteps; time, vjp)
    d = pseudo(11, size(f0)...)
    d ./= sqrt(sum(abs2, d))
    initial = gradient_check(x -> forward_objective(sim, obj, nsteps; time, initial = x), f0, r.initial;
                             direction = d, steps = 10.0 .^ (-2:-1:-7))
    force = gradient_check(x -> forward_objective(sim, obj, nsteps; time, force = x), collect(F),
                           collect(r.force); direction = [0.8, -0.6], steps = 10.0 .^ (-3:-1:-8))
    rates = collect(relaxation_rates(op))
    dω = collect(pseudo(5, length(rates)))
    relaxation = gradient_check(x -> forward_objective(sim, obj, nsteps; time, collision = with_rates(op, x)),
                                rates, collect(r.relaxation); direction = dω ./ sqrt(sum(abs2, dω)),
                                steps = 10.0 .^ (-2:-1:-7))
    visc = gradient_check(x -> forward_objective(sim, obj, nsteps; time, collision = with_viscosity(op, x)),
                          viscosity(op), r.viscosity; steps = 10.0 .^ (-3:-1:-8))
    return (; initial, force, relaxation, viscosity = visc)
end

function unsteady_table(io = stdout; nx = 16, ny = 12, nsteps = 40)
    println(io, "演算子                VJP       目的関数          初期状態   外力       緩和率     粘性")
    ops = (BGK(ν = 0.05), TRT(ν = 0.05), Regularized(ν = 0.05), RecursiveRegularized(ν = 0.05),
           CentralMoment(ν = 0.05), Cumulant(ν = 0.05))
    for op in ops, vjp in (AnalyticVJP(), EnzymeVJP())
        vjp isa AnalyticVJP && !(op isa Union{BGK,TRT}) && continue
        vjp isa EnzymeVJP && !ENZYME_EXT && continue
        for (name, time) in (("運動エネルギー", :final), ("流量(時間平均)", :mean), ("抗力", :final))
            sim, block = unsteady_case(op; nx, ny)
            obj = name == "運動エネルギー" ? KineticEnergy(region = (i, j) -> i > nx ÷ 2) :
                  name == "抗力" ? wall_force_objective(sim, block, 1) : FlowRate(1)
            c = check_unsteady(sim, obj, nsteps; time, vjp)
            @printf(io, "%-20s  %-8s  %-14s  %8.1e   %8.1e   %8.1e   %8.1e\n", nameof(typeof(op)),
                    vjp isa AnalyticVJP ? "手書き" : "Enzyme", name,
                    (minimum(x.relative_error) for x in c)...)
        end
    end
end
````

````
unsteady_table (generic function with 2 methods)
````

## 4. 定常随伴

定常状態 `f* = Φ(f*)` での目的関数の勾配は、順方向の履歴なしで、随伴の固定点反復
`λ ← Pᵀ C'ᵀ λ + ∂J/∂f` から求まる。反復の行列には減衰しない固有値が2種類あり、
`steady_adjoint` はそれぞれ次のように除いている。

- 固有値 1(質量の保存): 毎回 `λ` から流体節点での平均を引く
- 固有値 -1(偶奇で符号を変えた運動量の保存、staggered invariant): 続けた2回の反復の平均を取る

後者を入れないと、反復は2回周期で振動したまま止まらず、偶数回おきに変化を見ると収束したように
見えて、勾配が 1e-3 程度ずれる(最初はこれで差分と合わなかった)。

````julia
function to_steady!(sim; tol = 1e-15, chunk = 499, maxsteps = 2_000_000)
    previous = copy(sim.f)
    for _ in 1:maxsteps÷(chunk+1)
        step!(sim, chunk)
        copyto!(previous, sim.f)
        step!(sim)
        maximum(abs, sim.f .- previous) <= tol && return sim
    end
    error("定常状態に収束しませんでした")
end
````

````
to_steady! (generic function with 1 method)
````

Poiseuille 流れ。TRT(Λ 固定)では速度分布が厳密に放物線で `u ∝ F/ν` なので、流量 `Q` の感度は
`dQ/dν = -Q/ν`(`Q ∝ 1/ν` なので感度は `1/ν²` に比例)、`dQ/dF = Q/F`。

````julia
function poiseuille_table(io = stdout; ny = 10, F = 1e-5)
    println(io, "ν       Q(解析)         dQ/dν(随伴)      -Q/ν             相対誤差   dQ/dF の相対誤差  反復")
    for ν in (0.2, 0.1, 0.05, 0.025)
        sim = Simulation(D2Q9(), (4, ny); collision = TRT(; ν), T = Float64, force = (F, 0.0),
                         solid = (i, j) -> j == 1 || j == ny)
        to_steady!(sim)
        r = steady_adjoint(sim, FlowRate(1); tol = 1e-13)
        r.converged || error("随伴の反復が収束しませんでした(ν = $ν)")
        Q = 4 * sum(F / 2ν * (j - 1.5) * (ny - 0.5 - j) for j in 2:ny-1)
        @printf(io, "%-6g  %.9e  %.9e  %.9e  %8.1e   %8.1e          %d\n", ν, Q, r.viscosity, -Q / ν,
                abs(r.viscosity + Q / ν) / (Q / ν), abs(r.force[1] - Q / F) / (Q / F), r.iterations)
    end
end
````

````
poiseuille_table (generic function with 2 methods)
````

障害物まわりの流れ。外力と粘性を変えて定常状態まで計算し直した差分と比べる。

````julia
function steady_table(io = stdout; nx = 16, ny = 12, F = (5e-4, 0.0), ν = 0.1)
    # 外力は方向 d = (0.8, 0.6) の方向微分 dJ/dF·d を比べる
    println(io, "演算子       目的関数        J             dJ/dF·d       dJ/dν         dJ/dF·d の誤差  dJ/dν の誤差  反復")
    ops = ENZYME_EXT ? (BGK(; ν), TRT(; ν), Regularized(; ν)) : (BGK(; ν), TRT(; ν))
    for op in ops
        steady(collision, force) = to_steady!(obstacle_channel(; nx, ny, collision, force)[1])
        sim, block = obstacle_channel(; nx, ny, collision = op, force = F)
        to_steady!(sim)
        for (name, obj) in (("抗力", wall_force_objective(sim, block, 1)), ("流量", FlowRate(1)),
                            ("運動エネルギー", KineticEnergy()))
            r = steady_adjoint(sim, obj; tol = 1e-13)
            r.converged || error("随伴の反復が収束しませんでした($(nameof(typeof(op)))、$name)")
            cF = gradient_check(x -> objective_value(steady(op, x), obj), collect(F), collect(r.force);
                                direction = [0.8, 0.6], steps = [1e-5, 1e-6, 1e-7])
            cν = gradient_check(x -> objective_value(steady(with_viscosity(op, x), F), obj), ν, r.viscosity;
                                steps = [1e-4, 1e-5, 1e-6])
            @printf(io, "%-11s  %-12s  %12.5e  %12.5e  %12.5e  %8.1e        %8.1e      %d\n", nameof(typeof(op)),
                    name, r.value, cF.adjoint, r.viscosity, minimum(cF.relative_error),
                    minimum(cν.relative_error), r.iterations)
        end
    end
end
````

````
steady_table (generic function with 2 methods)
````

## 5. 計算コスト

随伴の1ステップ(衝突の転置と streaming の転置の2回の掃引)を、順方向の1ステップと比べる。
手書きのVJPは KernelAbstractions のカーネルの中で動く。Enzyme のVJPはカーネル(CPU バックエンドは
PoCL)の中からは呼べない(コンパイルが InvalidIRError になる)ので、ホストのループを Julia の
スレッドで分けて回している。streaming の転置はどちらもカーネル。

````julia
function cost_table(io = stdout)
    println(io, "格子    寸法        演算子       順方向 [ms]  随伴(手書き) [ms]  比     随伴(Enzyme) [ms]  比")
    for (lat, dims) in ((D2Q9(), (256, 256)), (D3Q19(), (48, 48, 48))), op in (BGK(ν = 0.05), TRT(ν = 0.05))
        D = spacedim(lat)
        sim = Simulation(lat, dims; collision = op, T = Float64, solid = (I...) -> I[end] == 1 || I[end] == dims[end],
                         force = ntuple(d -> d == 1 ? 1e-5 : 0.0, D))
        step!(sim, 10)
        best(f) = (f(); minimum(@elapsed(f()) for _ in 1:5))
        tf = best(() -> step!(sim, 10)) / 10
        f = LatticeBoltzmann._state(sim)
        times = map((AnalyticVJP(), EnzymeVJP())) do vjp
            vjp isa EnzymeVJP && !ENZYME_EXT && return NaN
            ws = AdjointWorkspace(sim; vjp)
            ws.λ .= pseudo(1, size(ws.λ)...)
            n = vjp isa AnalyticVJP ? 10 : 2
            best(() -> (for _ in 1:n; adjoint_step!(ws, f); end)) / n
        end
        @printf(io, "%-6s  %-10s  %-10s   %8.2f     %8.2f           %5.1f  %8.2f           %5.1f\n",
                nameof(typeof(lat)), join(dims, "x"), nameof(typeof(op)), 1e3tf, 1e3times[1], times[1] / tf,
                1e3times[2], times[2] / tf)
    end
end
````

````
cost_table (generic function with 2 methods)
````

メモリ。順方向は分布の配列2本(`2Q` 成分/節点)。随伴の作業配列は `λ` 2本と衝突の転置の結果1本、
節点ごとの感度(緩和率の数 + D)で `3Q + P + D` 成分/節点。非定常ではこれに順方向の状態
`(N + 1) Q` 成分/節点が加わる(全ステップ保存。チェックポイントは未実装)。

````julia
function memory_table(io = stdout)
    println(io, "格子    寸法        ステップ  順方向 [MiB]  随伴の作業配列 [MiB]  保存した状態 [MiB]")
    for (lat, dims, N) in ((D2Q9(), (256, 256), 1000), (D3Q19(), (48, 48, 48), 1000))
        Q, D, n = nq(lat), spacedim(lat), prod(dims)
        mib(c) = 8 * c * n / 2^20
        @printf(io, "%-6s  %-10s  %-8d  %8.1f      %8.1f              %8.1f\n", nameof(typeof(lat)),
                join(dims, "x"), N, mib(2Q), mib(3Q + 2 + D), mib((N + 1) * Q))
    end
end
````

````
memory_table (generic function with 2 methods)
````

## 試していないこと

- GPU。随伴のカーネル(手書きのVJPと streaming の転置)は KernelAbstractions で書いてあるが、
  目的関数と作業配列がホストの `Array` 前提なので、CPU に限っている
- 開境界、補間 bounce-back、動く壁、`EsotericPull`(渡すと `ArgumentError`)
- 非定常のチェックポイント(全ステップ保存だけ)
- 単精度での勾配の精度(テストでは倍精度の結果と3〜4桁合うことだけ確かめている)
- 随伴の掃引の最適化。衝突の転置と streaming の転置を1回の掃引にまとめる、定常の反復の間は
  パラメータの感度を計算しない、などの余地がある
- 節点ごとの設計変数(Brinkman の多孔度 #49、Smagorinsky 定数 #53)。節点ごとの感度
  (`force_field`、`relaxation_field`)は返しているが、それを使う順方向の計算はまだ無い

## 計測

````julia
if !@isdefined(ADJOINT_NO_AUTORUN)
    println("# 1. 局所VJP(相対差)")
    compare_local_vjp()
    println("\n# 1b. 局所VJPの時間(1スレッド)")
    time_local_vjp()
    println("\n# 2. streaming の転置: |⟨Pa,b⟩ - ⟨a,Pᵀb⟩| / |⟨Pa,b⟩|")
    for lat in (D2Q9(), D3Q19(), D3Q27()), walls in (false, true)
        @printf("%-6s  %s  %.1e\n", nameof(typeof(lat)), walls ? "壁あり" : "周期  ", transpose_test(lat; walls))
    end
    println("\n# 3. 非定常の勾配(16x12、40ステップ): 中心差分との相対誤差(刻み幅を振った最小値)")
    unsteady_table()
    println("\n# 3b. 同じ(64x48、400ステップ、TRT)")
    let (sim, block) = unsteady_case(TRT(ν = 0.05); nx = 64, ny = 48)
        c = check_unsteady(sim, wall_force_objective(sim, block, 1), 400; time = :mean)
        @printf("初期状態 %.1e  外力 %.1e  緩和率 %.1e  粘性 %.1e\n", (minimum(x.relative_error) for x in c)...)
        println("初期状態についての勾配の、刻み幅ごとの誤差:")
        show(stdout, MIME"text/plain"(), c.initial)
        println()
    end
    println("\n# 4. 定常随伴: Poiseuille 流れの流量")
    poiseuille_table()
    println("\n# 4b. 定常随伴: 障害物まわりの流れ(16x12)")
    steady_table()
    println("\n# 5. 計算コスト(1ステップ)")
    cost_table()
    println("\n# 5b. メモリ(Float64)")
    memory_table()
end
````

````
# 1. 局所VJP(相対差)
格子    演算子                 手書き-差分   Enzyme-差分   Enzyme-手書き
D2Q9    BGK                      1.2e-11       1.2e-11       3.7e-16
D2Q9    TRT                      1.5e-11       1.5e-11       3.0e-16
D2Q9    Regularized                  NaN       1.3e-11           NaN
D2Q9    RecursiveRegularized         NaN       9.2e-12           NaN
D3Q19   BGK                      1.5e-11       1.5e-11       3.6e-16
D3Q19   TRT                      2.0e-11       2.0e-11       4.8e-16
D3Q19   Regularized                  NaN       1.4e-11           NaN
D3Q19   RecursiveRegularized         NaN       1.9e-11           NaN
D3Q27   BGK                      1.5e-11       1.5e-11       3.5e-16
D3Q27   TRT                      1.5e-11       1.5e-11       4.5e-16
D3Q27   Regularized                  NaN       1.7e-11           NaN
D3Q27   RecursiveRegularized         NaN       1.7e-11           NaN

# 1b. 局所VJPの時間(1スレッド)
格子    演算子                 衝突 [ns]  手書きVJP [ns]  EnzymeVJP [ns]  アロケーション
D2Q9    BGK                       44.3        105.4           109.3      0
D2Q9    TRT                       68.0        119.5           155.0      0
D2Q9    Regularized               73.7          NaN           204.2      0
D2Q9    RecursiveRegularized      96.1          NaN           261.0      0
D3Q19   BGK                      476.0        669.1          1531.9      0
D3Q19   TRT                      596.3       1030.8          2758.3      0
D3Q19   Regularized              768.6          NaN          2880.4      0
D3Q19   RecursiveRegularized    1097.0          NaN          4198.5      0

# 2. streaming の転置: |⟨Pa,b⟩ - ⟨a,Pᵀb⟩| / |⟨Pa,b⟩|
D2Q9    周期    0.0e+00
D2Q9    壁あり  1.3e-16
D3Q19   周期    2.5e-16
D3Q19   壁あり  2.7e-16
D3Q27   周期    5.1e-16
D3Q27   壁あり  4.1e-16

# 3. 非定常の勾配(16x12、40ステップ): 中心差分との相対誤差(刻み幅を振った最小値)
演算子                VJP       目的関数          初期状態   外力       緩和率     粘性
BGK                   手書き    運動エネルギー   3.8e-11    1.2e-11    2.2e-11    2.5e-10
BGK                   手書き    流量(時間平均)   1.7e-10    1.1e-12    2.3e-11    1.7e-12
BGK                   手書き    抗力             4.2e-11    2.0e-11    5.0e-11    2.8e-10
BGK                   Enzyme    運動エネルギー   3.8e-11    1.2e-11    2.2e-11    2.5e-10
BGK                   Enzyme    流量(時間平均)   1.7e-10    1.1e-12    2.3e-11    1.7e-12
BGK                   Enzyme    抗力             4.2e-11    2.0e-11    5.0e-11    2.8e-10
TRT                   手書き    運動エネルギー   2.9e-10    1.8e-11    9.0e-11    2.2e-10
TRT                   手書き    流量(時間平均)   1.9e-10    8.1e-13    1.6e-12    3.7e-11
TRT                   手書き    抗力             4.3e-11    9.0e-12    1.1e-11    7.2e-11
TRT                   Enzyme    運動エネルギー   2.9e-10    1.8e-11    9.0e-11    2.2e-10
TRT                   Enzyme    流量(時間平均)   1.9e-10    8.1e-13    1.6e-12    3.7e-11
TRT                   Enzyme    抗力             4.3e-11    9.0e-12    1.1e-11    7.2e-11
Regularized           Enzyme    運動エネルギー   4.9e-10    7.1e-12    3.2e-11    1.3e-10
Regularized           Enzyme    流量(時間平均)   3.0e-11    1.0e-12    8.7e-12    2.2e-11
Regularized           Enzyme    抗力             5.0e-12    6.5e-12    1.9e-10    1.4e-10
RecursiveRegularized  Enzyme    運動エネルギー   2.8e-10    1.1e-11    1.6e-10    2.4e-10
RecursiveRegularized  Enzyme    流量(時間平均)   1.5e-11    2.6e-13    2.7e-11    5.1e-11
RecursiveRegularized  Enzyme    抗力             1.2e-12    9.1e-12    1.8e-10    8.4e-11
CentralMoment         Enzyme    運動エネルギー   1.6e-10    5.1e-12    1.1e-10    1.4e-10
CentralMoment         Enzyme    流量(時間平均)   1.9e-11    5.7e-13    3.7e-11    5.8e-11
CentralMoment         Enzyme    抗力             3.8e-12    4.7e-12    1.6e-10    1.6e-10
Cumulant              Enzyme    運動エネルギー   1.2e-10    6.9e-12    1.1e-10    2.0e-10
Cumulant              Enzyme    流量(時間平均)   8.1e-11    1.8e-12    2.2e-11    4.8e-11
Cumulant              Enzyme    抗力             2.9e-11    1.4e-11    9.8e-11    3.1e-10

# 3b. 同じ(64x48、400ステップ、TRT)
初期状態 2.1e-08  外力 4.6e-11  緩和率 4.2e-10  粘性 8.9e-11
初期状態についての勾配の、刻み幅ごとの誤差:
GradientCheck: 随伴の方向微分 = 1.7561753670745926e-5
         h          中心差分          相対誤差
  0.010000000000000002  1.7561716035563443e-5     2.1430196089147092e-6
  0.001      1.756175328770926e-5      2.1810843872156658e-8
  0.0001     1.7561753301587046e-5     2.1020615967358527e-8
  1.0e-5     1.7561752052586144e-5     9.21411273991904e-8
  1.0e-6     1.7561757603701267e-5     2.2394998436645566e-7
  1.0e-7     1.756123024776457e-5      2.9804710347808954e-5
  最小の相対誤差 = 2.1020615967358527e-8

# 4. 定常随伴: Poiseuille 流れの流量
ν       Q(解析)         dQ/dν(随伴)      -Q/ν             相対誤差   dQ/dF の相対誤差  反復
0.2     8.600000000e-03  -4.300000000e-02  -4.300000000e-02   2.6e-12    2.5e-12          900
0.1     1.720000000e-02  -1.720000000e-01  -1.720000000e-01   9.7e-11    5.6e-12          1770
0.05    3.440000000e-02  -6.879999999e-01  -6.880000000e-01   1.1e-10    1.2e-11          3450
0.025   6.880000000e-02  -2.752000000e+00  -2.752000000e+00   1.3e-10    2.4e-11          6710

# 4b. 定常随伴: 障害物まわりの流れ(16x12)
演算子       目的関数        J             dJ/dF·d       dJ/dν         dJ/dF·d の誤差  dJ/dν の誤差  反復
BGK          抗力           3.97737e-02   6.36445e+01  -1.80911e-02   6.7e-12         9.8e-10      1000
BGK          流量           1.42945e+00   2.28589e+03  -1.18399e+01   1.0e-11         1.1e-10      930
BGK          運動エネルギー   8.61098e-03   2.75273e+01  -1.45373e-01   4.3e-11         1.8e-10      900
TRT          抗力           3.90021e-02   6.24111e+01  -1.51798e-04   2.1e-12         2.6e-08      1050
TRT          流量           1.54151e+00   2.46505e+03  -1.54005e+01   1.4e-11         6.6e-11      940
TRT          運動エネルギー   9.87304e-03   3.15620e+01  -1.97257e-01   4.8e-11         2.1e-10      920
Regularized  抗力           3.93581e-02   6.29804e+01  -1.28725e-02   6.1e-12         1.9e-09      1040
Regularized  流量           1.49221e+00   2.38624e+03  -1.30964e+01   1.0e-11         7.7e-11      940
Regularized  運動エネルギー   9.31087e-03   2.97648e+01  -1.65636e-01   4.3e-11         1.3e-10      920

# 5. 計算コスト(1ステップ)
格子    寸法        演算子       順方向 [ms]  随伴(手書き) [ms]  比     随伴(Enzyme) [ms]  比
D2Q9    256x256     BGK              0.60         2.43             4.0      5.89             9.8
D2Q9    256x256     TRT              0.69         3.05             4.4      5.91             8.5
D3Q19   48x48x48    BGK              1.96        11.18             5.7     72.44            36.9
D3Q19   48x48x48    TRT              3.10        11.71             3.8    106.06            34.2

# 5b. メモリ(Float64)
格子    寸法        ステップ  順方向 [MiB]  随伴の作業配列 [MiB]  保存した状態 [MiB]
D2Q9    256x256     1000           9.0          15.5                4504.5
D3Q19   48x48x48    1000          32.1          52.3               16047.3

````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

