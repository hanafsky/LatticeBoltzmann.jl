# Brinkman 多孔度モデルとトポロジー最適化: pipe bend / double pipe (issue #49、#50)

流体と固体の配置を、節点ごとの設計変数 `γ ∈ [0, 1]`(1 が流体、0 が固体)で表し、圧力損失が
小さくなる流路の形を勾配法で探す。部品は次のとおり。

- **Brinkman 多孔度モデル**(`src/porosity.jl`): 節点ごとの逆透過率 `α` による抵抗力 `F = -α ρ u`。
  Guo forcing の速度 `ρu = Σ c f + F/2` は力が速度に依存するので陰的な式になるが、1次式なので
  `ρu = (Σ c f + G/2) / (1 + α/2)` と閉じた形に解ける。`0 ≤ α < 2`
- **設計変数から逆透過率まで**(`src/topology.jl`): 密度フィルタ(半径 `R` の円錐)→ tanh の
  Heaviside 射影(`β`、`η`)→ Borrvall & Petersson の補間 `α = α_max q (1 - γ̄) / (q + γ̄)`
- **随伴**(`src/adjoint.jl`): 多孔質の節点のVJP(中の衝突演算子のVJPに連鎖律を足す)と、
  開境界(速度流入・密度流出、regularized 境界条件)の節点のVJP。定常随伴 `steady_adjoint` が
  `α` についての感度 `brinkman_field` を返し、`design_gradient` が `γ` についての感度に直す
- **更新則**: MMA(Svanberg 1987)を制約1本の場合に限って実装した `mma_update!`

問題は Borrvall & Petersson (2003) の pipe bend と double pipe。流入は放物型の速度、流出は
密度(圧力)を与える開境界で、目的関数は流入のすぐ内側の断面での平均圧力(流出の圧力を基準にした
圧力損失)、制約は流体の体積率。

## 結論

計測は Apple M2、Julia 1.12.5(4スレッド)、倍精度、D2Q9、TRT。数字は末尾の「計測」の出力。
同じマシンでほかの計算も走っていたので、時間は目安。

1. **多孔質の流路**: 一様な `α` の流路(34 節点)の流速分布は、Brinkman 方程式の解析解(cosh 形)と
   TRT で 2.4e-4(`α = 0.002`)から 2.2e-2(`α = 1.9`)、BGK で 1.4e-3 から 7.5e-2 の相対誤差で一致する
   (`α` が大きいほど境界層が格子幅より薄くなって誤差が増える)。`α = 1.9` で流量は `α = 0` の 6e-4 倍。
   壁の無い周期領域では Darcy 則 `u = g/α` が倍精度で 1e-13 以下で成り立つ。`α = 0` を指定した計算は
   指定しない計算と同じ分布になる(差は 0)。
2. **VJP**: 多孔質の節点と開境界の節点の手書きのVJPは、Enzyme 版と 1e-15 台、中心差分と
   3e-11 以下で一致する(D2Q9、D3Q19、D3Q27。BGK と TRT)。
3. **転置**: 密度フィルタの内積テストは 1e-14 台で成り立つ。フィルタ → 射影 → 補間の合成の勾配は
   差分と 1e-9 以下で一致する。
4. **最適化ループ全体の勾配**(フィルタ → 射影 → α → 流れ → 圧力損失): pipe bend で、定常状態まで
   計算し直した中心差分との相対誤差は 50×50 で 5.5e-8、100×100 で 2.9e-8(目標は 1e-6)。
   同じ写像の非定常版(300 ステップ)では 1.7e-10。
5. **pipe bend**(100×100、体積率 0.25): Re ≈ 2.7 でも Re ≈ 33 でも、流入と流出を斜めに結ぶ
   **まっすぐな管**になる。これは Borrvall & Petersson (2003) の Stokes 流れの結果と同じ形(二次資料で確認)で、
   円弧にはならなかった。80 回の反復で 1〜1.5 分(横長の double pipe は 1.5〜2.5 分)。
6. **double pipe**(体積率 1/3): 正方形の領域(100×100)では2本のまっすぐな管、横長の領域
   (150×100)では中央で1本に合流する管になる(Borrvall & Petersson と同じ傾向。横長の領域で合流することは
   二次資料2つで確認、正方形で2本になることは図の記述からの推定。`docs/references.md`)。ただし横長の
   領域で合流するのは、補間の `q` を小さい値から始めたとき(`q = 0.01 → 0.1`)だけで、はじめから
   `q = 0.1` だと2本の管のまま(圧力損失は 5.71e-3 で、合流した形の 4.05e-3 より 41% 大きい
   局所解)。

限界と未確認の点は「計測」の前にまとめる。

````julia
using LatticeBoltzmann
using LatticeBoltzmann: SVector, node_collide, node_vjp, equilibrium, open_node_collide,
                        open_collision_vjp, open_flag, VELOCITY_BC, DENSITY_BC
using Enzyme
using Printf

const ENZYME_EXT = Base.get_extension(LatticeBoltzmann, :LatticeBoltzmannEnzymeExt) !== nothing
````

````
false
````

再現できる擬似乱数([-1, 1] の一様)。

````julia
pseudo(seed, dims...) =
    reshape([2 * mod(sin(seed + 12.9898 * k) * 43758.5453, 1) - 1 for k in 1:prod(dims)], dims)
````

````
pseudo (generic function with 1 method)
````

## 1. 多孔質の流路

上下が壁の流路に一様な `α` を入れ、外力 `g` で駆動する。定常の Brinkman 方程式
`ν u″ - α u + g = 0` の解は、流路の中心から測った `y` と半幅 `h` で

    u(y) = (g/α) (1 - cosh(k y) / cosh(k h)),      k = √(α/ν)

````julia
function brinkman_channel(op, α; ny = 34, g = 1e-6)
    sim = Simulation(D2Q9(), (4, ny); collision = op, T = Float64, force = (g, 0.0),
                     solid = (i, j) -> j == 1 || j == ny, brinkman = α)
    steady_state!(sim; tol = 1e-12)
    u = velocity(sim)[2, 2:ny-1, 1]
    ν, h = viscosity(op), (ny - 2) / 2
    k = sqrt(α / ν)
    exact = α == 0 ? [g / 2ν * (h^2 - (j - (ny + 1) / 2)^2) for j in 2:ny-1] :
            [g / α * (1 - cosh(k * (j - (ny + 1) / 2)) / cosh(k * h)) for j in 2:ny-1]
    return maximum(abs, u .- exact) / maximum(exact), maximum(u), sum(u)
end

function channel_table(io = stdout)
    println(io, "演算子  α        k h     解析解との差(最大、相対)  最大流速      流量/α=0 の流量")
    for op in (TRT(ν = 0.1), BGK(ν = 0.1))
        Q0 = brinkman_channel(op, 0.0)[3]
        for α in (0.0, 0.002, 0.02, 0.2, 1.0, 1.9)
            err, umax, Q = brinkman_channel(op, α)
            @printf(io, "%-6s  %-7g  %5.1f   %9.1e                 %.4e    %.3e\n", nameof(typeof(op)), α,
                    sqrt(α / 0.1) * 16, err, umax, Q / Q0)
        end
    end
end
````

````
channel_table (generic function with 2 methods)
````

壁の無い周期領域では、抵抗力と外力がつり合って `u = g/α`(Darcy 則)になる。

````julia
function darcy_error(α; lat = D2Q9(), T = Float64, streaming = TwoGrid())
    D = spacedim(lat)
    g = ntuple(d -> d == 1 ? 2e-5 : 0.0, D)
    sim = Simulation(lat, ntuple(_ -> 4, D); collision = TRT(ν = 0.1), T, streaming, force = g, brinkman = α)
    step!(sim, 600)
    return maximum(abs, selectdim(velocity(sim), D + 1, 1) .- g[1] / α) / (g[1] / α)
end
````

````
darcy_error (generic function with 1 method)
````

`α = 0` を指定した計算と、指定しない計算の分布の差(ビット単位で一致すれば 0)。

````julia
function zero_alpha_difference(streaming)
    kw = (; collision = TRT(ν = 0.07), T = Float64, streaming, force = (1e-5, 2e-6),
          solid = (i, j) -> j == 1 || j == 20, velocity = (i, j) -> (0.02 * sin(2π * j / 20), 0.01 * cos(2π * i / 24)))
    a = step!(Simulation(D2Q9(), (24, 20); kw...), 200)
    b = step!(Simulation(D2Q9(), (24, 20); kw..., brinkman = 0), 200)
    return maximum(abs, a.f .- b.f)
end
````

````
zero_alpha_difference (generic function with 1 method)
````

## 2. 節点のVJP

多孔質の節点の衝突 `node_collide(BrinkmanNode(op, α), hl, lattice, G)` と、開境界の節点の更新
`open_node_collide`(分布の作り直しと衝突)について、`λ·h′` の勾配を3通りに求めて比べる。

- 手書き: 多孔質の節点は、中の演算子の手書きのVJPに連鎖律を足したもの(`node_vjp`)。
  開境界の節点は `open_collision_vjp(AnalyticVJP(), ...)`
- Enzyme: 節点の関数そのものを逆モードで微分する(連鎖律を手で書いた部分を通らない)
- 中心差分

````julia
function local_state(lat, seed)
    D, Q = spacedim(lat), nq(lat)
    u = SVector{D}(0.05 .* pseudo(seed, D))
    fl = equilibrium(0.03, u, lat) .+ Tuple(0.01 .* pseudo(seed + 1, Q))
    G = SVector{D}(0.01 .* pseudo(seed + 2, D))
    return fl, G, Tuple(pseudo(seed + 3, Q))
end

bump(x, k, s) = Base.setindex(x, x[k] + s, k)
reldiff(a, b) = maximum(abs.(collect(a) .- collect(b))) / maximum(abs.(collect(b)))
````

````
reldiff (generic function with 1 method)
````

多孔質の節点: (∂/∂hl..., ∂/∂ω..., ∂/∂G..., ∂/∂α) を中心差分で。

````julia
function fd_porous(op, α, fl::NTuple{Q}, lat, G::SVector{D}, λ; h = 1e-6) where {Q,D}
    value(op, α, fl, G) = sum(λ .* node_collide(BrinkmanNode(op, α), fl, lat, G))
    rates = relaxation_rates(op)
    return (ntuple(k -> (value(op, α, bump(fl, k, h), G) - value(op, α, bump(fl, k, -h), G)) / 2h, Q)...,
            ntuple(k -> (value(typeof(op)(bump(rates, k, h)...), α, fl, G) -
                         value(typeof(op)(bump(rates, k, -h)...), α, fl, G)) / 2h, length(rates))...,
            ntuple(k -> (value(op, α, fl, SVector{D}(bump(Tuple(G), k, h))) -
                         value(op, α, fl, SVector{D}(bump(Tuple(G), k, -h)))) / 2h, D)...,
            (value(op, α + h, fl, G) - value(op, α - h, fl, G)) / 2h)
end

contracted_porous(node, fl, G, λ, lat) = sum(map(*, λ, node_collide(node, fl, lat, G)))

function enzyme_porous(op, α, fl, lat, G, λ)
    dnode, dfl, dG = Enzyme.autodiff(Enzyme.Reverse, contracted_porous, Enzyme.Active,
                                     Enzyme.Active(BrinkmanNode(op, α)), Enzyme.Active(fl), Enzyme.Active(G),
                                     Enzyme.Const(λ), Enzyme.Const(lat))[1]
    return (dfl..., relaxation_rates(dnode.op)..., dG..., dnode.α)
end

function porous_vjp_table(io = stdout)
    println(io, "格子    演算子   手書き-差分   Enzyme-差分   Enzyme-手書き")
    for lat in (D2Q9(), D3Q19(), D3Q27()), op in (BGK(τ = 0.8), TRT(τ = 0.8, Λ = 0.1))
        e = zeros(3)
        for seed in 1:5, α in (0.0, 0.3, 1.6)
            fl, G, λ = local_state(lat, seed)
            r = node_vjp(AnalyticVJP(), BrinkmanNode(op, α), fl, lat, G, λ)
            analytic = (r[1]..., r[2]..., r[3]..., r[4])
            fd = fd_porous(op, α, fl, lat, G, λ)
            e[1] = max(e[1], reldiff(analytic, fd))
            if ENZYME_EXT
                enzyme = enzyme_porous(op, α, fl, lat, G, λ)
                e[2] = max(e[2], reldiff(enzyme, fd))
                e[3] = max(e[3], reldiff(enzyme, analytic))
            end
        end
        @printf(io, "%-6s  %-6s   %9.1e     %9.1e     %9.1e\n", nameof(typeof(lat)), nameof(typeof(op)), e...)
    end
end

function fd_open(op, fl::NTuple{Q}, t, ub, δρb, lat, λ; h = 1e-6) where {Q}
    value(op, fl) = sum(λ .* open_node_collide(op, fl, t, ub, δρb, lat, zero(ub)))
    rates = relaxation_rates(op)
    return (ntuple(k -> (value(op, bump(fl, k, h)) - value(op, bump(fl, k, -h))) / 2h, Q)...,
            ntuple(k -> (value(typeof(op)(bump(rates, k, h)...), fl) -
                         value(typeof(op)(bump(rates, k, -h)...), fl)) / 2h, length(rates))...)
end

function open_vjp_table(io = stdout)
    println(io, "格子    演算子   境界   手書き-差分   Enzyme-差分   Enzyme-手書き")
    for lat in (D2Q9(), D3Q19()), op in (BGK(τ = 0.8), TRT(τ = 0.7, Λ = 0.1)),
        (name, kind) in (("速度", VELOCITY_BC), ("密度", DENSITY_BC))

        D = spacedim(lat)
        e = zeros(3)
        for normal in 2:(2D+1), seed in 1:3
            t = open_flag(kind, normal)
            fl, _, λ = local_state(lat, seed)
            ub = SVector{D}(0.04 .* pseudo(seed + 5, D))
            a = open_collision_vjp(AnalyticVJP(), op, fl, t, ub, 0.02, lat, zero(ub), λ)
            analytic = (a[1]..., a[2]...)
            fd = fd_open(op, fl, t, ub, 0.02, lat, λ)
            e[1] = max(e[1], reldiff(analytic, fd))
            if ENZYME_EXT
                z = open_collision_vjp(EnzymeVJP(), op, fl, t, ub, 0.02, lat, zero(ub), λ)
                enzyme = (z[1]..., z[2]...)
                e[2] = max(e[2], reldiff(enzyme, fd))
                e[3] = max(e[3], reldiff(enzyme, analytic))
            end
        end
        @printf(io, "%-6s  %-6s   %s   %9.1e     %9.1e     %9.1e\n", nameof(typeof(lat)), nameof(typeof(op)), name, e...)
    end
end
````

````
open_vjp_table (generic function with 2 methods)
````

## 3. 密度フィルタと射影の転置

内積テスト `⟨A x, y⟩ = ⟨x, Aᵀ y⟩` と、設計変数から逆透過率までの合成の勾配
(`L(γ) = Σ c_i α_i(γ)` の勾配が `design_gradient(design, γ, c)`)を中心差分と比べる。

````julia
function filter_table(io = stdout)
    println(io, "領域        R     |⟨Ax,y⟩ - ⟨x,Aᵀy⟩| / |⟨Ax,y⟩|   一定値の保存   合成の勾配(差分との相対誤差)")
    for (name, dims, periodic) in (("2D 壁つき", (40, 30), false), ("2D 周期  ", (40, 30), true), ("3D 壁つき", (12, 10, 8), false)),
        R in (1.5, 3.2)

        active = trues(dims)
        active[1, ntuple(_ -> :, length(dims) - 1)...] .= false
        active[ntuple(_ -> 5:7, length(dims))...] .= false
        filter = DensityFilter(active, R; periodic)
        x, y = pseudo(1, dims...), pseudo(2, dims...)
        lhs, rhs = sum(filter_density(filter, x) .* y), sum(x .* filter_density_transpose(filter, y))
        const_err = maximum(abs, filter_density(filter, fill(0.37, dims)) .- 0.37)
        design = TopologyDesign(active; radius = R, αmax = 1.2, q = 0.1, β = 4, η = 0.4, periodic,
                                fluid = (I...) -> I[1] == 3, solid = (I...) -> I[1] == 9)
        γ = 0.5 .+ 0.45 .* pseudo(3, dims...)
        c = pseudo(4, dims...)
        check = gradient_check(g -> sum(c .* inverse_permeability(design, g)), γ, design_gradient(design, γ, c);
                               steps = 10.0 .^ (-2:-1:-6))
        @printf(io, "%s  %.1f   %.1e                        %.1e        %.1e\n", name, R, abs(lhs - rhs) / abs(lhs), const_err,
                minimum(check.relative_error))
    end
end
````

````
filter_table (generic function with 2 methods)
````

## 4. 問題の設定

設計領域は `n1 × n2` 節点。そのまわりを壁で囲み、壁の一部を開境界にする。添字 1 の行・列は壁、
2 が流入・流出の節点を置く行・列、3 から `n + 2` が設計領域、`n + 3` が反対側の流入・流出の行・列
(その外側は周期で添字 1 の壁につながる)。流入・流出の位置は、設計領域の辺に沿った区間
`(辺, 始点, 終点)`(0 から 1)で与える。

- 流入: 放物型の速度(最大 `U`)。流出: 密度 1
- 目的関数: 流入のすぐ内側の節点での平均圧力(流出を基準にした圧力損失)
- 流入と流出のすぐ内側の2列は流体に固定する

````julia
function edge_nodes(side, a, b, n1, n2)
    n = side in (:left, :right) ? n2 : n1
    lo, hi = 3 + round(Int, a * n), 2 + round(Int, b * n)
    fixed = side === :left ? 2 : side === :bottom ? 2 : side === :right ? n1 + 3 : n2 + 3
    return (; side, lo, hi, fixed)
end

on_edge(e, i, j) = e.side in (:left, :right) ? (i == e.fixed && e.lo <= j <= e.hi) : (j == e.fixed && e.lo <= i <= e.hi)
# 辺から内側へ `depth` 節点まで
function near_edge(e, i, j, depth)
    along, across = e.side in (:left, :right) ? (j, i) : (i, j)
    return e.lo <= along <= e.hi && 1 <= abs(across - e.fixed) <= depth
end
function inflow_velocity(e, i, j, U)
    along = e.side in (:left, :right) ? j : i
    t = (along - e.lo + 0.5) / (e.hi - e.lo + 1)
    u = 4 * U * t * (1 - t)
    return e.side === :left ? (u, 0.0) : e.side === :right ? (-u, 0.0) : e.side === :bottom ? (0.0, u) : (0.0, -u)
end

function flow_problem(n1, n2; inlets, outlets, ν = 0.1, U = 0.02, αmax = 0.25, q = 0.1, radius = 2.5,
                      β = 1.0, η = 0.5)
    ins = [edge_nodes(e..., n1, n2) for e in inlets]
    outs = [edge_nodes(e..., n1, n2) for e in outlets]
    interior(i, j) = 3 <= i <= n1 + 2 && 3 <= j <= n2 + 2
    isin(i, j) = any(e -> on_edge(e, i, j), ins)
    isout(i, j) = any(e -> on_edge(e, i, j), outs)
    sim = Simulation(D2Q9(), (n1 + 3, n2 + 3); collision = TRT(; ν), T = Float64, brinkman = 0,
                     solid = (i, j) -> !(interior(i, j) || isin(i, j) || isout(i, j)),
                     velocity_bc = (i, j) -> (k = findfirst(e -> on_edge(e, i, j), ins);
                                              k === nothing ? nothing : inflow_velocity(ins[k], i, j, U)),
                     density_bc = (i, j) -> isout(i, j) ? 1.0 : nothing)
    design = TopologyDesign(sim; radius, αmax, q, β, η,
                            fluid = (i, j) -> any(e -> near_edge(e, i, j, 2), ins) || any(e -> near_edge(e, i, j, 2), outs))
    objective = pressure_objective(sim, (i, j) -> any(e -> near_edge(e, i, j, 1), ins))
    width = ins[1].hi - ins[1].lo + 1
    return (; sim, design, objective, reynolds = 2U / 3 * width / ν, interior = (3:n1+2, 3:n2+2))
end
````

````
flow_problem (generic function with 1 method)
````

Borrvall & Petersson (2003) の2つの問題。pipe bend は左の壁から入って下の壁から出る。
double pipe は左の壁の2か所から入って右の壁の2か所から出る。

````julia
pipe_bend(n = 100; kwargs...) =
    flow_problem(n, n; inlets = [(:left, 0.7, 0.9)], outlets = [(:bottom, 0.7, 0.9)], kwargs...)
double_pipe(n1 = 100, n2 = 100; kwargs...) =
    flow_problem(n1, n2; inlets = [(:left, 1 / 6, 1 / 3), (:left, 2 / 3, 5 / 6)],
                 outlets = [(:right, 1 / 6, 1 / 3), (:right, 2 / 3, 5 / 6)], kwargs...)
````

````
double_pipe (generic function with 3 methods)
````

## 5. 最適化ループ全体の勾配

設計変数 `γ` から目的関数までの写像

    γ → フィルタ → 射影 → α → 定常の流れ → 圧力損失

の勾配を、`steady_adjoint` の `brinkman_field` と `design_gradient` で求め、`γ` を動かして定常状態まで
計算し直した中心差分と比べる。`γ` は一様な値に滑らかな乱れを足したもの(中間の値を多く含む)。

収束の判定は1ステップでの変化なので、ゆっくり減衰する成分が残る(誤差は「変化 ÷ (1 - 減衰率)」)。
差分が勾配の精度を測れるように、順方向は `1e-15`、随伴は `1e-13` まで詰める。

````julia
function chain_objective(p, γ; tol = 1e-15)
    set_inverse_permeability!(p.sim, inverse_permeability(p.design, γ))
    s = steady_state!(p.sim; tol, maxsteps = 400_000, check = 200)
    s.converged || @warn "定常状態に収束していません" s
    return objective_value(p.sim, p.objective)
end

function chain_gradient(p, γ; tol = 1e-13)
    J = chain_objective(p, γ)
    r = steady_adjoint(p.sim, p.objective; tol, check = 50)
    return J, design_gradient(p.design, γ, r.brinkman_field), r
end

function smooth_design(p; mean = 0.4, amplitude = 0.3)
    sz = size(p.sim)
    return [mean + amplitude * sin(0.11 * i + 0.3) * cos(0.07 * j) + 0.05 * sin(0.9 * i * j) for i in 1:sz[1], j in 1:sz[2]]
end

function chain_check(p; steps = [1e-1, 1e-2, 1e-3], seed = 5)
    γ = smooth_design(p)
    t = @elapsed (J, g, r) = chain_gradient(p, γ)
    d = pseudo(seed, size(γ)...)
    d ./= sqrt(sum(abs2, d))
    c = gradient_check(x -> chain_objective(p, x), γ, g; direction = d, steps)
    return c, J, r, t
end
````

````
chain_check (generic function with 1 method)
````

同じ写像を、定常状態ではなく `N` ステップ進めた時点の目的関数で調べる(離散随伴は丸め誤差の範囲で
厳密なので、収束の判定に左右されない)。

````julia
function unsteady_chain_check(p; N = 300, steps = 10.0 .^ (-1:-1:-5), seed = 5)
    γ = smooth_design(p)
    set_inverse_permeability!(p.sim, inverse_permeability(p.design, γ))
    step!(p.sim, 200)
    r = adjoint_gradient(p.sim, p.objective, N)
    g = design_gradient(p.design, γ, r.brinkman_field)
    d = pseudo(seed, size(γ)...)
    d ./= sqrt(sum(abs2, d))
    J(x) = forward_objective(p.sim, p.objective, N; brinkman = inverse_permeability(p.design, x))
    return gradient_check(J, γ, g; direction = d, steps)
end
````

````
unsteady_chain_check (generic function with 1 method)
````

## 6. 最適化

`topology_optimize!` は、前の反復の流れ場と随伴変数から計算を続ける。1回の反復での順方向の
ステップ数と随伴の反復回数に上限を付けているので、はじめのうちは感度が近似になる(流れ場が
落ち着くにつれて、上限に届かずに収束するようになる)。

補間の `q` と射影の `β` は途中で変える(continuation)。Borrvall & Petersson にならって、はじめは
`q = 0.01`(中間の密度でも抵抗が小さく、目的関数が凸に近い)で解き、25 回目から `q = 0.1` にする
(`q = 0.01` から `q = 0.1` へ切り替える手順を Borrvall & Petersson が勧めていることは、Olesen, Okkels &
Bruus (2006) の記述で確認。原論文では確かめていない)。
`β` は 1 から 8 まで段階的に上げる。切り替えた直後は目的関数が跳ねる。

````julia
function optimize(p; volume, iterations = 80, move = 0.2, β = Dict(30 => 2.0, 45 => 4.0, 60 => 8.0),
                  q = Dict(25 => 0.1), steady = (; tol = 1e-7, maxsteps = 2000),
                  adjoint = (; tol = 1e-5, maxiter = 1000), log = nothing)
    γ = fill(Float64(volume), size(p.sim))
    forward_steps, adjoint_iterations = Int[], Int[]
    callback = (k, s) -> begin
        push!(forward_steps, s.forward.steps)
        push!(adjoint_iterations, s.adjoint.iterations)
        log === nothing || @printf(log, "%3d  J = %.5e  V = %.4f  Δγ = %.3f  順方向 %4d  随伴 %4d\n", k, s.value,
                                   s.volume, s.change, s.forward.steps, s.adjoint.iterations)
        haskey(β, k) && (p.design.β = β[k])
        haskey(q, k) && (p.design.q = q[k])
        false
    end
    t = @elapsed history = topology_optimize!(γ, p.sim, p.objective, p.design; volume, iterations,
                                              opt = MMA(length(γ); move), steady, adjoint, callback)
    # 最後の設計を、定常状態まで計算し直して評価する
    final = chain_objective(p, γ; tol = 1e-10)
    return (; γ, history, final, time = t, forward_steps, adjoint_iterations,
            volume = volume_fraction(p.design, γ))
end
````

````
optimize (generic function with 1 method)
````

設計(射影後の密度)を文字の濃淡で描く。`@` が流体、空白が固体。縦は2節点を1行にまとめる。

````julia
function ascii_map(io, x; step = 2)
    chars = " .:-=+*#%@"
    for j in size(x, 2):-2step:1
        row = [sum(x[i:min(i + step - 1, end), max(j - 2step + 1, 1):j]) /
               length(x[i:min(i + step - 1, end), max(j - 2step + 1, 1):j]) for i in 1:step:size(x, 1)]
        println(io, "    |", join(chars[clamp(1 + floor(Int, 9.999 * v), 1, 10)] for v in row), "|")
    end
end
````

````
ascii_map (generic function with 1 method)
````

同じ図を SVG に書く(白が流体、黒が固体)。行ごとに、同じ濃さが続く区間を1つの長方形にまとめる。

````julia
function write_svg(path, x; scale = 4)
    n1, n2 = size(x)
    open(path, "w") do io
        println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$(scale * n1)" height="$(scale * n2)" """,
                """viewBox="0 0 $n1 $n2" shape-rendering="crispEdges">""")
        println(io, """<rect width="$n1" height="$n2" fill="#000"/>""")
        for j in 1:n2
            level(i) = round(Int, 15 * clamp(x[i, j], 0, 1))
            i = 1
            while i <= n1
                k = i
                while k < n1 && level(k + 1) == level(i)
                    k += 1
                end
                if level(i) > 0
                    h = string(level(i); base = 16)
                    println(io, """<rect x="$(i - 1)" y="$(n2 - j)" width="$(k - i + 1)" height="1" fill="#$h$h$h"/>""")
                end
                i = k + 1
            end
        end
        println(io, "</svg>")
    end
    return path
end
````

````
write_svg (generic function with 1 method)
````

図の置き場。notebooks/ で実行したとき(Literate)だけ `figures/` に書く。

````julia
figure_path(name) = basename(pwd()) == "notebooks" ? joinpath(mkpath("figures"), name) : joinpath(mktempdir(), name)
````

````
figure_path (generic function with 1 method)
````

設計がどれだけ 0 と 1 に分かれたか(Sigmund の measure of non-discreteness、0 なら完全に2値)。

````julia
grayness(x) = 4 * sum(v -> v * (1 - v), x) / length(x)
````

````
grayness (generic function with 1 method)
````

流体(密度 > 1/2)の連結成分の数(4近傍)。管が何本あるかを数える。

````julia
function fluid_components(x)
    seen = falses(size(x))
    n = 0
    for I0 in CartesianIndices(x)
        (x[I0] > 0.5 && !seen[I0]) || continue
        n += 1
        stack = [I0]
        seen[I0] = true
        while !isempty(stack)
            I = pop!(stack)
            for O in (CartesianIndex(1, 0), CartesianIndex(-1, 0), CartesianIndex(0, 1), CartesianIndex(0, -1))
                J = I + O
                checkbounds(Bool, x, J) && x[J] > 0.5 && !seen[J] || continue
                seen[J] = true
                push!(stack, J)
            end
        end
    end
    return n
end

function report(io, title, p, r; figure)
    x = physical_density(p.design, r.γ)[p.interior...]
    println(io, "## ", title)
    @printf(io, "Re = %.1f(流入の平均流速と幅)、設計領域 %d×%d、体積率 %.4f\n", p.reynolds, size(x)..., r.volume)
    @printf(io, "圧力損失: 最後の反復 %.4e、最後の設計を定常まで計算し直した値 %.4e\n", r.history.value[end], r.final)
    @printf(io, "反復 %d 回(順方向と随伴の両方が許容誤差まで収束した反復 %d 回)、%.1f 秒(順方向 %d ステップ、随伴 %d 反復)\n",
            length(r.history.value), count(r.history.converged), r.time, sum(r.forward_steps), sum(r.adjoint_iterations))
    @printf(io, "中間の値の割合(0 なら完全に2値) %.3f、流体の連結成分 %d\n", grayness(x), fluid_components(x))
    println(io, "目的関数の履歴(5回ごと): ", join((@sprintf("%.3e", v) for v in r.history.value[1:5:end]), " "))
    ascii_map(io, x)
    write_svg(figure_path(figure), x)
    return x
end
````

````
report (generic function with 1 method)
````

pipe bend の管の中心線が、流入と流出の中心を結ぶ直線からどれだけ離れているか(節点数)。
管が円弧なら、領域の角(左下)の側へ大きくふくらむ。

````julia
function bend_deviation(x)
    n = size(x, 1)
    worst = 0.0
    for i in round(Int, 0.15n):round(Int, 0.65n)
        w = x[i, :]
        sum(w) > 0 || continue
        center = sum(w .* (1:n)) / sum(w)
        worst = max(worst, abs(center - (0.8n + 0.5 - i)))
    end
    return worst
end
````

````
bend_deviation (generic function with 1 method)
````

## 限界と未確認の点

- **抵抗力の形**: 実装は `F = -α ρ u`(密度つき)。`F = -α u` とは `ρ ≈ 1` の範囲で同じ。
- **`α < 2` の上限**: 1ステップで運動量が `(1 - α/2)/(1 + α/2)` 倍になる形なので、`α` は格子単位で
  2 未満に限られる。ここでは `α_max = 0.25` を使った。固体の中にも弱い流れが残る(流路の計測で
  `α = 0.2` のとき流量は 6e-3 倍)。`α_max` や `q` を変えたときの形の違いは調べていない。
- **形の検証は目視**: Borrvall & Petersson の図との比較は、形(まっすぐな管、2本の管、合流)を
  見比べただけで、目的関数の値を論文の値と比べてはいない(目的関数の定義と無次元化が違う。Borrvall &
  Petersson の目的関数は散逸と多孔質の抵抗による全パワー)。原論文は見ていない。二次資料で確かめたのは、
  補間式 `α = ᾱ (1 - γ(1+q)/(γ+q))`(Papadopoulos, Farrell & Surowiec 2021 の式 (2.1)。`α_min = 0` で
  ここでの式と同じ)、体積率(pipe bend 0.25、double pipe 1/3)、double pipe の領域 `1.5 × 1` で合流する
  形が大域的な最小、2本のまっすぐな管が局所解であること(Papadopoulos, Farrell & Surowiec;
  Alexandersen 2023)。Borrvall & Petersson は流出でも速度を与えていて、ここ(圧力を与える開境界)とは
  境界条件が違う。流出の条件を変えると最小解が変わることが報告されている(Papadopoulos ら §4.2)。
- **pipe bend が円弧にならない**: 慣性の効く流れで曲がった管になることは Alexandersen (2023) で確認した
  (流入の最大流速と幅による Re = 10 でほぼまっすぐ、100 で曲がる。Gersborg-Hansen ら (2005) も扱っていると
  同論文は書いているが、そちらは見ていない)。Borrvall & Petersson(Stokes 流れ)の結果ではない。
  ここでの Re ≈ 33(平均流速と幅)は
  Alexandersen の定義で約 50 にあたり、その間に入るので矛盾はしない。それ以上の Re は試していない
  (流入の流速と `τ` の制約がある)。
- **感度は近似**: 最適化のループでは、順方向と随伴の反復に上限(2000 ステップ、1000 反復)を
  付けている。両方が許容誤差まで収束した反復の数は「計測」に出している(80 回のうち 11〜50 回)。
  最後の設計は、定常状態まで計算し直して評価している。
- **履歴が単調でない**: `q` と `β` を切り替えた反復で目的関数が跳ねる(問題そのものが変わる)。
  切り替えの前後の値は比べられない。
- **MMA は制約1本の簡略版**: 部分問題は双対の二分法で解く。制約が複数ある問題、GCMMA の
  内側の反復は無い。Julia の登録パッケージには NLopt.jl(`LD_MMA`、Svanberg 2002 の版)と
  Nonconvex.jl の NonconvexMMA.jl(`MMA87`、`MMA02`)があるが、依存を増やさないために使っていない
  (結果を比べてもいない)。
- **3次元、GPU、開境界つきの `EsotericPull`**: 随伴は CPU の `TwoGrid` だけ。3次元の最適化は
  試していない。

## 計測

````julia
if !@isdefined(TOPOLOGY_NO_AUTORUN)
    println("# 1. 多孔質の流路(34 節点、ν = 0.1): Brinkman 方程式の解析解との比較")
    channel_table()
    println("\n# 1b. Darcy 則 u = g/α(壁の無い周期領域): 相対誤差")
    for (lat, T, streaming) in ((D2Q9(), Float64, TwoGrid()), (D2Q9(), Float64, EsotericPull()),
                                (D3Q19(), Float64, TwoGrid()), (D2Q9(), Float32, TwoGrid()))
        @printf("%-6s %-8s %-13s α = 0.05: %.1e   α = 0.8: %.1e   α = 1.9: %.1e\n", nameof(typeof(lat)), T,
                nameof(typeof(streaming)), (darcy_error(α; lat, T, streaming) for α in (0.05, 0.8, 1.9))...)
    end
    println("\n# 1c. α = 0 を指定した計算と指定しない計算の差(200ステップ後の分布の最大の差)")
    for streaming in (TwoGrid(), EsotericPull())
        println(rpad(nameof(typeof(streaming)), 14), zero_alpha_difference(streaming))
    end

    println("\n# 2. 多孔質の節点のVJP(相対差。α = 0、0.3、1.6)")
    porous_vjp_table()
    println("\n# 2b. 開境界の節点のVJP(相対差。法線は全方向)")
    open_vjp_table()

    println("\n# 3. 密度フィルタの転置と、設計変数から逆透過率までの勾配")
    filter_table()

    println("\n# 5. 最適化ループ全体の勾配(pipe bend、定常)")
    for n in (50, 100)
        let p = pipe_bend(n)
            c, J, r, t = chain_check(p)
            @printf("設計領域 %d×%d: J = %.6e、随伴 %d 反復(残差 %.1e、順方向の残差 %.1e)、順方向と随伴で %.1f 秒\n", n, n,
                    J, r.iterations, r.residual, r.forward_residual, t)
            show(stdout, MIME"text/plain"(), c)
            println()
        end
    end
    println("\n# 5b. 同じ写像の非定常版(pipe bend 100×100、300 ステップ後の圧力損失)")
    show(stdout, MIME"text/plain"(), unsteady_chain_check(pipe_bend(100)))
    println()

    println("\n# 6. 最適化(q = 0.01 → 0.1、β = 1 → 8)")
    let p = pipe_bend(100; q = 0.01)
        r = optimize(p; volume = 0.25, log = stdout)
        x = report(stdout, "pipe bend(100×100、ν = 0.1、U = 0.02)", p, r; figure = "20_pipe_bend.svg")
        @printf("管の中心線の、流入と流出を結ぶ直線からのずれ(最大): %.1f 節点\n", bend_deviation(x))
    end
    println()
    let p = pipe_bend(100; q = 0.01, ν = 0.02, U = 0.05)
        r = optimize(p; volume = 0.25)
        x = report(stdout, "pipe bend(100×100、ν = 0.02、U = 0.05)", p, r; figure = "20_pipe_bend_re33.svg")
        @printf("管の中心線の、流入と流出を結ぶ直線からのずれ(最大): %.1f 節点\n", bend_deviation(x))
    end
    println()
    let p = double_pipe(100, 100; q = 0.01)
        r = optimize(p; volume = 1 / 3)
        report(stdout, "double pipe(100×100、正方形)", p, r; figure = "20_double_pipe_square.svg")
    end
    println()
    let p = double_pipe(150, 100; q = 0.01)
        r = optimize(p; volume = 1 / 3)
        report(stdout, "double pipe(150×100、横長)", p, r; figure = "20_double_pipe_long.svg")
    end
    println()
    let p = double_pipe(150, 100; q = 0.1)
        r = optimize(p; volume = 1 / 3, q = Dict{Int,Float64}())
        report(stdout, "double pipe(150×100、横長)、はじめから q = 0.1", p, r; figure = "20_double_pipe_long_q01.svg")
    end
    nothing
end
````

````
# 1. 多孔質の流路(34 節点、ν = 0.1): Brinkman 方程式の解析解との比較
演算子  α        k h     解析解との差(最大、相対)  最大流速      流量/α=0 の流量
TRT     0          0.0     1.0e-09                 1.2787e-03    1.000e+00
TRT     0.002      2.3     2.4e-04                 3.9689e-04    3.327e-01
TRT     0.02       7.2     1.5e-03                 4.9922e-05    5.048e-02
TRT     0.2       22.6     9.5e-03                 5.0000e-06    5.625e-03
TRT     1         50.6     1.4e-02                 1.0057e-06    1.156e-03
TRT     1.9       69.7     2.2e-02                 5.3240e-07    6.117e-04
BGK     0          0.0     5.1e-04                 1.2781e-03    1.000e+00
BGK     0.002      2.3     1.4e-03                 3.9690e-04    3.328e-01
BGK     0.02       7.2     8.8e-03                 4.9925e-05    5.047e-02
BGK     0.2       22.6     4.2e-02                 5.0000e-06    5.616e-03
BGK     1         50.6     7.2e-02                 1.0309e-06    1.154e-03
BGK     1.9       69.7     7.5e-02                 5.4575e-07    6.109e-04

# 1b. Darcy 則 u = g/α(壁の無い周期領域): 相対誤差
D2Q9   Float64  TwoGrid       α = 0.05: 9.1e-14   α = 0.8: 2.7e-16   α = 1.9: 9.7e-16
D2Q9   Float64  EsotericPull  α = 0.05: 9.1e-14   α = 0.8: 2.7e-16   α = 1.9: 9.7e-16
D3Q19  Float64  TwoGrid       α = 0.05: 9.0e-14   α = 0.8: 4.1e-16   α = 1.9: 2.3e-15
D2Q9   Float32  TwoGrid       α = 0.05: 2.1e-06   α = 0.8: 1.7e-07   α = 1.9: 7.4e-07

# 1c. α = 0 を指定した計算と指定しない計算の差(200ステップ後の分布の最大の差)
TwoGrid       0.0
EsotericPull  0.0

# 2. 多孔質の節点のVJP(相対差。α = 0、0.3、1.6)
格子    演算子   手書き-差分   Enzyme-差分   Enzyme-手書き
D2Q9    BGK        1.3e-11       0.0e+00       0.0e+00
D2Q9    TRT        1.7e-11       0.0e+00       0.0e+00
D3Q19   BGK        1.8e-11       0.0e+00       0.0e+00
D3Q19   TRT        2.0e-11       0.0e+00       0.0e+00
D3Q27   BGK        2.1e-11       0.0e+00       0.0e+00
D3Q27   TRT        2.3e-11       0.0e+00       0.0e+00

# 2b. 開境界の節点のVJP(相対差。法線は全方向)
格子    演算子   境界   手書き-差分   Enzyme-差分   Enzyme-手書き
D2Q9    BGK      速度     1.2e-11       0.0e+00       0.0e+00
D2Q9    BGK      密度     8.3e-12       0.0e+00       0.0e+00
D2Q9    TRT      速度     9.0e-12       0.0e+00       0.0e+00
D2Q9    TRT      密度     8.3e-12       0.0e+00       0.0e+00
D3Q19   BGK      速度     1.3e-11       0.0e+00       0.0e+00
D3Q19   BGK      密度     2.8e-11       0.0e+00       0.0e+00
D3Q19   TRT      速度     1.2e-11       0.0e+00       0.0e+00
D3Q19   TRT      密度     2.3e-11       0.0e+00       0.0e+00

# 3. 密度フィルタの転置と、設計変数から逆透過率までの勾配
領域        R     |⟨Ax,y⟩ - ⟨x,Aᵀy⟩| / |⟨Ax,y⟩|   一定値の保存   合成の勾配(差分との相対誤差)
2D 壁つき  1.5   8.0e-15                        1.1e-16        2.5e-10
2D 壁つき  3.2   1.1e-14                        2.2e-16        9.9e-11
2D 周期    1.5   9.7e-15                        1.1e-16        1.2e-10
2D 周期    3.2   3.9e-15                        1.7e-16        6.1e-10
3D 壁つき  1.5   9.6e-16                        1.7e-16        1.2e-10
3D 壁つき  3.2   6.3e-16                        5.0e-16        2.7e-10

# 5. 最適化ループ全体の勾配(pipe bend、定常)
設計領域 50×50: J = 1.683025e-02、随伴 8850 反復(残差 9.7e-14、順方向の残差 2.1e-17)、順方向と随伴で 3.2 秒
GradientCheck: 随伴の方向微分 = -4.80434925033355e-5
         h          中心差分          相対誤差
  0.1        -4.804377430828524e-5     5.865587244152352e-6
  0.01       -4.804349512960854e-5     5.4664487508416596e-8
  0.001      -4.804348961197358e-5     6.018217598284583e-8
  最小の相対誤差 = 5.4664487508416596e-8
設計領域 100×100: J = 1.746550e-02、随伴 19250 反復(残差 9.8e-14、順方向の残差 2.1e-17)、順方向と随伴で 26.9 秒
GradientCheck: 随伴の方向微分 = 1.6608398714161355e-5
         h          中心差分          相対誤差
  0.1        1.6608406179768193e-5     4.495077225808386e-7
  0.01       1.660839920279711e-5      2.9421002433390042e-8
  0.001      1.6608402351320217e-5     2.1899510773647598e-7
  最小の相対誤差 = 2.9421002433390042e-8

# 5b. 同じ写像の非定常版(pipe bend 100×100、300 ステップ後の圧力損失)
GradientCheck: 随伴の方向微分 = 1.6534456890234784e-5
         h          中心差分          相対誤差
  0.1        1.6534464741587568e-5     4.7484771394980717e-7
  0.010000000000000002  1.653445696877739e-5      4.75023808812892e-9
  0.001      1.6534456893056715e-5     1.7066970748486927e-10
  0.0001     1.653445678116705e-5      6.5963904350290495e-9
  1.0e-5     1.6534457136785363e-5     1.4911319873186657e-8
  最小の相対誤差 = 1.7066970748486927e-10

# 6. 最適化(q = 0.01 → 0.1、β = 1 → 8)
  1  J = 5.33495e-03  V = 0.2425  Δγ = 0.200  順方向 2000  随伴 1000
  2  J = 3.81710e-03  V = 0.2239  Δγ = 0.200  順方向 2000  随伴 1000
  3  J = 2.98494e-03  V = 0.2394  Δγ = 0.182  順方向 2000  随伴 1000
  4  J = 2.59996e-03  V = 0.2441  Δγ = 0.146  順方向 2000  随伴 1000
  5  J = 2.36403e-03  V = 0.2461  Δγ = 0.132  順方向 2000  随伴 1000
  6  J = 2.19100e-03  V = 0.2469  Δγ = 0.119  順方向 2000  随伴 1000
  7  J = 2.05605e-03  V = 0.2474  Δγ = 0.118  順方向 2000  随伴 1000
  8  J = 1.95440e-03  V = 0.2480  Δγ = 0.112  順方向 2000  随伴 1000
  9  J = 1.88891e-03  V = 0.2487  Δγ = 0.102  順方向 2000  随伴 1000
 10  J = 1.85328e-03  V = 0.2493  Δγ = 0.093  順方向 2000  随伴 1000
 11  J = 1.83799e-03  V = 0.2497  Δγ = 0.200  順方向 2000  随伴  610
 12  J = 1.83833e-03  V = 0.2499  Δγ = 0.200  順方向 2000  随伴  420
 13  J = 1.85010e-03  V = 0.2497  Δγ = 0.200  順方向 2000  随伴  350
 14  J = 1.86397e-03  V = 0.2492  Δγ = 0.200  順方向 2000  随伴  420
 15  J = 1.86714e-03  V = 0.2489  Δγ = 0.200  順方向 1400  随伴  350
 16  J = 1.85773e-03  V = 0.2490  Δγ = 0.200  順方向 2000  随伴  330
 17  J = 1.84446e-03  V = 0.2494  Δγ = 0.200  順方向 2000  随伴  490
 18  J = 1.83466e-03  V = 0.2498  Δγ = 0.094  順方向 2000  随伴  260
 19  J = 1.83137e-03  V = 0.2500  Δγ = 0.094  順方向 1700  随伴  160
 20  J = 1.83076e-03  V = 0.2500  Δγ = 0.042  順方向 1200  随伴  120
 21  J = 1.83059e-03  V = 0.2500  Δγ = 0.028  順方向  900  随伴   40
 22  J = 1.83061e-03  V = 0.2500  Δγ = 0.020  順方向  700  随伴   40
 23  J = 1.83062e-03  V = 0.2500  Δγ = 0.023  順方向  600  随伴   50
 24  J = 1.83058e-03  V = 0.2500  Δγ = 0.019  順方向  600  随伴   40
 25  J = 1.83055e-03  V = 0.2500  Δγ = 0.020  順方向  600  随伴   50
 26  J = 4.19852e-03  V = 0.2500  Δγ = 0.200  順方向 2000  随伴 1000
 27  J = 3.27124e-03  V = 0.2458  Δγ = 0.200  順方向 2000  随伴 1000
 28  J = 2.93563e-03  V = 0.2485  Δγ = 0.200  順方向 2000  随伴 1000
 29  J = 2.86251e-03  V = 0.2497  Δγ = 0.200  順方向 2000  随伴  860
 30  J = 2.84181e-03  V = 0.2499  Δγ = 0.200  順方向 2000  随伴  240
 31  J = 2.82277e-03  V = 0.2499  Δγ = 0.095  順方向 2000  随伴  250
 32  J = 2.81730e-03  V = 0.2500  Δγ = 0.101  順方向 1600  随伴  350
 33  J = 2.81525e-03  V = 0.2500  Δγ = 0.091  順方向 1300  随伴  220
 34  J = 2.81350e-03  V = 0.2500  Δγ = 0.090  順方向 1300  随伴  200
 35  J = 2.81196e-03  V = 0.2500  Δγ = 0.108  順方向 1200  随伴  210
 36  J = 2.81052e-03  V = 0.2500  Δγ = 0.109  順方向 1200  随伴  210
 37  J = 2.80930e-03  V = 0.2500  Δγ = 0.103  順方向 1200  随伴  210
 38  J = 2.80818e-03  V = 0.2500  Δγ = 0.108  順方向 1200  随伴  210
 39  J = 2.80715e-03  V = 0.2500  Δγ = 0.099  順方向 1100  随伴  190
 40  J = 2.80616e-03  V = 0.2500  Δγ = 0.096  順方向  900  随伴  200
 41  J = 2.80538e-03  V = 0.2500  Δγ = 0.103  順方向  800  随伴  190
 42  J = 2.80480e-03  V = 0.2500  Δγ = 0.108  順方向  900  随伴  200
 43  J = 2.80432e-03  V = 0.2500  Δγ = 0.085  順方向  800  随伴  190
 44  J = 2.80395e-03  V = 0.2500  Δγ = 0.084  順方向  800  随伴  180
 45  J = 2.80360e-03  V = 0.2500  Δγ = 0.085  順方向  800  随伴  180
 46  J = 2.82129e-03  V = 0.2499  Δγ = 0.200  順方向 2000  随伴  430
 47  J = 2.81657e-03  V = 0.2500  Δγ = 0.200  順方向 1600  随伴  330
 48  J = 2.81479e-03  V = 0.2500  Δγ = 0.200  順方向 1500  随伴  280
 49  J = 2.81429e-03  V = 0.2500  Δγ = 0.200  順方向 1200  随伴  300
 50  J = 2.81470e-03  V = 0.2500  Δγ = 0.200  順方向 1500  随伴  300
 51  J = 2.81346e-03  V = 0.2500  Δγ = 0.200  順方向 1500  随伴  300
 52  J = 2.81132e-03  V = 0.2500  Δγ = 0.200  順方向 1600  随伴  250
 53  J = 2.80911e-03  V = 0.2500  Δγ = 0.200  順方向 1100  随伴  250
 54  J = 2.80710e-03  V = 0.2500  Δγ = 0.153  順方向 1300  随伴  220
 55  J = 2.80596e-03  V = 0.2500  Δγ = 0.088  順方向 1000  随伴  220
 56  J = 2.80534e-03  V = 0.2500  Δγ = 0.089  順方向 1000  随伴  180
 57  J = 2.80487e-03  V = 0.2500  Δγ = 0.082  順方向 1000  随伴  180
 58  J = 2.80441e-03  V = 0.2500  Δγ = 0.105  順方向 1000  随伴  180
 59  J = 2.80398e-03  V = 0.2500  Δγ = 0.096  順方向 1000  随伴  180
 60  J = 2.80353e-03  V = 0.2500  Δγ = 0.144  順方向 1000  随伴  180
 61  J = 2.86349e-03  V = 0.2497  Δγ = 0.200  順方向 2000  随伴  710
 62  J = 2.84013e-03  V = 0.2499  Δγ = 0.200  順方向 2000  随伴  500
 63  J = 2.83548e-03  V = 0.2497  Δγ = 0.200  順方向 2000  随伴  390
 64  J = 2.83626e-03  V = 0.2497  Δγ = 0.200  順方向 1900  随伴  430
 65  J = 2.84050e-03  V = 0.2494  Δγ = 0.200  順方向 2000  随伴  360
 66  J = 2.83645e-03  V = 0.2494  Δγ = 0.200  順方向 2000  随伴  390
 67  J = 2.82513e-03  V = 0.2495  Δγ = 0.200  順方向 2000  随伴  370
 68  J = 2.81466e-03  V = 0.2497  Δγ = 0.200  順方向 1600  随伴  350
 69  J = 2.80509e-03  V = 0.2498  Δγ = 0.182  順方向 2000  随伴  210
 70  J = 2.80000e-03  V = 0.2500  Δγ = 0.095  順方向 1400  随伴  180
 71  J = 2.79860e-03  V = 0.2500  Δγ = 0.074  順方向 1300  随伴  180
 72  J = 2.79774e-03  V = 0.2500  Δγ = 0.083  順方向  900  随伴  170
 73  J = 2.79709e-03  V = 0.2500  Δγ = 0.091  順方向  800  随伴  170
 74  J = 2.79651e-03  V = 0.2500  Δγ = 0.097  順方向  800  随伴  160
 75  J = 2.79593e-03  V = 0.2500  Δγ = 0.071  順方向  800  随伴  180
 76  J = 2.79537e-03  V = 0.2500  Δγ = 0.083  順方向  800  随伴  170
 77  J = 2.79483e-03  V = 0.2500  Δγ = 0.080  順方向  800  随伴  190
 78  J = 2.79440e-03  V = 0.2500  Δγ = 0.076  順方向  800  随伴  190
 79  J = 2.79410e-03  V = 0.2500  Δγ = 0.151  順方向 1000  随伴  180
 80  J = 2.79425e-03  V = 0.2500  Δγ = 0.200  順方向 1000  随伴  170
## pipe bend(100×100、ν = 0.1、U = 0.02)
Re = 2.7(流入の平均流速と幅)、設計領域 100×100、体積率 0.2500
圧力損失: 最後の反復 2.7942e-03、最後の設計を定常まで計算し直した値 2.7958e-03
反復 80 回(順方向と随伴の両方が許容誤差まで収束した反復 50 回)、64.1 秒(順方向 116000 ステップ、随伴 30450 反復)
中間の値の割合(0 なら完全に2値) 0.042、流体の連結成分 1
目的関数の履歴(5回ごと): 5.335e-03 2.191e-03 1.838e-03 1.858e-03 1.831e-03 4.199e-03 2.823e-03 2.811e-03 2.805e-03 2.821e-03 2.813e-03 2.805e-03 2.863e-03 2.836e-03 2.799e-03 2.795e-03
    |                                                  |
    |                                                  |
    |++=-.                                             |
    |@@@@@%*-.                                         |
    |@@@@@@@@@*-                                       |
    |@@@@@@@@@@@%=.                                    |
    |@@@@@@@@@@@@@%+.                                  |
    |*@@@@@@@@@@@@@@@*:                                |
    |  -#@@@@@@@@@@@@@@*:                              |
    |    -#@@@@@@@@@@@@@@+:                            |
    |      :*@@@@@@@@@@@@@@*:                          |
    |        :*@@@@@@@@@@@@@@*:                        |
    |          :*@@@@@@@@@@@@@@*:                      |
    |            .+@@@@@@@@@@@@@@*:                    |
    |              .+@@@@@@@@@@@@@@*.                  |
    |                .+@@@@@@@@@@@@@@+.                |
    |                  :+@@@@@@@@@@@@@%+.              |
    |                    .#@@@@@@@@@@@@@%=             |
    |                      :*@@@@@@@@@@@@@%-           |
    |                        :*@@@@@@@@@@@@@*:         |
    |                          -#@@@@@@@@@@@@@=        |
    |                            -#@@@@@@@@@@@@+       |
    |                              =%@@@@@@@@@@@+      |
    |                               .+@@@@@@@@@@@-     |
    |                                 .#@@@@@@@@@%     |
管の中心線の、流入と流出を結ぶ直線からのずれ(最大): 8.7 節点

## pipe bend(100×100、ν = 0.02、U = 0.05)
Re = 33.3(流入の平均流速と幅)、設計領域 100×100、体積率 0.2500
圧力損失: 最後の反復 1.6890e-03、最後の設計を定常まで計算し直した値 1.6889e-03
反復 80 回(順方向と随伴の両方が許容誤差まで収束した反復 11 回)、81.0 秒(順方向 153900 ステップ、随伴 33090 反復)
中間の値の割合(0 なら完全に2値) 0.018、流体の連結成分 1
目的関数の履歴(5回ごと): 1.163e-02 3.619e-03 1.387e-03 1.374e-03 1.369e-03 2.040e-03 1.804e-03 1.803e-03 1.803e-03 1.730e-03 1.728e-03 1.728e-03 1.696e-03 1.698e-03 1.690e-03 1.689e-03
    |                                                  |
    |                                                  |
    |+++=-.                                            |
    |@@@@@@@*-                                         |
    |@@@@@@@@@@#-                                      |
    |@@@@@@@@@@@@@+.                                   |
    |@@@@@@@@@@@@@@@#:                                 |
    |+#@@@@@@@@@@@@@@@#:                               |
    |   :+@@@@@@@@@@@@@@%-                             |
    |      -#@@@@@@@@@@@@@%=                           |
    |        :#@@@@@@@@@@@@@%-                         |
    |          :#@@@@@@@@@@@@@#:                       |
    |            :#@@@@@@@@@@@@@#:                     |
    |              :#@@@@@@@@@@@@@#:                   |
    |                :#@@@@@@@@@@@@@#:                 |
    |                  :#@@@@@@@@@@@@@#:               |
    |                    :#@@@@@@@@@@@@@#:             |
    |                      :#@@@@@@@@@@@@@*            |
    |                        -%@@@@@@@@@@@@@=          |
    |                          =@@@@@@@@@@@@@#.        |
    |                            +@@@@@@@@@@@@@-       |
    |                             .#@@@@@@@@@@@@=      |
    |                               +@@@@@@@@@@@@-     |
    |                                -@@@@@@@@@@@@.    |
    |                                 :%@@@@@@@@@@-    |
管の中心線の、流入と流出を結ぶ直線からのずれ(最大): 11.8 節点

## double pipe(100×100、正方形)
Re = 2.1(流入の平均流速と幅)、設計領域 100×100、体積率 0.3333
圧力損失: 最後の反復 3.7852e-03、最後の設計を定常まで計算し直した値 3.7840e-03
反復 80 回(順方向と随伴の両方が許容誤差まで収束した反復 49 回)、70.6 秒(順方向 119000 ステップ、随伴 30150 反復)
中間の値の割合(0 なら完全に2値) 0.075、流体の連結成分 2
目的関数の履歴(5回ごと): 3.449e-03 2.226e-03 2.085e-03 2.083e-03 2.062e-03 7.706e-03 3.801e-03 3.782e-03 3.779e-03 3.822e-03 3.805e-03 3.788e-03 3.898e-03 3.829e-03 3.788e-03 3.783e-03
    |                                                  |
    |                                                  |
    |                                                  |
    |                                                  |
    |###%#####################################%%%######|
    |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@|
    |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@|
    |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@|
    |:----------------============---------=----=---:::|
    |                                                  |
    |                                                  |
    |                                                  |
    |                                                  |
    |                                                  |
    |                                                  |
    |                                                  |
    |:----------------============---------=----=---:::|
    |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@|
    |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@|
    |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@|
    |###%#####################################%%%######|
    |                                                  |
    |                                                  |
    |                                                  |
    |                                                  |

## double pipe(150×100、横長)
Re = 2.1(流入の平均流速と幅)、設計領域 150×100、体積率 0.3332
圧力損失: 最後の反復 4.0487e-03、最後の設計を定常まで計算し直した値 4.0536e-03
反復 80 回(順方向と随伴の両方が許容誤差まで収束した反復 15 回)、143.4 秒(順方向 150300 ステップ、随伴 45130 反復)
中間の値の割合(0 なら完全に2値) 0.049、流体の連結成分 1
目的関数の履歴(5回ごと): 4.685e-03 3.211e-03 3.013e-03 2.798e-03 2.633e-03 8.384e-03 4.279e-03 4.198e-03 4.140e-03 4.127e-03 4.087e-03 4.061e-03 4.129e-03 4.121e-03 4.055e-03 4.050e-03
    |                                                                           |
    |                                                                           |
    |                                                                           |
    |                                                                           |
    |##*+-.                                                                :-+*#|
    |@@@@@@#+:                                                         .-*%@@@@@|
    |@@@@@@@@@#-.                                                   .-*%@@@@@@@@|
    |@@@@@@@@@@@%*:                                               .+@@@@@@@@@@@@|
    |-#@@@@@@@@@@@@%*=:..                                    .-=+#@@@@@@@@@@@@%=|
    |  .+%@@@@@@@@@@@@@@@@@%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%@@@@@@@@@@@@@@@@@*:  |
    |    .=#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@%+.    |
    |       -*@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@#=.      |
    |         =%@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@+.        |
    |       -*@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@#=.      |
    |    .=#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@%+.    |
    |  .+%@@@@@@@@@@@@@@@@@%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%@@@@@@@@@@@@@@@@@*:  |
    |-#@@@@@@@@@@@@%*=:..                                    .-=+#@@@@@@@@@@@@%=|
    |@@@@@@@@@@@%*:                                               .+@@@@@@@@@@@@|
    |@@@@@@@@@#-.                                                   .-*%@@@@@@@@|
    |@@@@@@#+:                                                         .-*%@@@@@|
    |##*+-.                                                                :-+*#|
    |                                                                           |
    |                                                                           |
    |                                                                           |
    |                                                                           |

## double pipe(150×100、横長)、はじめから q = 0.1
Re = 2.1(流入の平均流速と幅)、設計領域 150×100、体積率 0.3332
圧力損失: 最後の反復 5.7050e-03、最後の設計を定常まで計算し直した値 5.7095e-03
反復 80 回(順方向と随伴の両方が許容誤差まで収束した反復 50 回)、105.2 秒(順方向 115900 ステップ、随伴 29050 反復)
中間の値の割合(0 なら完全に2値) 0.076、流体の連結成分 2
目的関数の履歴(5回ごと): 2.681e-02 2.220e-02 7.784e-03 5.751e-03 5.715e-03 5.712e-03 5.704e-03 5.699e-03 5.699e-03 5.764e-03 5.738e-03 5.719e-03 5.882e-03 5.761e-03 5.711e-03 5.704e-03
    |                                                                           |
    |                                                                           |
    |                                                                           |
    |                                .                                          |
    |####%%%%#%%%%%%%%%%%%%%%%%%%%%%@@%%%%%%@@@%%%%%%%@@%%%%%%%%#%%%######%%#**#|
    |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@|
    |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@|
    |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@|
    |:-------------::::::::::::::::::::::::::::::::::::::::::-----------------::|
    |                                                                           |
    |                                                                           |
    |                                                                           |
    |                                                                           |
    |                                                                           |
    |                                                                           |
    |                                                                           |
    |:-------------::::::::::::::::::::::::::::::::::::::::::-----------------::|
    |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@|
    |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@|
    |@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@|
    |####%%%%#%%%%%%%%%%%%%%%%%%%%%%@@%%%%%%@@@%%%%%%%@@%%%%%%%%#%%%######%%#**#|
    |                                .                                          |
    |                                                                           |
    |                                                                           |
    |                                                                           |

````

## 図

射影後の密度(白が流体、黒が固体)。上から、pipe bend(Re ≈ 2.7、Re ≈ 33)、double pipe(正方形、横長、
横長ではじめから `q = 0.1`)。

![pipe bend](figures/20_pipe_bend.svg)
![pipe bend、Re 33](figures/20_pipe_bend_re33.svg)

![double pipe、正方形](figures/20_double_pipe_square.svg)

![double pipe、横長](figures/20_double_pipe_long.svg)

![double pipe、横長、q = 0.1](figures/20_double_pipe_long_q01.svg)

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

