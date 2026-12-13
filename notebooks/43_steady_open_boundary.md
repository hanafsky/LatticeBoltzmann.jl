```@meta
EditURL = "../scripts/43_steady_open_boundary.jl"
```

# 開境界のある流路で `steady_state!` が収束しきらない件(issue #79)

速度流入・密度流出の流路で `steady_state!` を回すと、流出の近くに2ステップ周期の成分が残り、
1ステップの変化(`steady_state!` の残差)が許容誤差まで下がらない(`22_shape_optimization.jl`)。
ここでは

1. 再現: 残差の履歴、1ステップの変化と2ステップの変化
2. 2ステップ周期の成分がどこに、どの大きさで残るか
3. τ・解像度・衝突演算子・streaming・精度への依存
4. 原因の特定
5. 対策の比較

を調べる。結論は次のとおり。

## 結論

1. **正体**: 1ステップの写像の、固有値が -1 にごく近い(`|λ| = 1 - 1e-8` 前後)固有モード。
   流出(密度境界)の節点に張り付き、内側へ減る(端の1列で 0.4〜0.5 倍、181×51 の流路の奥では1列ごとに 0.6〜0.8 倍)。x 方向に1列ごとに符号が
   変わり(チェッカーボード)、y にはなめらか。中身はほぼ `j_x` で、密度はほとんど振れない。
   振幅は初期の過渡で決まり、そのあとほとんど減らない(181×51 の流路で 4 万ステップに 0.05%)。
   静止から始めると1ステップの相対変化は 0.35、流入と同じ放物型から始めても 3e-4 で止まる。
2. **依存性**: 衝突演算子(BGK・TRT・Regularized・RecursiveRegularized)、streaming(TwoGrid・
   EsotericPull)、精度(Float64・Float32)、解像度、τ を替えても残る。物体の有無にもよらない。
   減衰 `1 - |λ|` は流出での `U/ν` で大きく変わり(`U = 0` では 2e-4〜2e-3、`U/ν = 2.5` で 1e-8)、
   21×10 と 181×51 の流路でほぼ同じ。
3. **原因**: 流出の節点の法線速度を、同じステップに入ってくる分布から質量の関係で決めること。
   ホスト側で流出の扱いだけを替えると、regularized(パッケージ)、Zou–He 型、平衡分布だけ、の3つは
   どれも同じ固有値(1 - |λ| ≈ 1e-8)を持つ(応力の作り直しは関係ない)。法線速度を内側の隣の節点から
   取る(非平衡外挿、Guo, Zheng & Shi 2002)か、自分の節点の1ステップ前の速度と平均すると、
   `|λ| ≈ 0.98` まで減衰する。後者は定常解を変えない(差 5e-10)。
   格子ガス・格子ボルツマン法の staggered invariant / checkerboard parity invariant(Zanetti 1989、
   Qian 1994 の会議要旨)と同じ系統の現象と考えられるが、ここでのモードは流出の境界に張り付いたもので、
   文献の記述(周期的な領域全体の不変量)とそのまま同じかは確かめていない(文献は記憶と検索結果の要約に
   よる、本文は未照合)。
4. **影響**: 2ステップ平均で見ても、振幅が大きいと平均の流れが流出の近くでずれる(静止から始めた流路で
   流出の列の速度の誤差 1.5e-2 対 3e-3。円柱の抗力は 1.3e-4 ずれる。放物型から始めると 1.8e-6)。
5. **修正**: `steady_state!` が、測るステップの直前に続けた2ステップの平均を取るようにした
   (`steady_adjoint` が随伴変数にしているのと同じ)。判定は1ステップの変化のまま。181×51 の流路は
   6.5 万ステップで 1e-10 に収束する(修正前は 20 万ステップで 3e-4〜0.35 のまま)。
   境界条件そのものは変えていない(後述の理由)。
6. **トポロジー最適化(20)**: 順方向と随伴の両方が収束した反復は、pipe bend Re ≈ 33 で 80 回中 11 → 24、
   double pipe 横長で 15 → 17、残り2つは 50 → 50、49 → 49。U/ν が小さい問題では -1 のモードは速く
   減衰していて、収束しない主な理由は順方向の上限 2000 ステップ(1e-7 までに 3000 ステップほど要る)。
7. **形状最適化(22)の経路A**: 順方向は 1e-14 まで収束するようになった(修正前は 40 万ステップで
   3e-13 止まり)が、勾配チェックの底は 1.6e-6 で変わらない(22 の `steady!` が既に2ステップ平均を
   取っていた)。底の原因は -1 のモードではない。

````julia
using LatticeBoltzmann
using Printf
using LatticeBoltzmann: SVector, velocities, opposite

quietly(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())
````

## 流路

`22_shape_optimization.jl` と同じ形(Schäfer–Turek 2D-1 に近い)。上下が壁、左端で放物型の速度、
右端で密度 1。`body = true` で中心線より少し下に円柱(補間bounce-back)を置く。
初期場は流入と同じ放物型の速度、密度 1(22 と同じ)。

````julia
function channel(; R = 6.0, Re = 20.0, umax = 0.075, height = 4.1, length = 15.0, body = false,
                 collision = nothing, T = Float64, streaming = TwoGrid(), H = nothing, ν = nothing,
                 init = :profile)
    Db = 2R
    H = H === nothing ? round(Int, height * Db) : H
    nx, ny = round(Int, length * Db) + 1, H + 2
    ū = 2umax / 3
    ν = ν === nothing ? ū * Db / Re : ν
    wall(i, j) = j == 1 || j == ny
    profile(j) = 4umax * (j - 1.5) * (H - (j - 1.5)) / H^2
    inflow(i, j) = i == 1 && !wall(i, j) ? (profile(j), 0.0) : nothing
    outflow(i, j) = i == nx && !wall(i, j) ? 1.0 : nothing
    velocity = init == :profile ? ((i, j) -> wall(i, j) ? (0.0, 0.0) : (profile(j), 0.0)) :
               ((i, j) -> (0.0, 0.0))
    op = collision === nothing ? TRT(; ν) : collision(ν)
    kw = (; collision = op, T, solid = wall, velocity_bc = inflow, density_bc = outflow, velocity, streaming)
    body && (kw = (; kw..., grid = Grid((nx, ny); origin = (-0.5, -1.0)),
                   shape = Sphere((2Db, H / 2 - 0.2), R)))
    sim = quietly(() -> Simulation(D2Q9(), (nx, ny); kw...))
    return (; sim, nx, ny, H, ν, umax)
end
````

二格子 pull では、`step!` のあとの `sim.f` が今の分布、`sim.ftmp` が1ステップ前の分布。
esoteric pull でも比べられるように、分布は `distribution_snapshot` で(節点, 向き)の形に揃えて取る。

````julia
function snapshot(sim)
    nx, ny = size(sim)
    if sim.streaming isa TwoGrid
        return Array(sim.f)[1:nx, 1:ny, :]
    else
        # esoteric pull は向きの並びが時刻で変わるので、マクロ量で比べる
        u, ρ = velocity(sim), density(sim)
        return cat(ρ .- 1, u; dims = 3)
    end
end
````

````
snapshot (generic function with 1 method)
````

1ステップの変化と2ステップの変化(最大値)を `every` ステップごとに記録する。

````julia
function history(sim; nsteps = 40_000, every = 2000)
    rows = NamedTuple[]
    done = 0
    while done < nsteps
        step!(sim, every - 2)
        a = snapshot(sim)
        step!(sim)
        b = snapshot(sim)
        step!(sim)
        c = snapshot(sim)
        done += every
        scale = maximum(abs, c)
        push!(rows, (; steps = done, one = maximum(abs, c .- b) / scale, two = maximum(abs, c .- a) / scale))
    end
    return rows
end

function print_history(rows)
    @printf("%8s %12s %12s\n", "steps", "1ステップ", "2ステップ")
    for r in rows
        @printf("%8d %12.3e %12.3e\n", r.steps, r.one, r.two)
    end
end
````

## 2ステップ周期の成分の場所

1ステップの変化 `δ = f(n+1) - f(n)` の、節点ごとの最大値(向きについて)を列ごと・行ごとに見る。
2ステップの変化が丸め誤差まで下がっていれば、`δ/2` がそのまま固有値 -1 の成分。

````julia
function oscillation(sim)
    a = snapshot(sim)
    step!(sim)
    b = snapshot(sim)
    δ = (b .- a) ./ 2
    return δ
end

function locate(δ; ncols = 8)
    nx, ny = size(δ, 1), size(δ, 2)
    col = [maximum(abs, δ[i, :, :]) for i in 1:nx]
    total = maximum(col)
    @printf("最大 %.3e。列ごとの最大(流出の端から):\n", total)
    for i in nx:-1:nx-ncols+1
        @printf("  i = %3d (端から %d): %.3e\n", i, nx - i, col[i])
    end
    @printf("  流入側 i = 1..3: %.3e %.3e %.3e、中央 i = %d: %.3e\n", col[1], col[2], col[3], nx ÷ 2, col[nx÷2])
    return col
end
````

## 線形化した1ステップの写像の固有値

小さな流路で定常解を作り、1ステップの写像 `f(n) → f(n+1)` のヤコビ行列を中心差分で組んで固有値を見る。
固体節点の成分は除く。`|λ| ≥ 0.999` の固有値と、固有値 -1 に近いものの固有ベクトルの場所を返す。

````julia
using LinearAlgebra

function stepmap(sim)
    nx, ny = size(sim)
    fluid = findall(.!issolid(sim))
    Q = 9
    idx = [(I, q) for q in 1:Q for I in fluid]
    f0 = copy(sim.f)
    function F(x)
        g = copy(f0)
        for (k, (I, q)) in enumerate(idx)
            g[I, q] = x[k]
        end
        copyto!(sim.f, g)
        n = sim.nsteps
        step!(sim)
        sim.nsteps = n
        y = [sim.f[I, q] for (I, q) in idx]
        copyto!(sim.f, f0)
        return y
    end
    return F, [f0[I, q] for (I, q) in idx], idx
end

function jacobian(sim; h = 1e-7)
    F, x0, idx = stepmap(sim)
    n = length(x0)
    J = zeros(n, n)
    for k in 1:n
        xp = copy(x0); xp[k] += h
        xm = copy(x0); xm[k] -= h
        J[:, k] = (F(xp) .- F(xm)) ./ 2h
    end
    return J, idx, maximum(abs, F(x0) .- x0)
end
````

````
jacobian (generic function with 1 method)
````

固有値 -1 に近い固有値と、その右固有ベクトルの列ごとの大きさ

````julia
function minus_one_modes(J, idx, nx; k = 4)
    E = eigen(J)
    order = sortperm(abs.(E.values .+ 1))
    modes = map(order[1:k]) do m
        v = E.vectors[:, m]
        col = zeros(nx)
        for (r, (I, q)) in enumerate(idx)
            col[I[1]] = max(col[I[1]], abs(v[r]))
        end
        (; λ = E.values[m], col = col ./ maximum(col))
    end
    return modes, E
end
````

小さな流路で定常解まで進めてから、固有値 -1 に最も近い固有値を返す(2ステップの平均で固有値 -1 の
成分を落としてから、さらに進める)。

````julia
function settle!(sim; nsteps = 20_000)
    step!(sim, nsteps)
    f1 = copy(sim.f)
    step!(sim)
    sim.f .= (sim.f .+ f1) ./ 2
    step!(sim, 2000)
    return sim
end

function nearest_minus_one(; H = 8, nx = 21, ν = 0.03, umax = 0.075, collision = nothing, kwargs...)
    s = channel(; H, length = (nx - 1) / 12, ν, umax, collision, kwargs...)
    settle!(s.sim)
    J, idx, _ = jacobian(s.sim)
    E = eigvals(J)
    m = argmin(abs.(E .+ 1))
    return E[m]
end
````

## 流出境界の扱いを替える(ホスト側の参照実装)

流出(密度境界)の節点の扱いだけを替えた1ステップをホスト側で書き、同じ方法で固有値を調べる。

- `:regularized`: パッケージと同じ(Latt & Chopard の regularized 境界条件で作り直してから衝突)
- `:zouhe`: 既知の方向はそのまま、未知の方向だけ非平衡 bounce-back で埋める(Zou–He 型)
- `:equilibrium`: 平衡分布だけ(応力を捨てる)
- `:neem`: 非平衡外挿(Guo, Zheng & Shi 2002)。速度と非平衡部分を内側の隣の節点から取る
- `:neighbor_velocity`: 速度だけ内側の隣から取り、応力はパッケージと同じ作り方
- `:filtered`: 質量の関係で求めた法線速度と、自分の節点の1ステップ前の速度の平均を使う

````julia
using LatticeBoltzmann: pull, open_boundary, collide, moments, equilibrium, node_velocity, node_kind,
                        node_normal, normal_components, stress_projection, FLUID, SOLID, VELOCITY_BC,
                        DENSITY_BC

const F0 = SVector(0.0, 0.0)

function regularize(fl, δρ, v, lat)
    c = velocities(lat)
    feq = equilibrium(δρ, v, lat)
    g = fl .- feq
    Π = ntuple(a -> sum(ntuple(q -> (g[q] * c[q][a]) * SVector{2,Float64}(c[q]), 9)), 2)
    return ntuple(q -> feq[q] + stress_projection(Π, lat, q), 9)
end

function outlet(variant, f, fl, flags, ρ, u, lat, op, I)
    t = flags[I]
    c = velocities(lat)
    δρb = ρ[I] - 1
    n = c[node_normal(t)]
    J = I + CartesianIndex(n...)
    if variant == :regularized
        return collide(op, open_boundary(fl, t, SVector(0.0, 0.0), δρb, lat)..., lat, F0)
    elseif variant == :zouhe
        _, δρ, v = open_boundary(fl, t, SVector(0.0, 0.0), δρb, lat)
        cn = normal_components(c, node_normal(t))
        feq = equilibrium(δρ, v, lat)
        g = ntuple(q -> cn[q] > 0 ? fl[opposite(q)] - feq[opposite(q)] + feq[q] : fl[q], 9)
        return collide(op, g, δρ, v, lat, F0)
    elseif variant == :equilibrium
        _, δρ, v = open_boundary(fl, t, SVector(0.0, 0.0), δρb, lat)
        return equilibrium(δρ, v, lat)
    elseif variant == :neem || variant == :neighbor_velocity
        gl = pull(f, flags, u, lat, J)
        δρn, vn = moments(gl, lat, F0)
        if variant == :neem
            fneq = gl .- equilibrium(δρn, vn, lat)
            g = equilibrium(δρb, vn, lat) .+ fneq
            return collide(op, g, δρb, vn, lat, F0)
        else
            freg, _, _ = open_boundary(fl, t, SVector(0.0, 0.0), δρb, lat)
            g = regularize(freg, δρb, vn, lat)
            return collide(op, g, δρb, vn, lat, F0)
        end
    elseif variant == :filtered
        _, δρ, v = open_boundary(fl, t, SVector(0.0, 0.0), δρb, lat)
        own = ntuple(q -> f[I, q], 9)            # 自分の節点の1ステップ前(衝突後)
        _, vold = moments(own, lat, F0)
        vf = (v .+ (vold ⋅ n) .* n) ./ 2
        freg, _, _ = open_boundary(fl, t, SVector(0.0, 0.0), δρb, lat)
        g = regularize(freg, δρb, vf, lat)
        return collide(op, g, δρb, vf, lat, F0)
    end
    error("unknown variant $variant")
end

function host_step(f, flags, ρ, u, lat, op, variant)
    fnew = zero(f)
    for I in CartesianIndices(flags)
        t = flags[I]
        t == SOLID && continue
        fl = pull(f, flags, u, lat, I)
        fo = if t == FLUID
            collide(op, fl, moments(fl, lat, F0)..., lat, F0)
        elseif node_kind(t) == VELOCITY_BC
            collide(op, open_boundary(fl, t, node_velocity(u, I, Float64), ρ[I] - 1, lat)..., lat, F0)
        else
            outlet(variant, f, fl, flags, ρ, u, lat, op, I)
        end
        for q in 1:9
            fnew[I, q] = fo[q]
        end
    end
    return fnew
end
````

````
host_step (generic function with 1 method)
````

定常解まで進めて(2ステップの平均を挟む)、ヤコビ行列の固有値を返す

````julia
function host_modes(; H = 8, nx = 21, ν = 0.03, umax = 0.075, collision = ν -> TRT(; ν), variant = :regularized,
                    nsteps = 20_000)
    s = channel(; H, length = (nx - 1) / 12, ν, umax, collision)
    sim = s.sim
    flags, ρ, u, lat, op = Array(sim.flags), Array(sim.ρ), Array(sim.u), sim.lattice, sim.collision
    f = Array(sim.f)[1:nx, 1:s.ny, :]
    for k in 1:nsteps
        f = host_step(f, flags, ρ, u, lat, op, variant)
        k == nsteps - 2000 && (f = (f .+ host_step(f, flags, ρ, u, lat, op, variant)) ./ 2)
    end
    res = maximum(abs, host_step(f, flags, ρ, u, lat, op, variant) .- f)
    fluid = findall(flags .!= SOLID)
    idx = [(I, q) for q in 1:9 for I in fluid]
    x0 = [f[I, q] for (I, q) in idx]
    function F(x)
        g = copy(f)
        for (k, (I, q)) in enumerate(idx)
            g[I, q] = x[k]
        end
        y = host_step(g, flags, ρ, u, lat, op, variant)
        return [y[I, q] for (I, q) in idx]
    end
    h = 1e-7
    Jm = zeros(length(x0), length(x0))
    for k in eachindex(x0)
        xp = copy(x0); xp[k] += h
        xm = copy(x0); xm[k] -= h
        Jm[:, k] = (F(xp) .- F(xm)) ./ 2h
    end
    # 発散した変種(`:neighbor_velocity`)は固有値を求めない
    E = all(isfinite, Jm) ? eigvals(Jm) : [complex(NaN)]
    return (; E, res, f, flags)
end

function host_report(; variants = (:regularized, :zouhe, :equilibrium, :neem, :neighbor_velocity, :filtered),
                     kwargs...)
    @printf("%-20s %10s %22s %12s %10s\n", "流出の扱い", "残差", "-1 に最も近い λ", "1-|λ|", "max|λ|≠1")
    for v in variants
        r = host_modes(; variant = v, kwargs...)
        m = argmin(abs.(r.E .+ 1))
        big = maximum(abs, filter(λ -> !(abs(λ - 1) <= 1e-6), r.E))
        @printf("%-20s %10.2e %22s %12.2e %10.6f\n", v, r.res, @sprintf("%.10f%+.1ei", real(r.E[m]), imag(r.E[m])),
                1 - abs(r.E[m]), big)
    end
end
````

## `steady_state!` の修正の前後

修正前の `steady_state!`(1ステップの変化を見るだけ)をここに残して比べる。

````julia
function steady_state_old!(sim; tol = 1e-10, maxsteps = 1_000_000, check = 100)
    steps, residual, converged = 0, Inf, false
    while steps < maxsteps && !converged
        n = min(check, maxsteps - steps)
        step!(sim, n)
        steps += n
        residual = maximum(abs, sim.f .- sim.ftmp) / maximum(abs, sim.f)
        converged = residual <= tol
    end
    return (; steps, residual, converged)
end

function before_after(; tol = 1e-10, maxsteps = 200_000, kwargs...)
    a = channel(; kwargs...)
    old = steady_state_old!(a.sim; tol, maxsteps)
    b = channel(; kwargs...)
    new = steady_state!(b.sim; tol, maxsteps)
    # 修正後の解と、修正前の解の2ステップ平均(固有値 -1 の成分を落としたもの)の差
    f1 = copy(a.sim.f)
    step!(a.sim)
    avg = (a.sim.f .+ f1) ./ 2
    nx, ny = size(b.sim)
    diff = maximum(abs, (avg .- b.sim.f)[1:nx, 1:ny, :]) / maximum(abs, b.sim.f)
    return (; old, new, diff)
end
````

````
before_after (generic function with 1 method)
````

### トポロジー最適化(`20_topology_optimization.jl`)

順方向・随伴が許容誤差まで収束した反復の数を数える(20 の `optimize` と同じ設定で、別々に数える)。

````julia
function topology_counts(p; volume, iterations = 80, move = 0.2, β = Dict(30 => 2.0, 45 => 4.0, 60 => 8.0),
                         q = Dict(25 => 0.1), steady = (; tol = 1e-7, maxsteps = 2000),
                         adjoint = (; tol = 1e-5, maxiter = 1000))
    γ = fill(Float64(volume), size(p.sim))
    fwd, adj, both, steps = 0, 0, 0, 0
    callback = (k, s) -> begin
        fwd += s.forward.converged
        adj += s.adjoint.converged
        both += s.forward.converged && s.adjoint.converged
        steps += s.forward.steps
        haskey(β, k) && (p.design.β = β[k])
        haskey(q, k) && (p.design.q = q[k])
        false
    end
    t = @elapsed history = topology_optimize!(γ, p.sim, p.objective, p.design; volume, iterations,
                                              opt = MMA(length(γ); move), steady, adjoint, callback)
    final = Topo.chain_objective(p, γ; tol = 1e-10)
    return (; fwd, adj, both, steps, last = history.value[end], final, time = t)
end
````

````
topology_counts (generic function with 1 method)
````

20 と 22 は名前がぶつかるので、それぞれ別のモジュールに読み込む(計測は実行しない)

````julia
const SCRIPTS = @__DIR__
module Topo
const TOPOLOGY_NO_AUTORUN = true
include(joinpath(Main.SCRIPTS, "20_topology_optimization.jl"))
end
module Shape
const SHAPE_NO_AUTORUN = true
include(joinpath(Main.SCRIPTS, "22_shape_optimization.jl"))
end
````

## 境界条件を直さなかった理由

減衰させられた2つの変種は、どちらも節点の中で閉じない。

- 非平衡外挿・隣の節点の速度: 隣の節点の値が要る。EsotericPull ではその場で書き換えるので読めず、
  定常解そのものも変わる(流出の近くで分布が 2.5% 変わる。別の境界条件になる)。`:neighbor_velocity`
  (応力は今の作り方のまま、速度だけ隣から取る)は発散した。
- 自分の節点の1ステップ前の速度との平均: 定常解は変わらないが、EsotericPull では自分の節点の
  1ステップ前の衝突後の分布が手元に残っていない(速度を別の配列に持てば可能)。TwoGrid と EsotericPull
  が同じ結果になるというテスト(test/open_boundaries.jl)を保つには両方の実装が要る。
- どちらも、離散随伴(`open_collision_vjp` と随伴の streaming)に時間をまたぐ項が増える。
- 過渡の振る舞い(渦放出など)が変わるので、#63 の安定限界を測り直す必要がある。

そこで本体では `steady_state!` で2ステップの平均を取ることにし、境界条件の改良は #63 の残り
(流出の境界条件そのものの修正)と合わせて扱う。

## 計測

時間のかかる計測(トポロジー最適化 4 問題、形状最適化の経路Aの勾配チェック)は、環境変数
`LBM43_FULL=1` のときだけ流す。結果は「結論」に書いた。

````julia
if !@isdefined(LBM43_NO_AUTORUN)
    println("# 1. 再現(181×51、TRT、放物型から)。相対変化")
    let c = channel()
        print_history(history(c.sim; nsteps = 30_000, every = 6000))
        println("\n# 2. 2ステップ周期の成分の場所(上の続き)")
        locate(oscillation(c.sim))
    end

    println("\n# 3. 条件を替えたとき(2 万ステップ後)")
    for (name, kw) in [("TRT(基準)", (;)), ("BGK", (; collision = ν -> BGK(; ν))),
                       ("Regularized", (; collision = ν -> Regularized(; ν))),
                       ("TRT EsotericPull", (; streaming = EsotericPull())), ("TRT Float32", (; T = Float32)),
                       ("TRT R = 3", (; R = 3.0)), ("TRT R = 12", (; R = 12.0)), ("TRT Re = 5", (; Re = 5.0)),
                       ("TRT Re = 50", (; Re = 50.0)), ("TRT 円柱", (; body = true)), ("TRT 静止から", (; init = :rest))]
        c = channel(; kw...)
        r = history(c.sim; nsteps = 20_000, every = 5000)[end]
        δ = oscillation(c.sim)
        col = [maximum(abs, δ[i, :, :]) for i in 1:c.nx]
        @printf("%-18s nx = %3d τ = %.3f  1ステップ %.2e  2ステップ %.2e  端から1列目/端 %.2f\n", name, c.nx,
                3c.ν + 0.5, r.one, r.two, col[end-1] / col[end])
    end

    println("\n# 4. 固有値 -1 に最も近い固有値(21×10、ν = 0.03、umax = 0.075)")
    for (name, op) in (("BGK", ν -> BGK(; ν)), ("TRT", ν -> TRT(; ν)), ("TRT Λ = 1/4", ν -> TRT(; ν, Λ = 1 / 4)),
                       ("Regularized", ν -> Regularized(; ν)), ("RecursiveRegularized", ν -> RecursiveRegularized(; ν)))
        λ = nearest_minus_one(; collision = op)
        @printf("%-21s λ = %.12f  1-|λ| = %.2e\n", name, real(λ), 1 - abs(λ))
    end
    println("TRT、流速と粘性を替える")
    for umax in (0.0, 0.0375, 0.075, 0.15), ν in (0.01, 0.03, 0.1)
        λ = nearest_minus_one(; umax, ν)
        @printf("umax = %.4f ν = %.2f (U/ν = %5.2f)  λ = %.12f  1-|λ| = %.2e\n", umax, ν, umax / ν, real(λ), 1 - abs(λ))
    end
    let s = channel(; H = 8, length = 20 / 12, ν = 0.03)
        settle!(s.sim)
        J, idx, _ = jacobian(s.sim)
        modes, _ = minus_one_modes(J, idx, s.nx; k = 1)
        println("固有ベクトルの列ごとの大きさ(流入 → 流出): ", join((@sprintf("%.1e", x) for x in modes[1].col), " "))
    end

    println("\n# 5. 流出の扱いを替える(ホスト側、TRT、21×10)")
    host_report()
    let a = host_modes(; variant = :regularized), b = host_modes(; variant = :filtered),
        n = host_modes(; variant = :neem)
        sc = maximum(abs, a.f)
        @printf("定常解の差(相対): filtered %.1e、neem %.1e\n", maximum(abs, b.f .- a.f) / sc, maximum(abs, n.f .- a.f) / sc)
    end

    println("\n# 6. steady_state! の修正の前後(tol = 1e-10、上限 20 万ステップ)")
    for (name, kw) in (("放物型から", (;)), ("円柱", (; body = true)), ("静止から", (; init = :rest)),
                       ("BGK", (; collision = ν -> BGK(; ν))), ("R = 3", (; R = 3.0)))
        r = before_after(; kw...)
        @printf("%-10s 修正前 %6d ステップ 残差 %.1e | 修正後 %6d ステップ 残差 %.1e | 修正前の2ステップ平均との差 %.1e\n",
                name, r.old.steps, r.old.residual, r.new.steps, r.new.residual, r.diff)
    end

    println("\n# 7. 円柱の抗力(修正前の2ステップの平均と、修正後)")
    for init in (:profile, :rest)
        a = channel(; body = true, init)
        steady_state_old!(a.sim; tol = 1e-10, maxsteps = 120_000)
        body = issolid(a.sim) .& [j != 1 && j != a.ny for i in 1:a.nx, j in 1:a.ny]
        F1 = wall_force(a.sim, body)[1]
        step!(a.sim)
        F2 = wall_force(a.sim, body)[1]
        b = channel(; body = true, init)
        steady_state!(b.sim; tol = 1e-10, maxsteps = 120_000)
        Fb = wall_force(b.sim, body)[1]
        @printf("%-8s 修正前 %.8e / %.8e、修正後 %.8e、相対差 %.1e\n", init, F1, F2, Fb, abs((F1 + F2) / 2 - Fb) / Fb)
    end

    if get(ENV, "LBM43_FULL", "0") == "1"
        println("\n# 8. トポロジー最適化(20 の設定)")
        for (name, mk, volume) in (("pipe bend ν = 0.1", () -> Topo.pipe_bend(100; q = 0.01), 0.25),
                                   ("pipe bend Re 33", () -> Topo.pipe_bend(100; q = 0.01, ν = 0.02, U = 0.05), 0.25),
                                   ("double pipe 正方形", () -> Topo.double_pipe(100, 100; q = 0.01), 1 / 3),
                                   ("double pipe 横長", () -> Topo.double_pipe(150, 100; q = 0.01), 1 / 3))
            r = topology_counts(mk(); volume)
            @printf("%-20s 順方向 %d、随伴 %d、両方 %d(80 回中)、最後の値 %.4e、計算し直した値 %.4e\n", name, r.fwd,
                    r.adj, r.both, r.last, r.final)
        end
        println("\n# 9. 形状最適化の経路A(22 の `steady!` を steady_state! に置き換える)")
        @eval Shape steady!(sim; tol = 1e-10, maxsteps = 400_000) = steady_state!(sim; tol, maxsteps, check = 200)
        chk, J, g, r, t = Shape.steady_porous_check(Shape.channel(); steps = [1e-3, 1e-4, 1e-5])
        @printf("抗力 %.6e、随伴の残差 %.1e、順方向の残差 %.1e\n", J, r.residual, r.forward_residual)
        show(stdout, MIME"text/plain"(), chk)
        println()
    end
end
````

````
┌ Warning: Assignment to `r` in soft scope is ambiguous because a global variable by the same name exists: `r` will be treated as a new local. Disambiguate by using `local r` to suppress this warning or `global r` to assign to the existing global variable.
└ @ ~/dev/julia/LatticeBoltzmann.jl/.claude/worktrees/agent-aa1504852de04e348/notebooks/43_steady_open_boundary.md:16
┌ Warning: Assignment to `r` in soft scope is ambiguous because a global variable by the same name exists: `r` will be treated as a new local. Disambiguate by using `local r` to suppress this warning or `global r` to assign to the existing global variable.
└ @ ~/dev/julia/LatticeBoltzmann.jl/.claude/worktrees/agent-aa1504852de04e348/notebooks/43_steady_open_boundary.md:52
┌ Warning: Assignment to `r` in soft scope is ambiguous because a global variable by the same name exists: `r` will be treated as a new local. Disambiguate by using `local r` to suppress this warning or `global r` to assign to the existing global variable.
└ @ ~/dev/julia/LatticeBoltzmann.jl/.claude/worktrees/agent-aa1504852de04e348/notebooks/43_steady_open_boundary.md:77
# 1. 再現(181×51、TRT、放物型から)。相対変化
   steps    1ステップ    2ステップ
    6000    2.884e-04    8.938e-05
   12000    3.119e-04    3.883e-05
   18000    3.148e-04    8.125e-06
   24000    3.121e-04    1.413e-06
   30000    3.130e-04    3.487e-07

# 2. 2ステップ周期の成分の場所(上の続き)
最大 4.290e-06。列ごとの最大(流出の端から):
  i = 181 (端から 0): 4.290e-06
  i = 180 (端から 1): 1.653e-06
  i = 179 (端から 2): 9.764e-07
  i = 178 (端から 3): 7.511e-07
  i = 177 (端から 4): 5.999e-07
  i = 176 (端から 5): 4.722e-07
  i = 175 (端から 6): 3.674e-07
  i = 174 (端から 7): 2.837e-07
  流入側 i = 1..3: 2.255e-09 2.257e-09 2.260e-09、中央 i = 90: 2.199e-09

# 3. 条件を替えたとき(2 万ステップ後)
TRT(基準)          nx = 181 τ = 0.590  1ステップ 3.11e-04  2ステップ 4.25e-06  端から1列目/端 0.38
BGK                nx = 181 τ = 0.590  1ステップ 1.01e-04  2ステップ 4.59e-06  端から1列目/端 0.36
Regularized        nx = 181 τ = 0.590  1ステップ 2.08e-04  2ステップ 4.52e-06  端から1列目/端 0.37
TRT EsotericPull   nx = 181 τ = 0.590  1ステップ 2.14e-04  2ステップ 3.51e-06  端から1列目/端 0.46
TRT Float32        nx = 181 τ = 0.590  1ステップ 3.14e-04  2ステップ 4.85e-06  端から1列目/端 0.37
TRT R = 3          nx =  91 τ = 0.545  1ステップ 3.30e-03  2ステップ 1.74e-07  端から1列目/端 0.47
TRT R = 12         nx = 361 τ = 0.680  1ステップ 3.03e-05  2ステップ 2.62e-05  端から1列目/端 0.35
TRT Re = 5         nx = 181 τ = 0.860  1ステップ 2.74e-05  2ステップ 1.59e-07  端から1列目/端 0.65
TRT Re = 50        nx = 181 τ = 0.536  1ステップ 1.13e-03  2ステップ 8.41e-06  端から1列目/端 0.52
TRT 円柱           nx = 181 τ = 0.590  1ステップ 2.66e-02  2ステップ 6.00e-06  端から1列目/端 0.38
TRT 静止から       nx = 181 τ = 0.590  1ステップ 3.52e-01  2ステップ 7.20e-05  端から1列目/端 0.39

# 4. 固有値 -1 に最も近い固有値(21×10、ν = 0.03、umax = 0.075)
BGK                   λ = -0.999999990379  1-|λ| = 9.62e-09
TRT                   λ = -0.999999986350  1-|λ| = 1.36e-08
TRT Λ = 1/4           λ = -0.999999983744  1-|λ| = 1.63e-08
Regularized           λ = -0.999999977358  1-|λ| = 2.26e-08
RecursiveRegularized  λ = -0.999999979667  1-|λ| = 2.03e-08
TRT、流速と粘性を替える
umax = 0.0000 ν = 0.01 (U/ν =  0.00)  λ = -0.999784992007  1-|λ| = 2.15e-04
umax = 0.0000 ν = 0.03 (U/ν =  0.00)  λ = -0.999356234725  1-|λ| = 6.44e-04
umax = 0.0000 ν = 0.10 (U/ν =  0.00)  λ = -0.997862793397  1-|λ| = 2.14e-03
umax = 0.0375 ν = 0.01 (U/ν =  3.75)  λ = -0.999999999919  1-|λ| = 8.10e-11
umax = 0.0375 ν = 0.03 (U/ν =  1.25)  λ = -0.999998373765  1-|λ| = 1.63e-06
umax = 0.0375 ν = 0.10 (U/ν =  0.37)  λ = -0.999539818887  1-|λ| = 4.60e-04
umax = 0.0750 ν = 0.01 (U/ν =  7.50)  λ = -0.999999998925  1-|λ| = 1.07e-09
umax = 0.0750 ν = 0.03 (U/ν =  2.50)  λ = -0.999999986350  1-|λ| = 1.36e-08
umax = 0.0750 ν = 0.10 (U/ν =  0.75)  λ = -0.999943324490  1-|λ| = 5.67e-05
umax = 0.1500 ν = 0.01 (U/ν = 15.00)  λ = -0.999932571152  1-|λ| = 6.74e-05
umax = 0.1500 ν = 0.03 (U/ν =  5.00)  λ = -0.999999999946  1-|λ| = 5.42e-11
umax = 0.1500 ν = 0.10 (U/ν =  1.50)  λ = -0.999998804321  1-|λ| = 1.20e-06
固有ベクトルの列ごとの大きさ(流入 → 流出): 1.2e-07 4.6e-07 1.2e-06 2.8e-06 6.0e-06 1.3e-05 2.7e-05 5.6e-05 1.2e-04 2.5e-04 5.1e-04 1.1e-03 2.3e-03 4.7e-03 1.0e-02 2.1e-02 4.4e-02 9.0e-02 1.8e-01 3.6e-01 1.0e+00

# 5. 流出の扱いを替える(ホスト側、TRT、21×10)
流出の扱い                 残差        -1 に最も近い λ        1-|λ|   max|λ|≠1
regularized            2.14e-12 -0.9999999864+0.0e+00i     1.36e-08   1.000000
zouhe                  2.58e-12 -0.9999999891+0.0e+00i     1.09e-08   1.000000
equilibrium            1.22e-12 -0.9999999873+0.0e+00i     1.27e-08   1.000000
neem                   3.47e-17 -0.9790290190+0.0e+00i     2.10e-02   0.995284
neighbor_velocity           NaN           NaN+0.0e+00i          NaN        NaN
filtered               4.42e-17 -0.9796967462-1.2e-03i     2.03e-02   0.995838
定常解の差(相対): filtered 4.7e-10、neem 2.5e-02

# 6. steady_state! の修正の前後(tol = 1e-10、上限 20 万ステップ)
放物型から 修正前 200000 ステップ 残差 3.1e-04 | 修正後  64600 ステップ 残差 9.9e-11 | 修正前の2ステップ平均との差 3.3e-08
円柱       修正前 200000 ステップ 残差 2.7e-02 | 修正後  65300 ステップ 残差 9.5e-11 | 修正前の2ステップ平均との差 7.3e-05
静止から   修正前 200000 ステップ 残差 3.5e-01 | 修正後  80800 ステップ 残差 9.0e-11 | 修正前の2ステップ平均との差 1.3e-02
BGK        修正前 200000 ステップ 残差 1.0e-04 | 修正後  64800 ステップ 残差 9.3e-11 | 修正前の2ステップ平均との差 3.9e-08
R = 3      修正前 200000 ステップ 残差 3.3e-03 | 修正後  34300 ステップ 残差 9.7e-11 | 修正前の2ステップ平均との差 1.1e-06

# 7. 円柱の抗力(修正前の2ステップの平均と、修正後)
profile  修正前 8.54747862e-02 / 8.54747862e-02、修正後 8.54746317e-02、相対差 1.8e-06
rest     修正前 8.54854388e-02 / 8.54854388e-02、修正後 8.54746301e-02、相対差 1.3e-04

````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

