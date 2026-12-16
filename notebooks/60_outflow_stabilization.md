```@meta
EditURL = "../scripts/60_outflow_stabilization.jl"
```

# 流出(密度境界)の安定化(issue #63)

速度流入・密度流出の流路は、緩和時間 τ が 1/2 に近いと流出の境界に張り付いたモードが育って発散する
(`14_open_boundary_stability.jl`)。今はスポンジ層(#36)と構築時の警告で避けている。
`43_steady_open_boundary.jl` では、流出の節点の法線速度を

- 自分の節点の1ステップ前の速度と平均する(時間フィルタ)
- 内側の隣の節点から取る(非平衡外挿)

と、固有値 -1 に近いモードが |λ| ≈ 0.98 まで減衰することが分かった。ここでは、これらが低 τ の
発散(成長するモード)も止めるかを調べ、`Simulation` の `outflow` に選択肢として入れる。

1. ホスト側の参照実装で、流出の扱いの変種を比べる(一様流の帯の成長率、流路、定常解)
2. パッケージに入れた方式(`AveragedOutflow`、`ExtrapolatedOutflow`)で、カーネルの照合、
   安定限界、issue の表の流路、定常の Poiseuille 流、円柱(Re = 100、N = 10 と N = 20)
3. 線形安定性(1ステップの写像の固有値)

## 結論

1. **仕組み**: 既定の流出(regularized)では、1ステップの写像に、流出の節点に張り付いた実で負の固有値
   λ₋ がある。U/ν が小さいと λ₋ ≈ -1(43 の「-1 のモード」)で、U/ν が上がると -1 を下回り
   (BGK で U/ν = 10、15、22 に -1.010、-1.030、-1.058。Regularized は -1.038、-1.075、-1.123)、
   1ステップごとに符号を変えながら育つ。帯の成長率(14 の表)は ln|λ₋| と一致する。14 で見た
   「流出に張り付いて育つモード」は、この固有値のモードである(どの経路で帰還がかかるかまでは
   調べていない)。
2. **入れた選択肢**(`outflow`、既定は `RegularizedOutflow()` で、生成されるコードも変わらない):
   - `AveragedOutflow()`: 質量の関係で求めた法線速度 u_m と、自分の節点の1ステップ前の速度
     u^{n-1} を平均する: u^n = (u_m + (u^{n-1}·n) n)/2。λ₋ を -0.99 付近に戻す。定常解は既定と
     一致する(Poiseuille で 3e-11)。ただし Regularized では U/ν = 15 で λ₋ が再び -1 を下回り
     (-1.008)、BGK も U/ν = 22 で別のモードが育つ。この平均は 43 で見つけたもので、対応する文献は
     見つけていない。
   - `ExtrapolatedOutflow()`: 非平衡外挿(Guo, Zheng & Shi, Chin. Phys. 11, 366 (2002) の考え方:
     境界節点の分布を平衡部分と非平衡部分に分け、非平衡部分を隣の流体節点から1次外挿する)。平衡部分は
     与えた密度と、内側の隣の節点の速度で作る(速度を隣から取るのはこのパッケージの選択。論文の本文は
     入手できず、要旨と二次資料でしか照合していない)。λ₋ は -0.98 程度で、測った範囲(U/ν ≤ 45)では
     どの演算子でも流出では育たない(TRT の Λ = 1/24 では流入側の層の後ろのモードが U/ν = 22 で育つ)。定常解は流出の近くで変わる(Poiseuille で流出の節点の速度が既定と umax の
     1e-3 違い、10 列内側で 3e-5。流出の節点の質量流量は内部と 2e-4 違う)。
   - どちらも `TwoGrid` だけ(読む値を `EsotericPull` は同じステップ中に上書きする)。随伴と
     `DistributedSimulation` にも入れていない(どちらも ArgumentError)。
3. **issue の表の流路**(221×43、τ = 0.512、U/ν = 15、円柱なし、3 万ステップ):

   | 演算子 | 既定 | AveragedOutflow | ExtrapolatedOutflow |
   |---|---|---|---|
   | BGK | 3600 で発散 | 安定 | 安定 |
   | TRT (Λ = 3/16) | 1400 で発散 | 1400 で発散 | 1400 で発散 |
   | TRT + 流入側の層 | 安定 | 安定 | 安定 |
   | Regularized | 600 で発散 | 育って飽和(ずれ 0.11) | 安定 |
   | RecursiveRegularized | 600 で発散 | 安定 | 安定 |

   TRT の発散は流入側(速度境界、限界 10〜14)で、流出の選択肢では変わらない(#63 の別の項目)。
   流入側にだけ層を置けば、既定の流出でも走る(TRT の流出の限界は 18〜22)。
4. **円柱**(Re = 100、流出の層なし、60 周期): N = 10 は既定ではどれも発散するが、選択肢を使うと
   BGK・Regularized・RecursiveRegularized が完走する(TRT は流入側に層が要る)。値は N = 20
   (C_Dmax 3.2741、C_Lmax 0.9399、St 0.3015)からかなり離れる(C_Dmax 3.10〜3.66、C_Lmax 0.66〜0.90、
   St 0.294〜0.306。Regularized + `AveragedOutflow` の 3.655 は、流路で育って飽和したモードを含むとみる)。14 でスポンジ層を使ったときと同じく、直径 10 格子では解像が足りない。
   N = 20 では、`AveragedOutflow` は既定と同じ値、`ExtrapolatedOutflow` は C_Dmax が 3.2801(+0.2%)、
   C_Lmax が 0.9416、St が 0.3014。
5. **選び方**: 発散を止めるなら `ExtrapolatedOutflow`。定常解をまったく変えたくない、または
   `steady_state!` の収束を速めたい(-1 のモードを減衰させる)だけなら `AveragedOutflow`
   (BGK・TRT・RecursiveRegularized で、U/ν が上の限界の内側のとき)。
6. **気づいたこと**: ホスト側の参照実装で、衝突の呼び出しを節点の種類ごとの枝に分けて書くと、
   Julia 1.12.5 の -O2 では速度流入の節点の結果が誤った(`--check-bounds=yes` と `-O1` では正しい)。
   パッケージのカーネルは `open_boundary` と衝突を1か所で呼ぶ形なので該当せず、カーネルと参照実装は
   3つの選択肢とも 300 ステップで完全に一致する。原因は調べていない。

````julia
using LatticeBoltzmann
using Printf
using LinearAlgebra
using LatticeBoltzmann: pull, open_boundary, collide, moments, equilibrium, node_velocity, node_kind,
                        node_normal, normal_components, stress_projection, velocities, opposite, SVector,
                        FLUID, SOLID, VELOCITY_BC, DENSITY_BC, sdot, tuplesum, local_collision

const OPERATORS = (("BGK", ν -> BGK(ν = ν)), ("TRT Λ = 3/16", ν -> TRT(ν = ν)),
                   ("Regularized", ν -> Regularized(ν = ν)),
                   ("RecursiveRegularized", ν -> RecursiveRegularized(ν = ν)))

quietly(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())
````

````
Precompiling packages...
   5441.7 ms  ✓ LatticeBoltzmann
  1 dependency successfully precompiled in 6 seconds. 82 already precompiled.

````

## 流路と、壁のない帯

14 と同じ。流路は 08 の N = 10 と同じ寸法(221×43)で円柱なし、初期場は定常解(放物線と圧力勾配)。
帯は y 方向に周期的な一様流。

````julia
function channel_setup(; nx = 221, H = 41, umax = 0.06, ν = 0.004, collision = BGK(ν = ν), T = Float64,
                       kwargs...)
    ny = H + 2
    wall(i, j) = j == 1 || j == ny
    profile(i, j) = (4umax * (j - 1.5) * (H - (j - 1.5)) / H^2, 0.0)
    density(i, j) = 1 + 3 * 8ν * umax / H^2 * (nx - i)
    vbc(i, j) = !wall(i, j) && i == 1 ? profile(i, j) : nothing
    ρbc(i, j) = !wall(i, j) && i == nx ? density(i, j) : nothing
    sim = quietly(() -> Simulation(D2Q9(), (nx, ny); collision, T, solid = wall, velocity_bc = vbc,
                                   density_bc = ρbc, velocity = profile, density, kwargs...))
    exact = [wall(i, j) ? 0.0 : profile(i, j)[1] for i in 1:nx, j in 1:ny]
    return (; sim, exact)
end

function strip_setup(; U = 0.06, τ = 0.512, nx = 48, ny = 8, T = Float64, collision = BGK(τ = τ), kwargs...)
    vbc(i, j) = i == 1 ? (U, 0.0) : nothing
    ρbc(i, j) = i == nx ? 1.0 : nothing
    sim = quietly(() -> Simulation(D2Q9(), (nx, ny); collision, T, velocity_bc = vbc, density_bc = ρbc,
                                   velocity = (i, j) -> (U, 0.0), kwargs...))
    return (; sim, exact = fill(U, nx, ny))
end
````

````
strip_setup (generic function with 1 method)
````

再現できる乱れ(線形合同法)

````julia
function perturb!(f, amplitude)
    x = UInt32(1)
    for k in eachindex(f)
        x = x * 0x0019660d + 0x3c6ef35f
        f[k] += amplitude * (x / typemax(UInt32) - 0.5)
    end
    return f
end

growth(devs, every) = (k1 = max(1, length(devs) ÷ 2); k2 = length(devs);
                       k2 > k1 ? log(devs[k2] / devs[k1]) / ((k2 - k1) * every) : NaN)
````

````
growth (generic function with 1 method)
````

## 1. ホスト側の参照実装

流出(密度境界)の節点の扱いだけを差し替えた1ステップを、ホスト側の素朴なループで書く。流体節点と
速度流入はパッケージの `pull`・`open_boundary`・`collide` をそのまま使う。`f` は衝突後の分布
(重みを引いた形)で、ステップの初めに上流から引く。

変種(`variant`)

- `:regularized`: パッケージの既定(Latt & Chopard の regularized 境界条件)
- `(:filtered, α)`: 質量の関係で求めた法線速度 `u_m` と、自分の節点の1ステップ前の法線速度 `u_old`
  を混ぜる: `u = (1 - α) u_m + α u_old`。そのあとの作り直し(非平衡部分の bounce-back、応力、
  regularized の再構成)は既定と同じ。`α = 1/2` が 43 の `:filtered`
- `:neem`: 非平衡外挿。速度と非平衡部分を内側の隣の節点(同じステップの、衝突前の分布)から取り、
  密度だけ与えた値にする
- `:equilibrium`: 応力を捨てて平衡分布だけ(14 で止まった変種、参考)

````julia
const F0 = zero(SVector{2,Float64})

function outlet_state(variant, f, fl, flags, ρ, u, lat, I)
    t = flags[I]
    c = velocities(lat)
    n = SVector{2,Float64}(c[node_normal(t)])
    δρb = ρ[I] - 1
    if variant === :regularized || variant === :equilibrium
        return open_boundary(fl, t, F0, δρb, lat)
    elseif variant isa Tuple && first(variant) === :filtered
        α = variant[2]
        _, _, vm = open_boundary(fl, t, F0, δρb, lat)
        _, vold = moments(ntuple(q -> f[I, q], 9), lat, F0)
        v = ((1 - α) * sdot(vm, n) + α * sdot(vold, n)) * n
        return rebuild(fl, t, δρb, v, lat)
    elseif variant === :neq_only || (variant isa Tuple && first(variant) === :filtered_neq)
        # 速度は質量の関係(と時間フィルタ)、非平衡部分だけ内側の隣から
        _, _, vm = open_boundary(fl, t, F0, δρb, lat)
        α = variant isa Tuple ? variant[2] : 0.0
        _, vold = moments(ntuple(q -> f[I, q], 9), lat, F0)
        v = ((1 - α) * sdot(vm, n) + α * sdot(vold, n)) * n
        J = I + CartesianIndex(Tuple(c[node_normal(t)]))
        gl = pull(f, flags, u, lat, J)
        δρn, vn = moments(gl, lat, F0)
        return equilibrium(δρb, v, lat) .+ (gl .- equilibrium(δρn, vn, lat)), δρb, v
    elseif variant === :neem
        J = I + CartesianIndex(Tuple(c[node_normal(t)]))
        gl = pull(f, flags, u, lat, J)
        δρn, vn = moments(gl, lat, F0)
        fneq = gl .- equilibrium(δρn, vn, lat)
        return equilibrium(δρb, vn, lat) .+ fneq, δρb, vn
    end
    error("unknown variant $variant")
end
````

````
outlet_state (generic function with 1 method)
````

regularized の作り直しを、与えた速度 `v` で行う(`open_boundary` の 2、3 と同じ)

````julia
function rebuild(fl, t, δρ, v, lat)
    c = velocities(lat)
    cn = normal_components(c, node_normal(t))
    feq = equilibrium(δρ, v, lat)
    fneq = ntuple(q -> cn[q] > 0 ? fl[opposite(q)] - feq[opposite(q)] : fl[q] - feq[q], 9)
    Π = ntuple(a -> sum(ntuple(q -> (fneq[q] * c[q][a]) * SVector{2,Float64}(c[q]), 9)), 2)
    return ntuple(q -> feq[q] + stress_projection(Π, lat, q), 9), δρ, v
end
````

````
rebuild (generic function with 1 method)
````

節点の状態(衝突に渡す分布、密度、速度)を1つの関数で決め、衝突は1か所で呼ぶ(パッケージの
`node_state` と同じ形)。衝突の呼び出しを節点の種類ごとの枝に分けて書くと、Julia 1.12.5 の -O2 では
速度流入の節点の結果が誤った(`--check-bounds=yes` や `-O1` では正しい。原因は調べていない)。

````julia
function host_state(variant, f, fl, flags, ρ, u, lat, I)
    t = flags[I]
    t == FLUID && return (fl, moments(fl, lat, F0)...)
    if node_kind(t) == VELOCITY_BC
        variant === :neem_both || return open_boundary(fl, t, node_velocity(u, I, Float64), ρ[I] - 1, lat)
        # 速度流入にも非平衡外挿: 速度は与えた値、密度と非平衡部分は内側の隣から
        J = I + CartesianIndex(Tuple(velocities(lat)[node_normal(t)]))
        gl = pull(f, flags, u, lat, J)
        δρn, vn = moments(gl, lat, F0)
        ub = node_velocity(u, I, Float64)
        return equilibrium(δρn, ub, lat) .+ (gl .- equilibrium(δρn, vn, lat)), δρn, ub
    end
    return outlet_state(variant === :neem_both ? :neem : variant, f, fl, flags, ρ, u, lat, I)
end

function host_step!(fnew, f, flags, ρ, u, lat, opall, variant)
    for I in CartesianIndices(flags)
        t = flags[I]
        t == SOLID && continue
        op = local_collision(opall, I)
        g, δρ, v = host_state(variant, f, pull(f, flags, u, lat, I), flags, ρ, u, lat, I)
        fo = collide(op, g, δρ, v, lat, F0)
        if variant === :equilibrium && node_kind(t) == DENSITY_BC
            fo = equilibrium(δρ, v, lat)
        end
        for q in 1:9
            fnew[I, q] = fo[q]
        end
    end
    return nothing
end

function host_velocity(f, flags)
    ux, uy = zeros(size(flags)), zeros(size(flags))
    for I in CartesianIndices(flags)
        flags[I] == SOLID && continue
        _, v = moments(ntuple(q -> f[I, q], 9), D2Q9(), F0)
        ux[I], uy[I] = v
    end
    return ux, uy
end
````

````
host_velocity (generic function with 1 method)
````

乱れを入れて進め、定常解からのずれの最大値の成長率(1ステップあたりの対数)を後半の区間から求める。
流路では、ずれが `blowup` を超えたら発散とみなし、そのステップを返す。

````julia
function host_run(s; variant, nsteps = 4000, every = 10, amplitude = 1e-9, blowup = 1e-3)
    sim = s.sim
    flags, ρ, u = Array(sim.flags), Array(sim.ρ), Array(sim.u)
    f = perturb!(Array(sim.f)[axes(flags)..., :], amplitude)
    fnew = copy(f)
    devs = Float64[]
    at = CartesianIndex(0, 0)
    died = nothing
    for n in 1:nsteps
        host_step!(fnew, f, flags, ρ, u, sim.lattice, sim.collision, variant)
        f, fnew = fnew, f
        n % every == 0 || continue
        ux, uy = host_velocity(f, flags)
        d, at_now = findmax(abs.(ux .- s.exact) .+ abs.(uy))
        if !(d < blowup && isfinite(d))
            died = n
            break
        end
        at = at_now
        push!(devs, d)
    end
    return (; rate = growth(devs, every), at, died, last = isempty(devs) ? NaN : devs[end], f)
end

const VARIANTS = (:regularized, (:filtered, 0.5), (:filtered, 0.75), (:filtered, 0.9), :neem, :equilibrium)
label(v) = v isa Tuple ? @sprintf("%s α = %.2f", v[1], v[2]) : string(v)

function host_strip_report(; ratios = (5, 10, 15, 22, 30), τ = 0.512)
    ν = (τ - 0.5) / 3
    println("一様流の帯 48×8(τ = $(τ))。流出の扱いごとの成長率(/ステップ)。列は U/ν。正なら成長する")
    @printf("%-22s %-20s", "演算子", "流出")
    foreach(r -> @printf("%9d", r), ratios)
    println()
    for (name, make) in OPERATORS, v in VARIANTS
        @printf("%-22s %-20s", name, label(v))
        for ratio in ratios
            U = ratio * ν
            # 流入側の不安定(TRT)を除くため、流入のすぐ内側に短い層を置く
            front = (i, j) -> 1 + (max(1, ratio / 3) - 1) * clamp((9 - i) / 8, 0, 1)^2
            r = host_run(strip_setup(; U, τ, collision = make(ν), sponge = front); variant = v, nsteps = 3000)
            @printf("%+9.4f", r.rate)
        end
        println()
    end
end
````

````
host_strip_report (generic function with 1 method)
````

流路(issue の表の条件、円柱なし)。初期場は定常解で、乱れは入れない。ずれが 0.3 を超えたら発散。

````julia
function host_channel_report(; nsteps = 30_000, variants = (:regularized, (:filtered, 0.5), :neem))
    println("流路 221×43、umax = 0.06、τ = 0.512(U/ν = 15)、円柱なし、ホスト側の参照実装")
    for (name, make) in OPERATORS, v in variants
        r = host_run(channel_setup(; collision = make(0.004)); variant = v, nsteps, every = 100, blowup = 0.3,
                     amplitude = 0.0)
        @printf("%-22s %-20s %s\n", name, label(v),
                r.died === nothing ? @sprintf("%d ステップ完走(放物線からのずれの最大 %.1e)", nsteps, r.last) :
                @sprintf("%d ステップまでに発散", r.died))
    end
end
````

````
host_channel_report (generic function with 1 method)
````

定常の Poiseuille 流。小さな流路を定常まで進め、変種ごとの速度場と密度場を比べる。
初期場は流入と同じ放物線(静止から始めると、既定の流出では固有値 -1 に近いモードが残って定常に
ならない。43 を参照)。最後に2ステップ平均で -1 のモードを落とす。

````julia
function host_steady(; variant, nx = 41, H = 19, umax = 0.05, ν = 0.05, collision = TRT(ν = ν), nsteps = 40_000)
    ny = H + 2
    wall(i, j) = j == 1 || j == ny
    profile(j) = 4umax * (j - 1.5) * (H - (j - 1.5)) / H^2
    vbc(i, j) = !wall(i, j) && i == 1 ? (profile(j), 0.0) : nothing
    ρbc(i, j) = !wall(i, j) && i == nx ? 1.0 : nothing
    sim = quietly(() -> Simulation(D2Q9(), (nx, ny); collision, T = Float64, solid = wall, velocity_bc = vbc,
                                   density_bc = ρbc, velocity = (i, j) -> wall(i, j) ? (0.0, 0.0) : (profile(j), 0.0)))
    flags, ρ, u = Array(sim.flags), Array(sim.ρ), Array(sim.u)
    f = Array(sim.f)[axes(flags)..., :]
    fnew = copy(f)
    for _ in 1:nsteps
        host_step!(fnew, f, flags, ρ, u, sim.lattice, sim.collision, variant)
        f, fnew = fnew, f
    end
    host_step!(fnew, f, flags, ρ, u, sim.lattice, sim.collision, variant)
    res = maximum(abs, fnew .- f)
    f = (f .+ fnew) ./ 2
    ux, uy = host_velocity(f, flags)
    dens = [flags[I] == SOLID ? 1.0 : 1 + sum(f[I, :]) for I in CartesianIndices(flags)]
    exact = [wall(i, j) ? 0.0 : profile(j) for i in 1:nx, j in 1:ny]
    return (; ux, uy, dens, exact, res, f)
end

function host_steady_report(; kwargs...)
    base = host_steady(; variant = :regularized, kwargs...)
    println("定常の Poiseuille 流 41×21、TRT ν = 0.05、放物線から 4 万ステップ")
    @printf("%-20s %10s %14s %16s %16s\n", "流出", "残差", "放物線との差", "既定との速度の差", "既定との密度の差")
    for v in (:regularized, (:filtered, 0.5), :neem, :neem_both)
        r = host_steady(; variant = v, kwargs...)
        @printf("%-20s %10.1e %14.1e %16.1e %16.1e  最大のずれ %s\n", label(v), r.res, maximum(abs, r.ux .- r.exact) / 0.05,
                max(maximum(abs, r.ux .- base.ux), maximum(abs, r.uy .- base.uy)) / 0.05,
                maximum(abs, r.dens .- base.dens), Tuple(argmax(abs.(r.ux .- r.exact))))
    end
end
````

````
host_steady_report (generic function with 1 method)
````

## 2. パッケージに入れた方式

`Simulation` の `outflow` で選ぶ。

- `RegularizedOutflow()`(既定): 上の `:regularized`
- `AveragedOutflow()`: 上の `(:filtered, 0.5)`。法線速度を1ステップ前の速度と平均する
- `ExtrapolatedOutflow()`: 上の `:neem`。非平衡外挿

まず、パッケージのカーネルがホスト側の参照実装と一致することを確かめる(-O2 のセッションで。
1節の注のとおり、ホスト側では枝の分け方で結果が誤ったことがあるので、カーネルも突き合わせる)。
補間 bounce-back の経路(`shape` を与えたとき)は、何とも交わらない形を与えて、壁がすべて
halfway になった計算を `OpenBoundaries` の経路と比べる。

````julia
const OUTFLOWS = ((:regularized, RegularizedOutflow()), ((:filtered, 0.5), AveragedOutflow()),
                  (:neem, ExtrapolatedOutflow()))

function kernel_check(; nsteps = 300)
    println("カーネルとホスト側の参照実装の差(流路 221×43、BGK τ = 0.512、$(nsteps) ステップ)")
    for (variant, outflow) in OUTFLOWS
        s = channel_setup(; collision = BGK(ν = 0.004), outflow)
        sim = s.sim
        flags, ρ, u = Array(sim.flags), Array(sim.ρ), Array(sim.u)
        f = Array(sim.f)[axes(flags)..., :]
        fnew = copy(f)
        for _ in 1:nsteps
            host_step!(fnew, f, flags, ρ, u, sim.lattice, sim.collision, variant)
            f, fnew = fnew, f
        end
        step!(sim, nsteps)
        a = channel_setup(; collision = BGK(ν = 0.004), outflow, shape = Sphere((-50.0, -50.0), 1.0),
                          grid = Grid(size(sim)))
        step!(a.sim, nsteps)
        @printf("%-22s OpenBoundaries とホスト %.1e、補間の経路と OpenBoundaries %.1e\n", nameof(typeof(outflow)),
                maximum(abs, Array(sim.f)[axes(flags)..., :] .- f),
                maximum(abs, Array(a.sim.f)[axes(flags)..., :] .- Array(sim.f)[axes(flags)..., :]))
    end
end
````

````
kernel_check (generic function with 1 method)
````

### 帯の成長率(パッケージで)

14 の 4節と同じ測り方。乱れを入れた一様流の帯を進め、ずれの最大値の成長率を後半から求める。
流入側の不安定(TRT)を除くため、流入のすぐ内側に短い層を置く。U > 0.13 は測らない(-)。

````julia
function strip_growth(; nsteps = 6000, every = 20, amplitude = 1e-9, kwargs...)
    s = strip_setup(; kwargs...)
    copyto!(s.sim.f, perturb!(Array(s.sim.f), amplitude))
    devs = Float64[]
    for _ in every:every:nsteps
        step!(s.sim, every)
        u = velocity(s.sim)
        d = maximum(abs.(u[:, :, 1] .- s.exact) .+ abs.(u[:, :, 2]))
        (d < 1e-3 && isfinite(d)) || break
        push!(devs, d)
    end
    return growth(devs, every)
end

function threshold_table(; outflows = OUTFLOWS, ratios = (5, 7, 10, 15, 22, 30, 45), τs = (0.506, 0.512, 0.524))
    println("密度流出の成長率(/ステップ、一様流の帯 48×8)。列は U/ν。正なら成長する")
    @printf("%-21s %-20s %-7s", "演算子", "outflow", "τ")
    foreach(r -> @printf("%8d", r), ratios)
    println()
    for (name, make) in OPERATORS, (_, outflow) in outflows, τ in τs
        ν = (τ - 0.5) / 3
        @printf("%-21s %-20s %-7.3f", name, nameof(typeof(outflow)), τ)
        for ratio in ratios
            U = ratio * ν
            if U > 0.13
                @printf("%8s", "-")
            else
                front = (i, j) -> 1 + (max(1, ratio / 3) - 1) * clamp((9 - i) / 8, 0, 1)^2
                @printf("%+8.4f", strip_growth(; U, τ, collision = make(ν), sponge = front, outflow))
            end
        end
        println()
    end
end
````

````
threshold_table (generic function with 1 method)
````

TRT の Λ を小さくしたとき(既定の限界は 7)の `AveragedOutflow`

````julia
function threshold_table_trt(; ratios = (5, 7, 10, 15, 22, 30, 45), τ = 0.512)
    ν = (τ - 0.5) / 3
    for (_, outflow) in OUTFLOWS
        @printf("%-21s %-20s %-7.3f", "TRT Λ = 1/24", nameof(typeof(outflow)), τ)
        for ratio in ratios
            U = ratio * ν
            U > 0.13 && (@printf("%8s", "-"); continue)
            front = (i, j) -> 1 + (max(1, ratio / 3) - 1) * clamp((9 - i) / 8, 0, 1)^2
            @printf("%+8.4f", strip_growth(; U, τ, collision = TRT(; ν, Λ = 1 / 24), sponge = front, outflow))
        end
        println()
    end
end
````

````
threshold_table_trt (generic function with 1 method)
````

### issue の表の流路

221×43、umax = 0.06、τ = 0.512(U/ν = 15)、円柱なし、初期場は定常解。3 万ステップ進め、100 ステップ
ごとに放物線からのずれの最大値を見る。0.3 を超えたら発散。最後まで走っても、ずれが 1e-2 を超えて
いれば、モードが育って飽和したとみる。TRT(Λ = 3/16)は流入側の限界(10〜14)も超えているので、
流入のすぐ内側に層(8 節点、倍率 5)を置いた計算も並べる。

````julia
function run_recorded(s; nsteps = 30_000, every = 100, blowup = 0.3)
    worst = 0.0
    dev, at = 0.0, CartesianIndex(0, 0)
    for n in every:every:nsteps
        step!(s.sim, every)
        u = velocity(s.sim)
        dev, at = findmax(abs.(u[:, :, 1] .- s.exact) .+ abs.(u[:, :, 2]))
        isfinite(dev) && dev < blowup || return (; died = n, dev, at, worst)
        worst = max(worst, dev)
    end
    return (; died = nothing, dev, at, worst)
end

function describe(r, nsteps)
    r.died === nothing || return @sprintf("%5d ステップまでに発散(節点 %s)", r.died, Tuple(r.at))
    verdict = r.dev < 1e-2 ? "安定" : "育って飽和"
    return @sprintf("%s: %d ステップ完走、最後のずれの最大 %.1e(節点 %s)", verdict, nsteps, r.dev, Tuple(r.at))
end

inlet_layer(width, factor) = (i, j) -> 1 + (factor - 1) * clamp((width + 1 - i) / width, 0, 1)^2

function channel_report(; nsteps = 30_000)
    println("流路 221×43、umax = 0.06、τ = 0.512(U/ν = 15)、円柱なし")
    results = []
    for (name, make) in OPERATORS, (_, outflow) in OUTFLOWS
        r = run_recorded(channel_setup(; collision = make(0.004), outflow); nsteps)
        @printf("%-21s %-20s %s\n", name, nameof(typeof(outflow)), describe(r, nsteps))
        push!(results, (; name, outflow, r))
        if name == "TRT Λ = 3/16"
            r = run_recorded(channel_setup(; collision = make(0.004), outflow, sponge = inlet_layer(8, 5)); nsteps)
            @printf("%-21s %-20s %s\n", "  + 流入側の層", nameof(typeof(outflow)), describe(r, nsteps))
            push!(results, (; name = name * " + 流入側の層", outflow, r))
        end
    end
    return results
end
````

````
channel_report (generic function with 1 method)
````

### 定常の Poiseuille 流

41×21 の流路(TRT ν = 0.05、umax = 0.05)を `steady_state!` で定常まで進め、既定と比べる。
放物線との差は、圧縮性(密度が流れ方向に 0.7% 変わり、ρu が一定なので u も変わる)で 6e-3 程度ある。
列ごとの差と、各列の質量流量 Σ ρ u_x も見る。

````julia
function poiseuille(; outflow, nx = 41, H = 19, umax = 0.05, ν = 0.05, collision = TRT(ν = ν), init = :profile)
    ny = H + 2
    wall(i, j) = j == 1 || j == ny
    profile(j) = 4umax * (j - 1.5) * (H - (j - 1.5)) / H^2
    sim = Simulation(D2Q9(), (nx, ny); collision, T = Float64, solid = wall, outflow,
                     velocity_bc = (i, j) -> !wall(i, j) && i == 1 ? (profile(j), 0.0) : nothing,
                     density_bc = (i, j) -> !wall(i, j) && i == nx ? 1.0 : nothing,
                     velocity = (i, j) -> wall(i, j) || init == :rest ? (0.0, 0.0) : (profile(j), 0.0))
    r = steady_state!(sim; tol = 1e-12, maxsteps = 200_000)
    u, ρ = velocity(sim), density(sim)
    flux = [sum(ρ[i, 2:end-1] .* u[i, 2:end-1, 1]) for i in 1:nx]
    exact = [wall(i, j) ? 0.0 : profile(j) for i in 1:nx, j in 1:ny]
    return (; u, ρ, flux, exact, r, umax)
end

function poiseuille_report(; kwargs...)
    base = poiseuille(; outflow = RegularizedOutflow(), kwargs...)
    println("定常の Poiseuille 流 41×21、TRT ν = 0.05、umax = 0.05")
    for (_, outflow) in OUTFLOWS
        p = poiseuille(; outflow, kwargs...)
        d = [maximum(abs, p.u[i, :, :] .- base.u[i, :, :]) / p.umax for i in 1:size(p.u, 1)]
        @printf("%-20s %6d ステップ(残差 %.0e)、放物線との差 %.1e、既定との差: 全体 %.1e、流出から 0/1/2/5/10 列 %s、密度 %.1e\n",
                nameof(typeof(outflow)), p.r.steps, p.r.residual, maximum(abs, p.u[:, :, 1] .- p.exact) / p.umax,
                maximum(d), join((@sprintf("%.0e", d[end-k]) for k in (0, 1, 2, 5, 10)), "/"),
                maximum(abs, p.ρ .- base.ρ))
        @printf("%20s 質量流量: 流入の次の列 %.6f、流出の1つ手前 %.6f、流出 %.6f\n", "", p.flux[2], p.flux[end-1],
                p.flux[end])
    end
end
````

````
poiseuille_report (generic function with 1 method)
````

### 円柱(Re = 100、08 の Schäfer–Turek 2D-2)

08 の `shedding_setup` に `outflow` を足しただけの設定。N = 10(τ ≈ 0.512、流出での U/ν = 15)を、
流出の層なしで計算し、N = 20(τ ≈ 0.524)の値と比べる。TRT(Λ = 3/16)は流入側の限界も超えるので、
14 と同じく流入のすぐ内側に 0.5D の層(倍率3)を置いた計算も並べる。60 周期ぶん。

````julia
SHEDDING_REPORT = false
include(joinpath(pkgdir(LatticeBoltzmann), "scripts", "08_cylinder_vortex_shedding.jl"))

function cylinder_setup(N; Re = 100, umax = 0.06, collision = ν -> TRT(ν = ν), outflow = RegularizedOutflow(),
                        sponge = nothing, T = Float64)
    H = 41 * (N ÷ 10)
    nx, ny = 22N + 1, H + 2
    ū = 2umax / 3
    ν = ū * N / Re
    wall(i, j) = j == 1 || j == ny
    profile(j) = 4umax * (j - 1.5) * (H - (j - 1.5)) / H^2
    sim = quietly(() -> Simulation(D2Q9(), (nx, ny); collision = collision(ν), T, outflow,
                                   grid = Grid((nx, ny); origin = (-0.5, -1.0)), shape = Sphere((2.0N, 2.0N), N / 2),
                                   solid = wall, velocity = (i, j) -> (profile(j), 0.0),
                                   velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (profile(j), 0.0) : nothing,
                                   density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing,
                                   sponge = sponge === nothing ? nothing : sponge(nx, N)))
    body = [i in 1.4N:2.6N+2 && j in 1.4N:2.6N+2 for i in 1:nx, j in 1:ny] .& issolid(sim)
    return (; sim, body, ū, D = N, ν)
end

function cylinder_case(N; periods = 60, kwargs...)
    s = cylinder_setup(N; kwargs...)
    period = s.D / (0.3 * s.ū)
    every = max(1, round(Int, period / 100))
    cd, cl = Float64[], Float64[]
    for k in 1:round(Int, periods * period / every)
        step!(s.sim, every)
        F = wall_force(s.sim, s.body)
        isfinite(F[1]) && abs(F[1]) < 1 || return (; died = k * every)
        push!(cd, 2F[1] / (s.ū^2 * s.D))
        push!(cl, 2F[2] / (s.ū^2 * s.D))
    end
    return (; died = nothing, shedding_statistics((; cd, cl, every, s.ū, s.D))...)
end

function cylinder_report(; N20 = true)
    println("円柱の渦放出 Re = 100(N = 20 の既定 TRT と比べる。FEATFLOW の計算例: C_Dmax 3.2200、C_Lmax 0.9859、St 0.30188)")
    front = (nx, N) -> inlet_layer(N ÷ 2, 3)
    cases = Any[]
    N20 && append!(cases, [(20, "TRT Λ = 3/16", RegularizedOutflow(), (;)),
                           (20, "TRT Λ = 3/16", ExtrapolatedOutflow(), (;)),
                           (20, "TRT Λ = 3/16", AveragedOutflow(), (;))])
    for (name, make) in (("BGK", ν -> BGK(ν = ν)), ("Regularized", ν -> Regularized(ν = ν)),
                         ("RecursiveRegularized", ν -> RecursiveRegularized(ν = ν))),
        (_, outflow) in OUTFLOWS
        push!(cases, (10, name, outflow, (; collision = make)))
    end
    for (_, outflow) in OUTFLOWS
        push!(cases, (10, "TRT Λ = 3/16 + 流入側の層", outflow, (; sponge = front)))
    end
    results = []
    for (N, name, outflow, kw) in cases
        t = @elapsed r = cylinder_case(N; outflow, kw...)
        if r.died === nothing
            @printf("N = %2d  %-28s %-20s C_Dmax = %.4f  C_Lmax = %.4f  St = %.4f  (周期のばらつき %.1e、%.0f 秒)\n", N,
                    name, nameof(typeof(outflow)), r.cdmax, r.clmax, r.St, r.period_spread, t)
        else
            @printf("N = %2d  %-28s %-20s %d ステップまでに発散\n", N, name, nameof(typeof(outflow)), r.died)
        end
        push!(results, (; N, name, outflow, r))
    end
    return results
end
````

````
cylinder_report (generic function with 1 method)
````

## 3. 線形安定性

一様流の帯(32×8、τ = 0.512)で、1ステップの写像 f(n) → f(n+1) のヤコビ行列を中心差分で組み、
固有値を調べる(43 と同じ方法)。一様流がそのまま定常解なので、初期状態のまわりで線形化する。
実部が最も負の固有値 λ₋(1ステップごとに符号が変わるモード)と、その固有ベクトルの流出の列での
大きさ(全体の最大に対する比)、および固有値の絶対値の最大 max|λ| を出す。帯の幅は 8 にする
(幅 4 では Regularized + AveragedOutflow の成長するモードが現れなかった)。

````julia
function step_jacobian(sim; h = 1e-7)
    nx, ny = size(sim)
    f0 = copy(sim.f)
    n0 = sim.nsteps
    idx = [CartesianIndex(i, j, q) for q in 1:9 for j in 1:ny for i in 1:nx]
    function F(x)
        g = copy(f0)
        g[idx] .= x
        copyto!(sim.f, g)
        step!(sim)
        y = sim.f[idx]
        copyto!(sim.f, f0)
        sim.nsteps = n0
        return y
    end
    x0 = f0[idx]
    J = zeros(length(x0), length(x0))
    for k in eachindex(x0)
        xp = copy(x0); xp[k] += h
        xm = copy(x0); xm[k] -= h
        J[:, k] = (F(xp) .- F(xm)) ./ 2h
    end
    return J, idx
end

function eigen_report(; ratios = (5, 10, 15, 22), τ = 0.512, nx = 32, ny = 8)
    ν = (τ - 0.5) / 3
    println("一様流の帯 $(nx)×$(ny)、τ = $(τ)。λ₋ と |λ₋|、流出の列での大きさの比、max|λ|(1 を超えると成長)")
    for (name, make) in OPERATORS[[1, 3]], (_, outflow) in OUTFLOWS
        @printf("%-12s %-20s", name, nameof(typeof(outflow)))
        for ratio in ratios
            # 流入側の不安定を除くため、流入のすぐ内側に短い層
            front = (i, j) -> 1 + (max(1, ratio / 3) - 1) * clamp((5 - i) / 4, 0, 1)^2
            s = strip_setup(; U = ratio * ν, τ, nx, ny, collision = make(ν), sponge = front, outflow)
            J, idx = step_jacobian(s.sim)
            E = eigen(J)
            m = argmin(real.(E.values))
            v = abs.(E.vectors[:, m])
            col = [maximum(v[k] for k in eachindex(idx) if idx[k][1] == i) for i in 1:nx]
            @printf("  U/ν=%2d: λ₋ %+.4f (%.2f) max|λ| %.4f", ratio, real(E.values[m]), col[end] / maximum(col),
                    maximum(abs, E.values))
        end
        println()
    end
end
````

````
eigen_report (generic function with 1 method)
````

## 実行

全部で 15 分ほど(CPU、倍精度、4 スレッド)。

````julia
host_strip_report(; ratios = (5, 10, 15, 22, 30))
host_channel_report(; variants = (:regularized, (:filtered, 0.5), :neem, :neem_both))
host_steady_report()
kernel_check()
threshold_table()
threshold_table_trt()
channel_results = channel_report()
poiseuille_report()
cylinder_results = cylinder_report()
eigen_report()
nothing   # 表示は上の出力だけにする
````

````
一様流の帯 48×8(τ = 0.512)。流出の扱いごとの成長率(/ステップ)。列は U/ν。正なら成長する
演算子                 流出                        5       10       15       22       30
BGK                    regularized           -0.0000  +0.0100  +0.0290  +0.0550  +0.0843
BGK                    filtered α = 0.50     -0.0007  -0.0001  -0.0006  +0.0135  +0.0313
BGK                    filtered α = 0.75     -0.0007  -0.0003  -0.0004  +0.0136  +0.0317
BGK                    filtered α = 0.90     -0.0005  -0.0002  -0.0001  +0.0139  +0.0328
BGK                    neem                  -0.0009  -0.0005  -0.0004  -0.0003  -0.0003
BGK                    equilibrium           -0.0000  -0.0000  -0.0000  -0.0000  -0.0000
TRT Λ = 3/16           regularized           -0.0000  -0.0000  -0.0000  +0.0065  +0.0297
TRT Λ = 3/16           filtered α = 0.50     -0.0008  -0.0001  -0.0006  -0.0001  +0.0001
TRT Λ = 3/16           filtered α = 0.75     -0.0007  -0.0003  -0.0004  -0.0000  -0.0002
TRT Λ = 3/16           filtered α = 0.90     -0.0006  -0.0001  -0.0001  +0.0002  +0.0012
TRT Λ = 3/16           neem                  -0.0009  -0.0005  -0.0004  -0.0004  -0.0003
TRT Λ = 3/16           equilibrium           -0.0000  -0.0000  -0.0000  -0.0000  -0.0000
Regularized            regularized           -0.0000  +0.0370  +0.0711  +0.1141  +0.1573
Regularized            filtered α = 0.50     -0.0008  -0.0001  +0.0083  +0.0253  +0.0421
Regularized            filtered α = 0.75     -0.0007  -0.0003  +0.0091  +0.0270  +0.0453
Regularized            filtered α = 0.90     -0.0006  -0.0002  +0.0093  +0.0275  +0.0463
Regularized            neem                  -0.0009  -0.0005  -0.0004  -0.0003  -0.0003
Regularized            equilibrium           -0.0000  -0.0000  -0.0000  -0.0000  -0.0000
RecursiveRegularized   regularized           -0.0000  +0.0225  +0.0494  +0.0822  +0.1134
RecursiveRegularized   filtered α = 0.50     -0.0006  -0.0001  -0.0006  -0.0001  +0.0001
RecursiveRegularized   filtered α = 0.75     -0.0005  -0.0003  -0.0004  -0.0000  -0.0002
RecursiveRegularized   filtered α = 0.90     -0.0003  -0.0002  -0.0001  +0.0002  +0.0012
RecursiveRegularized   neem                  -0.0009  -0.0005  -0.0004  -0.0003  -0.0003
RecursiveRegularized   equilibrium           -0.0000  -0.0000  -0.0000  -0.0000  -0.0000
流路 221×43、umax = 0.06、τ = 0.512(U/ν = 15)、円柱なし、ホスト側の参照実装
BGK                    regularized          3600 ステップまでに発散
BGK                    filtered α = 0.50    30000 ステップ完走(放物線からのずれの最大 1.0e-03)
BGK                    neem                 30000 ステップ完走(放物線からのずれの最大 1.0e-03)
BGK                    neem_both            30000 ステップ完走(放物線からのずれの最大 4.4e-05)
TRT Λ = 3/16           regularized          1400 ステップまでに発散
TRT Λ = 3/16           filtered α = 0.50    1400 ステップまでに発散
TRT Λ = 3/16           neem                 1400 ステップまでに発散
TRT Λ = 3/16           neem_both            900 ステップまでに発散
Regularized            regularized          600 ステップまでに発散
Regularized            filtered α = 0.50    30000 ステップ完走(放物線からのずれの最大 1.1e-01)
Regularized            neem                 30000 ステップ完走(放物線からのずれの最大 9.7e-04)
Regularized            neem_both            30000 ステップ完走(放物線からのずれの最大 4.3e-05)
RecursiveRegularized   regularized          600 ステップまでに発散
RecursiveRegularized   filtered α = 0.50    30000 ステップ完走(放物線からのずれの最大 6.8e-04)
RecursiveRegularized   neem                 30000 ステップ完走(放物線からのずれの最大 6.8e-04)
RecursiveRegularized   neem_both            30000 ステップ完走(放物線からのずれの最大 4.3e-05)
定常の Poiseuille 流 41×21、TRT ν = 0.05、放物線から 4 万ステップ
流出                       残差   放物線との差 既定との速度の差 既定との密度の差
regularized             8.6e-06        6.1e-03          0.0e+00          0.0e+00  最大のずれ (39, 11)
filtered α = 0.50       2.4e-17        6.1e-03          1.0e-08          2.1e-10  最大のずれ (39, 11)
neem                    1.7e-17        6.0e-03          1.5e-03          2.5e-05  最大のずれ (40, 11)
neem_both               4.5e-17        4.3e-03          2.1e-03          2.7e-04  最大のずれ (41, 11)
カーネルとホスト側の参照実装の差(流路 221×43、BGK τ = 0.512、300 ステップ)
RegularizedOutflow     OpenBoundaries とホスト 0.0e+00、補間の経路と OpenBoundaries 0.0e+00
AveragedOutflow        OpenBoundaries とホスト 0.0e+00、補間の経路と OpenBoundaries 0.0e+00
ExtrapolatedOutflow    OpenBoundaries とホスト 0.0e+00、補間の経路と OpenBoundaries 0.0e+00
密度流出の成長率(/ステップ、一様流の帯 48×8)。列は U/ν。正なら成長する
演算子                outflow              τ             5       7      10      15      22      30      45
BGK                   RegularizedOutflow   0.506   +0.0000 +0.0000 +0.0050 +0.0145 +0.0279 +0.0422 +0.0699
BGK                   RegularizedOutflow   0.512   +0.0000 +0.0000 +0.0100 +0.0290 +0.0541 +0.0839       -
BGK                   RegularizedOutflow   0.524   +0.0000 -0.0000 +0.0199 +0.0567       -       -       -
BGK                   AveragedOutflow      0.506   -0.0006 -0.0006 -0.0002 +0.0000 +0.0065 +0.0155 +0.0324
BGK                   AveragedOutflow      0.512   -0.0002 -0.0001 -0.0001 +0.0002 +0.0135 +0.0313       -
BGK                   AveragedOutflow      0.524   -0.0001 +0.0000 -0.0002 -0.0000       -       -       -
BGK                   ExtrapolatedOutflow  0.506   -0.0009 -0.0009 -0.0003 -0.0002 -0.0001 -0.0000 -0.0001
BGK                   ExtrapolatedOutflow  0.512   -0.0004 -0.0003 -0.0002 -0.0000 -0.0000 -0.0006       -
BGK                   ExtrapolatedOutflow  0.524   -0.0002 +0.0001 -0.0004 -0.0006       -       -       -
TRT Λ = 3/16          RegularizedOutflow   0.506   +0.0000 +0.0000 +0.0000 +0.0000 +0.0003 +0.0036 +0.0218
TRT Λ = 3/16          RegularizedOutflow   0.512   +0.0000 +0.0000 +0.0000 -0.0000 +0.0072 +0.0282       -
TRT Λ = 3/16          RegularizedOutflow   0.524   +0.0000 -0.0000 -0.0000 +0.0014       -       -       -
TRT Λ = 3/16          AveragedOutflow      0.506   -0.0006 -0.0006 -0.0002 +0.0000 -0.0002 +0.0001 +0.0011
TRT Λ = 3/16          AveragedOutflow      0.512   -0.0002 -0.0001 -0.0001 +0.0002 +0.0000 -0.0001       -
TRT Λ = 3/16          AveragedOutflow      0.524   -0.0001 +0.0000 -0.0002 -0.0000       -       -       -
TRT Λ = 3/16          ExtrapolatedOutflow  0.506   -0.0009 -0.0009 -0.0004 -0.0003 -0.0001 -0.0000 -0.0001
TRT Λ = 3/16          ExtrapolatedOutflow  0.512   -0.0003 -0.0003 -0.0002 -0.0000 -0.0000 -0.0006       -
TRT Λ = 3/16          ExtrapolatedOutflow  0.524   -0.0002 +0.0001 -0.0004 -0.0006       -       -       -
Regularized           RegularizedOutflow   0.506   +0.0000 +0.0081 +0.0198 +0.0385 +0.0627 +0.0900 +0.1315
Regularized           RegularizedOutflow   0.512   +0.0000 +0.0149 +0.0370 +0.0711 +0.1141 +0.1563       -
Regularized           RegularizedOutflow   0.524   +0.0000 +0.0257 +0.0647 +0.1234       -       -       -
Regularized           AveragedOutflow      0.506   -0.0006 -0.0006 -0.0002 +0.0056 +0.0158 +0.0266 +0.0447
Regularized           AveragedOutflow      0.512   -0.0002 -0.0001 -0.0001 +0.0083 +0.0253 +0.0421       -
Regularized           AveragedOutflow      0.524   -0.0001 +0.0000 -0.0002 +0.0059       -       -       -
Regularized           ExtrapolatedOutflow  0.506   -0.0009 -0.0009 -0.0003 -0.0002 -0.0001 -0.0000 -0.0001
Regularized           ExtrapolatedOutflow  0.512   -0.0004 -0.0003 -0.0002 -0.0000 -0.0000 -0.0006       -
Regularized           ExtrapolatedOutflow  0.524   -0.0002 +0.0001 -0.0004 -0.0006       -       -       -
RecursiveRegularized  RegularizedOutflow   0.506   +0.0000 +0.0031 +0.0127 +0.0280 +0.0479 +0.0687 +0.1026
RecursiveRegularized  RegularizedOutflow   0.512   +0.0000 +0.0048 +0.0225 +0.0493 +0.0818 +0.1131       -
RecursiveRegularized  RegularizedOutflow   0.524   +0.0000 +0.0049 +0.0347 +0.0758       -       -       -
RecursiveRegularized  AveragedOutflow      0.506   -0.0005 -0.0005 -0.0002 +0.0000 -0.0002 +0.0001 -0.0000
RecursiveRegularized  AveragedOutflow      0.512   -0.0002 -0.0001 -0.0001 +0.0002 +0.0000 -0.0001       -
RecursiveRegularized  AveragedOutflow      0.524   -0.0001 +0.0000 -0.0002 -0.0000       -       -       -
RecursiveRegularized  ExtrapolatedOutflow  0.506   -0.0009 -0.0009 -0.0003 -0.0002 -0.0001 -0.0000 -0.0001
RecursiveRegularized  ExtrapolatedOutflow  0.512   -0.0004 -0.0003 -0.0002 -0.0000 -0.0000 -0.0006       -
RecursiveRegularized  ExtrapolatedOutflow  0.524   -0.0002 +0.0001 -0.0004 -0.0006       -       -       -
TRT Λ = 1/24          RegularizedOutflow   0.512   +0.0000 +0.0000 +0.0053 +0.0190 +0.0363 +0.0532       -
TRT Λ = 1/24          AveragedOutflow      0.512   -0.0002 -0.0001 -0.0001 +0.0002 +0.0063 +0.0158       -
TRT Λ = 1/24          ExtrapolatedOutflow  0.512   -0.0004 -0.0003 -0.0002 -0.0000 +0.0063 +0.0153       -
流路 221×43、umax = 0.06、τ = 0.512(U/ν = 15)、円柱なし
BGK                   RegularizedOutflow    3600 ステップまでに発散(節点 (221, 20))
BGK                   AveragedOutflow      安定: 30000 ステップ完走、最後のずれの最大 1.0e-03(節点 (220, 40))
BGK                   ExtrapolatedOutflow  安定: 30000 ステップ完走、最後のずれの最大 1.0e-03(節点 (12, 4))
TRT Λ = 3/16          RegularizedOutflow    1400 ステップまでに発散(節点 (43, 2))
  + 流入側の層        RegularizedOutflow   安定: 30000 ステップ完走、最後のずれの最大 1.4e-03(節点 (13, 4))
TRT Λ = 3/16          AveragedOutflow       1400 ステップまでに発散(節点 (24, 42))
  + 流入側の層        AveragedOutflow      安定: 30000 ステップ完走、最後のずれの最大 1.4e-03(節点 (13, 40))
TRT Λ = 3/16          ExtrapolatedOutflow   1400 ステップまでに発散(節点 (23, 19))
  + 流入側の層        ExtrapolatedOutflow  安定: 30000 ステップ完走、最後のずれの最大 1.4e-03(節点 (13, 4))
Regularized           RegularizedOutflow     600 ステップまでに発散(節点 (194, 2))
Regularized           AveragedOutflow      育って飽和: 30000 ステップ完走、最後のずれの最大 1.1e-01(節点 (220, 18))
Regularized           ExtrapolatedOutflow  安定: 30000 ステップ完走、最後のずれの最大 9.7e-04(節点 (12, 40))
RecursiveRegularized  RegularizedOutflow     600 ステップまでに発散(節点 (197, 2))
RecursiveRegularized  AveragedOutflow      安定: 30000 ステップ完走、最後のずれの最大 6.8e-04(節点 (16, 39))
RecursiveRegularized  ExtrapolatedOutflow  安定: 30000 ステップ完走、最後のずれの最大 6.8e-04(節点 (16, 39))
定常の Poiseuille 流 41×21、TRT ν = 0.05、umax = 0.05
RegularizedOutflow    13300 ステップ(残差 9e-13)、放物線との差 6.1e-03、既定との差: 全体 0.0e+00、流出から 0/1/2/5/10 列 0e+00/0e+00/0e+00/0e+00/0e+00、密度 0.0e+00
                     質量流量: 流入の次の列 0.638473、流出の1つ手前 0.638473、流出 0.638473
AveragedOutflow       13500 ステップ(残差 7e-13)、放物線との差 6.1e-03、既定との差: 全体 2.9e-11、流出から 0/1/2/5/10 列 3e-11/3e-11/3e-11/3e-11/3e-11、密度 5.8e-12
                     質量流量: 流入の次の列 0.638473、流出の1つ手前 0.638473、流出 0.638473
ExtrapolatedOutflow   13200 ステップ(残差 6e-13)、放物線との差 6.0e-03、既定との差: 全体 1.5e-03、流出から 0/1/2/5/10 列 1e-03/1e-03/4e-04/1e-04/3e-05、密度 2.5e-05
                     質量流量: 流入の次の列 0.638486、流出の1つ手前 0.638486、流出 0.638367
円柱の渦放出 Re = 100(N = 20 の既定 TRT と比べる。FEATFLOW の計算例: C_Dmax 3.2200、C_Lmax 0.9859、St 0.30188)
N = 20  TRT Λ = 3/16                 RegularizedOutflow   C_Dmax = 3.2741  C_Lmax = 0.9399  St = 0.3015  (周期のばらつき 1.7e-04、72 秒)
N = 20  TRT Λ = 3/16                 ExtrapolatedOutflow  C_Dmax = 3.2801  C_Lmax = 0.9416  St = 0.3014  (周期のばらつき 1.7e-04、76 秒)
N = 20  TRT Λ = 3/16                 AveragedOutflow      C_Dmax = 3.2741  C_Lmax = 0.9399  St = 0.3015  (周期のばらつき 1.7e-04、101 秒)
N = 10  BGK                          RegularizedOutflow   3024 ステップまでに発散
N = 10  BGK                          AveragedOutflow      C_Dmax = 3.3692  C_Lmax = 0.7128  St = 0.2977  (周期のばらつき 3.0e-04、20 秒)
N = 10  BGK                          ExtrapolatedOutflow  C_Dmax = 3.3750  C_Lmax = 0.7151  St = 0.2977  (周期のばらつき 3.5e-04、19 秒)
N = 10  Regularized                  RegularizedOutflow   856 ステップまでに発散
N = 10  Regularized                  AveragedOutflow      C_Dmax = 3.6551  C_Lmax = 0.8902  St = 0.2939  (周期のばらつき 1.4e-04、24 秒)
N = 10  Regularized                  ExtrapolatedOutflow  C_Dmax = 3.5435  C_Lmax = 0.8972  St = 0.2942  (周期のばらつき 2.4e-04、26 秒)
N = 10  RecursiveRegularized         RegularizedOutflow   768 ステップまでに発散
N = 10  RecursiveRegularized         AveragedOutflow      C_Dmax = 3.4780  C_Lmax = 0.8269  St = 0.2950  (周期のばらつき 1.8e-04、27 秒)
N = 10  RecursiveRegularized         ExtrapolatedOutflow  C_Dmax = 3.4841  C_Lmax = 0.8294  St = 0.2951  (周期のばらつき 2.6e-04、28 秒)
N = 10  TRT Λ = 3/16 + 流入側の層    RegularizedOutflow   C_Dmax = 3.1033  C_Lmax = 0.6612  St = 0.3057  (周期のばらつき 2.7e-04、24 秒)
N = 10  TRT Λ = 3/16 + 流入側の層    AveragedOutflow      C_Dmax = 3.1035  C_Lmax = 0.6612  St = 0.3057  (周期のばらつき 2.8e-04、23 秒)
N = 10  TRT Λ = 3/16 + 流入側の層    ExtrapolatedOutflow  C_Dmax = 3.1099  C_Lmax = 0.6611  St = 0.3057  (周期のばらつき 2.1e-04、49 秒)
一様流の帯 32×8、τ = 0.512。λ₋ と |λ₋|、流出の列での大きさの比、max|λ|(1 を超えると成長)
BGK          RegularizedOutflow    U/ν= 5: λ₋ -1.0000 (1.00) max|λ| 1.0000  U/ν=10: λ₋ -1.0101 (1.00) max|λ| 1.0101  U/ν=15: λ₋ -1.0295 (1.00) max|λ| 1.0295  U/ν=22: λ₋ -1.0575 (1.00) max|λ| 1.0575
BGK          AveragedOutflow       U/ν= 5: λ₋ -0.9880 (0.66) max|λ| 1.0000  U/ν=10: λ₋ -0.9882 (0.96) max|λ| 1.0000  U/ν=15: λ₋ -0.9886 (0.96) max|λ| 1.0000  U/ν=22: λ₋ -0.9895 (0.96) max|λ| 1.0136
BGK          ExtrapolatedOutflow   U/ν= 5: λ₋ -0.9872 (1.00) max|λ| 0.9999  U/ν=10: λ₋ -0.9848 (1.00) max|λ| 0.9999  U/ν=15: λ₋ -0.9824 (1.00) max|λ| 0.9999  U/ν=22: λ₋ -0.9790 (1.00) max|λ| 0.9999
Regularized  RegularizedOutflow    U/ν= 5: λ₋ -1.0000 (1.00) max|λ| 1.0000  U/ν=10: λ₋ -1.0379 (1.00) max|λ| 1.0379  U/ν=15: λ₋ -1.0745 (1.00) max|λ| 1.0745  U/ν=22: λ₋ -1.1233 (1.00) max|λ| 1.1233
Regularized  AveragedOutflow       U/ν= 5: λ₋ -0.9881 (0.65) max|λ| 1.0000  U/ν=10: λ₋ -0.9947 (1.00) max|λ| 1.0000  U/ν=15: λ₋ -1.0083 (1.00) max|λ| 1.0083  U/ν=22: λ₋ -1.0256 (1.00) max|λ| 1.0256
Regularized  ExtrapolatedOutflow   U/ν= 5: λ₋ -0.9873 (1.00) max|λ| 0.9999  U/ν=10: λ₋ -0.9850 (1.00) max|λ| 0.9999  U/ν=15: λ₋ -0.9826 (1.00) max|λ| 0.9999  U/ν=22: λ₋ -0.9793 (1.00) max|λ| 0.9999

````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

