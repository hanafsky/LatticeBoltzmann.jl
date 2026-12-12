# # 緩和時間が 1/2 に近いときの開境界の安定性
#
# 速度流入と密度流出のある流路は、緩和時間 τ が 1/2 に近いと発散する(issue #63)。
# `08_cylinder_vortex_shedding.jl` の N = 10(221×43、umax = 0.06、τ ≈ 0.512)がその例で、
# 円柱が無くても、衝突演算子を替えても起きる(`11_regularized_collision.jl`)。
# ここでは原因を切り分け、スポンジ層(開境界の近くで粘性を上げる層、issue #36)で止まることを確かめる。
#
# 1. 再現と、成長するモードの場所・形
# 2. 流入と流出の種類を入れ替える
# 3. 境界節点の扱いを替える(ホスト側の参照実装で)
# 4. 壁のない一様流で、成長率を格子Reynolds数 U/ν の関数として測る
# 5. スポンジ層を置いた流路と円柱
# 6. 計算コスト
#
# 描画パッケージは入れていないので、結果は表で出す。

using LatticeBoltzmann
using Printf
using LatticeBoltzmann: pull, open_boundary, collide, moments, equilibrium, node_velocity, node_kind,
                        node_normal, normal_components, stress_projection, velocities, opposite, SVector,
                        FLUID, SOLID, VELOCITY_BC, DENSITY_BC

const OPERATORS = (("BGK", ν -> BGK(ν = ν)), ("TRT Λ = 3/16", ν -> TRT(ν = ν)),
                   ("TRT Λ = 1/24", ν -> TRT(ν = ν, Λ = 1 / 24)),
                   ("Regularized", ν -> Regularized(ν = ν)),
                   ("RecursiveRegularized", ν -> RecursiveRegularized(ν = ν)))

# 安定限界を超えた条件をわざと計算するので、構築時の警告は消す
quietly(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())
nothing #hide

# ## 流路と、壁のない帯
#
# 流路は 08 の N = 10 と同じ寸法で、円柱は置かない。初期場は定常解(放物線と圧力勾配)。
# `inlet` と `outlet` で両端の境界の種類を選ぶ。

function channel_setup(; nx = 221, H = 41, umax = 0.06, ν = 0.004, collision = BGK(ν = ν),
                       inlet = :velocity, outlet = :density, T = Float64, kwargs...)
    ny = H + 2
    wall(i, j) = j == 1 || j == ny
    profile(i, j) = (4umax * (j - 1.5) * (H - (j - 1.5)) / H^2, 0.0)
    density(i, j) = 1 + 3 * 8ν * umax / H^2 * (nx - i)
    vbc(i, j) = wall(i, j) ? nothing :
                (i == 1 && inlet == :velocity) || (i == nx && outlet == :velocity) ? profile(i, j) : nothing
    ρbc(i, j) = wall(i, j) ? nothing :
                (i == 1 && inlet == :density) || (i == nx && outlet == :density) ? density(i, j) : nothing
    sim = quietly(() -> Simulation(D2Q9(), (nx, ny); collision, T, solid = wall, velocity_bc = vbc,
                                   density_bc = ρbc, velocity = profile, density, kwargs...))
    exact = [wall(i, j) ? 0.0 : profile(i, j)[1] for i in 1:nx, j in 1:ny]
    return (; sim, exact)
end

# 壁の影響を除くために、y 方向に周期的な帯も使う。流れは一様(速度 U)で、これがそのまま定常解になる。

function strip_setup(; U = 0.06, τ = 0.512, nx = 48, ny = 8, T = Float64, inlet = :velocity,
                     outlet = :density, collision = BGK(τ = τ), kwargs...)
    vbc(i, j) = (i == 1 && inlet == :velocity) || (i == nx && outlet == :velocity) ? (U, 0.0) : nothing
    ρbc(i, j) = (i == 1 && inlet == :density) || (i == nx && outlet == :density) ? 1.0 : nothing
    sim = quietly(() -> Simulation(D2Q9(), (nx, ny); collision, T, velocity_bc = vbc, density_bc = ρbc,
                                   velocity = (i, j) -> (U, 0.0), kwargs...))
    return (; sim, exact = fill(U, nx, ny))
end

# ## 計算の進め方
#
# `every` ステップごとに、定常解からの速度のずれの最大値と場所を記録する。ずれが `blowup` を超えたら
# 発散とみなして止める。

function run_recorded(s; nsteps = 30_000, every = 100, blowup = 0.3)
    hist = Tuple{Int,Float64,CartesianIndex{2}}[]
    u = velocity(s.sim)
    for n in every:every:nsteps
        step!(s.sim, every)
        unew = velocity(s.sim)
        m, at = findmax(abs.(unew[:, :, 1] .- s.exact) .+ abs.(unew[:, :, 2]))
        m < blowup || return (; died = n, hist, u)
        u = unew
        push!(hist, (n, m, at))
    end
    return (; died = nothing, hist, u)
end

describe(r, nsteps) = r.died === nothing ?
    @sprintf("%d ステップ完走(最後のずれの最大 %.1e、節点 %s)", nsteps, r.hist[end][2], Tuple(r.hist[end][3])) :
    @sprintf("%5d ステップまでに発散(直前のずれの最大は節点 %s)", r.died,
             isempty(r.hist) ? "?" : string(Tuple(r.hist[end][3])))

# 一様流の帯では、分布に小さな乱れを入れてから進め、ずれの最大値の成長率(1ステップあたりの対数)を
# 後半の区間から求める。成長するモードがあれば正、無ければほぼゼロか負になる。乱れは再現できるように
# 線形合同法で作る。

function perturb!(f, amplitude)
    x = UInt32(1)
    for k in eachindex(f)
        x = x * 0x0019660d + 0x3c6ef35f
        f[k] += amplitude * (x / typemax(UInt32) - 0.5)
    end
    return f
end

function growth(devs, every)
    k1, k2 = max(1, length(devs) ÷ 2), length(devs)
    return k2 > k1 ? log(devs[k2] / devs[k1]) / ((k2 - k1) * every) : NaN
end

function strip_growth(; nsteps = 6000, every = 20, amplitude = 1e-9, kwargs...)
    s = strip_setup(; kwargs...)
    copyto!(s.sim.f, perturb!(Array(s.sim.f), amplitude))
    devs = Float64[]
    at = CartesianIndex(0, 0)
    for _ in every:every:nsteps
        step!(s.sim, every)
        u = velocity(s.sim)
        d, at_now = findmax(abs.(u[:, :, 1] .- s.exact) .+ abs.(u[:, :, 2]))
        (d < 1e-3 && isfinite(d)) || break
        at = at_now
        push!(devs, d)
    end
    return (; rate = growth(devs, every), at)
end

# ## 1. 再現と、モードの場所・形

function reproduce_report(; nsteps = 30_000)
    println("開境界の流路 221×43、umax = 0.06、τ = 0.512(|u|/ν = 15)、スポンジ層なし")
    for (name, make) in OPERATORS
        r = run_recorded(channel_setup(; collision = make(0.004)); nsteps)
        @printf("%-21s %s\n", name, describe(r, nsteps))
    end
end

# 発散の前、ずれが 1e-2 を超えた時点の場を取り出して、モードの形を見る。

function mode_report(; collision = BGK(ν = 0.004), label = "BGK")
    s = channel_setup(; collision)
    r = run_recorded(s; every = 20, blowup = 1e-2)
    at = r.hist[end][3]
    i0, j0 = Tuple(at)
    d = r.u[:, :, 1] .- s.exact
    rates = [log(r.hist[k][2] / r.hist[k-1][2]) / 20 for k in length(r.hist)-2:length(r.hist)]
    println("$(label): ずれが最大の節点 $(Tuple(at))(ステップ $(r.hist[end][1]))、成長率 ",
            join((@sprintf("%.3f", x) for x in rates), "、"), " /ステップ")
    js = max(2, j0 - 4):min(size(d, 2) - 1, j0 + 4)
    is = max(1, i0 - 6):min(size(d, 1), i0 + 6)
    println("  境界に沿った方向(i = $(i0)、j = $(first(js)):$(last(js)))の u_x のずれ ×1e3: ",
            join((@sprintf("%+.2f", 1e3x) for x in d[i0, js]), " "))
    println("  流れ方向(i = $(first(is)):$(last(is))、j = $(j0))の u_x のずれ ×1e3: ",
            join((@sprintf("%+.2f", 1e3x) for x in d[is, j0]), " "))
end

# ## 2. 流入と流出の種類を入れ替える

function swap_report(; nsteps = 30_000)
    println("境界の種類の入れ替え(BGK、τ = 0.512)")
    for (inlet, outlet) in ((:velocity, :density), (:velocity, :velocity), (:density, :density),
                            (:density, :velocity))
        r = run_recorded(channel_setup(; inlet, outlet); nsteps)
        @printf("流入 %-8s 流出 %-8s %s\n", inlet, outlet, describe(r, nsteps))
    end
end

# ## 3. 境界節点の扱いを替える
#
# 境界節点の扱いを差し替えられるように、1ステップをホスト側の素朴なループで書く。流体節点は
# パッケージの `pull`・`moments`・`collide` をそのまま使う。`bc` は開境界の節点で、入ってくる分布から
# 衝突後の分布を返す関数。

const F0 = zero(SVector{2,Float64})

function host_step!(fnew, f, flags, ρ, u, lat, op, bc::B) where {B}
    for I in CartesianIndices(flags)
        t = flags[I]
        t == SOLID && continue
        fl = pull(f, flags, u, lat, I)
        fo = if t == FLUID
            collide(op, fl, moments(fl, lat, F0)..., lat, F0)
        else
            bc(fl, t, node_velocity(u, I, Float64), ρ[I] - 1, lat, op)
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

function host_growth(s; bc, nsteps = 4000, every = 10, amplitude = 1e-9)
    sim = s.sim
    flags, ρ, u = Array(sim.flags), Array(sim.ρ), Array(sim.u)
    f = perturb!(Array(sim.f)[axes(flags)..., :], amplitude)
    fnew = copy(f)
    devs = Float64[]
    at = CartesianIndex(0, 0)
    for n in 1:nsteps
        host_step!(fnew, f, flags, ρ, u, sim.lattice, sim.collision, bc)
        f, fnew = fnew, f
        n % every == 0 || continue
        ux, uy = host_velocity(f, flags)
        d, at_now = findmax(abs.(ux .- s.exact) .+ abs.(uy))
        (d < 1e-3 && isfinite(d)) || break
        at = at_now
        push!(devs, d)
    end
    return (; rate = growth(devs, every), at)
end

# 境界節点の扱いの変種。
#
# - `bc_regularized`: パッケージと同じ(regularized境界条件で作り直してから衝突)
# - `bc_equilibrium`: 応力を捨てて平衡分布だけを出す(境界節点の緩和率を1にしたのと同じ)
# - `bc_modified`: 応力の成分を選んで残す、境界節点だけ緩和率を替える
# - `bc_bounceback`: 既知の方向の分布はそのまま使い、未知の方向だけを非平衡bounce-backで埋める
#   (Zou-He 型。接線方向の補正は入れていない)

bc_regularized(fl, t, ub, δρb, lat, op) = collide(op, open_boundary(fl, t, ub, δρb, lat)..., lat, F0)

bc_equilibrium(fl, t, ub, δρb, lat, op) =
    ((_, δρ, v) = open_boundary(fl, t, ub, δρb, lat); equilibrium(δρ, v, lat))

function bc_modified(; xx = 1.0, yy = 1.0, xy = 1.0, ωb = nothing)
    return function (fl, t, ub, δρb, lat, op)
        freg, δρ, v = open_boundary(fl, t, ub, δρb, lat)
        c = velocities(lat)
        g = freg .- equilibrium(δρ, v, lat)
        Π = ntuple(a -> sum(ntuple(q -> (g[q] * c[q][a]) * SVector{2,Float64}(c[q]), 9)), 2)
        Πm = (SVector(xx * Π[1][1], xy * Π[1][2]), SVector(xy * Π[2][1], yy * Π[2][2]))
        ω = ωb === nothing ? LatticeBoltzmann.shear_relaxation(op) : ωb
        return ntuple(q -> equilibrium(δρ, v, lat, q) + (1 - ω) * stress_projection(Πm, lat, q), 9)
    end
end

function bc_bounceback(fl, t, ub, δρb, lat, op)
    _, δρ, v = open_boundary(fl, t, ub, δρb, lat)
    cn = normal_components(velocities(lat), node_normal(t))
    feq = equilibrium(δρ, v, lat)
    g = ntuple(q -> cn[q] > 0 ? fl[opposite(q)] - feq[opposite(q)] + feq[q] : fl[q], 9)
    return collide(op, g, δρ, v, lat, F0)
end

# `select(t)` が真の節点にだけ `bc` を使い、他はパッケージと同じ扱いにする
only(select, bc) = (fl, t, ub, δρb, lat, op) ->
    select(t) ? bc(fl, t, ub, δρb, lat, op) : bc_regularized(fl, t, ub, δρb, lat, op)

function variant_report()
    variants = (("regularized(パッケージと同じ)", bc_regularized),
                ("平衡分布だけ", bc_equilibrium),
                ("接線方向の垂直応力 Π_yy を捨てる", bc_modified(yy = 0.0)),
                ("せん断応力 Π_xy だけ残す", bc_modified(xx = 0.0, yy = 0.0)),
                ("境界節点の緩和率 1.8", bc_modified(ωb = 1.8)),
                ("境界節点の緩和率 1.5", bc_modified(ωb = 1.5)),
                ("未知の方向だけ非平衡bounce-back", bc_bounceback))
    println("一様流の帯(τ = 0.512、U = 0.06)での成長率。境界節点の扱いを替える")
    println("BGK、密度流出の節点を替える(流入は速度)")
    for (name, bc) in variants
        r = host_growth(strip_setup(); bc = only(t -> node_kind(t) == DENSITY_BC, bc))
        @printf("  %-34s %+.4f /ステップ(i = %d)\n", name, r.rate, r.at[1])
    end
    println("TRT(Λ = 3/16)、速度流入の節点を替える(流出も速度にして、流出側の不安定を除く)")
    for (name, bc) in variants
        ## 流入の節点(内向きの法線が +x、格子速度の2番)だけを替える
        s = strip_setup(; outlet = :velocity, collision = TRT(ν = 0.004))
        r = host_growth(s; bc = only(t -> node_normal(t) == 2, bc))
        @printf("  %-34s %+.4f /ステップ(i = %d)\n", name, r.rate, r.at[1])
    end
end

# ## 4. 格子Reynolds数と成長率
#
# 一様流の帯で、流速 U と動粘性係数 ν の比 U/ν を変えて成長率を測る。流出側を測るときは流入側に、
# 流入側を測るときは流出側に、短いスポンジ層を置いて反対側の不安定を除く。

inlet_layer(width, factor) = (i, j) -> 1 + (factor - 1) * clamp((width + 1 - i) / width, 0, 1)^2

function threshold_table(title, layer; nx = 48, ratios = (4, 5, 6, 7, 8, 10, 14, 18, 22, 30))
    println(title)
    @printf("%-28s", "")
    foreach(r -> @printf("%8d", r), ratios)
    println()
    for (name, make) in OPERATORS, τ in (0.506, 0.512, 0.524)
        ν = (τ - 0.5) / 3
        @printf("%-21s τ=%.3f", name, τ)
        for ratio in ratios
            U = ratio * ν
            if U > 0.13
                @printf("%8s", "-")
            else
                r = strip_growth(; nx, τ, U, collision = make(ν), sponge = layer(nx, max(1, ratio / 3)))
                @printf("%+8.4f", r.rate)
            end
        end
        println()
    end
end

function threshold_report()
    threshold_table("密度流出の成長率(/ステップ)。行は演算子と τ、列は U/ν。正なら成長する",
                    (nx, factor) -> inlet_layer(8, factor))
    threshold_table("速度流入の成長率(/ステップ)", (nx, factor) -> sponge_layer(nx, 12, factor))
end

# ## 5. スポンジ層
#
# 流出の手前 `width` 節点で、粘性を2次の曲線で `factor` 倍まで上げる(`sponge_layer`)。TRT の
# Λ = 3/16 は流入側にも限界があるので、流入のすぐ内側にも短い層を置く。倍率は、境界での U/ν が
# 3 になるように取る。

function layers(nx, ratio; inlet = false, width = 20)
    outlet = sponge_layer(nx, width, max(1, ratio / 3))
    inlet || return outlet
    front = inlet_layer(8, max(1, ratio / 3))
    return (i, j) -> max(outlet(i, j), front(i, j))
end

function sponge_report(; nsteps = 30_000, umax = 0.06, τs = (0.512, 0.506, 0.503, 0.5015, 0.501, 0.5005))
    println("スポンジ層を置いた開境界の流路 221×43、umax = $(umax)(境界での U/ν が 3 になる倍率)")
    for (name, make) in OPERATORS, τ in τs
        ν = (τ - 0.5) / 3
        sponge = layers(221, umax / ν; inlet = name == "TRT Λ = 3/16")
        r = run_recorded(channel_setup(; ν, umax, collision = make(ν), sponge); nsteps)
        @printf("%-21s τ = %.4f  倍率 %5.1f  %s\n", name, τ, max(1, umax / ν / 3), describe(r, nsteps))
    end
end

# 層の幅と倍率を変えて、層の外の流れ(流路の中央の断面)が変わらないことを見る。

function sponge_sensitivity_report(; nsteps = 30_000)
    println("層の幅と倍率(BGK、τ = 0.512)。中央の断面 i = 111 での放物線からのずれ / umax")
    for (width, factor) in ((1, 5), (4, 5), (20, 2.5), (20, 5), (20, 20), (40, 5))
        s = channel_setup(; sponge = sponge_layer(221, width, factor))
        r = run_recorded(s; nsteps)
        err = r.died === nothing ? maximum(abs, r.u[111, :, 1] .- s.exact[111, :]) / 0.06 : NaN
        @printf("幅 %2d  倍率 %4.1f  %s  中央の断面の誤差 %.1e\n", width, factor, describe(r, nsteps), err)
    end
end

# ### 円柱(08 の 2D-2、Re = 100)
#
# N = 10(τ ≈ 0.512)を、流出の手前 2D(D は円柱の直径)に倍率5の層を置いて計算する。TRT の
# Λ = 3/16 には流入側にも 0.5D の層(倍率3)を置く。N = 20 では、層の有無で値がどれだけ変わるかを見る。

SHEDDING_REPORT = false
include(joinpath(pkgdir(LatticeBoltzmann), "scripts", "08_cylinder_vortex_shedding.jl"))

outlet_layer(nx, N) = sponge_layer(nx, 2N, 5)
function both_layers(nx, N)
    outlet, front = outlet_layer(nx, N), inlet_layer(N ÷ 2, 3)
    return (i, j) -> max(outlet(i, j), front(i, j))
end

function shedding_case(N; periods = 60, kwargs...)
    h = quietly(() -> shedding_history(N; periods, kwargs...))
    k = findfirst(!isfinite, h.cl)
    return k === nothing ? (; died = nothing, shedding_statistics(h)...) : (; died = k * h.every)
end

function shedding_sponge_report(; N20 = true)
    println("円柱の渦放出 Re = 100(FEATFLOW の計算例: C_Dmax 3.2200、C_Lmax 0.9859、St 0.30188)")
    cases = Any[(10, "TRT Λ = 3/16、層なし", (;)),
                (10, "TRT Λ = 3/16、流出の層", (; sponge = outlet_layer)),
                (10, "TRT Λ = 3/16、流入と流出の層", (; sponge = both_layers)),
                (10, "TRT Λ = 1/12、流出の層", (; sponge = outlet_layer, collision = ν -> TRT(; ν, Λ = 1 / 12))),
                (10, "TRT Λ = 1/24、流出の層", (; sponge = outlet_layer, collision = ν -> TRT(; ν, Λ = 1 / 24))),
                (10, "BGK、流出の層", (; sponge = outlet_layer, collision = ν -> BGK(; ν))),
                (10, "Regularized、流出の層", (; sponge = outlet_layer, collision = ν -> Regularized(; ν))),
                (10, "RecursiveRegularized、流出の層",
                 (; sponge = outlet_layer, collision = ν -> RecursiveRegularized(; ν)))]
    N20 && append!(cases, [(20, "TRT Λ = 3/16、層なし", (;)),
                           (20, "TRT Λ = 3/16、流出の層", (; sponge = outlet_layer))])
    results = []
    for (N, name, kwargs) in cases
        r = shedding_case(N; kwargs...)
        if r.died === nothing
            @printf("N = %2d  %-32s C_Dmax = %.4f  C_Lmax = %.4f  St = %.4f  (周期のばらつき %.1e)\n", N, name,
                    r.cdmax, r.clmax, r.St, r.period_spread)
        else
            @printf("N = %2d  %-32s %d ステップまでに発散\n", N, name, r.died)
        end
        push!(results, (; N, name, r))
    end
    return results
end

# ## 6. 計算コスト
#
# MLUPS(100万節点更新/秒)。ウォームアップのあと `steps` ステップを `reps` 回計って最良値を採る。
# スポンジ層を使わない計算は、衝突の直前の `local_collision(op, I)` が演算子をそのまま返すだけなので、
# 節点更新のコードは層を入れる前と変わらない。

function mlups(sim; steps = 50, reps = 7)
    step!(sim, 10)
    best = minimum(@elapsed(step!(sim, steps)) for _ in 1:reps)
    return prod(size(sim)) * steps / best / 1e6
end

function cost_report(; T = Float32, backend = CPU())
    wall(i, j) = j == 1 || j == 512
    open = (solid = wall, velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.02, 0.0) : nothing,
            density_bc = (i, j) -> i == 512 && !wall(i, j) ? 1.0 : nothing)
    cases = (("D2Q9 512² TRT 周期", D2Q9(), (512, 512), TRT(ν = 0.05), (;)),
             ("D2Q9 512² TRT 周期 EsotericPull", D2Q9(), (512, 512), TRT(ν = 0.05), (; streaming = EsotericPull())),
             ("D2Q9 512² TRT 開境界", D2Q9(), (512, 512), TRT(ν = 0.05), open),
             ("D2Q9 512² RecursiveRegularized 周期", D2Q9(), (512, 512), RecursiveRegularized(ν = 0.05), (;)),
             ("D3Q19 96³ TRT 周期", D3Q19(), (96, 96, 96), TRT(ν = 0.05), (;)))
    println("MLUPS($(nameof(typeof(backend)))、$(T)、Juliaのスレッド数 $(Threads.nthreads()))")
    for (name, lattice, dims, collision, kwargs) in cases
        plain = mlups(Simulation(lattice, dims; collision, T, backend, kwargs...))
        layer = mlups(Simulation(lattice, dims; collision, T, backend, sponge = sponge_layer(dims[1], 32, 5),
                                 kwargs...))
        @printf("%-36s 層なし %6.1f  層あり %6.1f\n", name, plain, layer)
    end
end

# ## 結果の読み方
#
# 下の出力(CPU、倍精度。コストだけ単精度)から読み取れること。
#
# 原因
#
# - 発散は開境界に張り付いたモードの成長で、2種類ある。どちらも境界に沿って1節点ごとに符号が変わり
#   (波長は2格子)、境界から数節点で減衰する。流路の中央(流速が最大のところ)から育つ。
#   壁との角は関係がない(壁のない一様流の帯でも、流路と同じ程度の成長率で育つ)。
#   - **密度流出**: BGK・`Regularized`・`RecursiveRegularized`・TRT(Λ = 1/24)。流出の節点
#     (i = 221)の法線方向の速度が市松模様になる。
#   - **速度流入(TRT だけ)**: TRT の Λ = 3/16 では、流入のすぐ内側(i = 2)でモードが育つ。
# - 境界の種類を入れ替えると(BGK)、流出を速度境界にすれば発散しない。発散の原因は流出側の密度境界に
#   ある。流入を密度境界にした2つの計算も発散するが、ずっと遅い(15000、20000 ステップ)。流入が密度で
#   流出が速度の計算では、ずれの最大が流入のすぐ内側に出る。密度境界から流れが入る場合にも
#   弱い不安定があるとみられるが、調べていない。
# - 成長するかどうかは、境界での流速と動粘性係数の比 U/ν(格子Reynolds数)でほぼ決まり、緩和時間には
#   あまりよらない(4節の表)。成長が始まる U/ν は次のとおり。
#
#   | 演算子               | 密度流出 | 速度流入       |
#   |----------------------|----------|----------------|
#   | BGK                  | 7〜8     | 30 まで成長せず |
#   | Regularized          | 5〜6     | 30 まで成長せず |
#   | RecursiveRegularized | 6〜7     | 30 まで成長せず |
#   | TRT(Λ = 3/16)       | 18〜22   | 10〜14         |
#   | TRT(Λ = 1/24)       | 8〜10    | 14〜18         |
#
#   08 の N = 10 は U/ν = 15、N = 20 は 7.5。N = 20 が TRT(Λ = 3/16)で動いていたのは、両方の限界の
#   内側にあったから。N = 10 は、TRT(Λ = 3/16)では流入側、他の演算子では流出側の限界を超えている。
# - 境界節点の扱いを替えた結果(3節)。密度流出(BGK)は、応力を捨てて平衡分布だけにすると止まり、
#   境界節点の緩和率を 1.8 に下げるだけでも止まる。接線方向の垂直応力を捨てると成長率は下がるが、
#   止まらない。既知の方向の分布を残す非平衡bounce-backでは、かえって速く育つ。
#   速度流入(TRT)は逆で、平衡分布だけにしても緩和率を下げても止まらず、非平衡bounce-backでは止まる。
# - 仕組みについての推測(線形解析では確かめていない)。密度流出では、作り直した非平衡部分を緩和率が
#   2に近いまま衝突させる(符号を変えてほぼそのまま返す)ことが、境界に沿って運ばれる分布を通して
#   正の帰還になっているとみている。速度流入の TRT では、regularized境界条件が非平衡部分の反対称成分を
#   捨てることと、TRT がその成分をほとんど緩和しないこと(Λ = 3/16、τ = 0.512 で緩和時間 16)の
#   組み合わせとみている。
#
# 対策
#
# - 開境界の近くで粘性を上げる(スポンジ層)と、境界での U/ν が下がって止まる。倍率を境界での U/ν が
#   3 になるように取ると、流路は BGK と `RecursiveRegularized` で τ = 0.501、`Regularized` で τ = 0.503、
#   TRT(Λ = 3/16、流入側にも層)で τ = 0.506 まで 30000 ステップ走る。それより下で発散する場合、
#   ずれの最大は流入側か流路の内部にあり、流出側ではない(流出側の不安定は止まっている)。
#   TRT(Λ = 1/24)に流出の層だけを置いた計算は τ = 0.512 では走るが、τ = 0.506(U/ν = 30)では
#   流入側から発散する。流入側の限界(14〜18)を超えているためで、流入側にも層が要る。
# - 層の幅と倍率を変えても、層の外の流れは変わらない(中央の断面の誤差は同じ)。幅1(流出の節点だけ)
#   でもこの流路は走る。
# - 円柱の N = 10 は、流出の手前に層を置けば BGK・`Regularized`・`RecursiveRegularized`・TRT(Λ = 1/24)で
#   60周期ぶん完走する。TRT の Λ = 3/16 は流入側にも層が要る。ただし N = 10 の値は演算子によって大きく
#   ばらつく(C_Dmax 3.10〜3.54、C_Lmax 0.66〜1.02、St 0.294〜0.306。N = 20 は 3.274、0.940、0.3015)。
#   直径10格子では解像が足りず、完走することと値が正しいことは別。TRT の Λ = 1/12 は完走するが値が
#   外れていて(C_Dmax 4.27)、流入側の不安定(限界 10〜15 に対して U/ν = 15)が発散しないまま
#   残っているとみている。
# - N = 20 では、流出の層の有無で C_Dmax は 3.2741 → 3.2737、C_Lmax は 0.9399 → 0.9404、St は 0.3015 の
#   まま。層は物体から離れていれば結果をほとんど変えない。
# - コスト: 層を使う計算は、使わない計算より 5〜10% 遅い(D2Q9 512² と D3Q19 96³ の TRT を交互に4回ずつ
#   測った平均。D2Q9 で 207 → 187 MLUPS)。下の表は1回ずつの測定で、同じマシンで他の計算が走っていると
#   2〜3割揺れる。層を使わない計算の節点更新のコード(`code_llvm` の出力)は、層を入れる前と一致する。
#
# 調べていないこと
#
# - 境界条件そのものを直す方法(流出側の応力を内側の節点の速度勾配から求める、特性境界条件、
#   対流流出など)。どれも隣の節点の値が要る。配列をその場で書き換える `EsotericPull` ではステップの
#   途中で隣の節点の分布を読めないので、節点の中だけで閉じる今の形とは別の仕組みが要る。
#   TRT の流入側は非平衡bounce-backで止まったが、同じ扱いは BGK の流出側を悪化させるので、
#   演算子と境界の向きによって使い分ける必要があり、ここでは入れていない。
# - 3次元での限界の値(同じ仕組みで起きると考えられるが、測っていない)。
# - 速度を与える境界から流れが出ていく場合と、密度を与える境界から流れが入る場合の限界。
# - 流入を徐々に立ち上げる機能。定常解を初期場にしても発散するので、原因は初期の過渡ではない。

# ## 実行

reproduce_report()
mode_report()
mode_report(; collision = TRT(ν = 0.004), label = "TRT Λ = 3/16")
swap_report()
variant_report()
threshold_report()
sponge_report()
sponge_sensitivity_report()
shedding_results = shedding_sponge_report()
cost_report()
nothing   # 表示は上の出力だけにする
