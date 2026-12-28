# # CAD のヒートシンクと発熱するチップの共役熱伝達(issue #192)
#
# チュートリアル「A heat sink on a chip」(docs/src/tutorials/heat_sink.md)の計算を、格子と条件を変えて繰り返すノート。
# 形状は `python/examples/heat_sink.py` が書いた `test/data/heat_sink` の 3 つの閉じた形(空気の領域、ヒートシンク、チップ)。
# 流れの固体は空気の領域から、熱を伝える固体は各部品の形から決める(`solids = sink => SolidMaterial(…)`)。
#
# - ダクト 50 × 32 × 20 mm、空気、入口 20 °C、0.1 m/s(高さで Re = 133)。強制対流のみ(最後に浮力の影響も見る)。
# - ヒートシンク: アルミ合金 200 W/(m K)、ベース 20 × 20 × 2 mm、フィン 4 枚(厚さ 2 mm、高さ 10 mm、間隔 4 mm)。
# - チップ: 10 × 10 × 2 mm、実効熱伝導率 2 W/(m K)、発熱 0.5 W(体積で割って W/m³ にする)。
# - 固体の熱容量は空気と同じにする(定常の温度は熱容量によらない)。
#
@@CONCLUSION@@

using LatticeBoltzmann
using Printf

const DATA = joinpath(pkgdir(LatticeBoltzmann), "test", "data", "heat_sink")
const fluid, sink, chip = (read_geometry(joinpath(DATA, part)) for part in ("fluid", "sink", "chip"))

const ν_air, κ_air, ρ_air, cp_air = 1.5e-5, 1.5e-5 / 0.71, 1.2, 1005.0
const U, T_in, P = 0.1, 20.0, 0.5             # m/s, °C, W
const H = 0.020                               # ダクトの高さ, m
const V_chip = LatticeBoltzmann.volume(chip.mesh) * chip.unit_to_m^3
const OPEN = ("inlet" => InletTemperature(T_in), "outlet" => OutletZeroGradient())

# ## 流れと温度
#
# `u_lattice` は入口の格子速度。フィンの間やヒートシンクの上では入口の約 2.4 倍の速さになる。

function flow(h; u_lattice = 0.05, T = Float32, backend = CPU(), kw...)
    grid = Grid(fluid; spacing = h)
    solid = solid_mask(fluid, grid)
    inlet, outlet = region_nodes(fluid, grid, "inlet"), region_nodes(fluid, grid, "outlet")
    uc = UnitConverter(D3Q19(); L = H, U, ν = ν_air, ρ = ρ_air, N = H / (h * 1e-3), u_lattice, c_p = cp_air)
    u = uc.u_lattice
    sim = Simulation(D3Q19(), size(grid); T, backend, collision = TRT(ν = viscosity(uc)), solid,
                     velocity = (I...) -> solid[I...] ? (0, 0, 0) : (u, 0, 0),
                     velocity_bc = (I...) -> inlet[I...] ? (u, 0, 0) : nothing,
                     density_bc = (I...) -> outlet[I...] ? 1 : nothing, outflow = AveragedOutflow(), kw...)
    return sim, uc, grid
end

# 入口が 1 回通り抜ける時間(0.5 s)の `t` 倍まで進め、最後の 1 回分の間の最高温度の変化も返す

function run!(tf, uc; t = 10)
    n = round(Int, to_lattice(uc, :time, 0.05 / U))
    t0 = time()
    step!(tf, (t - 1) * n)
    before = maximum_temperature(tf).value
    step!(tf, n)
    return (; elapsed = time() - t0, drift = maximum_temperature(tf).value - before)
end

function conjugate(h; k_sink = 200.0, k_chip = 2.0, C = 1.0, buoyancy = false, t = 10, kw...)
    sim, uc, grid = flow(h; kw..., (buoyancy ? (; force = (I...) -> nothing) : (;))...)
    c = ρ_air * cp_air
    solids = (sink => SolidMaterial(conductivity = k_sink, heat_capacity = C * c),
              chip => SolidMaterial(conductivity = k_chip, heat_capacity = C * c, heat_source = P / V_chip))
    g = buoyancy ? (; gravity = (0, 0, -9.81), β = 1 / 293, T_ref = T_in) : (;)
    tf = ThermalFlow(sim, uc; κ = κ_air, initial = T_in, geometry = fluid, grid, boundaries = OPEN, solids, g...)
    r = run!(tf, uc; t)
    watts(sel) = to_physical(uc, :heat_flow, heat_flux(tf, sel))
    hot = maximum_temperature(tf, chip)
    κ_solid = maximum(diffusivity(tf.field)) / tf.field.capacity.reference
    return (; h, size = size(grid), uc.τ, τ_metal = 4κ_solid + 0.5, steps = tf.nsteps, r..., hot = hot.value, where = Tuple(hot.position),
            sink = mean_temperature(tf, sink), sink_min = minimum_temperature(tf, sink).value,
            sink_max = maximum_temperature(tf, sink).value, Q_chip = watts(chip), Q_sink = watts(sink), Q_out = -watts("outlet"),
            Q_in = watts("inlet"), umax = maximum(velocity(sim)), tf, uc)
end

function report(label, r)
    @printf("%s: %s, τ = %.4f, τ of the metal %.0f, %d steps, %.0f s, u_max %.3f\n", label, r.size, r.τ, r.τ_metal, r.steps, r.elapsed, r.umax)
    @printf("  hottest %.3f °C at (%.2f, %.2f, %.2f) mm (last 0.5 s %+.4f), R = %.2f K/W\n", r.hot, r.where..., r.drift, (r.hot - T_in) / P)
    @printf("  sink mean %.3f, min %.3f, max %.3f °C; heat into the air: sink %.4f W, chip %.4f W, sum %.5f W, outlet %.5f W, inlet %.1e W\n",
            r.sink, r.sink_min, r.sink_max, r.Q_sink, r.Q_chip, r.Q_sink + r.Q_chip, r.Q_out, r.Q_in)
    flush(stdout)
    return r
end

# ## 粗い格子(h = 1 mm、チュートリアルと同じ)での確認
#
# 1. 入口の格子速度(弱圧縮性の影響)

base = report("h = 1", conjugate(1.0))
for u_lattice in (0.1, 0.025)
    report("h = 1, u_lattice = $u_lattice", conjugate(1.0; u_lattice))
end

# 2. 固体の熱容量を 10 倍にしても定常の温度は変わらない(時間は長くかかる)

report("h = 1, 10 times the heat capacity", conjugate(1.0; C = 10.0, t = 60))

# 3. 一様な温度の極限。ヒートシンクとチップを同じ温度の壁(`WallTemperature`)にした計算では固体の中を解かない。
#    その熱流 `Q` から出る熱抵抗 `ΔT / Q` と、固体の伝導率を大きくした共役の計算の `(T - T_in) / P` を比べる

function isothermal(h; ΔT = 20.0, t = 10)
    sim, uc, grid = flow(h)
    wall = WallTemperature(T_in + ΔT)
    tf = ThermalFlow(sim, uc; κ = κ_air, Λ = 1 / 4, initial = T_in, geometry = fluid, grid, boundaries = (sink => wall, chip => wall, OPEN...))
    run!(tf, uc; t)
    return ΔT / to_physical(uc, :heat_flow, heat_flux(tf, sink) + heat_flux(tf, chip))
end
R_wall = isothermal(1.0)
good = report("h = 1, 100 times the conductivities", conjugate(1.0; k_sink = 2e4, k_chip = 2e4, t = 40))
@printf("thermal resistance: walls at one temperature %.3f K/W; very good conductors %.3f K/W (hottest), aluminium sink %.3f K/W (its mean)\n",
        R_wall, (good.hot - T_in) / P, (base.sink - T_in) / P)

# 4. 浮力(無視したもの)の影響

report("h = 1, with buoyancy", conjugate(1.0; buoyancy = true, t = 20))

# ## 格子を細かくする
#
# フィンの厚さは 2, 4, 6 節点、隙間は 4, 8, 12 節点。`u_lattice` は同じ(時間刻みは h に比例)。

rs = [base; [report("h = 1/$n", conjugate(1 / n)) for n in (2, 3)]]

# 1 次元の見積もり: チップの底からヒートシンクまで `P L / (2 k A)` = 2.5 K。底に最も近い節点は底から h/2 上なので
# `(1 - (h / 2L)²)` 倍になる

println("| h (mm) | grid | nodes across a fin / a gap / the chip | τ | steps | hottest (°C) | R (K/W) | sink mean (°C) | hottest - sink max (K) | heat into the air / P - 1 | time (s) |")
for r in rs
    @printf("| %.3g | %s | %d / %d / %d | %.3f | %d | %.2f | %.2f | %.2f | %.2f (1D: %.2f) | %+.3f %% | %.0f |\n", r.h, join(r.size, " × "),
            round(2 / r.h), round(4 / r.h), round(2 / r.h), r.τ, r.steps, r.hot, (r.hot - T_in) / P, r.sink, r.hot - r.sink_max,
            2.5 * (1 - (r.h / 4)^2), 100 * ((r.Q_chip + r.Q_sink) / P - 1), r.elapsed)
end
