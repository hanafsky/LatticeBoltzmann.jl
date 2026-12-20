# # build123d の発熱ブロックをダクトの空気で冷やす(issue #191)
#
# チュートリアル「From build123d to heat transfer」(docs/src/tutorials/cad_to_heat.md)の計算を、
# 格子を変えて繰り返すノート。形状は `python/examples/heated_block.py` で作った
# `test/data/heated_block`(60 × 20 × 20 mm のダクトの床に 10 × 10 × 5 mm のブロック)。
#
# - 流れ: 空気(ν = 1.5e-5 m²/s)、一様流入 U = 0.05 m/s。ダクトの高さ H = 20 mm で Re = 66.7、
#   ブロックの高さで 16.7。強制対流のみ(`gravity = nothing`)。
# - 温度: Pr = 0.71(κ = ν / 0.71)。ブロックの 5 面を 60 °C、入口 20 °C、出口は勾配ゼロ、他の壁は断熱。
# - 格子: h = 1 mm と 0.5 mm。ブロックの面はどちらでもセルの面に乗るので、半分の位置の
#   bounce-back の壁がちょうどブロックの面になる(階段近似の誤差がない)。
# - 音響スケーリング(u_lattice = 0.05 を固定)。h を半分にすると ν_lattice が倍になり、時間刻みも半分。
#
# 確かめること:
#
# 1. 定常に達したか(ブロックの熱流の時間変化)
# 2. Nusselt 数とブロックの熱流(W)、出口の混合平均温度
# 3. 熱の収支: (a) 境界を通る熱流の総和(離散的に保存されるはず)、
#    (b) ブロックの熱流と、出口でのエンタルピー流の増加 Σ uₓ (T - T_in)
# 4. 2 つの格子の差
#
# ## 結論(Apple M2、CPU 8 スレッド、Float32、通過時間 4 回)
#
# | h (mm) | 格子 | τ | τ_T | Q_block (W) | Nu | 出口の混合平均 (°C) | 出口の単純平均 (°C) | 収支 | 時間 (s) |
# |---|---|---|---|---|---|---|---|---|---|
# | 1 | 62 × 22 × 22 | 0.545 | 0.585 | 0.1292 | 4.225 | 25.25 | 25.64 | -0.03 % | 6 |
# | 0.5 | 122 × 42 × 42 | 0.590 | 0.669 | 0.1257 | 4.110 | 25.10 | 25.52 | +0.00 % | 55 |
#
# - Nu は h = 1 → 0.5 で -2.7 %。ブロックの濡れ面積は軸方向のリンクの数で両方とも 300 mm²(CAD と一致)。
# - 収支: 境界の熱流の総和は 1e-5 W 以下(= 次のステップの熱量の変化)。出口での Σ uₓ (T - T_in) は
#   ブロックの熱流と 0.03 % 以内。
# - 温度の原点: 入口との差、°C、K のどれで解いても、表示した桁まで同じ結果になる(scripts/69 の修正のあと。
#   field は `reference` からのずれ `T - T₀` を移流し、`T₀` は `T_ref`(ここでは入口の温度)になる)。
#   修正前は保存形の移流 ∇·(uT) と弱圧縮性の流れでの ∇·u ≠ 0 の組み合わせで、°C のまま(入口 20、
#   ブロック 60)だと最低温度 19.07 °C(入口より冷たい)、収支 -7.7 %、Q は +0.7 %。K だと最低 6.4 °C、
#   Q は +11 %、収支は -103 % で使えなかった。そのため入口との差で解いていた。
# - 流出が既定の `RegularizedOutflow` だと周期 2 の振動が残り、出口の熱流がステップごとに ±0.01 W 振れる。
#   `AveragedOutflow` では残らない。Q そのものは同じ。

using LatticeBoltzmann
using Printf

const DATA = joinpath(pkgdir(LatticeBoltzmann), "test", "data", "heated_block")

# 物性値(空気、20 °C 付近)と条件
const ν_air, κ_air = 1.5e-5, 1.5e-5 / 0.71     # m²/s
const ρ_air, cp_air = 1.2, 1005.0             # kg/m³, J/(kg K)
const U_in, T_in, T_block = 0.05, 20.0, 60.0  # m/s, °C, °C
const H_duct, H_block, L_block = 0.02, 0.005, 0.01   # m

# ## 1 つの計算
#
# `h` は mm。流れの時間はダクトの長さを通り抜ける時間(60 mm / U = 1.2 s)の `flowthroughs` 倍。

function heated_block(h; flowthroughs = 4, nsamples = 8, T = Float32, backend = CPU(), verbose = true,
                      offset = T_in, outflow = AveragedOutflow())
    geom = read_geometry(DATA)
    grid = Grid(geom; spacing = h)
    solid = solid_mask(geom, grid)
    inlet = region_nodes(geom, grid, "inlet")
    outlet = region_nodes(geom, grid, "outlet")
    uc = UnitConverter(D3Q19(); L = H_duct, U = U_in, ν = ν_air, ρ = ρ_air, N = H_duct / (h * 1e-3),
                       u_lattice = 0.05)
    th = scalar_parameters(uc, κ_air)
    u = uc.u_lattice
    sim = Simulation(D3Q19(), size(grid); T, backend, collision = TRT(ν = viscosity(uc)), solid,
                     velocity = (I...) -> solid[I...] ? (0, 0, 0) : (u, 0, 0),
                     velocity_bc = (I...) -> inlet[I...] ? (u, 0, 0) : nothing,
                     density_bc = (I...) -> outlet[I...] ? 1 : nothing, outflow)
    ## 温度は `offset` を引いた値で解く(offset = T_in なら入口が 0)。結果には offset を足して戻す
    tf = ThermalFlow(sim; κ = th.κ, T_ref = T_in - offset, geometry = geom, grid,
                     boundaries = ("block" => WallTemperature(T_block - offset),
                                   "inlet" => InletTemperature(T_in - offset),
                                   "outlet" => OutletZeroGradient()))
    nsteps = round(Int, flowthroughs * to_lattice(uc, :time, 0.06 / U_in))
    W = ρ_air * cp_air * uc.Δx^3 / uc.Δt          # lattice heat flow → W
    history = NamedTuple[]
    t0 = time()
    for s in 1:nsamples
        step!(tf, s * nsteps ÷ nsamples - tf.nsteps)
        Q = heat_flux(tf, "block")
        push!(history, (; step = tf.nsteps, t = tf.nsteps * uc.Δt, Q = Q * W))
        verbose && @printf("  step %6d (t = %.2f s): Q_block = %.5f W\n", tf.nsteps, tf.nsteps * uc.Δt, Q * W)
    end
    elapsed = time() - t0
    ## 結果
    Qb = heat_flux(tf, "block")
    Qin, Qout, Qw = heat_flux(tf, "inlet"), heat_flux(tf, "outlet"), heat_flux(tf, "wall")
    Nu = nusselt(tf, "block"; L = L_block / uc.Δx, ΔT = T_block - T_in)
    _, links = LatticeBoltzmann._heat_flux(tf, LatticeBoltzmann._selection(tf, "block")...)
    Tf = temperature(tf) .+ offset
    U3 = velocity(sim)
    ux = U3[:, :, :, 1]
    ## 出口の節点、および出口から 5 mm 上流の断面での Σ uₓ (T - T_in)(スカラーの移流の流束。ρ は掛けない)
    upstream5 = circshift(outlet, (-round(Int, 5 / h), 0, 0))
    enthalpy(mask) = sum(Float64(ux[I]) * (Tf[I] - T_in) for I in findall(mask))
    bulk = T_in + enthalpy(outlet) / sum(Float64(ux[I]) for I in findall(outlet))
    ## ここまでの量はすべて nsteps ステップ目のもの。境界を通る熱流の総和だけは、続くもう 1 ステップでも
    ## 求める(周期 2 の振動を見るため)。返す `tf` はそのあとの nsteps + 1 ステップ目
    total(tf) = heat_flux(tf, "block") + heat_flux(tf, "inlet") + heat_flux(tf, "outlet") + heat_flux(tf, "wall")
    result = (; h, size = size(grid), τ = uc.τ, τT = th.τ, Re = uc.Re, Pe = th.Pe, nsteps = tf.nsteps,
              elapsed, Q = Qb * W, Nu, links, area = links * (h^2), Qin = Qin * W, Qout = Qout * W, Qw = Qw * W,
              sum1 = total(tf) * W, enthalpy = enthalpy(outlet) * W, enthalpy5 = enthalpy(upstream5) * W, bulk,
              mean_out = mean_temperature(tf, "outlet") + offset, Tmin = minimum(Tf[.!solid]),
              volume = count(!, solid) * h^3, history, grid, geom)
    step!(tf)
    return (; result..., sum2 = total(tf) * W, tf)
end

function report(r)
    @printf("h = %g: %s, τ = %.4f, τ_T = %.4f, Re = %.1f, Pe = %.1f, %d steps, %.1f s\n",
            r.h, r.size, r.τ, r.τT, r.Re, r.Pe, r.nsteps, r.elapsed)
    @printf("  fluid volume %.1f mm³ (CAD 23500), block area from axial links %.1f mm² (CAD 300)\n", r.volume, r.area)
    @printf("  Q_block = %.5f W, Nu = %.4f, outlet bulk %.3f °C, mean %.3f °C, min T %.3f °C\n",
            r.Q, r.Nu, r.bulk, r.mean_out, r.Tmin)
    @printf("  inlet %.5f W, outlet %.5f W, wall %.2e W, sum of the boundaries %.2e / %.2e W\n",
            r.Qin, r.Qout, r.Qw, r.sum1, r.sum2)
    @printf("  Σ uₓ (T - T_in) at the outlet %.5f W (%+.2f %%), 5 mm upstream %.5f W (%+.2f %%)\n",
            r.enthalpy, 100 * (r.enthalpy / r.Q - 1), r.enthalpy5, 100 * (r.enthalpy5 / r.Q - 1))
end


# ## h = 1 mm(チュートリアルの格子): 温度のずらし方と流出の扱い
#
# 1. 温度を入口との差で解く(`offset = T_in`、入口 0、ブロック 40)。以前のチュートリアルの設定。
# 2. 温度を °C のまま解く(`offset = 0`、入口 20、ブロック 60)。今のチュートリアルの設定。
# 3. 温度を K で解く(`offset = -273.15`)。
# 4. 1 と同じで、流出を既定の `RegularizedOutflow` にする。
#
# 修正前、温度の式は保存形 ∂T/∂t + ∇·(uT) = κ∇²T で解かれていた。格子の流れは弱圧縮性で、ダクトの
# 圧力降下の分だけ密度が下がり(このダクトでは入口で ρ ≈ 1.02)、∇·u ≠ 0 になる。T = T_in + θ と書くと
# ∂θ/∂t + ∇·(uθ) = κ∇²θ - T_in ∇·u で、T_in が大きいほど偽の吸熱源 -T_in ∇·u が大きい。
# 一様な温度 T_in のままの流れが解にならず、入口より冷たい空気ができていた。
# 修正後の `ThermalFlow` は T - T₀(T₀ = reference = T_ref)を移流する: ∂T/∂t + ∇·(u(T - T₀)) = κ∇²T。
# 1–3 はどれも T₀ = 入口の温度なので、同じ計算を丸め誤差まで再現する(下の出力で 3 つの結果が同じ)。
# 非保存形で見ると -θ∇·u が残るので、弱圧縮性の影響がまったく無くなるわけではない。

r1 = heated_block(1.0; verbose = false); report(r1)
r1_c = heated_block(1.0; offset = 0.0, verbose = false); report(r1_c)
r1_k = heated_block(1.0; offset = -273.15, verbose = false); report(r1_k)
r1_r = heated_block(1.0; outflow = RegularizedOutflow(), verbose = false); report(r1_r)

# 1 の時間履歴(ブロックの熱流 W)。3000 ステップ(2.5 回の通過)で最後の値と 0.1 % 以内。

for x in r1.history
    @printf("  step %5d  t = %.2f s  Q = %.6f W\n", x.step, x.t, x.Q)
end

# 流出が `RegularizedOutflow` だと、出口に周期 2 の振動が残る(ドキュメントの Boundaries and geometry
# の節)。熱流はステップごとに ±1e-2 W 振れ、出口の節点での Σ uₓ (T - T_in) は 2 % ずれる。
# `AveragedOutflow` では振動が減衰し、境界の熱流の総和は 1e-5 W 程度(ブロックの熱流の 0.03 %)。

# ## h = 0.5 mm
#
# 音響スケーリングなので、ステップ数は倍(同じ物理時間)。

r2 = heated_block(0.5; verbose = false); report(r2)
for x in r2.history
    @printf("  step %5d  t = %.2f s  Q = %.6f W\n", x.step, x.t, x.Q)
end

# ## まとめ

println("| h (mm) | grid | τ | τ_T | steps | Q_block (W) | Nu | outlet bulk (°C) | outlet mean (°C) | balance | time (s) |")
for r in (r1, r2)
    @printf("| %g | %s | %.3f | %.3f | %d | %.4f | %.3f | %.2f | %.2f | %+.2f %% | %.0f |\n", r.h,
            join(r.size, " × "), r.τ, r.τT, r.nsteps, r.Q, r.Nu, r.bulk, r.mean_out,
            100 * (r.enthalpy / r.Q - 1), r.elapsed)
end
@printf("Nu: h = 1 → 0.5 で %+.2f %%\n", 100 * (r2.Nu / r1.Nu - 1))
