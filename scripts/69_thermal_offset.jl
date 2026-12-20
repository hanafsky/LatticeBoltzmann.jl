# # 温度の原点をずらすと結果が変わる問題(issue #191 の続き)
#
# `ScalarField` は保存形 `∂φ/∂t + ∇·(φ u) = κ∇²φ` を解く(平衡分布 `w_q φ (1 + c_q·u/c_s²)`)。
# LBM の流れは弱圧縮性で `∇·u = O(Ma²)` は 0 でないので、温度全体に定数 `c` を足すと
# `-c ∇·u` という偽の湧き出しが入り、結果が温度の原点(°C か K か)に依存してしまう。
# チュートリアル cad_to_heat.md を書いていて見つかった。
#
# このノートで確かめること:
#
# 1. 修正前: 差温キャビティ(Ra = 10⁴、H = 32)で、すべての温度を `c` だけずらすと Nu が変わる。
# 2. 修正後: `ThermalFlow` は `reference` からのずれ `φ - φ₀` を移流する(`advect_deviation = true`)。
#    ずらしても、ずらし分を引いた温度と Nu が丸め誤差まで一致する。
# 3. 既存の使い方(`advect_deviation` を使わない `ScalarField`、NPP、原点 0 の `ThermalFlow`)は
#    修正の前後でビット単位まで一致する。
#
# 同じファイルを修正前と修正後のコードで実行し、結果を下に書き写した。

using LatticeBoltzmann
using Printf

# ## 1. ずらした差温キャビティ
#
# scripts/64 と同じキャビティ(左の壁が高温、右が低温、上下は断熱、Pr = 0.71、U₀ = 0.1)。
# 温度をすべて `c` だけずらす: 高温 `c + 1`、低温 `c`、`T_ref = c + 0.5`、初期値 `c + T0`。

function offset_cavity(c, Ra, H; T = Float64, reference = c + 0.5)
    Pr = 0.71
    ν = 0.1 * H * sqrt(Pr / Ra)
    κ = ν / Pr
    gβ = Ra * ν * κ / H^3
    N = H + 2
    wall = (i, j) -> i == 1 || i == N || j == 1 || j == N
    T0(i, j) = 1 - (i - 1.5) / H
    F = zeros(T, N, N, 2)
    F[:, :, 2] .= [wall(i, j) ? 0.0 : gβ * (T0(i, j) - 0.5) for i in 1:N, j in 1:N]
    sim = Simulation(D2Q9(), (N, N); T, collision = TRT(ν = ν), solid = wall, force = F)
    hot = (i, j) -> i == 1 && 1 < j < N
    cold = (i, j) -> i == N && 1 < j < N
    tf = ThermalFlow(sim; κ, Λ = 3 / 16, initial = (i, j) -> c + T0(i, j), T_ref = c + 0.5, reference,
                     gravity = (0, -gβ), boundaries = (hot => WallTemperature(c + 1.0), cold => WallTemperature(c)))
    return tf, hot, N
end

function offset_study(offsets; Ra = 1e4, H = 32, steps = 20_000, T = Float64)
    base = nothing
    rows = []
    for c in offsets
        tf, hot, N = offset_cavity(c, Ra, H; T)
        step!(tf, steps)
        θ = temperature(tf)[2:N-1, 2:N-1] .- c
        Nu = nusselt(tf, hot; L = H, ΔT = 1)
        base === nothing && (base = (θ, Nu))
        push!(rows, (c, Nu, maximum(abs, θ .- base[1]), Nu / base[2] - 1))
    end
    println("\n  $T, Ra = $Ra, H = $H, $steps steps")
    println("      c       Nu          max|θ - θ(c=0)|   Nu/Nu(c=0) - 1")
    for (c, Nu, dθ, dNu) in rows
        @printf("  %7.2f   %.7f   %.2e          %+.2e\n", c, Nu, dθ, dNu)
    end
    return rows
end

offset_study((0, 10, 30, 100, 300))
offset_study((0, 10, 30, 100, 300); T = Float32)
offset_study((0, 20, 293.15))
offset_study((0, 20, 293.15); T = Float32)

# ### 結果(Apple M2、CPU 4 スレッド、20000 ステップでほぼ定常)
#
# 修正前(保存形 `∇·(T u)`、`T_ref = reference = c + 0.5`。移流の原点は 0 なので、実効的なずれは `c + 0.5`):
#
# | c      | Nu (Float64) | Nu/Nu(0) - 1 | max\|θ - θ(0)\| | Nu (Float32) | Nu/Nu(0) - 1 |
# |--------|--------------|--------------|-----------------|--------------|--------------|
# | 0      | 2.2540200    | 0            | 0               | 2.2540666    | 0            |
# | 10     | 2.2526037    | -6.3e-4      | 7.1e-2          | 2.2530461    | -4.5e-4      |
# | 20     | 1.7141463    | -0.24        | 0.51            | 1.6962932    | -0.25        |
# | 30     | 0.6352717    | -0.72        | 1.17            | 0.6348883    | -0.72        |
# | 100    | -0.1316350   | -1.06        | 2.49            | -0.1311276   | -1.06        |
# | 293.15 | NaN          |              |                 | NaN          |              |
# | 300    | NaN          |              |                 | NaN          |              |
#
# 温度の原点が °C と K の違い程度でも、結果が使えなくなる(c = 20 で Nu が 24 % 下がる)。
#
# 修正後(`ThermalFlow` の field は `advect_deviation = true`、`reference = T_ref`):
#
# | c      | Nu (Float64) | Nu/Nu(0) - 1 | max\|θ - θ(0)\| | Nu (Float32) | Nu/Nu(0) - 1 | max\|θ - θ(0)\| (Float32) |
# |--------|--------------|--------------|-----------------|--------------|--------------|---------------------------|
# | 0      | 2.2540232    | 0            | 0               | 2.2540180    | 0            | 0                         |
# | 10     | 2.2540232    | 0            | 8.9e-16         | 2.2540180    | 0            | 4.8e-7                    |
# | 20     | 2.2540232    | 0            | 1.8e-15         | 2.2540180    | 0            | 9.5e-7                    |
# | 30     | 2.2540232    | 0            | 1.8e-15         | 2.2540180    | 0            | 9.5e-7                    |
# | 100    | 2.2540232    | 0            | 7.1e-15         | 2.2540180    | 0            | 3.8e-6                    |
# | 293.15 | 2.2540232    | 0            | 2.8e-14         | 2.2540305    | +5.6e-6      | 1.5e-5                    |
# | 300    | 2.2540232    | 0            | 2.8e-14         | 2.2540180    | 0            | 1.5e-5                    |
#
# - `Float64`: Nu は表示した桁まで同じ。温度の差は `temperature(tf)` が返す `T₀ + (T - T₀)` の丸め
#   (ulp(300) ≈ 5.7e-14)だけ。
# - `Float32`: 温度の差は同じく `Float32` の ulp(c)/2 程度(c = 300 で ulp = 3.1e-5)。分布関数はずれ
#   `T - T₀` を持つ。c + 0.5 が `Float32` で厳密に表せる c では境界の値のずれ `T_w - T₀` も厳密に
#   c = 0 と同じで(初期値は倍精度の丸めだけ違う)、Nu は表示した桁まで同じ。
#   c = 293.15 では `T₀` の丸めで、ずれがすべて c = 0 から `293.65 - Float32(293.65)` だけずれた値になり、
#   `Float32` の丸め方が変わって Nu が 5.6e-6 動く。`Float32` と `Float64` の Nu の差(2.3e-6)の 2 倍程度で、
#   `Float32` の丸め誤差の範囲。
# - c = 0 の Nu が 2.2540200 → 2.2540232(+1.4e-6)と動いたのは、移流する量が `T` から `T - 0.5`
#   に変わったため(偽の湧き出しの原点が 0 から `T_ref` = 0.5 に移った)。0.5 を中心に対称な温度では
#   この形の方が対称性(高温と低温の入れ替え)を保つ。
# - `ThermalFlow` の浮力は、`T₀ - T_ref` を倍精度で引いてから丸めた定数をずれに足して計算する。
#   これを `T_ref` を丸めてから引くと、`Float32`、c = 293.15 で Nu が 1.0e-5 動いた(`T_ref` の丸め
#   誤差 1.2e-5 が壁の温度との間の非対称になる)。
# - `advect_deviation` では初期値のずれも、境界の値と同じく `T` に丸めた `reference` から取る(3 節)。

# ## 2. 既存の使い方のチェックサム
#
# 分布関数・温度・速度のビット列のハッシュ。修正の前後で同じなら、その経路の結果はビット単位で
# 変わっていない。

bits(A) = hash(reinterpret(UInt64, vec(Float64.(Array(A)))))   # Float32 → Float64 は厳密

# (a) `ScalarField` 単体、`reference = 1`、発散のある速度場、境界条件なし(test/scalar.jl と同じ形)
function case_scalar(T)
    dims = (16, 16)
    solid = (I...) -> sum(abs2, I .- 8.5) < 3.2^2 || I[end] == 1
    velocity = (I...) -> ntuple(d -> 0.05 * sin(2π * I[mod1(d + 1, 2)] / 16) + 0.03 * sin(2π * I[d] / 16), 2)
    f = ScalarField(D2Q5(), dims; κ = 0.08, Λ = 1 / 4, T, solid, reference = 1, velocity,
                    initial = (I...) -> 1 + 0.5 * sin(2π * I[1] / 16))
    step!(f, 300)
    return bits(f.g)
end

# (b) 境界条件と湧き出しのある `ScalarField`(`reference = 0.5`、流れに乗せる)
function case_scalar_bc(T)
    nx, N = 24, 10
    wall = (i, j) -> j == 1 || j == N
    sim = Simulation(D2Q9(), (nx, N); T, collision = TRT(ν = 0.05), solid = wall,
                     velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.03, 0.0) : nothing,
                     density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing,
                     velocity = (i, j) -> wall(i, j) ? nothing : (0.03, 0.0))
    f = ScalarField(sim; κ = 0.05, reference = 0.5, initial = 0.2, source = 1e-4,
                    wall_value = 1.0, inflow = (i, j) -> i == 1 ? 0.2 : nothing,
                    outflow = (i, j) -> i == nx ? true : nothing)
    for _ in 1:300
        step!(sim)
        step!(f, sim)
    end
    return bits(f.g)
end

# (c) NPP: 帯電した平板の間の電気浸透流(test/electrokinetics.jl と同じ形、`reference = c₀`)
function case_npp()
    λ, ζ, E₀, ν, c₀, κ = 4.0, 1.0, 0.05, 1 / 6, 1e-4, 0.05
    n = 34
    ε = 2λ^2 * c₀
    wall(i, j) = j == 1 || j == n
    sim = Simulation(D2Q9(), (1, n); T = Float64, collision = TRT(ν = ν), solid = wall, force = zeros(1, n, 2))
    init(s) = (i, j) -> c₀ * exp(-s * ζ * exp(-min(j - 1.5, n - 0.5 - j) / λ))
    cation = ScalarField(sim; κ, reference = c₀, initial = init(1))
    anion = ScalarField(sim; κ, reference = c₀, initial = init(-1))
    poisson = PoissonSolver(sim; ε, wall_value = ζ)
    sys = NernstPlanckPoisson(sim, (cation => 1, anion => -1), poisson; applied_field = (E₀, 0.0))
    step!(sys, 500)
    return bits(cation.g), bits(anion.g), bits(velocity(sim))
end

# (d) `ThermalFlow` で温度の原点が 0 のもの: 中心 0 のキャビティ(高温 0.5、低温 -0.5、`T_ref = 0`)と、
# 入口と出口のある強制対流(初期値 0、入口 0、壁 1)
function case_thermal_centred(T)
    tf, hot, N = offset_cavity(-0.5, 1e4, 16; T)
    step!(tf, 400)
    return bits(tf.field.g), bits(velocity(tf.flow))
end

function case_thermal_duct(T)
    nx, N = 24, 10
    wall = (i, j) -> j == 1 || j == N
    sim = Simulation(D2Q9(), (nx, N); T, collision = TRT(ν = 0.05), solid = wall,
                     velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.03, 0.0) : nothing,
                     density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing,
                     velocity = (i, j) -> wall(i, j) ? nothing : (0.03, 0.0))
    inlet, outlet = (i, j) -> i == 1 && !wall(i, j), (i, j) -> i == nx && !wall(i, j)
    tf = ThermalFlow(sim; κ = 0.05, initial = 0.0,
                     boundaries = (wall => WallTemperature(1.0), inlet => InletTemperature(0.0),
                                   outlet => OutletZeroGradient()))
    step!(tf, 500)
    return bits(tf.field.g)
end

checks = [
    "ScalarField reference=1 Float64" => case_scalar(Float64),
    "ScalarField reference=1 Float32" => case_scalar(Float32),
    "ScalarField bc+source Float64" => case_scalar_bc(Float64),
    "ScalarField bc+source Float32" => case_scalar_bc(Float32),
    "NPP electroosmotic" => case_npp(),
    "ThermalFlow centred cavity Float64" => case_thermal_centred(Float64),
    "ThermalFlow centred cavity Float32" => case_thermal_centred(Float32),
    "ThermalFlow duct Float64" => case_thermal_duct(Float64),
    "ThermalFlow duct Float32" => case_thermal_duct(Float32),
]
for (name, h) in checks
    @printf("  %-36s %s\n", name, h isa Tuple ? join(string.(h, base = 16), " ") : string(h, base = 16))
end

# ### 結果
#
# 修正の前と後で、すべてのハッシュが一致した:
#
# ```
# ScalarField reference=1 Float64      9a7923e232e93deb
# ScalarField reference=1 Float32      1229c815fefb3d3c
# ScalarField bc+source Float64        bde0377b54bed3ea
# ScalarField bc+source Float32        acf4cd0409faafc4
# NPP electroosmotic                   d4c57a1202977ce9 32f7ed8baeb8b5c4 51785a42d8511e90
# ThermalFlow centred cavity Float64   5682d1101a941466 d1c9e1fb2a6010bd
# ThermalFlow centred cavity Float32   1fd6e5324af338f3 6237109e2ee4bcb2
# ThermalFlow duct Float64             dd673e2d20149649
# ThermalFlow duct Float32             3316bc366dbad94
# ```
#
# `advect_deviation = false`(既定)の `ScalarField` は、ステップのカーネルに `reference` をそのまま渡す
# ので、計算は以前と同じ演算になる。`ThermalFlow` で `reference = T_ref = 0` のとき(中心 0 のキャビティ、
# 初期値 0 のダクト)は、ずれを移流する形と保存形が同じ演算になり、浮力 `(T - T₀) + (T₀ - T_ref)` も
# `(T₀ + (T - T₀)) - T_ref` と同じ値になる。原点が 0 でない `ThermalFlow`(`T_ref = 0.5` のキャビティなど)は、
# 修正そのものなので結果が変わる(上の Nu 2.2540200 → 2.2540232)。
#
# ハッシュは CPU のアーキテクチャで変わりうるので、テストには入れていない。テストでは同じ計算になる
# 2 つの経路(`reference = 0` での `advect_deviation` の有無、手で書いたループ)を比べる。

# ## 3. 等温の箱(codex のレビューの指摘)
#
# `Float32` で初期値、壁の温度、`T_ref` がすべて 293.15 の閉じた箱。浮力は 0 で、流れは静止したまま、
# 壁の熱流束も 0 のはず。初期値のずれを丸める前の `reference` から取り、壁の値のずれを丸めた
# `reference` から取ると、6.1e-6 K の差が偽の熱流束と浮力になる。

function isothermal_box(T; Tw = 293.15, n = 100)
    N = 18
    box = Simulation(D2Q9(), (N, N); T, collision = TRT(ν = 0.05), solid = (i, j) -> i in (1, N) || j in (1, N),
                     force = zeros(T, N, N, 2))
    iso = ThermalFlow(box; κ = 0.05, T_ref = Tw, initial = Tw, gravity = (0, -1e-3),
                      boundaries = (((i, j) -> true) => WallTemperature(Tw),))
    g0 = copy(Array(iso.field.g))
    step!(iso, n)
    return (; umax = maximum(abs, velocity(box)), Q = heat_flux(iso, (i, j) -> true),
            dev = extrema(sum(Array(iso.field.g); dims = 3)[2:N-1, 2:N-1]),
            wall = Array(iso.field.boundary.value)[1, 5], g0 = g0[5, 5, :], offset = iso.offset)
end

isothermal_box(Float32)

show(isothermal_box(Float32)); println()
show(isothermal_box(Float64)); println()

# 結果: `Float32` で速度は厳密に 0、壁の熱流束も 0(ずれは全節点で 6.1035157e-6 = 293.15 - Float32(293.15)、
# 浮力の定数がちょうどその符号違い)。初期値のずれを丸める前の `reference` から取っていたとき(codex の指摘の前)は、
# 100 ステップで速度 1.0e-7、熱流束 3.3e-6 が出ていた。`Float64` ではずれも 0。

# ## 4. テストの許容誤差の余裕(test/thermal.jl と同じ H = 16、3000 ステップ)

function test_margins(T; H = 16, n = 3000)
    run(c; kw...) = (tf = first(offset_cavity(c, 1e4, H; T, kw...)); step!(tf, n); tf)
    N = H + 2
    hot = (i, j) -> i == 1 && 1 < j < N
    b = run(0)
    θ0, Nu0, u0 = temperature(b)[2:N-1, 2:N-1], nusselt(b, hot; L = H, ΔT = 1), velocity(b.flow)
    for c in (20, 293.15)
        tf = run(c)
        @printf("  %s c = %6.2f: max|θ - θ0| = %.2e, Nu/Nu0 - 1 = %+.2e, |u - u0|/|u0| = %.2e\n", T, c,
                maximum(abs, temperature(tf)[2:N-1, 2:N-1] .- c .- θ0), nusselt(tf, hot; L = H, ΔT = 1) / Nu0 - 1,
                sqrt(sum(abs2, velocity(tf.flow) .- u0) / sum(abs2, u0)))
    end
end

test_margins(Float64)
test_margins(Float32)

# 結果:
#
# ```
# Float64 c =  20.00: max|θ - θ0| = 1.78e-15, Nu/Nu0 - 1 = +0.00e+00, |u - u0|/|u0| = 0.00e+00
# Float64 c = 293.15: max|θ - θ0| = 2.84e-14, Nu/Nu0 - 1 = +0.00e+00, |u - u0|/|u0| = 0.00e+00
# Float32 c =  20.00: max|θ - θ0| = 9.54e-07, Nu/Nu0 - 1 = +0.00e+00, |u - u0|/|u0| = 0.00e+00
# Float32 c = 293.15: max|θ - θ0| = 1.53e-05, Nu/Nu0 - 1 = +1.37e-06, |u - u0|/|u0| = 3.96e-07
# ```
#
# テストの許容誤差(`Float64`: 温度 1e-12、Nu と速度 1e-12。`Float32`: 温度 1e-4、Nu と速度 1e-5)に
# 対して 7 倍以上の余裕がある。`Float32` の温度の差は `temperature(tf)` が `T₀ + (T - T₀)` を単精度で返す
# ときの丸め(ulp(293) = 3.1e-5 の半分)で決まる。
