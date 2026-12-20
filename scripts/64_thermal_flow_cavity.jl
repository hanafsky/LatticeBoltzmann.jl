# # `ThermalFlow` で差温キャビティを解く(issue #191)
#
# scripts/30 と scripts/34 では、Boussinesq 近似の熱対流を部品の組み合わせで書いていた:
# 温度の `ScalarField`、毎ステップ `set_force!` で入れる節点ごとの浮力、利用者が書くループ。
# `ThermalFlow` はこれを 1 つの型にまとめる。`step!(tf)` 1 回で
#
# 1. 温度 `T^n` から浮力 `F^n = -β (T^n - T_ref) g` をデバイスの上で計算し(カーネル)、
# 2. 流れを n → n+1 進め、
# 3. 温度を新しい速度 `u^{n+1}` で n → n+1 進める。
#
# 手で書いたループと同じ順序である。このノートで確かめること:
#
# 1. scripts/34 の手で書いたループ(`wall_value` 版)と、同じステップ数のあとで一致する(丸め誤差まで。
#    温度の原点を 0 にした形ではビット単位まで。scripts/69 の修正のあとの注を参照)。
# 2. 定常の Nusselt 数が scripts/34 の値(Ra = 10⁴、H = 32 で 2.2540)と一致する。
# 3. Ra = 10³–10⁶ の平均 Nusselt 数を de Vahl Davis (1983) と比べる。
# 4. 時間のずらし方(浮力は `T^n`、温度は `u^{n+1}`)の誤差: 非定常の量で、拡散スケーリング
#    (Δt ∝ Δx²)の格子収束を測る。
#
# ## 参照値
#
# 平均 Nusselt 数。de Vahl Davis (1983) の値は、Gjesdal, Wasberg & Andreassen の報告
# (arXiv:physics/0305049、Table 1。de Vahl Davis と Hortmann et al. (1990) の値を並べている)で照合した:
#
# | Ra   | de Vahl Davis |
# |------|---------------|
# | 10⁴  | 2.243         |
# | 10⁵  | 4.519         |
# | 10⁶  | 8.800         |
#
# 同じ表の Hortmann et al. の値(Ra = 10⁴、10⁵、10⁶ で 2.245、4.522、8.825)はその報告自身の値と
# 同じ数字で、写し間違いの可能性があるので参考に留める。Ra = 10³ の 1.118 は照合できていない
# (上の表に Ra = 10³ が無い)。

using LatticeBoltzmann
using Printf

const LAT5 = D2Q5()

# ## 1 つのキャビティの組み立て
#
# 正方形の容器の左の壁を高温 `Th = 1`、右の壁を低温 `Tc = 0` に保ち、上下の壁は断熱。
# `Pr = ν/κ`、`Ra = g β ΔT H³ / (ν κ)`。速度の目安 `U₀ = √(gβΔT H)` を与えて `ν` を決める
# (`ν = U₀ H √(Pr/Ra)`、scripts/30 と同じ)。`scaling = :diffusive` では代わりに `ν` を固定する。

function cavity_parameters(Ra, H; Pr = 0.71, U0 = 0.1, ν = nothing)
    ν = ν === nothing ? U0 * H * sqrt(Pr / Ra) : ν
    κ = ν / Pr
    gβ = Ra * ν * κ / H^3          # ΔT = 1
    return (; ν, κ, gβ)
end

wallmask(N) = (i, j) -> i == 1 || i == N || j == 1 || j == N

# `ThermalFlow` 版。`force` は初期温度(熱伝導の解)の浮力で作る(scripts/34 と同じ)
function thermal_cavity(Ra, H; T = Float64, storage = nothing, backend = CPU(), kw...)
    p = cavity_parameters(Ra, H; kw...)
    N = H + 2
    wall = wallmask(N)
    T0(i, j) = 1 - (i - 1.5) / H
    F = zeros(T, N, N, 2)
    F[:, :, 2] .= [wall(i, j) ? 0.0 : p.gβ * (T0(i, j) - 0.5) for i in 1:N, j in 1:N]
    sim = Simulation(D2Q9(), (N, N); T, collision = TRT(ν = p.ν), solid = wall, force = F, storage, backend)
    hot = (i, j) -> i == 1 && 1 < j < N
    cold = (i, j) -> i == N && 1 < j < N
    tf = ThermalFlow(sim; κ = p.κ, Λ = 3 / 16, lattice = LAT5, initial = T0, T_ref = 0.5,
                     gravity = (0, -p.gβ), β = 1,
                     boundaries = (hot => WallTemperature(1.0), cold => WallTemperature(0.0)))
    return tf, hot, cold, p
end

# scripts/34 の手で書いたループ(`wall_value` 版)をそのまま写したもの
function handwritten_cavity(Ra, H, nsteps; T = Float64)
    p = cavity_parameters(Ra, H)
    Tm = 0.5
    N = H + 2
    wall = wallmask(N)
    T0(i, j) = 1 - (i - 1.5) / H
    F = zeros(T, N, N, 2)
    F[:, :, 2] .= [wall(i, j) ? 0.0 : p.gβ * (T0(i, j) - Tm) for i in 1:N, j in 1:N]
    sim = Simulation(D2Q9(), (N, N); T, collision = TRT(ν = p.ν), solid = wall, force = F)
    hotcold = (i, j) -> j == 1 || j == N ? nothing : i == 1 ? 1.0 : i == N ? 0.0 : nothing
    ## `ThermalFlow` は `T - T_ref` を移流する(`advect_deviation = true`、scripts/69)ので、同じにする
    field = ScalarField(sim; κ = p.κ, Λ = 3 / 16, lattice = LAT5, initial = T0, reference = Tm,
                        wall_value = hotcold, advect_deviation = true)
    for _ in 1:nsteps
        φ = scalar(field)
        @. F[:, :, 2] = p.gβ * (φ - Tm)
        set_force!(sim, F)
        step!(sim)
        step!(field, sim)
    end
    return sim, field
end

# 定常まで進める。1000 ステップでの高温の壁の Nu の変化が `tol` 未満で止める
function steady_nusselt(Ra, H; tol = 1e-7, maxsteps = 4_000_000, verbose = false, kw...)
    tf, hot, cold, p = thermal_cavity(Ra, H; kw...)
    Nu_old = Inf
    t = @elapsed while tf.nsteps < maxsteps
        step!(tf, 1000)
        Nu = nusselt(tf, hot; L = H, ΔT = 1)
        verbose && tf.nsteps % 50_000 == 0 && @printf("    step %8d  Nu = %.7f\n", tf.nsteps, Nu)
        abs(Nu - Nu_old) < tol && break
        Nu_old = Nu
    end
    return (; Nu_hot = nusselt(tf, hot; L = H, ΔT = 1), Nu_cold = -nusselt(tf, cold; L = H, ΔT = 1),
            steps = tf.nsteps, seconds = t, p.ν, tf)
end

# ## 1. 手で書いたループとの比較
#
# 同じ形で組み立てた 2 つを 5000 ステップ進め、温度と速度を比べる(`Float64`)。浮力の x 成分は
# どちらも正のゼロ。y 成分は、手で書いたループが `gβ (T - T_ref)`、`ThermalFlow` が field の
# `reference` からのずれ `T - T₀` に `T₀ - T_ref`(ここでは 0)を足したものから計算するので、丸め誤差だけ違う。

tf, hot, cold, _ = thermal_cavity(1e4, 32)
step!(tf, 5000)
sim_h, field_h = handwritten_cavity(1e4, 32, 5000)
same_T = temperature(tf) == scalar(field_h)
same_u = velocity(tf.flow) == velocity(sim_h)
@printf("5000 ステップ後: 温度 %s、速度 %s(差の最大 %.1e、%.1e)\n",
        same_T ? "一致" : "不一致", same_u ? "一致" : "不一致",
        maximum(abs, temperature(tf) .- scalar(field_h)), maximum(abs, velocity(tf.flow) .- velocity(sim_h)))
## 壁の熱流束: `nusselt` は壁ごとのリンクの和。D2Q5 には斜めのリンクが無いので、`boundary_flux` の列の和と同じ
fl = boundary_flux(tf.field)
@printf("Nu(高温): nusselt = %.12f、boundary_flux の列の和 = %.12f\n",
        nusselt(tf, hot; L = 32, ΔT = 1), sum(fl[2, :]) / (diffusivity(tf.field) * 1))

# 修正前の結果(Apple M2、CPU 4 スレッド): 温度も速度もビット単位で一致し、差の最大は 0。高温の壁の
# `nusselt` は `boundary_flux` の列の和と 12 桁まで同じ。
#
# 修正後(scripts/69、`ThermalFlow` が `T - T_ref` を移流し、浮力もそのずれから計算する): 差の最大は
# 温度 2.2e-16、速度 1.4e-17(丸め誤差)。温度を 0 の周りに置いた形(高温 0.5、低温 -0.5、`T_ref = 0`)では
# 今もビット単位で一致する(test/thermal.jl)。

# ## 2. 定常の Nusselt 数(Ra = 10⁴、H = 32)

r = steady_nusselt(1e4, 32)
@printf("Ra = 1e4、H = 32: Nu(高温) = %.6f、Nu(低温) = %.6f、%d ステップ(scripts/34 は 2.2540)\n",
        r.Nu_hot, r.Nu_cold, r.steps)

# 結果: Nu = 2.254020(高温)、2.254020(低温)、18000 ステップ。scripts/34 の 2.2540 と一致する。
#
# 修正後(scripts/69): Nu = 2.254023(高温)、2.254023(低温)、13000 ステップ(+1.4e-6)。移流する量が `T` から `T - 0.5` に変わり、弱圧縮性による
# 偽の湧き出し `-T₀ ∇·u` の原点が変わった分だけ動く。
# ループの中で Nu を測る時点(scripts/34 は流れを進めた直後、ここでは 1 ステップの終わり)と
# 定常の判定が少し違うので、一致するのは判定の幅(1000 ステップで 1e-7)の程度まで。

# ## 3. Ra = 10³–10⁶ と de Vahl Davis の値
#
# 格子は Ra ごとに 2 つか 3 つ。Ra = 10⁶ は境界層が薄いので H = 128 と 256。

const DVD = Dict(1e3 => NaN, 1e4 => 2.243, 1e5 => 4.519, 1e6 => 8.800)   # Ra = 1e3 は照合できていない
cases = ((1e3, (32, 64)), (1e4, (32, 64, 128)), (1e5, (64, 128)), (1e6, (128, 256)))
results = Dict{Tuple{Float64,Int},Any}()
println("\n   Ra      H    Nu(高温)  Nu(低温)  de Vahl Davis  差      steps    秒")
for (Ra, Hs) in cases, H in Hs
    res = steady_nusselt(Ra, H)
    results[(Ra, H)] = res
    @printf("  %.0e  %4d   %.4f    %.4f    %s  %s  %8d  %6.1f\n", Ra, H, res.Nu_hot, res.Nu_cold,
            isnan(DVD[Ra]) ? "  (未照合)" : @sprintf("%8.3f", DVD[Ra]),
            isnan(DVD[Ra]) ? "      " : @sprintf("%+.2f%%", 100 * (res.Nu_hot / DVD[Ra] - 1)), res.steps, res.seconds)
end
## 2 次収束なら差の比はおよそ 4
for Ra in (1e4,)
    a, b, c = (results[(Ra, H)].Nu_hot for H in (32, 64, 128))
    @printf("Ra = %.0e: 差の比 %.2f、Richardson 外挿 %.4f\n", Ra, (a - b) / (b - c), c + (c - b) / 3)
end

# ## 結果(Apple M2、CPU 4 スレッド、`Float64`)
#
# | Ra  | H   | Nu(高温) | Nu(低温) | de Vahl Davis | 差      | ステップ | 秒    |
# |-----|-----|----------|----------|---------------|---------|----------|-------|
# | 10³ | 32  | 1.1180   | 1.1180   | (未照合)      |         | 7000     | 0.3   |
# | 10³ | 64  | 1.1177   | 1.1177   | (未照合)      |         | 14000    | 1.9   |
# | 10⁴ | 32  | 2.2540   | 2.2540   | 2.243         | +0.49%  | 18000    | 0.8   |
# | 10⁴ | 64  | 2.2465   | 2.2465   | 2.243         | +0.16%  | 21000    | 2.8   |
# | 10⁴ | 128 | 2.2446   | 2.2446   | 2.243         | +0.07%  | 42000    | 10.4  |
# | 10⁵ | 64  | 4.5390   | 4.5390   | 4.519         | +0.44%  | 61000    | 4.1   |
# | 10⁵ | 128 | 4.5250   | 4.5250   | 4.519         | +0.13%  | 103000   | 31.7  |
# | 10⁶ | 128 | 8.8558   | 8.8558   | 8.800         | +0.63%  | 214000   | 74.8  |
# | 10⁶ | 256 | 8.8315   | 8.8315   | 8.800         | +0.36%  | 451000   | 394.0 |
#
# - 修正後(scripts/69)に再実行しても、表の Nu は 4 桁まで同じ(定常に達するステップ数は変わった:
#   Ra = 10⁴、H = 32 で 13000、Ra = 10⁶、H = 256 で 451000)。差の比 3.98、外挿 2.2440 も同じ。
# - Ra = 10⁴ の差の比は 3.98(2 次収束)、Richardson 外挿は 2.2440 で de Vahl Davis の 2.243 と 0.04% で合う。
#   H = 128 の 2.2446 は scripts/30 の値と同じ。
# - Ra = 10⁵、10⁶ も格子を細かくすると de Vahl Davis の値に近づく。Ra = 10⁶ の 2 点から 2 次収束を
#   仮定した外挿は 8.823(de Vahl Davis との差 +0.26%)。
# - 両側の壁の Nu は表の桁まで一致する(定常で熱が保存している)。
# - Ra = 10³ の 1.118 という参照値はよく引かれるが、照合した表に無いので比べていない。
