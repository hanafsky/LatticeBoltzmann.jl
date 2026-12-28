# # 節点ごとの力と開境界: 混合対流と、重力方向に成層した流出
#
# `force` を節点ごとに与えた `Simulation` で開境界(`velocity_bc`, `density_bc`)を使えるようにした
# (issue #191)。ここでは 3 つを測る。
#
# 1. 静水圧の柱: 離散の厳密解なので、丸め誤差だけが残るはず
# 2. 左右の壁の温度が違う鉛直流路の混合対流: 3 次式の厳密解に対する収束次数
# 3. 水平流路(重力が流れに直交)で、出口の密度を一定にしたときの誤差と、`T_ref` の選び方の影響

using LatticeBoltzmann
using Printf

# ## 1. 静水圧の柱
# 力 `F = (0, -g)`、下端は速度 0、上端は密度一定。`ρ(y) = 1 + 3 g (y_top - y)` が離散の厳密解。

function column(outflow; T = Float64, streaming = TwoGrid(), g = 1e-4, n = 5000)
    N = 24
    ρ0(i, j) = 1 + 3g * (N - j)
    sim = Simulation(D2Q9(), (4, N); T, collision = TRT(ν = 0.1), force = (i, j) -> (0.0, -g), streaming, outflow,
                     density = ρ0, velocity_bc = (i, j) -> j == 1 ? (0.0, 0.0) : nothing,
                     density_bc = (i, j) -> j == N ? 1.0 : nothing)
    step!(sim, n)
    return maximum(abs, velocity(sim)), maximum(abs, density(sim) .- [ρ0(i, j) for i in 1:4, j in 1:N])
end

println("hydrostatic column: max |u|, max |δρ|")
for o in (RegularizedOutflow(), AveragedOutflow(), ExtrapolatedOutflow(), AbsorbingOutflow())
    @printf("  %-22s %.2e %.2e\n", nameof(typeof(o)), column(o)...)
end
@printf("  %-22s %.2e %.2e\n", "EsotericPull", column(RegularizedOutflow(); streaming = EsotericPull())...)

# ## 2. 鉛直流路の混合対流
# 幅 `H`、`ξ = x/H`、左の壁の温度 1、右の壁 0、`T_ref = 1/2`。十分発達した流れでは `T = 1 - ξ`、
# `ν v'' = G - gβ (T - 1/2)`(`G` は圧力勾配)。平均流速を `U` とすると
# `v = 6 U ξ(1-ξ) + (gβ H²/ν) ξ(1-ξ)(1-2ξ)/12`。圧力は x によらないので、出口の密度一定と矛盾しない。
# `gβ H²/(ν U)`(= Gr/Re)を固定し、`U ∝ 1/H` とする(拡散スケーリング)。

function mixed_convection(H; GrRe = 60.0, ν = 0.1, Pr = 0.7, U = 0.32 / H, outflow = RegularizedOutflow(),
                          streaming = TwoGrid(), op = TRT(ν = ν), times = 2)
    N, L = H + 2, 2H
    ξ(i) = (i - 1.5) / H
    gβ = GrRe * ν * U / H^2
    v(i) = 6U * ξ(i) * (1 - ξ(i)) + GrRe * U * ξ(i) * (1 - ξ(i)) * (1 - 2ξ(i)) / 12
    wall(i, j) = i == 1 || i == N
    sim = Simulation(D2Q9(), (N, L); T = Float64, collision = op, streaming, outflow, solid = wall,
                     force = (i, j) -> wall(i, j) ? nothing : (0.0, gβ * (0.5 - ξ(i))),
                     velocity = (i, j) -> (0.0, v(i)), velocity_bc = (i, j) -> j == 1 ? (0.0, v(i)) : nothing,
                     density_bc = (i, j) -> j == L ? 1.0 : nothing)
    tf = ThermalFlow(sim; κ = ν / Pr, Λ = 3 / 16, gravity = (0, -gβ), T_ref = 0.5, initial = (i, j) -> 1 - ξ(i),
                     wall_value = (i, j) -> i == 1 ? 1.0 : i == N ? 0.0 : nothing,
                     inflow = (i, j) -> j == 1 && !wall(i, j) ? 1 - ξ(i) : nothing,
                     outflow = (i, j) -> j == L && !wall(i, j) ? true : nothing)
    step!(tf, round(Int, times * H^2 / ν))
    u, φ = velocity(sim), temperature(tf)
    err(j) = maximum(abs(u[i, j, 2] - v(i)) for i in 2:N-1) / U
    return (; mid = err(H), out = err(L), eT = maximum(abs(φ[i, H] - 1 + ξ(i)) for i in 2:N-1),
            vmin = minimum(v(i) for i in 2:N-1) / U, sim)
end

println("mixed convection: error / U at mid height, at the outlet, of T")
for o in (RegularizedOutflow(), AveragedOutflow(), ExtrapolatedOutflow(), AbsorbingOutflow())
    r = [mixed_convection(H; outflow = o) for H in (8, 16, 32)]
    @printf("  %-20s mid %s order %s | outlet %s | T %s\n", nameof(typeof(o)),
            join((@sprintf("%.2e", x.mid) for x in r), " "),
            join((@sprintf("%.2f", log2(r[k].mid / r[k+1].mid)) for k in 1:2), " "),
            join((@sprintf("%.2e", x.out) for x in r), " "), join((@sprintf("%.1e", x.eT) for x in r), " "))
end

# ## 3. 重力が流れに直交するとき
# 水平流路、重力は `-y`。温度が一様(= 入口温度)でも `T_ref` が違えば一様な力が残り、圧力は y 方向に
# 傾く。出口の密度を一定にするとこれと矛盾し、出口付近に偽の流れができる。`T_ref` = 入口温度なら力は 0。
# 下の壁を加熱して成層した流出では `T_ref` を合わせても矛盾が残るので、その大きさも測る(長い流路との差)。

function horizontal(L; H = 20, U = 0.05, ν = 0.05, Tref = 0.0, Twall = 0.0, gβ = 2e-5, n = 20_000, ρout = nothing)
    N = H + 2
    y(j) = (j - 1.5) / H
    wall(i, j) = j == 1 || j == N
    u0(j) = 6U * y(j) * (1 - y(j))
    sim = Simulation(D2Q9(), (L, N); T = Float64, collision = TRT(ν = ν), solid = wall, force = zeros(L, N, 2),
                     velocity = (i, j) -> (u0(j), 0.0), outflow = AbsorbingOutflow(),
                     velocity_bc = (i, j) -> i == 1 ? (u0(j), 0.0) : nothing,
                     density_bc = (i, j) -> i == L ? (ρout === nothing ? 1.0 : ρout(j)) : nothing)
    tf = ThermalFlow(sim; κ = ν, gravity = (0, -gβ), T_ref = Tref, initial = 0.0,
                     boundaries = (((i, j) -> j == 1) => WallTemperature(Twall), ((i, j) -> j == N) => WallTemperature(0.0),
                                   ((i, j) -> i == 1 && !wall(i, j)) => InletTemperature(0.0),
                                   ((i, j) -> i == L && !wall(i, j)) => OutletZeroGradient()))
    step!(tf, n)
    return velocity(sim) ./ U, u0.(2:N-1) ./ U
end

const gβ3, Hh = 2e-5, 20
## 出口の密度の分布: `∂ρ/∂y = 3 F_y`、`F_y = gβ (T(y) - T_ref)`。平均が 1 になるようにする。`y = (j - 1.5)/H`
uniform_rho(Tref) = j -> 1 + 3 * gβ3 * (0 - Tref) * Hh * ((j - 1.5) / Hh - 0.5)
function linear_rho(Tref)              # 十分発達した温度 `T = 1 - y`
    P(y) = (1 - Tref) * y - y^2 / 2    # `∫(T - T_ref) dy`
    mean = (1 - Tref) / 2 - 1 / 6
    return j -> 1 + 3 * gβ3 * Hh * (P((j - 1.5) / Hh) - mean)
end

println("horizontal channel, uniform temperature: max |u - u(T_ref = T_in)|/U per column, distance from the outlet")
uref, _ = horizontal(80)
columns(e) = join((@sprintf("%d: %.1e", d, e(80 - d)) for d in (0, 2, 5, 10, 20, 40)), "  ")
for (name, kw) in (("constant outlet density", (;)), ("hydrostatic outlet density", (; ρout = uniform_rho(0.5))))
    u, _ = horizontal(80; Tref = 0.5, kw...)
    @printf("  T_ref = T_in + 0.5, %-27s %s\n", name, columns(i -> maximum(abs, u[i, 2:21, :] .- uref[i, 2:21, :])))
end

println("horizontal channel, lower wall at 1, inflow at 0: difference from a channel twice as long")
b, _ = horizontal(160; Twall = 1.0, Tref = 0.5, n = 30_000)
for (Tref, name, ρout) in ((0.0, "constant", nothing), (0.5, "constant", nothing), (1.0, "constant", nothing),
                           (0.5, "hydrostatic", linear_rho(0.5)))
    a, _ = horizontal(80; Twall = 1.0, Tref, ρout)
    @printf("  T_ref = %.1f, %-12s %s\n", Tref, name, columns(i -> maximum(abs, a[i, 2:21, :] .- b[i, 2:21, :])))
end

# 結果: 効くのは「密度一定の出口での `T - T_ref`」。流入側は速度境界なので圧力を決めず、`T_ref` によらない。
# 流出の温度が入口温度に近ければ `T_ref` = 入口温度で偽の流れは消える。壁で加熱されて出口の温度が
# 変わるときは、`T_ref` を出口の平均温度に近づけるほうが誤差が小さい。出口の密度を静水圧の分布で
# 与えると、温度が一様なら 2 桁小さくなり、加熱された流れでは出口で 2 割ほど小さくなる(分布を十分発達した
# 温度から作ったので、発達途中の出口の温度とは合っていない)。
