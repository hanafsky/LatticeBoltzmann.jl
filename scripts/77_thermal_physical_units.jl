# # `ThermalFlow` を物理単位で作る: 1 次元の熱伝導での確認 (issue #191)
#
# 平行平板の間の静止した空気で、次の 2 つを厳密解(K)と比べる。
#
# 1. 下の壁から熱流束 q [W/m²]、上の壁は温度一定: T = T_w + q (H - y) / k
# 2. 両方の壁が温度一定、一様な発熱 s [W/m³]: T = T_w + s y (H - y) / (2k)
#
# 厳密解は SI の値だけから計算し、`to_lattice` は使わない。

using LatticeBoltzmann, Printf

const κ, ρ, c_p = 2.1e-5, 1.2, 1005.0      # 空気 [m²/s], [kg/m³], [J/(kg K)]
const k = κ * ρ * c_p                       # 熱伝導率 [W/(m K)]
const H, Tw = 0.01, 293.15                  # 板の間隔 [m]、壁の温度 [K]

function conduction(N; Λ, source, bottom)
    uc = UnitConverter(D2Q9(); L = H, U = 0.001, ν = 1.5e-5, ρ, c_p, N, τ = 1.0)
    sim = Simulation(D2Q9(), (2, N + 2); T = Float64, collision = TRT(ν = viscosity(uc)),
                     solid = (i, j) -> j == 1 || j == N + 2)
    tf = ThermalFlow(sim, uc; κ, Λ, initial = Tw, source,
                     boundaries = (((i, j) -> j == 1) => bottom, ((i, j) -> j == N + 2) => WallTemperature(Tw)))
    step!(tf, round(Int, to_lattice(uc, :time, 60.0)))
    return uc, tf
end

# 節点の位置は y = (j - 3/2) Δx
heights(N) = ((2:N+1) .- 1.5) .* (H / N)

q, s = 50.0, 2.0e4
for Λ in (nothing, 1 / 8, 1 / 6, 3 / 16, 1 / 4), N in (8, 16, 32)
    _, a = conduction(N; Λ, source = nothing, bottom = WallHeatFlux(q))
    _, b = conduction(N; Λ, source = s, bottom = WallTemperature(Tw))
    y = heights(N)
    Ta = @. Tw + q * (H - y) / k
    Tb = @. Tw + s * y * (H - y) / (2k)
    ea = maximum(abs, temperature(a)[1, 2:N+1] .- Ta) / (q * H / k)
    eb = maximum(abs, temperature(b)[1, 2:N+1] .- Tb) / (s * H^2 / 8k)
    @printf("Λ = %-7s N = %2d   flux: %.2e   source: %.2e  (最大誤差 / 温度差)\n",
            Λ === nothing ? "BGK" : string(round(Λ; digits = 4)), N, ea, eb)
end
@printf("温度差: 熱流束 %.3f K、発熱 %.3f K\n", q * H / k, s * H^2 / 8k)
