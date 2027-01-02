# # 格子の細分化の検証: 3 次元、単精度、GPU(#122)
#
# `RefinedSimulation`(`src/refinement.jl`)で、一様流に乗せた Taylor–Green 渦を、角のある矩形・直方体に通す。
# 一様な細かい格子との差を、速度と圧力について見る。流速と Re を固定し、`ν ∝ N` とする。
#
# 実行: `julia -t 2 --project=scripts scripts/91_refined_simulation.jl D3Q19 cpu`

using LatticeBoltzmann
using Printf

childmean(u, X::CartesianIndex{D}) where {D} =
    sum(u[CartesianIndex(2 .* Tuple(X) .- 1 .+ b), :] for b in Iterators.product(ntuple(_ -> 0:1, D)...)) ./ 2^D

# 速度と圧力 `(ρ - 1)/3`
fields(ρ, u) = cat(Float64.(u), (Float64.(ρ) .- 1) ./ 3; dims = ndims(u))

function vortex(lat, N; T, backend, levels = 1, U = 0.05, a = 0.03, Re = 100)
    D = spacedim(lat); k = 2π / N; ν = a * N / Re; n = round(Int, N / U)
    drift = (U, 0.3U, 0.2U)[1:D]
    cz(x) = D == 3 ? cos(k * x[3]) : 1.0
    vel(x...) = drift .+ (a * sin(k * x[1]) * cos(k * x[2]) * cz(x), -a * cos(k * x[1]) * sin(k * x[2]) * cz(x), 0.0)[1:D]
    rho(x...) = 1 + 3a^2 * (D == 3 ? (cos(2k * x[3]) + 2) / 16 : 1 / 4) * (cos(2k * x[1]) + cos(2k * x[2]))
    op(s) = RecursiveRegularized(ν = s * ν)
    function uniform(s)
        at(f) = (I...) -> f(((I .- 0.5) ./ s)...)
        fine = Simulation(lat, ntuple(_ -> s * N, D); collision = op(s), T, backend, velocity = at(vel), density = at(rho))
        step!(fine, s * n)
        return fields(density(fine), velocity(fine))
    end
    box = ntuple(_ -> N÷4+1:3N÷4, D); at0(f) = (I...) -> f((I .- 0.5)...)
    sim = RefinedSimulation(lat, ntuple(_ -> N, D); collision = op(1), T, backend, refine = (box,), velocity = at0(vel), density = at0(rho))
    step!(sim, n)
    uf = uniform(2); uc = uniform(1); e = zeros(3); ec = zeros(3)
    parts(d) = [sum(abs2, d[1:D]), d[D+1]^2, d[D+1]]
    r0 = fields(density(sim, 0), velocity(sim, 0)); act = active_nodes(sim, 0)
    for X in CartesianIndices(act)
        m = childmean(uf, X); ec .+= 2^D .* parts(uc[X, :] .- m); act[X] && (e .+= 2^D .* parts(r0[X, :] .- m))
    end
    r1 = fields(density(sim, 1), velocity(sim, 1)); act = active_nodes(sim, 1)
    for I in CartesianIndices(act)
        act[I] && (e .+= parts(r1[I, :] .- uf[CartesianIndex(Tuple(I) .- 1 .+ 2 .* (first.(box) .- 1)), :]))
    end
    V = (2N)^D; rms(e) = (sqrt(e[1] / V) / a, sqrt(e[2] / V - (e[3] / V)^2) / a^2, e[3] / V / a^2)
    return (; refined = rms(e), coarse = rms(ec))
end

function table(lat, Ns; T, backend)
    r = [vortex(lat, N; T, backend) for N in Ns]
    ord(e) = join((@sprintf("%.2f", log(e[i] / e[i+1]) / log(Ns[i+1] / Ns[i])) for i in 1:length(e)-1), " ")
    for (k, what) in ((1, "速度"), (2, "圧力(平均を除く)")), which in (:coarse, :refined)
        e = [getfield(x, which)[k] for x in r]
        println("$(nameof(typeof(lat))) $T N = $Ns $what ", which === :coarse ? "一様・粗" : "細分化", ": ", join((@sprintf("%.2e", x) for x in e), " "), "  次数 ", ord(e))
    end
    println("$(nameof(typeof(lat))) $T 平均の圧力のずれ / a²: ", join((@sprintf("%.1e", x.refined[3]) for x in r), " "))
end

# ## 結果(2027-01-02)。一様な細かい格子との差の RMS(速度は a、圧力は a² で割る)
#
# | 格子 | N | 速度: 一様・粗 | 速度: 細分化 | 次数 | 圧力(平均を除く): 細分化 | 次数 |
# |---|---|---|---|---|---|---|
# | D2Q9、倍精度 | 16, 32, 64 | 2.80e-2, 6.98e-3, 1.74e-3 | 1.96e-2, 4.57e-3, 1.03e-3 | 2.10, 2.15 | 9.23e-3, 2.16e-3, 5.58e-4 | 2.10, 1.95 |
# | D3Q19、倍精度 | 16, 24, 32 | 2.20e-2, 9.52e-3, 5.31e-3 | 2.07e-2, 8.89e-3, 4.95e-3 | 2.08, 2.03 | 5.17e-3, 1.99e-3, 1.12e-3 | 2.35, 2.01 |
# | D3Q27、倍精度 | 16, 24, 32 | 2.25e-2, 9.84e-3, 5.51e-3 | 2.11e-2, 9.18e-3, 5.14e-3 | 2.05, 2.02 | 5.85e-3, 2.14e-3, 1.17e-3 | 2.48, 2.09 |
# | D3Q19、単精度、Metal | 16, 32, 48 | 2.20e-2, 5.31e-3, 2.35e-3 | 2.07e-2, 4.96e-3, 2.21e-3 | 2.06, 1.99 | 5.17e-3, 1.12e-3, 4.96e-4 | 2.21, 2.00 |

if abspath(PROGRAM_FILE) == @__FILE__
    lat = (; D2Q9 = D2Q9(), D3Q19 = D3Q19(), D3Q27 = D3Q27())[Symbol(ARGS[1])]
    if ARGS[2] == "metal"
        @eval using Metal
        Base.invokelatest() do
            table(lat, spacedim(lat) == 2 ? (16, 32, 64) : (16, 32, 48); T = Float32, backend = MetalBackend())
        end
    else
        table(lat, spacedim(lat) == 2 ? (16, 32, 64) : (16, 24, 32); T = Float64, backend = CPU())
    end
end
