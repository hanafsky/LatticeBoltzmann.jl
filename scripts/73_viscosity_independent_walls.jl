# # 粘性によらない補間の壁の試作: 中央線形補間 CLI(issue #225)
#
# 既定の補間壁(Bouzidi らの線形補間)では、Stokes 流れの透過率が格子単位の粘性 ν で変わる。`TRT` の Λ を固定しても残る。
# CLI (central linear interpolation; Ginzburg, Verhaeghe & d'Humières, Commun. Comput. Phys. 3, 427 (2008)。
# 式は arXiv:1508.02960 の (14))は同じ2点だけを使い、壁までの距離 `d` による場合分けがない。
#
#     f[I, q] = f[I, o] + κ (f[I + c_q, o] - f[I, q]),   κ = (1 - 2d) / (1 + 2d)
#
# ここでは `pull_interpolated` を定義し直して試す。奥の隣が固体のときは、既定と同じく halfway にする。

using LatticeBoltzmann, Metal, Printf
using LatticeBoltzmann: AbstractLattice, velocities, upstream, opposite, SOLID

include(joinpath(@__DIR__, "..", "benchmark", "openfoam", "porous_case.jl"))
const CENTERS90 = read_centers(joinpath(@__DIR__, "..", "benchmark", "openfoam", "porous", "centers.txt"))

function use_cli!()
    @eval LatticeBoltzmann @inline function pull_interpolated(f::AbstractArray{T}, flags, qw, lat::AbstractLattice{D,Q},
                                                              I::CartesianIndex{D}) where {T,D,Q}
        c = velocities(lat)
        sz = size(flags)
        return ntuple(Val(Q)) do q
            @inline
            J = upstream(I, c[q], sz)
            @inbounds if flags[J] != SOLID
                f[J, q]
            else
                o = opposite(q)
                κ = (1 - 2 * qw[I, q]) / (1 + 2 * qw[I, q])
                K = upstream(I, -c[q], sz)
                flags[K] != SOLID ? f[I, o] + κ * (f[K, o] - f[I, q]) : f[I, o]
            end
        end
    end
end

# ## 単純立方格子の球(参照値は `scripts/10_sphere_drag.jl` の Zick & Homsy)

function sphere_K(L, φ, ν; interpolated = true, tol = 1e-7)
    a = L * cbrt(3φ / (4π))
    g = 1e-6 * ν^2 / a^2 * 10
    sim = Simulation(D3Q19(), (L, L, L); collision = TRT(ν = ν), T = Float64, force = (g, 0, 0),
                     shape = Sphere(L / 2 .+ (0.3, 0.2, 0.4), a), interpolated)
    U, n = 0.0, max(100, round(Int, 0.05L^2 / ν))
    while sim.nsteps < 100_000
        step!(sim, n)
        new = sum(view(velocity(sim), :, :, :, 1)) / L^3
        done = abs(new - U) < tol * abs(new)
        U = new
        done && break
    end
    return g * L^3 / (6π * ν * a * U)
end

function report(name; interpolated = true)
    println("== ", name)
    for (φ, K) in ((0.064, 2.810), (0.216, 7.442)), L in (16, 32)
        @printf("  球の配列 φ = %.3f L = %2d  誤差 [%%] ν = 0.02, 1/18, 1/6, 0.5:", φ, L)
        for ν in (0.02, 1 / 18, 1 / 6, 0.5)
            @printf("  %+.3f", 100 * (sphere_K(L, φ, ν; interpolated) / K - 1))
        end
        println()
    end
    for N in (12, 16, 24)
        @printf("  充填 N = %2d  圧力差 ν = 0.05, 1/6, 0.5:", N)
        for ν in (0.05, 1 / 6, 0.5)
            sim, drop = porous_lbm(CENTERS90, 4, N; T = Float32, backend = MetalBackend(), interpolated, ν)
            step!(sim, 2000)
            @printf("  %.0f", drop())
        end
        println()
        flush(stdout)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    report("halfway"; interpolated = false)
    report("Bouzidi(既定)")
    use_cli!()
    Base.invokelatest(report, "CLI")
end

# ## 結果(2026-12-26、Apple M2。球の配列は CPU の倍精度、充填は Metal の単精度で 2000 ステップ)
#
# 球の配列、K の Zick & Homsy との差 [%]:
#
# | φ、L | halfway(ν によらない) | 既定、ν = 0.02 / 1/18 / 1/6 / 0.5 | CLI(ν によらない) |
# |---|---|---|---|
# | 0.064、16 | +1.80 | −1.19 / −1.69 / −3.10 / −6.48 | −0.89 |
# | 0.064、32 | +1.50 | −0.18 / −0.33 / −0.78 / −1.88 | −0.08 |
# | 0.216、16 | +1.58 | −0.90 / −1.55 / −3.38 / −7.76 | −0.52 |
# | 0.216、32 | +2.35 | −0.03 / −0.23 / −0.80 / −2.22 | +0.09 |
#
# 球 90 個の充填、圧力差(基準値 7070 ± 120):
#
# | N | halfway、ν = 0.05 / 1/6 / 0.5 | 既定 | CLI |
# |---|---|---|---|
# | 12 | 6971 / 6971 / 6903 | 6845 / 6434 / 5636 | 7063 / 7063 / 6997 |
# | 16 | 7169 / 7168 / 7083 | 6939 / 6647 / 6026 | 7090 / 7090 / 7015 |
# | 24 | 7345 / 7345 / 7255 | 7033 / 6863 / 6453 | 7119 / 7119 / 7041 |
#
# - CLI では ν への依存が消え、ν = 1/6 での誤差も既定の 1/3〜1/9 になる。
# - 充填の ν = 0.5 の約 1 % の差は halfway にも同じだけあるので、壁ではなく両端の圧力境界などの影響と見る(確かめていない)。
