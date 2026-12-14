# Validation cases: 2D decaying Taylor-Green vortex, lid-driven cavity at Re = 100, 3D ABC flow.
# Included at the end of test/runtests.jl. Also works when `include`d on its own.

using LatticeBoltzmann
using Test

# ---------------------------------------------------------------------------------------
# Decaying Taylor-Green vortex
#
# On a periodic square domain of size N, with wavenumber k = 2π/N and x = i - 1, y = j - 1,
#
#   u =  -u0 cos(kx) sin(ky) exp(-2νk²t)
#   v =   u0 sin(kx) cos(ky) exp(-2νk²t)
#   p = -(u0²/4) (cos(2kx) + cos(2ky)) exp(-4νk²t),   ρ = 1 + 3p
#
# is an exact solution of the incompressible Navier-Stokes equations.
# ---------------------------------------------------------------------------------------

function taylor_green(N, u0, ν, i, j, t)
    k = 2π / N
    x, y = i - 1, j - 1
    d = exp(-2ν * k^2 * t)
    u = -u0 * cos(k * x) * sin(k * y) * d
    v = u0 * sin(k * x) * cos(k * y) * d
    ρ = 1 - 3 * u0^2 / 4 * (cos(2k * x) + cos(2k * y)) * d^2
    ## Only the diagonal components of the strain rate are left: ∂u/∂x = -∂v/∂y = a
    a = u0 * k * sin(k * x) * sin(k * y) * d
    return (; ρ, u, v, a)
end

# Relative L2 error of the velocity at time t = nsteps. With `nonequilibrium = false` the run is
# initialized with the equilibrium distribution only.
function taylor_green_error(N; ν, u0, nsteps, collision = BGK(; ν), nonequilibrium = true,
                            T = Float64)
    init = (i, j) -> taylor_green(N, u0, ν, i, j, 0)
    sim = Simulation(D2Q9(), (N, N); collision, T,
                     density = (i, j) -> init(i, j).ρ,
                     velocity = (i, j) -> (init(i, j).u, init(i, j).v), nonequilibrium)
    step!(sim, nsteps)
    u = velocity(sim)
    num = den = 0.0
    for j in 1:N, i in 1:N
        s = taylor_green(N, u0, ν, i, j, nsteps)
        num += (u[i, j, 1] - s.u)^2 + (u[i, j, 2] - s.v)^2
        den += s.u^2 + s.v^2
    end
    return sqrt(num / den)
end

# ---------------------------------------------------------------------------------------
# Lid-driven cavity
#
# Reference values: the Re = 100 and 400 columns of Table I (u, vertical centerline) and Table II
# (v, horizontal centerline) of Ghia, Ghia & Shin (1982), J. Comput. Phys. 48, 387-411. Velocities are
# scaled by the lid speed, and the points on the walls at both ends are left out. The tables in the
# original paper were not seen; we only checked that the reprints agree with each other (Table I: two,
# ivan-pi's gist and ghia.txt from the OpenCMISS examples; Table II: three, the gist, the musubi
# reference data and roomate/Lattice-Boltzmann-Method. 2026-12-13. docs/references.md).
# The Re = 400 Table II value at x = 0.9063 (-0.23827) is noted as "probably wrong" in the reprint it
# comes from and does not fit the neighbouring points either, so it is set to NaN and left out of the
# comparison.
# ---------------------------------------------------------------------------------------

const GHIA_Y = [0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5000,
                0.4531, 0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547]
const GHIA_X = [0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594, 0.8047, 0.5000,
                0.2344, 0.2266, 0.1563, 0.0938, 0.0781, 0.0703, 0.0625]
const GHIA_U = Dict(
    100 => [0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641, -0.20581,
            -0.21090, -0.15662, -0.10150, -0.06434, -0.04775, -0.04192, -0.03717],
    400 => [0.75837, 0.68439, 0.61756, 0.55892, 0.29093, 0.16256, 0.02135, -0.11477,
            -0.17119, -0.32726, -0.24299, -0.14612, -0.10338, -0.09266, -0.08186])
const GHIA_V = Dict(
    100 => [-0.05906, -0.07391, -0.08864, -0.10313, -0.16914, -0.22445, -0.24533, 0.05454,
            0.17527, 0.17507, 0.16077, 0.12317, 0.10890, 0.10091, 0.09233],
    400 => [-0.12146, -0.15663, -0.19254, -0.22847, NaN, -0.44993, -0.38598, 0.05186,
            0.30174, 0.30203, 0.28124, 0.22965, 0.20920, 0.19713, 0.18360])

# Maximum difference, skipping the points whose reference value is NaN (left out of the comparison).
# The computed values must be finite at every point
function ghia_maxdiff(a, b)
    length(a) == length(b) || throw(DimensionMismatch("reference and computed point counts differ"))
    all(isfinite, a) || return Inf
    return maximum(abs(x - y) for (x, y) in zip(a, b) if !isnan(y))
end

# Square cavity with N fluid nodes per side. Solid nodes surround all four sides; only the top one moves,
# with velocity (U, 0). The wall lies halfway between solid and fluid nodes, so fluid node i sits at
# x = (i - 3/2) / N. `lidspeed(i, n)` changes the velocity profile along the lid (the default is uniform,
# including the corner solid nodes).
function cavity(N; Re = 100, U = 0.1, T = Float64, collision = TRT(ν = U * N / Re),
                streaming = TwoGrid(), lidspeed = (i, n) -> U)
    n = N + 2
    wall = (i, j) -> i == 1 || i == n || j == 1 || j == n
    lid = (i, j) -> j == n ? (lidspeed(i, n), 0) : (0, 0)
    return Simulation(D2Q9(), (n, n); collision, T, streaming, solid = wall, wall_velocity = lid)
end

# Linearly interpolate the profile, extended at both ends by the wall values `lo`, `hi`, to the
# coordinate `s` (0 to 1).
function interpolate_profile(values, lo, hi, s)
    N = length(values)
    xs = [0.0; ((1:N) .- 0.5) ./ N; 1.0]
    vs = [lo; values; hi]
    k = clamp(searchsortedlast(xs, s), 1, N + 1)
    θ = (s - xs[k]) / (xs[k+1] - xs[k])
    return (1 - θ) * vs[k] + θ * vs[k+1]
end

# Return the velocity profiles along the centerlines, scaled by the lid speed. For even N the centerline
# falls between nodes, so the two neighbouring columns (rows) are averaged.
function cavity_centerlines(sim, U)
    vel = velocity(sim)
    N = size(sim)[1] - 2
    fluid = 2:N+1
    mid = isodd(N) ? [(N + 3) ÷ 2] : [N ÷ 2 + 1, N ÷ 2 + 2]
    u = [sum(vel[i, j, 1] for i in mid) / length(mid) for j in fluid] ./ U
    v = [sum(vel[i, j, 2] for j in mid) / length(mid) for i in fluid] ./ U
    return (; u = y -> interpolate_profile(u, 0.0, 1.0, y), v = x -> interpolate_profile(v, 0.0, 0.0, x))
end

# ---------------------------------------------------------------------------------------
# Arnold-Beltrami-Childress (ABC) flow
#
# On a periodic cube of size N, with wavenumber k = 2π/N,
#
#   u = u0 exp(-νk²t) (sin kz + cos ky, sin kx + cos kz, sin ky + cos kx),   p = -|u|²/2
#
# is a Beltrami flow (vorticity proportional to velocity) and an exact solution of the incompressible
# Navier-Stokes equations. Unlike the 3D Taylor-Green vortex it has a closed-form solution, so the 3D
# order of convergence can be checked without reference data.
# ---------------------------------------------------------------------------------------

function abc(N, u0, ν, I, t)
    k = 2π / N
    x, y, z = (I .- 1) .* k
    d = u0 * exp(-ν * k^2 * t)
    return (d * (sin(z) + cos(y)), d * (sin(x) + cos(z)), d * (sin(y) + cos(x)))
end

function abc_error(lattice, N; ν, u0, nsteps, kwargs...)
    sim = Simulation(lattice, (N, N, N); T = Float64,
                     density = (I...) -> 1 - 3 * sum(abs2, abc(N, u0, ν, I, 0)) / 2,
                     velocity = (I...) -> abc(N, u0, ν, I, 0), kwargs...)
    step!(sim, nsteps)
    u = velocity(sim)
    num = den = 0.0
    for I in CartesianIndices((N, N, N))
        e = abc(N, u0, ν, Tuple(I), nsteps)
        num += sum(abs2, ntuple(d -> u[I, d] - e[d], 3))
        den += sum(abs2, e)
    end
    return sqrt(num / den)
end

@testset "validation cases" begin
    @testset "decaying Taylor-Green vortex, second-order convergence $(nameof(typeof(op)))" for
        op in (BGK(ν = 0.05), TRT(ν = 0.05))
        ## Diffusive scaling: ν fixed, u0 ∝ 1/N, number of steps ∝ N². The Mach number also falls in
        ## proportion to the grid spacing, so the compressibility error O(Ma²) falls with its square too.
        ## N²/4 steps is about 0.99 times the decay time 1/(2νk²), so the velocity has decayed to about 1/e.
        ν = viscosity(op)
        tg(N; kwargs...) = taylor_green_error(N; ν, u0 = 0.16 / N, nsteps = N^2 ÷ 4, collision = op, kwargs...)

        ## Initialized with the equilibrium distribution only. The missing initial non-equilibrium part
        ## adds to the error, but that falls with the square of the grid spacing
        plain = map(N -> tg(N; nonequilibrium = false), (16, 32, 64))
        @test plain[1] < 5e-2
        @test 3.9 < plain[1] / plain[2] < 4.1
        @test 3.9 < plain[2] / plain[3] < 4.1

        ## The default initialization (which also sets the non-equilibrium part from the velocity gradient)
        ## keeps the same order with a smaller error (about 1/18 with BGK, about 1/2 with TRT). The
        ## remaining error contains acoustic waves that make the coefficient fluctuate, so the ratio
        ## tolerance is wider
        errs = map(tg, (32, 64, 128))
        @test errs[1] < plain[2] / 2
        @test errs[2] < plain[3] / 2
        @test 3.8 < errs[1] / errs[2] < 4.6
        @test 3.8 < errs[2] / errs[3] < 4.3
    end

    @testset "Lid-driven cavity Re = $Re" for (Re, nsteps, tol) in ((100, 20_000, 0.0075), (400, 40_000, 0.03))
        ## Checking the maximum difference from the reference values at N = 64 every 5,000-10,000 steps,
        ## it no longer changes in the printed digits (1e-5) after 15,000 steps for Re = 100 and after
        ## 40,000 steps for Re = 400 (measured 2026-12-13, after the fix that applies the moving-wall
        ## correction with the reference density, issue #83). The values are u 0.0054, v 0.0037 for
        ## Re = 100 and u 0.0208, v 0.0233 for Re = 400 (in units of the lid speed. Before the fix:
        ## u 0.0050, v 0.0034 for Re = 100. Re = 400 is under-resolved at N = 64; at N = 128 it is about
        ## 0.008. scripts/02_taylor_green_cavity.jl).
        ## They stay the same up to 60,000 steps (before the fix an instability made them grow after
        ## tens of thousands of steps).
        N, U = 64, 0.1
        sim = cavity(N; Re, U)
        step!(sim, nsteps)
        line = cavity_centerlines(sim, U)
        @test ghia_maxdiff(line.u.(GHIA_Y), GHIA_U[Re]) < tol
        @test ghia_maxdiff(line.v.(GHIA_X), GHIA_V[Re]) < tol
        ## The walls let no mass through
        fluid = .!issolid(sim)
        @test sum(density(sim)[fluid]) ≈ count(fluid) rtol = 1e-10
    end

    @testset "lid-driven cavity long-time stability $(nameof(typeof(streaming)))" for
        streaming in (TwoGrid(), EsotericPull())

        ## Issue #83. When the moving-wall correction used the node density, a striped mode that changes
        ## sign every step grew and, in this setup, diverged after about 62,000 steps
        ## (scripts/25_cavity_instability.jl). The correction uses the reference density 1.
        N, U = 16, 0.1
        sim = cavity(N; U, streaming)
        step!(sim, 90_000)
        u1 = velocity(sim)
        step!(sim, 10_000)
        u2 = velocity(sim)
        fluid = .!issolid(sim)
        @test all(isfinite, u2)
        @test maximum(abs, u2[fluid, :]) < U
        ## Converged to a steady state (the change over 10,000 steps is at rounding-error level). The mode
        ## that used to grow changes sign every step, so a difference over an even number of steps hides
        ## it. Also check the one-step difference
        @test maximum(abs, u2 .- u1) < 1e-12
        step!(sim, 1)
        @test maximum(abs, velocity(sim) .- u2) < 1e-12
        @test sum(density(sim)[fluid]) ≈ count(fluid) rtol = 1e-12
    end

    @testset "mass in a cavity with a non-uniform lid velocity" begin
        ## The corrections on the diagonal links of neighbouring lid nodes cancel when summed over the
        ## domain. When they were multiplied by a different density at each node they did not cancel, and
        ## with a lid velocity that varies along the lid (corners held still, a smooth profile) the mass
        ## kept growing (issue #83)
        N, U = 16, 0.1
        for lidspeed in ((i, n) -> i <= 2 || i >= n - 1 ? 0.0 : U,
                         (i, n) -> U * max(0.0, 1 - (2 * (i - 1.5) / N - 1)^8))
            sim = cavity(N; U, lidspeed)
            step!(sim, 5000)
            fluid = .!issolid(sim)
            @test all(isfinite, velocity(sim))
            @test sum(density(sim)[fluid]) ≈ count(fluid) rtol = 1e-12
        end
    end
    @testset "ABC flow, second-order convergence $(nameof(typeof(lat))) $(nameof(typeof(op)))" for
        lat in (D3Q19(), D3Q27()), op in (BGK(ν = 0.05), TRT(ν = 0.05))

        ## Diffusive scaling. Going up to N = 64 gives ratios of 4.06 (BGK) and 3.91 (TRT)
        ## (scripts/05_abc_flow.jl), but that is slow, so only N = 16, 32 are checked here
        ν = viscosity(op)
        err(N; kwargs...) = abc_error(lat, N; ν, u0 = 0.08 / N, nsteps = N^2 ÷ 4, collision = op, kwargs...)
        e16, e32 = err(16), err(32)
        @test e32 < 2e-3
        @test 3.4 < e16 / e32 < 4.4
        ## In-place streaming gives the same error
        @test err(16; streaming = EsotericPull()) ≈ e16 rtol = 1e-8
    end
end
