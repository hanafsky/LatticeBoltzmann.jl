# Nernst–Planck–Poisson coupling (#105): the equilibrium electric double layer against the
# Poisson–Boltzmann solution, electroosmotic flow between charged plates, conservation of the ions and
# of the charge, the velocity warning and the constructor checks. The full studies (convergence,
# Helmholtz–Smoluchowski limit) are scripts/40_electric_double_layer.jl and
# scripts/41_electroosmotic_flow.jl.
using LatticeBoltzmann, Test

# Reference: ψ'' = sinh(ψ)/λ² on [0, L] with ψ(0) = a, ψ(L) = b (Poisson–Boltzmann of a 1:1
# electrolyte in units of k_BT/e), by Newton's method on a fine second-order difference grid and
# Richardson extrapolation. Returns the values at the lattice nodes x = 1/2, 3/2, …, L - 1/2.
function pb_fd(L, λ, a, b, m)
    N = round(Int, L * m)
    h = L / N
    ψ = [a + (b - a) * k / N for k in 0:N]
    for _ in 1:100
        ## Newton step: tridiagonal system (Thomas algorithm) for the interior unknowns
        R = [(ψ[i-1] - 2ψ[i] + ψ[i+1]) / h^2 - sinh(ψ[i]) / λ^2 for i in 2:N]
        d = [-2 / h^2 - cosh(ψ[i]) / λ^2 for i in 2:N]
        o = 1 / h^2
        n = N - 1
        cp, dp = zeros(n), zeros(n)
        cp[1], dp[1] = o / d[1], -R[1] / d[1]
        for i in 2:n
            m′ = d[i] - o * cp[i-1]
            cp[i], dp[i] = o / m′, (-R[i] - o * dp[i-1]) / m′
        end
        δ = zeros(n)
        δ[n] = dp[n]
        for i in n-1:-1:1
            δ[i] = dp[i] - cp[i] * δ[i+1]
        end
        ψ[2:N] .+= δ
        maximum(abs, δ) < 1e-14 * max(1, maximum(abs, ψ)) && break
    end
    return ψ
end
function pb_reference(L, λ, a, b; m = 32)
    ψ1, ψ2 = pb_fd(L, λ, a, b, m), pb_fd(L, λ, a, b, 2m)
    ψ = (4 .* ψ2[1:2:end] .- ψ1) ./ 3
    return [ψ[round(Int, x * m)+1] for x in 0.5:1:L-0.5]
end

# Advance until the largest change of `probe()` over `chunk` steps is below `tol` (relative to its max)
function run_steady!(sys, probe; chunk, tol, maxsteps = 2_000_000)
    old = probe()
    for _ in 1:chunk:maxsteps
        step!(sys, chunk)
        new = probe()
        maximum(abs, new .- old) <= tol * maximum(abs, new) && return sys
        old = new
    end
    error("not steady after $maxsteps steps")
end

# Equilibrium double layer at a wall of potential ζ (x = 0) facing a reservoir (x = L: ψ = 0, c = c₀)
function double_layer(λ; ζ = 2.0, Lλ = 6, κ = 0.05, c₀ = 1e-3, kwargs...)
    L = round(Int, Lλ * λ)
    n = L + 2
    wall(i, j) = j == 1 || j == n
    ref = pb_reference(L, λ, ζ, 0.0)
    ## start from the Boltzmann distribution of the reference (the steady state is unique)
    ion(s) = ScalarField(D2Q5(), (1, n); κ, T = Float64, solid = wall, reference = c₀,
                         initial = (i, j) -> wall(i, j) ? c₀ : c₀ * exp(-s * ref[j-1]),
                         wall_value = (i, j) -> j == n ? c₀ : nothing)
    cation, anion = ion(1), ion(-1)
    poisson = PoissonSolver(cation; ε = 2λ^2 * c₀, wall_value = (i, j) -> j == 1 ? ζ : 0.0)
    sys = NernstPlanckPoisson((cation => 1, anion => -1), poisson; kwargs...)
    run_steady!(sys, () -> potential(sys); chunk = round(Int, 125λ^2), tol = 1e-11)
    return (; sys, ref, cation, anion, ψ = potential(sys)[1, 2:n-1], c₀, ζ)
end

# Two Poisson solvers of the interface (`AbstractPoissonSolver`, #150). The same code is shown in the
# docstring of `AbstractPoissonSolver` and on the manual page of the Poisson equation.
#
# `CountingPoisson` forwards the four methods of the interface to a `PoissonSolver` (and nothing else,
# so any use of the fields of a `PoissonSolver` left in `NernstPlanckPoisson` fails with it).
mutable struct CountingPoisson{D,T,S<:PoissonSolver{D,T}} <: AbstractPoissonSolver{D,T}
    const inner::S
    solves::Int
end
CountingPoisson(inner::PoissonSolver{D,T}) where {D,T} = CountingPoisson{D,T,typeof(inner)}(inner, 0)
Base.size(s::CountingPoisson) = size(s.inner)
LatticeBoltzmann.issolid(s::CountingPoisson) = issolid(s.inner)
function LatticeBoltzmann.solve_poisson!(s::CountingPoisson, ψ, f; kwargs...)
    s.solves += 1
    return solve_poisson!(s.inner, ψ, f; kwargs...)
end
LatticeBoltzmann.electric_field!(E, s::CountingPoisson, ψ) = electric_field!(E, s.inner, ψ)

# `PlatesPoisson` does not use `PoissonSolver`: the potential between two plates (a lattice of size
# (1, n), walls j = 1 and j = n at the potentials ψlo and ψhi, n ≥ 6), solved directly on the host with
# the discretization of `PoissonSolver`. No `tol`, and statistics without `iterations` or `background`.
struct PlatesPoisson{T} <: AbstractPoissonSolver{2,T}
    n::Int
    ε::Float64
    ψlo::Float64
    ψhi::Float64
end
PlatesPoisson(n; T = Float64, ε = 1.0, ψlo = 0.0, ψhi = 0.0) = PlatesPoisson{T}(n, ε, ψlo, ψhi)
Base.size(s::PlatesPoisson) = (1, s.n)
LatticeBoltzmann.issolid(s::PlatesPoisson) = [j == 1 || j == s.n for i in 1:1, j in 1:s.n]
function LatticeBoltzmann.solve_poisson!(s::PlatesPoisson, ψ, f)
    n = s.n
    b = Float64.(Array(f)[1, 2:n-1]) ./ s.ε        # the fluid nodes 2:n-1
    b[1] += 2s.ψlo                                   # halfway walls: ψ_w / (1/2)
    b[end] += 2s.ψhi
    d = fill(2.0, n - 2); d[1] = d[end] = 3.0        # -ψ[j-1] + d[j] ψ[j] - ψ[j+1] = b[j]
    for j in 2:n-2                                   # Thomas algorithm (off-diagonals -1)
        w = 1 / d[j-1]
        d[j] -= w
        b[j] += w * b[j-1]
    end
    x = similar(b)
    x[end] = b[end] / d[end]
    for j in n-3:-1:1
        x[j] = (b[j] + x[j+1]) / d[j]
    end
    copyto!(ψ, reshape(eltype(ψ).([s.ψlo; x; s.ψhi]), 1, n))
    return (; converged = true, residual = 0.0)
end
function LatticeBoltzmann.electric_field!(E, s::PlatesPoisson, ψ)
    p, n = Array(ψ)[1, :], s.n
    Eh = zeros(eltype(E), 1, n, 2)                   # E_x = 0, and zero on the walls
    for j in 2:n-1
        Eh[1, j, 2] = j == 2     ? (3p[2] - 4p[3] + p[4]) / 2 :          # one-sided next to the walls
                      j == n - 1 ? -(3p[n-1] - 4p[n-2] + p[n-3]) / 2 :
                                   -(p[j+1] - p[j-1]) / 2
    end
    return copyto!(E, Eh)
end

@testset "Nernst–Planck–Poisson" begin
    @testset "equilibrium double layer (Poisson–Boltzmann)" begin
        r2, r4 = double_layer(2.0), double_layer(4.0)
        e2 = maximum(abs, r2.ψ .- r2.ref) / r2.ζ
        e4 = maximum(abs, r4.ψ .- r4.ref) / r4.ζ
        ## scripts/40: 4.6e-2 and 1.37e-2 (second order, dominated by the Poisson discretization)
        @test e4 < 1.5e-2
        @test e2 / e4 > 3
        ## the concentrations follow the Boltzmann distribution of the computed potential
        cp, cm = scalar(r4.cation)[1, 2:end-1], scalar(r4.anion)[1, 2:end-1]
        @test maximum(abs, log.(cm ./ cp) ./ 2 .- r4.ψ) < 0.05
        @test cp[end] ≈ r4.c₀ * exp(-r4.ref[end]) rtol = 1e-3
        ## the charge density is e Σ z c, zero on solid nodes
        ρ = charge_density(r4.sys)
        @test ρ[1, 2:end-1] ≈ cp .- cm
        @test ρ[1, 1] == ρ[1, end] == 0
        @test r4.sys.max_speed < 0.1
        @test r4.sys.poisson_stats.converged
        ## solving every 3 steps reaches the same steady state
        r2b = double_layer(2.0; poisson_interval = 3)
        @test maximum(abs, r2b.ψ .- r2.ψ) < 1e-8
    end

    @testset "electroosmotic flow between charged plates" begin
        λ, ζ, E₀, ν, c₀, κ = 4.0, 1.0, 0.05, 1 / 6, 1e-4, 0.05
        H = 48
        n = H + 2
        ε = 2λ^2 * c₀
        wall(i, j) = j == 1 || j == n
        ref = pb_reference(H, λ, ζ, ζ)
        sim = Simulation(D2Q9(), (1, n); T = Float64, collision = TRT(ν = ν), solid = wall,
                         force = zeros(1, n, 2))
        init(s) = (i, j) -> wall(i, j) ? c₀ : c₀ * exp(-s * ref[j-1])
        cation = ScalarField(sim; κ, reference = c₀, initial = init(1))
        anion = ScalarField(sim; κ, reference = c₀, initial = init(-1))
        poisson = PoissonSolver(sim; ε, wall_value = ζ)
        sys = NernstPlanckPoisson(sim, (cation => 1, anion => -1), poisson; applied_field = (E₀, 0.0))
        @test sprint(show, sys) == "NernstPlanckPoisson(1×50, Float64, 2 species, z = (1.0, -1.0), with flow, 0 steps)"
        run_steady!(sys, () -> velocity(sim)[1, 2:n-1, 1]; chunk = 5000, tol = 1e-9)
        u = velocity(sim)[1, 2:n-1, :]
        ψ = potential(sys)[1, 2:n-1]
        uHS = -ε * ζ * E₀ / ν                       # Helmholtz–Smoluchowski, μ = ρν with ρ ≈ 1
        ## u = -(εE₀/μ)(ζ - ψ) for the exact ψ; scripts/41: 3.8e-3 of u_HS at λ = 4
        @test maximum(abs, u[:, 1] .+ (ε * E₀ / ν) .* (ζ .- ref)) < 6e-3 * abs(uHS)
        @test maximum(abs, ψ .- ref) < 1.2e-2 * ζ
        @test maximum(abs, u[:, 2]) < 1e-3 * abs(uHS)
        @test u[H÷2, 1] / uHS ≈ 1 - (ref[H÷2] + ref[H÷2+1]) / 2ζ rtol = 1e-2
        ## the applied field is part of the field, not of the potential
        E = electric_field(sys)
        @test all(E[1, :, 1] .== E₀)
        @test E[1, 2, 2] > 0 && E[1, n-1, 2] < 0     # pointing away from the walls (ζ > 0)
    end

    @testset "manual example: closed channel started from a double layer" begin
        ## the quick start of the manual page (and of the docstring) gives the Helmholtz–Smoluchowski
        ## velocity in the middle (H = 16 λ_D)
        nx, ny = 1, 66
        wall(i, j) = j == 1 || j == ny
        c₀, λ = 1e-4, 4.0
        ε = 2λ^2 * c₀
        sim = Simulation(D2Q9(), (nx, ny); T = Float64, collision = TRT(ν = 1/6), solid = wall,
                         force = zeros(nx, ny, 2))
        H = ny - 2
        ψ₀(j) = cosh((j - 1.5 - H / 2) / λ) / cosh(H / (2λ))
        cation = ScalarField(sim; κ = 0.05, reference = c₀, initial = (i, j) -> c₀ * exp(-ψ₀(j)))
        anion = ScalarField(sim; κ = 0.05, reference = c₀, initial = (i, j) -> c₀ * exp(ψ₀(j)))
        poisson = PoissonSolver(sim; ε, wall_value = 1.0)
        sys = NernstPlanckPoisson(sim, (cation => 1, anion => -1), poisson; applied_field = (0.05, 0.0))
        step!(sys, 50_000)
        uHS = -ε * 1.0 * 0.05 / (1 / 6)
        @test velocity(sim)[1, 33, 1] / uHS ≈ 1 rtol = 0.02
        ## uniform ions with the same potential on every wall: already an equilibrium, no flow
        sim2 = Simulation(D2Q9(), (nx, ny); T = Float64, collision = TRT(ν = 1/6), solid = wall,
                          force = zeros(nx, ny, 2))
        a, b = ScalarField(sim2; κ = 0.05, initial = c₀), ScalarField(sim2; κ = 0.05, initial = c₀)
        sys2 = NernstPlanckPoisson(sim2, (a => 1, b => -1), PoissonSolver(sim2; ε, wall_value = 1.0);
                                   applied_field = (0.05, 0.0))
        step!(sys2, 200)
        @test maximum(abs, velocity(sim2)) < 1e-12
    end

    @testset "scalings: thermal voltage, charge, sign of ζ" begin
        n, λ, c₀, ζ = 26, 3.0, 1e-3, 1.5
        wall(i, j) = j == 1 || j == n
        H = n - 2
        ψ₀(j) = cosh((j - 1.5 - H / 2) / λ) / cosh(H / (2λ))
        function run(; VT = 1.0, e = 1.0, sign = 1, flow = false, steps = 300)
            ε = 2λ^2 * e * c₀ / VT
            sim = Simulation(D2Q9(), (1, n); T = Float64, collision = TRT(ν = 1 / 6), solid = wall,
                             force = zeros(1, n, 2))
            init(s) = (i, j) -> c₀ * exp(-s * sign * ζ * ψ₀(j))
            a = ScalarField(sim; κ = 0.05, reference = c₀, initial = init(1))
            b = ScalarField(sim; κ = 0.05, reference = c₀, initial = init(-1))
            p = PoissonSolver(sim; ε, wall_value = sign * ζ * VT)
            ions = (a => 1, b => -1)
            sys = flow ? NernstPlanckPoisson(sim, ions, p; thermal_voltage = VT, charge = e, tol = 1e-14,
                                             applied_field = (0.02 * VT, 0.0)) :
                         NernstPlanckPoisson(ions, p; thermal_voltage = VT, charge = e, tol = 1e-14)
            step!(sys, steps)
            return (; ψ = potential(sys), c = scalar(a), u = velocity(sim), sys)
        end
        base = run()
        ## V_T → s V_T with ζ → s ζ and ε → ε/s: same concentrations, ψ scaled by s
        s = 2.5
        r = run(; VT = s)
        @test r.c ≈ base.c rtol = 1e-10
        @test r.ψ ≈ s .* base.ψ rtol = 1e-10
        ## e → q e with ε → q ε: same concentrations and potential, charge density scaled by q
        q = 3.0
        r = run(; e = q)
        @test r.c ≈ base.c rtol = 1e-10
        @test r.ψ ≈ base.ψ rtol = 1e-10
        @test charge_density(r.sys) ≈ q .* charge_density(base.sys) rtol = 1e-9
        ## the electroosmotic flow reverses with the sign of ζ
        up, um = run(; flow = true).u, run(; flow = true, sign = -1).u
        @test maximum(abs, up[:, :, 1]) > 1e-6
        @test um[:, :, 1] ≈ -up[:, :, 1] rtol = 1e-8
    end

    @testset "poisson_interval holds the potential between solves" begin
        n = 14
        wall(i, j) = j == 1 || j == n
        ion(s) = ScalarField(D2Q5(), (1, n); κ = 0.05, T = Float64, solid = wall, initial = 1e-3)
        a, b = ion(1), ion(-1)
        p = PoissonSolver(a; ε = 0.02, wall_value = (i, j) -> j == 1 ? 1.0 : 0.0)
        sys = NernstPlanckPoisson((a => 1, b => -1), p; poisson_interval = 3)
        ψ0 = potential(sys)
        step!(sys, 2)
        @test potential(sys) == ψ0
        @test charge_density(sys) != zeros(1, n)      # ρ_e is refreshed every step
        step!(sys)
        @test potential(sys) != ψ0
        @test_throws ArgumentError NernstPlanckPoisson((a => 1, b => -1), p; tol = Inf)
    end

    @testset "conservation with charged walls and flow (2D, $T)" for T in (Float64, Float32)
        nx, ny = 8, 18
        wall(i, j) = j == 1 || j == ny
        H = ny - 2
        c₀, σ = 1e-3, 2e-5
        sim = Simulation(D2Q9(), (nx, ny); T, collision = TRT(ν = 0.1), solid = wall, force = zeros(T, nx, ny, 2))
        ## counter-ions neutralize the surface charge σ of both walls: Σ ρ_e = -2 nx σ
        cation = ScalarField(sim; κ = 0.1, reference = c₀,
                             initial = (i, j) -> c₀ * (1 + 0.1 * sin(2π * i / nx)))
        anion = ScalarField(sim; κ = 0.08, Λ = 1 / 4, reference = c₀,
                            initial = (i, j) -> c₀ * (1 + 0.1 * sin(2π * i / nx)) + 2σ / H)
        poisson = PoissonSolver(sim; ε = 0.05, wall_flux = σ)
        sys = NernstPlanckPoisson(sim, (cation => 1, anion => -1), poisson; applied_field = (0.02, 0.0))
        fluid = .!issolid(sim)
        total(f) = sum(Float64.(scalar(f))[fluid])
        N₊, N₋ = total(cation), total(anion)
        backgrounds = Float64[]
        for _ in 1:20
            step!(sys, 50)
            push!(backgrounds, sys.poisson_stats.background)
        end
        tol = T == Float64 ? 1e-12 : 1e-5
        @test total(cation) ≈ N₊ rtol = tol
        @test total(anion) ≈ N₋ rtol = tol
        ## neutral: the solver removes no background charge
        @test maximum(abs, backgrounds) < (T == Float64 ? 1e-14 : 1e-8)
        @test sum(Float64.(charge_density(sys))[fluid]) ≈ -2nx * σ rtol = (T == Float64 ? 1e-10 : 1e-3)
        @test all(isfinite, velocity(sim))
        @test sys.nsteps == 1000
    end

    @testset "the loop from the parts (manual page) equals step!" begin
        nx, ny, c₀, λ = 4, 18, 1e-4, 2.0
        wall(i, j) = j == 1 || j == ny
        function parts()
            sim = Simulation(D2Q9(), (nx, ny); T = Float64, collision = TRT(ν = 1 / 6), solid = wall,
                             force = zeros(nx, ny, 2))
            cation = ScalarField(sim; κ = 0.05, initial = (i, j) -> c₀ * (1 + 0.1 * sin(2π * i / nx)),
                                 reference = c₀)
            anion = ScalarField(sim; κ = 0.04, initial = c₀, reference = c₀)
            poisson = PoissonSolver(sim; ε = 2λ^2 * c₀, wall_value = 1.0)
            return sim, cation, anion, poisson
        end
        sim, cation, anion, poisson = parts()
        sys = NernstPlanckPoisson(sim, (cation => 1, anion => -1), poisson; applied_field = (0.05, 0.0))
        step!(sys, 200)

        sim, cation, anion, poisson = parts()
        z = (1, -1)
        ions = (cation, anion)
        mob = map((f, zk) -> zk * diffusivity(f), ions, z)
        ψ = zeros(nx, ny); E = zeros(nx, ny, 2); ueff = zeros(nx, ny, 2)
        E0 = (0.05, 0.0)
        charge() = sum(zk .* scalar(f) for (f, zk) in zip(ions, z))
        function field!(ρe)
            solve_poisson!(poisson, ψ, ρe)
            electric_field!(E, poisson, ψ)
            E[:, :, 1] .+= E0[1]
            return E
        end
        ρe = charge()
        field!(ρe)
        for n in 1:200
            uⁿ = velocity(sim)
            for (f, m) in zip(ions, mob)
                ueff .= uⁿ .+ m .* E
                step!(f, ueff)
            end
            set_force!(sim, ρe .* E)
            step!(sim)
            ρe .= charge()
            field!(ρe)
        end
        @test velocity(sim) == velocity(sys.flow)
        @test scalar(cation) == scalar(sys.ions[1])
        @test ψ == potential(sys)
    end

    @testset "velocity warning" begin
        n = 10
        wall(i, j) = j == 1 || j == n
        ion() = ScalarField(D2Q5(), (1, n); κ = 0.5, T = Float64, solid = wall, initial = 1.0)
        a, b = ion(), ion()
        poisson = PoissonSolver(a; ε = 1.0, wall_value = (i, j) -> j == 1 ? 4.0 : 0.0)
        sys = NernstPlanckPoisson((a => 1, b => -1), poisson)
        @test_logs (:warn, r"effective velocity") step!(sys)
        @test sys.max_speed > 0.1
        @test_logs step!(sys, 20)    # once per system
        quiet = NernstPlanckPoisson((ion() => 1, ion() => -1), poisson; max_velocity = Inf)
        @test_logs step!(quiet)
    end

    @testset "argument checks" begin
        n = 10
        wall(i, j) = j == 1 || j == n
        sim = Simulation(D2Q9(), (4, n); collision = TRT(ν = 0.1), solid = wall)
        a, b = ScalarField(sim; κ = 0.1), ScalarField(sim; κ = 0.1)
        poisson = PoissonSolver(sim; wall_value = 0.0)
        @test_throws r"per-node force" NernstPlanckPoisson(sim, (a => 1, b => -1), poisson)
        simF = Simulation(D2Q9(), (4, n); collision = TRT(ν = 0.1), solid = wall, force = zeros(Float32, 4, n, 2))
        @test_throws ArgumentError NernstPlanckPoisson(simF, (a, b), poisson)
        @test_throws ArgumentError NernstPlanckPoisson(simF, (a => 1, a => -1), poisson)
        @test_throws ArgumentError NernstPlanckPoisson(simF, (a => 1,), poisson; poisson_interval = 0)
        @test_throws ArgumentError NernstPlanckPoisson(simF, (a => 1,), poisson; applied_field = (1.0,))
        @test_throws ArgumentError NernstPlanckPoisson((a => 1,), poisson; body_force = (1.0, 0.0))
        @test_throws ArgumentError NernstPlanckPoisson(simF, (a => 1,), poisson; thermal_voltage = 0)
        @test_throws r"valences" NernstPlanckPoisson(simF, (a => 1e100,), poisson)   # Inf in Float32
        ## ions must carry their whole concentration (the electromigration velocity has a divergence)
        dev = ScalarField(sim; κ = 0.1, reference = 1e-3, initial = 1e-3, advect_deviation = true)
        @test_throws r"advect_deviation = false" NernstPlanckPoisson(simF, (dev => 1,), poisson)
        @test NernstPlanckPoisson(simF, (ScalarField(sim; κ = 0.1, advect_deviation = true) => 1,), poisson) isa
              NernstPlanckPoisson
        ## other size, precision or solid nodes
        c = ScalarField(D2Q5(), (4, n + 1); κ = 0.1)
        @test_throws ArgumentError NernstPlanckPoisson((c => 1,), poisson)
        d = ScalarField(D2Q5(), (4, n); κ = 0.1, T = Float64, solid = wall)
        @test_throws ArgumentError NernstPlanckPoisson((d => 1,), poisson)
        e = ScalarField(D2Q5(), (4, n); κ = 0.1)
        @test_throws r"solid nodes" NernstPlanckPoisson((e => 1,), poisson)
        sim64 = Simulation(D2Q9(), (4, n); T = Float64, collision = TRT(ν = 0.1), solid = wall,
                           force = zeros(4, n, 2))
        @test_throws ArgumentError NernstPlanckPoisson(sim64, (a => 1,), poisson)
        sys = NernstPlanckPoisson(simF, (a => 1, b => -1), poisson)
        @test_throws ArgumentError step!(sys, -1)
        @test size(sys) == (4, n)
    end

    @testset "a Poisson solver of the interface (AbstractPoissonSolver)" begin
        @test PoissonSolver <: AbstractPoissonSolver
        @test PoissonSolver((4, 6); T = Float64) isa AbstractPoissonSolver{2,Float64}
        @test eltype(PoissonSolver((4, 6))) == Float32
        @test eltype(PlatesPoisson(8; T = Float32)) == Float32

        ## a solver that forwards to a PoissonSolver gives the same bits as the PoissonSolver itself
        nx, ny, c₀, λ = 4, 18, 1e-4, 2.0
        wall(i, j) = j == 1 || j == ny
        function channel_eof(wrap, T; kwargs...)
            sim = Simulation(D2Q9(), (nx, ny); T, collision = TRT(ν = 1 / 6), solid = wall,
                             force = zeros(T, nx, ny, 2))
            cation = ScalarField(sim; κ = 0.05, initial = (i, j) -> c₀ * (1 + 0.1 * sin(2π * i / nx)),
                                 reference = c₀)
            anion = ScalarField(sim; κ = 0.04, initial = c₀, reference = c₀)
            poisson = wrap(PoissonSolver(sim; ε = 2λ^2 * c₀, wall_value = 1.0))
            sys = NernstPlanckPoisson(sim, (cation => 1, anion => -1), poisson; applied_field = (0.05, 0.0),
                                      kwargs...)
            step!(sys, 200)
            return sys
        end
        function same(a, b)
            @test velocity(b.flow) == velocity(a.flow)
            @test all(scalar(fb) == scalar(fa) for (fa, fb) in zip(a.ions, b.ions))
            @test potential(b) == potential(a)
            @test electric_field(b) == electric_field(a)
            @test charge_density(b) == charge_density(a)
            @test b.poisson_stats == a.poisson_stats
        end
        for T in (Float64, Float32)
            a, b = channel_eof(identity, T), channel_eof(CountingPoisson, T)
            @test b.poisson isa CountingPoisson{2,T}
            @test b.poisson.solves == 201          # at construction, then every step
            same(a, b)
        end
        a, b = channel_eof(identity, Float64; poisson_interval = 4, tol = 1e-12),
               channel_eof(CountingPoisson, Float64; poisson_interval = 4, tol = 1e-12)
        @test b.poisson.solves == 51
        same(a, b)

        ## a solver that does not use PoissonSolver (the second form, without flow): the same steps
        ## as with a PoissonSolver of the same discretization, to rounding (a tight tol for the latter)
        n, c₀, λ, ζ = 26, 1e-3, 3.0, 1.0
        ε = 2λ^2 * c₀
        plates(i, j) = j == 1 || j == n
        function double_layer_with(solver; kwargs...)
            ion() = ScalarField(D2Q5(), (1, n); κ = 0.05, T = Float64, solid = plates, initial = c₀)
            a, b = ion(), ion()
            sys = NernstPlanckPoisson((a => 1, b => -1), solver(a); kwargs...)
            step!(sys, 500)
            return sys
        end
        ref = double_layer_with(a -> PoissonSolver(a; ε, wall_value = (i, j) -> j == 1 ? ζ : 0.0); tol = 1e-13)
        sys = double_layer_with(a -> PlatesPoisson(n; ε, ψlo = ζ))
        @test sys.poisson isa PlatesPoisson
        @test sys.poisson_stats == (; converged = true, residual = 0.0)
        ## (scripts/47: relative differences of 4e-15 in ψ, 1e-14 in E, 3e-15 in c)
        @test potential(sys) ≈ potential(ref) rtol = 1e-12
        @test electric_field(sys) ≈ electric_field(ref) rtol = 1e-12
        @test scalar(sys.ions[1]) ≈ scalar(ref.ions[1]) rtol = 1e-12
        @test scalar(sys.ions[2]) ≈ scalar(ref.ions[2]) rtol = 1e-12
        ## the checks of the constructor apply to any solver
        other = ScalarField(D2Q5(), (1, n); κ = 0.05, T = Float64, initial = c₀)   # no walls
        @test_throws r"solid nodes" NernstPlanckPoisson((other => 1,), PlatesPoisson(n; ε))
        @test_throws r"size" NernstPlanckPoisson((other => 1,), PlatesPoisson(n + 1; ε))
        @test_throws r"precision" NernstPlanckPoisson((other => 1,), PlatesPoisson(n; T = Float32, ε))
    end
end
