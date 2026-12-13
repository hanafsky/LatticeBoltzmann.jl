# The Brinkman porosity model (issue #49) and its adjoint. The adjoint with open boundaries is tested here too.
using LatticeBoltzmann, Test
using LatticeBoltzmann: SVector, node_collide, node_vjp, equilibrium, open_node_collide,
                        open_collision_vjp, open_flag, VELOCITY_BC, DENSITY_BC, with_precision

# Enzyme is a weak dependency (handled as in test/adjoint.jl).
const POROSITY_HAS_ENZYME = try
    @eval using Enzyme
    true
catch
    false
end

# Reproducible pseudo-random numbers (uniform in [-1, 1]).
prand(seed, dims...) =
    reshape([2 * mod(sin(seed + 12.9898 * k) * 43758.5453, 1) - 1 for k in 1:prod(dims)], dims)

bumped(x, k, s) = Base.setindex(x, x[k] + s, k)

# An operator with a different viscosity and the same Λ.
porous_with_viscosity(op::TRT, ν) = TRT(; ν, Λ = (1 / op.ωp - 0.5) * (1 / op.ωm - 0.5))
porous_with_viscosity(::BGK, ν) = BGK(; ν)

# A channel with walls at the top and bottom, periodic in the flow direction, with a square obstacle; the
# inverse permeability varies from node to node.
function porous_channel(; nx = 16, ny = 12, collision, force = (3e-4, -1e-4), kwargs...)
    block = (i, j) -> 6 <= i <= 8 && 5 <= j <= 7
    solid = (i, j) -> j == 1 || j == ny || block(i, j)
    α = [0.05 + 0.4 * (0.5 + 0.5 * sin(0.7 * i) * cos(0.9 * j))^2 + (i > 11 ? 0.8 : 0.0) for i in 1:nx, j in 1:ny]
    sim = Simulation(D2Q9(), (nx, ny); collision, T = Float64, force, solid, brinkman = α, kwargs...)
    return sim, block, α
end

# A box with a velocity inflow (left) and a density outflow (right or bottom). The leftmost column is a wall,
# which breaks the periodicity.
function open_box(; nx = 14, ny = 11, collision, U = 0.03, outlet = :right, brinkman = nothing, T = Float64)
    inlet(i, j) = i == 2 && 4 <= j <= ny - 1
    out(i, j) = outlet === :right ? (i == nx && 2 <= j <= ny - 3) : (j == 2 && 8 <= i <= nx - 1)
    solid = (i, j) -> !inlet(i, j) && !out(i, j) && (i <= 2 || i == nx || j == 1 || j == ny ||
                                                     (outlet === :bottom && j == 2) || (6 <= i <= 7 && 6 <= j <= 7))
    return Simulation(D2Q9(), (nx, ny); collision, T, solid, brinkman,
                      velocity_bc = (i, j) -> inlet(i, j) ? (U, 0.0) : nothing,
                      density_bc = (i, j) -> out(i, j) ? 1.0 : nothing)
end

# Inverse permeability inside the box. Bounded below so that finite differences do not make it negative, and 0
# at open-boundary nodes and their neighbours.
open_box_region() = [3 < i < 13 && j > 2 for i in 1:14, j in 1:11]
open_box_permeability(a) =
    [3 < i < 13 && j > 2 ? 0.05 + a * (0.5 + 0.5 * sin(0.9 * i + 0.4 * j))^2 : 0.0 for i in 1:14, j in 1:11]

relative(c) = minimum(c.relative_error)

# An objective that does not define how to get the velocity at porous nodes.
struct UnknownObjective <: LatticeBoltzmann.AbstractObjective
    region::Nothing
end

@testset "porosity" begin
    @testset "α = 0 matches the plain simulation bit for bit $(nameof(typeof(streaming))) $name" for
        streaming in (TwoGrid(), EsotericPull()),
        (name, kwargs) in (("stationary wall", (; force = (1e-5, 2e-6))),
                           ("moving wall", (; force = (1e-5, 0.0),
                                            wall_velocity = (i, j) -> j == 10 ? (0.02, 0.0) : nothing)))

        base = (; collision = TRT(ν = 0.07), T = Float64, streaming, solid = (i, j) -> j == 1 || j == 10,
                velocity = (i, j) -> (0.02 * sin(2π * j / 10), 0.01 * cos(2π * i / 12)), kwargs...)
        plain = Simulation(D2Q9(), (12, 10); base...)
        porous = Simulation(D2Q9(), (12, 10); base..., brinkman = 0)
        @test porous.collision isa Brinkman && !(plain.collision isa Brinkman)
        @test porous.f == plain.f
        step!(plain, 30)
        step!(porous, 30)
        @test porous.f == plain.f
        @test velocity(porous) == velocity(plain) && density(porous) == density(plain)
    end

    @testset "α = 0 matches the plain simulation bit for bit (open boundaries, 3D)" begin
        plain, porous = open_box(collision = TRT(ν = 0.1)), open_box(collision = TRT(ν = 0.1), brinkman = 0)
        step!(plain, 40)
        step!(porous, 40)
        @test porous.f == plain.f && velocity(porous) == velocity(plain)
        kw = (; collision = BGK(ν = 0.1), T = Float32, force = (1.0f-5, 0, 0), solid = (i, j, k) -> k == 1)
        p3, b3 = Simulation(D3Q19(), (6, 6, 6); kw...), Simulation(D3Q19(), (6, 6, 6); kw..., brinkman = (i, j, k) -> nothing)
        @test step!(b3, 20).f == step!(p3, 20).f
    end

    @testset "uniform porous medium (Darcy's law) $(nameof(typeof(lat))) $T $(nameof(typeof(streaming)))" for
        (lat, T) in ((D2Q9(), Float64), (D3Q19(), Float64), (D2Q9(), Float32)),
        streaming in (TwoGrid(), EsotericPull())

        ## In a periodic domain without walls, drag balances the body force at steady state: u = g / α (ρ = 1)
        D = spacedim(lat)
        g = ntuple(d -> d == 1 ? 2e-5 : d == 2 ? -1e-5 : 0.0, D)
        for α in (0.05, 0.8, 1.9)
            sim = Simulation(lat, ntuple(_ -> 4, D); collision = TRT(ν = 0.1), T, streaming, force = g,
                             brinkman = α)
            step!(sim, 600)
            u = velocity(sim)
            for d in 1:D
                @test all(x -> isapprox(x, g[d] / α; rtol = T == Float64 ? 1e-10 : 1e-4, atol = 1e-12), selectdim(u, D + 1, d))
            end
            @test all(≈(1), density(sim))
        end
    end

    @testset "initial velocity" begin
        ## Right after construction, velocity(sim) returns the given velocity, also at porous nodes
        v0 = (i, j) -> (0.02 + 0.001 * j, -0.01)
        sim = Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.1), T = Float64, velocity = v0,
                         nonequilibrium = false, force = (1e-5, 0.0), brinkman = (i, j) -> 0.2 * i)
        u = velocity(sim)
        @test all(I -> u[I, 1] ≈ v0(Tuple(I)...)[1] && u[I, 2] ≈ v0(Tuple(I)...)[2], CartesianIndices((8, 8)))
    end

    @testset "Brinkman flow in a channel (analytical solution) $(nameof(typeof(op)))" for
        op in (TRT(ν = 0.1), BGK(ν = 0.1))

        ## ν u″ - α u + g = 0, u = 0 at the walls (j = 1.5 and ny - 0.5):
        ## u = (g/α) (1 - cosh(k y) / cosh(k h)), k = √(α/ν), y measured from the center of the channel
        ny, g, ν = 34, 1e-6, 0.1
        h = (ny - 2) / 2
        for α in (0.002, 0.02)
            sim = Simulation(D2Q9(), (4, ny); collision = op, T = Float64, force = (g, 0.0),
                             solid = (i, j) -> j == 1 || j == ny, brinkman = α)
            @test steady_state!(sim; tol = 1e-12).converged
            u = velocity(sim)[2, 2:ny-1, 1]
            k = sqrt(α / ν)
            exact = [g / α * (1 - cosh(k * (j - (ny + 1) / 2)) / cosh(k * h)) for j in 2:ny-1]
            ## With BGK the wall position shifts with the viscosity, so the error is larger
            @test maximum(abs, u .- exact) / maximum(exact) < (op isa TRT ? 2e-3 : 2e-2)
            ## Without the porous medium this is Poiseuille flow, with a much larger flow rate
            free = g * h^2 / 2ν
            @test maximum(u) < (α == 0.02 ? 0.5 : 0.95) * free
        end
        ## The larger α, the more the flow stops (approximating a solid)
        flow(α) = (s = Simulation(D2Q9(), (4, ny); collision = op, T = Float64, force = (g, 0.0),
                                  solid = (i, j) -> j == 1 || j == ny, brinkman = α);
                   steady_state!(s; tol = 1e-12); sum(velocity(s)[2, :, 1]))
        Q = flow.((0.0, 0.01, 0.1, 1.0, 1.9))
        @test issorted(Q; rev = true)
        @test Q[end] < 1e-3 * Q[1]
        @test Q[end] ≈ (ny - 2) * g / 1.9 rtol = 0.05
    end

    @testset "getting, setting and checking the inverse permeability" begin
        solid = (i, j) -> j == 1
        sim = Simulation(D2Q9(), (6, 6); collision = TRT(ν = 0.1), solid, brinkman = (i, j) -> i == 3 ? 0.5 : nothing)
        α = inverse_permeability(sim)
        @test α isa Matrix{Float32} && α[3, 2] == 0.5f0 && α[2, 2] == 0 && α[3, 1] == 0
        @test occursin("brinkman", sprint(show, sim))
        set_inverse_permeability!(sim, 0.25)
        @test all(==(0.25f0), inverse_permeability(sim)[:, 2:end]) && all(iszero, inverse_permeability(sim)[:, 1])
        set_inverse_permeability!(sim, fill(1.5, 6, 6))
        @test inverse_permeability(sim)[4, 4] == 1.5f0
        @test_throws ArgumentError set_inverse_permeability!(sim, 2.0)
        @test_throws ArgumentError set_inverse_permeability!(sim, -0.1)
        @test_throws ArgumentError set_inverse_permeability!(sim, fill(0.1, 5, 6))
        @test_throws ArgumentError set_inverse_permeability!(sim, nothing)
        plain = Simulation(D2Q9(), (6, 6); collision = TRT(ν = 0.1), solid)
        @test all(iszero, inverse_permeability(plain))
        @test_throws ArgumentError set_inverse_permeability!(plain, 0.1)
        @test_throws ArgumentError Simulation(D2Q9(), (6, 6); collision = TRT(ν = 0.1), brinkman = NaN)
        @test_throws ArgumentError Simulation(D2Q9(), (6, 6); collision = TRT(ν = 0.1), brinkman = zeros(3, 3))
        ## α = 0 at open-boundary nodes
        @test_throws ArgumentError open_box(collision = TRT(ν = 0.1), brinkman = 0.1)
        @test open_box(collision = TRT(ν = 0.1), brinkman = (i, j) -> 3 < i < 14 ? 0.1 : 0.0) isa Simulation
        ## Can be combined with a sponge layer
        both = Simulation(D2Q9(), (8, 8); collision = TRT(ν = 0.1), T = Float64, solid, force = (1e-5, 0.0),
                          sponge = (i, j) -> i > 5 ? 3.0 : 1.0, brinkman = 0.3)
        @test occursin("sponge", sprint(show, both)) && occursin("brinkman", sprint(show, both))
        step!(both, 400)
        @test all(isfinite, velocity(both)) && maximum(velocity(both)[:, :, 1]) < 1e-5 / 0.3 * 1.1
    end

    # The state of a single node.
    function local_state(lat, seed)
        D, Q = spacedim(lat), nq(lat)
        u = SVector{D}(0.05 .* prand(seed, D))
        fl = equilibrium(0.03, u, lat) .+ Tuple(0.01 .* prand(seed + 1, Q))
        G = SVector{D}(0.01 .* prand(seed + 2, D))
        λ = Tuple(prand(seed + 3, Q))
        return fl, G, λ
    end

    # (∂/∂hl, ∂/∂ω, ∂/∂G, ∂/∂α) of λ·h′ by central differences.
    function fd_node(op, α, fl::NTuple{Q}, lat, G::SVector{D}, λ; h = 1e-6) where {Q,D}
        value(op, α, fl, G) = sum(λ .* node_collide(BrinkmanNode(op, α), fl, lat, G))
        dfl = ntuple(k -> (value(op, α, bumped(fl, k, h), G) - value(op, α, bumped(fl, k, -h), G)) / 2h, Q)
        rates = relaxation_rates(op)
        dω = ntuple(k -> (value(typeof(op)(bumped(rates, k, h)...), α, fl, G) -
                          value(typeof(op)(bumped(rates, k, -h)...), α, fl, G)) / 2h, length(rates))
        dG = ntuple(k -> (value(op, α, fl, SVector{D}(bumped(Tuple(G), k, h))) -
                          value(op, α, fl, SVector{D}(bumped(Tuple(G), k, -h)))) / 2h, D)
        dα = (value(op, α + h, fl, G) - value(op, α - h, fl, G)) / 2h
        return dfl, dω, dG, dα
    end

    near(a, b; rtol) = maximum(abs.(collect(a) .- collect(b))) <= rtol * max(maximum(abs.(collect(b))), 1e-3)

    @testset "VJP of a porous node (hand-written) $(nameof(typeof(lat))) $(nameof(typeof(op)))" for
        lat in (D2Q9(), D3Q19(), D3Q27()), op in (BGK(τ = 0.8), TRT(τ = 0.8, Λ = 0.1))

        for seed in 1:3, α in (0.0, 0.3, 1.6)
            fl, G, λ = local_state(lat, seed)
            node = BrinkmanNode(op, α)
            ## The collision equals the collision of the inner operator with the force G - α ρ u
            δρ = sum(fl)
            ρu = (sum(fl .* velocities(lat)) + G / 2) / (1 + α / 2)
            @test collect(node_collide(node, fl, lat, G)) ≈ collect(node_collide(op, fl, lat, G - α * ρu)) rtol = 1e-13
            ## The momentum grows by G - α ρ u
            after = sum(node_collide(node, fl, lat, G) .* velocities(lat))
            @test after ≈ sum(fl .* velocities(lat)) + G - α * ρu rtol = 1e-12
            λin, gω, gG, gα = node_vjp(AnalyticVJP(), node, fl, lat, G, λ)
            dfl, dω, dG, dα = fd_node(op, α, fl, lat, G, λ)
            @test near(λin, dfl; rtol = 1e-8)
            @test near(gω, dω; rtol = 1e-8)
            @test near(gG, dG; rtol = 1e-8)
            @test isapprox(gα, dα; rtol = 1e-8, atol = 1e-11)
            ## collision_vjp gives the first three, without the α sensitivity
            @test collision_vjp(AnalyticVJP(), node, fl, lat, G, λ) == (λin, gω, gG)
            ## At α = 0 it matches the VJP of the unwrapped operator (only the α sensitivity is added)
            if α == 0
                plain = collision_vjp(AnalyticVJP(), op, fl, lat, G, λ)
                @test near(λin, plain[1]; rtol = 1e-14) && near(gG, plain[3]; rtol = 1e-14)
                @test abs(gα) > 1e-6
            end
        end
        fl, G, λ = local_state(lat, 1)
        node32 = BrinkmanNode(with_precision(Float32, op), 0.3f0)
        r32 = node_vjp(AnalyticVJP(), node32, Float32.(fl), lat, Float32.(G), Float32.(λ))
        @test r32[4] isa Float32 && r32[1] isa NTuple{nq(lat),Float32}
    end

    # Open-boundary node: (∂/∂hl, ∂/∂ω) of λ·h′ by central differences.
    function fd_open(op, fl::NTuple{Q}, t, ub, δρb, lat, λ; h = 1e-6) where {Q}
        F = zero(ub)
        value(op, fl) = sum(λ .* open_node_collide(op, fl, t, ub, δρb, lat, F))
        dfl = ntuple(k -> (value(op, bumped(fl, k, h)) - value(op, bumped(fl, k, -h))) / 2h, Q)
        rates = relaxation_rates(op)
        dω = ntuple(k -> (value(typeof(op)(bumped(rates, k, h)...), fl) -
                          value(typeof(op)(bumped(rates, k, -h)...), fl)) / 2h, length(rates))
        return dfl, dω
    end

    open_cases(lat) = [(open_flag(kind, normal), kind) for kind in (VELOCITY_BC, DENSITY_BC),
                       normal in 2:(2 * spacedim(lat) + 1)]

    @testset "VJP of an open-boundary node (hand-written) $(nameof(typeof(lat))) $(nameof(typeof(op)))" for
        lat in (D2Q9(), D3Q19()), op in (BGK(τ = 0.8), TRT(τ = 0.7, Λ = 0.1))

        D = spacedim(lat)
        for (t, kind) in open_cases(lat), seed in 1:2
            fl, _, λ = local_state(lat, seed)
            ub = SVector{D}(0.04 .* prand(seed + 5, D))
            δρb = 0.02
            λin, gω = open_collision_vjp(AnalyticVJP(), op, fl, t, ub, δρb, lat, zero(ub), λ)
            dfl, dω = fd_open(op, fl, t, ub, δρb, lat, λ)
            @test near(λin, dfl; rtol = 1e-8)
            @test near(gω, dω; rtol = 1e-8)
            ## Does not depend on the distributions of the incoming directions
            @test count(iszero, λin) >= 1 && any(!iszero, λin)
        end
    end

    # Unsteady gradients (inverse permeability field, body force, viscosity, initial state) against central
    # differences.
    function check_porous(sim, α, obj, nsteps; time, vjp = LatticeBoltzmann.default_vjp(sim.collision))
        op, F = sim.collision.op, sim.force
        r = adjoint_gradient(sim, obj, nsteps; time, vjp)
        @test r.value ≈ forward_objective(sim, obj, nsteps; time) rtol = 1e-13
        errors = Float64[]
        ## Inverse permeability (only fluid nodes are perturbed)
        d = prand(21, size(α)...) .* (Array(sim.flags) .== 0x00) .* (α .> 0)
        d ./= sqrt(sum(abs2, d))
        c = gradient_check(x -> forward_objective(sim, obj, nsteps; time, brinkman = x), α, r.brinkman_field;
                           direction = d, steps = 10.0 .^ (-2:-1:-6))
        push!(errors, relative(c))
        ## Initial state
        f0 = LatticeBoltzmann._state(sim)
        d = prand(11, size(f0)...)
        c = gradient_check(x -> forward_objective(sim, obj, nsteps; time, initial = x), f0, r.initial;
                           direction = d ./ sqrt(sum(abs2, d)), steps = 10.0 .^ (-2:-1:-6))
        push!(errors, relative(c))
        ## Viscosity
        c = gradient_check(x -> forward_objective(sim, obj, nsteps; time, collision = porous_with_viscosity(op, x)),
                           viscosity(op), r.viscosity; steps = 10.0 .^ (-3:-1:-7))
        push!(errors, relative(c))
        ## Body force (cannot be used with open boundaries)
        if !sim.open_boundaries
            c = gradient_check(x -> forward_objective(sim, obj, nsteps; time, force = x), collect(F),
                               collect(r.force); direction = [0.8, -0.6], steps = 10.0 .^ (-3:-1:-7))
            push!(errors, relative(c))
        end
        return r, errors
    end

    function unsteady_porous(collision)
        velocity = (i, j) -> (0.03 * sin(2π * j / 12) + 0.01, 0.02 * cos(2π * i / 16))
        density = (i, j) -> 1 + 0.01 * sin(2π * i / 16)
        sim, block, α = porous_channel(; collision, velocity, density)
        step!(sim, 5)
        return sim, block, α
    end

    @testset "unsteady gradient (porosity) $(nameof(typeof(op))) $name" for
        op in (BGK(ν = 0.05), TRT(ν = 0.05)),
        (name, time) in (("kinetic energy", :final), ("flow rate", :mean), ("dissipation", :mean),
                         ("drag", :final))

        sim, block, α = unsteady_porous(op)
        obj = name == "kinetic energy" ? KineticEnergy(region = (i, j) -> i > 8) :
              name == "flow rate" ? FlowRate(1) :
              name == "dissipation" ? BrinkmanDissipation() : wall_force_objective(sim, block, 1)
        f_before = copy(sim.f)
        r, errors = check_porous(sim, α, obj, 40; time)
        @test all(<(1e-6), errors)
        @test sim.f == f_before && inverse_permeability(sim) == α .* .!issolid(sim)
        @test size(r.brinkman_field) == size(sim) && all(iszero, r.brinkman_field[issolid(sim)])
        @test any(!iszero, r.brinkman_field)
    end

    @testset "objectives (porosity)" begin
        sim, block, α = unsteady_porous(TRT(ν = 0.05))
        step!(sim, 20)
        ρ, u, fluid = density(sim), velocity(sim), .!issolid(sim)
        e = ρ .* (u[:, :, 1] .^ 2 .+ u[:, :, 2] .^ 2)
        @test objective_value(sim, FlowRate(1)) ≈ sum((ρ.*u[:, :, 1])[fluid]) rtol = 1e-12
        @test objective_value(sim, KineticEnergy()) ≈ sum(e[fluid]) / 2 rtol = 1e-12
        @test objective_value(sim, BrinkmanDissipation()) ≈ sum((α.*e)[fluid]) rtol = 1e-12
        mask = [i <= 6 for i in 1:16, j in 1:12]
        @test objective_value(sim, BrinkmanDissipation(region = mask)) ≈ sum((α.*e)[fluid.&mask]) rtol = 1e-12
        ## Without porosity the dissipation is zero and the sensitivity array is empty
        plain = Simulation(D2Q9(), (8, 8); collision = TRT(ν = 0.1), T = Float64, force = (1e-5, 0.0),
                           solid = (i, j) -> j == 1)
        step!(plain, 10)
        @test objective_value(plain, BrinkmanDissipation()) == 0
        @test isempty(adjoint_gradient(plain, FlowRate(1), 3).brinkman_field)
        ## Mean pressure
        p = pressure_objective(sim, (i, j) -> i == 3)
        @test objective_value(sim, p) ≈ sum(ρ[3, j] - 1 for j in 2:11) / 30 rtol = 1e-10
        @test_throws ArgumentError pressure_objective(sim, (i, j) -> j == 1)
        @test_throws ArgumentError pressure_objective(sim, trues(3, 3))
        ## An objective that does not know how to get the velocity at porous nodes is rejected
        @test_throws ArgumentError objective_value(sim, UnknownObjective(nothing))
        @test_throws ArgumentError adjoint_gradient(sim, UnknownObjective(nothing), 2)
        ## The inverse permeability can be replaced (sim is unchanged)
        @test forward_objective(sim, FlowRate(1), 5; brinkman = 0) > forward_objective(sim, FlowRate(1), 5)
        @test_throws ArgumentError forward_objective(sim, FlowRate(1), 5; brinkman = 2.5)
    end

    @testset "unsteady gradient (open boundaries) $(nameof(typeof(op))) $outlet" for
        op in (BGK(ν = 0.1), TRT(ν = 0.1)), outlet in (:right, :bottom)

        α = open_box_permeability(0.3)
        sim = open_box(; collision = op, outlet, brinkman = α)
        step!(sim, 25)
        for (obj, time) in ((pressure_objective(sim, (i, j) -> i == 3), :final), (KineticEnergy(), :mean),
                            (BrinkmanDissipation(), :final))
            r, errors = check_porous(sim, α, obj, 40; time)
            @test all(<(1e-6), errors)
            ## The adjoint does not reach solid nodes
            @test all(iszero, r.initial[issolid(sim), :])
            ## It also depends on the distributions at open-boundary nodes
            open = (Array(sim.flags) .!= 0x00) .& .!issolid(sim)
            @test any(!iszero, r.initial[open, :])
        end
        ## Open boundaries cannot be combined with a body force
        @test_throws ArgumentError forward_objective(sim, KineticEnergy(), 2; force = (1e-5, 0.0))
        ## An open-boundary simulation without porosity
        plain = open_box(; collision = op, outlet)
        step!(plain, 25)
        obj = pressure_objective(plain, (i, j) -> i == 3)
        r = adjoint_gradient(plain, obj, 30)
        f0 = LatticeBoltzmann._state(plain)
        d = prand(3, size(f0)...)
        c = gradient_check(x -> forward_objective(plain, obj, 30; initial = x), f0, r.initial;
                           direction = d ./ sqrt(sum(abs2, d)), steps = 10.0 .^ (-2:-1:-6))
        @test relative(c) < 1e-6
        c = gradient_check(x -> forward_objective(plain, obj, 30; collision = porous_with_viscosity(op, x)), 0.1,
                           r.viscosity; steps = 10.0 .^ (-3:-1:-7))
        @test relative(c) < 1e-6
    end

    @testset "steady adjoint (porosity, force-driven) $(nameof(typeof(op)))" for
        op in (BGK(ν = 0.1), TRT(ν = 0.1))

        function steady(α; collision = op, force = (5e-4, 0.0))
            ## Giving it the same name as the outer `sim` would make the closure overwrite the outer variable
            s = porous_channel(; collision, force)[1]
            set_inverse_permeability!(s, α)
            @test steady_state!(s; tol = 1e-14, check = 50).converged
            return s
        end
        _, block, α = porous_channel(; collision = op)
        sim = steady(α)
        fluid = Array(sim.flags) .== 0x00
        d = prand(31, size(α)...) .* fluid
        d ./= sqrt(sum(abs2, d))
        for obj in (FlowRate(1), BrinkmanDissipation(), wall_force_objective(sim, block, 1))
            r = steady_adjoint(sim, obj; tol = 1e-12)
            @test r.converged && r.forward_residual < 1e-13
            c = gradient_check(x -> objective_value(steady(x), obj), α, r.brinkman_field; direction = d,
                               steps = [1e-3, 1e-4])
            @test relative(c) < 1e-6
            c = gradient_check(x -> objective_value(steady(α; collision = porous_with_viscosity(op, x)), obj), 0.1,
                               r.viscosity; steps = [1e-5, 1e-6])
            @test relative(c) < 1e-6
            ## Starting from the previous adjoint variables converges right away
            again = steady_adjoint(sim, obj; tol = 1e-12, initial = r.adjoint)
            @test again.converged && again.iterations <= 20
            @test again.brinkman_field ≈ r.brinkman_field rtol = 1e-8
        end
        @test_throws ArgumentError steady_adjoint(sim, FlowRate(1); initial = zeros(3, 3, 9))
    end

    @testset "steady adjoint (pressure drop with open boundaries) $(nameof(typeof(op))) $outlet" for
        op in (BGK(ν = 0.1), TRT(ν = 0.1)), outlet in (:right, :bottom)

        α = open_box_permeability(0.2)
        function steady(α; collision = op)
            s = open_box(; collision, outlet, brinkman = α)
            @test steady_state!(s; tol = 1e-14, check = 50).converged
            return s
        end
        sim = steady(α)
        fluid = Array(sim.flags) .== 0x00
        d = prand(41, size(α)...) .* fluid .* open_box_region()
        d ./= sqrt(sum(abs2, d))
        obj = pressure_objective(sim, (i, j) -> i == 3)
        r = steady_adjoint(sim, obj; tol = 1e-12)
        @test r.converged && r.forward_residual < 1e-13
        @test r.value > 0
        c = gradient_check(x -> objective_value(steady(x), obj), α, r.brinkman_field; direction = d,
                           steps = [1e-3, 1e-4])
        @test relative(c) < 1e-6
        c = gradient_check(x -> objective_value(steady(α; collision = porous_with_viscosity(op, x)), obj), 0.1,
                           r.viscosity; steps = [1e-5, 1e-6])
        @test relative(c) < 1e-6
        ## More resistance increases the pressure drop
        @test sum(r.brinkman_field) > 0
        ## Fluid connected to an open boundary does not have the mass mode subtracted
        @test all(iszero, LatticeBoltzmann._closed_components(sim.flags, sim.lattice)[1])
        ## A replaced Brinkman inverse permeability passes the same checks as at construction
        @test_throws ArgumentError AdjointWorkspace(sim; collision = Brinkman(op, zeros(2, 2)))
        @test_throws ArgumentError forward_objective(sim, obj, 2; collision = Brinkman(op, fill(0.1, size(α))))
        @test_throws ArgumentError forward_objective(sim, obj, 2; collision = Brinkman(op, fill(2.5, size(α)) .* fluid))
    end

    @testset "turbulence models: Smagorinsky can be combined, WALE cannot" begin
        @test Simulation(D2Q9(), (8, 8); collision = Smagorinsky(TRT(ν = 0.01)), brinkman = 0.1) isa Simulation
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8); collision = WALE(TRT(ν = 0.01)), brinkman = 0.1)
    end

    @testset "steady adjoint: a domain with only velocity boundaries is not supported" begin
        wall(i, j) = j == 1 || j == 8
        closed = Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.1), T = Float64, solid = wall,
                            velocity_bc = (i, j) -> (i == 1 || i == 8) && !wall(i, j) ? (0.0, 0.0) : nothing)
        @test_throws ArgumentError steady_adjoint(closed, pressure_objective(closed, (i, j) -> i == 4))
        ## The unsteady adjoint handles it
        @test adjoint_gradient(closed, pressure_objective(closed, (i, j) -> i == 4), 3).value isa Float64
    end

    @testset "Float32 and unsupported simulations" begin
        sim, block, α = porous_channel(; collision = TRT(ν = 0.05))
        sim32 = Simulation(D2Q9(), (16, 12); collision = TRT(ν = 0.05), T = Float32, force = (3e-4, -1e-4),
                           solid = issolid(sim), brinkman = α)
        r, r32 = adjoint_gradient(sim, FlowRate(1), 20), adjoint_gradient(sim32, FlowRate(1), 20)
        @test eltype(r32.brinkman_field) == Float32
        @test r32.value ≈ r.value rtol = 1e-4
        @test r32.brinkman_field ≈ r.brinkman_field rtol = 1e-3
        ## The adjoint does not support sponge layers (also when combined with porosity)
        sponge = Simulation(D2Q9(), (8, 8); collision = TRT(ν = 0.1), T = Float64, solid = (i, j) -> j == 1,
                            sponge = (i, j) -> i > 5 ? 2.0 : 1.0, brinkman = 0.1)
        @test_throws ArgumentError adjoint_gradient(sponge, FlowRate(1), 2)
        ## The hand-written VJP is only for BGK and TRT (decided by the wrapped operator)
        reg = Simulation(D2Q9(), (8, 8); collision = Regularized(ν = 0.1), T = Float64, solid = (i, j) -> j == 1,
                         brinkman = 0.1)
        @test_throws ArgumentError adjoint_gradient(reg, FlowRate(1), 2; vjp = AnalyticVJP())
        @test LatticeBoltzmann.default_vjp(reg.collision) === EnzymeVJP()
        @test LatticeBoltzmann.default_vjp(sim.collision) === AnalyticVJP()
        @test relaxation_rates(sim.collision) == relaxation_rates(TRT(ν = 0.05))
    end

    if POROSITY_HAS_ENZYME
        @testset "VJP of a porous node (Enzyme) $(nameof(typeof(lat))) $(nameof(typeof(op)))" for
            lat in (D2Q9(), D3Q19()), op in (BGK(τ = 0.8), TRT(τ = 0.8, Λ = 0.1), Regularized(τ = 0.8))

            contracted(node, fl, G, λ, lat) = sum(map(*, λ, node_collide(node, fl, lat, G)))
            for seed in 1:2, α in (0.3, 1.6)
                fl, G, λ = local_state(lat, seed)
                node = BrinkmanNode(op, α)
                ## Differentiate the collision of the porous node itself with Enzyme (independent of the version
                ## that applies the chain rule by hand)
                dnode, dfl, dG = Enzyme.autodiff(Enzyme.Reverse, contracted, Enzyme.Active, Enzyme.Active(node),
                                                 Enzyme.Active(fl), Enzyme.Active(G), Enzyme.Const(λ),
                                                 Enzyme.Const(lat))[1]
                fd = fd_node(op, α, fl, lat, G, λ)
                @test near(dfl, fd[1]; rtol = 1e-8) && isapprox(dnode.α, fd[4]; rtol = 1e-8, atol = 1e-11)
                ## The VJP of the inner operator plus the chain rule
                for vjp in (op isa Regularized ? (EnzymeVJP(),) : (AnalyticVJP(), EnzymeVJP()))
                    λin, gω, gG, gα = node_vjp(vjp, node, fl, lat, G, λ)
                    @test near(λin, dfl; rtol = 1e-12)
                    @test near(gω, relaxation_rates(dnode.op); rtol = 1e-11)
                    @test near(gG, dG; rtol = 1e-12)
                    @test gα ≈ dnode.α rtol = 1e-11
                end
            end
        end

        @testset "VJP of an open-boundary node (Enzyme) $(nameof(typeof(lat))) $(nameof(typeof(op)))" for
            lat in (D2Q9(), D3Q19()), op in (BGK(τ = 0.8), TRT(τ = 0.7, Λ = 0.1), Regularized(τ = 0.8),
                                              RecursiveRegularized(τ = 0.8))

            D = spacedim(lat)
            for (t, kind) in open_cases(lat)
                fl, _, λ = local_state(lat, 1)
                ub = SVector{D}(0.04 .* prand(6, D))
                λin, gω = open_collision_vjp(EnzymeVJP(), op, fl, t, ub, 0.02, lat, zero(ub), λ)
                dfl, dω = fd_open(op, fl, t, ub, 0.02, lat, λ)
                @test near(λin, dfl; rtol = 1e-8)
                @test near(gω, dω; rtol = 1e-8)
                if op isa Union{BGK,TRT}
                    a = open_collision_vjp(AnalyticVJP(), op, fl, t, ub, 0.02, lat, zero(ub), λ)
                    @test near(λin, a[1]; rtol = 1e-12) && near(gω, a[2]; rtol = 1e-11)
                end
            end
        end

        @testset "Enzyme adjoint sweep (porosity and open boundaries) $(nameof(typeof(op)))" for
            op in (TRT(ν = 0.1), Regularized(ν = 0.1), Cumulant(ν = 0.1, ωb = 1.2, ωh = 0.9))

            α = open_box_permeability(0.3)
            sim = open_box(; collision = op, brinkman = α)
            step!(sim, 25)
            obj = pressure_objective(sim, (i, j) -> i == 3)
            r = adjoint_gradient(sim, obj, 30; time = :mean, vjp = EnzymeVJP())
            d = prand(21, size(α)...) .* (Array(sim.flags) .== 0x00) .* open_box_region()
            c = gradient_check(x -> forward_objective(sim, obj, 30; time = :mean, brinkman = x), α,
                               r.brinkman_field; direction = d ./ sqrt(sum(abs2, d)), steps = 10.0 .^ (-2:-1:-6))
            @test relative(c) < 1e-6
            f0 = LatticeBoltzmann._state(sim)
            d = prand(11, size(f0)...)
            c = gradient_check(x -> forward_objective(sim, obj, 30; time = :mean, initial = x), f0, r.initial;
                               direction = d ./ sqrt(sum(abs2, d)), steps = 10.0 .^ (-2:-1:-6))
            @test relative(c) < 1e-6
            if op isa TRT
                a = adjoint_gradient(sim, obj, 30; time = :mean)
                @test r.brinkman_field ≈ a.brinkman_field rtol = 1e-10
                @test r.initial ≈ a.initial rtol = 1e-10
            end
        end
    elseif get(ENV, "CI", "false") == "true"
        @test POROSITY_HAS_ENZYME
    else
        @info "Enzyme cannot be loaded; skipping the EnzymeVJP tests for porosity and open boundaries"
    end
end
