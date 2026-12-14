# Shape optimization with a few parameters (issue #51): area-preserving star shapes, the map from SDF to
# porosity (path A), and the adjoint of interpolated bounce-back with sensitivities to wall distances (path B).
using LatticeBoltzmann, Test
using LatticeBoltzmann: SVector, pull_interpolated, adjoint_stream!, adjoint_stream_interpolated!,
                        interpolation_derivative, node_value, node_gradient, BrinkmanNode, SOLID, FLUID,
                        with_precision

# Reproducible pseudo-random numbers (uniform on [-1, 1]).
srand(seed, dims...) =
    reshape([2 * mod(sin(seed + 12.9898 * k) * 43758.5453, 1) - 1 for k in 1:prod(dims)], dims)

# A small channel with walls at top and bottom. Parabolic velocity inlet on the left, density 1 outlet on the
# right. The body is on the center line.
function small_channel(; R = 2.5, nx = 41, ny = 18, xc = 14.0, umax = 0.05, ν = 0.05, αmax = 1.5, width = 1.0)
    H = ny - 2
    grid = Grid((nx, ny); origin = (-0.5, -1.0))
    wall(i, j) = j == 1 || j == ny
    profile(j) = 4umax * (j - 1.5) * (H - (j - 1.5)) / H^2
    common = (; collision = TRT(; ν), T = Float64, solid = wall,
              velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (profile(j), 0.0) : nothing,
              density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing)
    family = FourierBody((xc, H / 2), R)
    porous = Simulation(D2Q9(), (nx, ny); common..., brinkman = 0)
    design = ShapeDesign(family, porous; grid, αmax, width)
    sharp(p) = Simulation(D2Q9(), (nx, ny); common..., grid, shape = family(p))
    near(i, j) = abs(i - 1 - xc) < 3R
    return (; porous, design, family, grid, sharp, near, common, nx, ny)
end

@testset "shape optimization" begin
    @testset "area-preserving star shape" begin
        for a in ([0.0, 0.0], [0.3, -0.1, 0.05], [-0.2, 0.15, 0.1, -0.05])
            s = FourierShape((1.0, -2.0), 3.0, a)
            ## Area = (1/2)∮ r² dφ (the trapezoidal rule converges exponentially for periodic functions)
            φs = range(0, 2π; length = 2001)[1:end-1]
            @test sum(φ -> surface_radius(s, φ)^2, φs) / 2 * (2π / length(φs)) ≈ 9π rtol = 1e-12
            ## Zero on the surface, negative inside, positive outside
            for φ in (0.3, 1.7, 4.0)
                e = SVector(cos(φ), sin(φ))
                r = surface_radius(s, φ)
                @test abs(sdf(s, s.center + r * e)) < 1e-12
                @test sdf(s, s.center + 0.9r * e) < 0 < sdf(s, s.center + 1.1r * e)
            end
            ## Near the surface it agrees with the distance to first order (shift slightly along the normal)
            @test sdf(s, s.center + (surface_radius(s, 0.0) + 1e-3) * SVector(1.0, 0.0)) ≈ 1e-3 rtol = 1e-3
            ## Symmetric about the x axis
            @test sdf(s, SVector(2.1, -2.0 + 1.3)) ≈ sdf(s, SVector(2.1, -2.0 - 1.3))
        end
        @test_throws ArgumentError FourierShape((0.0, 0.0), 1.0, [0.6, -0.5])
        @test_throws ArgumentError FourierShape((0.0, 0.0), -1.0, [0.1])
        ## Hand-written parameter derivative vs central differences
        body = FourierBody((0.5, 0.2), 2.0)
        p = [0.25, -0.1, 0.07]
        xs = [SVector(0.5 + 2.3 * cos(t), 0.2 + 1.6 * sin(t)) for t in 0.1:0.37:6.2]
        d1, G1 = sdf_with_gradient(body, p, xs)
        d2, G2 = sdf_with_gradient(a -> FourierShape((0.5, 0.2), 2.0, a), p, xs; step = 1e-6)
        @test d1 == d2
        @test maximum(abs, G1 .- G2) < 1e-8 * maximum(abs, G1)
    end

    @testset "transpose of interpolated bounce-back" begin
        lat = D2Q9()
        dims = (14, 11)
        flags = fill(FLUID, dims)
        for I in CartesianIndices(dims)
            i, j = Tuple(I)
            ## Wall, circle, a plate one node thick (links whose far-side neighbour is solid)
            (j == 1 || (i - 7)^2 + (j - 6)^2 <= 5 || (i == 3 && 3 <= j <= 8)) && (flags[I] = SOLID)
        end
        for seed in 1:3
            qw = 0.05 .+ 0.95 .* (srand(seed, dims..., 9) .+ 1) ./ 2
            f, μ = srand(seed + 1, dims..., 9), srand(seed + 2, dims..., 9)
            μ[flags .== SOLID, :] .= 0
            Pf, λ = zeros(dims..., 9), zeros(dims..., 9)
            for I in CartesianIndices(dims)
                flags[I] == SOLID || (Pf[I, :] .= pull_interpolated(f, flags, qw, lat, I))
                adjoint_stream_interpolated!(λ, μ, flags, qw, lat, I)
            end
            @test sum(Pf .* μ) ≈ sum(f .* λ) rtol = 1e-13
            ## Derivative with respect to the wall distance vs central differences
            for I in (CartesianIndex(7, 3), CartesianIndex(4, 5), CartesianIndex(2, 6), CartesianIndex(9, 6)), q in 2:9
                h = 1e-6
                qp, qm = copy(qw), copy(qw)
                qp[I, q] += h
                qm[I, q] -= h
                fd = (pull_interpolated(f, flags, qp, lat, I)[q] - pull_interpolated(f, flags, qm, lat, I)[q]) / 2h
                @test interpolation_derivative(f, flags, qw, lat, I, q) ≈ fd atol = 1e-8
            end
        end
        ## With all distances 1/2 it equals the transpose of halfway bounce-back
        μ = srand(7, dims..., 9)
        μ[flags .== SOLID, :] .= 0
        a, b = zeros(dims..., 9), zeros(dims..., 9)
        for I in CartesianIndices(dims)
            adjoint_stream_interpolated!(a, μ, flags, fill(0.5, dims..., 9), lat, I)
            adjoint_stream!(b, μ, flags, lat, I)
        end
        @test a ≈ b rtol = 1e-14
    end

    @testset "force on a porous body BrinkmanForce" begin
        lat = D2Q9()
        fl = (0.01, 0.02, -0.01, 0.005, 0.0, 0.003, -0.002, 0.001, 0.004)
        G = SVector(1e-3, -2e-3)
        for α in (0.0, 0.4, 1.5), d in (1, 2)
            node = BrinkmanNode(with_precision(Float64, TRT(τ = 0.8)), α)
            obj = BrinkmanForce(d)
            v = node_value(obj, fl, lat, G, node)
            df, dG, dα = node_gradient(obj, fl, lat, G, node)
            h = 1e-7
            for q in 1:9
                fp = Base.setindex(fl, fl[q] + h, q)
                fm = Base.setindex(fl, fl[q] - h, q)
                @test (node_value(obj, fp, lat, G, node) - node_value(obj, fm, lat, G, node)) / 2h ≈ df[q] atol = 1e-8
            end
            for k in 1:2
                e = SVector(ntuple(i -> i == k ? h : 0.0, 2))
                @test (node_value(obj, fl, lat, G + e, node) - node_value(obj, fl, lat, G - e, node)) / 2h ≈ dG[k] atol = 1e-8
            end
            np, nm = BrinkmanNode(node.op, α + h), BrinkmanNode(node.op, max(α - h, 0.0))
            α > 0 && @test (node_value(obj, fl, lat, G, np) - node_value(obj, fl, lat, G, nm)) / 2h ≈ dα atol = 1e-7
            α == 0 && @test v == 0
        end
        ## Drive a periodic channel (walls at top and bottom) by a body force, with a porous block (symmetric
        ## top to bottom) inside. At steady state the total body force balances wall friction plus porous drag,
        ## and the lateral force vanishes
        g = 2e-6
        sim = Simulation(D2Q9(), (20, 14); collision = TRT(ν = 0.1), T = Float64, force = (g, 0.0),
                         solid = (i, j) -> j == 1 || j == 14,
                         brinkman = (i, j) -> 6 <= i <= 10 && 5 <= j <= 10 ? 0.8 : 0.0)
        steady_state!(sim; tol = 1e-12)
        walls = [j == 1 || j == 14 for i in 1:20, j in 1:14]
        Fb = objective_value(sim, BrinkmanForce(1))
        @test Fb > 0
        @test Fb + wall_force(sim, walls)[1] ≈ g * count(!, issolid(sim)) rtol = 1e-8
        @test objective_value(sim, BrinkmanForce(2)) ≈ 0 atol = 1e-12 * Fb
        @test_throws ArgumentError objective_value(sim, BrinkmanForce(3))
    end

    @testset "path A: SDF to porosity" begin
        c = small_channel()
        p = [0.2, 0.05]
        α = inverse_permeability(c.design, p)
        @test all(0 .<= α .< 1.5)
        @test all(iszero, α[.!c.design.active])
        @test maximum(α) > 1.4
        ## The area of the smoothed body is π (R² + π² ε²/12) (for a circle). Nearly constant whatever the
        ## parameters
        @test body_area(c.design, [0.0, 0.0]) ≈ π * (2.5^2 + π^2 / 12) rtol = 0.02
        @test body_area(c.design, p) ≈ body_area(c.design, [0.0, 0.0]) rtol = 0.02
        ## Gradient of a linear function of α vs central differences
        w = srand(3, size(α)...)
        check = gradient_check(x -> sum(w .* inverse_permeability(c.design, x)), p, design_gradient(c.design, p, w);
                               steps = [1e-4, 1e-5, 1e-6])
        @test minimum(check.relative_error) < 1e-8
        ## A family differentiated by central differences gives the same gradient
        generic = ShapeDesign(a -> FourierShape((14.0, 8.0), 2.5, a), c.porous; grid = c.grid, αmax = 1.5)
        @test design_gradient(generic, p, w) ≈ design_gradient(c.design, p, w) rtol = 1e-7
        ## Gradient through the flow (unsteady, force on the body after 120 steps)
        sim = c.porous
        set_inverse_permeability!(sim, α)
        step!(sim, 150)
        obj = BrinkmanForce(1; region = c.near)
        r = adjoint_gradient(sim, obj, 120)
        g = design_gradient(c.design, p, r.brinkman_field)
        J(x) = forward_objective(sim, obj, 120; brinkman = inverse_permeability(c.design, x))
        @test J(p) ≈ r.value
        check = gradient_check(J, p, g; direction = [0.6, -0.8], steps = [1e-4, 1e-5, 1e-6])
        @test minimum(check.relative_error) < 1e-7
        @test_throws ArgumentError design_gradient(c.design, p, zeros(3, 3))
        @test_throws ArgumentError ShapeDesign(c.family, sim; αmax = 2.0)
    end

    @testset "path B: adjoint of interpolated bounce-back" begin
        c = small_channel()
        p = [0.15, -0.05]
        sim = c.sharp(p)
        step!(sim, 150)
        body = issolid(sim) .& c.design.active
        @test body == body_mask(c.design, p)
        ## The body-force objective has the same value as wall_force
        obj = wall_force_objective(sim, body, 1)
        @test obj isa InterpolatedWallForce
        @test objective_value(sim, obj) ≈ wall_force(sim, body)[1] rtol = 1e-14
        r = adjoint_gradient(sim, obj, 100)
        @test r.value ≈ forward_objective(sim, obj, 100)
        @test size(r.wall_distance_field) == size(sim.qw)
        ## Gradient with respect to wall distances (perturb only links pointing into the body; avoid d near 1/2)
        qw = Array(sim.qw)
        dir = zeros(size(qw))
        links = LatticeBoltzmann._body_links(c.design, Array(sim.flags), sim.lattice)
        @test !isempty(links)
        for (k, (I, q)) in enumerate(links)
            abs(qw[I, q] - 0.5) > 0.02 && 0.02 < qw[I, q] < 0.98 && (dir[I, q] = srand(k, 1)[1])
        end
        dir ./= sqrt(sum(abs2, dir))
        Jq(x) = forward_objective(sim, wall_force_objective(sim, body, 1; wall_distance = x), 100; wall_distance = x)
        check = gradient_check(Jq, qw, r.wall_distance_field; direction = dir, steps = [1e-3, 1e-4, 1e-5])
        @test minimum(check.relative_error) < 1e-6
        ## Gradient with respect to the shape parameters (within the range where the solid nodes do not change)
        @test wall_distances(c.design, p, sim) ≈ qw rtol = 1e-12
        g = wall_distance_gradient(c.design, p, sim, r.wall_distance_field)
        d = [0.8, 0.6]
        @test all(h -> body_mask(c.design, p .+ h .* d) == body && body_mask(c.design, p .- h .* d) == body,
                  [1e-4, 1e-5, 1e-6])
        function Jp(x)
            w = wall_distances(c.design, x, sim)
            return forward_objective(sim, wall_force_objective(sim, body, 1; wall_distance = w), 100; wall_distance = w)
        end
        check = gradient_check(Jp, p, g; direction = d, steps = [1e-4, 1e-5, 1e-6])
        @test minimum(check.relative_error) < 1e-6
        ## Also works for an objective with no explicit dependence on wall distances, such as the flow rate
        rf = adjoint_gradient(sim, FlowRate(1), 30)
        Jf(x) = forward_objective(sim, FlowRate(1), 30; wall_distance = x)
        check = gradient_check(Jf, qw, rf.wall_distance_field; direction = dir, steps = [1e-3, 1e-4, 1e-5])
        @test minimum(check.relative_error) < 1e-6
        ## Steady adjoint (after running the forward problem to steady state)
        steady_state!(sim; tol = 1e-12, maxsteps = 200_000)
        rs = steady_adjoint(sim, obj; tol = 1e-12)
        @test rs.converged && rs.value ≈ wall_force(sim, body)[1]
        @test size(rs.wall_distance_field) == size(sim.qw)

        ## Errors
        halfway = Simulation(D2Q9(), (8, 8); collision = TRT(ν = 0.1), T = Float64, solid = (i, j) -> j == 1 || j == 8)
        @test_throws ArgumentError wall_force_objective(halfway, (i, j) -> j == 1, 1; wall_distance = zeros(8, 8, 9))
        @test_throws ArgumentError forward_objective(halfway, FlowRate(1), 2; wall_distance = zeros(8, 8, 9))
        @test_throws ArgumentError adjoint_gradient(sim, obj, 2; wall_distance = qw[:, :, 1:5])
        @test_throws ArgumentError adjoint_gradient(sim, obj, 2; wall_distance = zeros(size(qw)))
        ## The objective's wall distances differ from the flow's
        @test_throws ArgumentError adjoint_gradient(sim, obj, 2; wall_distance = clamp.(qw .+ 0.01, 0.01, 1.0))
        ## A shape that changes which nodes are solid
        @test_throws ArgumentError wall_distances(c.design, [0.4, 0.2], sim)
        ## Steady adjoint of a fluid not connected to a density boundary (periodic channel)
        closed = Simulation(D2Q9(), (20, 12); collision = TRT(ν = 0.1), T = Float64, force = (1e-6, 0.0),
                            solid = (i, j) -> j == 1 || j == 12, shape = Sphere((10.0, 6.0), 2.5))
        @test_throws ArgumentError steady_adjoint(closed, FlowRate(1))
    end
end
