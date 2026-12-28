# Interpolated walls of a ScalarField (`shape`; issue #191). The measurements are in
# scripts/80_thermal_curved_walls.jl. The tests with a flow are in thermal_walls.jl.
using LatticeBoltzmann, Test

@testset "ScalarField with interpolated walls" begin
    fluid(f) = .!issolid(f)

    ## Steady conduction along the first axis between walls at 1 and 0, at the distances d1 and d2 outside of the
    ## nodes 2 and N + 1. The scheme is exact for the resistances d1/κ_2, 1/(2κ_i) + 1/(2κ_{i+1}), d2/κ_{N+1}
    function plates(d1, d2, κs; Λ, lattice, nsteps, kw...)
        N = length(κs)
        dims = (N + 2, ntuple(_ -> 1, spacedim(lattice) - 1)...)
        e = ntuple(k -> k == 1 ? 1.0 : 0.0, length(dims))
        shape = HalfSpace((1.5 - d1) .* e, e) ∪ HalfSpace((N + 0.5 + d2) .* e, .-e)
        κ = allequal(κs) ? κs[1] : (i, _...) -> κs[i-1]
        f = ScalarField(lattice, dims; κ, Λ, T = Float64, shape, wall_value = (i, _...) -> i == 1 ? 1.0 : 0.0,
                        initial = 0.5, kw...)
        step!(f, nsteps)
        R(a, b) = 1 / 2a + 1 / 2b
        total = d1 / κs[1] + sum(R(κs[i], κs[i+1]) for i in 1:N-1; init = 0.0) + d2 / κs[N]
        J = 1 / total
        φ = [1 - J * (d1 / κs[1] + sum(R(κs[k], κs[k+1]) for k in 1:i-1; init = 0.0)) for i in 1:N]
        return f, φ, J
    end

    @testset "plane walls at any distance: exact for a linear profile, $(nameof(typeof(lattice))) Λ = $Λ" for
        (lattice, Λ) in ((D2Q5(), nothing), (D2Q5(), 1 / 4), (D2Q9(), 1 / 4), (D3Q7(), 3 / 16))

        for d1 in (0.002, 0.2, 0.5, 0.77, 0.999), d2 in (0.05, 0.9),
            κs in ([0.1], [0.1, 0.1], fill(0.3, 6), [0.02, 0.4, 0.1, 0.3], [0.4, 0.02, 0.02, 0.5])  # 1 to 6 nodes, jumps of κ

            f, φ, J = plates(d1, d2, κs; lattice, Λ, nsteps = 10_000)
            N = length(κs)
            @test vec(scalar(f))[2:N+1] ≈ φ rtol = 1e-9
            if N > 1
                flux = vec(boundary_flux(f))
                @test flux[2] ≈ J rtol = 1e-8
                @test flux[N+1] ≈ -J rtol = 1e-8
            end
        end
    end

    @testset "a gap one node wide between a wall and another condition" begin
        ## the wall at d = 0.2 left of the node 2; on the right a flux wall, a halfway wall of fixed value (0.5 away)
        ## or an interpolated flux wall
        q, κ = 1e-3, 0.1
        left = HalfSpace((1.3, 0.0), (1.0, 0.0))
        both = left ∪ HalfSpace((1.8, 0.0), (-1.0, 0.0))
        gap(; kw...) = step!(ScalarField(D2Q5(), (3, 1); κ, Λ = 1 / 4, T = Float64, kw...), 2000)
        solid = (i, j) -> i == 3
        value = (i, j) -> i == 1 ? 1.0 : nothing
        f = gap(; shape = left, solid, wall_value = value, wall_flux = (i, j) -> i == 3 ? q : nothing)
        @test scalar(f)[2] ≈ 1 + 0.2 * q / κ rtol = 1e-10
        f = gap(; shape = both, wall_value = value, wall_flux = (i, j) -> i == 3 ? q : nothing)
        @test scalar(f)[2] ≈ 1 + 0.2 * q / κ rtol = 1e-10
        f = gap(; shape = left, solid, wall_value = (i, j) -> i == 1 ? 1.0 : 0.0)
        @test scalar(f)[2] ≈ 1 - 0.2 / 0.7 rtol = 1e-10
    end

    ## Conduction in the annulus between the radii R and 2R, 1 on the inner and 0 on the outer circle:
    ## φ = log(2R / r) / log(2), Q = 2π κ / log(2). With `flux`, the inner circle gets the flux of that solution.
    ## Returns the L2 error of φ and the relative errors of the heat through the inner and the outer circle
    function annulus(R, offset; interpolated = true, flux = false, κ = 0.2, Λ = 1 / 4, lattice = D2Q5(), T = Float64)
        n = 4R + 6
        c = n / 2 .+ offset
        r(i, j) = hypot(i - 0.5 - c[1], j - 0.5 - c[2])
        shape = Sphere(c, float(R)) ∪ !Sphere(c, 2.0R)
        φ(i, j) = log(2R / r(i, j)) / log(2)
        inner(i, j) = r(i, j) < 1.5R
        q = κ / (R * log(2))
        conditions = flux ? (; wall_value = (i, j) -> inner(i, j) ? nothing : 0.0,
                             wall_flux = (i, j) -> inner(i, j) ? q : nothing) :
                     (; wall_value = (i, j) -> inner(i, j) ? 1.0 : 0.0)
        walls = interpolated ? (; shape) : (; solid = solid_mask(shape, Grid((n, n))))
        f = ScalarField(lattice, (n, n); κ, Λ, T, initial = (i, j) -> R <= r(i, j) <= 2R ? φ(i, j) : 0.0,
                        conditions..., walls...)
        step!(f, round(Int, (flux ? 5 : 1.5) * R^2 / κ))
        a, fl = scalar(f), boundary_flux(f)
        e = [a[I] - φ(Tuple(I)...) for I in findall(fluid(f))]
        in = [inner(i, j) for i in 1:n, j in 1:n]
        Q = 2π * κ / log(2)
        return [sqrt(sum(abs2, e) / length(e)), abs(sum(fl[in]) / Q - 1), abs(sum(fl[.!in]) / Q + 1)]
    end
    offsets = ((0.0, 0.0), (0.31, 0.12), (0.5, 0.27), (0.13, 0.44))
    averaged(R; kw...) = sum(annulus(R, o; kw...) for o in offsets) ./ length(offsets)

    @testset "annulus with fixed values: second order" begin
        Rs = (5, 10, 20)
        fine, stairs = [averaged(R) for R in Rs], [averaged(R; interpolated = false) for R in Rs]
        ## φ, the heat of the inner and of the outer circle (about 2.1, 2.0, 2.0 over the factor of four)
        for k in 1:3
            @test log2(fine[1][k] / fine[3][k]) / 2 > 1.8
        end
        @test fine[3][1] < 3e-4 && fine[3][2] < 4e-4
        ## halfway walls: about first order, and more than ten times the error at R = 20
        @test log2(stairs[1][1] / stairs[3][1]) / 2 < 1.5
        @test stairs[3][1] > 10 * fine[3][1] && stairs[3][2] > 10 * fine[3][2]
        ## other relaxation times and lattices
        for kw in ((; κ = 0.02, Λ = nothing), (; κ = 1.0, Λ = 1 / 4), (; κ = 0.05, Λ = 1 / 12), (; lattice = D2Q9()))
            @test log2(averaged(5; kw...)[1] / averaged(10; kw...)[1]) > 1.6
        end
    end

    @testset "annulus with a flux on the inner circle" begin
        ## first order at the wall, but the heat is the flux times the true area: the error of φ falls faster
        ## than first order (about 1.5), while the halfway staircase delivers 4/π of the heat at any resolution
        fine, stairs = [averaged(R; flux = true) for R in (6, 12)], averaged(12; flux = true, interpolated = false)
        @test log2(fine[1][1] / fine[2][1]) > 1.2
        @test fine[2][1] < 3e-3 && fine[2][2] < 4e-3
        @test stairs[2] ≈ 4 / π - 1 atol = 0.02
        @test stairs[1] > 0.1
    end

    @testset "annulus with a diffusivity per node" begin
        ## κ = κ₀ r / R: φ = 2R/r - 1, Q = 4π κ₀
        function errors(R, offset)
            n = 4R + 6
            c = n / 2 .+ offset
            r(i, j) = hypot(i - 0.5 - c[1], j - 0.5 - c[2])
            φ(i, j) = 2R / r(i, j) - 1
            f = ScalarField(D2Q5(), (n, n); κ = (i, j) -> 0.1 * r(i, j) / R, Λ = 1 / 4, T = Float64,
                            shape = Sphere(c, float(R)) ∪ !Sphere(c, 2.0R), initial = (i, j) -> R <= r(i, j) <= 2R ? φ(i, j) : 0.0,
                            wall_value = (i, j) -> r(i, j) < 1.5R ? 1.0 : 0.0)
            step!(f, 15R^2)
            a, fl = scalar(f), boundary_flux(f)
            Q = sum(fl[I] for I in CartesianIndices(fl) if r(Tuple(I)...) < 1.5R)
            return [sqrt(sum(abs2(a[I] - φ(Tuple(I)...)) for I in findall(fluid(f))) / count(fluid(f))), abs(Q / (0.4π) - 1)]
        end
        E = [sum(errors(R, o) for o in offsets) ./ 4 for R in (6, 12)]
        @test all(log2.(E[1] ./ E[2]) .> 1.7)
        @test E[2][1] < 2e-3 && E[2][2] < 4e-3
    end

    @testset "area: a unit flux through a circle and a sphere, $(nameof(typeof(lattice)))" for
        lattice in (D2Q5(), D2Q9(), D3Q7(), D3Q19())

        D = spacedim(lattice)
        diameter = 24
        area = D == 2 ? π * diameter : π * diameter^2
        for offset in ((0.0, 0.0, 0.0), (0.31, 0.12, 0.4), (0.5, 0.27, 0.1))
            dims = ntuple(_ -> diameter + 5, D)
            body = Sphere(dims ./ 2 .+ offset[1:D], diameter / 2)
            total(; kw...) = sum(boundary_flux(ScalarField(lattice, dims; κ = 0.1, T = Float64, wall_flux = 1.0, kw...)))
            @test total(; shape = body) ≈ area rtol = 0.01
            ## (the staircase has 4D links along the axes in 2D and 1.5 π D² in 3D)
            D == 2 && lattice isa D2Q5 && @test total(; solid = solid_mask(body, Grid(dims))) ≈ 4diameter rtol = 0.05
        end
    end

    @testset "a plane at 45 degrees, $T, wall_interpolation = $(nameof(typeof(interpolation)))" for T in (Float32, Float64),
        interpolation in (BouzidiInterpolation(), CentralInterpolation())

        ## Every link crosses it at the middle, where the bisection gives a distance just above 1/2: they must not be
        ## taken for links of a halfway wall, whose flux counts per link (√2 times too much)
        n = 12
        plane = HalfSpace((2.75, 2.75), (1.0, 1.0)) ∪ HalfSpace((n - 1.0, 0.0), (-1.0, 0.0)) ∪ HalfSpace((0.0, n - 1.0), (0.0, -1.0))
        sim = Simulation(D2Q9(), (n, n); T, collision = TRT(ν = 0.1), shape = plane, wall_interpolation = interpolation)
        f = ScalarField(sim; κ = 0.1, shape = plane, wall_flux = (i, j) -> i + j < 8 ? 1.0 : nothing)
        g = ScalarField(D2Q5(), (n, n); T, κ = 0.1, shape = plane, wall_flux = (i, j) -> i + j < 8 ? 1.0 : nothing)
        @test boundary_flux(f) == boundary_flux(g)
        ## 10 links into the solid nodes i + j = 6, each standing for 1/√2 of the area
        @test all(d -> d ≈ 0.5, f.wall_links.distance[1:10]) && sum(boundary_flux(f)) ≈ 10 / sqrt(2)
    end

    @testset "halfway walls of solid before the surface, d = $d" for d in (0.75, 0.5005)
        ## All links stop at `solid`: accepted, and the same as without the shape
        dims, slab = (10, 10), HalfSpace((1.5 - d, 0.0), (1.0, 0.0))
        first_layer(I...) = I[1] == 1
        kw = (; κ = 0.1, solid = first_layer, wall_value = 1.0, initial = 0.0)
        f, g = ScalarField(D2Q5(), dims; shape = slab, kw...), ScalarField(D2Q5(), dims; kw...)
        @test length(f.wall_links) == 0
        @test scalar(step!(f, 20)) == scalar(step!(g, 20))
        ## Diagonal links that the flow lattice does not have follow the same rule
        dims, slab = (8, 6, 6), HalfSpace((1.5 - d, 0.0, 0.0), (1.0, 0.0, 0.0))
        sim = Simulation(D3Q19(), dims; T = Float64, collision = TRT(ν = 0.1), shape = slab, solid = first_layer)
        f = ScalarField(sim; lattice = D3Q27(), κ = 0.1, shape = slab, wall_flux = 1.0)
        g = ScalarField(D3Q27(), dims; T = Float64, κ = 0.1, shape = slab, solid = first_layer, wall_flux = 1.0)
        @test length(f.wall_links) == length(g.wall_links)
        @test boundary_flux(f) == boundary_flux(g)
    end

    @testset "walls on cell faces are the halfway walls" begin
        dims, box = (14, 12), Box((4.0, 3.0), (9.0, 8.0))
        kw = (; κ = 0.07, Λ = 1 / 4, T = Float64, initial = (i, j) -> sin(i) * cos(j), velocity = (0.03, 0.01),
              wall_value = (i, j) -> i < 7 ? 1.0 : nothing, wall_flux = (i, j) -> i < 7 ? nothing : 0.01)
        a = step!(ScalarField(D2Q9(), dims; kw..., shape = box), 200)
        b = step!(ScalarField(D2Q9(), dims; kw..., solid = solid_mask(box, Grid(dims))), 200)
        ## (diagonal links through an edge of the box aside: D2Q9 has some, D2Q5 none)
        a5 = step!(ScalarField(D2Q5(), dims; kw..., shape = box), 200)
        b5 = step!(ScalarField(D2Q5(), dims; kw..., solid = solid_mask(box, Grid(dims))), 200)
        @test scalar(a5) ≈ scalar(b5) rtol = 1e-9
        @test boundary_flux(a5) ≈ boundary_flux(b5) rtol = 1e-8
        @test scalar(a) ≈ scalar(b) rtol = 1e-2
        @test occursin("+ interpolated walls", sprint(show, a)) && !occursin("interpolated", sprint(show, b))
    end

    @testset "the heat balance closes to rounding, $T κ $κname" for T in (Float64, Float32),
        (κname, κ) in (("uniform", 0.05), ("per node", (I...) -> 0.05 + 0.03 * sin(I[1])))

        ## a transient with a velocity, a source, and walls of fixed value, given flux and none
        n = 24
        c = (11.3, 12.4)
        shape = Sphere(c, 5.2) ∪ !Sphere(c, 10.7)
        f = ScalarField(D2Q9(), (n, n); κ, Λ = 1 / 4, T, shape, reference = 0.3, source = 1e-3,
                        initial = (i, j) -> 0.3 + 0.2 * sin(i) * cos(2j), velocity = (i, j) -> (0.02 * sin(j), 0.01),
                        wall_value = (i, j) -> hypot(i - c[1], j - c[2]) < 8 ? 1.0 : nothing,
                        wall_flux = (i, j) -> hypot(i - c[1], j - c[2]) < 8 ? nothing : i < 12 ? 0.02 : nothing)
        nodes = fluid(f)
        for _ in 1:3
            step!(f, 7)
            S0, gain = sum(Float64, scalar(f)[nodes]), sum(Float64, boundary_flux(f))
            @test boundary_flux(f) == boundary_flux(f)
            @test abs(gain) > 0.1
            step!(f)
            @test sum(Float64, scalar(f)[nodes]) - S0 ≈ gain + 1e-3 * count(nodes) atol = 2000eps(T)
        end
    end

    @testset "changing the conditions" begin
        c = (10.2, 9.7)
        kw = (; κ = 0.1, T = Float64, shape = Sphere(c, 4.3), initial = 0.5)
        ## built without a condition: insulated, and the conditions can be set later
        f = ScalarField(D2Q5(), (20, 20); kw...)
        step!(f, 10)
        @test all(iszero, boundary_flux(f))
        g = ScalarField(D2Q5(), (20, 20); kw..., wall_value = 1.0)
        set_wall_value!(f, 1.0)
        @test boundary_flux(f) ≈ boundary_flux(g) rtol = 1e-12
        @test scalar(step!(f, 30)) ≈ scalar(step!(g, 30)) rtol = 1e-14
        set_wall_flux!(f, 2.0)
        @test sum(boundary_flux(f)) ≈ 2 * π * 8.6 rtol = 0.05
    end

    @testset "open ends next to an interpolated wall" begin
        ## plug flow between plates at 1.3 and 9.6 (in j), cut open at both ends
        nx, ny = 20, 11
        shape = HalfSpace((0.0, 1.3), (0.0, 1.0)) ∪ HalfSpace((0.0, 9.6), (0.0, -1.0))
        f = ScalarField(D2Q9(), (nx, ny); κ = 0.05, T = Float64, shape, velocity = (0.05, 0.0), wall_value = 1.0,
                        inflow = (i, j) -> i == 1 ? 0.0 : nothing, outflow = (i, j) -> i == nx)
        step!(f, 500)
        nodes = fluid(f)
        S0, gain = sum(scalar(f)[nodes]), sum(boundary_flux(f))
        step!(f)
        @test sum(scalar(f)[nodes]) - S0 ≈ gain atol = 1e-12
        @test all(0 .< scalar(f)[nodes] .< 1)
        ## a uniform value is kept
        f = ScalarField(D2Q9(), (nx, ny); κ = 0.05, T = Float64, shape, velocity = (0.05, 0.0), wall_value = 1.0,
                        inflow = (i, j) -> i == 1 ? 1.0 : nothing, outflow = (i, j) -> i == nx, initial = 1.0)
        @test all(x -> abs(x - 1) < 1e-12, scalar(step!(f, 100))[nodes])
    end

    @testset "a triangle mesh gives the walls of the shape it approximates" begin
        ## (`stl_sphere` of geometry_stl.jl: an icosphere)
        c, R, dims = (8.2, 7.9, 8.1), 5.3, (16, 16, 16)
        mesh = stl_sphere(c, R, 4)
        fields = map((mesh, Sphere(c, R))) do shape
            f = ScalarField(D3Q7(), dims; κ = 0.1, T = Float64, shape, wall_value = 1.0)
            step!(f, 50)
        end
        @test issolid(fields[1]) == issolid(fields[2])
        @test scalar(fields[1]) ≈ scalar(fields[2]) rtol = 2e-3
        @test sum(boundary_flux(fields[1])) ≈ sum(boundary_flux(fields[2])) rtol = 5e-3
        foreach(f -> set_wall_flux!(f, 1.0), fields)
        @test sum(boundary_flux(fields[1])) ≈ sum(boundary_flux(fields[2])) rtol = 5e-3
    end

    @testset "argument errors" begin
        ball, dims = Sphere((5.0, 5.0), 2.5), (10, 10)
        make(; kw...) = ScalarField(D2Q5(), dims; κ = 0.1, kw...)
        @test_throws r"grid must be given together with shape" make(; grid = Grid(dims))
        @test_throws r"grid must be a Grid of the size" make(; shape = ball, grid = Grid((9, 10)))
        @test_throws r"dimension of shape" make(; shape = Sphere((5.0, 5.0, 5.0), 2.0))
        @test_throws r"shape must be a shape" make(; shape = solid_mask(ball, Grid(dims)))
        @test_throws r"only be used with a 3D lattice" make(; shape = stl_sphere((5.0, 5.0, 5.0), 2.0, 1))
        sim(; kw...) = Simulation(D2Q9(), dims; collision = TRT(ν = 0.1), kw...)
        @test_throws r"is not solid in the Simulation" ScalarField(sim(); κ = 0.1, shape = ball)
        @test_throws r"is not that of the Simulation" ScalarField(sim(; shape = ball); κ = 0.1, shape = Sphere((5.0, 5.0), 2.52))
        @test_throws r"no link from a fluid node" make(; shape = Sphere((30.0, 5.0), 2.5))
        @test_throws r"no link from a fluid node" ScalarField(sim(; solid = solid_mask(Sphere((5.0, 5.0), 4.0), Grid(dims)));
                                                              κ = 0.1, shape = ball)
        @test_throws r"is not that of the Simulation \(no crossing" ScalarField(sim(; shape = Sphere((5.0, 5.0), 4.0));
                                                                               κ = 0.1, shape = ball)
        @test_throws r"moving walls" ScalarField(sim(; solid = solid_mask(ball, Grid(dims)), wall_velocity = (I...) -> (0.01, 0.0));
                                                κ = 0.1, shape = ball)
        ## the walls set in motion after the field was built
        s0 = sim(; solid = solid_mask(ball, Grid(dims)), wall_velocity = (I...) -> (0.0, 0.0))
        f0 = ScalarField(s0; κ = 0.1, shape = ball)
        set_wall_velocity!(s0, (I...) -> (0.01, 0.0))
        @test_throws r"moving walls" step!(f0, s0)
        @test_throws r"moving walls" step!(ThermalFlow(s0, f0))
        @test s0.nsteps == 0
        opened = sim(; shape = HalfSpace((1.8, 0.0), (1.0, 0.0)), openings = (x -> x[2] < 5) => VelocityOpening((0.01, 0.0)))
        @test_throws r"with openings" ScalarField(opened; κ = 0.1, shape = HalfSpace((1.8, 0.0), (1.0, 0.0)))
        ## the solvers that place the walls halfway
        f = make(; shape = ball, wall_value = 1.0, T = Float64)
        @test_throws r"does not support a ScalarField with interpolated walls" PoissonSolver(f)
        @test_throws r"does not support a ScalarField with interpolated walls" ButlerVolmerElectrode(;
            nodes = (i, j) -> i == 3, oxidized = f, reduced = 1.0, exchange_current = 1e-3)
        ps = PoissonSolver(dims; T = Float64, solid = solid_mask(ball, Grid(dims)), wall_value = 0.0)
        @test_throws r"does not support a ScalarField with interpolated walls" NernstPlanckPoisson(nothing, (f => 1,), ps)
    end
end
