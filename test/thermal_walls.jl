# Interpolated walls of the temperature in a ThermalFlow (`shape`; issue #191). Without a flow: scalar_walls.jl.
using LatticeBoltzmann, Test

@testset "ThermalFlow with interpolated walls" begin
    R, n = 6, 40
    c = (n / 2 + 0.2, n / 2 - 0.3)
    ring = Sphere(c, float(R)) ∪ !Sphere(c, 3.0R)
    grid = Grid((n, n))
    r(i, j) = hypot(i - 0.5 - c[1], j - 0.5 - c[2])
    inner, outer = (i, j) -> r(i, j) < 2R, (i, j) -> r(i, j) >= 2R

    @testset "natural convection in an annulus, $(nameof(typeof(streaming)))" for streaming in (TwoGrid(), EsotericPull())
        ## the flow of EsotericPull has halfway walls; the temperature does not depend on that choice
        flow = streaming isa TwoGrid ? (; shape = ring) : (; solid = solid_mask(ring, grid), streaming)
        sim = Simulation(D2Q9(), (n, n); T = Float64, collision = TRT(ν = 0.03), force = zeros(n, n, 2), flow...)
        tf = ThermalFlow(sim; κ = 0.04, Λ = 1 / 4, shape = ring, gravity = (0.0, -1e-3), T_ref = 0.0,
                         boundaries = (inner => WallTemperature(1.0), outer => WallTemperature(0.0)))
        step!(tf, 6000)
        ## steady: the heat of the two walls balances; more than conduction
        Qi, Qo = heat_flux(tf, inner), heat_flux(tf, outer)
        @test Qi ≈ -Qo rtol = 1e-4
        conduction = 2π * 0.04 / log(3)
        @test 1.005 < Qi / conduction < 1.5
        ## the default area of `nusselt` is the true one
        @test nusselt(tf, inner; L = 2R, ΔT = 1) ≈ nusselt(tf, inner; L = 2R, ΔT = 1, area = 2π * R) rtol = 0.03
        @test nusselt(tf, outer; L = 2R, ΔT = 1) ≈ nusselt(tf, outer; L = 2R, ΔT = 1, area = 6π * R) rtol = 0.03
        ## and the balance over one step closes to rounding
        fluid = .!issolid(sim)
        step!(tf, 3)
        S0, Q = sum(temperature(tf)[fluid]), heat_flux(tf, inner) + heat_flux(tf, outer)
        step!(tf)
        @test sum(temperature(tf)[fluid]) - S0 ≈ Q atol = 1e-12
    end

    @testset "a given flux delivers the flux times the area; turbulent Prandtl number" begin
        sim = Simulation(D2Q9(), (n, n); T = Float64, collision = Smagorinsky(TRT(ν = 0.01); C = 0.3), shape = ring,
                         velocity = (i, j) -> (0.05 * sin(j), 0.05 * cos(i)))
        q = 1e-3
        tf = ThermalFlow(sim; κ = 0.02, Pr_t = 0.85, shape = ring, grid,
                         boundaries = (inner => WallHeatFlux(q), outer => WallTemperature(0.0)))
        step!(tf, 20)
        @test heat_flux(tf, inner) ≈ q * 2π * R rtol = 0.03
        ## Q / A is the flux exactly, with the area the links stand for
        @test nusselt(tf, inner; L = 1, ΔT = 1) ≈ q / 0.02 rtol = 1e-12
        @test maximum_temperature(tf).position == LatticeBoltzmann.position(grid, maximum_temperature(tf).index)
        fluid = .!issolid(sim)
        S0, Q = sum(temperature(tf)[fluid]), heat_flux(tf, inner) + heat_flux(tf, outer)
        step!(tf)
        @test sum(temperature(tf)[fluid]) - S0 ≈ Q atol = 1e-13
        ## a ready-made field in the second form
        field = ScalarField(sim; κ = 0.02, shape = ring, wall_value = 1.0)
        t2 = step!(ThermalFlow(sim, field), 5)
        @test heat_flux(t2, inner) ≈ sum(boundary_flux(field)[i, j] for i in 1:n, j in 1:n if inner(i, j)) rtol = 1e-12
    end

    @testset "physical units" begin
        ## water-like numbers; conduction in the ring, heated by 50 W/m² from inside
        uc = UnitConverter(D2Q9(); L = 0.01, U = 0.005, ν = 1.5e-5, ρ = 1.2, N = 2R, τ = 1.0, c_p = 1005.0)
        sim = Simulation(D2Q9(), (n, n); T = Float64, collision = TRT(ν = viscosity(uc)), shape = ring)
        tf = ThermalFlow(sim, uc; κ = 2.1e-5, initial = 20.0, shape = ring, grid,
                         boundaries = (inner => WallHeatFlux(50.0), outer => WallTemperature(20.0)))
        step!(tf, 6000)
        Q = to_physical(uc, :heat_flow, heat_flux(tf, inner))      # W per metre of depth
        @test Q ≈ 50 * π * 0.01 rtol = 0.03
        ## T(r) - 20 = q a log(3a / r) / k, k = κ ρ c_p; compared at the hottest node
        hot = maximum_temperature(tf)
        ρcp = 1.2 * 1005.0
        rise(ρ) = 50 * 0.005 * log(3R / ρ) / (2.1e-5 * ρcp)
        @test hot.value - 20 ≈ rise(r(Tuple(hot.index)...)) rtol = 0.05
    end

    @testset "regions of a CAD geometry" begin
        ## the cylinder (diameter 0.1) through the channel of the fixture (0.41 × 0.41)
        geom = read_geometry(joinpath(@__DIR__, "data", "channel_cylinder"))
        g = Grid(geom; spacing = 0.0125)
        inlet, outlet = region_nodes(geom, g, "inlet"), region_nodes(geom, g, "outlet")
        sim = Simulation(D3Q19(), size(g); T = Float32, collision = TRT(ν = 0.05), shape = geom, grid = g,
                         velocity_bc = (I...) -> inlet[I...] ? (0.02, 0.0, 0.0) : nothing,
                         density_bc = (I...) -> outlet[I...] ? 1.0 : nothing)
        regions = ("cylinder" => WallHeatFlux(1.0), "wall" => WallTemperature(0.0), "inlet" => InletTemperature(0.0),
                   "outlet" => OutletZeroGradient())
        ## (the geometry need not be given twice)
        tf = ThermalFlow(sim; κ = 0.05, shape = geom, grid = g, boundaries = regions)
        @test tf.geometry === geom && tf.field.wall_links !== nothing
        area = sum(sqrt(sum(abs2, LatticeBoltzmann._cross(b - a, e - a))) / 2 for (a, b, e) in
                   (map(k -> only(filter(x -> x.name == "cylinder", geom.regions)).mesh.vertices[k], f)
                    for f in only(filter(x -> x.name == "cylinder", geom.regions)).mesh.faces)) / 0.0125^2
        @test heat_flux(tf, "cylinder") ≈ area rtol = 0.03
        ## the staircase has about 4/π times that
        stairs = ThermalFlow(sim; κ = 0.05, geometry = geom, grid = g, boundaries = regions)
        @test stairs.field.wall_links === nothing
        @test heat_flux(stairs, "cylinder") / area > 1.15
        step!(tf, 20)
        fluid = .!issolid(sim)
        S0 = sum(Float64, temperature(tf)[fluid])
        Q = sum(name -> heat_flux(tf, name), ("cylinder", "wall", "inlet", "outlet"))
        step!(tf)
        @test sum(Float64, temperature(tf)[fluid]) - S0 ≈ Q rtol = 1e-4
    end

    @testset "argument errors" begin
        sim = Simulation(D2Q9(), (n, n); collision = TRT(ν = 0.1), shape = ring)
        @test_throws r"give geometry and grid together" ThermalFlow(sim; κ = 0.1, grid)
        @test_throws r"grid must be a Grid of the size" ThermalFlow(sim; κ = 0.1, shape = ring, grid = Grid((n, n + 1)))
        @test_throws r"is not solid in the Simulation" ThermalFlow(sim; κ = 0.1, shape = Sphere(c, R + 1.0))
        @test_throws r"needs the CAD geometry" ThermalFlow(sim; κ = 0.1, shape = ring, boundaries = ("x" => Insulated(),))
    end
end
