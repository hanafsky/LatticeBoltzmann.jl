# ThermalFlow: the flow coupled with its temperature (Boussinesq buoyancy, thermal boundary conditions,
# heat flux and Nusselt number; issue #191)
using LatticeBoltzmann, Test

# The differentially heated cavity of scripts/30 and scripts/34: left wall hot, right wall cold, top and
# bottom insulated, U₀ = √(gβΔT H) = 0.1, Pr = 0.71. The simulation starts with the buoyancy of the
# initial (conduction) temperature as its force, as in those scripts.
function cavity_setup(Ra, H; T = Float64, streaming = TwoGrid(), storage = nothing)
    Pr = 0.71
    ν = 0.1 * H * sqrt(Pr / Ra)
    κ = ν / Pr
    gβ = Ra * ν * κ / H^3
    N = H + 2
    wall = (i, j) -> i == 1 || i == N || j == 1 || j == N
    T0(i, j) = 1 - (i - 1.5) / H
    F = zeros(T, N, N, 2)
    F[:, :, 2] .= [wall(i, j) ? 0.0 : gβ * (T0(i, j) - 0.5) for i in 1:N, j in 1:N]
    sim = Simulation(D2Q9(), (N, N); T, collision = TRT(ν = ν), solid = wall, force = F, streaming, storage)
    return (; sim, ν, κ, gβ, N, T0, F)
end

hot_wall(N) = (i, j) -> i == 1 && 1 < j < N
cold_wall(N) = (i, j) -> i == N && 1 < j < N

function thermal_cavity(Ra, H; kw...)
    c = cavity_setup(Ra, H; kw...)
    tf = ThermalFlow(c.sim; κ = c.κ, Λ = 3 / 16, initial = c.T0, T_ref = 0.5, gravity = (0, -c.gβ),
                     boundaries = (hot_wall(c.N) => WallTemperature(1.0), cold_wall(c.N) => WallTemperature(0.0)))
    return tf, c
end

@testset "ThermalFlow" begin
    @testset "same order as the loop written by hand (bit for bit)" begin
        H, n = 16, 400
        tf, _ = thermal_cavity(1e4, H)
        step!(tf, n)
        ## the loop of scripts/34: set_force! from scalar(field), step!(sim), step!(field, sim)
        c = cavity_setup(1e4, H)
        hotcold = (i, j) -> j == 1 || j == c.N ? nothing : i == 1 ? 1.0 : i == c.N ? 0.0 : nothing
        field = ScalarField(c.sim; κ = c.κ, Λ = 3 / 16, initial = c.T0, reference = 0.5, wall_value = hotcold)
        for _ in 1:n
            c.F[:, :, 2] .= c.gβ .* (scalar(field) .- 0.5)
            set_force!(c.sim, c.F)
            step!(c.sim)
            step!(field, c.sim)
        end
        @test tf.nsteps == n && tf.flow.nsteps == n && tf.field.nsteps == n
        @test temperature(tf) == scalar(field)
        @test velocity(tf.flow) == velocity(c.sim)
        @test density(tf.flow) == density(c.sim)
        ## per-wall sums agree with the column of boundary_flux next to the wall (D2Q5 has no diagonal links)
        fl = boundary_flux(tf.field)
        @test heat_flux(tf, hot_wall(c.N)) ≈ sum(fl[2, :]) rtol = 1e-12
        @test heat_flux(tf, cold_wall(c.N)) ≈ sum(fl[H+1, :]) rtol = 1e-12
        @test nusselt(tf, hot_wall(c.N); L = H, ΔT = 1) ≈ sum(fl[2, :]) / c.κ rtol = 1e-12
        @test occursin("ThermalFlow(18×18, Float64", sprint(show, tf))
        ## writing the buoyancy leaves velocity(sim) of the current time unchanged, also when a force is
        ## already pending (as set_force! does)
        u0 = velocity(tf.flow)
        LatticeBoltzmann._update_buoyancy!(tf)
        @test velocity(tf.flow) == u0
        set_force!(tf.flow, zeros(H + 2, H + 2, 2))
        LatticeBoltzmann._update_buoyancy!(tf)
        @test velocity(tf.flow) == u0
        @test step!(tf, 0).nsteps == n
        ## Float32: per link in the precision of the field, as boundary_flux
        t32, c32 = thermal_cavity(1e4, H; T = Float32)
        step!(t32, 50)
        @test heat_flux(t32, hot_wall(c32.N)) ≈ sum(Float64, boundary_flux(t32.field)[2, :]) rtol = 1e-5
    end

    @testset "steady Nusselt number of the cavity (Ra = 1e4, H = 32)" begin
        tf, c = thermal_cavity(1e4, 32)
        step!(tf, 20_000)
        ## scripts/34 (the same scheme, by hand) gives 2.2540; de Vahl Davis 2.243
        Nu_hot = nusselt(tf, hot_wall(c.N); L = 32, ΔT = 1)
        Nu_cold = nusselt(tf, cold_wall(c.N); L = 32, ΔT = 1)
        @test Nu_hot ≈ 2.2540 atol = 1e-4
        @test -Nu_cold ≈ Nu_hot rtol = 1e-5
        ## the heat is conserved, and the mean temperature stays at the mean of the walls (symmetry)
        @test mean_temperature(tf) ≈ 0.5 atol = 1e-3
        ## EsotericPull gives the same to rounding
        te, _ = thermal_cavity(1e4, 32; streaming = EsotericPull())
        step!(te, 20_000)
        @test nusselt(te, hot_wall(c.N); L = 32, ΔT = 1) ≈ Nu_hot rtol = 1e-10
        ## Float32 with 16-bit storage of the flow runs (accuracy is checked in scripts/65)
        ts, _ = thermal_cavity(1e4, 32; T = Float32, storage = FP16C)
        step!(ts, 2000)
        @test all(isfinite, temperature(ts))
    end

    @testset "the example of the docstring and the manual" begin
        H, Ra, Pr = 32, 1e4, 0.71
        N = H + 2
        ν = 0.1 * H * sqrt(Pr / Ra); κ = ν / Pr; gβ = Ra * ν * κ / H^3
        wall(i, j) = i == 1 || i == N || j == 1 || j == N
        hot(i, j) = i == 1
        cold(i, j) = i == N
        sim = Simulation(D2Q9(), (N, N); T = Float64, collision = TRT(ν = ν), solid = wall,
                         force = zeros(N, N, 2))
        tf = ThermalFlow(sim; κ, Λ = 3 / 16, gravity = (0, -gβ), T_ref = 0.5, initial = 0.5,
                         boundaries = (hot => WallTemperature(1.0), cold => WallTemperature(0.0)))
        step!(tf, 20_000)
        @test nusselt(tf, hot; L = H, ΔT = 1) ≈ 2.254 atol = 1e-3
    end

    @testset "conduction between plates: Nu = 1, and a flux wall" begin
        nx, H = 4, 8
        N = H + 2
        sim = Simulation(D2Q9(), (nx, N); T = Float64, collision = TRT(ν = 0.1),
                         solid = (i, j) -> j == 1 || j == N)
        bottom, top = (i, j) -> j == 1, (i, j) -> j == N
        tf = ThermalFlow(sim; κ = 0.1, Λ = 1 / 4, initial = 0.5,
                         boundaries = (bottom => WallTemperature(1.0), top => WallTemperature(0.0)))
        step!(tf, 3000)
        @test nusselt(tf, bottom; L = H, ΔT = 1) ≈ 1 rtol = 1e-8
        @test nusselt(tf, top; L = H, ΔT = 1) ≈ -1 rtol = 1e-8
        @test heat_flux(tf, bottom) ≈ nx * 0.1 / H rtol = 1e-8
        @test mean_temperature(tf, (i, j) -> j == 2) ≈ 1 - 0.5 / H rtol = 1e-8
        ## a given flux lets exactly q per unit area in, at any time
        q = 2e-3
        tq = ThermalFlow(sim; κ = 0.1, boundaries = (bottom => WallHeatFlux(q), top => WallTemperature(0.0)))
        step!(tq, 10)
        @test heat_flux(tq, bottom) ≈ q * nx rtol = 1e-12
        ## later pairs override earlier ones; Insulated takes the condition away
        ti = ThermalFlow(sim; κ = 0.1, boundaries = (bottom => WallTemperature(1.0), bottom => Insulated()))
        step!(ti, 5)
        @test heat_flux(ti, bottom) == 0
        @test temperature(ti) ≈ zeros(nx, N) atol = 1e-14
    end

    @testset "buoyancy: direction, 3D, body force" begin
        ## a warm spot in a periodic box rises against gravity, in any direction
        for (lat, dims, g) in ((D2Q9(), (16, 16), (0.0, -1e-4)), (D2Q9(), (16, 16), (1e-4, 0.0)),
                               (D3Q19(), (8, 8, 8), (0.0, 0.0, -1e-4)))
            D = length(dims)
            sim = Simulation(lat, dims; T = Float64, collision = TRT(ν = 0.1), force = zeros(dims..., D))
            spot = (I...) -> exp(-sum(abs2, I .- (dims[1] / 2 + 0.5)) / 4)
            ## (the reference of the stored distributions differs from T_ref; only T_ref enters the force)
            tf = ThermalFlow(sim; κ = 0.05, gravity = g, β = 2.0, T_ref = 0.0, initial = spot, reference = 0.7)
            T0 = temperature(tf)
            step!(tf)
            ## the force of the first step is -β (T⁰ - T_ref) g on every node
            F = Array(sim.force.F)
            for d in 1:D
                @test selectdim(F, D + 1, d) ≈ -2.0 .* T0 .* g[d] rtol = 1e-14
            end
            step!(tf, 50)
            ## the temperature computed inside the buoyancy kernel is that of macroscopic!(field) (here a
            ## field without boundary conditions, which has a kernel of its own)
            LatticeBoltzmann._update_buoyancy!(tf)
            @test Array(tf.field.φ) == scalar(tf.field)
            u = velocity(sim)
            c = CartesianIndex(ntuple(_ -> dims[1] ÷ 2, D))
            up = -collect(g) ./ sqrt(sum(abs2, g))
            @test sum(u[c, d] * up[d] for d in 1:D) > 0
        end
        ## a uniform temperature at T_ref plus body_force is the flow driven by that force alone
        dims = (8, 10)
        wall = (i, j) -> j == 1 || j == 10
        ## (built with that force as an array, so that the initial distributions are the same)
        a = Simulation(D2Q9(), dims; T = Float64, collision = TRT(ν = 0.1), solid = wall,
                       force = (i, j) -> (1e-5, 0.0))
        b = Simulation(D2Q9(), dims; T = Float64, collision = TRT(ν = 0.1), solid = wall, force = (1e-5, 0.0))
        tf = ThermalFlow(a; κ = 0.05, gravity = (0, -1e-3), T_ref = 0.3, body_force = (1e-5, 0.0))
        step!(tf, 200)
        step!(b, 200)
        @test velocity(a) ≈ velocity(b) rtol = 1e-10
    end

    @testset "forced convection with an inlet and an outlet, $(nameof(typeof(lattice)))" for lattice in
            (D2Q5(), D2Q9())
        nx, N = 24, 10
        wall = (i, j) -> j == 1 || j == N
        sim = Simulation(D2Q9(), (nx, N); T = Float64, collision = TRT(ν = 0.05), solid = wall,
                         velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.03, 0.0) : nothing,
                         density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing,
                         velocity = (i, j) -> wall(i, j) ? nothing : (0.03, 0.0))
        ## (the selectors of the open conditions leave out the solid corners, which belong to the walls)
        inlet, outlet = (i, j) -> i == 1 && !wall(i, j), (i, j) -> i == nx && !wall(i, j)
        tf = ThermalFlow(sim; κ = 0.05, initial = 0.0, lattice,
                         boundaries = (wall => WallTemperature(1.0), inlet => InletTemperature(0.0),
                                       outlet => OutletZeroGradient()))
        step!(tf, 2000)
        ## the heat of the walls, the inlet and the outlet together is the change of the total over the
        ## next step, and every boundary link belongs to one of them
        Qw, Qin, Qout = heat_flux(tf, wall), heat_flux(tf, inlet), heat_flux(tf, outlet)
        @test Qw > 0 && Qout < 0
        @test Qw + Qin + Qout ≈ sum(boundary_flux(tf.field)) rtol = 1e-12
        fluid = .!issolid(sim)
        S0 = sum(temperature(tf)[fluid])
        step!(tf)
        @test sum(temperature(tf)[fluid]) - S0 ≈ Qw + Qin + Qout rtol = 1e-10
        @test 0 < mean_temperature(tf) < 1
        ## buoyancy needs a per-node force, which open boundaries exclude
        @test_throws r"per-node force cannot be combined with open boundaries" ThermalFlow(sim; κ = 0.05,
                                                                                          gravity = (0, -1e-5))
    end

    @testset "regions of a CAD geometry" begin
        geom = read_geometry(joinpath(@__DIR__, "data", "channel_cylinder"))
        grid = Grid(geom; spacing = 0.025)
        solid = solid_mask(geom, grid)
        inlet, outlet = region_nodes(geom, grid, "inlet"), region_nodes(geom, grid, "outlet")
        sim = Simulation(D3Q19(), size(grid); T = Float64, collision = TRT(ν = 0.05), solid,
                         velocity_bc = (I...) -> inlet[I...] ? (0.02, 0.0, 0.0) : nothing,
                         density_bc = (I...) -> outlet[I...] ? 1.0 : nothing)
        tf = ThermalFlow(sim; κ = 0.05, geometry = geom, grid,
                         boundaries = ("cylinder" => WallTemperature(1.0), "wall" => Insulated(),
                                       "inlet" => InletTemperature(0.0), "outlet" => OutletZeroGradient()))
        spec = tf.field.boundary_spec
        hot = .!isnan.(spec.wall_value)
        ## the cylinder's solid nodes lie around the cylinder (center (0.2, 0.2), radius 0.05)
        @test count(hot) > 0
        @test all(I -> hypot(grid.origin[1] + (I[1] - 1) * 0.025 - 0.2,
                             grid.origin[2] + (I[2] - 1) * 0.025 - 0.2) < 0.05 + 0.04, findall(hot))
        @test count(!isnan, spec.inflow) == count(inlet) && count(spec.outflow) == count(outlet)
        step!(tf, 100)
        @test heat_flux(tf, "cylinder") > 0
        @test isfinite(nusselt(tf, "cylinder"; L = 4, ΔT = 1))
        @test heat_flux(tf, "wall") == 0
        @test mean_temperature(tf, "outlet") > -1e-12
        ## the links of the temperature lattice take part in the regions: with D3Q27 for the temperature
        ## (corner links the flow lattice D3Q19 lacks) no solid node with a link from the fluid is left out
        tf27 = ThermalFlow(sim; κ = 0.05, lattice = D3Q27(), geometry = geom, grid,
                           boundaries = ("cylinder" => WallTemperature(1.0),))
        o19, o27 = LatticeBoltzmann._owner!(tf), LatticeBoltzmann._owner!(tf27)
        @test all(o27[o19 .!= 0] .!= 0) && count(!=(0), o27) > count(!=(0), o19)
        ## an inlet condition on a wall region (which has no open nodes)
        @test_throws r"selects no non-solid node" ThermalFlow(sim; κ = 0.05, geometry = geom, grid,
                                                              boundaries = ("cylinder" => InletTemperature(1.0),))
        @test_throws r"needs the CAD geometry" ThermalFlow(sim; κ = 0.05, boundaries = ("cylinder" => WallTemperature(1.0),))
        @test_throws r"no region \"nozzle\"" ThermalFlow(sim; κ = 0.05, geometry = geom, grid,
                                                       boundaries = ("nozzle" => WallTemperature(1.0),))
    end

    @testset "CAD regions on cell faces (heated_block)" begin
        ## the fixture of the tutorial "From build123d to heat transfer": a 10 × 10 × 5 mm block on the
        ## floor of a 60 × 20 × 20 mm duct, every face on a cell face at h = 1 mm
        geom = read_geometry(joinpath(@__DIR__, "data", "heated_block"))
        grid = Grid(geom; spacing = 1.0)
        solid = solid_mask(geom, grid)
        @test count(!, solid) == 23500
        inlet, outlet = region_nodes(geom, grid, "inlet"), region_nodes(geom, grid, "outlet")
        sim = Simulation(D3Q19(), size(grid); T = Float64, collision = TRT(ν = 0.05), solid,
                         velocity = (I...) -> (0.05, 0.0, 0.0),
                         velocity_bc = (I...) -> inlet[I...] ? (0.05, 0.0, 0.0) : nothing,
                         density_bc = (I...) -> outlet[I...] ? 1.0 : nothing, outflow = AveragedOutflow())
        ## the air starts at 0.5, so that heat leaves through the outlet from the first step
        tf = ThermalFlow(sim; κ = 0.07, geometry = geom, grid, initial = 0.5,
                         boundaries = ("block" => WallTemperature(1.0), "inlet" => InletTemperature(0.0),
                                       "outlet" => OutletZeroGradient()))
        ## the heated solid nodes are those of the block (centres x 15..25, y 5..15, z below 5 mm)
        hot = findall(!isnan, tf.field.boundary_spec.wall_value)
        centre(I) = grid.origin .+ (collect(Tuple(I)) .- 0.5) .* grid.spacing
        @test !isempty(hot) &&
              all(I -> (c = centre(I); 15 < c[1] < 25 && 5 < c[2] < 15 && c[3] < 5), hot)
        step!(tf, 50)
        ## the axial links into the block are its exact wetted area, 300 mm² (top and four sides)
        @test nusselt(tf, "block"; L = 10, ΔT = 1) ≈ nusselt(tf, "block"; L = 10, ΔT = 1, area = 300)
        @test heat_flux(tf, "block") > 0
        @test heat_flux(tf, "wall") == 0
        @test heat_flux(tf, "outlet") < 0 && heat_flux(tf, "inlet") < 0
        ## the heat through all the regions is the change of the heat content over the next step
        fluid = .!issolid(sim)
        Q = sum(r -> heat_flux(tf, r), ("block", "inlet", "outlet", "wall"))
        S0 = sum(temperature(tf)[fluid])
        step!(tf)
        @test sum(temperature(tf)[fluid]) - S0 ≈ Q rtol = 1e-10
    end

    @testset "argument errors" begin
        wall = (i, j) -> j == 1 || j == 8
        sim = Simulation(D2Q9(), (8, 8); collision = TRT(ν = 0.1), solid = wall)
        simF = Simulation(D2Q9(), (8, 8); collision = TRT(ν = 0.1), solid = wall, force = zeros(8, 8, 2))
        @test_throws r"per-node force, for example" ThermalFlow(sim; κ = 0.05, gravity = (0, -1e-5))
        @test ThermalFlow(sim; κ = 0.05) isa ThermalFlow            # forced convection: any force
        @test ThermalFlow(sim; κ = 0.05, gravity = (0, 0)) isa ThermalFlow
        @test_throws r"gravity must be a tuple of length 2" ThermalFlow(simF; κ = 0.05, gravity = (0, 0, -1))
        @test_throws r"body_force is added to the buoyancy" ThermalFlow(sim; κ = 0.05, body_force = (1e-5, 0))
        @test_throws r"β must be a finite" ThermalFlow(simF; κ = 0.05, gravity = (0, -1e-5), β = NaN)
        @test_throws r"not available for DistributedSimulation" ThermalFlow(
            DistributedSimulation(D2Q9(), (8, 8); comm = LocalExchange(), halo = :all, collision = TRT(ν = 0.1));
            κ = 0.05)
        @test_throws r"not both" ThermalFlow(sim; κ = 0.05, wall_value = 1.0,
                                             boundaries = (wall => WallTemperature(1.0),))
        @test_throws r"selects no solid node" ThermalFlow(sim; κ = 0.05,
                                                          boundaries = (((i, j) -> j == 4) => WallTemperature(1.0),))
        @test_throws r"must be pairs" ThermalFlow(sim; κ = 0.05, boundaries = (wall => 1.0,))
        @test_throws r"must be pairs" ThermalFlow(sim; κ = 0.05, boundaries = wall => 1.0)
        @test_throws r"must return true, false or nothing" ThermalFlow(sim; κ = 0.05,
                                                                      boundaries = (((i, j) -> 1) => WallTemperature(1.0),))
        @test_throws r"finite real number" WallTemperature(Inf)
        ## the second form: a field of this Simulation, and no boundaries there
        field = ScalarField(sim; κ = 0.05)
        @test ThermalFlow(sim, field).T_ref == 0
        @test_throws r"not built from this Simulation" ThermalFlow(simF, field)
        @test_throws r"not built from this Simulation" ThermalFlow(sim, ScalarField(D2Q5(), (8, 8); κ = 0.05))
        @test_throws r"boundaries can only be given" ThermalFlow(sim, field; boundaries = (wall => Insulated(),))
        @test_throws r"give geometry and grid together" ThermalFlow(sim; κ = 0.05, grid = Grid((8, 8)))
        tf = ThermalFlow(sim; κ = 0.05)
        @test_throws ArgumentError step!(tf, -1)
        @test_throws r"give its area" nusselt(tf, (i, j) -> false; L = 1, ΔT = 1)
        @test_throws r"L must be positive" nusselt(tf, wall; L = 0, ΔT = 1)
        @test_throws r"area must be positive" nusselt(tf, wall; L = 1, ΔT = 1, area = 0)
    end
end
