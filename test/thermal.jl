# ThermalFlow: the flow coupled with its temperature (Boussinesq buoyancy, thermal boundary conditions,
# heat flux and Nusselt number; issue #191)
using LatticeBoltzmann, Test

# The differentially heated cavity of scripts/30 and scripts/34: left wall hot, right wall cold, top and
# bottom insulated, U₀ = √(gβΔT H) = 0.1, Pr = 0.71. The simulation starts with the buoyancy of the
# initial (conduction) temperature as its force, as in those scripts. With `shift`, every temperature (walls,
# initial, T_ref) is shifted by that constant: the hot wall is at `shift + 1`, the cold one at `shift`.
function cavity_setup(Ra, H; T = Float64, streaming = TwoGrid(), storage = nothing, shift = 0)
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
    Ti = iszero(shift) ? T0 : (i, j) -> shift + T0(i, j)
    return (; sim, ν, κ, gβ, N, T0 = Ti, F, shift)
end

hot_wall(N) = (i, j) -> i == 1 && 1 < j < N
cold_wall(N) = (i, j) -> i == N && 1 < j < N

function thermal_cavity(Ra, H; reference = nothing, kw...)
    c = cavity_setup(Ra, H; kw...)
    ref = reference === nothing ? (;) : (; reference)
    tf = ThermalFlow(c.sim; κ = c.κ, Λ = 3 / 16, initial = c.T0, T_ref = c.shift + 0.5, gravity = (0, -c.gβ), ref...,
                     boundaries = (hot_wall(c.N) => WallTemperature(c.shift + 1.0),
                                   cold_wall(c.N) => WallTemperature(c.shift + 0.0)))
    return tf, c
end

@testset "ThermalFlow" begin
    ## the loop of scripts/34: set_force! from scalar(field), step!(sim), step!(field, sim)
    function handwritten_cavity(H, n; shift, reference = shift + 0.5, kw...)
        c = cavity_setup(1e4, H; shift)
        Tm = shift + 0.5
        hotcold = (i, j) -> j == 1 || j == c.N ? nothing : i == 1 ? shift + 1.0 : i == c.N ? shift + 0.0 : nothing
        field = ScalarField(c.sim; κ = c.κ, Λ = 3 / 16, initial = c.T0, reference, wall_value = hotcold, kw...)
        for _ in 1:n
            c.F[:, :, 2] .= c.gβ .* (scalar(field) .- Tm)
            set_force!(c.sim, c.F)
            step!(c.sim)
            step!(field, c.sim)
        end
        return c, field
    end

    @testset "same order as the loop written by hand (bit for bit)" begin
        H, n = 16, 400
        ## temperatures around 0 (hot 0.5, cold -0.5, T_ref = 0): the reference of the field is 0, where
        ## carrying the deviation is the conservative form of a plain ScalarField
        tf, _ = thermal_cavity(1e4, H; shift = -0.5)
        step!(tf, n)
        c, field = handwritten_cavity(H, n; shift = -0.5)
        @test tf.nsteps == n && tf.flow.nsteps == n && tf.field.nsteps == n
        @test temperature(tf) == scalar(field)
        @test velocity(tf.flow) == velocity(c.sim)
        @test density(tf.flow) == density(c.sim)
        ## the same with T_ref = 0.1 and the reference of the field at 0: the force T - T_ref is computed as
        ## (T - 0) + (0 - T_ref), the same number as the loop's (0 + (T - 0)) - T_ref
        tf1, _ = thermal_cavity(1e4, H; shift = -0.4, reference = 0)
        step!(tf1, n)
        c1, field1 = handwritten_cavity(H, n; shift = -0.4, reference = 0)
        @test temperature(tf1) == scalar(field1)
        @test velocity(tf1.flow) == velocity(c1.sim)
        ## with T_ref = 0.5 ThermalFlow carries T - 0.5 (advect_deviation) and computes the force from that
        ## deviation; the loop by hand subtracts 0.5 from the temperature, which agrees to rounding
        tf, _ = thermal_cavity(1e4, H)
        step!(tf, n)
        c5, field5 = handwritten_cavity(H, n; shift = 0, advect_deviation = true)
        @test temperature(tf) ≈ scalar(field5) rtol = 1e-12
        @test velocity(tf.flow) ≈ velocity(c5.sim) rtol = 1e-9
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

    @testset "a shift of every temperature shifts the result (°C or kelvin), $T" for T in (Float64, Float32)
        ## The lattice flow is weakly compressible (∇·u = O(Ma²)). Carried in the conservative form ∇·(T u),
        ## an offset T₀ of the temperatures was a spurious source -T₀ ∇·u: Nu of this cavity dropped by 70 %
        ## at T₀ = 30 and became NaN at 300 (scripts/69_thermal_offset.jl). ThermalFlow carries T - T_ref.
        H, n = 16, 3000
        N = H + 2
        function cavity(shift)
            tf, _ = thermal_cavity(1e4, H; T, shift)
            step!(tf, n)
            return tf
        end
        base = cavity(0)
        fluid = .!issolid(base.flow)
        θ0, u0 = temperature(base)[fluid], velocity(base.flow)
        Nu0 = nusselt(base, hot_wall(N); L = H, ΔT = 1)
        ## Float64: the shifted inputs are rounded, ulp(293) ≈ 6e-14. Float32: the deviations are the same to
        ## rounding, but the temperature T₀ + (T - T₀) is returned in single precision, ulp(293) ≈ 3e-5
        tolT, tolNu = T == Float64 ? (1e-12, 1e-12) : (1e-4, 1e-5)
        for shift in (20, 293.15)
            tf = cavity(shift)
            @test tf.field.reference == T(shift + 0.5) && tf.field.advect_deviation
            @test maximum(abs, temperature(tf)[fluid] .- shift .- θ0) < tolT
            @test nusselt(tf, hot_wall(N); L = H, ΔT = 1) ≈ Nu0 rtol = tolNu
            @test velocity(tf.flow) ≈ u0 rtol = tolNu
        end
        ## a reference of the field away from T_ref (the force then adds the constant T₀ - T_ref)
        b7 = first(thermal_cavity(1e4, H; T, reference = 0.7))
        s7 = first(thermal_cavity(1e4, H; T, shift = 293.15, reference = 293.85))
        step!(b7, n)
        step!(s7, n)
        @test maximum(abs, temperature(s7)[fluid] .- 293.15 .- temperature(b7)[fluid]) < tolT
        @test nusselt(s7, hot_wall(N); L = H, ΔT = 1) ≈ nusselt(b7, hot_wall(N); L = H, ΔT = 1) rtol = tolNu

        ## a box at a uniform 293.15 (initial, walls and T_ref) stays at rest: the deviations of the initial
        ## and the wall values, and the constant of the force, are taken from the same rounded reference
        box = Simulation(D2Q9(), (N, N); T, collision = TRT(ν = 0.05), solid = (i, j) -> i in (1, N) || j in (1, N),
                         force = zeros(T, N, N, 2))
        iso = ThermalFlow(box; κ = 0.05, T_ref = 293.15, initial = 293.15, gravity = (0, -1e-3),
                          boundaries = (((i, j) -> true) => WallTemperature(293.15),))
        step!(iso, 100)
        @test all(iszero, velocity(box))
        @test heat_flux(iso, (i, j) -> true) == 0
        ## set_scalar! takes the deviation of a host input in the same way
        set_scalar!(iso.field, 293.15)
        step!(iso, 10)
        @test all(iszero, velocity(box))
        @test heat_flux(iso, (i, j) -> true) == 0

        ## forced convection without T_ref: the reference follows the uniform initial temperature (the inlet)
        nx, M = 24, 10
        wall = (i, j) -> j == 1 || j == M
        inlet, outlet = (i, j) -> i == 1 && !wall(i, j), (i, j) -> i == nx && !wall(i, j)
        function duct(shift; field = nothing)
            sim = Simulation(D2Q9(), (nx, M); T, collision = TRT(ν = 0.05), solid = wall,
                             velocity_bc = (i, j) -> inlet(i, j) ? (0.05, 0.0) : nothing,
                             density_bc = (i, j) -> outlet(i, j) ? 1.0 : nothing,
                             velocity = (i, j) -> wall(i, j) ? nothing : (0.05, 0.0))
            bcs = (wall => WallTemperature(shift + 1.0), inlet => InletTemperature(shift + 0.0),
                   outlet => OutletZeroGradient())
            tf = field === nothing ? ThermalFlow(sim; κ = 0.02, initial = shift, boundaries = bcs) :
                 ThermalFlow(sim, field(sim))
            step!(tf, 2000)
            return tf
        end
        d0 = duct(0)
        dfluid = .!issolid(d0.flow)
        for shift in (20, 293.15)
            d = duct(shift)
            @test d.field.reference == T(shift)
            @test maximum(abs, temperature(d)[dfluid] .- shift .- temperature(d0)[dfluid]) < tolT
            @test heat_flux(d, outlet) ≈ heat_flux(d0, outlet) rtol = 10tolNu
            @test heat_flux(d, wall) ≈ heat_flux(d0, wall) rtol = 10tolNu
        end
        ## a field given to the second form keeps its own form: the conservative one depends on the offset
        if T == Float64
            hot = (i, j) -> j == 1 || j == M ? 294.15 : nothing
            make_field(adv) = sim -> ScalarField(sim; κ = 0.02, initial = 293.15, reference = 293.15, wall_value = hot,
                                            inflow = (i, j) -> inlet(i, j) ? 293.15 : nothing,
                                            outflow = (i, j) -> outlet(i, j) ? true : nothing, advect_deviation = adv)
            dev, cons = duct(293.15; field = make_field(true)), duct(293.15; field = make_field(false))
            @test maximum(abs, temperature(dev)[dfluid] .- 293.15 .- temperature(d0)[dfluid]) < 1e-12
            @test maximum(abs, temperature(cons)[dfluid] .- 293.15 .- temperature(d0)[dfluid]) > 1e-3
        end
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

    @testset "heated cylinder in a cross flow: staircase area and steady heat balance" begin
        ## A coarse version of scripts/67_heated_cylinder.jl: D = 8, Re = 20, Pr = 0.7, periodic sides 8D
        ## apart (blockage 12.5 %), the inflow ramped up from rest
        D, U, Re = 8, 0.05, 20
        nx, ny = 12D, 8D
        ν = U * D / Re
        sim = Simulation(D2Q9(), (nx, ny); T = Float64, collision = TRT(ν = ν),
                         shape = Sphere((4.0D, ny / 2), D / 2), grid = Grid((nx, ny)),
                         velocity_bc = (i, j) -> i == 1 ? (0.0, 0.0) : nothing,
                         density_bc = (i, j) -> i == nx ? 1.0 : nothing, outflow = AveragedOutflow())
        set_velocity_bc!(sim, (i, j) -> i == 1 ? (U, 0.0) : nothing; scale = 0)
        cyl = issolid(sim)
        inlet, outlet = (i, j) -> i == 1, (i, j) -> i == nx
        tf = ThermalFlow(sim; κ = ν / 0.7, Λ = 3 / 16,
                         boundaries = (cyl => WallTemperature(1.0), inlet => InletTemperature(0.0),
                                       outlet => OutletZeroGradient()))
        Tr = 2000
        for n in 1:Tr
            set_velocity_bc!(sim; scale = (1 - cos(π * n / Tr)) / 2)
            step!(tf)
        end
        set_velocity_bc!(sim; scale = 1)
        step!(tf, 4000)
        ## the default area of nusselt is the number of axial links into the staircase: 4D here (8 rows and
        ## 8 columns of solid nodes), not π D
        @test nusselt(tf, cyl; L = D, ΔT = 1) ≈ nusselt(tf, cyl; L = D, ΔT = 1, area = 4D) rtol = 1e-12
        Q = Qopen = Nu = 0.0
        for _ in 1:100
            step!(tf, 20)
            Q += heat_flux(tf, cyl)
            Qopen += heat_flux(tf, inlet) + heat_flux(tf, outlet)
            Nu += nusselt(tf, cyl; L = D, ΔT = 1, area = π * D) / 100
        end
        ## steady: the heat from the cylinder balances the net heat through the inlet and the outlet
        @test abs(Q + Qopen) < 1e-3 * Q
        ## about 2.68 on this coarse, confined lattice; Bharti et al. (2007) give 2.4653 for an unconfined
        ## cylinder (as tabulated in arXiv:2403.02293, Table 8)
        @test 2.45 < Nu < 2.85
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
        ## the air starts at 0.5, so that heat leaves through the outlet from the first step. The heat carried
        ## through the open boundaries is counted from the reference of the field, here the inlet temperature
        ## (by default it would be the initial temperature 0.5)
        tf = ThermalFlow(sim; κ = 0.07, geometry = geom, grid, initial = 0.5, reference = 0.0,
                         boundaries = ("block" => WallTemperature(1.0), "inlet" => InletTemperature(0.0),
                                       "outlet" => OutletZeroGradient()))
        ## the heated solid nodes are those of the block (centres x 15..25, y 5..15, z below 5 mm)
        hot = findall(!isnan, tf.field.boundary_spec.wall_value)
        centre(I) = grid.origin .+ (collect(Tuple(I)) .- 0.5) .* grid.spacing
        @test !isempty(hot) &&
              all(I -> (c = centre(I); 15 < c[1] < 25 && 5 < c[2] < 15 && c[3] < 5), hot)
        step!(tf, 50)
        ## the hottest node, with its CAD coordinates: next to the block
        top = maximum_temperature(tf, (i, j, k) -> i > 1)
        @test top.position ≈ centre(top.index)
        @test temperature(tf)[top.index] == top.value && 14 < top.position[1] < 26
        @test maximum_temperature(tf, "outlet").position[1] ≈ 59.5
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

    @testset "hottest and coldest node" begin
        ## a heated floor, the ceiling at 0, and a solid block in the middle; every solid node holds the
        ## reference 5, above any temperature of the fluid
        nx, N = 12, 10
        block(i, j) = 5 <= i <= 7 && 5 <= j <= 6
        wall(i, j) = j == 1 || j == N
        sim = Simulation(D2Q9(), (nx, N); T = Float64, collision = TRT(ν = 0.1),
                         solid = (i, j) -> wall(i, j) || block(i, j))
        spot(i, j) = j == 1 && i == 3
        tf = ThermalFlow(sim; κ = 0.1, initial = 0.0, reference = 5.0,
                         boundaries = (((i, j) -> j == 1) => WallTemperature(0.5), spot => WallTemperature(1.0),
                                       ((i, j) -> j == N) => WallTemperature(-1.0)))
        step!(tf, 500)
        T = temperature(tf)
        solid = issolid(sim)
        @test maximum(T) == 5 && all(==(5), T[solid])
        hot, cold = maximum_temperature(tf), minimum_temperature(tf)
        @test hot.value == maximum(T[.!solid]) && hot.value < 1
        @test hot.index == CartesianIndex(3, 2) && T[hot.index] == hot.value
        @test cold.value == minimum(T[.!solid]) == T[cold.index] && cold.index[2] == N - 1
        @test hot.position === nothing
        ## a selection: a function or a Bool array; solid nodes in it do not count
        right = maximum_temperature(tf, (i, j) -> i >= 6)
        @test right.value == maximum(T[i, j] for i in 6:nx, j in 1:N if !solid[i, j])
        @test right.index[1] >= 6 && !solid[right.index]
        @test maximum_temperature(tf, trues(nx, N)) == hot
        @test_throws r"no node where the temperature is solved" maximum_temperature(tf, block)
        @test_throws r"no node where the temperature is solved" minimum_temperature(tf, (i, j) -> false)
        ## `mean_temperature` averages the same nodes
        @test mean_temperature(tf) ≈ sum(T[.!solid]) / count(!, solid) rtol = 1e-14
        @test_throws r"no non-solid node" mean_temperature(tf, block)
    end

    ## Air between plates 1 cm apart, in SI units. The exact temperatures use the SI values only.
    air = (; ν = 1.5e-5, ρ = 1.2, c_p = 1005.0)
    κ_air = 2.1e-5
    k_air = κ_air * air.ρ * air.c_p            # thermal conductivity, W/(m K)
    plates(N; lattice = D2Q9(), kw...) = begin
        uc = UnitConverter(lattice; L = 0.01, U = 0.001, air..., N, τ = 1.0, kw...)
        D = spacedim(lattice)
        dims = (ntuple(d -> d + 1, D - 1)..., N + 2)
        sim = Simulation(lattice, dims; T = Float64, collision = TRT(ν = viscosity(uc)),
                         solid = (I...) -> I[D] == 1 || I[D] == N + 2)
        uc, sim, (I...) -> I[D] == 1, (I...) -> I[D] == N + 2
    end

    @testset "physical units: conduction against exact temperatures in K" begin
        N, H, Tw = 8, 0.01, 293.15
        uc, sim, bottom, top = plates(N)
        y = ((2:N+1) .- 1.5) .* (H / N)
        n = round(Int, to_lattice(uc, :time, 80.0))      # 80 s: about 17 times H²/κ
        ## a flux of 50 W/m² through the bottom, the top at T_w: linear, 19.7 K across
        q = 50.0
        tf = ThermalFlow(sim, uc; κ = κ_air, Λ = 3 / 16, initial = Tw,
                         boundaries = (bottom => WallHeatFlux(q), top => WallTemperature(Tw)))
        @test diffusivity(tf.field) ≈ scalar_parameters(uc, κ_air).κ
        step!(tf, n)
        @test temperature(tf)[1, 2:N+1] ≈ Tw .+ q .* (H .- y) ./ k_air atol = 1e-9 rtol = 0
        @test maximum_temperature(tf).value ≈ Tw + q * (H - y[1]) / k_air atol = 1e-9
        ## heat in W per metre of depth: the plate is 2 nodes wide
        A = 2 * H / N
        @test to_physical(uc, :heat_flow, heat_flux(tf, bottom)) ≈ q * A rtol = 1e-10
        @test to_physical(uc, :heat_flow, heat_flux(tf, top)) ≈ -q * A rtol = 1e-9
        ## the example of the manual: change the flux of the bottom, and only that
        q2 = to_lattice(uc, :heat_flux_density, 80.0)
        set_wall_flux!(tf.field, (i, j) -> bottom(i, j) ? q2 : nothing)
        step!(tf, n)
        @test temperature(tf)[1, 2:N+1] ≈ Tw .+ 80 .* (H .- y) ./ k_air atol = 1e-9 rtol = 0
        ## a source of 2e4 W/m³, both walls at T_w: a parabola, exact at the nodes for Λ = 3/16
        s = 2.0e4
        for source in (s, (i, j) -> s, fill(s, size(sim)))
            ts = ThermalFlow(sim, uc; κ = κ_air, Λ = 3 / 16, initial = Tw, source,
                             boundaries = ((i, j) -> bottom(i, j) || top(i, j)) => WallTemperature(Tw))
            step!(ts, n)
            @test temperature(ts)[1, 2:N+1] ≈ Tw .+ s .* y .* (H .- y) ./ 2k_air atol = 1e-9 rtol = 0
            @test to_physical(uc, :heat_flow, heat_flux(ts, (i, j) -> true)) ≈ -s * A * H rtol = 1e-9
        end
    end

    @testset "physical units: heating rate and heat in W, $(nameof(typeof(lattice)))" for lattice in
                                                                                          (D2Q9(), D3Q19())
        ## insulated top, a source and a flux at the bottom: the mean temperature rises by
        ## (s H + q) t / (ρ c_p H), which checks the time scale as well
        N, H, q, s = 8, 0.01, 50.0, 2.0e4
        uc, sim, bottom, _ = plates(N; lattice)
        tf = ThermalFlow(sim, uc; κ = κ_air, initial = 20.0, source = s, boundaries = bottom => WallHeatFlux(q))
        step!(tf, 100)
        t = 100 * uc.Δt
        @test mean_temperature(tf) ≈ 20 + (s * H + q) * t / (air.ρ * air.c_p * H) rtol = 1e-12
        ## W in 3D (an area of 2 × 3 cells), W per metre of depth in 2D
        A = spacedim(lattice) == 3 ? 6 * (H / N)^2 : 2 * H / N
        @test to_physical(uc, :heat_flow, heat_flux(tf, bottom)) ≈ q * A rtol = 1e-12
    end

    @testset "physical units: the same as converting by hand" begin
        H = 8
        uc = UnitConverter(D2Q9(); L = 0.01, U = 0.02, air..., N = H, u_lattice = 0.05)
        wall = (i, j) -> i == 1 || i == H + 2 || j == 1 || j == H + 2
        left, right, floor = (i, j) -> i == 1, (i, j) -> i == H + 2, (i, j) -> j == 1
        cavity() = Simulation(D2Q9(), (H + 2, H + 2); T = Float64, collision = TRT(ν = viscosity(uc)), solid = wall,
                              force = zeros(H + 2, H + 2, 2))
        T0(i, j) = 20 + 0.1i
        a = ThermalFlow(cavity(), uc; κ = κ_air, Λ = 1 / 4, gravity = (0.0, -9.81), β = 1 / 300, T_ref = 20.0,
                        initial = T0, body_force = (1e-3, 0.0), source = 100.0,
                        boundaries = (floor => WallHeatFlux(3.0), left => WallTemperature(25.0),
                                      right => WallTemperature(15.0)))
        heat = air.ρ * air.c_p
        b = ThermalFlow(cavity(); κ = κ_air * uc.Δt / uc.Δx^2, Λ = 1 / 4, gravity = (0.0, -9.81 * uc.Δt^2 / uc.Δx),
                        β = 1 / 300, T_ref = 20.0, initial = T0,
                        body_force = (1e-3 * uc.Δt^2 / (air.ρ * uc.Δx), 0.0), source = 100.0 * uc.Δt / heat,
                        boundaries = (floor => WallHeatFlux(3.0 * uc.Δt / (heat * uc.Δx)),
                                      left => WallTemperature(25.0), right => WallTemperature(15.0)))
        ## the conditions node by node: `nothing` in functions, NaN and `nothing` in arrays
        fluxes = Any[floor(i, j) && !left(i, j) && !right(i, j) ? 3.0 : nothing for i in 1:H+2, j in 1:H+2]
        c = ThermalFlow(cavity(), uc; κ = κ_air, Λ = 1 / 4, gravity = [0.0, -9.81], β = 1 / 300, T_ref = 20.0,
                        initial = [T0(i, j) for i in 1:H+2, j in 1:H+2], body_force = (1e-3, 0.0), source = 100.0,
                        wall_value = [left(i, j) ? 25.0 : right(i, j) ? 15.0 : NaN for i in 1:H+2, j in 1:H+2],
                        wall_flux = fluxes)
        foreach(tf -> step!(tf, 200), (a, b, c))
        @test maximum(abs, velocity(b.flow)) > 1e-4
        for tf in (a, c)
            @test temperature(tf) ≈ temperature(b) rtol = 1e-12
            @test velocity(tf.flow) ≈ velocity(b.flow) rtol = 1e-9
        end
    end

    @testset "physical units: errors" begin
        uc, sim, bottom, top = plates(8)
        bare = UnitConverter(D2Q9(); L = 0.01, U = 0.001, ν = 1.5e-5, ρ = 1.2, N = 8, τ = 1.0)
        @test bare.c_p === nothing && uc.c_p == 1005
        kw = (; κ = κ_air, initial = 20.0)
        ## heat fluxes and sources need c_p, the rest does not
        @test_throws r"needs the heat capacity ρ c_p" ThermalFlow(sim, bare; kw..., boundaries = bottom => WallHeatFlux(1.0))
        @test_throws r"needs the heat capacity ρ c_p" ThermalFlow(sim, bare; kw..., wall_flux = (i, j) -> 1.0)
        @test_throws r"needs the heat capacity ρ c_p" ThermalFlow(sim, bare; kw..., source = 1.0)
        @test_throws r"needs the heat capacity ρ c_p" to_physical(bare, :heat_flow, 1.0)
        @test ThermalFlow(sim, bare; kw..., boundaries = (bottom => WallTemperature(1.0), top => Insulated())) isa ThermalFlow
        @test_throws r"c_p must be a positive" UnitConverter(D2Q9(); L = 1, U = 1, ν = 1, ρ = 1, N = 8, τ = 1.0, c_p = 0)
        ## no defaults that would be wrong in physical units
        @test_throws r"gravity needs the thermal expansion" ThermalFlow(sim, uc; kw..., gravity = (0, -9.81), T_ref = 20)
        @test_throws r"gravity needs the thermal expansion" ThermalFlow(sim, uc; kw..., gravity = (0, -9.81), β = 1 / 300)
        @test_throws r"give the initial temperature" ThermalFlow(sim, uc; κ = κ_air)
        @test_throws r"give reference" ThermalFlow(sim, uc; κ = κ_air, initial = (i, j) -> 20.0)
        @test_throws r"is for 3 dimensions" ThermalFlow(sim, first(plates(8; lattice = D3Q19())); kw...)
        @test_throws r"must be pairs" ThermalFlow(sim, uc; kw..., boundaries = (bottom => 1.0,))
        @test_throws r"κ must be a positive" ThermalFlow(sim, uc; kw..., κ = -1.0)
        ## the name of the function `heat_flux` is not a kind: it could mean W or W/m²
        @test_throws r":heat_flow" to_physical(uc, :heat_flux, 1.0)
        @test occursin("c_p = 1005", sprint(show, MIME"text/plain"(), uc))
        @test !occursin("c_p", sprint(show, MIME"text/plain"(), bare))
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
