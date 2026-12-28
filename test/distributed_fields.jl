# `ScalarField` and `ThermalFlow` on a `DistributedSimulation` (issues #191 and #192), in one process: the periodic wrap of every
# axis is replaced by the halo exchange of the rank with itself (`LocalExchange()`, `halo = :all`). Several ranks are
# compared in test/mpi/compare.jl. Included by mpi.jl, after mpi/cases.jl.

const SELF = (; comm = LocalExchange(), halo = :all)

@testset "heat transfer with halo exchange (one process)" begin
    @testset "$(case.name) $(nameof(typeof(streaming))) $T gpu_aware = $gpu_aware" for case in (thermal_cases()..., thermal_periodic(), conjugate_cases()...),
        (streaming, T, gpu_aware) in ((TwoGrid(), Float64, :auto), (EsotericPull(), Float32, false))

        ## The second combination in 2D only, to save compilation
        streaming isa EsotericPull && length(case.dims) == 3 && continue
        ## Interpolated walls of the flow need TwoGrid; the shape of the temperature does not
        flow = haskey(case.flow, :shape) && streaming isa EsotericPull ? (; streaming, interpolated = false) : (; streaming)
        ref = thermal_single(case; T, flow...)
        tf = thermal_distributed(case; T, SELF..., gpu_aware, flow...)
        @test tf isa DistributedThermalFlow && tf.field isa DistributedScalarField
        @test size(tf) == size(tf.field) == case.dims && eltype(tf) == eltype(tf.field) == T
        @test (tf.field.host_buffers === nothing) == (gpu_aware === :auto)
        tol = T == Float64 ? THERMAL_RTOL : 1e-6
        for n in (0, 1, 4)
            step!(ref, n); step!(tf, n)
            @test thermal_mismatches(thermal_outputs(tf, case.walls), thermal_outputs(ref, case.walls); tol) == String[]
        end
    end

    @testset "the halo of the force is not read" begin
        ## Each rank computes the buoyancy of halo nodes from a meaningless temperature. NaN there changes nothing
        for case in (thermal_cavity(), thermal_periodic())
            a, b = thermal_distributed(case; SELF...), thermal_distributed(case; SELF...)
            owned = LatticeBoltzmann.interior(b.flow.decomposition)
            for _ in 1:4
                step!(a)
                LatticeBoltzmann.exchange_halos!(b.flow)
                LatticeBoltzmann.exchange_halos!(b.field)
                w = b.window
                ## `step!(b.window)` written out, with the halo of the force overwritten
                LatticeBoltzmann._update_buoyancy!(w)
                for I in CartesianIndices(w.flow.flags), d in 1:2
                    I in owned || (w.flow.force.F[I, d] = NaN)
                end
                w.eddy === nothing ||
                    LatticeBoltzmann.eddy_diffusivity!(w.field.relaxation.κ, w.flow, w.eddy.κ, w.eddy.Pr_t)
                step!(w.flow)
                step!(w.field, w.flow)
            end
            @test all(isfinite, gather(temperature, b))
            @test bit_equal(gather(temperature, a), gather(temperature, b))
            @test bit_equal(gather(velocity, a.flow), gather(velocity, b.flow))
        end
    end

    dims = (11, 8)
    wall(i, j) = j in (1, 8)
    flow = (; collision = TRT(ν = 0.05), T = Float64, solid = wall, force = (1e-5, 0),
            velocity = (i, j) -> (0.02 * sin(j), 0.01 * cos(i)))

    @testset "ScalarField and its setters" begin
        sim = Simulation(D2Q9(), dims; flow...)
        dsim = DistributedSimulation(D2Q9(), dims; SELF..., flow...)
        ## Values per node with NaN for none, a diffusivity and a source per node, a lattice with diagonal links
        wv = [j == 1 ? 1.0 + 0.1i : NaN for i in 1:11, j in 1:8]
        kw = (; κ = (i, j) -> 0.05 + 0.001 * i * j, Λ = 1 / 4, lattice = D2Q9(), initial = [sin(i * j) for i in 1:11, j in 1:8],
              reference = 0.3, wall_value = wv, wall_flux = (i, j) -> j == 8 ? 1e-3 * i : nothing, source = zeros(dims))
        a, b = ScalarField(sim; kw...), ScalarField(dsim; kw...)
        same() = bit_equal(scalar(a), gather(scalar, b)) && bit_equal(boundary_flux(a), gather(boundary_flux, b))
        @test same()
        @test bit_equal(diffusivity(a), gather(diffusivity, b))
        @test_throws r"uniform diffusivity" diffusivity(b)
        for n in 1:6
            for (f, s) in ((a, sim), (b, dsim))
                step!(s)
                step!(f, s, n == 2 ? 3 : 1)
                set_source!(f, (i, j) -> 1e-3 * n * i)
                n == 3 && set_scalar!(f, (i, j) -> cos(i + j))
                n == 4 && set_scalar!(f, [0.1 * i for i in 1:11, j in 1:8])
                n == 5 && set_wall_value!(f, (i, j) -> j == 8 && i < 6 ? 0.5 : nothing)
                n == 5 && set_wall_flux!(f, (i, j) -> j == 1 ? 1e-3 * i : nothing)
            end
            @test same()
        end
        @test occursin("DistributedScalarField(11×8", sprint(show, b))
        ## A wrong value throws with the global index and changes nothing
        before = gather(scalar, b)
        @test_throws r"wall_value must return a finite number or nothing: got NaN at node \(3, 8\)" set_wall_value!(b,
            (i, j) -> (i, j) == (3, 8) ? NaN : 1.0)
        @test_throws r"real number: got nothing at node \(4, 5\)" set_source!(b, (i, j) -> (i, j) == (4, 5) ? nothing : 1.0)
        @test_throws r"must have the size \(11, 8\) of the global lattice" set_scalar!(b, zeros(13, 10))
        @test_throws r"array inflow must have the size" set_inflow!(b, zeros(3, 3))
        for x in (fill(NaN, dims), view(fill(NaN, dims), :, :)), set! in (set_source!, set_scalar!)
            @test_throws r"must be finite" set!(b, x)
        end
        @test bit_equal(gather(scalar, b), before)
        step!(a, sim); step!(b, dsim)
        @test same()
    end

    @testset "inflow replaced between steps" begin
        open = (; flow..., force = (0, 0), velocity = nothing,
                velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.02, 0.0) : nothing,
                density_bc = (i, j) -> i == 11 && !wall(i, j) ? 1.0 : nothing)
        sim, dsim = Simulation(D2Q9(), dims; open...), DistributedSimulation(D2Q9(), dims; SELF..., open...)
        kw = (; κ = 0.05, inflow = (i, j) -> i == 1 ? 1.0 : nothing, outflow = [i == 11 for i in 1:11, j in 1:8])
        a, b = ScalarField(sim; kw...), ScalarField(dsim; kw...)
        for n in 1:4
            for (f, s) in ((a, sim), (b, dsim))
                set_inflow!(f, (i, j) -> 1 + 0.1 * n * j)
                step!(s); step!(f, s)
            end
        end
        @test bit_equal(scalar(a), gather(scalar, b))
        @test diffusivity(a) === diffusivity(b)
    end

    @testset "ties, empty selections and inputs in physical units" begin
        ## Every fluid node has the same temperature: the first one in memory order is given, as on a single process
        kw = (; κ = 0.05, initial = 7.0)
        a = ThermalFlow(Simulation(D2Q9(), dims; flow...); kw...)
        b = ThermalFlow(DistributedSimulation(D2Q9(), dims; SELF..., flow...); kw...)
        for f in (maximum_temperature, minimum_temperature)
            @test isequal(f(a), f(b)) && f(b).index == CartesianIndex(1, 2)
        end
        @test_throws r"no non-solid node" mean_temperature(b, (i, j) -> j == 1)
        @test_throws r"no node where the temperature is solved" maximum_temperature(b, (i, j) -> false)
        @test_throws r"no axial links" nusselt(b, (i, j) -> false; L = 1, ΔT = 1)
        @test_throws r"gather\(temperature, tf\)" temperature(b)
        @test_throws r"node \(2, 3\)" heat_flux(b, (i, j) -> (i, j) == (2, 3) ? 1 : false)

        uc = UnitConverter(D2Q9(); L = 0.01, U = 0.005, ν = 1.5e-5, ρ = 1.2, N = 6, τ = 1.0, c_p = 1005.0)
        phys = (; κ = 2.1e-5, initial = 20.0, warn = false,
                boundaries = (((i, j) -> j == 1) => WallHeatFlux(50.0), ((i, j) -> j == 8) => WallTemperature(20.0)))
        a = ThermalFlow(Simulation(D2Q9(), dims; flow...), uc; phys...)
        b = ThermalFlow(DistributedSimulation(D2Q9(), dims; SELF..., flow...), uc; phys...)
        step!(a, 5); step!(b, 5)
        @test bit_equal(temperature(a), gather(temperature, b))

        ## A field built beforehand
        nodal = (; flow..., force = zeros(dims..., 2))
        make(sim) = ThermalFlow(sim, ScalarField(sim; κ = 0.05, initial = (i, j) -> 0.1i, advect_deviation = true);
                                gravity = (0, -1e-3), T_ref = 0.2)
        a, b = make(Simulation(D2Q9(), dims; nodal...)), make(DistributedSimulation(D2Q9(), dims; SELF..., nodal...))
        step!(a, 5); step!(b, 5)
        @test bit_equal(temperature(a), gather(temperature, b))
        @test occursin("DistributedThermalFlow(11×8", sprint(show, b))
    end

    @testset "conducting solids" begin
        plate, block = (i, j) -> 2 <= j <= 3, (i, j) -> i in (1, 2, 11) && 5 <= j <= 6      # the block lies on the seam
        inner = (i, j) -> wall(i, j) || plate(i, j) || block(i, j)
        sims(; kw...) = (Simulation(D2Q9(), dims; flow..., solid = inner, kw...),
                         DistributedSimulation(D2Q9(), dims; SELF..., flow..., solid = inner, kw...))
        same(a, b) = bit_equal(scalar(a), gather(scalar, b)) && bit_equal(boundary_flux(a), gather(boundary_flux, b)) &&
                     bit_equal(diffusivity(a), gather(diffusivity, b)) && issolid(a) == gather(issolid, b)

        ## A field with a capacity and a conductivity per node, diagonal links, and every setter
        sim, dsim = sims()
        kw = (; κ = (i, j) -> inner(i, j) ? 0.4 + 0.1i : 0.05, conducting = (i, j) -> plate(i, j) || block(i, j),
              capacity = [plate(i, j) ? 4.0 : block(i, j) ? 0.6 : 1.0 for i in 1:11, j in 1:8], lattice = D2Q9(),
              initial = (i, j) -> sin(i * j), reference = 0.3, source = (i, j) -> 1e-3 * i,
              wall_value = (i, j) -> j == 1 ? 1 + 0.1i : nothing, advect_deviation = true)
        a, b = ScalarField(sim; kw...), ScalarField(dsim; kw...)
        @test same(a, b)
        for (f, s) in ((a, sim), (b, dsim))
            step!(s); step!(f, s, 2)
            set_source!(f, (i, j) -> 1e-3 * j); set_scalar!(f, (i, j) -> cos(i + j)); set_wall_value!(f, (i, j) -> j == 1 ? 0.1i : nothing)
            step!(f, s, 2)
            set_wall_flux!(f, (i, j) -> j == 8 ? 1e-3 * i : nothing)
            step!(f, s)
        end
        @test same(a, b)
        @test_throws r"node \(3, 2\), a conducting solid node" set_wall_value!(b, (i, j) -> (i, j) == (3, 2) ? 1.0 : nothing)
        @test same(a, b)
        ## the coupled system from these fields
        ta, tb = ThermalFlow(sim, a), ThermalFlow(dsim, b)
        step!(ta, 3); step!(tb, 3)
        @test bit_equal(temperature(ta), gather(temperature, tb))
        for sel in (plate, block, wall, inner)
            @test heat_flux(ta, sel) ≈ heat_flux(tb, sel) rtol = 1e-12
            @test nusselt(ta, sel; L = 5, ΔT = 1) ≈ nusselt(tb, sel; L = 5, ΔT = 1) rtol = 1e-12
        end
        @test_throws r"uniform diffusivity and the heat capacity 1 in the fluid" ThermalFlow(dsim,
            ScalarField(dsim; κ = (i, j) -> 0.01i, conducting = plate))

        ## Physical units
        uc = UnitConverter(D2Q9(); L = 0.01, U = 0.005, ν = 1.5e-5, ρ = 1.2, N = 6, τ = 1.0, c_p = 1005.0)
        phys = (; κ = 2.1e-5, initial = 20.0, warn = false, boundaries = ((i, j) -> j == 8) => WallTemperature(20.0),
                solids = plate => SolidMaterial(conductivity = 0.2, density = 3.0, specific_heat = 900.0, heat_source = 1e4))
        a, b = map(s -> step!(ThermalFlow(s, uc; phys...), 5), sims())
        @test bit_equal(temperature(a), gather(temperature, b))
        @test occursin("conducting solids", sprint(show, b))

        ## A wall set in motion afterwards must not be a conducting one
        T = gather(temperature, b)
        set_wall_velocity!(b.flow, (i, j) -> block(i, j) ? (0.0, 0.01) : nothing)
        @test step!(b) === b                                 # the block does not conduct here
        set_wall_velocity!(b.flow, (i, j) -> plate(i, j) ? (0.01, 0.0) : nothing)
        T = gather(temperature, b)
        @test_throws r"must be at rest" step!(b)
        @test_throws r"must be at rest" step!(b.field, b.flow)
        @test bit_equal(gather(temperature, b), T)
        @test_throws r"must be at rest" ThermalFlow(b.flow; κ = 0.05, solids = plate => SolidMaterial(conductivity = 2, heat_capacity = 1))

        ## The checks and warnings that look at the whole lattice
        m = SolidMaterial(conductivity = 2, heat_capacity = 1)
        tf(solids; kw...) = ThermalFlow(dsim; κ = 0.05, solids, kw...)
        @test ScalarField(dsim; κ = 0.05, conducting = plate).window.relaxation.Λ == 1 / 4
        @test_throws r"conducting selects no solid node" ScalarField(dsim; κ = 0.05, conducting = (i, j) -> j == 4 && i == 4)
        @test_throws r"conducting must give true, false or nothing: got 1 at node \(5, 3\)" ScalarField(dsim; κ = 0.05,
            conducting = (i, j) -> (i, j) == (5, 3) ? 1 : true)
        @test_throws r"positive number.*got -1 at node \(5, 3\)"s ScalarField(dsim; κ = 0.05, conducting = plate,
            capacity = (i, j) -> (i, j) == (5, 3) ? -1 : 1)
        @test_throws r"array capacity must have the size \(11, 8\) of the global lattice" ScalarField(dsim; κ = 0.05, capacity = ones(13, 10))
        @test_throws r"solids selects no solid node" tf((plate => m, ((i, j) -> j == 4 && i == 4) => m))
        @test_throws r"node \(5, 3\)" tf(((i, j) -> (i, j) == (5, 3) ? 1 : false) => m)
        @test_throws r"Bool array of the size \(11, 8\) of the global lattice" tf(trues(13, 10) => m)
        @test_throws r"name of a CAD region" tf("fin" => m)
        @test_throws r"function of the global indices or a Bool array" tf(Sphere((5.0, 3.0), 2.0) => m)
        @test_throws r"solids must be pairs" tf(plate => 2.0)
        @test_throws r"cannot be combined with conducting solids" tf(plate => m; shape = Sphere((5.0, 3.0), 2.0))
        @test_logs (:warn, r"the smallest heat capacity is 0.05 times that of the fluid") tf(
            plate => SolidMaterial(conductivity = 1, heat_capacity = 0.05))
        ends = (; κ = 0.05, inflow = (i, j) -> i == 1 ? 1.0 : nothing, outflow = (i, j) -> i == 11)
        for halo in (:split, :all)       # the last plane is in the window, or in its halo
            channel = DistributedSimulation(D2Q9(), dims; comm = LocalExchange(), halo, flow..., solid = (i, j) -> wall(i, j) || plate(i, j))
            @test_logs (:warn, r"both end planes of axis 1") ScalarField(channel; ends..., conducting = plate)
            @test_logs ScalarField(channel; ends..., conducting = (i, j) -> plate(i, j) && i < 11)
        end
    end

    @testset "what is refused" begin
        dsim = DistributedSimulation(D2Q9(), dims; SELF..., flow...)
        kw = (; κ = 0.05)
        @test_throws r"region names .* are not available" ThermalFlow(dsim; kw..., boundaries = "wall" => WallTemperature(1))
        @test_throws r"does not support a CAD geometry" ThermalFlow(dsim; kw..., geometry = 1)
        @test_throws r"selects no solid node" ThermalFlow(dsim; kw..., boundaries = ((i, j) -> j == 3) => WallTemperature(1))
        @test_throws r"selects no non-solid node" ThermalFlow(dsim; kw..., boundaries = ((i, j) -> j == 1) => InletTemperature(1))
        @test_throws r"per-node force" ThermalFlow(dsim; kw..., gravity = (0, -1e-3))
        @test_throws r"needs a turbulence model" ThermalFlow(dsim; kw..., Pr_t = 0.85)
        @test_throws r"uniform molecular diffusivity" ThermalFlow(dsim; κ = zeros(dims))
        @test_throws r"not both" ThermalFlow(dsim; kw..., wall_value = 1, boundaries = ((i, j) -> j == 1) => WallTemperature(1))
        @test_throws r"Bool array of the size \(11, 8\) of the global lattice" ThermalFlow(dsim; kw...,
            boundaries = trues(3, 3) => WallTemperature(1))
        @test_throws r"grid must be given together with shape" ThermalFlow(dsim; kw..., grid = Grid(dims))
        @test_throws r"number, an array of the size of the global lattice or a function" ScalarField(dsim; κ = "0.1")
        @test_throws r"positive finite number on every non-solid node: got -1.0 at node \(4, 5\)" ScalarField(dsim;
            κ = (i, j) -> (i, j) == (4, 5) ? -1.0 : 0.1)
        @test_throws r"cannot find the inward normal of the inflow/outflow node \(4, 2\)" ScalarField(dsim; kw...,
            inflow = (i, j) -> i == 4 ? 1.0 : nothing)
        @test_throws r"lies inside shape but is not solid" ScalarField(dsim; kw..., shape = Sphere((5.0, 4.0), 1.5))
        ## The shape is outside of the lattice: no link crosses it, on any rank
        @test_throws r"no link from a fluid node crosses" ScalarField(dsim; kw..., shape = Sphere((50.0, 4.0), 1.5))
        @test_logs (:warn, r"wall_value gives no solid node") ScalarField(dsim; kw...,
            wall_value = (i, j) -> j == 3 ? 1.0 : nothing)
        tri = LatticeBoltzmann.SVector.(((0.0, 0, 0), (1.0, 0, 0), (0.0, 1, 0)))
        dsim3 = DistributedSimulation(D3Q19(), (6, 6, 6); SELF..., collision = TRT(ν = 0.05))
        @test_throws r"SDF shape" ScalarField(dsim3; kw..., shape = TriangleMesh([tri]))
        ball = Sphere((3.0, 3.0, 3.0), 1.4)
        dsim3 = DistributedSimulation(D3Q19(), (6, 6, 6); SELF..., collision = TRT(ν = 0.05), shape = ball)
        @test_throws r"directions the lattice of the flow has" ScalarField(dsim3; kw..., shape = ball, lattice = D3Q27())
    end

    @testset "step! allocations" begin
        case = first(thermal_cases())
        tf = thermal_distributed(case; SELF...)
        single = thermal_single(case)
        allocated(x) = (step!(x, 3); step!(x, 3); minimum(@allocated(step!(x, 3)) for _ in 1:5))
        VERSION >= v"1.11" && @test allocated(tf) <= allocated(single)
    end
end
