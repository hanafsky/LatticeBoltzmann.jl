# `ScalarField` and `ThermalFlow` on a `DistributedSimulation` (issue #191), in one process: the periodic wrap of every
# axis is replaced by the halo exchange of the rank with itself (`LocalExchange()`, `halo = :all`). Several ranks are
# compared in test/mpi/compare.jl. Included by mpi.jl, after mpi/cases.jl.

const SELF = (; comm = LocalExchange(), halo = :all)

@testset "heat transfer with halo exchange (one process)" begin
    @testset "$(case.name) $(nameof(typeof(streaming))) $T gpu_aware = $gpu_aware" for case in (thermal_cases()..., thermal_periodic()),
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
