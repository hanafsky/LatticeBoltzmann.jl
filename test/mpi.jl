# Domain decomposition and halo exchange (issues #44, #46).
#
# (a) Unit tests that run in one process: computing the decomposition, pack / unpack, exchange with itself
#     (`LocalExchange()` and `halo = :all`: a simulation in which the periodic wrap is replaced by halo
#     exchange must match a plain `Simulation` bit for bit).
# (b) Tests with several ranks: run the scripts in test/mpi/ with `mpiexec`. Only when MPI.jl can be loaded.

using LatticeBoltzmann: Decomposition, block_range, global_index, window_size, interior, crossing_directions

include(joinpath(@__DIR__, "mpi", "cases.jl"))

@testset "domain decomposition and halo exchange (one process)" begin
    @testset "block ranges" begin
        for N in 1:20, P in 1:min(N, 7)
            r = [block_range(N, P, c) for c in 0:P-1]
            @test first(r[1]) == 1 && last(r[end]) == N
            @test all(first(r[c+1]) == last(r[c]) + 1 for c in 1:P-1)
            @test maximum(length, r) - minimum(length, r) <= 1
        end
        dec = Decomposition((10, 7), (3, 1), (2, 0))
        @test dec.lo == (8, 1) && dec.n == (3, 7) && dec.halo == (1, 0)
        @test window_size(dec) == (5, 7)
        @test interior(dec) == CartesianIndices((2:4, 1:7))
        ## The halo wraps periodically at the edge of the global lattice
        @test global_index(dec, (1, 1)) == (7, 1)
        @test global_index(dec, (5, 7)) == (1, 7)
        @test_throws ArgumentError Decomposition((3, 3), (4, 1), (0, 0))
    end

    @testset "directions that cross a face" begin
        for (lat, M) in ((D2Q9(), 3), (D3Q19(), 5), (D3Q27(), 9))
            for d in 1:spacedim(lat), s in (-1, 1)
                dirs = crossing_directions(lat, d, s)
                @test length(dirs) == M
                @test all(velocities(lat)[q][d] == s for q in dirs)
            end
        end
    end

    @testset "exchange with itself $(nameof(typeof(lat))) $(nameof(typeof(streaming))) $(case.name)" for
        lat in (D2Q9(), D3Q19(), D3Q27()), streaming in (TwoGrid(), EsotericPull()),
        (k, case) in applicable_cases(lat, streaming)

        dims = distributed_dims(lat)
        ## Every collision operator for the first case, BGK and TRT for the other cases
        collisions = k == 1 ? distributed_collisions(lat) : distributed_collisions(lat)[1:2]
        for collision in collisions, T in (k == 1 || get(case, :float32, false) ? (Float64, Float32) : (Float64,))
            collision_applies(case, collision) || continue
            kw = (; collision, streaming, T, case.kw...)
            ref = Simulation(lat, dims; kw...)
            dsim = DistributedSimulation(lat, dims; comm = LocalExchange(), halo = :all, kw...)
            @test size(dsim.sim) == dims .+ 2
            ## Bit-identical after an even and an odd number of steps (0.0 and -0.0 are told apart too)
            for n in (2, 5)
                step!(ref, n)
                step!(dsim, n)
                solid = issolid(ref)
                @test gather(issolid, dsim) == solid
                @test bit_equal(gather(velocity, dsim), velocity(ref))
                @test bit_equal(gather(density, dsim), density(ref))
                @test bit_equal_fluid(gather(post_collision, dsim), post_collision(ref), solid)
                ## One block, so the sums run in the same order as in the global simulation and the force
                ## also matches bit for bit
                if haskey(case, :body) && streaming isa TwoGrid
                    @test isequal(wall_force(dsim, case.body), wall_force(ref, case.body))
                end
            end
        end
    end

    @testset "step! allocations $(nameof(typeof(streaming)))" for streaming in (TwoGrid(), EsotericPull())
        dsim = DistributedSimulation(D3Q19(), (6, 5, 4); comm = LocalExchange(), halo = :all,
                                     collision = TRT(ν = 0.05), streaming, solid = (I...) -> I[end] == 1)
        ## Warm up, then take the minimum of a few measurements: the kernel launches allocate lazily
        ## at calls that depend on timing (see `min_allocated` in test/qa/runtests.jl)
        allocated(dsim, n) = (step!(dsim, n); step!(dsim, n); minimum(@allocated(step!(dsim, n)) for _ in 1:5))
        ## On Julia 1.10 kernel launches still allocate a little (the zero-allocation check of step! for the
        ## plain simulation also runs only in QA, on Julia 1.12), so check only on newer Julia
        if VERSION >= v"1.11"
            @test allocated(dsim, 3) == 0
        end
    end

    ## The halo buffers staged through host mirrors (the path of GPUs without a GPU-aware MPI, issue #45),
    ## forced on the CPU
    @testset "halos staged through the host $(nameof(typeof(lat))) $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q19()), streaming in (TwoGrid(), EsotericPull())

        dims = distributed_dims(lat)
        D = spacedim(lat)
        kw = (; collision = TRT(ν = 0.05), streaming, T = Float64, solid = (I...) -> I[end] == 1,
              force = (1e-5, ntuple(_ -> 0, D - 1)...))
        ref = Simulation(lat, dims; kw...)
        dsim = DistributedSimulation(lat, dims; comm = LocalExchange(), halo = :all, gpu_aware = false, kw...)
        @test dsim.host_buffers isa LatticeBoltzmann.HaloBuffers{D,<:Any,Vector{Float64}}
        @test occursin("staged through the host", sprint(show, dsim))
        for gpu_aware in (:auto, true)
            @test DistributedSimulation(lat, dims; comm = LocalExchange(), gpu_aware, kw...).host_buffers === nothing
        end
        for n in (2, 5)
            step!(ref, n)
            step!(dsim, n)
            @test bit_equal(gather(velocity, dsim), velocity(ref))
            @test bit_equal(gather(density, dsim), density(ref))
            @test bit_equal_fluid(gather(post_collision, dsim), post_collision(ref), issolid(ref))
        end
        allocated(n) = (step!(dsim, n); step!(dsim, n); minimum(@allocated(step!(dsim, n)) for _ in 1:5))
        if VERSION >= v"1.11"
            @test allocated(3) == 0
        end
    end

    @testset "gpu_aware argument and device selection" begin
        kw = (; comm = LocalExchange(), collision = BGK(ν = 0.1))
        for bad in (:yes, 1, nothing)
            @test_throws r"gpu_aware must be :auto, true or false" DistributedSimulation(D2Q9(), (8, 8);
                                                                                         gpu_aware = bad, kw...)
        end
        @test LatticeBoltzmann.node_local_rank(LocalExchange()) == 0
        @test select_device!(CPU(); comm = LocalExchange()) == 1
        @test_throws r"node-local rank" select_device!(CPU(); comm = :not_a_communicator)
    end

    @testset "resetting the wall velocity $(nameof(typeof(streaming)))" for streaming in (TwoGrid(), EsotericPull())
        dims = (9, 8)
        kw = (; collision = TRT(ν = 0.05), streaming, solid = (i, j) -> j == 1 || j == 8)
        ref = Simulation(D2Q9(), dims; kw...)
        dsim = DistributedSimulation(D2Q9(), dims; comm = LocalExchange(), halo = :all, kw...)
        @test !dsim.sim.moving_walls
        for n in 1:4
            lid = (i, j) -> j == 8 ? (0.05 * sin(0.3 * n), 0.0) : nothing
            set_wall_velocity!(ref, lid)
            set_wall_velocity!(dsim, lid)
            step!(ref)
            step!(dsim)
        end
        @test dsim.sim.moving_walls
        @test bit_equal(gather(velocity, dsim), velocity(ref))
        ## A non-finite value throws without changing anything
        @test_throws ArgumentError set_wall_velocity!(dsim, (i, j) -> j == 8 ? (NaN, 0.0) : nothing)
        @test bit_equal(gather(velocity, dsim), velocity(ref))
    end

    @testset "time-dependent open boundaries $(nameof(typeof(streaming)))" for streaming in (TwoGrid(), EsotericPull())
        dims = (11, 8)
        wall(i, j) = j == 1 || j == 8
        vbc(s) = (i, j) -> i == 1 && !wall(i, j) ? (s * 0.002 * (j - 1.5) * (7.5 - j), 0.0) : nothing
        dbc(s) = (i, j) -> i == 11 && !wall(i, j) ? 1 + s * 1e-3 : nothing
        kw = (; collision = TRT(ν = 0.05), streaming, T = Float64, solid = wall, velocity_bc = vbc(1),
              density_bc = dbc(1))
        ref = Simulation(D2Q9(), dims; kw...)
        dsim = DistributedSimulation(D2Q9(), dims; comm = LocalExchange(), halo = :all, kw...)
        for n in 1:6
            s = 1 + 0.5 * sin(0.4n)
            if isodd(n)
                set_velocity_bc!(ref, vbc(s)); set_velocity_bc!(dsim, vbc(s))
                set_density_bc!(ref, dbc(s)); set_density_bc!(dsim, dbc(s))
            else
                set_velocity_bc!(ref; scale = s); set_velocity_bc!(dsim; scale = s)
                set_density_bc!(ref; scale = s); set_density_bc!(dsim; scale = s)
            end
            step!(ref)
            step!(dsim)
        end
        @test bit_equal(gather(velocity, dsim), velocity(ref))
        @test bit_equal(gather(density, dsim), density(ref))
        ## A wrong function throws without changing anything; the messages give global indices
        @test_throws r"node \(3, 4\), which is not a velocity-boundary node" set_velocity_bc!(dsim,
            (i, j) -> (i, j) == (3, 4) ? (0.0, 0.0) : vbc(1)(i, j))
        @test_throws r"no velocity-boundary node" set_velocity_bc!(
            DistributedSimulation(D2Q9(), dims; comm = LocalExchange(), halo = :all, collision = TRT(ν = 0.05),
                                  solid = (i, j) -> wall(i, j) || i == 1, density_bc = dbc(1)); scale = 2)
        @test bit_equal(gather(velocity, dsim), velocity(ref))
    end

    @testset "resetting the inverse permeability, and walls touching an open boundary" begin
        dims = (13, 10)
        case = only(filter(c -> c.name == "porosity", open_cases(D2Q9())))
        kw = (; collision = TRT(ν = 0.05), T = Float64, case.kw...)
        ref = Simulation(D2Q9(), dims; kw...)
        dsim = DistributedSimulation(D2Q9(), dims; comm = LocalExchange(), halo = :all, kw...)
        α = (i, j) -> 4 <= i <= 8 && 3 <= j <= 7 ? 0.5 : 0.0
        step!(ref, 3); step!(dsim, 3)
        set_inverse_permeability!(ref, α)
        set_inverse_permeability!(dsim, α)
        step!(ref, 3); step!(dsim, 3)
        @test bit_equal(gather(velocity, dsim), velocity(ref))
        @test bit_equal(gather(inverse_permeability, dsim), inverse_permeability(ref))
        ## A value out of range throws without changing anything
        @test_throws r"0 ≤ α < 2" set_inverse_permeability!(dsim, (i, j) -> i == 6 && j == 5 ? 2.0 : 0.0)
        @test bit_equal(gather(inverse_permeability, dsim), inverse_permeability(ref))
        @test_throws r"size of brinkman" set_inverse_permeability!(dsim, zeros(3, 3))
        ## A wall touching an open boundary cannot move (the same check as on a single domain runs on the
        ## interior nodes)
        open = only(filter(c -> c.name == "open boundary and obstacle", open_cases(D2Q9())))
        dsim = DistributedSimulation(D2Q9(), dims; comm = LocalExchange(), halo = :all,
                                     collision = TRT(ν = 0.05), open.kw...)
        @test_throws r"touches a moving wall" set_wall_velocity!(dsim, (i, j) -> j == 10 ? (0.01, 0.0) : nothing)
        @test !dsim.sim.moving_walls
        ## Moving only the obstacle away from the open boundaries is allowed
        set_wall_velocity!(dsim, (i, j) -> j in 2:9 ? (0.0, 0.01) : nothing)
        @test dsim.sim.moving_walls
    end

    @testset "argument checks" begin
        dims = (8, 8)
        ex = LocalExchange()
        @test_throws ArgumentError DistributedSimulation(D2Q9(), dims; comm = ex, collision = WALE(TRT(ν = 0.1)))
        ## A misplaced open boundary (the normal of an interior node cannot be determined) throws, as on a
        ## single domain. The halo does not throw, so open-boundary nodes touching the edge of the global
        ## lattice (which also appear in the halo with halo = :all) pass
        wall = (i, j) -> j == 1 || j == 8
        @test_throws r"cannot determine the normal" DistributedSimulation(D2Q9(), dims; comm = ex, halo = :all,
            collision = TRT(ν = 0.1), solid = wall, velocity_bc = (i, j) -> i == 3 && !wall(i, j) ? (0.01, 0.0) : nothing)
        @test_throws r"cannot be combined with a body force" DistributedSimulation(D2Q9(), dims; comm = ex, halo = :all,
            collision = TRT(ν = 0.1), solid = (i, j) -> wall(i, j) || i == 8, force = (1e-5, 0),
            density_bc = (i, j) -> i == 1 && !wall(i, j) ? 1.0 : nothing)
        ## A mesh shape, and a grid / brinkman whose dims differ from those of the global lattice
        tri = (LatticeBoltzmann.SVector(0.0, 0, 0), LatticeBoltzmann.SVector(1.0, 0, 0),
               LatticeBoltzmann.SVector(0.0, 1, 0))
        @test_throws r"SDF shape" DistributedSimulation(D3Q19(), (4, 4, 4); comm = ex, collision = TRT(ν = 0.1),
                                                          shape = TriangleMesh([tri]))
        @test_throws r"global lattice" DistributedSimulation(D2Q9(), dims; comm = ex, collision = TRT(ν = 0.1),
                                                         shape = Sphere((4.0, 4.0), 1.5), grid = Grid((10, 8)))
        @test_throws r"size of brinkman" DistributedSimulation(D2Q9(), dims; comm = ex, collision = TRT(ν = 0.1),
                                                              brinkman = zeros(4, 4))
        @test_throws r"together with shape" DistributedSimulation(D2Q9(), dims; comm = ex, collision = TRT(ν = 0.1),
                                                           grid = Grid(dims))
        @test_throws ArgumentError DistributedSimulation(D2Q9(), dims; comm = ex, collision = BGK(ν = 0.1),
                                                         procs = (2, 1))
        @test_throws ArgumentError DistributedSimulation(D2Q9(), dims; comm = ex, collision = BGK(ν = 0.1),
                                                         solid = falses(4, 4))
        @test_throws ArgumentError DistributedSimulation(D2Q9(), dims; comm = ex, collision = BGK(ν = 0.1),
                                                         procs = (1, 1, 1))
        ## A sponge layer whose factor rounds to 1 in precision T is treated as absent, as in the global
        ## simulation
        kw = (; collision = TRT(ν = 0.1), T = Float32, sponge = (i, j) -> 1 + 1e-9)
        @test !(DistributedSimulation(D2Q9(), dims; comm = ex, halo = :all, kw...).sim.collision isa
                LatticeBoltzmann.LocalViscosity)
        @test !(Simulation(D2Q9(), dims; kw...).collision isa LatticeBoltzmann.LocalViscosity)
    end
end

# `ScalarField` and `ThermalFlow` on a `DistributedSimulation`, also in one process
include("distributed_fields.jl")

# (b) Several ranks. CI checks a small set (TRT, Float64) on 2 and 4 ranks. To check every combination
# locally, set LBM_MPI_FULL=1; give the numbers of ranks as e.g. LBM_MPI_RANKS=2,3,4,8.
# MPICH starts more ranks than physical cores as is (no need for OpenMPI's --oversubscribe).
@testset "several ranks (mpiexec)" begin
    script = joinpath(@__DIR__, "mpi", "compare.jl")
    ranks = parse.(Int, split(get(ENV, "LBM_MPI_RANKS", "2,4"), ","))
    full = get(ENV, "LBM_MPI_FULL", "0") == "1"
    for n in ranks
        base = MPI.mpiexec()
        cmd = `$base -n $n $(Base.julia_cmd()) --startup-file=no -t 1 --project=$(Base.active_project()) $script`
        cmd = addenv(Cmd(cmd; env = base.env), "JULIA_NUM_THREADS" => "1", "LBM_MPI_FULL" => full ? "1" : "0")
        out = Pipe()
        proc = run(pipeline(cmd; stdout = out, stderr = out); wait = false)
        close(out.in)
        log = @async read(out, String)
        ## Set a time limit so that a hung MPI start does not use up the CI time. The run with 4 ranks takes 180-300 s
        ## on the macOS runners and once took more than 480 s. After a run that did not finish the others are skipped
        ## (below), so a hang costs one limit: 12 minutes, which fit in the CI jobs of the group with these tests
        ## (up to 34 of 45 minutes on ubuntu, December 2026; the limit on macOS is 60)
        limit = 720.0
        start = time()
        finished = timedwait(() -> process_exited(proc), limit) == :ok
        if !finished
            kill(proc)
            timedwait(() -> process_exited(proc), 30.0) == :ok || kill(proc, 9)   # SIGKILL
        end
        ## Also put a time limit on reading the log, so that a leftover child process that keeps the pipe
        ## open does not hang the test
        text = timedwait(() -> istaskdone(log), 30.0) == :ok ? fetch(log) : "(could not read the whole log)"
        @test finished
        @test finished && success(proc)
        finished && success(proc) || print(text)
        for line in split(text, '\n')
            startswith(line, "ranks ") && println(line)
        end
        println("mpiexec -n ", n, ": ", finished ? "" : "stopped after ", round(Int, time() - start), " s (limit ", round(Int, limit), " s)")
        finished || break
    end
end
