# DistributedSimulation on a GPU backend with several MPI ranks (issue #45). Run by hand on a machine with a
# GPU (it does not run on CI):
#
#     mpiexecjl -n 2 julia --project=<env> test/gpu/mpi.jl
#
# The backend is chosen with `LBM_TEST_BACKEND` (`Metal` or `CUDA`; default Metal on macOS, CUDA elsewhere),
# as in test/gpu/runtests.jl. The environment needs LatticeBoltzmann, MPI and that package.
#
# Each rank selects its device with `select_device!`. The decomposed run must match, bit for bit, a single
# `Simulation` of the whole lattice run on rank 0 with the same backend (the kernels and the order of
# operations are the same). Both halo paths are checked: `gpu_aware = false` (device arrays copied through
# host buffers) and `gpu_aware = true` (device arrays passed to MPI; only with a GPU-aware MPI library,
# `MPI.has_cuda()` / `MPI.has_rocm()`), and `:auto` reports which one it picked. Exits with code 1 on a
# mismatch.

using MPI
using LatticeBoltzmann

const BACKEND_NAME = get(ENV, "LBM_TEST_BACKEND", Sys.isapple() ? "Metal" : "CUDA")
@eval using $(Symbol(BACKEND_NAME))
const GPU = getfield(@__MODULE__, Symbol(BACKEND_NAME, "Backend"))()

MPI.Init()
const comm = MPI.COMM_WORLD
const rank = MPI.Comm_rank(comm)
const nranks = MPI.Comm_size(comm)
const device = select_device!(GPU)

include(joinpath(@__DIR__, "..", "mpi", "cases.jl"))

# Whether this MPI library can take the device arrays directly
const DIRECT = BACKEND_NAME == "CUDA" ? MPI.has_cuda() : BACKEND_NAME == "AMDGPU" ? MPI.has_rocm() : false

function check(lat, streaming, gpu_aware, procs)
    D = spacedim(lat)
    dims = lat isa D2Q9 ? (40, 24) : (24, 16, 12)
    ## A channel along axis 1 with walls on the last axis, a body force and an obstacle
    wall = (I...) -> I[end] == 1 || I[end] == dims[end]
    obstacle = (I...) -> all(abs(I[e] - dims[e] ÷ 3) <= 2 for e in 1:D)
    kw = (; collision = TRT(ν = 0.05), streaming, T = Float32, backend = GPU,
          solid = (I...) -> wall(I...) || obstacle(I...), force = (1e-5, ntuple(_ -> 0, D - 1)...))
    dsim = DistributedSimulation(lat, dims; procs, gpu_aware, kw...)
    staged = dsim.host_buffers !== nothing
    ref = rank == 0 ? Simulation(lat, dims; kw...) : nothing
    ok = true
    for n in (3, 8)
        step!(dsim, n)
        u, ρ, f = gather(velocity, dsim), gather(density, dsim), gather(post_collision, dsim)
        rank == 0 || continue
        step!(ref, n)
        same = bit_equal(u, velocity(ref)) && bit_equal(ρ, density(ref)) &&
               bit_equal_fluid(f, post_collision(ref), issolid(ref))
        same || println("mismatch: ", nameof(typeof(lat)), " ", nameof(typeof(streaming)), " gpu_aware = ",
                        gpu_aware, " procs = ", procs, " step ", ref.nsteps, " max velocity difference ",
                        maximum(abs, u - velocity(ref)))
        ok &= same
    end
    ok = MPI.Bcast(ok, 0, comm)
    rank == 0 && println(rpad(string(nameof(typeof(lat)), " ", nameof(typeof(streaming))), 22),
                         " gpu_aware = ", rpad(repr(gpu_aware), 6), " procs = ", procs, ": ",
                         staged ? "host-staged" : "direct", ", ", ok ? "bit-identical" : "MISMATCH")
    return ok
end

let failed = 0, total = 0
    devices = MPI.Gather(device, comm)
    rank == 0 && println(BACKEND_NAME, ", ", nranks, " ranks, MPI library ", MPI.identify_implementation(),
                         ", GPU-aware: ", DIRECT, ", devices of the ranks: ", devices)
    for lat in (D2Q9(), D3Q19()), streaming in (TwoGrid(), EsotericPull())
        D = spacedim(lat)
        for procs in unique([Tuple(MPI.Dims_create(nranks, zeros(Int, D))), ntuple(d -> d == 1 ? nranks : 1, D)])
            for gpu_aware in (DIRECT ? (:auto, false, true) : (:auto, false))
                ok = check(lat, streaming, gpu_aware, procs)
                total += 1
                failed += !ok
            end
        end
    end
    rank == 0 && println("ranks ", nranks, ": ", total - failed, " of ", total, " combinations match bit for bit")
    MPI.Barrier(comm)
    exit(failed == 0 ? 0 : 1)
end
