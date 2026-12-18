# Weak scaling of `DistributedSimulation` over several GPUs (or CPU processes) with MPI (issue #45).
#
# Every rank holds a block of the same size (`--n` nodes along each axis), so the global lattice grows with
# the number of ranks. Each rank selects its own GPU with `select_device!`. Before timing, a small case is
# checked bit for bit against a single-domain `Simulation` on rank 0 (same backend). Then the large case
# runs and the speed is printed in MLUPS (million lattice updates per second), in total and per rank,
# together with the time of the halo exchange alone (`exchange_halos!`, timed separately) relative to a step.
#
#     mpiexecjl -n 2 julia --project=<env> benchmark/mpi_weak_scaling.jl --backend=CUDA --lattice=D3Q19 --n=256
#
# Run it with `-n 1` as well: the per-rank MLUPS of n ranks divided by that of one rank is the weak-scaling
# efficiency. The environment needs LatticeBoltzmann, MPI and the GPU package (CUDA, Metal or AMDGPU). For
# the direct path on CUDA, MPI.jl must use a CUDA-aware system MPI (see "Multi-GPU" in the MPI manual page);
# if it fails with `cuIpcGetMemHandle` errors, set `JULIA_CUDA_MEMORY_POOL=none`.
#
# Options (`--name=value`):
#
# | Option | Default | Meaning |
# |---|---|---|
# | `--backend` | `CUDA` (`Metal` on macOS) | `CPU`, `CUDA`, `Metal` or `AMDGPU` |
# | `--lattice` | `D3Q19` | `D3Q19` or `D2Q9` |
# | `--n` | 256 (D3Q19), 4096 (D2Q9); 64 / 512 on the CPU | nodes per rank along each axis |
# | `--steps` | 200 | timed steps |
# | `--streaming` | `TwoGrid` | `TwoGrid` or `EsotericPull` |
# | `--gpu-aware` | `auto` | `auto`, `true` or `false` (the `gpu_aware` keyword of `DistributedSimulation`) |
# | `--procs` | from `MPI.Dims_create` | blocks along each axis, e.g. `2,1,1` |
# | `--check` | `true` | run the bit-for-bit check against a single domain first |

using MPI
using LatticeBoltzmann
using Printf

const OPTIONS = let d = Dict{String,String}()
    for a in ARGS
        m = match(r"^--([a-z-]+)=(.*)$", a)
        m === nothing && error("unknown argument $a; use --name=value")
        d[m[1]] = m[2]
    end
    d
end
option(name, default) = get(OPTIONS, name, default)
unknown = setdiff(keys(OPTIONS), ["backend", "lattice", "n", "steps", "streaming", "gpu-aware", "procs", "check"])
isempty(unknown) || error("unknown options: ", join(unknown, ", "))

const BACKEND_NAME = option("backend", Sys.isapple() ? "Metal" : "CUDA")
BACKEND_NAME in ("CPU", "CUDA", "Metal", "AMDGPU") || error("unknown backend $BACKEND_NAME")
BACKEND_NAME == "CPU" || @eval using $(Symbol(BACKEND_NAME))
const BACKEND = BACKEND_NAME == "CPU" ? CPU() :
                getfield(@__MODULE__, Symbol(BACKEND_NAME == "AMDGPU" ? "ROC" : BACKEND_NAME, "Backend"))()

MPI.Init()
const comm = MPI.COMM_WORLD
const rank = MPI.Comm_rank(comm)
const nranks = MPI.Comm_size(comm)
# Before any array is created on the device
const DEVICE = select_device!(BACKEND)

option("lattice", "D3Q19") in ("D3Q19", "D2Q9") || error("unknown lattice $(OPTIONS["lattice"])")
option("streaming", "TwoGrid") in ("TwoGrid", "EsotericPull") || error("unknown streaming $(OPTIONS["streaming"])")
const LATTICE = option("lattice", "D3Q19") == "D2Q9" ? D2Q9() : D3Q19()
const D = spacedim(LATTICE)
const N = parse(Int, option("n", string(BACKEND isa CPU ? (D == 3 ? 64 : 512) : (D == 3 ? 256 : 4096))))
const STEPS = parse(Int, option("steps", "200"))
const STREAMING = option("streaming", "TwoGrid") == "EsotericPull" ? EsotericPull() : TwoGrid()
const GPU_AWARE = let g = option("gpu-aware", "auto")
    g == "auto" ? :auto : parse(Bool, g)
end
const PROCS = haskey(OPTIONS, "procs") ? Tuple(parse.(Int, split(OPTIONS["procs"], ","))) :
              Tuple(MPI.Dims_create(nranks, zeros(Int, D)))
length(PROCS) == D && prod(PROCS) == nranks || error("--procs=$(join(PROCS, ",")) does not fit $nranks ranks in $D D")

# A channel along axis 1: walls at both ends of the last axis (global indices), a body force along axis 1
function setup(dims; obstacle = false)
    wall(I) = I[end] == 1 || I[end] == dims[end]
    block(I) = obstacle && all(abs(I[e] - dims[e] ÷ 3) <= 2 for e in 1:D)
    return (; collision = TRT(ν = 0.05), streaming = STREAMING, T = Float32, backend = BACKEND,
            solid = (I...) -> wall(I) || block(I), force = (1e-6, ntuple(_ -> 0, D - 1)...))
end

# Bit-for-bit check of a small case (with an obstacle) against one `Simulation` of the whole lattice on rank 0
function check()
    dims = PROCS .* (D == 3 ? 12 : 24)
    kw = setup(dims; obstacle = true)
    dsim = DistributedSimulation(LATTICE, dims; procs = PROCS, gpu_aware = GPU_AWARE, kw...)
    step!(dsim, 21)
    u, ρ = gather(velocity, dsim), gather(density, dsim)
    ok = true
    if rank == 0
        ref = step!(Simulation(LATTICE, dims; kw...), 21)
        ok = isequal(u, velocity(ref)) && isequal(ρ, density(ref))
    end
    return MPI.Bcast(ok, 0, comm), dims
end

synchronize() = LatticeBoltzmann.KA.synchronize(BACKEND)

# Seconds per call of `f()` over `n` calls: the slowest rank
function timed(f, n)
    synchronize()
    MPI.Barrier(comm)
    t0 = MPI.Wtime()
    for _ in 1:n
        f()
    end
    synchronize()
    return MPI.Allreduce(MPI.Wtime() - t0, max, comm) / n
end

function main()
    if rank == 0
        println("LatticeBoltzmann weak scaling: ", BACKEND_NAME, ", ", nameof(typeof(LATTICE)), ", ",
                nameof(typeof(STREAMING)), ", Float32, ", nranks, " ranks, procs = ", PROCS)
        println("MPI library: ", join(MPI.identify_implementation(), " "), " (MPIPreferences binary: ",
                MPI.MPIPreferences.binary, "), MPI.has_cuda() = ", MPI.has_cuda(), ", MPI.has_rocm() = ",
                MPI.has_rocm())
    end
    ok, checked = true, parse(Bool, option("check", "true"))
    if checked
        ok, cdims = check()
        rank == 0 && println("check (", join(cdims, "×"), ", 21 steps): ",
                             ok ? "bit-identical to a single-domain run" : "MISMATCH with the single-domain run")
    end
    dims = PROCS .* N
    dsim = DistributedSimulation(LATTICE, dims; procs = PROCS, gpu_aware = GPU_AWARE, setup(dims)...)
    path = all(==(0), dsim.decomposition.halo) ? "none (one block)" :
           dsim.host_buffers === nothing ? "direct" : "host-staged"
    info = MPI.gather((rank, gethostname(), DEVICE, path, dsim.decomposition.n), comm)
    if rank == 0
        for (r, host, dev, p, n) in info
            println("rank ", r, " on ", host, ": device ", dev, ", halo path ", p, ", block ", join(n, "×"))
        end
    end
    step!(dsim, 10)   # warm-up (compilation)
    tstep = timed(() -> step!(dsim, 1), STEPS)
    texchange = timed(() -> LatticeBoltzmann.exchange_halos!(dsim), max(STEPS ÷ 4, 10))
    mlups = prod(dims) / tstep / 1e6
    if rank == 0
        @printf("global %s, %s nodes per rank, %d steps: %.2f ms per step, %.1f MLUPS total, %.1f MLUPS per rank, halo exchange alone (timed separately) %.1f %% of a step\n",
                join(dims, "×"), join(ntuple(_ -> N, D), "×"), STEPS, 1e3tstep, mlups, mlups / nranks,
                100texchange / tstep)
        println("RESULT backend=", BACKEND_NAME, " lattice=", nameof(typeof(LATTICE)), " ranks=", nranks,
                " n=", N, " path=", replace(path, " " => "_"), " mlups=", round(mlups; digits = 1), " mlups_per_rank=",
                round(mlups / nranks; digits = 1), " halo_share=", round(texchange / tstep; digits = 3),
                " check=", checked ? ok : "skipped")
    end
    return ok
end

ok = main()
MPI.Barrier(comm)
exit(ok ? 0 : 1)
