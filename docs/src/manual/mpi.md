```@meta
CurrentModule = LatticeBoltzmann
```

# MPI

Loading [MPI.jl](https://github.com/JuliaParallel/MPI.jl) enables a package extension.
[`DistributedSimulation`](@ref) takes the same arguments as [`Simulation`](@ref), splits
the global lattice into rectangular blocks, and exchanges only the distributions that
cross a block face. The functions that define the setup are called with global indices.

```julia
# poiseuille_mpi.jl
using MPI, LatticeBoltzmann
MPI.Init()

nx, ny = 64, 18
sim = DistributedSimulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.1), force = (1e-5, 0),
                            solid = (i, j) -> j == 1 || j == ny)
step!(sim, 10_000)
u = gather(velocity, sim)   # the global array on rank 0, `nothing` on the other ranks
```

Run it with the `mpiexec` that MPI.jl provides (`MPI.mpiexec()`):

```
mpiexec -n 4 julia -t 1 --project poiseuille_mpi.jl
```

The distributed flow fields match those of a single `Simulation` bit for bit; the force
on a body (`wall_force`) is summed over the ranks and can differ by rounding errors.
Open boundaries, sponge layers, porosity, Smagorinsky, per-node body forces (given with
global indices) and interpolated bounce-back on signed-distance shapes are supported, on the CPU and
on GPU backends. Not supported yet: WALE, and triangle-mesh or CAD shapes.

## Heat transfer and scalars

[`ThermalFlow`](@ref) and [`ScalarField`](@ref) take a `DistributedSimulation` in place of a `Simulation`. The keywords
are the same; functions, selectors and arrays are given in global indices on every rank.

```julia
# cavity_mpi.jl: natural convection in a differentially heated cavity
using MPI, LatticeBoltzmann
MPI.Init()

H, Ra, Pr = 128, 1e6, 0.71
N = H + 2
ν = 0.1 * H * sqrt(Pr / Ra); κ = ν / Pr; gβ = Ra * ν * κ / H^3
sim = DistributedSimulation(D2Q9(), (N, N); T = Float64, collision = TRT(ν = ν),
                            solid = (i, j) -> i in (1, N) || j in (1, N),
                            force = (i, j) -> nothing)      # a per-node force, for the buoyancy
tf = ThermalFlow(sim; κ, Λ = 3 / 16, gravity = (0, -gβ), T_ref = 0.5,
                 boundaries = (((i, j) -> i == 1) => WallTemperature(1.0),
                               ((i, j) -> i == N) => WallTemperature(0.0)))
step!(tf, 100_000)
Nu = nusselt(tf, (i, j) -> i == 1; L = H, ΔT = 1)      # the same number on every rank
T = gather(temperature, tf)                            # the global array on rank 0
u = gather(velocity, tf.flow)
```

- Buoyancy, forced and mixed convection, all thermal boundary conditions, sources, `Pr_t` with [`Smagorinsky`](@ref),
  interpolated walls of signed-distance shapes (`shape`), and inputs in physical units (`ThermalFlow(sim, uc; …)`) work.
  So do conducting solids ([Conduction in solids](@ref)): `solids` of `ThermalFlow`, selected by functions of the global
  indices or `Bool` arrays of the global size, and `conducting` and `capacity` of `ScalarField`. A solid may lie across several blocks.
  Not supported (`ArgumentError`): names of CAD regions, mesh or CAD shapes, and closed bodies (shapes, meshes,
  CAD geometries) as selectors of `solids`, `boundaries` and the outputs; give `solid_mask(body, grid)` with the global `grid` instead.
- The flow, the temperature, and the value and node of [`maximum_temperature`](@ref) and [`minimum_temperature`](@ref)
  match a single process bit for bit. [`mean_temperature`](@ref), [`heat_flux`](@ref) and [`nusselt`](@ref) are sums over
  the ranks: the order of the additions changes, so they agree to rounding errors in double precision.
- All of these, and the setters such as `set_wall_value!(tf.field, …)`, are collective: call them on every rank.
- Each step exchanges the halos twice, once for the flow and once for the temperature. `D2Q5` and `D3Q7` send one number per node
  of a block face, against 3 for `D2Q9` and 5 for `D3Q19`.

## Multi-GPU

Give the GPU backend as for a `Simulation`, and let each rank pick its own device with
[`select_device!`](@ref) right after `MPI.Init()`, before anything is allocated on the device:

```julia
# channel_gpu.jl
using MPI, CUDA, LatticeBoltzmann
MPI.Init()
select_device!(CUDABackend())   # node-local rank r takes device r % ndevices + 1

dims = (512, 256, 256)
sim = DistributedSimulation(D3Q19(), dims; backend = CUDABackend(), collision = TRT(ν = 0.02),
                            solid = (i, j, k) -> k == 1 || k == dims[3], force = (1e-6, 0, 0))
step!(sim, 10_000)
u = gather(velocity, sim)
```

`select_device!` finds the rank of the process among those on the same node
(`MPI.Comm_split_type(comm, MPI.COMM_TYPE_SHARED, rank)`) and calls
`KernelAbstractions.device!`. With more ranks than GPUs on a node, ranks share devices.

### Halo path: GPU-aware MPI or host staging

Before each step the halo buffers (device arrays) go to the neighbouring ranks in one of two ways,
chosen with the `gpu_aware` keyword of `DistributedSimulation`:

| `gpu_aware` | Halo buffers |
|---|---|
| `:auto` (default) | passed directly if the MPI library supports the device (`MPI.has_cuda()` on `CUDABackend`, `MPI.has_rocm()` on `ROCBackend`), copied through the host otherwise; always direct on the CPU |
| `true` | passed directly to MPI. Needs a GPU-aware MPI library |
| `false` | copied device → host, sent from host buffers, copied back. Works with any MPI library |

The host buffers are allocated once, when the simulation is built. `sim.host_buffers` is
`nothing` on the direct path, and `show(sim)` says "halos staged through the host" otherwise.
Metal arrays are always staged (MPI.jl cannot pass them to MPI, so `gpu_aware = true` throws
an `ArgumentError` there).

The MPI library that MPI.jl installs by default (`MPICH_jll`) is not GPU-aware, so with it `:auto`
stages through the host. For the direct path, configure MPI.jl to use a system MPI built with CUDA
support (for example Open MPI with UCX and CUDA) with
[MPIPreferences.jl](https://juliaparallel.org/MPI.jl/stable/configuration/), once per environment:

```julia
using MPIPreferences
MPIPreferences.use_system_binary()   # finds libmpi and mpiexec on the PATH; writes LocalPreferences.toml
```

then restart Julia and check:

```julia
using MPI
MPI.Init()
MPI.identify_implementation()   # e.g. ("OpenMPI", v"5.0.6")
MPI.has_cuda()                  # true if the library reports CUDA support
```

`MPI.has_cuda()` can only query Open MPI; for other libraries set `JULIA_MPI_HAS_CUDA=true` if
you know they are CUDA-aware. With a system binary, launch with the matching `mpiexec` (or
`mpiexecjl`, which MPI.jl installs with `MPI.install_mpiexecjl()` and which always picks the
`mpiexec` of the configured library):

```
mpiexecjl -n 2 julia -t 1 --project channel_gpu.jl
```

If a CUDA-aware MPI fails with `cuIpcGetMemHandle` errors, set `JULIA_CUDA_MEMORY_POOL=none`
before starting Julia (the stream-ordered allocator of CUDA.jl does not work with the legacy CUDA
IPC that some MPI libraries use; see the known issues of MPI.jl). Open MPI refuses to run as root
unless `OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1` are set (as in many containers).

### Checks and weak scaling

`test/gpu/mpi.jl` checks, with several ranks on a GPU, that the decomposed run matches a single
`Simulation` on the same backend bit for bit, for both halo paths:

```
LBM_TEST_BACKEND=CUDA mpiexecjl -n 2 julia --project=<env> test/gpu/mpi.jl
```

`benchmark/mpi_weak_scaling.jl` keeps the block of each rank fixed (`--n` nodes along each axis),
checks a small case against a single domain, and prints the speed in MLUPS in total and per rank,
the halo path of each rank, and the time of the halo exchange alone (timed separately) relative to
a step. Compare the
per-rank MLUPS with the one of `-n 1` for the weak-scaling efficiency:

```
mpiexecjl -n 1 julia --project=<env> benchmark/mpi_weak_scaling.jl --backend=CUDA --lattice=D3Q19 --n=256
mpiexecjl -n 2 julia --project=<env> benchmark/mpi_weak_scaling.jl --backend=CUDA --lattice=D3Q19 --n=256
```

On two RTX 4090 (cloud GPU, PCIe without peer access) the efficiency of 2 ranks was 93 % for D2Q9
with 4096² per rank and 64–70 % for D3Q19 with 256³ per rank, where the halo exchange takes about a
third of a step. Staging through the host was faster than the direct path there, because the GPUs
cannot access each other's memory; see [Performance](@ref) and `benchmark/README.md` for the
numbers.

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["distributed.jl", "distributed_fields.jl"]
Private = false
```
