# Distributed runs (MPI, `DistributedSimulation`)

The global lattice is split into rectangular blocks, which several processes (MPI ranks) advance. Each rank holds a `Simulation` for its
block plus one halo layer. Before each step, it exchanges with the neighbouring ranks only the distributions that cross a face.
The result **matches bit for bit** a simulation that advances the whole lattice as one `Simulation` (for both `TwoGrid()` and
`EsotericPull()`; notebooks/21 records checks with 2, 3, 4 and 8 ranks).

## Enabling it

MPI.jl is not a dependency of LatticeBoltzmann (it is a weak dependency). Ask the user to install MPI.jl in their environment.
`using MPI` then enables the package extension LatticeBoltzmannMPIExt. Check that it is loaded with
`Base.get_extension(LatticeBoltzmann, :LatticeBoltzmannMPIExt) !== nothing`.

## Construction

The arguments are almost the same as for `Simulation`. The functions given to `solid`, `velocity`, `density`, `wall_velocity`, `sponge`, `velocity_bc`,
`density_bc` and `brinkman` are called with **global indices**. If you give arrays, pass arrays of the global dims to every
rank. Pass `shape` and `grid` for the whole domain as they are (`grid` is a `Grid` with `dims` nodes; if omitted, `Grid(dims)`).
The coordinates of the nodes in a local window are computed from their coordinates in the global lattice (the same values as in a single domain, whatever the origin and spacing).

```julia
# channel_mpi.jl
using MPI, LatticeBoltzmann
MPI.Init()

nx, ny = 256, 64
wall(i, j) = j == 1 || j == ny
dsim = DistributedSimulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.05), force = (1e-6, 0),
                             solid = wall, T = Float32)
step!(dsim, 1000)                 # call the same number of times on every rank
u = gather(velocity, dsim)        # the global array on rank 0, nothing on the other ranks
```

Launch it with the `mpiexec` that MPI.jl provides. Use the command that `MPI.mpiexec()` returns inside Julia
(it also carries environment variables such as the library search path). Use one thread per rank:

```julia
using MPI
run(`$(MPI.mpiexec()) -n 4 $(Base.julia_cmd()) -t 1 --project channel_mpi.jl`)
```

Main keyword arguments:

| Argument | Meaning |
|---|---|
| `comm` | Default `MPI.COMM_WORLD` (after `using MPI`). `LocalExchange()` exchanges within one process |
| `procs` | Tuple of the number of blocks along each axis. Default from `MPI.Dims_create`. The product must equal the number of ranks |
| `halo` | `:split` (default; only the split axes) or `:all` (all axes; an axis with 1 block exchanges with itself) |
| `gpu_aware` | `:auto` (default), `true` or `false`: how the halo buffers of a GPU backend reach MPI ("GPUs" below) |

`T`, `backend`, `streaming`, `force`, `nonequilibrium` and `interpolated` are the same as for `Simulation`.

An example with open boundaries and a shape (the Schäfer-Turek 2D-1 case of scripts/07, distributed; the single-domain version is in notebooks/23):

```julia
using MPI, LatticeBoltzmann
MPI.Init()
N = 10; H = 41; nx, ny = 22N + 1, H + 2; umax = 0.06
wall(i, j) = j == 1 || j == ny
prof(j) = 4umax * (j - 1.5) * (H - (j - 1.5)) / H^2
dsim = DistributedSimulation(D2Q9(), (nx, ny); collision = TRT(ν = 2umax / 3 * N / 20), T = Float64,
                             grid = Grid((nx, ny); origin = (-0.5, -1.0)), shape = Sphere((2.0N, 2.0N), N / 2),
                             solid = wall, velocity = (i, j) -> (wall(i, j) ? 0.0 : prof(j), 0.0),
                             velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (prof(j), 0.0) : nothing,
                             density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing)
step!(dsim, 10_000)
F = wall_force(dsim, (i, j) -> 14 <= i <= 28 && !wall(i, j))   # call on every rank; every rank gets the same value
```

## Getting the results

- `gather(velocity, dsim)`, `gather(density, dsim)`, `gather(issolid, dsim)`: collect the global array on rank 0 (`root`).
  Call them on every rank. If the total number of elements exceeds the MPI limit (`typemax(Cint)`, about 2.1 billion),
  they throw an `ArgumentError`.
- `local_field(velocity, dsim)`: only the interior of this rank (without the halo). Its range in global indices is
  `lo` and `n` of `dsim.decomposition`. For large simulations, use this to write the output rank by rank.
- `set_wall_velocity!(dsim, f)`: replace the wall velocity (`f` is called with global indices). Call it on every rank.
- `set_force!(dsim, F)`: replace the body force. A per-node force (at construction or here) is a function of
  the global indices or an array of the global shape `(dims..., D)`. Call it on every rank.
- `set_inverse_permeability!(dsim, α)`: replace the inverse permeability (a number, a function of the global indices, or an array of the global dims).
  Call it on every rank. If any value is out of range, no rank changes anything and an exception is thrown.
- `wall_force(dsim, body)`: the force on the body. `body` is a `Bool` array of the global dims or a function of the global indices.
  Call it on every rank; every rank receives the same value (the sums over the interior fluid nodes of each rank are added with MPI Allreduce).
  The order of summation changes, so it differs from the single-domain value by rounding error only (relative difference of about 1e-15 in double precision; notebooks/23).
  It exchanges the halo first, so calling it does not change the result of the next `step!`. As in a single domain, it is only available
  with `TwoGrid()` and stationary walls.

## Scalars and heat transfer

`ScalarField(dsim; κ, …)`, `ThermalFlow(dsim; κ, …)`, `ThermalFlow(dsim, field; …)` and `ThermalFlow(dsim, uc; …)` take the keywords
of the single-process forms; functions, selectors and arrays are in global indices, given on every rank. They return a
`DistributedScalarField` and a `DistributedThermalFlow`.

```julia
wall(i, j) = i in (1, 130) || j in (1, 130)
dsim = DistributedSimulation(D2Q9(), (130, 130); T = Float64, collision = TRT(ν = 0.02), solid = wall,
                             force = (i, j) -> nothing)       # per-node force: needed for buoyancy
tf = ThermalFlow(dsim; κ = 0.028, Λ = 3 / 16, gravity = (0, -1e-5), T_ref = 0.5,
                 boundaries = (((i, j) -> i == 1) => WallTemperature(1.0), ((i, j) -> i == 130) => WallTemperature(0.0)))
step!(tf, 1000)
Nu = nusselt(tf, (i, j) -> i == 1; L = 128, ΔT = 1)            # the same on every rank
hot = maximum_temperature(tf)                                   # hot.index is the global node
T = gather(temperature, tf); u = gather(velocity, tf.flow)      # global arrays on rank 0
set_wall_value!(tf.field, (i, j) -> i == 1 ? 1.1 : i == 130 ? 0.0 : nothing)
```

- Every call above is collective: call it on every rank, also the outputs. An input that is wrong on one rank throws on all.
- `temperature(tf)` throws; use `gather(temperature, tf)` or `local_field(temperature, tf)`. For a scalar: `gather(scalar, field)`,
  `gather(boundary_flux, field)`, and `step!(dsim); step!(field, dsim)`.
- Fields and extreme temperatures match a single process bit for bit. `mean_temperature`, `heat_flux`, `nusselt` are sums over the
  ranks and differ by rounding errors (compare with a tolerance).
- Conducting solids work: `solids = ((i, j) -> …) => SolidMaterial(…)` in global indices, also across blocks (`conducting`, `capacity` of `ScalarField`).
- `Pr_t = …` works with `Smagorinsky`. `shape` (interpolated walls of the temperature) must be a signed-distance shape.

## Checking without MPI

With `comm = LocalExchange()` and `halo = :all`, the whole lattice stays one block, and the periodic wrap-around is replaced by a halo
exchange (an exchange with itself). This runs without MPI, and `gather` returns the global array.
For a new setup, first compare this with a single domain to check that the decomposition works (scripts/distributed_local_exchange.jl).

## Supported and not supported

Supported: `TwoGrid()` and `EsotericPull()`, stationary and moving walls (halfway bounce-back), a uniform `force` and a per-node `force` (global indices),
`sponge`, open boundaries (`velocity_bc` / `density_bc`), `brinkman`, SDF shapes (`Sphere`, `Box`, `Cylinder`
and others, and their combinations) with interpolated bounce-back, `wall_force`, `BGK`, `TRT`, `Regularized`, `RecursiveRegularized`,
`CentralMoment`, `Cumulant`, `Smagorinsky`, the CPU and GPU backends. All fields match a single domain bit for bit (2D and 3D,
whether the split axis is normal or parallel to the open boundary; notebooks/23 records checks with 2–4 ranks).

The placement constraints for open boundaries (a well-defined normal, no fluid outside, a body force only per node) are the same as in a
single domain. A violation throws an `ArgumentError` on the rank that holds that node in its interior, and an exception on all ranks.
The node indices in the message are indices in that rank's window (including the halo). The stability-limit warning for open boundaries
is decided by each rank from its own interior nodes only (so it can appear less often than in a single domain).

These throw an `ArgumentError`:

- `WALE` (it needs an exchange of the velocities of neighbouring nodes)
- Mesh and CAD shapes (`TriangleMesh`, `read_geometry`; the voxelization cannot be built window by window)
- In `ThermalFlow`: names of CAD regions as selectors, `geometry`, mesh and CAD shapes, and closed bodies (shape, mesh, `CADGeometry`) as selectors of `solids`, `boundaries` and the outputs (a function of the global indices or a global `Bool` array such as `solid_mask(body, grid)` works). `PoissonSolver` and `NernstPlanckPoisson`
- 16-bit storage (`storage`), and any other argument not listed above (the message is "does not support the arguments …")
- `gpu_aware` other than `:auto`, `true` or `false`, and `gpu_aware = true` on Metal (Metal arrays are always staged)

## GPUs

Give `backend = CUDABackend()` (or another GPU backend) as for a `Simulation`, and call `select_device!(backend)` on every rank
right after `MPI.Init()` so that each rank uses the GPU of its node-local rank. The halo buffers are device arrays; `gpu_aware`
decides how they reach MPI: `:auto` (default) passes them directly when `MPI.has_cuda()` (CUDA) or `MPI.has_rocm()` (AMDGPU) is
true and copies them through host buffers otherwise (always on Metal); `true` forces the direct path (needs a GPU-aware MPI,
configured with `MPIPreferences.use_system_binary()`); `false` forces the copy. `dsim.host_buffers === nothing` means direct.
The results match a single-domain run on the same backend bit for bit on both paths. See "Multi-GPU" in the MPI manual page and
`benchmark/mpi_weak_scaling.jl`.

```julia
using MPI, CUDA, LatticeBoltzmann
MPI.Init()
select_device!(CUDABackend())     # node-local rank r takes device r % ndevices + 1; before any device allocation
dims = (512, 256, 256)
dsim = DistributedSimulation(D3Q19(), dims; backend = CUDABackend(), collision = TRT(ν = 0.02),
                             solid = (i, j, k) -> k == 1 || k == dims[3], force = (1e-6, 0, 0))
step!(dsim, 10_000)
```

- The MPI that MPI.jl installs by default (MPICH, from MPICH_jll) is not GPU-aware, so `:auto` stages through the host. For the
  direct path the user configures a system MPI built with CUDA (`MPIPreferences.use_system_binary()`, then restart Julia
  and check `MPI.has_cuda()`), and launches with the matching `mpiexec` (or `mpiexecjl`). If a CUDA-aware MPI fails with
  `cuIpcGetMemHandle`, set `JULIA_CUDA_MEMORY_POOL=none` before starting Julia.
- Weak scaling on two RTX 4090 (rented cloud GPUs, PCIe without peer access; Float32, TRT, `TwoGrid`; benchmark/README.md):
  2 ranks reached 93.7% (host-staged) / 92.4% (direct) of twice the 1-rank speed for D2Q9 with 4096² per rank, and 70.4% /
  63.8% for D3Q19 with 256³ per rank, where the halo exchange took about 30–35% of a step (it does not overlap with the
  collision). Without peer access, host staging was faster than the GPU-aware path; with NVLink or PCIe peer access the
  direct path is expected to win (not measured).

## Rough speed

CPU records on an Apple M2, one thread per rank, Float32, TRT, with a fixed global lattice and a varying number of ranks (notebooks/21).
These are rough numbers under load, with other computations running on the same machine (load average 7–8); the range over two measurements:

| Lattice | 1 rank | 2 ranks | 4 ranks |
|---|---|---|---|
| D2Q9 1024² | 58–70 MLUPS | 112–154 | 169–178 |
| D3Q19 128³ | 25–26 MLUPS | 19 | 34 |

The halo exchange takes 2–11% of a step with 2 ranks and 15–26% with 4 ranks. D3Q19 with 2 ranks was
slower than with 1 rank (the cause has not been isolated). The halo layers are also computed, so the fewer nodes per rank
(the thinner the blocks), the more work is wasted.
