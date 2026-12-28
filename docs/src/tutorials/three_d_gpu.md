```@meta
CurrentModule = LatticeBoltzmann
```

# Three dimensions and GPUs

Three-dimensional runs use the same code as two-dimensional ones: change the lattice to
`D3Q19()` (or `D3Q27()`), give three sizes, and return three-component tuples. They are much
more expensive, which is where GPUs help. This page validates a three-dimensional case on
the CPU and then moves a run to the GPU.

## Drag on an array of spheres

A sphere in a periodic cube, driven by a uniform body force, is the same as a simple cubic
array of spheres in slow (Stokes) flow. The force on each sphere is written as

```math
F = 6 \pi \mu a U K(\phi),
```

where ``a`` is the radius, ``U`` the velocity averaged over the whole cube, ``\phi`` the
volume fraction of the spheres, and ``K`` the correction to the Stokes drag of an isolated
sphere. Zick and Homsy (1982) computed ``K = 2.008, 2.810, 4.292, 7.442`` for
``\phi = 0.027, 0.064, 0.125, 0.216``. These values were checked against a reproduction of
their table (the Basilisk test suite) and an independent series expansion, not against the
paper itself; see `docs/references.md` in the repository.

The body force `g` acts on the fluid only. The flow is the same as when it is driven by a
mean pressure gradient `g`, and the force on the sphere is then ``g L^3``, so
``K = g L^3 / (6\pi \nu a U)`` in lattice units (with ``\rho = 1``):

```@example spheres
using LatticeBoltzmann
using Printf

function sphere_array(L, φ; interpolated = true, ν = 1 / 6)
    a = L * cbrt(3φ / (4π))                        # radius for the volume fraction φ
    g = 1e-6 * ν / a                               # small force: Re ≪ 1
    sim = Simulation(D3Q19(), (L, L, L); collision = TRT(ν = ν), T = Float64,
                     force = (g, 0, 0), interpolated,
                     shape = Sphere(L / 2 .+ (0.3, 0.2, 0.4), a))   # off the grid points
    U = 0.0
    while sim.nsteps < 50_000                      # run until U stops changing
        step!(sim, 500)
        Unew = sum(view(velocity(sim), :, :, :, 1)) / L^3
        converged = abs(Unew - U) < 1e-7 * abs(Unew)
        U = Unew
        converged && return (; K = g * L^3 / (6π * ν * a * U), nsteps = sim.nsteps)
    end
    error("not converged after $(sim.nsteps) steps")
end

for interpolated in (false, true)
    r = sphere_array(16, 0.125; interpolated)
    @printf("L = 16, %-12s  K = %.4f  (reference 4.292, error %+.2f%%, %d steps)\n",
            interpolated ? "interpolated" : "halfway", r.K, 100 * (r.K / 4.292 - 1), r.nsteps)
end
```

With `interpolated = false` the sphere is made of solid nodes, a staircase; with the
default `interpolated = true` the wall sits at the true distance from each node. Both are
within a few percent on this coarse grid (the sphere is about 10 cells across). The
difference shows when the grid is refined (`scripts/31_tutorial_figures.jl`):

| ``\phi`` | reference ``K`` | `L` | halfway | interpolated |
|---|---|---|---|---|
| 0.027 | 2.008 | 16 | 1.9829 (−1.25 %) | 1.9166 (−4.55 %) |
| | | 32 | 2.0255 (+0.87 %) | 1.9858 (−1.11 %) |
| 0.064 | 2.810 | 16 | 2.8606 (+1.80 %) | 2.7228 (−3.10 %) |
| | | 32 | 2.8522 (+1.50 %) | 2.7880 (−0.78 %) |
| 0.125 | 4.292 | 16 | 4.3665 (+1.74 %) | 4.1665 (−2.92 %) |
| | | 24 | 4.3987 (+2.49 %) | 4.2422 (−1.16 %) |
| | | 32 | 4.3725 (+1.87 %) | 4.2591 (−0.77 %) |
| | | 48 | 4.3572 (+1.52 %) | 4.2777 (−0.33 %) |
| 0.216 | 7.442 | 16 | 7.5593 (+1.58 %) | 7.1909 (−3.37 %) |
| | | 32 | 7.6170 (+2.35 %) | 7.3823 (−0.80 %) |

![Error of K against the grid size, φ = 0.125](../assets/tutorials/sphere_convergence.svg)

The error of interpolated bounce-back falls roughly with the square of the grid spacing,
while the error of the staircase stays between 1.5 and 2.5 % for this volume fraction and
does not decrease steadily over the grids tested.

## Moving the computation to a GPU

The kernels are written with KernelAbstractions.jl, so the only change is the `backend`
keyword. Load the GPU package and pass its backend:

```julia
using LatticeBoltzmann, Metal          # Apple GPUs
backend = MetalBackend()
# using CUDA; backend = CUDABackend()  # NVIDIA GPUs
```

Then build the simulation as before, for example the channel of
[From build123d to a flow simulation](@ref) on a finer grid:

```julia
dir = joinpath(pkgdir(LatticeBoltzmann), "test", "data", "channel_cylinder")
geom = read_geometry(dir)
h = 0.005
grid = Grid(geom; spacing = h)
inlet, outlet = region_nodes(geom, grid, "inlet"), region_nodes(geom, grid, "outlet")
ū, D = 0.04, 0.1 / h
sim = Simulation(D3Q19(), size(grid); collision = TRT(ν = ū * D / 20),
                 backend = backend, T = Float32,
                 shape = geom, grid = grid,
                 velocity = (I...) -> (ū, 0, 0),
                 velocity_bc = (I...) -> inlet[I...] ? (ū, 0, 0) : nothing,
                 density_bc = (I...) -> outlet[I...] ? 1 : nothing)
step!(sim, 44_200)
```

What changes and what does not:

- **Precision.** Metal does not support `Float64`; keep the default `T = Float32` on GPUs.
  `Float32` is also much faster on most consumer GPUs. The distributions are stored as
  deviations from their equilibrium weights, so single precision is usually sufficient;
  compare with a `Float64` run on the CPU at a smaller size if in doubt.
- **Set-up runs on the CPU.** The functions you pass (`solid`, `velocity_bc`, the shape, …)
  are evaluated on the host when the simulation is built, and the arrays are then copied
  to the device. They can be ordinary Julia functions.
- **Results come back as `Array`s.** [`velocity`](@ref), [`density`](@ref),
  [`wall_force`](@ref) and [`write_vti`](@ref) copy the fields from the device to the host
  every time they are called. Call them every few hundred steps, not every step, and advance
  with `step!(sim, n)`.
- **Everything else is the same:** boundaries, `shape`, sponge layers and the collision
  operators all run on the GPU.

The finest runs of the table in [From build123d to a flow simulation](@ref) (`h = 0.005`,
1.6 million nodes) were run exactly like this, on the GPU of an Apple M2.

The tested GPU backend is Metal. CUDA has been benchmarked by a user on an NVIDIA RTX A2000
laptop GPU (about 1070 MLUPS for D3Q19 with BGK in single precision on a periodic 120³ box,
against 66 on the 8-thread CPU of the same machine, and about 140 in double precision, which
this GPU computes slowly); the numbers are in `benchmark/README.md`, and the GPU test suite in
`test/gpu/` can be run with either backend. See also
[GPU backends](@ref).

## Larger problems

A D3Q19 simulation in single precision with the default `TwoGrid()` streaming needs about
`2 × 19 × 4 = 152` bytes per node for the distributions, plus the macroscopic fields; a 256³
grid needs about 2.6 GB for the distributions alone. `streaming = EsotericPull()` halves the
memory used by the distributions; it cannot be combined with interpolated bounce-back,
and `wall_force` does not work with it. For
problems that do not fit in the memory of one machine, the domain can be split across MPI
ranks, on CPUs or with one GPU per rank; mesh and CAD shapes are not supported there yet. See [MPI](@ref).
