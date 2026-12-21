---
name: latticeboltzmann-quickstart
description: Introduction for writing a first flow simulation with LatticeBoltzmann.jl (lattice Boltzmann method, LBM). Building a Simulation, step!, velocity / density, write_vti, plots with Makie (fieldplot, animate!), lattice units (ν and τ, Re, Mach number), conversion from physical units (UnitConverter, to_lattice / to_physical), switching between CPU and GPU (Metal / CUDA), precision and 16-bit storage (storage = Float16, FP16S, FP16C). Use when writing a first lattice Boltzmann simulation with LatticeBoltzmann.jl.
metadata:
  compat: "LatticeBoltzmann 0.5"
---

# LatticeBoltzmann.jl quickstart

A lattice Boltzmann flow solver. The same kernels run in 2D and 3D, on the CPU and the GPU (KernelAbstractions).
This skill is for setting up a minimal simulation correctly. For choosing lattices, collision operators,
boundaries, shapes, scalar fields, heat transfer (`ThermalFlow`) and the adjoint, read `latticeboltzmann-simulation-setup`; for divergence
and results that are off, read `latticeboltzmann-troubleshooting`.

The docstrings (`?Simulation`) are the authority on the API. If this skill disagrees with them, follow the docstrings.
`notebooks/`, `benchmark/`, `docs/` and the numbered `scripts/NN_…` are in the package repository
(under `pkgdir(LatticeBoltzmann)` once installed, or hanafsky/LatticeBoltzmann.jl on GitHub).

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/hanafsky/LatticeBoltzmann.jl")   # not a registered package
```

Adding dependencies is the user's job. An agent should not change the environment; tell the user the command they need.

## Minimal example: Poiseuille flow between parallel plates

```julia
using LatticeBoltzmann

nx, ny = 4, 18
wall(i, j) = j == 1 || j == ny              # make the nodes at the top and bottom ends solid

sim = Simulation(D2Q9(), (nx, ny);
                 collision = TRT(ν = 0.1),  # collision operator (required)
                 force = (1e-5, 0),         # uniform body force
                 solid = wall)

step!(sim, 10_000)

u = velocity(sim)   # Array of size (nx, ny, 2). Solid nodes hold the wall velocity
ρ = density(sim)    # Array of size (nx, ny)
```

A version checked against the analytical solution is
`latticeboltzmann-simulation-setup/scripts/poiseuille_channel.jl`.

## `Simulation` in brief

`Simulation(lattice, dims; collision, kwargs...)`. Common keywords:

| Keyword | Default | Meaning |
|---|---|---|
| `collision` | required | `BGK(ν = …)`, `TRT(ν = …)` and so on. Can also be given by `τ = …` (`τ = 3ν + 1/2`). `τ ≤ 1/2` (`ν ≤ 0`) throws an `ArgumentError` |
| `T` | `Float32` | Precision of the simulation. Use `T = Float64` to compare with analytical solutions or to validate |
| `backend` | `CPU()` | `MetalBackend()`, `CUDABackend()` |
| `storage` | `T` | Format the distributions are stored in. With `T = Float32`, `Float16`, `FP16S` or `FP16C` store them in 16 bits (arithmetic stays Float32); see "Backends and precision" |
| `force` | zero | Body force. A tuple of length `D` is uniform; an array `(dims..., D)` or a function of the indices returning a tuple is per node. Change it between steps with `set_force!(sim, F)` |
| `solid` | none | Solid nodes. A `Bool` array, or a function that takes the indices `(i, j[, k])` and returns a `Bool` |
| `wall_velocity` | stationary | Velocity of the walls at solid nodes. A function that takes the indices and returns a velocity tuple |
| `velocity`, `density` | at rest, 1 | Initial fields. Functions that take the indices (`density` may also be a number) |
| `shape`, `grid` | none | Curved walls (SDF or mesh) and the map between their coordinates and the nodes |
| `brinkman` | none | Inverse permeability `α` of the porosity model (`0 ≤ α < 2`). Used for topology optimization |
| `velocity_bc`, `density_bc` | none | Open boundaries. Functions that return the value at a boundary node and `nothing` elsewhere |

- The domain ends are periodic. Non-periodic boundaries are made with solid nodes or open boundaries.
- A halfway bounce-back wall lies **halfway** between a solid node and a fluid node. The channel width in the example above is `ny - 2`.
- Arguments given as functions receive the indices (1-based integers). Use `Grid` when physical coordinates are needed.

## Getting results and output

- `velocity(sim)`, `density(sim)`: a host `Array` (also on the GPU). Right after construction they are the
  initial fields given; after `n` steps they are the fields at time `n`.
- `issolid(sim)`: a `Bool` array of the solid nodes.
- `wall_force(sim, body)`: the force on the body (lattice units). `body` is a `Bool` array or a function selecting the body's solid nodes.
  For a CAD geometry, `wall_force(sim, wall_links(sim, geom, grid, "cylinder"))` gives the force on the `wall` region of that name.
- `write_vti("out.vti", sim)`: a `.vti` file for ParaView. For a time series, call `write_vti` repeatedly
  and write the index with `write_pvd("out.pvd", files, times)`. Add scalar fields or other arrays with
  `fields = ("concentration" => field, "p" => p)`; `write_vti("out.vti", tf)` for a `ThermalFlow` adds the temperature.
- Plots in Julia (with `using CairoMakie` or `GLMakie`): `fieldplot(sim, :vorticity; coordinates = grid,
  outline = shape)` and videos with `animate!`; see [references/visualization.md](references/visualization.md).

```julia
files, times = String[], Int[]
for n in 1:10
    step!(sim, 1_000)
    push!(files, write_vti("out/step_$n.vti", sim))
    push!(times, sim.nsteps)
end
write_pvd("out/series.pvd", files, times)
```

## Thinking in lattice units

All inputs are in lattice units (node spacing 1, time step 1). Coming from physical units, match the dimensionless numbers.

1. Set the characteristic length `L` as a number of nodes (e.g. a cylinder diameter of 20 nodes).
2. Set the characteristic velocity `U` so that `|u| ≲ 0.1` (the speed of sound is `1/√3`, the Mach number `U√3`).
   The compressibility error is proportional to the square of the velocity (notebooks/07_cylinder_drag.md:
   each halving of the inflow velocity cut the change in the drag coefficient to about a quarter).
3. Kinematic viscosity from the Reynolds number: `ν = U L / Re`. The relaxation time is `τ = 3ν + 1/2`.
4. The closer `τ` is to 1/2 (the smaller `ν`), the less stable the simulation. Then refine the lattice to
   increase `L`, or change the collision operator (`latticeboltzmann-simulation-setup`).

Example: Re = 20, diameter `L = 10`, mean velocity `U = 0.04` → `ν = 0.02`, `τ = 0.56`.

### From physical units (`UnitConverter`)

`UnitConverter` does the steps above from SI inputs. Give the characteristic length, velocity,
kinematic viscosity, density and the cells per length, plus exactly one of `u_lattice` (or `Ma`;
acoustic scaling) and `τ` (diffusive scaling). It warns when `u_lattice > 0.1` or `τ < 0.51`.

```julia
# water past a 1 cm cylinder at 1 cm/s (Re = 100), 20 cells across the diameter
uc = UnitConverter(D2Q9(); L = 0.01, U = 0.01, ν = 1.0e-6, ρ = 1000.0, N = 20, u_lattice = 0.05)
uc.Δx, uc.Δt, uc.τ, uc.Re                         # 5e-4 m, 2.5e-3 s, 0.53, 100
sim = Simulation(D2Q9(), (400, 100); collision = TRT(ν = viscosity(uc)))
nsteps = round(Int, to_lattice(uc, :time, 10.0))  # steps for 10 s
u = to_physical(uc, :velocity, velocity(sim))     # m/s
p = to_physical(uc, :pressure, (density(sim) .- 1) ./ 3)   # gauge pressure, Pa
```

- `:force` converts `wall_force` (N in 3D, N per metre of depth in 2D); the `force` keyword of
  `Simulation` is a `:force_density` (N/m³). The other kinds are listed in `?to_physical`.
- `scalar_parameters(uc, κ)` gives the lattice `κ` of a `ScalarField` and `Pe`, `Sc`.
- Inputs are plain numbers in SI units. With Unitful.jl loaded they can carry units (`L = 1u"cm"`,
  `ν = 1u"mm^2/s"`), `to_lattice` takes quantities, and `to_physical(uc, :velocity, x, u"cm/s")` returns them.

## Backends and precision

```julia
using LatticeBoltzmann, Metal                    # for CUDA: using CUDA and CUDABackend()
sim = Simulation(D3Q19(), (128, 128, 128); collision = TRT(ν = 0.01), backend = MetalBackend())
```

- Use `Float32` (the default) on the GPU. Metal cannot handle Float64 (notebooks/01_d2q9_poiseuille.md).
- Metal.jl / CUDA.jl are not dependencies of LatticeBoltzmann. The user installs them in their environment.
- The CPU, Metal and CUDA have speed records (benchmark/README.md). Float32 D3Q19 128³ BGK: about 570 MLUPS on
  Apple M2 (Metal), 1070 on an RTX A2000 Laptop and 5990 on a rented RTX 4090 (cloud GPU), all at the memory bandwidth.
- `streaming = EsotericPull()` halves the memory for the distributions (constraints in `latticeboltzmann-simulation-setup`).

### 16-bit storage (`storage`)

With `T = Float32`, `storage = Float16`, `FP16S` or `FP16C` stores the distributions in 16 bits while the
arithmetic stays in Float32. It halves their memory and the memory traffic of `step!`, which limits GPUs:

```julia
sim = Simulation(D3Q19(), (256, 256, 256); collision = TRT(ν = 0.001), backend = CUDABackend(),
                 storage = FP16C)
storage_format(sim)   # FP16C (the default is T itself)
```

- **Use it** for bandwidth-bound unsteady flows driven by boundaries or initial conditions at the usual
  lattice velocities (vortex decay, wakes, transitional and turbulent flows). Faster than Float32 storage
  by 1.6–2.2× on a rented RTX 4090 (cloud GPU) and 1.1–1.6× on Apple M2 (Metal); the speed was measured
  on GPUs only. Drag changed by 0.3% or less and the velocity field by about 1e-3 (relative L2), below the
  discretization error. `FP16C` is the closest to Float32 storage; `Float16` and `FP16S` are faster than `FP16C` on
  the M2 and for D3Q19 `TwoGrid` on the RTX 4090.
- **Do not use it** for slow flows driven by a weak body force (Poiseuille: the per-step change falls below
  the 16-bit rounding step, and the error *grows* with resolution, up to 16–31% at 66 nodes across), for
  convergence to tight steady tolerances (rounding noise sets a floor), or with densities near 2
  (`FP16S` and `FP16C` reach only ±2). With `FP16C` a diverging run saturates instead of producing NaN.
- Refused (`ArgumentError`): `T = Float64`, the adjoint (and topology and shape optimization),
  `steady_state!`, `DistributedSimulation`, `TwoPhase`. Open boundaries, `shape`, moving walls, sponge
  layers, turbulence models, `EsotericPull` and `ScalarField` work as with Float32 storage.
- Validate as usual: compare a short run with Float32 storage (`storage` omitted) before relying on it.
  Records: "16-bit storage" in the GPU manual page, notebooks/62.

## Moving walls

```julia
U = 0.05
sim = Simulation(D2Q9(), (64, 64); collision = TRT(ν = 0.032),
                 solid = (i, j) -> i == 1 || i == 64 || j == 1 || j == 64,
                 wall_velocity = (i, j) -> j == 64 ? (U, 0) : nothing)   # lid-driven cavity
step!(sim, 20_000)
```

For walls that change in time, set them again between steps with `set_wall_velocity!(sim, f)`
(do not overwrite `sim.u` directly).
