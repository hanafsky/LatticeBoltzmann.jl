# LatticeBoltzmann.jl

[日本語版はこちら (Japanese)](README.ja.md)

[![CI](https://github.com/hanafsky/LatticeBoltzmann.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/hanafsky/LatticeBoltzmann.jl/actions/workflows/CI.yml)
[![Documentation](https://github.com/hanafsky/LatticeBoltzmann.jl/actions/workflows/Documentation.yml/badge.svg)](https://github.com/hanafsky/LatticeBoltzmann.jl/actions/workflows/Documentation.yml)
[![Docs: stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://hanafsky.com/LatticeBoltzmann.jl/stable/)
[![Docs: dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://hanafsky.com/LatticeBoltzmann.jl/dev/)

A lattice Boltzmann (LBM) solver for fluid flow in Julia. The same
[KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl) kernels run in two and
three dimensions, on the CPU and on GPUs.

> [!NOTE]
> **Maintenance mode.** LatticeBoltzmann.jl is feature-complete for its stated scope: a registered
> lattice Boltzmann solver that is usable in practice, with the features listed below. It is now in
> maintenance mode: bug reports and pull requests are welcome and will be looked at, but no new large
> features are planned, and responses may be slow. See the [changelog](CHANGELOG.md) for what has
> changed and the [issues](https://github.com/hanafsky/LatticeBoltzmann.jl/issues) to report a problem.

<p align="center">
  <img src="docs/src/assets/gallery/wake.webp" width="100%"
       alt="Vorticity behind a circular cylinder at Re = 100, computed with LatticeBoltzmann.jl">
</p>

| ![Taylor–Green vortex](docs/src/assets/gallery/tgv.jpg) | ![Two merging droplets](docs/src/assets/gallery/drop.jpg) | ![Topology optimization of a double pipe](docs/src/assets/gallery/topology.jpg) |
|:---:|:---:|:---:|
| Taylor–Green vortex, D3Q27, Re = 1600, 96³ on Metal | Two droplets merging by surface tension (`TwoPhase`, D3Q19, 96³) | Topology optimization of a double pipe for low pressure loss (D2Q9, 90×60) |

Top: vortex shedding behind a cylinder (D2Q9, Re = 100, TRT). The fields were computed with this
package and rendered with the scripts in [`demo/`](demo/).

> [!NOTE]
> Version 0.2 is a complete rewrite. The legacy implementation is kept at tag
> [`v0.1.0`](https://github.com/hanafsky/LatticeBoltzmann.jl/tree/v0.1.0). The API may still change
> between 0.x releases.

## Features

**Lattices and collision**

- Lattices D2Q9, D3Q19 and D3Q27 for the flow; D2Q5 and D3Q7 for scalars.
- Collision operators `BGK`, `TRT`, `Regularized`, `RecursiveRegularized`, `CentralMoment`
  (cascaded) and `Cumulant`. `CentralMoment` and `Cumulant` work on D2Q9 and D3Q27 and stay stable at
  low viscosity where BGK diverges.
- Eddy-viscosity models `Smagorinsky(op)` and `WALE(op)`, which wrap any of the six operators.
- `LearnedCumulant`: the higher-order relaxation rates of the D2Q9 cumulant operator set by a small
  per-node network that reads Lux.jl parameters, trainable through the discrete adjoint.
- Body force (Guo forcing), uniform or per node, and changeable between steps (`set_force!`).
- Two streaming schemes: `TwoGrid()` (two arrays, the default) and `EsotericPull()` (one array
  updated in place, half the memory).
- `Float32` by default, `Float64` on request. The distributions are stored as deviations from the
  lattice weights, which reduces round-off in single precision.

**Boundaries and geometry**

- Periodic edges by default. Walls are solid nodes with halfway bounce-back, and they can move
  (`wall_velocity`, `set_wall_velocity!`).
- Curved walls at their true position by interpolated (linear Bouzidi) bounce-back. For permeabilities
  (slow flow with `TRT`), `wall_interpolation = CentralInterpolation()` removes the dependence of these walls on the
  viscosity in lattice units.
- Open boundaries: velocity inlets (`velocity_bc`) and density/pressure outlets (`density_bc`),
  changeable between steps for pulsating flow or a ramped start (`set_velocity_bc!`, `set_density_bc!`).
  Sponge layers (`sponge`, `sponge_layer`) stabilize outflows when the relaxation time is close to 1/2,
  and `outflow = AveragedOutflow()` or `ExtrapolatedOutflow()` removes the growth of the outflow mode
  at low relaxation times. `outflow = AbsorbingOutflow()` lets pressure waves leave.
- Local grid refinement around a body (`RefinedSimulation`): nested boxes, each with half the spacing and time step, on the
  CPU and the GPU, with `RecursiveRegularized`.
- Velocity openings as sets of links (`openings`, `VelocityOpening`) for inclined inlets and openings
  that cover only part of a face.
- Porous media by a Brinkman drag `-α ρ u` with a per-node inverse permeability (`brinkman`).
- Shapes from signed distance functions (`Sphere`, `Box`, `HalfSpace`, `Cylinder`, combined with
  `∪`, `∩`, `\` and `!`), from STL files (`read_stl`; meshes are 3D only), and from CAD models made with
  [build123d](https://github.com/gumyr/build123d): `python/lbm_export.py` writes one STL per region
  plus a `geom.json` file, which `read_geometry` reads (format: [docs/geom_json.md](docs/geom_json.md)).
  `lbm_export.py import` makes the same from STL files of other tools (Gmsh, multi-solid STL for
  snappyHexMesh, one STL per patch), welding nearly coincident vertices and reporting holes.
- Output: forces on bodies (`wall_force`, also on a named CAD region with `wall_links`) and ParaView
  files (`write_vti`, `write_pvd`); `write_vti` also writes scalar fields, the temperature of a
  `ThermalFlow` and other arrays (`fields`).
- Physical units: `UnitConverter`, `to_lattice` and `to_physical` convert between SI and lattice
  units; with `using Unitful` they also take and return Unitful quantities.
- Plots with Makie (package extension, loaded with `using CairoMakie` or `GLMakie`): fields with
  walls and body outlines (`fieldplot`, `heatmap(sim, :vorticity)`), slices of 3D flows, CAD meshes,
  and live drawing or videos while the simulation runs (`animate!`); Plots.jl draws the same fields.

**GPU**

- Any KernelAbstractions backend through the `backend` keyword: `CPU()` (default),
  `MetalBackend()` (Metal.jl) or `CUDABackend()` (CUDA.jl). Metal.jl and CUDA.jl are not dependencies
  of this package; install the one you need.
- 16-bit storage of the distributions with `Float32` arithmetic (`storage = Float16`, `FP16S` or
  `FP16C`): 1.6–2.2 times faster than `Float32` storage on a rented RTX 4090 and 1.1–1.6 times on an
  Apple M2 (Metal) when the run is limited by memory bandwidth.

**MPI** (package extension, enabled by `using MPI`)

- `DistributedSimulation` splits the lattice into rectangular blocks and exchanges only the
  distributions that cross a block face. The flow fields match a single `Simulation` bit for bit.
- Supports both streaming schemes, static and moving walls, body forces, open boundaries, sponge
  layers, porosity (`brinkman`), `Smagorinsky`, and interpolated bounce-back on signed-distance shapes.
- Scalars and heat transfer (`ScalarField`, `ThermalFlow`) run distributed as well, also with conducting solids.
- Runs on GPUs too: `select_device!` gives each rank its GPU, and the halos go to a GPU-aware MPI
  directly or through host buffers (`gpu_aware`).

**Scalars and two-phase flow**

- `ScalarField`: advection–diffusion of a temperature or a concentration, driven one way by the
  velocity of the flow, with fixed values, fluxes, inflow and outflow on its boundaries and a source term.
- `ThermalFlow`: heat transfer. Natural, forced and mixed convection with the Boussinesq buoyancy
  computed on the device, thermal boundary conditions on named CAD regions (wall temperature, heat
  flux, insulated, inlet, outlet), and wall heat fluxes, Nusselt numbers
  and the hottest node with its position. Curved walls at their true position (`shape`), with heat fluxes per true area. Conduction inside solids coupled with the flow (conjugate heat transfer, `solids`), each part given by its CAD model, a mesh or a shape. Inputs in lattice or physical units (W/m², W/m³, °C or K). Checked against the de Vahl
  Davis cavity, the onset of Rayleigh–Bénard convection, a heated cylinder in cross flow and a cavity with a conducting body.
- `PoissonSolver` for the electric potential, and `NernstPlanckPoisson`, which couples ion
  concentrations, the potential and the flow (electric double layers, electroosmotic flow), with
  Butler–Volmer reactions on electrode walls (`ButlerVolmerElectrode`).
- `PhaseField`: interface transport by the conservative Allen–Cahn equation (D2Q9 / D3Q19 by default).
- `TwoPhase` (**experimental**): a phase field coupled with a pressure- and velocity-based flow
  solver, with surface tension, gravity, a contact angle on flat walls (`contact_angle`), and density
  ratios up to 1000 tested.

**Adjoint and optimization**

- Discrete adjoint: `adjoint_gradient` (unsteady, with optional checkpointing), `steady_adjoint`
  (steady flows) and `gradient_check` (comparison with finite differences). Objectives include kinetic
  energy, flow rate, the force on a body, mean pressure, Brinkman dissipation and a velocity misfit.
  Gradients with respect to the initial state, the body force, the viscosity and other relaxation
  parameters, the per-node inverse permeability, and the wall distances of interpolated bounce-back.
- Parameter identification: gradients with respect to the TRT magic parameter and the Smagorinsky
  constant (`magic_parameter_gradient`, `smagorinsky_gradient`) against observed velocity fields
  (`VelocityMisfit`).
- Topology optimization of steady flows: density filter, Heaviside projection, Brinkman
  interpolation (`TopologyDesign`), the method of moving asymptotes (`MMA`, one constraint) and
  `topology_optimize!`.
- Shape optimization of bodies with a few parameters (`FourierShape`), either through a smoothed
  porosity (`ShapeDesign`) or through the wall distances of interpolated bounce-back
  (`wall_distance_gradient`).
- Either result becomes a closed STL surface with `isosurface` (2D designs are extruded), which
  `python/examples/optimized_to_cad.py` reads into build123d as a solid.
- All of this is in the package itself. BGK and TRT use hand-written derivatives; the other collision
  operators (including `Smagorinsky`) need `using Enzyme`, which enables a package extension.

## Installation

LatticeBoltzmann.jl requires Julia 1.10 or later. It is registered in the General registry:

```julia
using Pkg
Pkg.add("LatticeBoltzmann")
```

For the development version, install it from GitHub:

```julia
using Pkg
Pkg.add(url = "https://github.com/hanafsky/LatticeBoltzmann.jl")
```

The optional features need packages that you install yourself: Metal.jl or CUDA.jl for GPUs,
MPI.jl for distributed runs, and Enzyme.jl for the adjoint of collision operators other than BGK and
TRT.

## Quick start

A body force drives the flow between two parallel plates (Poiseuille flow). The top and bottom rows of
nodes are solid; the walls sit halfway between a solid node and its fluid neighbour. The domain is
periodic in `x`.

```julia
using LatticeBoltzmann

nx, ny = 4, 19
wall(i, j) = j == 1 || j == ny        # the first and last rows are solid nodes

sim = Simulation(D2Q9(), (nx, ny);
                 collision = TRT(ν = 0.1),
                 force = (1e-5, 0),   # uniform body force
                 solid = wall)

step!(sim, 10_000)

u = velocity(sim)   # Array of size (nx, ny, 2)
ρ = density(sim)    # Array of size (nx, ny)

H = ny - 2          # channel width
(simulated = maximum(u[:, :, 1]), analytical = 1e-5 * H^2 / (8 * 0.1))
```

Other common keywords of `Simulation`: `T = Float64` (the default is `Float32`),
`streaming = EsotericPull()`, `wall_velocity` for moving walls, and `backend` (below).

### Flow past a cylinder

Curved walls, open boundaries and the force on a body: the steady 2D-1 case of Schäfer & Turek
(Re = 20) on a coarse grid, with a cylinder 10 lattice units across.

```julia
using LatticeBoltzmann

N, H = 10, 41                  # cylinder diameter and channel width (lattice units)
nx, ny = 22N + 1, H + 2
umax = 0.06                    # peak inflow velocity
ū = 2umax / 3                  # mean inflow velocity

grid = Grid((nx, ny); origin = (-0.5, -1.0))   # node (i, j) sits at (i - 1, j - 1.5)
wall(i, j) = j == 1 || j == ny
inflow(i, j) = (4umax * (j - 1.5) * (H - (j - 1.5)) / H^2, 0.0)   # parabolic profile

sim = Simulation(D2Q9(), (nx, ny);
                 collision = TRT(ν = ū * N / 20),         # Re = ū N / ν = 20
                 grid,
                 shape = Sphere((2.0N, 2.0N), N / 2),     # interpolated bounce-back
                 solid = wall,
                 velocity = inflow,                       # initial field
                 velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? inflow(i, j) : nothing,
                 density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing)

step!(sim, 10_000)

body = issolid(sim) .& [abs(i - 1 - 2N) <= N && abs(j - 1.5 - 2N) <= N for i in 1:nx, j in 1:ny]
Fx, Fy = wall_force(sim, body)     # force on the cylinder
C_D = 2Fx / (ū^2 * N)              # about 5.7 here; the reference range is 5.57–5.59
write_vti("cylinder.vti", sim; grid)   # open in ParaView
```

### GPU

Load the GPU package and pass its backend. Results are copied back to the host.

```julia
using LatticeBoltzmann, Metal         # or: using CUDA, and backend = CUDABackend()

sim = Simulation(D3Q19(), (128, 128, 128); collision = TRT(ν = 0.01), backend = MetalBackend())
step!(sim, 1_000)
u = velocity(sim)                     # an Array on the host
```

Keep `T = Float32` on GPUs (Metal has no `Float64`). See [GPU backends](https://hanafsky.com/LatticeBoltzmann.jl/dev/manual/gpu/).

### MPI

`DistributedSimulation` takes the same arguments as `Simulation`; the functions that define the setup
are called with global indices.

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

See [MPI](https://hanafsky.com/LatticeBoltzmann.jl/dev/manual/mpi/).

### Adjoint gradients

The gradient of the kinetic energy after 40 steps with respect to the body force and the viscosity;
the viscosity gradient is checked against finite differences:

```julia
using LatticeBoltzmann

nx, ny = 16, 12
solid(i, j) = j == 1 || j == ny || (6 <= i <= 8 && 4 <= j <= 7)   # walls and a square obstacle
sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.1), T = Float64,
                 force = (5e-4, 0.0), solid)

obj = KineticEnergy()
r = adjoint_gradient(sim, obj, 40)    # r.value, r.force, r.viscosity, r.initial, ...

# compare dJ/dν with central differences of the forward run
check = gradient_check(ν -> forward_objective(sim, obj, 40; collision = TRT(; ν)), 0.1, r.viscosity)
minimum(check.relative_error)         # about 1e-10
```

See [Adjoint and optimization](https://hanafsky.com/LatticeBoltzmann.jl/dev/manual/adjoint_optimization/)
and [Two-phase flow](https://hanafsky.com/LatticeBoltzmann.jl/dev/manual/twophase/).

## Agent skills

The package ships Agent Skills for AI coding agents (Claude Code, Codex and others) in `skills/`,
versioned with the package. The examples in their `scripts/` run in the test
suite, and the code in the text is checked for syntax and for the functions and keyword arguments it
calls, so CI fails when the skills drift from the API.

- `latticeboltzmann-quickstart`: a first simulation, the main arguments of `Simulation`, lattice
  units, switching between CPU and GPU.
- `latticeboltzmann-simulation-setup`: choosing lattices, collision operators, boundaries, shapes,
  scalars, heat transfer, phase fields, two-phase flow, the adjoint, porosity and topology optimization, and MPI;
  which combinations are not supported; runnable examples.
- `latticeboltzmann-troubleshooting`: divergence, wrong results, speed, GPU errors, and problems with
  the extensions or `mpiexec`.

The skills are copied only when you ask for it; `using LatticeBoltzmann` writes nothing.

```julia
using LatticeBoltzmann
LatticeBoltzmann.install_skills()                                      # ./.claude/skills (Claude Code)
LatticeBoltzmann.install_skills(joinpath(pwd(), ".agents", "skills"))  # Codex and others
```

- Skills that already exist are skipped. After updating the package, reinstall them with
  `force = true` (this replaces those folders).
- The skills are copied, not linked. Each skill folder records the package version it came from in
  `.installed-from`.
- Only folders whose names start with `latticeboltzmann-` are copied, and no script in them is run.

The skill texts are in English.

## Documentation

- [Documentation (dev)](https://hanafsky.com/LatticeBoltzmann.jl/dev/): getting started, tutorials, a
  manual for each part of the package, and the API reference. For a complete 3D case, see the
  tutorial [A branching pipe](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/branching_pipe/)
  (build123d regions, an inclined inlet, a pulsating inflow, flow rates and forces); for heat transfer,
  the tutorial [From build123d to heat transfer](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/cad_to_heat/)
  (a heated block in an air duct) and
  [A heat sink on a chip](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/heat_sink/) (conduction in the parts, the hottest
  temperature of the chip), and the manual page
  [Heat transfer](https://hanafsky.com/LatticeBoltzmann.jl/dev/manual/heat_transfer/); for the permeability of a
  pack or a CT image, the tutorial
  [Permeability of a porous medium](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/permeability/); when a run
  diverges, see [Troubleshooting](https://hanafsky.com/LatticeBoltzmann.jl/dev/manual/troubleshooting/).
- The validation runs and the literature values they are compared with: see [Validation](#validation).
- Performance records (MLUPS on CPU, Metal and CUDA) and the time to a given error compared with
  OpenFOAM and WaterLily.jl: the
  [Performance](https://hanafsky.com/LatticeBoltzmann.jl/dev/manual/performance/) page of the
  documentation, and the full tables in [benchmark/README.md](benchmark/README.md).

## Status and limitations

- **GPU**: the GPU tests (`test/gpu`) are run by hand and not in CI. They pass on Metal (Apple M2).
  On CUDA they pass on a rented RTX 4090 (cloud GPU), and the speed was also measured on an RTX A2000
  Laptop (`benchmark/README.md`). The adjoint runs on the CPU only. MPI on GPUs has been checked on
  Metal (halos staged through the host) and on two rented RTX 4090s with a CUDA-aware Open MPI, both
  through the host and directly to the GPU-aware MPI.
- **Combinations rejected by `Simulation`** (with an `ArgumentError`): interpolated bounce-back
  (`shape`) with moving walls or `EsotericPull()`; open boundaries with a uniform body force (give it per node instead) or with moving
  walls touching them; `brinkman` with `WALE` (Smagorinsky is allowed); `CentralMoment` and `Cumulant` on D3Q19;
  `wall_force` with `EsotericPull()` or moving walls; `CentralInterpolation()` with `openings`, the adjoint or
  `DistributedSimulation`. The inverse permeability `brinkman` must lie in
  `0 ≤ α < 2` and be zero on open-boundary nodes.
- **Local grid refinement** (`RefinedSimulation`): only with `RecursiveRegularized`, with the boxes at least 3 nodes away from
  walls, bodies and open boundaries. Not available with heat transfer, scalar fields, two-phase flow, MPI and the adjoint. Mass is not conserved exactly.
- **Open boundaries** (`velocity_bc`, `density_bc`) must lie on flat faces: each open-boundary node needs exactly one ordinary fluid
  neighbour along an axis (the inward normal) and no ordinary fluid node on its outer side, and a node
  cannot have both `velocity_bc` and `density_bc`.
- **MPI**: not supported yet are the `WALE` model and triangle-mesh and CAD shapes
  (`TriangleMesh`, `read_geometry`). The force on a body (`wall_force`) is summed over the ranks and
  matches a single `Simulation` only to rounding, as do the mean temperature, the heat flux and the Nusselt number.
  Heat transfer does not take the names of CAD regions or shapes, meshes and CAD parts as selectors there (functions and `Bool` arrays work). `TwoPhase`, `PoissonSolver` and `NernstPlanckPoisson`
  are not distributed.
- **Adjoint**: CPU `Array`s, `TwoGrid()`, static walls, periodic edges, open boundaries, `brinkman` and
  interpolated bounce-back. Not supported: a body force together with open boundaries, moving walls, `EsotericPull()`, sponge layers, the `WALE`
  model, `openings` and GPU backends. Gradients with respect to the prescribed boundary velocity and density are
  not computed. `steady_adjoint` rejects fluid regions that touch only velocity boundaries, and with
  interpolated bounce-back every fluid region must connect to a density boundary. With `brinkman`, the
  objective must be `KineticEnergy`, `FlowRate`, `BrinkmanDissipation`, `BrinkmanForce`,
  `LinearObjective` or `VelocityMisfit`. A `VelocityMisfit` observed at several times cannot be used with `steady_adjoint`,
  `objective_value` or `time = :mean`.
- **Heat transfer (`ThermalFlow`)**: not supported with the adjoint.
  Buoyancy (`gravity`) works with open boundaries, but an outlet with a constant density is inconsistent with a
  stratified outflow along gravity (see the manual on heat transfer for the choice of `T_ref`). The temperature sees
  curved walls as a halfway staircase unless `ThermalFlow` is given the `shape`, also where the flow uses interpolated
  bounce-back; `nusselt` then needs the true `area`. With `shape`, given heat fluxes and insulated walls are still first-order accurate at the wall. With a turbulence model, the thermal diffusivity
  stays molecular unless a turbulent Prandtl number (`Pr_t`) is given. Conducting solids (`solids`) have
  halfway (staircase) surfaces, must be at rest, and do not work with `shape` of the temperature.
- **Two-phase flow (`TwoPhase`) is experimental.**
  - Only `TwoGrid` streaming, periodic edges, and halfway bounce-back walls of solid nodes. The walls
    have neutral wetting (90°) unless `contact_angle` is given; the angle is meant for flat walls
    along the lattice axes (checked from 30° to 150°). Next to edges and corners it applies only
    partly, and staircase approximations of curved walls do not get it accurately. Open
    boundaries, `shape`, moving walls, `EsotericPull()` and sponge layers raise an `ArgumentError`.
    `DistributedSimulation` cannot split a `TwoPhase`.
  - Moving interfaces in 3D have not been validated (3D is checked with a static droplet and CPU–GPU
    agreement only).
  - With the default pressure coupling, results do not depend on the reference pressure (a constant
    added to the initial pressure). When the two densities differ, a bulk viscosity is added for
    stability; it makes fast flows at low viscosity diverge more easily, especially with
    `collision = :trt`. In `Float32`, keep the reference pressure on the order of the pressure
    variations in the flow; the pressure of the heavy phase carries round-off of about 1% of the
    maximum pressure.
  - Speed: about 1/5 of a single-phase `Simulation`. The default coupling is about 35% slower than
    the previous form on Metal with D3Q19 (about 10% with D2Q9), because it also reads the neighbours'
    pressure.
  - Rising bubble benchmark (Hysing et al. 2009) at 320 cells across: the centroid height at `t = 3`
    is 0.15% (case 1) and 0.8% (case 2) below the lower end of the reference range.
  - See the docstring of `TwoPhase` for the tested parameter ranges.
- **Stability of open boundaries**: there are limits in the lattice Reynolds number `U/ν` at the
  boundary (a warning is printed when a limit is exceeded, as far as it can be estimated at
  construction). Near `τ = 1/2`, add a sponge layer.

## Validation

Computed results are compared with published values, and the numbers are recorded in the
documentation. For example:

- drag, lift and Strouhal number of the flow past a cylinder in a channel against Schäfer & Turek
  (1996) ([Cylinder in a channel](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/cylinder_benchmark/));
- Nusselt numbers of the differentially heated cavity against de Vahl Davis (1983), the onset of
  Rayleigh–Bénard convection at the critical Rayleigh number 1708, and the Nusselt number of a heated
  cylinder in cross flow against Bharti et al. (2007); the Nusselt number of a cavity with a conducting
  body inside against House et al. (1990) ([Heat transfer](https://hanafsky.com/LatticeBoltzmann.jl/dev/manual/heat_transfer/));
- drag on periodic arrays of spheres against Zick & Homsy (1982)
  ([Three dimensions and GPUs](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/three_d_gpu/));
- second-order convergence to the Womersley solution of a pulsating channel flow
  ([Boundaries and geometry](https://hanafsky.com/LatticeBoltzmann.jl/dev/manual/boundaries_geometry/)).

The validation runs are in [`scripts/`](scripts/), and their outputs with results in
[`notebooks/`](notebooks/) (in Japanese). The literature values and how they were checked, including
the lid-driven cavity against Ghia, Ghia & Shin (1982), are listed in
[docs/references.md](docs/references.md).

## License

MIT. See [LICENSE](LICENSE).
