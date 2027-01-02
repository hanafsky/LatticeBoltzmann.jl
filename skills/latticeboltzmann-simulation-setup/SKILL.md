---
name: latticeboltzmann-simulation-setup
description: Choices and constraints when setting up a LatticeBoltzmann.jl simulation. Lattices (D2Q9, D3Q19, D3Q27, D2Q5, D3Q7), collision operators (BGK, TRT, Cumulant, Smagorinsky, WALE), streaming, 16-bit storage (FP16S, FP16C), walls and shapes (shape, STL, build123d read_geometry), open boundaries (velocity_bc, density_bc, sponge_layer), wall_force, ScalarField boundary conditions and sources, PhaseField, two-phase flow (TwoPhase, contact_angle), the adjoint (adjoint_gradient, steady_adjoint, VelocityMisfit), per-node force (set_force!), heat transfer and buoyancy (ThermalFlow), electrokinetics (PoissonSolver, NernstPlanckPoisson), Butler-Volmer electrodes (ButlerVolmerElectrode), Brinkman porosity (brinkman) and topology optimization (TopologyDesign), shape optimization (ShapeDesign), MPI and multi-GPU (DistributedSimulation), unsupported combinations, reference data (coarse_grain). Use when choosing the lattice, collision operator, boundaries or coupled fields of a Simulation, or splitting it across MPI ranks.
metadata:
  compat: "LatticeBoltzmann 0.6"
---

# LatticeBoltzmann.jl: setting up a simulation

The basics of `Simulation` (arguments, lattice units, output) are in `latticeboltzmann-quickstart`. This
skill decides "what to choose" and "what cannot be combined with what". The docstrings (`?Simulation`
and so on) are the authority on the API. `notebooks/`, `benchmark/`, `docs/` and the numbered
`scripts/NN_…` are in the package repository (under `pkgdir(LatticeBoltzmann)` once installed, or
hanafsky/LatticeBoltzmann.jl on GitHub).

## Steps

1. Choose the **lattice** (table below). Starting from physical sizes and properties? Pick `ν`, `τ`
   and the lattice velocity with `UnitConverter` (`latticeboltzmann-quickstart`, "From physical units").
2. Choose the **collision operator**. If unsure, `TRT`. For a simulation with `τ` close to 1/2, read
   [references/collision.md](references/collision.md) before choosing.
3. Choose the **boundaries**. Walls, moving walls, curved walls, CAD geometry, open boundaries, sponge
   layers and force evaluation: [references/boundaries.md](references/boundaries.md).
   Fine grid only around a body: `RefinedSimulation(lattice, dims; refine = ((41:80, 36:65),), collision = RecursiveRegularized(ν = …))`
   with `shape`, `grid` and the boundary keywords of `Simulation`, all in units and nodes of the coarse grid; results per level (`velocity(sim, l)` with `active_nodes(sim, l)`, `node_coordinates(sim, l)`).
4. To transport temperature, concentration or an interface, see [references/coupled-fields.md](references/coupled-fields.md);
   heat transfer with buoyancy (`ThermalFlow`) is in the same file.
   The electric potential (Poisson equation, `PoissonSolver`) and the electric body force, and the coupling
   of ions, potential and flow (`NernstPlanckPoisson`, electric double layer, electroosmotic flow) are in
   the same file, as are electrode reactions with Butler–Volmer kinetics (`ButlerVolmerElectrode`).
   Two-phase flow where surface tension and density differences act on the fluid is `TwoPhase`
   (experimental; a separate type from `Simulation`; walls can be given a contact angle with
   `contact_angle`). It has many limits, so read
   [references/two-phase.md](references/two-phase.md) first.
   For gradients (optimization, sensitivity analysis), see [references/adjoint.md](references/adjoint.md)
   (`checkpoints = :auto` if memory runs short for long rollouts or 3D).
   Porous media (`brinkman`) and topology optimization, and taking an optimized design to CAD as STL
   (`isosurface`): [references/topology.md](references/topology.md).
   Shape optimization of a body defined by a few parameters (`FourierShape`, `ShapeDesign`):
   [references/shape-optimization.md](references/shape-optimization.md).
   To split the run across several processes (MPI), see [references/distributed.md](references/distributed.md).
   For coarse-graining high-resolution results onto a coarse grid and comparing them (reference data for
   learned closures), see [references/reference-data.md](references/reference-data.md).
5. Check against the **combination constraints** table below. Every "No" in the table raises an
   `ArgumentError` at construction or at the call.
6. Compare with an analytical solution or a recorded value on a small lattice in double precision
   (`T = Float64`) before moving to the production size. The examples in `scripts/` follow that pattern.

## Lattices

| Lattice | Use |
|---|---|
| `D2Q9()` | 2D flow. Every collision operator is available |
| `D3Q19()` | The standard for 3D flow. `CentralMoment` and `Cumulant` are not available |
| `D3Q27()` | 3D with `CentralMoment` or `Cumulant`. More arithmetic than D3Q19 |
| `D2Q5()`, `D3Q7()` | Only for `ScalarField`. Passing them to `Simulation` raises an `ArgumentError` |

## Collision operators (summary)

All are given by `ν = …` or `τ = …` (`τ = 3ν + 1/2`). The detailed comparison and records are in references/collision.md.

| Operator | When to choose it |
|---|---|
| `TRT(ν = …, Λ = 3/16)` | The default choice. The halfway wall sits half a lattice spacing from the nodes regardless of `τ` |
| `BGK(ν = …)` | The simplest. A baseline for comparison |
| `Regularized(ν = …)` | Can diverge less readily than BGK and TRT for shear layers in periodic domains (not always) |
| `RecursiveRegularized(ν = …)` | Stable at low viscosity. Also available on D3Q19 |
| `CentralMoment(ν = …)` | D2Q9 / D3Q27. Rather dissipative. Do not combine with a turbulence model |
| `Cumulant(ν = …)` | D2Q9 / D3Q27. Stable at low viscosity, good Galilean invariance |
| `LearnedCumulant(ν = …, model = StaticMLP(ps), scale)` | D2Q9. A learned closure: a small per-node MLP sets the third- and fourth-order rates of Cumulant (viscosity fixed). Runs on GPUs; trained with the adjoint (`EnzymeVJP()`) on the CPU |
| `Smagorinsky(op; C = 0.1)`, `WALE(op; C = 0.325)` | Eddy-viscosity models wrapping one of the above. For high-Re flow that is not resolved |

## streaming

- `TwoGrid()` (default): two arrays. Every feature is available.
- `EsotericPull()`: one array (half the memory for the distributions). Cannot be combined with
  interpolated bounce-back, `wall_force` or the adjoint. Slower than `TwoGrid` on the CPU in Float64
  (benchmark/README.md).
- `storage = Float16`, `FP16S` or `FP16C` (with `T = Float32`): the distributions in 16 bits, arithmetic in
  Float32. 1.6–2.2× faster on a rented RTX 4090 and 1.1–1.6× on Apple M2 (Metal) for unsteady flows; wrong
  for slow flows driven by a weak body force and for tight steady convergence. Combines with
  `EsotericPull`. When to use it: `latticeboltzmann-quickstart`, "16-bit storage".

## Combination constraints

Every "No" is an `ArgumentError` (checked in test/skills.jl, except for the GPU rows). "Interpolated
bounce-back" is the default when `shape` is given (`interpolated = true`). With `interpolated = false`,
`shape` only decides the solid nodes and gives a halfway wall, and the constraints of that row do not apply.

| Combination | Allowed |
|---|---|
| `RefinedSimulation` + an operator other than `RecursiveRegularized`, a box within 3 nodes of walls, bodies or open boundaries, per-node `force`, `sponge`, `brinkman`, moving walls, `openings`, `EsotericPull`, 16-bit `storage` | No |
| Open boundaries (`velocity_bc` / `density_bc`) + uniform (tuple) nonzero `force` | No. Give the same force per node: `force = (i, j) -> (g, 0.0)` |
| per-node `force` (array or function) + open boundaries (`velocity_bc` / `density_bc`), every `outflow`, `EsotericPull`, `DistributedSimulation` | Yes. The density given on an outlet must follow the hydrostatic profile of a force along its face (references/boundaries.md) |
| `set_force!` with an array or function on a `Simulation` built with a uniform (tuple) `force` | No |
| A moving wall that touches an open boundary (at construction, `set_wall_velocity!`) | No |
| Both `velocity_bc` and `density_bc` on one node | No |
| Adding or removing open-boundary nodes after construction (`set_velocity_bc!` / `set_density_bc!` returning a value at a node that is not a boundary node of that kind, or `nothing` at one) | No. Only the values change; `scale` multiplies the last values (references/boundaries.md) |
| Moving wall + initial density (`density`) far from 1 | Yes, but the wall correction uses the reference density 1, so for a fluid of density ρ0 the wall acts as a wall with 1/ρ0 times the velocity (references/boundaries.md) |
| Interpolated bounce-back + moving walls | No. `set_wall_velocity!` is not allowed either |
| Interpolated bounce-back + `EsotericPull()` | No |
| `wall_interpolation = CentralInterpolation()` + `openings`, the adjoint, `DistributedSimulation`, or without interpolated bounce-back | No. The default `BouzidiInterpolation()` works with the adjoint, openings and SDF shapes in `DistributedSimulation` (references/boundaries.md) |
| `outflow = AveragedOutflow()` / `ExtrapolatedOutflow()` / `AbsorbingOutflow()` + `EsotericPull()`, the adjoint, `DistributedSimulation` | No. The default `RegularizedOutflow()` works with all three (references/boundaries.md) |
| Openings (`openings`, `VelocityOpening`) without interpolated bounce-back (`shape`), with the adjoint, with `DistributedSimulation` | No |
| `interpolated = true` or `grid` without `shape` | No |
| A mesh `shape` (`TriangleMesh`, `read_geometry`) on a 2D lattice | No |
| `CentralMoment` / `Cumulant` + `D3Q19()` | No |
| `Simulation` on `D2Q5()` / `D3Q7()` | No |
| Nesting turbulence models (`Smagorinsky(WALE(…))` and so on) | No |
| `wall_force` + `EsotericPull()` or moving walls | No |
| 16-bit `storage` (`Float16`, `FP16S`, `FP16C`) with `T = Float64`, the adjoint (also topology and shape optimization), `steady_state!`, `DistributedSimulation`, `TwoPhase` | No |
| 16-bit `storage` with open boundaries, `shape`, moving walls, `sponge`, turbulence models, `EsotericPull`, `ScalarField` | Yes |
| `sponge` + the six operators and the turbulence models | Yes |
| `Smagorinsky` / `WALE` + `EsotericPull`, open boundaries, `shape`, `sponge`, `force` | Yes |
| `ScalarField` / `PhaseField` + open boundaries, `shape`, moving walls | Yes. The scalar's domain ends stay periodic (`ScalarField` can set inflow and outflow with `inflow` / `outflow`), walls are halfway (`ScalarField` takes `shape` for interpolated walls of its own, not with moving walls), and the wall velocity is ignored (references/coupled-fields.md) |
| `brinkman` + `WALE` | No |
| `brinkman` + `Smagorinsky`(with a per-node `force`; also in the adjoint) | Yes |
| `brinkman` values outside `0 ≤ α < 2`, or non-zero at an open-boundary node | No |
| `set_inverse_permeability!` on a simulation built without `brinkman` | No |
| Adjoint + `EsotericPull`, moving walls, `sponge`, `WALE`, GPU | No |
| Adjoint + `Smagorinsky` (`EnzymeVJP()` is the default and needs `using Enzyme`; also returns the gradient with respect to the model constant `C`) | Yes |
| Adjoint + open boundaries (`velocity_bc` / `density_bc`), `brinkman`, interpolated bounce-back (`shape`) | Yes |
| Adjoint + open boundaries + body force (a per-node `force`, or evaluation with a replaced `force`) | No |
| adjoint right after `set_force!` (before the next `step!`) | No |
| adjoint with a per-node `force` (array or function), and `VelocityMisfit` + `brinkman` | Yes |
| `steady_adjoint` + a fluid region connected only to velocity boundaries | No |
| Adjoint + `checkpoints` (`:auto`, an integer, `BinomialCheckpoints(s)`; for long rollouts and 3D memory) | Yes. The result matches storing every step bit for bit (references/adjoint.md) |
| Multi-time `VelocityMisfit(targets, times)` + `time = :mean`, `steady_adjoint`, `objective_value` | No |
| Adjoint + `AnalyticVJP()` + anything other than BGK and TRT | No (use `EnzymeVJP()` and `using Enzyme`) |
| `TwoPhase` + open boundaries, `shape` (interpolated bounce-back), moving walls, `EsotericPull`, `sponge`, `D2Q5()` / `D3Q7()` | No |
| `TwoPhase` with solid-node walls (`solid`), `gravity`, `force`, GPU | Yes. Walls are halfway and neutral (90°) by default; `contact_angle = θ` sets the angle on flat walls along the lattice axes (edges and corners stay neutral; references/two-phase.md) |
| `DistributedSimulation` + `WALE`, mesh and CAD shapes (`TriangleMesh`, `read_geometry`) | No |
| `DistributedSimulation` + `EsotericPull`, moving walls, `sponge`, `force`, `Smagorinsky`, open boundaries, `brinkman`, SDF `shape` (interpolated bounce-back), GPU backends (`select_device!`, `gpu_aware`) | Yes. The fields match a single domain bit for bit. `wall_force(dsim, body)` differs only in the order of summation (references/distributed.md) |
| `PoissonSolver` + `DistributedSimulation` | No |
| `NernstPlanckPoisson` + `DistributedSimulation` | No |
| `ScalarField`, `ThermalFlow` + `DistributedSimulation` | Yes, with the same keywords in global indices. Fields and extreme temperatures match a single process bit for bit; mean temperature, heat flux and Nusselt number to rounding (references/distributed.md) |
| CAD region names, `geometry`, mesh and CAD `shape` in `ThermalFlow` + `DistributedSimulation` | No. Select the nodes with functions of the global indices |
| `ThermalFlow` with buoyancy (`gravity`) on a `Simulation` built with a uniform `force` | No. Build it with `force = zeros(dims..., D)` |
| buoyancy of `ThermalFlow` + open boundaries (`velocity_bc` / `density_bc`) | Yes. Choose T_ref near the outflow temperature (references/coupled-fields.md) |
| `NernstPlanckPoisson` + open boundaries of the flow (`velocity_bc` / `density_bc`) | No |
| `ThermalFlow` + `EsotericPull`, 16-bit `storage`, turbulence models, moving walls, `shape`, GPU | Yes. The temperature sees halfway walls unless `ThermalFlow` is given `shape` too (not with moving walls or `openings`); with a turbulence model the temperature diffuses with the molecular `κ` alone unless `Pr_t = …` is given (`κ + ν_t / Pr_t`); `Pr_t = …` without a model is an `ArgumentError` (references/coupled-fields.md) |
| `PoissonSolver` + `Simulation` / `ScalarField` (shares the solid nodes), `shape` wall distances, GPU | Yes. Uniform `ε`; solid nodes are boundaries (references/coupled-fields.md) |
| `NernstPlanckPoisson` + `ScalarField` boundary conditions and sources, `wall_value` / `wall_flux` of the potential, electrode `reactions` (`ButlerVolmerElectrode`), GPU | Yes. The flow needs a per-node force array; the adjoint does not cover the coupling (references/coupled-fields.md) |
| per-node `force` + every collision operator, turbulence models, `EsotericPull`, moving and interpolated walls, `sponge`, `brinkman`, `DistributedSimulation` (global indices), GPU | Yes. A uniform force given as an array gives bit-identical results (references/coupled-fields.md) |

## Initialization

- Give the initial fields with `velocity` and `density`. `nonequilibrium = true` (default) also sets the
  non-equilibrium part of the distributions from the gradient of the initial velocity, so the initial
  shear stress is consistent with the initial fields. `false` sets only the equilibrium distribution.
- With open boundaries, starting from the same flow as the inflow weakens the pressure wave at start-up
  (scripts/09_build123d_to_flow.jl, scripts/cylinder_open_boundary.jl).

## scripts/ (runnable examples)

Each finishes in a few seconds and checks its own result at the end. CI runs them too.

- `scripts/poiseuille_channel.jl`: body force, periodic ends, solid-node walls. Compared with the analytical solution
- `scripts/cylinder_open_boundary.jl`: open boundaries, interpolated bounce-back of a `Sphere`, drag coefficient from `wall_force`
- `scripts/scalar_and_phase.jl`: diffusion of a `ScalarField`; `ScalarField` and `PhaseField` coupled to a flow
- `scripts/two_phase_droplet.jl`: a static `TwoPhase` droplet (density ratio 10). The Laplace pressure jump
- `scripts/adjoint_gradient.jl`: `adjoint_gradient`, `steady_adjoint` and `gradient_check`
- `scripts/shape_gradient.jl`: the gradient of the drag with respect to shape parameters, by the porosity
  route (`BrinkmanForce`) and by the adjoint of interpolated bounce-back (`wall_distance_gradient`),
  checked with finite differences
- `scripts/topology_pipe_bend.jl`: `brinkman`, the steady adjoint with open boundaries, `TopologyDesign`, `topology_optimize!`
- `scripts/distributed_local_exchange.jl`: splits a `DistributedSimulation` with `LocalExchange()` and
  compares it bit for bit with a single domain (runs without MPI)

Start a new simulation by copying one of these and changing the dims and arguments.
