# Changelog

All notable changes to LatticeBoltzmann.jl are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). As usual for Julia packages
before 1.0, a change of the minor version (0.2 → 0.3) may break code.

Numbers in parentheses are GitHub issues and pull requests.

## [Unreleased]

### Added

- Local grid refinement: `RefinedSimulation(lattice, dims; refine = (box, …), …)` halves the spacing and the time step inside nested boxes around a body. Second order across
  the interfaces in 2D and 3D; CPU and GPU. With one box the forces on a cylinder (2D-2) and a sphere agreed with the uniform fine grid within the
  uncertainty of the comparison (lift ±0.9 %, drag of the sphere ±0.1 %), in 1/4.3 and 1/4.6 of the time (4 CPU threads); the coarse grid alone was off by 5 % and 11 %. At half the inflow
  speed the lift was 1.1 % off. Against OpenFOAM on 2D-2 it is faster at errors around 5 % and slower below about 3 % (`benchmark/README.md`). Only with `RecursiveRegularized`, away from walls and open boundaries, and not with MPI, the adjoint or `ThermalFlow`.
  `node_coordinates` and `active_nodes` combine the results of the levels. New manual page. (#122)

## [0.6.3] - 2026-12-29

### Added

- Conjugate heat transfer: heat conduction inside solids, coupled with the flow. `ThermalFlow(sim; κ, solids = selector => SolidMaterial(; conductivity, heat_capacity,
  heat_source), …)` in ratios to the fluid or, with a `UnitConverter`, in W/(m K), J/(m³ K) and W/m³; `ScalarField` takes `conducting` and `capacity`. The interface needs no
  condition and is second order when it lies along the axes; `heat_flux` and `nusselt` of a conducting solid give the heat into the fluid. TRT (`Λ = 1/4`) is the default with conducting solids.
  Without the new keywords nothing changes. With MPI (`DistributedSimulation`) the
  temperature matches a single process bit for bit. Not accepted with `shape` of the temperature, `NernstPlanckPoisson`, `ButlerVolmerElectrode` and `PoissonSolver(field)`. (#192)
- Closed bodies as selectors of `ThermalFlow`: a shape, a `TriangleMesh` or a `CADGeometry` of a solid part in `solids`, `boundaries`, `heat_flux`, `nusselt`, `mean_temperature`
  and the extreme temperatures (`maximum_temperature(tf, chip)`), with the `grid` of the simulation. `grid` can now be given without `geometry`. Bodies in `solids` are checked against
  the solid nodes of the flow: an error or a warning if they do not fit, in particular if solid nodes between a body and the fluid would insulate it. Not on a `DistributedSimulation`, where
  `solid_mask(body, grid)` does it. New tutorial: a heat sink on a chip, from build123d (`python/examples/heat_sink.py`) to the hottest temperature. (#192)
- Heat transfer and scalars with MPI: `ScalarField(dsim; …)` and `ThermalFlow(dsim; …)` on a `DistributedSimulation`, with the keywords of a single process
  in global indices (buoyancy, all boundary conditions, sources, `Pr_t` with `Smagorinsky`, signed-distance `shape`, physical units). The flow, the temperature
  and the extreme temperatures match a single process bit for bit; `mean_temperature`, `heat_flux` and `nusselt` are summed over the ranks and match to rounding. They return the new
  types `DistributedScalarField` and `DistributedThermalFlow`. Not accepted: CAD region names, mesh and CAD shapes. (#191)
- Accurate heat transfer at curved walls: `ScalarField` and `ThermalFlow` take `shape` (and `grid`), a signed-distance shape, a triangle mesh or a
  CAD geometry. Fixed wall temperatures then act at the true position of the wall (second order), given heat fluxes are per true area,
  and `nusselt` divides by the true area. In an annulus with fixed temperatures the error of the heat flow fell from 1.4 % to 0.29 % at an inner radius of 6 nodes and from 0.51 % to 0.017 % at 24. Given fluxes and insulated
  walls stay first-order accurate at the wall. Without `shape` nothing changes. Not accepted with moving walls, `openings`, `NernstPlanckPoisson`,
  `ButlerVolmerElectrode` and `PoissonSolver(field)`. (#191)
- Turbulent Prandtl number: `ThermalFlow(sim; κ, Pr_t, …)` with `Smagorinsky` or `WALE` in the flow diffuses the temperature with `κ + ν_t / Pr_t`.
  Without `Pr_t` nothing changes. (#191)
- `ScalarField` takes a diffusivity per node: `κ` as an array or a function of the indices. It solves the flux form `∇·(κ ∇φ)`, exact across a
  jump of `κ` halfway between nodes in steady 1D conduction. Not accepted by `NernstPlanckPoisson` and `ButlerVolmerElectrode`. (#191)
- `ThermalFlow(sim, uc; …)` with a `UnitConverter` takes its inputs in physical units: `κ` in m²/s, `gravity` in m/s², `β` in 1/K, wall heat
  fluxes in W/m², heat sources in W/m³, and temperatures in °C or K. With Unitful.jl they can be quantities (`WallTemperature(80u"°C")`). (#191)
- `UnitConverter` takes the specific heat `c_p`, and `to_lattice` / `to_physical` the kinds `:heat_flux_density`, `:heat_source` and
  `:heat_flow`: `to_physical(uc, :heat_flow, heat_flux(tf, wall))` is the heat in W (W/m in 2D). (#191)
- `maximum_temperature(tf)` and `minimum_temperature(tf)`: the extreme temperature of a `ThermalFlow`, its node and its CAD
  coordinates. Solid nodes are left out. (#191)
- A per-node body force (`force` as an array or a function) works with the open boundaries `velocity_bc` and `density_bc`, with every `outflow` treatment,
  `EsotericPull`, 16-bit storage and `DistributedSimulation`; so buoyancy in `ThermalFlow` works with inlets and outlets. The
  reconstruction of the boundary nodes includes the force of the step. A fluid column at rest stays at rest to rounding, and mixed convection in a
  vertical channel converges to the exact profile at second order. Results without a per-node force are unchanged bit for bit. Still refused
  with open boundaries: a nonzero uniform force (give it per node), the adjoint with a force, and `NernstPlanckPoisson`. (#191)
- Manual: time-averaged Nusselt number of a heated cylinder that sheds vortices (`Re = 100`): 5.132 at 20 nodes per diameter and 2.5 % blockage,
  against 5.13 in the literature (`scripts/84_heated_cylinder_re100.jl`). (#191)
- Manual: how to choose `T_ref` and the outlet density when the outflow is stratified along gravity (`scripts/80_buoyancy_open_boundaries.jl`).

### Changed

- Tutorial "Permeability of a porous medium": two segmented images of real rocks compared with published values, and new advice for CT images. With one node per voxel
  the permeability can be tens of percent off and depends on the magic parameter `Λ` of `TRT`; splitting each voxel
  into 3 nodes per edge with `Λ = 0.01` came close to the limit of fine grids in the cases tried. (#229)

### Fixed

- The Python scripts that write CAD geometry (`python/lbm_export.py` and `python/examples/`) run again on a new machine: the pinned `cadquery-ocp-novtk` 8.0.1.1.0
  was withdrawn from PyPI, so `uv run` could not install it. They now pin 8.0.1.2.0. The STL files of the examples come out byte for byte the same.

## [0.6.2] - 2026-12-26

### Added

- `wall_interpolation = CentralInterpolation()`: interpolated walls (central linear interpolation, CLI) that remove the dependence of the walls on the
  viscosity in lattice units in slow flow with `TRT` at a fixed `Λ`. For permeabilities: on a pack of 90 spheres 12 nodes per diameter give the pressure drop within the 1.7 % uncertainty of the reference, where the default is 9 % too low. The default,
  now also available by name as `BouzidiInterpolation()`, is unchanged. Not available with `openings`, the adjoint and `DistributedSimulation`. (#225)
- Tutorial "Permeability of a porous medium": from a pack of grains or a 3D image to a permeability in m² and darcy, with a check of the resolution.
- Benchmark against OpenFOAM on a complicated 3D geometry, the slow flow through a pack of 90 sintered spheres (`benchmark/openfoam/run_porous.jl`). At the same pressure drop
  LatticeBoltzmann.jl is 7 to 10 times faster on the CPU with meshing included, and about as fast without it. (#223)

## [0.6.1] - 2026-12-25

### Added

- `outflow = AbsorbingOutflow()`: a density outlet that lets pressure waves leave instead of reflecting them (a plane pulse comes back with about 1 %
  instead of 92 %). The oscillation that waves between inlet and outlet add to the drag of a body in an external flow becomes much smaller. (#220)
- Benchmark against OpenFOAM on the steady Schäfer–Turek case 2D-1 (`benchmark/openfoam/`): time to the same
  error of the drag coefficient. OpenFOAM is about 60 to 1150 times faster on this case (Apple M2, `Float64`, 4 processes
  against 4 threads, measured with the faster CPU step below); the tables and the differences between the set-ups are in `benchmark/README.md`. (#173)
- The same comparison on the unsteady case 2D-2 (vortex shedding, Re = 100): per shedding period OpenFOAM is 1.5 to 4.6 times faster
  at errors above 1.5 % with default settings, 3 to 6 times at 0.7 % and 1.5 to 17 times at 0.3 % (measured with the faster CPU step below). The performance page of the manual shows both cases in one
  error-against-time figure. (#173)
- Benchmark against WaterLily.jl on a cylinder in a uniform stream at Re = 20 and 100 (`benchmark/waterlily/`), with OpenFOAM references. At the same
  resolution (LBM inflow speed 0.05) the two are close on the CPU at Re = 100 and LatticeBoltzmann.jl is 7 to 19 times faster on the GPU of an Apple M2; for the mean drag at Re = 100 within 2 %
  WaterLily is cheaper on the CPU, and its oscillation of the drag is much more accurate
  than that of the LBM with the default outflow (with `AbsorbingOutflow` the LBM is within 1 % of the reference from 32 cells
  across the cylinder). (#115)

### Changed

- On the CPU with `TwoGrid`, simulations with open boundaries, moving walls or interpolated walls run 1.1 to 3.2 times
  (`Float64`) and 1.8 to 3.9 times (`Float32`) faster (Apple M2, 4 threads, open channels). The nodes that need branches are updated in a
  second pass, so the rest of the domain is vectorized. The results are the same bit for bit. Grids below 4096 nodes, and domains with
  few fluid nodes (roughly under two thirds in `Float64`, one third in `Float32`), are computed as before.

## [0.6.0] - 2026-12-21

### Breaking changes

- The collision operators built from `ν` or `τ` (`BGK`, `TRT`, `Regularized`, `RecursiveRegularized`,
  `CentralMoment`, `Cumulant`, `LearnedCumulant`) throw an `ArgumentError` for `τ ≤ 1/2` (`ν ≤ 0`) and
  for non-finite values, instead of building an operator with a relaxation rate of 2 or more (or `NaN`).
  A positive `ν` too small to move `τ = 3ν + 1/2` away from 1/2 in double precision is rejected too.
  `TRT` also rejects a magic parameter `Λ ≤ 0` or non-finite (`τ⁻ ≤ 1/2`). Valid inputs give the
  same relaxation rates as before. Scalar fields, phase fields, `TwoPhase` and `UnitConverter` already
  rejected these values. (#210)

### Added

- `ThermalFlow`: heat transfer, a `Simulation` coupled with its temperature (a `ScalarField`). One
  `step!` computes the Boussinesq buoyancy `-β (T - T_ref) g` on the device (a kernel writing into the
  per-node force, no transfer through the host), advances the flow, then the temperature in the new
  velocity: the order of the loop written by hand with `set_force!` (identical arrays in a `Float64`
  cavity, `test/thermal.jl`). Gravity in any
  direction (2D and 3D), `body_force` for mixed convection, and forced convection without buoyancy
  (also with open boundaries). Thermal boundary conditions as pairs `selector => condition`
  (`WallTemperature`, `WallHeatFlux`, `Insulated`, `InletTemperature`, `OutletZeroGradient`), where a
  selector is a function of the indices, a `Bool` array, or a region name of a CAD geometry
  (`read_geometry`). Outputs `heat_flux` and `nusselt` per wall or region (link by link, so walls that
  meet at a corner stay apart), `mean_temperature` and `temperature`. Works with `EsotericPull`, 16-bit
  storage, turbulence models and GPU backends; `DistributedSimulation` and buoyancy with open boundaries
  are `ArgumentError`s. A new manual page "Heat transfer" (the Boussinesq section moved there from the
  two-phase page). Validation: `scripts/64_thermal_flow_cavity.jl` (de Vahl Davis cavity: Nu 2.2446 at Ra = 10⁴, H = 128, +0.07 %; 4.5250 at 10⁵, +0.13 %; 8.8315 at 10⁶, H = 256, +0.36 %),
  `scripts/65_thermal_flow_staggering.jl` (second-order convergence of a transient in the diffusive
  scaling; 16-bit storage; Metal), `scripts/66_rayleigh_benard_onset.jl` (perturbations decay at
  Ra = 1700 and grow at 1720; neutral Ra 1708.0 at H = 64 against the critical 1708). Turbulent
  Prandtl numbers and conjugate heat transfer (#192) are left for later. (#191)
- Tutorial "From build123d to heat transfer: cooling a heated block": a block on the floor of an air
  duct, from build123d (`python/examples/heated_block.py`, fixture `test/data/heated_block`) to
  `ThermalFlow` with thermal boundaries by region name, the heat flow in watts, the Nusselt number, the
  outlet temperature and the heat balance; finer grid in `scripts/68_cad_heated_block.jl`. (#191)
- Forced convection validation of `ThermalFlow`: a heated circular cylinder in cross flow at
  Re = 10, 20, 40, Pr = 0.7 (`scripts/67_heated_cylinder.jl`, a section "Forced convection: heated
  cylinder" in the heat transfer manual, and a coarse test with the steady heat balance). With the
  area `π D`, the mean Nusselt number at D = 40 is 1.6–1.8 % above Bharti et al. (2007) (as tabulated
  in arXiv:2403.02293) with the sides 20D apart (5 % blockage); at
  D = 10, wider domains lower it by about 1.2 % at 2.5 % blockage and 1.8 % at 1.25 %. The halfway staircase of the
  thermal wall makes the grid convergence irregular (within ±0.6 % for D ≥ 18 at Re = 20). The
  `nusselt` docstring now says that its default area, the number of axial links, is the area of the
  staircase: about 4D for a circle (exactly 4D in the set-up of the script), not π D. (#191)
- `write_vti` writes more arrays to the same `.vti` file with the keyword `fields`: `name => value`
  pairs where the value is a `ScalarField` (its scalar, for example a concentration), an array of the
  size of the simulation (a scalar per node) or of size `(dims..., D)` (a vector per node). A new
  method `write_vti(path, tf::ThermalFlow)` writes the density, velocity and solid mask of the flow and
  the `temperature`; its `grid` defaults to the `Grid` of the `ThermalFlow`. The extra arrays are
  written as given, also at solid nodes. GPU arrays are copied to the host. Calls without `fields` write
  the same bytes as before. (#210)
- Documentation page "Performance": the measurement protocol, the bandwidth ceiling of `2Qs + 1` bytes
  per node update, the results on Apple M2 (CPU and Metal), an NVIDIA RTX A2000 Laptop GPU and a
  rented RTX 4090 (cloud GPU), 16-bit storage, collision operators, MPI weak scaling and the CPU
  kernels. (#203)
- README, README.ja and the documentation home page: a note that the package is in maintenance mode;
  README and README.ja: a section "Validation" listing the comparisons with published results. (#210)

### Fixed

- `Simulation` (and the adjoint, for a replaced collision operator) checks the relaxation rates again
  after converting the collision operator to its precision `T`, and throws an `ArgumentError` if one is
  not strictly between 0 and 2. A viscosity valid in double precision could round to zero in `Float32`:
  `BGK(ν = 1e-9)` has `ω = 1/(1/2 + 3e-9)`, which is `2.0f0`. The message suggests `T = Float64` or a
  larger `ν`. The check covers every rate of the operators built from `ν` or `τ` (also `τ⁻` of `TRT`
  and `ωb`, `ωh` of `CentralMoment` and `Cumulant`), the operators inside `Smagorinsky` and `WALE`,
  and the rates scaled by a sponge layer. It runs once at construction; valid inputs give
  bit-identical results. (#212)
- `TRT(τ = 0.8f0)` (a `Float32` relaxation time) threw a `MethodError`. `TRT` now promotes the two
  relaxation rates to one type, and the default magic parameter is the exact `3//16`, so a `Float32`
  `τ` gives a `TRT{Float32}` (the rates of `Float64` inputs are unchanged). `Float32`, integer and
  rational `τ`, `ν` and `Λ` work with every collision operator. (#212)
- `ThermalFlow` results no longer depend on the origin of the temperature scale (°C, kelvin or an
  offset). The temperature was carried in the conservative form `∇·(T u)` while the lattice flow is
  weakly compressible, so an offset `T₀` acted as a spurious source `-T₀ ∇·u`: in the de Vahl Davis
  cavity (Ra = 10⁴, H = 32) an offset of 30 lowered Nu by 72 % and kelvin diverged. The field now
  carries `T - T₀` from its `reference` `T₀` (new `ScalarField` keyword `advect_deviation`, default
  `false`, so plain `ScalarField`s and `NernstPlanckPoisson` are unchanged bit for bit), and the
  buoyancy is computed from that deviation. `reference` defaults to `T_ref`, or to a uniform `initial`
  when `T_ref` is not given. Shifting every temperature now shifts the result to rounding
  (`scripts/69_thermal_offset.jl`); the cavity Nu at Ra = 10⁴, H = 32 moves from 2.254020 to 2.254023.
  The heat through inlets and outlets is counted from `T₀`. The advice to keep the temperature in kelvin
  is gone from the docstring and the manual, and the tutorial works in °C. (#191)

## [0.5.0] - 2026-12-19

### Breaking changes

- `DistributedSimulation` has one more type parameter, added at the end (the host buffers of the
  halo exchange). Only code that spells out all the type parameters is affected. (#45)

### Added

- `DistributedSimulation` on GPU backends (CUDA, AMDGPU, Metal): `gpu_aware = :auto | true | false`
  passes the halo buffers to a GPU-aware MPI directly or stages them through host buffers allocated
  once; `:auto` uses `MPI.has_cuda()` / `MPI.has_rocm()`. `select_device!(backend)` gives each rank
  the GPU of its node-local rank. `benchmark/mpi_weak_scaling.jl` checks against a single domain and
  prints MLUPS for weak scaling, and `test/gpu/mpi.jl` checks both halo paths on a GPU. On two
  rented RTX 4090s (cloud GPU, no NVLink), weak scaling from one to two GPUs keeps 92–94 %
  efficiency for D2Q9 at 4096² per rank and 64–70 % for D3Q19 at 256³ per rank, where the halo
  exchange takes 30–35 % of the step; the results are in `benchmark/README.md`. (#45)
- `scripts/63_cpu_kernels.jl` and a section of `benchmark/README.md` on the CPU kernels: the PoCL
  kernels vectorize the arithmetic but load the upstream values lane by lane; a plain Julia loop
  gives the same bits but only 1.24–1.38 times the speed for D2Q9 Float32 (0.96–1.47 for D3Q19
  Float32, and slower for D3Q19 Float64), so it is not used. Skipping the Guo force term when there
  is no force was tried in the kernels themselves and dropped: no change on Metal, mixed results on
  the CPU (0.57–1.70 times), and wrong results for D3Q19 open boundaries on Linux x86_64 CI that
  were not caused by out-of-bounds reads (#198). On an Apple M2, running with all 8 cores instead of
  the 4 performance cores of `-t auto` makes the current kernels 1.1–1.5 times faster in most cases;
  the troubleshooting page says so. (#119, #59)

## [0.4.0] - 2026-12-18

### Breaking changes

- More type parameters, added at the end: `Simulation` has two more (the outflow treatment and the
  array type of the stored distributions) and `NernstPlanckPoisson` one more (the electrode
  reactions). Only code that spells out all the type parameters is affected. (#63, #182, #120, #189,
  #106, #181)

### Added

- 16-bit storage of the distributions with `Float32` arithmetic:
  `Simulation(...; storage = Float16 | FP16S | FP16C)` and `storage_format`. `FP16S` and `FP16C` are
  the formats of Lehmann et al., Phys. Rev. E 106, 015308 (2022). On a rented RTX 4090 the
  bandwidth-bound cases run 1.6–2.2× faster than with `Float32` storage, and 1.1–1.6× on an Apple
  M2. Suited to unsteady flows driven by boundaries or initial conditions; not to slow flows driven
  by weak body forces or tight steady convergence, where the 16-bit resolution loses the small
  per-step changes. The adjoint, `steady_state!`, `DistributedSimulation` and `TwoPhase` refuse it.
  See "16-bit storage" in the GPU manual. (#24, #120, #189)
- Outflow treatments for low-τ open channels: `Simulation(...; outflow = AveragedOutflow())` or
  `ExtrapolatedOutflow()` remove the growth of the outflow mode that the default
  `RegularizedOutflow()` shows at low τ. The default is unchanged. (#63, #182)
- Butler–Volmer electrode reactions on the walls of `ScalarField`s: `ButlerVolmerElectrode`,
  `react!`, `set_overpotential!`, `electrode_current`, and `NernstPlanckPoisson(...; reactions)`.
  (#106, #181)
- Contact angle on the walls of `TwoPhase`: `TwoPhase(...; contact_angle = θ)` (flat walls along the
  lattice axes; edges and corners stay neutral). (#40, #184)
- Benchmark results on a rented RTX 4090 (cloud GPU): the speed baseline (`Float32` at 100–103 % of
  the copy bandwidth once the lattice exceeds the L2 cache), the GPU kernel tunings that were tried,
  and the 16-bit storage study. `benchmark/PROTOCOL.md` notes the large-cache case. (#187, #121,
  #188, #120, #189)
- Measured pressure-wave reflection of sponge layers, with recommended `sponge_layer` settings in its
  docstring (width 2–4 body sizes, factor 5–20). (#36, #183)

### Changed

- On GPUs, the `TwoGrid` kernel for stationary and moving walls reads the bounce-back value only
  where the upstream node is solid (3 % faster for D3Q19 on Apple M2, neutral on CUDA). Results are
  bit-for-bit unchanged; the CPU path is unchanged. (#121, #188)
- CI: the plotting tests run in their own job, macOS runs weekly and on tags in its own workflow,
  and package images are compiled for several CPU targets so that the cache is reused. (#180)

## [0.3.0] - 2026-12-16

### Breaking changes

- `step!` is now a method of `CommonSolve.step!` (the function that SciMLBase and
  DifferentialEquations.jl also export), so `using DifferentialEquations, LatticeBoltzmann` no longer
  makes `step!` ambiguous. Calls are unchanged, and `step!` is still exported. Methods that other
  code adds to `LatticeBoltzmann.step!` now extend `CommonSolve.step!`. CommonSolve.jl is a new
  dependency. (#156, #160)
- `steady_state!` now takes the average of two consecutive steps before each convergence check
  (when `check ≥ 2`), to remove a period-2 mode that stuck to density outlets. Converged results
  differ slightly from 0.2, and many open-boundary cases now converge where they stalled before.
  (#79, #139)
- Docstrings, error messages and warnings are now in English. Code that matches the text of an
  error or warning must be updated. (#93, #135, #138)
- More type parameters, added at the end: `Simulation` has three more (the kind of body force, the
  openings and the open-boundary values), `ScalarField` two more (boundary conditions and source)
  and `AdjointWorkspace` one more (the kind of body force). Only code that spells out all the type
  parameters is affected. (#101, #123, #102, #103, #127, #152, #165, #153, #162, #55, #134)

### Added

- Plotting extensions: with Makie (`using CairoMakie` or `GLMakie`), `fieldplot` / `fieldplot!`,
  `heatmap(sim, :vorticity)` and the other 2D plot types, 3D `volume` and Q-criterion isosurfaces,
  `mesh(geom)` for CAD meshes and `animate!` for live drawing or videos; with Plots.jl,
  `heatmap(sim, :vorticity)`, `plot(sim)`, `contourf` and `gif(sim, ...)`. Both use the new
  plotting-free `field2d` (quantities, physical coordinates with `coordinates = grid`, body
  outlines, 3D slices) and `q_criterion`. (#171, #175, #172, #174)
- `isosurface` contours a topology-optimization density, a shape SDF or any field into a closed
  triangle mesh for `write_stl`; `python/examples/optimized_to_cad.py` turns it into a build123d
  solid with inlet and outlet pipes (STEP and `geom.json`). (#52, #170)
- Per-node body force: `Simulation(...; force = array_or_function)` and `set_force!` to change the
  force between steps. (#101, #123)
- Time-dependent open boundaries: `set_velocity_bc!`, `set_density_bc!` and `set_openings!` change
  inlet velocities, outlet densities and opening velocities between steps (pulsating inflow, ramped
  start). (#152, #165)
- Inclined and partial velocity openings as sets of links (`VelocityOpening`, `openings` keyword of
  `Simulation`), for inlets on faces that are not normal to a lattice axis or cover only part of a
  face. (#153, #162)
- Force on a named CAD region: `wall_links(sim, geom, grid, name)`, `WallLinks` and
  `wall_force(sim, geom, grid, name)`. (#151, #159)
- `python/lbm_export.py import` builds a `geom.json` and per-region STL files from the STL files of
  other tools (Gmsh, multi-solid STL, one STL per patch), welding nearly coincident vertices and
  reporting holes and flipped regions. `--region` accepts `plane:` and `near:` selectors. (#154,
  #164, #153, #162)
- Physical units: `UnitConverter`, `to_lattice`, `to_physical` and `scalar_parameters`, with a
  Unitful.jl package extension that accepts and returns quantities. (#107, #110, #140)
- `ScalarField` boundary conditions (`wall_value`, `wall_flux`, `inflow`, `outflow`), a source term,
  and `set_wall_value!`, `set_wall_flux!`, `set_inflow!`, `set_source!`, `set_scalar!` and
  `boundary_flux`. (#102, #103, #127)
- Poisson solver for the electric potential (`PoissonSolver`, `solve_poisson!`, `electric_field!`;
  preconditioned conjugate gradients on the lattice, CPU and GPU), and an interface for other solvers
  (`AbstractPoissonSolver`). (#104, #131, #150, #158)
- Nernst–Planck–Poisson coupling for electric double layers and electroosmotic flow
  (`NernstPlanckPoisson`, `potential`, `electric_field`, `charge_density`). (#105, #133)
- Learned closure: `LearnedCumulant` sets the higher-order relaxation rates of the D2Q9 cumulant
  operator by a small per-node network (`StaticMLP`, `StaticDense`) that reads Lux.jl parameters, and
  can be trained a posteriori through the discrete adjoint (`closure_gradient`, `closure_features`,
  `closure_rates`, `network_parameters`, `with_network_parameters`). The adjoint also supports
  per-node body forces and `VelocityMisfit` together with `brinkman`. (#55, #134)
- Reference-data tools for 2D periodic flows: coarse graining (`block_average`, `coarse_grain`,
  `fourier_resample`), metrics (`vorticity`, `vorticity_correlation`, `decorrelation_time`,
  `energy_spectrum`), `random_velocity_field`, `kolmogorov_force`, `cell_center`, Float32 + JSON
  input and output (`write_fields`, `read_fields`), and `distribution` / `set_distribution!`.
  (#54, #118, #128)
- Documentation: tutorials (from build123d to a flow simulation, a branching pipe, a cylinder in a
  channel, 3D and GPUs, troubleshooting complex geometries), manual pages on physical units, the
  Poisson solver, electrokinetics, choosing a collision operator and troubleshooting, a logo, a
  benchmark protocol and baseline results on Apple M2 and on an NVIDIA RTX A2000 Laptop GPU. (#108,
  #124, #167, #168, #111, #125, #112, #147, #166)

### Changed

- `brinkman` can now be combined with `Smagorinsky` (forward and adjoint). `WALE` with `brinkman` is
  still an error. (#54, #128)
- The bundled Agent Skills are in English. (#94, #136)
- Comments, test names and the remaining documents under `docs/`, `test/` and `python/` are in
  English. (#97, #145, #146)
- The test suite runs in three parallel CI groups. (#137)
- A regression test checks that no function calls are left in the GPU kernels. (#91, #142)

### Fixed

- Anonymous functions on GPU kernel paths (cumulant, central-moment and recursive-regularized
  collision, open boundaries) are inlined; on CUDA they were left as separate calls. (#129, #132)
- A rarely failing allocation check of `PhaseField` in the QA tests: every allocation check now
  takes the minimum after a warm-up. (#69, #141)
- TagBot is given `contents: write` explicitly so that it can create GitHub releases. (#177, #178)

### Removed

- The legacy `notebook/lbmpoi.jl` (the old implementation is kept at tag `v0.1.0`). (#96, #144)

## [0.2.0] - 2026-12-16

First registered release: a complete rewrite of the package. The legacy implementation is kept at
tag `v0.1.0`.

- Lattices D2Q9, D3Q19 and D3Q27 for the flow, D2Q5 and D3Q7 for scalars (`ScalarField`).
- Collision operators `BGK`, `TRT`, `Regularized`, `RecursiveRegularized`, `CentralMoment` and
  `Cumulant`, and the eddy-viscosity models `Smagorinsky` and `WALE`.
- Uniform body force (Guo forcing); streaming by `TwoGrid` or in place by `EsotericPull`; `Float32`
  by default with distributions stored as deviations from the lattice weights.
- Halfway bounce-back, moving walls (`set_wall_velocity!`), interpolated bounce-back on curved walls,
  velocity and density open boundaries, sponge layers and Brinkman porous media.
- Shapes from signed distance functions, STL files and build123d CAD models
  (`python/lbm_export.py`, `geom.json`, `read_geometry`); forces on bodies (`wall_force`) and
  ParaView output (`write_vti`, `write_pvd`).
- Any KernelAbstractions backend (CPU, Metal, CUDA).
- Domain decomposition with MPI (`DistributedSimulation`, package extension).
- Conservative Allen–Cahn phase field (`PhaseField`) and experimental two-phase flow (`TwoPhase`).
- Discrete adjoint (`adjoint_gradient` with checkpointing, `steady_adjoint`, `gradient_check`),
  parameter identification, topology optimization (`TopologyDesign`, `MMA`, `topology_optimize!`)
  and shape optimization (`FourierShape`, `ShapeDesign`); an Enzyme.jl package extension for the
  collision operators other than BGK and TRT.
- Bundled Agent Skills (`LatticeBoltzmann.install_skills()`).

[Unreleased]: https://github.com/hanafsky/LatticeBoltzmann.jl/compare/v0.6.3...HEAD
[0.6.3]: https://github.com/hanafsky/LatticeBoltzmann.jl/compare/v0.6.2...v0.6.3
[0.6.2]: https://github.com/hanafsky/LatticeBoltzmann.jl/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/hanafsky/LatticeBoltzmann.jl/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/hanafsky/LatticeBoltzmann.jl/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/hanafsky/LatticeBoltzmann.jl/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/hanafsky/LatticeBoltzmann.jl/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/hanafsky/LatticeBoltzmann.jl/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/hanafsky/LatticeBoltzmann.jl/releases/tag/v0.2.0
