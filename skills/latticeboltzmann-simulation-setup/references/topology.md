# Brinkman porosity model and topology optimization

Numbers and results are those in notebooks/20_topology_optimization.md (Apple M2, double precision, D2Q9, TRT).
Optimization of a body shape set by a few parameters (porosity from an SDF, or interpolated bounce-back) is in
references/shape-optimization.md.

## Brinkman porosity model (`brinkman`)

`Simulation(...; brinkman = α)` applies the drag force `-α ρ u` with the per-node inverse permeability `α`.
`α = 0` is plain fluid. A large `α` is a porous medium that hardly lets flow through (an approximation of a solid).

- `α` is a number, an array with the same dims as the lattice, or a function of the indices. The range is `0 ≤ α < 2` (the upper limit in lattice units.
  Outside it you get `ArgumentError`). Set it to 0 at open-boundary nodes (otherwise `ArgumentError`).
- You can reset it later with `set_inverse_permeability!(sim, α)` (the distributions stay as they are). For this,
  give `brinkman` at construction (`brinkman = 0` if it starts as pure fluid). The current value is
  `inverse_permeability(sim)`.
- Can be combined with `Smagorinsky` (adjoint too). Cannot be combined with `WALE` (`ArgumentError`).
- A simulation with `α = 0` gives the same distributions as one without it (notebooks/20).
- Accuracy (notebooks/20, a 34-node channel against the analytic solution of the Brinkman equation): the relative error is 2.4e-4 (`α = 0.002`) to
  2.2e-2 (`α = 1.9`) with TRT, and 1.4e-3 to 7.5e-2 with BGK. With larger `α` the boundary layer becomes thinner than the lattice spacing, and the error grows.
- Since `α` is below 2, a weak flow remains inside the solid (with `α = 0.2` the flow rate is 6e-3 times that of pure fluid).
  If you need a sharp wall, use `solid`.

## Topology optimization

Build the inverse permeability from the design variable `γ` (same dims as the lattice, 1 is fluid, 0 is solid), and minimize an objective of the steady flow
under a volume fraction constraint. The smallest runnable example is scripts/topology_pipe_bend.jl.

1. Build `Simulation` with `brinkman = 0`, `T = Float64`, CPU, `TwoGrid` (the adjoint conditions.
   references/adjoint.md). Use `velocity_bc` for the inflow and `density_bc` for the outflow.
2. `design = TopologyDesign(sim; radius, αmax, q = 0.1, β = 1, η = 0.5, fluid, solid)`.
   The map is a cone density filter (`radius`) → tanh Heaviside projection (`β`, `η`) → interpolation
   `α = αmax q (1 - γ̄) / (q + γ̄)`. `αmax < 2`. Fix the nodes just inside the inflow and outflow to fluid with `fluid`.
3. Choose the objective. For the pressure drop use `pressure_objective(sim, region)` (put the column just inside the inflow in `region`.
   The open-boundary nodes themselves are not counted). Others: `BrinkmanDissipation()`, `FlowRate`, `KineticEnergy`.
4. `topology_optimize!(γ, sim, objective, design; volume, iterations = 50, steady, adjoint, callback)`.
   One iteration is: set `α` → `steady_state!` → `steady_adjoint` (from the previous adjoint variable) →
   `design_gradient` → `mma_update!` (MMA with one constraint). It returns per-iteration `value` (the value before the update),
   `volume`, `change` and `converged`.
5. Evaluate the final design by running `steady_state!(sim)` to the steady state and then `objective_value(sim, objective)`.

You can also use the parts alone: `physical_density`, `inverse_permeability(design, γ)`,
`design_gradient(design, γ, r.brinkman_field)`, `volume_fraction`, `volume_gradient`,
`MMA(n; move = 0.2)` and `mma_update!`.

### Taking the result to CAD (STL) and checking it with sharp walls (notebooks/54)

- `mesh = isosurface(design, γ, sim; grid = Grid(size(sim); spacing = h), extrude = (zmin, zmax))` gives a closed
  `TriangleMesh` of the fluid (`phase = :solid` for the solid). It contours `filtered_density` at `design.η` (same nodes as
  `physical_density` at the projection threshold, smoother surface). Nodes outside the design domain follow `sim`: solid nodes
  are solid, open-boundary nodes are fluid. Do not contour `physical_density` alone: it returns `γ` unchanged outside the
  design domain (the starting value, e.g. 1/3 on the walls).
- 2D designs need `extrude`; 3D designs must not pass it. Coordinates are those of `grid` (cell centres, box from `origin` to
  `origin + dims * spacing`). `write_stl(path, mesh)`; then `python/examples/optimized_to_cad.py` reads it into build123d as a
  solid (sewing one face per triangle; about 1.7 s for 11k triangles, 32 s for 74k).
- For `read_geometry`, split the triangles into inlet / outlet / wall STLs by plane and run `lbm_export.py import`
  (scripts/54_optimized_shape_to_stl.jl, `split_patches`). Rebuild the 3D grid with the original origin and spacing
  (not `Grid(geometry; spacing)`), and for a 2D design extrude 2 spacings beyond a periodic z range.
- The porous objective is optimistic. Double pipe 90×60: pressure drop 5.74e-3 porous, 9.71e-3 with interpolated bounce-back
  on the exported shape (+69%), 1.03e-2 with staircase walls (+80%). Evaluate the final design with sharp walls.

### Continuation and local optima (notebooks/20)

- `design.q` and `design.β` can be changed during the iterations (inside `callback`). notebooks/20
  starts with `q = 0.01` and switches to `0.1` at iteration 25, and raises `β` 1 → 2 → 4 → 8. Right after a switch the objective jumps
  (values before and after a switch cannot be compared).
- The wide (150×100) double pipe merged into one pipe at the center only when started with `q = 0.01 → 0.1`. Starting with
  `q = 0.1` from the beginning, it stayed as two pipes, a local optimum with 41% larger pressure drop.
- Each iteration of the optimization loop caps the number of forward and adjoint iterations, so the sensitivities are approximate at first
  (out of 80 iterations, both converged in 11 to 50).

### Record of results and limitations (notebooks/20)

- The gradient of the whole optimization loop agrees with finite differences recomputed to the steady state to 5.5e-8 (50×50) and 2.9e-8 (100×100).
- pipe bend (100×100, volume fraction 0.25): at both Re ≈ 2.7 and Re ≈ 33, the result was a straight pipe connecting the inflow and outflow diagonally.
  It did not become a circular arc. 80 iterations take 1 to 1.5 minutes.
- double pipe (volume fraction 1/3): two straight pipes in the square (100×100) domain, merging pipes in the wide (150×100) domain.
- The comparison with Borrvall & Petersson (2003) only compares shapes by eye. The objective values were not compared with the paper
  (the objective definition and the outflow boundary condition differ. The paper also prescribes the velocity at the outflow). The original paper was not consulted.
  The interpolation formula, the volume fraction, and that the merging shape is the minimum for the wide (1.5 × 1) double pipe were confirmed in secondary sources
  (docs/references.md). That the pipe bend curves when inertia matters was confirmed in Alexandersen (2023). Its Re guide
  (based on the maximum inflow velocity and the width: nearly straight at 10, curved at 100) does not contradict Re ≈ 33 here (about 50 with the same definition).
- Shape changes with `αmax` (only 0.25 was used) or `q`, 3D, and GPU have not been tried.
