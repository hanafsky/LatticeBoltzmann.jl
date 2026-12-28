# Walls, shapes, open boundaries, force evaluation

## Walls (solid nodes)

- Pass `solid` a `Bool` array, or a function that takes indices and returns a `Bool`.
- The wall lies **halfway** between a solid node and a fluid node (halfway bounce-back). If `j == 1` and `j == ny` are solid,
  the channel width is `ny - 2` and the distance from the wall is `j - 3/2`.
- The edges of the domain are periodic. To make a closed box, make the edge nodes solid.

## Moving walls

- At construction: `wall_velocity = (i, j) -> j == ny ? (U, 0) : nothing` (called for each solid node).
- To change it during the run: call `set_wall_velocity!(sim, f)` between steps. For the step from time `n-1 → n`,
  give the velocity at the midpoint time. Writing to `sim.u` directly skips the kernel re-selection and the checks.

```julia
nx, ny, U, ω = 32, 32, 0.05, 2π / 1000
sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.1),
                 solid = (i, j) -> j == 1 || j == ny)
for n in 1:1000
    set_wall_velocity!(sim, (i, j) -> j == ny ? (U * sin(ω * (n - 0.5)), 0) : nothing)
    step!(sim)
end
```

- On a GPU, every `set_wall_velocity!` transfers data from the host. On a CPU, a simulation with moving walls
  has a branch and is slower than with stationary walls (benchmark/README.md).
- In the moving-wall correction `6 w_q ρ_w (c_q·u_w)`, the wall density is fixed to the reference density `ρ_w = 1` (the node density is not used).
  An earlier version used the node density. With it, the lid-driven cavity diverged after tens of thousands to hundreds of thousands of steps, and
  the mass increased or decreased when the lid velocity was not uniform (issue #83, notebooks/25). So keep the fluid density close to 1: in a Couette
  flow with a uniform density ρ0, the velocity that the wall gives the fluid is `U/ρ0` (5% smaller at ρ0 = 1.05).
- When a flat, lattice-aligned wall moves tangentially, mass is conserved (even if the lid velocity varies along the wall, the total mass is conserved
  as long as the velocities match at both ends of the moving section). Moving a staircase-shaped curved wall has not been checked.

## Curved walls: `shape` and interpolated bounce-back

Passing `shape` determines the solid nodes from the shape and uses interpolated bounce-back with the distance to the wall
(linear Bouzidi) (the default of `interpolated` is `true`). The drag on a cylinder is closer to the reference value than with halfway (notebooks/07).

- Permeability or drag in slow flow: use `TRT` and `wall_interpolation = CentralInterpolation()`. With the default the result depends on `ν` in lattice
  units (cubic sphere array, 16 nodes per period: −0.9 to −7.8 % for ν = 0.02 to 0.5; central: −0.5 % for every ν). Not with `openings`, the adjoint or `DistributedSimulation`.
  Worked example, also from a 3D image (`solid = image`, one node per voxel can be tens of percent off, so use 3 nodes per voxel edge, `repeat(image; inner = (3, 3, 3))`, with `TRT(ν = 0.01, Λ = 0.01)`, and compare 2 and 3 on a crop; do not use `Λ = 0.01` without splitting; splitting converges to the staircase, not to the smooth pores): docs, tutorial
  "Permeability of a porous medium".
- Coordinates: `grid = Grid(dims; origin, spacing)`. Node `I` is at the cell center
  `origin + (I - 1/2) * spacing`. If `grid` is omitted, it is `Grid(dims)`.
- SDF shapes: `Sphere(center, radius)` (a circle in 2D), `Box(lo, hi)`, `HalfSpace(point, normal)`,
  `Cylinder(center, radius; axis = 3)` (3D, infinitely long). Combine them with `∪`, `∩`, `\`, `!`.
- If both `solid` and `shape` are given, their union is taken. Walls given by `solid` stay halfway.
- Constraints: interpolated bounce-back cannot be combined with moving walls or `EsotericPull()` (the adjoint works). Adding `interpolated = false` to `shape`
  gives halfway walls, and these constraints do not apply. `interpolated = true` or `grid` without `shape` is not allowed.

```julia
nx, ny = 200, 82
grid = Grid((nx, ny); origin = (-0.5, -1.0))     # the center of node (i, j) is at (i - 1, j - 1.5)
shape = Sphere((40.0, 40.0), 10.0) ∪ Box((100.0, 30.0), (110.0, 50.0))
sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.04), grid, shape,
                 solid = (i, j) -> j == 1 || j == ny, force = (1e-6, 0))
```

## STL and CAD (build123d) shapes

- STL: `mesh = read_stl(path)` (`TriangleMesh`). Check it with `iswatertight(mesh)` and `bounding_box(mesh)`, and voxelize it with
  `solid_mask(mesh, grid)`. `shape = mesh` also gives interpolated bounce-back. Meshes are 3D only.
- build123d: `python/lbm_export.py` writes one STL per region and `geom.json` (format in docs/geom_json.md).
  Read them in Julia with `geom = read_geometry(dir)`. `grid = Grid(geom; spacing = h)` gives a lattice that covers the shape,
  `solid_mask(geom, grid)` gives the solid nodes, and `region_nodes(geom, grid, "inlet")` gives the nodes for an open boundary
  (only planar regions whose normal is along a coordinate axis). The full workflow is in scripts/09_build123d_to_flow.jl.
- STL from another tool (Gmsh, multi-solid ASCII STL for snappyHexMesh, one STL per patch): make the directory with
  `uv run python/lbm_export.py import model.stl -o dir --unit mm --kind inlet=inlet --kind outlet=outlet`
  (solid names of a multi-solid file, or the file name of a single-solid file, become region names; `--rename PATCH=NAME` renames or merges patches; regions without `--kind` are walls).
  It welds nearly coincident vertices (`--weld-tol`, default 1e-6 of the model size), closes T-junctions, and if the surface is
  still open lists each hole with its position, size and width; `--flip NAME` reverses a region with inward normals
  (scripts/52_stl_import.jl). `read_geometry` itself needs bit-identical shared vertices and stops with "not watertight".
- Inclined, curved or partial inlets (a side branch, a hole in a wall): give the region by name with
  `openings = ("inlet" => VelocityOpening(u),)` (needs `shape`; `u` is a tuple or a function of the point in CAD units).
  The links that cross the region get the bounce-back of a wall moving at `u`, so no flat axis-aligned face is needed.
  Keep a `density_bc` outlet on an axis-aligned face: velocity openings alone leave the mean density drifting.
  For SDF shapes the key is a function of the point where a link crosses the surface, returning whether it is on the opening
  (scripts/49_inclined_openings.jl).
- The force on a named `wall` region (export each body as a region of its own, e.g. `"cylinder": Region("wall", select=...)`):
  `cylinder = wall_links(sim, geom, grid, "cylinder")` once, then `wall_force(sim, cylinder)`. A link from a fluid node to a solid node
  belongs to the region of the triangle it crosses first, so a body touching a wall is still separated (scripts/48_wall_force_by_region.jl).

```julia
geom = read_geometry("channel_cylinder")       # directory with geom.json and one STL per region
grid = Grid(geom; spacing = 0.01)
solid = solid_mask(geom, grid)
inlet, outlet = region_nodes(geom, grid, "inlet"), region_nodes(geom, grid, "outlet")
ū = 0.04
sim = Simulation(D3Q19(), size(grid); collision = TRT(ν = 0.04), solid,
                 velocity = (I...) -> (ū, 0, 0),
                 velocity_bc = (I...) -> inlet[I...] ? (ū, 0, 0) : nothing,
                 density_bc = (I...) -> outlet[I...] ? 1 : nothing)
cylinder = wall_links(sim, geom, grid, "cylinder")   # the links of the wall region "cylinder", built once
step!(sim, 1000)
F = wall_force(sim, cylinder)                        # force on the cylinder alone (lattice units)
```

## Open boundaries

`velocity_bc` (prescribes a velocity) and `density_bc` (prescribes a density; the pressure is `p = (ρ - 1)/3`). Both are functions
that take indices and return a value at a boundary node and `nothing` elsewhere. The boundary nodes are reconstructed every step
(regularized boundary condition).

Placement rules (breaking them throws an `ArgumentError`):

- Put the boundary nodes on a flat face. Along the axes, exactly one neighbour is an ordinary fluid node (that direction is inward).
- The outside of the face must not be fluid. With an inflow and an outflow at the two ends, the periodicity across those ends is cut.
- A body force must be per node (`force` as an array or a function); a nonzero tuple is rejected. A density boundary fixes the pressure: if the force has a component along its face, give the hydrostatic profile (`∂ρ/∂x = 3 F_x` along the face) instead of a constant, or a spurious flow appears near it. Walls that touch the boundary must be stationary.
- Do not give both on one node. Exclude the wall nodes (`solid`) from the boundary: `i == 1 && !wall(i, j)`.

### Changing the values in time: `set_velocity_bc!`, `set_density_bc!`, `set_openings!`

The boundary nodes are fixed at construction; the values can change between steps (pulsating inflow,
oscillating pressure, a ramped start).

- `set_velocity_bc!(sim, f)` / `set_density_bc!(sim, f)`: `f` as at construction (a value at every
  boundary node of that kind, `nothing` elsewhere, otherwise `ArgumentError`). Its values become the base.
  Evaluated on the host at every non-solid node, then one copy of the boundary values to the backend.
- `set_velocity_bc!(sim; scale = s)` / `set_density_bc!(sim; scale = s)`: `s` times the base (for the
  density, `ρ = 1 + s (ρ_base - 1)`, i.e. the pressure is scaled). No host work, no transfer: use this every
  step on a GPU (profile × `sin(ωt)`, ramps).
- `set_openings!(sim; scale = s)`: all velocity openings times `s` (passed to the kernel by value).
- Time: before the step `n → n + 1` give the open-boundary value at time `n + 1` (checked against the
  Womersley solution in scripts/51_time_dependent_open_bc.jl: second order; `n + 1/2` or `n` is worse).
  Openings act like moving walls: give the value at `n + 1/2` (by analogy, not checked).

```julia
nx, ny, U, ω, Tr = 200, 42, 0.05, 2π / 4000, 2000
wall(i, j) = j == 1 || j == ny
inflow(i, j) = i == 1 && !wall(i, j) ? (6U * (j - 1.5) * (ny - 0.5 - j) / (ny - 2)^2, 0.0) : nothing
rest(i, j) = inflow(i, j) === nothing ? nothing : (0.0, 0.0)
outflow(i, j) = i == nx && !wall(i, j) ? 1.0 : nothing
## Start from rest: build with zero inlet velocities (the distributions of time 0 follow the values given at
## construction), then make the profile the base with scale 0
sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.02), solid = wall,
                 velocity_bc = rest, density_bc = outflow, sponge = sponge_layer(nx, 30, 4))
set_velocity_bc!(sim, inflow; scale = 0)
for n in 0:9_999
    t = n + 1                                            # time at the end of this step
    ramp = t < Tr ? (1 - cos(π * t / Tr)) / 2 : 1.0      # smooth start
    set_velocity_bc!(sim; scale = ramp * (1 + 0.3 * sin(ω * t)))
    step!(sim)
end
```

- The construction-time stability warning (`U/ν`) is not repeated: keep the largest velocity of the run
  within the limit. Reversed flow through a velocity boundary has not been checked for stability.
- The adjoint (also with `checkpoints`) uses the values held while it runs (constant in time; no history).
  `DistributedSimulation` supports both forms (functions of global indices, called on every rank).
- The density scale must keep `ρ` positive (`ArgumentError`).

### Stability limit (lattice Reynolds number `U/ν`)

When the ratio of the flow speed `U` at the boundary to `ν` is large, a checkerboard mode attached to the boundary grows and the simulation diverges.
The limit depends little on the relaxation time. Values measured in a 2D channel (notebooks/14):

| Operator | Density outflow | Velocity inflow |
|---|---|---|
| BGK | 7–8 | no growth up to 30 |
| Regularized | 5–6 | no growth up to 30 |
| RecursiveRegularized | 6–7 | no growth up to 30 |
| TRT (Λ = 3/16) | 18–22 | 10–14 |
| TRT (Λ = 1/24) | 8–10 | 14–18 |

A `@warn` is issued at construction when the limit is exceeded, as far as this can be known at construction. The limits of `CentralMoment`, `Cumulant`
and the turbulence models have not been measured, and no warning is issued for them. The 3D limits have not been measured either.

### Sponge layer

When the limit is exceeded, raise the viscosity before the boundary. `sponge_layer(n, width, factor; axis = 1, power = 2)` returns a function
that raises the viscosity factor from 1 to `factor` over the `width` nodes before the upper end (index `n`) of axis `axis`.

```julia
nx, ny, ν = 200, 42, 0.004
wall(i, j) = j == 1 || j == ny
U = 0.05                                   # U/ν = 12.5 exceeds the BGK outflow limit
inflow(i, j) = i == 1 && !wall(i, j) ? (U, 0.0) : nothing
outlet(i, j) = i == nx && !wall(i, j) ? 1.0 : nothing
sim = Simulation(D2Q9(), (nx, ny); collision = BGK(ν = ν), solid = wall,
                 velocity = (i, j) -> (U, 0.0), velocity_bc = inflow, density_bc = outlet,
                 sponge = sponge_layer(nx, 20, 5))   # viscosity up to 5 times over the 20 nodes before the outflow
```

- Without the layer, this example warns at construction (`U/ν = 12.5` against the BGK outflow limit of 7).
- Choose the factor so that `U/(ν × factor)` at the boundary is well below the limit (notebooks/14 chose the factor that makes `U/(ν × factor)` at the boundary 3).
- With TRT (Λ = 3/16), if the inflow limit is also exceeded, put a layer on the inflow side too. `sponge` also accepts an array of factors or
  your own function (taking indices and returning the factor).
- The viscosity differs inside the layer, so place the bodies or cross-sections you want to measure outside it. The layer makes the run 5–10% slower (notebooks/14).
- Recommended (docstring of `sponge_layer`, scripts/59_sponge_reflection.jl): `width` 2–4 times the size of the body whose wake
  leaves through the outlet, `factor` 5–20, the default `power = 2`. The layer damps by viscosity only: it removes vortices and
  short waves but is not an acoustic absorber (a plane pressure pulse of half width 10 nodes was still reflected with amplitude
  0.67 with `width = 80`, `factor = 50`). Raising `factor * ν` above about 0.16 adds little damping. In Schäfer–Turek 2D-2 the
  drag and lift maxima changed by less than 0.3% with or without a layer.

### Treatment of the outflow: `outflow`

Instead of a layer, the density boundary nodes themselves can be treated differently (`TwoGrid()` only; not with the adjoint or `DistributedSimulation`):

| `outflow` | Steady solution | Outflow limit `U/ν` (2D, notebooks/60) |
|---|---|---|
| `RegularizedOutflow()` (default) | reference | as in the table above |
| `AveragedOutflow()` | unchanged | 15–22 (BGK), 10–15 (Regularized), 30–45 (TRT Λ = 3/16), no growth up to 45 (RecursiveRegularized) |
| `ExtrapolatedOutflow()` | changes next to the outflow (about `1e-3` of the maximum velocity at the boundary node) | no growth up to 45 |
| `AbsorbingOutflow()` | unchanged once settled | as `AveragedOutflow()`; also lets pressure waves leave (a plane pulse is reflected by about 1 % instead of 92 %) |

```julia
sim = Simulation(D2Q9(), (nx, ny); collision = BGK(ν = ν), solid = wall,
                 velocity = (i, j) -> (U, 0.0), velocity_bc = inflow, density_bc = outlet,
                 outflow = ExtrapolatedOutflow())   # no warning and no layer needed for U/ν = 12.5
```

- `AbsorbingOutflow(; time)`: for external flows where the time history of the drag matters, and for a shorter start-up. `time` is the averaging
  time in steps (default `3 L / c_s`). Do not use it with a pressure prescribed in time: the outlet follows `set_density_bc!` over about `time` steps.
- It does not change the velocity inflow: a TRT inflow above its limit still needs a layer on the inflow side.

## Force evaluation: `wall_force`

`wall_force(sim, body)` is the force that the fluid exerts on the body, computed by the momentum exchange method (lattice units,
momentum per step). The drag coefficient is `C_D = 2 F_x / (ρ U² L)` (in 2D, `L` is the diameter).

- `body` selects only the solid nodes of the body: `issolid(sim) .& (box around the body)`. Do not include walls.
- For a CAD geometry (`read_geometry`), use the name of a `wall` region instead: `wall_force(sim, wall_links(sim, geom, grid, "cylinder"))`.
  Regions of kind `inlet`/`outlet` and a `DistributedSimulation` raise an `ArgumentError`.
- Keep the body away from open boundaries (links leaving open-boundary nodes are not counted).
- Only available with `streaming = TwoGrid()` and stationary walls. It copies the distributions to the host, so calling it every step is slow.
- Example: scripts/cylinder_open_boundary.jl.
