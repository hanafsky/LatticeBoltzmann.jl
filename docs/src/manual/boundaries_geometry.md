```@meta
CurrentModule = LatticeBoltzmann
```

# Boundaries and geometry

The edges of the domain are periodic unless something else is set. Walls are made of
solid nodes with halfway bounce-back, and a wall can move. Curved walls are placed at
their true position by interpolated bounce-back, using a signed distance function or a
triangle mesh (STL, or a CAD export from [build123d](https://github.com/gumyr/build123d)).
Open boundaries prescribe a velocity (inlet) or a density (outlet), and a sponge layer
raises the viscosity near an outlet, which helps open boundaries stay stable and damps
vortices before they leave; it damps short pressure pulses much more than long ones (see
[Sponge layers](@ref)). A porous medium is modelled by a Brinkman drag term.

A density outlet keeps a period-2 oscillation bound to the outlet: the distributions
alternate in sign from node to node along the outlet normal and from step to step, the
amplitude is set by the start-up transient and hardly decays (`1 - |λ|` is about 1e-10 to
1e-3 per step, depending on `U/ν` at the outlet). The one-step change of a steady
run therefore never drops to round-off, and a large amplitude (starting from rest) shifts
the mean flow near the outlet. [`steady_state!`](@ref) removes it by averaging two
consecutive steps (`TwoGrid` only); when stepping by hand, average two consecutive states
taken with [`distribution`](@ref) and put back with [`set_distribution!`](@ref) (with
`EsotericPull` the raw arrays of odd and even steps have different layouts), or start from
the inflow profile to keep the amplitude small (issue #79, `scripts/43_steady_open_boundary.jl`).
With `outflow = AveragedOutflow()` or `ExtrapolatedOutflow()` the oscillation decays
(`|λ|` about 0.98 per step).

## Treatment of the outflow

The `outflow` keyword of [`Simulation`](@ref) chooses how the density boundary nodes are
rebuilt ([`AbstractOutflow`](@ref)). The oscillation above is the low-``U/\nu`` end of the mode
that grows above the stability limit of the outflow: one step multiplies it by a real negative
eigenvalue that passes below -1 as ``U/\nu`` rises (`scripts/60_outflow_stabilization.jl`).

| `outflow` | how the boundary node is rebuilt | steady solution | limit of ``U/\nu`` |
|---|---|---|---|
| [`RegularizedOutflow`](@ref) (default) | normal velocity from the incoming distributions (regularized boundary condition) | reference | 5–8 (`BGK`, regularized operators), 18–22 (`TRT`, ``\Lambda = 3/16``) |
| [`AveragedOutflow`](@ref) | the same normal velocity, averaged with that of the previous step | unchanged (agrees to rounding) | 15–22 (`BGK`), 10–15 (`Regularized`), 30–45 (`TRT`, ``\Lambda = 3/16``); no growth up to 45 (`RecursiveRegularized`) |
| [`ExtrapolatedOutflow`](@ref) | non-equilibrium extrapolation from the inner neighbour | changes next to the boundary (about `1e-3` of the maximum velocity at the boundary node) | no growth up to 45 (`BGK`, `Regularized`, `RecursiveRegularized`, `TRT` with ``\Lambda = 3/16``) |
| [`AbsorbingOutflow`](@ref) | the density follows a leaving pressure wave and relaxes to the given one | unchanged once settled | as `AveragedOutflow` |

The limits were measured in a 2D uniform flow at ``\tau`` = 0.506–0.524. The construction
warning uses the lower end of each range; for `TRT` with a smaller ``\Lambda`` it uses 15 for
all of them (measured without growth at the outflow up to 15).

These options are only available with `streaming = TwoGrid()`, and none works with the
adjoint or [`DistributedSimulation`](@ref) (`ArgumentError`). They do not change the
velocity inflow, whose limit with `TRT` stays at 10–14; there, a [`sponge_layer`](@ref) behind
the inflow is still needed.

```julia
sim = Simulation(D2Q9(), (nx, ny); collision = Regularized(ν = 0.004), solid = wall,
                 velocity_bc = inflow, density_bc = outlet, velocity = profile,
                 outflow = ExtrapolatedOutflow())   # U/ν = 15 at the outflow, no sponge layer
```

### Pressure waves

The LBM is weakly compressible, and a fixed density at the outlet reflects a pressure wave almost completely (92 % of a plane pulse), as
does a velocity inlet. After a sudden start, or when a body sheds vortices, waves then run between the two for a long time and show in
the drag. `outflow = AbsorbingOutflow()` lets them leave (about 1 % of a plane pulse comes back):

```julia
sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = ν), shape = Sphere((4D, 4D), D / 2),
                 velocity_bc = (i, j) -> i == 1 ? (U, 0.0) : nothing,
                 density_bc = (i, j) -> i == nx ? 1.0 : nothing, outflow = AbsorbingOutflow())
```

For a cylinder in a uniform stream at Re = 100, the oscillation of the drag fell from 3 to 10 times that of an incompressible reference to within 1 % of it
with 32 or 64 cells across the cylinder, and 11 % above it with 16 (`benchmark/README.md`). Use it when the time history of a force matters, or to shorten the start-up. It is not meant
for an outlet whose pressure is prescribed in time, because the boundary follows the given density slowly. A sponge layer does not
replace it: it damps vortices and short waves, not long pressure waves.

## Grid

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["geometry/grid.jl"]
Private = false
```

## Shapes from signed distance functions

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["geometry/sdf.jl", "geometry/links.jl"]
Private = false
```

### Viscosity and the wall position

The default interpolation (linear Bouzidi) places the wall slightly differently for different viscosities in lattice units, also with `TRT`. The error falls at second order in the grid spacing, but on coarse
grids a permeability then depends on `ν`, which it should not in slow flow. [`CentralInterpolation`](@ref) removes this:

```julia
sim = Simulation(D3Q19(), dims; collision = TRT(ν = 1 / 6), shape, force = (g, 0, 0),
                 wall_interpolation = CentralInterpolation())
```

Error of the drag on a cubic array of spheres (volume fraction 0.216) against Zick & Homsy, for `ν` = 0.02, 1/6 and 0.5 (`scripts/73_viscosity_independent_walls.jl`):

| Walls | 16 nodes per period | 32 nodes per period |
|---|---|---|
| halfway (`interpolated = false`) | +1.6 % for every `ν` | +2.4 % for every `ν` |
| `BouzidiInterpolation()` (default) | −0.9, −3.4, −7.8 % | −0.03, −0.8, −2.2 % |
| `CentralInterpolation()` | −0.5 % for every `ν` | +0.1 % for every `ν` |

The tutorial [Permeability of a porous medium](@ref) uses it. It needs [`TRT`](@ref) at a fixed `Λ` (with `BGK` a dependence remains) and slow flow. Other parts of a set-up can still depend on `ν`: in a duct between two density boundaries
`ν` = 0.5 gave a pressure drop 1 % lower than 1/6 with these walls and with halfway walls alike; keep `ν` at 1/6 or below there. It costs about as much as the default on the CPU and ran 1.2 to 1.4 times as fast on an Apple M2 GPU. It is not available with
[openings](@ref "Openings: inclined inlets and partial openings"), the adjoint and [`DistributedSimulation`](@ref) (`ArgumentError`). It has been validated for slow flow; for other
flows the default is the one the validation cases use.

## Triangle meshes (STL)

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["geometry/stl.jl"]
Private = false
```

### Meshes from node fields

[`isosurface`](@ref) goes the other way: it turns a node field (an optimized design, a sampled
shape) into a closed mesh to write as STL. See [From an optimized design back to CAD](@ref).

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["geometry/isosurface.jl"]
Private = false
```

## CAD geometry

The exchange format written by `python/lbm_export.py` is specified in `docs/geom_json.md`
in the repository. `lbm_export.py export` writes it from a build123d or STEP shape, and
`lbm_export.py import` from STL files of another tool (Gmsh, a multi-solid ASCII STL as written
for snappyHexMesh, or one STL file per patch): the solid names (or, for a file with a single
solid, the file name) become the region names,
vertices that nearly coincide are welded, T-junctions on the borders between patches are closed,
and a surface that is still not closed is reported with the position, size and width of each
hole.

```sh
uv run python/lbm_export.py import model.stl -o model --unit mm \
    --kind inlet=inlet --kind outlet=outlet
```

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["geometry/cad.jl", "geometry/wall_links.jl"]
Private = false
```

## Open boundaries that change in time

The values of the open boundaries can be replaced between steps, for a pulsating inflow, an
oscillating pressure or a smooth start. The set of boundary nodes is fixed when the
`Simulation` is built; only the values change.

- [`set_velocity_bc!(sim, f)`](@ref set_velocity_bc!) and [`set_density_bc!(sim, f)`](@ref set_density_bc!)
  take a function as at construction (a value at every boundary node of that kind, `nothing`
  elsewhere). Its values become the *base* values. The function is evaluated on the host at
  every non-solid node, and the values of the boundary nodes are copied to the backend in one copy.
- `set_velocity_bc!(sim; scale = s)` and `set_density_bc!(sim; scale = s)` multiply the base
  values by `s` (for the density, the deviation `ρ - 1`, i.e. the pressure). Nothing is evaluated
  on the host and nothing is transferred: on a GPU this is one small kernel over the boundary
  nodes, cheap enough for every step (scripts/51_time_dependent_open_bc.jl, a 192×48×48 D3Q19
  channel on an Apple M2 GPU: +0.02 ms on a step of 1.62 ms. Stepping one step at a time already
  costs 1.62 ms against 1.39 ms per step for `step!(sim, n)`, from the synchronization at the end
  of each `step!`).
- `set_openings!(sim; scale = s)` multiplies the velocities of all velocity openings.

The value given before the step from time `n` to `n + 1` is the value at time `n + 1` (the
boundary node is rebuilt at the new time). Openings, like moving walls, act during streaming:
give them the value at the midpoint `n + 1/2` (by analogy with moving walls; not yet checked
against an analytic solution).

A pulsating inflow with a smooth start from rest (`Tr` steps). The `Simulation` is built with zero
velocities on the inlet, so that the distributions of time 0 are at rest there too (only the given
values change later, not the distributions of the current time); the profile then becomes the base
with `scale = 0`:

```julia
nx, ny, U, ω, Tr = 200, 42, 0.05, 2π / 4000, 2000
wall(i, j) = j == 1 || j == ny
inflow(i, j) = i == 1 && !wall(i, j) ? (6U * (j - 1.5) * (ny - 0.5 - j) / (ny - 2)^2, 0.0) : nothing
rest(i, j) = inflow(i, j) === nothing ? nothing : (0.0, 0.0)
outflow(i, j) = i == nx && !wall(i, j) ? 1.0 : nothing
sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.02), solid = wall,
                 velocity_bc = rest, density_bc = outflow, sponge = sponge_layer(nx, 30, 4))
set_velocity_bc!(sim, inflow; scale = 0)
for n in 0:19_999
    t = n + 1                                       # the time at the end of this step
    ramp = t < Tr ? (1 - cos(π * t / Tr)) / 2 : 1.0
    set_velocity_bc!(sim; scale = ramp * (1 + 0.3 * sin(ω * t)))
    step!(sim)
end
```

Womersley flow (scripts/51_time_dependent_open_bc.jl): a channel driven by a pressure difference
`cos(ωt)` between two density boundaries (`set_density_bc!(sim; scale = cos(ω * t))`, Womersley
number 4) matches the analytic solution with a relative L2 error of 3.2e-3, 6.5e-4, 1.5e-4 and
3.7e-5 at 8, 16, 32 and 64 nodes across the half width (second order in diffusive scaling).
Giving the values of time `n + 1/2` or `n` instead of `n + 1` raises the error at 16 nodes to
9.1e-4 and 1.4e-3. With the Womersley profile given at a velocity inlet every step (a function,
since the shape of the profile changes in time), the pressure gradient in the channel matches the
analytic one to 1.2e-4 at 32 nodes. Flow that reverses through a velocity boundary has not been
checked for stability, and the stability warning of construction is not repeated when the values
change: keep the largest velocity of the run within the limits of [`Simulation`](@ref).

The adjoint ([`steady_adjoint`](@ref), [`adjoint_gradient`](@ref), also with `checkpoints`) uses
the values held while it runs, constant in time; the history of the values is not recorded. A
[`DistributedSimulation`](@ref) supports both forms (functions of the global indices, called on
every rank; the scale path adds one collective call).

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["open_values.jl"]
Private = false
```

## Openings: inclined inlets and partial openings

`velocity_bc` and `density_bc` rebuild the distributions of a flat layer of nodes, so the face must
be normal to a coordinate axis. An inlet that is inclined, curved, or only part of a face (a side
branch, a hole in a wall) is given instead with the `openings` keyword: an opening is the set of
links from fluid nodes to solid nodes that cross it, and each such link is the interpolated
bounce-back of a wall moving at the inflow velocity. The rim of an opening may touch the walls.
Openings need interpolated bounce-back (`shape`).

In build123d, export the inflow face as a region of kind `inlet`, whatever its orientation. Here a
square duct with a side branch at 45° (the fixture `test/data/branch_duct` is built the same way by
`python/examples/inclined_openings.py`):

```python
import math
from build123d import Align, Box, Cylinder, Pos, Rot
from lbm_export import Region, export_geometry, normal_along, on_plane

a = (-math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4))    # along the branch, outwards
duct = Box(4.0, 1.0, 1.0, align=Align.MIN)
branch = Pos(1.85, 0.5, 0.65) * Rot(0, -45, 0) * Cylinder(0.25, 1.3, align=(Align.CENTER, Align.CENTER, Align.MIN))
export_geometry(
    duct + branch, "branch_duct",
    regions={
        "inlet": Region("inlet", where=on_plane(x=0.0)),
        "branch": Region("inlet", where=normal_along(a)),     # the inclined end cap of the branch
        "outlet": Region("outlet", where=on_plane(x=4.0)),
    },
    unit="m", tolerance=0.01,
)
```

In Julia, give each inlet by name with a [`VelocityOpening`](@ref): a velocity tuple, or a function of
the point of the opening (in the units of the CAD file) for a profile. Keep a density boundary on an
outlet face normal to an axis: velocity openings fix the velocity, not the pressure.

```julia
geom = read_geometry("branch_duct")
grid = Grid(geom; spacing = 0.05)
outlet = region_nodes(geom, grid, "outlet")
U = 0.02
a = (-cos(π / 4), 0.0, sin(π / 4))
sim = Simulation(D3Q19(), size(grid); collision = TRT(ν = 0.05), shape = geom, grid,
                 openings = ("inlet" => VelocityOpening((U, 0.0, 0.0)),
                             "branch" => VelocityOpening(.-U .* a)),
                 density_bc = (I...) -> outlet[I...] ? 1.0 : nothing)
steady_state!(sim; tol = 1e-8)
```

For shapes other than CAD geometries (SDF shapes, 2D), the key of an opening is a function of the
point where a link crosses the surface, returning whether that point belongs to the opening:

```julia
cut = HalfSpace((0.6, 0.5), (-1.0, tan(π / 6)))     # an inlet cut at 30°
oncut(x) = abs(sdf(cut, x)) < 1e-9
openings = (oncut => VelocityOpening(x -> (6U * x[2] * (1 - x[2]), 0.0)),)
```

Accuracy (scripts/49_inclined_openings.jl): for Poiseuille flow through an inlet inclined at 30°, the
velocity error converges at second order in the L2 norm and at first order in the maximum norm (the
maximum sits at the corners where the opening meets a wall, as at the corners of the regularized
outlet); the flow rate is delivered to within 0.3–1 % with 8 nodes across. A pressure opening on
links (anti-bounce-back) was tried and is not provided as a feature (an experimental, unexported
`LatticeBoltzmann.PressureOpening` is kept): its error near the opening does not decrease with
refinement. The corrections compared in scripts/50_pressure_openings.jl did not fix this on inclined
openings (they diverge there, fail to converge, or converge more slowly than first order), so give the outlet as a face
normal to a coordinate axis with `density_bc`.

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["geometry/openings.jl"]
Private = false
```

## Body forces

The keyword `force` of [`Simulation`](@ref) sets a body force density. A tuple such as
`force = (1e-5, 0)` is the same on every node. An array of shape `(dims..., D)`, or a
function of the node indices that returns a tuple, gives a force that varies from node to
node, for example buoyancy or an electric force. Both enter through Guo's forcing term, and
`velocity(sim)` includes the half-step shift `F/(2ρ)` with the force of each node (as for the
uniform force, `ρu = Σ c f + F/2`).

```julia
L = 64
k = 2π / L
sim = Simulation(D2Q9(), (4, L); collision = TRT(ν = 0.1), T = Float64,
                 force = (i, j) -> (1e-6 * sin(k * (j - 1)), 0.0))   # Kolmogorov forcing
step!(sim, 30_000)
```

[`set_force!`](@ref) replaces the force between steps. Whether the force is uniform or per
node is fixed when the `Simulation` is built: pass an array or a function (for example
`zeros(dims..., D)`) to `force` if the force will vary in space later. On a GPU, an array of
the simulation's own array type (such as `similar(sim.u)`) is copied on the device without
going through the host. A per-node force keeps two arrays of `D` numbers per node, so that
`velocity(sim)` still refers to the force of the last step until the next `step!`.

A per-node force works with every collision operator, the turbulence models, both streaming
schemes, moving and interpolated walls, open boundaries, sponge layers, porosity and
`DistributedSimulation` (where the array or function uses global indices). `topology_optimize!`, and the
adjoint of a simulation with open boundaries, refuse it with an `ArgumentError`.

### Body forces and open boundaries

With `velocity_bc` or `density_bc` the force must be per node; a nonzero tuple is refused. A force that is the
same everywhere is then `force = (i, j) -> (1e-5, 0.0)`. The boundary nodes are rebuilt with the force that acts on
them in that step. With ``\mathbf{n}`` the inward normal, the mass relation of the
regularized boundary condition becomes

```math
\rho\,(1 - \mathbf{u}\cdot\mathbf{n}) = \sum_{\mathbf{c}_q\cdot\mathbf{n} = 0} f_q
  + 2 \sum_{\mathbf{c}_q\cdot\mathbf{n} < 0} f_q - \tfrac{1}{2}\,\mathbf{F}\cdot\mathbf{n},
```

because the distributions entering a node carry the momentum ``\rho\mathbf{u} - \mathbf{F}/2``. A
column of fluid at rest between a closed `velocity_bc` and a `density_bc` stays at rest to rounding.

A density boundary imposes the pressure ``p = (\rho - 1)/3``. If the force has a component along its face, give the
density the hydrostatic profile, ``\partial\rho/\partial x = 3 F_x`` along the face; where the flow is close to parallel to
the normal, a constant density contradicts it and drives a spurious flow near the boundary (see [Buoyancy with an inlet and an outlet](@ref)).

A linear friction `-γ ρ u`, uniform or per node, is the Brinkman drag described under
[Porous media (Brinkman)](@ref) (`brinkman = γ`, with `0 ≤ γ < 2`) and can be combined with a per-node force.

## Sponge layers

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["sponge.jl"]
Private = false
```

## Porous media (Brinkman)

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["porosity.jl"]
Private = false
```
