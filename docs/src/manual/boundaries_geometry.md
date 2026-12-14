```@meta
CurrentModule = LatticeBoltzmann
```

# Boundaries and geometry

The edges of the domain are periodic unless something else is set. Walls are made of
solid nodes with halfway bounce-back, and a wall can move. Curved walls are placed at
their true position by interpolated bounce-back, using a signed distance function or a
triangle mesh (STL, or a CAD export from [build123d](https://github.com/gumyr/build123d)).
Open boundaries prescribe a velocity (inlet) or a density (outlet), and a sponge layer
damps waves near an outlet. A porous medium is modelled by a Brinkman drag term.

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

## Triangle meshes (STL)

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["geometry/stl.jl"]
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
schemes, moving and interpolated walls, sponge layers, porosity and `DistributedSimulation`
(where the array or function uses global indices). Two combinations throw an
`ArgumentError`: open boundaries, at construction (the open-boundary reconstruction does not
include a force), and the adjoint (`adjoint_gradient` and related functions), when it is
called.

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
