```@meta
CurrentModule = LatticeBoltzmann
```

# From build123d to a flow simulation

This tutorial takes a geometry drawn in CAD all the way to a flow simulation:

1. build the fluid region with [build123d](https://github.com/gumyr/build123d) (Python),
2. export one STL file per boundary region and a `geom.json` file with
   `python/lbm_export.py`,
3. read them in Julia, turn the geometry into solid nodes and open-boundary nodes,
4. run the flow, compute the force on the cylinder by the name of its region and write
   ParaView files.

The example is a channel with a cylinder in it: the channel of the Schäfer–Turek
benchmark (2.2 × 0.41 m, cylinder of diameter 0.1 m centred at (0.2, 0.2)), extruded to a
depth of 0.2 m. The depth is not part of the benchmark, so the numbers below cannot be
compared with its reference values; the [Cylinder in a channel](@ref) tutorial does the
two-dimensional benchmark properly.

The Python part is not run when this documentation is built. Its output is in the
repository under `test/data/channel_cylinder/`, and the Julia part below reads it from there,
so you can follow the Julia part without installing build123d.

## 1. The geometry in build123d

The script is `python/examples/channel_cylinder.py`. Its core is short:

```python
from build123d import Align, Axis, Box, Cylinder, GeomType, Pos
from lbm_export import Region, export_geometry, on_plane

LENGTH, HEIGHT, DEPTH = 2.2, 0.41, 0.2
DIAMETER, CENTER = 0.1, (0.2, 0.2)

def build_fluid():
    """The fluid region: the channel with the cylinder cut out. Coordinates are meant in m."""
    channel = Box(LENGTH, HEIGHT, DEPTH, align=Align.MIN)
    cylinder = Pos(CENTER[0], CENTER[1], 0) * Cylinder(
        DIAMETER / 2, DEPTH, align=(Align.CENTER, Align.CENTER, Align.MIN)
    )
    return channel - cylinder

export_geometry(
    build_fluid(),
    "test/data/channel_cylinder",
    regions={
        # selected by a predicate
        "inlet": Region("inlet", where=on_plane(x=0.0)),
        # selected by a build123d selector
        "outlet": Region("outlet", select=lambda faces: faces.sort_by(Axis.X)[-1]),
        # a wall with its own name: the curved surface of the cylinder
        "cylinder": Region("wall", select=lambda faces: faces.filter_by(GeomType.CYLINDER)),
    },
    # the default unit of build123d is mm, but the numbers of this shape are in m
    unit="m",
    tolerance=1e-3,
    angular_tolerance=0.2,
    name="channel_cylinder",
)
```

Things to notice:

- The solid that is exported is the **fluid region** itself (the channel minus the
  cylinder). This is the default, `interior="fluid"`. For an obstacle in an open flow you can
  instead export the obstacle and pass `interior="solid"`.
- Each boundary face belongs to exactly one **region**. A region has a name and a kind
  (`"wall"`, `"inlet"` or `"outlet"`); `Region("inlet", ...)` creates a region of kind
  `inlet`. Faces are chosen with a predicate (`where=`, here `on_plane(x=0.0)`) or with a
  build123d selector (`select=`). Every face that is not chosen goes to the default region
  `wall`.
- The surface of the cylinder is a region of kind `wall` with its own name, `cylinder`. It
  is a wall like the others in the simulation, but its name lets the Julia side compute the
  force on it alone (section 6).
- `unit` says what the coordinates mean. build123d works in millimetres by default; this
  shape was drawn with numbers in metres, so `unit="m"`.
- `tolerance` is the largest distance between the curved surfaces and their triangles, in
  model units. Keep it well below the grid spacing you plan to use (about 0.05–0.1 of it).

The script declares its Python dependencies (pinned versions of build123d and its
OpenCascade bindings) in its header, so [uv](https://docs.astral.sh/uv/) can run it
directly:

```
$ uv run python/examples/channel_cylinder.py test/data/channel_cylinder
test/data/channel_cylinder: 268 triangles, volume 0.178832 (CAD 0.178829)
  inlet    inlet       2 triangles, area 0.082 (CAD 0.082)
  outlet   outlet      2 triangles, area 0.082 (CAD 0.082)
  cylinder wall      126 triangles, area 0.0628058 (CAD 0.0628319)
  wall     wall      138 triangles, area 2.66832 (CAD 2.66829)
```

The volume and the areas of the triangle mesh are printed next to the exact values from
the CAD kernel, which is a quick check that the tessellation is fine enough.

A STEP or BREP file from another CAD program can be exported from the command line,
choosing planar faces on the sides of the bounding box as open boundaries:

```
$ uv run python/lbm_export.py export part.step out/part \
      --unit mm --tolerance 0.05 --region inlet=xmin --region outlet=xmax
$ uv run python/lbm_export.py check out/part
```

## 2. What the export contains

```
test/data/channel_cylinder/
├── geom.json     metadata: unit, regions, bounding box, volume, ...
├── inlet.stl     binary STL, one file per region
├── outlet.stl
├── cylinder.stl
└── wall.stl
```

The regions together form one closed, consistently oriented (watertight) surface. The
exporter checks this on the single-precision vertices that it writes and refuses to write
anything otherwise. For each planar region, `geom.json` also records the plane and its
outward normal, which is how the Julia side finds the open-boundary nodes. The format is
specified in `docs/geom_json.md` in the repository.

## 3. Reading the geometry in Julia

```@example cad
using LatticeBoltzmann
using Printf

dir = joinpath(pkgdir(LatticeBoltzmann), "test", "data", "channel_cylinder")
geom = read_geometry(dir)
```

[`read_geometry`](@ref) checks again that the regions together are watertight. Regions are
looked up by name with [`region`](@ref):

```@example cad
inlet_region = region(geom, "inlet")
(inlet_region.kind, inlet_region.plane)   # kind, and (point, outward normal) of the plane
```

## 4. The grid

The grid spacing `h` is given in the units of the geometry (metres here). The grid covers
the bounding box of the shape plus one layer of nodes on each side; these extra nodes are
solid and close the domain behind the walls and the open boundaries.

To keep this page fast, it uses a coarse grid, `h = 0.02`, which puts only 5 nodes across
the cylinder. Section 7 shows what finer grids give.

```@example cad
h = 0.02
grid = Grid(geom; spacing = h)
solid = solid_mask(geom, grid)                 # true outside the fluid region
inlet = region_nodes(geom, grid, "inlet")      # fluid nodes next to the inlet plane
outlet = region_nodes(geom, grid, "outlet")
@printf("grid %s, fluid nodes %d, inlet nodes %d, outlet nodes %d\n",
        size(grid), count(!, solid), count(inlet), count(outlet))
```

Nodes sit at the centres of the grid cells. With `h = 0.02` the channel height
0.41 is 20.5 cells, so the top wall does not lie halfway between two nodes. That is fine
here because the walls are placed by interpolated bounce-back (next section), which uses the
true distance from each node to the surface. With plain solid nodes (halfway bounce-back) the
wall would be moved to the nearest cell face.

## 5. Setting up the flow

The simulation works in lattice units: the spacing is 1 and the time step is 1. The
cylinder is `D = 0.1 / h` cells across. With a lattice inflow speed `ū` (keep it below
about 0.1 so the flow stays nearly incompressible), the viscosity follows from the Reynolds
number:

```@example cad
Re = 20
ū = 0.04                      # inflow speed in lattice units
D = 0.1 / h                   # diameter of the cylinder in cells
ν = ū * D / Re                # kinematic viscosity in lattice units
τ = 3ν + 1 / 2                # relaxation time
(; D, ν, τ)
```

`shape = geom` places the walls of the mesh at their true positions (interpolated
bounce-back); adding `interpolated = false` would keep only the solid nodes, with
stair-cased halfway walls. The open
boundaries are functions of the node indices that return a value on boundary nodes and
`nothing` elsewhere. The initial velocity is set to the inflow velocity to avoid a strong
pressure wave at the start.

```@example cad
sim = Simulation(D3Q19(), size(grid);
                 collision = TRT(ν = ν),
                 shape = geom, grid = grid,                       # walls from the mesh
                 velocity = (I...) -> (ū, 0, 0),                   # initial field
                 velocity_bc = (I...) -> inlet[I...] ? (ū, 0, 0) : nothing,
                 density_bc = (I...) -> outlet[I...] ? 1 : nothing)
nothing # hide
```

## 6. Running, forces and ParaView output

The force on the cylinder alone is found by the name of its region. [`wall_links`](@ref)
collects the links from fluid nodes to solid nodes that cross the surface of the cylinder
first; [`wall_force`](@ref) sums the momentum exchange over those links. Finding the links
searches the mesh, so do it once and reuse the result:

```@example cad
cylinder = wall_links(sim, geom, grid, "cylinder")
```

A link belongs to the region of the triangle it crosses first, which is also the triangle
that sets its wall distance in interpolated bounce-back. Bodies that share solid nodes with
a wall are therefore still separated: here the cylinder touches both side walls, and the
diagonal links at those corners that cross the cylinder before the side wall count for the
cylinder. (`wall_force(sim, geom, grid, "cylinder")` does the same in one call, building the
links every time.)

Now run 2000 steps, writing a VTK file and printing the drag coefficient every 500 steps.
The coefficient uses the diameter times the depth (`0.2 / h` cells) as reference area.
[`wall_force`](@ref) returns the force in lattice units, which is what the coefficient needs.

```@example cad
outdir = mktempdir()
files, times = String[], Int[]
depth = 0.2 / h
for frame in 1:4
    step!(sim, 500)
    push!(files, write_vti(joinpath(outdir, "channel_$frame.vti"), sim; grid = grid))
    push!(times, sim.nsteps)
    F = wall_force(sim, cylinder)
    @printf("step %4d  C_D = %.3f\n", sim.nsteps, 2F[1] / (ū^2 * D * depth))
end
pvd = write_pvd(joinpath(outdir, "channel.pvd"), files, times)
readdir(outdir)
```

Open `channel.pvd` in ParaView to step through the frames. `write_vti` writes the density,
the velocity and a `solid` flag as cell data; passing `grid` puts the cells at their
physical coordinates, so the result overlays the original CAD model.

The mass flux through the inlet and the outlet should balance once the start-up transient
has left the domain:

```@example cad
u, ρ = velocity(sim), density(sim)
flux(mask) = sum(ρ[I] * u[I, 1] for I in CartesianIndices(mask) if mask[I])
(inflow = flux(inlet), outflow = flux(outlet))
```

## 7. Results on finer grids

The run above is a demonstration of the workflow: 2000 steps are less than one flow-through
time (the channel is 112 nodes long and the flow moves 0.04 nodes per step), and 5 nodes
across the cylinder are too few. The script `scripts/48_wall_force_by_region.jl` runs the
same set-up for four flow-through times on finer grids (single precision, Metal GPU; the
set-up of `scripts/31_tutorial_figures.jl`, with the force on the region `cylinder`):

| `h` | grid | nodes across the cylinder | ``\tau`` | ``C_D``, halfway | ``C_D``, interpolated |
|---|---|---|---|---|---|
| 0.02 | 112 × 23 × 12 | 5 | 0.530 | 5.5451 | 5.8258 |
| 0.01 | 222 × 43 × 22 | 10 | 0.560 | 6.8055 | 6.6831 |
| 0.005 | 442 × 84 × 42 | 20 | 0.620 | 6.7920 | 6.7182 |

All runs are steady: between the last two samples, half a flow-through time apart, the
drag coefficient changes by less than 2e-5.

**`h = 0.02` is under-resolved.** The cylinder is only 5 nodes across and ``\tau = 0.53`` is
close to 1/2. In addition, the nodes of the top row sit exactly on the top wall
(y = 0.41) and are classified as solid, so the fluid region has 2.3 % fewer nodes than the
CAD volume implies; with halfway bounce-back the top wall moves to y = 0.40 and the channel
becomes 2.4 % narrower. Its drag coefficients are far from those of the finer grids. From
`h = 0.01` (10 nodes across the cylinder) on, the results settle: from `h = 0.01` to
`h = 0.005` the drag coefficient changes by 0.2 % with halfway and by 0.5 % with
interpolated bounce-back, and the two wall treatments agree to about 1–2 %.

Selecting the solid nodes of the cylinder instead (those within 0.08 of its axis and
between the side walls, passed to `wall_force(sim, body)`) gives a drag coefficient that is
1.2–1.4 % lower at `h = 0.02`, 0.4–0.5 % at `h = 0.01` and 0.2 % at `h = 0.005`. The
difference is the diagonal links at the corners where the cylinder meets the side walls:
they end on solid nodes behind the side walls, outside that selection, but they cross the
cylinder first. Their share of the links shrinks in proportion to `h`.

This geometry is the two-dimensional benchmark extruded in z with a depth chosen for this
example, so **there is no reference value to compare with**. The numbers also differ from the
two-dimensional benchmark (5.58): the inflow here is uniform rather than parabolic, and the
side walls at z = 0 and z = 0.2 confine the flow further. They only show how the result
depends on the resolution and on the wall treatment.

![Speed in the mid-plane z = 0.1 for h = 0.01 after four flow-through times](../assets/tutorials/cad_midplane_speed.svg)

The figure shows the speed in the mid-plane of the channel for `h = 0.01`. The walls slow
the flow down near them, so the flow in the middle of the channel becomes faster than the
uniform inflow speed.

## Your own geometry

**Fluid region or obstacle.** Export the fluid region (`interior="fluid"`) when the flow is
bounded by walls (ducts, channels, manifolds). For a body in a large domain, export the body
with `interior="solid"` and build the domain around it in Julia; [`region_nodes`](@ref)
works only for `interior="fluid"`, so the open boundaries are then set with plain index
functions such as `(i, j, k) -> i == 1 ? (ū, 0, 0) : nothing`.

**Region names.** Names may contain letters, digits, `_` and `-` (not starting with `-`),
and must be unique when upper and lower case are ignored. The name and the kind are
separate: you can have two inlets `inlet_a` and `inlet_b` of kind `inlet`, or a wall called
`cylinder`. Give every body whose force you want its own region of kind `wall`: forces are
evaluated by region name ([`wall_links`](@ref), [`wall_force`](@ref)), and the open-boundary
nodes are chosen by region name ([`region_nodes`](@ref)). For a geometry whose body is not a
region of its own, select the solid nodes of the body and pass them to
`wall_force(sim, body)`. On the command line, `--region inlet_a=xmin` infers the kind from
the start of the name; otherwise write `--region left:inlet=xmin`.

**Open boundaries.** [`region_nodes`](@ref) needs a planar region whose normal is along a
coordinate axis. The open-boundary nodes must form a flat layer with exactly one ordinary
fluid neighbour along the axis (the inward direction), and nothing fluid outside it;
otherwise `Simulation` throws an `ArgumentError` that names the offending node. In this example
the inlet and the outlet cover whole sides of the bounding box with straight channel behind
them, which satisfies these rules. An inlet that is inclined, curved, or only part of a side
(a branch, a hole in a wall) is given instead by name with the `openings` keyword,
`openings = ("inlet" => VelocityOpening((ū, 0, 0)),)`, which works on the links that cross the
region and has none of these rules; see [Openings: inclined inlets and partial openings](@ref)
and the tutorial [A branching pipe: pulsating inflow and forces on the junction](@ref).
The outlet still needs a density boundary on a face normal to an axis.
Open boundaries also have stability limits; see
[Complex geometries: troubleshooting](@ref).

**Watertightness.** The exporter refuses to write a mesh that is not closed and
consistently oriented, and `read_geometry` checks it again. If the export fails, check that
the shape is a single closed solid (for example that a boolean operation did not leave a
shell or a gap) before exporting.

**STL files from another tool.** A surface meshed elsewhere (Gmsh, a multi-solid ASCII STL
written for snappyHexMesh, one STL file per patch) has no `geom.json`, and its patches may not
share their border vertices exactly. `lbm_export.py import` makes the directory that
[`read_geometry`](@ref) reads: each solid name of a multi-solid file, or the name of a file
with a single solid, becomes a region name,
`--kind NAME=KIND` sets the kind (regions not given are walls), `--rename PATCH=NAME` renames or
merges patches, and `--unit` gives the unit of the coordinates, which STL does not record.

```sh
$ uv run python/lbm_export.py import channel.stl -o out/channel --unit m \
      --kind inlet=inlet --kind outlet=outlet
$ uv run python/lbm_export.py import inlet.stl outlet.stl top.stl bottom.stl -o out/duct \
      --unit mm --kind inlet=inlet --kind outlet=outlet --rename top=wall --rename bottom=wall
```

Vertices closer than the weld tolerance (by default 1e-6 times the size of the model, enough
for coordinates written with 7 significant digits; `--weld-tol` to change it) are merged, and
where a vertex of one patch lies on an edge of its neighbour (a T-junction) the triangle is
split. If the surface is still not closed (or has duplicated triangles, or a separate closed
part whose normals point inwards), nothing is written and the error lists each hole
with its position, size and width and the regions next to it, names regions whose normals point
the wrong way (`--flip NAME` reverses them), and says whether a larger `--weld-tol` can close a
narrow seam. A seam where two patches approximate the same curve by different polygons, with
edges shorter than the gap, is unlikely to be closed by welding; mesh the surface again with matching divisions
along the border.

**Tessellation tolerance.** Use a linear tolerance of about 0.05–0.1 of the grid spacing.
The fixture used here has 1e-3, which is 0.1 of the spacing for `h = 0.01` and 0.2 of it for
`h = 0.005`; for a production run at the finer spacing, export again with a smaller
tolerance.

**Resolution.** Choose the spacing from the smallest feature that matters for the flow (here
the cylinder). With interpolated bounce-back and 10 nodes across the cylinder, the steady
benchmark of [Cylinder in a channel](@ref) is within 1.9 % of its reference value, and the
drag in this tutorial within 0.5 % of the result with 20 nodes; 5 nodes are clearly not
enough. Then check the relaxation time and the Mach number
as in section 5; the [Complex geometries: troubleshooting](@ref) page lists what to look at
when the simulation diverges.

**Units.** The geometry stays in its own units; only `h` converts it to nodes. To relate
lattice units to physical ones, match the Reynolds number as above. If you need physical
times, a lattice time step corresponds to ``\Delta t = (u_\text{lattice} / U) \, h`` for
a physical speed ``U``.
