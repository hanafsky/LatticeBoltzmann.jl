```@meta
CurrentModule = LatticeBoltzmann
```

# From an optimized design back to CAD

A topology optimization ([`topology_optimize!`](@ref)) ends with a density on the lattice, and a
shape optimization with the parameters of a signed distance function. Neither one can be
manufactured or fed into the next design step as it is. This tutorial turns the result into a
closed STL surface with `isosurface`, reads it into
[build123d](https://github.com/gumyr/build123d) as a solid and combines it with other CAD
parts. It then checks the round trip: the flow is computed again on the exported shape with
sharp walls, and the result is compared with the porous model used during the optimization.

The numbers come from `scripts/54_optimized_shape_to_stl.jl` (output in
`notebooks/54_optimized_shape_to_stl.md`, Apple M2, double precision).

## 1. Contouring a design

`isosurface(field, grid; level, inside)` returns a [`TriangleMesh`](@ref) of the region where a
node field lies above (or below) `level`. Write it with [`write_stl`](@ref):

```julia
mesh = isosurface(field, grid; level = 0.5)   # the region where field > 0.5
iswatertight(mesh)                            # true
write_stl("design.stl", mesh)
```

- **Closed by construction.** Every cube of nodes is split into the same six tetrahedra and the
  field is interpolated linearly on each one (marching tetrahedra). Neighbouring cubes share
  their face diagonals, and each vertex is identified by the lattice edge it lies on, so the
  mesh is a closed, consistently oriented surface with outward normals. Where the region
  reaches the edge of the domain, it is cut off by the faces of the domain box, so it is
  closed there too.
- **Physical coordinates.** Node `I` sits at `position(grid, I)`, the cell centre, and the mesh
  stays inside the box from `grid.origin` to `grid.origin + dims * grid.spacing`. Pass the
  same `Grid` as the simulation (or one in mm for CAD) and the STL lines up with it.
- **Exact at the nodes.** A node is inside the mesh exactly when its value is strictly beyond
  `level`, so `solid_mask(mesh, grid)` on the same grid gives back the thresholded nodes. A
  node exactly at the level counts as outside. Each vertex is kept at least 1% of its lattice
  edge away from the nodes at the ends of the edge, so no two vertices coincide, also after
  rounding to single precision in a binary STL as long as the coordinates are within about
  10⁴ spacings of the origin (`isosurface` warns otherwise).
- **2D designs are extruded.** A 2D field needs `extrude = (zmin, zmax)` and gives a slab with
  flat caps.

For a topology optimization there is a method that prepares the field:

```julia
mesh = isosurface(design, γ, sim; grid = Grid(size(sim); spacing = 0.5), extrude = (0.0, 10.0))
```

It encloses the fluid (`phase = :fluid`, the default; `phase = :solid` encloses the solid;
nodes exactly at the threshold count as solid, so the two meshes are complementary).
Inside the design domain it contours the filtered density ([`filtered_density`](@ref)) at the
threshold `design.η` of the projection: this selects the same nodes as the physical density
at the threshold of the projection, but the filtered field changes more slowly between nodes,
so the interpolated surface is smoother. Nodes outside the design domain take their role in
`sim`: solid nodes are solid, and the other ones (open-boundary nodes) are fluid. Note that
[`physical_density`](@ref) alone returns `γ` unchanged outside the design domain, which is
usually the starting value of the optimization and not 0 or 1.

For a shape optimization, contour the shape itself. The SDF is sampled at the nodes of any
grid you choose, so it can be finer than the flow lattice:

```julia
shape = FourierShape((0.0, 0.0), 6.0, (0.4145, 0.0062, 0.1274, -0.0028))
mesh = isosurface(shape, Grid((96, 96); origin = (-12.0, -12.0), spacing = 0.25);
                  extrude = (0.0, 2.0))
```

This shape keeps the area `π R²` by construction; the cross-section of the mesh is within
3.0e-3, 6.8e-4, 1.7e-4 and 4.0e-5 of it at spacings 1, 0.5, 0.25 and 0.125 (second order).
For a sphere the volume error is 2.0e-2, 5.0e-3 and 1.3e-3 at 5, 10 and 20 spacings per
radius.

## 2. The double pipe, round trip

The design is the double pipe of Borrvall & Petersson in a wide domain (90 × 60 nodes, volume
fraction 1/3, continuation `q = 0.01 → 0.1` and `β = 1 → 8`; the problem of
`scripts/20_topology_optimization.jl`). After 80 iterations (30 s) the two pipes merge into
one in the middle.

The fluid region is exported with a spacing of 0.5 mm and split into patches by plane: the
triangles in the plane of the inlets (x = 0.5 mm), the triangles in the plane of the outlets
(x = 46.5 mm) and the rest. Each patch is written as its own STL and handed to
`lbm_export.py import`, which writes the `geom.json` that [`read_geometry`](@ref) reads:

```julia
grid2 = Grid((n1 + 3, n2 + 3); spacing = 0.5)
mesh = isosurface(design, γ, sim; grid = grid2, extrude = (-1.0, 1.5))
mkpath("stl")
tris = [ntuple(v -> mesh.vertices[f[v]], 3) for f in mesh.faces]
onplane(t, x) = all(p -> abs(p[1] - x) < 1e-6, t)
write_stl("stl/inlet.stl", TriangleMesh(filter(t -> onplane(t, 0.5), tris)))
write_stl("stl/outlet.stl", TriangleMesh(filter(t -> onplane(t, 46.5), tris)))
write_stl("stl/wall.stl", TriangleMesh(filter(t -> !onplane(t, 0.5) && !onplane(t, 46.5), tris)))
```

```sh
uv run python/lbm_export.py import stl/wall.stl stl/inlet.stl stl/outlet.stl -o geom \
    --unit mm --kind inlet=inlet --kind outlet=outlet
```

The mesh has 10,996 triangles. `lbm_export.py import` welds no vertices (the patches share
them exactly) and `read_geometry` accepts it. The slab is computed again in 3D (D3Q19, one
node in z, periodic) on a grid with the original origin and spacing:

```julia
geom = read_geometry("geom")
grid3 = Grid((n1 + 3, n2 + 3, 1); spacing = 0.5)
sim3 = Simulation(D3Q19(), (n1 + 3, n2 + 3, 1); collision = TRT(ν = 0.1), T = Float64,
                  shape = geom, grid = grid3, velocity_bc, density_bc)
```

Build the grid with the original origin and spacing; `Grid(geometry; spacing)` would align it
with the bounding box of the mesh instead. The extrusion reaches 2 spacings beyond the 3D grid in
z, so the links along z never hit the caps. The open-boundary nodes are the nodes of the
original problem, and they agree with `region_nodes(geom, grid3, "inlet")`. The solid nodes are
the same in every layer, and inside the design domain they are the nodes where the physical
density is at most 0.5.

The pressure drop (mean pressure just inside the inlets, relative to the outlets):

| Model | Pressure drop | vs. porous |
|---|---|---|
| Porous, as optimized (D2Q9, Brinkman) | 5.742e-3 | |
| Porous, design made binary (`α = αmax = 0.25` in the solid) | 6.970e-3 | +21% |
| Porous, design made binary (`α = 1.9` in the solid) | 8.696e-3 | +51% |
| Staircase walls (D2Q9, halfway bounce-back) | 1.0336e-2 | +80% |
| Staircase walls from the STL (D3Q19, halfway bounce-back) | 1.0336e-2 | +80% |
| Sharp walls from the STL (D3Q19, interpolated bounce-back) | 9.709e-3 | +69% |

The same shape with sharp walls has a 69% larger pressure drop than the porous model reports.
Most of the gap is the porous model itself: with `αmax = 0.25` the "solid" lets fluid through,
and grey nodes add more. Making the design binary accounts for 21%, and a nearly impermeable
porous solid (`α = 1.9`) for 51%. The interpolated walls follow the 0.5 contour between nodes,
which gives a 6% smaller pressure drop than staircase walls on the same solid nodes. The D3Q19
slab and the D2Q9 computation agree to 3e-5. So evaluate an optimized design with sharp walls
before you trust its objective; ranking designs with the porous model is a separate question
that this example does not answer.

## 3. Into build123d

`python/examples/optimized_to_cad.py` reads the STL of the fluid region (extruded to 10 mm),
makes it a solid and builds a part around it:

```sh
uv run python/examples/optimized_to_cad.py channel.stl out --wall 3 --extension 10 --geom out/geom
```

1. `Mesher().read` makes one planar face per triangle and sews them
   (`BRepBuilderAPI_Sewing`) into a solid. `clean()` (`ShapeUpgrade_UnifySameDomain`) then
   merges coplanar neighbours: the 10,996 triangles become 566 faces, because the two caps
   become single faces and the vertical walls become strips.
2. The openings are the planar faces on the two ends of the bounding box along x. Each one is
   extended outwards by a straight pipe of 10 mm, and the pipes are fused with the channel.
3. The fluid is cut out of a block that adds 3 mm of material around the channel. The result
   is one valid solid, a manifold plate with the optimized channel inside.
4. `fluid.step` and `part.step` are written. With `--geom` the channel without the pipes is
   exported with `lbm_export.export_geometry` (openings on the low end `inlet`, on the high
   end `outlet`).

Reading the `geom.json` written by build123d back into Julia gives the same solid nodes and
the same pressure drop as the path above, to within 3e-16. The whole script takes 6 to 12 s with
`uv run`, about 1.6 s of it in the sewing and 0.5 s in the booleans.

## Limits

- **Size.** Every triangle becomes a B-rep face before the merge. Sewing took 3.2 s for 18,552
  triangles and 32 s (1.8 GB) for 73,992 triangles (contours of 3D spheres on 32³ and 64³ lattices).
  `clean()` hardly reduces curved 3D surfaces. A 128³ design has about 300,000 triangles (0.2 s
  in `isosurface`, 15 MB of STL), which is beyond comfortable sewing. Coarsen the field or
  decimate the mesh first.
- **Facets.** Curved walls stay faceted at the scale of the lattice spacing. The solid is fine
  for booleans, 3D printing and machining, but it is not a smooth surface to edit. For a smooth
  model, trace the contour in CAD or fit surfaces to the mesh. Features thinner than the lattice
  spacing are lost.
- **Corners.** The linear interpolation cuts corners of 90° between nodes into small chamfers
  (half a spacing), for example where an inlet meets a wall: in the 2.5 mm thick slab of
  section 2 the two inlets have 23.75 mm² instead of 25 mm² (in the 10 mm thick channel of
  section 3, 95 mm² instead of 100 mm²).
- **The objective.** The porous model of the optimization and the sharp walls give different
  numbers (section 2). Check the exported shape with sharp walls.

The full reference of `isosurface` is in [Boundaries and geometry](@ref).
