# `geom.json`: exchange format for CAD geometry (format version 1)

This document specifies the format used to hand geometry made in CAD (build123d) over to
LatticeBoltzmann.jl. The writer is `python/lbm_export.py` (`export` from a CAD shape, `import`
from STL files of other tools; see [Geometry imported from STL](#geometry-imported-from-stl)); the
reader is the voxelization on the Julia side. The Julia side depends only on the files described in this document, not on the
build123d API.

## Overview

One shape is one directory.

```
channel_cylinder/
├── geom.json     metadata (specified in this document)
├── inlet.stl     one binary STL per region
├── outlet.stl
├── cylinder.stl
└── wall.stl
```

The shape is a **closed surface**. Its inside is either the region where the fluid flows or an
obstacle in the fluid (`interior`). The surface is split into non-overlapping **regions**, and each
region has a boundary kind (`wall`, `inlet`, `outlet`). build123d cannot write a name for each face
into an STL, so each region goes into its own STL file, and the names and kinds are written in
`geom.json`.

## Coordinates and units

- Right-handed Cartesian coordinates. The coordinates are the CAD model coordinates as they are,
  without rotation, translation or scaling (in build123d, Z is up). Which axis is taken as the flow
  direction is not specified.
- STL has no units. The unit of the coordinates is given in `unit`. `unit_to_m` is the number of
  metres in one such unit: physical coordinate [m] = STL coordinate × `unit_to_m`.
- All lengths, areas and volumes in `geom.json` are in `unit` and its square and cube
  (not multiplied by `unit_to_m`).
- Angles are in radians.
- The mapping onto the lattice (origin and lattice spacing) is not part of this format. The reader
  decides it.

## STL file conventions

- **Binary STL** (an 80-byte header, the triangle count as `UInt32`, 50 bytes per triangle,
  little-endian). The file size is exactly `84 + 50 n` bytes.
- The header is an ASCII description (`lbm-geom v1 region=<name> unit=<unit>` padded with spaces
  to 80 bytes). It does not start with `solid`. The reader must not depend on the contents of the
  header.
- The attribute byte count is 0.
- Coordinates are `Float32`. They contain no NaN, no infinities and no `-0.0`.
- **Orientation**: the vertices of a triangle are ordered counter-clockwise when seen from outside
  the closed surface. The normal (right-hand rule) points **outward from the closed surface**. If
  `interior` is `"fluid"`, it points from the fluid towards the wall; if `"solid"`, from the
  obstacle towards the fluid. On an inflow face it points against the direction in which the flow
  comes in.
- The normal field of the file holds the unit normal computed from the `Float32` vertices, or
  `(0, 0, 0)` for a triangle of zero area. The reader may ignore the normal field and take the
  orientation from the vertex order.
- **All regions together are watertight**: taking the triangles of all files listed in `regions`
  together, and treating vertices whose coordinates match bit for bit as the same point, the
  following hold.
  - Every edge is shared by exactly 2 triangles, in opposite directions (no holes, no flipped
    faces, no edges where 3 or more triangles meet, no duplicated triangles).
  - No triangle has 2 or more of its 3 vertices coinciding.
  - The enclosed (signed) volume is positive.
- The file of a single region is in general not closed on its own. On the border between regions,
  the triangles of neighbouring regions share the same vertices (the same `Float32` values). This
  is guaranteed by distributing the result of a single tessellation among the regions.
- The absence of self-intersections is not checked. It does not happen for a mesh made from a
  valid CAD solid.
- The closed surface need not be connected (several separate solids, or a solid with cavities, can
  be represented).

## Fields of `geom.json`

A single JSON object in UTF-8. Keys marked "optional" in the "Required" column may be absent
altogether. The reader must ignore keys that are not in this document.

### Top level

| Key | Type | Required | Content |
|---|---|---|---|
| `format` | string | required | Always `"lbm-geom"` |
| `format_version` | integer | required | Version of the format. `1` for this document |
| `name` | string | optional | Name of the shape. For display only; it carries no meaning |
| `unit` | string | required | Unit of the coordinates. One of `"um"`, `"mm"`, `"cm"`, `"m"`, `"in"`, `"ft"` |
| `unit_to_m` | number | required | Number of metres in one unit (`0.001` for `mm`). Consistent with `unit` |
| `interior` | string | required | What is inside the closed surface: `"fluid"` (the region where the fluid flows) or `"solid"` (an obstacle) |
| `bbox` | bbox | required | Bounding box of the vertices of all regions |
| `volume` | object | required | Volume enclosed by the closed surface. `cad` and `mesh` (below) |
| `area` | object | required | Total area of all regions. `cad` and `mesh` |
| `mesh` | object | required | Information on the mesh of all regions together (below) |
| `tessellation` | object | required | Tolerances of the triangulation (below) |
| `regions` | array | required | List of regions. At least one. The order is significant (below) |
| `generator` | object | optional | Information on the program that wrote the files. The reader does not depend on it |

### bbox

| Key | Type | Content |
|---|---|---|
| `min` | array of 3 numbers | Minimum of `[x, y, z]` |
| `max` | array of 3 numbers | Maximum of `[x, y, z]` |

The values are the minimum and maximum of the STL vertices (`Float32`), written in the shortest
decimal form that converts back to that `Float32` value. Converted to `Float32`, they match the STL
values exactly. They are not the exact CAD dimensions, but for a planar face parallel to a
coordinate plane they agree to within `Float32` rounding.

### `volume` and `area` (`cad` and `mesh`)

| Key | Type | Content |
|---|---|---|
| `cad` | number or `null` | Exact CAD value (build123d's `solid.volume`, `face.area`) |
| `mesh` | number | Value computed in double precision from the `Float32` vertices of the STL |

`volume.cad` is `null` when the shape contains no solid; otherwise it is a number. The difference
between `mesh` and `cad` is the tessellation error, so regression tests of the voxelization can use
`cad` as the reference value. Curved surfaces are approximated by inscribed triangles, so the sign
of the difference depends on the shape (for a fluid region with a cylinder cut out of it, `mesh` is
larger).

### `mesh`

| Key | Type | Content |
|---|---|---|
| `n_vertices` | integer | Number of vertices of all regions together, after merging vertices with matching coordinates |
| `n_triangles` | integer | Total number of triangles of all regions |
| `watertight` | boolean | Always `true`. A mark that the writer has checked the watertightness conditions above |

### `tessellation`

| Key | Type | Content |
|---|---|---|
| `linear_tolerance` | number | Linear tolerance: maximum distance between the surface and the triangles (absolute value in `unit`) |
| `angular_tolerance` | number | Angular tolerance [rad] |
| `relative` | boolean | Whether the linear tolerance is relative to the edge length. Always `false` in version 1 |

The reader can compare `linear_tolerance` with the lattice spacing and warn when it is too coarse
(as a guide, above 0.1 Δx).

### Elements of `regions`

| Key | Type | Required | Content |
|---|---|---|---|
| `name` | string | required | Name of the region. `[A-Za-z0-9_][A-Za-z0-9_-]*`. Unique even when case is ignored |
| `kind` | string | required | Boundary kind (next section) |
| `file` | string | required | STL file name, relative to the directory of `geom.json`: `<name>.stl` |
| `n_faces` | integer | required | Number of CAD faces in this region (at least 1); for an imported geometry, the number of patches |
| `n_triangles` | integer | required | Number of triangles in this file (at least 1) |
| `area` | object | required | Area of this region. `cad` and `mesh` (both numbers) |
| `bbox` | bbox | required | Bounding box of the vertices of this region |
| `plane` | object | optional | Present only when the whole region lies in one plane |

Fields of `plane`:

| Key | Type | Content |
|---|---|---|
| `point` | array of 3 numbers | A point on the plane (the foot of the perpendicular from the origin to the plane) |
| `normal` | array of 3 numbers | Unit normal, pointing outward from the closed surface |

`plane` is written when the normals of all triangles of the region point the same way and all
vertices lie within 1e-6 times the diagonal of the bounding box from one plane. It can be used to
recognize inflow and outflow faces parallel to a coordinate plane without inspecting the mesh.

**Order of the regions**: `regions` is in the order given by the writer. The default region
(`wall`), which receives the faces not selected by any region, is placed last, and only if faces
are left over. When the reader numbers the regions, it uses this order (starting from 1).

Every triangle belongs to exactly one region. A single CAD face never spans two regions (to split
it, split the face in CAD).

## Region kinds (`kind`)

| `kind` | Meaning | Handling by the reader (intended) |
|---|---|---|
| `wall` | No-slip solid wall | bounce-back (halfway, or Bouzidi) |
| `inlet` | Open boundary where the fluid comes in | Values of velocity or pressure are given on the Julia side |
| `outlet` | Open boundary where the fluid goes out | As above |

- Kind and name are separate. A `wall` named `cylinder`, or two `inlet`s named `inlet_a` and
  `inlet_b`, are possible. Forces are evaluated and boundary values are assigned by name. On the
  Julia side, `wall_force(sim, geometry, grid, name)` (or `wall_links` once, then
  `wall_force(sim, links)`) returns the force on a region of kind `wall`: each link from a fluid node
  to a solid node belongs to the region of the triangle it crosses first. `region_nodes(geometry,
  grid, name)` returns the nodes of an `inlet` or `outlet` whose plane is normal to a coordinate
  axis, to which the boundary values are given (`velocity_bc`, `density_bc`). An `inlet` of any
  orientation or shape (inclined, curved, part of a face) is given a velocity by name with
  `Simulation(...; openings = (name => VelocityOpening(u),))`, which uses the links that cross the
  region (each link belongs to the region of the triangle it crosses first). To evaluate the force
  on a body separately, export it as a `wall` region of its own.
- Boundary values (such as the inflow velocity) are not part of this format.
- For a shape whose `interior` is `"solid"`, all regions are usually `wall`.
- A version 1 writer guarantees neither that `inlet` and `outlet` are planar nor that they are
  parallel to the coordinate axes. `read_geometry` accepts them all. `region_nodes` (node layers
  for `velocity_bc` and `density_bc`) rejects a region without `plane` or whose `normal` is not
  along a coordinate axis; openings (`openings`) use the triangles of the region and do not need
  `plane`.

**Future extensions**: `symmetry` (free-slip wall, symmetry plane), `periodic` (with the paired
region specified), `moving_wall`, `pressure` and others are envisaged. Adding a kind raises
`format_version`. The reader must raise an error for a `kind` it does not know (not silently
treat it as `wall`).

## Geometry imported from STL

`lbm_export.py import` writes the same files from STL files made by another tool (Gmsh, a
multi-solid ASCII STL as written for snappyHexMesh, one STL file per patch). There is no CAD model
behind such a mesh, so some fields are filled as follows; their types are those of the tables
above, and a reader needs no special case.

- `volume.cad` and `area.cad` (also per region) are computed in double precision from the
  triangles of the input files (after `--scale` and `--flip`), before welding and rounding to
  `Float32`; if every triangle was flipped because the normals pointed inwards, the sign of
  `volume.cad` is flipped too. The input is not exactly closed before welding, so `volume.cad`
  is a reference value (the signed volume about the centroid of the input vertices). The
  difference to `mesh` is what welding and rounding changed.
- `tessellation.linear_tolerance` is the larger of the weld tolerance and the largest distance
  any vertex moved from where it was in the input (by welding and by rounding to `Float32`).
  `angular_tolerance` is `π` (no angular limit) and `relative` is `false`. The tessellation
  error of the input itself is unknown.
- `n_faces` of a region is the number of patches (solids or files) merged into it.
- `generator` has `"command": "import"`, the names of the input files (without directories),
  the patches of each region, the scale, the weld tolerance, the number of vertices welded, the
  largest distance a vertex moved, the number of triangles split at T-junctions, the regions
  flipped by `--flip`, and whether all triangles were flipped because the normals pointed
  inwards.

The STL files follow the conventions above (binary, `Float32`, outward normals, all regions
together watertight with bit-identical shared vertices).

These values fit the types of version 1 but not quite the wording of their definitions above,
which assumes a CAD model (`cad` as the exact CAD value, `linear_tolerance` as the tessellation
tolerance, `n_faces` as the number of CAD faces). A reader that uses these fields can tell an
imported geometry by `generator.command == "import"`. The Julia reader does not use them.

## Versions

- `format_version` is an integer; `1` for this document.
- The reader raises an error when `format` is not `"lbm-geom"` or when `format_version` is a value
  it does not support.
- Adding optional keys does not raise the version (the reader ignores keys it does not know).
- Changing the meaning or type of an existing key, adding or removing a required key, adding values
  of `kind` or `unit`, or changing the STL conventions raises the version.

## Example

Output of `python/examples/channel_cylinder.py` (`test/data/channel_cylinder/geom.json`). It is a
fluid region: a 2.2 × 0.41 × 0.2 channel with a cylinder of diameter 0.1 (center (0.2, 0.2), axis
along z) cut out of it. The curved surface of the cylinder is the `wall` region `cylinder`, and the
remaining walls are the default region `wall`. The numbers are given in m.

```json
{
  "format": "lbm-geom",
  "format_version": 1,
  "name": "channel_cylinder",
  "unit": "m",
  "unit_to_m": 1.0,
  "interior": "fluid",
  "bbox": {
    "min": [0.0, 0.0, 0.0],
    "max": [2.2, 0.41, 0.2]
  },
  "volume": {
    "cad": 0.17882920367320512,
    "mesh": 0.17883181149042002
  },
  "area": {
    "cad": 2.8951238898038474,
    "mesh": 2.8951239368625457
  },
  "mesh": {
    "n_vertices": 134,
    "n_triangles": 268,
    "watertight": true
  },
  "tessellation": {
    "linear_tolerance": 0.001,
    "angular_tolerance": 0.2,
    "relative": false
  },
  "regions": [
    {
      "name": "inlet",
      "kind": "inlet",
      "file": "inlet.stl",
      "n_faces": 1,
      "n_triangles": 2,
      "area": {
        "cad": 0.082,
        "mesh": 0.08200000050663947
      },
      "bbox": {
        "min": [0.0, 0.0, 0.0],
        "max": [0.0, 0.41, 0.2]
      },
      "plane": {
        "point": [0.0, 0.0, 0.0],
        "normal": [-1.0, 0.0, 0.0]
      }
    },
    {
      "name": "outlet",
      "kind": "outlet",
      "file": "outlet.stl",
      "n_faces": 1,
      "n_triangles": 2,
      "area": {
        "cad": 0.082,
        "mesh": 0.08200000050663947
      },
      "bbox": {
        "min": [2.2, 0.0, 0.0],
        "max": [2.2, 0.41, 0.2]
      },
      "plane": {
        "point": [2.2, 0.0, 0.0],
        "normal": [1.0, 0.0, 0.0]
      }
    },
    {
      "name": "cylinder",
      "kind": "wall",
      "file": "cylinder.stl",
      "n_faces": 1,
      "n_triangles": 126,
      "area": {
        "cad": 0.06283185307179587,
        "mesh": 0.06280581540657448
      },
      "bbox": {
        "min": [0.15006216, 0.15001555, 0.0],
        "max": [0.25, 0.24998446, 0.2]
      }
    },
    {
      "name": "wall",
      "kind": "wall",
      "file": "wall.stl",
      "n_faces": 4,
      "n_triangles": 138,
      "area": {
        "cad": 2.6682920367320513,
        "mesh": 2.668318120442692
      },
      "bbox": {
        "min": [0.0, 0.0, 0.0],
        "max": [2.2, 0.41, 0.2]
      }
    }
  ],
  "generator": {
    "name": "lbm_export.py",
    "build123d": "0.14.0",
    "ocp": "8.0.1.1.0"
  }
}
```

In this example the `mesh` volume is 2.6e-6 larger than the `cad` volume. This is the amount by
which the area of the circle (an inscribed polygon with 63 sides) is 0.17 % smaller, and it is
1.5e-5 of the fluid volume. The `area.mesh` of the inflow face differs slightly from `0.082`
because it is computed from `0.41` and `0.2` rounded to `Float32`.

## Writing and checking

The dependencies are pinned by the PEP 723 metadata at the top of the script, so it runs wherever
`uv` is available.

```sh
# Export the example shape (regenerates the test/data/channel_cylinder fixture)
uv run python/examples/channel_cylinder.py test/data/channel_cylinder

# From a STEP / BREP file (faces on the bounding box become the inflow and outflow)
uv run python/lbm_export.py export part.step out/part \
    --unit mm --tolerance 0.05 --region inlet=xmin --region outlet=xmax

# Faces off the bounding box: plane:P:N takes the planar faces in the plane through the point P
# with normal N (sign ignored, may be rounded), near:X takes the one face whose centre is nearest to X
uv run python/lbm_export.py export part.step out/part --unit mm --tolerance 0.05 \
    --region inlet=plane:0,0,0:-0.87,0,0.5 --region outlet=near:2.75,1,2.8

# Read the output directory back and check watertightness and consistency with geom.json
uv run python/lbm_export.py check test/data/channel_cylinder

# From STL files of another tool: a multi-solid ASCII STL (solid names are region names) or one
# file per patch (a file with a single solid is named after the file). Regions without --kind are walls; --rename merges
# patches into one region; --unit is required because STL has no units
uv run python/lbm_export.py import channel.stl -o out/channel --unit m \
    --kind inlet=inlet --kind outlet=outlet
uv run python/lbm_export.py import inlet.stl outlet.stl top.stl bottom.stl -o out/duct --unit mm \
    --kind inlet=inlet --kind outlet=outlet --rename top=wall --rename bottom=wall

# Tests of the exporter
uv run python/test_lbm_export.py
```

From a build123d script, call `export_geometry`.

```python
from build123d import Axis
from lbm_export import Region, export_geometry, on_plane

export_geometry(
    fluid,                      # a closed shape (Solid, Part, ...)
    "out/part",
    regions={
        "inlet": Region("inlet", where=on_plane(x=0.0)),
        "outlet": Region("outlet", select=lambda faces: faces.sort_by(Axis.X)[-1]),
    },                          # faces not selected go into wall
    unit="mm",
    tolerance=0.05,             # linear tolerance; 0.05 to 0.1 times the lattice spacing as a guide
)
```

The writer writes nothing and raises an error (a subclass of `ExportError`) when the mesh of all
regions together is not watertight (`NotWatertightError`), or when the same face is selected by two
regions or a region has no face selected (`RegionError`). The message of `NotWatertightError`
lists the holes (loops of edges that belong to only one triangle) with their centre, size,
perimeter, width and neighbouring regions, and names regions whose triangles run the wrong way.

`import` (also `import_stl` from Python) merges vertices closer than the weld tolerance (`--weld-tol`;
by default 1e-6 times the larger of the largest absolute coordinate and the diagonal of the bounding
box, enough for ASCII STL written with 7 significant digits), splits triangles at T-junctions on the
borders between patches (a vertex of one patch within the tolerance of an edge of the other), rounds
to `Float32`, and flips every triangle if all normals point inwards. It refuses a tolerance so large
that vertices would move farther than it (chains of nearby vertices), and in the error for a narrow
hole it says whether a larger tolerance can close it: only if the edges along the hole are longer
than its width.
