# /// script
# requires-python = "==3.13.*"
# dependencies = [
#     "build123d==0.14.0",
#     "cadquery-ocp-novtk==8.0.1.1.0",
#     "numpy==2.5.5",
#     "scipy==1.18.1",
# ]
#
# [tool.uv]
# exclude-newer = "2026-12-12T00:00:00Z"
# ///
"""Export build123d shapes for LatticeBoltzmann.jl.

The boundary of a closed shape (either the fluid region itself or an obstacle in the
fluid) is split into "regions" (wall / inlet / outlet ...), and one binary STL per region
plus a sidecar ``geom.json`` are written to the output directory. The format is specified
in ``docs/geom_json.md``.

Usage (as a library)::

    from build123d import Axis, Box
    from lbm_export import Region, export_geometry, on_plane

    fluid = Box(10, 2, 2)
    export_geometry(
        fluid,
        "out/duct",
        regions={
            "inlet": Region("inlet", where=on_plane(x=-5)),
            "outlet": Region("outlet", select=lambda faces: faces.sort_by(Axis.X)[-1]),
        },
        unit="mm",
        tolerance=0.05,
    )

Usage (CLI, from a STEP / BREP file)::

    uv run python/lbm_export.py export part.step out/part \
        --unit mm --tolerance 0.05 --region inlet=xmin --region outlet=xmax
    uv run python/lbm_export.py check out/part

The SELECTOR of ``--region NAME[:KIND]=SELECTOR`` is one of

* ``xmin``, ``xmax``, ``ymin``, ``ymax``, ``zmin``, ``zmax``: the planar faces on that side
  of the bounding box;
* ``plane:PX,PY,PZ:NX,NY,NZ``: the planar faces lying in the plane through the point P with
  normal N, in any orientation (e.g. an inclined inlet: ``inlet=plane:0,0,0:-0.87,0,0.5``).
  The sign of N is ignored, and N may be rounded (it must be parallel to the face within 1
  degree). P must lie on the plane within 1e-4 times the largest side of the bounding box;
* ``near:X,Y,Z``: the single face whose centre is nearest to the point X (e.g. the cap of a
  side branch). It is an error if two face centres are equally near (within 1e-4 times the
  largest side of the bounding box).

A selector that matches no face is an error.

Design points:

* The whole shape is tessellated only once, and its triangles are then assigned to regions
  face by face. Tessellating each region separately would shift the vertices on the
  region borders and leave gaps.
* Before writing, the mesh of all regions together is checked to be watertight (a closed,
  consistently oriented 2-manifold), using the float32 vertices that go into the STL. If it
  is not watertight, nothing is written and ``NotWatertightError`` is raised.
* The output is deterministic (the same input gives the same bytes). No timestamps or
  absolute paths are written.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

FORMAT_NAME = "lbm-geom"
FORMAT_VERSION = 1
GEOM_JSON = "geom.json"

#: Region kinds defined in format version 1.
REGION_KINDS = ("wall", "inlet", "outlet")

#: How many metres one model unit is.
UNIT_TO_M = {
    "um": 1e-6,
    "mm": 1e-3,
    "cm": 1e-2,
    "m": 1.0,
    "in": 0.0254,
    "ft": 0.3048,
}

_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]*$")


class ExportError(Exception):
    """Base class of the exceptions for input that cannot be exported."""


class NotWatertightError(ExportError):
    """The mesh of all regions together is not watertight."""


class RegionError(ExportError):
    """Invalid assignment of faces to regions (overlap, empty region, face not in the shape, ...)."""


# ---------------------------------------------------------------------------
# Region specification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Region:
    """Definition of one region. Faces are chosen with ``select``, ``where``, or both.

    Args:
        kind: kind of the region, one of ``REGION_KINDS``.
        select: selection by a set of faces, either

            * a ``Face`` or an iterable of ``Face`` (``ShapeList`` and so on). They must be
              faces of the shape being exported, or
            * a function that takes the ``ShapeList`` of all faces of the shape and returns
              a ``Face`` or an iterable of ``Face``. build123d selectors can be written
              directly: ``lambda faces: faces.filter_by(Axis.X).sort_by(Axis.X)[-1]``.
              ``nearest_face`` builds such a function.

        where: per-face predicate ``Face -> bool``. Faces for which it returns true are
            selected. ``on_plane``, ``in_plane`` and ``normal_along`` build predicates.

    If both are given, the region is the union of the selected faces.
    """

    kind: str
    select: Any = None
    where: Callable[[Any], bool] | None = None

    def __post_init__(self) -> None:
        if self.kind not in REGION_KINDS:
            raise RegionError(
                f"unknown region kind {self.kind!r}; allowed kinds are {', '.join(REGION_KINDS)}"
            )
        if self.select is None and self.where is None:
            raise RegionError("Region needs at least one of select and where")


def on_plane(
    *, x: float | None = None, y: float | None = None, z: float | None = None,
    tol: float = 1e-6,
) -> Callable[[Any], bool]:
    """Predicate selecting the planar faces that lie on the axis-aligned plane ``x = value``
    (or y, z).

    It checks that the bounding box of the face is at most ``tol`` thick along that axis and
    lies at the given value. ``tol`` is absolute, in model units.
    """
    given = [(i, v) for i, v in enumerate((x, y, z)) if v is not None]
    if len(given) != 1:
        raise ValueError("give exactly one of x, y, z to on_plane")
    axis, value = given[0]

    def predicate(face: Any) -> bool:
        if not face.is_planar:
            return False
        box = face.bounding_box()
        lo = tuple(box.min)[axis]
        hi = tuple(box.max)[axis]
        return abs(lo - value) <= tol and abs(hi - value) <= tol

    return predicate


def _vec3(values: Iterable[float], what: str, *, nonzero: bool = False) -> np.ndarray:
    v = np.asarray(tuple(values), dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError(f"{what} must be a vector of 3 finite numbers")
    if nonzero and not np.linalg.norm(v) > 0:
        raise ValueError(f"{what} must be a nonzero vector")
    return v


def normal_along(
    direction: Iterable[float], *, tol_deg: float = 1.0
) -> Callable[[Any], bool]:
    """Predicate selecting the planar faces whose outward normal points along ``direction``
    (the sign matters)."""
    d = _vec3(direction, "direction", nonzero=True)
    d = d / np.linalg.norm(d)
    cos_tol = np.cos(np.deg2rad(tol_deg))

    def predicate(face: Any) -> bool:
        if not face.is_planar:
            return False
        n = np.asarray(tuple(face.normal_at(face.center())), dtype=float)
        return float(n @ d) >= cos_tol

    return predicate


def in_plane(
    point: Iterable[float], normal: Iterable[float], *,
    tol: float = 1e-6, tol_deg: float = 1.0,
) -> Callable[[Any], bool]:
    """Predicate selecting the planar faces that lie in the plane through ``point`` with
    normal ``normal``, in any orientation (an inclined inlet, the cap of a side branch, ...).

    The orientation of ``normal`` is ignored: a face matches whether its outward normal is
    ``normal`` or ``-normal``. ``normal`` need not be a unit vector, and may be rounded (as
    read off a CAD program): it only has to be parallel to the normal of the face within
    ``tol_deg`` degrees. The distance from ``point`` to the plane of the face is then
    measured with the exact normal of the face and must be at most ``tol`` (absolute, in
    model units), so ``point`` must lie on the plane to within ``tol``. Any point of the
    plane will do, also one outside the face (e.g. a vertex or the origin).

    For axis-aligned planes, ``on_plane`` does the same with a single coordinate.
    """
    p = _vec3(point, "point")
    d = _vec3(normal, "normal", nonzero=True)
    d = d / np.linalg.norm(d)
    cos_tol = np.cos(np.deg2rad(tol_deg))

    def predicate(face: Any) -> bool:
        if not face.is_planar:
            return False
        center = face.center()
        n = np.asarray(tuple(face.normal_at(center)), dtype=float)
        if abs(float(n @ d)) < cos_tol:
            return False
        c = np.asarray(tuple(center), dtype=float)
        return abs(float((p - c) @ n)) <= tol

    return predicate


def nearest_face(point: Iterable[float], *, tol: float = 1e-6) -> Callable[[Any], Any]:
    """Selector (for ``Region(select=...)``) choosing the single face whose centre is
    nearest to ``point``, e.g. a point picked on the face in a CAD program.

    The centre is ``Face.center()`` (the centre of mass of the face; for a curved face it
    can lie off the surface). If two faces have centres whose distances to ``point`` differ
    by at most ``tol`` (absolute, in model units), the choice is ambiguous and
    ``RegionError`` is raised; give a point closer to the centre of the intended face.
    """
    p = _vec3(point, "point")

    def select(faces: Any) -> Any:
        faces = list(faces)
        if not faces:
            raise RegionError("the shape has no faces")
        centers = [np.asarray(tuple(f.center()), dtype=float) for f in faces]
        distance = np.array([np.linalg.norm(c - p) for c in centers])
        order = np.argsort(distance, kind="stable")
        best = int(order[0])
        tied = [int(k) for k in order if distance[k] - distance[best] <= tol]
        if len(tied) > 1:
            listed = "; ".join(
                f"face {k} centre {tuple(round(float(x), 6) for x in centers[k])}" for k in tied
            )
            raise RegionError(
                f"the point {tuple(float(x) for x in p)} is equally near to the centres of "
                f"{len(tied)} faces ({listed}); give a point closer to the centre of one face"
            )
        return faces[best]

    return select


# ---------------------------------------------------------------------------
# Mesh processing (does not depend on build123d)
# ---------------------------------------------------------------------------


def weld_vertices(
    vertices: np.ndarray, triangles: np.ndarray, weld_tol: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge vertices that are within ``weld_tol`` of each other into one.

    Returns:
        ``(vertices, triangles, keep)``. ``keep`` is a boolean array marking the input
        triangles that were kept (triangles in which two or more vertices coincide after merging are dropped).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    n = len(vertices)
    pairs = cKDTree(vertices).query_pairs(weld_tol, output_type="ndarray")
    graph = coo_matrix(
        (np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])), shape=(n, n)
    )
    _, label = connected_components(graph, directed=False)
    # The representative of each group is its first vertex in input order. Renumber the
    # representatives compactly in order of appearance.
    first = np.full(label.max() + 1, n, dtype=np.int64)
    np.minimum.at(first, label, np.arange(n))
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    new_vertices = vertices[first[order]]
    new_triangles = rank[label[triangles]]
    a, b, c = new_triangles.T
    keep = (a != b) & (b != c) & (c != a)
    return new_vertices, new_triangles[keep], keep


def check_watertight(vertices: np.ndarray, triangles: np.ndarray) -> float:
    """Check that an indexed triangle mesh is watertight and return the volume it encloses.

    Conditions: (1) every directed edge appears only once, (2) every directed edge has a
    reversed partner (every edge is shared by exactly two triangles, in opposite
    directions), (3) the signed volume is positive (the normals point outwards). Vertices
    are compared by index, so merge coincident points with ``weld_vertices`` before
    calling this.

    Raises:
        NotWatertightError: if a condition is not met.
    """
    triangles = np.asarray(triangles, dtype=np.int64)
    vertices = np.asarray(vertices, dtype=np.float64)
    if len(triangles) == 0:
        raise NotWatertightError("the mesh has no triangles")
    n = int(triangles.max()) + 1
    edges = np.concatenate(
        [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
    )
    forward = edges[:, 0] * n + edges[:, 1]
    backward = edges[:, 1] * n + edges[:, 0]
    unique, counts = np.unique(forward, return_counts=True)
    repeated = int((counts > 1).sum())
    unmatched_mask = ~np.isin(forward, unique[counts == 1]) | ~np.isin(backward, forward)
    open_edges = int((~np.isin(backward, forward)).sum())
    if repeated or open_edges:
        bad = edges[unmatched_mask][:5]
        sample = "; ".join(
            f"{tuple(np.round(vertices[i], 6).tolist())} -> "
            f"{tuple(np.round(vertices[j], 6).tolist())}"
            for i, j in bad
        )
        raise NotWatertightError(
            "the mesh is not watertight: "
            f"unmatched directed edges: {open_edges}, repeated directed edges: {repeated} "
            f"({len(triangles)} triangles). Examples: {sample}"
        )
    volume = mesh_volume(vertices, triangles)
    if not volume > 0:
        raise NotWatertightError(
            f"the signed volume of the mesh is not positive ({volume:g}); "
            "the normals point inwards"
        )
    return volume


def mesh_volume(vertices: np.ndarray, triangles: np.ndarray) -> float:
    """Signed volume of a closed mesh (positive if the normals point outwards)."""
    v = np.asarray(vertices, dtype=np.float64)
    # Move the centroid to the origin before summing the tetrahedron volumes, to reduce
    # cancellation
    v = v - v.mean(axis=0)
    a, b, c = (v[triangles[:, k]] for k in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def triangle_area_vectors(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Area vector of each triangle (right-hand-rule normal, length equal to the area)."""
    v = np.asarray(vertices, dtype=np.float64)
    a, b, c = (v[triangles[:, k]] for k in range(3))
    return 0.5 * np.cross(b - a, c - a)


def write_binary_stl(
    path: Path, vertices: np.ndarray, triangles: np.ndarray, header: str = ""
) -> None:
    """Write a binary STL. Vertices are rounded to float32; normals are computed from the
    rounded vertices."""
    head = header.encode("ascii")
    if head[:5].lower() == b"solid":
        raise ValueError("a binary STL header must not start with 'solid'")
    if len(head) > 80:
        raise ValueError("an STL header must be at most 80 bytes")
    v32 = np.asarray(vertices, dtype=np.float32)
    tri = np.asarray(triangles, dtype=np.int64)
    area = triangle_area_vectors(v32, tri)
    length = np.linalg.norm(area, axis=1)
    normal = np.zeros_like(area)
    ok = length > 0
    normal[ok] = area[ok] / length[ok, None]
    record = np.zeros(
        len(tri),
        dtype=np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")]),
    )
    record["normal"] = normal
    record["v"] = v32[tri]
    with open(path, "wb") as io:
        io.write(head.ljust(80, b" "))
        io.write(struct.pack("<I", len(tri)))
        io.write(record.tobytes())


def read_binary_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a binary STL. Returns ``(normals (n,3), vertices (n,3,3))`` as float32."""
    data = Path(path).read_bytes()
    if len(data) < 84:
        raise ExportError(f"{path}: too short for a binary STL")
    (n,) = struct.unpack_from("<I", data, 80)
    if len(data) != 84 + 50 * n:
        raise ExportError(
            f"{path}: the size of {len(data)} bytes does not match the triangle count {n} "
            "(84 + 50 n)"
        )
    record = np.frombuffer(
        data,
        offset=84,
        dtype=np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")]),
    )
    return record["normal"].copy(), record["v"].copy()


def _shortest(x: Any) -> float:
    """Turn a float32 value into the float with the shortest decimal form that round-trips
    as float32."""
    return float(str(np.float32(x)))


def _bbox(vertices32: np.ndarray) -> dict[str, list[float]]:
    return {
        "min": [_shortest(x) for x in vertices32.min(axis=0)],
        "max": [_shortest(x) for x in vertices32.max(axis=0)],
    }


def _plane_of(
    vertices: np.ndarray, triangles: np.ndarray, length_scale: float
) -> dict[str, list[float]] | None:
    """If the mesh of a region lies in one plane, that plane (a point and the outward unit
    normal)."""
    area = triangle_area_vectors(vertices, triangles)
    total = area.sum(axis=0)
    norm = float(np.linalg.norm(total))
    scalar = float(np.linalg.norm(area, axis=1).sum())
    if scalar == 0 or norm < (1 - 1e-9) * scalar:
        return None
    n = total / norm
    used = np.unique(triangles)
    points = np.asarray(vertices, dtype=np.float64)[used]
    offset = points @ n
    if float(offset.max() - offset.min()) > 1e-6 * length_scale:
        return None
    # Normalise the representation (turn -0.0 and 1e-17 into 0)
    n = np.where(np.abs(n) < 1e-12, 0.0, n)
    n = n / np.linalg.norm(n)
    point = n * float(np.median(offset))
    return {
        "point": [_shortest(x) + 0.0 for x in point],
        "normal": [float(x) + 0.0 for x in n],
    }


# ---------------------------------------------------------------------------
# Interaction with build123d / OCP
# ---------------------------------------------------------------------------


def tessellate_by_face(
    shape: Any, tolerance: float, angular_tolerance: float
) -> tuple[list[Any], np.ndarray, np.ndarray, np.ndarray]:
    """Tessellate the whole shape only once and return the triangles per face.

    build123d's ``Shape.tessellate`` does not say which triangle belongs to which face,
    treats the tolerance as relative to the edge lengths, and reuses an existing
    triangulation if it already meets the tolerance. Here OCP is called directly: the
    existing triangulation is discarded and the shape is triangulated again with an
    absolute tolerance (the same shape and tolerance give the same result, whatever was
    done to the shape before).

    Returns:
        ``(faces, vertices (n,3) float64, triangles (m,3), face_index (m,))``.
        Vertices are separate per face (not merged yet). Triangles are oriented outwards
        from the shape.
    """
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_Orientation
    from OCP.TopLoc import TopLoc_Location

    faces = list(shape.faces())
    if not faces:
        raise ExportError("the shape has no faces")
    BRepTools.Clean_s(shape.wrapped)
    BRepMesh_IncrementalMesh(shape.wrapped, tolerance, False, angular_tolerance, True)

    vertices: list[np.ndarray] = []
    triangles: list[np.ndarray] = []
    face_index: list[np.ndarray] = []
    offset = 0
    for k, face in enumerate(faces):
        location = TopLoc_Location()
        poly = BRep_Tool.Triangulation_s(face.wrapped, location)
        if poly is None or poly.NbTriangles() == 0:
            raise NotWatertightError(
                f"could not triangulate face {k} ({face.geom_type}, area {face.area:g})"
            )
        trsf = location.Transformation()
        nodes = np.empty((poly.NbNodes(), 3))
        for i in range(poly.NbNodes()):
            p = poly.Node(i + 1).Transformed(trsf)
            nodes[i] = (p.X(), p.Y(), p.Z())
        tri = np.empty((poly.NbTriangles(), 3), dtype=np.int64)
        for i in range(poly.NbTriangles()):
            t = poly.Triangle(i + 1)
            tri[i] = (t.Value(1), t.Value(2), t.Value(3))
        tri -= 1
        # Flip the winding of the triangles if the face is reversed or its placement
        # includes a mirror
        reverse = face.wrapped.Orientation() == TopAbs_Orientation.TopAbs_REVERSED
        if reverse != trsf.IsNegative():
            tri = tri[:, [0, 2, 1]]
        vertices.append(nodes)
        triangles.append(tri + offset)
        face_index.append(np.full(len(tri), k, dtype=np.int64))
        offset += len(nodes)
    return (
        faces,
        np.concatenate(vertices),
        np.concatenate(triangles),
        np.concatenate(face_index),
    )


def _is_face(obj: Any) -> bool:
    from build123d import Face

    return isinstance(obj, Face)


def _as_faces(obj: Any, what: str) -> list[Any]:
    if _is_face(obj):
        return [obj]
    try:
        items = list(obj)
    except TypeError:
        raise RegionError(
            f"{what}: expected a Face or a sequence of Faces (got {type(obj).__name__})"
        ) from None
    for item in items:
        if not _is_face(item):
            raise RegionError(f"{what}: contains something that is not a Face ({type(item).__name__})")
    return items


def assign_faces(
    faces: list[Any], regions: Mapping[str, Region], default_region: str
) -> tuple[list[str], np.ndarray]:
    """Assign each face to a region.

    Returns:
        ``(names, owner)``. ``names`` are the region names (in the order given; the
        default region, if faces are left over, comes last unless it was given by name),
        and ``owner[k]`` is the index of the region of face ``k``.

    Raises:
        RegionError: the same face was selected by two regions, a region is empty, a face
            that is not in the shape was selected, or a name is invalid.
    """
    from build123d import ShapeList

    names = list(regions)
    for name in [*names, default_region]:
        if not _NAME_RE.match(name):
            raise RegionError(
                f"invalid region name {name!r}: only letters, digits, '_' and '-' are allowed "
                "(and it must not start with '-')"
            )
    lowered = [n.lower() for n in names]
    if len(set(lowered)) != len(lowered):
        raise RegionError("region names are duplicated when case is ignored")

    buckets: dict[int, list[int]] = {}
    for k, face in enumerate(faces):
        buckets.setdefault(hash(face), []).append(k)

    def index_of(face: Any, name: str) -> int:
        for k in buckets.get(hash(face), ()):
            if faces[k].wrapped.IsSame(face.wrapped):
                return k
        raise RegionError(f"region {name!r}: selected a face that is not in the exported shape")

    owner = np.full(len(faces), -1, dtype=np.int64)
    for r, (name, region) in enumerate(regions.items()):
        if not isinstance(region, Region):
            raise RegionError(f"region {name!r}: expected a Region instance")
        chosen: set[int] = set()
        if region.select is not None:
            selected = region.select
            if callable(selected) and not _is_face(selected):
                try:
                    selected = selected(ShapeList(faces))
                except RegionError as error:
                    raise RegionError(f"region {name!r}: {error}") from None
            for face in _as_faces(selected, f"select of region {name!r}"):
                chosen.add(index_of(face, name))
        if region.where is not None:
            chosen.update(k for k, face in enumerate(faces) if region.where(face))
        if not chosen:
            raise RegionError(f"region {name!r}: no face was selected")
        for k in sorted(chosen):
            if owner[k] >= 0:
                raise RegionError(
                    f"face {k} (center {tuple(round(c, 6) for c in faces[k].center())}) was "
                    f"selected by both region {names[owner[k]]!r} and region {name!r}"
                )
            owner[k] = r

    rest = owner < 0
    if rest.any():
        if default_region in regions:
            if regions[default_region].kind != "wall":
                raise RegionError(
                    f"{int(rest.sum())} faces are not in any region, but the default region "
                    f"{default_region!r} is not of kind wall"
                )
            owner[rest] = names.index(default_region)
        else:
            if default_region.lower() in lowered:
                raise RegionError("region names are duplicated when case is ignored")
            names.append(default_region)
            owner[rest] = len(names) - 1
    return names, owner


def _unit_name(unit: Any) -> str:
    name = str(getattr(unit, "name", unit)).lower()
    name = {"mc": "um"}.get(name, name)  # build123d's Unit.MC is micrometres
    if name not in UNIT_TO_M:
        raise ExportError(f"unknown unit {unit!r}; allowed units are {', '.join(UNIT_TO_M)}")
    return name


def export_geometry(
    shape: Any,
    out_dir: str | Path,
    regions: Mapping[str, Region] | None = None,
    *,
    tolerance: float,
    angular_tolerance: float = 0.1,
    unit: Any = "mm",
    interior: str = "fluid",
    default_region: str = "wall",
    name: str | None = None,
) -> dict[str, Any]:
    """Write the boundary of a shape as one binary STL per region plus ``geom.json``.

    Args:
        shape: a closed build123d shape (``Solid``, ``Part``, ...). Either the fluid region
            itself (``interior="fluid"``) or an obstacle in the fluid
            (``interior="solid"``). Coordinates are written as they are, untransformed.
        out_dir: output directory, created if missing. A previous output
            (``geom.json`` and the STL files listed in it) is replaced.
        regions: mapping from region name to ``Region``. Faces not selected by any region
            go to ``default_region`` (kind wall). The order is the order of the regions in
            the output.
        tolerance: linear tolerance of the tessellation (largest distance between the
            curved surface and the triangles). Absolute, in model units. Take it well
            below the lattice spacing (0.05 to 0.1 Δx as a rule of thumb).
        angular_tolerance: angular tolerance of the tessellation [rad].
        unit: unit of the coordinates: ``"um"``, ``"mm"``, ``"cm"``, ``"m"``, ``"in"``,
            ``"ft"`` or a build123d ``Unit``. The build123d default is mm.
        interior: what is inside the closed surface: ``"fluid"`` or ``"solid"``.
        default_region: name of the region that receives the faces not selected.
        name: name of the shape (optional, only written to ``geom.json``).

    Returns:
        The content written to ``geom.json``.

    Raises:
        NotWatertightError: the mesh of all regions together is not watertight.
        RegionError: the region specification is invalid.
        ExportError: other invalid input.
    """
    if interior not in ("fluid", "solid"):
        raise ExportError(f"interior must be 'fluid' or 'solid' (got {interior!r})")
    if not (tolerance > 0 and angular_tolerance > 0):
        raise ExportError("tolerance and angular_tolerance must be positive")
    unit_name = _unit_name(unit)
    if getattr(shape, "wrapped", None) is None or shape.is_empty:
        raise ExportError("cannot export an empty shape")

    # Check the region assignment first (cheaper than tessellation, so errors are
    # reported early)
    faces = list(shape.faces())
    if not faces:
        raise ExportError("the shape has no faces")
    names, owner = assign_faces(faces, dict(regions or {}), default_region)
    kinds = {n: r.kind for n, r in (regions or {}).items()}

    faces, raw_vertices, raw_triangles, face_index = tessellate_by_face(
        shape, tolerance, angular_tolerance
    )

    # Round to the float32 values written to the STL, then merge coincident points and
    # check watertightness. The reader sees these values, so the check uses them too.
    vertices32 = raw_vertices.astype(np.float32)
    if not np.isfinite(vertices32).all():
        raise ExportError("vertex coordinates are not finite in float32")
    max_abs = float(np.abs(vertices32).max())
    # If the same point comes out of different faces with values that differ only by
    # double-precision rounding error, they differ by at most one float32 step
    weld_tol = 2.0 * float(np.spacing(np.float32(max(max_abs, 1e-30))))
    if tolerance < 8 * weld_tol:
        raise ExportError(
            f"tolerance {tolerance:g} is too close to the resolution of float32 coordinates "
            f"({weld_tol / 2:g}). Move a shape that is far from the origin closer to it, "
            "or change the unit"
        )
    welded, triangles, keep = weld_vertices(
        vertices32.astype(np.float64), raw_triangles, weld_tol
    )
    face_index = face_index[keep]
    welded32 = welded.astype(np.float32) + np.float32(0)  # write -0.0 as 0.0
    volume_mesh = check_watertight(welded32, triangles)

    area_vectors = triangle_area_vectors(welded32, triangles)
    triangle_area = np.linalg.norm(area_vectors, axis=1)
    diagonal = float(np.linalg.norm(welded32.max(axis=0) - welded32.min(axis=0)))
    triangle_owner = owner[face_index]

    region_entries = []
    region_meshes = []
    for r, region_name in enumerate(names):
        mask = triangle_owner == r
        if not mask.any():
            raise ExportError(f"region {region_name!r}: no triangles are left")
        tri = triangles[mask]
        own_faces = [faces[k] for k in np.flatnonzero(owner == r)]
        entry: dict[str, Any] = {
            "name": region_name,
            "kind": kinds.get(region_name, "wall"),
            "file": f"{region_name}.stl",
            "n_faces": len(own_faces),
            "n_triangles": int(mask.sum()),
            "area": {
                "cad": float(sum(f.area for f in own_faces)),
                "mesh": float(triangle_area[mask].sum()),
            },
            "bbox": _bbox(welded32[np.unique(tri)]),
        }
        plane = _plane_of(welded32, tri, diagonal)
        if plane is not None:
            entry["plane"] = plane
        region_entries.append(entry)
        region_meshes.append(tri)

    solids = list(shape.solids())
    volume_cad = float(sum(s.volume for s in solids)) if solids else None

    geom: dict[str, Any] = {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
    }
    if name is not None:
        geom["name"] = name
    geom.update(
        {
            "unit": unit_name,
            "unit_to_m": UNIT_TO_M[unit_name],
            "interior": interior,
            "bbox": _bbox(welded32),
            "volume": {"cad": volume_cad, "mesh": volume_mesh},
            "area": {
                "cad": float(sum(f.area for f in faces)),
                "mesh": float(triangle_area.sum()),
            },
            "mesh": {
                "n_vertices": int(len(welded32)),
                "n_triangles": int(len(triangles)),
                "watertight": True,
            },
            "tessellation": {
                "linear_tolerance": float(tolerance),
                "angular_tolerance": float(angular_tolerance),
                "relative": False,
            },
            "regions": region_entries,
            "generator": {
                "name": "lbm_export.py",
                "build123d": metadata.version("build123d"),
                "ocp": metadata.version("cadquery-ocp-novtk"),
            },
        }
    )

    # Write only if nothing has raised so far. Remove files of the previous output that
    # are not written this time.
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _remove_previous(out)
    for entry, tri in zip(region_entries, region_meshes):
        header = f"{FORMAT_NAME} v{FORMAT_VERSION} region={entry['name']} unit={unit_name}"
        write_binary_stl(out / entry["file"], welded32, tri, header[:80])
    (out / GEOM_JSON).write_text(_dump_json(geom), encoding="utf-8")
    return geom


def _dump_json(geom: dict[str, Any]) -> str:
    """Indented JSON. Arrays of numbers only (coordinates) are kept on one line."""
    text = json.dumps(geom, indent=2, ensure_ascii=False, allow_nan=False)
    number = r"-?[0-9][0-9.eE+-]*"
    text = re.sub(
        rf"\[\s*({number}(?:,\s*{number})*)\s*\]",
        lambda m: "[" + ", ".join(re.split(r",\s*", m.group(1))) + "]",
        text,
    )
    return text + "\n"


def _remove_previous(out: Path) -> None:
    """Remove the previous ``geom.json`` and the STL files in the same directory listed in
    it."""
    old = out / GEOM_JSON
    if not old.is_file():
        return
    try:
        listed = [r["file"] for r in json.loads(old.read_text(encoding="utf-8"))["regions"]]
    except (ValueError, KeyError, TypeError):
        listed = []
    for file in listed:
        if isinstance(file, str) and Path(file).name == file and file.endswith(".stl"):
            (out / file).unlink(missing_ok=True)
    old.unlink()


# ---------------------------------------------------------------------------
# Checking the output (does not depend on build123d)
# ---------------------------------------------------------------------------


def load_geometry(directory: str | Path) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Read an output directory.

    Returns:
        ``(geom, vertices (n,3,3) float32, region_index (n,))``. The triangles are
        concatenated in the order of ``geom["regions"]``; ``region_index`` is 0-based.
    """
    directory = Path(directory)
    geom = json.loads((directory / GEOM_JSON).read_text(encoding="utf-8"))
    parts = []
    index = []
    for r, region in enumerate(geom["regions"]):
        _, v = read_binary_stl(directory / region["file"])
        parts.append(v)
        index.append(np.full(len(v), r, dtype=np.int64))
    return geom, np.concatenate(parts), np.concatenate(index)


def check_geometry_dir(directory: str | Path) -> dict[str, Any]:
    """Check that an output directory is self-consistent.

    Reads the STL files again, treats vertices with exactly equal coordinates as the same
    point, and checks that the mesh of all regions together is watertight and that the
    triangle counts, volume, areas and bounding boxes agree with ``geom.json``.

    Returns:
        ``{"n_triangles", "n_vertices", "volume", "area"}`` (the values read back).
    """
    geom, tri_vertices, region_index = load_geometry(directory)
    if geom.get("format") != FORMAT_NAME or geom.get("format_version") != FORMAT_VERSION:
        raise ExportError(
            f"format / format_version is not {FORMAT_NAME!r} / {FORMAT_VERSION}"
        )
    flat = tri_vertices.reshape(-1, 3)
    vertices, inverse = np.unique(flat, axis=0, return_inverse=True)
    triangles = inverse.reshape(-1, 3)
    volume = check_watertight(vertices, triangles)
    area = np.linalg.norm(triangle_area_vectors(vertices, triangles), axis=1)

    def close(a: float, b: float) -> bool:
        return abs(a - b) <= 1e-9 * max(abs(a), abs(b))

    problems = []
    if len(triangles) != geom["mesh"]["n_triangles"]:
        problems.append("mesh.n_triangles")
    if len(vertices) != geom["mesh"]["n_vertices"]:
        problems.append("mesh.n_vertices")
    if not close(volume, geom["volume"]["mesh"]):
        problems.append("volume.mesh")
    if not close(float(area.sum()), geom["area"]["mesh"]):
        problems.append("area.mesh")
    if _bbox(vertices) != geom["bbox"]:
        problems.append("bbox")
    for r, region in enumerate(geom["regions"]):
        mask = region_index == r
        if int(mask.sum()) != region["n_triangles"]:
            problems.append(f"regions[{r}].n_triangles")
        if not close(float(area[mask].sum()), region["area"]["mesh"]):
            problems.append(f"regions[{r}].area.mesh")
    if problems:
        raise ExportError("geom.json and the STL files do not agree: " + ", ".join(problems))
    return {
        "n_triangles": int(len(triangles)),
        "n_vertices": int(len(vertices)),
        "volume": volume,
        "area": float(area.sum()),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_BBOX_SELECTOR = re.compile(r"^([xyz])(min|max)$")

#: Tolerance of the CLI selectors, relative to the largest side of the bounding box: the
#: distance of P from the plane for ``plane:``, the tie margin for ``near:``.
_CLI_REL_TOL = 1e-4

_SELECTOR_FORMS = (
    "xmin, xmax, ymin, ymax, zmin, zmax, plane:PX,PY,PZ:NX,NY,NZ or near:X,Y,Z"
)


def _parse_vec3(text: str, what: str, spec: str, *, nonzero: bool = False) -> tuple[float, ...]:
    parts = text.split(",")
    try:
        values = tuple(float(p) for p in parts)
    except ValueError:
        values = ()
    if len(parts) != 3 or len(values) != 3 or not all(np.isfinite(values)):
        raise argparse.ArgumentTypeError(
            f"{spec!r}: {what} must be 3 finite numbers separated by commas (got {text!r})"
        )
    if nonzero and not any(values):
        raise argparse.ArgumentTypeError(f"{spec!r}: {what} must not be zero")
    return values


def _parse_selector(selector: str, spec: str) -> tuple:
    """Parse SELECTOR into ``("bbox", axis, side)``, ``("plane", point, normal)`` or
    ``("near", point)``."""
    match = _BBOX_SELECTOR.match(selector)
    if match:
        return ("bbox", *match.groups())
    form, _, rest = selector.partition(":")
    if form == "plane":
        point, sep, normal = rest.partition(":")
        if not sep:
            raise argparse.ArgumentTypeError(
                f"{spec!r}: write a plane as plane:PX,PY,PZ:NX,NY,NZ "
                "(a point on the plane and its normal)"
            )
        return (
            "plane",
            _parse_vec3(point, "the point of plane:", spec),
            _parse_vec3(normal, "the normal of plane:", spec, nonzero=True),
        )
    if form == "near":
        return ("near", _parse_vec3(rest, "the point of near:", spec))
    raise argparse.ArgumentTypeError(f"{spec!r}: SELECTOR must be one of {_SELECTOR_FORMS}")


def _selector_region(kind: str, selector: tuple, box: Any) -> Region:
    """Turn a parsed CLI selector into a ``Region``, with tolerances relative to the size of
    the bounding box ``box``."""
    size = max(tuple(box.max - box.min))
    if selector[0] == "bbox":
        _, axis, side = selector
        corner = box.min if side == "min" else box.max
        value = tuple(corner)["xyz".index(axis)]
        return Region(kind, where=on_plane(**{axis: value}, tol=1e-6 * size))
    if selector[0] == "plane":
        _, point, normal = selector
        return Region(kind, where=in_plane(point, normal, tol=_CLI_REL_TOL * size))
    _, point = selector
    return Region(kind, select=nearest_face(point, tol=_CLI_REL_TOL * size))


def _parse_region(spec: str) -> tuple[str, str, tuple]:
    """Split ``NAME[:KIND]=SELECTOR`` into ``(name, kind, parsed selector)``. If KIND is
    omitted, it is inferred from NAME."""
    try:
        left, selector = spec.split("=", 1)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{spec!r}: write it as NAME[:KIND]=SELECTOR (e.g. inlet=xmin)"
        ) from None
    name, _, kind = left.partition(":")
    if not kind:
        kind = next((k for k in REGION_KINDS if name.lower().startswith(k)), "")
        if not kind:
            raise argparse.ArgumentTypeError(
                f"{spec!r}: cannot infer the kind from the name; write NAME:KIND=SELECTOR"
            )
    if kind not in REGION_KINDS:
        raise argparse.ArgumentTypeError(f"{spec!r}: unknown kind {kind!r}")
    return name, kind, _parse_selector(selector, spec)


def _load_shape(path: Path) -> Any:
    from build123d import Compound, Shape, import_brep, import_step

    suffix = path.suffix.lower()
    if suffix in (".step", ".stp"):
        loaded = import_step(path)
    elif suffix == ".brep":
        loaded = import_brep(path)
    else:
        raise ExportError(f"{path.name}: only .step / .stp / .brep files can be read")
    if isinstance(loaded, Shape):
        return loaded
    shapes = list(loaded)
    if len(shapes) == 1:
        return shapes[0]
    return Compound(shapes)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Turn a build123d / STEP shape into per-region STL files and geom.json "
                    "for LatticeBoltzmann.jl"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    export = sub.add_parser("export", help="export a STEP / BREP file")
    export.add_argument("input", type=Path, help=".step / .stp / .brep")
    export.add_argument("out_dir", type=Path)
    export.add_argument("--tolerance", type=float, required=True,
                        help="linear tolerance (absolute, in model units)")
    export.add_argument("--angular-tolerance", type=float, default=0.1,
                        help="angular tolerance [rad]")
    export.add_argument("--unit", default="mm", choices=sorted(UNIT_TO_M))
    export.add_argument("--interior", default="fluid", choices=("fluid", "solid"))
    export.add_argument("--name", default=None)
    export.add_argument(
        "--region", action="append", default=[], type=_parse_region,
        metavar="NAME[:KIND]=SELECTOR",
        help="make a region of the faces chosen by SELECTOR (repeatable; faces not chosen go "
             "to wall). SELECTOR is one of: xmin, xmax, ymin, ymax, zmin, zmax (the planar "
             "faces on that side of the bounding box); plane:PX,PY,PZ:NX,NY,NZ (the planar "
             "faces in the plane through point P with normal N; the sign of N is ignored and "
             "N may be rounded to within 1 degree); near:X,Y,Z (the one face whose centre is "
             "nearest to the point X). Examples: --region inlet=xmin, "
             "--region inlet=plane:0,0,0:-0.87,0,0.5, --region outlet=near:2.75,1,2.8",
    )

    check = sub.add_parser("check", help="read an output directory back and check it")
    check.add_argument("dir", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            result = check_geometry_dir(args.dir)
            print(
                f"OK: watertight, {result['n_triangles']} triangles, "
                f"{result['n_vertices']} vertices, "
                f"volume {result['volume']:.9g}, area {result['area']:.9g}"
            )
            return 0

        shape = _load_shape(args.input)
        box = shape.bounding_box()
        regions = {
            region_name: _selector_region(kind, selector, box)
            for region_name, kind, selector in args.region
        }
        geom = export_geometry(
            shape, args.out_dir, regions,
            tolerance=args.tolerance, angular_tolerance=args.angular_tolerance,
            unit=args.unit, interior=args.interior,
            name=args.name if args.name is not None else args.input.stem,
        )
    except (ExportError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"{args.out_dir / GEOM_JSON}: {geom['mesh']['n_triangles']} triangles, "
          f"unit {geom['unit']}")
    for region in geom["regions"]:
        print(f"  {region['name']:<12} {region['kind']:<7} {region['n_faces']:>4} faces, "
              f"{region['n_triangles']:>7} triangles, area {region['area']['mesh']:.6g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
