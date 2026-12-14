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

Usage (CLI, from STL files of another tool: Gmsh, snappyHexMesh-style multi-solid STL,
one STL per patch, ...)::

    uv run python/lbm_export.py import model.stl -o out/model --unit mm \
        --kind inlet=inlet --kind outlet=outlet
    uv run python/lbm_export.py import inlet.stl outlet.stl walls.stl -o out/model \
        --unit mm --kind inlet=inlet --kind outlet=outlet --rename walls=wall

Each solid of a multi-solid ASCII STL, or each file with a single solid, is a patch; its
name (the solid name, or for a file with a single solid the file name) becomes the region
name. Vertices closer than the weld tolerance are merged,
T-junctions on the borders between patches are closed, and the result must be watertight.
Otherwise ``NotWatertightError`` lists the holes with their position, size and width.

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
import math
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


def weld_map(vertices: np.ndarray, weld_tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Group vertices that are within ``weld_tol`` of each other (transitively).

    Returns:
        ``(group, first)``: the group of each input vertex, numbered in order of the first
        vertex of each group in the input, and that first vertex (the representative) of
        each group.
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
    first = np.full(label.max() + 1, n, dtype=np.int64)
    np.minimum.at(first, label, np.arange(n))
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank[label], first[order]


def weld_vertices(
    vertices: np.ndarray, triangles: np.ndarray, weld_tol: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge vertices that are within ``weld_tol`` of each other into one.

    Returns:
        ``(vertices, triangles, keep)``. ``keep`` is a boolean array marking the input
        triangles that were kept (triangles in which two or more vertices coincide after merging are dropped).
    """
    group, first = weld_map(vertices, weld_tol)
    new_triangles = group[triangles]
    keep = _nondegenerate(new_triangles)
    return vertices[first], new_triangles[keep], keep


def _nondegenerate(triangles: np.ndarray) -> np.ndarray:
    a, b, c = triangles.T
    return (a != b) & (b != c) & (c != a)


def check_watertight(
    vertices: np.ndarray,
    triangles: np.ndarray,
    *,
    labels: tuple[np.ndarray, list[str]] | None = None,
) -> float:
    """Check that an indexed triangle mesh is watertight and return the volume it encloses.

    Conditions: (1) every directed edge appears only once, (2) every directed edge has a
    reversed partner (every edge is shared by exactly two triangles, in opposite
    directions), (3) no triangle appears twice (in either orientation), (4) the signed
    volume is positive (the normals point outwards). Vertices are compared by index, so
    merge coincident points with ``weld_vertices`` before calling this.

    Args:
        labels: optional ``(region, names)``: the region index of each triangle and the
            region names, used to name the regions in the error message.

    Raises:
        NotWatertightError: if a condition is not met. The message lists the holes (their
            position, size and width) and the regions that look reversed.
    """
    triangles = np.asarray(triangles, dtype=np.int64)
    vertices = np.asarray(vertices, dtype=np.float64)
    if len(triangles) == 0:
        raise NotWatertightError("the mesh has no triangles")
    report = describe_defects(vertices, triangles, labels=labels)
    if report is not None:
        raise NotWatertightError(report.message)
    volume = mesh_volume(vertices, triangles)
    if not volume > 0:
        raise NotWatertightError(
            f"the signed volume of the mesh is not positive ({volume:g}); "
            "the normals point inwards"
        )
    return volume


@dataclass(frozen=True)
class Hole:
    """A loop of edges that belong to only one triangle."""

    n_edges: int
    centre: tuple[float, float, float]
    extent: tuple[float, float, float]
    perimeter: float
    width: float  # the largest distance across the hole (inf if it could not be measured)
    shortest_edge: float
    regions: tuple[str, ...]
    closed: bool  # False for a chain of edges that does not close (next to orientation errors)


@dataclass(frozen=True)
class Defects:
    """What makes a mesh not watertight (see ``describe_defects``)."""

    open_edges: int
    repeated_edges: int
    duplicated_triangles: int
    holes: list[Hole]
    nonmanifold_edges: int
    reversed_regions: list[str]
    message: str


def _edges(triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Directed edges of the triangles and the triangle of each edge."""
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    return edges, np.tile(np.arange(len(triangles)), 3)


def _boundary_edge_mask(edges: np.ndarray, n: int) -> np.ndarray:
    """Edges that belong to only one triangle (in either direction)."""
    undirected = np.sort(edges, axis=1)
    _, inverse, counts = np.unique(
        undirected[:, 0] * n + undirected[:, 1], return_inverse=True, return_counts=True
    )
    return counts[inverse.reshape(-1)] == 1


def _boundary_loops(open_edges: np.ndarray) -> list[tuple[np.ndarray, bool]]:
    """Chain the open directed edges into loops: ``(edge indices, closed)``. Around a hole
    every vertex has as many outgoing open edges as incoming ones, so each walk closes;
    next to orientation errors a walk can stop before (``closed`` is then False)."""
    outgoing: dict[int, list[int]] = {}
    for i, a in enumerate(open_edges[:, 0].tolist()):
        outgoing.setdefault(a, []).append(i)
    used = np.zeros(len(open_edges), dtype=bool)
    loops = []
    for start in range(len(open_edges)):
        if used[start]:
            continue
        used[start] = True
        chain = [start]
        first, current = int(open_edges[start, 0]), int(open_edges[start, 1])
        while current != first:
            following = next((i for i in outgoing.get(current, ()) if not used[i]), None)
            if following is None:
                break
            used[following] = True
            chain.append(following)
            current = int(open_edges[following, 1])
        loops.append((np.array(chain, dtype=np.int64), current == first))
    return loops


def _hole_width(
    loop: np.ndarray, starts: np.ndarray, ends: np.ndarray, eps: float
) -> float:
    """The width of a hole (a closed loop of open edges): the largest, over the vertices of
    the loop, of the distance to the nearest point of another open edge across from the
    vertex (the line to that point makes more than about 37 degrees with the loop at the
    vertex; vertices where the loop turns back, the ends of a slit, are skipped). The open
    edges searched include those of other holes, so for a seam between two patches whose
    borders form two separate loops it is the gap between them. For a round hole it is
    about the diameter."""
    seg = ends - starts
    length = np.maximum(np.linalg.norm(seg, axis=1), 1e-300)
    direction = seg / length[:, None]
    incoming = np.roll(loop, 1)  # the edge of the loop that ends at each vertex
    tangent = direction[loop] + direction[incoming]
    norm = np.linalg.norm(tangent, axis=1)
    tangent = np.where(norm[:, None] > 1e-9, tangent / np.maximum(norm, 1e-300)[:, None],
                       direction[loop])
    # Where the loop turns back on itself (the end of a slit), there is nothing across
    cusp = np.einsum("ij,ij->i", direction[loop], direction[incoming]) < -0.5
    points = starts[loop]
    seg_len2 = length**2
    widest = []
    for lo in range(0, len(points), 256):
        m = points[lo:lo + 256, None, :]
        t = np.clip(np.einsum("ijk,jk->ij", m - starts[None], seg) / seg_len2, 0.0, 1.0)
        diff = starts[None] + t[..., None] * seg[None] - m
        dist = np.linalg.norm(diff, axis=2)
        along = np.abs(np.einsum("ijk,ik->ij", diff, tangent[lo:lo + 256]))
        facing = (along <= 0.8 * dist) | (dist <= eps)
        rows = np.arange(len(m))
        facing[rows, loop[lo:lo + 256]] = False
        facing[rows, incoming[lo:lo + 256]] = False
        nearest = np.where(facing, dist, np.inf).min(axis=1)
        nearest[cusp[lo:lo + 256]] = np.inf
        widest.extend(nearest[np.isfinite(nearest)].tolist())
    return max(widest) if widest else float("inf")


def _flip_set(
    pair_regions: np.ndarray, same: np.ndarray, region: np.ndarray, n_regions: int
) -> list[int] | None:
    """The smallest set of regions to reverse so that, along the borders between regions,
    neighbouring triangles run in opposite directions. ``pair_regions`` holds the regions
    of the two triangles of each edge shared by two triangles of different regions, and
    ``same`` whether they run the same way. Returns ``None`` if no set of whole regions does
    it (the orientation is inconsistent within a region as well)."""
    kinds: dict[tuple[int, int], set[bool]] = {}
    for (r0, r1), s in zip(pair_regions.tolist(), same.tolist()):
        kinds.setdefault((min(r0, r1), max(r0, r1)), set()).add(bool(s))
    neighbours: dict[int, list[tuple[int, bool]]] = {}
    for (r0, r1), seen in kinds.items():
        if len(seen) > 1:
            return None  # both directions along one border: flipping whole regions cannot help
        (differ,) = seen  # the same direction: exactly one of the two must be reversed
        neighbours.setdefault(r0, []).append((r1, differ))
        neighbours.setdefault(r1, []).append((r0, differ))
    size = np.bincount(region, minlength=n_regions)
    flip = [-1] * n_regions
    chosen: list[int] = []
    for start in range(n_regions):
        if flip[start] >= 0 or start not in neighbours:
            continue
        flip[start] = 0
        component, stack = [start], [start]
        while stack:
            r = stack.pop()
            for s, differ in neighbours[r]:
                want = flip[r] ^ int(differ)
                if flip[s] < 0:
                    flip[s] = want
                    component.append(s)
                    stack.append(s)
                elif flip[s] != want:
                    return None
        ones = [r for r in component if flip[r]]
        zeros = [r for r in component if not flip[r]]
        # Reverse the side with fewer regions (then fewer triangles)
        chosen += min((ones, zeros), key=lambda side: (len(side), int(size[side].sum())))
    return sorted(chosen)


def describe_defects(
    vertices: np.ndarray,
    triangles: np.ndarray,
    *,
    labels: tuple[np.ndarray, list[str]] | None = None,
    max_holes: int = 5,
) -> Defects | None:
    """Find what makes an indexed mesh not watertight, or ``None`` if every edge is shared
    by exactly two triangles in opposite directions and no triangle appears twice (the
    volume is not checked).

    Holes are the loops of edges that belong to only one triangle. For each hole the
    report gives its centre, the size of its bounding box, its perimeter and its width (the
    largest distance across it: the gap of a seam where the vertices of neighbouring
    patches do not meet, or about the diameter of a missing face). With ``labels`` (the
    region of each triangle and the region names), it also names the regions next to each
    hole, and the smallest set of regions whose reversal makes the orientation agree along
    the borders between regions.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    n = max(len(vertices), int(triangles.max()) + 1)
    edges, edge_triangle = _edges(triangles)
    forward = edges[:, 0] * n + edges[:, 1]
    unique, counts = np.unique(forward, return_counts=True)
    repeated = int((counts > 1).sum())
    n_open = int((~np.isin(edges[:, 1] * n + edges[:, 0], forward)).sum())
    _, tri_inverse, tri_counts = np.unique(
        np.sort(triangles, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    duplicated = tri_counts[tri_inverse.reshape(-1)] > 1
    n_duplicated = int(duplicated.sum())
    if not repeated and not n_open and not n_duplicated:
        return None

    region, names = labels if labels is not None else (None, [])

    def region_names(tris: np.ndarray) -> tuple[str, ...]:
        if region is None:
            return ()
        return tuple(names[r] for r in np.unique(region[tris]))

    def fmt(v) -> str:
        return "(" + ", ".join(f"{float(x):.6g}" for x in v) + ")"

    scale = float(np.abs(vertices).max()) if len(vertices) else 1.0
    lines = [
        "the mesh is not watertight: "
        f"unmatched directed edges: {n_open}, repeated directed edges: {repeated} "
        f"({len(triangles)} triangles)."
    ]
    if n_duplicated:
        where = region_names(np.flatnonzero(duplicated))
        sample = fmt(vertices[triangles[np.flatnonzero(duplicated)[0]]].mean(axis=0))
        lines.append(
            f"{n_duplicated} triangles have the same vertices as another triangle (duplicated "
            f"triangles, in either orientation), e.g. around {sample}"
            + (f"; in regions {', '.join(where)}." if where else ".")
        )

    # Edges of only one triangle bound the holes. An edge whose reverse is missing but which
    # appears twice in the same direction is an orientation problem, reported below.
    hole_mask = _boundary_edge_mask(edges, n)
    holes: list[Hole] = []
    if hole_mask.any():
        open_edges = edges[hole_mask]
        open_triangles = edge_triangle[hole_mask]
        starts, ends = vertices[open_edges[:, 0]], vertices[open_edges[:, 1]]
        lengths = np.linalg.norm(ends - starts, axis=1)
        loops = _boundary_loops(open_edges)
        loops.sort(key=lambda item: (not item[1], -float(lengths[item[0]].sum())))
        for loop, closed in loops[:max_holes]:
            points = starts[loop] if closed else np.concatenate([starts[loop], ends[loop[-1:]]])
            width = (_hole_width(loop, starts, ends, eps=1e-9 * max(scale, 1e-300))
                     if closed else float("inf"))
            holes.append(Hole(
                n_edges=len(loop),
                centre=tuple(float(x) for x in points.mean(axis=0)),
                extent=tuple(float(x) for x in points.max(axis=0) - points.min(axis=0)),
                perimeter=float(lengths[loop].sum()),
                width=width,
                shortest_edge=float(lengths[loop].min()),
                regions=region_names(open_triangles[loop]),
                closed=closed,
            ))
        lines.append(
            f"{len(loops)} hole(s) (loops of edges that belong to only one triangle), "
            "largest first:"
        )
        for hole in holes:
            where = f"; next to regions {', '.join(hole.regions)}" if hole.regions else ""
            if hole.closed:
                width = f"width {hole.width:.3g}" if math.isfinite(hole.width) else "width unknown"
            else:
                width = "does not close (next to triangles of inconsistent orientation)"
            lines.append(
                f"  - around {fmt(hole.centre)}: {hole.n_edges} edges, extent "
                f"{fmt(hole.extent)}, perimeter {hole.perimeter:.6g}, {width}{where}"
            )
        if len(loops) > max_holes:
            lines.append(f"  - ... and {len(loops) - max_holes} more")
        lines.append(
            "  A narrow hole (small width) is usually a seam where the vertices of "
            "neighbouring patches do not coincide; a wide one is a missing face."
        )

    nonmanifold = 0
    reversed_regions: list[str] = []
    if repeated:
        undirected = np.sort(edges, axis=1)
        key = undirected[:, 0] * n + undirected[:, 1]
        order = np.argsort(key, kind="stable")
        sorted_key = key[order]
        group_start = np.r_[0, np.flatnonzero(np.diff(sorted_key)) + 1]
        group_size = np.diff(np.r_[group_start, len(order)])
        nonmanifold_first = order[group_start[group_size > 2]]
        nonmanifold = len(nonmanifold_first)
        if nonmanifold:
            sample = "; ".join(fmt(0.5 * (vertices[edges[e, 0]] + vertices[edges[e, 1]]))
                               for e in nonmanifold_first[:3])
            lines.append(
                f"{nonmanifold} edge(s) are shared by 3 or more triangles (duplicated "
                f"triangles or touching parts), e.g. at {sample}."
            )
        pair_start = group_start[group_size == 2]
        pairs = np.stack([order[pair_start], order[pair_start + 1]], axis=1)
        same = (edges[pairs[:, 0]] == edges[pairs[:, 1]]).all(axis=1)
        explained = False
        if region is not None and same.any():
            r0 = region[edge_triangle[pairs[:, 0]]]
            r1 = region[edge_triangle[pairs[:, 1]]]
            inside = (r0 == r1) & same
            for r in np.unique(r0[inside]):
                lines.append(
                    f"region {names[r]!r}: {int((inside & (r0 == r)).sum())} edge(s) inside "
                    "the region are shared by two triangles that run the same way "
                    "(inconsistent orientation within the region)."
                )
            border = r0 != r1
            if (border & same).any() and not inside.any():
                flip = _flip_set(
                    np.stack([r0[border], r1[border]], axis=1), same[border], region,
                    len(names),
                )
                if flip:
                    reversed_regions = [names[r] for r in flip]
                    lines.append(
                        "region(s) " + ", ".join(repr(x) for x in reversed_regions)
                        + " look reversed: along their border, the triangles run the same "
                        "way as those of the neighbouring regions."
                    )
                    explained = True
            explained = explained or bool(inside.any())
        if same.any() and not explained:
            sample = "; ".join(fmt(vertices[edges[p[0], 0]]) + " -> " + fmt(vertices[edges[p[0], 1]])
                               for p in pairs[same][:3])
            lines.append(
                f"{int(same.sum())} edge(s) are shared by two triangles that run the same way "
                f"(inconsistent orientation), e.g. {sample}."
            )
    return Defects(
        open_edges=n_open,
        repeated_edges=repeated,
        duplicated_triangles=n_duplicated,
        holes=holes,
        nonmanifold_edges=nonmanifold,
        reversed_regions=reversed_regions,
        message="\n".join(lines),
    )


def inverted_parts(vertices: np.ndarray, triangles: np.ndarray) -> list[np.ndarray]:
    """The separate closed parts of a watertight mesh whose orientation does not fit their
    nesting, or that enclose no volume, as arrays of triangle indices.

    A part (triangles connected through edges) must enclose a positive volume, unless it
    is a cavity: a part lying inside another part, such as an obstacle surface inside a
    fluid region, whose normals then point into the cavity. Concretely, at a vertex of a
    part, the winding number of all the other parts must be 0 if the part's volume is
    positive and 1 if it is negative.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    m = len(triangles)
    edges, edge_triangle = _edges(triangles)
    undirected = np.sort(edges, axis=1)
    key = undirected[:, 0] * len(vertices) + undirected[:, 1]
    order = np.argsort(key, kind="stable")
    shared = key[order][1:] == key[order][:-1]
    graph = coo_matrix(
        (np.ones(int(shared.sum()), dtype=bool),
         (edge_triangle[order][:-1][shared], edge_triangle[order][1:][shared])),
        shape=(m, m),
    )
    n_parts, label = connected_components(graph, directed=False)
    if n_parts == 1:
        return []
    v = vertices - vertices.mean(axis=0)
    a, b, c = (v[triangles[:, k]] for k in range(3))
    volume = np.bincount(label, weights=np.einsum("ij,ij->i", a, np.cross(b, c)) / 6,
                         minlength=n_parts)
    wrong = []
    for part in range(n_parts):
        own = v[triangles[label == part]].reshape(-1, 3)
        extent = float(np.linalg.norm(own.max(axis=0) - own.min(axis=0)))
        if abs(volume[part]) <= 1e-12 * extent**3:
            wrong.append(np.flatnonzero(label == part))  # encloses no volume (flat)
            continue
        point = v[triangles[np.argmax(label == part), 0]]
        others = label != part
        pa, pb, pc = a[others] - point, b[others] - point, c[others] - point
        la, lb, lc = (np.linalg.norm(x, axis=1) for x in (pa, pb, pc))
        numerator = np.einsum("ij,ij->i", pa, np.cross(pb, pc))
        denominator = (la * lb * lc + np.einsum("ij,ij->i", pa, pb) * lc
                       + np.einsum("ij,ij->i", pa, pc) * lb + np.einsum("ij,ij->i", pb, pc) * la)
        winding = float(2 * np.arctan2(numerator, denominator).sum() / (4 * np.pi))
        expected = 1.0 if volume[part] < 0 else 0.0
        if abs(winding - expected) > 0.5:
            wrong.append(np.flatnonzero(label == part))
    return wrong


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
    volume_mesh = check_watertight(welded32, triangles, labels=(owner[face_index], names))

    triangle_owner = owner[face_index]
    own_faces = [[faces[k] for k in np.flatnonzero(owner == r)] for r in range(len(names))]
    region_entries, region_meshes, triangle_area = _region_entries(
        welded32, triangles, triangle_owner, names,
        kinds=[kinds.get(n, "wall") for n in names],
        n_faces=[len(f) for f in own_faces],
        area_cad=[float(sum(f.area for f in fs)) for fs in own_faces],
    )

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

    _write_output(Path(out_dir), geom, welded32, region_meshes)
    return geom


def _region_entries(
    vertices32: np.ndarray,
    triangles: np.ndarray,
    triangle_owner: np.ndarray,
    names: list[str],
    *,
    kinds: list[str],
    n_faces: list[int],
    area_cad: list[float],
) -> tuple[list[dict[str, Any]], list[np.ndarray], np.ndarray]:
    """The ``regions`` entries of ``geom.json``, the triangles of each region, and the area
    of each triangle."""
    triangle_area = np.linalg.norm(triangle_area_vectors(vertices32, triangles), axis=1)
    diagonal = float(np.linalg.norm(vertices32.max(axis=0) - vertices32.min(axis=0)))
    entries = []
    meshes = []
    for r, region_name in enumerate(names):
        mask = triangle_owner == r
        if not mask.any():
            raise ExportError(f"region {region_name!r}: no triangles are left")
        tri = triangles[mask]
        entry: dict[str, Any] = {
            "name": region_name,
            "kind": kinds[r],
            "file": f"{region_name}.stl",
            "n_faces": int(n_faces[r]),
            "n_triangles": int(mask.sum()),
            "area": {
                "cad": float(area_cad[r]),
                "mesh": float(triangle_area[mask].sum()),
            },
            "bbox": _bbox(vertices32[np.unique(tri)]),
        }
        plane = _plane_of(vertices32, tri, diagonal)
        if plane is not None:
            entry["plane"] = plane
        entries.append(entry)
        meshes.append(tri)
    return entries, meshes, triangle_area


def _write_output(
    out: Path, geom: dict[str, Any], vertices32: np.ndarray, region_meshes: list[np.ndarray]
) -> None:
    """Write the STL of each region and ``geom.json``, replacing a previous output. Call it
    only when nothing has raised, so that an error leaves the directory untouched."""
    out.mkdir(parents=True, exist_ok=True)
    _remove_previous(out)
    for entry, tri in zip(geom["regions"], region_meshes):
        header = f"{FORMAT_NAME} v{FORMAT_VERSION} region={entry['name']} unit={geom['unit']}"
        write_binary_stl(out / entry["file"], vertices32, tri, header[:80])
    (out / GEOM_JSON).write_text(_dump_json(geom), encoding="utf-8")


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
    volume = check_watertight(
        vertices, triangles,
        labels=(region_index, [str(r.get("name", f"regions[{k}]")) for k, r in enumerate(geom["regions"])]),
    )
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
# Importing STL files of other tools (does not depend on build123d)
# ---------------------------------------------------------------------------

#: Default weld tolerance, relative to the size of the model (the larger of the largest
#: absolute coordinate and the diagonal of the bounding box). ASCII STL written with 7
#: significant digits (``%e``) is off by at most 5e-7 of the coordinate.
DEFAULT_WELD_TOLERANCE = 1e-6

_INVALID_NAME_CHARS = re.compile(r"[^A-Za-z0-9_-]+")


@dataclass(frozen=True)
class Patch:
    """One solid of an STL file: a patch of the surface.

    ``name`` is the solid name in a file with several solids, and the file name without its
    suffix for a file with a single solid (binary or ASCII; tools often write the same
    solid name, such as "Mesh", into every file of a per-patch export). Unnamed solids in a
    file with several are numbered: ``<file>_1``, ``<file>_2``, ... ``triangles`` is an ``(n, 3, 3)`` float64 array.
    """

    name: str
    file: str
    triangles: np.ndarray


def read_stl_patches(path: str | Path) -> list[Patch]:
    """Read an STL file, binary or ASCII, as a list of patches (one per solid).

    A file whose size is ``84 + 50 n`` (``n`` from the header) is read as binary, even if
    its header starts with ``solid``; it is one patch. An ASCII file may hold several
    solids (``solid NAME ... endsolid``), as written for snappyHexMesh; each becomes a
    patch named after its solid. Solids without triangles are skipped.
    """
    path = Path(path)
    data = path.read_bytes()
    if len(data) >= 84:
        (n,) = struct.unpack_from("<I", data, 80)
        if len(data) == 84 + 50 * n:
            _, vertices = read_binary_stl(path)
            if n == 0:
                raise ExportError(f"{path.name}: the binary STL has no triangles")
            triangles = vertices.astype(np.float64)
            if not np.isfinite(triangles).all():
                raise ExportError(f"{path.name}: coordinates contain NaN or Inf")
            return [Patch(path.stem, path.name, triangles)]
    text = data.removeprefix(b"\xef\xbb\xbf").decode("latin-1")
    if not text.lstrip().lower().startswith("solid"):
        raise ExportError(
            f"{path.name}: not an STL file (as a binary STL its size of {len(data)} bytes does "
            "not match the triangle count in its header, and it does not start with 'solid')"
        )
    return _parse_ascii_stl(text, path)


def _parse_ascii_stl(text: str, path: Path) -> list[Patch]:
    solids: list[tuple[str, list[list[list[float]]]]] = []
    current: tuple[str, list[list[list[float]]]] | None = None
    corners: list[list[float]] = []
    in_facet = False

    def fail(lineno: int, message: str) -> None:
        raise ExportError(f"{path.name}: line {lineno}: {message}")

    lineno = 0
    for lineno, line in enumerate(text.splitlines(), 1):
        tokens = line.split()
        if not tokens:
            continue
        key = tokens[0].lower()
        if key == "solid":
            if current is not None:
                fail(lineno, "'solid' inside a solid ('endsolid' is missing)")
            current = (" ".join(tokens[1:]), [])
        elif key == "endsolid":
            if current is None or in_facet:
                fail(lineno, "'endsolid' without a matching 'solid', or inside a facet")
            solids.append(current)
            current = None
        elif key == "facet":
            if current is None or in_facet:
                fail(lineno, "'facet' outside a solid, or inside another facet")
            in_facet = True
            corners = []
        elif key == "vertex":
            if not in_facet:
                fail(lineno, "'vertex' outside a facet")
            try:
                point = [float(x) for x in tokens[1:4]]
            except ValueError:
                point = []
            if len(tokens) != 4 or len(point) != 3 or not all(map(math.isfinite, point)):
                fail(lineno, f"cannot read a vertex: {line.strip()!r}")
            corners.append(point)
        elif key == "endfacet":
            if not in_facet or len(corners) != 3:
                fail(lineno, f"a facet must have 3 vertices (it has {len(corners)})")
            current[1].append(corners)  # type: ignore[index]
            in_facet = False
        elif key not in ("outer", "endloop"):
            fail(lineno, f"unexpected {tokens[0]!r}")
    if current is not None or in_facet:
        fail(lineno, "the file ends inside a solid; it may be truncated")
    solids = [(name.strip(), facets) for name, facets in solids if facets]
    if len(solids) == 1:
        # One patch per file: the file name is the patch name (tools often write the same
        # solid name, such as "Mesh", into every file)
        solids = [(path.stem, solids[0][1])]
    unnamed = [k for k, (name, _) in enumerate(solids) if not name]
    patches = []
    for k, (name, facets) in enumerate(solids):
        if not name:
            name = f"{path.stem}_{unnamed.index(k) + 1}"
        patches.append(Patch(name, path.name, np.array(facets, dtype=np.float64)))
    if not patches:
        raise ExportError(f"{path.name}: no facets found")
    return patches


def _sanitized(name: str) -> str:
    """A region name made from a patch name: runs of characters other than letters, digits,
    '_' and '-' become '_' (``Gmsh Surface 1`` -> ``Gmsh_Surface_1``)."""
    clean = _INVALID_NAME_CHARS.sub("_", name).strip("_")
    return "_" + clean if clean.startswith("-") else clean


def split_t_junctions(
    vertices: np.ndarray, triangles: np.ndarray, owner: np.ndarray, tolerance: float,
    *, max_passes: int = 32,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Close T-junctions: where a vertex of one patch lies on an open edge of the
    neighbouring patch (within ``tolerance`` of the edge, farther than ``tolerance`` from
    its ends), split the triangle of that edge so that the edge passes through the vertex.

    Patches meshed separately can put different numbers of vertices on their common
    border; welding cannot close such a seam, splitting can. Only edges that belong to one
    triangle are split, so a watertight mesh is returned unchanged.

    Returns:
        ``(triangles, owner, number of triangles split)``.
    """
    from scipy.spatial import cKDTree

    total = 0
    for _ in range(max_passes):
        m = len(triangles)
        edges, edge_triangle = _edges(triangles)
        open_index = np.flatnonzero(_boundary_edge_mask(edges, len(vertices)))
        if not len(open_index):
            break
        boundary = np.unique(edges[open_index])
        tree = cKDTree(vertices[boundary])
        splits: dict[int, tuple[int, np.ndarray]] = {}
        for e in open_index.tolist():
            t = int(edge_triangle[e])
            if t in splits:
                continue  # one edge of a triangle per pass
            a, b = edges[e]
            pa, pb = vertices[a], vertices[b]
            d = pb - pa
            length2 = float(d @ d)
            if length2 == 0:
                continue
            length = math.sqrt(length2)
            c = triangles[t][(e // m + 2) % 3]
            near = boundary[tree.query_ball_point(0.5 * (pa + pb), 0.5 * length + tolerance)]
            near = near[(near != a) & (near != b) & (near != c)]
            if not len(near):
                continue
            rel = vertices[near] - pa
            s = rel @ d / length2
            distance = np.linalg.norm(rel - s[:, None] * d, axis=1)
            on_edge = (s * length > tolerance) & ((1 - s) * length > tolerance) & (
                distance <= tolerance
            )
            if on_edge.any():
                inner = near[on_edge][np.argsort(s[on_edge], kind="stable")]
                # Keep the orientation: every new triangle must face the way the old one did
                chain = vertices[np.r_[a, inner, b]]
                normal = np.cross(pb - pa, vertices[c] - pa)
                parts = np.cross(chain[1:] - chain[:-1], vertices[c] - chain[:-1])
                if (parts @ normal > 0).all():
                    splits[t] = (e // m, inner)
        if not splits:
            break
        keep = np.ones(m, dtype=bool)
        added: list[tuple[int, int, int]] = []
        added_owner: list[int] = []
        for t, (k, inner) in splits.items():
            keep[t] = False
            tri = triangles[t]
            a, b, c = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
            chain = [a, *inner.tolist(), b]
            for i in range(len(chain) - 1):
                added.append((chain[i], chain[i + 1], c))
                added_owner.append(int(owner[t]))
        triangles = np.concatenate([triangles[keep], np.array(added, dtype=np.int64)])
        owner = np.concatenate([owner[keep], np.array(added_owner, dtype=np.int64)])
        total += len(splits)
    return triangles, owner, total


def import_stl(
    inputs: Iterable[str | Path],
    out_dir: str | Path,
    *,
    unit: Any,
    interior: str = "fluid",
    kinds: Mapping[str, str] | None = None,
    rename: Mapping[str, str] | None = None,
    flip: Iterable[str] = (),
    weld_tolerance: float | None = None,
    scale: float = 1.0,
    name: str | None = None,
) -> dict[str, Any]:
    """Make ``geom.json`` and one binary STL per region from STL files of another tool.

    Each solid of the input files is a patch: the solids of a multi-solid ASCII STL (as
    written for snappyHexMesh; the solid name is the patch name), or one file per patch
    (a file with a single solid; the file name without ``.stl`` is the patch name). A patch name becomes the region
    name, after replacing characters other than letters, digits, '_' and '-' by '_'.
    Patches with the same region name (case ignored) are merged into one region.

    The patches are put together, vertices within ``weld_tolerance`` of each other are
    merged, T-junctions on the borders between patches are closed (see
    ``split_t_junctions``), the coordinates are rounded to float32, and the result is
    checked to be watertight (also: no duplicated triangles, and every separate closed part
    oriented to fit its nesting, see ``inverted_parts``). If all normals point inwards,
    every triangle is flipped.

    Args:
        inputs: STL files (binary or ASCII).
        out_dir: output directory (must not be the directory of an input file).
        unit: unit of the coordinates (after ``scale``): ``"um"``, ``"mm"``, ``"cm"``,
            ``"m"``, ``"in"`` or ``"ft"``. STL has no units, so it must be given.
        interior: what is inside the closed surface: ``"fluid"`` or ``"solid"``.
        kinds: region name -> kind (``"wall"``, ``"inlet"``, ``"outlet"``). Regions not
            listed are walls.
        rename: patch name -> region name. Several patches may get the same region name
            (they are merged). Keys may be the patch name as in the file or as sanitized.
        flip: region names whose triangles are reversed before anything else (for a patch
            written with its normals the wrong way).
        weld_tolerance: absolute, in the units after ``scale``. The default is
            ``DEFAULT_WELD_TOLERANCE`` times the larger of the largest absolute coordinate
            and the diagonal of the bounding box. Welding moves no vertex farther than this
            (rounding to float32 comes on top; ``tessellation.linear_tolerance`` records
            the larger of the two).
        scale: factor applied to the coordinates first (``0.001`` turns mm into m).
        name: name of the shape (written to ``geom.json``).

    Returns:
        The content written to ``geom.json``. Import details (weld tolerance, number of
        welded vertices, ...) are under ``generator``.

    Raises:
        NotWatertightError: the patches together are not watertight. The message gives
            the position, size and width of the holes and names reversed regions.
        RegionError: invalid names, kinds or region references.
        ExportError: unreadable input and other invalid arguments.
    """
    if interior not in ("fluid", "solid"):
        raise ExportError(f"interior must be 'fluid' or 'solid' (got {interior!r})")
    unit_name = _unit_name(unit)
    if not (math.isfinite(scale) and scale > 0):
        raise ExportError(f"scale must be a positive number (got {scale!r})")
    paths = [Path(p) for p in inputs]
    if not paths:
        raise ExportError("no input files")
    out = Path(out_dir)
    for p in paths:
        if p.resolve().parent == out.resolve():
            raise ExportError(
                f"{p.name}: write the output to another directory than the input files "
                "(the region STL files would overwrite them)"
            )

    patches = [patch for p in paths for patch in read_stl_patches(p)]

    # Patch name -> region name
    rename = dict(rename or {})
    used_keys: set[str] = set()
    names: list[str] = []
    index_of: dict[str, int] = {}
    region_of_patch = []
    patches_of: dict[int, list[str]] = {}
    for patch in patches:
        clean = _sanitized(patch.name)
        key = patch.name if patch.name in rename else clean if clean in rename else None
        if key is not None:
            used_keys.add(key)
            region_name = rename[key]
        else:
            region_name = clean
        if not _NAME_RE.match(region_name):
            raise RegionError(
                f"patch {patch.name!r} of {patch.file}: cannot make a region name of it; "
                f"give one with --rename '{patch.name}=NAME' (letters, digits, '_', '-')"
            )
        r = index_of.setdefault(region_name.lower(), len(names))
        if r == len(names):
            names.append(region_name)
        region_of_patch.append(r)
        patches_of.setdefault(r, []).append(patch.name)
    unknown = sorted(set(rename) - used_keys)
    if unknown:
        raise RegionError(
            f"--rename: no patch named {', '.join(map(repr, unknown))}; the patches are "
            + ", ".join(repr(p.name) for p in patches)
        )

    def region_index(region_name: str, what: str) -> int:
        r = index_of.get(region_name.lower())
        if r is None:
            raise RegionError(
                f"{what}: no region named {region_name!r}; the regions are {', '.join(names)}"
            )
        return r

    kind_of = ["wall"] * len(names)
    for region_name, kind in (kinds or {}).items():
        if kind not in REGION_KINDS:
            raise RegionError(
                f"unknown region kind {kind!r} for {region_name!r}; allowed kinds are "
                f"{', '.join(REGION_KINDS)}"
            )
        kind_of[region_index(region_name, "--kind")] = kind
    flipped = sorted({region_index(f, "--flip") for f in flip})

    tri = np.concatenate([p.triangles for p in patches]) * scale
    owner = np.concatenate([
        np.full(len(p.triangles), region_of_patch[k], dtype=np.int64)
        for k, p in enumerate(patches)
    ])
    for r in flipped:
        tri[owner == r] = tri[owner == r][:, [0, 2, 1], :]
    owner_in = owner

    # Values of the input itself, before welding and rounding (written as "cad")
    area_in = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    centred = tri - tri.reshape(-1, 3).mean(axis=0)
    volume_in = float(
        np.einsum("ij,ij->i", centred[:, 0], np.cross(centred[:, 1], centred[:, 2])).sum() / 6
    )

    flat = tri.reshape(-1, 3)
    size = max(float(np.abs(flat).max()), float(np.linalg.norm(flat.max(axis=0) - flat.min(axis=0))))
    tolerance = DEFAULT_WELD_TOLERANCE * size if weld_tolerance is None else float(weld_tolerance)
    if not (math.isfinite(tolerance) and tolerance > 0):
        raise ExportError(f"the weld tolerance must be a positive number (got {tolerance!r})")

    group, first = weld_map(flat, tolerance)
    welded = flat[first]
    largest_move = float(np.linalg.norm(flat - welded[group], axis=1).max())
    if largest_move > tolerance:
        raise ExportError(
            f"welding would move a vertex by {largest_move:.3g}, more than the weld tolerance "
            f"{tolerance:.3g}: vertices closer than the tolerance form chains, so the tolerance "
            "is too large for this mesh. Give a smaller --weld-tol"
        )
    n_exact = len(np.unique(flat, axis=0))
    triangles = group.reshape(-1, 3)
    keep = _nondegenerate(triangles)
    triangles, owner = triangles[keep], owner[keep]

    triangles, owner, split = split_t_junctions(welded, triangles, owner, tolerance)

    # Round to the float32 values written to the STL and merge vertices that coincide there
    welded32 = welded.astype(np.float32) + np.float32(0)  # write -0.0 as 0.0
    if not np.isfinite(welded32).all():
        raise ExportError("vertex coordinates are not finite in float32")
    vertices32, inverse = np.unique(welded32, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    triangles = inverse[triangles]
    keep = _nondegenerate(triangles)
    triangles, owner = triangles[keep], owner[keep]
    # How far each input vertex ended up from where it was (welding and rounding)
    largest_move = float(np.linalg.norm(flat - vertices32[inverse[group]], axis=1).max())

    if not len(triangles):
        raise NotWatertightError("no triangles are left after welding")
    defects = describe_defects(vertices32, triangles, labels=(owner, names))
    if defects is not None:
        raise NotWatertightError(_import_hints(defects, tolerance, size))
    volume = mesh_volume(vertices32, triangles)
    reoriented = False
    if volume < 0:
        triangles = triangles[:, [0, 2, 1]]
        volume, volume_in, reoriented = -volume, -volume_in, True
    if not volume > 0:
        raise NotWatertightError(f"the enclosed volume is not positive ({volume:g})")
    wrong = inverted_parts(vertices32, triangles)
    if wrong:
        listed = "; ".join(
            f"around {tuple(round(float(x), 6) for x in vertices32[triangles[c]].reshape(-1, 3).mean(axis=0))}"
            f" (regions {', '.join(sorted({names[r] for r in owner[c]}))})"
            for c in wrong[:5]
        )
        raise NotWatertightError(
            f"{len(wrong)} separate closed part(s) of the surface have their normals pointing "
            f"inwards (or enclose no volume): {listed}. Reverse their regions with --flip, or fix the normals in the "
            "tool that made them"
        )

    region_entries, region_meshes, triangle_area = _region_entries(
        vertices32, triangles, owner, names,
        kinds=kind_of,
        n_faces=[len(patches_of[r]) for r in range(len(names))],
        area_cad=np.bincount(owner_in, weights=area_in, minlength=len(names)).tolist(),
    )
    used = vertices32[np.unique(triangles)]
    geom: dict[str, Any] = {"format": FORMAT_NAME, "format_version": FORMAT_VERSION}
    if name is not None:
        geom["name"] = name
    geom.update(
        {
            "unit": unit_name,
            "unit_to_m": UNIT_TO_M[unit_name],
            "interior": interior,
            "bbox": _bbox(used),
            "volume": {"cad": volume_in, "mesh": volume},
            "area": {"cad": float(area_in.sum()), "mesh": float(triangle_area.sum())},
            "mesh": {
                "n_vertices": int(len(used)),
                "n_triangles": int(len(triangles)),
                "watertight": True,
            },
            "tessellation": {
                "linear_tolerance": max(tolerance, largest_move),
                "angular_tolerance": math.pi,
                "relative": False,
            },
            "regions": region_entries,
            "generator": {
                "name": "lbm_export.py",
                "command": "import",
                "inputs": [p.name for p in paths],
                "patches": {names[r]: patches_of[r] for r in range(len(names))},
                "scale": float(scale),
                "weld_tolerance": tolerance,
                "welded_vertices": int(n_exact - len(welded)),
                "largest_move": largest_move,
                "split_triangles": int(split),
                "flipped_regions": [names[r] for r in flipped],
                "reoriented": reoriented,
                "numpy": metadata.version("numpy"),
                "scipy": metadata.version("scipy"),
            },
        }
    )
    _write_output(out, geom, vertices32, region_meshes)
    return geom


def _import_hints(defects: Defects, tolerance: float, size: float) -> str:
    """The message of ``describe_defects`` with advice for ``import``."""
    lines = [defects.message]
    closed = [h for h in defects.holes if h.closed]
    narrow = [h for h in closed if math.isfinite(h.width) and h.width < 1e-2 * size]
    # Welding closes a seam only if the vertices along it are farther apart than its width;
    # otherwise the vertices of one side are merged with each other (a chain)
    weldable = [h for h in narrow if 1.5 * h.width < h.shortest_edge]
    if weldable and len(weldable) == len(narrow):
        width = max(h.width for h in weldable)
        lines.append(
            f"The widest narrow hole listed is {width:.3g} across (the weld tolerance is "
            f"{tolerance:.3g}). If the patches are meant to meet there, a --weld-tol a little "
            f"larger than that may close it, e.g. --weld-tol {1.5 * width:.2g} (vertices then "
            "move by up to that distance)."
        )
    if len(weldable) < len(narrow):
        hole = next(h for h in narrow if h not in weldable)
        lines.append(
            f"Welding is unlikely to close the narrow hole around "
            f"({', '.join(f'{x:.6g}' for x in hole.centre)}): it is {hole.width:.3g} across, "
            f"but the edges along it are as short as {hole.shortest_edge:.3g}, so a tolerance "
            "above its width would also merge neighbouring vertices of the same side. The "
            "patches on its two sides probably divide their common border differently (e.g. "
            "a curve approximated by different polygons); mesh them with the same divisions "
            "along the border, for example by meshing the whole surface at once."
        )
    if any(not math.isfinite(h.width) or h.width >= 1e-2 * size for h in closed):
        lines.append(
            "A wide hole is a missing patch or an opening: add the patch to the inputs, or "
            "close the surface in the tool that made it."
        )
    if defects.reversed_regions:
        lines.append(
            "Reverse the region(s) with --flip "
            + " --flip ".join(defects.reversed_regions)
            + " (or fix the normals in the tool that made them)."
        )
    if defects.duplicated_triangles:
        lines.append(
            "Duplicated triangles: check that no patch is given twice (in two files, or as "
            "two solids of different names)."
        )
    return "\n".join(lines)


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

    imp = sub.add_parser(
        "import",
        help="make geom.json and per-region STL files from STL files of another tool",
        description="Make geom.json and one STL per region from STL files of another tool: "
                    "one file per patch (the file name is the region name), or multi-solid "
                    "ASCII STL (each solid name is a region name, as for snappyHexMesh; a "
                    "file with a single solid is named after the file). "
                    "Nearly coincident vertices are welded, T-junctions on the borders "
                    "between patches are closed, and the result is checked to be watertight; "
                    "if it is not, the holes are listed with their position and size.",
    )
    imp.add_argument("inputs", type=Path, nargs="+", metavar="STL",
                     help="STL files, binary or ASCII (several solids per ASCII file allowed)")
    imp.add_argument("-o", "--out", type=Path, required=True, metavar="DIR",
                     help="output directory (not the directory of an input file)")
    imp.add_argument("--unit", required=True, choices=sorted(UNIT_TO_M),
                     help="unit of the coordinates (after --scale); STL has no units")
    imp.add_argument("--scale", type=float, default=1.0,
                     help="multiply the coordinates by this first (e.g. 0.001 with --unit m "
                          "for a file in mm)")
    imp.add_argument("--interior", default="fluid", choices=("fluid", "solid"))
    imp.add_argument("--name", default=None, help="name of the shape (default: first input file)")
    imp.add_argument("--kind", action="append", default=[], type=_parse_pair("NAME=KIND"),
                     metavar="NAME=KIND",
                     help="kind of a region: wall, inlet or outlet (repeatable; regions not "
                          "given are walls). Example: --kind inlet=inlet --kind outlet=outlet")
    imp.add_argument("--rename", action="append", default=[], type=_parse_pair("PATCH=NAME"),
                     metavar="PATCH=NAME",
                     help="region name for a patch (repeatable). Patches with the same region "
                          "name are merged, e.g. --rename top=wall --rename bottom=wall")
    imp.add_argument("--flip", action="append", default=[], metavar="NAME",
                     help="reverse the triangles of a region whose normals point the wrong way "
                          "(repeatable)")
    imp.add_argument("--weld-tol", type=float, default=None, metavar="TOL",
                     help="merge vertices closer than this (absolute, after --scale). Default: "
                          f"{DEFAULT_WELD_TOLERANCE:g} times the size of the model")

    args = parser.parse_args(argv)
    try:
        if args.command == "import":
            geom = import_stl(
                args.inputs, args.out, unit=args.unit, interior=args.interior,
                kinds=dict(args.kind), rename=dict(args.rename), flip=args.flip,
                weld_tolerance=args.weld_tol, scale=args.scale,
                name=args.name if args.name is not None else args.inputs[0].stem,
            )
            _print_summary(args.out, geom)
            gen = geom["generator"]
            print(f"  welded {gen['welded_vertices']} vertices (tolerance "
                  f"{gen['weld_tolerance']:.3g}, largest move {gen['largest_move']:.3g}), "
                  f"split {gen['split_triangles']} triangles at T-junctions")
            if gen["reoriented"]:
                print("  note: all normals pointed inwards; every triangle was flipped")
            for region in geom["regions"]:
                if region["kind"] == "wall" and region["name"].lower().startswith(("inlet", "outlet")):
                    kind = "inlet" if region["name"].lower().startswith("inlet") else "outlet"
                    print(f"  note: region {region['name']!r} is a wall; for an opening give "
                          f"--kind {region['name']}={kind}")
            return 0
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
    _print_summary(args.out_dir, geom)
    return 0


def _print_summary(out_dir: Path, geom: dict[str, Any]) -> None:
    print(f"{out_dir / GEOM_JSON}: {geom['mesh']['n_triangles']} triangles, "
          f"unit {geom['unit']}")
    width = max(12, *(len(r["name"]) for r in geom["regions"]))
    for region in geom["regions"]:
        print(f"  {region['name']:<{width}} {region['kind']:<7} {region['n_faces']:>4} faces, "
              f"{region['n_triangles']:>7} triangles, area {region['area']['mesh']:.6g}")


def _parse_pair(form: str) -> Callable[[str], tuple[str, str]]:
    """argparse type for ``LEFT=RIGHT``."""

    def parse(spec: str) -> tuple[str, str]:
        left, sep, right = spec.partition("=")
        if not sep or not left or not right:
            raise argparse.ArgumentTypeError(f"{spec!r}: write it as {form}")
        return left, right

    return parse


if __name__ == "__main__":
    sys.exit(main())
