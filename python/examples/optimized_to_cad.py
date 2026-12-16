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
"""Take an optimized flow channel (an STL written by ``isosurface`` and ``write_stl``) back into build123d.

The STL is the closed surface of the fluid region of a topology optimization (``phase = :fluid``),
for a 2D design extruded along z. The script

1. reads the STL into a B-rep solid: build123d's ``Mesher`` makes one planar face per triangle and
   sews them (``BRepBuilderAPI_Sewing``), then ``clean()`` (``ShapeUpgrade_UnifySameDomain``) merges
   coplanar neighbours, so the flat caps of an extruded design become single faces;
2. finds the openings: the planar faces on the two ends of the bounding box along ``--axis``;
3. extends every opening outwards by ``--extension`` (a straight inlet or outlet pipe), and fuses
   them with the channel: the fluid region for CAD;
4. cuts the fluid region out of a block that adds ``--wall`` of material around the channel: the
   part (a manifold plate with the optimized channel inside);
5. writes ``fluid.step`` and ``part.step`` to the output directory, and with ``--geom`` also the
   channel without extensions as ``geom.json`` + STL (``lbm_export.export_geometry``, openings on
   the low end as ``inlet`` and on the high end as ``outlet``), which ``read_geometry`` reads back.

Lengths are in the units of the STL (mm for the tutorial).

    uv run python/examples/optimized_to_cad.py channel.stl out --wall 3 --extension 10 --geom out/geom

Limits: every triangle becomes a B-rep face before the merge, so reading takes seconds for 10^4
triangles and grows faster than linearly; a full 3D design of 10^5 to 10^6 triangles is slow and
may fail to sew. Curved walls stay faceted (planar faces of the lattice scale): the solid is good
for booleans, printing and machining, but not a smooth surface to edit. For a smooth CAD model,
trace the contours in CAD or fit surfaces to the mesh.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True  # do not leave __pycache__ in the repository
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build123d import Box, Mesher, Solid, Unit, Vector, export_step, extrude  # noqa: E402

from lbm_export import Region, export_geometry, on_plane  # noqa: E402

AXES = {"x": 0, "y": 1, "z": 2}
STEP_UNITS = {"um": Unit.MC, "mm": Unit.MM, "cm": Unit.CM, "m": Unit.M, "in": Unit.IN, "ft": Unit.FT}


def tuple3(v: Vector) -> tuple[float, float, float]:
    return (v.X, v.Y, v.Z)


def read_solid(path: Path) -> Solid:
    """The closed STL as a B-rep solid with coplanar faces merged."""
    shapes = Mesher().read(path)
    if len(shapes) != 1:
        raise ValueError(f"{path}: expected one mesh, found {len(shapes)}")
    shape = shapes[0]
    if not isinstance(shape, Solid):
        raise ValueError(f"{path}: the mesh did not sew into a closed solid (got {type(shape).__name__}); "
                         "check it with iswatertight in Julia or `lbm_export.py check`")
    # Mesher puts every closed shell into one solid (the largest one as the outer shell). Several
    # shells mean parts that are not connected (or enclosed voids), which this script does not handle.
    shells = len(shape.shells())
    if shells != 1:
        raise ValueError(f"{path}: the mesh has {shells} closed shells; this script expects one connected "
                         "channel (write the parts to separate STL files)")
    solid = shape.clean()
    check_valid(solid, f"{path} as a solid")
    return solid


def check_valid(shape, what: str, solids: int = 1) -> None:
    """Stop before writing anything if OCCT finds the shape invalid."""
    if not shape.is_valid or len(shape.solids()) != solids:
        raise ValueError(f"{what}: not a valid shape of {solids} solid(s) "
                         f"(valid {shape.is_valid}, {len(shape.solids())} solid(s))")


def openings(solid: Solid, axis: int, tol: float):
    """The planar faces on the low and high ends of the bounding box along `axis`."""
    box = solid.bounding_box()
    lo, hi = tuple3(box.min)[axis], tuple3(box.max)[axis]
    low, high = [], []
    for face in solid.faces():
        if not face.is_planar:
            continue
        fb = face.bounding_box()
        if tuple3(fb.max)[axis] - tuple3(fb.min)[axis] > tol:
            continue  # not perpendicular to the axis
        c = tuple3(face.center())[axis]
        if abs(c - lo) <= tol:
            low.append(face)
        elif abs(c - hi) <= tol:
            high.append(face)
    return low, high


def extend(faces, direction: Vector, length: float):
    """Straight pipes of `length` grown outwards from the opening faces."""
    return [extrude(face, amount=length, dir=direction) for face in faces]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stl", type=Path, help="closed STL of the fluid region")
    parser.add_argument("out_dir", type=Path, help="output directory for fluid.step and part.step")
    parser.add_argument("--axis", default="x", choices=sorted(AXES), help="direction of the flow (default x)")
    parser.add_argument("--wall", type=float, default=3.0, help="material around the channel (default 3)")
    parser.add_argument("--extension", type=float, default=10.0,
                        help="length of the straight pipes added to the openings (default 10)")
    parser.add_argument("--geom", type=Path, default=None,
                        help="also write the channel (without extensions) as geom.json + STL here")
    parser.add_argument("--unit", default="mm", choices=sorted(STEP_UNITS),
                        help="unit of the STL coordinates, written to the STEP files and to --geom (default mm)")
    args = parser.parse_args()
    axis = AXES[args.axis]

    t0 = time.perf_counter()
    channel = read_solid(args.stl)
    t1 = time.perf_counter()
    box = channel.bounding_box()
    size = max(tuple3(box.size))
    print(f"channel: {len(channel.faces())} faces after merging, valid {channel.is_valid}, "
          f"volume {channel.volume:.6g}, read in {t1 - t0:.1f} s")

    low, high = openings(channel, axis, tol=1e-6 * size)
    if not low or not high:
        raise ValueError(f"no opening on the {'low' if not low else 'high'} end along {args.axis}")
    e = [0.0, 0.0, 0.0]
    e[axis] = 1.0
    out, back = Vector(*e), Vector(*(-x for x in e))
    print(f"openings: {len(low)} on the low end, {len(high)} on the high end; "
          f"areas {[round(f.area, 4) for f in low]} and {[round(f.area, 4) for f in high]}")

    fluid = channel
    for pipe in extend(low, back, args.extension) + extend(high, out, args.extension):
        fluid = fluid + pipe
    lo, hi = tuple3(box.min), tuple3(box.max)
    pad = [args.wall] * 3
    pad[axis] = 0.0  # the pipes stick out of the block on both ends
    size_block = [hi[d] - lo[d] + 2 * pad[d] for d in range(3)]
    center = [(lo[d] + hi[d]) / 2 for d in range(3)]
    block = Box(*size_block).translate(Vector(*center))
    part = block - fluid
    t2 = time.perf_counter()
    for name, shape in (("fluid", fluid), ("part", part)):
        print(f"{name}: {type(shape).__name__}, {len(shape.solids())} solid(s), {len(shape.faces())} faces, "
              f"valid {shape.is_valid}, volume {shape.volume:.6g}")
        check_valid(shape, name)
    print(f"block volume - fluid volume inside the block = {block.volume - channel.volume:.6g} "
          f"(booleans in {t2 - t1:.1f} s)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    export_step(fluid, args.out_dir / "fluid.step", unit=STEP_UNITS[args.unit])
    export_step(part, args.out_dir / "part.step", unit=STEP_UNITS[args.unit])
    print(f"wrote {args.out_dir / 'fluid.step'} and {args.out_dir / 'part.step'}")

    if args.geom is not None:
        tol = 1e-6 * size
        geom = export_geometry(
            channel,
            args.geom,
            regions={
                "inlet": Region("inlet", where=on_plane(**{args.axis: lo[axis]}, tol=tol)),
                "outlet": Region("outlet", where=on_plane(**{args.axis: hi[axis]}, tol=tol)),
            },
            unit=args.unit,
            tolerance=1e-3 * size,
            name=args.stl.stem,
        )
        print(f"{args.geom}: {geom['mesh']['n_triangles']} triangles, volume {geom['volume']['mesh']:.6g}")
        for region in geom["regions"]:
            print(f"  {region['name']:<8} {region['kind']:<7} {region['n_triangles']:>5} triangles, "
                  f"area {region['area']['mesh']:.6g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
