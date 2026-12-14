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
"""Cylinder in a channel: build the fluid region with build123d and write per-region STL files and geom.json.

The dimensions are those of the Schäfer & Turek benchmarks 2D-1 / 2D-2 for the flow
around a cylinder (channel 2.2 × 0.41, cylinder diameter 0.1, centre (0.2, 0.2), lengths
in m), extruded in z. The dimensions were checked on the FEATFLOW page of the DFG benchmark
https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark1_re20.html
(accessed 2026-12-12; the original paper by Schäfer & Turek (1996) was not consulted).
The depth ``DEPTH`` is not part of the benchmark and was chosen here. The dimensions differ
from the three-dimensional problems of the paper (3D-1Z and so on), so the results cannot be
compared with their reference values.

x is the flow direction, y the height of the channel and z the axis of the cylinder. The
inflow face (x = 0) becomes ``inlet``, the outflow face (x = 2.2) ``outlet``, the surface of
the cylinder ``cylinder`` (a region of kind ``wall``, so that the force on it can be evaluated
by name), and the rest (top and bottom walls, the two side faces in z) ``wall``.

    uv run python/examples/channel_cylinder.py test/data/channel_cylinder

regenerates the fixture in ``test/data/channel_cylinder``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # do not leave __pycache__ in the repository
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build123d import Align, Axis, Box, Cylinder, GeomType, Pos  # noqa: E402

from lbm_export import Region, export_geometry, on_plane  # noqa: E402

LENGTH = 2.2  # length of the channel (x)
HEIGHT = 0.41  # height of the channel (y)
DEPTH = 0.2  # depth (z); not part of the benchmark, chosen here
DIAMETER = 0.1  # diameter of the cylinder
CENTER = (0.2, 0.2)  # centre of the cylinder (x, y)

# Coarse tolerances for the fixture. The circumference is split into 63 edges (in OCCT the
# central angle of one edge comes out at about half the angular tolerance). The linear
# tolerance 1e-3 is 2 % of the radius of the cylinder.
TOLERANCE = 1e-3
ANGULAR_TOLERANCE = 0.2


def build_fluid():
    """The fluid region: the channel with the cylinder cut out. Coordinates are meant in m."""
    channel = Box(LENGTH, HEIGHT, DEPTH, align=Align.MIN)
    cylinder = Pos(CENTER[0], CENTER[1], 0) * Cylinder(
        DIAMETER / 2, DEPTH, align=(Align.CENTER, Align.CENTER, Align.MIN)
    )
    return channel - cylinder


def export(out_dir, tolerance=TOLERANCE, angular_tolerance=ANGULAR_TOLERANCE):
    return export_geometry(
        build_fluid(),
        out_dir,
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
        tolerance=tolerance,
        angular_tolerance=angular_tolerance,
        name="channel_cylinder",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--tolerance", type=float, default=TOLERANCE)
    parser.add_argument("--angular-tolerance", type=float, default=ANGULAR_TOLERANCE)
    args = parser.parse_args()
    geom = export(args.out_dir, args.tolerance, args.angular_tolerance)
    print(f"{args.out_dir}: {geom['mesh']['n_triangles']} triangles, "
          f"volume {geom['volume']['mesh']:.6g} (CAD {geom['volume']['cad']:.6g})")
    for region in geom["regions"]:
        print(f"  {region['name']:<8} {region['kind']:<7} {region['n_triangles']:>5} triangles, "
              f"area {region['area']['mesh']:.6g} (CAD {region['area']['cad']:.6g})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
