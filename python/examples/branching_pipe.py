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
"""Branching pipe: a main pipe fed by a side branch at 45 degrees (the tutorial "A branching pipe").

The main pipe (diameter 20 mm, length 120 mm) lies along x, with an outlet at each end
(``outlet_left`` at x = 0 and ``outlet_right`` at x = 120). The fluid comes in through a
branch of diameter 14 mm that joins the top of the main pipe at 45 degrees; the branch rises
towards -x, so the fluid coming down it moves towards +x. Its end cap, an inclined circle, is the inlet (``inlet``). The walls are split into
three regions, so that the force on each can be evaluated by name:

* ``branch``: the side of the branch,
* ``tee``: the side of the main pipe between x = 25 and x = 65, around the junction,
* ``wall``: the rest of the main pipe.

Lengths are in mm.

    uv run python/examples/branching_pipe.py test/data/branching_pipe

writes the fixture used by the tutorial.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # do not leave __pycache__ in the repository
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build123d import Align, Cylinder, Pos, Rot, SkipClean  # noqa: E402

from lbm_export import Region, export_geometry, normal_along, on_plane  # noqa: E402

RADIUS = 10.0  # main pipe
LENGTH = 120.0
TEE = (25.0, 65.0)  # the part of the main pipe around the junction
BRANCH_RADIUS = 7.0
BRANCH_ANGLE = math.radians(45)  # between the branch axis and the main axis
BRANCH_FOOT = 50.0  # where the branch axis meets the main axis (x)
BRANCH_LENGTH = 50.0  # from the foot to the centre of the inlet cap

TOLERANCE = 0.05  # 0.1 of the finest spacing used in the tutorial (0.5 mm)
ANGULAR_TOLERANCE = 0.2


def branch_axis() -> tuple[float, float, float]:
    """Unit vector along the branch, from the foot outwards (up and towards -x)."""
    return (-math.cos(BRANCH_ANGLE), 0.0, math.sin(BRANCH_ANGLE))


def main_segment(x0: float, x1: float):
    """A piece of the main pipe from x0 to x1."""
    return Pos(x0, 0, 0) * Rot(0, 90, 0) * Cylinder(
        RADIUS, x1 - x0, align=(Align.CENTER, Align.CENTER, Align.MIN)
    )


def build_fluid():
    """The fluid region. The main pipe is fused from three pieces without the usual clean-up,
    so that its side stays split into three faces at x = 25 and x = 65 (the region ``tee``)."""
    a = branch_axis()
    tilt = math.degrees(math.atan2(a[0], a[2]))  # rotation about y that takes z to a
    branch = Pos(BRANCH_FOOT, 0, 0) * Rot(0, tilt, 0) * Cylinder(
        BRANCH_RADIUS, BRANCH_LENGTH, align=(Align.CENTER, Align.CENTER, Align.MIN)
    )
    with SkipClean():
        return (
            main_segment(0.0, TEE[0]) + main_segment(*TEE) + main_segment(TEE[1], LENGTH) + branch
        )


def on_tee(face) -> bool:
    """The side of the main pipe between x = 25 and x = 65."""
    box = face.bounding_box()
    return (not face.is_planar and abs(box.min.X - TEE[0]) < 1e-6 and abs(box.max.X - TEE[1]) < 1e-6
            and box.max.Z <= RADIUS + 1e-6)


def on_branch(face) -> bool:
    """The side of the branch: the curved faces that reach above the main pipe."""
    return not face.is_planar and face.bounding_box().max.Z > RADIUS + 1e-6


def export(out_dir: Path):
    return export_geometry(
        build_fluid(),
        out_dir,
        regions={
            "inlet": Region("inlet", where=normal_along(branch_axis())),
            "outlet_left": Region("outlet", where=on_plane(x=0.0)),
            "outlet_right": Region("outlet", where=on_plane(x=LENGTH)),
            "branch": Region("wall", where=on_branch),
            "tee": Region("wall", where=on_tee),
        },
        unit="mm",
        tolerance=TOLERANCE,
        angular_tolerance=ANGULAR_TOLERANCE,
        name="branching_pipe",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", type=Path, help="output directory")
    args = parser.parse_args()
    geom = export(args.out_dir)
    print(f"{args.out_dir}: {geom['mesh']['n_triangles']} triangles, volume {geom['volume']['mesh']:.6g} "
          f"(CAD {geom['volume']['cad']:.6g})")
    for region in geom["regions"]:
        print(f"  {region['name']:<12} {region['kind']:<7} {region['n_triangles']:>5} triangles, "
              f"area {region['area']['mesh']:.6g} (CAD {region['area']['cad']:.6g})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
