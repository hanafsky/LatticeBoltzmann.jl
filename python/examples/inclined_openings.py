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
"""Inclined openings: write the two fixtures of the link openings (issue #153).

* ``scarf_pipe``: a pipe of radius 0.5 along x, from an inlet face cut at 30 degrees to the
  cross-section (an inclined planar face, ``inlet``) to the outlet face x = 4 (``outlet``).
* ``branch_duct``: a square duct 4 x 1 x 1 along x (inlet face x = 0, ``inlet``; outlet face
  x = 4, ``outlet``) with a side branch: a pipe of radius 0.25 joining the top face at 45
  degrees, whose end cap (an inclined circle, ``branch``) is a second inlet. The rim of each
  opening touches the walls.

Lengths are in m and the meshes are coarse (they are test fixtures).

    uv run python/examples/inclined_openings.py test/data

writes ``test/data/scarf_pipe`` and ``test/data/branch_duct``.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # do not leave __pycache__ in the repository
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build123d import Align, Axis, Box, Cylinder, Keep, Plane, Pos, Rot, split  # noqa: E402

from lbm_export import Region, export_geometry, normal_along, on_plane  # noqa: E402

TOLERANCE = 0.01
ANGULAR_TOLERANCE = 0.3

PIPE_RADIUS = 0.5
PIPE_LENGTH = 4.0
SCARF_ANGLE = math.radians(30)  # angle between the inlet face and the cross-section

DUCT = (4.0, 1.0, 1.0)
BRANCH_RADIUS = 0.25
BRANCH_ANGLE = math.radians(45)  # angle between the branch axis and the top face
BRANCH_FOOT = (1.5, 0.5, 1.0)  # where the branch axis meets the top face
BRANCH_LENGTH = 0.8  # from the foot to the centre of the end cap


def scarf_inlet_normal() -> tuple[float, float, float]:
    """Outward unit normal of the inclined inlet face of the scarf pipe."""
    return (-math.cos(SCARF_ANGLE), 0.0, math.sin(SCARF_ANGLE))


def build_scarf_pipe():
    pipe = Pos(-1.0, 0, 0) * Rot(0, 90, 0) * Cylinder(
        PIPE_RADIUS, PIPE_LENGTH + 1.0, align=(Align.CENTER, Align.CENTER, Align.MIN)
    )
    # cut the inlet end with the inclined plane through the origin; keep the part on the +x side
    n = scarf_inlet_normal()
    return split(pipe, bisect_by=Plane(origin=(0, 0, 0), z_dir=tuple(-c for c in n)), keep=Keep.TOP)


def branch_axis() -> tuple[float, float, float]:
    """Unit vector along the branch, from the foot outwards (upwards, towards -x)."""
    return (-math.cos(BRANCH_ANGLE), 0.0, math.sin(BRANCH_ANGLE))


def build_branch_duct():
    duct = Box(*DUCT, align=Align.MIN)
    a = branch_axis()
    # a long pipe along the branch axis, starting below the top face, cut at the end cap
    start = tuple(BRANCH_FOOT[i] - 0.5 * a[i] for i in range(3))
    length = BRANCH_LENGTH + 0.5
    tilt = math.degrees(math.atan2(a[0], a[2]))  # rotation about y that takes z to a
    branch = Pos(*start) * Rot(0, tilt, 0) * Cylinder(
        BRANCH_RADIUS, length, align=(Align.CENTER, Align.CENTER, Align.MIN)
    )
    return duct + branch


def export_scarf(out_dir: Path):
    return export_geometry(
        build_scarf_pipe(),
        out_dir,
        regions={
            "inlet": Region("inlet", where=normal_along(scarf_inlet_normal())),
            "outlet": Region("outlet", where=on_plane(x=PIPE_LENGTH)),
        },
        unit="m",
        tolerance=TOLERANCE,
        angular_tolerance=ANGULAR_TOLERANCE,
        name="scarf_pipe",
    )


def export_branch(out_dir: Path):
    return export_geometry(
        build_branch_duct(),
        out_dir,
        regions={
            "inlet": Region("inlet", where=on_plane(x=0.0)),
            "branch": Region("inlet", where=normal_along(branch_axis())),
            "outlet": Region("outlet", where=on_plane(x=DUCT[0])),
        },
        unit="m",
        tolerance=TOLERANCE,
        angular_tolerance=ANGULAR_TOLERANCE,
        name="branch_duct",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", type=Path, help="parent directory of the two fixtures")
    args = parser.parse_args()
    for name, export in (("scarf_pipe", export_scarf), ("branch_duct", export_branch)):
        geom = export(args.out_dir / name)
        print(f"{name}: {geom['mesh']['n_triangles']} triangles, volume {geom['volume']['mesh']:.6g} "
              f"(CAD {geom['volume']['cad']:.6g})")
        for region in geom["regions"]:
            print(f"  {region['name']:<8} {region['kind']:<7} {region['n_triangles']:>5} triangles, "
                  f"area {region['area']['mesh']:.6g} (CAD {region['area']['cad']:.6g}), "
                  f"plane {region.get('plane')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
