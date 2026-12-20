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
"""Heated block in a duct: the fluid region of the tutorial "From build123d to heat transfer".

A rectangular duct (60 × 20 × 20 mm, x along the flow, z up) with a block of 10 × 10 × 5 mm
standing on its floor, like an electronic component on a circuit board cooled by a stream of
air. The block spans x = 15..25 mm and y = 5..15 mm (centred across the duct).

Regions:

* ``inlet``: the face x = 0,
* ``outlet``: the face x = 60,
* ``block``: the five faces of the block that touch the fluid (top and four sides), a region
  of kind ``wall`` so that the Julia side can heat it and measure its heat flux by name,
* ``wall``: the rest (floor, ceiling and side walls of the duct).

All dimensions are whole millimetres, so on grids of spacing 1 mm or 0.5 mm every face lies
on a face of the lattice cells.

    uv run python/examples/heated_block.py test/data/heated_block

writes the fixture used by the tutorial.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # do not leave __pycache__ in the repository
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build123d import Align, Box, Pos  # noqa: E402

from lbm_export import Region, export_geometry, on_plane  # noqa: E402

LENGTH, WIDTH, HEIGHT = 60.0, 20.0, 20.0  # the duct (x, y, z), mm
BLOCK_MIN = (15.0, 5.0, 0.0)  # corner of the block on the floor
BLOCK_SIZE = (10.0, 10.0, 5.0)  # the block (x, y, z), mm

TOLERANCE = 0.05  # only planar faces here, so the tessellation is exact anyway


def build_fluid():
    """The fluid region: the duct minus the block. The block is made 1 mm taller and starts
    1 mm below the floor, so that the boolean cut does not have to handle coplanar faces."""
    duct = Box(LENGTH, WIDTH, HEIGHT, align=Align.MIN)
    sx, sy, sz = BLOCK_SIZE
    block = Pos(BLOCK_MIN[0], BLOCK_MIN[1], BLOCK_MIN[2] - 1.0) * Box(sx, sy, sz + 1.0, align=Align.MIN)
    return duct - block


def on_block(face) -> bool:
    """The faces of the block: their bounding box lies inside the box of the block."""
    box = face.bounding_box()
    lo, hi = tuple(box.min), tuple(box.max)
    return all(
        BLOCK_MIN[d] - 1e-6 <= lo[d] and hi[d] <= BLOCK_MIN[d] + BLOCK_SIZE[d] + 1e-6 for d in range(3)
    )


def export(out_dir: Path):
    return export_geometry(
        build_fluid(),
        out_dir,
        regions={
            "inlet": Region("inlet", where=on_plane(x=0.0)),
            "outlet": Region("outlet", where=on_plane(x=LENGTH)),
            "block": Region("wall", where=on_block),
        },
        unit="mm",
        tolerance=TOLERANCE,
        name="heated_block",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", type=Path, help="output directory")
    args = parser.parse_args()
    geom = export(args.out_dir)
    print(f"{args.out_dir}: {geom['mesh']['n_triangles']} triangles, volume {geom['volume']['mesh']:.6g} "
          f"(CAD {geom['volume']['cad']:.6g})")
    for region in geom["regions"]:
        print(f"  {region['name']:<8} {region['kind']:<7} {region['n_triangles']:>5} triangles, "
              f"area {region['area']['mesh']:.6g} (CAD {region['area']['cad']:.6g})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
