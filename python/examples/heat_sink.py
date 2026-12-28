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
"""Heat sink on a chip in a duct: the parts of the tutorial "A heat sink on a chip".

A rectangular duct (50 × 32 × 20 mm, x along the flow, z up). On its floor stands a chip of
10 × 10 × 2 mm, and on the chip a heat sink of 20 × 20 mm with a base 2 mm thick and four
fins, each 2 mm thick and 10 mm tall, 4 mm apart, along the flow.

One directory per closed body:

* ``fluid``: the air, that is the duct minus the chip and the heat sink (inside: fluid), with
  the regions ``inlet`` (x = 0), ``outlet`` (x = 50) and ``wall`` (all the rest),
* ``sink``: the heat sink (inside: solid),
* ``chip``: the chip (inside: solid).

All parts are in the same coordinates. All dimensions are whole millimetres, so on grids of
spacing 1, 1/2 or 1/3 mm every face lies on a face of the lattice cells.

    uv run python/examples/heat_sink.py test/data/heat_sink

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

LENGTH, WIDTH, HEIGHT = 50.0, 32.0, 20.0  # the duct (x, y, z), mm
CHIP_MIN, CHIP_SIZE = (17.0, 11.0, 0.0), (10.0, 10.0, 2.0)  # corner and size of the chip
SINK_MIN, BASE_SIZE = (12.0, 6.0, 2.0), (20.0, 20.0, 2.0)  # corner of the heat sink, size of its base
FINS, FIN_THICKNESS, FIN_GAP, FIN_HEIGHT = 4, 2.0, 4.0, 10.0

TOLERANCE = 0.05  # only planar faces here, so the tessellation is exact anyway


def block(corner, size):
    return Pos(*corner) * Box(*size, align=Align.MIN)


def build_chip():
    return block(CHIP_MIN, CHIP_SIZE)


def build_sink():
    """The base and the fins. The fins start inside the base, so that the union does not have
    to handle coplanar faces."""
    x, y, z = SINK_MIN
    length, _, base = BASE_SIZE
    sink = block(SINK_MIN, BASE_SIZE)
    for i in range(FINS):
        yi = y + i * (FIN_THICKNESS + FIN_GAP)
        sink += block((x, yi, z + base / 2), (length, FIN_THICKNESS, base / 2 + FIN_HEIGHT))
    return sink


def build_fluid():
    """The duct minus the parts. The chip that is cut out reaches 1 mm below the floor and 1 mm
    into the heat sink, again to avoid coplanar faces; the exported chip has its true size."""
    x, y, z = CHIP_MIN
    sx, sy, sz = CHIP_SIZE
    duct = block((0.0, 0.0, 0.0), (LENGTH, WIDTH, HEIGHT))
    return duct - build_sink() - block((x, y, z - 1.0), (sx, sy, sz + 2.0))


def export(out_dir: Path):
    openings = {
        "inlet": Region("inlet", where=on_plane(x=0.0)),
        "outlet": Region("outlet", where=on_plane(x=LENGTH)),
    }
    common = {"unit": "mm", "tolerance": TOLERANCE}
    return {
        "fluid": export_geometry(build_fluid(), out_dir / "fluid", regions=openings, name="heat_sink_fluid", **common),
        "sink": export_geometry(build_sink(), out_dir / "sink", interior="solid", name="heat_sink", **common),
        "chip": export_geometry(build_chip(), out_dir / "chip", interior="solid", name="chip", **common),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", type=Path, help="output directory (one subdirectory per part)")
    args = parser.parse_args()
    for part, geom in export(args.out_dir).items():
        print(f"{args.out_dir / part}: {geom['mesh']['n_triangles']} triangles, volume "
              f"{geom['volume']['mesh']:.6g} (CAD {geom['volume']['cad']:.6g}), inside {geom['interior']}")
        for region in geom["regions"]:
            print(f"  {region['name']:<8} {region['kind']:<7} {region['n_triangles']:>5} triangles, "
                  f"area {region['area']['mesh']:.6g} (CAD {region['area']['cad']:.6g})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
