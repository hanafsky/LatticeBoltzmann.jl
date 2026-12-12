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
"""チャネル内の円柱: 流体領域を build123d で作り、領域別 STL と geom.json を書く。

寸法は Schäfer & Turek の円柱まわり流れのベンチマーク 2D-1 / 2D-2 のもの
(チャネル 2.2 × 0.41、円柱の直径 0.1、中心 (0.2, 0.2)、長さの単位は m)を
z 方向に押し出した。寸法は FEATFLOW の DFG ベンチマークのページ
https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark1_re20.html
で確認した(2026-12-12 閲覧。原論文 Schäfer & Turek (1996) は見ていない)。
奥行き ``DEPTH`` はベンチマークには無い値で、ここで適当に決めた。原論文の
3 次元の問題(3D-1Z など)とは寸法が違うので、参照値の比較には使えない。

x が流れ方向、y がチャネルの高さ方向、z が円柱の軸方向。流入面 (x = 0) を
inlet、流出面 (x = 2.2) を outlet、残り(上下の壁、z 方向の両側面、円柱の
表面)を wall にする。

    uv run python/examples/channel_cylinder.py test/data/channel_cylinder

が ``test/data/channel_cylinder`` のフィクスチャを作り直す。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # リポジトリに __pycache__ を残さない
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build123d import Align, Axis, Box, Cylinder, Pos  # noqa: E402

from lbm_export import Region, export_geometry, on_plane  # noqa: E402

LENGTH = 2.2  # チャネルの長さ (x)
HEIGHT = 0.41  # チャネルの高さ (y)
DEPTH = 0.2  # 奥行き (z)。ベンチマークには無い、ここで決めた値
DIAMETER = 0.1  # 円柱の直径
CENTER = (0.2, 0.2)  # 円柱の中心 (x, y)

# フィクスチャ用の粗い公差。円周は 63 分割になる(OCCT では 1 辺の中心角が
# 角度公差のほぼ半分になる)。線形公差 1e-3 は円柱の半径の 2 %。
TOLERANCE = 1e-3
ANGULAR_TOLERANCE = 0.2


def build_fluid():
    """チャネルから円柱をくり抜いた流体領域。座標の数値は m のつもりで与える。"""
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
            # 述語で選ぶ書き方
            "inlet": Region("inlet", where=on_plane(x=0.0)),
            # build123d のセレクタで選ぶ書き方
            "outlet": Region("outlet", select=lambda faces: faces.sort_by(Axis.X)[-1]),
        },
        # build123d の既定の単位は mm だが、この形状は数値を m として与えている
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
    print(f"{args.out_dir}: 三角形 {geom['mesh']['n_triangles']} 枚、"
          f"体積 {geom['volume']['mesh']:.6g}(CAD {geom['volume']['cad']:.6g})")
    for region in geom["regions"]:
        print(f"  {region['name']:<8} {region['kind']:<7} 三角形 {region['n_triangles']:>5} 枚 "
              f"面積 {region['area']['mesh']:.6g}(CAD {region['area']['cad']:.6g})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
