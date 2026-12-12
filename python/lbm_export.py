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
"""build123d の形状を LatticeBoltzmann.jl へ渡すためのエクスポート。

閉じた形状(流体が流れる領域そのもの、または流体中の障害物)の境界面を
「領域」(wall / inlet / outlet …)に分け、領域ごとのバイナリ STL と
サイドカーの ``geom.json`` を出力ディレクトリに書く。形式の仕様は
``docs/geom_json.md`` にある。

使い方(ライブラリとして)::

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

使い方(CLI、STEP / BREP ファイルから)::

    uv run python/lbm_export.py export part.step out/part \
        --unit mm --tolerance 0.05 --region inlet=xmin --region outlet=xmax
    uv run python/lbm_export.py check out/part

設計上の要点:

* tessellation は形状全体に対して 1 回だけ行い、その三角形を面ごとに領域へ
  振り分ける。領域ごとに tessellate すると境界の頂点がずれて隙間ができる。
* 全領域を合わせたメッシュが水密(閉じていて、向きのそろった 2-多様体)で
  あることを、STL に書く float32 の頂点で検査してから出力する。水密でなければ
  何も書かずに ``NotWatertightError`` を送出する。
* 出力は決定的(同じ入力なら同じバイト列)。時刻や絶対パスは書かない。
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

#: 形式バージョン 1 で定義されている領域の種別。
REGION_KINDS = ("wall", "inlet", "outlet")

#: 1 モデル単位が何メートルか。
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
    """エクスポートできない入力に対する例外の基底。"""


class NotWatertightError(ExportError):
    """全領域を合わせたメッシュが水密でない。"""


class RegionError(ExportError):
    """面の領域への割り当てが不正(重複、空、形状に無い面など)。"""


# ---------------------------------------------------------------------------
# 領域の指定
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Region:
    """1 つの領域の定義。面の選び方は ``select`` と ``where`` のどちらか、または両方。

    Args:
        kind: 領域の種別。``REGION_KINDS`` のいずれか。
        select: 面の集合による指定。次のどちらか。

            * ``Face`` または ``Face`` の反復可能オブジェクト(``ShapeList`` など)。
              エクスポートする形状の面でなければならない。
            * 形状の全面の ``ShapeList`` を受け取り、``Face`` か ``Face`` の
              反復可能オブジェクトを返す関数。build123d のセレクタをそのまま書ける:
              ``lambda faces: faces.filter_by(Axis.X).sort_by(Axis.X)[-1]``

        where: 面ごとの述語 ``Face -> bool``。真を返した面が選ばれる。
            ``on_plane`` と ``normal_along`` が述語を作る。

    両方を与えた場合は、選ばれた面の和集合になる。
    """

    kind: str
    select: Any = None
    where: Callable[[Any], bool] | None = None

    def __post_init__(self) -> None:
        if self.kind not in REGION_KINDS:
            raise RegionError(
                f"未知の領域種別 {self.kind!r}。使えるのは {', '.join(REGION_KINDS)}"
            )
        if self.select is None and self.where is None:
            raise RegionError("Region には select か where の少なくとも一方が必要")


def on_plane(
    *, x: float | None = None, y: float | None = None, z: float | None = None,
    tol: float = 1e-6,
) -> Callable[[Any], bool]:
    """座標平面に平行な平面 ``x = 値``(または y, z)の上にある平面の面を選ぶ述語。

    面のバウンディングボックスがその軸方向に ``tol`` 以内の厚さで、指定の値に
    あることを見る。``tol`` はモデル単位の絶対値。
    """
    given = [(i, v) for i, v in enumerate((x, y, z)) if v is not None]
    if len(given) != 1:
        raise ValueError("on_plane には x, y, z のうちちょうど 1 つを与える")
    axis, value = given[0]

    def predicate(face: Any) -> bool:
        if not face.is_planar:
            return False
        box = face.bounding_box()
        lo = tuple(box.min)[axis]
        hi = tuple(box.max)[axis]
        return abs(lo - value) <= tol and abs(hi - value) <= tol

    return predicate


def normal_along(
    direction: Iterable[float], *, tol_deg: float = 1.0
) -> Callable[[Any], bool]:
    """外向き法線が ``direction`` を向いた平面の面を選ぶ述語(向きも区別する)。"""
    d = np.asarray(tuple(direction), dtype=float)
    norm = np.linalg.norm(d)
    if d.shape != (3,) or norm == 0:
        raise ValueError("direction は零でない 3 成分のベクトル")
    d = d / norm
    cos_tol = np.cos(np.deg2rad(tol_deg))

    def predicate(face: Any) -> bool:
        if not face.is_planar:
            return False
        n = np.asarray(tuple(face.normal_at(face.center())), dtype=float)
        return float(n @ d) >= cos_tol

    return predicate


# ---------------------------------------------------------------------------
# メッシュの処理(build123d に依存しない)
# ---------------------------------------------------------------------------


def weld_vertices(
    vertices: np.ndarray, triangles: np.ndarray, weld_tol: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``weld_tol`` 以内にある頂点を 1 つにまとめる。

    Returns:
        ``(vertices, triangles, keep)``。``keep`` は入力の三角形のうち残したものの
        真偽値配列(まとめた結果 2 頂点以上が一致した三角形は捨てる)。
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
    # 各グループの代表は入力順で最初の頂点。代表の番号を出現順に詰め直す。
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
    """添字つき三角形メッシュが水密であることを検査し、囲む体積を返す。

    条件: (1) どの有向辺も 1 回だけ現れる、(2) どの有向辺にも逆向きの辺がある
    (どの辺もちょうど 2 枚の三角形に、逆向きに共有される)、(3) 符号つき体積が
    正(法線が外向き)。頂点の一致は添字で判定するので、呼び出し前に
    ``weld_vertices`` で同一点をまとめておくこと。

    Raises:
        NotWatertightError: 条件を満たさないとき。
    """
    triangles = np.asarray(triangles, dtype=np.int64)
    vertices = np.asarray(vertices, dtype=np.float64)
    if len(triangles) == 0:
        raise NotWatertightError("三角形が 1 枚も無い")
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
            "メッシュが水密でない: "
            f"相手のいない有向辺 {open_edges} 本、重複した有向辺 {repeated} 本 "
            f"(三角形 {len(triangles)} 枚)。例: {sample}"
        )
    volume = mesh_volume(vertices, triangles)
    if not volume > 0:
        raise NotWatertightError(
            f"メッシュの符号つき体積が正でない ({volume:g})。法線が内向きになっている"
        )
    return volume


def mesh_volume(vertices: np.ndarray, triangles: np.ndarray) -> float:
    """閉じたメッシュの符号つき体積(法線が外向きなら正)。"""
    v = np.asarray(vertices, dtype=np.float64)
    # 桁落ちを減らすため重心を原点に移してから四面体の体積を足す
    v = v - v.mean(axis=0)
    a, b, c = (v[triangles[:, k]] for k in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def triangle_area_vectors(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """各三角形の面積ベクトル(向きは右ねじの法線、大きさは面積)。"""
    v = np.asarray(vertices, dtype=np.float64)
    a, b, c = (v[triangles[:, k]] for k in range(3))
    return 0.5 * np.cross(b - a, c - a)


def write_binary_stl(
    path: Path, vertices: np.ndarray, triangles: np.ndarray, header: str = ""
) -> None:
    """バイナリ STL を書く。頂点は float32 に丸め、法線は丸めた頂点から計算する。"""
    head = header.encode("ascii")
    if head[:5].lower() == b"solid":
        raise ValueError("バイナリ STL のヘッダを 'solid' で始めてはいけない")
    if len(head) > 80:
        raise ValueError("STL のヘッダは 80 バイトまで")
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
    """バイナリ STL を読む。``(normals (n,3), vertices (n,3,3))`` を float32 で返す。"""
    data = Path(path).read_bytes()
    if len(data) < 84:
        raise ExportError(f"{path}: バイナリ STL として短すぎる")
    (n,) = struct.unpack_from("<I", data, 80)
    if len(data) != 84 + 50 * n:
        raise ExportError(
            f"{path}: 大きさ {len(data)} バイトが三角形数 {n} と合わない (84 + 50 n)"
        )
    record = np.frombuffer(
        data,
        offset=84,
        dtype=np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")]),
    )
    return record["normal"].copy(), record["v"].copy()


def _shortest(x: Any) -> float:
    """float32 の値を、float32 として往復する最短の 10 進表記の float にする。"""
    return float(str(np.float32(x)))


def _bbox(vertices32: np.ndarray) -> dict[str, list[float]]:
    return {
        "min": [_shortest(x) for x in vertices32.min(axis=0)],
        "max": [_shortest(x) for x in vertices32.max(axis=0)],
    }


def _plane_of(
    vertices: np.ndarray, triangles: np.ndarray, length_scale: float
) -> dict[str, list[float]] | None:
    """領域のメッシュが 1 枚の平面に載っていれば、その平面(点と外向き単位法線)。"""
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
    # 表記のゆれを消す(-0.0 や 1e-17 を 0 にする)
    n = np.where(np.abs(n) < 1e-12, 0.0, n)
    n = n / np.linalg.norm(n)
    point = n * float(np.median(offset))
    return {
        "point": [_shortest(x) + 0.0 for x in point],
        "normal": [float(x) + 0.0 for x in n],
    }


# ---------------------------------------------------------------------------
# build123d / OCP とのやり取り
# ---------------------------------------------------------------------------


def tessellate_by_face(
    shape: Any, tolerance: float, angular_tolerance: float
) -> tuple[list[Any], np.ndarray, np.ndarray, np.ndarray]:
    """形状全体を 1 回だけ tessellate し、三角形を面ごとに返す。

    build123d の ``Shape.tessellate`` はどの三角形がどの面のものかを返さず、
    公差を辺の長さに対する相対値として扱い、公差を満たす既存の三角形分割があれば
    使い回す。ここでは OCP を直接呼び、既存の分割を捨てたうえで絶対公差で
    分割し直す(同じ形状と公差なら、それまでの操作によらず同じ結果になる)。

    Returns:
        ``(faces, vertices (n,3) float64, triangles (m,3), face_index (m,))``。
        頂点は面ごとに別々(まだまとめていない)。三角形の向きは形状の外向き。
    """
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_Orientation
    from OCP.TopLoc import TopLoc_Location

    faces = list(shape.faces())
    if not faces:
        raise ExportError("形状に面が無い")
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
                f"面 {k}({face.geom_type}、面積 {face.area:g})を三角形に分割できなかった"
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
        # 面の向きが逆、または鏡映を含む配置なら三角形の巻き方を反転する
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
        raise RegionError(f"{what}: Face か Face の並びが必要({type(obj).__name__})") from None
    for item in items:
        if not _is_face(item):
            raise RegionError(f"{what}: Face でないものが含まれる({type(item).__name__})")
    return items


def assign_faces(
    faces: list[Any], regions: Mapping[str, Region], default_region: str
) -> tuple[list[str], np.ndarray]:
    """各面を領域に割り当てる。

    Returns:
        ``(names, owner)``。``names`` は領域名(与えた順。既定の領域は、面が残って
        いれば、同名の指定が無いかぎり最後)、``owner[k]`` は面 ``k`` の領域の番号。

    Raises:
        RegionError: 同じ面が 2 つの領域に選ばれた、領域が空、形状に無い面が
            選ばれた、名前が不正、のいずれか。
    """
    from build123d import ShapeList

    names = list(regions)
    for name in [*names, default_region]:
        if not _NAME_RE.match(name):
            raise RegionError(
                f"領域名 {name!r} が不正。英数字・'_'・'-' だけが使える(先頭は '-' 以外)"
            )
    lowered = [n.lower() for n in names]
    if len(set(lowered)) != len(lowered):
        raise RegionError("領域名が大文字小文字を無視すると重複している")

    buckets: dict[int, list[int]] = {}
    for k, face in enumerate(faces):
        buckets.setdefault(hash(face), []).append(k)

    def index_of(face: Any, name: str) -> int:
        for k in buckets.get(hash(face), ()):
            if faces[k].wrapped.IsSame(face.wrapped):
                return k
        raise RegionError(f"領域 {name!r}: エクスポートする形状に無い面が選ばれた")

    owner = np.full(len(faces), -1, dtype=np.int64)
    for r, (name, region) in enumerate(regions.items()):
        if not isinstance(region, Region):
            raise RegionError(f"領域 {name!r}: Region のインスタンスが必要")
        chosen: set[int] = set()
        if region.select is not None:
            selected = region.select
            if callable(selected) and not _is_face(selected):
                selected = selected(ShapeList(faces))
            for face in _as_faces(selected, f"領域 {name!r} の select"):
                chosen.add(index_of(face, name))
        if region.where is not None:
            chosen.update(k for k, face in enumerate(faces) if region.where(face))
        if not chosen:
            raise RegionError(f"領域 {name!r} に面が 1 枚も選ばれなかった")
        for k in sorted(chosen):
            if owner[k] >= 0:
                raise RegionError(
                    f"面 {k}(中心 {tuple(round(c, 6) for c in faces[k].center())})が "
                    f"領域 {names[owner[k]]!r} と {name!r} の両方に選ばれた"
                )
            owner[k] = r

    rest = owner < 0
    if rest.any():
        if default_region in regions:
            if regions[default_region].kind != "wall":
                raise RegionError(
                    f"どの領域にも選ばれなかった面が {int(rest.sum())} 枚あるが、既定の領域 "
                    f"{default_region!r} の種別が wall でない"
                )
            owner[rest] = names.index(default_region)
        else:
            if default_region.lower() in lowered:
                raise RegionError("領域名が大文字小文字を無視すると重複している")
            names.append(default_region)
            owner[rest] = len(names) - 1
    return names, owner


def _unit_name(unit: Any) -> str:
    name = str(getattr(unit, "name", unit)).lower()
    name = {"mc": "um"}.get(name, name)  # build123d の Unit.MC はマイクロメートル
    if name not in UNIT_TO_M:
        raise ExportError(f"未知の単位 {unit!r}。使えるのは {', '.join(UNIT_TO_M)}")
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
    """形状の境界を領域別のバイナリ STL と ``geom.json`` として書き出す。

    Args:
        shape: 閉じた build123d の形状(``Solid``、``Part`` など)。流体が流れる
            領域そのもの(``interior="fluid"``)か、流体中の障害物
            (``interior="solid"``)。座標は変換せずそのまま書く。
        out_dir: 出力ディレクトリ。無ければ作る。前回の出力
            (``geom.json`` とそこに書かれた STL)は置き換える。
        regions: 領域名から ``Region`` への対応。どの領域にも選ばれなかった面は
            ``default_region``(種別 wall)に入る。順序が出力の領域の順序になる。
        tolerance: tessellation の線形公差(曲面と三角形の最大距離)。モデル単位の
            絶対値。格子間隔より十分小さく取る(目安は 0.05〜0.1 Δx)。
        angular_tolerance: tessellation の角度公差 [rad]。
        unit: 座標の単位。``"um"``、``"mm"``、``"cm"``、``"m"``、``"in"``、``"ft"``
            か build123d の ``Unit``。build123d の既定は mm。
        interior: 閉曲面の内側が何か。``"fluid"`` か ``"solid"``。
        default_region: 選ばれなかった面が入る領域の名前。
        name: 形状の名前(任意、``geom.json`` に書くだけ)。

    Returns:
        ``geom.json`` に書いた内容。

    Raises:
        NotWatertightError: 全領域を合わせたメッシュが水密でない。
        RegionError: 領域の指定が不正。
        ExportError: その他の不正な入力。
    """
    if interior not in ("fluid", "solid"):
        raise ExportError(f"interior は 'fluid' か 'solid'({interior!r})")
    if not (tolerance > 0 and angular_tolerance > 0):
        raise ExportError("tolerance と angular_tolerance は正の数")
    unit_name = _unit_name(unit)
    if getattr(shape, "wrapped", None) is None or shape.is_empty:
        raise ExportError("空の形状はエクスポートできない")

    # 領域の割り当てを先に検査する(tessellation より安く、誤りを早く報告できる)
    faces = list(shape.faces())
    if not faces:
        raise ExportError("形状に面が無い")
    names, owner = assign_faces(faces, dict(regions or {}), default_region)
    kinds = {n: r.kind for n, r in (regions or {}).items()}

    faces, raw_vertices, raw_triangles, face_index = tessellate_by_face(
        shape, tolerance, angular_tolerance
    )

    # STL に書く float32 の値に丸めてから、同一点をまとめて水密性を検査する。
    # 読む側が見るのはこの値なので、検査もこの値で行う。
    vertices32 = raw_vertices.astype(np.float32)
    if not np.isfinite(vertices32).all():
        raise ExportError("頂点の座標が float32 で有限の値にならない")
    max_abs = float(np.abs(vertices32).max())
    # 同じ点が面ごとに倍精度の丸め誤差だけ違う値で出ても、float32 では高々 1 目盛りの差
    weld_tol = 2.0 * float(np.spacing(np.float32(max(max_abs, 1e-30))))
    if tolerance < 8 * weld_tol:
        raise ExportError(
            f"tolerance {tolerance:g} が float32 の座標の分解能({weld_tol / 2:g})に近すぎる。"
            "原点から遠い形状は原点の近くへ移すか、単位を変える"
        )
    welded, triangles, keep = weld_vertices(
        vertices32.astype(np.float64), raw_triangles, weld_tol
    )
    face_index = face_index[keep]
    welded32 = welded.astype(np.float32) + np.float32(0)  # -0.0 は 0.0 にして書く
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
            raise ExportError(f"領域 {region_name!r} の三角形が 1 枚も残らなかった")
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

    # ここまで例外が出なければ書く。前回の出力のうち今回書かないものは消す。
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _remove_previous(out)
    for entry, tri in zip(region_entries, region_meshes):
        header = f"{FORMAT_NAME} v{FORMAT_VERSION} region={entry['name']} unit={unit_name}"
        write_binary_stl(out / entry["file"], welded32, tri, header[:80])
    (out / GEOM_JSON).write_text(_dump_json(geom), encoding="utf-8")
    return geom


def _dump_json(geom: dict[str, Any]) -> str:
    """字下げつきの JSON。数値だけの配列(座標)は 1 行にまとめる。"""
    text = json.dumps(geom, indent=2, ensure_ascii=False, allow_nan=False)
    number = r"-?[0-9][0-9.eE+-]*"
    text = re.sub(
        rf"\[\s*({number}(?:,\s*{number})*)\s*\]",
        lambda m: "[" + ", ".join(re.split(r",\s*", m.group(1))) + "]",
        text,
    )
    return text + "\n"


def _remove_previous(out: Path) -> None:
    """前回の ``geom.json`` と、そこに書かれた同じディレクトリの STL を消す。"""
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
# 出力の検査(build123d に依存しない)
# ---------------------------------------------------------------------------


def load_geometry(directory: str | Path) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """出力ディレクトリを読む。

    Returns:
        ``(geom, vertices (n,3,3) float32, region_index (n,))``。三角形は
        ``geom["regions"]`` の順に連結してあり、``region_index`` は 0 始まり。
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
    """出力ディレクトリが自己整合していることを検査する。

    STL を読み直し、座標が厳密に一致する頂点を同一点として、全領域を合わせた
    メッシュが水密であること、三角形数・体積・面積・バウンディングボックスが
    ``geom.json`` と合うことを確かめる。

    Returns:
        ``{"n_triangles", "n_vertices", "volume", "area"}``(読み直した値)。
    """
    geom, tri_vertices, region_index = load_geometry(directory)
    if geom.get("format") != FORMAT_NAME or geom.get("format_version") != FORMAT_VERSION:
        raise ExportError(
            f"format / format_version が {FORMAT_NAME!r} / {FORMAT_VERSION} でない"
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
        raise ExportError("geom.json と STL が合わない: " + ", ".join(problems))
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


def _parse_region(spec: str) -> tuple[str, str, str]:
    """``NAME[:KIND]=SELECTOR`` を分解する。KIND を省くと NAME から決める。"""
    try:
        left, selector = spec.split("=", 1)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{spec!r}: NAME[:KIND]=SELECTOR の形で書く(例 inlet=xmin)"
        ) from None
    name, _, kind = left.partition(":")
    if not kind:
        kind = next((k for k in REGION_KINDS if name.lower().startswith(k)), "")
        if not kind:
            raise argparse.ArgumentTypeError(
                f"{spec!r}: 名前から種別を決められない。NAME:KIND=SELECTOR と書く"
            )
    if kind not in REGION_KINDS:
        raise argparse.ArgumentTypeError(f"{spec!r}: 未知の種別 {kind!r}")
    if not _BBOX_SELECTOR.match(selector):
        raise argparse.ArgumentTypeError(
            f"{spec!r}: SELECTOR は xmin, xmax, ymin, ymax, zmin, zmax のいずれか"
        )
    return name, kind, selector


def _load_shape(path: Path) -> Any:
    from build123d import Compound, Shape, import_brep, import_step

    suffix = path.suffix.lower()
    if suffix in (".step", ".stp"):
        loaded = import_step(path)
    elif suffix == ".brep":
        loaded = import_brep(path)
    else:
        raise ExportError(f"{path.name}: 読めるのは .step / .stp / .brep")
    if isinstance(loaded, Shape):
        return loaded
    shapes = list(loaded)
    if len(shapes) == 1:
        return shapes[0]
    return Compound(shapes)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="build123d / STEP の形状を LatticeBoltzmann.jl 用の領域別 STL と geom.json にする"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    export = sub.add_parser("export", help="STEP / BREP ファイルをエクスポートする")
    export.add_argument("input", type=Path, help=".step / .stp / .brep")
    export.add_argument("out_dir", type=Path)
    export.add_argument("--tolerance", type=float, required=True,
                        help="線形公差(モデル単位の絶対値)")
    export.add_argument("--angular-tolerance", type=float, default=0.1, help="角度公差 [rad]")
    export.add_argument("--unit", default="mm", choices=sorted(UNIT_TO_M))
    export.add_argument("--interior", default="fluid", choices=("fluid", "solid"))
    export.add_argument("--name", default=None)
    export.add_argument(
        "--region", action="append", default=[], type=_parse_region,
        metavar="NAME[:KIND]=SELECTOR",
        help="バウンディングボックスの面上にある平面の面を領域にする。"
             "SELECTOR は xmin, xmax, ymin, ymax, zmin, zmax。例: --region inlet=xmin",
    )

    check = sub.add_parser("check", help="出力ディレクトリを読み直して検査する")
    check.add_argument("dir", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            result = check_geometry_dir(args.dir)
            print(
                f"OK: 水密、三角形 {result['n_triangles']} 枚、頂点 {result['n_vertices']} 個、"
                f"体積 {result['volume']:.9g}、面積 {result['area']:.9g}"
            )
            return 0

        shape = _load_shape(args.input)
        box = shape.bounding_box()
        size = max(tuple(box.max - box.min))
        regions = {}
        for region_name, kind, selector in args.region:
            axis, side = _BBOX_SELECTOR.match(selector).groups()
            corner = box.min if side == "min" else box.max
            value = tuple(corner)["xyz".index(axis)]
            regions[region_name] = Region(kind, where=on_plane(**{axis: value}, tol=1e-6 * size))
        geom = export_geometry(
            shape, args.out_dir, regions,
            tolerance=args.tolerance, angular_tolerance=args.angular_tolerance,
            unit=args.unit, interior=args.interior,
            name=args.name if args.name is not None else args.input.stem,
        )
    except (ExportError, OSError) as error:
        print(f"エラー: {error}", file=sys.stderr)
        return 1
    print(f"{args.out_dir / GEOM_JSON}: 三角形 {geom['mesh']['n_triangles']} 枚、"
          f"単位 {geom['unit']}")
    for region in geom["regions"]:
        print(f"  {region['name']:<12} {region['kind']:<7} 三角形 {region['n_triangles']:>7} 枚 "
              f"面積 {region['area']['mesh']:.6g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
