# /// script
# requires-python = "==3.13.*"
# dependencies = [
#     "build123d==0.14.0",
#     "cadquery-ocp-novtk==8.0.1.1.0",
#     "numpy==2.5.5",
#     "scipy==1.18.1",
#     "pytest==9.1.1",
# ]
#
# [tool.uv]
# exclude-newer = "2026-12-12T00:00:00Z"
# ///
"""lbm_export.py の検査。

    uv run python/test_lbm_export.py            # 全部
    uv run python/test_lbm_export.py -k fixture # pytest の引数はそのまま渡る

出力は一時ディレクトリに書き、リポジトリには何も残さない。
"""

from __future__ import annotations

import json
import math
import re
import struct
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # リポジトリに __pycache__ を残さない
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "examples"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from build123d import Align, Axis, Box, Pos, Shell, Sphere  # noqa: E402

import channel_cylinder as example  # noqa: E402
import lbm_export  # noqa: E402
from lbm_export import (  # noqa: E402
    ExportError,
    NotWatertightError,
    Region,
    RegionError,
    check_geometry_dir,
    check_watertight,
    export_geometry,
    normal_along,
    on_plane,
)

FIXTURE = REPO / "test" / "data" / "channel_cylinder"

L, H, D, R = example.LENGTH, example.HEIGHT, example.DEPTH, example.DIAMETER / 2
VOLUME = L * H * D - math.pi * R**2 * D
INLET_AREA = H * D
WALL_AREA = 2 * L * D + 2 * (L * H - math.pi * R**2) + 2 * math.pi * R * D


# --- lbm_export を使わない読み込みと検査 ------------------------------------


def read_stl(path: Path) -> tuple[bytes, np.ndarray, np.ndarray]:
    """バイナリ STL を struct だけで読む(lbm_export の読み込みとは独立)。"""
    data = path.read_bytes()
    header = data[:80]
    (n,) = struct.unpack_from("<I", data, 80)
    assert len(data) == 84 + 50 * n, f"{path.name}: 大きさが 84 + 50 n でない"
    normals = np.empty((n, 3), dtype=np.float32)
    vertices = np.empty((n, 3, 3), dtype=np.float32)
    for i in range(n):
        values = struct.unpack_from("<12fH", data, 84 + 50 * i)
        normals[i] = values[0:3]
        vertices[i] = np.array(values[3:12]).reshape(3, 3)
        assert values[12] == 0, "属性バイト数は 0"
    return header, normals, vertices


def read_all(directory: Path):
    """geom.json と全領域の STL を読み、三角形を領域の順に連結する。"""
    geom = json.loads((directory / "geom.json").read_text(encoding="utf-8"))
    normals, vertices, region = [], [], []
    for r, entry in enumerate(geom["regions"]):
        header, n, v = read_stl(directory / entry["file"])
        assert not header.lower().startswith(b"solid")
        normals.append(n)
        vertices.append(v)
        region.append(np.full(len(v), r))
    return geom, np.concatenate(normals), np.concatenate(vertices), np.concatenate(region)


def edge_defects(tri_vertices: np.ndarray) -> tuple[int, int]:
    """座標の厳密な一致で頂点を同一視し、(相手のいない有向辺, 重複した有向辺) を数える。"""
    index: dict[bytes, int] = {}
    count: dict[tuple[int, int], int] = {}
    for tri in tri_vertices:
        ids = [index.setdefault(v.tobytes(), len(index)) for v in tri]
        for a, b in ((ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])):
            count[(a, b)] = count.get((a, b), 0) + 1
    unmatched = sum(1 for (a, b) in count if (b, a) not in count)
    repeated = sum(1 for c in count.values() if c > 1)
    return unmatched, repeated


def signed_volume(tri_vertices: np.ndarray) -> float:
    v = tri_vertices.astype(np.float64)
    return float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6)


def areas(tri_vertices: np.ndarray) -> np.ndarray:
    v = tri_vertices.astype(np.float64)
    return 0.5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)


def is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def is_vec3(x) -> bool:
    return isinstance(x, list) and len(x) == 3 and all(is_number(c) for c in x)


def assert_bbox(box) -> None:
    assert set(box) == {"min", "max"}
    assert is_vec3(box["min"]) and is_vec3(box["max"])
    assert all(lo <= hi for lo, hi in zip(box["min"], box["max"]))


def assert_conforms(geom: dict, directory: Path) -> None:
    """docs/geom_json.md の形式バージョン 1 のとおりであること。"""
    required = {
        "format", "format_version", "unit", "unit_to_m", "interior", "bbox",
        "volume", "area", "mesh", "tessellation", "regions",
    }
    optional = {"name", "generator"}
    assert required <= set(geom), f"必須フィールドが無い: {required - set(geom)}"
    assert set(geom) <= required | optional, f"仕様に無いフィールド: {set(geom) - required - optional}"

    assert geom["format"] == "lbm-geom"
    assert geom["format_version"] == 1 and isinstance(geom["format_version"], int)
    units = {"um": 1e-6, "mm": 1e-3, "cm": 1e-2, "m": 1.0, "in": 0.0254, "ft": 0.3048}
    assert geom["unit"] in units and geom["unit_to_m"] == units[geom["unit"]]
    assert geom["interior"] in ("fluid", "solid")
    assert_bbox(geom["bbox"])
    assert set(geom["volume"]) == {"cad", "mesh"}
    assert geom["volume"]["cad"] is None or is_number(geom["volume"]["cad"])
    assert is_number(geom["volume"]["mesh"]) and geom["volume"]["mesh"] > 0
    assert set(geom["area"]) == {"cad", "mesh"}
    assert is_number(geom["area"]["cad"]) and is_number(geom["area"]["mesh"])
    assert set(geom["mesh"]) == {"n_vertices", "n_triangles", "watertight"}
    assert geom["mesh"]["watertight"] is True
    assert set(geom["tessellation"]) == {"linear_tolerance", "angular_tolerance", "relative"}
    assert geom["tessellation"]["linear_tolerance"] > 0
    assert geom["tessellation"]["angular_tolerance"] > 0
    assert geom["tessellation"]["relative"] is False
    if "name" in geom:
        assert isinstance(geom["name"], str)
    if "generator" in geom:
        assert isinstance(geom["generator"], dict)

    regions = geom["regions"]
    assert isinstance(regions, list) and regions
    names = [r["name"] for r in regions]
    assert len({n.lower() for n in names}) == len(names), "領域名が重複"
    for entry in regions:
        needed = {"name", "kind", "file", "n_faces", "n_triangles", "area", "bbox"}
        assert needed <= set(entry) <= needed | {"plane"}
        assert re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", entry["name"])
        assert entry["kind"] in ("wall", "inlet", "outlet")
        assert entry["file"] == entry["name"] + ".stl"
        assert (directory / entry["file"]).is_file()
        assert isinstance(entry["n_faces"], int) and entry["n_faces"] >= 1
        assert isinstance(entry["n_triangles"], int) and entry["n_triangles"] >= 1
        assert set(entry["area"]) == {"cad", "mesh"}
        assert_bbox(entry["bbox"])
        if "plane" in entry:
            assert set(entry["plane"]) == {"point", "normal"}
            assert is_vec3(entry["plane"]["point"]) and is_vec3(entry["plane"]["normal"])
            assert math.isclose(math.hypot(*entry["plane"]["normal"]), 1.0, rel_tol=1e-12)
    assert sum(r["n_triangles"] for r in regions) == geom["mesh"]["n_triangles"]
    stl = sorted(p.name for p in directory.iterdir() if p.suffix == ".stl")
    assert stl == sorted(r["file"] for r in regions), "geom.json に無い STL がある"
    text = (directory / "geom.json").read_text(encoding="utf-8")
    assert ("/" + "Users/") not in text and "@" not in text


# --- 例(チャネル内の円柱)の出力 --------------------------------------------


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    directory = tmp_path_factory.mktemp("channel_cylinder")
    geom = example.export(directory)
    return directory, geom


def test_combined_mesh_is_watertight(exported):
    directory, _ = exported
    geom, normals, vertices, _ = read_all(directory)
    assert edge_defects(vertices) == (0, 0)
    assert signed_volume(vertices) > 0, "法線が外向きでない"
    assert len(vertices) == geom["mesh"]["n_triangles"]
    assert len(np.unique(vertices.reshape(-1, 3), axis=0)) == geom["mesh"]["n_vertices"]
    # 領域ごとの STL は単独では閉じていない(合わせてはじめて水密)
    _, _, wall_only = read_stl(directory / "wall.stl")
    assert edge_defects(wall_only)[0] > 0


def test_stl_normals_follow_vertex_order(exported):
    directory, _ = exported
    _, normals, vertices, _ = read_all(directory)
    v = vertices.astype(np.float64)
    cross = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    unit = cross / np.linalg.norm(cross, axis=1, keepdims=True)
    assert np.allclose(normals, unit, atol=1e-6)


def test_volume_is_close_to_analytic(exported):
    directory, geom = exported
    _, _, vertices, _ = read_all(directory)
    volume = signed_volume(vertices)
    assert geom["volume"]["cad"] == pytest.approx(VOLUME, rel=1e-9)
    assert geom["volume"]["mesh"] == pytest.approx(volume, rel=1e-9)
    # 円を内接多角形で近似するので、流体の体積は解析値より大きい。等分割なら差は
    # 円柱の体積 × (1 - sin(θ)/θ)(θ は 1 辺の中心角)。フィクスチャの公差では
    # 円周が 63 分割になり、差は円柱の体積の約 0.17 %、流体の体積の約 1.5e-5。
    assert volume > VOLUME
    assert volume == pytest.approx(VOLUME, rel=1e-4)
    points = np.unique(vertices.reshape(-1, 3), axis=0).astype(np.float64)
    radius = np.hypot(points[:, 0] - example.CENTER[0], points[:, 1] - example.CENTER[1])
    segments = int(((np.abs(radius - R) < 1e-6) & (points[:, 2] == 0)).sum())
    assert segments == 63
    theta = 2 * math.pi / segments
    excess = (volume - VOLUME) / (math.pi * R**2 * D)
    assert excess == pytest.approx(1 - math.sin(theta) / theta, rel=0.05)


def test_volume_converges_with_tolerance(tmp_path):
    errors = []
    for k, (tolerance, angular) in enumerate([(1e-3, 0.4), (1e-4, 0.1), (1e-5, 0.025)]):
        geom = example.export(tmp_path / str(k), tolerance, angular)
        errors.append(geom["volume"]["mesh"] - VOLUME)
    assert errors[0] > errors[1] > errors[2] > 0
    assert errors[2] < 1e-2 * errors[0]


def test_region_areas_are_close_to_analytic(exported):
    directory, geom = exported
    _, _, vertices, region = read_all(directory)
    area = areas(vertices)
    by_name = {r["name"]: (i, r) for i, r in enumerate(geom["regions"])}
    assert list(by_name) == ["inlet", "outlet", "wall"]
    for name in ("inlet", "outlet"):
        i, entry = by_name[name]
        assert entry["kind"] == name
        assert area[region == i].sum() == pytest.approx(INLET_AREA, rel=1e-6)
        assert entry["area"]["mesh"] == pytest.approx(INLET_AREA, rel=1e-6)
        assert entry["area"]["cad"] == pytest.approx(INLET_AREA, rel=1e-12)
    i, wall = by_name["wall"]
    assert wall["kind"] == "wall" and wall["n_faces"] == 5
    assert wall["area"]["cad"] == pytest.approx(WALL_AREA, rel=1e-9)
    assert area[region == i].sum() == pytest.approx(WALL_AREA, rel=1e-4)
    assert "plane" not in wall

    inlet, outlet = by_name["inlet"][1], by_name["outlet"][1]
    assert inlet["plane"] == {"point": [0.0, 0.0, 0.0], "normal": [-1.0, 0.0, 0.0]}
    assert outlet["plane"] == {"point": [L, 0.0, 0.0], "normal": [1.0, 0.0, 0.0]}
    assert inlet["bbox"] == {"min": [0.0, 0.0, 0.0], "max": [0.0, H, D]}
    assert outlet["bbox"] == {"min": [L, 0.0, 0.0], "max": [L, H, D]}
    assert geom["bbox"] == {"min": [0.0, 0.0, 0.0], "max": [L, H, D]}
    # 流入面の三角形はすべて x = 0 にあり、法線は -x
    v_inlet = vertices[region == by_name["inlet"][0]]
    assert np.all(v_inlet[:, :, 0] == 0)


def test_geom_json_conforms_to_spec(exported):
    directory, geom = exported
    on_disk = json.loads((directory / "geom.json").read_text(encoding="utf-8"))
    assert on_disk == geom
    assert_conforms(on_disk, directory)
    assert on_disk["unit"] == "m" and on_disk["interior"] == "fluid"
    assert on_disk["name"] == "channel_cylinder"
    assert on_disk["tessellation"]["linear_tolerance"] == example.TOLERANCE
    assert on_disk["tessellation"]["angular_tolerance"] == example.ANGULAR_TOLERANCE
    assert on_disk["generator"]["build123d"] == "0.14.0"
    # bbox の値は float32 にすると STL の頂点の最小・最大と厳密に一致する
    _, _, vertices, _ = read_all(directory)
    flat = vertices.reshape(-1, 3)
    assert np.array_equal(np.float32(on_disk["bbox"]["min"]), flat.min(axis=0))
    assert np.array_equal(np.float32(on_disk["bbox"]["max"]), flat.max(axis=0))


def test_check_geometry_dir_agrees(exported):
    directory, geom = exported
    result = check_geometry_dir(directory)
    assert result["n_triangles"] == geom["mesh"]["n_triangles"]
    assert result["volume"] == pytest.approx(geom["volume"]["mesh"], rel=1e-12)


def test_export_is_deterministic_and_replaces_old_output(exported, tmp_path):
    directory, _ = exported
    # 先に別の領域名で書いておき、その STL が残らないことも見る
    export_geometry(Box(1, 1, 1), tmp_path, {"top": Region("outlet", where=on_plane(z=0.5))},
                    tolerance=0.01)
    assert (tmp_path / "top.stl").is_file()
    example.export(tmp_path)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == sorted(p.name for p in directory.iterdir())
    assert names == ["geom.json", "inlet.stl", "outlet.stl", "wall.stl"]
    for name in names:
        assert (tmp_path / name).read_bytes() == (directory / name).read_bytes(), name


# --- リポジトリのフィクスチャ -----------------------------------------------


def test_fixture_matches_example(exported):
    """test/data/channel_cylinder が例の現在の出力と合っていること。"""
    directory, geom = exported
    assert FIXTURE.is_dir(), "uv run python/examples/channel_cylinder.py test/data/channel_cylinder"
    files = sorted(p.name for p in FIXTURE.iterdir())
    assert files == ["geom.json", "inlet.stl", "outlet.stl", "wall.stl"]
    assert sum(p.stat().st_size for p in FIXTURE.iterdir()) <= 300_000
    fixture = json.loads((FIXTURE / "geom.json").read_text(encoding="utf-8"))
    assert_conforms(fixture, FIXTURE)
    check_geometry_dir(FIXTURE)
    # OCCT の浮動小数点の結果が環境で変わりうるので、バイト列ではなく数値で比べる
    assert fixture["mesh"] == geom["mesh"]
    assert [r["n_triangles"] for r in fixture["regions"]] == [
        r["n_triangles"] for r in geom["regions"]
    ]
    for name in ("inlet.stl", "outlet.stl", "wall.stl"):
        _, _, a = read_stl(FIXTURE / name)
        _, _, b = read_stl(directory / name)
        assert np.allclose(a, b, rtol=0, atol=1e-6), name


# --- 領域の指定 --------------------------------------------------------------


def test_selection_forms_are_equivalent(tmp_path):
    box = Box(4, 2, 1, align=Align.MIN)
    forms = {
        "where": Region("inlet", where=on_plane(x=0)),
        "normal": Region("inlet", where=normal_along((-1, 0, 0))),
        "selector": Region("inlet", select=lambda faces: faces.sort_by(Axis.X)[0]),
        "list": Region("inlet", select=[box.faces().sort_by(Axis.X)[0]]),
        "face": Region("inlet", select=box.faces().sort_by(Axis.X)[0]),
        "shapelist": Region("inlet", select=box.faces().sort_by(Axis.X)[:1]),
    }
    for key, region in forms.items():
        geom = export_geometry(box, tmp_path / key, {"inlet": region}, tolerance=0.01)
        inlet, wall = geom["regions"]
        assert (inlet["name"], inlet["kind"], inlet["n_faces"]) == ("inlet", "inlet", 1), key
        assert inlet["plane"] == {"point": [0.0, 0.0, 0.0], "normal": [-1.0, 0.0, 0.0]}, key
        assert inlet["area"]["cad"] == pytest.approx(2.0)
        assert (wall["name"], wall["kind"], wall["n_faces"]) == ("wall", "wall", 5), key
        assert geom["unit"] == "mm" and geom["unit_to_m"] == 1e-3
        assert_conforms(geom, tmp_path / key)


def test_unselected_faces_go_to_default_wall(tmp_path):
    box = Box(1, 1, 1)
    geom = export_geometry(box, tmp_path / "a", tolerance=0.01)
    assert [(r["name"], r["kind"], r["n_faces"]) for r in geom["regions"]] == [("wall", "wall", 6)]
    # 名前と種別は別。wall を名前つきで分けても、残りは既定の領域に入る
    geom = export_geometry(
        box, tmp_path / "b", {"floor": Region("wall", where=on_plane(z=-0.5))}, tolerance=0.01
    )
    assert [(r["name"], r["kind"], r["n_faces"]) for r in geom["regions"]] == [
        ("floor", "wall", 1), ("wall", "wall", 5),
    ]
    # 全部の面が選ばれたら既定の領域は出力しない
    geom = export_geometry(
        box, tmp_path / "c", {"all": Region("wall", where=lambda face: True)}, tolerance=0.01
    )
    assert [r["name"] for r in geom["regions"]] == ["all"]
    assert not (tmp_path / "c" / "wall.stl").exists()


def test_overlapping_regions_are_an_error(tmp_path):
    box = Box(1, 1, 1)
    regions = {
        "inlet": Region("inlet", where=on_plane(x=-0.5)),
        "outlet": Region("outlet", select=lambda faces: faces.filter_by(Axis.X)),
    }
    with pytest.raises(RegionError, match="両方に選ばれた"):
        export_geometry(box, tmp_path, regions, tolerance=0.01)
    assert not list(tmp_path.iterdir()), "エラーのときは何も書かない"


def test_invalid_region_specifications(tmp_path):
    box = Box(1, 1, 1)
    with pytest.raises(RegionError, match="1 枚も選ばれなかった"):
        export_geometry(box, tmp_path, {"inlet": Region("inlet", where=on_plane(x=9))},
                        tolerance=0.01)
    with pytest.raises(RegionError, match="形状に無い面"):
        export_geometry(box, tmp_path, {"inlet": Region("inlet", select=Box(2, 2, 2).faces()[0])},
                        tolerance=0.01)
    with pytest.raises(RegionError, match="領域名"):
        export_geometry(box, tmp_path, {"in/let": Region("inlet", where=on_plane(x=-0.5))},
                        tolerance=0.01)
    with pytest.raises(RegionError, match="重複"):
        export_geometry(
            box, tmp_path,
            {"Inlet": Region("inlet", where=on_plane(x=-0.5)),
             "inlet": Region("inlet", where=on_plane(x=0.5))},
            tolerance=0.01,
        )
    with pytest.raises(RegionError, match="種別"):
        Region("symmetry", where=on_plane(x=0))
    with pytest.raises(RegionError):
        Region("inlet")
    # 既定の領域と同じ名前を wall 以外の種別で使い、面が残るとエラー
    with pytest.raises(RegionError, match="wall でない"):
        export_geometry(box, tmp_path, {"wall": Region("inlet", where=on_plane(x=-0.5))},
                        tolerance=0.01)
    with pytest.raises(ExportError, match="単位"):
        export_geometry(box, tmp_path, tolerance=0.01, unit="parsec")
    with pytest.raises(ExportError, match="interior"):
        export_geometry(box, tmp_path, tolerance=0.01, interior="gas")
    with pytest.raises(ExportError, match="float32"):
        export_geometry(Pos(1e6, 0, 0) * Box(1, 1, 1), tmp_path, tolerance=0.01)
    assert not list(tmp_path.iterdir())


# --- 水密でない入力 ----------------------------------------------------------


def test_open_shell_is_rejected(tmp_path):
    faces = Box(1, 1, 1).faces()
    open_shell = Shell(faces[:-1])  # 1 面欠けた箱
    with pytest.raises(NotWatertightError, match="相手のいない有向辺 4 本"):
        export_geometry(open_shell, tmp_path, tolerance=0.01)
    assert not list(tmp_path.iterdir()), "エラーのときは何も書かない"


def test_check_watertight_on_raw_meshes():
    # 四面体(外向き)
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    triangles = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
    assert check_watertight(vertices, triangles) == pytest.approx(1 / 6)
    with pytest.raises(NotWatertightError, match="相手のいない有向辺 3 本"):
        check_watertight(vertices, triangles[:-1])  # 穴
    flipped = triangles.copy()
    flipped[0] = flipped[0, ::-1]
    with pytest.raises(NotWatertightError, match="重複した有向辺"):
        check_watertight(vertices, flipped)  # 1 枚だけ裏返し
    with pytest.raises(NotWatertightError, match="体積が正でない"):
        check_watertight(vertices, triangles[:, ::-1])  # 全部裏返し(法線が内向き)
    with pytest.raises(NotWatertightError, match="重複した有向辺"):
        check_watertight(vertices, np.concatenate([triangles, triangles[:1]]))  # 二重の三角形


def test_check_geometry_dir_detects_damage(exported, tmp_path):
    import shutil

    directory, _ = exported
    damaged = tmp_path / "damaged"
    shutil.copytree(directory, damaged)
    data = bytearray((damaged / "wall.stl").read_bytes())
    count = struct.unpack_from("<I", data, 80)[0] - 1
    struct.pack_into("<I", data, 80, count)
    (damaged / "wall.stl").write_bytes(bytes(data[: 84 + 50 * count]))
    with pytest.raises(NotWatertightError):
        check_geometry_dir(damaged)


# --- 障害物(内側が固体)と曲面 ----------------------------------------------


def test_obstacle_sphere(tmp_path):
    radius = 5.0
    geom = export_geometry(
        Sphere(radius), tmp_path, tolerance=0.01, angular_tolerance=0.1,
        unit="mm", interior="solid", name="sphere",
    )
    assert_conforms(geom, tmp_path)
    assert geom["interior"] == "solid"
    assert [r["name"] for r in geom["regions"]] == ["wall"]
    _, normals, vertices, _ = read_all(tmp_path)
    assert edge_defects(vertices) == (0, 0)
    exact = 4 / 3 * math.pi * radius**3
    assert geom["volume"]["cad"] == pytest.approx(exact, rel=1e-9)
    assert signed_volume(vertices) == pytest.approx(exact, rel=5e-3)
    assert signed_volume(vertices) < exact  # 内接多面体
    assert geom["area"]["mesh"] == pytest.approx(4 * math.pi * radius**2, rel=5e-3)
    # 法線は球の外向き(固体から流体へ)
    centroid = vertices.astype(np.float64).mean(axis=1)
    assert np.all(np.einsum("ij,ij->i", centroid, normals) > 0)
    # 頂点は公差の範囲で球面上にある
    distance = np.linalg.norm(vertices.reshape(-1, 3).astype(np.float64), axis=1)
    assert np.all(np.abs(distance - radius) < 1e-5)


def test_two_disjoint_solids(tmp_path):
    part = Box(1, 1, 1) + Pos(3, 0, 0) * Box(1, 1, 1)
    geom = export_geometry(part, tmp_path, tolerance=0.01, interior="solid")
    assert geom["volume"]["mesh"] == pytest.approx(2.0, rel=1e-6)
    assert geom["regions"][0]["n_faces"] == 12


# --- CLI と依存の固定 --------------------------------------------------------


def test_cli_export_and_check(tmp_path, capsys):
    from build123d import export_step

    step = tmp_path / "duct.step"
    export_step(Box(10, 2, 2), step)
    out = tmp_path / "out"
    code = lbm_export.main([
        "export", str(step), str(out), "--tolerance", "0.05",
        "--region", "inlet=xmin", "--region", "exit:outlet=xmax",
    ])
    assert code == 0
    geom = json.loads((out / "geom.json").read_text(encoding="utf-8"))
    assert_conforms(geom, out)
    assert [(r["name"], r["kind"]) for r in geom["regions"]] == [
        ("inlet", "inlet"), ("exit", "outlet"), ("wall", "wall"),
    ]
    assert geom["name"] == "duct" and geom["unit"] == "mm"
    assert geom["volume"]["mesh"] == pytest.approx(40.0, rel=1e-6)
    assert lbm_export.main(["check", str(out)]) == 0
    assert "OK" in capsys.readouterr().out
    # 同じ面を 2 つの領域に選ぶとエラーで終了する
    code = lbm_export.main([
        "export", str(step), str(tmp_path / "bad"), "--tolerance", "0.05",
        "--region", "inlet=xmin", "--region", "outlet=xmin",
    ])
    assert code == 1
    assert "両方に選ばれた" in capsys.readouterr().err
    assert not (tmp_path / "bad").exists()


def test_inline_dependencies_are_pinned_identically():
    """3 つのスクリプトの PEP 723 ブロックが同じ版を固定していること。"""

    def block(path: Path) -> list[str]:
        text = path.read_text(encoding="utf-8")
        match = re.match(r"# /// script\n(.*?)\n# ///\n", text, re.S)
        assert match, f"{path.name}: 先頭に PEP 723 のブロックが無い"
        return [line for line in match.group(1).splitlines() if "pytest" not in line]

    reference = block(HERE / "lbm_export.py")
    assert any('"build123d==0.14.0"' in line for line in reference)
    assert block(HERE / "examples" / "channel_cylinder.py") == reference
    assert block(HERE / "test_lbm_export.py") == reference


def test_sources_have_no_local_paths():
    for path in [*HERE.glob("*.py"), *HERE.glob("examples/*.py")]:
        text = path.read_text(encoding="utf-8")
        assert ("/" + "Users/") not in text, path.name
        assert not re.search(r"[\w.]+@[\w-]+\.[a-z]{2,}", text), path.name


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-p", "no:cacheprovider", "-q", *sys.argv[1:]]))
