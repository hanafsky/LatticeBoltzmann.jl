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
"""Tests for lbm_export.py.

    uv run python/test_lbm_export.py            # everything
    uv run python/test_lbm_export.py -k fixture # pytest arguments are passed through

Output is written to temporary directories; nothing is left in the repository.
"""

from __future__ import annotations

import json
import math
import re
import struct
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # do not leave __pycache__ in the repository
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
CYLINDER_AREA = 2 * math.pi * R * D
WALL_AREA = 2 * L * D + 2 * (L * H - math.pi * R**2)


# --- Reading and checking without lbm_export ---------------------------------


def read_stl(path: Path) -> tuple[bytes, np.ndarray, np.ndarray]:
    """Read a binary STL with struct only (independent of lbm_export's reader)."""
    data = path.read_bytes()
    header = data[:80]
    (n,) = struct.unpack_from("<I", data, 80)
    assert len(data) == 84 + 50 * n, f"{path.name}: size is not 84 + 50 n"
    normals = np.empty((n, 3), dtype=np.float32)
    vertices = np.empty((n, 3, 3), dtype=np.float32)
    for i in range(n):
        values = struct.unpack_from("<12fH", data, 84 + 50 * i)
        normals[i] = values[0:3]
        vertices[i] = np.array(values[3:12]).reshape(3, 3)
        assert values[12] == 0, "attribute byte count must be 0"
    return header, normals, vertices


def read_all(directory: Path):
    """Read geom.json and the STL of every region; concatenate the triangles in region order."""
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
    """Identify vertices by exactly equal coordinates and count
    (unmatched directed edges, repeated directed edges)."""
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
    """Check that the output follows format version 1 in docs/geom_json.md."""
    required = {
        "format", "format_version", "unit", "unit_to_m", "interior", "bbox",
        "volume", "area", "mesh", "tessellation", "regions",
    }
    optional = {"name", "generator"}
    assert required <= set(geom), f"missing required fields: {required - set(geom)}"
    assert set(geom) <= required | optional, f"fields not in the spec: {set(geom) - required - optional}"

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
    assert len({n.lower() for n in names}) == len(names), "duplicate region names"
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
    assert stl == sorted(r["file"] for r in regions), "there is an STL file not listed in geom.json"
    text = (directory / "geom.json").read_text(encoding="utf-8")
    assert ("/" + "Users/") not in text and "@" not in text


# --- Output of the example (cylinder in a channel) ---------------------------


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    directory = tmp_path_factory.mktemp("channel_cylinder")
    geom = example.export(directory)
    return directory, geom


def test_combined_mesh_is_watertight(exported):
    directory, _ = exported
    geom, normals, vertices, _ = read_all(directory)
    assert edge_defects(vertices) == (0, 0)
    assert signed_volume(vertices) > 0, "normals do not point outwards"
    assert len(vertices) == geom["mesh"]["n_triangles"]
    assert len(np.unique(vertices.reshape(-1, 3), axis=0)) == geom["mesh"]["n_vertices"]
    # The STL of a single region is not closed on its own (only all regions together are
    # watertight)
    for name in ("wall.stl", "cylinder.stl"):
        _, _, part = read_stl(directory / name)
        assert edge_defects(part)[0] > 0, name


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
    # The circle is approximated by an inscribed polygon, so the fluid volume is larger than
    # the analytic value. With equal segments the excess is cylinder volume × (1 - sin(θ)/θ)
    # (θ is the central angle of one segment). With the fixture's tolerance the circumference
    # has 63 segments, and the excess is about 0.17 % of the cylinder volume, about 1.5e-5 of
    # the fluid volume.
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
    assert list(by_name) == ["inlet", "outlet", "cylinder", "wall"]
    for name in ("inlet", "outlet"):
        i, entry = by_name[name]
        assert entry["kind"] == name
        assert area[region == i].sum() == pytest.approx(INLET_AREA, rel=1e-6)
        assert entry["area"]["mesh"] == pytest.approx(INLET_AREA, rel=1e-6)
        assert entry["area"]["cad"] == pytest.approx(INLET_AREA, rel=1e-12)
    # The curved surface of the cylinder is a wall region of its own (one CAD face)
    i, cylinder = by_name["cylinder"]
    assert cylinder["kind"] == "wall" and cylinder["n_faces"] == 1
    assert cylinder["area"]["cad"] == pytest.approx(CYLINDER_AREA, rel=1e-9)
    assert area[region == i].sum() == pytest.approx(CYLINDER_AREA, rel=1e-3)
    assert "plane" not in cylinder
    v_cylinder = vertices[region == i].astype(np.float64)
    radius = np.hypot(v_cylinder[:, :, 0] - example.CENTER[0], v_cylinder[:, :, 1] - example.CENTER[1])
    assert np.allclose(radius, R, rtol=0, atol=1e-6)
    i, wall = by_name["wall"]
    assert wall["kind"] == "wall" and wall["n_faces"] == 4
    assert wall["area"]["cad"] == pytest.approx(WALL_AREA, rel=1e-9)
    assert area[region == i].sum() == pytest.approx(WALL_AREA, rel=1e-4)
    assert "plane" not in wall

    inlet, outlet = by_name["inlet"][1], by_name["outlet"][1]
    assert inlet["plane"] == {"point": [0.0, 0.0, 0.0], "normal": [-1.0, 0.0, 0.0]}
    assert outlet["plane"] == {"point": [L, 0.0, 0.0], "normal": [1.0, 0.0, 0.0]}
    assert inlet["bbox"] == {"min": [0.0, 0.0, 0.0], "max": [0.0, H, D]}
    assert outlet["bbox"] == {"min": [L, 0.0, 0.0], "max": [L, H, D]}
    assert geom["bbox"] == {"min": [0.0, 0.0, 0.0], "max": [L, H, D]}
    # All inlet triangles lie at x = 0, with normal -x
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
    # The bbox values, converted to float32, equal the min / max of the STL vertices exactly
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
    # Write an output with another region name first, and check that its STL is removed
    export_geometry(Box(1, 1, 1), tmp_path, {"top": Region("outlet", where=on_plane(z=0.5))},
                    tolerance=0.01)
    assert (tmp_path / "top.stl").is_file()
    example.export(tmp_path)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == sorted(p.name for p in directory.iterdir())
    assert names == ["cylinder.stl", "geom.json", "inlet.stl", "outlet.stl", "wall.stl"]
    for name in names:
        assert (tmp_path / name).read_bytes() == (directory / name).read_bytes(), name


# --- Fixture in the repository -----------------------------------------------


def test_fixture_matches_example(exported):
    """test/data/channel_cylinder agrees with the current output of the example."""
    directory, geom = exported
    assert FIXTURE.is_dir(), "uv run python/examples/channel_cylinder.py test/data/channel_cylinder"
    files = sorted(p.name for p in FIXTURE.iterdir())
    assert files == ["cylinder.stl", "geom.json", "inlet.stl", "outlet.stl", "wall.stl"]
    assert sum(p.stat().st_size for p in FIXTURE.iterdir()) <= 300_000
    fixture = json.loads((FIXTURE / "geom.json").read_text(encoding="utf-8"))
    assert_conforms(fixture, FIXTURE)
    check_geometry_dir(FIXTURE)
    # OCCT's floating-point results can differ between environments, so compare numbers,
    # not bytes
    assert fixture["mesh"] == geom["mesh"]
    assert [r["n_triangles"] for r in fixture["regions"]] == [
        r["n_triangles"] for r in geom["regions"]
    ]
    for name in ("inlet.stl", "outlet.stl", "cylinder.stl", "wall.stl"):
        _, _, a = read_stl(FIXTURE / name)
        _, _, b = read_stl(directory / name)
        assert np.allclose(a, b, rtol=0, atol=1e-6), name


def test_heated_block_fixture_matches_example(tmp_path):
    """test/data/heated_block (the tutorial "From build123d to heat transfer") agrees with the
    current output of its example, and its faces have the areas of the drawing."""
    import heated_block

    fixture_dir = REPO / "test" / "data" / "heated_block"
    assert fixture_dir.is_dir(), "uv run python/examples/heated_block.py test/data/heated_block"
    geom = heated_block.export(tmp_path)
    fixture = json.loads((fixture_dir / "geom.json").read_text(encoding="utf-8"))
    assert_conforms(fixture, fixture_dir)
    check_geometry_dir(fixture_dir)
    assert fixture["mesh"] == geom["mesh"]
    assert fixture["volume"]["mesh"] == pytest.approx(60 * 20 * 20 - 10 * 10 * 5)
    areas = {r["name"]: r["area"]["mesh"] for r in fixture["regions"]}
    assert areas == pytest.approx({"inlet": 400, "outlet": 400, "block": 300, "wall": 4700})
    for name in ("inlet.stl", "outlet.stl", "block.stl", "wall.stl"):
        _, _, a = read_stl(fixture_dir / name)
        _, _, b = read_stl(tmp_path / name)
        assert np.allclose(a, b, rtol=0, atol=1e-6), name


# --- Region specification ----------------------------------------------------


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
    # Name and kind are separate. Even if part of the wall gets its own name, the remaining
    # faces go to the default region
    geom = export_geometry(
        box, tmp_path / "b", {"floor": Region("wall", where=on_plane(z=-0.5))}, tolerance=0.01
    )
    assert [(r["name"], r["kind"], r["n_faces"]) for r in geom["regions"]] == [
        ("floor", "wall", 1), ("wall", "wall", 5),
    ]
    # If every face is selected, the default region is not written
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
    with pytest.raises(RegionError, match="selected by both region"):
        export_geometry(box, tmp_path, regions, tolerance=0.01)
    assert not list(tmp_path.iterdir()), "nothing is written on error"


def test_invalid_region_specifications(tmp_path):
    box = Box(1, 1, 1)
    with pytest.raises(RegionError, match="no face was selected"):
        export_geometry(box, tmp_path, {"inlet": Region("inlet", where=on_plane(x=9))},
                        tolerance=0.01)
    with pytest.raises(RegionError, match="face that is not in the exported shape"):
        export_geometry(box, tmp_path, {"inlet": Region("inlet", select=Box(2, 2, 2).faces()[0])},
                        tolerance=0.01)
    with pytest.raises(RegionError, match="invalid region name"):
        export_geometry(box, tmp_path, {"in/let": Region("inlet", where=on_plane(x=-0.5))},
                        tolerance=0.01)
    with pytest.raises(RegionError, match="region names are duplicated"):
        export_geometry(
            box, tmp_path,
            {"Inlet": Region("inlet", where=on_plane(x=-0.5)),
             "inlet": Region("inlet", where=on_plane(x=0.5))},
            tolerance=0.01,
        )
    with pytest.raises(RegionError, match="unknown region kind"):
        Region("symmetry", where=on_plane(x=0))
    with pytest.raises(RegionError):
        Region("inlet")
    # Using the default region's name with a kind other than wall is an error when faces
    # are left over
    with pytest.raises(RegionError, match="is not of kind wall"):
        export_geometry(box, tmp_path, {"wall": Region("inlet", where=on_plane(x=-0.5))},
                        tolerance=0.01)
    with pytest.raises(ExportError, match="unknown unit"):
        export_geometry(box, tmp_path, tolerance=0.01, unit="parsec")
    with pytest.raises(ExportError, match="interior"):
        export_geometry(box, tmp_path, tolerance=0.01, interior="gas")
    with pytest.raises(ExportError, match="float32"):
        export_geometry(Pos(1e6, 0, 0) * Box(1, 1, 1), tmp_path, tolerance=0.01)
    assert not list(tmp_path.iterdir())


# --- Input that is not watertight --------------------------------------------


def test_open_shell_is_rejected(tmp_path):
    faces = Box(1, 1, 1).faces()
    open_shell = Shell(faces[:-1])  # box with one face missing
    with pytest.raises(NotWatertightError, match="unmatched directed edges: 4,"):
        export_geometry(open_shell, tmp_path, tolerance=0.01)
    assert not list(tmp_path.iterdir()), "nothing is written on error"


def test_check_watertight_on_raw_meshes():
    # Tetrahedron (outward)
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    triangles = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
    assert check_watertight(vertices, triangles) == pytest.approx(1 / 6)
    with pytest.raises(NotWatertightError, match="unmatched directed edges: 3,"):
        check_watertight(vertices, triangles[:-1])  # hole
    flipped = triangles.copy()
    flipped[0] = flipped[0, ::-1]
    with pytest.raises(NotWatertightError, match="repeated directed edges"):
        check_watertight(vertices, flipped)  # only one triangle flipped
    with pytest.raises(NotWatertightError, match="volume of the mesh is not positive"):
        check_watertight(vertices, triangles[:, ::-1])  # all flipped (normals point inwards)
    with pytest.raises(NotWatertightError, match="repeated directed edges"):
        check_watertight(vertices, np.concatenate([triangles, triangles[:1]]))  # duplicated triangle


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


# --- Obstacle (solid inside) and curved surfaces -----------------------------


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
    assert signed_volume(vertices) < exact  # inscribed polyhedron
    assert geom["area"]["mesh"] == pytest.approx(4 * math.pi * radius**2, rel=5e-3)
    # Normals point out of the sphere (from solid to fluid)
    centroid = vertices.astype(np.float64).mean(axis=1)
    assert np.all(np.einsum("ij,ij->i", centroid, normals) > 0)
    # Vertices lie on the sphere within the tolerance
    distance = np.linalg.norm(vertices.reshape(-1, 3).astype(np.float64), axis=1)
    assert np.all(np.abs(distance - radius) < 1e-5)


def test_two_disjoint_solids(tmp_path):
    part = Box(1, 1, 1) + Pos(3, 0, 0) * Box(1, 1, 1)
    geom = export_geometry(part, tmp_path, tolerance=0.01, interior="solid")
    assert geom["volume"]["mesh"] == pytest.approx(2.0, rel=1e-6)
    assert geom["regions"][0]["n_faces"] == 12


# --- CLI and pinned dependencies ---------------------------------------------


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
    # Selecting the same face for two regions exits with an error
    code = lbm_export.main([
        "export", str(step), str(tmp_path / "bad"), "--tolerance", "0.05",
        "--region", "inlet=xmin", "--region", "outlet=xmin",
    ])
    assert code == 1
    assert "selected by both region" in capsys.readouterr().err
    assert not (tmp_path / "bad").exists()


# Prism with an inclined face: the trapezoid (x, z) = (0, 0), (4, 0), (4, 2), (1, 2) extruded
# 2 along y. The face from (0, 0) to (1, 2) has the outward normal (-2, 0, 1) / sqrt(5) and is
# not on the bounding box.
INCLINED_NORMAL = (-2 / math.sqrt(5), 0.0, 1 / math.sqrt(5))
INCLINED_AREA = math.sqrt(5) * 2


def inclined_prism():
    from build123d import Plane, Polygon, extrude

    return extrude(Plane.XZ * Polygon((0, 0), (4, 0), (4, 2), (1, 2), align=None), amount=-2)


# Box with a side branch: a cylinder of radius 0.5 tilted by 30 degrees about y, whose top cap
# (centre (2.75, 1, 1.5 + 1.5 cos 30°), normal (sin 30°, 0, cos 30°)) is not on the bounding
# box.
STUB_CAP_CENTER = (2.75, 1.0, 1.5 + 1.5 * math.cos(math.radians(30)))
STUB_CAP_NORMAL = (0.5, 0.0, math.cos(math.radians(30)))


def box_with_stub():
    from build123d import Cylinder, Rot

    stub = Pos(2, 1, 1.5) * Rot(0, 30, 0) * Cylinder(
        0.5, 1.5, align=(Align.CENTER, Align.CENTER, Align.MIN)
    )
    return Box(4, 2, 2, align=Align.MIN) + stub


def test_in_plane_and_nearest_face(tmp_path):
    from lbm_export import in_plane, nearest_face

    prism = inclined_prism()
    # A rounded normal of either sign and a point of the plane outside the face
    for k, normal in enumerate([(-0.89, 0, 0.45), (0.89, 0, -0.45), INCLINED_NORMAL]):
        geom = export_geometry(
            prism, tmp_path / f"plane{k}",
            {"inlet": Region("inlet", where=in_plane((0, 0, 0), normal))}, tolerance=0.01,
        )
        inlet = geom["regions"][0]
        assert (inlet["name"], inlet["n_faces"]) == ("inlet", 1)
        assert inlet["area"]["cad"] == pytest.approx(INCLINED_AREA, rel=1e-9)
        assert inlet["plane"]["normal"] == pytest.approx(INCLINED_NORMAL, abs=1e-6)
    # A point off the plane, or a normal more than tol_deg off, selects nothing
    assert not any(in_plane((0, 0, 0.01), INCLINED_NORMAL)(f) for f in prism.faces())
    assert not any(in_plane((0, 0, 0), (-0.8, 0, 0.6))(f) for f in prism.faces())
    # Axis-aligned planes work too, with any point of the plane (here outside the shape)
    assert sum(in_plane((7, -3, 0), (0, 0, 1))(f) for f in prism.faces()) == 1
    with pytest.raises(ValueError, match="nonzero"):
        in_plane((0, 0, 0), (0, 0, 0))
    with pytest.raises(ValueError, match="3 finite numbers"):
        in_plane((0, 0), (0, 0, 1))

    stub = box_with_stub()
    geom = export_geometry(
        stub, tmp_path / "near",
        {"outlet": Region("outlet", select=nearest_face((2.7, 1.1, 2.9)))}, tolerance=0.01,
    )
    outlet = geom["regions"][0]
    assert outlet["n_faces"] == 1
    assert outlet["area"]["cad"] == pytest.approx(math.pi * 0.5**2, rel=1e-9)
    assert outlet["plane"]["normal"] == pytest.approx(STUB_CAP_NORMAL, abs=1e-6)
    with pytest.raises(RegionError, match=r"region 'inlet': .* equally near .* 4 faces"):
        export_geometry(Box(4, 2, 2, align=Align.MIN), tmp_path / "tie",
                        {"inlet": Region("inlet", select=nearest_face((2, 1, 1)))},
                        tolerance=0.01)
    assert not (tmp_path / "tie").exists()


def test_cli_inclined_selectors(tmp_path, capsys):
    from build123d import export_step

    prism_step = tmp_path / "prism.step"
    export_step(inclined_prism(), prism_step)
    stub_step = tmp_path / "stub.step"
    export_step(box_with_stub(), stub_step)

    # plane: with a rounded normal, given in either orientation
    for k, normal in enumerate(["-0.89,0,0.45", "0.89,0,-0.45"]):
        out = tmp_path / f"prism{k}"
        code = lbm_export.main([
            "export", str(prism_step), str(out), "--tolerance", "0.05",
            "--region", f"inlet=plane:0,0,0:{normal}", "--region", "outlet=xmax",
        ])
        assert code == 0, capsys.readouterr().err
        geom = json.loads((out / "geom.json").read_text(encoding="utf-8"))
        assert_conforms(geom, out)
        assert [(r["name"], r["kind"], r["n_faces"]) for r in geom["regions"]] == [
            ("inlet", "inlet", 1), ("outlet", "outlet", 1), ("wall", "wall", 4),
        ]
        inlet = geom["regions"][0]
        assert inlet["area"]["cad"] == pytest.approx(INCLINED_AREA, rel=1e-9)
        assert inlet["plane"]["normal"] == pytest.approx(INCLINED_NORMAL, abs=1e-6)
        assert lbm_export.main(["check", str(out)]) == 0

    # near: picks the cap of the tilted branch; plane: through its centre picks the same face
    for k, selector in enumerate([
        "near:2.75,1,2.8",
        "plane:{:.4f},{:.4f},{:.4f}:0.5,0,0.87".format(*STUB_CAP_CENTER),
    ]):
        out = tmp_path / f"stub{k}"
        code = lbm_export.main([
            "export", str(stub_step), str(out), "--tolerance", "0.02",
            "--region", "inlet=xmin", "--region", f"outlet={selector}",
        ])
        assert code == 0, capsys.readouterr().err
        geom = json.loads((out / "geom.json").read_text(encoding="utf-8"))
        assert_conforms(geom, out)
        outlet = geom["regions"][1]
        assert (outlet["name"], outlet["kind"], outlet["n_faces"]) == ("outlet", "outlet", 1)
        assert outlet["area"]["cad"] == pytest.approx(math.pi * 0.5**2, rel=1e-9)
        assert outlet["plane"]["normal"] == pytest.approx(STUB_CAP_NORMAL, abs=1e-6)
    assert "1 faces" in capsys.readouterr().out

    # A plane that contains no face, and a point equally near to several face centres
    box_step = tmp_path / "box.step"
    export_step(Box(4, 2, 2, align=Align.MIN), box_step)
    for step, selector, message in [
        (prism_step, "plane:0,0,1:-0.89,0,0.45", "region 'inlet': no face was selected"),
        (box_step, "near:2,1,1", "region 'inlet': the point (2.0, 1.0, 1.0) is equally near"),
    ]:
        code = lbm_export.main([
            "export", str(step), str(tmp_path / "bad"), "--tolerance", "0.05",
            "--region", f"inlet={selector}",
        ])
        assert code == 1
        assert message in capsys.readouterr().err
        assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(
    "spec, message",
    [
        ("inlet=plane:0,0,0", "plane:PX,PY,PZ:NX,NY,NZ"),
        ("inlet=plane:0,0:1,0,0", "the point of plane: must be 3 finite numbers"),
        ("inlet=plane:0,0,0:1,0", "the normal of plane: must be 3 finite numbers"),
        ("inlet=plane:0,0,0:0,0,0", "the normal of plane: must not be zero"),
        ("inlet=plane:0,0,nan:1,0,0", "must be 3 finite numbers"),
        ("inlet=near:1,2", "the point of near: must be 3 finite numbers"),
        ("inlet=near:a,b,c", "the point of near: must be 3 finite numbers"),
        ("inlet=xmid", "SELECTOR must be one of"),
        ("inlet=sphere:0,0,0", "SELECTOR must be one of"),
    ],
)
def test_cli_selector_parse_errors(spec, message, capsys):
    with pytest.raises(SystemExit) as error:
        lbm_export.main(["export", "part.step", "out", "--tolerance", "0.05", "--region", spec])
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_cli_selector_parsing():
    parse = lbm_export._parse_region
    assert parse("inlet=xmin") == ("inlet", "inlet", ("bbox", "x", "min"))
    assert parse("in:inlet=plane:1,2,3:-0.87,0,0.5") == (
        "in", "inlet", ("plane", (1.0, 2.0, 3.0), (-0.87, 0.0, 0.5)),
    )
    assert parse("outlet=near:1e-3,-2,3.5") == ("outlet", "outlet", ("near", (1e-3, -2.0, 3.5)))


# --- Import of STL files from other tools -------------------------------------


def fixture_patches() -> dict[str, np.ndarray]:
    """The triangles of each region of the channel_cylinder fixture, as float64."""
    geom = json.loads((FIXTURE / "geom.json").read_text(encoding="utf-8"))
    return {
        r["name"]: read_stl(FIXTURE / r["file"])[2].astype(np.float64) for r in geom["regions"]
    }


def write_ascii_stl(path: Path, solids: dict[str, np.ndarray], formats=None, newline="\n"):
    """Write a (multi-solid) ASCII STL. ``formats`` maps a solid name to a number format
    (default: the shortest repr, exact for float32 values)."""
    lines = []
    for name, triangles in solids.items():
        fmt = (formats or {}).get(name, "{!r}")
        lines.append(f"solid {name}")
        for tri in triangles:
            lines += ["  facet normal 0 0 0", "    outer loop"]
            lines += ["      vertex " + " ".join(fmt.format(float(x)) for x in p) for p in tri]
            lines += ["    endloop", "  endfacet"]
        lines.append(f"endsolid {name}")
    path.write_bytes((newline.join(lines) + newline).encode("ascii"))


def write_binary(path: Path, triangles: np.ndarray, header: str = "patch") -> None:
    """Write a binary STL; the header may start with "solid", as some tools write it."""
    flat = triangles.reshape(-1, 3)
    lbm_export.write_binary_stl(path, flat, np.arange(len(flat)).reshape(-1, 3))
    data = bytearray(path.read_bytes())
    data[:80] = header.encode("ascii").ljust(80, b" ")
    path.write_bytes(bytes(data))


def triangle_set(tri_vertices: np.ndarray) -> set:
    """Triangles as a set of vertex triples, invariant to the rotation of the vertex order."""
    out = set()
    for tri in tri_vertices.astype(np.float32):
        keys = [tuple(v.tolist()) for v in tri]
        k = keys.index(min(keys))
        out.add(tuple(keys[k:] + keys[:k]))
    return out


def unit_cube(subdivide_top: bool = False) -> dict[str, np.ndarray]:
    """The unit cube as six patches named after their side, oriented outwards. With
    ``subdivide_top``, the top face gets an extra vertex at the middle of its edge on the
    xmax side, which the xmax face does not have (a T-junction)."""
    p = np.array(list(np.ndindex(2, 2, 2)), dtype=float)  # p[4x + 2y + z] = (x, y, z)

    def quad(a, b, c, d):  # counter-clockwise seen from outside
        return [[p[a], p[b], p[c]], [p[a], p[c], p[d]]]

    faces = {
        "xmin": quad(0, 1, 3, 2), "xmax": quad(4, 6, 7, 5),
        "ymin": quad(0, 4, 5, 1), "ymax": quad(2, 3, 7, 6),
        "zmin": quad(0, 2, 6, 4), "top": quad(1, 5, 7, 3),
    }
    if subdivide_top:
        m = np.array([1.0, 0.5, 1.0])
        faces["top"] = [[p[1], p[5], m], [p[1], m, p[3]], [m, p[7], p[3]]]
    return {name: np.array(tris, dtype=float) for name, tris in faces.items()}


def test_import_multi_solid_matches_fixture(tmp_path):
    """A multi-solid ASCII STL of the fixture's regions gives back the fixture."""
    patches = fixture_patches()
    source = tmp_path / "in" / "channel.stl"
    source.parent.mkdir()
    write_ascii_stl(source, patches, newline="\r\n")
    out = tmp_path / "out"
    geom = lbm_export.import_stl(
        [source], out, unit="m", kinds={"inlet": "inlet", "outlet": "outlet"}, name="channel"
    )
    assert_conforms(geom, out)
    check_geometry_dir(out)
    fixture = json.loads((FIXTURE / "geom.json").read_text(encoding="utf-8"))
    assert [(r["name"], r["kind"]) for r in geom["regions"]] == [
        (r["name"], r["kind"]) for r in fixture["regions"]
    ]
    for entry, reference in zip(geom["regions"], fixture["regions"]):
        assert entry["n_triangles"] == reference["n_triangles"]
        assert entry.get("plane") == reference.get("plane")
        assert entry["bbox"] == reference["bbox"]
        assert triangle_set(read_stl(out / entry["file"])[2]) == triangle_set(
            patches[entry["name"]]
        )
    assert geom["mesh"] == fixture["mesh"]
    assert geom["volume"]["mesh"] == pytest.approx(fixture["volume"]["mesh"], rel=1e-12)
    gen = geom["generator"]
    assert gen["command"] == "import" and gen["inputs"] == ["channel.stl"]
    assert gen["welded_vertices"] == 0 and gen["split_triangles"] == 0
    assert not gen["reoriented"]


def test_import_one_file_per_patch(tmp_path):
    """One binary STL per patch; patches renamed to the same region are merged."""
    cube = unit_cube()
    inputs = []
    for name, tris in cube.items():
        inputs.append(tmp_path / f"{name}.stl")
        write_binary(inputs[-1], tris, header="solid " + name)  # header starting with solid
    out = tmp_path / "out"
    geom = lbm_export.import_stl(
        inputs, out, unit="mm", interior="solid",
        rename={"ymin": "side", "ymax": "side", "zmin": "side", "top": "side"},
        kinds={"xmin": "inlet", "XMAX": "outlet"},
    )
    assert_conforms(geom, out)
    check_geometry_dir(out)
    summary = [(r["name"], r["kind"], r["n_faces"], r["n_triangles"]) for r in geom["regions"]]
    assert summary == [("xmin", "inlet", 1, 2), ("xmax", "outlet", 1, 2), ("side", "wall", 4, 8)]
    assert geom["generator"]["patches"]["side"] == ["ymin", "ymax", "zmin", "top"]
    assert geom["volume"]["mesh"] == pytest.approx(1.0) and geom["volume"]["cad"] == pytest.approx(1.0)
    assert geom["area"]["mesh"] == pytest.approx(6.0) and geom["area"]["cad"] == pytest.approx(6.0)
    assert geom["mesh"]["n_vertices"] == 8
    assert geom["regions"][0]["plane"] == {"point": [0.0, 0.0, 0.0], "normal": [-1.0, 0.0, 0.0]}
    assert geom["interior"] == "solid" and geom["unit"] == "mm"
    assert geom["tessellation"]["linear_tolerance"] == pytest.approx(1e-6 * math.sqrt(3))


def test_import_welds_jitter_and_reports_seams(tmp_path):
    """Patches written with fewer digits than their neighbours are welded; without welding
    the seams are reported as narrow holes next to the right regions."""
    patches = fixture_patches()
    source = tmp_path / "in" / "jitter.stl"
    source.parent.mkdir()
    write_ascii_stl(source, patches, formats={"inlet": "{:.6e}", "cylinder": "{:.6e}"})
    out = tmp_path / "out"
    geom = lbm_export.import_stl([source], out, unit="m", kinds={"inlet": "inlet"})
    assert_conforms(geom, out)
    check_geometry_dir(out)
    gen = geom["generator"]
    assert gen["welded_vertices"] > 0
    assert 0 < gen["largest_move"] <= gen["weld_tolerance"]
    assert geom["mesh"]["n_triangles"] == 268
    assert geom["volume"]["mesh"] == pytest.approx(VOLUME, rel=1e-4)

    with pytest.raises(NotWatertightError) as error:
        lbm_export.import_stl([source], tmp_path / "bad", unit="m", weld_tolerance=1e-12)
    message = str(error.value)
    assert "hole(s)" in message and "around (" in message
    assert "next to regions cylinder" in message or "next to regions wall" in message
    widths = [float(w) for w in re.findall(r"width ([0-9.e+-]+)", message)]
    assert widths and max(widths) < 1e-6
    assert "--weld-tol" in message
    assert not (tmp_path / "bad").exists()


def test_import_closes_t_junctions(tmp_path):
    cube = unit_cube(subdivide_top=True)
    source = tmp_path / "in" / "cube.stl"
    source.parent.mkdir()
    write_ascii_stl(source, cube)
    out = tmp_path / "out"
    geom = lbm_export.import_stl([source], out, unit="m", interior="solid")
    assert_conforms(geom, out)
    check_geometry_dir(out)
    assert geom["generator"]["split_triangles"] == 1
    assert geom["generator"]["welded_vertices"] == 0
    assert geom["volume"]["mesh"] == pytest.approx(1.0)
    xmax = next(r for r in geom["regions"] if r["name"] == "xmax")
    assert xmax["n_triangles"] == 3 and xmax["area"]["mesh"] == pytest.approx(1.0)


def bulging_top(n: int, gap: float) -> dict[str, np.ndarray]:
    """The unit cube whose top face has n - 1 extra vertices on its x = 1 side, moved out by
    ``gap``: a narrow seam to the xmax face whose top-side edges are 1 / n long."""
    cube = unit_cube()
    border = [(0.0, 0.0), (1.0, 0.0), *[(1.0 + gap, k / n) for k in range(1, n)],
              (1.0, 1.0), (0.0, 1.0)]
    centre = (0.5, 0.5, 1.0)
    cube["top"] = np.array([
        [centre, (*border[i], 1.0), (*border[(i + 1) % len(border)], 1.0)]
        for i in range(len(border))
    ])
    return cube


def test_import_seam_advice_depends_on_edge_length(tmp_path):
    """A seam narrower than the edges along it can be welded; one wider cannot."""
    source = tmp_path / "in" / "seam.stl"
    source.parent.mkdir()
    write_ascii_stl(source, bulging_top(2, 0.005))
    with pytest.raises(NotWatertightError) as error:
        lbm_export.import_stl([source], tmp_path / "out", unit="m")
    message = str(error.value)
    assert "width 0.005;" in message and "--weld-tol 0.0075" in message
    assert "next to regions xmax, top" in message
    geom = lbm_export.import_stl([source], tmp_path / "out", unit="m", weld_tolerance=0.0075)
    assert geom["generator"]["split_triangles"] == 1
    # The extra vertex stays where it was; the xmax face bends out to meet it
    assert 1.0 < geom["volume"]["mesh"] < 1.005
    check_geometry_dir(tmp_path / "out")

    write_ascii_stl(source, bulging_top(400, 0.005))  # edges of 0.0025 along the seam
    with pytest.raises(NotWatertightError) as error:
        lbm_export.import_stl([source], tmp_path / "bad", unit="m")
    message = str(error.value)
    assert "Welding is unlikely to close the narrow hole" in message
    assert "--weld-tol" not in message


def test_import_reports_missing_patch(tmp_path):
    cube = unit_cube()
    del cube["top"]
    source = tmp_path / "in" / "open.stl"
    source.parent.mkdir()
    write_ascii_stl(source, cube)
    with pytest.raises(NotWatertightError) as error:
        lbm_export.import_stl([source], tmp_path / "out", unit="m")
    message = str(error.value)
    assert "unmatched directed edges: 4," in message
    assert "1 hole(s)" in message
    assert "around (0.5, 0.5, 1): 4 edges, extent (1, 1, 0), perimeter 4, width 1" in message
    assert "next to regions xmin, xmax, ymin, ymax" in message
    assert "missing patch" in message and "--weld-tol" not in message


def test_import_reversed_patch(tmp_path):
    cube = unit_cube()
    cube["top"] = cube["top"][:, ::-1]
    source = tmp_path / "in" / "flipped.stl"
    source.parent.mkdir()
    write_ascii_stl(source, cube)
    with pytest.raises(NotWatertightError) as error:
        lbm_export.import_stl([source], tmp_path / "out", unit="m")
    message = str(error.value)
    assert "region(s) 'top' look reversed" in message
    assert "--flip top" in message and "hole(s)" not in message
    geom = lbm_export.import_stl([source], tmp_path / "out", unit="m", flip=["top"])
    assert geom["generator"]["flipped_regions"] == ["top"]
    assert geom["volume"]["mesh"] == pytest.approx(1.0)
    check_geometry_dir(tmp_path / "out")


def test_import_flips_inward_normals(tmp_path):
    cube = {name: tris[:, ::-1] for name, tris in unit_cube().items()}
    source = tmp_path / "in" / "inward.stl"
    source.parent.mkdir()
    write_ascii_stl(source, cube)
    geom = lbm_export.import_stl([source], tmp_path / "out", unit="m")
    assert geom["generator"]["reoriented"] is True
    assert geom["volume"]["mesh"] == pytest.approx(1.0) and geom["volume"]["cad"] == pytest.approx(1.0)
    _, normals, vertices, _ = read_all(tmp_path / "out")
    assert signed_volume(vertices) == pytest.approx(1.0)
    assert np.all(np.einsum("ij,ij->i", vertices.mean(axis=1) - 0.5, normals) > 0)


def test_import_scale_and_chained_weld(tmp_path):
    cube = unit_cube()
    source = tmp_path / "in" / "cube_mm.stl"
    source.parent.mkdir()
    write_ascii_stl(source, {k: 1000 * v for k, v in cube.items()})
    geom = lbm_export.import_stl([source], tmp_path / "out", unit="m", scale=1e-3)
    assert geom["bbox"] == {"min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0]}
    # A tolerance larger than the edges merges chains of vertices: refused
    with pytest.raises(ExportError, match="chains"):
        lbm_export.import_stl([source], tmp_path / "big", unit="mm", weld_tolerance=1500)


def test_import_names_and_errors(tmp_path):
    cube = unit_cube()
    named = {"Gmsh Surface 1" if k == "xmin" else k: v for k, v in cube.items()}
    source = tmp_path / "in" / "names.stl"
    source.parent.mkdir()
    write_ascii_stl(source, named)
    geom = lbm_export.import_stl([source], tmp_path / "out", unit="m",
                                 kinds={"Gmsh_Surface_1": "inlet"})
    assert geom["regions"][0]["name"] == "Gmsh_Surface_1"
    assert geom["generator"]["patches"]["Gmsh_Surface_1"] == ["Gmsh Surface 1"]
    # --rename accepts the name as written in the file
    geom = lbm_export.import_stl([source], tmp_path / "out", unit="m",
                                 rename={"Gmsh Surface 1": "inlet"}, kinds={"inlet": "inlet"})
    assert geom["regions"][0]["name"] == "inlet"
    with pytest.raises(RegionError, match="no patch named 'nothing'"):
        lbm_export.import_stl([source], tmp_path / "x", unit="m", rename={"nothing": "a"})
    with pytest.raises(RegionError, match="no region named 'inlet'"):
        lbm_export.import_stl([source], tmp_path / "x", unit="m", kinds={"inlet": "inlet"})
    with pytest.raises(RegionError, match="unknown region kind"):
        lbm_export.import_stl([source], tmp_path / "x", unit="m", kinds={"top": "symmetry"})
    with pytest.raises(RegionError, match="--flip: no region named"):
        lbm_export.import_stl([source], tmp_path / "x", unit="m", flip=["bottom"])
    with pytest.raises(RegionError, match="--rename"):
        lbm_export.import_stl([source], tmp_path / "x", unit="m", rename={"top": "bad name"})
    with pytest.raises(ExportError, match="another directory"):
        lbm_export.import_stl([source], source.parent, unit="m")
    with pytest.raises(ExportError, match="unknown unit"):
        lbm_export.import_stl([source], tmp_path / "x", unit="parsec")
    with pytest.raises(ExportError, match="scale"):
        lbm_export.import_stl([source], tmp_path / "x", unit="m", scale=0)
    assert not (tmp_path / "x").exists()


def test_read_stl_patches(tmp_path):
    cube = unit_cube()
    # Unnamed solids get the file name; empty solids are skipped
    path = tmp_path / "part.stl"
    text = "solid\n" + "\n".join(
        line for line in _ascii_facets(cube["top"])
    ) + "\nendsolid\nsolid empty\nendsolid empty\n"
    path.write_text(text)
    patches = lbm_export.read_stl_patches(path)
    assert [(p.name, len(p.triangles)) for p in patches] == [("part", 2)]
    two = tmp_path / "two.stl"
    two.write_text(text.replace("solid empty\nendsolid empty\n", "") * 2)
    assert [p.name for p in lbm_export.read_stl_patches(two)] == ["two_1", "two_2"]
    # Binary with a header that starts with "solid" is read as binary
    binary = tmp_path / "bin.stl"
    write_binary(binary, cube["top"], header="solid looks like ascii")
    (patch,) = lbm_export.read_stl_patches(binary)
    assert patch.name == "bin" and patch.triangles.shape == (2, 3, 3)
    # Broken files
    truncated = tmp_path / "truncated.stl"
    truncated.write_text(text[: len(text) // 2])
    with pytest.raises(ExportError, match="line"):
        lbm_export.read_stl_patches(truncated)
    garbage = tmp_path / "garbage.stl"
    garbage.write_bytes(b"\x00" * 100)
    with pytest.raises(ExportError, match="not an STL file"):
        lbm_export.read_stl_patches(garbage)


def _ascii_facets(triangles: np.ndarray) -> list[str]:
    lines = []
    for tri in triangles:
        lines += ["facet normal 0 0 0", "outer loop"]
        lines += ["vertex " + " ".join(repr(float(x)) for x in p) for p in tri]
        lines += ["endloop", "endfacet"]
    return lines


def test_cli_import(tmp_path, capsys):
    source = tmp_path / "in" / "cube.stl"
    source.parent.mkdir()
    write_ascii_stl(source, unit_cube())
    out = tmp_path / "out"
    code = lbm_export.main([
        "import", str(source), "-o", str(out), "--unit", "mm",
        "--kind", "xmin=inlet", "--kind", "xmax=outlet", "--rename", "top=wall",
        "--rename", "zmin=wall",
    ])
    assert code == 0
    printed = capsys.readouterr().out
    assert "welded 0 vertices" in printed
    geom = json.loads((out / "geom.json").read_text(encoding="utf-8"))
    assert_conforms(geom, out)
    assert geom["name"] == "cube"
    assert [r["name"] for r in geom["regions"]] == ["xmin", "xmax", "ymin", "ymax", "wall"]
    assert lbm_export.main(["check", str(out)]) == 0
    # A region named like an opening but left a wall gets a note
    lbm_export.main(["import", str(source), "-o", str(out), "--unit", "mm",
                     "--rename", "xmin=inlet"])
    assert "--kind inlet=inlet" in capsys.readouterr().out
    # Errors exit with 1 and leave nothing behind
    del_cube = unit_cube()
    del del_cube["top"]
    write_ascii_stl(source, del_cube)
    code = lbm_export.main(["import", str(source), "-o", str(tmp_path / "bad"), "--unit", "mm"])
    assert code == 1
    assert "hole(s)" in capsys.readouterr().err
    assert not (tmp_path / "bad").exists()
    with pytest.raises(SystemExit):
        lbm_export.main(["import", str(source), "-o", str(out), "--unit", "mm", "--kind", "x"])


def shifted(cube: dict[str, np.ndarray], offset, scale=1.0, prefix="") -> dict[str, np.ndarray]:
    return {prefix + k: scale * v + np.asarray(offset, dtype=float) for k, v in cube.items()}


def test_import_checks_orientation_of_separate_parts(tmp_path):
    """A cavity (a part inside another, normals pointing into it) is accepted; a separate
    part with inward normals is not, even if the total volume is positive."""
    outer = shifted(unit_cube(), (0, 0, 0), scale=4.0)
    inner = {k: v[:, ::-1] for k, v in shifted(unit_cube(), (1.5, 1.5, 1.5), prefix="obstacle_").items()}
    source = tmp_path / "in" / "parts.stl"
    source.parent.mkdir()
    write_ascii_stl(source, {**outer, **inner})
    geom = lbm_export.import_stl([source], tmp_path / "out", unit="m",
                                 rename={k: "obstacle" for k in inner})
    assert geom["volume"]["mesh"] == pytest.approx(63.0)
    check_geometry_dir(tmp_path / "out")

    apart = {k: v[:, ::-1] for k, v in shifted(unit_cube(), (10, 0, 0), prefix="other_").items()}
    write_ascii_stl(source, {**outer, **apart})
    with pytest.raises(NotWatertightError, match=r"1 separate closed part\(s\).*other_"):
        lbm_export.import_stl([source], tmp_path / "bad", unit="m")
    assert not (tmp_path / "bad").exists()


def test_import_rejects_duplicated_triangles(tmp_path):
    cube = unit_cube()
    extra = np.array([[[3, 0, 0], [4, 0, 0], [3, 1, 0]], [[3, 0, 0], [3, 1, 0], [4, 0, 0]]], float)
    source = tmp_path / "in" / "dup.stl"
    source.parent.mkdir()
    write_ascii_stl(source, {**cube, "extra": extra})
    with pytest.raises(NotWatertightError, match="duplicated") as error:
        lbm_export.import_stl([source], tmp_path / "out", unit="m")
    assert "in regions extra" in str(error.value)
    with pytest.raises(NotWatertightError, match="duplicated"):
        check_watertight(
            np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float), np.array([[0, 1, 2], [0, 2, 1]])
        )


def test_split_t_junctions_keeps_slivers():
    """A thin triangle is not split at its own opposite vertex."""
    vertices = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1e-5, 0.0]])
    triangles = np.array([[0, 1, 2]])
    out, owner, split = lbm_export.split_t_junctions(vertices, triangles, np.array([7]), 1e-3)
    assert split == 0 and out.tolist() == [[0, 1, 2]] and owner.tolist() == [7]


def test_import_per_file_ascii_uses_file_names(tmp_path):
    """Tools often write the same solid name into every file of a per-patch export."""
    inputs = []
    for name, tris in unit_cube().items():
        inputs.append(tmp_path / f"{name}.stl")
        write_ascii_stl(inputs[-1], {"Mesh": tris})
    geom = lbm_export.import_stl(inputs, tmp_path / "out", unit="m", kinds={"xmin": "inlet"})
    assert [r["name"] for r in geom["regions"]] == list(unit_cube())
    assert geom["regions"][0]["kind"] == "inlet"


def test_import_flip_advice_for_two_regions(tmp_path):
    """With two regions, one of which is reversed, only the smaller one is suggested."""
    cube = unit_cube()
    big = np.concatenate([v for k, v in cube.items() if k != "top"])
    source = tmp_path / "in" / "two.stl"
    source.parent.mkdir()
    write_ascii_stl(source, {"body": big, "lid": cube["top"][:, ::-1]})
    with pytest.raises(NotWatertightError) as error:
        lbm_export.import_stl([source], tmp_path / "out", unit="m")
    message = str(error.value)
    assert "region(s) 'lid' look reversed" in message and "--flip lid (" in message
    lbm_export.import_stl([source], tmp_path / "out", unit="m", flip=["lid"])


def test_flip_set():
    flip_set = lbm_export._flip_set
    # The smaller number of regions is reversed, even if it has more triangles
    pairs = np.array([[0, 1], [0, 2]])
    region = np.array([0] * 8 + [1, 1, 2, 2])
    assert flip_set(pairs, np.array([True, True]), region, 3) == [0]
    # Both directions along one border: no set of whole regions helps
    assert flip_set(np.array([[0, 1]] * 3), np.array([True, True, False]),
                    np.array([0, 0, 1]), 2) is None


def test_inverted_parts_rejects_flat_parts():
    tetra = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    flat = np.array([[2, 0, 0], [3, 0, 0], [2, 1, 0], [3, 1, 0]], float)
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    vertices = np.concatenate([tetra, flat])
    triangles = np.concatenate([faces, faces + 4])
    wrong = lbm_export.inverted_parts(vertices, triangles)
    assert len(wrong) == 1 and wrong[0].tolist() == [4, 5, 6, 7]
    # A tiny part far from a large one is not flat
    tiny = 1e-5 * tetra + np.array([5.0, 0, 0])
    assert lbm_export.inverted_parts(np.concatenate([1e3 * tetra, tiny]), triangles) == []


def test_read_stl_patches_edge_cases(tmp_path):
    lines = _ascii_facets(unit_cube()["top"])
    path = tmp_path / "multi.stl"
    text = "solid\nendsolid\nsolid\n" + "\n".join(lines) + "\nendsolid\nsolid b\n" + "\n".join(lines) + "\nendsolid b\n"
    path.write_bytes(b"\xef\xbb\xbf" + text.encode("ascii"))  # UTF-8 byte order mark
    patches = lbm_export.read_stl_patches(path)
    assert [p.name for p in patches] == ["multi_1", "b"]


def test_import_reports_moves_including_rounding(tmp_path):
    """The linear tolerance written covers the rounding to float32 too."""
    cube = shifted(unit_cube(), (0.1, 0.1, 0.1))
    source = tmp_path / "in" / "cube.stl"
    source.parent.mkdir()
    write_ascii_stl(source, cube)
    geom = lbm_export.import_stl([source], tmp_path / "out", unit="m", weld_tolerance=1e-12)
    points = np.concatenate(list(cube.values())).reshape(-1, 3)
    move = float(np.linalg.norm(points.astype(np.float32).astype(float) - points, axis=1).max())
    assert move > 1e-9
    assert geom["generator"]["largest_move"] == pytest.approx(move, rel=1e-6)
    assert geom["tessellation"]["linear_tolerance"] == pytest.approx(move, rel=1e-6)


def test_check_reports_holes_by_region(exported, tmp_path):
    """The check of an output directory names the regions next to a hole."""
    import shutil

    directory, _ = exported
    damaged = tmp_path / "damaged"
    shutil.copytree(directory, damaged)
    (damaged / "geom.json").write_text(
        (damaged / "geom.json").read_text(encoding="utf-8").replace(
            '"file": "inlet.stl"', '"file": "outlet.stl"', 1
        ),
        encoding="utf-8",
    )
    with pytest.raises(NotWatertightError) as error:
        check_geometry_dir(damaged)
    assert "around (0, 0.205, 0.1)" in str(error.value)
    assert "next to regions wall" in str(error.value)


def test_inline_dependencies_are_pinned_identically():
    """The PEP 723 blocks of the scripts pin the same versions."""

    def block(path: Path) -> list[str]:
        text = path.read_text(encoding="utf-8")
        match = re.match(r"# /// script\n(.*?)\n# ///\n", text, re.S)
        assert match, f"{path.name}: no PEP 723 block at the top"
        return [line for line in match.group(1).splitlines() if "pytest" not in line]

    reference = block(HERE / "lbm_export.py")
    assert any('"build123d==0.14.0"' in line for line in reference)
    assert block(HERE / "examples" / "channel_cylinder.py") == reference
    assert block(HERE / "examples" / "heated_block.py") == reference
    assert block(HERE / "test_lbm_export.py") == reference


def test_sources_have_no_local_paths():
    for path in [*HERE.glob("*.py"), *HERE.glob("examples/*.py")]:
        text = path.read_text(encoding="utf-8")
        assert ("/" + "Users/") not in text, path.name
        assert not re.search(r"[\w.]+@[\w-]+\.[a-z]{2,}", text), path.name


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-p", "no:cacheprovider", "-q", *sys.argv[1:]]))
