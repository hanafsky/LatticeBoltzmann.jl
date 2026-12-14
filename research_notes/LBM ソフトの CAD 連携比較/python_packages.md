# Python 系 LBM パッケージ（XLB / Lettuce / pyLBM）の CAD→シミュレーション ワークフロー比較

調査日: 2026-12-14。対象は以下の main/master 先端と PyPI 最新版。

- XLB: commit `f81f882`（2026-11-19）、PyPI 0.3.2
- Lettuce: commit `88a6559`（2026-10-06）、PyPI `lettucecfd` 0.3.0
- pyLBM: commit `f9f5d16`（2026-11-09）、PyPI 0.12.0

**根拠の種類について。** 本ノートの事実の多くは、各リポジトリを shallow clone してソースコードを直接読んだ結果である。タグの意味は次のとおり。

- 「(ソースで確認)」: コードには存在するが、README やドキュメントでは説明されていない。
- 「(README/ドキュメント記載)」: 公式文書に明記されている。
- 「(推測)」: 筆者の推論。

比較対象は LatticeBoltzmann.jl のワークフローで、流れは次のとおり。

1. build123d で流体領域を作る。
2. exporter が、名前付き境界領域ごとに binary STL を 1 枚ずつ書き出し、geom.json も添える。
3. Julia 側で `read_geometry` → `Grid(geom; spacing=h)` → `region_nodes(geom, grid, "inlet")` → `Simulation(...; shape=geom, velocity_bc=..., density_bc=...)` と進む。曲面壁には補間 bounce-back を使う。
4. 物理座標つきで `write_vti` する。

---

## 1. ジオメトリ入力形式と CAD ツールからの経路

### Takeaway
STL を直接読み込めるのは XLB（trimesh 経由）と pyLBM（numpy-stl 経由）の 2 つ。Lettuce のコアにあるのは boolean マスク配列だけで、STL の読み込みは見つからなかった。3 パッケージとも、STEP 入力も、build123d・CadQuery・FreeCAD・Onshape など特定の CAD ツールからの経路も、docs/examples に見つからなかった。CAD 側の作業は「何らかの方法で STL を作る」で終わる。

### Cited Findings
**[XLB]**
- README の Output 節に「3D mesh voxelizer using trimesh」とある (README記載) — [XLB README](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/README.md)
- `examples/cfd/windtunnel_3d.py` は STL を `trimesh.load_mesh(stl_filename, process=False)` で読み、頂点配列を BC に渡す — [windtunnel_3d.py L80](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/examples/cfd/windtunnel_3d.py#L80)
- trimesh の役割は STL の読み込みだけ。実際の voxel 化（solid 判定と境界リンク検出）は NVIDIA Warp の `wp.Mesh` 上の自前カーネルで行う。手法は `MeshVoxelizationMethod("AABB" | "RAY" | "AABB_CLOSE" | "WINDING")` から選ぶ (ソースで確認) — [mesh_voxelization_method.py](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/xlb/operator/boundary_masker/mesh_voxelization_method.py), [mesh_boundary_masker.py](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/xlb/operator/boundary_masker/mesh_boundary_masker.py)
- WINDING 法は generalized winding number（`warp.mesh_query_point`）で内外を判定する。docstring には「non-watertight geometries でも solid 判定可能」とある (ソースで確認) — [winding.py](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/xlb/operator/boundary_masker/winding.py)
- メッシュ由来の masker が使えるのは **Warp / Neon backend かつ 3D の場合だけ**。`assert self.compute_backend in [ComputeBackend.WARP, ComputeBackend.NEON]` と `assert self.velocity_set.d == 3` がある。パッケージは「JAX ベース」として知られるが、STL 経路は JAX backend では動かない (ソースで確認) — [mesh_boundary_masker.py L32-L36](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/xlb/operator/boundary_masker/mesh_boundary_masker.py#L32-L36)
- メッシュは「三角形スープ」として扱われる。`wp.Mesh` を `indices=np.arange(N)` で構築するので、頂点を共有しない STL の頂点並び（`process=False`）が前提になる (ソースで確認) — [mesh_boundary_masker.py L206-L209](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/xlb/operator/boundary_masker/mesh_boundary_masker.py#L206-L209)。issue #91 では「number of triangles = number of vertices」という強い STL 前提が指摘されている — [XLB issue #91](https://github.com/Autodesk/XLB/issues/91)
- 旧来のユーティリティ `xlb.utils.voxelize_stl` も残っている。trimesh の `mesh.voxelized(pitch=...)` を呼ぶだけのもの (ソースで確認) — [utils.py L248](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/xlb/utils/utils.py#L248)
- 例題が参照する STL（`../stl-files/DrivAer-Notchback.stl` など）はリポジトリに含まれていない。issue では、外部サイト（TUM の DrivAer）から入手するか任意の STL を使うよう案内されている — [XLB issue #107](https://github.com/Autodesk/XLB/issues/107), [issue #35](https://github.com/Autodesk/XLB/issues/35)
- IBM（immersed boundary）系の例では、車体と 4 つのホイールを別々の STL として trimesh で読んでいる — [windtunnel_ibm.py](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/examples/ibm/windtunnel_ibm.py)

**[Lettuce]**
- `Obstacle` flow の固体は `flow.mask`（グリッドと同じ形状の bool 配列）で与える。docstring と例では、解析式 `((x - x_c)**2 + (y - y_c)**2) < r**2` でマスクを作っている — [01b_first_example_obstacle.py L50](https://github.com/lettucecfd/lettuce/blob/88a6559def2a49fd7f425fd05954ec1e3db2cdb6/examples/01b_first_example_obstacle.py#L50), [obstacle.py](https://github.com/lettucecfd/lettuce/blob/88a6559def2a49fd7f425fd05954ec1e3db2cdb6/lettuce/ext/_flows/obstacle.py)
- リポジトリ全体を `stl|trimesh|open3d|voxel` で grep しても、コア・例題ともに STL を読むコードは見つからなかった (ソースで確認)
- 2024-02 の issue「STL processing to mesh」に対するメンテナの回答は「現時点ではメッシュは Flow クラス内で手動生成する必要がある。.stl をインポートする API を計画中」— [Lettuce issue #152](https://github.com/lettucecfd/lettuce/issues/152)。2026-12 時点のコードには、その API は見つからなかった。

**[pyLBM]**
- `pylbm.STLElement(filename, label=0, isfluid=False)` がある。numpy-stl（`from stl import mesh`）で読み、内外判定と壁までの距離を、三角形ごとのレイ交差を NumPy で総当たりする自前コードで計算する (ソースで確認) — [stl_element.py](https://github.com/pylbm/pylbm/blob/f9f5d1647ccc10aa2fc7a93690cc56450432ee24/pylbm/elements/stl_element.py)
- `numpy-stl` は必須依存に入っている — [pyproject.toml](https://github.com/pylbm/pylbm/blob/f9f5d1647ccc10aa2fc7a93690cc56450432ee24/pyproject.toml)
- ドキュメントの記述: 「from version 0.6, an element can be defined in a STL file」。プリミティブ要素として Sphere / Ellipsoid / Parallelepiped / Cylinder 系も並んでいる (ドキュメント記載) — [learning_geometry.rst](https://github.com/pylbm/pylbm/blob/f9f5d1647ccc10aa2fc7a93690cc56450432ee24/doc/_source/learning_geometry.rst)
- 2020 年の issue でメンテナが「CAD ソフトで作って .obj, .stl 等で書き出した形状を追加できるようにする」と回答している。その後に実装されたのは STL だけ — [pyLBM issue #115](https://github.com/pylbm/pylbm/issues/115)

**[共通]**
- 3 リポジトリを `cadquery|build123d|freecad|onshape|step|pythonocc` で grep した。CAD ツール連携の記述は見つからなかった。XLB でヒットした「OCC」は Neon の overlap-communication 設定であり、OpenCASCADE ではない (ソースで確認)。

### Inferences
- いずれも「CAD → STL 書き出し」は利用者任せ。build123d の `export_stl` と組み合わせれば XLB と pyLBM には STL を流し込めるはずだが、その手順を書いた公式資料はない（推測）。
- XLB の STL 経路は Warp 依存である。そのため、JAX の自動微分と STL 形状を組み合わせたい利用者は、backend 選択の制約に当たる可能性が高い（推測）。

### Gaps
- Lettuce のコメントにある「OCC-version」(`obstacle_cylinder.py`) が OpenCASCADE を指すのか、別のものを指すのかは判別できなかった。
- XLB issue #148（v0.3 系で Warp 1.11 と組み合わせるとメッシュが消える。回避策は Warp 1.7.2 へのダウングレード）は、取得時点で open だった。Warp 1.19 に上げた 0.3.2 で解消したかどうかは確認できていない — [XLB issue #148](https://github.com/Autodesk/XLB/issues/148)

---

## 2. 境界領域（inlet/outlet/wall）の識別と BC の付け方、コード量

### Takeaway
3 パッケージとも BC はコードで指定し、設定ファイル形式はない。

- XLB: 「BC オブジェクト 1 個 = インデックス列またはメッシュ 1 枚」。inlet/outlet は計算領域の箱の面（`bounding_box_indices()`）で指定し、物体だけを STL で与えるのが定石。
- pyLBM: 箱の 6 面と各要素に整数ラベルを付け、ラベルから BC への dict を作る。
- Lettuce: inlet/outlet の位置と種類が Flow クラスに組み込まれている。

名前付きのパッチや面ごとの STL で inlet/outlet を指定する例は、いずれにも見つからなかった。

### Cited Findings
**[XLB]**
- windtunnel 例の書き方: `box_no_edge = grid.bounding_box_indices(remove_edges=True)`、`inlet = box_no_edge["left"]`、`outlet = box_no_edge["right"]`。壁は top/bottom/front/back のインデックスを連結して作る — [windtunnel_3d.py L68-L75](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/examples/cfd/windtunnel_3d.py#L68-L75)
- BC の割り当て: `RegularizedBC("velocity", prescribed_value=(wind_speed, 0.0, 0.0), indices=inlet)`、`ExtrapolationOutflowBC(indices=outlet)`、`FullwayBounceBackBC(indices=walls)`、`HalfwayBounceBackBC(mesh_vertices=car_vertices, voxelization_method=...)`。これらをリストにまとめて `IncompressibleNavierStokesStepper(grid=..., boundary_conditions=[...])` に渡す — [windtunnel_3d.py L102-L120](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/examples/cfd/windtunnel_3d.py#L102-L120)
- BC 基底クラスは `indices=` と `mesh_vertices=` のどちらかを受け取る。`RegularizedBC` や `ZouHeBC` など速度・圧力 BC のシグネチャにも `mesh_vertices` がある (ソースで確認) — [boundary_condition.py](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/xlb/operator/boundary_condition/boundary_condition.py), [bc_regularized.py](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/xlb/operator/boundary_condition/bc_regularized.py)。ただし examples で `mesh_vertices=` を渡しているのは物体用の bounce-back / HybridBC だけ。STL で inlet/outlet を与える例は見つからなかった。
- 空間的に変化する BC 値は `profile=`（Warp 関数 `(index) -> u_vec`）で指定できる (ソースで確認、CHANGELOG 0.2.1 に「capability to add profiles to boundary conditions」) — [bc_hybrid.py](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/xlb/operator/boundary_condition/bc_hybrid.py), [CHANGELOG](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/CHANGELOG.md)
- コード量: windtunnel_3d.py は全 285 行。うちグリッド・ジオメトリ・BC・stepper の準備は約 50 行（L60-L120、print 文を含む）で、残りは後処理と描画 — [windtunnel_3d.py](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/examples/cfd/windtunnel_3d.py)

**[Lettuce]**
- `Obstacle` は inlet と outlet が固定されている。x=0 に `EquilibriumBoundaryPU`（`mask=torch.abs(x) < 1e-6`）、+x 方向に `AntiBounceBackOutlet`、固体に `BounceBackBoundary(self.mask)` を置き、すべて `post_boundaries` プロパティにハードコードされている (ソースで確認) — [obstacle.py](https://github.com/lettucecfd/lettuce/blob/88a6559def2a49fd7f425fd05954ec1e3db2cdb6/lettuce/ext/_flows/obstacle.py)
- 一般の境界は `Boundary` サブクラスに mask テンソルを渡して作る（`BounceBackBoundary(mask)` など）。ユーザーが別の境界配置にしたい場合は、`ExtFlow` を継承して自前の Flow クラスを書く (ソースで確認)。issue #152 のメンテナ回答（「メッシュは Flow クラス内で手動生成」）とも合う — [bounce_back_boundary.py](https://github.com/lettucecfd/lettuce/blob/88a6559def2a49fd7f425fd05954ec1e3db2cdb6/lettuce/ext/_boundary/bounce_back_boundary.py), [issue #152](https://github.com/lettucecfd/lettuce/issues/152)
- コード量: 01b_first_example_obstacle.py は解説コメント込みで約 120 行。実質コードは 20〜30 行 — [01b_first_example_obstacle.py](https://github.com/lettucecfd/lettuce/blob/88a6559def2a49fd7f425fd05954ec1e3db2cdb6/examples/01b_first_example_obstacle.py)

**[pyLBM]**
- 箱の 6 面には `"label": [1, 2, -1, -1, -1, -1]` のように整数ラベルを付ける（-1 は周期境界）。要素にも `pylbm.Sphere(..., label=0)` や `STLElement("x.stl", label=0)` のようにラベルを付ける。BC はシミュレーション辞書の `"boundary_conditions": {0: {"method": {0: pylbm.bc.BFLBounceBack}}, 1: {"method": {0: pylbm.bc.BFLBounceBack}, "value": bc_up}, 2: {"method": {0: pylbm.bc.NeumannX}}}` で、ラベルごとに指定する — [demo/3D/Karman.py L59-L130](https://github.com/pylbm/pylbm/blob/f9f5d1647ccc10aa2fc7a93690cc56450432ee24/demo/3D/Karman.py#L59-L130)
- 境界値は関数 `bc_up(f, m, x, y, z)` で、物理座標 x, y, z を受け取ってモーメントに値を書き込む — [Karman.py](https://github.com/pylbm/pylbm/blob/f9f5d1647ccc10aa2fc7a93690cc56450432ee24/demo/3D/Karman.py)
- `STLElement` 1 個はラベル 1 個しか持たない（`self.number_of_bounds = 1  # just one bound for the labels`）。1 枚の STL 内で面ごとにラベルを分けることはできない (ソースで確認) — [stl_element.py](https://github.com/pylbm/pylbm/blob/f9f5d1647ccc10aa2fc7a93690cc56450432ee24/pylbm/elements/stl_element.py)
- 0.12.0 で「速度方向ごとに BC を選ぶ機能」と「リンクが固体ノードを読む場合の警告」が追加された (CHANGELOG 記載) — [CHANGELOG](https://github.com/pylbm/pylbm/blob/f9f5d1647ccc10aa2fc7a93690cc56450432ee24/CHANGELOG.md)
- コード量: Karman.py は 153 行。ただし半分近くは MRT スキームの多項式・平衡・緩和係数の定義（sympy）。幾何と BC の部分は 15 行程度 — [Karman.py](https://github.com/pylbm/pylbm/blob/f9f5d1647ccc10aa2fc7a93690cc56450432ee24/demo/3D/Karman.py)

### Inferences
- XLB では BC ごとに `mesh_vertices` を渡せる。そのため「inlet.stl を RegularizedBC に、wall.stl を HybridBC に」という領域別 STL 方式はコード上は書けそうだが、例も文書もない（推測）。ただし masker は「メッシュ内部の solid を判定する」設計なので、開いた面パッチ（inlet の円盤 1 枚など）がどう voxel 化されるかは不明（推測）。
- pyLBM でも、ラベル違いの STLElement を複数並べれば領域別 STL に近づく可能性がある。しかし各要素は閉じた立体として内外判定される設計なので、開いた面パッチは想定外と思われる（推測）。
- 3 パッケージとも、内部流れの典型である「CAD の流体領域そのもの（パイプ内部など）を STL で与え、その外側を固体にする」例は見つからなかった。いずれも外部流れ（箱の中に物体）が前提。XLB では、流体領域の STL を solid として反転させる仕組みは見当たらない（推測）。pyLBM は `isfluid=True` の要素で流体を追加できるが、箱全体を固体にしてから STL 内部だけを流体にする手順は例にない（推測）。

### Gaps
- XLB で `RegularizedBC(mesh_vertices=...)` を開いたパッチに使った場合の挙動は、検証例が見つからなかった。

---

## 3. voxel 化と曲面壁の扱い（staircase か補間 bounce-back か）

### Takeaway
- XLB: `HybridBC(..., use_mesh_distance=True)` が STL メッシュとの分数距離を計算し、補間 bounce-back 系の壁処理をする。ただし標準の windtunnel 例の既定は halfway bounce-back（staircase）で、補間版はコメントアウトされている。
- pyLBM: STL から各リンク方向の壁距離を計算する。0.12.0 で BFL（Bouzidi-Firdaouss-Lallemand）、Linear、YLI、CLI など補間 bounce-back が整備された。ただし「STL + BFL」の組み合わせ例は見つからなかった。
- Lettuce: コアにあるのは fullway bounce-back と partially saturated (PSM) だけ。補間 bounce-back は解析的な円柱専用の example project にのみある。

### Cited Findings
**[XLB]**
- `HybridBC` の docstring: 「interpolated bounce-back + Latt regularization」「Grad's approximation」「Tao non-equilibrium bounce-back」の 3 方式があり、「Curved boundaries with fractional distance to the mesh surface (via *use_mesh_distance*)」に対応する。`use_mesh_distance=True` のとき「fractional distances to the mesh surface are computed and stored for interpolated boundary schemes」(ソースで確認) — [bc_hybrid.py](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/xlb/operator/boundary_condition/bc_hybrid.py)
- README の BC 一覧には「Interpolated Bounceback BC: ... for representing curved boundaries」と「Hybrid BC: ... optional wall-distance interpolation for improved accuracy on curved geometries」がある (README 記載) — [XLB README](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/README.md)
- windtunnel_3d.py の既定は `HalfwayBounceBackBC(mesh_vertices=car_vertices, ...)`。`HybridBC(bc_method="nonequilibrium_regularized", ..., use_mesh_distance=True)` の行はコメントアウトされている — [windtunnel_3d.py L106-L108](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/examples/cfd/windtunnel_3d.py#L106-L108)
- `use_mesh_distance=True` が有効になっている例は 3 つ: `multires_windtunnel_3d.py`（Ahmed body STL、Neon backend）、`multires_flow_past_sphere_3d.py`、`rotating_sphere_3d.py`。STL ファイルを読むのは Ahmed body の例だけ (ソースで確認) — [multires_windtunnel_3d.py](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/examples/cfd/multires_windtunnel_3d.py)
- 立方格子での staircase の副作用について、windtunnel 例のコメントに次の注意がある: 「voxel 化方式によっては、地面と voxel 化メッシュの交差を避けるため `shift_z` が必要」(RAY/WINDING は 2、AABB は 3) — [windtunnel_3d.py](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/examples/cfd/windtunnel_3d.py)
- immersed boundary 法（IBM）の例は `examples/ibm/` に 4 本ある。windtunnel_ibm は STL を Lagrangian 点として使う — [examples/ibm](https://github.com/Autodesk/XLB/tree/f81f882dfc3395552308b56508ba8f28e8cd4ab3/examples/ibm)

**[Lettuce]**
- コア `lettuce/ext/_boundary/` にある境界: `bounce_back_boundary.py`（fullway。`flow.f[flow.stencil.opposite]` を返す）、`partially_saturated_boundary.py`（Noble & Torczynski の PSM）、`anti_bounce_back_outlet.py`、`equilibrium_boundary_pu.py`、`equilibrium_outlet_p.py` (ソースで確認) — [_boundary/](https://github.com/lettucecfd/lettuce/tree/88a6559def2a49fd7f425fd05954ec1e3db2cdb6/lettuce/ext/_boundary)
- `examples/advanced_projects/efficient_bounce_back_obstacle/` には `LinearInterpolatedBounceBackBoundary`（docstring: 「first introduced by Bouzidi et al. (2001)」）、HWBB、FWBB がある。2026-03 の PR #287「efficient hwbb and ibb」で入った — [linear_interpolated_bounce_back_boundary.py](https://github.com/lettucecfd/lettuce/blob/88a6559def2a49fd7f425fd05954ec1e3db2cdb6/examples/advanced_projects/efficient_bounce_back_obstacle/boundary/linear_interpolated_bounce_back_boundary.py)
- 補間係数（`d_lt`, `d_gt`）は解析的な円柱の式から計算する（`make_ibb_index_lists(x_center, y_center, radius)`）。外部データ用の `make_solid_boundary_data()` は「(!) CYLINDER OBSTACLE WARNING: make_solid_boundary_data() is not implemented yet!」を出すだけで、コメントは「TODO (future): make reading of externally supplied SolidBoundaryData object a thing」 — [obstacle_cylinder.py](https://github.com/lettucecfd/lettuce/blob/88a6559def2a49fd7f425fd05954ec1e3db2cdb6/examples/advanced_projects/efficient_bounce_back_obstacle/flow/obstacle_cylinder.py)

**[pyLBM]**
- `pylbm/boundary.py` の BC クラス: `BounceBack`, `BFLBounceBack`, `AntiBounceBack`, `BFLAntiBounceBack`, `LinearBounceBack`, `CLIBounceBack`, `YLIBounceBack`, `ParYLIBounceBack`, `ParBFLBounceBack`, `LMKCAntiBounceBack`, `ParLMKAAntiBounceBack`, `Neumann(X/Y/Z)` — [boundary.py](https://github.com/pylbm/pylbm/blob/f9f5d1647ccc10aa2fc7a93690cc56450432ee24/pylbm/boundary.py)
- `BFLBounceBack` の docstring: 「Bouzidi-Firdaouss-Lallemand bounce-back [BFL01]」「versionchanged 0.12.0: Renamed from BouzidiBounceBack」 — [boundary.py L604-L611](https://github.com/pylbm/pylbm/blob/f9f5d1647ccc10aa2fc7a93690cc56450432ee24/pylbm/boundary.py#L604-L611)
- 0.12.0 の CHANGELOG（2026-11-09）に記載された変更 (CHANGELOG 記載) — [CHANGELOG](https://github.com/pylbm/pylbm/blob/f9f5d1647ccc10aa2fc7a93690cc56450432ee24/CHANGELOG.md)
  - 「add interpolated bounce-back conditions with a post-collision correction」
  - 「correct the Bouzidi conditions off half a link and the wall corners next to a periodic face」
  - 「give the same BouzidiAntiBounceBack results in every backend near curved walls」
- `STLElement.distance(grid, v, dmax)` は、格子点から速度方向 `v` に沿って三角形との交点までの距離 `alpha` と、交差した境界ラベル（`border`）、法線を返す。これが補間 BC の q 値になる (ソースで確認) — [stl_element.py](https://github.com/pylbm/pylbm/blob/f9f5d1647ccc10aa2fc7a93690cc56450432ee24/pylbm/elements/stl_element.py)
- STL の demo（`d3d_cube_icosaedre.py`）が行うのは `Domain` の可視化（`view_distance=True, view_bound=True, view_normal=True`）まで。流れ計算はしない — [d3d_cube_icosaedre.py](https://github.com/pylbm/pylbm/blob/f9f5d1647ccc10aa2fc7a93690cc56450432ee24/demo/examples/domain/d3d_cube_icosaedre.py)

### Inferences
- 「STL 曲面に対する補間 bounce-back」が実際に動く例を備えているのは、XLB の `multires_windtunnel_3d.py`（Neon）だけ。単一解像度の Warp 例で使うには、コメントアウトされた行を有効にする必要がある（推測）。
- pyLBM の STL 距離計算は「三角形数 × 格子点数」の NumPy ループなので、数十万三角形 × 数百万セル級の CAD 形状では前処理が非常に遅いと考えられる（推測、ベンチマークは見つからなかった）。

### Gaps
- XLB `HybridBC` の分数距離計算の精度検証（Bouzidi との比較など）は、docs/examples に見つからなかった。
- pyLBM で STL と BFL を組み合わせて 3D 流れを計算する例は見つからなかった。Karman.py は STL ではなく解析球 `pylbm.Sphere` を使っている。

---

## 4. 物理単位と単位変換

### Takeaway
- XLB: `UnitConvertor`（voxel サイズ・代表速度で換算）がある。ただし STL の単位とは自動では結びつかない。単一解像度の例では dx を「メッシュ最大寸法 / 格子数」として手計算している。
- Lettuce: `UnitConversion`（Re, Ma, 代表長さで換算）が Flow に組み込まれている。ジオメトリは無次元のマスクで、CAD 単位とのつながりはない。
- pyLBM: 単位変換クラスは見つからなかった。ユーザーは箱の座標・`space_step`・`scheme_velocity` を同じ物理単位系で書き、STL もその座標系のまま読み込まれる。

### Cited Findings
**[XLB]**
- `UnitConvertor(velocity_lbm_unit, velocity_physical_unit, voxel_size_physical_unit, density_physical_unit=1.2041, pressure_physical_unit=1.101325e5)` は、`length_to_lbm` / `velocity_to_physical` / `viscosity_to_lbm` / `pressure_to_physical` などを提供する (ソースで確認) — [utils.py L450-L537](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/xlb/utils/utils.py#L450-L537)
- multires 例は物理入力（`wind_speed_mps = 38.0`, `kinematic_viscosity = 1.508e-5`, `voxel_size = 0.005  # Finest voxel size in meters`）から `nu_lattice = unit_convertor.viscosity_to_lbm(...)` を求め、BC にも `mesh_vertices=unit_convertor.length_to_lbm(body_vertices)` を渡す — [multires_windtunnel_3d.py](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/examples/cfd/multires_windtunnel_3d.py)
- 単一解像度の windtunnel 例は UnitConvertor を使わない。`length_lbm_unit = grid_shape[0] / 4`、`dx = length_phys_unit / length_lbm_unit` と手計算し、Re から粘性を決めている — [windtunnel_3d.py L83-L89](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/examples/cfd/windtunnel_3d.py#L83-L89)

**[Lettuce]**
- `UnitConversion(reynolds_number, mach_number, characteristic_length_lu, characteristic_length_pu, characteristic_velocity_pu)` は `convert_velocity_to_pu`, `convert_length_to_pu`, `relaxation_parameter_lu` などを提供する (ソースで確認) — [_unit.py](https://github.com/lettucecfd/lettuce/blob/88a6559def2a49fd7f425fd05954ec1e3db2cdb6/lettuce/_unit.py)
- usage ドキュメントの記述: 「Every flow carries a `units` object that converts between physical and lattice units (`flow.units`)」(ドキュメント記載) — [docs/usage.rst](https://github.com/lettucecfd/lettuce/blob/88a6559def2a49fd7f425fd05954ec1e3db2cdb6/docs/usage.rst)
- `Obstacle` は `domain_length_x` から `char_length_lu = resolution[0] / domain_length_x * char_length` を計算し、`flow.grid` を物理長で返す — [obstacle.py](https://github.com/lettucecfd/lettuce/blob/88a6559def2a49fd7f425fd05954ec1e3db2cdb6/lettuce/ext/_flows/obstacle.py)

**[pyLBM]**
- `pylbm/` を `unit_conv|UnitConv|physical unit` で grep しても、単位変換クラスは見つからなかった (ソースで確認)
- 例ではユーザーが `"box": {"x": [0.0, 2.0], ...}`, `"space_step": dx`, `"scheme_velocity": la` を直接与える。メンテナは issue で「the time step is an absolute time step」と回答している — [Karman.py](https://github.com/pylbm/pylbm/blob/f9f5d1647ccc10aa2fc7a93690cc56450432ee24/demo/3D/Karman.py), [issue #115](https://github.com/pylbm/pylbm/issues/115)

### Inferences
- 3 パッケージとも、ジオメトリファイルが単位（mm か m か）をメタデータとして持ち、それをソルバが読む仕組みはない。LatticeBoltzmann.jl の geom.json sidecar に相当するものは見当たらない（推測）。
- pyLBM は「CAD 座標系 = シミュレーション座標系」がそのまま成り立つ設計で、CAD との位置合わせが最も素直。代わりに、格子単位への換算（τ の決定など）はユーザー任せ（推測）。

### Gaps
- XLB `UnitConvertor.pressure_to_lbm` と `pressure_to_physical` は 1/3 のオフセットの扱いが非対称に見えるが、意図は確認できなかった。

---

## 5. 出力形式と CAD 座標との一致

### Takeaway
- XLB 単一解像度の `save_fields_vtk` と Lettuce の `VTKReporter` は、どちらも原点・間隔なしのインデックス座標で VTK を書く。CAD 座標とは一致しない。
- XLB multires の `MultiresIO`（HDF5/XDMF）は、`UnitConvertor` と `offset=-stl_shift` で物理座標に戻すよう作られている。
- pyLBM の `H5File.set_grid(x, y, z)` は物理座標軸を HDF5/XDMF に書き出し、ユーザーが箱で指定した座標系（= STL 座標系）と一致する。

### Cited Findings
**[XLB]**
- `save_fields_vtk(fields, timestep, output_dir, prefix)` は `pv.ImageData(dimensions=dimensions)` を origin/spacing 指定なしで作り、PyVista で `.vtk` を保存する (ソースで確認) — [utils.py L101-L153](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/xlb/utils/utils.py#L101-L153)
- windtunnel 例は、メッシュを `mesh_vertices -= min` で原点に寄せ、`/dx` で格子単位にし、`shift` で配置している。出力時には `u[:, 1:-1, 1:-1, 1:-1]` で外周 1 セルも落とす。出力の座標系は元の STL 座標からずれる (ソースで確認) — [windtunnel_3d.py](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/examples/cfd/windtunnel_3d.py)
- README の Output 節に挙がっている形式: 「Binary and ASCII VTK output (based on PyVista library)」「HDF5/XDMF output for multi-resolution data」「In-situ rendering using PhantomGaze」「Orbax-based distributed asynchronous checkpointing」「Image Output」(README 記載) — [XLB README](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/README.md)
- `MultiresIO._transform_coordinates` の処理は「Convert lattice coordinates to physical units and apply offset」で、`unit_convertor.length_to_physical(coordinates) + offset` を返す。multires 例は `offset=-stl_shift` を渡している (ソースで確認) — [mesher.py L448-L453](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/xlb/utils/mesher.py#L448-L453), [multires_windtunnel_3d.py](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/examples/cfd/multires_windtunnel_3d.py)
- USD 出力（`save_usd_vorticity`, `save_usd_q_criterion`）もある (ソースで確認) — [utils.py](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/xlb/utils/utils.py)

**[Lettuce]**
- `write_vtk` は `pyevtk.hl.gridToVTK(..., np.arange(0, nx), np.arange(0, ny), np.arange(0, nz), pointData=...)` を呼ぶ。`flow.grid` は物理長なのに、VTK の座標はインデックスになる (ソースで確認) — [vtk_reporter.py L10-L15](https://github.com/lettucecfd/lettuce/blob/88a6559def2a49fd7f425fd05954ec1e3db2cdb6/lettuce/ext/_reporter/vtk_reporter.py#L10-L15)
- 物理量 `flow.u_pu` / `flow.p_pu` は torch テンソルとして取り出せ、`context.convert_to_ndarray` で numpy にできる — [01b_first_example_obstacle.py](https://github.com/lettucecfd/lettuce/blob/88a6559def2a49fd7f425fd05954ec1e3db2cdb6/examples/01b_first_example_obstacle.py)

**[pyLBM]**
- `H5File.set_grid(x, y, z)` は各軸の座標配列を `x_0`, `x_1`, `x_2` データセットとして HDF5 に書き、XDMF も生成する。Karman 例は `h5.set_grid(sol.domain.x, sol.domain.y, sol.domain.z)` を使う (ソースで確認) — [hdf5.py](https://github.com/pylbm/pylbm/blob/f9f5d1647ccc10aa2fc7a93690cc56450432ee24/pylbm/hdf5.py), [Karman.py L15-L22](https://github.com/pylbm/pylbm/blob/f9f5d1647ccc10aa2fc7a93690cc56450432ee24/demo/3D/Karman.py#L15-L22)
- VTK を直接書く関数は見つからなかった。出力は HDF5/XDMF と matplotlib ビューア (ソースで確認)

### Inferences
- 「ParaView で STL と流れ場を重ねてそのまま見られる」状態に既定でなるのは、pyLBM と XLB の multires/Neon 経路だけ。XLB の単一解像度経路と Lettuce では、ユーザーが origin/spacing を自分で付け直す必要がある（推測）。

### Gaps
- XLB `MultiresIO` の出力が STL と実際に重なることは、実行では確認していない（ソースから読み取った設計上の意図）。

---

## 6. 「CAD/STL → 流れ」に最も近い公式チュートリアル/例

### Takeaway
- XLB: `examples/cfd/windtunnel_3d.py`（DrivAer STL、285 行）。続いて `multires_windtunnel_3d.py`（Ahmed body STL、575 行、Neon、補間壁と物理単位つき）。
- pyLBM: `demo/examples/domain/d3d_cube_icosaedre.py`（約 35 行）。ただしジオメトリの可視化だけで、流れ計算はしない。
- Lettuce: STL の例はない。最も近いのは解析マスクの 2D 円柱 `01b_first_example_obstacle.py`。
- いずれも Web ドキュメント上の段階的チュートリアルではなく、リポジトリ内のスクリプト。

### Cited Findings
**[XLB] windtunnel_3d.py の手順** — [windtunnel_3d.py](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/examples/cfd/windtunnel_3d.py)
1. 格子数を `grid_shape = (512, 128, 128)` と固定し、`ComputeBackend.WARP`・`D3Q27`・Re=50000 を設定する。`omega = 1/(3*visc + 0.5)` は手計算する。
2. `xlb.init(...)` を呼び、`grid = grid_factory(grid_shape, ...)` で格子を作る。
3. `grid.bounding_box_indices()` で inlet/outlet/walls のインデックスを得る（L68-L75）。
4. `trimesh.load_mesh(stl, process=False)` → 頂点を最小値で原点に寄せる → `dx = 最大寸法 / (nx/4)` で格子単位に変換 → `shift` で配置する（L78-L99）。
5. `RegularizedBC` / `FullwayBounceBackBC` / `ExtrapolationOutflowBC` / `HalfwayBounceBackBC(mesh_vertices=..., voxelization_method=MeshVoxelizationMethod("RAY"))` を作る（L102-L106）。
6. `IncompressibleNavierStokesStepper(grid, boundary_conditions, collision_type="KBC")` を作り、`stepper.prepare_fields()` で `f_0, f_1, bc_mask, missing_mask` を得る（L117-L125）。
7. ループ `f_0, f_1 = stepper(f_0, f_1, bc_mask, missing_mask, omega, step)` を回し、定期的に `save_fields_vtk` と `MomentumTransfer` で抗力・揚力を出力する。

**[XLB] multires_windtunnel_3d.py**
- `voxel_size`（m）、風速（m/s）、動粘性係数を入力すると、STL の bbox から多段の cuboid 細分化領域を自動生成する（`generate_cuboid_mesh`）。物体は `HybridBC(..., use_mesh_distance=True)`、出力は HDF5/XDMF（物理座標）。Neon backend が必要 — [multires_windtunnel_3d.py](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/examples/cfd/multires_windtunnel_3d.py)
- PyPI ビルドでは `[neon]` extra が省かれ、Neon はソース/git インストール時だけ使える (CHANGELOG 0.3.2 記載) — [CHANGELOG](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/CHANGELOG.md)

**[pyLBM] d3d_cube_icosaedre.py の手順** — [d3d_cube_icosaedre.py](https://github.com/pylbm/pylbm/blob/f9f5d1647ccc10aa2fc7a93690cc56450432ee24/demo/examples/domain/d3d_cube_icosaedre.py)
1. `icosaedre = pylbm.STLElement("icosaedre.stl", label=0)`（STL はリポジトリに同梱）。
2. `D_DOM = {"box": {"x": [-3, 3], "y": [-3, 3], "z": [-3, 3], "label": list(range(1, 7))}, "elements": [icosaedre], "space_step": 0.1, "schemes": [{"velocities": list(range(7))}]}`。
3. `DOMAIN = pylbm.Domain(D_DOM)` を作り、`DOMAIN.visualize(view_distance=True, view_bound=True, view_normal=True)` で壁距離と法線を確認する。
- 流れまで計算するには、Karman.py の `"boundary_conditions"`・`"schemes"`（MRT 定義）・`"init"` をこの辞書に加え、`pylbm.Simulation(dico)` → `sol.one_time_step()` のループを回す、という組み合わせが必要になる — [Karman.py](https://github.com/pylbm/pylbm/blob/f9f5d1647ccc10aa2fc7a93690cc56450432ee24/demo/3D/Karman.py)

**[Lettuce] 01b_first_example_obstacle.py**
- `flow = lt.Obstacle(context, [nx, ny], reynolds_number=Re, mach_number=Ma, domain_length_x=lx)` → `x, y = flow.grid` → `flow.mask = ((x - x_c)**2 + (y - y_c)**2) < r**2` → `collision = lt.KBCCollision(tau=flow.units.relaxation_parameter_lu)` → `simulation = lt.Simulation(flow=flow, collision=collision, reporter=[])` → `simulation(num_steps=4000)` — [01b_first_example_obstacle.py L34-L92](https://github.com/lettucecfd/lettuce/blob/88a6559def2a49fd7f425fd05954ec1e3db2cdb6/examples/01b_first_example_obstacle.py#L34-L92)

### Inferences
- LatticeBoltzmann.jl の `read_geometry` → `Grid` → `region_nodes` → `Simulation` に相当する流れに最も近いのは XLB windtunnel_3d。それでも次の点が異なる（推測）。
  - 格子数を先に決め、メッシュをそれに合わせて拡縮・平行移動する（`spacing=h` から格子を決める方式ではない）。
  - inlet/outlet を名前付き領域ではなく箱の面で与える。
  - 出力がインデックス座標になる。

### Gaps
- 3 パッケージとも、内部流れ（ダクト・配管など、CAD の流体領域そのものを入力する形）の公式例は見つからなかった。

---

## 7. 成熟度シグナル（リリース、2026 年の活動、ドキュメント）

### Takeaway
3 パッケージとも 2026 年後半にリリースがあり、活動は続いている。

- XLB: GitHub スター数が最多（528）で、Autodesk が開発し、論文もある。一方で Web ドキュメントは事実上なく、README と examples がすべて。
- Lettuce: 2026-10 に PyPI 名 `lettucecfd` で初めて正式公開された。Read the Docs あり。
- pyLBM: 2026 年に 0.11（05 月）と 0.12（11 月）を出し、Read the Docs あり。ただし数学寄りの汎用 LBM ツールで、CFD 向け機能は薄い。

### Cited Findings
**[XLB]**
- PyPI のリリース: 0.2.0（2024-10-22）、0.2.1（2024-12-06）、0.3.0（2025-11-21）、0.3.1（2026-01-12）、0.3.2（2026-11-10）— [PyPI JSON: xlb](https://pypi.org/pypi/xlb/json), [PyPI xlb](https://pypi.org/project/xlb/)
- 日付の不一致: CHANGELOG と PyPI では 0.3.2 が 2026-11-10。一方 git タグ `v0.3.2` は 2026-11-20 で、「Prepare 0.3.2 PyPI release ... bump warp to 1.19 (#170)」コミットは 2026-11-19。また CHANGELOG には 0.3.0 と 0.3.1 の項目がない — [CHANGELOG](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/CHANGELOG.md)
- GitHub: スター 528、最終 push 2026-12-07（GitHub API で取得）— [Autodesk/XLB](https://github.com/Autodesk/XLB)
- ドキュメント: `mkdocs.yml` の `site_url` が `https://example.com/` のまま。`docs/` は README とほぼ同じ `index.md` 1 枚で、内容は「0.2.0 released」のまま古い。README は「For examples to get you started please refer to the examples folder」と案内している — [mkdocs.yml](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/mkdocs.yml), [docs/index.md](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/docs/index.md)
- 論文: arXiv 2311.16080（v1 2023-11-27、v3 2024-04-02）、Computer Physics Communications 掲載（doi:10.1016/j.cpc.2024.109187）。abstract には STL、voxel 化、複雑形状への言及がない — [arXiv 2311.16080](https://arxiv.org/abs/2311.16080), [XLB README](https://github.com/Autodesk/XLB/blob/f81f882dfc3395552308b56508ba8f28e8cd4ab3/README.md)
- 既知の問題: issue #148（0.3 系 + 新しい Warp で STL メッシュが消える）は open。複数ユーザーが再現しており、メンテナは Warp 1.7.2 へのダウングレードを回避策として提示した — [issue #148](https://github.com/Autodesk/XLB/issues/148)

**[Lettuce]**
- PyPI `lettucecfd`: 0.2.4a1 と 0.3.0 が同日（2026-10-06）。それ以前の PyPI リリースはない。README の記述は「Lettuce is published on PyPI as `lettucecfd`; the import name and the command line tool stay `lettuce`」 — [PyPI JSON: lettucecfd](https://pypi.org/pypi/lettucecfd/json), [Lettuce README](https://github.com/lettucecfd/lettuce/blob/88a6559def2a49fd7f425fd05954ec1e3db2cdb6/README.md)
- GitHub: スター 299、最終 push 2026-10-06。2026 年のコミットには「efficient hwbb and ibb (#287)」（03 月）、NaNReporter と HighMaReporter の追加（03 月）、PyPI 公開ワークフロー（10 月）がある — [lettucecfd/lettuce](https://github.com/lettucecfd/lettuce)
- ドキュメント: Read the Docs（README からリンク）。リポジトリの `docs/usage.rst` は Context / Stencil / Flow / Collision / Simulation / Reporter の構成要素を説明しているが、ジオメトリ入力の章はない — [docs/usage.rst](https://github.com/lettucecfd/lettuce/blob/88a6559def2a49fd7f425fd05954ec1e3db2cdb6/docs/usage.rst)
- 論文: Bedrunka et al.「Lettuce: PyTorch-based Lattice Boltzmann Framework」（arXiv 2106.12929、ISC 2021 workshops）— [arXiv 2106.12929](https://arxiv.org/abs/2106.12929v2)

**[pyLBM]**
- PyPI のリリース: 0.9.0（2023-04-14）、0.10.0（2024-04-07）、0.11.0（2026-05-14）、0.12.0（2026-11-09）— [PyPI JSON: pylbm](https://pypi.org/pypi/pylbm/json)
- 0.12.0 では Bouzidi 系 BC の修正と改名、補間 bounce-back の追加、GPU backend の loopy 2025.2 への移行、Python 3.13+ 対応が行われた (CHANGELOG 記載) — [CHANGELOG](https://github.com/pylbm/pylbm/blob/f9f5d1647ccc10aa2fc7a93690cc56450432ee24/CHANGELOG.md)
- GitHub: スター 170、最終 push 2026-11-09 — [pylbm/pylbm](https://github.com/pylbm/pylbm)
- ドキュメント: Read the Docs（pylbm.readthedocs.io、README からリンク）。ジオメトリ、ドメイン、スキームの解説と、literalinclude されたコード例がある — [README.rst](https://github.com/pylbm/pylbm/blob/f9f5d1647ccc10aa2fc7a93690cc56450432ee24/README.rst), [learning_geometry.rst](https://github.com/pylbm/pylbm/blob/f9f5d1647ccc10aa2fc7a93690cc56450432ee24/doc/_source/learning_geometry.rst)

### Inferences
- CAD/STL 連携の機能が最も充実しているのは XLB（GPU voxel 化、4 種の voxel 化法、補間壁、多段細分化、物理座標出力）。ただし文書化が弱く、Warp のバージョンに起因する退行（#148）も抱えているので、「動く例を改変して使う」ことが前提のエルゴノミクスと言える（推測）。
- pyLBM は STL・ラベル・BFL・物理座標出力という要素を一通り揃えている。ただしそれらを一本につないだ例がなく、STL 距離計算の性能も CAD 規模の形状には向かないと考えられる（推測）。
- Lettuce は CAD 連携の面では最も遠く、ユーザーが外部ツールで voxel 化したマスク配列を自作する必要がある（推測）。

### Gaps
- Lettuce と pyLBM の Read the Docs ページそのものは取得していない。リポジトリ内のドキュメントソースで代用した。
- 各パッケージのダウンロード数・利用者数は調べていない。
