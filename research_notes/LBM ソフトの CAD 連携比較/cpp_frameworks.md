# C++ 系 LBM フレームワーク（Palabos / OpenLB / waLBerla+lbmpy / TCLB）の CAD → シミュレーション ワークフロー

調査日: 2026-12-14。比較対象は LatticeBoltzmann.jl のワークフロー（build123d → 境界領域ごとの binary STL と geom.json → `read_geometry` / `Grid` / `region_nodes` / `Simulation(...; shape=geom, velocity_bc=..., density_bc=...)` → 曲面壁は interpolated bounce-back → `write_vti` を物理座標で出力）。

一次ソースの参照先は以下のとおり。以降の URL は、2026-12 時点で実際に clone して読んだコミットに固定してある。
- OpenLB: `gitlab.com/openlb/release` @ `11b5b76`（2026-12-07 のコミット、`VERSION` = `1.9r0`）
- Palabos: `gitlab.com/unigespc/palabos` @ `4127697`（2026-04-03）
- waLBerla: `github.com/lssfau/walberla` @ `8cd4b72`（2026-12-10）。GitHub ミラーを読んだ。公式 GitLab の i10git.cs.fau.de は clone 時に HTTP 500 を返した。
- TCLB: `github.com/CFD-GO/TCLB` master @ `ded67cd`（2025-11-27）。ドキュメントのソースは `github.com/CFD-GO/TCLB_docs`。

GPL 系コードについては、API 名と短い引用だけを記載している。

---

## 1. ジオメトリ入力形式と CAD ツールからの経路

### Takeaway
4 者とも基本は「表面メッシュ（主に STL）を読み込み、格子上でボクセル化する」方式。CAD ツールからの経路を公式に文書化しているのは OpenLB だけで、FreeCAD で作った `.fcstd` を STL にして使う例を同梱している。STEP の直接読み込み、CadQuery/build123d、SALOME への言及は、4 者とも docs/examples に見つからなかった。

### Cited Findings
- **OpenLB**
  - 機能表には「surface meshes (STL)」「volume meshes (VTI)」「geometry primitives」によるドメイン構築が並んでいる — [OpenLB doc 01_introduction.qmd](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/doc/content/01_introduction.qmd)
  - STL の読み込みは `STLreader<T> stlreader("filename.stl", voxelSize, stlSize, method, verbose);`。`stlSize` は STL の単位に合わせたスケール係数で、メートルなら 1、ミリメートルなら 0.001。`method` は 0 が単純形状向け、1 が「complex and possibly untight shapes」向けで、こちらは遅い — [OpenLB doc 03_geometry.qmd §Reading STL-files](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/doc/content/03_geometry.qmd)
  - CAD からの経路として「Excursus: Creating STL-files」節があり、「More complex geometries can be created using a full CAD tool like FreeCAD」と書かれている。スケッチ → 押し出し → ブーリアン演算という手順の説明と、FreeCAD の画面図がある — [同 03_geometry.qmd](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/doc/content/03_geometry.qmd)
  - `examples/laminar/cylinder3d` には `cylinder3d.stl`（ミリメートル単位で、0.001 倍して使う）と、その元になった FreeCAD モデル `cylinder3d.fcstd` が同梱されている — [cylinder3d.qmd](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/examples/laminar/cylinder3d/cylinder3d.qmd)
  - プログラムで形状を作る手段として、`IndicatorF3D` 系（`IndicatorCuboid3D`、`IndicatorCircle3D`、`IndicatorCylinder3D`、`IndicatorLayer3D`、`IndicatorRotate` など）と、任意の SDF 関数から作る `IndicatorSDF3D(std::function<T(Vector<T,3>)> f)` がある — [indicatorF3D.h L316-321](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/src/functors/analytical/indicator/indicatorF3D.h)、[src/functors/primitive/sdf.h](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/src/functors/primitive/sdf.h)
  - VTI ボリュームデータを入力にする例として `examples/porousMedia/resolvedRock3d/rock.vti` がある — [リポジトリ](https://gitlab.com/openlb/release/-/tree/11b5b76e8c756623efbb815f796849f0f734ab60/examples/porousMedia/resolvedRock3d)
  - 新しい Case API（1.9 で導入）では `Mesh<...>::fromSTL(parameters)` を使い、パラメータ `STL_PATH`、`STL_SCALING`（例: 0.001）、`STL_RAY_MODE`（例: `RayMode::FastRayZ`）で STL を指定する — [aorta3d.cpp](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/examples/turbulence/aorta3d/aorta3d.cpp)
- **Palabos**
  - STL を `TriangleSet<T>(meshFileName, DBL)` で読み、`DEFscaledMesh` で格子解像度にスケールし、`TriangleBoundary3D` で包んで使う — [aneurysm.cpp](https://gitlab.com/unigespc/palabos/-/blob/4127697e90169bbef982295f1d1c933cf6e90caa/examples/showCases/aneurysm/aneurysm.cpp)、[externalFlowAroundObstacle.cpp L329-354](https://gitlab.com/unigespc/palabos/-/blob/4127697e90169bbef982295f1d1c933cf6e90caa/examples/showCases/externalFlowAroundObstacle/externalFlowAroundObstacle.cpp)
  - `src/offLattice/` には `stlFileIO`、`offFileIO`、`vtkFileIO`、`voxelizer`、`marchingCube` がある。OFF/VTK 入力が利用者向けにどう使われるかは確認していない — [src/offLattice](https://gitlab.com/unigespc/palabos/-/tree/4127697e90169bbef982295f1d1c933cf6e90caa/src/offLattice)
  - example 同梱の STL は `aneurysm.stl(.tgz)`、`obstacle.stl`、`generalExternalFlow/{cube,sphere}.stl`、`heatedObjectInChannel/object.stl` など — [examples/showCases](https://gitlab.com/unigespc/palabos/-/tree/4127697e90169bbef982295f1d1c933cf6e90caa/examples/showCases)
- **waLBerla**
  - mesh モジュールは OpenMesh に依存する（ビルド時に `WALBERLA_BUILD_WITH_OPENMESH` が必要）。チュートリアルは「only triangle meshes are processed correctly」と述べ、例では `bunny.obj` を使う — [waLBerla 7.4 Tutorial LBM 4](https://walberla.net/doxygen/tutorial_lbm04.html)
  - `mesh::readAndBroadcast(filename, mesh)` はファイルの拡張子を `OpenMesh::IO::read_mesh` に渡す。読み込みオプションで FaceColor/VertexColor を要求できる — [MeshIO.h](https://github.com/lssfau/walberla/blob/8cd4b72009cce66a6910a27b0213b597e08522d0/extra/mesh/include/walberla/mesh/MeshIO.h)
  - lbmpy 版のチュートリアル（codegen/04）も `meshFile=bunny.obj` または `cube.obj` を使う — [04_LBComplexGeometryConfig.py](https://github.com/lssfau/walberla/blob/8cd4b72009cce66a6910a27b0213b597e08522d0/apps/tutorials/codegen/04_LBComplexGeometryConfig.py)
- **TCLB**
  - XML の `<STL file="geometry.stl" scale="1m" x="10" side="out"/>` で読む。属性は `side=`（in / out / surface）、`ray_axis=`（x / y / z）、`scale=`（単位付き）、オフセット `x=`・`z=` など — [TCLB docs: Geometry Primitive](https://docs.tclb.io/xml-reference/Geometry-Primitive/)、[TCLB_docs Geometry-Primitive.md](https://github.com/CFD-GO/TCLB_docs/blob/master/docs/XML-Reference/Geometry-Primitive.md)
  - プリミティブとして `<Box/>`、`<Sphere/>`、`<Pipe/>`、`<Wedge direction=.../>` があり、定義済み形状として `<Inlet/>`、`<Outlet/>`、`<Channel/>`、`<Tunnel/>` がある。後者の意味はドキュメントに説明がない — [Geometry-Primitive.md](https://github.com/CFD-GO/TCLB_docs/blob/master/docs/XML-Reference/Geometry-Primitive.md)、[Predefined-geometry-shapes.md](https://github.com/CFD-GO/TCLB_docs/blob/master/docs/XML-Reference/Predefined-geometry-shapes.md)
  - example 同梱の STL は `ahmed.stl`、`wave.stl`、`pipe2x1.stl`、`chipset_radiator.stl` などで、`tools/stlutil` もある — [TCLB example/data](https://github.com/CFD-GO/TCLB/tree/ded67cd768cf7e727bd078af139e3ec7895076e5/example/data)

### Inferences
- build123d からの経路はどの枠組みでも「STL を書き出す」ことに帰着する。OpenLB、Palabos、TCLB は STL を直接受け付ける。
- waLBerla は OpenMesh 経由なので STL も読めるはずだが、例はすべて OBJ だった。境界名を面の色で運ぶ機能（§2）を使うなら、色を保持できる OBJ/PLY/OFF が必要になる。これは推論で、標準の binary STL は面の色を保持しない。
- 「領域ごとに別 STL ＋ JSON サイドカー」という LatticeBoltzmann.jl の方式に相当する公式の exporter やフォーマットは、4 者とも見当たらない。

### Gaps
- STEP/IGES の直接読み込み、CadQuery/build123d、SALOME、商用 CAD との連携は、4 者とも not found in docs/examples。
- waLBerla が STL で例を動かしているかどうかは、showcases まで網羅的には確認していない（apps/showcases でファイル名検索した範囲では見つからなかった）。
- Palabos の OFF/VTK 入力を利用者向け API でどう使うかは確認していない。

---

## 2. 境界領域の識別・命名と、境界条件の付け方（コード/設定量）

### Takeaway
入口・出口の識別方法は 4 者で大きく異なる。
- OpenLB: 物理座標をハードコードした円盤や直方体の indicator で material number を `rename` する。
- Palabos: open STL の「穴」を軸方向に並べ、XML の `type` 列で Inlet/Outlet を割り当てる。
- waLBerla: ドメイン外周は設定ファイルの `Border` ブロック、メッシュ表面は面の色を `ColorToBoundaryMapper` で境界 UID に写像する。
- TCLB: XML 上で node type ブラシ（`<WVelocity>`、`<Wall>` など）の中に形状を置く。

「領域ごとに別 STL ファイル」という方式を明示的に採る枠組みはない。TCLB の XML が最も近い（推論）。

### Cited Findings
- **OpenLB（material numbers）**
  - 各セルに material number を持たせる。図のキャプションでの規約は「1 = fluid, 2 = no-slip boundary, 3 = velocity boundary, 4 = constant pressure boundary, 5 = curved boundary, 0 = do nothing」 — [03_geometry.qmd §Setting Material Numbers](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/doc/content/03_geometry.qmd)
  - 割り当ては `SuperGeometry::rename(fromM, toM, [testM,] IndicatorF3D&)` で行う。testM 付きの版は「two neighbour voxels in the direction of the discrete normal are voxels with material testM」の条件でリネームするので、境界面だけを選べる — [同](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/doc/content/03_geometry.qmd)
  - aorta3d（1.9 の Case API）の流れ:
    1. `geometry.rename(0,2, indicator)`（`IndicatorLayer3D` で STL を 1 層膨らませた領域を 2 にする）
    2. `geometry.rename(2,1, *stlI)`（STL 内部を流体 1 にする）
    3. 入口は `IndicatorCircle3D<T> inflow(0.218125,0.249987,0.0234818, 0.,1.,0., 0.0112342)`（中心、法線、半径を物理座標でハードコード）→ `IndicatorCylinder3D layerInflow(inflow, 2.*dx)` → `geometry.rename(2,3,1,layerInflow)`
    4. 出口 2 つも同じ方法で material 4 と 5 にする
    5. `clean()` と `checkForErrors()`
    — [aorta3d.cpp L67-99](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/examples/turbulence/aorta3d/aorta3d.cpp)
  - 境界条件は C++ で material 番号ごとに付ける。例:
    - `dynamics::set<BulkDynamics>(lattice, geometry.getMaterialIndicator({1}))`
    - `setBouzidiBoundary<T,DESCRIPTOR>(lattice, geometry, 2, *stlI)`
    - `setBouzidiBoundary<T,DESCRIPTOR,BouzidiVelocityPostProcessor>(lattice, geometry, 3, *stlI)`
    - `boundary::set<boundary::InterpolatedPressure>(lattice, geometry, 4)`
    — [aorta3d.cpp L144-164](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/examples/turbulence/aorta3d/aorta3d.cpp)
  - STL を 2 つ使う例が pipeWithValve3d。`pipe.stl` を流体領域に、`valve.stl` を `IndicatorRotate` で回して material 5 に割り当てる。入口と出口は `geometry.getStatistics().getMinPhysR(2)` / `getMaxPhysR(2)` から計算した `IndicatorCuboid3D` で切り出す — [pipeWithValve3d.cpp L59-93](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/examples/forBeginners/pipeWithValve3d/pipeWithValve3d.cpp)
  - 1.9 で約 138 の example が統一された「case style」にリファクタされ、再コンパイルせずに CLI からパラメータを変えられるようになった — [OpenLB News (1.9, 2025-12-19)](https://www.openlb.net/news/)
  - ユーザーの躓き: 2018 年のフォーラムで、矩形断面の STL ダクトに `IndicatorCuboid3D` で入口を作った利用者が「no boundary found」「Bogus distance」エラーに遭遇した。回答は「renaming indicator を境界と重ねる、2 physDeltaX ほど流体側にずらす」「every voxel for your inflow has the correct material number を確認」 — [OpenLB forum (2018-02/03)](https://www.openlb.net/forum/topic/simulating-channel-flow-using-stl-file-is-not-working/)
  - 2024 年にも、aorta3d を改変した利用者がセグメンテーション違反で止まった。複雑形状への material 割り当てのサンプルを求めたが、「no such samples exist in the current release」としてスプリングスクールを勧められた — [OpenLB forum (2024-09/10)](https://www.openlb.net/forum/topic/importing-stl-files/)
- **Palabos（STL の穴＝開口部）**
  - README によると「The in/outlets are identified by "holes" in the STL file. The holes are sorted according to a direction specified [in] the param.xml」 — [aneurysm/README.md](https://gitlab.com/unigespc/palabos/-/blob/4127697e90169bbef982295f1d1c933cf6e90caa/examples/showCases/aneurysm/README.md)
  - `param.xml` では `<openings><sortDirection> 2 </sortDirection><type> Inlet Outlet Outlet </type></openings>` と指定する。コメントは「The STL geometry provided by the user has openings ... It must not be provided by the user closed.」 — [aneurysm/param.xml](https://gitlab.com/unigespc/palabos/-/blob/4127697e90169bbef982295f1d1c933cf6e90caa/examples/showCases/aneurysm/param.xml)
  - コード側の処理:
    1. 各開口部の重心と内接半径を `boundary.getInletOutlet(...)` で取る
    2. 入口に `PoiseuilleProfile3D` か `VelocityPlugProfile3D`、出口に `DensityNeumannBoundaryProfile3D` を割り当てる
    3. `BoundaryProfiles3D::defineInletOutletTags` / `setInletOutlet` でメッシュに付ける
    — [aneurysm.cpp](https://gitlab.com/unigespc/palabos/-/blob/4127697e90169bbef982295f1d1c933cf6e90caa/examples/showCases/aneurysm/aneurysm.cpp)
  - 物理量（粘性、密度、入口平均流速）と数値パラメータ（解像度、`nuLB`）はすべて XML に書くので、形状を差し替えても再コンパイルは不要 — [param.xml](https://gitlab.com/unigespc/palabos/-/blob/4127697e90169bbef982295f1d1c933cf6e90caa/examples/showCases/aneurysm/param.xml)
- **waLBerla（flag field、Border 設定、面の色）**
  - ドメイン外周の境界は `.prm` ファイルの `Boundaries` ブロックで指定する。例: `Border { direction W; walldistance -1; Velocity0 {} }`、`Border { direction E; walldistance -1; Pressure1 {} }`、`Border { direction S,N; walldistance -1; NoSlip {} }` — [04_LBComplexGeometry.prm](https://github.com/lssfau/walberla/blob/8cd4b72009cce66a6910a27b0213b597e08522d0/apps/tutorials/lbm/04_LBComplexGeometry.prm)
  - メッシュ表面は次の手順で境界 UID を付ける。
    1. `vertexToFaceColor` で頂点の色を面の色に移す
    2. `mesh::ColorToBoundaryMapper` が色ごとに `BoundaryInfo` を割り当て、`addBoundaryInfoToMesh(*mesh)` を呼ぶ
    3. チュートリアルではデフォルトの NoSlip だけを使い、すべての面に割り当てる
    — [Tutorial LBM 4](https://walberla.net/doxygen/tutorial_lbm04.html)、[codegen/04_LBComplexGeometry.cpp L467-473](https://github.com/lssfau/walberla/blob/8cd4b72009cce66a6910a27b0213b597e08522d0/apps/tutorials/codegen/04_LBComplexGeometry.cpp)
  - `ColorToBoundaryMapper` には `set(const Color & c, const BoundaryInfo & bi)` があり、色ごとに別の境界を登録できる — [ColorToBoundaryMapper.h L40-53](https://github.com/lssfau/walberla/blob/8cd4b72009cce66a6910a27b0213b597e08522d0/extra/mesh/include/walberla/mesh/boundary/ColorToBoundaryMapper.h)
  - フラグを立てるのは `mesh::BoundarySetup boundarySetup(blocks, makeMeshDistanceFunction(distanceOctree), ...)` と `boundarySetup.setFlag<FlagField_T>(flagFieldId, ObjectBCFlagUID, mesh::BoundarySetup::INSIDE)`。残りのセルは `geometry::setNonBoundaryCellsToDomain` で流体にする — [codegen/04 L482-497](https://github.com/lssfau/walberla/blob/8cd4b72009cce66a6910a27b0213b597e08522d0/apps/tutorials/codegen/04_LBComplexGeometry.cpp)
  - lbmpy 版では、境界条件のカーネルを Python で生成する。例: `lbm_boundary_generator(class_name='NoSlipQBBBC', flag_uid='NoSlipQBB', boundary_object=QuadraticBounceBack(...))`、UBB、ExtrapolationOutflow、FreeSlip — [04_LBComplexGeometry.py](https://github.com/lssfau/walberla/blob/8cd4b72009cce66a6910a27b0213b597e08522d0/apps/tutorials/codegen/04_LBComplexGeometry.py)
- **TCLB（XML の node type ブラシ ＋ 名前付きゾーン）**
  - 実例 `ahmed.xml` の構成:
    - `<Geometry nx="6m" ny="1m" nz="1m">` の下に `<MRT><Box/></MRT>`、`<WVelocity><Inlet/></WVelocity>`、`<EPressure><Outlet/></EPressure>`
    - `<Wall mask="ALL"><Channel/><STL file="example/data/ahmed.stl" scale="1mm" Xrot="-90d" x="1m" y="5cm" z="0.5m"/></Wall>`
    - これに `<VTK Iterations="1000"/>` と `<Solve Iterations="10000"/>` を加えて、全体で約 25 行
    — [example/flow/3d/ahmed.xml](https://github.com/CFD-GO/TCLB/blob/ded67cd768cf7e727bd078af139e3ec7895076e5/example/flow/3d/ahmed.xml)
  - ブラシ要素には `name=` を付けられ、設定値をゾーン単位で与えられる。例: `<Dirichlet name="border">`、`<Param name="Value" value="1" zone="box"/>` — [example/PDE/advection_diffusion.xml](https://github.com/CFD-GO/TCLB/blob/ded67cd768cf7e727bd078af139e3ec7895076e5/example/PDE/advection_diffusion.xml)
  - Callbacks の XML リファレンスにも `zone=` 属性があり、「currently only zonal settings are supported」と書かれている — [TCLB_docs Callbacks.md](https://github.com/CFD-GO/TCLB_docs/blob/master/docs/XML-Reference/Callbacks.md)
  - モデル（物理）は R テンプレートから生成してコンパイル済みの実行ファイル（例: `CLB/d2q9/main example/flow/2d/karman.xml`）として持ち、ケースは XML だけで記述する — [TCLB README](https://github.com/CFD-GO/TCLB)

### コード量の目安（実測した行数。コメントを含む）
| 枠組み | ケース | ファイル | 行数 |
|---|---|---|---|
| OpenLB 1.9 | aorta3d（STL、Bouzidi、入口 1・出口 2） | aorta3d.cpp | 409 |
| OpenLB 1.9 | aneurysm3d | aneurysm3d.cpp | 325 |
| OpenLB 1.9 | cylinder3d（FreeCAD 由来の STL） | cylinder3d.cpp + case.h | 83 + 369 |
| OpenLB 1.9 | pipeWithValve3d（STL 2 つ） | pipeWithValve3d.cpp | 305 |
| Palabos | aneurysm（Guo off-lattice） | aneurysm.cpp + param.xml | 583 + 約 70 |
| Palabos | aneurysm_bounceback | aneurysm_bounceback.cpp | 520 |
| Palabos | externalFlowAroundObstacle | .cpp | 682 |
| waLBerla | lbm/04_LBComplexGeometry | .cpp + .prm | 314 + 81 |
| waLBerla+lbmpy | codegen/04_LBComplexGeometry | .cpp + .py + Config.py | 627 + 113 + 129 |
| TCLB | ahmed（STL 外部流） | ahmed.xml | 約 25（モデルは別途コンパイル） |

出典: 各リポジトリの該当ファイル（[OpenLB](https://gitlab.com/openlb/release/-/tree/11b5b76e8c756623efbb815f796849f0f734ab60/examples)、[Palabos](https://gitlab.com/unigespc/palabos/-/tree/4127697e90169bbef982295f1d1c933cf6e90caa/examples/showCases)、[waLBerla](https://github.com/lssfau/walberla/tree/8cd4b72009cce66a6910a27b0213b597e08522d0/apps/tutorials)、[TCLB](https://github.com/CFD-GO/TCLB/blob/ded67cd768cf7e727bd078af139e3ec7895076e5/example/flow/3d/ahmed.xml)）を `wc -l` で数えた。

### Inferences
- LatticeBoltzmann.jl の `region_nodes(geom, grid, "inlet")` のように、CAD 側で付けた名前がそのまま境界領域になる仕組みはどの枠組みにもない。
  - OpenLB は利用者が入口の中心・法線・半径を物理座標で再入力する必要があり、形状を変えるとコードの修正が要る。フォーラムでの躓きもこの部分に集中している。
  - Palabos の「穴を軸方向に並べる」方式は名前を持たず、穴の並び順に依存する。
- TCLB は node type ブラシの中に `<STL>` を複数置けるので、「inlet.stl を `<WVelocity>` に、wall.stl を `<Wall>` に」という書き方が XML の構文上は可能に見える。LatticeBoltzmann.jl の領域別 STL に最も近い。ただしこの使い方の公式例は見つけておらず、推論である。
- waLBerla の面の色による写像は、CAD 側の面グループを境界に写像する仕組みとして概念上いちばん近い。しかし色を保持できるメッシュ形式が要り、チュートリアルも単一境界（NoSlip）の例しかない。
- 典型的な規模は、C++ のケースで 300〜700 行。TCLB だけは XML 数十行で済むが、物理モデルを変えるには R/C テンプレートを編集して再ビルドする必要がある。

### Gaps
- waLBerla で複数の色（inlet/outlet/wall）を別々の境界に写像する公式例は見つけていない（API はある）。
- TCLB の `<Inlet/>`、`<Outlet/>`、`<Channel/>` がドメインのどの面を指すかは、ドキュメントに説明がない（値の表が空）。
- OpenLB に、material number を STL 名やファイルから自動で割り当てる API があるかは、not found in docs/examples。

---

## 3. ボクセル化と曲面壁の扱い（staircase BB / Bouzidi / off-lattice / IBM）

### Takeaway
4 者とも、STL ジオメトリに対して階段状の bounce-back と、交点距離 q を使う補間型の境界の両方を使える。
- OpenLB: `setBouzidiBoundary`
- Palabos: Guo、Bouzidi、Filippova–Hänel、Mei–Luo–Shyy の off-lattice モデル、および immersed walls
- waLBerla+lbmpy: `QuadraticBounceBack`、`NoSlipLinearBouzidi`
- TCLB: `side="surface"` で交点を計算し、IBB 系の node type（例: QIBB）で使う

### Cited Findings
- **OpenLB**
  - link-wise の境界として `Bouzidi`、`BouzidiVelocity`、`BouzidiZeroVelocity`（+ `Interpolation`）と `YuPostProcessor` がある。API は `setBouzidiBoundary(superLattice, superGeometry, materialNumber, indicator)`、速度境界は `setBouzidiVelocity(...)` — [06_initial_boundary.qmd](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/doc/content/06_initial_boundary.qmd)
  - 引数の indicator に STL（`STLreader` / `getIndicator`）を渡すと、壁までの距離を STL から計算する。cylinder3d の説明は「takes the exact position of the STL surface between the lattice nodes into account」 — [cylinder3d.qmd](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/examples/laminar/cylinder3d/cylinder3d.qmd)
  - aorta3d はフラグ `BOUZIDI_ENABLED` で Bouzidi と `boundary::BounceBack` を切り替える — [aorta3d.cpp L147-158](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/examples/turbulence/aorta3d/aorta3d.cpp)
  - ボクセル化は自動で行われ、「generates a structured regular mesh fully automated」 — [03_geometry.qmd](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/doc/content/03_geometry.qmd)
  - 1.8 では変形する血球向けの immersed boundary モデルが追加された — [OpenLB News](https://www.openlb.net/news/)
  - ユーザー事例: Bouzidi でエラーが出て bounce-back に切り替えた利用者がいる（2018） — [OpenLB forum](https://www.openlb.net/forum/topic/simulating-channel-flow-using-stl-file-is-not-working/)
- **Palabos**
  - `src/offLattice/` に次のモデルがある: `guoOffLatticeModel3D`、`bouzidiOffLatticeModel3D`、`filippovaHaenelOffLatticeModel3D`、`meiLuoShyyOffLatticeModel3D`、`generalizedOffLatticeModel3D`、`guoAdvDiffOffLatticeModel3D`、`immersedWalls3D` — [src/offLattice](https://gitlab.com/unigespc/palabos/-/tree/4127697e90169bbef982295f1d1c933cf6e90caa/src/offLattice)
  - aneurysm.cpp の流れ:
    1. `VoxelizedDomain3D` でボクセル化する（`flowType = voxelFlag::inside`）
    2. `generateMultiBlockLattice` で疎なブロックを確保する
    3. `GuoOffLatticeModel3D` と `OffLatticeBoundaryCondition3D` で STL 表面に off-lattice 境界を付ける
    
    同じ形状の bounce-back 版 `aneurysm_bounceback.cpp` もある — [aneurysm/README.md](https://gitlab.com/unigespc/palabos/-/blob/4127697e90169bbef982295f1d1c933cf6e90caa/examples/showCases/aneurysm/README.md)
  - 外部流の例は `voxelFlag::outside` を使う。物体内部は `NoDynamics` になる — [externalFlowAroundObstacle.cpp L371-439](https://gitlab.com/unigespc/palabos/-/blob/4127697e90169bbef982295f1d1c933cf6e90caa/examples/showCases/externalFlowAroundObstacle/externalFlowAroundObstacle.cpp)
- **waLBerla / lbmpy**
  - lbmpy の生成スクリプトは `from lbmpy.boundaries import NoSlip, FreeSlip, UBB, ExtrapolationOutflow, NoSlipLinearBouzidi, QuadraticBounceBack` を import し、メッシュ物体に `QuadraticBounceBack` を使う境界（`ObjNoSlipQBB`）を生成している — [04_LBComplexGeometry.py](https://github.com/lssfau/walberla/blob/8cd4b72009cce66a6910a27b0213b597e08522d0/apps/tutorials/codegen/04_LBComplexGeometry.py)
  - 壁距離 q は `mesh::MeshBodyWallDistance<Mesh_T> meshWallDistanceCallback(distanceOctree)` でメッシュから計算し、生成された `BoundaryCollection_T` に渡す — [codegen/04 L499-515](https://github.com/lssfau/walberla/blob/8cd4b72009cce66a6910a27b0213b597e08522d0/apps/tutorials/codegen/04_LBComplexGeometry.cpp)
  - ボクセル化は `DistanceOctree`（符号付き距離）と `ComplexGeometryStructuredBlockforestCreator(aabb, dx, makeExcludeMeshInterior(distanceOctree, dx))` で行う。完全に物体内部のブロックは確保しない — [Tutorial LBM 4](https://walberla.net/doxygen/tutorial_lbm04.html)
  - 非 codegen 版のチュートリアル（lbm/04）は、メッシュ表面に NoSlip を使う。チュートリアル本文に曲面境界の説明はない — [Tutorial LBM 4](https://walberla.net/doxygen/tutorial_lbm04.html)
- **TCLB**
  - `side="surface"` は「fills elements touching the geometry (on both sides) and calculates the cuts for Interpolated-BounceBack-type conditions」 — [TCLB docs Geometry Primitive](https://docs.tclb.io/xml-reference/Geometry-Primitive/)
  - `wave_qibb.xml` は同じ STL を 2 回使う。1 回目は `<QIBB><STL ... side="surface"/></QIBB>` で交点を計算する。2 回目は `<Wall mask="ALL"><STL ... side="out"/></Wall>` で固体内部を埋める — [example/flow/3d/wave_qibb.xml](https://github.com/CFD-GO/TCLB/blob/ded67cd768cf7e727bd078af139e3ec7895076e5/example/flow/3d/wave_qibb.xml)
  - 一部のモデルの文書は IBB 系の境界（「Interpolated Anti Bounce Back (2nd order convergence)」、`HydroIBB`）を挙げている。関連論文として Gruszczyński & Łaniewski-Wołłk (2022, IJHMT) がある — [d3q27q7_cm_cht docs](https://github.com/CFD-GO/TCLB_docs/blob/master/docs/models/heat/d3q27q7_cm_cht/d3q27q7_cm_cht_OutFlowNeumann_AVG_IBB.md)、[Publications.md](https://github.com/CFD-GO/TCLB_docs/blob/master/docs/General-Info/Publications.md)

### Inferences
- LatticeBoltzmann.jl の「STL の曲面壁に interpolated bounce-back」は 4 者いずれにも機能として存在し、差別化の要素にはならない。差が出るのは使い方の側である。
  - OpenLB は material 番号と STL indicator を渡すだけで済む。
  - TCLB は STL を 2 回書き、2 回目の `side=` を正しく選ぶ必要がある。
  - waLBerla はコード生成と距離コールバックの配線が要る。
- TCLB で QIBB が使えるかどうかはモデル（node type の定義）次第なので、どのモデルでも使えるわけではない（推論）。

### Gaps
- Palabos の Bouzidi/Filippova–Hänel モデルを STL ケースで使う公式の showcase は確認していない（aneurysm は Guo）。
- 各枠組みの補間境界の精度比較（2 次収束の検証）は今回の範囲外。

---

## 4. 物理単位（unit converter）とジオメトリ単位の関係

### Takeaway
- OpenLB: 専用の `UnitConverter` 系クラスを持ち、STL の単位は `stlSize`（`STL_SCALING`）でメートルに揃える。
- Palabos: example 内で dx・dt を手計算する。XML のコメントには「All fluid properties are given in physical units」とある。
- TCLB: XML の `<Units>` で gauge（物理量と格子量の対応）を与え、STL には `scale="1mm"` のように単位を付ける。
- waLBerla: 統一された converter クラスはチュートリアルで使われておらず、`dx_SI` などから手計算している。

### Cited Findings
- **OpenLB**
  - 1.9 の Case API では `setUnitConverter(physDeltaX, physDeltaT, charPhysLength, charPhysVelocity, physViscosity, physDensity)` を呼ぶ。コメントには「[m]」「[s]」「[m^2/s]」「[kg/m^3]」と単位が書かれている — [aorta3d.cpp L128-135](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/examples/turbulence/aorta3d/aorta3d.cpp)
  - 従来の API には `UnitConverterFromRelaxationTimeAndLatticeVelocity`、`UnitConverterFromResolutionAndLatticeVelocity`、`UnitConverterFromResolutionAndRelaxationTime` がある — [11_step_by_step.qmd](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/doc/content/11_step_by_step.qmd)
  - `getLatticeTime(physT)`、`getLatticeVelocity(u)`、`getLatticeRelaxationFrequency()` で変換する。`converter.print()` と `write("aorta3d")` で単位系をログに出す — [aorta3d.cpp](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/examples/turbulence/aorta3d/aorta3d.cpp)
  - 1.9 で「SI-unit setters for moments」が追加された — [OpenLB News](https://www.openlb.net/news/)
  - STL の単位は `STLreader` の `stlSize`（mm なら 0.001）、または `STL_SCALING` パラメータでメートルにする — [03_geometry.qmd](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/doc/content/03_geometry.qmd)、[aorta3d.cpp L74-75](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/examples/turbulence/aorta3d/aorta3d.cpp)
- **Palabos**
  - aneurysm では `T dx = boundary.getDx();`、`T dt = nuLB_ / kinematicViscosity * dx * dx;`、`T uAveLB = averageInletVelocity * dt / dx;` と計算する。圧力も式で物理単位に戻す — [aneurysm.cpp](https://gitlab.com/unigespc/palabos/-/blob/4127697e90169bbef982295f1d1c933cf6e90caa/examples/showCases/aneurysm/aneurysm.cpp)
  - 解像度は `referenceDirection` と `referenceResolution` で指定する。開口部を基準にする方向の格子点数で dx が決まる — [param.xml](https://gitlab.com/unigespc/palabos/-/blob/4127697e90169bbef982295f1d1c933cf6e90caa/examples/showCases/aneurysm/param.xml)
  - 外部流の例では、STL を `triangleSet.scale(1.0 / param.dx)` で格子単位に変換し（コメントは「In lattice units from now on...」）、平行移動もする — [externalFlowAroundObstacle.cpp L340-342](https://gitlab.com/unigespc/palabos/-/blob/4127697e90169bbef982295f1d1c933cf6e90caa/examples/showCases/externalFlowAroundObstacle/externalFlowAroundObstacle.cpp)
- **waLBerla**
  - codegen/04 では次のように手で計算している: `dx_SI` をパラメータから読む → `C_l = dx_SI` → `dx_LB = dx_SI/C_l` → `dt_SI = (velocity_LB / velocity_SI) * dx_SI`
  
    メッシュは AABB の y 方向の大きさで正規化し、さらに `Href_SI/C_l` 倍して格子単位にする — [codegen/04 L331-393](https://github.com/lssfau/walberla/blob/8cd4b72009cce66a6910a27b0213b597e08522d0/apps/tutorials/codegen/04_LBComplexGeometry.cpp)
  - 非 codegen 版のチュートリアルは `omega 1.8`、`dx 3`、`domainScaling` などを格子単位やメッシュ単位のまま `.prm` に書く — [04_LBComplexGeometry.prm](https://github.com/lssfau/walberla/blob/8cd4b72009cce66a6910a27b0213b597e08522d0/apps/tutorials/lbm/04_LBComplexGeometry.prm)
- **TCLB**
  - `ahmed.xml` には `<Units><Param name="size" value="1m" gauge="70"/><Param name="nu" value="1.4e-5m2/s" gauge="0.0001"/></Units>` とある。1 m を 70 格子、物理粘性を格子粘性 0.0001 に対応させるという指定。`<Geometry nx="6m" ...>` のようにドメインも単位付きで書け、STL は `scale="1mm"` で単位を与える — [ahmed.xml](https://github.com/CFD-GO/TCLB/blob/ded67cd768cf7e727bd078af139e3ec7895076e5/example/flow/3d/ahmed.xml)、[units.md](https://github.com/CFD-GO/TCLB_docs/blob/master/docs/XML-Reference/units.md)
  - VTK 出力は `units.alt("m")` などで dx・dt・dm・dT を求め、物理単位で書く — [src/vtkLattice.cpp L21, L120-123](https://github.com/CFD-GO/TCLB/blob/ded67cd768cf7e727bd078af139e3ec7895076e5/src/vtkLattice.cpp)

### Inferences
- OpenLB と TCLB では「STL は mm、シミュレーションは SI」という変換が宣言的に書ける。LatticeBoltzmann.jl の `Grid(geom; spacing=h)` で物理の h を与える設計と近い。
- Palabos と waLBerla は、STL を格子単位へ明示的にスケールしてから扱う方式が中心。

### Gaps
- lbmpy/waLBerla に汎用の unit converter クラスがあるかどうかは、確認できなかった（チュートリアルでは使っていない）。
- Palabos に OpenLB の `UnitConverter` に相当する共通クラスがあるかは、未確認（showcase では使っていない）。

---

## 5. 出力（VTK/ParaView）と CAD の物理座標の保持

### Takeaway
4 者とも VTK 系の出力を持ち、ParaView で見られる。
- OpenLB: VTI の `Origin` に物理座標の原点（`originPhysR`）を書くので、メートルにスケールした STL の座標系と一致する。
- Palabos: `VtkImageOutput3D(fname, dx, location)` に `boundary.getPhysicalLocation()` を渡せば物理座標で出る。
- TCLB: `Spacing` は物理単位になるが、原点はドメインの端（格子オフセット）で、STL は `x=`/`y=`/`z=` で配置する。
- waLBerla: チュートリアルではメッシュを格子単位にスケールしてから使うので、CAD の座標は保持されないと考えられる（推論）。

### Cited Findings
- **OpenLB**
  - `SuperVTMwriter3D` は cuboid ごとに `.vti` を書き、それを `.vtm` にまとめる — [07_input_output.qmd](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/doc/content/07_input_output.qmd)
  - VTI の原点は `Vector<T,3> vtiOrigin = originPhysR;` で決まる（セル中心か節点かに応じて 0.5·delta ずらす） — [superVtmWriter3D.hh L152-162](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/src/io/superVtmWriter3D.hh)
  - aorta3d は `SuperVtuSurfaceWriter<T> vtuWriter("surface", ..., *stlI)` で STL 表面上の値も書く — [aorta3d.cpp](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/examples/turbulence/aorta3d/aorta3d.cpp)
- **Palabos**
  - `VtkImageOutput3D(std::string fName, double deltaX_, Array<double,3> offset)` というコンストラクタがある — [src/io/vtkDataOutput.h L177-178](https://gitlab.com/unigespc/palabos/-/blob/4127697e90169bbef982295f1d1c933cf6e90caa/src/io/vtkDataOutput.h)
  - aneurysm では `Array<T,3> location(boundary.getPhysicalLocation());` を取り、`VtkImageOutput3D<T> vtkOut(fname, dx, location);` に渡す。プローブ位置も `(physicalPositions[i] - location) / dx` で格子座標に変換する — [aneurysm.cpp L141-183, L275](https://gitlab.com/unigespc/palabos/-/blob/4127697e90169bbef982295f1d1c933cf6e90caa/examples/showCases/aneurysm/aneurysm.cpp)
  - 表面の圧力と WSS は `writeSurfaceVTK` で `surface_<level>.vtk` に書く — [aneurysm.cpp](https://gitlab.com/unigespc/palabos/-/blob/4127697e90169bbef982295f1d1c933cf6e90caa/examples/showCases/aneurysm/aneurysm.cpp)
  - 外部流の例は `VtkImageOutput3D<T> vtkOut(..., param.dx)` で、offset を渡していない — [externalFlowAroundObstacle.cpp L291](https://gitlab.com/unigespc/palabos/-/blob/4127697e90169bbef982295f1d1c933cf6e90caa/examples/showCases/externalFlowAroundObstacle/externalFlowAroundObstacle.cpp)
- **waLBerla**
  - 流体場は `vtk::createVTKOutput_BlockData` と `field::VTKWriter`（velocity、density）で出力する。メッシュと境界 UID は `mesh::VTKMeshWriter`（`BoundaryUIDFaceDataSource`、`ColorFaceDataSource`）で別に出力する — [codegen/04](https://github.com/lssfau/walberla/blob/8cd4b72009cce66a6910a27b0213b597e08522d0/apps/tutorials/codegen/04_LBComplexGeometry.cpp)
  - メッシュは `mesh::scale(*mesh, mesh_scaling_factor)` で格子単位にし、ドメインの AABB もこのスケール後のメッシュから作る — [codegen/04 L389-405](https://github.com/lssfau/walberla/blob/8cd4b72009cce66a6910a27b0213b597e08522d0/apps/tutorials/codegen/04_LBComplexGeometry.cpp)
- **TCLB**
  - VTI ヘッダーには `Origin` と `Spacing` を書く。`spacing = 1/units.alt("m")`、原点は `lattice->px*spacing` など — [src/vtkLattice.cpp L21-22](https://github.com/CFD-GO/TCLB/blob/ded67cd768cf7e727bd078af139e3ec7895076e5/src/vtkLattice.cpp)、[src/vtkOutput.cpp L98-106](https://github.com/CFD-GO/TCLB/blob/ded67cd768cf7e727bd078af139e3ec7895076e5/src/vtkOutput.cpp)
  - STL は `x="1m" y="5cm" z="0.5m"` と `Xrot="-90d"` で配置する（ahmed.xml） — [ahmed.xml](https://github.com/CFD-GO/TCLB/blob/ded67cd768cf7e727bd078af139e3ec7895076e5/example/flow/3d/ahmed.xml)

### Inferences
- 「CAD の座標系のまま結果を重ねられる」性質は、OpenLB が最も素直（STL 座標 × スケール = 物理座標 = VTI 座標）。Palabos も aneurysm の書き方なら同等。
- TCLB は回転とオフセットで STL をドメイン内に置く設計なので、結果を CAD 座標に戻すには逆変換が要る。
- waLBerla のチュートリアル式では、CAD の座標系は失われる。
- LatticeBoltzmann.jl の `write_vti`（物理座標）は OpenLB と同じ水準で、TCLB や waLBerla より CAD との往復が容易。

### Gaps
- TCLB の `lattice->px` が利用者から設定できるか（Geometry の原点を CAD 座標に合わせられるか）は確認していない。
- waLBerla の VTK 出力に物理的な原点や dx を与えるオプションがあるかは確認していない。

---

## 6. 「STL → 流れ」に最も近い公式 tutorial/example の手順

### Takeaway
- OpenLB: `turbulence/aorta3d`（STL、Bouzidi、入口 1・出口 2、約 400 行）と `laminar/cylinder3d`（FreeCAD → STL）。
- Palabos: `showCases/aneurysm`（open STL の穴で開口部を決め、XML で設定、Guo off-lattice、約 580 行 + XML）。
- waLBerla: Tutorial LBM 4 と codegen/04（OBJ メッシュ、外部流、約 300〜600 行）。
- TCLB: `example/flow/3d/ahmed.xml`（STL 外部流、XML 約 25 行）。

### Cited Findings
- **OpenLB aorta3d**（1.9 では `examples/turbulence/aorta3d` に置かれている。古い版では laminar/turbulence 以下だった）
  - 手順:
    1. `main` でパラメータを設定する: `STL_PATH`="aorta3d.stl"、`STL_SCALING`=0.001、`RESOLUTION`=40、`PHYS_CHAR_LENGTH`=0.02246 m、`PHYS_CHAR_VELOCITY`=0.45、`BOUZIDI_ENABLED`=true など
    2. `Mesh::fromSTL`
    3. `prepareGeometry`（material 0→2→1、入口・出口の円盤で 3/4/5）
    4. `prepareLattice`（Bouzidi または BounceBack、InterpolatedPressure）
    5. `setBoundaryValues`（`SinusStartScale` と `CirclePoiseuille3D` で入口を立ち上げ、`setBouzidiVelocity`）
    6. `getResults`（VTM と表面 VTU）
    
    全体で 409 行 — [aorta3d.cpp](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/examples/turbulence/aorta3d/aorta3d.cpp)
  - 冒頭のコメント: 「With Bouzidi boundary conditions the curved boundary is ... [initialized fully automatically]」 — [aorta3d.cpp L28](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/examples/turbulence/aorta3d/aorta3d.cpp)
  - cylinder3d の手順:
    1. ミリメートル単位の STL を `STLreader(..., physDeltaX, 0.001)` で読む
    2. `IndicatorLayer3D` で 1 層膨らませて wall を 2 にする
    3. STL 内部を流体 1 にする
    4. 入口 3 と出口 4 を設定する（コードは `case.h`）
    5. 円柱 5 に `setBouzidiBoundary`、チャネル壁には BounceBack を使う
    
    cylinder3d.cpp 83 行 + case.h 369 行 — [cylinder3d.qmd](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/examples/laminar/cylinder3d/cylinder3d.qmd)、[case.h](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/examples/laminar/cylinder3d/case.h)
  - pipeWithValve3d は「a template for simulations on imported surface geometries, for instance from CAD or measurements」と説明され、初心者向けとされている（`recommended-for-beginners: [stl]`） — [pipeWithValve3d.qmd](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/examples/forBeginners/pipeWithValve3d/pipeWithValve3d.qmd)
- **Palabos aneurysm**
  - 手順:
    1. `tar -xzvf aneurysm.stl.tgz` で STL を展開する
    2. `param.xml` を編集する（mesh、openings の sortDirection/type、流体物性、解像度、`nuLB`）
    3. `TriangleSet` → `DEFscaledMesh` → `TriangleBoundary3D` → `VoxelizedDomain3D` → 疎格子を生成
    4. `setOpenings` で入口・出口のプロファイルを付ける
    5. `GuoOffLatticeModel3D` を付ける
    6. `ValueTracer` で定常収束を判定し、`refine()` で解像度を 2 倍にして続行する
    7. VTK と表面 VTK を出力する
    — [aneurysm/README.md](https://gitlab.com/unigespc/palabos/-/blob/4127697e90169bbef982295f1d1c933cf6e90caa/examples/showCases/aneurysm/README.md)、[aneurysm.cpp](https://gitlab.com/unigespc/palabos/-/blob/4127697e90169bbef982295f1d1c933cf6e90caa/examples/showCases/aneurysm/aneurysm.cpp)
  - README によると、プローブ点で値を測る方式は「a bit of an uncommon way ... but is mandatory in Palabos, because of the parallel nature of the library」 — [aneurysm/README.md](https://gitlab.com/unigespc/palabos/-/blob/4127697e90169bbef982295f1d1c933cf6e90caa/examples/showCases/aneurysm/README.md)
- **waLBerla Tutorial LBM 4 / codegen 04**
  - 手順:
    1. `.prm` の `DomainSetup` に `meshFile`、`dx`、`domainScaling`、`cellsPerBlock`、`periodic` を書く
    2. ルートプロセスで読み込み、ブロードキャストする
    3. 面に色を付ける
    4. `DistanceOctree` を作る
    5. AABB をスケールし、物体を中央に置いてから流入側にずらす
    6. `ComplexGeometryStructuredBlockforestCreator` を作る
    7. 境界を設定する（外周は `Border`、メッシュは色写像）
    8. D3Q27 SRT（lbm 版）または生成されたカーネル（lbmpy 版は D3Q27 cumulant）で計算する
    9. VTK を出力する
    — [Tutorial LBM 4](https://walberla.net/doxygen/tutorial_lbm04.html)、[04_LBComplexGeometry.prm](https://github.com/lssfau/walberla/blob/8cd4b72009cce66a6910a27b0213b597e08522d0/apps/tutorials/lbm/04_LBComplexGeometry.prm)、[04_LBComplexGeometry.py](https://github.com/lssfau/walberla/blob/8cd4b72009cce66a6910a27b0213b597e08522d0/apps/tutorials/codegen/04_LBComplexGeometry.py)
- **TCLB ahmed / wave_qibb**
  - 手順:
    1. モデルをビルドする（例: d3q27 系。`make <model>`）
    2. XML を書く: `<Units>`、`<Geometry>` 内のブラシと `<STL>`、`<Model>` のパラメータ、`<VTK>`、`<Solve>`
    3. `CLB/<model>/main case.xml` で実行する
    — [ahmed.xml](https://github.com/CFD-GO/TCLB/blob/ded67cd768cf7e727bd078af139e3ec7895076e5/example/flow/3d/ahmed.xml)、[TCLB README](https://github.com/CFD-GO/TCLB)
  - 曲面壁を補間型にする例は `wave_qibb.xml`（§3） — [wave_qibb.xml](https://github.com/CFD-GO/TCLB/blob/ded67cd768cf7e727bd078af139e3ec7895076e5/example/flow/3d/wave_qibb.xml)

### Inferences
- 「内部流で、入口・出口が CAD の別面として存在する」という LatticeBoltzmann.jl の想定に近いのは、OpenLB aorta3d と Palabos aneurysm。どちらも開口部の識別を CAD 側の名前に頼らない（座標のハードコード、または穴の並び順）。
- waLBerla と TCLB の代表例は外部流（物体のまわり）で、入口・出口はドメインの外周面に置く。

### Gaps
- 各 example の実行時間や必要メモリは測定していない。
- TCLB で「内部流の STL（血管など）の開口部を入口にする」公式例は見つけていない。

---

## 7. 成熟度（最新リリース、ライセンス、ドキュメント、学習コスト）

### Takeaway
- **OpenLB**: 1.9（2025-12）が最新の正式リリースで、ライセンスは GPLv2。example とユーザーガイドが最も整っている。
- **Palabos**: 最後のタグは v2.3.0（2021-06）だが master は 2026 年も更新されている。ライセンスは AGPLv3。
- **waLBerla**: 7.4（2026-10-27）。ライセンスは GPLv3。lbmpy は 2.1.1（2026-09-30）で GPL-3.0-or-later。
- **TCLB**: 最後のタグは v6.7（2023-10）、develop は 2026-03 まで更新されている。ライセンスは GPLv3（商用ライセンスも別途ある）。

学習コストを枠組み間で比較した信頼できる資料は見つからなかった。

### Cited Findings
- **OpenLB**
  - 1.9.0 は 2025-12-19 に発表され、Zenodo の記録は 2025-12-18。新機能は example の case style 化、AMD GPU（HIP/ROCm）、cell-centered grid refinement など。1.8（2025-04-24、1.8.1）は FSI、グリッド細分化、40 以上の新 example — [OpenLB News](https://www.openlb.net/news/)、[Zenodo 17899765](https://zenodo.org/records/17899765)、[Wikipedia](https://en.wikipedia.org/wiki/OpenLB)
  - 2026 年のニュースは、SYCL バックエンドによる Intel GPU の予備的サポート（2026-03-02、Aurora の 1,000 ノードで 21,120 GLUPs）と、Spring School 2026（リバプール、3 月）。1.10 などの新しい番号付きリリースは見つからなかった。リポジトリ HEAD（2026-12-07）の `VERSION` も `1.9r0` — [OpenLB News](https://www.openlb.net/news/)、[VERSION](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/VERSION)
  - ニュースページに「12 月 8 日: 第 3 回 OpenLB hackathon でユーザーガイドを改訂し、500 ページ以上増えた」という記事がある。年はページ要約からは判別できず、2025 年か 2026 年かは曖昧 — [OpenLB News](https://www.openlb.net/news/)
  - ライセンス: リポジトリの `LICENSE` は GNU GPL Version 2 — [LICENSE](https://gitlab.com/openlb/release/-/blob/11b5b76e8c756623efbb815f796849f0f734ab60/LICENSE)
  - ドキュメント: Quarto 形式のユーザーガイド（`doc/content/*.qmd`）があり、各 example にも `.qmd` 解説が付く（例: `documentation-state: updated`）。arXiv 版のユーザーガイドは 1.6 対応 — [doc/content](https://gitlab.com/openlb/release/-/tree/11b5b76e8c756623efbb815f796849f0f734ab60/doc/content)、[arXiv 2307.11752](https://arxiv.org/abs/2307.11752)
  - 学習コストに関する事例: フォーラムでは、古い版（1.2/1.3）のコードを改変した利用者が詰まり、ユーザーガイドや Spring School（有料）を案内されている（2024） — [OpenLB forum](https://www.openlb.net/forum/topic/importing-stl-files/)
- **Palabos**
  - タグは v2.3.0（2021-06-05）、v2.2.1（2020-07-07）、v2.2.0、v2.1r0（2019-10-09）。CHANGELOG の最上段は `[unreleased]` — [Palabos tags](https://gitlab.com/unigespc/palabos/-/tags)、[CHANGELOG.md](https://gitlab.com/unigespc/palabos/-/blob/4127697e90169bbef982295f1d1c933cf6e90caa/CHANGELOG.md)
  - master の最新コミットは 2026-04-03（「Merge branch 'weno3_new'」） — [Palabos repo](https://gitlab.com/unigespc/palabos/-/tree/4127697e90169bbef982295f1d1c933cf6e90caa)
  - ライセンスは AGPLv3 以降。2019 年 10 月からジュネーブ大学がメンテナンスしている（ソースのヘッダーによる） — [aneurysm.cpp ヘッダー](https://gitlab.com/unigespc/palabos/-/blob/4127697e90169bbef982295f1d1c933cf6e90caa/examples/showCases/aneurysm/aneurysm.cpp)
  - 2026-03 に、C++ 標準並列を使った Palabos のマルチ GPU 化に関するデータセットが公開された — [Mendeley Data](https://data.mendeley.com/datasets/cx7j83pr69)
  - palabos.unige.ch は WebFetch に 403 を返したため、公式サイトのドキュメントは直接確認できなかった。
- **waLBerla / lbmpy**
  - CHANGELOG のリリースは 7.4（2026-10-27）、7.3（2026-07-21）、7.2（2025-08-07）、7.1（2025-04-11）、6.1（2022-07-25）。7.5 は準備中で、`#include "walberla/core/all.h"` への変更など破壊的な構造変更を含む（HEAD は既にこの形） — [CHANGELOG.md](https://github.com/lssfau/walberla/blob/8cd4b72009cce66a6910a27b0213b597e08522d0/CHANGELOG.md)
  - ライセンスは GPLv3 — [README.md](https://github.com/lssfau/walberla/blob/8cd4b72009cce66a6910a27b0213b597e08522d0/README.md)
  - lbmpy は 2.1.1（2026-09-30）で、2.0 は 2026-07-02。ライセンスは GPL-3.0-or-later — [PyPI lbmpy](https://pypi.org/project/lbmpy/)
  - ドキュメントは Doxygen ベースのチュートリアル。Tutorial LBM 4 は抽出時にコード片が欠けて見え、説明は散文が中心 — [Tutorial LBM 4](https://walberla.net/doxygen/tutorial_lbm04.html)
  - waLBerla の論文は「C++(14) with Python extensions for enhanced usability」と記述している — [arXiv 1909.13772](https://arxiv.org/abs/1909.13772)
- **TCLB**
  - タグは v6.6.0、v6.6.1、v6.7（v6.7 のコミット日は 2023-10-12）。GitHub Releases は空。README は `master` を「Stable release」、`develop` を「Current release」と呼ぶ。develop の最新コミットは 2026-03-12、master は 2025-11-27 — [TCLB GitHub](https://github.com/CFD-GO/TCLB)、[tags](https://github.com/CFD-GO/TCLB/tags)
  - ライセンスは GPLv3 で、商用ライセンスは主著者に問い合わせ。バックエンドは CUDA、CPU、HIP（MPI 併用）。GitHub のスター数は 209（取得時点） — [TCLB GitHub](https://github.com/CFD-GO/TCLB)
  - ドキュメントは docs.tclb.io で、ソースは TCLB_docs（最終更新 2023-03-07）。XML リファレンスは属性表が空の項目が多い（Box、Sphere、Pipe、Units、Node Type Brush など） — [TCLB_docs](https://github.com/CFD-GO/TCLB_docs)、[Geometry-Primitive](https://docs.tclb.io/xml-reference/Geometry-Primitive/)
- **横断的なレビュー**
  - Smith, Michalski, Carette, Keshavarz-Motamed「State of the Practice for Lattice Boltzmann Method Software」（Archives of Computational Methods in Engineering 31(1), 2024）。24 個の LBM パッケージを、108 項目の測定テンプレートと開発者インタビューで評価し、AHP で順位付けしている。弱点として CI、API ドキュメント、スタイルガイドの徹底を挙げる — [McMaster experts](https://experts.mcmaster.ca/display/publication3276886)、[Springer PDF](https://link.springer.com/content/pdf/10.1007/s11831-023-09981-2.pdf?pdf=button)
  - 同グループの ICCS 2022 論文の候補リストには OpenLB、Palabos、TCLB、waLBerla が含まれる — [ICCS 2022 paper](https://www.iccs-meeting.org/archive/iccs2022/papers/133530523.pdf)

### Inferences
- 「STL から流れまで」の文書化とサンプルの充実度は、OpenLB が最も高い。FreeCAD モデルの同梱、example ごとの解説、初心者向けタグがある。ただし API の世代交代（`STLreader` を直接使う旧 API と、1.9 の `Case` / `Mesh::fromSTL` API）が混在しており、古い情報で詰まる利用者がいる。
- Palabos は活発に開発されているが、正式リリースが 2021 年で止まっている。利用者は master を追う必要があると思われる。
- waLBerla+lbmpy は HPC とコード生成が強みで、STL ケースの準備には OpenMesh のビルド、Python によるコード生成、C++ の配線が要るため、敷居は高いと考えられる。
- TCLB は XML だけでケースを書けて最も簡潔だが、XML リファレンスの記述が薄く、新しいモデルや境界を追加するには R テンプレートの理解が必要。

### Gaps
- Smith et al. (2024) の枠組みごとの順位や、usability・installability の個別スコアは、本文を読めなかったため不明（Springer は認証にリダイレクトされた）。
- 4 者の学習コストを直接比較した利用者報告やアンケートは見つからなかった。
- Palabos 公式サイトのドキュメント（user guide）の現状は、403 のため未確認。
