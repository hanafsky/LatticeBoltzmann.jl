# Julia 側の CAD → 流れ計算ワークフローと LatticeBoltzmann.jl のベースライン

調査日: 2026-12-14。LatticeBoltzmann.jl の内容はリポジトリのコミット `cde155c`（2026-12-14、v0.2.0）で読んだ。公開ドキュメントのうち WebFetch で公開を確かめたのは `tutorials/cad_to_flow/` だけで、ほかのページは同じコミットの `docs/src/` のソースで読んだ。以下の出典 URL は公開 URL で示す。

---

## Q1. LatticeBoltzmann.jl のほかに、CAD → LBM の経路を持つ Julia パッケージはあるか。WaterLily.jl の同等ワークフローはコードでどう書くか

### Takeaway
2026-12 時点で、Julia General レジストリに登録されている LBM パッケージで STL/CAD を読み込めるものは見つからなかった。LatticeBoltzmann.jl 自体も未登録である。GitHub で見つかったのは、未登録・実験的な OPEN_Ludwig だけで、単一 STL を読む外部空力向けの実装である。Julia で CAD → 流れ計算の主な比較相手は WaterLily.jl で、LBM ではなく BDIM による埋め込み境界法を使う。2026-03 以降は登録済みの姉妹パッケージ WaterLilyMeshBodies.jl で STL を読み込める。ただし WaterLily には、名前付き境界パッチ（inlet/outlet）の概念がない。

### Cited Findings

#### Julia の LBM パッケージとレジストリ状況
- General レジストリの `Registry.toml`（2026-12-14 取得）を "boltzmann/lbm/lattice/swalbe" で検索した。LBM の流体ソルバーとして該当したのは `Swalbe`（薄膜・液滴向け LBM）だけだった。`Boltzmann`（dfdx/Boltzmann.jl）は制限ボルツマンマシンで、LBM とは関係ない。LatticeBoltzmann.jl の UUID `e4dc6e6b-…` はレジストリになく、未登録である — [General Registry.toml](https://github.com/JuliaRegistries/General/blob/master/Registry.toml); [Boltzmann Package.toml](https://github.com/JuliaRegistries/General/blob/master/B/Boltzmann/Package.toml)
- Swalbe.jl は「Thin Liquid Films and Droplets」向けの LBM ソルバーで、STL 入力への言及はない — [comphy-lab/Swalbe.jl](https://github.com/comphy-lab/Swalbe.jl)
- LatBo.jl（UCL）と lbxflow は汎用・旧来の Julia LBM 実装で、STL 入力への言及は見当たらない — [UCL/LatBo.jl](https://github.com/UCL/LatBo.jl); [grasingerm/lbxflow](https://github.com/grasingerm/lbxflow)
- OPEN_Ludwig（GitHub `McBorisson/CFD-LBM-OpenLUDWIG`）について
  - README の自己申告では、D3Q27、cumulant、WALE、多段格子細分化、Bouzidi 補間バウンスバック、CUDA を備える。ケースは `config.yaml` と `geometry.stl` の 1 ファイルずつで構成する。
  - `stl_scale`（例: mm→m は 0.001）、迎角 `alpha`、横滑り角 `beta`、`surface_resolution`（代表長さあたりのセル数）を指定する。物性値と流速は SI 単位で与える。
  - STL は「watertight preferred, but solver will run anyway」、原点は自動でセンタリングされ、流れは +X 方向が前提である。
  - 出力は VTK とブラウザ用ビューア。ライセンスは AGPL-3.0、スター数 0。README のクローン先 `flt-acdesign/OPEN_Ludwig` は 404 を返し、リポジトリの `pushed_at`（2026-02-09）が `created_at`（2026-03-26）より前で、来歴がはっきりしない。
  - "Comparison with State-of-the-Art" の表は作者の自己評価で、検証されていない — [CFD-LBM-OpenLUDWIG README](https://github.com/McBorisson/CFD-LBM-OpenLUDWIG)

#### WaterLily.jl（埋め込み境界法、LBM ではない）
- 最新リリースは v1.12.0（2026-11-26）— [WaterLily.jl releases](https://github.com/WaterLily-jl/WaterLily.jl/releases)
- 固体境界は Boundary Data Immersion Method（BDIM）で表現する。機能・検証の論文は Weymouth & Font, Computer Physics Communications 2025, doi:10.1016/j.cpc.2025.109748 — [WaterLily.jl README](https://github.com/WaterLily-jl/WaterLily.jl)
- 形状は符号付き距離関数（SDF）`sdf(x,t)` を `AutoBody(sdf, map)` に渡して定義する。`map(x,t)` で移動・回転を与える。スプラインなどのパラメトリック曲線は ParametricBodies.jl を使う — [WaterLily.jl README](https://github.com/WaterLily-jl/WaterLily.jl); [ThreeD_HoverWriteVTK.jl](https://github.com/WaterLily-jl/WaterLily-Examples/blob/main/examples/ThreeD_HoverWriteVTK.jl)
- 次元と単位
  - `Simulation(dims, uBC, L; ν, body, T, mem, perdir, exitBC, …)` で、格子は単位ボクセル（間隔 1）。代表速度 `U` と代表長さ `L` から `ν = U*L/Re` を決める無次元の設定で、時間は `L/U`、力は `0.5*L*U^2` でスケールする。
  - GPU は `mem=CuArray/ROCArray/MtlArray` で選ぶ（KernelAbstractions.jl）— [WaterLily.jl README](https://github.com/WaterLily-jl/WaterLily.jl)
- 境界条件（`src/WaterLily.jl` の docstring）— [WaterLily.jl src/WaterLily.jl](https://github.com/WaterLily-jl/WaterLily.jl/blob/main/src/WaterLily.jl)
  - `uBC` は「Velocity field applied to boundary and acceleration conditions. Define a `Tuple` for constant BCs, or a `Function` for space and time varying BCs `uBC(i,x,t)`」。時間変化する境界速度を関数で書ける。
  - `perdir` は周期方向を指定し、`exitBC` は「Convective exit boundary condition in the `i=1` direction」。
- 公式例 `TwoD_Channel.jl` は、下壁の no-slip を入れるために `mom_step!` を上書きし、ゴーストセルを補正している。ドメイン境界の一部を壁にするだけでもユーザーが内部関数を差し替える例になっている — [TwoD_Channel.jl](https://github.com/WaterLily-jl/WaterLily-Examples/blob/main/examples/TwoD_Channel.jl)
- メッシュ入力の経緯と WaterLilyMeshBodies.jl
  - WaterLily 本体の PR #267「new `MeshBody` type and `BVH` for fast measures」は 2025-12-17 に作成され、2026-03-30 にマージされずにクローズされた。メンテナは「Moved to WaterLilyMeshBodies.jl」とコメントしている — [PR #267](https://github.com/WaterLily-jl/WaterLily.jl/pull/267)
  - WaterLilyMeshBodies.jl は 2026-03-27 作成、最新タグ v0.2.0、General に登録済み — [WaterLilyMeshBodies.jl](https://github.com/WaterLily-jl/WaterLilyMeshBodies.jl); [General Registry.toml](https://github.com/JuliaRegistries/General/blob/master/Registry.toml)
  - `MeshBody` は STL ファイル、`GeometryBasics.Mesh`、`Ferrite.Grid` から作れる。三角形以外の要素は三角形化される。最近接三角形の探索は ImplicitBVH.jl の BVH で O(log N)、CPU/GPU どちらでも動く。
  - キーワードは `scale`（既定 `1f0`）、`map(x,t)`、`boundary`（既定 `false`、`true` で閉曲面としてフラッドフィルで符号を決める）、`half_thk`（`boundary=false` のときの半厚み、既定 1.866 セル）、`mem`、`primitive`。
  - README には「WaterLily simulations use a unit-voxel grid, so you will need to scale and map your mesh geometry appropriately」とあり、watertight でないメッシュや内向き法線があると `boundary=true` の符号判定が失敗すると警告している。
  - 変形メッシュは `update!`、時系列スナップショットは `MotionInterpolation`、要素ごとの表面力は `SurfaceForces(sim.body)` で扱う — [WaterLilyMeshBodies.jl README](https://github.com/WaterLily-jl/WaterLilyMeshBodies.jl)
- 出力
  - WriteVTK 拡張: `vtkWriter("name"; attrib=Dict(...))` と `save!(wr, sim)` で ParaView 用ファイルを書く。出力するフィールドはユーザー定義の関数を辞書で渡す。
  - Makie 拡張: `viz!`、Meshing 拡張: `isosurface_mesh` で SDF から表面メッシュを作る。
  - JLD2 と ReadVTK はリスタート用の拡張である — [ThreeD_HoverWriteVTK.jl](https://github.com/WaterLily-jl/WaterLily-Examples/blob/main/examples/ThreeD_HoverWriteVTK.jl); [WaterLilyMeshingExt.jl](https://github.com/WaterLily-jl/WaterLily.jl/blob/main/ext/WaterLilyMeshingExt.jl)
- 公式の「複雑形状」例
  - `example/dolphin.jl` は約 15 行で、STL を `MeshBody(...; scale, map=(x,t)->x-x₀, boundary=true)` で読み、`BiotSimulation` に渡し、`viz!` で動画にする。
  - `example/spherical_cow.jl` は約 45 行で、バウンディングボックスから scale と中心を手で計算し、`RigidMap` で回転させる。
  - どちらも外部流れで、名前付き inlet/outlet も力の出力もない — [dolphin.jl](https://github.com/WaterLily-jl/WaterLilyMeshBodies.jl/blob/master/example/dolphin.jl); [spherical_cow.jl](https://github.com/WaterLily-jl/WaterLilyMeshBodies.jl/blob/master/example/spherical_cow.jl)

WaterLily + WaterLilyMeshBodies の最小コード（README から抜粋、原文のまま）:
```julia
using WaterLily, WaterLilyMeshBodies, StaticArrays, CUDA
L = 64; T = Float32
body = MeshBody(joinpath(@__DIR__, "mesh.stl");
    scale = T(L), map = (x,t) -> x .- L, boundary = true, mem = CUDA.CuArray)
sim = Simulation((4L,2L,2L), (1,0,0), L; body, ν=1e-3, T, mem=CUDA.CuArray)
sim_step!(sim, 1.0, remeasure=false)
```
— [WaterLilyMeshBodies.jl README](https://github.com/WaterLily-jl/WaterLilyMeshBodies.jl)

#### 他の Julia CFD（非 LBM）
- XCALibre.jl（有限体積法）
  - 最新 v0.7.0（2026-11-30）— [XCALibre releases](https://github.com/mberto79/XCALibre.jl/releases)
  - 入力は ASCII の UNV メッシュ（2D/3D）と OpenFOAM メッシュ（3D のみ）。出力は VTK または OpenFOAM 形式。GPU は NVIDIA/AMD/Intel に対応する — [XCALibre.jl docs](https://mberto79.github.io/XCALibre.jl/dev/)
  - 境界条件はパッチ名のシンボルで割り当てる（`examples/2D_cylinder.jl`）。`mesh = UNV2D_mesh(file, scale=0.001)` で読み込み、`assign(region=mesh_dev, (U=[Dirichlet(:inlet, velocity), Zerogradient(:outlet), Wall(:cylinder, noSlip), Extrapolated(:top), …], p=[…]))` と書く。物理単位（SI）で与える — [2D_cylinder.jl](https://github.com/mberto79/XCALibre.jl/blob/main/examples/2D_cylinder.jl)
- Trixi.jl（不連続ガレルキン法）— [Trixi P4estMesh docs](https://trixi-framework.org/TrixiDocumentation/stable/meshes/p4est_mesh/)
  - `P4estMesh` は Abaqus `.inp` を読む。HOHQMesh 製のファイルは曲線境界を多項式次数（例 8）で保持する。Gmsh などの標準 Abaqus ファイルは `*NSET` ノードセットを境界とし、`boundary_symbols = [:PhysicalLine1]` に列挙したものだけが境界になる。
  - 境界条件は named tuple で与える。
- Oceananigans.jl: 複雑領域は `ImmersedBoundaryGrid` で表し、下部地形（`GridFittedBottom`）や 3D マスク（`GridFittedBoundary`）を格子に当てはめる — [Oceananigans grids docs](https://clima.github.io/OceananigansDocumentation/dev/grids)

### Inferences
- 「Julia で CAD（または STL）から LBM で流れ計算する」経路として文書が整っているのは、調べた範囲では LatticeBoltzmann.jl だけである。OPEN_Ludwig は単一 STL の外部空力専用で、レジストリにもなく、検証もない。
- WaterLily の設計は外部流れ（物体まわり）に最適化されている。理由は次の 3 点。
  - ドメイン境界は全面に `uBC` を課す。
  - 出口は `exitBC` で i=1 方向にしか置けない。
  - ダクトや分岐管のような「壁に囲まれた内部流れ＋任意位置の inlet/outlet」は、SDF で壁を作り、境界速度をユーザー関数で組み立てる必要がある。チャネル例でさえ内部関数を上書きしている。
- WaterLily の強み
  - `uBC(i,x,t)` で時間変化する境界条件を書ける。
  - 移動体や変形メッシュを扱える（`update!`、`MotionInterpolation`）。
  - `boundary=false` なら watertight でないシェルも受け付ける。
  - 登録済みで CPU/GPU のどちらでも動く。
- WaterLily の弱み
  - CAD 面の名前を流れの境界に対応づける仕組みがない。
  - スケールと配置を単位ボクセル系に手で合わせる必要がある（spherical_cow 例はバウンディングボックスから手計算している）。
- XCALibre と Trixi は「名前付きパッチ → 境界条件」の対応を持つ。ただし体適合メッシュ（UNV/OpenFOAM/Abaqus）が前提なので、CAD からの経路にはメッシャ（Salome、Gmsh、HOHQMesh、snappyHexMesh など）が入る。

### Gaps
- Oceananigans の `GridFittedBoundary` のコンストラクタ仕様と、STL からマスクを作る公式経路は確認できなかった（検索スニペットだけ）。
- OPEN_Ludwig の精度・安定性の主張と、元リポジトリ（`flt-acdesign/OPEN_Ludwig`）の現状は確認できなかった。
- WaterLily の BDIM が曲面壁で何次精度になるかは今回読んでいない。CPC 2025 論文を確認する必要がある。
- GitHub 上の未登録の Julia LBM 実装を網羅的には調べていない（検索 1 回分）。

---

## Q2. CAD から境界パッチに名前を付ける標準的なやり方（OpenFOAM など）と、LatticeBoltzmann.jl の geom.json + 領域ごとの STL との比較

### Takeaway
「境界パッチごとに STL（または multi-solid STL の solid）を分け、その名前をパッチ名にする」という考え方は、OpenFOAM の snappyHexMesh や FreeCAD の CfdOF で一般的であり、LatticeBoltzmann.jl の「領域ごとに 1 ファイル」は慣習に沿っている。違いは 2 点ある。LatticeBoltzmann.jl は全体を 1 回だけテッセレーションして頂点をビット一致で共有させ、ファイル間の watertight を要求する。名前と種別（kind）は STL ではなく JSON の sidecar に書く。そのため、他ツールが面ごとに別々に三角形化した STL は、そのままでは読めない可能性が高い（推論、未検証）。

### Cited Findings
- OpenFOAM の snappyHexMesh（`etc/caseDicts/annotated/snappyHexMeshDict`）
  - 「single region surfaces get patch names according to surface only. Multi-region surfaces get patch name surface "_ "region」とあり、`regions { secondSolid { name mySecondPatch; } }` で領域ごとにパッチ名を上書きできる（「If not provided will be <surface>_<region>」）。
  - 特徴線は `features`（featureEdgeMesh、surfaceFeatureExtract の出力）で指定する — [OpenFOAM-dev annotated snappyHexMeshDict](https://github.com/OpenFOAM/OpenFOAM-dev/blob/master/etc/caseDicts/annotated/snappyHexMeshDict)
- CFD Online の回答
  - multi-solid STL について「.stl files must be separate, you can not have regions of Solid regionname to endsolid regionname」とする書き込みがある。これは上の公式 annotated dict（multi-region surface の扱いを明記）と矛盾する。旧バージョン固有の問題か、誤解の可能性がある — [CFD Online thread](https://cfd-online.com/Forums/openfoam-meshing/224593-multi-region-mesh-stl-files-openfoam-v7.html)
  - 同じスレッド群では、STL 内の領域名は `surfaceCheck` で確認でき、既定のパッチ名は「stl_file_name.solid_name」形式だとされる（コミュニティ情報）— [CFD Online thread](https://cfd-online.com/Forums/openfoam-meshing/224593-multi-region-mesh-stl-files-openfoam-v7.html)
- 一般的な CAD からの手順（フォーラム）: 形状を面に分解して面ごとに名前を付け、別々の STL に書き出す。あるいは ASCII STL を連結して solid 名を付ける。Salome や NETGEN で面ごとに STL を出す方法もある — [CFD Online: create STL files with regions](https://www.cfd-online.com/Forums/openfoam-meshing/184065-creating-stl-files-regions-snappyhexmesh.html); [Onshape forum](https://forum.onshape.com/discussion/16943/how-to-export-stl-files-with-face-patch-names-for-snappyhexmesh-openfoam)
- FreeCAD CfdOF（`CfdOF/Mesh/CfdMeshTools.py`）
  - `writePartFile` は境界条件ごとの面集合（`patch_faces`）を `Part.makeCompound` でまとめる。
  - パッチごとに `writeSurfaceMeshFromShape` で個別に三角形化して `constant/triSurface/<patch_name>.stl` を書き、それを連結して multi-element STL を作る（docstring は「Construct multi-element STL based on mesh part faces」）。
  - FreeCAD の内部単位（mm）は m に換算して書き出す（`scaling_factor`）— [CfdMeshTools.py](https://github.com/jaheyns/CfdOF/blob/master/CfdOF/Mesh/CfdMeshTools.py)
- SimScale
  - 推奨入力はネイティブ CAD/Parasolid/STEP。「Some formats contain only faceted data, for e.g., *.stl files」とあり、ファセットのモデルは 1 つの大きな面になりやすく、「can not be easily accessed to define e.g. boundary conditions on separate faces」。対策は surface angle による分割か、STL を外部で別ファイルに分けて zip でアップロードする方法（各ファイルが solid として取り込まれる）— [SimScale CAD upload docs](https://www.simscale.com/docs/cad-preparation/cad-upload/)
  - フォーラムでは、STL をアップロードすると面が 1 つしか表示されないという報告がある — [SimScale forum](https://www.simscale.com/forum/t/how-to-set-boundary-conditions-for-stl-geometry/88009)
- build123d（`src/build123d/exporters3d.py`）
  - `export_stl(to_export, file_path, tolerance=1e-3, angular_tolerance=0.1, ascii_format=False)` には単位も面名の引数もない。OCCT の `BRepMesh_IncrementalMesh` と `StlAPI_Writer` で 1 ファイルを書く。
  - `export_step`、`export_gltf` などは `unit: Unit = Unit.MM` を取る — [build123d exporters3d.py](https://github.com/gumyr/build123d/blob/main/src/build123d/exporters3d.py)
- Gmsh: 物理グループ（Physical group）に名前を付けて「meaningful groups」を作る。既定では、どれかの物理グループに属する要素だけがメッシュ出力に含まれる。形式によって物理グループの扱いが違う — [Gmsh reference manual](https://gmsh.info/doc/texinfo/gmsh.html)
- LatticeBoltzmann.jl の geom.json の設計（`docs/geom_json.md`）
  - 1 形状 = 1 ディレクトリで、`geom.json` と領域ごとの binary STL（`<name>.stl`）を置く。理由として「build123d cannot write a name for each face into an STL, so each region goes into its own STL file, and the names and kinds are written in `geom.json`」と書かれている。
  - 全領域を合わせて watertight であること（頂点はビット一致で同一視、各辺はちょうど 2 三角形で逆向き、符号付き体積が正）を要求する。境界上の頂点は「the result of a single tessellation」を分配して共有させる。
  - 領域名と種別（`wall`/`inlet`/`outlet`）は別物で、`inlet_a`、`inlet_b` や `cylinder`（kind=wall）のように付けられる。
  - 平面領域には `plane`（点と外向き単位法線）を記録する。
  - 単位は `unit` と `unit_to_m`、テッセレーション公差、CAD 値とメッシュ値の体積・面積を記録する。
  - 将来の種別として `symmetry`、`periodic`、`moving_wall`、`pressure` を想定しており、未知の kind はエラーにする（wall として扱ったりしない）— [docs/geom_json.md](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/docs/geom_json.md)
- `python/lbm_export.py` の設計メモ: 「The whole shape is tessellated only once… Tessellating each region separately would shift the vertices on the region borders and leave gaps」。watertight でなければ何も書かず `NotWatertightError` を投げる。出力は決定的で、タイムスタンプも絶対パスも書かない。依存は PEP 723 のメタデータで固定（build123d 0.14.0、cadquery-ocp-novtk 8.0.1.1.0）— [python/lbm_export.py](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/python/lbm_export.py)

### Inferences
- 「パッチごとに 1 STL（または 1 solid）」は OpenFOAM 系では広く使われる慣習で、LatticeBoltzmann.jl のファイル構成はそれに近い。違いはメタデータを JSON の sidecar に置く点（kind、単位、平面、CAD 体積）で、OpenFOAM ではこれらを辞書（snappyHexMeshDict や境界条件ファイル）側に書く。
- 相互運用性（推論、未検証）
  - CfdOF はパッチごとに個別に三角形化して連結する。Onshape や Salome の面ごと書き出しも同様と考えられる。この場合、パッチ境界の頂点はビット一致しない。
  - snappyHexMesh はこれを許容するが、LatticeBoltzmann.jl の `read_geometry` はファイル間の watertight（頂点のビット一致）を要求するので、他ツールの面ごと STL 群はそのままでは geom.json 形式として読めない可能性が高い。
  - 他ツールの STL は `read_stl` で単一メッシュとして読む道もある（`iswatertight` で確認）。その場合は領域情報がないので、開放境界をインデックス関数で手書きすることになる（Q3 参照）。
- SimScale も「STL は面情報を持たない」という前提で、CAD 形式を推奨するか、STL を分割して取り込む。このことから「CAD カーネル側で面を選び、名前付きで書き出す」LatticeBoltzmann.jl の方式（build123d のセレクタや述語で面を選ぶ）は理にかなっている。ただし、STEP/BREP からの CLI は、バウンディングボックスの各側面（`xmin`/`xmax` など）しか開口に選べない。

### Gaps
- Gmsh の STL 出力で物理グループが solid 名として残るかは確認できなかった。
- CadQuery の STL 出力の詳細は読んでいない。build123d と同じ OCP/OCCT 系なので、面名を持たない点は同様と推測される（未確認）。
- 最新の OpenFOAM（.com v2xxx、Foundation 版 12/13）で multi-solid の ASCII STL がそのまま領域として扱われるかの公式チュートリアル例は確認していない（annotated dict の記述だけ）。

---

## Q3. CAD 連携ワークフローで、LatticeBoltzmann.jl の文書化された強みと制約

### Takeaway
build123d から「流体領域」を作り、`lbm_export.py` で領域ごとの STL と geom.json を出し、Julia で `read_geometry` → `Grid` → `solid_mask` / `region_nodes` → `Simulation(shape=geom, …)` と進む 4 ステップで、Python 約 30 行（コア部分）と Julia 約 46 行のチュートリアルで完結する。強みは次の 3 点である。
- 二重の watertight 検査（書き出し時と読み込み時）
- 名前付き領域による開放境界の自動抽出
- メッシュを使った補間バウンスバック（曲面壁）

一方で制約は多く、その多くは文書に明記されている。
- 開放境界は軸に平行な平面だけ
- メッシュは 3D だけ
- `region_nodes` は `interior="fluid"` だけ
- 開放境界の時間変化の setter がない
- 力は領域名ではなくノードマスクで指定する
- 未登録パッケージである

### Cited Findings

#### カテゴリ別の整理（LatticeBoltzmann.jl）
- **形状入力**
  - 3 通りある: SDF（`Sphere`、`Box` とその組み合わせ）、三角形メッシュ（`read_stl` → `TriangleMesh`、ASCII/binary を自動判別）、CAD 形状（`read_geometry(dir)`、geom.json 形式）— [Boundaries and geometry](https://hanafsky.com/LatticeBoltzmann.jl/dev/manual/boundaries_geometry/); [src/geometry/stl.jl](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/src/geometry/stl.jl)
  - CAD 側では、build123d で流体領域そのもの（例: チャネル − 円柱）を作り、`export_geometry(shape, dir, regions=..., unit="m", tolerance=1e-3, angular_tolerance=0.2)` で書き出す。障害物を書き出して `interior="solid"` とすることもできる — [From build123d to a flow simulation](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/cad_to_flow/)
  - STEP/BREP は CLI で書き出す: `uv run python/lbm_export.py export part.step out/part --unit mm --tolerance 0.05 --region inlet=xmin --region outlet=xmax`。`check` サブコマンドで検証する — [cad_to_flow](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/cad_to_flow/); [docs/geom_json.md](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/docs/geom_json.md)
- **領域の命名**
  - `Region("inlet", where=on_plane(x=0.0))`（述語）や `Region("outlet", select=lambda faces: faces.sort_by(Axis.X)[-1])`（build123d セレクタ）で面を選ぶ。選ばれなかった面は既定の `wall` 領域に入る。
  - 名前は `[A-Za-z0-9_][A-Za-z0-9_-]*` で、大文字小文字を無視して一意でなければならない。CLI では `--region left:inlet=xmin` で kind を明示できる。
  - 同じ面を 2 つの領域が選ぶ、または面を 1 つも選ばない領域があると `RegionError` になる — [cad_to_flow](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/cad_to_flow/); [docs/geom_json.md](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/docs/geom_json.md)
- **境界条件の指定**
  - `inlet = region_nodes(geom, grid, "inlet")` で開放境界ノードの Bool 配列を得て、`velocity_bc = (I...) -> inlet[I...] ? (ū, 0, 0) : nothing`、`density_bc = (I...) -> outlet[I...] ? 1 : nothing` のようにノードのインデックスの関数で与える。境界値そのものは geom.json に含めない（Julia 側で与える）— [cad_to_flow](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/cad_to_flow/); [docs/geom_json.md](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/docs/geom_json.md)
  - `Simulation` の docstring: `velocity_bc` と `density_bc` は「A function that takes the indices and returns …」で、引数に時刻を取らない — [src/simulation.jl](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/src/simulation.jl)
- **曲面壁**
  - `shape = geom` を渡すと、メッシュまでの真の距離を使う補間バウンスバック（線形 Bouzidi）で壁を置く。`interpolated = false` で階段状の halfway バウンスバックになる — [cad_to_flow](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/cad_to_flow/); [src/simulation.jl](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/src/simulation.jl)
  - 2D-1 ベンチマーク（円柱直径 10 ノード）の C_D は、階段状で 5.88、補間で 5.69、参照値 5.58 — [Complex geometries: troubleshooting](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/complex_geometry/)
  - 補間バウンスバックは静止壁と `streaming = TwoGrid()` でしか使えない。移動壁は solid ノードと `wall_velocity` で扱う — [complex_geometry](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/complex_geometry/)
- **単位**
  - 形状は CAD の単位のまま扱い、格子間隔 `h` だけがノード数への換算になる。チュートリアルは Re から `ν = ū*D/Re`、`τ = 3ν + 1/2` を手で計算しており、`UnitConverter` は使っていない。物理時間は `Δt = (u_lattice/U) h` で求める — [cad_to_flow](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/cad_to_flow/)
  - 別途 `UnitConverter`（acoustic/diffusive スケーリング、`to_lattice`/`to_physical`）があり、Unitful 拡張で単位付きの量を受け付ける（DynamicQuantities.jl は未対応）— [Physical units](https://hanafsky.com/LatticeBoltzmann.jl/dev/manual/units/)
  - geom.json には `unit`（um/mm/cm/m/in/ft）と `unit_to_m` が入る — [docs/geom_json.md](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/docs/geom_json.md)
- **出力**: `write_vti(path, sim; grid)` で密度・速度・`solid` フラグをセルデータとして書く。`grid` を渡すと物理座標に配置され、CAD モデルに重なる。`write_pvd` で時系列にまとめる。`wall_force(sim, body)` は格子単位の力を返す — [cad_to_flow](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/cad_to_flow/)
- **ステップ数とコード量**（筆者が数えた値）
  - チュートリアルは 4 ステップ（形状作成 → 書き出し → Julia で読み込み・格子化 → 実行・力・ParaView 出力）。
  - Python スクリプト `python/examples/channel_cylinder.py` は 102 行（PEP 723 ヘッダと CLI を含む）で、チュートリアルに載っているコア部分は約 30 行。
  - Julia の `@example` ブロックは空行を除いて 46 行で、診断用の print、円柱ノードのマスク、流量チェックを含む。
  - 計算時間はチュートリアル内で 2000 ステップ（h=0.02、112×23×12）。精度確認用の細かい格子（h=0.01、0.005、Metal GPU、Float32）は別スクリプトで回している — [cad_to_flow](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/cad_to_flow/); [python/examples/channel_cylinder.py](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/python/examples/channel_cylinder.py)

#### 文書化された強み
- 二重の watertight 検査。書き出し側は Float32 の頂点で検査し、不合格なら何も書かない。読み込み側でも `read_geometry` が再検査する — [cad_to_flow](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/cad_to_flow/)
- テッセレーション品質の自己検査。書き出し時に、メッシュの体積・面積と CAD カーネルの厳密値を並べて表示する（例: volume 0.178832、CAD 0.178829）。公差の目安は格子間隔の 0.05–0.1 倍 — [cad_to_flow](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/cad_to_flow/)
- 格子収束の公表。h=0.01 → 0.005 で C_D の変化は halfway で 0.01 %、補間で 0.8 %。h=0.02（円柱直径 5 ノード）は解像度不足と明記している。押し出しチャネルには参照値がないことも明記している — [cad_to_flow](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/cad_to_flow/)
- 開放境界の安定限界（U/ν）を衝突演算子ごとに 2D で実測した表があり（例: TRT Λ=3/16 の密度流出は 18–22、BGK は 7–8）、構築時に警告を出す。sponge layer で緩和できる — [complex_geometry](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/complex_geometry/)
- 書き出しは決定的で、依存のバージョンは PEP 723 で固定しており、`uv run` で再現できる — [python/lbm_export.py](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/python/lbm_export.py)

#### 文書化された制約
- **開放境界の形状**: `region_nodes` は「a planar region whose normal is along a coordinate axis」が必要。境界ノードは平らな層で、軸方向にちょうど 1 つの通常流体の隣接ノードを持たねばならない。違反すると `Simulation` が `ArgumentError` を投げる。側面の一部だけの開口や、境界の直後にある障害物は条件を満たさないことがある — [cad_to_flow](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/cad_to_flow/); [src/geometry/cad.jl](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/src/geometry/cad.jl)
- **斜めの流入面**: geom.json v1 の writer は inlet/outlet が平面であることも軸に平行であることも保証しない。reader は斜めの流入面を拒否する — [docs/geom_json.md](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/docs/geom_json.md)
- **メッシュは 3D だけ**: `Simulation` の docstring に「Meshes are 3D only」とある。`solid_mask(mesh, grid::Grid{3})`、`region_nodes(g, grid::Grid{3}, name)` — [src/simulation.jl](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/src/simulation.jl); [src/geometry/stl.jl](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/src/geometry/stl.jl)
- **`region_nodes` は `interior="fluid"` だけ**: 障害物を書き出す場合（`interior="solid"`）は、開放境界を `(i, j, k) -> i == 1 ? (ū, 0, 0) : nothing` のように手書きする — [cad_to_flow](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/cad_to_flow/)
- **領域の種別**: v1 は `wall`/`inlet`/`outlet` だけ。symmetry（free-slip）、periodic、moving_wall、pressure は「Future extensions」— [docs/geom_json.md](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/docs/geom_json.md)
- **開放境界と体積力**: 開放境界は体積力 `force` と併用できず、隣接する壁は静止していなければならない。密度流出には周期 2 の振動が残る（`steady_state!` で平均して除く）— [complex_geometry](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/complex_geometry/); [Boundaries and geometry](https://hanafsky.com/LatticeBoltzmann.jl/dev/manual/boundaries_geometry/)
- **未測定の安定限界**: `CentralMoment`、`Cumulant` の開放境界の安定限界は未測定で、警告も出ない。3D の限界も未測定 — [complex_geometry](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/complex_geometry/)
- **面の分割**: 1 つの CAD 面が 2 つの領域にまたがることはできない。分けたいときは CAD 側で面を分割する — [docs/geom_json.md](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/docs/geom_json.md)

#### コードで確認した制約（文書には明記されていない）
- **時間変化する開放境界の setter がない**: エクスポート一覧（`src/LatticeBoltzmann.jl`）にあるのは `set_wall_velocity!`、`set_force!`、`set_inverse_permeability!` などで、`velocity_bc` や `density_bc` を後から変える setter（`set_velocity_bc!`、`set_density_bc!` のようなもの）はない。`set_inflow!` もエクスポートされているが、これはスカラー場（`ScalarField`）用で、流れの開放境界用ではない — [src/LatticeBoltzmann.jl](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/src/LatticeBoltzmann.jl); [src/scalar.jl](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/src/scalar.jl)
- **力は領域名で取れない**: geom.json の仕様には「Forces are evaluated and boundary values are assigned by name」とあるが、`wall_force(sim::Simulation, body)` は Bool のノードマスクを取る。チュートリアルでも円柱の力は、座標条件 `hypot(x[1]-0.2, x[2]-0.2) < 0.08` で solid ノードを手で選んで計算している。円柱は `wall` 領域の一部で、`region_nodes` は平面でない領域を受け付けない — [docs/geom_json.md](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/docs/geom_json.md); [src/simulation.jl](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/src/simulation.jl); [cad_to_flow](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/cad_to_flow/)
- **レジストリ未登録**: General レジストリに LatticeBoltzmann.jl（UUID `e4dc6e6b-…`）はない（2026-12-14 時点）。`Project.toml` の version は 0.2.0 — [General Registry.toml](https://github.com/JuliaRegistries/General/blob/master/Registry.toml); [Project.toml](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/Project.toml)
- **ドキュメントの実行範囲**: Python 部分はドキュメントのビルド時に実行されず、Julia 部分はリポジトリの `test/data/channel_cylinder/` を読む — [cad_to_flow](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/cad_to_flow/)

### Inferences
- **WaterLily との比較**
  - LatticeBoltzmann.jl は「壁に囲まれた内部流れで、CAD 面の名前から開放境界を決める」ことに向いている。WaterLily（+ MeshBodies）は「単一の物体まわりの外部流れ、移動・変形物体、時間変化する境界条件」に向いている。得意分野がほぼ補完的である。
  - コード行数は dolphin.jl（約 15 行）のほうが短い。ただし dolphin.jl には名前付き inlet/outlet も力の出力もないので、行数の比較は公平ではない。
- **watertight の扱い**: `MeshBody` の既定 `boundary=false` は watertight でないシェルも受け付ける。LatticeBoltzmann.jl は watertight を必須とする。前者は寛容で、後者は厳格で検証可能である。
- **細分化**: ドキュメントと src を "refine" で検索した範囲では、局所格子細分化（OPEN_Ludwig が謳う多段格子のような機能）の記述は見当たらない。一様格子なので、細部を解像するには全体を細かくする必要がある（推論）。
- **STEP 利用者の制約**: STEP から入る利用者は、CLI ではバウンディングボックスの面しか開口に選べない。それ以外の開口には Python API（build123d セレクタ）が必要で、Python 環境（uv）への依存が実質的な前提になる。
- **時間変化の開放境界**: setter がないので、脈動流入や時間変化する出口圧は、現状では `Simulation` を作り直すか、内部 API を触る必要があると考えられる（未検証）。WaterLily の `uBC(i,x,t)` と比べた明確な弱点である。
- **単位の扱い**: チュートリアルは CAD 単位と `h` だけで進み、`UnitConverter` と組み合わせた例はない。物理単位の入出力が必要な CAD ユーザーは、2 つのページを自分でつなぐ必要がある。

### Gaps
- 公開サイトのうち、WebFetch で公開を確かめたのは `cad_to_flow` ページだけである。`complex_geometry`、`boundaries_geometry`、`units` は同じコミットの `docs/src` から読んだ。公開版がずれている可能性は低いが未確認。
- 3D での開放境界の安定限界は、プロジェクト自身が未測定と明記している。
- 他ツール（CfdOF、Salome など）の面ごと STL 群を geom.json 形式に変換するユーティリティは見当たらない。実際に `read_geometry` が拒否するかは試していない。
- 実際の CAD 部品（STEP）での CLI 書き出しの成功率、大規模メッシュでのボクセル化の速度は文書になく、評価できない。
