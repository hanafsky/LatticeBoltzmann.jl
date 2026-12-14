# 商用 LBM CFD 製品と FluidX3D の CAD→シミュレーション ワークフロー調査（2026-12 時点）

対象: FluidX3D, Simcenter M-Star (旧 M-Star CFD), SIMULIA PowerFLOW, SIMULIA XFlow, ProLB, Altair ultraFluidX, 参考として SimScale (Incompressible LBM)。
比較対象: LatticeBoltzmann.jl（build123d で流体領域 → 境界領域ごとの binary STL + geom.json → `read_geometry` / `Grid` / `region_nodes(geom, grid, "inlet")` / `Simulation(...; shape=geom, velocity_bc, density_bc)`、曲面壁は interpolated bounce-back、VTK は物理座標）。

注意: 調査日 2026-12-14。ベンダーのマーケティング文言は「ベンダー主張」と明記。公開ドキュメント（help.altair.com, docs.mstarcfd.com 等）の記述は「公開ドキュメント上の事実」として扱う。FluidX3D はソースコードを読まず、README / DOCUMENTATION.md / LICENSE.md のみを参照した。prolb-cfd.com は WebFetch で 403 となり直接閲覧できなかった。

---

## 1. ジオメトリ入力: 対応形式と水密性・修復の要件

### Takeaway
STL は全製品で読めるが、ネイティブ CAD（STEP/Parasolid/IGES/CATIA）を GUI で直接読むのは M-Star と XFlow。ultraFluidX はソルバーデッキが受け付けるのが ASCII STL/H3D で、CAD の取込・修復はプリプロセッサ HyperWorks CFD / VWT 側で行う。FluidX3D は binary STL のみ（ソルバー同士で比べると、ultraFluidX / FluidX3D / LatticeBoltzmann.jl はいずれも「STL を受け取るソルバー」）。水密性の要求は製品によって「必須（FluidX3D）」「watertight のみが要件（XFlow、ベンダー主張）」「外向き法線は必須だが水密の明記はない（ultraFluidX）」「ラッピング/修復ツールを別に用意（PowerFLOW の PowerDELTA）」と分かれる。

### Cited Findings
- **FluidX3D**: "Only binary `.stl` files are supported." STL は水密で、三角形の法線が外向きである必要がある。変換や複合ジオメトリの分割には Microsoft 3D Builder / Blender を勧めている。ファイルは `FluidX3D/stl/` に置く — [FluidX3D DOCUMENTATION.md](https://github.com/ProjectPhysX/FluidX3D/blob/master/DOCUMENTATION.md)
- **M-Star**: Add Geometry の「Import from file」は STL, OBJ, IGES (.iges/.igs), STEP (.step/.stp), Parasolid (.x_t/.x_b) に対応する。「Extract from Assembly」は IGES/STEP/Parasolid のみ — [M-Star docs: Add Geometry](https://docs.mstarcfd.com/4_Pre-Overview/txt-files/context-specific-toolbar/add-geometry.html)
- **M-Star**: 標準インポートについて水密性・メッシュ品質の要件は明記されていない。ただし、取り込んだジオメトリの開口部をふさぐ Add Patch ツールがある — [M-Star docs: Static Body](https://docs.mstarcfd.com/6_Create/Fundamentals/txt-rst-files/static-body.html)。変形メッシュ（時系列 STL）では全ファイルで頂点・辺・面の数が一致している必要がある — [Add Geometry](https://docs.mstarcfd.com/4_Pre-Overview/txt-files/context-specific-toolbar/add-geometry.html)
- **Simcenter M-Star（ベンダー主張）**: "eliminates the need for complex CAD cleanup and traditional volume meshing" — [Siemens: Simcenter M-Star](https://www.siemens.com/en-us/products/simcenter/fluids-thermal-simulation/m-star/)
- **PowerFLOW（ベンダー主張）**: "imports fully complex model geometry"、"Create and import geometry from CAD models" — [3DS PowerFLOW](https://www.3ds.com/products/simulia/powerflow.md)。表面メッシュ作成ツール PowerDELTA は CAD の隙間を検出・修復し、"Precise Wrap" で閾値以下の隙間や穴を自動で埋める — [3DS PowerDELTA](https://www.3ds.com/products/simulia/powerflow/powerdelta)（検索結果の要約経由）
- **PowerFLOW**: 公式ページには具体的な CAD 形式の一覧がない — [3DS PowerFLOW](https://www.3ds.com/products/simulia/powerflow.md)
- **XFlow 2019x Datasheet**: 読める形式は CATIA V5 / STEP / STL / IGES / BREP / NFF / NFB / CSFDB / OFF / BDF / Nastran Model。CATPart / CATProduct を直接読み、パラメトリック形状は自動でテッセレーションする。"Low geometry requirements ("watertight" only)"。GUI に heal（修復）と holes detection（穴検出）がある — [XFlow 2019x Datasheet (PDF)](https://www.3ds.com/fileadmin/PRODUCTS-SERVICES/SIMULIA/IMAGES/X_flow/XFlow_2019x_Datasheet.pdf)
- **ultraFluidX**: `<geometry>` の `<source_file>` または `<source_files>` に指定できるのは ASCII STL と H3D、およびそれらの ZIP/GZIP/TAR/TAR-GZIP アーカイブ（中身は ASCII STL）。"All surface normal vectors must point outwards, that is, from solid to fluid." 両側が流体に接する 2D 部品は `<baffle_parts>` で扱う — [Altair help: ultraFluidX `<geometry>`](https://help.altair.com/hwdesktop/cfd/topics/solvers/ultraFluidX/param_geometry_r.htm)
- **SimScale LBM（参考）**: STL アップロードに "Optimize for LBM / PWC" オプションがあり、"leaves out complex import steps like sewing and cleanup that are not required by the LBM solver" — [SimScale docs: Incompressible LBM](https://www.simscale.com/docs/analysis-types/incompressible-lbm/)
- **ProLB**: 対応する入力形式を確認できる公開資料は見つからなかった（後述 Gaps）。

### Inferences
- LBM は体積メッシュを作らずにボクセル化するため、どの製品も「CAD クリーンアップ不要」を売りにしている。ただし実際の要件は「内外判定ができる閉じた面、または外向き法線」に集約される。これは LatticeBoltzmann.jl が build123d の solid から STL を書き出す方式とよく合う（build123d の solid は原理的に水密なので、修復工程を省ける）。
- ネイティブ CAD（STEP 等）を直接読む GUI 製品（M-Star, XFlow）は、テッセレーションを内部で行う。LatticeBoltzmann.jl はテッセレーションを build123d 側の exporter に任せているので、分担の仕方が異なる。

### Gaps
- PowerFLOW / PowerCASE / PowerDELTA が読める CAD 形式の一覧は、公開ページでは確認できなかった（ユーザーガイドはサポートサイト内）。
- XFlow の最新版（2026）の形式一覧は確認できず、2019x のデータシートに基づく。
- ProLB の入力形式は不明（prolb-cfd.com が 403）。

---

## 2. 境界領域の定義・命名、境界条件の付け方、スクリプト／自動化 API

### Takeaway
境界条件の付け方は大きく 3 つに分かれる: (a) GUI で面をクリックして選ぶ（M-Star, XFlow, PowerCASE）、(b) STL 内の part 名を XML デッキで参照する（ultraFluidX）、(c) C++ で格子セルごとにフラグと値を書く（FluidX3D）。LatticeBoltzmann.jl の「境界領域ごとに名前付き STL を出し、名前でノード集合を取る」方式に最も近いのは ultraFluidX の part 名参照。自動化については、M-Star には Python Pre API があり、XFlow・PowerFLOW にはバッチ／コマンドラインがある。

### Cited Findings
- **FluidX3D**: 境界は格子セルのフラグで指定する。`lbm.flags[n] = TYPE_E` とし、同じセルに `lbm.rho[n]` や `lbm.u.x/y/z[n]` を代入すると流入・流出境界になる（"Equilibrium boundaries function as inflow/outflow boundaries."）。速度を持つ `TYPE_S` は「hydraulic piston」のような流量固定の流入境界になる。境界種別を与えない面は周期境界のまま。物体ごとの力を集計するときは `(TYPE_S|TYPE_X)` のようなフラグの組み合わせで区別する — [DOCUMENTATION.md](https://github.com/ProjectPhysX/FluidX3D/blob/master/DOCUMENTATION.md)
- **FluidX3D**: 設定は `src/setup.cpp` の `void main_setup()` に C++ で書き、`src/defines.hpp` で拡張機能（`EQUILIBRIUM_BOUNDARIES`, `MOVING_BOUNDARIES` 等）を有効にしてからコンパイルする — [DOCUMENTATION.md](https://github.com/ProjectPhysX/FluidX3D/blob/master/DOCUMENTATION.md)
- **M-Star**: 考え方は「Parent（境界条件・運動・粒子などの how/what）と Child（形状・範囲）」で、"all children geometry must have a parent." — [Add Geometry](https://docs.mstarcfd.com/4_Pre-Overview/txt-files/context-specific-toolbar/add-geometry.html)
- **M-Star**: Inlet/Outlet の面は次の 4 通りで定義する — (1) バウンディングボックス上に点を置き、M-Star が検出した領域から選ぶ、(2) ジオメトリの面をクリックする（Shift で複数選択）、(3) 閉じた輪郭をなす edge を選び、面がなければ自動生成させる、(4) ドメイン境界に直接付ける。条件は "Behind any boundary condition ... there must be a solid region rather than fluid." 速度・流量の向きで inlet か outlet かが決まる — [M-Star docs: Modeling Inlet and Outlet Boundary Conditions](https://docs.mstarcfd.com/1b_HowToGuides/boundary-conditions.html)
- **M-Star**: inlet/outlet には 10 格子点以上を割り当てるよう推奨している。単相系では inlet と outlet が少なくとも 1 つずつ必要 — [M-Star docs（検索結果の要約経由: Inlet/Outlet Setup）](https://docs.mstarcfd.com/4_Pre-Overview/txt-files/context-specific-toolbar/Inlet-outlet-form1.html)
- **M-Star**: 流体領域のタグ付けは fill point を起点とした 3D flood fill で実行時に行う（"M-Star CFD uses a 3D flood fill algorithm to generate region tags over the lattice at runtime."）— [Add Geometry](https://docs.mstarcfd.com/4_Pre-Overview/txt-files/context-specific-toolbar/add-geometry.html)
- **M-Star（Python）**: Python Pre API は pre-processor ドキュメントを扱うモジュールで、スクリプトからモデルの作成・変更・出力ができる。反復的なバッチ前処理や最適化での利用を想定している。docs には "Simple Case" と "Command Line Example" がある — [docs.mstarcfd.com](https://docs.mstarcfd.com/1_Introduction/introduction.html)（検索結果の要約経由。API 本文は未読）
- **ultraFluidX**: 境界条件は名前付きのインスタンスで、適用する part を名前で列挙する。`<inlet_instance>`（既定の part は `uFX_domain_x_min`、既定の type は `velocity`）、`<outlet_instance>`（既定は `uFX_domain_x_max` / `non_reflective_pressure`）、`<wall_instance>`（type は `slip` / `static` / `rotating`（rpm, center, axis）/ `moving`（velocity））。この revised formulation のページには、時間・空間で変化する値（テーブルやプロファイル）の記述はない — [Altair help: boundary conditions revised formulation](https://help.altair.com/hwdesktop/cfd/topics/solvers/ultraFluidX/param_boundary_conditions_revised_formulation_r.htm)
- **ultraFluidX**: "Parts are identified by name from the STL file"。この名前を境界条件と `<output>` の `<passive_parts>` から参照する。`<domain_part>` でバウンディングボックス上に名前付きパッチを作れる — [Altair help: `<geometry>`](https://help.altair.com/hwdesktop/cfd/topics/solvers/ultraFluidX/param_geometry_r.htm)。ドメイン面の予約名（x_min 等）は STL part 名に使えない — [Altair help 2024: `<simulation>`](https://2024.help.altair.com/2024/hwdesktop/cfd/topics/solvers/ultraFluidX/param_simulation_r.htm)
- **ultraFluidX**: HyperWorks CFD（Virtual Wind Tunnel）に Python ベースの自動化 API がある — [Altair help: Python API (VWT)](https://help.altair.com/hwdesktop/cfd/topics/pre_processing/vwt/python_based_automation_r.htm)（検索結果のタイトルのみ確認）
- **XFlow**: 前処理・領域生成・実行・後処理を 1 つの GUI で行う。プロジェクトファイルは XML。入力は user defined functions / tabular data / symbolic function parser / User Defined Variables で与えられ、VTK/VTU の外部データを input law として読める。"Batch mode available - command lines" — [XFlow 2019x Datasheet](https://www.3ds.com/fileadmin/PRODUCTS-SERVICES/SIMULIA/IMAGES/X_flow/XFlow_2019x_Datasheet.pdf)
- **XFlow**: 境界条件の種類は、inlet が velocity / mass flow / gauge pressure / gauge total pressure、outlet が gauge pressure / convective / velocity / mass flow 等、ほかに fan model / porous / periodicity / LODI 吸収境界 — [XFlow 2019x Datasheet](https://www.3ds.com/fileadmin/PRODUCTS-SERVICES/SIMULIA/IMAGES/X_flow/XFlow_2019x_Datasheet.pdf)
- **PowerFLOW**: セットアップアプリケーション（PowerCASE）で "define initial & boundary conditions and choose measurements to record during simulation"。"standardized Application Templates" で前後処理を自動化する（ベンダー主張）— [3DS PowerFLOW](https://www.3ds.com/products/simulia/powerflow.md)
- **PowerFLOW**: 実行の流れは、PowerCASE GUI で `.case` を作り、Process > Prepare CDI で `.cdi` を出力し、`exaqsub` コマンドで discretizer → decomposer → simulator をバッチ実行する — [Univ. of Manchester CSF: PowerFLOW](https://ri.itservices.manchester.ac.uk/csf-apps/?p=2250)（PowerFLOW 5.3a、退役済み CSF2 クラスタのページ）。2024 版のドキュメントには command-line reference が含まれる — [3DS PowerFLOW 2024 documentation](https://www.3ds.com/support/documentation/powerflow-2024-product-documentation-and-installation-guides)（検索結果の要約経由）
- **ProLB**: "a scriptable pre-processor called LBpre" と、物理モデルを差し替えられる "LBphysics" がある — [AeroExpo: Simulation software ProLB](https://www.aeroexpo.online/prod/cs-communication-systemes/product-169597-69526.html)（検索結果の要約経由）
- **SimScale LBM（参考）**: 外部流れは直方体ドメインで、境界条件は "fixed set of boundary conditions assigned to respective faces labeled A through F"（A 速度入口、B 圧力出口、C/D 側面、E 地面、F 上面）。"All the remaining faces of the CAD model are treated as no-slip walls" — [SimScale docs](https://www.simscale.com/docs/analysis-types/incompressible-lbm/)

### Inferences
- **境界の命名について**: ultraFluidX は「1 つの ASCII STL に複数の `solid <name>` を入れ、名前を XML から参照する」。LatticeBoltzmann.jl は「領域ごとに別の binary STL を書き、geom.json で名前を対応づける」。どちらも「CAD 側で名前を付け、ソルバー側は名前で参照する」構造で、GUI での面ピッキングが要らない。M-Star / XFlow / PowerCASE は GUI ピッキングが主で、名前は GUI 上のツリーで管理する。
- **境界条件の値の与え方について**: LatticeBoltzmann.jl はノード index の関数で境界条件を与えるので空間分布を自由に書ける。ultraFluidX の revised formulation のページは定数ベクトルしか記述していない（ほかのページにプロファイル入力がある可能性はあり、未確認）。XFlow は UDF / symbolic parser / テーブルで関数入力ができる。FluidX3D はセルごとに値を代入するので自由度は同等以上だが、名前付き領域という抽象はなく、領域の判定はユーザーが C++ で書く。
- **パラメトリックスタディについて**: build123d（Python）→ Julia というコードだけで完結するパイプラインは、M-Star の Python Pre API や ultraFluidX の XML デッキと同じ位置づけである。GUI を介さずにループできる点は、XFlow / PowerFLOW（GUI で設定を作り、実行だけバッチ）より自動化しやすいと考えられる。ただしこれは推論で、商用製品の API 全容は未確認。

### Gaps
- M-Star Python Pre API の具体的な関数（面選択や境界条件設定をスクリプトでどこまで書けるか）は本文を読めていない。
- PowerCASE に Python などのスクリプト API があるかは、公開資料では確認できなかった。
- XFlow に前処理用スクリプト API（Python 等）があるかは未確認（データシートで確認できたのは batch mode と後処理スクリプトのみ）。
- ProLB LBpre の言語・API は不明。
- ultraFluidX で空間分布する入口プロファイルを与えられるかは未確認。

---

## 3. ボクセル化・表面の扱い（octree・局所細分化・曲面壁の表現）

### Takeaway
商用製品はどれも自動の octree 系細分化（2 倍刻み）と、ボクセルから独立した表面表現を持つ。PowerFLOW は surfel、ProLB は cut-cell 型 IBM、XFlow は移動壁に IBM と壁モデル、M-Star は on-lattice（階段状 bounce-back）と off-lattice（interpolated）を選べ、ultraFluidX は壁モデル（GLW 等）を使う。FluidX3D は一様格子＋mid-grid bounce-back（階段状）で、曲面補間はドキュメントにない。LatticeBoltzmann.jl の interpolated bounce-back は、M-Star の off-lattice オプションに近い位置づけである。

### Cited Findings
- **FluidX3D**: 壁は mid-grid bounce-back で、壁は "exactly in the middle between the boundary cells and adjacent fluid cells" にある。ボクセル化は GPU 上で行う（`voxelize_mesh_on_device`）— [DOCUMENTATION.md](https://github.com/ProjectPhysX/FluidX3D/blob/master/DOCUMENTATION.md)。README の境界の記述は "stationary mid-grid bounce-back boundaries"、"moving mid-grid bounce-back boundaries"、"equilibrium boundaries (non-reflective inflow/outflow)" で、v2.1 で GPU ボクセル化が "minutes to milliseconds" になった — [FluidX3D README](https://github.com/ProjectPhysX/FluidX3D)
- **FluidX3D**: 回転体は "Rotating geometries have to be periodically revoxelized, about every 1-10 LBM time steps."、"The largest displacement of the outermost cells should not exceed 1 cell between revoxelizations." — [DOCUMENTATION.md](https://github.com/ProjectPhysX/FluidX3D/blob/master/DOCUMENTATION.md)
- **FluidX3D**: メモリは FP32 / FP16S / FP16C の格納を選べ、演算は FP32。Esoteric-Pull＋FP16 で D3Q19 は "only 55 Bytes/cell"。格子点あたりのフラグは 8 bit — [FluidX3D README](https://github.com/ProjectPhysX/FluidX3D)
- **M-Star**: Static Body の表現は 2 方式。On-lattice（Grid Aligned）では "any fluid lattice element that intersects the static geometry is assigned a no-slip, bounce-back wall boundary condition" で、曲面は "stair-step contour with a step height equal to the local lattice spacing" になる。Off-lattice（Interpolated）では流体格子を再定義せず、壁の影響を距離の関数として流体側に外挿し、曲面や格子に沿わない面に "can provide a superior representation of the boundary"。"With increasing resolution, the difference between these two approaches diminishes." ページに "immersed boundary" という語はない — [M-Star docs: Static Body](https://docs.mstarcfd.com/6_Create/Fundamentals/txt-rst-files/static-body.html)
- **PowerFLOW**: discretizer がジオメトリを voxel と surfel に変換する。discretizer はマルチスレッドだが MPI 非対応 — [Univ. of Manchester CSF](https://ri.itservices.manchester.ac.uk/csf-apps/?p=2250)
- **PowerFLOW（特許記述）**: 細かい領域と粗い領域の境界を VR (variable resolution) interface と呼び、表面の facet/surfel は両側のボクセルと相互作用しうる。表面表現は "sized and oriented independently of the size and orientation of the voxels" で保持する。壁境界では質量・エネルギー保存を課し、no-slip では表面と相互作用する要素の接線運動量の総和をゼロとする。surfel ごとに壁せん断応力（層流/乱流）を割り当てる — [US Patent 5910902 ほか Exa 特許](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/5910902)、[US 12307595: Automatic creation of 3D variable resolution region geometries](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12307595)（いずれも検索結果の要約経由。特許は実装と一致するとは限らない）
- **PowerFLOW（ベンダー主張）**: "Automated domain discretization and turbulence modeling with wall treatment" により手動の体積メッシュや境界層メッシュが不要 — [3DS PowerFLOW](https://www.3ds.com/products/simulia/powerflow.md)
- **XFlow**: "Automatic domain generation (meshless technology) octree-like grid"。細分化の基準は near static walls / adaptive refinement / user defined region（直方体・球・円柱・管）/ curvature adapted。移動形状や後流・自由表面に合わせた動的細分化がある。壁モデルは no-slip / free slip / turbulent boundary layer / universal wall model で、"Immersed boundary method for moving walls treatment" — [XFlow 2019x Datasheet](https://www.3ds.com/fileadmin/PRODUCTS-SERVICES/SIMULIA/IMAGES/X_flow/XFlow_2019x_Datasheet.pdf)
- **ultraFluidX**: ドメインを立方体 voxel に分割する。最も粗い voxel 長を基準に、refinement zone（box / offset / custom）をレベルで指定し、サイズは 2 の冪。offset zone は表面からの法線距離（m）で指定し、最低 4 voxel — [Altair help: `<meshing>`](https://help.altair.com/vwt/topics/solvers/ultraFluidX/param_meshing_r.htm)（検索結果の要約経由）。ドメインの各辺は coarsest_mesh_size の 4 倍の倍数に自動で拡張される。表面三角形は voxel サイズを基準に分割する（`<triangle_splitting>`）— [Altair help: `<geometry>`](https://help.altair.com/hwdesktop/cfd/topics/solvers/ultraFluidX/param_geometry_r.htm)
- **ultraFluidX**: 壁モデルは GLW（既定）/ GWF / WangMoin / off で、part ごとに `wall_model_variant` で上書きできる — [Altair help: `<simulation>`](https://help.altair.com/hwdesktop/cfd/topics/solvers/ultraFluidX/param_simulation_r.htm)（検索結果の要約経由）
- **ProLB**: "node-based solver that uses cut-cell based Immersed Boundary Method (IBM)"。Spalart–Allmaras 壁則を使い、圧力勾配・曲率の補正は含まない — [CERFACS, EUCASS 2025: Hybrid RANS-LES of JAXA JSM using LBM](https://cerfacs.fr/wp-content/uploads/2025/11/eucass2025.pdf)（検索結果の要約経由）。大気境界層 LES 論文でも immersed boundary と壁モデルの組み合わせが記述されている — [ResearchGate: ProLB ABL LES](https://www.researchgate.net/publication/348082031_ProLB_A_Lattice_Boltzmann_Solver_of_Large-Eddy_Simulation_for_Atmospheric_Boundary_Layer_Flows)
- **SimScale LBM（参考）**: Cartesian 背景メッシュは "composed only of cube elements that are not necessarily aligned with the geometry"。球・箱による領域細分化、表面から 4–6 セル層の細分化、progressive refinement（"usually by 35-45%" 高速化、ベンダー主張）がある — [SimScale docs](https://www.simscale.com/docs/analysis-types/incompressible-lbm/)

### Inferences
- 商用の外部空力向け製品（PowerFLOW, ultraFluidX, ProLB, XFlow）は高 Re の LES/VLES を前提にしており、壁モデル＋表面要素（surfel / cut-cell IBM）が中心になっている。LatticeBoltzmann.jl の interpolated bounce-back（`src/kernels.jl` / `src/simulation.jl` の記述によれば linear Bouzidi、Bouzidi, Firdaouss & Lallemand 2001）は低〜中 Re で壁を解像する用途に向き、M-Star の off-lattice オプションや OpenLB の Bouzidi に近い。
- FluidX3D はドキュメント上、曲面は階段状の bounce-back のみで、精度は解像度（大格子と FP16 による省メモリ）で補う設計と読める。LatticeBoltzmann.jl の差別化点として「曲面壁の 2 次精度境界」を挙げられる。
- 局所細分化（octree）は全商用製品にあり、FluidX3D と LatticeBoltzmann.jl にはない（LatticeBoltzmann.jl の `src/` を grep した範囲では局所細分化の実装は見当たらず、`units.jl` のメッセージは格子全体を細かくする（N を大きくする）よう促すもののみ）。この比較の際の主要な差である。

### Gaps
- PowerFLOW の surfel 方式の公開査読論文（PowerCASE の設定手順を含む）は今回見つけられず、特許の要約にとどまる。
- XFlow の静止壁の具体的な離散化（IBM か bounce-back 系か）はデータシートでは明記されていない（IBM は「移動壁用」と書かれている）。
- M-Star の off-lattice が具体的にどのスキーム（Bouzidi 型 IBB か IBM か）かは公開ドキュメントに記載がない。
- ProLB に GPU 版があるかは確認できなかった。

---

## 4. 物理単位の扱いと出力（形式、CAD 座標との対応）

### Takeaway
GUI 製品（M-Star, XFlow, PowerFLOW）と ultraFluidX は、入出力とも物理単位（ultraFluidX は m 固定）で、CAD 座標系をそのまま使う。FluidX3D は内部が格子単位で、`units.set_m_kg_s` を呼んだ場合だけ VTK 出力を SI に変換する。さらに `voxelize_stl` は STL を指定した中心とサイズに自動で再配置・リスケールするので、CAD 座標との対応はユーザーが自分で管理する必要がある。

### Cited Findings
- **FluidX3D**: `units.set_m_kg_s(lbm_length, lbm_velocity, lbm_density=1, si_length, si_velocity, si_density)` で換算係数を設定し、`units.nu(si_nu)`（SI→LBM）、`units.si_u(...)` や `units.si_F(...)`（LBM→SI）などを使う。LBM 速度は "must never exceed 0.57"、理想は約 0.075 — [DOCUMENTATION.md](https://github.com/ProjectPhysX/FluidX3D/blob/master/DOCUMENTATION.md)。v2.10 で換算係数をコンソールに自動表示するようになり、v2.13 で VTK 出力を SI に自動変換するようになった — [FluidX3D README](https://github.com/ProjectPhysX/FluidX3D)
- **FluidX3D**: `lbm.voxelize_stl(path, center, rotation, size)` は "automatically repositions/rescales the mesh to the specified center"。再配置しない場合は `read_stl(path, scale, rotation, offset)` → `mesh->scale()` / `mesh->translate()` → `lbm.voxelize_mesh_on_device(mesh)`。`mesh->pmin/pmax` でバウンディングボックスを取れる — [DOCUMENTATION.md](https://github.com/ProjectPhysX/FluidX3D/blob/master/DOCUMENTATION.md)
- **FluidX3D**: 出力は `write_device_to_vtk()`（rho, u, flags, F, phi, T）と `lbm.write_mesh_to_vtk(mesh)` で、binary `.vtk` になる。ファイル名は `bin/export/u-123456789.vtk`。"tens of GigaByte for a single file" になりうる。画像は png/qoi/bmp。VTK の座標原点・軸の規約はドキュメントに書かれていない — [DOCUMENTATION.md](https://github.com/ProjectPhysX/FluidX3D/blob/master/DOCUMENTATION.md)、[README](https://github.com/ProjectPhysX/FluidX3D)
- **M-Star**: "STL mesh files do not contain any data about units, so you will be prompted at import time to specify what the units are." インポート後はスケールを確認し、原点 (0,0,0) の近くに置くよう勧めている — [M-Star docs: Add Geometry](https://docs.mstarcfd.com/4_Pre-Overview/txt-files/context-specific-toolbar/add-geometry.html)
- **ultraFluidX**: 座標は m 単位とみなされ、バウンディングボックスやプローブ位置は入力ファイルの座標系で指定する — [Altair help: `<geometry>`](https://help.altair.com/hwdesktop/cfd/topics/solvers/ultraFluidX/param_geometry_r.htm)。STL は m 単位とみなされる — [Altair help 2022 VWT](https://2022.help.altair.com/2022/vwt/topics/solvers/ultraFluidX/param_simulation_r.htm)
- **PowerFLOW**: 結果ファイルは `.fnc` / `.snc` / `.csnc`（流体・表面・力など）で、可視化は PowerVIZ、解析の自動化は PowerINSIGHT で行う — [Univ. of Manchester CSF](https://ri.itservices.manchester.ac.uk/csf-apps/?p=2250)、[3DS PowerFLOW](https://www.3ds.com/products/simulia/powerflow.md)
- **XFlow**: 後処理は GUI に統合されている（体積場・表面場、プローブ、PSD、平均・RMS 等）。外部データは VTK/VTU で入力できる — [XFlow 2019x Datasheet](https://www.3ds.com/fileadmin/PRODUCTS-SERVICES/SIMULIA/IMAGES/X_flow/XFlow_2019x_Datasheet.pdf)
- **ProLB**: 無償の後処理ツールが付属する — [AeroExpo: ProLB](https://www.aeroexpo.online/prod/cs-communication-systemes/product-169597-69526.html)（検索結果の要約経由）

### Inferences
- LatticeBoltzmann.jl の「geom.json に単位と座標を持たせ、VTK を物理座標で出す」方式は、ultraFluidX（m 固定・CAD 座標そのまま）や M-Star（インポート時に単位を指定）と同じ考え方である。FluidX3D の `voxelize_stl` が既定で自動リスケールするのとは対照的で、CAD 座標をそのまま使えることを比較上の利点として挙げられる。
- PowerFLOW の出力は独自形式（.fnc/.snc）で、ParaView 等で使うには変換が要ると考えられる（変換ツールの詳細は未確認）。

### Gaps
- PowerFLOW / XFlow / M-Star / ProLB の外部出力形式（VTK, EnSight, CGNS 等へのエクスポート可否）は、今回の調査では一次資料で確認できなかった。
- FluidX3D の VTK の原点が格子 index 基準か、SI 換算後に CAD 座標と一致するかは、ドキュメントに記載がない。

---

## 5. 典型的なセットアップ手順と工数（チュートリアル・マーケティング資料）

### Takeaway
公開資料で確認できる手順は、どの製品も「CAD 取込 → 境界面の指定 → 物性・境界条件 → 解像度・細分化 → 実行 → 後処理」の 6 段で、商用製品は GUI か XML デッキ、FluidX3D は C++ の編集と再コンパイルで行う。工数（時間）を定量的に示す独立した資料は見つからず、「メッシュ作成が不要」「CAD クリーンアップが不要」というベンダー主張にとどまる。

### Cited Findings
- **FluidX3D**: 手順は、`setup.cpp` で対象の `main_setup()` のコメントを外す → `defines.hpp` で必要な拡張を有効化 → Windows は Visual Studio で実行、Linux/macOS は `./make.sh`（g++ C++17）。"There is no "installation" of FluidX3D."。コンパイルは約 5 秒。`bin/FluidX3D 0` のようにデバイスを指定して実行する — [DOCUMENTATION.md](https://github.com/ProjectPhysX/FluidX3D/blob/master/DOCUMENTATION.md)
- **M-Star**: 手順は、Parent（Static Body / Inlet 等）を作る → Add Geometry で子ジオメトリを読む（単位を指定）→ fill point を流体領域に置く → Inlet/Outlet 面を選ぶ → 解像度を設定（inlet に 10 格子点以上）→ 実行 — [Add Geometry](https://docs.mstarcfd.com/4_Pre-Overview/txt-files/context-specific-toolbar/add-geometry.html)、[Boundary conditions how-to](https://docs.mstarcfd.com/1b_HowToGuides/boundary-conditions.html)
- **PowerFLOW**: 手順は、PowerDELTA で表面メッシュを準備・修復 → PowerCASE で境界条件・計測・VR 領域を設定 → `.cdi` を出力 → `exaqsub` で discretize/simulate → PowerVIZ / PowerINSIGHT で後処理。"Once a surface mesh model is prepared, the same model may be used to perform additional simulations."（ベンダー主張）— [3DS PowerFLOW](https://www.3ds.com/products/simulia/powerflow.md)、[Manchester CSF](https://ri.itservices.manchester.ac.uk/csf-apps/?p=2250)
- **XFlow**: "Easy-to-use setup workflow"、Virtual Wind Tunnel / Water channel のモジュールを内蔵（ベンダー主張）— [XFlow 2019x Datasheet](https://www.3ds.com/fileadmin/PRODUCTS-SERVICES/SIMULIA/IMAGES/X_flow/XFlow_2019x_Datasheet.pdf)。2024 年の資料では "automatic lattice generation minimizes user inputs" — [3DS XFlow brochure 2024 (PDF)](https://www.3ds.com/assets/invest/2024-03/xflow-fluids-simulation-to-improve-real-world.pdf)（検索結果の要約経由）
- **ultraFluidX**: 手順は、HyperWorks CFD / VWT で形状修復・refinement zone（body-fit / part-fit / box / offset）を GUI 生成 → XML デッキ（`uFX_solver_deck`）を出力 → ソルバー実行 — [Altair help: Generate Body-Fitted Refinement Zones](https://help.altair.com/vwt/topics/pre_processing/vwt/wind_tunnel_refinement_zone_body_fit_generate_t.htm)、[Altair help: Geometry Repair tutorial](https://help.altair.com/hwdesktop/cfd/topics/tutorials/vwt/tut_aee_geometry_repair_t.htm)（いずれも検索結果のタイトル・要約経由）
- **SimScale（参考）**: 外部空力向けに境界面の割り当てを固定（A–F）し、残りの面を自動で no-slip 壁にすることで設定項目を減らしている — [SimScale docs](https://www.simscale.com/docs/analysis-types/incompressible-lbm/)

### Inferences
- 商用製品で工数が減るのは主に「CAD 修復・ラッピング」「境界面の GUI 選択」「細分化領域の自動生成」の部分である。LatticeBoltzmann.jl はこれらを、build123d で最初から水密な流体領域を作り、領域名を exporter が付けることで、前処理工程そのものをなくす方向で解決している。ただし、既存の汚い CAD（他人の STEP や組立品）を扱う能力は商用 GUI 製品に及ばないと考えられる。
- FluidX3D は境界の指定をすべて C++ で行うため、「名前付き境界領域」の層がない。LatticeBoltzmann.jl の `region_nodes(geom, grid, "inlet")` は、この層を提供する点で FluidX3D より CAD 連携が一段抽象化されている。

### Gaps
- 「CAD から計算開始まで何時間」といった定量的な工数データは、ベンダーからも独立した第三者からも見つからなかった。
- 各製品のチュートリアル動画・ウェビナーの内容は今回確認していない。

---

## 6. FluidX3D: 公開ドキュメントに基づく STL 読込・ボクセル化・境界フラグ・単位換算・ライセンス

### Takeaway
FluidX3D は binary STL を GPU でボクセル化し、セルフラグ（TYPE_S, TYPE_E, TYPE_T, 自由表面用の TYPE_F/I/G）で境界を表す C++ フレームワークである。単位換算は `units` で行う。ライセンスは独自の非商用ライセンスで、商用・軍事・AI 学習を禁止し、改変版の成果を公開する場合はソースの公開を義務づけている。

### Cited Findings
- **STL 読込**: binary STL のみ。水密で外向き法線が必要。`lbm.voxelize_stl(path, center, rotation, size)` は自動で再配置・リスケールし、`read_stl(path, scale, rotation, offset)` は再配置せずに読む。回転は `float3x3` 行列で与える — [DOCUMENTATION.md](https://github.com/ProjectPhysX/FluidX3D/blob/master/DOCUMENTATION.md)
- **ボクセル化**: GPU 上で行う。v2.2 で "velocity voxelization"（移動・回転体の速度も同時に初期化）が加わった。回転体は 1〜10 ステップごとに再ボクセル化し、`voxelize_mesh_on_device(mesh, TYPE_S, center, float3(0), float3(0,0,lbm_omega))` で角速度を渡す — [README](https://github.com/ProjectPhysX/FluidX3D)、[DOCUMENTATION.md](https://github.com/ProjectPhysX/FluidX3D/blob/master/DOCUMENTATION.md)
- **フラグ**:
  - `TYPE_S`: 静止 no-slip の mid-grid bounce-back。速度を与えると移動境界になる（`MOVING_BOUNDARIES` が必要）。
  - `TYPE_E`: 平衡境界で、指定した rho / u を課す（`EQUILIBRIUM_BOUNDARIES` が必要）。"absorb any incoming shockwaves"。
  - `TYPE_T`: 温度固定（`TEMPERATURE`）。
  - `TYPE_F` / `TYPE_I` / `TYPE_G`: 自由表面（`SURFACE`）用の fluid / interface / gas。
  - `TYPE_X` / `TYPE_Y`: 定義の説明はなく、`TYPE_S` と組み合わせて物体を区別する例のみ。

  — [DOCUMENTATION.md](https://github.com/ProjectPhysX/FluidX3D/blob/master/DOCUMENTATION.md)
- **駆動**: 境界を与えない面は周期境界。体積力（`VOLUME_FORCE`）は大きさ 0.001 以下 — [DOCUMENTATION.md](https://github.com/ProjectPhysX/FluidX3D/blob/master/DOCUMENTATION.md)
- **マルチ GPU**: `LBM lbm(Nx, Ny, Nz, Dx, Dy, Dz, nu, ...)` の Dx×Dy×Dz がドメイン（GPU）数で、実行時に `bin/FluidX3D 0 1 3 6` のように指定する — [DOCUMENTATION.md](https://github.com/ProjectPhysX/FluidX3D/blob/master/DOCUMENTATION.md)
- **単位換算**: `units.set_m_kg_s(...)`、`units.nu()`, `units.si_u()`, `units.si_F()` など。VTK 出力は SI に自動変換される（v2.13 以降）— [DOCUMENTATION.md](https://github.com/ProjectPhysX/FluidX3D/blob/master/DOCUMENTATION.md)、[README](https://github.com/ProjectPhysX/FluidX3D)
- **ライセンス**（"Copyright (c) 2022-2026 Dr. Moritz Lehmann"）:
  - "public research, education or personal use" は可。改変・再配布も可だが、改変版であることを明示する。
  - 商用利用は禁止（"Commercial use is not allowed."）。販売、本ソフトに価値の源泉がある有償製品・サービス、有償ホスティング・コンサル・サポートを含む。
  - 軍事利用は禁止（"Military use is not allowed."）。
  - "You may not train AI models on the source code of this software"。
  - 改変版のバイナリやそれで生成したデータ・結果を公開する場合は、改変ソースも公開する。
  - 学術論文では README 記載の論文を引用する。準拠法はドイツ著作権法。
  - 商用は "unless explicit permission is granted to you by the copyright owner" で、ページ上に手続きの記載はない。

  — [FluidX3D LICENSE.md](https://github.com/ProjectPhysX/FluidX3D/blob/master/LICENSE.md)。リポジトリの説明文は "Free for non-commercial use." — [README](https://github.com/ProjectPhysX/FluidX3D)

### Inferences
- FluidX3D は「CAD→STL→1 物体として voxelize→格子セルを直接操作」という構成で、STL を境界領域（inlet/outlet）の定義に使う文書化された仕組みはない。inlet/outlet は通常、ドメイン端のセルを座標条件で `TYPE_E` にする書き方になる（DOCUMENTATION の例から読める）。管路の途中に inlet を置くような CAD 由来の境界領域を扱うには、ユーザーが座標判定を自作する必要がある。LatticeBoltzmann.jl の名前付き STL→`region_nodes` は、この点で明確に上位の抽象を提供している。
- ライセンス上、企業内での業務利用（社内 R&D を含む）は「商用」に当たる可能性が高く、個人・公的研究以外では事前許諾が要る。また AI 学習禁止条項があるため、LatticeBoltzmann.jl の開発で FluidX3D のソースを参照・流用することは避けるべきである（今回もソースは読んでいない）。

### Gaps
- `voxelize_stl` の `size` 引数の正確な意味（最大辺長か等）は DOCUMENTATION に説明がない。
- 商用ライセンスの価格・条件は非公開。
- 作者の論文・動画説明文は今回参照していない（README と DOCUMENTATION で必要事項はおおむね得られた）。

---

## 7. ライセンス・価格と個人／小規模チームでの入手性（2026 年時点）

### Takeaway
商用 LBM 製品はいずれも見積もりベースで価格は非公開か高額（M-Star の旧 Standard ティアは年 6 万ドル台）であり、個人や小規模チームが試すには敷居が高い。2025 年に Siemens が Altair（ultraFluidX）と Dotmatics（2024-01 に M-Star を買収済み）を買収し、主要 LBM 製品は Dassault（PowerFLOW, XFlow）と Siemens（M-Star, ultraFluidX）にほぼ集約された。無償で使えるのは FluidX3D（非商用限定）とオープンソース系である。

### Cited Findings
- **M-Star の所有の変遷**:
  - Dotmatics は 2024-01 に M-Star（Baltimore 近郊）を買収し、M-Star は Dotmatics 内の独立ユニットとして運営された。Dotmatics の 13 件目の買収 — [Dotmatics press release](https://www.dotmatics.com/news/m-star-expands-presence-in-bioprocessing-and-chemicals-and-materials)、[PR Newswire](https://prnewswire.com/news-releases/dotmatics-acquires-m-star-to-expand-presence-in-bioprocessing-and-chemicals--materials-markets-302025735.html)（検索スニペット経由。日付 2024-01-04 は第三者の DB [privsource](https://www.privsource.com/acquisitions/deal/5ZSXLB) による）。
  - Siemens は Dotmatics の買収を 2025-07-01 に完了した（EV 51 億ドル）— [Siemens press: Dotmatics closing](https://news.siemens.com/sl-si/dotmatics-closing)。
  - 2026-12 時点で mstarcfd.com/pricing/ は Siemens の "Simcenter M-Star" 製品ページに 301 リダイレクトされる — [Siemens: Simcenter M-Star](https://www.siemens.com/en-us/products/simcenter/fluids-thermal-simulation/m-star/)。
- **Simcenter M-Star の価格**: ページの記載は "Contact us for sales and pricing information." のみ — [Siemens: Simcenter M-Star](https://www.siemens.com/en-us/products/simcenter/fluids-thermal-simulation/m-star/)
- **M-Star の旧価格**: 検索スニペットでは、旧 M-Star 価格ページの Standard ティアが $63,600/ライセンス/年。Group（4 ライセンス以上）と Enterprise（8 以上）は個別見積もり — [M-Star pricing（旧ページ、現在はリダイレクト）](https://mstarcfd.com/pricing/)。一方、Capterra は Standard を $60,000/user/年としており、数字が食い違う — [Capterra: M-Star](https://www.capterra.com/p/10020652/M-Star/)。いずれも Siemens 傘下になる前の情報と思われ、現行価格は不明。
- **XFlow**:
  - 2026 版の LPS（2025-07 付）によるとライセンスは Concurrent または Token Based。XFlow Entry 8 / Standard 16・32 / Premium 64〜512 といった、最大コア数で区分される製品があり、コア数に応じて GUI ライセンス（5CP-XFG）が 1〜4 本付く（Entry 8 = 1、Standard 16/32 = 2、Premium 64/128 = 4 …）。
  - GPU 計算には NVIDIA GPU と CUDA ドライバが必要で、マルチ GPU には OpenMPI 4.0.x＋UCX が必要。
  - オブジェクトコードのみの提供。

  — [3DS LPS: SIMULIA XFlow 2026 (PDF)](https://www.3ds.com/assets/Terms/LicensedProgramSpecifications/SIMULIA/XFlow_2026.pdf)
- **XFlow のアカデミック**: 同じ LPS に以下が記載されている。
  - "SIMULIA XFlow for Academic Non-Profit Research"（1 user, 32 cores = 5TB-XFR-32 / 1 user, 256 cores = 5TB-XFR-256、Token Based）
  - "SIMULIA XFlow for Education"（20 users = 5CB-XFU-20、+10 users = 5CB-XFU-10、1 user あたり最大 8 cores、"only be used for teaching purposes and not for any research purposes"）
  - "The standard educational allowance does not apply"

  価格の記載はない — [3DS LPS: SIMULIA XFlow 2026 (PDF)](https://www.3ds.com/assets/Terms/LicensedProgramSpecifications/SIMULIA/XFlow_2026.pdf)
- **SIMULIA の学生向け**: "3DEXPERIENCE Engineer for Students" が年 $72 / 72€ / £60 — [3DS SIMULIA Student License Program](https://www.3ds.com/products/simulia/student-license-program.md)（検索結果の要約経由）。学生向け 3DEXPERIENCE ライセンスで PowerFLOW にアクセスできなかったという投稿がある（回答なし）— [3DS Community: Regarding PowerFlow](https://3dswym.3dexperience.3ds.com/question/simulia-community/regarding-powerflow_m_I5PdcVT4GpkxeDqaF5Fw)
- **PowerFLOW**:
  - 公開価格はない。
  - GPU ソルバーは PowerFLOW 2022 で初めて提供された — [3DS Blog: PowerFLOW GPU](https://blog.3ds.com/brands/simulia/high-performance-cfd-simulation-powerflow-gpu/)（検索結果の要約経由）。
  - マルチ GPU 対応は 2025 のリリースノートに記載がある。最新版の表記は 6-2026-R2 — [3DS events: PowerFLOW new features](https://events.3ds.com/simulia-powerflow-new-features-release)（検索結果の要約経由）。
  - 大学 HPC で使われている例として、Manchester の CSF ではアクセスが特定の研究グループに限られていた — [Manchester CSF](https://ri.itservices.manchester.ac.uk/csf-apps/?p=2250)。
- **Altair ultraFluidX**: Siemens は Altair Engineering の買収を 2025-03-26 に完了した（EV 約 100 億ドル）— [Siemens press: Altair closing](https://news.siemens.com/fr-fr/siemens-altair-engineering-closing/)。ultraFluidX の価格・ライセンス体系は今回の調査では確認できなかった。
- **ProLB**:
  - CS GROUP が LaBS（CS GROUP, Renault, Airbus, École Centrale de Lyon, Aix-Marseille Univ. のコンソーシアム R&D コード）を ProLB の名で製品化・販売している — [CS GROUP / CS Soprasteria: BALBUZARD project](https://www.cs-soprasteria.com/en/?p=31103)。
  - "licensing is not restricted to the number of processors used"（ベンダー主張）— [AeroExpo: ProLB](https://www.aeroexpo.online/prod/cs-communication-systemes/product-169597-69526.html)（検索結果の要約経由）。
  - 価格は非公開。
- **SimScale（参考）**: Incompressible LBM は "a specialized analysis type restricted to users with a paid plan" — [SimScale docs](https://www.simscale.com/docs/analysis-types/incompressible-lbm/)
- **FluidX3D**: 個人・公的研究・教育は無償で、商用・軍事は不可 — [LICENSE.md](https://github.com/ProjectPhysX/FluidX3D/blob/master/LICENSE.md)

### Inferences
- 個人や小規模チームが実際に使える選択肢は、(1) FluidX3D（非商用に限る。企業内利用は許諾が必要）、(2) オープンソース（OpenLB, Palabos, waLBerla 等。本調査の範囲外）、(3) 大学所属ならアカデミックライセンス（XFlow には非営利研究向けの製品がある）にほぼ限られる。LatticeBoltzmann.jl はリポジトリの LICENSE が MIT License（"Copyright (c) 2021 hanafsky and contributors"）なので、「商用利用可能で、CAD 連携まで含むコードベースの LBM」として空白を埋めうる。FluidX3D との最大の差はライセンス面にある。
- 業界の集約（Dassault: PowerFLOW / XFlow、Siemens: M-Star / ultraFluidX）により、商用 LBM は大手 PLM スイートのモジュールとして売られる傾向が強まっている。単体で手頃な価格のライセンスが出てくる見込みは、この情報からは読み取れない（推論）。

### Gaps
- PowerFLOW, ultraFluidX, ProLB, Simcenter M-Star の 2026 年時点の価格は非公開で、見つからなかった。
- M-Star の Dotmatics による買収（2024-01）のプレスリリース本文は開いておらず、検索スニペットで確認したのみ。
- XFlow のアカデミック価格、PowerFLOW のアカデミックプログラムの有無は不明。
- ultraFluidX が Siemens 統合後も Altair Units 方式で提供されているかは未確認。
