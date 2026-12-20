# OSS 流体コードの I/O・可視化・in situ 処理と preCICE による連成（2026年12月時点）

調査日: 2026-12-20。情報源の日付が 2025 年より前のものは「(旧情報: 年)」と書いた。GPL/AGPL のコード（OpenFOAM, Palabos, OpenLB, FluidX3D）はソースを読まず、ドキュメント・論文・フォーラムだけを見た。GitHub のメタデータ（リリース日、Project.toml、README）は `gh api` で確認し、そのリポジトリ URL を出典にした。

LatticeBoltzmann.jl の現状（前提として、リポジトリのコミット 4473d4c 時点で確認した範囲。ライセンスは MIT）:
- 依頼文では「VTK 書き出しは未確認」とされていたが、実際には `write_vti` と `write_pvd` がある(`src/vtk.jl` で export され、README と docs の可視化のページにも載っている。調査時に export されていないと書いたのは誤りで、まとめのときに訂正した)。依存パッケージなしで VTK XML ImageData（`.vti`）と時系列の索引（`.pvd`）を手書きで出力する。中身は Float32 のセルデータ（density, velocity, solid）で、GPU 上のシミュレーションは書き出す前にホストへコピーする。
- `checkpointing.jl` は随伴計算用のメモリ内チェックポイント（Revolve 型の binomial 方式）で、ファイルに書いて再開する仕組みではない。
- `write_fields` / `read_fields` は配列を Float32 の `.bin` とメタデータの `.json` に書く参照データ用の形式で、ビット単位で同じ状態に戻す restart には使えない。
- `distribution` / `set_distribution!` はあるが、f・時刻・パラメータをまとめて保存して再開する restart API は確認できなかった。
- 共役熱伝達（#192）と FSI はまだない。

---

## A1. 出力形式・ツールの使われ方と、報告されている問題

### Takeaway
大規模 GPU コード（NekRS, PyFR）は「ファイルに書き出してから後処理」をやめ、Ascent/Catalyst による in situ 可視化に移っている。中小規模のコードや Julia 勢は今も VTK XML または HDF5/JLD2/NetCDF に書き出し、後処理で可視化している。共通して報告される問題は、GPU→ホスト転送、1 フレームあたり数十〜百 GB のファイルサイズ、GPU とホストの状態がずれることによる restart の不具合の 3 つ。

### Cited Findings
**NekRS（GPU スペクトル要素法）**
- 2025 年 1 月の arXiv 論文は、NekRS に Ascent を組み込み、Ra=10^12 の Rayleigh–Bénard 対流を JUWELS Booster の 840 ノード・3360 GPU で計算した。境界層の高周波変動を追うには「高い頻度でデータを取り出す必要があり、従来の方法では難しい」ので in situ ワークフローを採った、と述べている — [arXiv:2501.13240](https://arxiv.org/abs/2501.13240)
- 同論文（検索要約経由で、本文は未確認）によると、Ascent にはデバイスポインタだけを渡すので GPU→CPU の転送を避けられる。ADIOS2 による in transit 転送と VTK-m による in situ レンダリングに対応し、パイプラインは actions ファイルで設定する — [arXiv:2501.13240 PDF](https://arxiv.org/pdf/2501.13240)
- それより前の SENSEI による NekRS の in situ 可視化（SC-W 2023）では、当時の VTK データモデルがデバイスメモリに対応していなかったため、GPU 上のデータを CPU へコピーする必要があった — [arXiv:2312.09888](https://arxiv.org/html/2312.09888v2)（旧情報: 2023）

**PyFR**
- PyFR は Ascent を使う solution plugin（`soln-plugin-ascent`）を持ち、実行中に画像を描画できる。設定項目は出力間隔 `nsteps`、細分割レベル `division`、場の式 `field-{name}`、シーン `scene-{name}`。既存のメッシュと解ファイルから画像を作る CLI もある — [PyFR docs: soln-plugin-ascent](https://pyfr.readthedocs.io/en/latest/plugins/soln-plugin-ascent.html)
- PyFR フォーラムでは「Catalyst はもうサポートしておらず、develop ブランチには Ascent だけがある」と回答されている — [PyFR Discourse](https://pyfr.discourse.group/t/how-to-use-in-situ-visualization-technology-in-pyfr/665)（投稿日は未確認）

**OpenFOAM**
- OpenFOAM（ESI 版）は v1806 から ParaView Catalyst の function object を持つ。CINECA と Kitware と共同で開発された — [OpenFOAM v1806 post-processing](https://www.openfoam.com/news/main-news/openfoam-v1806/post-processing)（旧情報: 2018）
- Catalyst V2 対応の議論と Catalyst-ADIOS2 による in transit 実装がある — [ParaView Discourse: Catalyst V2 for OpenFOAM](https://discourse.paraview.org/t/catalyst-v2-for-openfoam/6903), [arXiv:2406.18112 Catalyst-ADIOS2](https://arxiv.org/pdf/2406.18112)
- preCICE のチュートリアルは、OpenFOAM の結果を `.foam` ファイルで ParaView に直接読ませるか、`foamToVTK` で VTK に変換する、と案内している — [precice/tutorials flow-over-heated-plate README](https://github.com/precice/tutorials/tree/develop/flow-over-heated-plate)

**SU2**
- `OUTPUT_FILES` で選べる形式は次のとおり — [SU2 docs v7: Custom Output](https://su2code.github.io/docs_v7/Custom-Output/)（v7 のドキュメント。現行 v8 系で変わった点は未確認）
  - restart 用: `RESTART`（バイナリ）、`RESTART_ASCII`/`CSV`
  - ParaView 用: `PARAVIEW`（バイナリ `.vtk`）、`PARAVIEW_MULTIBLOCK`（`.vtm`）
  - Tecplot 用: `TECPLOT`（`.szplt`）
  - 表面出力: `SURFACE_*` 系
  - 既定値は `(RESTART, PARAVIEW, SURFACE_PARAVIEW)` で、並列実行ではバイナリ出力を推奨している。このページには in situ や HDF5 の記述はない。

**waLBerla（LBM。ライセンスの版は未確認）**
- VTK 出力は `vtk::VTKOutput`（`vtk::createVTKOutput_DomainDecomposition` など）で行う。pe モジュールの checkpoint は「グローバルな剛体とソルバー設定を保存しないので、利用者が自分で復元する」と書かれている — [waLBerla tutorial pe 02](https://walberla.net/doxygen/tutorial_pe_02.html)
- waLBerla 上で ULFM MPI を使うディスクレス checkpoint を実装した研究があり、checkpoint 作成にかかる時間は実行時間の 4% 未満と報告している — [arXiv:1708.08286](https://arxiv.org/pdf/1708.08286)（旧情報: 2017）

**OpenLB（LBM。GPL 系、版は未確認）**
- ユーザーガイド 1.6 によると、出力は VTK 形式で ParaView で後処理する。並列計算で逐次出力を繰り返すと遅くなるので、並列出力機能を実装している — [OpenLB User Guide 1.6, arXiv:2307.11752](https://arxiv.org/pdf/2307.11752)
- GPU 実行で checkpoint を `load` しても初期条件のまま計算が進む、という報告がフォーラムにある。メンテナの回答の要点は次のとおり — [OpenLB forum: Check point using GPU](https://www.openlb.net/forum/topic/check-point-using-gpu/)（旧情報: 2023）
  - 「`load` と `save` はホスト側のデータを操作する」
  - `save` の前に `setProcessingContext(ProcessingContext::Evaluation)`、`load` の後に `setProcessingContext(ProcessingContext::Simulation)` を呼ぶ必要がある
  - デバイスとホストの状態が混ざるのを避けるには、この手順の自動化が「見た目ほど簡単ではない」

**FluidX3D（LBM、ドキュメントのみ参照、非商用のみ無料）**
- シミュレーション中のデータを VRAM 上で直接ラスタライズまたはレイトレースで描画するので、巨大な体積データをディスクへ書かなくて済む。大規模計算では 1 フレームが約 120 GB になり保存しきれない、という理由を挙げている — [FluidX3D README](https://github.com/ProjectPhysX/FluidX3D)
- `lbm.u.write_device_to_vtk()` などの書き出し関数は「GPU から CPU の RAM へデータを引き出してから HDD に書く」。体積データのファイルは 1 つで数十 GB になりうる、`lbm.F` の全体コピーは遅い、と注意書きがある。一部の値だけが欲しい場合は `read_from_device()` を使って個別に読むよう勧めている — [FluidX3D DOCUMENTATION.md](https://github.com/ProjectPhysX/FluidX3D/blob/master/DOCUMENTATION.md)
- v2.13 でマルチスレッド化により書き出しが約 2 倍速くなり、v3.3 でチャンク単位の書き込みによりメモリ使用量と時間が減った。checkpoint/restart の記述は README と DOCUMENTATION のどちらにも見当たらない — [FluidX3D README](https://github.com/ProjectPhysX/FluidX3D)

**Oceananigans.jl（MIT）**
- 出力ライタは 3 種類 — [Oceananigans docs source: output_writers.md](https://github.com/CliMA/Oceananigans.jl/blob/main/docs/src/simulations/output_writers.md)
  - `NetCDFWriter`（NCDatasets.jl を使う）
  - `JLD2Writer`
  - `Checkpointer`（JLD2 形式）
  - 出力スケジュールは `TimeInterval`、`IterationInterval`、`WallTimeInterval`、`AveragedTimeInterval` から選ぶ。
  - 部分領域や断面は `indices` で、配列の型は `array_type` で指定する。既定では `Array{Float64}` に変換して書く。
  - 出力時刻にちょうど合うように時間刻みを自動で短くする。
- `Checkpointer` について — [Oceananigans docs source: checkpointing.md](https://github.com/CliMA/Oceananigans.jl/blob/main/docs/src/simulations/checkpointing.md)
  - 保存するのは prognostic state（場、時計、time stepper の状態、output writer の状態、粒子など）だけで、設定は保存しない。
  - 再開するには同じ grid、境界条件、forcing で同じシミュレーションを作り直し、`run!(simulation, pickup=true)` を呼ぶ。
  - `cleanup=true`、`WallTimeInterval(30minute)`、`checkpoint_at_end=true`、`set!(simulation; checkpoint=...)` が使える。
- NetCDF と Zarr は package extension（`OceananigansNCDatasetsExt`、`OceananigansZarrExt`）として分離されている。Makie も extension — [Oceananigans Project.toml](https://github.com/CliMA/Oceananigans.jl/blob/main/Project.toml)

**Trixi.jl（MIT）**
- 解は HDF5（`.h5`）に出力する。ParaView/VisIt で見るには、別パッケージの Trixi2Vtk で `.vtu`（または `format=:vti` で一様格子の `.vti`）に変換する — [Trixi.jl docs source: visualization.md](https://github.com/trixi-framework/Trixi.jl/blob/main/docs/src/visualization.md)
- GSoC の課題ページには「ParaView での可視化は計算終了後の後処理（Trixi2Vtk）でしかできない」とあり、Catalyst API で実行中の並列計算に接続することを目標に挙げている — [Julia GSoC: Trixi](https://julialang.org/jsoc/gsoc/trixi/index.html)（掲載年は未確認）
- その成果とみられる ParaViewCatalyst.jl がある — [trixi-framework/ParaViewCatalyst.jl](https://github.com/trixi-framework/ParaViewCatalyst.jl)
  - MIT ライセンス。v0.1.0 が 2024-12、最終 push は 2026-12-07（gh api で確認）。
  - API は `catalyst_initialize` / `catalyst_execute(node)` / `catalyst_finalize`。データは Conduit Blueprint のノードで渡し、Catalyst 本体は Catalyst_jll で配布される。
  - ただし Trixi.jl の Project.toml の weakdeps には入っていないので、Trixi 本体との統合は未確認。

**WaterLily.jl（MIT、GPU 対応の直交格子 IB 法）**
- I/O は package extension で提供している — [WaterLily.jl Project.toml / ext](https://github.com/WaterLily-jl/WaterLily.jl/tree/main/ext)
  - JLD2 拡張: `save!(fname, sim)` は `p`、`u`、`t`、`it` を `Array(...)` でホストにコピーしてから `jldsave` する。`load!(sim, Val(:jld2); scale)` は格子サイズの違いを検出し、補間して読み込める（解像度を変えて再開できる）。
  - WriteVTK 拡張: `vtkWriter(...)` と `save!(w, sim)` が `.pvd` 時系列を作る。出力する属性は `Dict{String,Function}` で指定し、既定は Velocity と Pressure（`Array` 変換後）。
  - ReadVTK 拡張: `load!(sim, Val(:pvd))` で VTK から再開できる。

**WriteVTK.jl / VTKHDF**
- WriteVTK.jl v1.22.0（2026-06）で `vtk_grid` の `parallel_compression`（スレッド並列での圧縮）が追加された — [WriteVTK v1.22.0 release](https://github.com/JuliaVTK/WriteVTK.jl/releases/tag/v1.22.0)
- VTKHDF への対応は issue #125（2023-05）と #130（2023-12、時系列）が open のままで、未実装 — [WriteVTK issue #125](https://github.com/JuliaVTK/WriteVTK.jl/issues/125), [#130](https://github.com/JuliaVTK/WriteVTK.jl/issues/130)
- VTK 側は 9.4 で VTKHDF の writer を追加した。実装状況ページでは、ImageData、UnstructuredGrid、PolyData、PartitionedDataSetCollection、MultiBlock の読み書き、時系列、圧縮に対応している。ただし ImageData の「extent を使った並列書き込み」は未対応 — [VTKHDF Implementation Status](https://docs.vtk.org/en/latest/vtk_file_formats/vtkhdf_file_format/vtkhdf_status.html), [VTK 9.4 release note](https://docs.vtk.org/en/latest/release_details/9.4/add-vtkHDFWriter.html)
- Julia Discourse では、WriteVTK の XML 出力から HDF5.jl で直接書く VTKHDF に移ったら速くなった、という利用者の報告がある — [Julia Discourse](https://discourse.julialang.org/t/how-to-generate-a-correct-vts-grid-using-writevtk-jl/122022)（検索要約のみで、本文は未確認）

### Inferences
- 報告されている問題は 3 種類に分けられる。
  - (1) GPU→ホスト転送とファイルサイズ: NekRS/SENSEI、FluidX3D。in situ を選ぶ動機になっている。
  - (2) GPU とホストの状態の不整合による restart の不具合: OpenLB。
  - (3) 「再開には設定を作り直す必要がある」という restart の可搬性の制約: Oceananigans、waLBerla pe。
- Julia の GPU コード（WaterLily、Oceananigans）は、どれも「`Array(...)` でホストにコピーしてから JLD2/VTK に書く」という単純な作りで、I/O 関係の依存は extension に分けている。LatticeBoltzmann.jl の `write_vti` も同じ流れ（ホストにコピーしてから書く）なので、同じパターンに揃えやすい。
- LBM は直交一様格子なので、VTK の ImageData（`.vti`）か VTKHDF の ImageData が最も軽い形式になる（点の座標を持たなくてよい）。Trixi2Vtk が `:vti` を選べるのも同じ理由と考えられる。

### Gaps
- NekRS 本体の checkpoint 形式（ADIOS2 を使うか）と、OpenFOAM の ADIOS2 書き出しモジュールが現在どうなっているかは未確認。
- waLBerla の Catalyst/Ascent 対応と、OpenLB の GPU 実行時の VTK 出力の挙動（毎回ホストと同期するか）は、ドキュメントで確認できなかった。
- 「GPU→ホスト転送が全体の何 % を占めるか」を数値で示した一次資料（NekRS/SENSEI 論文の本文など）は読めておらず、定量値は未確認。

---

## A2. 動向: GPU 上での in situ 処理、圧縮、ML 学習へのストリーミング

### Takeaway
2025〜2026 年の中心は、Catalyst 2 / Ascent でデバイスポインタをコピーせずに渡す（zero-copy の）GPU 上での in situ 処理と、ADIOS2 の operator（ZFP/SZ3）による誤差を制御した非可逆圧縮、ADIOS2 SST などを使ったオンライン学習へのストリーミングの 3 つ。ただし Julia から使える範囲はまだ狭く、ParaViewCatalyst.jl（ホストメモリ前提と思われる）と ADIOS2.jl が入口になる。

### Cited Findings
- Catalyst 2.0 は「GPU 上のシミュレーションデータを zero-copy で渡す」機能を持つ — [Catalyst docs: GPU-Resident Workflows](https://catalyst-in-situ.readthedocs.io/en/latest/gpu_workflows.html)
  - Conduit の `set_external()` でデバイスポインタを渡すと、ParaView 側が CUDA Driver API や ROCm で配列ごとにデバイス上かどうかを判定し、Viskores のパイプラインに回す。
  - `catalyst_initialize` で `--viskores-device=` に CUDA/HIP/Kokkos/OpenMP/TBB を指定する。
  - `catalyst_execute` の前に `cudaDeviceSynchronize()` を呼ぶ必要がある。
  - 通常の ParaView フィルタを使うと暗黙に device→host コピーが起きるので、`VTKm` で始まるフィルタを使う。
  - 接続情報配列の終端ポインタを渡さないと、その配列だけがホストへコピーされる。
- Ascent は ECP ALPINE で開発された軽量な in situ ライブラリで、VTK-m を使って GPU 上で可視化処理を行う。OpenGL を必要としない — [Ascent tutorial (OLCF 2023)](https://www.olcf.ornl.gov/wp-content/uploads/Ascent_Tutorial_Sep2023.pdf)（旧情報: 2023）, [ATPESC 2025 Ascent slides](https://extremecomputingtraining.anl.gov/wp-content/uploads/sites/96/2025/08/Ascent-Flyweight-In-Situ-Visualization-and-Analysis-for-HPC-Simulations_ATPESC-2025.pdf)
- ADIOS2 は圧縮を operator として変数ごとに付けられる — [ADIOS2 Operators](https://adios2.readthedocs.io/en/latest/operators/operators.html), [CompressorZFP](https://adios2.readthedocs.io/en/latest/operators/CompressorZFP.html)
  - ZFP の誤差は accuracy/rate/precision で指定する。
  - SZ3 は誤差の上限を保証する非可逆圧縮で、accuracy だけ指定すると既定は絶対誤差（ABS）。1〜4 次元の配列に対応する。
- 大規模な 3D CFD データの圧縮研究では、SZ が ZFP より約 2 倍高い圧縮率を出したと報告している。ZFP は滑らかな 2D/3D の場に向くとされる — [arXiv:1903.07761](https://arxiv.org/pdf/1903.07761)（旧情報: 2019）
- 2025 年のワークショップ報告によると、SZ/ZFP のような高度な非可逆圧縮器を実際に使う研究者はまだ少ない（気候分野が中心の報告）— [arXiv:2503.20031](https://arxiv.org/html/2503.20031v1)
- ML 学習へのストリーミング:
  - PIConGPU（プラズマ）は ADIOS2 の SST エンジンでシミュレーションのデータを並列ファイルシステムを通さずに ML 学習へ流し、Frontier で in transit 学習を行った — [arXiv:2501.03383](https://arxiv.org/html/2501.03383v3), [arXiv:2410.00178 Streaming Data in HPC Workflows Using ADIOS](https://arxiv.org/pdf/2410.00178)
  - nekRS のオンライン学習デモ（ALCF）は、ソルバーと学習を同じ GPU ノードで動かし、CPU 上のデータベース（SmartSim 系）に 10 ステップごとにデータを送る — [ALCF Sim-AI workshop 2023](https://www.alcf.anl.gov/sites/default/files/2024-01/Sim-AI_Fall23Workshop.pdf)（旧情報: 2023）
  - ATPESC 2025 は、シミュレーションと AI をつなぐ道具として SmartSim、Dragon、DataSpaces、ADIOS2 を並べている — [ATPESC 2025 Tools to Couple Simulation and AI](https://extremecomputingtraining.anl.gov/wp-content/uploads/sites/96/2025/08/Tools-to-Couple-Simulation-and-Al_ATPESC-2025.pdf)
- Julia から使える道具:
  - ADIOS2.jl（eschnett）は v1.6.0（2026-11）まで継続的にリリースされている — [eschnett/ADIOS2.jl](https://github.com/eschnett/ADIOS2.jl)
  - ParaViewCatalyst.jl は前項 A1 のとおり。

### Inferences
- FluidX3D の「VRAM 上で直接描画する」方式と、Catalyst 2 / Ascent の「デバイスポインタを zero-copy で渡す」方式は、どちらも「GPU から体積データを出さない」という同じ答えになっている。Julia の LBM では、Makie（GLMakie）でホストへ間引き・断面だけをコピーしてライブ表示する方法が、実装コストに対して最も効果が大きいと考えられる。
- LBM の分布関数 f（D3Q19 で 19 成分）は macroscopic 量の約 5 倍の量がある。可視化出力は ρ と u に限り、f は checkpoint のときだけ書くのが定石である（FluidX3D も可視化出力に f を出していない）。非可逆圧縮は可視化用の ρ/u には使えるが、ビット単位の再現が要る restart には使えない。

### Gaps
- ParaViewCatalyst.jl が Catalyst 2 の GPU zero-copy 経路（CuArray のポインタを `set_external` で渡すこと）に対応しているかは未確認。
- nekRS-ML が ADIOS2 でストリーミングしているかどうかは確認できなかった（見つかった資料はデータベース方式のデモだけ）。
- Zarr を CFD の checkpoint に使っている例は Oceananigans の extension 以外に見つからなかった。

---

## A3. Julia GPU LBM パッケージ向けの、最小で効果の大きい I/O 構成

### Takeaway
既存の Julia 勢（WaterLily、Oceananigans、Trixi）の慣行と、VTK・preCICE の要件から、次の 4 層で十分と考えられる。
1. 可視化用の書き出し: 既存の `write_vti`/`write_pvd`(公開済み)を広げる。必要に応じて WriteVTK の extension にし、将来は HDF5.jl で VTKHDF を書く。
2. ビット単位で再現できる restart: JLD2 か HDF5 に f、時刻、ステップ数、モデルのパラメータを保存する。
3. Makie によるライブ表示: 既存の extension を使う。
4. preCICE の implicit 連成用のメモリ内 checkpoint: device→device のコピー。

### Cited Findings
- WaterLily は JLD2、WriteVTK、ReadVTK、Makie、Plots をすべて weak dependency と extension にしていて、checkpoint は `Array(...)` でホストにコピーしてから `jldsave` する。解像度を変えての再開（`scale`）にも対応している — [WaterLily.jl ext](https://github.com/WaterLily-jl/WaterLily.jl/tree/main/ext)
- Oceananigans は JLD2 の `Checkpointer` を本体に、NetCDF と Zarr を extension に置いている。restart は「設定は作り直し、prognostic state だけを復元する」方針で、`WallTimeInterval` によるジョブ時間制限への対応と古いファイルの `cleanup` を備える — [Oceananigans checkpointing.md](https://github.com/CliMA/Oceananigans.jl/blob/main/docs/src/simulations/checkpointing.md), [Project.toml](https://github.com/CliMA/Oceananigans.jl/blob/main/Project.toml)
- JLD2.jl は v0.6.8（2026-12-17）まで活発に更新されている — [JLD2.jl releases](https://github.com/JuliaIO/JLD2.jl/releases)
- WriteVTK はまだ VTKHDF を書けない（issue #125/#130 が open）。VTK/ParaView 側は VTKHDF の ImageData の時系列と圧縮の読み書きに対応している — [WriteVTK #125](https://github.com/JuliaVTK/WriteVTK.jl/issues/125), [VTKHDF status](https://docs.vtk.org/en/latest/vtk_file_formats/vtkhdf_file_format/vtkhdf_status.html)
- OpenLB の GPU checkpoint の不具合例は、「save/load がどちらの側のデータを読み書きするか」を API で明示しないと、GPU とホストで状態がずれることを示している — [OpenLB forum](https://www.openlb.net/forum/topic/check-point-using-gpu/)（旧情報: 2023）
- preCICE の implicit 連成では、ソルバーが `saveOldState`/`reloadOldState` を実装し、「同じ入力に対して同じ出力を返す」ように 1 回の連成反復を純粋な関数にする必要がある。1 時間ステップより前まで戻れることも求められる — [preCICE docs: Step 6 Implicit coupling](https://github.com/precice/precice.github.io/blob/master/content/docs/couple-your-code/step-by-step/implicit-coupling.md)

### Inferences
推奨する構成（優先度順。LatticeBoltzmann.jl の現状を踏まえた案）:
1. **restart（最優先）**: `save_state(path, sim)` / `load_state!(sim, path)` を JLD2 の extension として用意する。
   - 保存するもの: 生の f（FP16S/FP16C で格納している場合はその格納形式のまま）、ステップ数・時刻、ScalarField や ThermalFlow の分布、乱流モデルの状態、パラメータのハッシュ。
   - 設定は保存せず Oceananigans 式に作り直す。読み込み時は形状、格子モデル、格納形式を照合する。
   - GPU の場合は `Array(f)` でホストにコピーして保存し、読み込み時は `copyto!` で戻す。
   - 随伴計算のコード（`checkpointing.jl`）がすでに「前進ステップは決定的で、再計算するとビット単位で一致する」ことを前提にしているので、restart も同じ性質を試験できる（保存→読み込み→N ステップ進めた結果がビット単位で一致すること）。
2. **可視化出力**: 既存の `write_vti`/`write_pvd`(export 済み)を広げる。scalar、temperature、vorticity も出せるようにし、領域の一部（`indices` 相当）を切り出せるようにする。WriteVTK を extension にするかどうかは、手書き実装を保守し続けられるかで決める。大規模計算用には HDF5.jl で VTKHDF の ImageData（時系列・圧縮つき）を書く extension を後から追加する。
3. **ライブ表示**: 既存の Makie extension で、N ステップごとに断面か間引いた場だけをホストへコピーして Observable を更新する。体積全体をコピーすることは避ける。
4. **preCICE 用のメモリ内 checkpoint**: 上の 1 とは別に、デバイス上で f をダブルバッファにしてコピーするだけの `store!`/`revert!` を用意する（WaterLilyPreCICE と同じ設計、B2 参照）。
5. ADIOS2、Catalyst、Ascent は需要が確認できるまで追加しない（Julia 側の GPU zero-copy 経路は未確認のため）。

### Gaps
- 128^3〜512^3 規模で JLD2 と HDF5.jl と ADIOS2.jl の書き込み速度を比べた Julia 側のベンチマークは見つからなかった。

---

## B1. preCICE の現状（2025〜2026）: バージョン、アダプタ、Julia バインディング、LBM での使用例

### Takeaway
preCICE は v3 系が年に 2 回ほどのペースで出ており、最新は v3.5.0（2026-11-11）。Julia バインディングの PreCICE.jl は preCICE 本体と同じ版番号で追随している（v3.5.0、2026-11-12）。ただしシステムにインストールした libprecice が必要（JLL はない）。公式・準公式の LBM アダプタは Palabos の実験的な FSI アダプタ（第三者製）だけ。Julia の直交格子ソルバーを preCICE で連成した最も近い先例は WaterLilyPreCICE（未登録、開発途中）。

### Cited Findings
**リリース履歴（GitHub releases、gh api で確認）**
- preCICE 本体: v3.0.0（2024-02-01）、v3.1.0（2024-04-05）、v3.2.0（2025-04-01）、v3.3.0（2025-10-08）、v3.3.1（2026-01-14）、v3.4.0（2026-04-02）、v3.4.1（2026-04-21）、v3.5.0（2026-11-11）— [precice/precice releases](https://github.com/precice/precice/releases)
- **v3.2**（2025-04）— [Highlights v3.2](https://precice.discourse.group/t/highlights-of-the-new-precice-release-v3-2/2410)
  - 実験的機能: 固定の頂点 ID ではなく一時的な座標で読み書きする just-in-time data mapping と、`allow-remeshing="true"` によるメッシュ全体の置き換え（parallel 連成のみ）。
  - waveform iteration が quasi-Newton と Aitken に対応し、implicit 方式では `substeps="True"` が既定になった。
  - C++ API がエラー時に中断（abort）せず `precice::Error` を投げるようになった。
- **v3.3**（2025-10）— [Highlights v3.3](https://precice.discourse.group/t/highlights-of-the-new-precice-release-v3-3/2636)
  - ツールが preCICE CLI（`pip install precice-cli`）にまとまった。
  - プロファイリングの `api` モードが追加され、結果を SQLite に統合できる。
  - MPI なしでビルドでき、その場合はループバックのソケットを使う。
  - MSYS2 での Windows 対応が改善した。
- **v3.4**（2026-04）— [Highlights v3.4](https://precice.discourse.group/t/highlights-of-the-new-precice-release-v3-4/2932)
  - PU-RBF マッピングが Kokkos/Kokkos-Kernels 経由で OpenMP、CUDA、HIP、SYCL、複数 GPU と MPI に対応した（consistent のみ）。
  - 軸方向の幾何マルチスケール写像が 1D-2D と 2D-3D に対応した。
  - bounds-aware な quasi-Newton が入った。
- **v3.5**（2026-11）— [v3.5.0 release notes](https://github.com/precice/precice/releases/tag/v3.5.0), [Highlights v3.5](https://precice.discourse.group/t/highlights-of-the-new-precice-release-v3-5/3095)
  - conservative な PU-RBF も Kokkos で GPU 上で動くようになった。
  - `<export:vtu mesh="Fluid"/>` で書き出すメッシュを選べるようになった。
  - メッシュのフィルタ・統合が速くなり、初期化と remeshing 後の再初期化が 2〜7 倍速くなった。
  - 全チュートリアルがシステムテストになった（「手動で応用ケースを試験しない初めてのリリース」）。
  - Ubuntu 24.04 LTS が下限になった。
- 2021〜2023 年時点の FAQ: preCICE 自体は GPU を使わず、連成データは GPU→CPU に移す必要がある。GPU のバッファへ直接アクセスする案（issue #1146）がある。大域 RBF の GPU 化は Ginkgo（PR #1581、v3.0 向け）で入った。issue #1146「Allow direct access to data buffers for GPGPU support」は 2026-12 時点でも open（gh api で確認） — [preCICE Discourse FAQ: GPUs](https://precice.discourse.group/t/can-precice-be-used-with-gpus-or-other-accelerator-cards/822)（旧情報: 2021/2023）
- preCICE v3 とそのエコシステムについてのポスター（Stuttgart, 2026-03）— [Zenodo 18816001](https://zenodo.org/records/18816001)

**アダプタ**（公式一覧）— [preCICE Adapters overview](https://precice.org/docs/adapters/overview/)
- 公式: CalculiX、code_aster、deal.II、DuMuX、DUNE、FEniCS（legacy）、FEniCSx、Nutils、OpenFOAM、SU2（「Maintainer needed」）。
- 第三者製: Palabos（Univ. Stuttgart、FSI、「Experimental」、コードは個人 fork）、ExaDG、G+Smo、FEBio、LIGGGHTS、MercuryDPM、OpenFAST、OpenRadioss、LS-DYNA、MBDyn、Ansys Fluent など。
- 一覧には LBM と明記されたアダプタも、Julia で書かれたアダプタも載っていない。

**チュートリアル**（develop ブランチ）
- flow-over-heated-plate（CHT）— [precice/tutorials](https://github.com/precice/tutorials/tree/develop/flow-over-heated-plate)
  - 2D、serial-implicit 方式と Aitken で連成する。fluid が熱流束を読み、solid が温度を読む。
  - fluid 側: OpenFOAM（buoyantPimpleFoam）、SU2。
  - solid 側: OpenFOAM（laplacianFoam）、FEniCS、FEniCSx、Nutils、DUNE-Fem、MFEM。CalculiX は温度を節点、熱流束を面中心で扱うので、2 つのメッシュを使う別のチュートリアルがある。
- perpendicular-flap（FSI）— [precice/tutorials perpendicular-flap](https://github.com/precice/tutorials/tree/develop/perpendicular-flap)
  - fluid 側: openfoam、su2、nutils、fake。
  - solid 側: calculix、dealii、dune、fenics、nutils、openfoam、solids4foam、fake。
- Julia の参加者を含むチュートリアルは resonant-circuit（`coil-julia`、`capacitor-julia`）だけ — [precice/tutorials resonant-circuit](https://github.com/precice/tutorials/tree/develop/resonant-circuit)

**PreCICE.jl**
- 一般レジストリに登録済みで、`] add PreCICE` で入る。
- 版番号の最初の 2 桁が対応する preCICE のメジャー・マイナー版を表す。
- preCICE をシステムにインストールしておく必要がある。見つからない場合は `LD_LIBRARY_PATH` か `PRECICE_JL_BINARY` を設定して `build PreCICE` し直す。libstdc++ の版が合わないことによる GLIBCXX エラーの対処も README に書かれている。
- 当初の設計は学士論文（Kharitenko）。
- 以上の出典: [PreCICE.jl README](https://github.com/precice/PreCICE.jl), [preCICE docs: Julia bindings](https://www.precice.org/installation-bindings-julia)
- リリース: v3.3.0（2025-10-09）、v3.4.0（2026-04-09）、v3.5.0（2026-11-12）。
  - v3.5.0 の変更は「システムテストを起動するワークフローの追加」だけ。
  - ライセンスは LGPL-3.0（GitHub API、LICENSE ファイル）。README のバッジは「GNU GPL」と表示しているが、LICENSE ファイル本体は LGPL v3。
  - stars は 14、open issues は 8。
  - Project.toml には依存パッケージがなく（compat は julia 1.10）、`deps/build.jl` で共有ライブラリを探す方式で、`preCICE_jll` は存在しない（JuliaBinaryWrappers に該当リポジトリがない）。
  - 以上の出典: [PreCICE.jl releases](https://github.com/precice/PreCICE.jl/releases), [Project.toml](https://github.com/precice/PreCICE.jl/blob/develop/Project.toml)

**LBM と preCICE の連成例**
- Camps Santasmasas（Manchester）は、GPU 上の自作 LBM ソルバー（GASCANS）と CPU 上の OpenFOAM を preCICE で双方向に連成した（都市風の zonal 計算）。
  - （以下 3 点は検索要約のみで、抄録・学位論文の本文は未読）preCICE の parallel-explicit 方式でデータ転送と時間刻みを処理し、GASCANS 用と OpenFOAM 用の preCICE アダプタを作った（OpenFOAM アダプタは重なり領域での体積連成に拡張）— [COUPLED 2019 abstract](https://congress.cimne.com/coupled2019/admin/files/fileabstract/a72.pdf)（旧情報: 2019）, [PhD thesis 2021](https://research.manchester.ac.uk/en/studentTheses/hybrid-gpu-cpu-navier-stokes-lattice-boltzmann-method-for-urban-w/)（旧情報: 2021）
  - 雑誌論文: Fluids 7(6) 181 (2022)、DOI 10.3390/fluids7060181（本文は未確認）。
  - preCICE のコミュニティプロジェクト一覧にも掲載されている — [preCICE community projects](https://precice.org/community/projects/)
- Steady-State Anderson Accelerated Coupling of LBM and Navier–Stokes Solvers（Computation 2016）は LBM と NS の連成に Anderson 加速を使った研究 — [MDPI Computation 4(4) 38](https://www.mdpi.com/2079-3197/4/4/38)（旧情報: 2016。preCICE を使ったかどうかは本文未読のため未確認）
- 2025〜2026 年に「LBM + preCICE」で FSI や CHT を扱った論文は、arXiv の検索では見つからなかった。

**Julia での先例: WaterLilyPreCICE**（Marin Lauber, MIT、2024-11 作成、最終 push 2026-02）
- PreCICE.jl で WaterLily.jl（GPU 対応の IB 法）を CalculiX と G+Smo に連成する。
- 例題: Turek–Hron、perpendicular-flap、inverted flag、rubber airfoil、0D Windkessel と CalculiX の組み合わせ。
- IB 法なので流体側に界面メッシュがない。そこで次の 2 通りの方法をとる。
  - (1) 三角形分割した表面メッシュを流体側で持ち、面ごとの力を計算して構造側へ渡す（3D 固体向けの推奨法）。
  - (2) CalculiX/G+Smo の場合は、構造側から界面メッシュを受け取る（シェル・膜向け）。
- 状態は `Store` 型の `store!`/`revert!` で保存・復元し、`requiresWritingCheckpoint`/`requiresReadingCheckpoint` に応じて呼ぶ。
- README には「開発途中でレジストリ未登録」とある。
- 出典: [marinlauber/WaterLilyPreCICE](https://github.com/marinlauber/WaterLilyPreCICE)

### Inferences
- PreCICE.jl はメンテナンスが続いている（preCICE 本体のリリースから数日〜1 週間以内に版を合わせ、システムテストに組み込まれた）。ただし利用者は少なく（stars 14）、JLL がないので、Julia パッケージの依存関係として「入れれば動く」状態にはなっていない。LatticeBoltzmann.jl で使うなら、weak dependency と extension（`LatticeBoltzmannPreCICEExt`）にして、libprecice のインストールは利用者に任せる形が現実的。
- PreCICE.jl は LGPL-3.0 で、ccall で動的リンクするだけなので、MIT ライセンスの LatticeBoltzmann.jl から weak dependency として使うのに支障は小さいと考えられる。法的な判断ではなく、README の GPL 表記との食い違いは上流に確認した方がよい。
- WaterLilyPreCICE と LatticeBoltzmann.jl は構造が近い（直交格子、GPU、物体をメッシュで与える）。CAD regions、interpolated bounce-back と `wall_force` を、「三角形メッシュの頂点・面を preCICE のメッシュとして登録し、面ごとの力を書いて変位を読む」形に置き換えれば、同じ設計をほぼそのまま使える。
- preCICE の公式一覧に LBM アダプタがほとんどない（Palabos が実験的なものだけ）ことは、Julia の LBM が preCICE 対応を出せば差別化になることを示している。

### Gaps
- Palabos アダプタの開発状況と、それを使った論文は確認できなかった（AGPL のためコードは読んでいない）。
- waLBerla、OpenLB、Lettuce に preCICE 対応があるかは、GitHub と Web の検索では見つからなかった。「存在しない」とまでは確認できていない。
- MUI の 2024〜2026 年の版と活動状況は、検索要約（CoSeC Software Spotlight 2026-03）しか見ていない。

---

## B2. 流体ソルバー側に求められること（界面メッシュ、implicit 連成、マッピング）と GPU ソルバーでの落とし穴

### Takeaway
流体側に必要なのは 4 つ。(1) 界面の点群（頂点）を preCICE に登録する。(2) 時間窓ごとに read → 1 ステップ計算 → write → `advance` のループを回す。(3) implicit 連成では状態を保存・復元できる決定的なソルバーにする。(4) 並列で動く参加者は read を consistent、write を conservative で使う。GPU ソルバーでの主な落とし穴は、界面データのホスト経由の移動、checkpoint のデバイス内コピー、固定格子 LBM で物体が動くときの扱い（refill と移動する壁）の 3 つ。

### Cited Findings
- **API の流れ**: ループの各反復は次の順で進む — [implicit-coupling.md](https://github.com/precice/precice.github.io/blob/master/content/docs/couple-your-code/step-by-step/implicit-coupling.md)
  1. `requiresWritingCheckpoint()` なら `saveOldState()`。
  2. `dt = min(getMaxTimeStepSize(), solverDt)`。
  3. `readData(mesh, data, vertexIDs, dt, values)`。
  4. 1 ステップ計算する。
  5. `writeData(...)`。
  6. `advance(dt)`。
  7. `requiresReadingCheckpoint()` なら `reloadOldState()`、そうでなければ時間を進める。
  - 最初の連成反復で checkpoint の書き込みを求められ、収束しなかった反復ごとに読み込みを求められる。
  - explicit 方式ではどちらも常に false を返す。
  - これらの関数を呼ばずに implicit 方式を設定するとエラーになる。
  - quasi-Newton が正しく動くには、反復が「同じ入力なら同じ出力」の関数である必要がある。
- **マッピング** — [preCICE docs: mapping.md](https://github.com/precice/precice.github.io/blob/master/content/docs/configuration/basics/mapping.md)
  - 各参加者は自分のメッシュを `provide-mesh` で定義し、相手のメッシュを `receive-mesh` で受け取る。
  - 写像の方法は nearest-neighbor、nearest-projection、RBF など。
  - `conservative` は力のような総量を保存する。`consistent` は温度・変位のような示強量を補間する。`scaled-consistent-surface/volume` もある。
  - 写像はすべて `advance` の中で実行される。
  - 並列で動く参加者には read-consistent と write-conservative しか使えない。
  - just-in-time mapping を使えば片方のメッシュを実行時に変えられる。
- **CHT のデータの種類**（OpenFOAM アダプタ）— [openfoam-adapter docs/config.md](https://github.com/precice/openfoam-adapter/blob/develop/docs/config.md)
  - Dirichlet–Neumann: 片方が `Temperature`、もう片方が `Heat-Flux` を読み書きする。
  - Robin–Robin: 両方が `Sink-Temperature` と `Heat-Transfer-Coefficient` を読み書きする。
  - 温度を読む界面は `fixedValue`、熱流束を読む界面は `fixedGradient`、Robin は `mixed` で受ける。
  - subcycling では、preCICE は時間窓の終わりの瞬間値だけを取り出す、という注意がある。
- **GPU との関係**
  - preCICE 本体で GPU 上で動くのは写像だけ。大域 RBF は Ginkgo 経由（v3.0 から、FAQ による）、PU-RBF は Kokkos 経由（consistent は v3.4、conservative は v3.5 から）。API でやりとりする配列はホストのメモリのままで、GPU のバッファに直接アクセスする案（issue #1146）は 2026-12 時点で open — [issue #1146](https://github.com/precice/precice/issues/1146), — [Highlights v3.4](https://precice.discourse.group/t/highlights-of-the-new-precice-release-v3-4/2932), [Highlights v3.5](https://precice.discourse.group/t/highlights-of-the-new-precice-release-v3-5/3095), [preCICE FAQ GPUs](https://precice.discourse.group/t/can-precice-be-used-with-gpus-or-other-accelerator-cards/822)（旧情報: 2021/2023）
  - 2023 年の FAQ の補足によると、preCICE の負荷は「界面の自由度 / ソルバーの自由度」の比とともに増えるので、GPU でソルバーが速くなるほど CPU 上の preCICE がボトルネックになりうる — [preCICE FAQ GPUs](https://precice.discourse.group/t/can-precice-be-used-with-gpus-or-other-accelerator-cards/822)
- **IB/直交格子ソルバーの扱い**: WaterLilyPreCICE は、流体側で三角形の表面メッシュを持ち、面ごとの力を書き、変位を読む。nearest-neighbor 写像を使うには構造側のメッシュと節点を一致させる — [WaterLilyPreCICE README](https://github.com/marinlauber/WaterLilyPreCICE)
- **LatticeBoltzmann.jl の現状**（リポジトリのコミット 4473d4c 時点で確認）
  - `ScalarField` の `set_wall_flux!` は、関数・配列・数値のいずれかで固体節点ごとの壁流束を受け取れる。
  - `ThermalFlow` の `WallHeatFlux(q)` はスカラー（一様な値）として定義されている。
  - `heat_flux`、`boundary_flux`、`wall_force` はすでにある。

### Inferences
LBM 側で必要になる作業と落とし穴:
- **CHT（#192）**
  - 流体側は Dirichlet–Neumann なら「温度を読んで熱流束を書く」か「熱流束を読んで温度を書く」のどちらかになる。LBM の熱境界（WallTemperature/WallHeatFlux）は空間的に一様な値なので、界面の節点ごとの値を毎時間窓ごとに更新できる経路が必要。`ScalarField` の `set_wall_flux!` は節点ごとの値に対応しているが、更新のたびに演算子をホスト上で作り直す実装かどうかは未確認（`PoissonSolver` 版はホストで作り直してコピーすると docstring にある）。
  - 界面メッシュは「固体節点に隣接するリンクの中点」か「CAD の表面三角形の頂点」を `setMeshVertices` で登録する。`boundary_flux`/`heat_flux` の結果をその点ごとに集計して書く。
  - 熱流束（総量）を CAD 側の粗いメッシュへ渡す場合、並列実行では write-conservative しか使えないので、LBM 側でリンクごとの熱流束をそのまま書き、preCICE に conservative で集約させるのが自然。
- **FSI**
  - 物体が動く場合は interpolated bounce-back の壁速度を設定し、固体から流体に変わった節点の refill（分布関数の再初期化）が必要になる。WaterLily のような IB 法より手間がかかる。小変形なら「壁の位置は固定し、変位を壁速度にだけ反映する」近似から始める方法もある。
  - 力は `wall_force` をリンクごとに分解して表面三角形に割り当て、conservative で書く。
- **implicit 連成の checkpoint**
  - 1 時間窓の中で LBM は 1 ステップ以上の subcycle を回す（LBM の Δt は小さい）。反復のたびに f 全体を復元する必要がある。
  - GPU では `copyto!(f_saved, f)` のデバイス内コピーにすべきで、ホストを経由すると PCIe の往復が反復ごとに発生する。FP16S/FP16C の格納形式もそのままコピーすればよい。
  - 随伴計算のコードがすでに決定的な前進ステップ（節点ごとの書き込みだけで、リダクションなし）を前提にしているので、preCICE が求める「反復が純粋な関数である」ことはおおむね満たせる見込み。ただし `DistributedSimulation` の halo 交換や、乱流モデルなどの補助的な状態も checkpoint に含める必要がある。
- **界面データの転送量**: 界面の点の数は体積の節点数よりずっと少ないので、GPU→ホストのコピーは毎時間窓でも安い。問題になるのは界面が非常に大きい場合と、時間窓が LBM の 1 ステップと同じくらい短い場合（同期待ちが増える）。
- **時間刻み**: LBM の Δt は音速の制約で小さいので、構造側の時間窓 1 つの中で LBM が多数回 subcycle する構成になる。preCICE v3 の waveform と substeps（v3.2 から既定）を使えば、時間窓の中で補間した値を読める。
- **DistributedSimulation**: 各ランクが自分の担当する界面の点だけを登録する、並列参加者としての実装になる。マッピングの制約（read-consistent / write-conservative）はここで効いてくる。

### Gaps
- GPU の LBM と preCICE の implicit 連成（FSI）で、checkpoint のコストや収束の振る舞いを報告した一次資料は見つからなかった。Camps Santasmasas の研究は explicit 方式で、流体どうしの連成。
- LBM の固定格子で、preCICE の remeshing や just-in-time mapping を使って動く界面を扱った例は確認できなかった。

---

## B3. 代替手段（MUI、OpenPALM、Julia ネイティブの連成）

### Takeaway
汎用の連成ライブラリとしては preCICE がアダプタとチュートリアルの数で抜きん出ている。MUI はヘッダーのみの C++ ライブラリで（現在のリポジトリのライセンスは Apache-2.0）、Julia バインディングは確認できなかった。Julia ネイティブで分離型（partitioned）の FSI/CHT 連成基盤は見つからず、GridapFSI はモノリシック、Immersa.jl などは IB 法の一体型ソルバーである。

### Cited Findings
- MUI（Multiscale Universal Interface）は、ヘッダーのみの C++ ライブラリで、外部依存は MPI だけ。何をどう連成するかを規定しないプラグイン型の設計 — [Tang et al. JCP 2015 / arXiv:1411.1293](https://arxiv.org/pdf/1411.1293)（旧情報: 2015。論文当時は GPLv3 と記載）
- 現在の MxUI/MUI リポジトリのライセンスは Apache-2.0（GitHub API で確認）。2015 年の論文の GPLv3 から変わっている — [MxUI/MUI](https://github.com/MxUI/MUI)
- 2026-03 の CoSeC Software Spotlight によると、MUI は Brown、LBNL、STFC、IBM の共同開発で、MPMD 通信、固定の緩和と Aitken を備え、C/Fortran/Python のラッパーがある — [CoSeC Software Spotlight MUI March 2026](https://www.cosec.ac.uk/wp-content/uploads/2026/03/CoSeC_Software_Spotlight-MUI-March-2026-.pdf)（検索要約のみで、本文は未確認）
- GridapFSI.jl は Gridap 上の FSI ドライバ集で、実装されている例（解析解、elastic flag）はモノリシック — [gridapapps/GridapFSI.jl](https://www.github.com/gridapapps/GridapFSI.jl)。Gridap の FSI チュートリアルもある — [Gridap Tutorials fsi_tutorial](https://github.com/gridap/Tutorials/blob/v0.16.0/src/fsi_tutorial.jl)
- Immersa.jl（2026-12 arXiv）は自動微分できる 2D/3D の IB 法 FSI ソルバー — [arXiv:2612.15431](https://arxiv.org/pdf/2612.15431)（本文は未確認）
- SoRoLily は WaterLily とひずみベースの構造モデルを直接（preCICE を使わずに）双方向連成した — [arXiv:2612.14937](https://arxiv.org/pdf/2612.14937)（本文は未確認）
- OpenPALM については今回の検索で 2025〜2026 年の情報を得られなかった（Gaps 参照）。

### Inferences
- Julia の中で完結させるなら、Ferrite.jl/Gridap.jl の固体ソルバーと LatticeBoltzmann.jl を同じプロセスで動かし、自前で Aitken や IQN-ILS の固定点反復を書く方法もある。MPI も XML も要らない。ただし preCICE のマッピング、加速法、waveform、試験済みのチュートリアル資産を一から作り直すことになる。
- 現実的な順序は次のとおり。
  1. CHT は「同じプロセスで LBM と固体の熱伝導を一体で解く」方法で #192 を進める。固体の熱伝導は LBM（D2Q5/D3Q7 の ScalarField）でも、FV でも解ける。
  2. 外部の FEM と連成したい利用者向けに、preCICE の extension を任意の機能として出す。
- MUI は現在 Apache-2.0 なので、ライセンス上は MIT パッケージからも使いやすい。ただし Julia バインディングがなく、アダプタやチュートリアルの資産も preCICE に比べて少ないので、自分で書く量は多くなる。

### Gaps
- OpenPALM（CERFACS）の現在の版、ライセンス、Julia 対応は未調査。
- Ferrite.jl と preCICE、または Ferrite.jl と流体ソルバーを分離型で連成した事例は検索していない。
- MUI の Julia バインディングの有無は、上記の要約を見た範囲では確認できなかった。
