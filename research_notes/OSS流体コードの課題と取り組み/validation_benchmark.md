# OSS 流体コードの V&V・再現性・ベンチマーク (2025–2026 時点)

調査日: 2026-12-20。GitHub 上の CI 設定ファイルは調査日に取得した内容に基づく (ブランチ先頭で変わりうる)。GPL/AGPL のコード (OpenFOAM, Palabos, OpenLB, waLBerla/lbmpy, FluidX3D) はソースを読まず、公開ドキュメント・論文・Web ページだけを参照した。

## Q1. 主要コードは回帰テスト・検証スイート・参照データ・GPU CI をどう組織しているか。どんな問題が報告されているか

### Takeaway
「設定ファイルは本体リポジトリ、重いメッシュ・参照解は別リポジトリ／アーティファクト」という分離と、「GPU CI は専用の自前ランナー (Buildkite など) に載せ、ホスト型 CI は CPU のみ」という二層構造が主流。Julia 系 (Trixi.jl, Oceananigans.jl) は JuliaGPU/自前の Buildkite で CUDA・ROCm・Metal まで回している一方、Python 系 LBM (lettuce, XLB) や nekRS の GitHub Actions は GPU 経路を実行していない。

### Cited Findings

**SU2 (非 LBM, LGPL)**
- 回帰テストの設定ファイルは本体の `SU2/TestCases/` にあり、メッシュと解データは別リポジトリ `su2code/TestCases` に置く方針。ドキュメントには「スイートに含まれるが回帰テストではカバーされないケースもある」とある — [Running Regression Tests](https://su2code.github.io/docs_v7/Running-Regression-Tests), [su2code/TestCases](https://github.com/su2code/Testcases)
- GitHub Actions の `regression.yml` は、MPI/NoMPI/OpenMP × 通常/順方向 AD/逆方向 AD の 10 構成をビルドしたうえで、`vandv.py`、`tutorials.py`、`serial/parallel/hybrid_regression(_AD).py` を行列で実行する。テストブランチは `-c develop -t develop` で TestCases リポジトリと Tutorials リポジトリの develop を指す。ビルドと実行は日付タグ付きの固定 Docker イメージ (`ghcr.io/su2code/su2/build-su2:<日付>`) で行う。さらに Thread Sanitizer、Address Sanitizer、AD テープのテストもある — [regression.yml](https://github.com/su2code/SU2/blob/master/.github/workflows/regression.yml)
- develop への push 時は ARM64 ランナー (`ubuntu-24.04-arm`) でも同じ回帰テストを流す。ARM では `--werror` を外し、CPU アーキテクチャフラグを切り替えている — [regression-arm64.yml](https://github.com/su2code/SU2/blob/master/.github/workflows/regression-arm64.yml)
- 報告されている問題: GitHub Actions 上のエラーをローカルで再現しにくいこと (PR での指摘) と、tsan ジョブが develop 側の修正を待つまで失敗し続けたこと — [SU2 PR #2158](https://github.com/su2code/SU2/pull/2158)

**Trixi.jl (DG, MIT)**
- GPU テストは Buildkite で CUDA (`queue: cuda`)、AMDGPU (`rocm`)、Metal (`metal`) の 3 種類を回す。Julia 1.10 LTS と最古互換の依存版の組、Julia 1.13 と最新依存版の組の両方で走らせる (downgrade テスト)。`soft_fail: exit_status 3` を指定し、コミットメッセージに `[skip ci]` があればスキップする — [.buildkite/pipeline.yml](https://github.com/trixi-framework/Trixi.jl/blob/main/.buildkite/pipeline.yml)
- 外部 PR を Buildkite で走らせるには承認が要る。`BuildkiteApproval.yml` と `BuildkiteRelay.yml` という承認・中継用のワークフローがある — [Trixi.jl workflows](https://github.com/trixi-framework/Trixi.jl/tree/main/.github/workflows)
- 精度テストは各 elixir (例題スクリプト) を実行し、変数ごとの L2/L∞ 誤差を、テストコードに埋め込んだ浮動小数の参照値 (例: `linf=[9.577246529612893e-6, ...]`) と比べる。あわせて `@test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)` で型不安定に起因するアロケーションを検出し、想定外の警告出力も失敗扱いにする (無視する正規表現リストを保守している) — [test_tree_2d_euler.jl](https://github.com/trixi-framework/Trixi.jl/blob/main/test/test_tree_2d_euler.jl), [test_trixi.jl](https://github.com/trixi-framework/Trixi.jl/blob/main/test/test_trixi.jl)
- `hpc.yml`: 毎週金曜の cron でデフォルトブランチの全スケーリングベンチマーク (threads/MPI/GPU) を記録する。手動起動では PR 番号とレビュー済みコミット SHA を指定してその PR を HPC で走らせられる。`benchmark.yml` は手動起動で `benchmark/run_benchmarks.jl` を実行し、結果の Markdown をアーティファクトとして保存する — [hpc.yml](https://github.com/trixi-framework/Trixi.jl/blob/main/.github/workflows/hpc.yml), [benchmark.yml](https://github.com/trixi-framework/Trixi.jl/blob/main/.github/workflows/benchmark.yml)

**Oceananigans.jl (FV, MIT)**
- Buildkite の自前キュー (`Oceananigans-nautilus`) で、CPU と GPU の両方について「all tests」と Enzyme/Reactant テストを回す。ドキュメントのビルドにも GPU を使う。コメントには「Nautilus の GPU は古いので CUDA toolkit 12 に固定せざるをえない」とあり、ハードウェア世代が CI を制約していることが分かる。重い例題のビルドは main・タグ・ラベル付き PR に限る — [.buildkite/pipeline.yml](https://github.com/CliMA/Oceananigans.jl/blob/main/.buildkite/pipeline.yml)
- 回帰テスト (`test/regression/nonhydrostatic.jl`, `hydrostatic.jl`) は、Rayleigh–Bénard、熱泡、LES などを走らせ、JLD2 形式の「truth」チェックポイント (速度・トレーサー・時間積分の前段/現段の傾向項まで) と比べる。参照データは `DataDep("regression_truth_data_v6", ...)` で GitHub 上の別アーティファクトリポジトリからダウンロードする。版番号 (v6) を名前に含めて差し替えに対応しているが、URL の一部は貢献者個人のフォーク・作業ブランチを指しており、参照データの置き場所としては脆い (推論) — [nonhydrostatic.jl](https://github.com/CliMA/Oceananigans.jl/blob/main/test/regression/nonhydrostatic.jl), [data_dependencies.jl](https://github.com/CliMA/Oceananigans.jl/blob/main/test/setup/data_dependencies.jl)
- `report-main-failures.yml`: main 上のコミットの Buildkite ビルドが失敗し、かつそのステップが親コミットでは通っていた場合に、自動で issue を立て、マージ元 PR にコメントする。不安定テストと本物の退行を切り分ける仕組み — [report-main-failures.yml](https://github.com/CliMA/Oceananigans.jl/blob/main/.github/workflows/report-main-failures.yml)

**PyFR (FR/DG, BSD)**
- GitHub Actions は `python-publish.yml` のみで、テスト CI は GitHub 上に見えない (別基盤で回している可能性はある。未確認) — [PyFR workflows](https://github.com/PyFR/PyFR/tree/develop/.github/workflows)
- 例題は別リポジトリ PyFR-Test-Cases にあり、ドキュメントは「小規模な 2D/3D 例であり、スケーラビリティや性能研究向けではない」と明記している (2D Euler 渦、二重マッハ反射、Couette、非圧縮円柱、3D TGV など) — [PyFR examples](https://pyfr.readthedocs.io/en/latest/examples.html)

**nekRS / Nek5000 (SEM, BSD)**
- nekRS の CI は master への push と手動起動のみ。`ubuntu-22.04` 上で CPU ビルドし、ctest で `ethier`、`ethierRefine`、`lowMach` などの例題を回す。ホスト型ランナーなので GPU バックエンドは CI では検証されていない (推論) — [nekRS ci.yml](https://github.com/Nek5000/nekRS/blob/master/.github/workflows/ci.yml)

**OpenFOAM (GPL; ドキュメントと論文のみ参照)**
- ESI 版 (openfoam.com) のドキュメントには「Verification and Validation」ページがあり、層流・乱流・伝熱・燃焼などの分野別に、チュートリアルの予測を参照データと比べるケースへのリンク集になっている — [ESI V&V guide](https://www.openfoam.com/documentation/guides/v1912/doc/guide-verification-validation.html), [doc.openfoam.com verification-validation](https://doc.openfoam.com/2212/examples/verification-validation/)
- OpenFOAM Journal Vol.5 (2025) の論文 "Testing Strategies for OpenFOAM Projects" は「テストは OpenFOAM コミュニティでの新ソルバー・新機能開発の標準的な慣行にまだなっていない」と述べ、テストの設定の難しさとガイダンスの不足を指摘している。対策として、Catch2 を組み込む `foamUT` と、ベンチマーク・統合テストを回す OpenFOAM Benchmark Runner (OBR) を提案 — [OpenFOAM Journal 134](https://journal.openfoam.com/index.php/ofj/article/view/134)

**LBM 系**
- lettuce (PyTorch, MIT): CI 行列は `cpu`, `cu124`, `cu126`, `cu128`, `cu130` の各 extra を `ubuntu-latest` と `macos-latest` にインストールするが、統合テストはどの分岐でも `lettuce --no-cuda convergence` と `lettuce --no-cuda benchmark` を呼ぶ。CUDA wheel のインストールは検証しているが GPU 経路は実行していない。一方で、収束次数テストとベンチマークを CLI サブコマンドとして CI に入れている点は特徴的 — [lettuce CI.yml](https://github.com/lettucecfd/lettuce/blob/master/.github/workflows/CI.yml)
- XLB (JAX/Warp, Apache-2.0): GitHub Actions は `cla.yml`, `lint.yml`, `mkdocs.yml` のみで、テスト CI は GitHub 上に見えない。`tests/` ディレクトリ (backends, boundary_conditions, kernels など) と `run_backend_test_envs.py` は存在する — [XLB workflows](https://github.com/Autodesk/XLB/tree/main/.github/workflows), [XLB tests](https://github.com/Autodesk/XLB/tree/main/tests)。「メッシュ境界のマスカーにテストを作る」(issue #104, open) や「Warp バックエンドで勾配がゼロになる」(#161, open) のように、テストの欠落が issue として残っている — [XLB #104](https://github.com/Autodesk/XLB/issues/104), [XLB #161](https://github.com/Autodesk/XLB/issues/161)
- waLBerla/lbmpy (GPL/AGPL, FAU の自前 GitLab): CI はスクリプト `generateWorkflows.py` が生成するコンパイラ×ビルド設定の行列。`WALBERLA_BUILD_WITH_CUDA: "ON"` の変種ジョブと、`pystencils_walberla`/`lbmpy_walberla` の pytest がある。pystencils の GPU テストは `pytest.importorskip('pycuda')` で、GPU がない環境では自動スキップになる — [waLBerla workflows README](https://walberla.net/doxygen/md__2builds_2administration_2walberla-website_2walberla_2utilities_2workflows_2README.html), [pystencils test_gpu.py (旧版)](https://pages.i10git.cs.fau.de/pycodegen/pystencils/-/blob/3715b05090da53741c8d52ce519542c4d61502f9/tests/test_gpu.py)。GPU ランナーの実機種は未確認。
- OpenLB (GPL): Release 1.8 (2025-04) のリリースノートは「validation benchmark examples」と GPU 対応格子細分化の初期演算子を挙げる。Release 1.9 (2025-12) では 138 個の例題の大半を統一ケース形式にリファクタし、HIP/ROCm (AMD GPU) を暫定サポート — [OpenLB 1.8](https://www.openlb.net/news/openlb-release-1-8-available-for-download/), [OpenLB 2025-12](https://www.openlb.net/2025/12/)
- JuliaGPU コミュニティは、GitLab CI の制約 (外部 PR を CI できない、ミラー同期が切れる) を理由に Buildkite へ移行した。Julia パッケージなら JuliaGPU の Buildkite 基盤で GPU テストを回せる (2020 年の告知。古い情報) — [JuliaGPU CI moving to Buildkite](https://discourse.julialang.org/t/juliagpu-ci-moving-to-buildkite/49925), [Where to run CI on GPUs? (2024)](https://discourse.julialang.org/t/where-to-run-ci-on-gpus/119619)

**ハードウェア間の非再現性・ビット再現性**
- 非構造格子ソルバー (産業 CFD コードを含む) のビット再現性を実現した研究は、GPU で 2.3〜10.7 倍、CPU で 1〜3.21 倍の減速を報告している。原因は丸め誤差そのものではなく、累積順序の非決定性にあるとしている — [Warwick, Enabling Bitwise Reproducibility for the Unstructured Computational Motif (2024)](https://wrap.warwick.ac.uk/id/eprint/182345/7/WRAP-enabling-Bitwise-reproducibility-unstructured-computational-motif-2024.pdf)
- GPU の非決定性の主因は浮動小数点アトミックと加算の非結合性にある — [Deterministic Atomic Buffering (MICRO 2020)](https://people.ece.ubc.ca/~aamodt/publications/papers/chou.micro2020.pdf)
- cuBLAS がビット同一を保証するのは、同一アーキテクチャ・同一 SM 数・同一 toolkit 版の場合に限られる (二次まとめ。一次資料は未確認) — [awesome-bitwise-alignment](https://github.com/training-alignment/awesome-bitwise-alignment)

### Inferences
- LBM の stream–collide は格子点ごとに独立で、アトミックによる縮約を含まない。このため本体の時間発展は、同一ハードウェア・同一コンパイラならビット再現になりやすい。ただし力の積分や Nusselt 数のような縮約量、および FMA や `@fastmath` の有無は、CPU と各 GPU の間で末尾ビットの差を生む。テストを「ビット一致」と「許容誤差付き一致」の二層に分けるのが妥当。
- Trixi.jl のように参照値をテストコードに直書きする方式は、依存パッケージ更新や ARM/x86 の違いで末尾桁がずれるたびに更新作業が出る。Oceananigans の版付き truth データは更新を一括化できるが、ホスティングが脆い。
- GPU CI を自前で持てない小規模プロジェクトでは、lettuce や nekRS のように「GPU 用依存をインストールするだけ」か「CPU のみ」に落ち着いている。

### Gaps
- ESI 版 OpenFOAM の社内テスト体制 (日次ユニットテスト数、週次・リリース前のテストバッテリーの規模) は検索要約にしか現れず、一次資料の URL を確認できなかった (未確認)。
- openfoam.org (Foundation) 版の CI・回帰テスト体制は公開資料を見つけられなかった (未確認)。
- Trixi.jl の参照値比較の既定許容誤差 (TrixiTest.jl の atol/rtol) と、Oceananigans 回帰テストの比較許容誤差は、ファイルを確認しきれず未確認。
- Palabos と FluidX3D の CI 体制は未調査。
- 各プロジェクトで flaky テストが具体的にどれだけ報告されているかの定量情報は見つからなかった。

## Q2. コミュニティのベンチマーク活動・共有ケース集と、標準的な指標

### Takeaway
非 LBM 側には、AIAA の各ワークショップ、NASA TMR、HiOCFD の TGV 参照データ、2025 年の OpenFOAM HPC Challenge のように、ケースを固定して多コードを比べる仕組みが定着している。LBM 側にはそれに相当する共有スイートがなく、性能比較はスループット (MLUPS/GLUPS) が中心。時間対精度やエネルギーで比べた研究はごく少数にとどまる。

### Cited Findings
- **OpenFOAM HPC Challenge (OHC-1)**: OpenFOAM HPC 技術委員会が主催し、2025 年 7 月 1〜2 日にウィーンの第 20 回 OpenFOAM Workshop で実施した。ケースは非圧縮定常 RANS の occDrivAer で、メッシュは規定のもの。指標は time-to-solution、energy-to-solution、energy per iteration、ノードあたり最大性能、最小 time per iteration。参照設定のままの hardware track と、ソルバー改変や GPU オフロードを認める software track に分けた。有効データ点は 237 (12 チーム、CPU 25 機種、最大 256 ノード)。software track の最良値は hardware track 比でエネルギー/反復が最大 28% 低く、最小時間/反復が 72% 短い。上位はフル GPU 移植と選択的メモリ最適化 — [arXiv:2603.27565](https://arxiv.org/abs/2603.27565)。解析データ・スクリプト・ノートブックは MIT ライセンスで公開されている — [OpenFOAM-HPC-Challenge/OHC1](https://github.com/OpenFOAM-HPC-Challenge/OHC1)
- OpenFOAM HPC 技術委員会は、exaFOAM プロジェクト由来のケースを含む HPC ベンチマークスイートとマイクロベンチマークを公開リポジトリで管理している — [OpenFOAM HPC Benchmark Suite](https://develop.openfoam.com/committees/hpc/-/tree/develop), [HPC TC wiki](https://wiki.openfoam.com/High_Performance_Computing_(HPC)_Technical_Committee)
- **AIAA ワークショップ**: DPW-8 は第 4 回 Aeroelastic Prediction Workshop と合同で、2026 年 6 月 6〜7 日にサンディエゴで開催。HLPW-5 は 2024 年 8 月 (要約論文は SciTech 2025)。HLPW-6 は 2027 年 6 月の予定 — [AIAA DPW-8](https://aiaa.org/courses/aiaa-drag-prediction-workshop/), [HiLiftPW](https://hiliftpw.larc.nasa.gov)
- **NASA TMR**: RANS モデル実装を検証するための参照解の集積サイト。verification (解同士の比較) と validation (実験との比較) を分けている。DPW-5 では TMR の 2D 平板と 2D バンプが verification 課題として使われた。系統的な格子細分化系列による格子収束研究がある — [NTRS 20190000713](https://ntrs.nasa.gov/citations/20190000713), [AIAA 2015-1746](https://fun3d.larc.nasa.gov/papers/aiaa-2015-1746.pdf)
- 2024 年の High-Fidelity CFD Verification Workshop では、7 つのソルバーが Joukowski 翼型、超音速正方ダクト、NASA juncture-flow について格子収束解を計算した — [NTRS 20240007448](https://ntrs.nasa.gov/api/citations/20240007448/downloads/Boris_HIFICFD_aviation_paper_strives_update.pdf)
- **HiOCFD の TGV**: Taylor–Green 渦 Re=1600 は第 1 回 International Workshop on High-Order CFD Methods (2012、ナッシュビル) の Case 3.5 に由来する。完全解像の参照データがあり、2024 年の論文はワークショップ (2021) 公開の高解像データを参照している (古い情報。2025–2026 年の新版は確認できず) — [HiOCFD C3.5 abstract](https://cfd.ku.edu/hiocfd/abstracts/C35_Stuttgart.pdf), [arXiv:2401.16543](https://arxiv.org/pdf/2401.16543)
- **SPEChpc 2021** には LBM (D2Q37, C 言語約 9000 行, CFD カテゴリ) が 505.lbm_t / 605.lbm_s / 705.lbm_m / 805.lbm_l の 4 サイズで入っている。HPC 機の比較ベンチマークとして LBM が採用されている例 — [SPEChpc 2021 docs](https://www.spec.org/hpc2021/docs/index.html), [505.lbm_t](https://open.spec.org/hpc2021/Docs/benchmarks/505.lbm_t.html)
- **LBM カーネルのベンチスイート (古い情報, 2017)**: RRZE の lbm-benchmark-kernels (D3Q19 TRT, GPLv3) は、性能上限を P_max = B / B_l (B: 到達可能帯域、B_l: 格子点更新あたりの転送バイト数) とするルーフラインモデルで評価する — [arXiv:1711.11468](https://arxiv.org/abs/1711.11468)。lbmpy も、帯域を格子点あたりの転送バイト数で割って MLUP/s の上限とし、19 ストリームのコピーベンチマークと比べる — [arXiv:2001.11806](https://arxiv.org/pdf/2001.11806)。2025 年の LUMI-C の例では、247 GB/s と 2×19×8 B から上限 812.5 MLUPS を求め、実測はその約 72% だった — [arXiv:2502.20049](https://arxiv.org/pdf/2502.20049)
- **LBM コード間の比較 (2026)**: TNL-LBM の講演スライド (Workshop on Scientific Computing 2026) は、D3Q27 cumulant・RTX A5000 での SP/DP GLUPS を比べている。waLBerla 3.120/0.656、TNL-LBM 3.087/0.354、VirtualFluids 2.708/0.167、OpenLB 2.509/0.411 (cumulant がないため BGK で計測)、TCLB 0.680/0.283、Palabos 0.197/0.191 (GPU 対応はプレリリース版のみ)。同じスライドの 22.0 GLUPS (4×A100, 2560×640×640) は別ハードウェアの値で、表とは比較できない。格子サイズは取得時に表記が崩れていて未確認 — [22 GLUPS with TNL-LBM (slides)](https://jlk.fjfi.cvut.cz/pdfs/WSC26.html)。元論文: J. Supercomputing 82:167 (2026), DOI 10.1007/s11227-026-08292-0 — [researchr entry](https://researchr.org/publication/KlinkovskyESOF26)
- **FluidX3D** (ソース公開だが非商用利用のみ無償で、OSI 的な OSS ではない): README の性能表は MLUPs/s を「1 秒あたりに更新される百万格子セル数」と定義している。設定は D3Q19 SRT、拡張なし、空の立方体 (通常 256³)、FP32/FP32・FP32/FP16S・FP32/FP16C。単一デバイスで約 280 行 (GPU 約 218、CPU 約 60)。ユーザー投稿を issue #8 で受け付けている。「v3.9 更新前のベンチマークで最新の CPU 最適化を含まない」と注記がある — [FluidX3D README](https://github.com/ProjectPhysX/FluidX3D)
- **OpenLB の性能ページ**: ノードあたり GLUPs で報告し、2025 年の HoreKa Teal では lid-driven cavity と都市流れでスケーラビリティを検証した。Release 1.5 (2022, 古い情報) では、1000³ cavity (SP) を A100×8 で 42.2 GLUPs、並列効率 85% — [OpenLB performance](https://www.openlb.net/performance/), [OpenLB 1.5 on HoreKa](https://www.openlb.net/?p=4058)
- accLB (2025) は Leonardo/LUMI で 64 GPU までの強・弱スケーリングを行い、150 GLUPS 超を報告 — [arXiv:2505.01126](https://arxiv.org/abs/2505.01126)
- **時間対精度の比較 (唯一見つけた例)**: Wichmann, Kronbichler, Löhner, Wall (IJHPCA 35(4), 2021) は、高度にチューニングした LBM と FDM を、目標の解の質に到達するまでの総実行時間で比べた (ダクト流、キャビティ、正方柱まわりの非定常流)。揚力係数では LBM が FDM を約 300 倍上回り、抗力係数では差が小さい (3.55 倍など)。LBM は粗い許容誤差と、揚力・抗力のような間接量で有利になる傾向 — [mediaTUM PDF](https://mediatum.ub.tum.de/doc/1362861/l523j5s7e5tmuayi3ts95skcw.A%20runtime%20based%20comparison%20of%20highly%20tuned%20lattice%20Boltzmann%20and%20finite%20difference%20solvers.pdf)
- LBM のレビュー (2024) が引く「単一 GPU で約 8.5 GLUPS、Fluent の約 200 倍」という比較について、著者自身が「非構造・非一様メッシュを扱える標準 CFD の能力を考慮していない」と留保している — [arXiv:2405.14551](https://arxiv.org/abs/2405.14551)
- miniLB (2024) は LBM のミニアプリで性能可搬性 (SYCL/Kokkos など) を比べている (内容は未精読) — [arXiv:2409.16781](https://arxiv.org/abs/2409.16781)

### Inferences
- 標準指標は事実上次の 3 階層になっている。
  - MLUPS/GLUPS: 実装の速さ
  - ルーフライン (帯域) に対する達成率: ハードウェアの差を正規化したもの
  - time/energy-to-solution: OHC-1 や Wichmann ら
- LBM コード間の比較で公開されているのは、ほぼ 1 段目だけ。
- TNL-LBM の比較表でさえ、衝突演算子が揃っておらず (OpenLB は BGK)、精度は比べていない。「同じ誤差に達するまでの時間」を LBM 同士で比べた公開研究は見つからなかった。

### Gaps
- ERCOFTAC の Knowledge Base/Classic Collection の 2025–2026 年の状況は未調査。
- MLPerf のような、CFD の時間対精度を競う公開ランキングは見つからなかった (存在しないとは断定できない)。
- HiOCFD 後継ワークショップ (2025–2026) の有無、および TGV 参照データの新版は未確認。
- 2025–2026 年に LBM 専用の共有ベンチマークケース集 (参照解つき) が作られたかどうかは確認できなかった。

## Q3. 性能主張を再現可能に公開する方法

### Takeaway
論文ごとに「再現用リポジトリ + Zenodo/Mendeley DOI」を切る方式 (Trixi.jl が代表例)、CI が出力したベンチマーク JSON を自動公開する方式 (Oceananigans)、チャレンジの全データ点と解析ノートブックを公開する方式 (OHC-1) がある。一方、LBM の性能表 (FluidX3D, TNL-LBM のスライド) は、ソフトウェア版・ドライバ・コンパイラの記録が不十分なことが多い。

### Cited Findings
- Trixi.jl のグループは論文ごとに `paper-YYYY-topic` 形式の再現用 GitHub リポジトリを作り、タグごとに Zenodo DOI を付ける。例: paper-2023-upwind (v0.1.2 と v0.1.4 で別 DOI)、paper-2022-stepsize_control、paper-2021-juliacon (DOI 10.5281/zenodo.5201484) — [Zenodo 10874415](https://zenodo.org/records/10874415), [Zenodo 13911466](https://zenodo.org/records/13911466), [Zenodo 7956604](https://zenodo.org/record/7956604), [paper-2021-juliacon](https://github.com/trixi-framework/paper-2021-juliacon)
- Oceananigans: Buildkite の専用キュー (`Oceananigans-benchmarks`) で、同時実行数 1 (`concurrency: 1`) のまま `benchmarking/run_benchmarks.jl` を走らせる。Julia の版 (1.12.2) とスレッド数を環境変数で固定し、Nsight Systems も用意している。結果の `benchmark_results.json` は、`repository_dispatch` を受けた GitHub Actions がダウンロードして公開する。main 以外のブランチでは古い公開ジョブをキャンセルする — [pipeline-benchmarks.yml](https://github.com/CliMA/Oceananigans.jl/blob/main/.buildkite/pipeline-benchmarks.yml), [publish-benchmarks.yml](https://github.com/CliMA/Oceananigans.jl/blob/main/.github/workflows/publish-benchmarks.yml)
- Trixi.jl は週次 cron で HPC スケーリングベンチマークを記録する (上述) — [hpc.yml](https://github.com/trixi-framework/Trixi.jl/blob/main/.github/workflows/hpc.yml)
- OHC-1 は全提出データ・スクリプト・ノートブックを MIT ライセンスで GitHub に公開し、論文は arXiv (CC BY-SA 4.0) — [OHC1 repo](https://github.com/OpenFOAM-HPC-Challenge/OHC1), [arXiv:2603.27565](https://arxiv.org/abs/2603.27565)
- XLB と PyFR v2.0.3 は、論文 (Computer Physics Communications) に付随するデータを Mendeley Data に DOI 付きで置いている — [XLB Mendeley](https://data.mendeley.com/datasets/n25h65vw59/1), [PyFR v2.0.3 Mendeley](https://data.mendeley.com/datasets/vmgh4kfjk6)。PyFR v2.0.3 は Frontier の MI250X 1024 基と CSCS の GH200 2048 基までのスケーリングを報告している — [同上](https://data.mendeley.com/datasets/vmgh4kfjk6)
- XLB の性能について、2023 年の issue で開発者は「完全融合 C++ LBM 比で約 6〜7 倍遅い」(lid-driven cavity)、「BC カーネルが融合されていない場合は 3〜5 倍」と答えた。数字は論文公開前の口頭説明で、再現情報はない (古い情報) — [XLB #15](https://github.com/Autodesk/XLB/issues/15)
- lettuce は `lettuce benchmark` と `lettuce convergence` を CLI サブコマンドとして同梱し、CI で実行している (CPU のみ) — [lettuce CI.yml](https://github.com/lettucecfd/lettuce/blob/master/.github/workflows/CI.yml)
- TNL-LBM のスライドは実行コマンドを 1 行示すが、データ可用性の記述、ベンチマークスクリプト、ソフトウェア版、MPI/CUDA の詳細はない — [WSC26 slides](https://jlk.fjfi.cvut.cz/pdfs/WSC26.html)
- FluidX3D の性能表は投稿制で、「v3.9 以前の計測」と注記するのみ。計測ごとのドライバ版などは表にない — [FluidX3D README](https://github.com/ProjectPhysX/FluidX3D)

### Inferences
- 再現性の高い公開に共通する要素は次の 4 つ。
  - 固定した環境: Docker イメージのタグ、Julia の版、Manifest
  - 排他実行: `concurrency: 1`
  - 機械可読の結果: JSON
  - DOI 付きのアーカイブ
- LatticeBoltzmann.jl の既存プロトコル (15 サンプルの中央値、交互ラウンド、静かな機械、コピー帯域上限) は、測定の品質では Oceananigans や OHC-1 と同等以上と考えられる。足りないのは「結果を JSON で出し、環境情報と一緒に DOI 付きで凍結する」部分。

### Gaps
- 4TU.ResearchData に CFD の性能データセットを置いている例は見つからなかった。
- Oceananigans の公開ベンチマーク結果の最終的な掲載先 (gh-pages など) は未確認。
- エネルギー計測の手法 (RAPL、nvidia-smi、ノード電力計) をそろえる共通プロトコルは、OHC-1 以外に見つからなかった。

## Q4. 新参パッケージが埋められる具体的な空白と、LatticeBoltzmann.jl が採り入れられること

### Takeaway
公開されている LBM コード間の比較はスループットだけで、精度あたりのコストで比べたものはない。Wichmann ら (2021) の時間対精度比較は LBM 対 FDM であり、LBM 同士ではない。LatticeBoltzmann.jl は文献検証ケース (Schäfer–Turek, TGV Re1600, de Vahl Davis, RB onset, Hysing) を既に持っているので、許容的ライセンスのコード (XLB, lettuce, lbmpy の生成カーネル※) と「同一ケース・同一誤差指標・同一ハードウェア」で time-to-accuracy を比べれば、明確な空白を埋められる (issues #113–#115, #173 に対応)。※lbmpy は AGPL なので、利用は実行と比較にとどめ、コードは取り込まない。

### Cited Findings
- LBM コード間比較の最新例 (TNL-LBM, 2026) はスループット (GLUPS) のみで、衝突演算子も揃っていない — [WSC26 slides](https://jlk.fjfi.cvut.cz/pdfs/WSC26.html)
- FluidX3D の大規模性能表は空箱 D3Q19 SRT の MLUPs/s で、精度指標はない — [FluidX3D README](https://github.com/ProjectPhysX/FluidX3D)
- 時間対精度の比較は、LBM と FDM の間で行われた例がある (揚力で約 300 倍) — [Wichmann et al. 2021](https://mediatum.ub.tum.de/doc/1362861/l523j5s7e5tmuayi3ts95skcw.A%20runtime%20based%20comparison%20of%20highly%20tuned%20lattice%20Boltzmann%20and%20finite%20difference%20solvers.pdf)
- 非 LBM 側では、OHC-1 が time/energy-to-solution と hardware/software の 2 トラック制を実証した — [arXiv:2603.27565](https://arxiv.org/abs/2603.27565)
- 「HemeLB は疎な形状に最適化されているが多くのコードはそうではなく、同条件の比較が難しい」という指摘がある (古い情報, 2012) — [arXiv:1209.3972](https://arxiv.org/abs/1209.3972)
- GPU の CI は、Julia パッケージなら JuliaGPU の Buildkite で CUDA/ROCm/Metal を回せる。Trixi.jl が実例 — [Trixi.jl .buildkite/pipeline.yml](https://github.com/trixi-framework/Trixi.jl/blob/main/.buildkite/pipeline.yml), [JuliaGPU Buildkite](https://discourse.julialang.org/t/juliagpu-ci-moving-to-buildkite/49925)
- 2025 年の LBM モデル比較 (位相場 LBM の 8 モデル) は、コードではなくモデルの精度順位を出しており、「同一コード内でのモデル比較」は行われている — [arXiv:2511.11360](https://arxiv.org/abs/2511.11360)

### Inferences (LatticeBoltzmann.jl への具体的な提案)
1. **時間対精度ベンチマーク (最大の空白)**
   - 何を測るか: TGV Re1600 の散逸率誤差 (HiOCFD 参照データ比)、Schäfer–Turek 2D-2 の Cd/Cl/St 誤差、de Vahl Davis の Nu 誤差。誤差 vs. wall time と誤差 vs. エネルギーのパレート図を作る。
   - 比較対象: XLB (Apache-2.0)、lettuce (MIT)。可能なら waLBerla/lbmpy と OpenLB は実行のみ。
   - 条件: 同一 GPU (RTX 4090 など) で、衝突演算子を揃えたうえで「各コードの最良設定」も別トラックとして載せる (OHC-1 の hardware/software 2 トラックの考え方)。
2. **GPU CI を JuliaGPU Buildkite に載せる**
   - 現状は Linux CPU のみ。Trixi.jl と同様に `cuda`/`rocm`/`metal` のキューで最小の GPU テストを回し、最初は `soft_fail` から始める。
   - CUDA と Metal で同一ケースを走らせ、「ビット一致を要求する層 (同一デバイスでの再実行)」と「許容誤差で比べる層 (デバイス間、検証量)」を分ける。
3. **回帰の参照データを版付きアーティファクトとして管理する**
   - Oceananigans の `regression_truth_data_vN` 方式を Julia の `Artifacts.toml` か Zenodo DOI で実装する。
   - 置き場所は個人のブランチを避け、組織配下に置く。
4. **退行の自動報告**: Oceananigans の `report-main-failures.yml` のように、main で「親コミットでは通っていたステップ」だけが落ちたときに issue を立て、flaky テストと本物の退行を分ける。
5. **ベンチマーク結果の機械可読化と凍結**
   - 既存プロトコルの出力を JSON 化する。中身は中央値、四分位、ルーフライン比 (コピー帯域比)、Julia/CUDA/ドライバの版、GPU のクロック。
   - リリースごとに Zenodo DOI で凍結し、論文ごとの再現リポジトリは Trixi 流の `paper-YYYY-*` にする。
   - Buildkite の専用キューで `concurrency: 1` の定期ベンチを回せれば Oceananigans と同等になる。
6. **アロケーション退行テスト**: Trixi.jl の `@test_allocations` 相当を、ホットループ (stream–collide、境界) に入れて型不安定の退行を検出する。
7. **共有ケース集としての公開**: 上記の検証ケースを、入力・参照値・誤差定義を含む言語非依存の仕様 (YAML/JSON + 参照 CSV) として切り出す。他の LBM コードが同じ仕様で結果を投稿できるようにする (FluidX3D の issue 投稿制を精度指標つきに拡張した形)。LBM 用の公開ケース集は Q2 で見つからなかったため、空白を埋める意味がある。

### Gaps
- XLB・lettuce の最新版で、同等の衝突演算子と境界条件 (例: Schäfer–Turek の曲面境界) をどこまで設定できるかは未確認。比較の公平性を担保するための前提調査が必要。
- JuliaGPU Buildkite の外部パッケージ受け入れ条件と、2026 年時点の Metal/ROCm キューの空き状況は未確認。
- LBM 同士の time-to-accuracy 比較を本当に誰も公開していないかどうかは、文献検索の範囲 (英語の arXiv と Web 検索) に依存する。「見つからなかった」にとどまる。
