# OSS 流体コードのユーザビリティと LLM エージェント対応（2026年12月時点）

調査日: 2026-12-20。2024年以前の情報には年を付けた。GPL/AGPL のプロジェクト（OpenFOAM、Palabos、OpenLB、FluidX3D）はソースコードを読んでいない。参照したのは公開ドキュメント、issue、論文、フォーラムだけである。

## Q1. 各 OSS 流体コードで報告されている使いにくさ（ケース設定、設定ファイルかコードか、エラーメッセージ、単位、メッシュ、ドキュメントの欠落、学習曲線）

### Takeaway
OSS 流体コードの使いにくさとして最も多く報告されているのは次の三つである。(1) ドキュメントやチュートリアルが機能に追いついていない。(2) 暗黙のルール（命名規約や境界の並べ方など）が書かれておらず、ユーザーがエラーの原因を突き止めるまでに長い時間がかかる。(3) 形状とメッシュの作り方が分かりにくい。LBM 系ではこれに加えて、格子単位と物理単位の変換と、安定に計算できるパラメータ範囲が繰り返し質問されている。OpenFOAM の「学習曲線が急」という評判については、正式なユーザー調査が見つからなかった。根拠はレビューサイトやブログの逸話に限られる。

### Cited Findings
- **OpenFOAM**: 学習曲線の急さ、ドキュメント不足、GUI がないこと、Linux 前提が障壁として繰り返し挙げられている。ただし出典はレビューサイト、大学講義ページ、ブログである。「熟練した CFD/C++ ユーザーには急ではない」という反対意見もある。正式なユーザビリティ調査は見つからなかった — [Capterra レビュー](https://www.capterra.com/p/228637/OpenFOAM/), [METU 講義ページ](https://users.metu.edu.tr/home204/csert/wwwhome/foamyLectures/lecture01.html), [cfd.university ブログ](https://cfd.university/blog/learn-openfoam-the-good-the-bad-and-the-evil/), [The Digital Engineer](https://thedigitalengineer.substack.com/p/the-truth-about-using-openfoam-for)
- **SU2**: 2022年に固定された「MAJOR ISSUES / DEVELOPMENT AREAS」issue は 2026年12月時点でも open のままである。最初に挙がっているのはドキュメントで、「全領域をカバーするチュートリアル」がコミュニティ調査で key priority とされている。ほかに、乱流モデルを「実装どおりに」文書化すること、TestCases を冗長なオプションのない「Minimum working examples」に整理すること、文書化も検証もされていない「Obscure features」の整理、Windows ビルドのドキュメント、Python ラッパーへの入力公開とチュートリアルが挙がっている — [SU2 #1487 (2022)](https://github.com/su2code/SU2/issues/1487)。2019年にも「Better Documentation Strategy」という issue があった — [SU2 #775 (2019)](https://github.com/su2code/SU2/issues/775)
- **PyFR**: Gmsh の物理ドメイン名を `"fluid"` にしなければならないという要件が文書化されておらず、`ValueError: No fluid elements in mesh` の原因を「ドキュメントを全部読んでも」突き止めるのに大量の時間がかかる、という報告がある（2025-07） — [PyFR #486](https://github.com/PyFR/PyFR/issues/486)。2026年11月には、移動メッシュや壁モデルといった未実装機能の状況をロードマップとして尋ねる issue も出ている — [PyFR #603](https://github.com/PyFR/PyFR/issues/603)
- **NekRS**: 2025年11月、共役熱伝達チュートリアルのケースファイル（cht.re2）が誤っているという報告があった — [nekRS #663](https://github.com/Nek5000/nekRS/issues/663)。v26 では `checkpointInterval = 0` で最終チェックポイントが書かれないという、設定の意味の分かりにくさが報告されている（2026-09） — [nekRS #720](https://github.com/Nek5000/nekRS/issues/720)
- **Lettuce（PyTorch LBM）**: 境界リストの先頭がなぜ `None` なのか、境界は重ねられるのか、どの境界が既定なのか、境界が Simulation と Flow の両方にあるのはなぜか、といったことを障害物の例から読み取れず、「境界条件の作り方のルールをドキュメントに」と求める issue がある（2025-08、open） — [lettuce #262](https://github.com/lettucecfd/lettuce/issues/262)。任意形状（.obj やメッシュ）の障害物をどう置くかが分からないという質問もある（2025-01） — [lettuce #252](https://github.com/lettucecfd/lettuce/issues/252)。UnitConverter が Flow と Simulation の両方にあって紛らわしいという設計上の issue（2024） — [lettuce #183](https://github.com/lettucecfd/lettuce/issues/183)、シミュレーション後に圧力を取り出す方法についての質問（2025） — [lettuce #253](https://github.com/lettucecfd/lettuce/issues/253)
- **PhiFlow**: 3.4.0 で API の破壊的変更が三つ連鎖し（`tensor` が `Dim` を返す、`StaggeredGrid * CenteredGrid` が失敗する、など）、ユーザーが PhiFlow を諦めて素の JAX 実装に移ったという報告がある（2026-05、open） — [PhiFlow #211](https://github.com/tum-pbs/PhiFlow/issues/211)。wake flow の例を再現できないという報告もある（2025-07） — [PhiFlow #201](https://github.com/tum-pbs/PhiFlow/issues/201)
- **JAX-Fluids**: level set を使い始める方法についての質問（2025-03） — [JAXFLUIDS #15](https://github.com/tumaer/JAXFLUIDS/issues/15)
- **XLB**: `IBMStepper` で `ibm_tolerance` が実際には効かず、`ibm_relaxation` と `ibm_max_iterations` が別の意味（forcing gain）で働いているという、パラメータ名と挙動が食い違う報告がある（2026-08） — [XLB #166](https://github.com/Autodesk/XLB/issues/166)。XLB は NumPy に似た Python インターフェースで使いやすさを売りにしている。バックエンドは JAX/Warp/Neon で、同じ環境に両方を入れないよう注意書きがある — [XLB 論文 arXiv:2311.16080](https://arxiv.org/html/2311.16080v3), [XLB GitHub](https://github.com/Autodesk/XLB)
- **WaterLily.jl**: README の円柱の例を明確にしてほしいという issue（2026-10） — [WaterLily #376](https://github.com/WaterLily-jl/WaterLily.jl/issues/376)、SDF/AutoBody で 3D 形状を作る方法についての質問（2025-08） — [WaterLily #246](https://github.com/WaterLily-jl/WaterLily.jl/issues/246)
- **Oceananigans.jl**: open のエラー系 issue は、Reactant、Metal、分散 FieldTimeSeries など、新しいバックエンドとの組み合わせで起きるものが中心である — [#5768](https://github.com/CliMA/Oceananigans.jl/issues/5768), [#6586](https://github.com/CliMA/Oceananigans.jl/issues/6586), [#5238](https://github.com/CliMA/Oceananigans.jl/issues/5238)
- **Trixi.jl**: 利用できるグリッド型のドキュメントの一貫性を求める issue（2024、open） — [Trixi #1907](https://github.com/trixi-framework/Trixi.jl/issues/1907)。初回の `trixi_include` は JIT コンパイルで約20秒かかり、2回目以降は1秒未満になることがドキュメントに明記されている — [Trixi docs](https://trixi-framework.org/TrixiDocumentation/stable/)
- **設定ファイル型とコード型**: Oceananigans の 2020年 JOSS 論文は、MITgcm/MOM6/PALM の設定ファイル型インターフェースに対し、Julia によってスクリプト型インターフェースを採ったと明言している — [Oceananigans JOSS (2020)](https://joss.theoj.org/papers/10.21105/joss.02018.pdf)。2025年の論文は、設定、実行、解析、可視化を一つのスクリプトで行うワークフローを打ち出している — [arXiv:2502.14148](https://arxiv.org/abs/2502.14148)
- **LBM の単位**: OpenLB はユーザーガイドに「Lesson 4: UnitConverter – Lattice and Physical Units」を設けている — [OpenLB User Guide 1.5r0 (Zenodo, 2022)](https://zenodo.org/records/6469606/files/olb_ug-1.5r0.pdf)。それでもフォーラムでは、形状が SI 単位なのにソルバーは格子単位で動く理由が質問されている — [OpenLB forum: unit conversion](https://www.openlb.net/forum/topic/unit-conversion/), [Palabos forum: converter in OpenLB](https://palabos-forum.unige.ch/t/what-is-converter-in-openlb-code/236)
- **FluidX3D（公開ドキュメントのみ参照）**: ケースを設定するには `src/setup.cpp` の `main_setup()` のコメントを外し、`defines.hpp` で拡張機能を有効にして再コンパイルする。C++ のコードを直接編集する方式である。単位は `units.set_m_kg_s(...)` で変換する。安定範囲もはっきり書かれている（u は 0.57 を決して超えない、0.075 付近を推奨、nu は 1/6 付近が最適で 3 以下、体積力は 0.001 以下）。NaN が出たときの見た目、`lbm.run(0u)` の呼び忘れ、STL は水密で法線が外向きのバイナリに限ること、といった「よくある誤り」の節もある — [FluidX3D DOCUMENTATION.md](https://raw.githubusercontent.com/ProjectPhysX/FluidX3D/master/DOCUMENTATION.md)

### Inferences
- 各プロジェクトで繰り返し出てくるのは、「暗黙の規約が文書化されていないために生じる長時間のデバッグ」である（PyFR の `"fluid"` 名、lettuce の境界リスト、nekRS の checkpoint の意味）。こうした規約は、エラーメッセージで知らせるか、入口で検証すれば解消できる種類のものである（推論）。
- LBM では、格子単位と物理単位の変換と、安定範囲（Ma や τ）がユーザーの質問の定番になっている。FluidX3D のように数値範囲をドキュメントに明記するか、変換器を API の中心に置くことが有効と考えられる（推論）。
- コード型（Oceananigans、Trixi、WaterLily）は、設定ファイル型（SU2 の cfg、OpenFOAM の辞書、PyFR の ini、nekRS の par）と比べて、エラーをホスト言語の例外として返せる。また、一つのスクリプトで設定から可視化まで完結できる（推論。上の JOSS の記述が部分的な根拠）。

### Gaps
- OpenFOAM、SU2 などを対象にした体系的なユーザー調査（アンケート論文）は見つからなかった。
- Basilisk（C 方言と qcc）、Palabos、NekRS の par ファイルの使い勝手、JAX-Fluids の JSON 設定についての具体的な苦情は、ほとんど確認できなかった（未確認）。
- waLBerla/lbmpy の学習曲線を評価した研究は見つからなかった。
- CFD Online の具体的なスレッドを定量的に集計することはしていない。

## Q2. ドキュメントとオンボーディングをどう改善しているか（実行されるチュートリアル、ノートブック、GUI、Python インターフェース）

### Takeaway
改善の主流は三つある。(1) 実行可能なチュートリアルや例をドキュメントの中心に置き、CI で腐らないようにする。(2) 設定ファイル型コアの上に Python の API をかぶせる（foamlib、PyFoam）。(3) 少数の GUI フロントエンドを用意する。ただし GUI のうち HELYX-OS は、新しい更新を確認できなかった。

### Cited Findings
- **foamlib**: OpenFOAM のケースを Python オブジェクト（`FoamCase`）として扱い、辞書を dict のように読み書きできるようにする。非同期実行と Slurm 実行にも対応する。2025年5月に JOSS 論文として掲載された。著者は PyFoam より性能、使いやすさ、現代的な Python との互換性で優れると主張している（速度比較は著者自身による単一環境の測定） — [foamlib JOSS (2025)](https://joss.theoj.org/papers/10.21105/joss.07633), [PyPI](https://pypi.org/p/foamlib)
- **HELYX-OS**: ENGYS が提供する OpenFOAM 向けのオープンソース GUI。同社 FAQ は「機能が限られた」GUI で、有償の HELYX に「いつでもアップグレード可能」と位置づけている。見つかった最新リリースは v2.4.0 で、日付は未確認。2025年以降の更新は確認できなかった — [ENGYS HELYX-OS](https://engys.com/products/helyx-os), [ENGYS FAQ](https://engys.com/products/helyx/faq), [HELYX-OS v2.4.0 リリース告知](https://engys.com/news/helyx-os-v2-4-0-released-by-engys-an-open-source-gui-for-openfoam/)
- **Trixi.jl**: 「elixir」（設定と実行を一つにまとめた Julia ファイル）を `get_examples()` で一覧でき、`trixi_include(default_example())` の一行で実行と可視化ができる。チュートリアルは「First steps」から始まり、カスタム半離散化まで番号付きで並んでいる。新しいユーザーや経験の浅いユーザーに使いやすいことを目標に掲げている — [Trixi docs](https://trixi-framework.org/TrixiDocumentation/stable/)
- **lbmpy/waLBerla**: lbmpy のチュートリアルは Jupyter ノートブックから自動生成されている。waLBerla 側には lbmpy でコードを生成するチュートリアルがある — [lbmpy notebooks (nbviewer)](https://nbviewer.jupyter.org/github/mabau/lbmpy/tree/master/doc/notebooks), [waLBerla codegen tutorial](https://www.walberla.net/doxygen/tutorial_codegen02.html)
- **Oceananigans.jl の docstring 方針**: 「必ず `jldoctest` を使い、plain `julia` ブロックは使わない。doctest はテストされるが、plain ブロックは腐る」と規定し、ドキュメント中のコードを CI で検証している — [Oceananigans AGENTS.md](https://github.com/CliMA/Oceananigans.jl/blob/main/AGENTS.md)
- **WaterLily.jl**: ドキュメントは DocumenterVitepress で構築し、API ページは `@autodocs` で各ソースファイルから docstring を取り込む — [WaterLily AGENTS.md](https://github.com/WaterLily-jl/WaterLily.jl/blob/main/AGENTS.md)
- **SU2**: チュートリアルを回帰テストの対象にしているので、V&V ケースも同じように回帰テストに入れる、という方針が書かれている（2022） — [SU2 #1487](https://github.com/su2code/SU2/issues/1487)
- **JuMP（流体コードではないが Julia の参考例）**: チュートリアルの冒頭に「learning intentions」を書き、関連性を流し読みで判断できるようにした（2026-07） — [Julia Discourse: Improving JuMP for AI agents](https://discourse.julialang.org/t/improving-jump-for-ai-agents/138437)

### Inferences
- 「ドキュメント中のコードを CI で実行する」（jldoctest、Documenter で実行されるチュートリアル、SU2 のチュートリアル回帰テスト）ことは、人間向けの信頼性対策であると同時に、エージェントが引用する例が古くならないための対策にもなる（推論）。
- GUI フロントエンドは OpenFOAM の周辺に限られている。Julia や Python のコード型パッケージでは、実行可能な例と一つのスクリプトで完結するワークフローが GUI の代わりを担っている（推論）。

### Gaps
- SimFlow の現状は確認できなかった。
- ParaView フロントエンドやノートブックの導入が新規ユーザーの定着にどれだけ効いたかを測った定量研究は見つからなかった。
- PyFoam の現在の保守状況は未確認。

## Q3. CFD 向け LLM エージェント（2024〜2026）: 成功率、失敗モード、設計上の提言、エージェント向けドキュメントやスキルの有無

### Takeaway
OpenFOAM を対象としたマルチエージェント研究は、どれも高い実行成功率を報告している。ただしベンチマークがそれぞれ異なるので、数字は比較できない。例えば ChatCFD は自前の 315 ケースで、Foam-Agent を 42.3% と測っている（Foam-Agent 自身の 110 ケースでは 88.2%）。どの研究でも有効とされる設計要素は、テンプレートやチュートリアルから出発すること、ログに基づいて修正を繰り返すこと、検索拡張（RAG や grep）、MCP によるツール化である。失敗モードとして共通して挙がるのは、メッシュや形状の生成と、エラーにならない物理的な誤りである。2026年には Oceananigans、Trixi、WaterLily、Breeze といった Julia の流体パッケージが AGENTS.md や `.claude/skills` を持つようになった。ただしこれらの大半は、パッケージ開発者向け（リポジトリ内で作業するエージェント向け）である。パッケージの関数でユーザーのプロジェクトにスキルをインストールする仕組み（`install_skills` のようなもの）は、今回確認したリポジトリには見つからなかった。

### Cited Findings
**システムと成功率（ベンチマークがそれぞれ異なるので、横並びの比較はできない）**
- **Foam-Agent 2.0**（arXiv:2509.18178, 2025-09）: 110 タスクで、Claude 3.5 Sonnet を使って 88.2% と報告している。MetaOpenFOAM は 55.5%。メッシュエージェント（Gmsh や外部メッシュ）、HPC 投入スクリプトの生成、ParaView での可視化、「Hierarchical Multi-Index RAG」、依存関係を意識した生成を備える。中核機能を MCP ツールとして公開し、Claude Code などから呼び出せる — [arXiv:2509.18178](https://arxiv.org/abs/2509.18178)。同じ系列の論文には、83.6% と書いた版や、GPT-4o で 59.1%（MetaOpenFOAM 17.3%、OpenFOAMGPT 相当 45.5%）、Advanced 16 ケースで 62.5% という数字もある。いずれも検索結果の要約からの取得で、原文は未確認。OpenFOAMGPT のソースは公開されていないため、比較対象は再現実装である — [arXiv:2505.04997](https://arxiv.org/html/2505.04997v2)
- **ChatCFD**（arXiv:2506.02019, v3 2026-02）: 315 ケースで実行成功率 82.1%（同じベンチマークで Foam-Agent は 42.3%、MetaOpenFOAM は 6.2%）、物理的忠実度 68.12%。1ケースあたり約 192.1k トークン、約 $0.208。構造化された知識ベース、Error Locator、反復的な振り返り、物理的制約で要約を検証する Physics Interpreter、Solver Template DB を持つ。アブレーションでは、テンプレート DB を外すと精度が 48% に落ちる — [arXiv:2506.02019](https://arxiv.org/abs/2506.02019)
- **MetaOpenFOAM 2.0**（arXiv:2502.00498）: 自前のベンチマークで Executability 6.3/7、合格率 86.9%（1.0 は 0%）、1ケースあたり約 $0.15 — [arXiv:2502.00498](https://web3.arxiv.org/pdf/2502.00498)（数値は検索結果の要約からの取得で、原文は未確認）
- **OpenFOAMGPT 2.0**（arXiv:2504.19338）: 4 エージェント構成で、450 回以上のシミュレーションで成功率と再現率 100% と自己申告している。独立した再現は見つからなかった — [arXiv:2504.19338](https://arxiv.org/html/2504.19338v1)
- **CFD-copilot**（arXiv:2512.07917, 2025-12）: Qwen3-8B を NL2FOAM（49,205 組）で LoRA 微調整。MCP サーバーに「100 を超える検証済みで自己完結した後処理ツール」（forceCoeffs など）を置き、各ツールに構造化されたメタデータを付けている。ツールの追加はサーバー側だけで済み、モデルの再学習は要らない。30P-30N では完了率 80%、成功率 10%。NACA0012 では迎角 5° を超えると成功率が下がり、メッシュ解像度が原因とされている。結論で述べる「平均成功率 52.86%」は本文の表から検証できない — [arXiv:2512.07917](https://arxiv.org/html/2512.07917v1)
- **汎用コーディングエージェントの評価**（arXiv:2602.11689, 2026-02）: OpenCode と、OpenFOAM 専用のシステムプロンプト FoamHelper（チュートリアルを先に探す、ベースのチュートリアルを1つ複製する、辞書の編集は最小限にする、ログに基づいて修正を繰り返す、完了の証拠を出す）を組み合わせた。チュートリアル派生の 9 ケース（MiniMax-M2.1）では、既定のプロンプトで 4/9、専用プロンプトで 9/9 が終了時刻まで到達し、ツール呼び出しも減った。2D 障害物流れでは、MiniMax-M2.1 はメッシュを作れなかった。GPT-5.2 は 4 ケースすべてを完走した。失敗モードは、マルチブロックのメッシュ生成、チュートリアルのメッシュを形状を更新せずに流用すること、辞書の型の誤り（ログから修正できた）、高速燃焼での発散、そしてエラーにならない物理的な誤り（障害物が欠けている、など）。提言は、人間による監督、メッシュ生成の改善、ベクトル RAG の代わりに grep/ls によるエージェント的な検索を検討すること。各ケース1回の試行で、予備的な研究である — [arXiv:2602.11689](https://arxiv.org/html/2602.11689)
- **CFDLLMBench**（arXiv:2509.20374, JDMLR 2026）: CFDQuery（知識）、CFDCodeBench（数値と物理の推論）、FoamBench（文脈に依存するワークフロー実装）の3部構成。実行可能性、解の精度、収束挙動で評価する — [arXiv:2509.20374](https://arxiv.org/abs/2509.20374)。「最良モデルでも FoamBench Basic 34%、Advanced 25%」という数字は検索結果の要約からの取得で、未確認。
- **MCP サーバー（コミュニティ製）**: openfoam-mcp（ホワイトリストに載せたユーティリティだけを実行する）、vCFD（テンプレートからのケース作成、非同期実行、ParaView 出力）、webworn/openfoam-mcp-server（教育向け、OpenFOAM 12 対応は「一部動作」）などがある。精度や信頼性の評価は見つからなかった — [glama: vCFD](https://glama.ai/mcp/servers/gpu7/vCFD), [webworn/openfoam-mcp-server](https://awesome.ecosyste.ms/projects/github.com%2Fwebworn%2Fopenfoam-mcp-server)
- **LBM × LLM エージェント**: LBM を対象にしたエージェント論文は見つからなかった（SwarmFoam が LBM に触れているかどうかは未確認） — [arXiv:2601.07252](https://www.arxiv.org/pdf/2601.07252)
- **arXiv:2609.30389**: CSE の持続可能性に関するパースペクティブ論文で（2026-09。共著者に Trixi.jl の開発者が含まれる）、エージェント型 CFD のベンチマークではない。本テーマとは直接関係しない — [arXiv:2609.30389](https://arxiv.org/abs/2609.30389)
- **知識を可搬な単位にまとめる方向**: 「Portable Units of Knowledge」（2026-12）は、計画、ツール選択、エラー回復は今のコーディングエージェントで足りており、不足しているのはドメイン知識だと論じる。そこで、フレームワークに依存せずに呼び出せる知識パッケージを作ることに労力を割くべきだとする。既存の4システムから抽出した知識を単一のコーディングエージェントに渡したところ、元の実験を再現できたと報告している — [arXiv:2612.15769](https://arxiv.org/abs/2612.15769)。AtomisticSkills（2026-05）は、MCP ツール、スクリプト、Markdown、例を組み合わせた原子系シミュレーション用のスキルライブラリ — [arXiv:2605.24002](https://www.alphaxiv.org/abs/2605.24002)。K-Dense の Scientific Agent Skills は、既存の科学パッケージを外側から包むスキル集である — [GitHub](https://github.com/k-dense-ai/scientific-agent-skills)

**流体パッケージが同梱するエージェント向けファイル（2026-12-20 時点でリポジトリのルートを確認）**
- **Oceananigans.jl**: 2025-11-18 に AGENTS.md を追加した。PR では「AI ツールは明示的に指示しないとかなり悪いコードを書く」と述べ、エージェントがカテゴリー的な誤り（カーネル内で `model` を使う、など）をするたびに注意書きを追記していく運用を説明している — [PR #4946](https://github.com/CliMA/Oceananigans.jl/pull/4946), [AGENTS.md](https://github.com/CliMA/Oceananigans.jl/blob/main/AGENTS.md)。`.claude/skills/`（2026-03 以降）には add-feature、babysit-ci、build-docs、new-simulation、run-tests がある。`.agents/validation.md` は論文の再現手順で、パラメータの抽出 → 形状を先に可視化 → 初期条件の min/max を確認 → CPU・低解像度で短く試す → 段階的に検証、という流れを書いている — [new-simulation SKILL.md](https://github.com/CliMA/Oceananigans.jl/blob/main/.claude/skills/new-simulation/SKILL.md), [.agents/validation.md](https://github.com/CliMA/Oceananigans.jl/blob/main/.agents/validation.md)。2026-10 には、AI を使った貢献でも PR 説明やレビューへの返答は人間が書くべきだ、とする議論が起きている — [Oceananigans #6207](https://github.com/CliMA/Oceananigans.jl/issues/6207)
- **Trixi.jl**: 2026-10-10 に AGENTS.md と CLAUDE.md（`@AGENTS.md` を取り込む）を追加した。方針は「実際にこのリポジトリでテストした指示とコマンドだけを書く。動かない指示は、指示がないより悪い」。数値のバグは静かに起きる（精度が少し落ちるだけ）ので、検証を重視するよう書いている。タスク別の文書は `docs/agents/` に分け（julia_mcp.md、kaimon.md、mpi_tests.md など）、永続的な Julia セッションを MCP（julia-mcp、Kaimon）で使う手順も含めている — [PR #3295](https://github.com/trixi-framework/Trixi.jl/pull/3295), [AGENTS.md](https://github.com/trixi-framework/Trixi.jl/blob/main/AGENTS.md), [docs/agents/julia_mcp.md](https://github.com/trixi-framework/Trixi.jl/blob/main/docs/agents/julia_mcp.md)
- **WaterLily.jl**: 2026-10-15 に AGENTS.md を追加した。「このファイルとコードが食い違ったらコードが正しい。同じ PR でこのファイルを直す」。ゴーストセル、スタガード格子、成分の軸のずれを「よくあるバグ」として先に説明している — [AGENTS.md](https://github.com/WaterLily-jl/WaterLily.jl/blob/main/AGENTS.md)。**WaterLily-Examples** の AGENTS.md（2026-06〜）は、WaterLily を「使う」スクリプト向けの、ユーザー向けクイックリファレンスである。スクリプトの型、物理ごとの代表例の表、「必ず該当する examples/ を読んでから書く」、複数機能を組み合わせるレシピ、コンストラクタの引数表を載せている — [WaterLily-Examples AGENTS.md](https://github.com/WaterLily-jl/WaterLily-Examples/blob/main/AGENTS.md)
- **Breeze.jl**（Oceananigans ベースの大気モデル）: 2025-11 に `.cursorrules` を AGENTS.md に改名した。未知のキーには `ArgumentError` を出すこと、「呼び出すものは現在の定義を `@which` やソースで確認する。記憶しているシグネチャは古くなる」、テストの期待値を書き換えず原因を探すこと、を明記している — [Breeze AGENTS.md](https://github.com/NumericalEarth/Breeze.jl/blob/main/AGENTS.md)
- **エージェント向けファイルがなかったもの**: XLB、lettuce、PyFR、SU2、nekRS、PhiFlow、JAX-Fluids のリポジトリのルートには、AGENTS.md、CLAUDE.md、`.claude`、`.agents` のどれもなかった（2026-12-20 に GitHub API で確認。サブディレクトリやドキュメントサイトの llms.txt は網羅的には確認していない）。lbmpy の GitHub ミラーはルートの一覧を取得できず、未確認。
- **Julia 本体**: スキルを `doc/src/devdocs/agents/skills/` に置き、`.agents/skills/` と `.claude/skills/` からシンボリックリンクで参照している — [Julia devdocs: Agent Skills](https://docs.julialang.org/en/v1.14-dev/devdocs/agents/README/), [Using AI agents to work on Julia](https://docs.julialang.org/en/v1.14-dev/devdocs/contributing/aiagents/)
- **Julia コミュニティの経験**: Codex と AGENTS.md を使ってもエージェントがアロケーション削減ばかり提案したという報告があった。返信では、永続セッション（Kaimon.jl）で実際のプロファイル結果を返すと効果があること、ドキュメントを指すスキルで古い慣習を抑えられること、llms.txt は AGENTS.md やスキルから指さないと読まれないこと、が共有された（2026） — [Julia Discourse: Poor impression on agentic development](https://discourse.julialang.org/t/poor-impression-on-agentic-development-in-julia-with-codex-skill-issue/136524)
- AGENTS.md の効果に関する定量的な証拠は乏しい。「開発者が書いた AGENTS.md で有意でない 2.4% の改善」という ETH の研究への言及は、まとめブログ経由で、原論文は未確認 — [discoveredlabs](https://discoveredlabs.com/blog/does-llms-txt-work-agent-facing-files-evidence)

### Inferences
- 成功率を押し上げている共通要素は、ゼロから生成させずに検証済みのテンプレートやチュートリアルから出発させること（ChatCFD のテンプレート DB のアブレーション、2602.11689 の tutorial-first）と、機械が読めるエラーをループに戻すこと（Error Locator、ログ駆動の修正）である。どちらも、パッケージ側の「小さく完全な例」と「具体的なエラーメッセージ」に置き換えて考えられる（推論）。
- 残る難所は、エラーにならない物理的な誤りである。エージェント向けの文書には、Oceananigans の validation.md のような「物理的にもっともらしいかを確認する手順」を含める価値がある（推論）。
- 流体パッケージのエージェント向けファイルは、2025年末から2026年にかけて急に広まった。ただしほぼすべてが開発者向けで、ユーザー向けのものは WaterLily-Examples と Oceananigans の new-simulation skill くらいである。これらもリポジトリに置かれているだけで、パッケージがユーザー環境に配布するものではない。LatticeBoltzmann.jl の「ユーザー向けスキルを同梱し、CI でテストし、`install_skills` で配布する」構成は、確認した範囲では類例がない（推論。網羅的な調査ではない）。

### Gaps
- 各システムを共通のベンチマークで比較した独立評価は、ChatCFD による比較を除いて見つからなかった。
- 一部の数字（Foam-Agent v1 の版ごとの差、MetaOpenFOAM 2.0、CFDLLMBench の 34%/25%、FlamePilot の Advanced 0.438）は原文で確認していない。
- SU2、PyFR、Basilisk 向けの LLM エージェント論文や MCP サーバーは探しきれていない。
- AGENTS.md やスキルを入れる前後で、エージェントの成功率がどう変わったかを流体パッケージ単位で測った例は見つからなかった。

## Q4. コード型の科学技術パッケージを人間とエージェントの両方にとって使いやすくするもの（エラーメッセージ、既定値、単位、小さな例）

### Takeaway
人間に効く施策とエージェントに効く施策は、ほぼ同じである。具体的には、次に何をすべきかを示すエラーメッセージ、入口での検証（未知のキーワードや不正な組み合わせを即座に `ArgumentError` にする）、CI で実行される小さく完全な例、安定範囲や単位の明示、そして「書かれた指示は実際に検証済みであること」。エージェントに特有なのは、冗長なログを抑えること（トークン効率）と、記憶にある古い API に頼らせない仕組み（現在の定義を確認させる、例を先に読ませる）である。

### Cited Findings
- **JuMP の取り組み（2026-07）**: 「エラーメッセージを明確にし、次に取れる行動を含めた。これがエージェントのデバッグを助ける」。あわせて AGENTS.md を追加し、チュートリアルに learning intentions を書いた。メンテナは、ソルバーログは開発者の好みで作られてきたので簡素化すべきだと述べた。ユーザーからは、ログが冗長でトークン効率が悪いので `set_silent` を既定にしているという声があった。数学的な正しさや性能の誤りは、実行時エラーよりもエージェントが検出しにくい、という指摘も出ている — [Julia Discourse: Improving JuMP for AI agents](https://discourse.julialang.org/t/improving-jump-for-ai-agents/138437)
- **入口での検証**: Breeze は、未知のキーや、インターフェースキーとその変換先を両方指定した場合に `ArgumentError` を出すと文書化している — [Breeze AGENTS.md](https://github.com/NumericalEarth/Breeze.jl/blob/main/AGENTS.md)。逆の例として、PyFR の `"fluid"` 名の要件はエラーメッセージからもドキュメントからも分からず、ユーザーが長時間つまずいた — [PyFR #486](https://github.com/PyFR/PyFR/issues/486)
- **検証済みの指示だけを書く**: Trixi.jl の「動かない指示は、指示がないより悪い」 — [Trixi AGENTS.md](https://github.com/trixi-framework/Trixi.jl/blob/main/AGENTS.md)。WaterLily.jl の「コードが正しい。同じ PR で直す」 — [WaterLily AGENTS.md](https://github.com/WaterLily-jl/WaterLily.jl/blob/main/AGENTS.md)。Oceananigans の「plain ブロックは腐る。jldoctest を使う」 — [Oceananigans AGENTS.md](https://github.com/CliMA/Oceananigans.jl/blob/main/AGENTS.md)
- **失敗から規則を育てる**: Oceananigans では、エージェントがカテゴリー的な誤りをするたびに AGENTS.md に注意書きを足していく — [PR #4946](https://github.com/CliMA/Oceananigans.jl/pull/4946)
- **古い API に頼らせない**: Breeze の「記憶しているシグネチャは古くなるので現在の定義を確認する」 — [Breeze AGENTS.md](https://github.com/NumericalEarth/Breeze.jl/blob/main/AGENTS.md)。Discourse では、AI が古い慣習でコードを書くという指摘に対して、ドキュメントを指すスキルで緩和できるという助言がある — [Julia Discourse](https://discourse.julialang.org/t/poor-impression-on-agentic-development-in-julia-with-codex-skill-issue/136524)
- **例から出発させる**: WaterLily-Examples は「必ず該当する examples/ を読んでから書く。このファイルは API 索引と落とし穴の一覧で、例の代わりではない」とし、物理ごとの代表例の表を載せている — [WaterLily-Examples AGENTS.md](https://github.com/WaterLily-jl/WaterLily-Examples/blob/main/AGENTS.md)。OpenFOAM のエージェント研究でも、チュートリアルを先に探すようにしただけで完走が 4/9 から 9/9 に増えた — [arXiv:2602.11689](https://arxiv.org/html/2602.11689)。テンプレート DB を外すと精度は 48% に落ちる — [arXiv:2506.02019](https://arxiv.org/abs/2506.02019)
- **安定範囲と単位の明示**: FluidX3D は格子単位の推奨範囲（u、nu、力、表面張力）と NaN の症状を数値で示し、SI との変換関数をそろえている。VTK 出力は自動で SI に変換される — [FluidX3D DOCUMENTATION.md](https://raw.githubusercontent.com/ProjectPhysX/FluidX3D/master/DOCUMENTATION.md)。OpenLB はユーザーガイドに独立した UnitConverter の章を設けている — [OpenLB UG 1.5r0 (2022)](https://zenodo.org/records/6469606/files/olb_ug-1.5r0.pdf)
- **ドメイン境界の明確化**: lettuce の境界の重ね方や既定が分からないという issue、任意形状の障害物の置き方が分からないという issue は、API がルールを型やエラーで表していないと、人間もエージェントも推測に頼るしかないことを示している — [lettuce #262](https://github.com/lettucecfd/lettuce/issues/262), [lettuce #252](https://github.com/lettucecfd/lettuce/issues/252)
- **API の安定性**: PhiFlow 3.4.0 の破壊的変更が連鎖し、ユーザーが離脱した — [PhiFlow #211](https://github.com/tum-pbs/PhiFlow/issues/211)。Breeze は、公開コンストラクタのキーワード引数を変える前に確認を求めている — [Breeze AGENTS.md](https://github.com/NumericalEarth/Breeze.jl/blob/main/AGENTS.md)
- **永続セッションとフィードバック**: Trixi は julia-mcp と Kaimon を使った永続 Julia セッションの手順を文書化している — [Trixi docs/agents/julia_mcp.md](https://github.com/trixi-framework/Trixi.jl/blob/main/docs/agents/julia_mcp.md)。Discourse では、エージェントは実際のプロファイル結果を受け取るまで的外れだったという報告がある — [Julia Discourse](https://discourse.julialang.org/t/poor-impression-on-agentic-development-in-julia-with-codex-skill-issue/136524)
- **MCP ツールの自己記述性**: CFD-copilot は、各ツールに構造化されたメタデータを付け、メタデータの検索でツールを選ばせる。ツールの追加にはモデルの再学習が要らない — [arXiv:2512.07917](https://arxiv.org/html/2512.07917v1)

### Inferences（LatticeBoltzmann.jl への示唆。すべて推論）
- 既存の ArgumentError とヒントの方針は、JuMP が 2026年に行った「次の行動を示すエラー」と同じ方向で、人間にもエージェントにも有効と考えられる。PyFR の `"fluid"` 名や lettuce の境界リストのような暗黙の規約を作らず、作るなら入口で検証してエラーにすることが望ましい。
- LBM 固有の落とし穴（Ma の上限、τ が 0.5 に近いときの不安定、格子単位と物理単位の取り違え）は、FluidX3D のように数値範囲を明記するとよい。さらに、UnitConverter や `Simulation` の構築時に警告または `ArgumentError` を出せば、エージェントの「エラーにならない物理的な誤り」を一部だけでもエラーに変えられる。
- 同梱スキルは、WaterLily-Examples の AGENTS.md と同じく「例から出発し、レシピで組み合わせる」構成にするとよい。加えて Oceananigans の validation.md のような物理的妥当性の確認手順（形状を先に可視化、短い試行、NaN と最大速度、既知の解析解との比較）を入れれば、エージェント研究で残っている難所（メッシュや形状、静かな物理エラー）に直接対応できる。
- スキルを CI でテストする方針は、Trixi の「検証済みの指示だけ」や Oceananigans の「jldoctest でないと腐る」と同じ考え方である。他のパッケージがやっていない差別化点として、ドキュメントや README で説明する価値がある。
- 開発者向けの AGENTS.md（リポジトリ内）と、ユーザー向けのスキル（`install_skills` で配布）を分けて書くと、Trixi や WaterLily の「単一の真実の源」方針と矛盾しない。
- ログの出力量は、エージェントのトークン効率に直結する（JuMP の `set_silent` の議論）。既定を静かにし、要約を出す API を用意するとよい。
- CAD から流れ、CAD から伝熱への実行されるチュートリアルは、エージェント研究で最も失敗の多い「形状とメッシュ」の工程を、検証済みのテンプレートとして提供していることになる。この点を明示的に打ち出せる。

### Gaps
- エラーメッセージの質がエージェントの成功率に与える影響を、流体コードについて定量的に測った研究は見つからなかった。
- Unitful のような型レベルの単位処理が、エージェントの誤りを減らすかどうかの証拠は見つからなかった（未確認）。
- 同梱スキルを CI でテストしている流体パッケージは、LatticeBoltzmann.jl 以外に確認できなかった。網羅的な調査ではない。
