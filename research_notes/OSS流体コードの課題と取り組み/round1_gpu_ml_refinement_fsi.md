# 第1回の調査(GPU・微分可能化・格子細分化・FSI)の検証済みの結果

2026-12-20 に、検索・取得・3票の反証投票による検証を行う調査で得た結果。出典 23 件、主張 114 件のうち 25 件を検証し、22 件が残り、3 件を棄却した。

## 要約

検証を通った22件の主張から見える状況は次のとおりです。2025〜2026年のOSS流体コードは、マルチGPUで通信を計算の裏に隠すこと、微分可能化と学習した閉包、GPU上の局所格子細分化、そしてFSIの4つに取り組んでいます。LatticeBoltzmann.jl はこのうち2つで既に先行プロジェクトと同水準です。KernelAbstractions による性能可搬性は Oceananigans.jl と WaterLily.jl も採用しており、随伴・学習閉包も IncompressibleNavierStokes.jl や OpenLB 1.8 と同じ方向を進んでいます。差が残るのは、MPI通信と計算の重ね合わせ(Oceananigans は2023年に内部カーネルと境界カーネルの分割で実装済み)、局所格子細分化(OpenLB も XLB もGPU版はまだ初期段階か単一GPUのみ)、FSI(OpenLB 1.8 で初めて汎用モジュール化)の3つです。効果とコストで並べた推奨順は以下です。(1) 通信と計算の重ね合わせ。コストは低〜中ですが、効果が出るのは1GPUあたりの領域が小さい強スケーリングのときに限られます。(2) 他コードとの性能比較と、学習閉包を既存論文の条件(TGV Re=1600、BGK/KBC と比較)で評価するベンチマーク。どちらも低コストで、再現性と認知度に効きます。(3) 静的な局所格子細分化。比率2、音響スケーリングの時間刻み、セル中心、まず単一GPUで始める案で、効果は大きくコストも大きいです。(4) FSI。コストが大きいので後回しを勧めます。

## 検証を通った発見

### 1. (確度: high、票: 3-0, 3-0, 3-0, 3-0, 2-1)

マルチGPU/MPIのスケーリングでは、通信と計算の重ね合わせが標準的な手法になっています。方式は、ハロー交換を非同期に始めている間に内部セルを更新し、通信が終わってから境界セルを更新するというものです。LatticeBoltzmann.jl では未実装の領域で、実装コストは低〜中です。ただし効果は条件次第です。Oceananigans.jl は PR #3125(v0.88.0、2023年9月)で、`fill_halo_regions!` に `async::Bool` を追加しました。あわせて、各 tendency カーネルを内部カーネルと境界カーネルに分け、内部カーネルをハロー交換中に動かしています。この仕組みは現行コードの `interleave_communication_and_computation.jl` に残っています。LBM でも同じ考え方の OCC があり、他のGPUのデータに依存しないセルを先に更新し、その間にハローを並行して送ります(2503.07898)。LBM はステンシルが局所的なので、内部と境界の分割は Oceananigans より単純にできるはずです。限界も報告されています。Oceananigans は全通信を重ね合わせても、1/12度の計算を64GPUで強スケーリングしたときの効率は52%(FP32)〜55%(FP64)でした。1ステップの計算が約40msまで短くなり、通信を隠しきれなくなったためです。2503.07898 の D3Q27・192^3・8GPU 単一ノードの例では、従来の SoA は約3倍で頭打ちになり、提案手法は6倍以上に達しました。ただし比較対象の側も既に OCC を使っています。差を生んだのは、ハローを隣接方向ごとに連続配置したレイアウトとゼロコピー転送の方で、重ね合わせそのものではありません。さらにこの利得は、1GPUあたりの領域が小さい(150^3 未満)ときに大きく、領域が大きいと約1.5倍まで縮みます。

根拠: [0][1] Oceananigans PR #3125 の本文にある async キーワードと、内部/境界カーネル分割の記述(3-0, 3-0)。[3] 2309.06662 の第2節と第5節にある、全通信の重ね合わせと64GPUでの効率52〜55%の記述(3-0)。[5] 2503.07898 の OCC の定義と、1次元分割・cudaMemcpyPeer の記述(3-0)。[4] 3倍から6倍への改善(2-1)。検証者は、比較対象も OCC を使っており、差は主にハローのレイアウトから来て、効果は小領域に限られると指摘しています。

出典:
- https://github.com/CliMA/Oceananigans.jl/pull/3125
- https://arxiv.org/pdf/2309.06662
- https://arxiv.org/html/2503.07898v2

### 2. (確度: high、票: 3-0, 3-0, 3-0, 3-0)

LatticeBoltzmann.jl が採っている、KernelAbstractions.jl で1つのコードを CPU と複数ベンダーの GPU で動かす設計は、Julia の主要な流体パッケージと同じです。性能可搬性の点では既に同水準です。Oceananigans.jl の論文は、ハードウェア非依存性の大部分を KernelAbstractions と JuliaGPU スタックで実現していると述べています。2025〜2026年には Reactant/Enzyme 経由で TPU 向けの経路も足しましたが、主な手段は今も KA です。WaterLily.jl も KA ベースで、H100 と MI250X で試験し、シリアル CPU 比で最大2桁の高速化を報告しています(マルチスレッド CPU では約5倍で頭打ち)。WaterLily は分散メモリ並列を自前で書かず、ImplicitGlobalGrid.jl(CUDA-aware/ROCm-aware MPI、マルチグリッドの各レベルのハロー更新に対応)に任せています。ただし2026年7月の論文でも、スケーリング結果は CPU だけ(Snellius、FP32、ノード間の弱スケーリングで512ランクまで効率96%超)です。マルチGPU のスケーリングは示されておらず、通信の重ね合わせにも触れていません。つまり Julia 勢の中でマルチGPUの強スケーリングと通信隠蔽を実証したのは Oceananigans だけです。LatticeBoltzmann.jl がここを詰めれば差別化になります。IGG への乗り換えを勧める根拠はなく、背景情報として扱うべきです。

根拠: [2] Oceananigans 論文の KA に関する記述(3-0)。[12] WaterLily 論文が backend-agnostic を掲げ、NVIDIA と AMD で試験したこと(3-0)。[6] WaterLily が IGG で MPI 化し、重ね合わせの記述がないこと(3-0)。[7] スケーリングは CPU だけで、マルチGPUは「ready」という表現にとどまること(3-0)。

出典:
- https://arxiv.org/pdf/2309.06662
- https://arxiv.org/html/2407.16032v3
- https://arxiv.org/pdf/2607.07687

### 3. (確度: high、票: 3-0, 3-0, 3-0, 2-1, 3-0, 3-0)

微分可能シミュレーションと学習閉包では、LatticeBoltzmann.jl は既に最前線と同じ方向にいます。新機能を足すより、他の論文と同じ条件で比較して検証する方が価値があり、コストも低いです。IncompressibleNavierStokes.jl は、全ての離散演算子の随伴カーネルを手書きし、ChainRules に登録しています。これでソルバー全体を逆モードで微分でき、ニューラル閉包を LES の中で a posteriori に学習できます。ただし数ステップ分を展開して微分する方式で、長い時間範囲をメモリ効率よく扱う随伴ではありません。OpenLB 1.8(2025年4月)は、CSE で最適化した随伴ダイナミクスを逆モード AD で自動生成する機能を入れ、最適化の例題も追加しました。2026年の論文では GPU で最大7倍の高速化を報告しています。WaterLily の公開済みの論文とリリースは ForwardDiff による前進モードのみです(1つの入力パラメータで、関数評価の約1.8倍のコスト)。Enzyme による逆モードの PR は2026年12月時点でまだマージされていません。LBM の学習衝突演算子では Bedrunka ら(2412.08229)の NCO があります。不変ネットワークが等変な衝突演算子の中で非物理モーメントの緩和率だけを決める構成で、LatticeBoltzmann.jl の LearnedCumulant(高次キュムラントの緩和率を MLP で決める)とほぼ同じ設計思想です。NCO は 3D Taylor-Green 渦(Re=1600 など)で BGK や KBC より精度が高く、安定性も保っていると報告されています。そこで推奨するのは、LearnedCumulant を同じ TGV の条件で BGK、KBC 相当、Cumulant と比べるベンチマークです。

根拠: [8][9] INS.jl の手書き随伴カーネルと a posteriori 学習(3-0, 3-0)。[18] OpenLB 1.8 の逆モード AD による随伴生成(3-0)。[13] WaterLily が前進モードのみで、逆モード PR が未マージであること(2-1)。[14][15] NCO の設計と、TGV での精度・安定性(3-0, 3-0。ただし単一の preprint で、査読済みかは未確認)。

出典:
- https://arxiv.org/abs/2604.18536
- https://www.openlb.net/news/openlb-release-1-8-available-for-download/
- https://arxiv.org/html/2407.16032v3
- https://arxiv.org/abs/2412.08229

### 4. (確度: high、票: 3-0, 3-0, 3-0, 3-0, 3-0, 3-0)

GPU 上の局所格子細分化は、成熟した LBM フレームワークでも2025〜2026年の時点でまだ初期段階です。LatticeBoltzmann.jl が取り組めば効果は大きいですが、コストも大きいです。OpenLB 1.8(2025年4月)は、Lagrava らの方式による GPU 対応細分化の初期演算子を入れただけでした(例題は gridRefinement/cylinder2d と sphere3d)。続く1.9(2025年12月)もセル中心の細分化を追加した段階で、透過的な局所細分化は今後の課題として残っています。XLB(Apache-2.0)の細分化は Neon バックエンドでのみ使え、入れ子の直方体格子と複数のカーネル融合戦略を持ちます。ただし単一GPUに限られ、Neon のマルチGPUは単一解像度だけです。しかも Neon は PyPI に含まれず、ソースからビルドする必要があります。Latt(2504.04465)は、セル中心(Rohde 方式)の木構造と Z 順序の配置で細分化を書き、ISO C++ の並列アルゴリズム(nvc++ -stdpar=gpu)で GPU ネイティブ級の性能を出しました。A100 の D2Q9 で約10.5 GLUPS で、一様格子の約20.5 GLUPS の半分程度です。ただし静的な格子・2D・NVIDIA のみ・単一GPUです。高水準の可搬性レイヤーでも細分化を書けるという例として、KA の参考になります。AGAL(2308.08085)は、ブロック単位の八分木の森を GPU 上だけで構築・管理する動的 AMR を示し、従来の多くの実装は格子構造を CPU 側に置いていると指摘しています。各方式に共通する設計は、細分化比を2にし、時間刻み比も2にする(音響スケーリング、細かいレベルでサブサイクル)ことです。推奨は、静的でセル中心、比率2の細分化を単一GPUの KA 上で作ることです。動的 AMR やマルチGPUとの組み合わせは後回しにします。

根拠: [17] OpenLB 1.8 の Initial operators for GPU-enabled grid refinement(3-0)。[11][10] XLB の README にある、Neon 限定・単一GPUの細分化と Warp/Neon/JAX の3バックエンド(3-0, 3-0)。[21] Latt の stdpar による細分化(3-0。性能値は著者自身の比較)。[19][20] AGAL の GPU 常駐 AMR と比率2の時間刻み(3-0, 3-0)。

出典:
- https://www.openlb.net/news/openlb-release-1-8-available-for-download/
- https://github.com/Autodesk/XLB
- https://arxiv.org/html/2504.04465v3
- https://arxiv.org/html/2308.08085v3

### 5. (確度: low、票: 3-0)

OpenLB 1.8(2025年4月)は、初めての汎用 FSI モジュールを出しました。プラットフォーム透過で性能最適化済みとされ、変形粒子のせん断流(3D)、剛体弁(2D)、Taylor-Couette(3D)の検証例題が付いています。主要な LBM フレームワークでも FSI の汎用化は2025年になってからだということです。LatticeBoltzmann.jl では未実装で、作るならコストが大きいです。優先度は通信の重ね合わせや細分化より下にするのが妥当です。手を付ける場合は、既にある補間 bounce-back の上に、移動する剛体の境界を作るところから始めるのが現実的だと考えます(推論)。

根拠: [16] OpenLB 1.8 のリリースノートの記述(3-0)。ただし出典は開発者自身のリリースノートだけです。性能最適化済みという表現は彼ら自身の言葉で、独立したベンチマークはありません。

出典:
- https://www.openlb.net/news/openlb-release-1-8-available-for-download/

### 6. (確度: medium、票: 3-0, 3-0, 3-0)

性能を前面に出す方向への移行と、他コードとの性能比較の必要性について。XLB(Autodesk、Apache-2.0)は純粋な JAX から、JAX、NVIDIA Warp、Neon の3バックエンド体制に移りました。単一GPUの性能は Warp、細分化は Neon によるものと説明しています。ただし JAX も、分散マルチGPU用のバックエンドとして残っています。どのプロジェクトも、GLUPS や高速化率といった具体的な数値で自分の位置を示しています(例: Latt の A100 での約10.5〜20.5 GLUPS、WaterLily のシリアル CPU 比で最大2桁)。LatticeBoltzmann.jl は、他コードとの性能比較が未実装です。同じ格子(D3Q19、D2Q9 のキャビティなど)と同じ GPU で、MLUPS/GLUPS とメモリ帯域の利用率を出しておけば、低コストで再現性と認知度を高められます。

根拠: [10] XLB の README(3-0。state-of-the-art は自己申告)。[21][12] の性能値。この発見のうち比較を勧める部分は、各出典の数値から導いた推論で、出典自体が述べていることではありません。

出典:
- https://github.com/Autodesk/XLB
- https://arxiv.org/html/2504.04465v3
- https://arxiv.org/html/2407.16032v3

## 棄却された主張

- (0-3) XLB's open wishlist names heat transfer, free-surface flows, and simulations larger than GPU memory using CPU+GPU coherent memory. So a major differentiable LBM library still lacks thermal and free-surface physics, which LatticeBoltzmann.jl also lacks or has only partly. — https://github.com/Autodesk/XLB
- (0-3) In this version, WaterLily has no distributed-memory (MPI) parallelism and no adaptive mesh refinement: it runs a finite-volume solver on a uniform Cartesian grid. The authors list MPI parallelization and volume-of-fluid multiphase flow as future work, and they say the uniform grid needs vast resources to resolve boundary layers. — https://arxiv.org/html/2407.16032v3
- (1-2) Memory is the main limit on training differentiable LBM. The authors propose a reduced Taylor-Green model with symmetry boundary conditions, which cuts memory use enough to train at higher Reynolds numbers. — https://arxiv.org/abs/2412.08229

## 注意点

網羅性の不足: 検証を通った主張が扱っているのは、観点(1) GPU/マルチGPU、(2) 微分可能化/ML、(3) 格子細分化、(4) FSI だけです。(5) 検証・再現性・ベンチマークの文化、(6) 使いやすさ・docs・LLM エージェント対応、(7) 持続可能性(メンテナ、資金、ライセンス)、(8) I/O・可視化・in situ 処理については、残った主張が1件もありません。この4点について本レポートは何も結論しておらず、記憶で補うこともしていません。対象に挙げたコードのうち、OpenFOAM、SU2、NekRS/Nek5000、PyFR、Basilisk、Trixi.jl、JAX-Fluids、PhiFlow、preCICE、Lettuce、waLBerla/lbmpy、Palabos、FluidX3D についても、残った主張はありません。根拠は Oceananigans、WaterLily、INS.jl、XLB、OpenLB と、いくつかの論文に偏っています。

棄却された主張: 「XLB には熱伝達と自由表面がない」「WaterLily には MPI がない」「微分可能な LBM の主な制約はメモリ」の3件は 0-3 または 1-2 で棄却されたため、使っていません。

信頼度の付け方: 独立した一次出典が2つ以上あり、全て 3-0 の発見を high としました。主要な根拠に 2-1 の分割票を含むもの、または推論が中心のものは medium です。一次出典が1つだけのもの(FSI)は、規則どおり low にしました。

出典の性質: 大半は開発者自身の論文、PR、リリースノートです。性能の主張(Latt の GPU ネイティブ級、XLB の state-of-the-art、OpenLB の performance optimized)は自己申告で、独立した検証はありません。NCO(2412.08229)と INS.jl(2604.18536)は preprint で、査読を経たかは確認していません。2503.07898 の3倍から6倍という数値は、1GPUあたりの領域が小さい場合に限られ、主な要因はハローのレイアウトです。

時期: Oceananigans の重ね合わせの PR は2023年で、その後 API 名が変わっている可能性があります。WaterLily の逆モード AD の PR は進行中で、マージされればこの評価は古くなります。

ライセンス: OpenLB と Palabos は GPL 系なので、リリースノートと論文の記述だけを使い、コードは読んでいません。FluidX3D はどの出典にも出てきません。AGAL はコードのライセンスが不明です。

版の表記: 依頼文の現状記述は v0.5.0 ですが、リポジトリの最新コミットは 0.4.0 のリリースです。比較はタスクで与えられた機能一覧に基づいています。

## 未解決の問い

- LatticeBoltzmann.jl が実際に使う1GPUあたりの領域サイズ(例: 256^3 前後)で、内部/境界分割による通信の重ね合わせとハローの連続配置は、それぞれどれだけ強スケーリングを改善するか。小さい領域でしか効かないなら、優先度を下げるべきか。
- 局所格子細分化をマルチGPUの領域分割と両立させるには何が必要か。XLB(Neon)も Latt も単一GPUに限っており、レベル間の通信とサブサイクルを KA と MPI の上でどう設計するかについては、先行例が乏しい。
- 今回カバーできなかった観点、すなわち検証・ベンチマーク文化、docs と LLM エージェントでの使いやすさ、メンテナ不足と資金、in situ の I/O について、OpenFOAM、SU2、NekRS、PyFR、Trixi.jl、preCICE、waLBerla などはどんな課題を公表し、どう取り組んでいるか。特に preCICE アダプタを用意すれば、FSI や共役熱伝達を自前で実装しなくても済むか。
- AGAL(KhodrJ/AGAL)のコードはどのライセンスか。GPU 常駐の動的 AMR を参考にするなら、読めるかどうかの確認が要る。

## 取得した出典

- https://github.com/CliMA/Oceananigans.jl/pull/3125(GPU移行・性能可搬性・マルチGPU通信隠蔽)
- https://arxiv.org/pdf/2309.06662(GPU移行・性能可搬性・マルチGPU通信隠蔽)
- https://arxiv.org/html/2503.07898v2(GPU移行・性能可搬性・マルチGPU通信隠蔽)
- https://arxiv.org/pdf/2607.07687(GPU移行・性能可搬性・マルチGPU通信隠蔽)
- https://arxiv.org/abs/2604.18536(微分可能シミュレーション・ML統合)
- https://github.com/Autodesk/XLB(微分可能シミュレーション・ML統合)
- https://arxiv.org/html/2407.16032v3(微分可能シミュレーション・ML統合)
- https://arxiv.org/abs/2412.08229(微分可能シミュレーション・ML統合)
- https://www.openlb.net/news/openlb-release-1-8-available-for-download/(LBMの技術フロンティア(格子細分化・自由表面・FSI・多物理連成))
- https://arxiv.org/html/2308.08085v3(LBMの技術フロンティア(格子細分化・自由表面・FSI・多物理連成))
- https://arxiv.org/html/2504.04465v3(LBMの技術フロンティア(格子細分化・自由表面・FSI・多物理連成))
- https://arxiv.org/pdf/2403.01579(LBMの技術フロンティア(格子細分化・自由表面・FSI・多物理連成))
- https://arxiv.org/html/2502.12955v1(LBMの技術フロンティア(格子細分化・自由表面・FSI・多物理連成))
- https://precice.org/(LBMの技術フロンティア(格子細分化・自由表面・FSI・多物理連成))
- https://arxiv.org/pdf/2608.12801(検証・再現性・ベンチマーク文化)
- https://research.tudelft.nl/en/datasets/benchmark-and-profiling-data-underlying-the-publication-waterlily(検証・再現性・ベンチマーク文化)
- https://arxiv.org/html/2506.09242v2(検証・再現性・ベンチマーク文化)
- https://arxiv.org/abs/1711.11468v1(検証・再現性・ベンチマーク文化)
- https://www.osti.gov/biblio/2997986(検証・再現性・ベンチマーク文化)
- https://github.com/su2code/Testcases(検証・再現性・ベンチマーク文化)
- https://arxiv.org/html/2602.11689v1(持続可能性・使いやすさ・LLMエージェント対応(コミュニティ視点))
- https://arxiv.org/html/2509.18178v2(持続可能性・使いやすさ・LLMエージェント対応(コミュニティ視点))
- https://arxiv.org/pdf/2609.30389(持続可能性・使いやすさ・LLMエージェント対応(コミュニティ視点))
