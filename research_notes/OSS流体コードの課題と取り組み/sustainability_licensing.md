# OSS 流体コードの持続可能性: 資金・ガバナンス・ライセンス・コミュニティ(2026年12月時点)

調査日: 2026-12-20。特記のない限り記述は 2026 年 12 月時点の公開情報。古い情報には年を明記。GPL/AGPL プロジェクトはソースコードを読まず、公開ドキュメント・声明のみ参照。FluidX3D も公開ドキュメントのみ。

---

## 1. 資金・ガバナンスのモデルと、各プロジェクトが公に語る保守負担・リスク

### Takeaway
大規模 CFD コードの持続は「小さな中核チーム + 外部資金」に依存しており、最も成熟した OpenFOAM Foundation ですら保守資金は目標の半分(€250k/年 vs 目標 €500k)で、2025 年キャンペーンは失敗と自ら公表している。研究系(Trixi.jl, preCICE, NekRS, Oceananigans)は競争的研究費・国立研究所・慈善財団の組み合わせで、資金の「終わり」(ECP 終了など)がリスクとして明示的に論じられている。単独開発者(FluidX3D)はライセンス制限で収益化余地を残す一方、外部貢献の受け入れを絞っている。

### Cited Findings

**OpenFOAM Foundation(openfoam.org)**
- 2025 年の資金目標は €500k。2025 年 11 月の追記で「2025 年キャンペーンは不成功」、v13 リリースにもかかわらず支援額は前年比 2% 減と公表(元記事は 2024-11-05、著者 Chris Greenshields) — [Funding OpenFOAM in 2025](https://openfoam.org/?p=9013)
- 保守を担う CFD Direct は「5 人の会社」で 1.6M 行の C++ を保守・開発し、成果を Foundation に渡して GPL で公開。支援組織の拠出は現在 €250k、「This current total is inadequate」、2026 年目標 €500k、その後 3〜4 年さらに増額が必要と記述(2025-11-13) — [Funding OpenFOAM in 2026](https://openfoam.org/?p=9779)
- 有償メンテナンスプランは Platinum €100k/年、Gold €25k、Silver €5k — [Funding OpenFOAM in 2025](https://openfoam.org/?p=9013)
- 2026-12-01 公開の 2027 年キャンペーンでも「現在 €250k」「2027 年目標 €500k」と同じ数字。€250k は大手商用 CFD 売上の約 0.1% と比較し、プロプライエタリのライセンス料を節約している商用依存組織に支援を要請。CFD Direct は「a small company」と記載(人数の記載なし) — [Funding OpenFOAM in 2027](https://openfoam.org/news/funding-2027/)
- 2026-07-14 に v14 リリースがニュース欄に掲載 — [openfoam.org news(検索結果スニペット)](https://www.openfoam.org/news)
- 過去の論考として CFD Direct の「OpenFOAM sustainability 2018」「effective OpenFOAM maintenance」がある(2018 年頃、内容は本調査で未精読) — [cfd.direct management](https://cfd.direct/openfoam/management/)

**OpenCFD / ESI(openfoam.com)**
- 半年ごとのリリース(v2506 = 2025 年 6 月、v2512 = 2025 年 12 月)。v2512 でコアリポジトリを develop.openfoam.com から gitlab.com/openfoam へ移行 — [OpenFOAM v2512 release](https://www.openfoam.com/news/main-news/openfoam-v2512)
- OpenCFD は ESI Group の子会社で、ESI は Keysight Technologies の傘下に。「ESI Business Unit, as part of Keysight Technologies, strengthens commitment to OpenFOAM」との発表あり — [ESI news](https://www.esi-group.com/news/esi-business-unit-as-part-of-keysight-technologies-strengthens-commitment-to-openfoam)
- 2018 年に OpenCFD と産学パートナーが「OpenFOAM Governance」を設立、スポンサー等からなる Steering Committee を置く(Wikipedia 記載。委員リストは古い可能性あり) — [Wikipedia: OpenFOAM](https://en.wikipedia.org/wiki/OpenFOAM)

**SU2 Foundation**
- オランダの Stichting SU2(デルフト、ANBI 公益財団)。理事会(議長・事務局長 Thomas D. Economon ほか)と 10 名の Advisory Council、いずれも無報酬。資金はスポンサー制度: Platinum = Bosch、Gold = TU Delft, Politecnico di Milano, NIA, Cadence, Univ. Twente、Silver = CloudHPC, Tecplot, Stanford ほか。第 7 回 SU2 Conference は 2026-11 ミラノ — [SU2 Foundation](https://su2foundation.org/)
- 2019 年の記事で NWO(オランダ研究評議会)を創設メンバーとして言及、「open source の落とし穴を克服する」ことが財団設立の動機(2019 年情報) — [TU Delft news 2019](https://tudelft.nl/en/2019/lr/su2-foundation-wants-to-overcome-pitfalls-of-open-source)

- SU2 本体は LGPL-2.1。README の最新版表記は 8.6.0「Harrier」(リリース日はページから取得できず) — [su2code/SU2](https://github.com/su2code/SU2)

**PyFR**
- Imperial College London 航空学科 Peter Vincent グループ(vincentlab)が開発 — [Vincent Lab](https://imperial.ac.uk/aeronautics/research/vincentlab); [vincentlab/PyFR](https://github.com/vincentlab/PyFR)
- EPSRC と欧州委員会を PyFR 関連論文のスポンサーとして記録。後継的な Emerald/Hyperflux も EPSRC 資金 — [Imperial Spiral record](https://spiral.imperial.ac.uk/entities/publication/e483541c-7084-4de7-bbfa-1b954a2ad807); [SES: Hyperflux](https://www.ses.ac.uk/solving-unsteady-fluid-flows-with-hyperflux/)

**Nek5000 / NekRS(DOE)**
- ECP は終了し、サイトは「historical references」として保持 — [exascaleproject.org](https://www.exascaleproject.org/?p=20842)
- ECP の技術作業は 2023-12-31 終了、約 1,000 人分の資金が終了。ECP Software Technology を「Sustainable Research Software Institute」へ移す暫定モデルを提案(2023 年論文) — [arXiv 2308.14954](https://arxiv.org/abs/2308.14954)
- ポスト ECP の持続組織 PESO(Post-ECP Software Sustainability Organization)の提案書(PI: Michael Heroux) — [PESO Proposal](https://leadershipscientificsoftware.github.io/files/PESO-Proposal.pdf)
- 2022 年時点で「ポスト ECP の持続活動は ECP のスコープ外」と明言 — [ASCAC 2022-03 ECP Update](https://science.osti.gov/-/media/ascr/ascac/pdf/meetings/202203/ASCAC_202203_ECP_Update-_Kothe-Diachin.pdf)
- NekRS は Argonne の ALCF ほかにとって「mission critical application」と位置づけ — [JLSE project page](https://jlse.anl.gov/projects/application-performance-science/development-and-optimization-nekrs-cfd-solver-accelerated)
- NekRS は DOE NEAMS プログラムで長く開発され、INCITE 2025 等の計算資源配分で利用継続。2026 年 Gordon Bell 賞ファイナリストのプロジェクトでも使用 — [ALCF project](https://alcf.anl.gov/science/projects/accelerating-deployment-next-generation-nuclear-power-using-high-fidelity-cfd); [HPCwire 2026](https://www.hpcwire.com/off-the-wire/exascale-fusion-simulation-team-named-finalist-for-2026-gordon-bell-prize/)

**Trixi.jl(Julia, DG 法)**
- DFG Research Grant「Accessible extreme-scale computing with Trixi.jl and the Julia programming language」(2023 年開始、申請者 Ranocha, Schlottke-Lakemper)。チュートリアル・ワークショップ、Julia HPC コミュニティとの連携も計画 — [GEPRIS 528753982](https://gepris.dfg.de/gepris/projekt/528753982)
- README は DFG Excellence Cluster (EXC 2044)、ERC Starting Grant、スウェーデン研究評議会、NSF 2 件を謝辞に記載(検索結果経由、README 本体は未精読) — [Trixi.jl README](https://github.com/trixi-framework/Trixi.jl)
- ガバナンス: 「principal developers のグループが開発を調整」、6 名(Schlottke-Lakemper/Augsburg, Gassner/Köln, Ranocha/Mainz, Winters/Linköping, Chan/UT Austin, Rueda-Ramírez/UPM)。principal developers + contributors =「The Trixi.jl Authors」としてライセンス上の著作者を集合的に定義 — [Trixi.jl Authors](https://trixi-framework.org/TrixiDocumentation/dev/authors/)
- ユーザー・開発者ワークショップ TRUDI 2026 を DFG 研究ユニット SNuBIC (FOR5409) と共催 — [NumSim news Köln](https://www.mi.uni-koeln.de/NumSim/category/news/)

**Oceananigans.jl(CliMA)**
- 2020 年の JOSS 論文は Eric and Wendy Schmidt(Schmidt Futures 経由)と NSF の支援を謝辞に記載(2020 年情報) — [JOSS 10.21105/joss.02018](https://joss.theoj.org/papers/10.21105/joss.02018.pdf)
- CliMA は Caltech・MIT・NASA JPL の連合 — [CliMA GitHub](https://github.com/CliMA); [JPL](https://science.jpl.nasa.gov/projects/clima-climate-modeling-alliance/)
- 2025 年の総説論文 arXiv:2502.14148(筆頭 Gregory L. Wagner) — [arXiv 2502.14148](https://arxiv.org/abs/2502.14148)
- Ocean Sciences でタウンホールを開催するなどユーザーコミュニティ形成を実施 — [CliMA blog](https://clima.caltech.edu/?p=1624)

**WaterLily.jl**
- 開発者 Gabriel D. Weymouth と Bernat Font はともに TU Delft 機械工学部所属(Font は BSC にも所属)。2025 年に論文化 — [TU Delft repository](https://repository.tudelft.nl/record/uuid:5f5faf77-6e5d-4b01-b561-16e61f628154); [arXiv 2407.16032](https://arxiv.org/html/2407.16032v3)
- リポジトリは個人 (weymouth/WaterLily) から組織 WaterLily-jl へ移行済み — [WaterLily.jl docs](https://waterlily-jl.github.io/WaterLily.jl/dev)

**XLB(Autodesk)**
- Autodesk 組織下の公式リポジトリ、Apache-2.0。バックエンドは JAX(分散マルチ GPU/TPU)、NVIDIA Warp(単一 GPU)、Neon(マルチ GPU・マルチ解像度)。Warp と Neon の extras は同一環境に共存不可。Releases 欄は空、367 commits、531 stars、93 forks。ロードマップの Wishlist で外部 PR を歓迎 — [Autodesk/XLB](https://github.com/Autodesk/XLB)
- v0.2.0 で完全な書き直しと Warp バックエンド導入(フォークの README 記載) — [mehdiataei/XLB](https://github.com/mehdiataei/XLB)

**preCICE(DFG)**
- DFG「研究ソフトウェア持続性」公募で preDOM(2018–2022)、「研究ソフトウェアのユーザビリティ」公募で preECO(2023–2026、アダプタ/適用例のコミュニティ主導エコシステム、自動化、トレーニング)、個人研究費(2022–2025) — [GEPRIS 391150578](https://gepris.dfg.de/gepris/projekt/391150578); [GEPRIS 528693298](https://gepris.dfg.de/gepris/projekt/528693298); [GEPRIS 515015468](https://gepris.dfg.de/gepris/projekt/515015468)
- BMUV(preATHLET)、KONWIHR、SimTech、SPPEXA からも資金 — [precice.org/about(検索結果スニペット)](https://precice.org/about)

**FluidX3D(単独開発者)**
- README の Contact で Dr. Moritz Lehmann を唯一の開発者・保守者と記載。GitHub UI 上「Only collaborators can create PRs」で外部 PR を受け付けていない — [FluidX3D README](https://github.com/ProjectPhysX/FluidX3D)
- 2026 年 5 月に v3.7 リリース(性能最適化) — [Phoronix](https://phoronix.com/news/fluidx3d-3.7-released)
- 作者は PhD 時代に商用 CFD ライセンスやプロ用 GPU を買えなかったため自作したと説明 — [CFD Online forum](https://www.cfd-online.com/Forums/main/246049-no-one-talking-about-fluidx3d-post839759.html)

**Palabos / OpenLB / waLBerla / Lettuce**
- Palabos: 商用活用は FlowKit 経由。NUMECA が FlowKit を買収、それ以前 2 年間 Palabos の産業利用で独占提携し、新しい LB コード OMNIS/LB を開発(記事の年は未確認。数年前の情報) — [Digital Engineering 24/7](https://www.digitalengineering247.com/article/numeca-acquires-flowkit/cfd)
- OpenLB は KIT Lattice Boltzmann Research Group が開発 — [lbrg.kit.edu/openlb](https://www.lbrg.kit.edu/openlb/)
- waLBerla のサイトに「funded by」欄はあるが資金提供者名は取得できず — [walberla.net](https://www.walberla.net/)

**横断的な議論(ECP 後の持続)**
- Heroux は ECP 後の持続可能性について講演・提案(2023) — [Heroux, HPC User Forum 2023](https://www.hpcuserforum.com/wp-content/uploads/2023/09/Mike-Heroux-ECP-Update-and-Future-Sustainability.pdf)

### Inferences
- OpenFOAM の数字は「目標 €500k / 実績 €250k」が 2025→2027 で横ばいのまま。成熟・広範に使われるコードですら、利用者の自発的拠出は保守コストに届かない。単独メンテナの小規模パッケージが資金で保守を回すことは現実的でなく、「保守コストを下げる」方向が唯一の現実解。
- 研究費依存プロジェクト(Trixi.jl, preCICE)は、持続そのものを研究テーマ化した助成(DFG の research software 公募)を取りに行っている。一方 NekRS は ECP 後も Argonne の「mission critical」という制度的位置づけで生き残っている(明示的な後継資金ラインは確認できず)。いずれも個人パッケージには適用しにくいが、「所属機関の業務・研究に組み込む」ことが持続の決定因である点は共通。
- Trixi.jl のように著作者を「The X.jl Authors」と集合的に定義し、principal developers を複数機関に分散させると bus factor が下がる。LatticeBoltzmann.jl も将来外部コントリビュータが出た場合、LICENSE の著作者表記を集合名にしておくと移管が容易。
- FluidX3D は「単独開発者 + 非商用ライセンス + 外部 PR 不受理」で、レビュー負担をゼロにする代わりにコミュニティ化を放棄した構図。低保守モードの一つの極端例として参照価値がある。
- XLB は Releases 欄が空で、マルチバックエンド(JAX/Warp/Neon)の依存関係衝突を README で注意している。GPU ベンダースタックへの依存は企業プロジェクトでも保守負担になる。LatticeBoltzmann.jl では GPU バックエンドを package extension に閉じ込めておくことが依存の変動を局所化する上で重要。

### Gaps
- PyFR のガバナンス文書・2025–2026 年の資金状況: 未確認(下記の EPSRC/EC 関連のみ確認)。
- Palabos/OpenLB/waLBerla/Lettuce の現在の資金源: 未確認。
- WaterLily.jl の資金源(Font のページに謝辞欄はあるが内容未取得): 未確認。
- CliMA/Oceananigans の 2025–2026 年の現行資金提供者(Schmidt Sciences 等): 未確認。CliMA のスポンサー名は取得できず。
- NekRS の ECP 後の明示的な資金ライン: 未確認(NEAMS・INCITE・Argonne の位置づけという間接証拠のみ)。PESO の実際の成立状況も未確認。
- OpenFOAM 2026 年キャンペーンの最終結果(2027 年記事に記載なし): 未公表/未確認。
- 各プロジェクトが「bus factor」「GPU ベンダースタック変動」を明示的に語った一次声明は、XLB の依存衝突注意書き以外は取得できず。

---

## 2. ライセンス選択とその帰結(GPL vs permissive、非商用、Apache-2.0、MIT)

### Takeaway
CFD/LBM 分野では「copyleft(GPL/AGPL)は商用利用の障壁」という認識が明示的に共有されており、XLB(Apache-2.0)や gLBM(Apache-2.0)は permissive を選んだ理由としてそれを公言している。OpenFOAM は GPL でも商用エコシステムが大きいが、それが保守資金に還元されない(上記 €250k)。FluidX3D は非商用・軍事利用禁止・AI 学習禁止のカスタムライセンスで OSI 定義の open source ではなく、作者自身「source-available」と称する。

### Cited Findings
- OpenFOAM は CFD Direct の成果を Foundation が GPL で公開 — [Funding OpenFOAM in 2025](https://openfoam.org/?p=9013)
- OpenFOAM Foundation は「proprietary licence fees を節約している商用依存組織」に資金を要請(GPL コードの商用フリーライドが資金不足の背景という主張) — [Funding OpenFOAM in 2027](https://openfoam.org/news/funding-2027/)
- XLB 論文:「Apache License を選んだことで、他の LBM ライブラリの GPL 系ライセンスに比べ学術・商用利用に魅力的」 — [arXiv 2311.16080](https://arxiv.org/html/2311.16080v3)
- gLBM の JOSS 論文: OpenLB と Palabos の copyleft ライセンスは知財保護を求める商用プロジェクトでの利用を制限するため、Apache 2.0 を選択 — [JOSS 10.21105/joss.02555](https://joss.theoj.org/papers/10.21105/joss.02555.pdf)
- SU2 は LGPL-2.1(弱い copyleft) — [su2code/SU2](https://github.com/su2code/SU2)
- PyFR は 3-Clause New BSD(2014 年論文および GitHub) — [vincentlab/PyFR](https://github.com/vincentlab/PyFR); [arXiv 1312.1638](https://ar5iv.labs.arxiv.org/html/1312.1638)
- Palabos は AGPLv3 — [palabos.unige.ch](https://palabos.unige.ch/); [Debian review](https://dfsg-new-queue.debian.org/reviews/palabos)
- OpenLB は GPLv2 — [OpenLB mirror README](https://github.com/freiler/OpenLB); [Wikipedia: OpenLB](https://en.wikipedia.org/wiki/OpenLB)
- waLBerla は GPLv3 — [lssfau/walberla](https://github.com/lssfau/walberla)
- Lettuce(PyTorch LBM)は MIT — [lettucecfd docs](https://lettucecfd.readthedocs.io/en/latest/readme.html)
- FluidX3D LICENSE.md(Copyright 2022-2026 Dr. Moritz Lehmann、カスタム): 公的研究・教育・個人利用は可、改変・再配布可。商用利用禁止(第三者への有償製品/サービス含む)、軍事利用禁止、ソースコードで AI モデルを学習することを禁止、改変バイナリ/結果を公開する場合は改変ソース同梱、論文では指定論文の引用。商用利用には著作権者の明示的許可が必要 — [FluidX3D LICENSE.md](https://github.com/ProjectPhysX/FluidX3D/blob/master/LICENSE.md)
- FluidX3D README FAQ: 「Commercial use is not allowed with the current license」、将来「second, commercial license」を追加するかもしれない、open-source にしない理由は「無報酬のまま他者に利益を搾り取られたくない」、自身で「source-available no-cost non-commercial」と分類 — [FluidX3D README](https://github.com/ProjectPhysX/FluidX3D)
- リポジトリメタデータ上のライセンスは「other」 — [repos.ecosyste.ms](https://repos.ecosyste.ms/hosts/GitHub/repositories/ProjectPhysX/FluidX3D)
- CFD Online で、商用・軍事利用を除外する以上 open source ではなく source-available だという指摘(技術的指摘として) — [CFD Online thread](https://www.cfd-online.com/Forums/main/246049-no-one-talking-about-fluidx3d-post839730.html)
- 「10 simple rules for making your software outlive your job」: OSI 承認ライセンスを LICENSE ファイルで明示、独自ライセンスやパブリックドメイン放棄は避ける、コードに CC は使わない — [arXiv 2505.06484v2](https://arxiv.org/html/2505.06484v2)
- BSSw の終了ガイド: 終了時は MIT/ISC など permissive ライセンスでの公開を推奨 — [BSSw: Discontinuing a research software project](https://bssw.io/items/discontinuing-a-research-software-project)

### Inferences
- LatticeBoltzmann.jl の MIT は、Julia エコシステムの慣行および XLB/gLBM/Lettuce が示す「permissive の方が商用・学術で採用されやすい」という論理と整合。低保守モードでは、第三者が自由にフォーク・継承できる permissive ライセンスは「後継者の出現確率を上げる」保険として機能する。
- 一方、MIT は商用利用からの還元を保証しない。OpenFOAM(GPL)ですら還元が不十分であることから、ライセンスで還元を強制する戦略はそもそも有効性が薄く、FluidX3D 型の非商用制限は OSI 非準拠・Julia General の慣行からも外れ、コミュニティ化と両立しにくい。
- FluidX3D の AI 学習禁止条項は 2020 年代後半の新しい論点だが、Julia パッケージで類似条項を入れると OSI 非準拠になるため、MIT 維持が妥当。

### Gaps
- ライセンス別の採用数・フォーク数・商用利用実績の定量比較: 信頼できる資料なし(未確認)。
- Palabos の商用デュアルライセンス提供の有無: 未確認。
- FluidX3D の商用ライセンスが 2026 年時点で実際に提供されているか: README は「maybe later」のまま、未確認。

---

## 3. 研究ソフトウェア持続性の文献と「低保守モード」の具体的プラクティス

### Takeaway
2024–2026 年の文献(10 simple rules 2025、ITHAKA S+R 実践ガイド 2026-05、BSSw 2024、SSI、GitHub Blog 2025)は一致して「終了/休止/移管のどれかを明示的に選ぶ」「状態を README に宣言する」「DOI 付きでアーカイブ」「引用メタデータ」「削除せずアーカイブ」を推奨する。Julia 固有には、General 登録は恒久で、廃止は `[metadata.deprecated]` で表現する。JOSS は 2026 年 1 月から生成 AI 利用の開示を必須化し、6 か月以上の公開開発履歴を要求。Julia 1.10 は 2026 年 11 月時点でも LTS。

### Cited Findings

**一般文献**
- Littauer, Wilson ら 22 名「10 simple rules for making your software outlive your job」(v2: 2025-10-28): (1) 法・方針の確認 (2) 脅威モデル (3) 終了・休止・移管のいずれかを決め、後継計画か成果サマリを書く (4) OSI ライセンス (5) 複数の場所に保存 (6) コミュニティ採用 (7) 時間があれば DOI・引用メタデータ・ドキュメント・依存ファイル・テスト・貢献ガイド (8) 急ぐ場合は使い方ドキュメント・スクリーンキャスト・アーカイブ優先 (9) 経験を共有 (10) 組織化。具体策: リリースごとに DOI、CITATION.cff / codemeta.json、ORCID、Codeberg 等非営利ホストへのミラー、Software Heritage/Zenodo へのアーカイブ、Issue/Wiki をプレーンテキストで保存、「unfunded / unmaintained」などの状態ノート、NumFOCUS 等の fiscal sponsor、機関名に縛られないプロジェクト名、外部コントリビュータを最低 1 人 — [arXiv 2505.06484v2](https://arxiv.org/html/2505.06484v2)
- ITHAKA S+R「Practical Guide for Sustaining Open Source Software in the Research Enterprise」(2026-05-27、NSF・Sloan・CZI 支援): 4 つの持続経路 Archive-only Path(Q-tip software)/ Stewardship Path(透明性と再現性のための中程度の保守)/ Community Path / Infrastructure Path を選ぶ意思決定フロー。「多くの研究 OSS は "purpose-built Q-tips" であり、それ自体のために持続させるべきではない」「保守されなくても citable・discoverable・preserved であるべき(Archival Sustainability)」。引用可能性の実務として JOSS / SoftwareX / JORS への出版、CITATION.cff、リリースへの DOI(Zenodo, Figshare)、semver 的バージョニング、README の「How to Cite」。人的基盤が弱い場合は CURIOSS、SustainOSS、FOSS Foundations Directory などに支援を求めることを推奨 — [ITHAKA S+R guide (PDF)](https://sr.ithaka.org/wp-content/uploads/2026/05/SR-Sustaining-Open-Source-Software-Practical-Guide.05.27.26.pdf)
- 同ガイドの元となるワークショップ報告(2026-03-25) — [doi:10.18665/sr.325189](https://doi.org/10.18665/sr.325189)
- BSSw「Discontinuing a research software project」(Mark C. Miller, 2024-01-22): 最終リリース、permissive ライセンスでの公開、ソースツリー直下に `final-status.txt` 等で最終状態を記録、GitHub Pages 等で恒久的な 1 ページ、Software Heritage / DOE Code / Zenodo でアーカイブと永続識別子、教訓の公表、再利用可能部品の切り出し、利用者への早期告知とサポート方針・代替ツールの案内 — [BSSw](https://bssw.io/items/discontinuing-a-research-software-project)
- GitHub Blog(2025-05-06):「削除よりアーカイブ」。アーカイブは read-only 化し未保守であることを伝える。深刻な脆弱性など有害な場合のみオフライン化を検討 — [GitHub Blog: Dos and don'ts when sunsetting open source projects](https://github.blog/opensource/maintainers/dos-and-donts-when-sunsetting-open-source-projects/)
- SSI「Your project is ending? Don't panic」: プロジェクト終了時にソフトウェアをどうするか決めるためのブリーフィング — [software.ac.uk](https://www.software.ac.uk/guide/your-project-ending-dont-panic)
- VU Amsterdam: Zenodo は GitHub 連携で永続 DOI を付与、アーカイブはバックアップや VCS とは異なり長期保存が目的 — [VU Research Support Handbook](https://rdm.vu.nl/topics/software-archiving.html)
- Ithaka 報告は「Many projects disappear within their first few years due to a lack of sustainability planning」と記述 — [ITHAKA S+R guide (PDF)](https://sr.ithaka.org/wp-content/uploads/2026/05/SR-Sustaining-Open-Source-Software-Practical-Guide.05.27.26.pdf)

**Julia 固有**
- General の登録は恒久で、バージョンの上書きやコード削除は不可。他者の登録の上書きは重大な不正(あるいは長期不在・死亡)時のみの「nuclear option」 — [Discourse: Procedures for package renaming, deletion and deprecation](https://discourse.julialang.org/t/procedures-for-package-renaming-deletion-and-deprecation/48108)
- Pkg の `[metadata.deprecated]` テーブル(`reason`, `alternative` を認識)。deprecated パッケージは `pkg> status` で `[deprecated]` 表示され、タブ補完から除外。使用自体は禁止されない — [Pkg docs: Registries](https://pkgdocs.julialang.org/v1/registries/)
- Julia 1.10 は 1.11.0 リリース時に LTS 化 — [Discourse: v1.11.0 released and v1.10 is now LTS](https://discourse.julialang.org/t/julia-v1-11-0-has-been-released-and-v1-10-is-now-lts/121064)
- 1.10.14 が 2026-11-22 に「1.10 LTS シリーズ」14 番目のパッチとしてリリース — [Discourse: Julia v1.10.14](https://discourse.julialang.org/t/julia-v1-10-14-has-been-released/143093)
- Julia 1.13.0 は 2026-09-10 にリリース、1.13.1 が 2026-09 時点の最新安定版 — [Julia 1.13 Highlights](https://julialang.org/blog/2026/09/julia-1.13-highlights/); [This month in Julia World 2026-09](https://discourse.julialang.org/t/this-month-in-julia-world-2026-09/139786)
- Discourse で「vibe-coded パッケージの General 登録を防ぐ規則を設けるべきか」(2025-10-16、ericphanson)。triage 担当者から「no vibe-coding」基準を望む声、Rackauckas は LLM 由来かではなく品質(ドキュメント・テスト・実利用・正しいライセンス)で判断すべき・ドキュメントと CI を要件に、Keno は AI 利用の開示要求を提案。スレッド上の最終決定は確認できず — [Discourse thread 133205](https://discourse.julialang.org/t/should-general-have-a-guideline-or-rule-preventing-registration-of-vibe-coded-packages/133205)

**JOSS(2026 年方針)**
- JOSS は生成 AI の利用を許可するが、論文に AI 利用開示セクションを必須化(未使用なら明記、使用なら用途と正しさの検証方法を記述)。不完全・不正確な開示は倫理違反(デスクリジェクトから所属機関への通知まで) — [JOSS Policies](https://joss.readthedocs.io/en/latest/policies.html); [JOSS Paper format](https://joss.readthedocs.io/en/latest/paper.html)
- JOSS ブログ(2026-01):コミット履歴が数週間しかない新しいプロジェクトは追加審査の対象になりうる。非公開で開発されたプロジェクトは、投稿前に最低 6 か月の公開開発履歴が必要 — [JOSS blog: Preparing JOSS for a generative AI future](https://blog.joss.theoj.org/2026/01/preparing-joss-for-a-generative-ai-future)
- rOpenSci も 2026-02 にソフトウェア審査の AI ポリシーを試行 — [rOpenSci blog](https://ropensci.org/blog/2026/02/26/ropensci-ai-policy/)
- XCALibre.jl(Julia の非構造 FV CFD)は 2025 年に JOSS 掲載 — [XCALibre.jl](https://github.com/mberto79/xcalibre.jl)

**補足: arXiv 2602.11689**
- 「A Preliminary Assessment of Coding Agents for CFD Workflows」(Xiao ら、2026-02-12)。OpenFOAM のワークフローをコーディングエージェントで自動化する評価(FoamBench-Advanced)であり、持続可能性・保守の議論は含まない。本テーマとの関連は低い — [arXiv 2602.11689](https://arxiv.org/abs/2602.11689)

### Inferences(LatticeBoltzmann.jl への適用)
1. **状態宣言**: ITHAKA の 4 経路では「Stewardship Path」(再現性と透明性のための中程度の保守)が該当。README 冒頭に「feature-complete / maintenance mode: バグ修正と Julia 新版への追従のみ、新機能 PR は原則受け付けない(または歓迎するがレビューは遅い)」と明記し、BSSw の `final-status` 相当として設計目標・主要判断・既知の制限を docs に 1 ページ置くのが文献と整合する。
2. **CI**: Julia 1.10 は 2026-11 時点でも LTS なので、現行の `1` + `1.10` の CI 行列は妥当。LTS が変わったら下限を上げる(compat の julia 下限も合わせて更新し、minor バージョンを上げる。これは Julia コミュニティの慣行に基づく推論で、本調査では出典未取得)という方針を明文化しておくとよい。
3. **Zenodo DOI**: Zenodo の GitHub 連携は有効化後に作成されたリリースのみアーカイブする(Zenodo 側仕様、本調査で一次資料は未取得 → 未確認だが一般的に知られた挙動)。次の TagBot リリース前に有効化し、CITATION.cff と README の「How to cite」を追加すると、10 rules と ITHAKA の推奨を最小コストで満たす。Software Heritage への保存依頼も無料で追加可能。
4. **JOSS**: 2026 年方針では AI 利用開示が必須、非公開開発なら 6 か月以上の公開履歴が必要、コミット履歴が数週間のプロジェクトは追加審査。本パッケージの GitHub リポジトリ作成は 2021-11 で現在 public(直近 90 日に private→public 切替イベントなし)だが、全 124 コミット中 112 が 2026-12 に集中し、タグ v0.1.0〜v0.5.0 もすべて 2026-12-11〜19。形式上の公開期間は満たす可能性が高いが、「数週間の集中開発」に該当するため、**今すぐの投稿は追加審査のリスクが高い。低保守モードで公開開発を続け、2027 年半ば(活発な公開開発が約 6 か月に達する頃)以降の投稿が無難**(推論)。開発に AI エージェントを用いているなら、論文に用途と検証方法(テスト・ベンチマーク・既知解比較)を記述する必要がある。
5. **退役手順**: General の登録は消せないので、将来やめるときは (a) README に unmaintained を明記 → (b) GitHub でアーカイブ → (c) 代替パッケージがあれば General に `[metadata.deprecated]` の `reason` / `alternative` を PR、という順が Julia の仕組みと文献の双方に沿う。
6. **semver / deprecation**: 低保守モードでは破壊的変更を避け、必要時は `Base.@deprecate` で 1 minor 期間警告してから削除する、という最小方針を CONTRIBUTING か docs に書けば、CompatHelper による依存更新 PR を「CI が通れば機械的にマージ」で回せる(推論)。
7. **品質シグナル**: General の vibe-coding 議論の論点(ドキュメント・テスト・実利用・ライセンス)は、既に Documenter・CI・MIT を備える本パッケージでは満たされている。AI 利用の開示を README か docs に一文入れておくと、JOSS・General 双方の議論の流れに先回りできる(推論)。

### Gaps
- URSSI・US-RSE の 2025–2026 年の具体的ガイダンス: 本調査では一次資料未取得(未確認)。
- Julia エコシステムの保守状況に関する実証研究(単独メンテナ比率、放棄率など)の 2024–2026 年論文: 見つからず(未確認)。
- General registry が AI 生成パッケージについて正式ガイドラインを採用したか: 未確認(関連スレッドが 2026 年に続いている模様)。
- Julia 1.10 の LTS 後継・サポート終了時期: 公式発表を確認できず(未確認)。
- Zenodo GitHub 連携の仕様の一次資料: 未取得。
- CompatHelper / TagBot を低保守モードでどう運用するか(自動マージ方針、更新頻度など)についての出典は収集できず(未確認)。上記 6 の運用案は推論。
- ソフトウェア EOL(廃止)手順に関する体系的文献が乏しいという指摘を検索結果で見たが、出典が匿名文書のため採用せず(未確認)。

---

## 4. JuliaFluids のような組織はあるか / Julia の CFD パッケージはどう連携しているか

### Takeaway
`github.com/JuliaFluids` は 2026-12 時点で 404 で、少なくともその名前の GitHub 組織は確認できなかった。Julia の CFD パッケージは各研究グループ単位の GitHub 組織(trixi-framework, CliMA, WaterLily-jl など)で分散的に運営されており、横の連携はワークショップ(Julia4PDEs 2026、JuliaCon の PDE ミニシンポジウム、Julia HPC ワークショップ)や比較ページを通じた緩いもの。

### Cited Findings
- `https://github.com/JuliaFluids` は WebFetch で HTTP 404(2026-12-20 時点) — [github.com/JuliaFluids](https://github.com/JuliaFluids)
- Julia4PDEs 2026 ワークショップ(VU Amsterdam、2026-03-26〜27、GalerkinToolkit.jl チーム主催、参加無料)。開会スライドで「bi-annual な Julia4PDEs 会議シリーズのキックオフ」と位置づけ — [Julia4PDEs 2026](https://galerkintoolkit.github.io/Julia4PDEs-2026); [Welcome slides](https://galerkintoolkit.github.io/Julia4PDEs-2026/assets/slides/Welcome.pdf); [Discourse 告知](https://discourse.julialang.org/t/julia4pdes-2026-workshop-at-vrije-universiteit-amsterdam/134524)
- Julia4PDEs 2026 では WaterLily.jl の発表もあり、両メンテナは TU Delft 所属として記載 — [Julia4PDEs slides (Font)](https://galerkintoolkit.github.io/Julia4PDEs-2026/assets/slides/Font.pdf)
- JuliaCon 2026 で PDE とその応用のミニシンポジウム — [Discourse: Minisymposium on PDEs (JuliaCon 2026)](https://discourse.julialang.org/t/minisymposium-on-partial-differential-equations-and-its-applications-juliacon-2026/135600)
- JuliaCon 2026 で Julia HPC ワークショップ(PC2 Paderborn) — [PC2 announcement](https://pc2.uni-paderborn.de/about/announcements/news-events/article/julia-hpc-workshop-at-juliacon-2026)
- Trixi.jl の DFG 課題は Julia HPC コミュニティとの積極的連携を計画に含む — [GEPRIS 528753982](https://gepris.dfg.de/gepris/projekt/528753982)
- 流体パッケージの比較ページ(Julia Package Comparisons)と JuliaPackages の fluid-dynamics カテゴリが横断的な発見手段 — [juliapackagecomparisons: fluid dynamics](https://juliapackagecomparisons.github.io/comparisons/simulation/fluid_dynamics); [juliapackages.com fluid-dynamics](https://juliapackages.com/c/fluid-dynamics)
- Discourse の「Improved CFD solver?」スレッドで WaterLily.jl、XCALibre.jl、ViscousFlow.jl などが相互に紹介されている — [Discourse thread 135082](https://discourse.julialang.org/t/improved-cfd-solver/135082)
- 10 simple rules: NumFOCUS や Software Freedom Conservancy などの fiscal sponsor を中立的な受け皿として検討、機関に縛られないプロジェクト名を推奨 — [arXiv 2505.06484v2](https://arxiv.org/html/2505.06484v2)

### Inferences
- Julia には流体専用の受け皿組織が見当たらないため、単独メンテナのパッケージを「組織へ移管」する現実的な選択肢は限られる。候補は (a) 自分の名前の GitHub 組織を作りパッケージをそこへ移す(WaterLily が weymouth/ → WaterLily-jl/ で実施)ことで、将来の共同メンテナ追加・移管を容易にする、(b) Julia4PDEs / JuliaCon の PDE ミニシンポジウムで発表し、比較ページ(juliapackagecomparisons)に掲載して発見性を確保する、の 2 つ。
- LBM 専用の Julia パッケージの数は本調査で確認していない(未確認)が、Trixi/WaterLily/Oceananigans の各コミュニティとの差別化(GPU・熱流体・教育用途など)を README で明示すると、後継メンテナ候補の流入が期待できる(推論)。

### Gaps
- JuliaFluids という名前が GitHub 以外(Discourse グループ、Slack/Zulip チャンネル等)に存在するか: 未確認。
- SciML や JuliaGPU など既存の大組織が外部の単独メンテナパッケージの移管を受け入れる方針: 本調査では未調査(未確認)。
- Julia の CFD パッケージ間で共通インターフェース(メッシュ、境界条件、可視化)を標準化する動き: 見つからず(未確認)。
