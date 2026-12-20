# OSS 流体コードの壁は保守と検証にある

2025〜2026年の時点で、オープンソースの流体コードは GPU への移植と微分可能化ではほぼ足並みがそろった。差が残っているのは二つの領域である。一つは重い機能で、マルチGPUでの通信の隠蔽、GPU 上の局所格子細分化、FSI と共役熱伝達の汎用化がこれにあたる。もう一つは目立たない基盤で、検証、再現性、保守資金がこれにあたる。基盤の側は特に厳しい。最も広く使われている OpenFOAM でさえ、保守資金は目標 €500k に対して €250k のまま横ばいである。LBM には、精度あたりの時間で複数のコードを比べた公開結果が見つからなかった。LatticeBoltzmann.jl はすでに、KernelAbstractions(KA)による性能可搬性、随伴計算と学習閉包、CI で試験した同梱エージェントスキル、精度あたりのコストの自己計測を持っている。多くの観点で先行プロジェクトと同水準か、それより進んでいる。したがって単独のメンテナが次に取り組むべきなのは、新しい重い機能ではない。一つ目は保守モードに入るための数日規模の作業で、README での状態の宣言、CITATION.cff と Zenodo、AI 利用の開示、既存の VTK 出力の公開 API 化がこれにあたる。二つ目は、手元の計測資産を他コードとの比較に回す作業である(#113–#115、#173、#37/#56、#116/#117)。これに、小さな新機能としてビット単位で再開できる restart を加える。共役熱伝達(#192)は熱流体 API の延長として効果が大きいので次点に置く。通信の隠蔽(#196)は、自前の計測から利得の上限が 2 GPU で約1.4〜1.5倍と見積もれる。局所格子細分化(#122)と FSI は効果が大きい一方、コストが単独メンテナの保守モードに見合わない。JOSS への投稿は、公開での開発履歴が約6か月たまる2027年半ば以降が無難である。

## マルチGPUと格子細分化は、成熟したコードでもまだ途上にある

GPU 対応そのものは、もう差別化の要素にならない。Julia の主要な流体パッケージである Oceananigans.jl と WaterLily.jl はどちらも KA で CPU と複数ベンダーの GPU を動かしており、LatticeBoltzmann.jl も同じ設計をとっている([Oceananigans 論文](https://arxiv.org/pdf/2309.06662)、[WaterLily 論文](https://arxiv.org/html/2407.16032v3))。差が出るのはマルチGPUである。Oceananigans は2023年に、ハロー交換を非同期で始め、その間に内部のカーネルを動かす方式を入れた([PR #3125](https://github.com/CliMA/Oceananigans.jl/pull/3125))。それでも 64 GPU での強スケーリング効率は **52〜55%** にとどまった。1ステップの計算が約40msまで短くなり、通信を隠しきれなくなったためである([arXiv:2309.06662](https://arxiv.org/pdf/2309.06662))。WaterLily は分散並列を ImplicitGlobalGrid.jl に任せている。2026年の論文が示したスケーリングも CPU だけで、マルチGPU の強スケーリングと通信の隠蔽を実証した Julia のパッケージは Oceananigans しかない([arXiv:2607.07687](https://arxiv.org/pdf/2607.07687))。LBM の側では、D3Q27・192³・8 GPU の例で、従来の SoA が約3倍で頭打ちになり、提案手法が6倍以上に達した。ただしこの差を生んだのはハローの連続配置とゼロコピー転送で、通信と計算の重ね合わせそのものではない。重ね合わせは比較対象の側も使っていた。さらに、1 GPU あたりの領域が大きいと利得は約1.5倍まで縮む([arXiv:2503.07898](https://arxiv.org/html/2503.07898v2))。

LatticeBoltzmann.jl については、外部の論文より自前の計測の方が強い根拠になる。#196 の計測は、NVLink のない PCIe 接続の RTX 4090 2枚を使ったものである。D3Q19・1ランクあたり 256³ で、2ランクの弱スケーリング効率はホスト経由で **70.4%**、GPU-aware MPI で直接送ると 63.8% だった。`exchange_halos!` だけで1ステップの **30〜35%** を占める。交換を完全に隠せた場合でも、利得の上限は 1/(1−0.30〜0.35) ≈ **1.4〜1.5倍** である(推論)。外部の論文は「小さい領域でしか効かない」と結論しているが、PCIe 越しの交換が重いこの構成では、256³ でも効く余地が残っている。一方で、確かめるには毎回 GPU を複数枚借りる必要がある。これは単独のメンテナにとって無視できないコストである。

局所格子細分化は、どの成熟した LBM フレームワークでも GPU 版がまだ初期段階にある。OpenLB は1.8(2025年4月)で GPU 対応の細分化の初期演算子を入れ、1.9(2025年12月)でセル中心の細分化を足したが、透過的な局所細分化は今後の課題として残している([OpenLB 1.8](https://www.openlb.net/news/openlb-release-1-8-available-for-download/)、[OpenLB 2025-12](https://www.openlb.net/2025/12/))。XLB の細分化は Neon バックエンドだけで動き、単一 GPU に限られる([XLB](https://github.com/Autodesk/XLB))。Latt は ISO C++ の stdpar で、A100 の D2Q9 に対して細分化ありで約 **10.5 GLUPS**、一様格子で約20.5 GLUPS を出した。ただし静的な格子、2D、単一 GPU の結果である([arXiv:2504.04465](https://arxiv.org/html/2504.04465v3))。AGAL は、八分木の森を GPU 上だけで管理する動的 AMR を示した([arXiv:2308.08085](https://arxiv.org/html/2308.08085v3))。各方式に共通する設計は、細分化比を2にし、時間刻みも2倍ずつ変えることである。CAD との連携では、CAD の面の名前をそのまま境界条件に使える点で LatticeBoltzmann.jl は先行している。しかし外部流れに進むうえでは、細分化がないことが最大の欠落である(#122)。

## 微分可能化は標準装備になり、残るのは同じ条件での検証

微分可能化と学習閉包では、各プロジェクトの方向がそろっている。IncompressibleNavierStokes.jl は、すべての離散演算子の随伴カーネルを手書きして ChainRules に登録し、LES の中でニューラル閉包を a posteriori に学習する([arXiv:2604.18536](https://arxiv.org/abs/2604.18536))。OpenLB 1.8 は、逆モード AD で随伴ダイナミクスを自動生成する機能を入れた([OpenLB 1.8](https://www.openlb.net/news/openlb-release-1-8-available-for-download/))。WaterLily が公開している範囲は、ForwardDiff による前進モードだけである([arXiv:2407.16032](https://arxiv.org/html/2407.16032v3))。LBM の学習衝突演算子では、Bedrunka らの NCO が、非物理モーメントの緩和率だけをネットワークで決める構成をとる。3D Taylor–Green 渦(Re=1600)で BGK や KBC より高い精度を保ちつつ、安定だったと報告している。ただし、査読を経たかを確認していない preprint である([arXiv:2412.08229](https://arxiv.org/abs/2412.08229))。高次キュムラントの緩和率を MLP で決める LatticeBoltzmann.jl の `LearnedCumulant` は、これとほぼ同じ設計思想である。

ここで手元の結果が効いてくる。`docs/src/manual/learned_closure.md` の Kolmogorov 流の実験では、節点ごとに緩和率を変えるネットワークは、緩和率を定数にしたアブレーションとほぼ同じ点数に収束した。学習の利得は、率を変えたことから来ていた。率を節点ごとに変えたことから来たのではない。つまり「学習閉包を NCO と同じ条件で比べる」作業(#56)は、新しい機能を足す作業ではない。否定的な結果になりうる検証として、正直に位置づけるべきである。TGV Re=1600 の土台はすでにある。`benchmark/README.md` には、HiOCFD の参照解に対する散逸率誤差がある。N=64 では BGK が t=14.25 で発散し、Cumulant の誤差は14.6%だった。N=128 では BGK の誤差が4.1%だった。KBC は実装されていないので、比較対象は BGK、Regularized、Cumulant、Smagorinsky になる(#37 の残り項目)。

## LBM にはスループットの表しかなく、精度あたりの時間は空白のまま

検証と再現性の文化は、非 LBM 側の方が組織化されている。SU2 は MPI・OpenMP・AD の10構成で V&V とチュートリアルの回帰テストを回し、日付タグ付きの Docker イメージで環境を固定している([SU2 regression.yml](https://github.com/su2code/SU2/blob/master/.github/workflows/regression.yml))。Trixi.jl は Buildkite で CUDA・ROCm・Metal の GPU テストを回し、例題ごとの L2/L∞ 誤差を参照値と比べ、アロケーションの退行も検出している([Trixi.jl pipeline](https://github.com/trixi-framework/Trixi.jl/blob/main/.buildkite/pipeline.yml))。Oceananigans は、版番号の付いた参照データ(`regression_truth_data_v6`)を別のリポジトリから取得する。main でだけ落ちたステップについては、自動で issue を立てる([report-main-failures.yml](https://github.com/CliMA/Oceananigans.jl/blob/main/.github/workflows/report-main-failures.yml))。一方、Python の LBM は GPU を CI で検証していない。lettuce は CUDA wheel のインストールまでは確かめるが、統合テストは `--no-cuda` で走らせている([lettuce CI](https://github.com/lettucecfd/lettuce/blob/master/.github/workflows/CI.yml))。XLB は GitHub 上にテスト用の CI を持っていない([XLB workflows](https://github.com/Autodesk/XLB/tree/main/.github/workflows))。OpenFOAM のコミュニティでも、2025年の論文が「テストは新機能開発の標準的な慣行になっていない」と認めている([OpenFOAM Journal](https://journal.openfoam.com/index.php/ofj/article/view/134))。

性能比較の文化にも同じ偏りがある。OpenFOAM HPC Challenge(2025年7月)は、規定のメッシュで time-to-solution と energy-to-solution を競わせた。12チームから237のデータ点が集まり、ソルバーの改変を認めるトラックでは、1反復あたりの時間が最大 **72%** 短くなった。データも MIT で公開している([arXiv:2603.27565](https://arxiv.org/abs/2603.27565)、[OHC1](https://github.com/OpenFOAM-HPC-Challenge/OHC1))。LBM の側で最新のコード間比較は、2026年の TNL-LBM の表である。これは GLUPS だけを比べたもので、しかも OpenLB だけ BGK で測っており、衝突演算子がそろっていない([TNL-LBM slides](https://jlk.fjfi.cvut.cz/pdfs/WSC26.html))。時間対精度で比べた例として見つかったのは、LBM 対 FDM の比較(揚力で約300倍)だけだった([Wichmann ら 2021](https://mediatum.ub.tum.de/doc/1362861/l523j5s7e5tmuayi3ts95skcw.A%20runtime%20based%20comparison%20of%20highly%20tuned%20lattice%20Boltzmann%20and%20finite%20difference%20solvers.pdf))。ビット単位の再現性にもコストがかかる。非構造格子のコードでは、GPU で **2.3〜10.7倍** の減速が報告されている([Warwick 2024](https://wrap.warwick.ac.uk/id/eprint/182345/7/WRAP-enabling-Bitwise-reproducibility-unstructured-computational-motif-2024.pdf))。LBM の stream–collide はアトミックによる縮約を含まない。そのため、テストを「同じデバイスでのビット一致」と「デバイス間での許容誤差付きの一致」の二層に分けるのが妥当である(推論)。

LatticeBoltzmann.jl の測定の品質はすでに高い。`benchmark/PROTOCOL.md` は中央値と交互ラウンドを定め、`benchmark/results/` に JSON の結果を蓄積している。Schäfer–Turek 2D-1 と TGV Re=1600 について、精度あたりのコストを CPU・Metal・CUDA で記録してある。足りないのは二つだけである。一つは、同じケース・同じ誤差指標・同じハードウェアで他コードと並べること。もう一つは、結果を DOI 付きで凍結することである。CI は Linux(Julia 1.10 と最新版)と macOS で全テストを回しているが、GPU のテストは手動のままである(`README.md` の Status and limitations)。

## preCICE は年2回のペースで成熟したが、LBM のアダプタはほとんどない

多物理連成の標準になったのは preCICE である。v3 系は年に2回ほど版を重ね、v3.5.0(2026年11月)で全チュートリアルがシステムテストになった。PU-RBF の写像も Kokkos 経由で GPU 上で動くようになった([v3.5 highlights](https://precice.discourse.group/t/highlights-of-the-new-precice-release-v3-5/3095))。ただし API でやりとりする配列はホストのメモリのままで、GPU のバッファに直接アクセスする提案(issue #1146)はまだ open である([preCICE #1146](https://github.com/precice/precice/issues/1146))。Julia のバインディングである PreCICE.jl は本体と同じ v3.5.0 に数日で追随しているが、JLL がなく、システムに libprecice を入れる必要がある。ライセンスは LGPL-3.0 だが、README のバッジは GPL と表示しており、両者が食い違っている([PreCICE.jl](https://github.com/precice/PreCICE.jl))。公式のアダプタ一覧で LBM と明記されたものは、Palabos の実験的な FSI アダプタだけである([preCICE adapters](https://precice.org/docs/adapters/overview/))。Julia で直交格子のソルバーを連成した最も近い先例は WaterLilyPreCICE で、まだ General に登録されていない。状態の保存と復元は `store!`/`revert!` で行っている([WaterLilyPreCICE](https://github.com/marinlauber/WaterLilyPreCICE))。

流体側の要件ははっきりしている。implicit 連成では、ソルバーが `saveOldState`/`reloadOldState` を実装し、1回の連成反復を「同じ入力なら同じ出力」の純粋な関数にする必要がある([preCICE implicit coupling](https://github.com/precice/precice.github.io/blob/master/content/docs/couple-your-code/step-by-step/implicit-coupling.md))。共役熱伝達では、Dirichlet–Neumann 型なら温度か熱流束を界面の節点ごとに読み書きする([openfoam-adapter config](https://github.com/precice/openfoam-adapter/blob/develop/docs/config.md))。LatticeBoltzmann.jl では、随伴計算が前提にしている決定的な前進ステップが、この純粋性の要件をおおむね満たす。障害は二つある。一つ目に、`ThermalFlow` の `WallHeatFlux(q)` は一様なスカラーで、節点ごとの値を受け取れない(`ScalarField` の `set_wall_flux!` は節点ごとの値を受け取れる)。二つ目に、補間 bounce-back と動く壁の組み合わせは `Simulation` が `ArgumentError` で拒否する(`README.md`)。したがって、preCICE 経由の FSI には動く曲面壁と、固体から流体に変わった節点の refill が前提になる。FSI の汎用化は、OpenLB でさえ1.8(2025年4月)で初めて入った機能である。ただし根拠は開発者自身のリリースノートだけで、独立したベンチマークはない([OpenLB 1.8](https://www.openlb.net/news/openlb-release-1-8-available-for-download/))。

I/O と in situ 処理では、大規模コードと中小規模のコードで道が分かれた。NekRS は Ascent を組み込み、JUWELS Booster の3360 GPU で Ra=10¹² の対流を in situ で可視化した([arXiv:2501.13240](https://arxiv.org/abs/2501.13240))。PyFR は Catalyst をやめて Ascent に一本化している([PyFR docs](https://pyfr.readthedocs.io/en/latest/plugins/soln-plugin-ascent.html))。FluidX3D は VRAM 上で直接描画し、1フレームが約120GBになる体積データをディスクに書かない([FluidX3D](https://github.com/ProjectPhysX/FluidX3D))。Catalyst 2 は、デバイスのポインタをゼロコピーで受け取れるようになった([Catalyst GPU workflows](https://catalyst-in-situ.readthedocs.io/en/latest/gpu_workflows.html))。一方、Julia の GPU コードは今も「ホストにコピーしてから JLD2 か VTK に書く」という単純な作りで、I/O は package extension に分けている。WaterLily は JLD2 の extension で `save!`/`load!` を用意し、解像度を変えての再開にも対応している([WaterLily ext](https://github.com/WaterLily-jl/WaterLily.jl/tree/main/ext))。Oceananigans の `Checkpointer` は設定を保存せず、同じシミュレーションを作り直してから `pickup=true` で再開する([checkpointing.md](https://github.com/CliMA/Oceananigans.jl/blob/main/docs/src/simulations/checkpointing.md))。restart で報告されている典型的な不具合は、GPU とホストの状態の食い違いである。OpenLB では、GPU 実行で checkpoint を読み込んでも初期条件のまま計算が進んだ([OpenLB forum, 2023](https://www.openlb.net/forum/topic/check-point-using-gpu/))。LatticeBoltzmann.jl には、公開済みの `write_vti`/`write_pvd`(VTK の ImageData と時系列の索引)がすでにある。しかし、f・時刻・パラメータをまとめて保存して再開する restart の API はない。Julia 側には VTKHDF を書けるライブラリもまだない([WriteVTK #125](https://github.com/JuliaVTK/WriteVTK.jl/issues/125))。

## エージェント向けファイルは2026年に急増したが、ほぼ開発者向け

使いやすさの苦情は、どのプロジェクトでも似ている。中心にあるのは、文書化されていない暗黙の規約である。PyFR では、Gmsh の物理ドメイン名を `"fluid"` にしなければならないという要件が書かれておらず、利用者がエラーの原因を突き止めるのに長い時間を費やした([PyFR #486](https://github.com/PyFR/PyFR/issues/486))。lettuce には、境界リストの規則をドキュメントに書いてほしいという issue が open のまま残っている([lettuce #262](https://github.com/lettucecfd/lettuce/issues/262))。SU2 では、ドキュメントを最優先課題とした2022年の issue が今も閉じていない([SU2 #1487](https://github.com/su2code/SU2/issues/1487))。PhiFlow 3.4.0 では破壊的変更が連鎖し、利用者が素の JAX に移った([PhiFlow #211](https://github.com/tum-pbs/PhiFlow/issues/211))。LBM に固有の論点は、格子単位と物理単位の変換と安定範囲である。FluidX3D は u と ν の推奨範囲を数値で明記している([FluidX3D DOCUMENTATION](https://raw.githubusercontent.com/ProjectPhysX/FluidX3D/master/DOCUMENTATION.md))。LatticeBoltzmann.jl も、物理単位から変換する経路(`src/units.jl`)では、Ma の上限と τ≈1/2 に警告を出し、τ≤1/2 では `ArgumentError` を投げている。ただし、格子パラメータから直接作る `BGK(; τ)` などは τ を検査していない。ここは小さな穴として残っている。

LLM エージェントの研究は OpenFOAM に集中している。Foam-Agent 2.0 は自前の110タスクで **88.2%** を報告した([arXiv:2509.18178](https://arxiv.org/abs/2509.18178))。ところが ChatCFD の315ケースでは、同じ Foam-Agent が42.3%まで落ちる。ChatCFD 自身はそこで82.1%を出したが、テンプレートのデータベースを外すと精度は48%に下がった([arXiv:2506.02019](https://arxiv.org/abs/2506.02019))。汎用のコーディングエージェントを評価した研究では、「先にチュートリアルを探して複製する」というプロンプトを与えただけで、完走したケースが9件中4件から9件に増えた。残った失敗モードは、メッシュの生成と、エラーにならない物理的な誤りだった([arXiv:2602.11689](https://arxiv.org/html/2602.11689))。LBM を対象にしたエージェント論文は見つからなかった。

パッケージ側の対応は2025年末から一気に広がった。Oceananigans は2025年11月に AGENTS.md を入れ、エージェントが誤りを犯すたびに注意書きを足す運用を始めた([PR #4946](https://github.com/CliMA/Oceananigans.jl/pull/4946))。Trixi.jl は「動かない指示は、指示がないより悪い」という方針で、検証済みの手順だけを書いている([Trixi AGENTS.md](https://github.com/trixi-framework/Trixi.jl/blob/main/AGENTS.md))。WaterLily-Examples は、ユーザー向けに「必ず該当する例を読んでから書く」という索引を置いた([WaterLily-Examples AGENTS.md](https://github.com/WaterLily-jl/WaterLily-Examples/blob/main/AGENTS.md))。JuMP も2026年、次に取るべき行動を示すエラーメッセージがエージェントのデバッグに効くとして改善を進めた([Discourse](https://discourse.julialang.org/t/improving-jump-for-ai-agents/138437))。ただし、これらのファイルの大半はリポジトリの中で作業する開発者向けである。パッケージの関数でユーザーのプロジェクトにスキルを配布する仕組みは、確認した範囲では LatticeBoltzmann.jl の `install_skills`(`src/skills.jl`。スキルは `test/skills.jl` で試験)だけだった。網羅的な調査ではない。AGENTS.md の効果を流体パッケージ単位で定量的に測った例もない。#116/#117 の token 効率の計測は、この差別化を数字で示す機会になる。

## OpenFOAM でも保守資金は目標の半分にとどまる

持続可能性の現実は厳しい。OpenFOAM Foundation は2025年の資金キャンペーンを「不成功」と自ら認めた。保守を担う CFD Direct は5人体制で、160万行の C++ を保守している([Funding 2026](https://openfoam.org/?p=9779))。2027年のキャンペーンでも、拠出は **€250k** で目標は €500k と、数字は変わっていない([Funding 2027](https://openfoam.org/news/funding-2027/))。DOE の ECP は2023年末に技術作業を終え、約1000人分の資金がなくなった。その後の持続の受け皿は、まだ提案の段階にある([arXiv:2308.14954](https://arxiv.org/abs/2308.14954))。研究系のプロジェクトは、競争的な研究費で生き延びている。Trixi.jl は、使いやすさと Julia の HPC コミュニティとの連携を掲げた DFG の個別研究費を得た([GEPRIS 528753982](https://gepris.dfg.de/gepris/projekt/528753982))。preCICE は、DFG の研究ソフトウェアの持続性とユーザビリティの公募で、続けて資金を得ている([GEPRIS 391150578](https://gepris.dfg.de/gepris/projekt/391150578)、[GEPRIS 528693298](https://gepris.dfg.de/gepris/projekt/528693298))。単独開発者の FluidX3D は対照的な道をとった。外部の PR を受け付けず、非商用・軍事利用禁止・AI 学習禁止のライセンスで、作者自身が source-available と呼んでいる([FluidX3D LICENSE](https://github.com/ProjectPhysX/FluidX3D/blob/master/LICENSE.md))。ライセンスについては、XLB と gLBM が「copyleft は商用利用の障壁になる」として Apache-2.0 を選んだと明言している([XLB 論文](https://arxiv.org/html/2311.16080v3)、[gLBM JOSS](https://joss.theoj.org/papers/10.21105/joss.02555.pdf))。GPL の OpenFOAM でも商用利用からの還元は資金に結びついていないので、MIT を維持することに不利はない(推論)。

単独メンテナに現実的な道は、資金を集めることではなく、保守のコストを下げることである。2025〜2026年の文献は、この点で一致している。「10 simple rules」は、終了・休止・移管のどれかを明示的に選ぶこと、リリースごとに DOI を付けること、CITATION.cff を置くこと、状態のノートを書くことを求める([arXiv:2505.06484](https://arxiv.org/html/2505.06484v2))。ITHAKA S+R の2026年5月のガイドは、持続の経路を4つに分ける。再現性と透明性のために中程度の保守を続ける「Stewardship Path」は、LatticeBoltzmann.jl の現状に当てはまる([ITHAKA S+R](https://sr.ithaka.org/wp-content/uploads/2026/05/SR-Sustaining-Open-Source-Software-Practical-Guide.05.27.26.pdf))。BSSw は、最終状態をソースツリーの直下に記録することを勧めている([BSSw](https://bssw.io/items/discontinuing-a-research-software-project))。Julia に固有の事情もある。General への登録は消せないので、やめるときは `[metadata.deprecated]` で表現する([Pkg docs](https://pkgdocs.julialang.org/v1/registries/))。JOSS は2026年1月から、生成 AI の利用の開示を必須にした([JOSS policies](https://joss.readthedocs.io/en/latest/policies.html))。コミット履歴が数週間しかないプロジェクトも、追加の審査の対象になりうる([JOSS blog](https://blog.joss.theoj.org/2026/01/preparing-joss-for-a-generative-ai-future))。このリポジトリは2021年に作られたが、124コミットのうち112が2026年12月に集中しており、v0.1.0〜v0.5.0 のタグもすべて同じ月に付いている。今すぐ投稿すると、この基準に当たる可能性が高い。Julia の流体パッケージを束ねる組織はない(`github.com/JuliaFluids` は存在しない)。横のつながりは Julia4PDEs 2026 や JuliaCon の PDE ミニシンポジウムといった緩いものにとどまる([Julia4PDEs 2026](https://galerkintoolkit.github.io/Julia4PDEs-2026))。

## 保守モードへの移行は、数日の作業で文献の推奨をほぼ満たす

保守モードに入るための作業を下の表にまとめた。並べ方は効果をコストで割った順である。どれも数時間から数日で終わり、上の文献の推奨と、JOSS や General での議論の論点(ドキュメント、テスト、ライセンス、AI 利用の開示)を先回りして満たす。対応する既存の issue はほとんどないので、必要なら新しく issue を立てる。

| 順 | 作業 | 効果 | コスト | 根拠 | issue |
|---|---|---|---|---|---|
| 1 | README の冒頭に保守状況を書く。例: 「機能は一区切り。バグ修正と Julia の新しい版への追従が中心。新機能の PR は歓迎するがレビューは遅い」。既知の制限は既存の Status and limitations に任せる | 大 | 極小 | 10 simple rules の状態ノート、ITHAKA の Stewardship Path | なし(新規) |
| 2 | Zenodo の GitHub 連携を、次の TagBot リリースより前に有効にする。CITATION.cff と README の How to cite を足し、Software Heritage に保存を依頼する | 大 | 小 | 10 simple rules、ITHAKA。Zenodo が連携の有効化以降のリリースだけを保存するという挙動は一次資料で未確認 | なし(新規) |
| 3 | 既存の `write_vti`/`write_pvd`(export 済み、README と可視化のページに記載)を、scalar や温度も書けるように広げる。保守モードに入ったあとは公開 API を変えにくいので、その前に引数の形を確定させる | 中 | 小 | Julia の各パッケージは VTK 出力を公開している(WaterLily、Trixi2Vtk) | なし(新規) |
| 4 | AI 利用の開示を README か docs に一文書く。用途と、正しさの検証方法(テスト、既知解との比較、ベンチマーク)を書く | 中 | 極小 | JOSS の2026年方針、General での vibe-coding の議論 | なし |
| 5 | 格子パラメータから直接作る衝突演算子でも、τ≤1/2 を `ArgumentError` にする。今は `BGK(; τ)` などが τ を検査していない。Ma が大きい初期速度にも警告を出す | 中 | 極小 | 安定範囲は LBM の質問の定番。エラーにならない物理的な誤りは、エージェントの研究でも主要な失敗モード | なし |
| 6 | semver と deprecation の方針を書く。例: 破壊的変更は `Base.@deprecate` で1 minor 版だけ警告してから削除する。CompatHelper の PR は CI が通れば機械的にマージする。Julia の LTS が変わったら下限を上げる | 中 | 小 | Julia 1.10 は2026年11月時点でも LTS([1.10.14](https://discourse.julialang.org/t/julia-v1-10-14-has-been-released/143093)) | なし |
| 7 | ベンチマークの JSON に環境情報(Julia・CUDA・ドライバの版、GPU)を必ず含め、リリースごとに Zenodo で凍結する | 中 | 小 | Trixi の論文ごとの再現リポジトリと DOI、Oceananigans のベンチマーク JSON の公開 | なし |
| 8 | 開発者向けの AGENTS.md を、実際に試したコマンドだけで書く。ユーザー向けの同梱スキルとは分ける | 中 | 小 | Trixi の「検証済みの指示だけ」、WaterLily の「コードが正しい」 | なし |
| 9 | GPU テストを JuliaGPU の Buildkite に載せる。最初は soft_fail から始める。受け入れ条件が合わなければ、手動の GPU チェックリストをリリース手順に入れる | 中 | 中 | Trixi.jl の CUDA・ROCm・Metal のキュー。外部パッケージの受け入れ条件は未確認 | なし |
| 10 | 退役の手順を書いておく。順に、README に unmaintained と書く、GitHub でアーカイブする、代替があれば `[metadata.deprecated]` を設定する | 小 | 極小 | BSSw、GitHub Blog、Pkg docs | なし |
| 11 | JOSS への投稿は2027年半ば以降にする。それまで公開で開発を続け、論文に AI 利用の開示を書く | 大(引用と発見性) | 中 | JOSS の6か月の公開履歴と追加審査 | なし |

#204 の小さな残りは、保守モードでは「誰かが困ったときに個別の issue に切り出す」扱いのままでよい。リポジトリを個人のアカウントから組織に移すこと(WaterLily が実施した)は、共同メンテナが現れてからで遅くない。

## 機能の発展は、手元の計測資産を比較に回すものから

機能と研究としての発展では、効果が大きく、手元の資産をそのまま使えるものを上に置いた。コストが大きく、保守の負担を恒久的に増やすもの(二つ目のカーネル経路、新しい物理)は下に置いた。

| 順 | 課題 | 効果 | コスト | 理由 | issue |
|---|---|---|---|---|---|
| 1 | 他の LBM コードと、精度あたりの時間で比べる。まず許容的ライセンスの XLB(Apache-2.0)と Lettuce(MIT)を、同じケース・同じ誤差指標・同じ GPU で比べる。衝突演算子をそろえたトラックと、各コードの最良設定のトラックの2本立てにする。Palabos(AGPL)と OpenLB(GPL)は実行するだけで、コードは読まない | 大 | 低〜中 | LBM 同士の time-to-accuracy の公開比較は見つからなかった。自分の側の Schäfer–Turek と TGV の計測は済んでいる | #113、#114 |
| 2 | LBM 以外のコードと比べる。WaterLily.jl とは同じ GPU で比べる。Julia・KA・MIT という共通点が多く、比較の準備が最も安い。OpenFOAM とは Schäfer–Turek 2D-1/2D-2 で比べ、GPL なので実行するだけにする | 大 | 中 | 有限体積法の代表との比較は、利用者への説得力が最も大きい。公平にするための注意は #173 にある | #115、#173 |
| 3 | restart の API(`save_state`/`load_state!`)を JLD2 の extension として作る。f、ステップ数、ScalarField・ThermalFlow の分布、パラメータのハッシュを保存し、設定は作り直す方式にする。読み込んで N ステップ進めた結果がビット単位で一致することを試験する | 大 | 小〜中 | 借りた GPU での長い計算に必要で、preCICE の checkpoint の土台にもなる。Oceananigans と WaterLily の設計、OpenLB の GPU checkpoint の不具合が参考になる | なし(新規) |
| 4 | 学習閉包と衝突演算子を TGV Re=1600 で検証する。比較対象は BGK、Regularized、Cumulant、Smagorinsky(KBC はない)。円柱 Re=3900 も扱う。否定的な結果も公開する | 中 | 低 | NCO と同じ条件で比べられる。手元の Kolmogorov 流の実験では、節点ごとの率に利得がなかった | #37、#56 |
| 5 | 同梱スキルの token 効率と成功率を測る | 中 | 低〜中 | ユーザーに配布する、CI で試験したスキルは類例が見つからなかった。AGENTS.md の効果を定量化した例もない | #116、#117 |
| 6 | 共役熱伝達を同じプロセスの中で解く。節点ごとの熱拡散率と熱容量を持たせ、固体の中の発熱も扱う | 大 | 中〜高 | ヒートシンクや基板の熱設計で必要になる。ThermalFlow(#191)の延長。拡散率の比が10³を超えるときの時間刻みが難所 | #192 |
| 7 | preCICE の extension(任意機能)を作る。前提は、`WallHeatFlux` を節点ごとの値に対応させることと、デバイス内でコピーする `store!`/`revert!` を用意すること。まず CHT のチュートリアル(flow-over-heated-plate)の流体側として参加する | 中 | 中 | 公式一覧に LBM のアダプタはほぼない。PreCICE.jl には JLL がなく、利用者が libprecice を入れる必要がある | なし(新規。#149 に近い) |
| 8 | 通信と計算を重ね合わせる。内部と境界を分けて更新し、MPI は非ブロッキングにする | 中 | 中(複数 GPU を借りる費用を含む) | 自前の計測では交換が1ステップの30〜35%を占め、利得の上限は約1.4〜1.5倍。大規模では Oceananigans でも効率が52〜55% | #196、#47、#78 |
| 9 | 静的な局所格子細分化を作る。比率2、音響スケーリング、セル中心で、単一 GPU から始める | 大 | 大 | 外部流れと CAD で最大の欠落。OpenLB も XLB もまだ初期段階なので、KA で実装すれば差別化になる。効果は 1 と 2 の指標で示す | #122 |
| 10 | CPU 専用の SIMD カーネルを作る | 中 | 中 | CPU の実効帯域は公称の15〜25%。ただし二つ目のカーネル経路が増えるので、保守の負担が恒久的に増える | #119 |
| 11 | FSI(動く曲面壁、refill、preCICE)と、in situ(Catalyst・ADIOS2) | 大 / 小 | 大 / 中 | FSI は、補間 bounce-back と動く壁の組み合わせを解禁することが前提。in situ は、Julia から GPU のゼロコピー経路を使えるか未確認で、需要もまだ確認できていない | なし |

1、2、4、5 は、すでにある計測コードと参照データを他コードとの比較に回すだけで済む。3 は新しい機能だが、規模が小さく、長い計算を回す利用者に直接効く。どれも単独のメンテナが保守モードと並行して進められる。6 は物理の追加だが、#191 で作った温度場と熱の境界条件の上に載るので、新しい基盤は要らない。8 は、ハードウェアを借りる費用と、TwoGrid・EsotericPull の偶数・奇数ステップの扱いが絡むため、研究の時間がまとまって取れるときに回す。9 と 11 は効果が大きい。しかし先行プロジェクトでさえ何年もかけて初期段階に到達したところなので、保守モードの宣言と矛盾しない形で、「研究として取り組むときの設計メモ」にとどめるのが妥当である。

## ノートの間の食い違いと未確認の点

調査ノートの間、およびノートとリポジトリの間で、次の食い違いがあった。

| 論点 | ノート側の記述 | リポジトリまたは他のノート | 本報告の扱い |
|---|---|---|---|
| 版 | 第1回のノート: 最新コミットは 0.4.0 | `Project.toml` は 0.5.0 で、タグも v0.5.0 まである | v0.5.0 を前提にした |
| 性能比較の有無 | 第1回のノート: 他コードとの性能比較が未実装で、TGV のベンチマークを新しく作ることを勧める | `benchmark/README.md` に、TGV Re=1600 と Schäfer–Turek 2D-1 の精度あたりのコストがすでにある | 欠けているのは他コードと並べることだけ、とした |
| 何で比べるか | 第1回のノート: MLUPS/GLUPS とメモリ帯域の利用率 | 検証のノート: スループットの比較はすでに多く、空白は time-to-accuracy にある | time-to-accuracy を主にし、スループットは補助の指標にした |
| CI | 検証のノート: Linux の CPU のみ | macOS のワークフロー(`CI-macOS.yml`)もある。GPU のテストは手動 | 「GPU は手動」の部分だけを採った |
| 通信の隠蔽の効果 | 第1回のノート: 主に小さい領域の強スケーリングで効く | #196: PCIe 接続の2枚で、256³ でも交換が1ステップの30〜35%を占める | リポジトリの計測を優先し、利得の上限として使った |
| VTK と restart | 依頼の前提: VTK の書き出しは未確認 | I/O のノート: `write_vti`/`write_pvd` は export されていないと記述 | リポジトリで確認したところ、`src/vtk.jl` で export され、README と docs の可視化のページにも載っている。ビット単位の restart API が無いことは正しい |
| 学習閉包の比較 | 第1回のノート: NCO と同じ条件(BGK/KBC との比較)で評価する | KBC は実装されていない。手元の実験では、節点ごとの率に利得がなかった | 否定的な結果もありうる検証として位置づけた |
| FluidX3D の版 | 持続可能性のノート: v3.7(2026年5月) | 検証のノート: README に「v3.9 以前の計測」とある | 版番号は使わなかった |
| PreCICE.jl のライセンス | I/O のノート: LICENSE ファイルは LGPL-3.0 | 同じリポジトリの README のバッジは GPL | 使う前に上流に確認する |

未確認のまま残った点もある。JuliaGPU の Buildkite が外部パッケージを受け入れる条件、Zenodo の連携が過去のリリースを保存するかどうか、XLB と Lettuce で Schäfer–Turek の曲面境界と同等の設定ができるかどうか、の三つである。いずれも、着手する前に小さく確かめる必要がある。

## Conclusion

2025〜2026年の OSS 流体コードを見渡すと、技術の最前線と持続の最前線は別の場所にある。GPU 化と微分可能化はすでに標準装備になった。細分化と FSI は、資金のある研究グループでさえ「初期段階」と書いている。そのうえで最も手薄なのは、コード同士を精度で比べる文化と、作者がいなくなっても引用でき、再開でき、検証できる状態を残す仕組みである。LatticeBoltzmann.jl は、精度あたりのコストを自分で測り、ユーザー向けのエージェントスキルを CI で試験している。これは、重い機能ではなく比較と保守の側で、先行プロジェクトにない価値を出せる位置にいることを意味する。

したがって、ひと区切りのあとに最も効く一手は、新機能ではない。DOI と状態の宣言で「保守されている研究ソフトウェア」としての体裁を整え、手元の計測を XLB・Lettuce・OpenFOAM と並べて公開することである。比較の結果は、局所細分化や通信の隠蔽にいつ投資する価値があるかを判断する物差しにもなる。そのため、比較を先に終えることが、後の研究開発の順序も決める。
