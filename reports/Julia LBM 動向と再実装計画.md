# Julia製LBMの空白を全面書き直しで埋める

結論は「**全面書き直し**」である。2026-12-11時点で、登録済み・文書化済み・バックエンド可搬・汎用Navier-Stokes向けというJulia製LBMパッケージは存在せず、General registryにある格子ボルツマン流体ソルバーは薄膜専用のSwalbe.jlだけで、`LatticeBoltzmann`という名前も未登録である ([General registry](https://github.com/JuliaRegistries/General))。現行の `src/LatticeBoltzmann.jl` は221行で、streamingが無く、平衡分布関数に複数の誤りがあり、フィールドが無型なので、土台として残す価値は名前とUUIDだけである。推奨する設計は、WaterLily.jlを手本にKernelAbstractions.jl(以下KA)で単一のカーネル群を書き、緩い型のコンストラクタから完全に具体型の `Simulation` を組み立てて `step!` 以下を型安定にする構成である。主なリスクは、KA 0.9/0.10の分裂、JETがJulia 1.12以上を要求すること、MetalがFloat64を扱えないこと、FluidX3D(非商用・AI学習禁止)とAGPLコードのライセンス制約の4点で、いずれも設計とCI構成で回避できる。ロードマップは、CPU単相コア、GPU可搬化、境界とCADジオメトリ、高度な衝突モデル、気液二相流、MPI、最適化、機械学習の8段階とし、最初の一手は `scripts/` に置くD2Q9 Poiseuille流れのLiterateスクリプトと、Julia 1.12固定のJET QAジョブである。本書は調査ノートの区別を引き継ぎ、出典で確認した事項と、推論・未検証の事項を分けて記す。Juliaでの実測MLUPSは公開例が見つかっておらず、性能に関する見通しはすべて推論である。

## 採用できるJulia製LBMは無く、判定は「書き直し」

### 既存のJuliaプロジェクトはどれも汎用ソルバーとして使えない

調査で確認できた候補を下表にまとめる。数値はGitHub APIとGeneral registryを2026-12-11に直接読んだもので、機能一覧は各プロジェクトのREADMEによる自己申告である。

| プロジェクト | 状態(確認済み) | 採用しない理由 |
|---|---|---|
| [Swalbe.jl](https://github.com/Zitzeronion/Swalbe.jl) | 登録済み v1.0.6、MIT、JOSS論文あり、最終コミット 2026-09-21 | 薄膜・液滴専用の浅水型LBM。CUDA.jl直接依存で、KAもMPIも使わない |
| [Trixi.jl](https://github.com/trixi-framework/Trixi.jl) のLBM | 740 stars、60 contributors、D2Q9/D3Q27 | DGSEMによるoff-lattice定式化でBGKのみ。LBMの例題は7本で、直近の変更は誤字修正 |
| [albers-btu/LatticeBoltzmann.jl](https://github.com/albers-btu/LatticeBoltzmann.jl) | 未登録、0 stars、作者1名、作成 2026-09-07、最終コミット 2026-10-19、MIT | READMEはCIバッジのみで文書が無い。積層造形向けの研究コード |
| [0xBachmann/LatticeBoltzmann.jl](https://0xbachmann.github.io/LatticeBoltzmann.jl) | 未登録、最終push 2025-01-05、ParallelStencil + ImplicitGlobalGrid | 単純bounce-backのみ。作者自身が臨界Rayleigh数の検証不一致を記載 |
| [OpenLUDWIG](https://github.com/flt-acdesign/OpenLUDWIG) | AGPL-3.0、作者1名、最終コミット 2026-02-09 | スクリプト形式。AGPLなのでMITパッケージの土台にできない |
| [LBMengine.jl](https://github.com/david16correa/LBMengine.jl) | 未登録、3 stars、「文書なし」と明記 | `src/cpu` と `src/gpu` にコードを二重に持ち、テストファイルは22バイト |

**「登録済み・文書・テスト・汎用Navier-Stokes・GPU可搬・多相」を同時に満たすJuliaパッケージは見つからなかった。** コミュニティ側の状況も同じで、2026年2月から3月のJulia Discourseでは、LBMをGPU化したい利用者にKAやParallelStencilといった汎用フレームワークだけが紹介され、LBM専用パッケージを挙げた回答者はいなかった ([Julia Discourse](https://discourse.julialang.org/t/choosing-between-kernelabstractions-acceleratedkernels-parallelstencils-or-just-cuda-jl/135833))。

設計が最も近いのはalbers-btu版である。KA、CUDA、esoteric pull、TRT/KBC、自由表面、Allen-Cahn二相と、本件の目標と重なる機能を持ち、MITなので法的には再利用できる。ただし作者1名・文書なし・`1.0.0-DEV`で、ソースの品質は監査されておらず、公開や登録の意向も不明である。**依存先にはせず、作者への連絡と設計の参考にとどめる**のが妥当である(推論)。

### 現行コードは再利用できる部分がほぼ無い

現行の `src/LatticeBoltzmann.jl` を本調査で読んだ結果を記す(静的に読んだだけで、実行はしていない)。構造体のフィールドは `ρ`、`u`、`weight` などすべて無型で、格子定義は `Vector` を持つ `@kwdef` 構造体なので、GPUカーネルに渡せるisbits型にならない。`equilibrium` は速度方向のループ変数 `i` ではなく `c[k]` を参照し、速度の2乗を `u*2 + v*2` と書き、3D版は重み `w` を速度成分 `w` で上書きしている。1D版は `Status1D` に定義の無い `get_v` を呼ぶ。streaming関数は存在しない。依存はChain、FromFile、Lazyで、`julia = "1"` のままである。**型設計を変えると全行に波及するので、差分修正よりも書き直しのほうが速い。**

### 反対の立場: Juliaにこだわらなければ既に選択肢がある

「今すぐLBMで計算したい」だけなら、Julia以外に成熟した選択肢がある。FluidX3D(v3.9、2026-11-15)はRTX 4090で5624 MLUPS(FP32)を出し、VoF自由表面とSTLのGPUボクセル化を備える ([FluidX3D](https://github.com/ProjectPhysX/FluidX3D))。XLB(Apache-2.0、v0.3.2)はJAX/Warp/Neonバックエンドの微分可能LBMで、約3億セルの事例を示している ([XLB](https://github.com/Autodesk/XLB))。LettuceはPyTorchベースで自動微分とニューラルネット統合を持つ ([Lettuce](https://github.com/lettucecfd/lettuce))。

それでも書き直しを推す理由は3つある。第一に、目標(4)の緩い型APIから具体型カーネルへの設計と、目標(5)のJETによる静的解析は、Juliaパッケージの設計そのものが目的であり、既存のどのコードを採用しても達成できない。第二に、FluidX3Dは商用利用と軍事利用を禁じており、許容的なライセンスの高性能LBMという位置が空いている ([FluidX3D LICENSE](https://github.com/ProjectPhysX/FluidX3D/blob/master/LICENSE.md))。第三に、JuliaのLBMにはMLUPSの公開ベンチマークが無く、同一ハードウェアでの計測値を出すだけで新しい情報になる(推論)。

最大のリスクは技術ではなく、**単独メンテナによる放置**である。上表のほぼすべてのリポジトリと、本パッケージ自身の過去がこの形で止まっている。対策として、各フェーズに完了基準を置き、どのフェーズで止めても登録できる状態を保つ。

## KernelAbstractionsの単一カーネルと型バリアを設計の軸にする

### 推奨する技術選択

| 層 | 選択 | 根拠 | 区分 |
|---|---|---|---|
| GPU可搬層 | KAの `@kernel` を直接書き、バックエンドは配列型で選ぶ | Oceananigans、WaterLily、Trixi、GPUArraysがKA上に構築されている | 確認済み |
| バックエンド | CUDA、Metal、AMDGPUをweakdepsとパッケージ拡張で読み込む | 主要3パッケージすべてがこの形 | 確認済み |
| 精度 | `T<:AbstractFloat` を全体の型パラメータにし、既定はFloat32 | MetalはFloat64を扱えない | 確認済み |
| 格子記述 | `struct D2Q9 <: AbstractLattice{2,9} end` 形式のシングルトン型 | 次元DとQがコンパイル時定数になる | 推論 |
| 配列レイアウト | Qを最終次元にした単一の `Array{T,D+1}` (SoA) | `adapt`、halo pack、I/Oが単純になる | 推論 |
| streaming | まず二格子pull、次にesoteric pull | 専用GPUでは方式間の速度差は数%で、in-placeの利点はメモリ容量 | 確認済み(数値は要再確認) |
| MPI | weakdepの拡張とし、halo交換は自前で書く | macOSの開発機でMPI設定を不要にする | 推論 |
| 微分 | 少数パラメータはForwardDiff、場の設計変数は局所ADと手書き随伴 | WaterLilyとTCLBの実績 | 確認済み + 推論 |

手本はWaterLily.jl(862 stars、v1.12.0)である。直交格子、KAによるCPUスレッドとGPUの両対応、`mem=CuArray` や `MtlArray` という配列型でのバックエンド選択、SDFによる形状定義、ForwardDiffによる微分可能性を、小さなコードベースで実現している ([WaterLily.jl](https://github.com/WaterLily-jl/WaterLily.jl))。ParallelStencil.jlは `@init_parallel_stencil(Threads, Float64, 3)` でバックエンド・浮動小数点型・次元をモジュール単位で固定するので、緩いフロントエンドから実行時にバックエンドを選ぶ設計とは相性が悪い(推論、[ParallelStencil README](https://raw.githubusercontent.com/omlins/ParallelStencil.jl/main/README.md))。

### 緩い型のAPIから具体型カーネルへ

この節の設計指針は、調査ノートが「標準的なJuliaの慣行だが、今回は文書で裏取りしていない」と明記した推論である。ユーザー向けコンストラクタは `Real`、キーワード引数、`AbstractArray`、シンボルを受け取り、正規化を1回だけ行う。内容は `T` への昇格、`adapt(backend, ...)`、完全に具体型でパラメータ化した `Simulation{L,T,A,C,B}` の構築である。`step!(sim)` はその具体型で特殊化され、それより下は全て推論可能にする。型不安定を許すのはこのバリアより上、つまりセットアップ・I/O・可視化だけである。

カーネル内では、格子速度と重みを型から返す純関数にする。たとえば `weights(::D2Q9, ::Type{T})` は有理数を `T` に変換して返し、Float64リテラルを排除する。Q方向のループは `ntuple(q -> ..., Val(Q))` で展開する。衝突演算子と境界条件は小さなisbits構造体にして `@inline` メソッドで分岐させる。カーネルは空間のndrangeで起動し、Q方向は内部で展開する。こうすると、WaterLilyがKAのバージョン変更で報告した4次元ndrangeでの約2.5倍の速度低下を踏まない(検索要約ベース、[WaterLily issue #410](https://github.com/WaterLily-jl/WaterLily.jl/issues/410))。

### JETで見える範囲と見えない範囲

JETは0.13.7(2026-12-08)で、**JET 0.12以降はJulia 1.12以上を要求する** ([JET Compat.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/J/JET/Compat.toml))。開発機にはjuliaup経由でJulia 1.12.5が入っているので、ローカルでは動く。一方で、GPUスタックの下限であるJulia 1.10では現行JETをインストールできない。そのためJETは、本体のテストマトリクスから切り離し、Juliaのバージョンを1つに固定したQAジョブで実行する必要がある。JETの結果はJuliaのバージョンで大きく変わり、nightlyでは壊れやすいという報告もこの分離を支持する ([Julia Discourse](https://discourse.julialang.org/t/testing-type-stability-across-julia-and-jet-versions/116289))。

`@test_opt` はホスト側の具体的な呼び出しシグネチャを解析し、推論不能な呼び出しで止まる ([JET docs](https://aviatesk.github.io/JET.jl/dev/optanalysis/))。KAの `@kernel` やGPUターゲットのコードに対するJETの挙動を説明した文書は見つかっておらず、以下は推論である。物理は `@inline stream_collide!(f, lat, coll, I)` という通常の関数に置き、`@kernel` はそれを呼ぶだけにする。この関数に対して、`Array{Float32}` と `Array{Float64}` の両方で `@test_opt target_modules=(LatticeBoltzmann,)` を実行し、AllocCheckまたは `@allocated` でゼロアロケーションを確認する。**デバイス側でコンパイルできるかどうかは、JETでは分からない。** ローカルの `MetalBackend()` と、クラスタの `CUDABackend()` で実際に小さく起動して確かめる。MetalはFloat64の混入を `InvalidIRError` で拒否するので、CUDAなら黙って通る倍精度への昇格を検出する手段としても使える ([Metal.jl docs](https://metal.juliagpu.org/dev/usage/kernel/))。

### 主要リスクと対策

| リスク | 確認できた事実 | 対策 |
|---|---|---|
| KA 0.9/0.10の分裂 | Metal 1.12.1以降とGPUArrays 12.3以降はKA 0.10を要求する。Oceananigansは0.9に固定。WaterLily、Trixi、AcceleratedKernelsは両対応 ([Metal Compat](https://raw.githubusercontent.com/JuliaRegistries/General/master/M/Metal/Compat.toml), [Oceananigans Compat](https://raw.githubusercontent.com/JuliaRegistries/General/master/O/Oceananigans/Compat.toml)) | compatを両系列に設定し、CIで両方を試す。ローカルのMetalはKA 0.10になる |
| KA 0.10でのCPU/GPU区別の消失 | KA 0.10.7で `GPU === Backend`、`CPU() isa GPU` がtrueになるという第三者の報告 ([GeometricOptimizers.jl PR #183](https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/183)) | `KernelAbstractions.CPU`/`GPU` で分岐しない。具体的なバックエンド型か自前のtraitで分岐する |
| JETのJulia 1.12以上要求 | 上記のとおり | `test/qa/` の別環境に置き、Julia 1.12か1.13に固定する |
| MetalのFloat64非対応 | Apple GPUは倍精度演算を持たない。macOS 15以降とarm64ネイティブのJuliaが必要 ([JuliaGPU Metal](https://juliagpu.org/backends/metal/)) | リテラルは `T(...)` か有理数で書く。倍精度の検証はCPUとCUDAで行う |
| MetalとMPIの組み合わせ | MPI.jlの文書にもImplicitGlobalGridのweakdepsにもMetalが無い ([MPI.jl docs](https://juliaparallel.org/MPI.jl/stable/usage/)) | ローカルのMPIテストはCPUバックエンドで2から8ランク。ホスト経由のhalo転送を必ず用意する |
| FluidX3Dのライセンス | 商用・軍事利用の禁止、「ソースコードでAIモデルを学習してはならない」、改変ソースの公開義務 ([LICENSE](https://github.com/ProjectPhysX/FluidX3D/blob/master/LICENSE.md)) | コードを移植しない。公開論文のアルゴリズムから実装する |
| AGPL/GPLコード | OpenLUDWIGはAGPL-3.0、TCLBとwaLBerlaはGPL-3.0 | MITパッケージに取り込まない。参照元はMIT/Apache(albers-btu、WaterLily、XLB、Lettuce)に限る |
| build123dのAPI変動 | 0.xのマイナーリリースごとに破壊的変更がある。0.15でOCPバインディングを置き換えるという記述は単一情報源で未確認 ([build123d releases](https://github.com/gumyr/build123d/releases)) | エクスポート環境でバージョンを固定する。Julia側はメッシュファイルとJSONだけに依存させる |

FluidX3Dについての「論文に公開されたアルゴリズムの再実装は、コードの複製とは別の問題である」という整理は調査ノートの推論で、法的助言ではない。esoteric pullは「4行のループ2つ」で速度集合に依存しない形で論文に記述されており、論文から直接実装できる ([Lehmann 2022](https://www.mdpi.com/2079-3197/10/6/92))。

### 性能の目標は帯域ルーフラインで測る

LBMはメモリ帯域律速である。D3Q19・FP32では、二格子pullがノードあたり毎ステップ171バイトを転送して169バイトを保持し、esoteric pullは153バイトを転送して93バイトを保持する ([Lehmann 2022](https://www.mdpi.com/2079-3197/10/6/92))。これらの値はページ要約ツール経由で抽出されたもので、引用前に原典での再確認が必要である。A100上では5方式のMLUPSが8269から8816の範囲に収まるとされ、in-place方式の利点は速度ではなくメモリ容量にある(同じく要再確認)。

したがって評価指標は「MLUPS ≈ 実効メモリ帯域 ÷ ノードあたり転送バイト数」というルーフラインに対する到達率とする(推論)。Apple Siliconでの参照値はFluidX3DのM1 Max 4496 MLUPS、M2 Max 4641 MLUPS(3精度のうち最良、要再確認)である。Julia側の公開値はOPEN_Ludwigの自己申告だけで、RTX 4090で300から800 MLUPSである。ただしこれはD3Q27・cumulant・格子細分化込みの値で、FluidX3DのD3Q19 SRTとは条件が違う ([OpenLUDWIG](https://github.com/flt-acdesign/OpenLUDWIG))。あるDiscourse利用者はA30上でKA 15 ms、CUDA.jl 16 msと報告しており、抽象化のコストは見えていないが、これは対照実験ではなく1件の報告である。**「JuliaのKAカーネルがFluidX3Dの何割に届くか」を示す出典は無い。**

## 手法は二相Allen-Cahn、q-field、局所AD随伴を選ぶ

### 衝突モデルと境界条件は安価なものから積む

D2Q9とD3Q19から始め、D3Q27は型パラメータの差し替えで入る抽象にしておく。D3Q27はcumulant系の自然な格子で、乱流パイプ流のDNSではD3Q19に現れる数値的な二次流れを抑えた(検索要約、[NSF PAR](https://par.nsf.gov/servlets/purl/10064622))。温度やphase fieldのような移流拡散場にはD2Q5やD3Q7の小さな格子を別に持つ。FluidX3Dの熱拡張と2025年の比較研究がこの二重分布構成を採っている ([arXiv:2511.11360](https://arxiv.org/html/2511.11360v1))。

衝突演算子に万能の勝者は無い。円柱 Re = 3900 のD3Q27比較では、明示的なSGSモデル無しのparametrized cumulantが実験に最もよく一致し、ノードあたりのMLUPSも最高だった ([Spinelli et al. 2023](https://elib.dlr.de/194583/2/1-s2.0-S0045793023000580-main.pdf))。ただしこれは単一コード・単一流れの結果である。一方、最速のFluidX3DはSRT、mid-grid bounce-back、Guo forcing、Smagorinskyという最も単純な構成を既定にしている。実装順はBGK、TRT、regularized、central-moment、cumulantとし、KBCは代替とする。TRTはほぼ追加コスト無しで壁位置の粘性依存を消し、regularizedは境界条件と共用できるからである(順序は推論)。

曲面壁の標準的な改良は、リンクごとの壁距離qを使うBouzidi型interpolated bounce-backで、2次精度を回復する ([arXiv:1906.05445](https://arxiv.org/pdf/1906.05445))。データモデルは `mask` 配列と、`(cell, direction, q, region_id)` の疎なリンク表にする。halfway bounce-backは q = 0.5 の特殊ケースになり、1つのコードパスで両方を扱える(推論)。格子細分化は、FluidX3Dが持たず、大規模CPUフレームワークが持つ機能である。一様ブロックを前提にデータ構造を作っておき、実装はロードマップの外に置く。

### 水-空気の主軸はconservative Allen-Cahn phase field

密度比1000の二流体計算では、conservative Allen-Cahn方程式に基づくphase-field LBMを主軸にする。2025年11月のプレプリントは8種のphase-fieldモデルを比較し、conservative AC系が安定性・精度・効率のバランスで最良と結論した。Cahn-Hilliard系は乱流中で密度比10程度を超えると不安定になった ([arXiv:2511.11360](https://arxiv.org/html/2511.11360v1))。lbmpy/waLBerlaは同じ系統のモデルを実装し、水中を上昇する3D空気泡で検証して、2048 GPUまでほぼ理想的にスケールさせた ([arXiv:2012.06144](https://arxiv.org/abs/2012.06144))。

「conservative ACが水-空気の主流である」と明言する査読済みレビューは見つかっておらず、この判断は上記プレプリントと採用実績からの推論である。同じプレプリントは、3Dの乱流中液滴では全モデルが体積を失い、conservative ACも試験した最高密度比(100まで)で最終的に不安定化したと報告している。高Re・高密度比の動的流れでは限界があると見ておく。

気体の運動を無視できる問題、たとえばダム崩壊・波・飛沫では、free-surface LBMのほうが必要解像度が低い ([Schwarzmeier et al. 2023](https://arxiv.org/pdf/2206.11637))。ただしFluidX3Dの実装は `stream_collide` のほかに4つのカーネルを必要とし、PLICによる曲率計算が主な難所とされる。第二のモードとして後から足す。Shan-Chen型pseudopotentialは数行で実装でき、forcingの検証に使えるが、熱力学的に整合せず、水-空気の慣性流れには向かない ([arXiv:2403.11167](https://arxiv.org/html/2403.11167v2))。

### build123dからはメッシュとJSONで受け渡す

build123d 0.14.0(2026-12-04)はSTEP、BREP、STL、glTF、OBJ、3MFを出力するが、**面単位の名前は出力しない** ([exporters3d.py](https://raw.githubusercontent.com/gumyr/build123d/dev/src/build123d/exporters3d.py))。この確認はdevブランチのソースによるもので、公式文書ページは取得できなかった。Julia側には登録済みのOpenCascadeラッパーが無く、MeshIOは3MFもSTEPも読めない ([MeshIO.jl](https://github.com/JuliaIO/MeshIO.jl))。

推奨する受け渡しは次のとおりである(推論、未試作)。Python側で流体領域を閉じたSolidとしてモデリングし、1回のテッセレーションを面ごとに `wall`、`inlet`、`outlet` へ分割する。領域ごとのバイナリSTLと、単位・バウンディングボックス・領域一覧・厳密な体積と面積を書いた `geom.json` を出力する。Julia側はFileIOとMeshIOで読み、アフィン変換を1回適用して格子単位に直す。STLは単位を持たず、build123dの `export_stl` にも単位引数が無いので、mmから格子単位へのスケーリングはJulia側で明示する。線形偏差の既定値1e-3はモデル単位であり、格子間隔Δxから決め直す。

ボクセル化は自前で書く。FluidX3D v2.1は、全ボクセルからのレイキャストを2D底面からの列レイとパリティ判定に置き換え、約500倍高速化した ([FluidX3D v2.1](https://github.com/ProjectPhysX/FluidX3D/releases/tag/v2.1))。XLBは各セル中心から格子方向へレイを飛ばし、ヒット距離をリンク長で割った値をそのままBouzidiのqとして保存する ([XLB ray.py](https://raw.githubusercontent.com/Autodesk/XLB/main/xlb/operator/boundary_masker/ray.py))。この2つを組み合わせ、列パリティで固体マスクを作り、リンクレイでqと領域IDを得る。加速にはImplicitBVH.jl(0.7.1)が使え、Metal配列にも対応する ([ImplicitBVH.jl](https://github.com/StellaOrg/ImplicitBVH.jl))。ただしそのレイ走査が返すのはバウンディングボリュームの候補までで、厳密な三角形交差は自前で書く。調査した全LBMコードが水密メッシュを要求するか、水密でないと不具合を出すので、Julia側で修復するより、build123dの `Mesher` が行うmanifold検査で出力時に保証するほうが安い。

### 最適化は「局所AD + 手書き随伴streaming」、CADはループの外

LBMトポロジー最適化の標準的な構成は、密度・多孔度の設計場、Brinkman型の抵抗力、随伴LBM、MMAである。TCLBの離散随伴は、streamingが置換で衝突がノード局所であることを利用する。局所の衝突ルーチンだけをADで微分し、随伴streamingは逆向きのシフトとして手で書く。この構成で、1.12e6ノードの3DミキサーをマルチGPUで最適化した ([arXiv:1501.04741](https://arxiv.org/pdf/1501.04741))。小さく、アロケーションが無く、型安定なスカラーカーネルはEnzyme.jlが最も得意とする対象なので、Juliaではこの折衷が最もリスクが低い(推論)。定常問題なら収束した状態だけで随伴が解け、チェックポイントは不要である。非定常ではメモリが問題になる。141x161ノード・5万ステップの2D問題でも、状態履歴は約27 GBから約109 GBに達した ([arXiv:2411.03090](https://arxiv.org/html/2411.03090v1))。

形状最適化では、halfway bounce-backと二値マスクの組み合わせでは形状勾配が厳密にゼロになる、という報告に注意する。これは査読のないJAXリポジトリの主張である ([LBM_JAX_Autodiff](https://github.com/MarcosAsh/LBM_JAX_Autodiff))。形状パラメータからSDFを作り、平滑化した多孔度場に落とす経路なら、トポロジー最適化の機構をそのまま再利用できる(推論)。少数パラメータならForwardDiffで足りる。WaterLilyはDual数で解くコストを通常実行の約1.8倍と報告している ([arXiv:2407.16032](https://arxiv.org/html/2407.16032v3))。build123dとOCCTの経路はADにとってブラックボックスなので、勾配ベースのループには入れない。初期形状の取り込みと、最適化後の等値面をSTLにして戻す工程で使う(推論)。

JuliaのADについては、EnzymeとReactantがOceananigansなどで実証されている ([DJ4Earth, JAMES 2026](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2025MS005615))。一方、KAやCUDAのカーネルをEnzymeの逆モードで直接微分する経路は、利用者報告レベルの最小例にとどまり、バージョン間で壊れやすい。最初はCPUの `Array` で進める。

### 機械学習は非流体モーメントの緩和率の学習から

裏付けが最も厚いのは、流体力学的極限を変えない自由パラメータをニューラルネットや強化学習で制御する系統である。不変ネットワークで非物理モーメントの緩和率を調整する衝突演算子は、強制等方乱流で学習して3D円柱流れでも機能したと報告されている ([Bedrunka et al., Phys. Rev. E 2025](https://journals.aps.org/pre/pdf/10.1103/rbf2-p8tf))。マルチエージェント強化学習で局所の緩和パラメータを制御するclosureは、粗いKolmogorov流れを安定化した ([arXiv:2504.14422](https://arxiv.org/abs/2504.14422))。いずれもアブストラクトの水準での確認である。衝突演算子をネットワークで丸ごと置き換える研究は、BGKの再現という概念実証にとどまる ([Corbetta et al. 2023](https://link.springer.com/article/10.1140/epje/s10189-023-00267-w))。PINNやneural operatorが順問題でGPU LBMを上回った証拠は見つかっていない。

この信頼度の順位付けは調査ノートの評価で、公表された順位ではない。既存研究の比較対象は安定化していないBGKや未調整のSmagorinskyであることが多い。cumulantやKBCと同じ計算コストで比べられる環境を作れば、それ自体が貢献になる(推論)。Julia製のML + LBM実装は見つかっていないが、網羅的には探していない。

## ロードマップは単相コアから応用へ8段階で進める

目標機能とフェーズの対応は次のとおりである。フェーズ6は他から独立しており、クラスタが必要になった時点で前倒しできる。フェーズ7の最初の実証(定常2D、CPU)はフェーズ3の完了後すぐに着手できる。調査ノートは工数の見積もりを含んでいないので、期間は示さない。

| フェーズ | 主題 | 対応する目標 | 前提 |
|---|---|---|---|
| 1 | 型設計とCPU単相コア | (1)(4)(5) | なし |
| 2 | GPU可搬化と性能計測 | (1)(3) | 1 |
| 3 | 境界条件とCADジオメトリ | (8) | 1(GPU化は2) |
| 4 | 高度な衝突モデルと乱流 | (1)の高Re対応 | 2, 3 |
| 5 | 気液二相流 | (2) | 4 |
| 6 | MPIとマルチGPU | (3) | 2 |
| 7 | トポロジー最適化と形状最適化 | (6) | 3 |
| 8 | 機械学習との融合 | (7) | 4, 7 |

### フェーズ1: 型設計とCPU単相コア

**スコープ**は、D2Q9とD3Q19、BGKとTRT、Guo forcing、halfway bounce-back(静止壁と移動壁)、周期境界、二格子pullの融合stream-collide、Float32とFloat64の両対応である。カーネルは最初からKAの `@kernel` で書き、CPUバックエンドで動かす。**成果物**は、シングルトン格子型、isbitsの衝突演算子、緩い型のコンストラクタと具体型の `Simulation`、`step!`、`scripts/` のLiterate例題、`test/qa/` のJET・Aqua環境、Chain・FromFile・Lazyを外して `julia = "1.10"` に上げた `Project.toml` である。**検証**は、PoiseuilleとCouette(TRTの Λ = 3/16 での壁位置)、2D Taylor-Green減衰渦の解析解に対する2次収束、lid-driven cavityの中心線プロファイル(Ghiaらの参照値)で行う。**完了基準**は、これらが小解像度の回帰テストとしてCIで通ること、`stream_collide!` が両精度で `@test_opt` を通ること、ウォームアップ後の `step!` がゼロアロケーションであること、D2Q9とD3Q19が同じカーネルソースで動くことである。

### フェーズ2: GPU可搬化と性能計測

**スコープ**は、MetalとCUDAの拡張、D3Q27の追加、DDF shifting(`f_i − w_i` を保持する方式)、esoteric pull、MLUPSベンチマークである。DDF shiftingは追加コスト無しでFloat32の桁落ちを減らすと報告されている ([arXiv:2112.08926](https://ar5iv.labs.arxiv.org/html/2112.08926))。Metalでは単精度が必須なので、早い段階で入れる。**成果物**は、`ext/` の拡張、`benchmark/` のスイート、`test/gpu/` の別環境、streaming方式を選ぶ型パラメータである。**検証**は、フェーズ1の全テストをMetal(Float32)で再実行してCPUの結果と許容誤差内で一致させること、3D Taylor-Green、MLUPSとルーフライン到達率の計測(デバイスを同期してから時計を止める)で行う。**完了基準**は、同一ソースがCPU、Metal、CUDAで動くこと、KA 0.9と0.10の両方でCPUのCIが通ること、M系チップとNVIDIAカードでのMLUPSを記録し、同一ハードウェアのFluidX3Dの値と並べて公表できる状態にすることである。FP16での保持は、`Float16` のload/storeが各バックエンドで効率よくコンパイルされるか未検証なので、このフェーズでは調査だけにする。

### フェーズ3: 境界条件とCADジオメトリ

**スコープ**は、開境界(Zou-Heまたはregularized、平衡分布の流入出)、SDFプリミティブによる形状定義、STLの列パリティボクセル化、リンクレイによるqの計算、線形Bouzidi、momentum exchangeによる力の評価、WriteVTK出力である。**成果物**は、build123dのエクスポートスクリプト(バージョン固定)、`geom.json` の仕様、マスクとリンク表のデータ構造、領域IDから境界条件オブジェクトへの対応付け、`.vti`/`.pvd` 出力の拡張である。**検証**は、チャネル内円柱(Schäfer-Turekの2D-1と2D-2の抗力・揚力・Strouhal数)、球の抗力相関、ボクセル体積と領域面積をbuild123dの厳密な `solid.volume` と `face.area` と比べたΔx収束、小ケースでの `Meshes.sideof` との内外判定の一致で行う。**完了基準**は、build123dで作った部品が1つのスクリプトで流れ計算まで通ること、曲面壁でBouzidiが2次収束しhalfway bounce-backとの差が示せること、水密でないメッシュを出力時に検出して拒否することである。

### フェーズ4: 高度な衝突モデルと乱流

**スコープ**は、regularizedとrecursive regularized、モーメント空間衝突の共通抽象(変換・緩和・逆変換)に基づくcentral-momentとcumulant(D2Q9、D3Q27)、応力ベースの局所Smagorinsky、WALE、スポンジ層の流出境界である。**成果物**は、衝突演算子群と、それらを同一コストで比べるベンチマークスクリプトである。**検証**は、double shear layer、3D Taylor-Green Re = 1600の散逸率曲線、円柱 Re = 3900で行う。**完了基準**は、BGKが発散する低粘性条件でcumulantまたはregularizedが安定に走ること、Taylor-Greenの散逸率が参照解と比較できること、各演算子のMLUPSをBGK比で記録することである。

### フェーズ5: 気液二相流

**スコープ**は、移流拡散用の第二格子(D2Q5、D2Q9、D3Q7)、Fakhariら(2017)の定式化によるconservative Allen-Cahn phase fieldと圧力・速度ベースの流体LBE、接触角である。その後にfree-surface LBMを第二のモードとして加える。Shan-Chenは任意の教育用実装とする。**成果物**は、二重分布を扱う `Simulation` の拡張、phase-fieldカーネル、界面パラメータ(移動度と界面幅)の設定指針である。**検証**は、静止液滴のLaplace則とspurious currentの大きさ、対角方向の液滴並進、密度比・粘性比1000の層状二相Poiseuille(解析解あり)、Rayleigh-Taylor不安定、密度比1000・Re = 35・Eo = 125の2D上昇気泡で行う。これらは2025年の比較研究が使った検証群である ([arXiv:2511.11360](https://arxiv.org/html/2511.11360v1))。free-surfaceではダム崩壊の先端位置を使う。**完了基準**は、密度比1000の上昇気泡が安定に走って参照と比較できること、体積保存の誤差を定量化すること、MetalとCUDAで同じ結果が得られることである。

### フェーズ6: MPIとマルチGPU

**スコープ**は、MPI拡張、自前のhalo pack/unpackカーネル、GPU-aware MPIの経路とホスト経由の経路である。halo交換を自前で書く理由は2つある。面を横切る分布関数だけを送れば足りること(D3Q19の面では19本中5本)と、in-place streamingでは偶数・奇数ステップでhaloの中身が変わることである(推論)。GPU-aware MPIは多くの場合システム提供のMPIを必要とし、`CuArray` を直接バッファとして渡せる ([MPI.jl docs](https://juliaparallel.org/MPI.jl/stable/usage/))。**成果物**は、`LatticeBoltzmannMPIExt`、領域分割、ランクごとのデバイス選択、`mpiexecjl` での実行例である。**検証**は、単一領域の結果との一致(二格子pullではビット一致を狙う)、MacでのCPU 2から8ランク、クラスタでの弱スケーリングで行う。**完了基準**は、フェーズ1から3のテストが分割数によらず通ること、NVIDIAクラスタでの弱スケーリング効率を記録することである。Julia製LBMのマルチGPUスケーリングは公開例が見つかっていない。

### フェーズ7: トポロジー最適化と形状最適化

**スコープ**は、まず定常2Dである。実証Aは、Brinkmanペナルティによるpipe bendとdouble pipeのトポロジー最適化とする。D2Q9、Re 1から100、約100x100の設計領域、体積率0.25、密度フィルタとHeaviside射影という構成である。実証Bは、チャネル内の2D物体の少数パラメータ形状最適化である。SDFから平滑多孔度への経路を先に作り、次にSDFから得たqを使うBouzidiの経路を作る。**成果物**は、勾配チェックのユーティリティ、Enzymeで生成する衝突のベクトル-ヤコビアン積と手書きの随伴sweep、MMAまたはone-shot更新、等値面をSTLにしてbuild123dへ戻す往復である。**検証**は、有限差分と随伴感度の一致と、既知のトポロジーの再現で行う。低Reではほぼ直線、高Reでは円弧状の流路になる ([arXiv:2411.03090](https://arxiv.org/html/2411.03090v1))。**完了基準**は、有限差分との相対誤差を報告すること、CPUで数分のうちに最適化が完走すること、実証Bで抗力が単調に減ることである。非定常・3D・熱連成はCheckpointing.jlの導入を前提に後へ回す。カオス領域では勾配が発散しうると報告されており、乱流を時間方向に逆伝播する方法は設計勾配の経路として採らない ([arXiv:2606.31707](https://arxiv.org/abs/2606.31707))。

### フェーズ8: 機械学習との融合

**スコープ**は、D2Q9 MRTの非流体モーメントの緩和率を、非平衡モーメントの不変量を入力とする小さなMLPで有界に出力させるclosureである。粘性を決める緩和率には触れない。**成果物**は、Lux.jlとの接続、高解像度の参照データを粗視化する工程、10から100ステップを展開するa-posteriori学習ループである。XLBの学習済み補正器も100ステップの展開で訓練されている ([arXiv:2311.16080](https://arxiv.org/html/2311.16080v3))。**検証**は、強制Kolmogorov流れまたは二重周期せん断層で行い、BGK、固定緩和率のMRT/TRT、Smagorinsky、regularizedまたはKBCを、同じ解像度・同じコストの比較対象として必ず含める。**完了基準**は、最初にスカラー1個(Smagorinsky定数など)を勾配降下で同定してADの経路を端から端まで確認すること、BGKが発散する条件で安定に走ること、別のReや初期条件への汎化とステップあたりのオーバーヘッドを報告することである。

### フェーズ1で最初にやること

順序は次のとおりである。まず現行コードを `v0.1.0` としてタグかブランチに退避し、mainを書き直し用に空ける。次に、パッケージの追加と削除を開発者本人が行う。プロジェクトの規則により自動のPkg操作は禁止なので、`] add KernelAbstractions Adapt StaticArrays` と `] rm Chain FromFile Lazy`、テスト用の `JET Aqua`、ローカルGPU用の `Metal` を人手で実行する。このとき、**Metal 1.13、KA 0.10、JET 0.13がJulia 1.12.5上の1つの環境で解決するか**を最初に確かめる。CUDA 6.xのKA compatは調査で未確認であり、CUDA 6とMetal 1.13が同じKAバージョンで共存できるかも未確認なので、依存解決の結果が設計の前提を左右する。

そのうえで `scripts/01_d2q9_poiseuille.jl` をLiterate形式で書く。内容は、シングルトン格子型、`T` で統一した重み、`@inline` のカーネル本体、KAのCPUバックエンドでの起動、体積力駆動Poiseuille流れの解析解との比較である。現行リポジトリの最後の例題がPoiseuilleなので、ここが新旧の接点になる。動いたら、同じスクリプトの配列型を `MtlArray{Float32}` に替えて一度走らせ、Float64の混入が無いことを確かめる。その後、格子、衝突、`Simulation` の型レイアウトを `src/` に移す。構造体定義の変更は、Reviseがあってもセッションの再起動を要する可能性がある(Julia 1.12以降での構造体再定義の対応状況は未確認)。型パラメータの並びはここで固める。最後に、`test/qa/` に `@test_opt` とAquaを置き、Julia 1.12固定のCIジョブを最初のコミットから動かす。

## 着手前に確認すべき未検証事項が残っている

調査ノートが推論または未検証と明示した事項のうち、設計判断に影響するものを下表に挙げる。これらは本書の推奨の前提になっており、該当フェーズの冒頭で確認する。

| 事項 | 現在の根拠 | 確認の方法と時期 |
|---|---|---|
| KA 0.10の挙動(POCLによるホスト実行、`CPU() isa GPU`) | 0.10.5から0.10.9のリリースノートと第三者のPR。v0.10.0のノートは未読 | フェーズ1の冒頭にKAのchangelogを読む |
| CUDA 6.xのKA compatと、Metalとの共存 | レジストリで読んだ行はCUDA 5.8.3から5.xのもの | フェーズ1の冒頭に依存解決で確認する |
| JETの `@kernel` とGPUコードに対する挙動 | 文書が見つからず、`@report_opt` の仕組みからの推論 | フェーズ1で試す |
| シングルトン型、`ntuple` 展開、関数バリアの設計指針 | 標準的な慣行だが出典は未取得 | Juliaマニュアル、CUDA.jlとKAの文書と照合する |
| MLUPSの数値群(A100の5方式比較、FluidX3Dの機種別の値、バイト数の式) | ページ要約ツール経由の抽出 | フェーズ2で原典と照合してから引用する |
| ベンチマークの参照値(Schäfer-Turekの係数など)と古典文献の書誌 | 調査者の背景知識 | テストに書き込む前に原典の表を確認する |
| `Float16` のload/storeの各バックエンドでの効率 | 未検証 | フェーズ2で調査する |
| EnzymeによるKA GPUカーネルの逆モード微分 | 利用者報告の最小例のみ | フェーズ7はCPU配列から始める |
| Julia製MMA/GCMMA実装の有無と成熟度 | 未調査 | フェーズ7の冒頭 |
| gmsh_jllのOCC有効ビルド、STEPの面名の保持 | レジストリの依存関係からの推測 | STLとJSONの経路を主とし、必要になった時点で確認する |
| ImplicitBVHのリンクレイ性能(1e7から1e8セル) | 未試作 | フェーズ3で計測する |
| Julia LBMの需要の規模 | ダウンロード統計・利用者数は未収集 | 登録後に観測する |

## Conclusion

この調査で見えたのは、Juliaに欠けているのはLBMの数値手法ではなく**パッケージとしての体裁**だということである。albers-btu版やOpenLUDWIGは既に高度な機能を実装しているが、登録・文書・テスト・ベンチマークが無いために誰も採用できない。WaterLily、Oceananigans、TrixiとJulia製LBM群を分けているのも同じ点である。したがって本パッケージの差別化は、機能の数ではなく、フェーズ2の終わりに出せる「登録済みで、JETとAquaを通過し、CPU・Metal・CUDAで同じソースが動き、MLUPSを公表している」という状態にある。ここまでで止まっても、Juliaエコシステムには無かったものが残る。

もう1つの含意は、8つの目標が同じ制約に収束することである。型安定でアロケーションが無く、パラメータを明示的に渡すノード局所のカーネルは、GPUでコンパイルでき、JETで検査でき、Enzymeで微分でき、ニューラルネットを差し込める。目標(4)と(5)を最初のフェーズに置くのは、後段の(3)(6)(7)を成立させる前提だからである。逆に、最初の型設計を誤ると全フェーズに波及する。フェーズ1では機能を増やすよりも、`stream_collide!` 1本を2つの精度と2つのバックエンドで検査し切ることを優先する。
