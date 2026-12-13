# The Beauty of Flow

[制作ハンドアウト｜成果・M2実測・次の実験](HANDOUT.md)

LatticeBoltzmann.jl の実計算を使う、ナレーションなしの60秒映像の制作メモ。

## プロモーション映像 — Fluid dynamics in Julia

[4K・60fps](output/promo-4k.mp4) ／ [フルHD・60fps](output/promo.mp4) ／ [場面一覧](output/promo-check.jpg) ／ [音楽](output/score.wav)

60秒、英語タイトル、ナレーションなし。4Kで描いた各カットを映像の再圧縮なしで結合し、
フルHD版のみ縮小する。単独版のMP4は変更しない。

| 秒 | 内容 | 入力 |
|---|---|---|
| 0–6 | 格子とロゴ | opening.swift |
| 6–18 | 円柱後流、Re = 100 | omega.f32 |
| 18–30 | Taylor–Green 渦、Re = 1600 | tgv.rg16 |
| 30–42 | 表面張力による合体 | drop.r16 |
| 42–56 | 2入口・2出口の流路設計 | pipe.f32 |
| 56–60 | ロゴと GitHub URL | opening.swift |

各デモの計算で生成した4つの入力を demo/output/data に置き、Metal・VideoToolbox を利用できる Mac で実行する。
Swift、AppKit、Clang、FFmpeg が必要。単独版と同じ計算格子を使い、保存時刻間を線形補間する。
格子と動画の解像度、最適化の反復と流体の時間はそれぞれ異なる。

```sh
bash demo/scripts/promo.sh
```

引数 fields で流体3場面だけ、titles でオープニング・エンディング・最適化だけを更新できる。
その後に mix を指定すると、既存の6場面を使って音楽と完成版を再作成する。
score.c は120 BPM、48 kHz ステレオのシンセ音源。外部音源は使用しない。

## フォルダ案内

| 場所 | 内容 |
|---|---|
| [output](output/) | 完成版2本、場面一覧、音楽 |
| [clips](output/clips/) | 単独デモとオープニング |
| [previews](output/previews/) | 試写と静止画 |
| [data](output/data/) | 再描画用の計算データ |
| [reel](output/reel/) ・ [bin](output/bin/) | 編集用カットと実行ファイル |
| [scripts](scripts/) | 計算・書き出しの実行コマンド |
| [src](src/) ・ [assets](assets/) | 描画・音源のコード、ロゴと構成メモ |

output 全体は Git 管理外。以下のコマンドはリポジトリのルートから実行する。

## 第2版 — 20秒の円柱後流

[近景から引く映像](output/clips/wake-film.mp4) と [固定広角](output/clips/wake-wide.mp4) は同じ時刻の流れを示す。
前者は1920 × 800で、5〜14秒に視野を直径4.8個分から9.6個分へ広げる。
後者は1920 × 400で直径19.2個分を映す。ともに30 fps、無音。出力はローカルのみ。

リポジトリのルートで実行する。計算には scripts の Julia 環境、描画には libx264 対応の FFmpeg が必要。

```sh
julia --threads=auto --project=scripts demo/scripts/capture.jl
julia --threads=6 --project=. demo/scripts/render.jl
```

1. Metal が利用できる場合は GPU、それ以外は CPU で計算する（Metal パッケージは読み込む）。
   Re = 100、TRT、Float32、直径40格子。60,000ステップ後から56ステップごとに600枚を保存。
   `output/data/omega.f32` は Julia 列優先順の Float32 配列 (879, 164, 600)、約330 MiB。再計算で置き換わる。
2. 描画だけなら2行目を実行する。両方の MP4 が上書きされる。
   渦度を双線形補間して着色し、白い円柱は計算に使った円の式から描く。
   動画の画素数と計算格子数は異なる。壁面近傍の色は定量評価には使わない。

## 第1版 — 円柱後流の試写

ルートの Julia 環境と、libx264 が使える FFmpeg を用意する。リポジトリのルートで実行する。

```sh
julia --project=. demo/scripts/wake.jl
```

毎回 `demo/output/clips/wake.mp4` を上書きする。出力は Git 管理外。6秒、30 fps、1280 × 720、無音。

[円柱の検証例](../scripts/08_cylinder_vortex_shedding.jl) の Re = 100、直径20格子の設定を使用。
30,000ステップ進めた後、28ステップごとに180枚を採取する。映像の秒数は再生時間を表す。
白は円柱、オレンジは反時計回り、青は時計回り。色は速度場から中心差分で求めた渦度を示す。
壁と円柱の近傍では差分に固体点を含むため、定量評価には使わない。
試写では144 × 81格子を拡大する。本番では格子解像度を上げて輪郭と渦の見え方を確認する。

## 60秒の絵コンテ案

| 時間 | 画面と演出 | 素材候補 |
|---|---|---|
| 0–6秒 | 暗い画面に格子点が灯り、中央の一点に寄る | D2Q9の模式図 |
| 6–14秒 | 9方向の分布を示し、衝突と並進を一度ずつ追う | 静止成分は中央に残す |
| 14–24秒 | 引くと格子の中に白い円柱が現れ、左右の色が交互に下流へ流れる | wake-film.mp4 |
| 24–34秒 | 視野を下流に広げ、交互に並ぶ渦を見せる | wake-wide.mp4 |
| 34–52秒 | 暗転で別の計算に切り替え、三次元の渦の間をカメラが進む | [Taylor–Green 渦](../scripts/19_turbulence_models.jl) |
| 52–60秒 | 渦が暗くなり、中央に LatticeBoltzmann.jl が残る | 仮の文字ロゴ |

三次元カットは速度場の保存間隔と容量を短い区間で測り、等値面のちらつきを確認してから尺を決める。

## 第3弾 — Inside the Vortex

[本編](output/clips/tgv.mp4) ・ [9時点のプレビュー](output/previews/tgv-check.png)

周期境界の立方体を外から回り込み、上下の渦の間から上側の構造へ近づく。
1920 × 1080、30 fps、361フレーム、約12秒、無音。前の円柱とは独立した計算。

Metal 対応の Mac、Swift コンパイラ、scripts の Julia 環境、libx264 対応の FFmpeg を使用する。
リポジトリのルートで以下を実行する。各出力は再実行で置き換わる。

```sh
julia --threads=6 --project=scripts demo/scripts/tgv.jl
bash demo/scripts/tgv.sh --test
bash demo/scripts/tgv.sh
```

- [初期条件](../scripts/15_cumulant_collision.jl) と [乱流モデルの検証例](../scripts/19_turbulence_models.jl) を使用。
  Re = 1600、96³、D3Q27、Smagorinsky(BGK)、Float32、U = 0.05、L = 96/(2π)。
  0〜2880ステップを24ステップごとに採取（無次元時刻 0〜約9.42）。
- 中心差分で A = (L/U)∇u を計算。Q = −tr(A²)/2 と無次元渦度の z 成分を
  Float16、Julia 配列順 (2,96,96,96,121) で output/data/tgv.rg16 に保存（約408 MiB）。
  速度場は保存しない。カメラと配色の変更は後半の描画コマンドだけで反映できる。
- Swift と Metal で空間を三線形補間、時刻間を線形補間してボリューム描画。
  オレンジは正、青は負の z 渦度。視線の方向には依存しない。
  Q が正の領域のうち、構造が読み取れるように不透明度の基準を時間とともに変える。
  見える体積は固定しきい値での比較には使えない。立方体の端に見える切り口は周期領域の境界。

## 第4弾 — Surface Tension

[本編](output/clips/drop.mp4) ・ [9時点の試写](output/previews/drop-check.png)

浅く重なる大小の球を初期条件に、くびれが広がり、横長の液滴が縦に伸びるまでを追う。
独立した液滴が衝突する前の過程は含まない。約12秒、30 fps、無音。

第3弾と同じ Mac 環境で、ルートから実行する。Swift の描画処理は第3弾と共用する。

```sh
julia --project=scripts demo/scripts/drop.jl
bash demo/scripts/drop.sh --test
bash demo/scripts/drop.sh
```

- [二相流の検証例](../scripts/18_two_phase_flow.jl) の静止液滴をもとに初期形状を変更。
  周期境界、96³、D3Q19、Float32、半径20と15、密度比2、両相の動粘性係数0.035、
  表面張力0.012、界面幅4、移動度0.02（格子単位）。映像用の条件で実際の水と空気の物性は再現していない。
- 0〜3000ステップを25ステップおきに記録。output/data/drop.r16 は相を表す変数 φ の Float16 配列
  (96,96,96,121)、Julia 配列順、約204 MiB。再実行で置き換わる。
- 空間は三線形、時間は線形に補間し、φ = 0.5 の界面を光線と交差させる。
  屈折率比1.333、フレネル反射、内部での吸収とスタジオ照明は描画用の設定。
  光線と界面の交差は最大4回。3840 × 2160 で描画し、1920 × 1080 に縮小する。

## 第5弾 — Double pipe

[本編](output/clips/topology.mp4) ・ [9場面の試写](output/previews/topology-check.png)

左の2入口から右の2出口へ、圧力損失を小さくする流路を探索する。
流体体積率の上限は 1/3。[検証例](../scripts/20_topology_optimization.jl) の横長領域を
90 × 60 に縮小し、同じ q と β の切り替えを使う。初期設計から MMA による80回の更新までを収録。

macOS、Swift、FFmpeg、scripts の Julia 環境を使用。ルートから以下を実行する。

```sh
julia --threads=4 --project=scripts demo/scripts/topology.jl
bash demo/scripts/topology.sh --test
bash demo/scripts/topology.sh
```

- 青が明るいほど流体に近い。白と金はそれぞれ上と下の入口から引いた流線。
  破線の移動速度は演出用。反復は物理時間ではなく、設計と速度場を線形補間し、直前の反復番号を表示する。
- 今回は順方向と随伴の両方が許容誤差を満たした反復は55/80。途中は近似感度を含む。
  最終設計を定常まで再計算した圧力損失は約0.005748（格子単位）、流体体積率は0.333294。
  q と β が途中で変わるため、目的関数の値は単調には下がらない。
- output/data/pipe.f32 は Float32 の (90,60,3,81) 配列。第3軸は射影後の設計密度、速度の x 成分、y 成分。
  2つの描画コマンドはこのファイルだけで再実行可能。出力は同名で上書きする。

## 中間データの読み方

このデモの拡張子は保存時の取り決め。いずれもヘッダーなし、Julia の列優先順、生成した Mac では
リトルエンディアン。drop.r16 は格子点ごとに1成分、tgv.rg16 は2成分の Float16。
寸法と型は各節を参照。例として第4弾の最初の時刻だけを読み込むには、ルートから Julia で次を実行する。

```julia
φ = open("demo/output/data/drop.r16") do io
    read!(io, Array{Float16}(undef, 96, 96, 96))
end
```

## 第6弾 — オープニング

[4K](output/clips/opening-4k.mp4) ・ [フルHD](output/clips/opening.mp4) ・ [タイトル静止画](output/previews/opening.png) ・ [透過ロゴ案](assets/mark.svg)

格子点が波打ち、3本の流線とパッケージ名が現れる6秒の無音タイトル。
30 fps、180フレーム。最後の約2秒を静止させ、編集で短く切れるようにした。
幾何学的なアニメーションで、シミュレーションの可視化ではない。

Swift、AppKit、FFmpeg が使える Mac でルートから実行する。

```sh
bash demo/scripts/opening.sh --test
bash demo/scripts/opening.sh
```

試写は9時点の一覧。通常実行では3840 × 2160で直接描画し、4K MP4を残して
Lanczos でフルHD版も作る。同名ファイルは上書きする。
[構成メモ](assets/shot-plan.json) と [SVG](assets/mark.svg) は編集用。Swift 側も同じベジェ曲線を使う。
ロゴ案を変更する場合は opening.swift の mark 関数と SVG の両方を更新する。

## REAPER で音楽を編集する

[Promo.rpp](output/reaper/Promo.rpp) を開く。移動時は隣の media フォルダも一緒に移す。
Picture は無音のフルHD映像。音楽は120 BPM、48 kHzで全トラックが0秒から始まる。
0、6、18、30、42、56、60秒にマーカーを配置した。

- 原曲との比較には Pad、Bell、Bass、Kick、Hat、Air、Finish をすべて 0 dB で再生する。
- ミックスを作り直す場合は Finish をミュートする。これは元の完成音源と6パートの和の差分で、
  フェーダーに追従するエフェクトではない。原曲の末尾のフェードも含むので、再編集時には
  最後の2.5秒にマスターのフェードを設定する。
- 生成はルートから `python3 demo/scripts/reaper.py`。Clang、FFmpeg、既存の promo.mp4 と
  score.wav が必要。再実行すると新しい連番のプロジェクトを作り、共通の media 内の素材は更新する。
  編集版を保存する際は別フォルダにメディアをコピーして保存する。
