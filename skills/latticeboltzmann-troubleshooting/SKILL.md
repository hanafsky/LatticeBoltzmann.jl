---
name: latticeboltzmann-troubleshooting
description: LatticeBoltzmann.jl の計算がおかしいときの切り分け。発散(NaN)、結果が解析解や参照値と合わない、気液二相流(TwoPhase、two-phase)の発散と圧力の基準、遅い(MLUPS)、GPU(Metal / CUDA)のコンパイルエラー、ArgumentError、Enzyme や MPI の拡張が読み込まれない、mpiexec が起動しない。Use when a LatticeBoltzmann.jl / LBM simulation diverges, gives wrong results, runs slowly or fails to compile on GPU.
metadata:
  compat: "LatticeBoltzmann 0.2"
---

# LatticeBoltzmann.jl: トラブルの切り分け

症状ごとに、上から順に確かめる。数値の出どころはリポジトリの `notebooks/`。
選択肢の詳細(衝突演算子、開境界の限界、併用の制約)は `latticeboltzmann-simulation-setup`。
`notebooks/`、`benchmark/`、`docs/`、番号つきの `scripts/NN_…` はパッケージのリポジトリにある
(インストール済みなら `pkgdir(LatticeBoltzmann)` の下、または GitHub の hanafsky/LatticeBoltzmann.jl)。

## 最初に

1. 再現を小さくする: 寸法を縮め、`T = Float64`、CPU で同じ症状が出るか。
2. 設定を数値で書き出す: `ν`(と `τ = 3ν + 1/2`)、代表流速 `U`(`maximum(abs, velocity(sim))`)、
   開境界での `U/ν`。`viscosity(sim.collision)` で分子粘性を確かめられる。
3. 構築時の `@warn`(開境界の格子 Reynolds 数)を読み飛ばしていないか。

## 発散する(NaN、速度が増え続ける)

判断の順序:

1. **流速が大きい**: `|u|` が 0.1 を大きく超えていないか。流入速度か体積力を下げ、`ν` を合わせて
   Reynolds 数を保つ。
2. **開境界**: 発散が流出(密度境界)や流入(速度境界)の近くから始まるなら、境界での `U/ν` を
   限界(BGK の流出で 7〜8、TRT(Λ = 3/16)の流入で 10〜14 など。notebooks/14)と比べる。
   対策は `sponge = sponge_layer(nx, width, factor)` で境界の手前の粘性を上げること。衝突演算子を
   替えても直らなかった記録がある(notebooks/11)。
3. **`τ` が 1/2 に近い**(`ν` が小さい): 周期領域・乱流なら `Cumulant`(D2Q9 / D3Q27)か
   `RecursiveRegularized`。BGK と TRT は double shear layer や Re = 1600 の Taylor-Green 渦で発散した
   (notebooks/11、15)。
4. **格子が粗い**: 代表長さの格子数を増やす(同じ Re なら `ν` が増えて `τ` が 1/2 から離れる)。
5. 解像できない高 Re を承知で走らせるなら `Smagorinsky(op)` / `WALE(op)`。ただし `WALE(TRT)` は
   double shear layer の発散を止められなかった(notebooks/19)。

6. **動く壁で閉じた領域(lid-driven cavity など)が長時間の後に発散する**: 壁の補正に節点の密度を
   使っていた版(issue #83 の修正の前)では、1ステップごとに符号が変わり、x 方向にも1節点ごとに符号が変わる縞状のモードが lid に沿って
   成長し、N = 32、Re = 100、U = 0.1 が約 11 万ステップで発散した。衝突演算子、streaming、精度を
   替えても直らない。今の版は基準の密度 1 を使うので起きない(notebooks/25)。今の版で似た症状が出たら、
   連続する2つの1ステップの差(時刻 t+1 と t の差、t+2 と t+1 の差)が逆符号か(1ステップごとに符号が変わるモード)を見る。
7. **気液二相流(`TwoPhase`)**: 既定の `:regularized` と `:dynamic`、界面幅 4〜5、移動度 0.02〜0.1、
   動粘性係数 0.002 以上に戻す。重力があるなら初期の `pressure` に静水圧を入れる。密度が違い粘性が
   小さい速い流れ(流速 0.05 以上)で発散するなら、既定で入る体積粘性(`bulk_relaxation = :auto` → 1)
   が原因のことがある。`:trt` なら `:regularized` にし、流速を下げる(notebooks/27)。
   `bulk_relaxation = nothing` にすると、密度が違うとき界面の音波が増幅するので勧めない。

発散を止めることと解が正しいことは別。走り切ったら、渦度の最大値や総エネルギーを
別の演算子・細かい格子と比べる。

## 結果が合わない

- **精度**: 既定は `T = Float32`。まず `T = Float64` で同じ計算をして差を見る。Poiseuille(n = 34)の
  誤差は Float64 で 3.5e-15、Float32 で 2.1e-5(notebooks/03)。分布は重みを引いた形で持つので、
  Float32 の丸め誤差は流速の大きさにはよらない。
- **動く壁と初期密度**: 動く壁の補正は基準の密度 1 で行う。流体の密度を一様に ρ0 にすると、壁が
  流体に与える速度が `U/ρ0` になる(Couette の実測で ρ0 = 1.05 のとき 5% 小さい。notebooks/25)。
  動く壁のある計算は初期密度を 1 の近くにする。
- **壁の位置**: halfway の壁は固体節点と流体節点の中間。`j == 1` と `j == ny` が固体なら流路幅は
  `ny - 2`、壁からの距離は `j - 3/2`。BGK・Regularized 系・Cumulant では壁の位置が `τ` で少しずれる
  (格子幅の2乗で減る)。`τ` によらないのは TRT(Λ = 3/16)。
- **曲がった壁**: 固体節点の階段では円の抗力が大きく出る。`shape`(補間 bounce-back)を使う。
  Schäfer-Turek 2D-1(直径 10 格子)で C_D は halfway 5.88、補間 5.68、参照値 5.5795(notebooks/07)。
- **圧縮性の誤差**: 流速の2乗に比例する。流入速度を半分にするごとに結果の変化がほぼ4分の1に減るか確かめる
  (notebooks/07)。
- **初期の過渡**: 定常に達したかを、間隔をあけた2回の値の差で確かめる。
- **力の評価**: `wall_force` の `body` に壁や開境界に近い節点が入っていないか。
- **乱流モデル**: Smagorinsky は層流のせん断流でも渦粘性を出して放物線からずらす。層流で使わない
  (要るなら WALE)。
- **気液二相流(`TwoPhase`)**: 既定の設定では、結果は圧力の基準(初期の `pressure` に足す定数)に
  よらない(issue #76、notebooks/27)。基準で結果が変わるなら `pressure_coupling = :force` や
  `bulk_relaxation = nothing`(PR #75 までの形)を渡していないか確かめる。単精度で基準が圧力の変化
  よりずっと大きいと、圧力の差の引き算で桁が落ちる(基準を変化と同じ桁にする)。Laplace 則の圧力差は
  界面幅 4 で数% 小さい。層状のせん断流れは `interpolation = :harmonic` にする。詳細は
  latticeboltzmann-simulation-setup/references/two-phase.md。

## 遅い

- **CPU のスレッド数**: KernelAbstractions の CPU バックエンドは Julia のスレッドで並列化する。
  `julia -t auto` で起動し、`Threads.nthreads()` を確かめる。
- **寸法**: 方向ごとの読み書きの流れがキャッシュの同じセットに重なる寸法(2の冪、96³ など)は遅い。
  CPU では配列に自動で余白を付けて避けている(Apple M2 に合わせた定数。ほかの CPU では未測定。
  benchmark/README.md)。
- **動く壁**: CPU では分岐が入ってベクトル化されず、静止壁より遅い。
- **`EsotericPull` と Float64**: CPU の Float64 では `TwoGrid` より遅い(benchmark/README.md)。
- **GPU で Float64**: GPU は Float32 で使う(Metal は Float64 を扱えない)。
- **ホストへの写し**: `velocity`、`density`、`wall_force`、`eddy_viscosity`、`write_vti` は毎回
  ホストに写す。毎ステップ呼ばず、`step!(sim, n)` でまとめて進める。
- **WALE**: 速度のカーネルが1つ増え、モデルなしの 0.3〜0.7 倍の速さ(benchmark/README.md)。
- MLUPS の記録(Apple M2、同じマシンで他の計算が走っていた状態): CPU の D2Q9 1000² Float32 で約 300、
  Metal で約 1200(benchmark/README.md)。比較するなら `benchmark/mlups.jl` で同じ条件を測る。

## メモリが足りない(随伴)

`adjoint_gradient` は既定(`checkpoints = :all`)で順方向の状態を全部持つので、メモリが
`(nsteps + 1) × 格子点数 × Q × 8` バイト(倍精度)要る(2D 256² × 1000 ステップで 4.7 GB、3D 128³ × 100 ステップで
32 GB)。足りないとスワップで極端に遅くなるか、`OutOfMemoryError` で止まる。

- `checkpoints = :auto` を渡す。状態はおよそ `2√nsteps` 個になる。順方向をほぼ2回やるが、随伴の大半は逆向きなので
  時間はほとんど増えない(notebooks/26 の計測では全保存より速かった)。結果は全保存とビット単位で同じ。
- それでも足りなければ `checkpoints = BinomialCheckpoints(s)`。状態は `s + 2` 個以下で、展開の長さによらない。
  `s` を小さくするほど順方向の計算し直しが増える。
- 戻り値の `checkpointing.stored_states` と `checkpointing.stored_bytes` で、実際に持った量を確かめられる。
- `steady_adjoint` は履歴を持たないので、定常の問題ならそちらを使う。

## GPU のエラー

- **コンパイルエラー(Float64)**: Metal は Float64 を扱えない。`T = Float32`(既定)にする。
  自前の関数(`solid`、`velocity` など)はホストで評価されるので問題ないが、自前のカーネルや
  衝突演算子を書くなら浮動小数のリテラルを `T(…)` で作る(notebooks/01)。
- **CUDA で遅い**: `ntuple` の do ブロックが別関数として残り D3Q19 が CPU の約 1/10 になる問題への
  対策は #70 で入ったが、それ以後の CUDA での速度の記録はリポジトリに無い。CUDA で遅ければ
  `benchmark/mlups.jl` で MLUPS を測り、GitHub の issue #23 にある記録(古いコミットでの値)と比べる。
- 結果の配列(`velocity` など)はホストの `Array` で返る。`sim.u` などのフィールドはデバイスの配列。

## ArgumentError

メッセージに理由が書いてある(日本語)。多いもの:

- 開境界と `force` の併用(per-node force included)、`set_force!` with an array on a `Simulation` built with a uniform force、開境界の法線が決まらない(軸方向の隣の流体節点がちょうど1つでない)。
- 補間 bounce-back(`shape` の既定)と動く壁・`EsotericPull` の併用、`CentralMoment` / `Cumulant` と `D3Q19()`。
- 随伴の対象外(動く壁、`sponge`、`WALE`、GPU、`EsotericPull`)。開境界・補間 bounce-back・`Smagorinsky` は扱えるが、
  外力との併用と、速度境界にしかつながらない流体領域の `steady_adjoint` は不可。
- `brinkman` の範囲(`0 ≤ α < 2`、開境界の節点で 0)、`brinkman` と `WALE` の併用(`Smagorinsky` とは併用できる)。
- `TwoPhase` に開境界・`shape`・動く壁・`EsotericPull`・`sponge` を渡した(どれも未対応)。
- `DistributedSimulation` の対象外(`WALE`、メッシュと CAD の形状、MPI での GPU)。開境界の配置の誤りは
  単一領域と同じメッセージになるが、節点の添字はそのランクの窓の添字(halo を含む)。

併用の制約の全体は `latticeboltzmann-simulation-setup` の表。

## 環境

- **`EnzymeVJP を使うには Enzyme を読み込んでください`**: `using Enzyme` を先に。読み込んでも
  `Base.get_extension(LatticeBoltzmann, :LatticeBoltzmannEnzymeExt) === nothing` なら、環境の
  Manifest が古い。利用者に `] resolve`(または `] instantiate`)を頼む。
- **`通信の相手がありません`(`DistributedSimulation`)**: MPI の拡張が有効になっていない。`using MPI` を
  先に。読み込んでも `Base.get_extension(LatticeBoltzmann, :LatticeBoltzmannMPIExt) === nothing` なら、
  Manifest の LatticeBoltzmann の項が MPI の拡張を知らない(MPI の拡張が入る前に作った Manifest)。
  利用者に `] resolve` を頼む。拡張は Enzyme と MPI の2つ。
- **シェルから `mpiexec` を起動すると共有ライブラリ(dylib)が見つからない**: MPI.jl が同梱する
  `mpiexec` は、ライブラリの検索パスを環境変数で渡す前提になっている。パスを直接書いて起動せず、
  Julia の中で `MPI.mpiexec()` が返すコマンド(環境変数つき)で起動する(例は
  latticeboltzmann-simulation-setup/references/distributed.md)。1ランク1スレッド(`-t 1`)にする。
- **LatticeBoltzmann 自体を開発していて、ソースの編集が反映されない(Revise)**: 編集直後は反映が遅れることがある。
  テストの前に `Revise.revise()` を呼ぶ。ファイルを新しく `include` に足したときや構造体の定義を
  変えたときは Julia を再起動する。
