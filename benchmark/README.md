# ベンチマーク

**Measurement protocol: [PROTOCOL.md](PROTOCOL.md)** (cases, timing rules, statistics, memory traffic,
environment record, comparisons with other codes and how results are published). New measurements
follow it.

- `mlups.jl`: speed in MLUPS (million lattice updates per second), with the median and best of
  interleaved samples, the effective memory bandwidth and its fraction of a plain copy, and the memory
  per node.
- `accuracy.jl`: cost per accuracy, error against verified references versus run time
  (Schäfer–Turek 2D-1 and the 3D Taylor–Green vortex at Re = 1600).
- `common.jl`: shared helpers (statistics, environment record, JSON output).

Each run prints a table and writes a JSON file with the environment record to `benchmark/results/`.

リポジトリのルートで `julia --project=scripts -t auto` を起動して使う。環境には JSON が要る。CPU は
常に測り、Metal か CUDA が環境に入っていて使えるなら、それも測る。

```julia
include("benchmark/mlups.jl")          # 既定のケースを全部測る
measure_mlups(D3Q19(), (120, 120, 120); collision = TRT(ν = 0.05), streaming = EsotericPull()).median
include("benchmark/accuracy.jl")       # 2D-1 と Taylor-Green 渦
```

下の「記録」の表は PROTOCOL.md より前の計測で、数回測った最良値。中央値は
記録していない。

## 記録

Apple M2(性能コア4スレッド)、Julia 1.12.5、KernelAbstractions 0.10.9、Metal 1.13.0、
BenchmarkTools 1.8.0、
2026-12-12 計測。BGK、壁なしの周期領域。単位は MLUPS。同じマシンで他の仕事も走っていたので、
CPU の数字は測るたびに1〜2割動く。

| バックエンド | 格子 | 寸法 | 精度 | TwoGrid | EsotericPull |
|---|---|---|---|---|---|
| CPU | D2Q9 | 1000² | Float32 | 305 | 283 |
| CPU | D2Q9 | 1000² | Float64 | 164 | 111 |
| CPU | D2Q9 | 1024² | Float32 | 336 | 280 |
| CPU | D2Q9 | 1024² | Float64 | 173 | 129 |
| CPU | D3Q19 | 120³ | Float32 | 97 | 125 |
| CPU | D3Q19 | 120³ | Float64 | 63 | 51 |
| CPU | D3Q19 | 128³ | Float32 | 95 | 113 |
| CPU | D3Q19 | 128³ | Float64 | 69 | 55 |
| Metal | D2Q9 | 1000² | Float32 | 1228 | 1193 |
| Metal | D2Q9 | 1024² | Float32 | 1240 | 1220 |
| Metal | D3Q19 | 120³ | Float32 | 587 | 586 |
| Metal | D3Q19 | 128³ | Float32 | 590 | 588 |

Metal と CPU の行は、カーネルの `ntuple` の do ブロックを inline し、和を `tuplesum` で完全に展開する
修正(PR #70、0ad8907)より前の計測。CUDA ではこの修正で D3Q19 が大きく変わったので(下の表)、
Metal の D3Q19 も測り直す必要がある。

### CUDA(issue #23)

NVIDIA RTX A2000 Laptop GPU(sm_86、4 GiB、WSL2)、Intel tigerlake(8 スレッド)、Julia 1.13.3、
CUDA.jl 6.6.0、KernelAbstractions 0.10.9。main e490bac(PR #70 の修正を含む)、2026-12-13、
利用者による計測(`-t auto`)。単位は MLUPS、BGK、壁なしの周期領域。

| バックエンド | 格子 | 寸法 | 精度 | TwoGrid | EsotericPull |
|---|---|---|---|---|---|
| CUDA | D2Q9 | 1000² | Float32 | 2249 | 2234 |
| CUDA | D2Q9 | 1000² | Float64 | 282 | 278 |
| CUDA | D2Q9 | 1024² | Float32 | 2246 | 2242 |
| CUDA | D2Q9 | 1024² | Float64 | 289 | 283 |
| CUDA | D3Q19 | 120³ | Float32 | 1075 | 1071 |
| CUDA | D3Q19 | 120³ | Float64 | 131 | 134 |
| CUDA | D3Q19 | 128³ | Float32 | 1073 | 1060 |
| CUDA | D3Q19 | 128³ | Float64 | 132 | 134 |
| CPU | D2Q9 | 1024² | Float32 | 186 | 159 |
| CPU | D3Q19 | 120³ | Float32 | 83 | 73 |

- TRT は BGK とほぼ同じ(D3Q19 120³ Float32 TwoGrid で 1072)。
- Float32 の D2Q9 と D3Q19 の比は約 2.1 で、1 節点あたりの分布の数の比(19/9)に近い。メモリ帯域で
  頭打ちになっている形と矛盾しないが、帯域は実測していない。Float64 は演算性能で頭打ちとみられる
  (このGPUは倍精度が遅い)。
- 修正前(993ec93)の D3Q19 Float32 は 7.7 MLUPS だった。do ブロックが別関数として節点ごとに
  呼ばれていたため。修正後の PTX には別関数の呼び出し(`call.uni`)もローカルメモリも無い。
- 原因の調査と計測の要約は issue #23 のコメントにある。

### CUDA、v0.2.0 の衝突演算子(issue #23 の最後のコメント)

同じ GPU(RTX A2000 Laptop、WSL2)、CUDA.jl 6.6.0、KernelAbstractions 0.10.9、LatticeBoltzmann v0.2.0
(main 5f99955)、利用者による計測。Float32、壁なしの周期領域、単位は MLUPS。デバイス内のコピーの
帯域は 165.7 GB/s で、BGK の実効帯域は D2Q9・D3Q19・D3Q27 とも約 162〜164 GB/s(98〜99%)。

| 格子 | 寸法 | BGK | RecursiveRegularized | Cumulant |
|---|---|---|---|---|
| D2Q9 | 1024² | 2245 | 1706 | 1394 |
| D3Q27 | 96³ | 757 | 628 | 290 |

- D3Q27 の Cumulant は帯域の 38%。このときの PTX には、`to_moments`(Cumulant)、
  `higher_coefficients`(D3Q19 の RecursiveRegularized)、`open_boundary`(開境界)の無名関数の
  呼び出し(`call.uni`)とローカルメモリが残っていた(issue #129)。
- 二相流 D2Q9 の `:invariant` は `:force` の 1/5(115 対 616 MLUPS、1 回の計測)。

### 無名関数の inline(issue #129)

カーネルの経路の `ntuple(q -> …, Val(Q))`、`map(x -> …, t)` の無名関数を `@inline(q -> …)` にした
(`scripts/38_gpu_inline_closures.jl`)。Metal(Apple M2、Julia 1.12.5、Metal 1.13.0)では、変更前でも
最適化後の LLVM IR に関数の呼び出しは残っておらず(Julia の IR には D3Q27 Cumulant で 27 個の
`invoke` が残っていたが、LLVM が inline していた)、速さは変わらない。変更前と変更後を別の
セッションで 1 ラウンドずつ交互に測った値(Float32、`TwoGrid`、周期領域、各 20〜25 サンプル、
2026-12-13。ほかの計算が同じマシンで走っていた):

| 格子 | 寸法 | 演算子 | 変更前 中央値 / 最良 | 変更後 中央値 / 最良 |
|---|---|---|---|---|
| D2Q9 | 1024² | Cumulant | 1064 / 1211 | 1121 / 1203 |
| D3Q27 | 96³ | Cumulant | 296 / 309 | 292 / 309 |
| D3Q19 | 96³ | RecursiveRegularized | 524 / 567 | 529 / 570 |
| D3Q27 | 96³ | BGK | 366 / 395 | 357 / 396 |

CUDA での変更前後の比較はまだ測っていない。

### 衝突演算子と乱流モデル(issue #37)

`scripts/19_turbulence_models.jl` の `turbulence_cost_report` で測った値(10ステップのウォームアップの
あと50ステップを5回計った最良値。BenchmarkTools は使っていない)。Apple M2(4スレッド)、Float32、
`TwoGrid`、壁なしの周期領域、2026-12-12 計測。単位は MLUPS、括弧内は同じ格子・同じバックエンドの
BGK(乱流モデルなし)との比。**同じマシンで他の計算が走っている状態で1回ずつ測った値で、
CPU は上の表の BGK(1024² で 336)の半分程度しか出ていない。** 比も2〜3割ぶれる。
`CentralMoment` と `Cumulant` は D3Q19 では使えない。

CPU:

| 格子 | 寸法 | 演算子 | モデルなし | Smagorinsky | WALE |
|---|---|---|---|---|---|
| D2Q9 | 1024² | BGK | 176 (1.00) | 130 (0.74) | 99 (0.56) |
| D2Q9 | 1024² | TRT | 164 (0.93) | 125 (0.71) | 90 (0.51) |
| D2Q9 | 1024² | Regularized | 157 (0.90) | 119 (0.68) | 90 (0.51) |
| D2Q9 | 1024² | RecursiveRegularized | 146 (0.83) | 107 (0.61) | 82 (0.46) |
| D2Q9 | 1024² | CentralMoment | 182 (1.04) | 124 (0.71) | 91 (0.52) |
| D2Q9 | 1024² | Cumulant | 152 (0.86) | 114 (0.65) | 89 (0.51) |
| D3Q19 | 96³ | BGK | 81 (1.00) | 64 (0.79) | 47 (0.58) |
| D3Q19 | 96³ | TRT | 72 (0.89) | 60 (0.74) | 44 (0.55) |
| D3Q19 | 96³ | Regularized | 68 (0.83) | 55 (0.68) | 40 (0.50) |
| D3Q19 | 96³ | RecursiveRegularized | 58 (0.72) | 49 (0.60) | 37 (0.46) |
| D3Q27 | 96³ | BGK | 48 (1.00) | 40 (0.83) | 31 (0.64) |
| D3Q27 | 96³ | TRT | 45 (0.92) | 37 (0.77) | 29 (0.60) |
| D3Q27 | 96³ | Regularized | 44 (0.91) | 39 (0.80) | 28 (0.59) |
| D3Q27 | 96³ | RecursiveRegularized | 34 (0.71) | 30 (0.63) | 24 (0.50) |
| D3Q27 | 96³ | CentralMoment | 49 (1.02) | 65 (1.33) | 35 (0.73) |
| D3Q27 | 96³ | Cumulant | 52 (1.06) | 46 (0.94) | 34 (0.70) |

Metal:

| 格子 | 寸法 | 演算子 | モデルなし | Smagorinsky | WALE |
|---|---|---|---|---|---|
| D2Q9 | 1024² | BGK | 1154 (1.00) | 1096 (0.95) | 614 (0.53) |
| D2Q9 | 1024² | TRT | 1125 (0.98) | 1087 (0.94) | 609 (0.53) |
| D2Q9 | 1024² | Regularized | 1097 (0.95) | 1099 (0.95) | 611 (0.53) |
| D2Q9 | 1024² | RecursiveRegularized | 1112 (0.96) | 1086 (0.94) | 610 (0.53) |
| D2Q9 | 1024² | CentralMoment | 1095 (0.95) | 991 (0.86) | 577 (0.50) |
| D2Q9 | 1024² | Cumulant | 1107 (0.96) | 1023 (0.89) | 587 (0.51) |
| D3Q19 | 128³ | BGK | 545 (1.00) | 528 (0.97) | 198 (0.36) |
| D3Q19 | 128³ | TRT | 560 (1.03) | 496 (0.91) | 190 (0.35) |
| D3Q19 | 128³ | Regularized | 555 (1.02) | 507 (0.93) | 286 (0.53) |
| D3Q19 | 128³ | RecursiveRegularized | 556 (1.02) | 478 (0.88) | 278 (0.51) |
| D3Q27 | 128³ | BGK | 279 (1.00) | 322 (1.15) | 115 (0.41) |
| D3Q27 | 128³ | TRT | 318 (1.14) | 316 (1.13) | 112 (0.40) |
| D3Q27 | 128³ | Regularized | 332 (1.19) | 316 (1.13) | 152 (0.55) |
| D3Q27 | 128³ | RecursiveRegularized | 299 (1.07) | 280 (1.00) | 96 (0.34) |
| D3Q27 | 128³ | CentralMoment | 267 (0.96) | 210 (0.75) | 123 (0.44) |
| D3Q27 | 128³ | Cumulant | 301 (1.08) | 162 (0.58) | 93 (0.33) |

読み取れること:

- 乱流モデルなしの6つの演算子は、Metal ではどれも BGK の 0.95〜1.2 倍で、差は測定のぶれの程度。
  CPU では `RecursiveRegularized` が BGK の 0.7〜0.8 倍で、ほかは 0.85〜1.05 倍。
- `Smagorinsky` は節点の中で閉じていて(平方根と割り算が増えるだけ)、Metal の D2Q9・D3Q19 では
  15% 以内の低下。CPU では 1〜3割遅い。Metal の D3Q27 の `CentralMoment`・`Cumulant` では 2〜5割遅い。
- `WALE` は毎ステップ速度を計算するカーネルを1回余分に走らせ、節点更新で隣の速度を読むので、
  同じ演算子のモデルなしの 0.3〜0.7 倍。
- CPU の D3Q27 `CentralMoment` で Smagorinsky の方が速い(1.33)のは測定のぶれとみている。
  Metal の3次元の WALE が演算子によって 0.35 と 0.53 に分かれているのも、ほかの計算が同じ GPU を
  使っていたためのぶれとみている: 別の時刻の測定(`notebooks/19_turbulence_models.md`)では
  D3Q19 の BGK・TRT・`Regularized` の WALE が 0.42〜0.51 にそろった一方、D3Q27 のモデルなしが
  BGK 137、TRT 310 とぶれた。D3Q27 の値は空いたマシンで測り直す必要がある。

## 分かっていること

調べた内容と計測は `scripts/13_cpu_performance.jl`(issue #59)。

### 寸法と CPU の速度

分布の配列は `f[節点..., q]` の並びで、カーネルは方向ごとの読む流れと書く流れ(`TwoGrid` で
合計 2Q 本)を同時に進める。方向 `q` の面どうしは「節点数 × 要素のバイト数」だけ離れているので、
これが 16 KiB(M2 の L1 データキャッシュの1ウェイ)の倍数だと、Q 本の書き込みの流れが全部同じ
セットに入り、8ウェイに収まらずに追い出し合う。面が 1 MiB の倍数でもあると、さらに遅くなる
(ページ番号で引く構造、おそらくデータTLBが溢れている。確かめてはいない)。2の冪に限らず、
96³ や 1000×1024 でも起こる。

配列をそのまま確保した場合の D2Q9、Float32、`TwoGrid`。「セット」は L1 の同じセットに入る流れの数:

| 寸法 | 1000² | 1016² | 1024² | 1032² | 1000×1024 | 1024×1001 | 2040² | 2048² |
|---|---|---|---|---|---|---|---|---|
| MLUPS | 345 | 313 | 158 | 298 | 256 | 316 | 318 | 187 |
| セット | 2 | 2 | 12 | 2 | 12 | 6 | 2 | 12 |

そこで CPU では、分布の配列の空間方向に 0〜4 要素の余白を付けて、面の大きさをずらしている
(`src/simulation.jl` の `_storage_padding`。重なりが小さい寸法には付けない)。余白は読まれも
書かれもしないので、結果は1ビットも変わらない。余白の有無を交互に測った値(BGK):

| 格子 | 寸法 | 精度 | streaming | 余白 | 余白なし | 余白あり |
|---|---|---|---|---|---|---|
| D2Q9 | 1024² | Float32 | TwoGrid | 4,1 | 169 | 238 |
| D2Q9 | 1024² | Float64 | TwoGrid | 2,2 | 104 | 134 |
| D2Q9 | 1024² | Float32 | EsotericPull | 4,1 | 196 | 227 |
| D2Q9 | 2048² | Float32 | TwoGrid | 4,2 | 174 | 300 |
| D3Q19 | 128³ | Float32 | TwoGrid | 1,1,0 | 59 | 109 |
| D3Q19 | 128³ | Float64 | TwoGrid | 1,1,1 | 33 | 71 |
| D3Q19 | 128³ | Float32 | EsotericPull | 1,1,0 | 84 | 119 |
| D3Q19 | 128³ | Float64 | EsotericPull | 1,1,1 | 39 | 57 |
| D3Q19 | 96³ | Float32 | TwoGrid | 1,1,0 | 65 | 109 |

(2次元の行はマシンが混んでいる時間に測った。同じ時間の 1000² は余白の有無によらず 238。)

余白の選び方の定数は M2 のキャッシュに合わせてある。ほかの CPU では測っていない。
方向を先頭の次元にする並び(`f[q, 節点...]`)は、寸法によらず 1/3 の速度になるので採らない。

### CPU の倍精度の EsotericPull

CPU の Float64 + BGK では `EsotericPull` が `TwoGrid` より遅い(上の表の 1000²、120³)。
`EsotericPull` は固体節点の書き込みを捨てるために、書き込み先のアドレスを節点のフラグから選ぶ。
この形は、節点のループをベクトル化するのに scatter が要る。実験用のカーネルで書き込みの形だけを
変えると(D2Q9 1000²、壁なし):

| 精度 | 衝突 | アドレスを選ぶ(今の形) | 分岐で飛ばす | 同じ場所に値を選んで書く |
|---|---|---|---|---|
| Float32 | BGK | 245〜284 | 117 | 261〜323 |
| Float32 | TRT | 242〜263 | 118 | 281 |
| Float64 | BGK | 127〜131 | 131 | 218〜222 |
| Float64 | TRT | 153〜176 | 113 | 178〜195 |

Float64 + BGK のときだけ、今の形が「分岐で飛ばす」形(ベクトル化されない)と同じ速度になる。
この組み合わせでは PoCL が今の形をベクトル化していないと考えられる(生成されたコードは
見ていない。なぜこの組み合わせだけなのかは分かっていない)。

「同じ場所に値を選んで書く」形(固体節点は、書く場所にいまある値を読んで書き戻す)なら
Float64 + BGK で 1.7 倍になるが、入れていない。Metal で 3 次元が 5〜8% 遅くなることと、
固体節点が書き戻す場所を隣の流体節点が同じステップで読む(値は変わらないが、形式上はデータ競合で、
読み書きが節点間で重ならないという今の保証を崩す)ことが理由。

### そのほか

- 動く壁のある計算は、CPU では分岐が入るためベクトル化されず、静止壁の計算より遅い。
- 他のコードとの比較値は載せていない。引用するなら原典と照合してからにする。
