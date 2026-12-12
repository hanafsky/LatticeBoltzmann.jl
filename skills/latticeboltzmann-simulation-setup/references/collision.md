# 衝突演算子と乱流モデルの選び方

数値の出どころはリポジトリの `notebooks/`(`scripts/` の実行結果)。どれも Apple M2 での
限られた条件の記録で、「発散しなかった」は「解が正しい」とは別。

## 判断の順序

1. 層流、壁のある流れ(`τ` が 1/2 に近くない計算): `TRT(ν = …)`(既定の `Λ = 3/16`)。halfway の壁が
   緩和時間によらず半格子の位置に来るのは TRT だけ(notebooks/11)。
2. `τ` が 1/2 に近い周期領域・乱流(低粘性): D2Q9 / D3Q27 なら `Cumulant`、D3Q19 なら
   `RecursiveRegularized`。下の「安定性の記録」の条件で走り切っている。
3. それでも格子で解像できない高 Re: 2 の演算子を `Smagorinsky(op)` か `WALE(op)` で包む。
   乱流モデルを安定化だけの目的で使わない(下の記録: `WALE(TRT)` は止められなかった)。
4. 開境界がある: 演算子の選択より、境界での格子 Reynolds 数 `U/ν` が効く
   (references/boundaries.md の限界の表)。

## 演算子ごとの性質

| 演算子 | 格子 | 精度(notebooks/11、15) | 備考 |
|---|---|---|---|
| `BGK(ν = …)` | すべて | 壁の位置が `τ` で変わる(誤差は格子幅の2乗で減る) | 基準 |
| `TRT(ν = …, Λ = 3/16)` | すべて | 壁の位置が `τ` によらない | `Λ` は magic parameter |
| `Regularized(ν = …)` | すべて | `τ = 7/8` で Poiseuille を丸め誤差まで再現。それ以外は BGK 程度 | |
| `RecursiveRegularized(ν = …)` | すべて | Regularized と同程度 | CPU で BGK の約 0.7〜0.8 倍の速さ(benchmark/README.md) |
| `CentralMoment(ν = …, ωb = 1, ωh = 1)` | D2Q9, D3Q27 | 一様流 `U = 0.1` を重ねると実効粘性が 2.2% 下がる(BGK は 1.5%) | 散逸が大きい |
| `Cumulant(ν = …, ωb = 1, ωh = 1)` | D2Q9, D3Q27 | 同じ条件で 0.07%(Galilei 不変性の補正) | |

`ωb`(体積粘性)と `ωh`(3次以上)は 0 より大きく 2 より小さい。既定の 1 から変えた記録はない。

## 安定性の記録

double shear layer(周期、Re = 30000、U = 0.04 と 0.1、N = 64・128・256 の6条件。notebooks/11、15):

- BGK: N = 64、128 で発散(N = 256 は走り切る)
- TRT(Λ = 3/16): 6条件すべてで発散
- `Regularized`: U = 0.04 はすべて走り切る。U = 0.1 の N = 128、256 で発散
- `RecursiveRegularized`、`CentralMoment`、`Cumulant`: 6条件すべて走り切る

3次元 Taylor-Green 渦(Re = 1600、D3Q27、τ ≈ 0.5005〜0.501、N = 32・64。notebooks/15):

- BGK、TRT は途中で発散。`Regularized`、`RecursiveRegularized`、`CentralMoment`、`Cumulant` は走り切る
- `CentralMoment` だけ散逸が大きい(N = 64、`t = 10 L/U` の運動エネルギーが初期の 45%、ほかは 54〜55%)

開境界のある円柱(notebooks/11): 衝突演算子を替えても発散は直らなかった。原因は開境界
(references/boundaries.md)。

## 乱流モデル

`Smagorinsky(op; C = 0.1)` と `WALE(op; C = 0.325)`。`op` は6つの演算子のどれでもよい。
重ねられない(`Smagorinsky(WALE(op))` は `ArgumentError`)。`viscosity(sim.collision)` は分子粘性で、
節点ごとの渦粘性は `eddy_viscosity(sim)`。

| | Smagorinsky | WALE |
|---|---|---|
| 渦粘性の求め方 | 節点の非平衡応力(隣を読まない) | 隣の節点の速度の差分 |
| 層流のせん断流 | 渦粘性がゼロにならず、放物線からずれる | 渦粘性はゼロ(丸め誤差) |
| コスト | モデルなしより CPU で1〜4割、Metal の D2Q9・D3Q19 で2割以内遅い(notebooks/19)。Metal の D3Q27 の `CentralMoment`・`Cumulant` では2〜5割遅い(benchmark/README.md) | モデルなしの 0.3〜0.7 倍 |
| 併用 | どの streaming・バックエンドでも。sponge・force・開境界・shape と併用可 | `TwoGrid`・`EsotericPull`、CPU・GPU。sponge・force・開境界・shape・動く壁と併用可 |

記録(notebooks/19):

- double shear layer で BGK が発散する条件(N = 64、128)では、`Smagorinsky(BGK)` も `WALE(BGK)` も走り切る。
- `Smagorinsky(TRT)` は走り切るが渦度の最大値が他の2〜3倍で、解として信用できない。
- `WALE(TRT)` は6条件すべてで発散(せん断層では渦粘性をほとんど出さない)。
- `CentralMoment` に乱流モデルを重ねると散逸が二重になるので勧めない(この組み合わせは未実行)。
- 定数は `C = 0.1`(Smagorinsky)と `C = 0.325`(WALE)の1点しか試していない。壁ぎわの減衰関数は無い。
