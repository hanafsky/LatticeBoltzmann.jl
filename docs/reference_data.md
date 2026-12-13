# 参照データの形式(issue #54)

学習型の衝突演算子(#55)と、その比較(#56)が使う、強制 Kolmogorov 流れの粗視化した参照データの仕様。
データはリポジトリに入れない(`.gitignore` の `/data/`)。テスト用のごく小さな例だけを
`test/data/kolmogorov_tiny.{bin,json}` に置いている。読み書き・粗視化・評価指標の関数は
`src/reference.jl`(`read_fields`、`coarse_grain`、`vorticity_correlation`、`energy_spectrum` など)。

生成と解析のスクリプトは `scripts/36_reference_data.jl`、結果と選択の根拠はノート
`notebooks/36_reference_data.md`。強制 Kolmogorov 流れの外力 `sin(k y) x̂` は場所ごとの外力の配列
(`Simulation(...; force = kolmogorov_force(...))`)で、線形の摩擦 `-γ ρ u` は Brinkman 多孔度
(`brinkman = γ`、一様な数)で与える。Brinkman は `Smagorinsky` と併用できる(`WALE` とは不可)。

## 再生成

```julia
# リポジトリのルートで、scripts 環境の Julia から
include("scripts/36_reference_data.jl")
```

- 出力先: `data/kolmogorov/`(環境変数 `LBM_REFERENCE_DIR` で変えられる)
- 所要時間: Apple M2 の GPU(Metal、単精度で約 1.2 GLUPS)で合計約 65 分。データセットが約 45 分
  (軌道1本が約 2.5 分、Re = 2000 の 2048² が約 13 分)、解析(収束・双子の計算・初期層・ベースライン)が
  約 20 分。内訳はノートの「計測」
- ディスク: データセットが 213 MB(軌道1本 16 MB × 12 本と汎化の3本)、解析のキャッシュ(`cache/`)が 180 MB
- 既にあるファイルは作り直さない。作り直すときは出力先のファイルを消す
- 乱数は自前の SplitMix64(`random_velocity_field`)なので、初期場は Julia の版によらず同じ。GPU の
  計算は決定的(原子操作を使っていない)だが、別の GPU や CPU では丸め誤差の範囲で値が変わり、
  カオス的な流れなので物理時間 20〜25 で軌道は別物になる(ノートの3節)

## ファイルの並び

```
data/kolmogorov/
  index.json                 分割と軌道の一覧
  train/seed001.{bin,json}   … seed008
  val/seed009, seed010
  test/seed011, seed012
  gen_re500/seed021          汎化: Re = 500
  gen_re2000/seed022         汎化: Re = 2000(参照は 2048²、記録は物理時間 5)
  gen_shear/thin_shear       汎化: 二重周期せん断層(外力・摩擦なし)
  cache/                     解析の途中結果(Julia の Serialization。データセットではない)
```

## 1本の軌道: `<name>.bin` と `<name>.json`

`write_fields` / `read_fields` で読み書きする。Julia 以外からも読めるように、形式は次のとおり。

- `.bin`: Float32、リトルエンディアン、列優先(Fortran・Julia の並び。最初の添字がいちばん速く変わる)の
  生のバイト列。ヘッダは無い。大きさは `4 × prod(shape)` バイト
- `.json`: メタデータ。必ずあるキー:

| キー | 意味 |
|---|---|
| `format` | `"LatticeBoltzmann.jl fields v1"` |
| `dtype`, `byte_order`, `order` | `"float32"`, `"little"`, `"column-major"` |
| `shape` | `[64, 64, 3, nsnapshots]`(`[x, y, 場, 時刻]`) |
| `data_file` | 対応する `.bin` のファイル名 |

データセットの軌道が持つキー:

| キー | 意味 |
|---|---|
| `fields` | `["rho", "ux", "uy"]`: 3番目の添字の並び。**粗い格子の格子単位**(密度、格子の速度) |
| `split`, `name`, `seed` | 分割、名前、初期場の乱数の種 |
| `flow` | 流れの種類 |
| `Re`, `viscosity_physical` | Reynolds 数と物理の単位の動粘性係数(Kolmogorov 流れは `ν = 1/Re`) |
| `U` | 物理の速度 1 に当たる格子の速度(0.02)。物理の速度 = 格子の速度 / `U` |
| `domain_length` | 領域の長さ `2π`(物理の単位) |
| `forcing_wavenumber`, `forcing_amplitude_physical`, `drag_physical` | 力 `sin(k y) x̂ - drag u` |
| `coarse` | 粗い格子の `N`(64)、`nu`、`tau`、`force_amplitude`、`friction`(格子単位。`brinkman` に渡す一様な α)、`dt_physical` |
| `reference` | 参照の格子 `N`、衝突演算子(Cumulant)、精度、`nu`、`tau`、助走の格子と時間、捨てた時間 |
| `coarse_graining` | 空間(ブロック平均)、倍率 `r`、時間の対応、位置の約束 |
| `snapshot_every_coarse_steps` | スナップショットの間隔(粗い格子のステップ数。16) |
| `snapshot_dt_physical` | スナップショットの間隔(物理時間) |
| `nsnapshots` | スナップショットの数(最初の状態を含む) |
| `initial_distribution` | 粗い格子の分布の作り方(下) |

`index.json` は `trajectories`(`split`、`name`、`prefix`)の一覧を持つ。

## 粗視化の約束

- **位置**: `N` 節点の格子の節点 `j` は `x_j = (j - 1/2) L / N`(セル中心)。細かい格子の `r × r` 節点の
  ブロックの中心が粗い格子の節点に一致する。外力 `sin(k y_j)` もこの位置で評価する(`kolmogorov_force`)
- **空間**: ブロック平均。密度は平均、速度は運動量の平均を密度の平均で割る(`coarse_grain`)。質量と
  運動量は粗視化の前後で、全体でもブロックごとにも保たれる
- **時間**: 音響スケーリング。`U` が格子によらず同じなので Mach 数も同じで、粗い格子の1ステップは
  細かい格子の `r` ステップ。スナップショット `k`(1始まり)は、記録の始めから粗い格子で
  `(k - 1) × 16` ステップ後の状態
- **格子単位への換算**(格子 `N`、`Δx = 2π/N`): 1 ステップ = 物理時間 `U Δx`、`ν_lb = ν U / Δx`、
  力の振幅 `U² Δx`、摩擦の係数 `drag × U Δx`

## 粗い格子の計算の始め方

スナップショットの `(ρ, u)` から、平衡分布と Chapman-Enskog の非平衡部分(`u` の中心差分)で分布を作る。
平衡分布だけ・スペクトルの打ち切り・細かい格子の分布のブロック平均と比べて、初期層がいちばん小さかった
方法(速度の相対誤差が 1 ステップ後に 9.9e-3、平衡分布だけでは 3.0e-2)。細かい格子の応力を粗視化して
非平衡部分を作るとさらに小さい(5.3e-3)が、その応力はデータセットに入れていない。


```julia
using LatticeBoltzmann
data, meta = read_fields("data/kolmogorov/test/seed011")
c = meta["coarse"]
n = c["N"]
ρ, u = Float64.(data[:, :, 1, 1]), Float64.(data[:, :, 2:3, 1])
sim = Simulation(D2Q9(), (n, n); collision = Cumulant(ν = c["nu"]),
                 force = kolmogorov_force(n; k = meta["forcing_wavenumber"], amplitude = c["force_amplitude"]),
                 brinkman = c["friction"], density = ρ, velocity = (i, j) -> (u[i, j, 1], u[i, j, 2]))
step!(sim, meta["snapshot_every_coarse_steps"])
vorticity_correlation(vorticity(velocity(sim)), vorticity(Float64.(data[:, :, 2:3, 2])))
```

せん断層(`gen_shear`)には外力も摩擦もない(`force_amplitude = 0`、`friction = 0`)。外力なしで `brinkman` も渡さない。
