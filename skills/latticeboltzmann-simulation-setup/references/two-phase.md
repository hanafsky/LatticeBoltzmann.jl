# 気液二相流(TwoPhase)

`TwoPhase` は、界面を運ぶ `PhaseField`(conservative Allen-Cahn)と、圧力・速度ベースの流体 LBE
(Fakhari ら, Phys. Rev. E 96, 053301 (2017))を組にした型。表面張力、重力、密度差・粘性差が流体に
効く。`Simulation` とは別の型で、`Simulation` の引数(衝突演算子、開境界、`shape` など)は使えない。
**実験的な機能**。数値の出どころは notebooks/18(scripts/18_two_phase_flow.jl)と notebooks/27
(scripts/27_two_phase_pressure_gauge.jl。圧力の基準の対策と、それによる変化)。

## 先に知っておく限界

- **圧力の基準**: 初期の `pressure` に定数を足しても、速度と `φ` は丸め誤差の範囲で変わらない
  (issue #76 の対策。既定の `pressure_coupling = :invariant` と `bulk_relaxation = :auto`)。静止した
  平らな界面(密度比 1000)で速度の差は 1e-15 以下、密度比 1000 の上昇気泡で基準を -1.5〜+2(領域の
  幅ぶんの静水圧が単位)と変えたときの時刻 3 の重心の高さの差は 1e-5 以下(notebooks/27)。
  `pressure_coupling = :force` は PR #75 までの形(論文の形)で、基準に依存する(密度比 1000 で重心の
  高さが約 10% 変わる)。比較のためだけに残してある。
  単精度では基準を流れの中の圧力の変化と同じ桁にする(`|p₀|` が変化よりずっと大きいと、圧力の差の
  引き算で桁が落ちる)。単精度の重い相の圧力は、倍精度と比べて最大の圧力の 1% 程度の丸め誤差を持つ。
- **体積粘性の副作用**: 両相の密度が違うと、既定で応力のトレースを緩和率 1 で緩和する
  (`bulk_relaxation = :auto` → 1。基準によらない扱いの安定性に要る)。これは粘性が小さく流れが速いと
  発散しやすくする。壁の間の Poiseuille 流れ(一様な粘性、放物線の速度から開始)で走った最大流速の上限は、`:regularized` で動粘性係数 0.002 なら
  0.15、0.001 なら 0.1、0.0003 なら 0.05。**`:trt` は大きく悪くなり**、0.002 以下では 0.02 でも発散、
  0.01 で 0.05(体積粘性なしならどれも 0.2 まで走る)。両相の密度が同じなら体積粘性は入らない。
- **初期の圧力**: 重力があるときは静水圧を `pressure` に渡す(既定のゼロのままだと動き出しに音波が
  出る)。基準(どこをゼロにするか)は自由。
- **発散した条件**: 密度比 1000 の上昇気泡(気泡の直径 32 格子)では、PR #75 の形で発散した
  `collision = :bgk`、`M = 0.002`、`W = 3`、液体の動粘性係数 0.0005 / 0.00016 が、既定の形では
  走った(notebooks/27)。PR #75 の形での記録(notebooks/18、既定の形では測り直していない): 一様流に
  乗せた液滴で、`:bgk` は両相の動粘性係数 0.01 が発散し、両相 0.001 は発散しないが速度が壊れた。
- **Laplace 則の圧力差が小さく出る**: `W = 4` で密度比 1 は約 -7%、10 は -2〜-3%、1000 は -0.5〜-2%(既定の形。PR #75 の形では -1〜-3%)。
  密度比 1 では `W` を 5 / 6 / 8 にすると -4.6 / -3.1 / -1.2%。
- **`interpolation = :dynamic`(既定)は、界面に沿うせん断の流れで1次収束**。層状の二相 Poiseuille
  (流路幅 64、粘性係数の比 100)の誤差は `:dynamic` で 0.33、`:harmonic` で 0.025。
- **3次元の動く界面は検証していない**(3次元は静止した液滴と、CPU と Metal の一致だけ)。
- **接触角は 90° だけ**(中立濡れ)。運動量は保存形ではない(`φ` の総量は保存する)。
- 上昇気泡(Hysing ら 2009)の参照値は原典の表で確認した(docs/references.md)。既定の形の重心の高さ(t = 3)は、
  ケース1 が N = 160 で 1.0762、N = 320 で 1.0783(参照 1.0799〜1.0817)、ケース2 が N = 160 で 1.1055、
  N = 320 で 1.1163(参照 1.1249〜1.1380)で、どちらも参照の範囲のわずかに下(notebooks/27)。
  PR #75 の形(`pressure_coupling = :force`)はケース1 が N = 160 で 0.7% 以内、ケース2 が N = 320 で 1.123
  だったが、ケース2 は圧力の基準で 10% 動く(notebooks/18)。
  Rayleigh-Taylor は文献の値が図だけなので、数値では比べていない(notebooks/18)。

## 作り方

`φ = 1` が1つ目の相、`φ = 0` が2つ目の相。`density` と `viscosity`(動粘性係数)は
(1つ目, 2つ目)の順。

```julia
N, W = 64, 4
tp = TwoPhase(D2Q9(), (N, N); density = (10, 1), viscosity = (0.1, 0.1),
              surface_tension = 1e-3, width = W, mobility = 0.02, T = Float64,
              phase = (i, j) -> interface_profile(16 - hypot(i - 32.5, j - 32.5), W))
step!(tp, 6000)              # 界面と流体が一緒に進む
p = pressure(tp)             # 圧力。scalar(tp) が φ、velocity(tp)、density(tp)
jump = p[32, 32] - p[1, 1]   # ≈ σ/R(R = 16)。W = 4 では数%小さい
```

- 格子は `D2Q9()`、`D3Q19()`、`D3Q27()`。界面の初期値は `interface_profile` で tanh 形にする。
- `solid` で固体節点(halfway bounce-back、滑りなし)。領域の端は周期。
- `gravity = (0, -g)` は体積力 `ρ g`。`force` は密度によらない一様な体積力(圧力勾配で駆動する流れ)。
- `pressure` は初期の圧力(数、配列、添字を受ける関数)。重力があるときは静水圧を入れる(上の限界)。
- `velocity` は初期速度。`backend`、`T` は `Simulation` と同じ(既定は Float32)。
- `surface_tension(tp)`、`mobility(tp)`、`interface_width(tp)` で設定値を読める。`tp.phase` は中の
  `PhaseField`(読むだけにする。`step!(tp.phase)` で界面だけを進めない)。

例: scripts/two_phase_droplet.jl。

## 設定の指針

- 界面幅 `W = 4`〜`5`、移動度 `M = 0.02`〜`0.1`。
- 流速 `|u| ≲ 0.1`。重力のある流れは代表速度 √(g L) を 0.005〜0.04 にする。密度が違い粘性が
  小さい(0.002 以下)なら、流速は 0.05 程度までにする(上の「体積粘性の副作用」)。
- 動粘性係数は両相とも 0.002 程度まで。
- 表面張力は 1e-4〜1e-2 を確かめてある。静止した液滴に残る流れ(spurious current)は、粘性係数 ×
  流速 ÷ 表面張力の形で 2e-4(密度比 1)〜8e-4(密度比 1000)。
- `collision` は既定の `:regularized`。`:trt` は密度が違う速い流れで発散しやすい(上の限界)。
- `interpolation`(界面の中の粘性の決め方)は既定の `:dynamic`。界面に沿うせん断が主な定常の流れ
  (層状の流れ)だけ `:harmonic`。`:harmonic` は動く界面で速度の誤差が大きい(密度比 1000 の並進で
  流速の 6e-3 倍。`:dynamic` は 1e-5 倍以下)。
- 密度比は 1〜1000 を確かめてある。単精度でも走る。
- 速さは単相の `Simulation` の 1/5 前後(notebooks/18)。既定の形は PR #75 の形より、Metal で D2Q9 が
  約 1 割、D3Q19 が約 35% 遅い(notebooks/27。隣の圧力も読むため)。

## 対応していない組み合わせ

どれも構築時に `ArgumentError`: 開境界(`velocity_bc` / `density_bc`)、補間 bounce-back
(`shape`、`interpolated`)、動く壁(`wall_velocity`)、`EsotericPull()`、スポンジ層(`sponge`)、
`D2Q5()` / `D3Q7()`。`Simulation` の衝突演算子(`TRT(ν = …)` など)や乱流モデルも渡せない
(`collision` は `:regularized`、`:trt`、`:bgk` の記号)。
MPI での分割(`DistributedSimulation`)は `Simulation` を分けるもので、`TwoPhase` は分割できない。
