# 離散随伴(勾配、感度解析)

目的関数の、初期状態・一様な外力・緩和率(動粘性係数)・節点ごとの逆透過率(`brinkman`)・衝突演算子の
スカラー(`TRT` の `Λ`、`Smagorinsky` 定数 `C`)についての勾配を離散随伴で求める。これを使うトポロジー
最適化は references/topology.md、観測した速度場からのパラメータの同定は下の「パラメータの同定」。

## 使える条件

CPU の `Array`、`streaming = TwoGrid()`、静止壁、周期境界、開境界(`velocity_bc` / `density_bc`)、
`brinkman`、補間 bounce-back(`shape`)、`Smagorinsky`。`sponge` と `WALE`(隣の節点の速度を読む)は不可。
動く壁・`EsotericPull`・GPU もすべて `ArgumentError`(GPU は `sim.f isa Array` の検査で止まる。GPU での随伴は
試していない)。補間 bounce-back では、リンクごとの壁までの距離 `qw` についての感度 `wall_distance_field` も
返す(物体の力は `wall_force_objective` が `InterpolatedWallForce` を返す。形状のパラメータへの連鎖は
references/shape-optimization.md)。補間 bounce-back の `steady_adjoint` は、
密度を与える境界につながらない流体があると `ArgumentError`(補間は質量を厳密には保存しない)。

開境界のある計算の注意:

- 与えた速度と密度についての勾配は求めない。
- 外力は掛けられないので、`force` を差し替えて評価すると `ArgumentError`。戻り値の `force` と
  `force_field` は「開境界でない流体節点に力を足したら」という仮の感度で、差分で確かめられるのは
  `relaxation`、`viscosity`、`brinkman_field`。
- `steady_adjoint` は、速度を与える境界にしかつながらない(密度を与える境界につながらない)流体領域を
  扱えない(密度の基準が決まらないので `ArgumentError`)。流出は `density_bc` にする。

衝突演算子の VJP(衝突のヤコビアンの転置):

- `BGK`、`TRT`: 既定の `AnalyticVJP()`(手書き)。追加の依存なし。多孔質の節点と開境界の節点の
  手書きの VJP もある(Enzyme 版と 1e-15 台で一致。notebooks/20)。
- `Regularized`、`RecursiveRegularized`、`CentralMoment`、`Cumulant`、`Smagorinsky`(中の演算子が BGK・TRT
  でも): `EnzymeVJP()` が既定で、
  `using Enzyme`(パッケージ拡張 LatticeBoltzmannEnzymeExt)が要る。読み込んでいないと
  `ArgumentError`。Enzyme は LatticeBoltzmann の依存ではないので、利用者の環境に入れてもらう。

## 関数

| 関数 | 用途 |
|---|---|
| `adjoint_gradient(sim, obj, nsteps; time = :final, checkpoints = :all)` | 非定常。`nsteps` 後(`:mean` なら平均)の目的関数と勾配。`checkpoints` は下の「メモリ」 |
| `steady_adjoint(sim, obj; tol = 1e-10, initial)` | 定常。`sim` を定常状態まで進めてから呼ぶ。`initial` に前回の `adjoint` を渡すと反復が減る |
| `forward_objective(sim, obj, nsteps; force, collision, initial, brinkman)` | 差し替えて順方向に評価(差分の確認用) |
| `steady_state!(sim; tol = 1e-10)` | 定常状態まで進める(`steady_adjoint` の前に) |
| `objective_value(sim, obj)` | 現在の状態での値 |
| `gradient_check(J, θ, g)` | 勾配 `g` を中心差分と比べる。`minimum(c.relative_error)` を見る |

目的関数: `KineticEnergy(; region)`、`FlowRate(direction; region)`、`LinearObjective(weights)`、
`wall_force_objective(sim, body, direction)`(物体にかかる力の成分)、`pressure_objective(sim, region)`
(`region` の流体節点の平均圧力。流入のすぐ内側の列を選べば、流出を基準にした圧力損失)、
`BrinkmanDissipation(; region)`(多孔質の抵抗による散逸)、`VelocityMisfit(target; region)`(観測した速度場
`target`(`velocity(sim)` と同じ形)との2乗誤差 `Σ|u - target|²/2`。`brinkman` とも併用できる(速度は `velocity(sim)` と同じく補正する)。複数の時刻の観測は
`VelocityMisfit(targets, times)`(`targets[k]` が `times[k]` ステップ後の速度場。`time = :mean` とは併用不可、
`objective_value`・`steady_adjoint` には使えない))。

戻り値(NamedTuple)の主なフィールド: `value`、`force`(一様な外力)、`viscosity`(`ν`。TRT は `Λ` 固定、
`Smagorinsky` は `C` 固定)、`relaxation`(`relaxation_rates(op)` の並び。`Smagorinsky` では末尾が `C`)、`force_field`・`relaxation_field`(節点ごと)、
`brinkman_field`(節点ごとの逆透過率についての勾配。`brinkman` の無い計算では長さ0)、
`initial`(`adjoint_gradient` だけ)。`steady_adjoint` はさらに `adjoint`(随伴変数 λ)、`converged`、`iterations`、
`residual`、`forward_residual`(定常からのずれ。勾配の誤差の目安)。

衝突演算子のスカラーについての勾配は `relaxation` から換算する(`op` は `collision` に渡した演算子):

| スカラー | 演算子 | 勾配 |
|---|---|---|
| `ν` | `BGK`・`TRT`(`Λ` 固定)・`Smagorinsky`(`C` 固定)ほか | `r.viscosity`(= `viscosity_gradient(op, r.relaxation)`) |
| `Λ`(`ν` 固定) | `TRT`、`Smagorinsky(TRT)` | `magic_parameter_gradient(op, r.relaxation)` |
| `C` | `Smagorinsky` | `smagorinsky_gradient(op, r.relaxation)` |

## メモリ(checkpointing)

`adjoint_gradient` は逆向きに進むのに順方向の状態 `f⁰ … f^N` を使う。持ち方は `checkpoints` で選ぶ。状態1つは
`格子点数 × Q × 8` バイト(倍精度)。

| `checkpoints` | 同時に持つ状態 | 順方向のステップ数 |
|---|---|---|
| `:all`(既定) | `N + 1` 個 | `N` |
| 整数 `k` | `⌈N/k⌉ + k` 個程度 | `2N - ⌈N/k⌉` |
| `:auto` | `2√N` 個程度(`k = round(√N)`) | 約 `2N` |
| `BinomialCheckpoints(s)` | `s + 2` 個以下 | `binomial(s + t, s) ≥ N` となる最小の `t` について約 `t N` |

- 順方向は決定的なので、どの持ち方でも結果は全保存とビット単位で同じ(テストで `==` を確かめている)。
- 実際に持った量は戻り値の `checkpointing`(`stored_states`、`stored_bytes`、`forward_steps`、
  `recomputed_steps`)で分かる。
- 目安: 2D 256² × 1000 ステップで全保存 4.7 GB。3D 128³ × 100 ステップは全保存 32 GB で、`:auto` なら
  20 個 = 6.4 GB。`k ≥ N` は全保存と同じメモリで計算し直しが増えるだけ。
- `steady_adjoint` は履歴を持たないので関係しない。

## 手順

1. 小さな寸法・`T = Float64` で組む。
2. 勾配を求め、`gradient_check` で差分と比べる。正しい勾配なら刻み幅を振ると誤差が底を打つ。
3. `steady_adjoint` では `converged` と `forward_residual` を確かめる。壁の無い周期領域のように
   運動量も保存する場合は扱えない。

例: scripts/adjoint_gradient.jl(TRT、非定常と定常、差分との比較)。

## パラメータの同定

観測した速度場から、衝突演算子のスカラー1個を勾配法で同定する(notebooks/24)。

```julia
sim = Simulation(D2Q9(), dims; collision = BGK(ν = ν0), T = Float64, velocity = u0,
                 nonequilibrium = false)            # 初期分布をパラメータによらないものにする
obj = VelocityMisfit(u_obs)                         # N ステップ後の観測
op = Smagorinsky(BGK(ν = ν0); C = c)
r = adjoint_gradient(sim, obj, N; collision = op)   # 初期状態を固定した勾配
dJdC = smagorinsky_gradient(op, r.relaxation)
J(c) = forward_objective(sim, obj, N; collision = Smagorinsky(BGK(ν = ν0); C = c))  # 差分での確認
```

- 勾配は初期状態 `f⁰` を固定したもの。`nonequilibrium = true`(既定)の `Simulation` は粘性から初期分布の
  非平衡部分を作るので、真値の `Simulation` を別に作って観測を取ると、同じ `f⁰` から出発した計算では
  観測に届かない。`nonequilibrium = false` にして同じ初期場から観測を作る(scripts/24 の `final_velocity` は、
  演算子を差し替えて同じ `f⁰` から進めた終端の速度場を返す)。
- 正のスカラーは `log x` を動かす。Adam は `β₁ = 0.5`、`β₂ = 0.9`、歩幅 `0.1 × 0.97^(k-1)` で、Taylor-Green 渦の
  `ν` と double shear layer の `C` が 100 回で丸め誤差の水準まで戻った。既定の `β₁ = 0.9`、`β₂ = 0.999` では
  最適値のまわりで振動するか、行き過ぎたあと停滞して、真値から数%ずれたまま止まった。
- `C` の感度は渦粘性と分子粘性の比で決まる。`ν_t/ν` が 0.01〜0.1 の条件では観測がほとんど `C` に依存しない
  ので、先に `C` を 10% 変えたときの速度場の変化を測る。
- `Smagorinsky` の随伴は `adjoint_gradient`(非定常)で、周期・壁・開境界・補間 bounce-back のある計算の `C` の
  勾配を差分で確かめてある。`steady_adjoint` との組み合わせは未確認。
- 展開を長くすると(double shear layer の 3200 ステップ)勾配は正しいままだが、目的関数に局所的な極小が
  現れ、真値の2倍から始めた同定が別の極小に落ちた。

## 記録(notebooks/17、Apple M2、倍精度)

- 16×12 の障害物つき流路、40ステップで、6つの演算子すべての勾配が中心差分と相対誤差 1e-9 以下。
- 随伴の1ステップは、手書き VJP で順方向の約3〜7倍。Enzyme の VJP は D2Q9 で約10倍、D3Q19 で約35〜50倍。
- `adjoint_gradient` は既定で順方向の状態を全ステップ保存する(メモリは `(nsteps + 1) ×` 分布の配列。
  2D 64² × 1000 ステップで 282 MB。notebooks/24)。長い非定常や 3D では `checkpoints = :auto` か
  `BinomialCheckpoints(s)`(上の「メモリ」、notebooks/26)。
- notebooks/24: 10〜100 ステップの展開を通した勾配が中心差分と相対誤差 1e-8 以下(多くは 1e-10 前後)。
  2D(D2Q9)で `ν`(BGK・TRT・Smagorinsky(BGK))、`Λ`(TRT)、`C`(Smagorinsky(BGK)・Smagorinsky(TRT))、
  3D(D3Q19、10・30 ステップ)で `ν`(BGK)と `C`(Smagorinsky(BGK))。再同定は `ν`(BGK)と `C`(Smagorinsky(BGK))。随伴1回は順方向の 5.5〜10 倍(Smagorinsky の
  Enzyme 版で約9倍)。
