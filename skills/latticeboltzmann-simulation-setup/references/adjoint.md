# 離散随伴(勾配、感度解析)

目的関数の、初期状態・一様な外力・緩和率(動粘性係数)についての勾配を離散随伴で求める。
形状最適化そのものは未実装で、これはその土台。

## 使える条件

CPU の `Array`、`streaming = TwoGrid()`、静止壁と周期境界、`sponge` なし、乱流モデルなし。
開境界・`shape`・動く壁・`EsotericPull`・GPU はすべて `ArgumentError`。

衝突演算子の VJP(衝突のヤコビアンの転置):

- `BGK`、`TRT`: 既定の `AnalyticVJP()`(手書き)。追加の依存なし。
- `Regularized`、`RecursiveRegularized`、`CentralMoment`、`Cumulant`: `EnzymeVJP()` が既定で、
  `using Enzyme`(パッケージ拡張 LatticeBoltzmannEnzymeExt)が要る。読み込んでいないと
  `ArgumentError`。Enzyme は LatticeBoltzmann の依存ではないので、利用者の環境に入れてもらう。

## 関数

| 関数 | 用途 |
|---|---|
| `adjoint_gradient(sim, obj, nsteps; time = :final)` | 非定常。`nsteps` 後(`:mean` なら平均)の目的関数と勾配 |
| `steady_adjoint(sim, obj; tol = 1e-10)` | 定常。`sim` を定常状態まで進めてから呼ぶ |
| `forward_objective(sim, obj, nsteps; force, collision, initial)` | 差し替えて順方向に評価(差分の確認用) |
| `objective_value(sim, obj)` | 現在の状態での値 |
| `gradient_check(J, θ, g)` | 勾配 `g` を中心差分と比べる。`minimum(c.relative_error)` を見る |

目的関数: `KineticEnergy(; region)`、`FlowRate(direction; region)`、`LinearObjective(weights)`、
`wall_force_objective(sim, body, direction)`(物体にかかる力の成分)。

戻り値(NamedTuple)の主なフィールド: `value`、`force`(一様な外力)、`viscosity`(`ν`。TRT は `Λ` 固定)、
`relaxation`(`relaxation_rates(op)` の並び)、`force_field`・`relaxation_field`(節点ごと)、
`initial`(`adjoint_gradient` だけ)。`steady_adjoint` はさらに `adjoint`(随伴変数 λ)、`converged`、`iterations`、
`residual`、`forward_residual`(定常からのずれ。勾配の誤差の目安)。

## 手順

1. 小さな寸法・`T = Float64` で組む。
2. 勾配を求め、`gradient_check` で差分と比べる。正しい勾配なら刻み幅を振ると誤差が底を打つ。
3. `steady_adjoint` では `converged` と `forward_residual` を確かめる。壁の無い周期領域のように
   運動量も保存する場合は扱えない。

例: scripts/adjoint_gradient.jl(TRT、非定常と定常、差分との比較)。

## 記録(notebooks/17、Apple M2、倍精度)

- 16×12 の障害物つき流路、40ステップで、6つの演算子すべての勾配が中心差分と相対誤差 1e-9 以下。
- 随伴の1ステップは、手書き VJP で順方向の約3〜7倍。Enzyme の VJP は D2Q9 で約10倍、D3Q19 で約35〜50倍。
- `adjoint_gradient` は順方向の状態を全ステップ保存する(メモリは `(nsteps + 1) ×` 分布の配列)。
  チェックポイントは未実装なので、長い非定常には向かない。
