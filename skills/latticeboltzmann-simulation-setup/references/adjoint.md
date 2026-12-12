# 離散随伴(勾配、感度解析)

目的関数の、初期状態・一様な外力・緩和率(動粘性係数)・節点ごとの逆透過率(`brinkman`)についての
勾配を離散随伴で求める。これを使うトポロジー最適化は references/topology.md。

## 使える条件

CPU の `Array`、`streaming = TwoGrid()`、静止壁、周期境界、開境界(`velocity_bc` / `density_bc`)、
`brinkman`、補間 bounce-back(`shape`)。`sponge` と乱流モデルは不可。動く壁・`EsotericPull`・GPU もすべて
`ArgumentError`。補間 bounce-back では、リンクごとの壁までの距離 `qw` についての感度 `wall_distance_field` も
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
- `Regularized`、`RecursiveRegularized`、`CentralMoment`、`Cumulant`: `EnzymeVJP()` が既定で、
  `using Enzyme`(パッケージ拡張 LatticeBoltzmannEnzymeExt)が要る。読み込んでいないと
  `ArgumentError`。Enzyme は LatticeBoltzmann の依存ではないので、利用者の環境に入れてもらう。

## 関数

| 関数 | 用途 |
|---|---|
| `adjoint_gradient(sim, obj, nsteps; time = :final)` | 非定常。`nsteps` 後(`:mean` なら平均)の目的関数と勾配 |
| `steady_adjoint(sim, obj; tol = 1e-10, initial)` | 定常。`sim` を定常状態まで進めてから呼ぶ。`initial` に前回の `adjoint` を渡すと反復が減る |
| `forward_objective(sim, obj, nsteps; force, collision, initial, brinkman)` | 差し替えて順方向に評価(差分の確認用) |
| `steady_state!(sim; tol = 1e-10)` | 定常状態まで進める(`steady_adjoint` の前に) |
| `objective_value(sim, obj)` | 現在の状態での値 |
| `gradient_check(J, θ, g)` | 勾配 `g` を中心差分と比べる。`minimum(c.relative_error)` を見る |

目的関数: `KineticEnergy(; region)`、`FlowRate(direction; region)`、`LinearObjective(weights)`、
`wall_force_objective(sim, body, direction)`(物体にかかる力の成分)、`pressure_objective(sim, region)`
(`region` の流体節点の平均圧力。流入のすぐ内側の列を選べば、流出を基準にした圧力損失)、
`BrinkmanDissipation(; region)`(多孔質の抵抗による散逸)。

戻り値(NamedTuple)の主なフィールド: `value`、`force`(一様な外力)、`viscosity`(`ν`。TRT は `Λ` 固定)、
`relaxation`(`relaxation_rates(op)` の並び)、`force_field`・`relaxation_field`(節点ごと)、
`brinkman_field`(節点ごとの逆透過率についての勾配。`brinkman` の無い計算では長さ0)、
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
