# 形状最適化(少数のパラメータで決まる物体)

数値と結果は notebooks/22_shape_optimization.md にあるもの。条件は Apple M2、倍精度、D2Q9、TRT。
流路は 181×51、物体の直径 12、Re = 20 で、速度流入・密度流出。
勾配の確かめ方の最小の例は scripts/shape_gradient.jl(数秒)。最適化までの例はリポジトリの
scripts/22_shape_optimization.jl(数十分)。随伴そのものの条件は references/adjoint.md。

## 形: `FourierShape`

- `FourierShape(center, radius, a)` は面積を保つ星形の2次元の形状。
  - 輪郭の半径は `r₀ (1 + Σ_k a_k cos kφ)`(`k = 2, 3, …`)。
  - `r₀ = radius / √(1 + Σa²/2)` なので、面積は係数によらず `π radius²` のまま。面積の制約が要らない。
  - `Σ|a_k| < 1` でなければ `ArgumentError`。
  - `k = 2` は縦横比、`k = 3` は前後の非対称を変える。
  - `center` は極座標の原点で、重心ではない。
- `FourierBody(center, radius)` は `p -> FourierShape(center, radius, p)` を作る(形状の族)。
- SDF のパラメータ微分は手書き(`sdf_parameter_gradient`)で、Enzyme と 3e-16 で一致する。
  - ほかの族(`p` を受けて形状を返す任意の関数)では、`sdf_with_gradient` が中心差分を使う。精度は 1e-9 程度。

## 2つの経路

`design = ShapeDesign(family, sim; grid, width = 1, αmax = 1.5)` を、物体の無い計算 `sim` から作る。
- `brinkman = 0`、`T = Float64`、CPU、`TwoGrid` にする。
- `grid` は格子の座標で、`shape` を渡す計算と同じものにする。
- `design.active` は物体を置ける節点(`sim` の流体節点)。

**経路A: SDF → 平滑な多孔度**
- 写像: `α = αmax (1 - tanh(d/ε))/2`(`ε = width`)。`inverse_permeability(design, p)` で求め、
  `set_inverse_permeability!` で入れる。
- 目的関数: `BrinkmanForce(direction; region)`(物体が受ける抵抗力の和 `Σ α ρ u`)。
  - 圧力損失(`pressure_objective`)は流路の壁の摩擦を含むので、物体の抗力の代わりにならない。
- 勾配: `design_gradient(design, p, r.brinkman_field)`。
- 滑らかにした面積は `body_area(design, p)`。厳密には一定でなく、notebooks/22 の最適化で 115.68 → 116.73 だった。

**経路B: SDF → 壁までの距離 → 補間 bounce-back**
- 計算: `Simulation(...; grid, shape = family(p))`。
- 目的関数: `wall_force_objective(sim, body, direction)` が `InterpolatedWallForce` を返す。
  - 戻ってくる分布の補間が `qw` に依存するので、`qw` についての陽な勾配も持つ。
  - `body` は物体の固体節点で、`issolid(sim) .& design.active` で作る。
- 随伴(`adjoint_gradient`、`steady_adjoint`)は、リンクごとの壁までの距離についての感度 `wall_distance_field` を返す。
- 勾配: `wall_distance_gradient(design, p, sim, r.wall_distance_field)`。陰関数の定理で `p` に連鎖する。
- 別の `p` の距離は `wall_distances(design, p, sim)` で求める。
  - 固体節点の配置が `p` の形と変われば `ArgumentError`。
  - 順方向の評価は `forward_objective(sim, obj, n; wall_distance = qw)`。
  - `wall_force_objective(...; wall_distance = qw)` も同じ `qw` で作り直す。
- `steady_adjoint` は `sim.qw` を使う。
  - 距離を変えるときは、新しい形で計算を作り直して定常まで進める。
  - 密度を与える境界につながらない流体があると `ArgumentError`(補間は質量を厳密には保存しない)。

```julia
r = adjoint_gradient(sim, wall_force_objective(sim, body, 1), 120)
g = wall_distance_gradient(design, p, sim, r.wall_distance_field)
```

## 記録(notebooks/22)

- 勾配チェック(中心差分との相対誤差):
  - 非定常: 経路A 3e-10、経路Bの `q` について 2.6e-9、`p` について 1e-8。
  - 定常: 経路A 0.6〜1.0e-6、経路B 5e-7。刻み幅を小さくすると、定常への収束の誤差で底を打つ。
- 最適化(円から、勾配降下 + Armijo、抗力が実際に減った点だけを受け入れる): どちらの経路も抗力は単調に減った。
  - 経路A: −23.5%(20 反復)。最終形は長さ 17.7、幅 8.2(円は直径 12)。
  - 経路Aの最適形を鋭い壁で評価し直すと −24.0%。
  - 経路B: −26.2%(15 反復)。
- 多孔質の物体の抗力は、同じ形の鋭い壁の約 1.5 倍(ε = 1、αmax = 1.5)。物体が実質的に太くなるため。
  形による変化率はよく合う。
- 固体節点が入れ替わるところで、抗力は 2〜3e-5 跳ぶ。これは1刻み(Δa₂ = 0.0025)ぶんの変化の 15〜25%。

## 限界

- 経路Bの勾配は、固体節点の配置を固定したもの。配置の入れ替わりの不連続は勾配に入らない。
  - 直線探索で減った点だけを受け入れて、単調な減少を保っている。
  - 壁をかすめるリンクでは `∂q/∂p` が大きくなり、勾配が跳ねることがある。
- 経路Bの最適化は、形の制約 `Σ|a_k| ≤ 0.8` に当たって止まった。上下に小さなこぶのある形で、物理的な意味は確かめていない。
- 開境界の流れは、一様な流入から始めると `steady_state!` が収束しきらない(流出の近くに2ステップ周期の成分が残る、#79)。
  - scripts/22_shape_optimization.jl では、続けた2ステップを平均して落としている。
- 既知の最適形との比較はしていない。Stokes 流れの最小抗力形状は、3次元で先端が頂角 120° の円錐に接する形
  (Pironneau 1973、原典で確認)、2次元で先端の内角が前後とも 102.5° の形(Richardson 1995、二次資料で確認)。
  出典は docs/references.md。4項の Fourier の形は尖った先を表せない。
- 物体の直径は 12 節点だけ。格子を細かくしたときの変化、3次元、GPU は試していない。
