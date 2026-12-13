---
name: latticeboltzmann-simulation-setup
description: LatticeBoltzmann.jl で計算を組むときの選択と制約。格子(D2Q9 / D3Q19 / D3Q27 / D2Q5 / D3Q7)、衝突演算子(BGK / TRT / Regularized / Cumulant など、Smagorinsky / WALE)、streaming、壁と形状(shape、STL、build123d の read_geometry)、開境界(velocity_bc / density_bc、sponge_layer)、wall_force、ScalarField(scalar boundary conditions wall_value / wall_flux / inflow / outflow, source term set_source!)、PhaseField、気液二相流(TwoPhase、表面張力、密度比、two-phase flow)、随伴(adjoint_gradient / steady_adjoint、粘性・Smagorinsky 定数の同定 VelocityMisfit)、per-node force (set_force!, buoyancy)、電位(PoissonSolver、NernstPlanckPoisson)、Brinkman 多孔度(brinkman)とトポロジー最適化(TopologyDesign / topology_optimize!)、形状最適化(FourierShape / ShapeDesign / wall_distance_gradient)、MPI での分割実行(DistributedSimulation、mpiexec、LocalExchange)、併用できない組み合わせ、coarse-graining of high-resolution reference data (coarse_grain, energy_spectrum, vorticity_correlation, read_fields)。Use when choosing lattice, collision operator, boundaries or coupled fields for a LatticeBoltzmann.jl Simulation, or splitting it across MPI ranks.
metadata:
  compat: "LatticeBoltzmann 0.2"
---

# LatticeBoltzmann.jl: 計算の組み立て

`Simulation` の基本(引数、格子単位、出力)は `latticeboltzmann-quickstart` にある。ここでは
「何を選ぶか」と「何と何が併用できないか」を決める。API の正は docstring(`?Simulation` など)。
`notebooks/`、`benchmark/`、`docs/`、番号つきの `scripts/NN_…` はパッケージのリポジトリにある
(インストール済みなら `pkgdir(LatticeBoltzmann)` の下、または GitHub の hanafsky/LatticeBoltzmann.jl)。

## 手順

1. **格子**を決める(下の表)。Starting from physical sizes and properties? Pick `ν`, `τ`
   and the lattice velocity with `UnitConverter` (`latticeboltzmann-quickstart`, "From physical units").
2. **衝突演算子**を決める。迷ったら `TRT`。`τ` が 1/2 に近い計算は
   [references/collision.md](references/collision.md) を読んでから選ぶ。
3. **境界**を決める。壁・動く壁・曲がった壁・CAD 形状・開境界・スポンジ層・力の評価は
   [references/boundaries.md](references/boundaries.md)。
4. 温度・濃度・界面を運ぶなら [references/coupled-fields.md](references/coupled-fields.md)。
   電位(ポアソン方程式、`PoissonSolver`)と電場の外力、イオンと電位と流れの連成
   (`NernstPlanckPoisson`、電気二重層、電気浸透流)も同じファイル。
   表面張力や密度差が流体に効く気液二相流は `TwoPhase`(実験的。`Simulation` とは別の型)。
   限界が多いので、先に [references/two-phase.md](references/two-phase.md) を読む。
   勾配(最適化・感度解析)が要るなら [references/adjoint.md](references/adjoint.md)(長い展開や 3D でメモリが
   足りなければ `checkpoints = :auto`)。
   多孔質(`brinkman`)やトポロジー最適化は [references/topology.md](references/topology.md)。
   少数のパラメータで決まる物体の形状最適化(`FourierShape`、`ShapeDesign`)は
   [references/shape-optimization.md](references/shape-optimization.md)。
   複数のプロセス(MPI)で分けて進めるなら [references/distributed.md](references/distributed.md)。
   For coarse-graining high-resolution results onto a coarse grid and comparing them (reference data for
   learned closures), see [references/reference-data.md](references/reference-data.md).
5. 下の**併用の制約**の表と突き合わせる。表の「不可」は構築時か呼び出し時に `ArgumentError` になる。
6. 小さな寸法・倍精度(`T = Float64`)で解析解か記録のある値と比べてから、本番の寸法にする。
   `scripts/` の例がその形になっている。

## 格子

| 格子 | 用途 |
|---|---|
| `D2Q9()` | 2次元の流体。すべての衝突演算子が使える |
| `D3Q19()` | 3次元の流体の標準。`CentralMoment`・`Cumulant` は使えない |
| `D3Q27()` | 3次元で `CentralMoment`・`Cumulant` を使うとき。D3Q19 より演算が多い |
| `D2Q5()`, `D3Q7()` | `ScalarField` 専用。`Simulation` に渡すと `ArgumentError` |

## 衝突演算子(要約)

すべて `ν = …` か `τ = …` で指定する(`τ = 3ν + 1/2`)。詳しい比較と記録は references/collision.md。

| 演算子 | 選ぶ場面 |
|---|---|
| `TRT(ν = …, Λ = 3/16)` | 既定の選択。halfway の壁が `τ` によらず半格子の位置に来る |
| `BGK(ν = …)` | 最も単純。比較の基準 |
| `Regularized(ν = …)` | 周期領域のせん断層で BGK・TRT より発散しにくい場合がある(常にではない) |
| `RecursiveRegularized(ν = …)` | 低粘性で安定。D3Q19 でも使える |
| `CentralMoment(ν = …)` | D2Q9 / D3Q27。散逸が大きめ。乱流モデルとは重ねない |
| `Cumulant(ν = …)` | D2Q9 / D3Q27。低粘性で安定、Galilei 不変性が良い |
| `LearnedCumulant(ν = …, model = StaticMLP(ps), scale)` | D2Q9。Cumulant の3次・4次の緩和率を節点ごとの小さな MLP で決める学習した閉包(粘性は固定)。GPU 可。学習は随伴(`EnzymeVJP()`)で |
| `Smagorinsky(op; C = 0.1)`, `WALE(op; C = 0.325)` | 上のどれかを包む渦粘性モデル。解像できない高 Re の流れ |

## streaming

- `TwoGrid()`(既定): 配列2本。すべての機能が使える。
- `EsotericPull()`: 配列1本(分布のメモリが半分)。補間 bounce-back、`wall_force`、
  随伴とは併用できない。CPU の Float64 では `TwoGrid` より遅い(benchmark/README.md)。

## 併用の制約

「不可」はすべて `ArgumentError`(GPU の行を除き test/skills.jl で確かめている)。「補間 bounce-back」は
`shape` を渡したときの既定(`interpolated = true`)。`shape` に `interpolated = false` を付けると固体節点を
形状から決めるだけの halfway の壁になり、この行の制約はかからない。

| 組み合わせ | 可否 |
|---|---|
| 開境界(`velocity_bc` / `density_bc`)+ `force` | 不可 |
| per-node `force` (array or function) + open boundaries (`velocity_bc` / `density_bc`) | 不可 |
| `set_force!` with an array or function on a `Simulation` built with a uniform (tuple) `force` | 不可 |
| 開境界に接する壁が動く(構築時、`set_wall_velocity!`) | 不可 |
| 1つの節点に `velocity_bc` と `density_bc` の両方 | 不可 |
| 動く壁 + 1 から離れた初期密度(`density`) | 可。ただし壁の補正は基準の密度 1 で行うので、密度 ρ0 の流体には速度が 1/ρ0 倍の壁として働く(references/boundaries.md) |
| 補間 bounce-back + 動く壁 | 不可。`set_wall_velocity!` も不可 |
| 補間 bounce-back + `EsotericPull()` | 不可 |
| `interpolated = true` か `grid` を `shape` なしで | 不可 |
| メッシュの `shape`(`TriangleMesh`、`read_geometry`)を2次元の格子で | 不可 |
| `CentralMoment` / `Cumulant` + `D3Q19()` | 不可 |
| `D2Q5()` / `D3Q7()` で `Simulation` | 不可 |
| 乱流モデルを重ねる(`Smagorinsky(WALE(…))` など) | 不可 |
| `wall_force` + `EsotericPull()` か動く壁 | 不可 |
| `sponge` + 6つの演算子・乱流モデル | 可 |
| `Smagorinsky` / `WALE` + `EsotericPull`・開境界・`shape`・`sponge`・`force` | 可 |
| `ScalarField` / `PhaseField` + 開境界・`shape`・動く壁 | 可。スカラー側の端は周期のまま(`ScalarField` は `inflow` / `outflow` で流入・流出を指定できる)、壁は halfway、壁の速度は無視(references/coupled-fields.md) |
| `brinkman` + `WALE` | 不可 |
| `brinkman` + `Smagorinsky`(with a per-node `force`; also in the adjoint) | 可 |
| `brinkman` の値が `0 ≤ α < 2` の外、または開境界の節点で 0 でない | 不可 |
| `set_inverse_permeability!` を `brinkman` なしで作った計算に | 不可 |
| 随伴 + `EsotericPull`・動く壁・`sponge`・`WALE`・GPU | 不可 |
| 随伴 + `Smagorinsky`(`EnzymeVJP()` が既定、`using Enzyme` が要る。モデル定数 `C` についての勾配も返す) | 可 |
| 随伴 + 開境界(`velocity_bc` / `density_bc`)、`brinkman`、補間 bounce-back(`shape`) | 可 |
| 随伴 + 開境界 + 外力(`force` を差し替えた評価) | 不可 |
| adjoint right after `set_force!` (before the next `step!`) | 不可 |
| adjoint with a per-node `force` (array or function), and `VelocityMisfit` + `brinkman` | 可 |
| `steady_adjoint` + 速度境界にしかつながらない流体領域 | 不可 |
| 随伴 + `checkpoints`(`:auto`・整数・`BinomialCheckpoints(s)`。長い展開・3D のメモリ対策) | 可。結果は全保存とビット一致(references/adjoint.md) |
| 複数時刻の `VelocityMisfit(targets, times)` + `time = :mean`・`steady_adjoint`・`objective_value` | 不可 |
| 随伴 + `AnalyticVJP()` + BGK・TRT 以外 | 不可(`EnzymeVJP()` と `using Enzyme` を使う) |
| `TwoPhase` + 開境界・`shape`(補間 bounce-back)・動く壁・`EsotericPull`・`sponge`・`D2Q5()` / `D3Q7()` | 不可 |
| `TwoPhase` と固体節点の壁(`solid`)、`gravity`、`force`、GPU | 可。壁は halfway、接触角 90°(references/two-phase.md) |
| `DistributedSimulation` + `WALE`・メッシュと CAD の形状(`TriangleMesh`、`read_geometry`)・(MPI で)CPU 以外のバックエンド | 不可 |
| `DistributedSimulation` + `EsotericPull`・動く壁・`sponge`・`force`・`Smagorinsky`・開境界・`brinkman`・SDF の `shape`(補間 bounce-back) | 可。場は単一領域とビット一致。`wall_force(dsim, body)` は和の順だけ違う(references/distributed.md) |
| `PoissonSolver` + `DistributedSimulation` | 不可 |
| `NernstPlanckPoisson` + `DistributedSimulation` | 不可 |
| `PoissonSolver` + `Simulation` / `ScalarField` (shares the solid nodes), `shape` wall distances, GPU | 可. Uniform `ε`; solid nodes are boundaries (references/coupled-fields.md) |
| `NernstPlanckPoisson` + `ScalarField` boundary conditions and sources, `wall_value` / `wall_flux` of the potential, GPU | 可. The flow needs a per-node force array; open boundaries and the adjoint are excluded by that (references/coupled-fields.md) |
| per-node `force` + every collision operator, turbulence models, `EsotericPull`, moving and interpolated walls, `sponge`, `brinkman`, `DistributedSimulation` (global indices), GPU | 可. A uniform force given as an array gives bit-identical results (references/coupled-fields.md) |

## 初期化

- `velocity` と `density` に初期場を与える。`nonequilibrium = true`(既定)は初期速度の勾配から
  分布の非平衡部分も与え、初期のせん断応力が初期場と整合する。`false` は平衡分布だけ。
- 開境界のある計算では、初期場を流入と同じ流れにしておくと起動時の圧力波が弱い
  (scripts/09_build123d_to_flow.jl、scripts/cylinder_open_boundary.jl)。

## scripts/(実行できる例)

どれも数秒で終わり、最後に自分で結果を検査する。CI でも実行している。

- `scripts/poiseuille_channel.jl`: 体積力・周期・固体節点の壁。解析解と比較
- `scripts/cylinder_open_boundary.jl`: 開境界、`Sphere` の補間 bounce-back、`wall_force` の抗力係数
- `scripts/scalar_and_phase.jl`: `ScalarField` の拡散、流体と組んだ `ScalarField`・`PhaseField`
- `scripts/two_phase_droplet.jl`: `TwoPhase` の静止した液滴(密度比 10)。Laplace 則の圧力差
- `scripts/adjoint_gradient.jl`: `adjoint_gradient`・`steady_adjoint` と `gradient_check`
- `scripts/shape_gradient.jl`: 形状のパラメータについての抗力の勾配を、多孔度の経路(`BrinkmanForce`)と
  補間 bounce-back の随伴の経路(`wall_distance_gradient`)で求め、差分で確かめる
- `scripts/topology_pipe_bend.jl`: `brinkman`、開境界の定常随伴、`TopologyDesign`、`topology_optimize!`
- `scripts/distributed_local_exchange.jl`: `DistributedSimulation` を `LocalExchange()` で分割し、単一領域と
  ビット単位で比べる(MPI なしで走る)

新しい計算はこれらを写して寸法と引数を変えるところから始める。
