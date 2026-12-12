# LatticeBoltzmann

> **書き直し中です。** 旧実装はタグ [`v0.1.0`](https://github.com/hanafsky/LatticeBoltzmann.jl/tree/v0.1.0) に残してあります。
> 計画は [マイルストーン](https://github.com/hanafsky/LatticeBoltzmann.jl/milestones) を参照してください。

[![CI](https://github.com/hanafsky/LatticeBoltzmann.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/hanafsky/LatticeBoltzmann.jl/actions/workflows/CI.yml)

## 概要

格子ボルツマン法(LBM)の流体ソルバーです。[KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl) で書かれた同じカーネルが、2次元・3次元、CPU・GPUで動きます。

## 現状(Phase 3)

- 格子: D2Q9、D3Q19、D3Q27
- 衝突演算子: BGK、TRT、regularized BGK、recursive regularized BGK、central-moment(cascaded)、cumulant。central-moment と cumulant は D2Q9 と D3Q27 で使え、BGK が発散する低粘性の条件でも走る(`scripts/15_cumulant_collision.jl`)
- 乱流モデル: 衝突演算子を包む渦粘性モデル `Smagorinsky(op)`(非平衡応力から求める局所の形)と `WALE(op)`。6つの演算子のどれとも組み合わせられる(`scripts/19_turbulence_models.jl`)
- 外力: Guoの方法による一様な体積力
- 多孔度: 節点ごとの逆透過率 `α` による Brinkman の抵抗力 `-α ρ u`(`Simulation` の `brinkman`)
- 境界:
  - 領域の端は周期境界
  - 壁は固体節点で作るhalfway bounce-back。壁の速度は計算の途中で変えられる
  - 曲がった壁を正しい位置に置く補間bounce-back(SDFの形状、STL・CADのメッシュ)
  - 速度流入と密度(圧力)流出の開境界
  - スポンジ層(開境界の近くで粘性を上げる層。緩和時間が 1/2 に近い計算の流出を安定にする)
- 形状: 円・球・箱・半空間・円柱とその合成、STLの読み込みとボクセル化
- CAD連携: [build123d](https://github.com/gumyr/build123d) から領域別STLと `geom.json` を書き出して読み込む([仕様](docs/geom_json.md))
- 出力: 物体にかかる力、ParaView用の `.vti` / `.pvd`
- バックエンド: CPUとMetalで動作を確認
- streaming: 配列2本の `TwoGrid()`(既定)と、配列1本をその場で書き換える `EsotericPull()`
- 単精度: 分布を重みを引いた形で持ち、Float32でも丸め誤差が流速の大きさに依らない
- スカラーの移流拡散: 流体とは別の分布(D2Q5、D3Q7)で温度や濃度を運ぶ `ScalarField`。流体から速度を受け取る一方向の連成
- phase field: conservative Allen-Cahn 方程式で界面を運ぶ `PhaseField`(与えられた速度場での界面の輸送)
- 気液二相流: `PhaseField` と圧力・速度ベースの流体LBE(表面張力、重力、密度比 1000 まで)を連成する `TwoPhase`。二格子・周期境界・halfway bounce-back の壁(中立濡れ)だけ。**実験的**: 3次元の動く界面は未検証。上昇気泡(Hysing ら)の重心の高さは N = 320 でケース1 が参照の 0.2%、ケース2 が 0.8% 下(圧力の基準への依存 #76 は対策済み、notebooks/26)
- 離散随伴(最適化の土台): 目的関数(運動エネルギー、流量、物体にかかる力)の、初期状態・外力・粘性についての勾配。非定常は `adjoint_gradient`、定常は `steady_adjoint`、差分との照合は `gradient_check`。CPUの `TwoGrid()`、静止壁、周期境界、開境界(速度流入・密度流出)、補間bounce-back(壁までの距離についての感度も求める)。BGKとTRTは本体だけで動き、ほかの衝突演算子は `using Enzyme`(パッケージ拡張)で動く
- 衝突演算子のパラメータの同定: 粘性、TRT の `Λ`、Smagorinsky 定数についての勾配(`magic_parameter_gradient`、`smagorinsky_gradient`)と、観測した速度場との誤差 `VelocityMisfit`。Taylor-Green 渦の粘性と double shear layer の Smagorinsky 定数を、勾配法で丸め誤差の水準まで再同定した(`scripts/24_ad_scalar_identification.jl`)
- トポロジー最適化: 設計変数から逆透過率への写像(密度フィルタ、Heaviside射影、Borrvall-Peterssonの補間)と感度の連鎖 `TopologyDesign`、逆透過率についての感度、制約1本のMMA、定常流れの最適化ループ `topology_optimize!`。pipe bend と double pipe を再現(`scripts/20_topology_optimization.jl`)
- 形状最適化: 少数パラメータの形(面積を保つ Fourier の星形 `FourierShape`)を、SDF から平滑な多孔度へ写す経路(`ShapeDesign`、物体の力 `BrinkmanForce`)と、SDF から壁までの距離を経て補間bounce-backに渡す経路(補間bounce-backの随伴、`wall_distance_gradient`)の2通りで最適化する。チャネル内の物体の抗力を面積一定で 24〜26% 減らした(`scripts/22_shape_optimization.jl`)
- MPI(`using MPI` でパッケージ拡張が有効になる): `DistributedSimulation` で全体の格子を直交するブロックに分け、面を横切る分布だけを隣のランクと交換する。CPU の `TwoGrid()` と `EsotericPull()`、静止壁・動く壁、外力、スポンジ層、Smagorinsky。全体を1つの `Simulation` で進めた計算とビット単位で一致する(`scripts/21_mpi_halo_exchange.jl`)。開境界、補間bounce-back、WALE、多孔度(`brinkman`)、GPU はまだ

検証の計算は `scripts/` にあり、実行結果つきの出力を `notebooks/` に置いています。

## 使い方

平行平板間のPoiseuille流れの例です。

```julia
using LatticeBoltzmann

nx, ny = 4, 18
wall(i, j) = j == 1 || j == ny              # 上下の端を固体節点にする

sim = Simulation(D2Q9(), (nx, ny);
                 collision = TRT(ν = 0.1),  # BGK(ν = 0.1) も使える
                 force = (1e-5, 0),         # 一様な体積力
                 solid = wall)

step!(sim, 10_000)

u = velocity(sim)   # 大きさ (nx, ny, 2) の Array
ρ = density(sim)    # 大きさ (nx, ny) の Array
```

複数のプロセスで分けて進めるには、同じ引数を `DistributedSimulation` に渡し、`mpiexec` で起動します(`mpiexec` は MPI.jl が同梱するもの、`MPI.mpiexec()` が返すコマンドを使います)。関数は全体の添字で呼ばれます。

```julia
# poiseuille_mpi.jl
using MPI, LatticeBoltzmann
MPI.Init()

nx, ny = 64, 18
sim = DistributedSimulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.1), force = (1e-5, 0),
                            solid = (i, j) -> j == 1 || j == ny)
step!(sim, 10_000)
u = gather(velocity, sim)   # ランク 0 では全体の配列、他のランクでは nothing
```

```
mpiexec -n 4 julia -t 1 --project poiseuille_mpi.jl
```

精度は `T = Float64`(既定は `Float32`)、バックエンドは `backend = MetalBackend()`(Metal.jl を別途読み込む)のようにキーワード引数で指定します。`streaming = EsotericPull()` を渡すと、分布に使うメモリが半分になります。動く壁は `wall_velocity` に、添字を受けて速度のタプルを返す関数を渡します。

### 円柱まわりの流れ

曲がった壁、開境界、力の評価を組み合わせた例です。

```julia
nx, ny = 441, 84
wall(i, j) = j == 1 || j == ny
H = ny - 2
profile(i, j) = (0.24 * (j - 1.5) * (H - (j - 1.5)) / H^2, 0.0)   # 放物線の流入

grid = Grid((nx, ny); origin = (-0.5, -1.0))   # 節点 (i, j) の座標は (i - 1, j - 1.5)

sim = Simulation(D2Q9(), (nx, ny);
                 collision = TRT(ν = 0.04),
                 shape = Sphere((40.0, 40.0), 10.0),      # 円柱(補間bounce-back)
                 grid,
                 solid = wall,
                 velocity = profile,                       # 初期場
                 velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? profile(i, j) : nothing,
                 density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing)

step!(sim, 50_000)

body = issolid(sim) .& [abs(i - 40) <= 12 && abs(j - 40) <= 12 for i in 1:nx, j in 1:ny]
F = wall_force(sim, body)            # 円柱にかかる力 (Fx, Fy)
write_vti("cylinder.vti", sim; grid) # ParaViewで開ける
```

build123d で作った形状から計算する手順は `scripts/09_build123d_to_flow.jl` にあります。

## エージェント向けスキル

AI エージェント(Claude Code、Codex など)向けの Agent Skills を `skills/` に同梱しています。パッケージと同じバージョンで配布されます。スキルの `scripts/` の例はテストで実行し、文章中のコード例は構文と、呼んでいる関数・キーワード引数が実在するかを検査しているので、API とずれると CI が落ちます。

- `latticeboltzmann-quickstart`: 最小の計算の組み方、`Simulation` の主な引数、格子単位、CPU / GPU の切り替え
- `latticeboltzmann-simulation-setup`: 格子・衝突演算子・境界・形状・スカラー場・phase field・気液二相流(`TwoPhase`)・随伴・多孔度とトポロジー最適化・MPI での分割実行の選び方と、併用できない組み合わせ。実行できる例(`scripts/`)つき
- `latticeboltzmann-troubleshooting`: 発散、結果のずれ、速度、GPU のエラー、拡張や `mpiexec` の環境の問題の切り分け

使うプロジェクトで、次を明示的に実行するとコピーされます。`using LatticeBoltzmann` しただけでは何も書き込みません。

```julia
using LatticeBoltzmann
LatticeBoltzmann.install_skills()                                      # ./.claude/skills(Claude Code)
LatticeBoltzmann.install_skills(joinpath(pwd(), ".agents", "skills"))  # Codex など
```

- 既定のコピー先はカレントディレクトリの `.claude/skills` です。ホームディレクトリで実行すると、全プロジェクト共通の `~/.claude/skills` に入ります。
- 同名のスキルが既にあれば飛ばします。パッケージを更新したら `force = true` で入れ直してください(そのフォルダは置き換わります)。
- シンボリックリンクではなくコピーです。各スキルのフォルダの `.installed-from` に、入れたときのバージョンを記録します。
- コピーするのは `latticeboltzmann-` で始まるフォルダだけで、スキルの中のスクリプトは実行しません。
