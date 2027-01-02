# LatticeBoltzmann.jl

[English README](README.md)

[![CI](https://github.com/hanafsky/LatticeBoltzmann.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/hanafsky/LatticeBoltzmann.jl/actions/workflows/CI.yml)
[![Documentation](https://github.com/hanafsky/LatticeBoltzmann.jl/actions/workflows/Documentation.yml/badge.svg)](https://github.com/hanafsky/LatticeBoltzmann.jl/actions/workflows/Documentation.yml)
[![Docs: stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://hanafsky.com/LatticeBoltzmann.jl/stable/)
[![Docs: dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://hanafsky.com/LatticeBoltzmann.jl/dev/)

Julia で書いた格子ボルツマン法(LBM)の流体ソルバーです。
[KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl) で書いた同じカーネルが、
2次元・3次元、CPU・GPU で動きます。

> [!NOTE]
> **メンテナンスモード。** LatticeBoltzmann.jl は、目標としていた範囲(実用に使える、登録済みの格子
> ボルツマン法ソルバー。機能は下の一覧のとおり)で機能が揃いました。今後はメンテナンスモードです。
> バグ報告やプルリクエストは歓迎し、目を通しますが、大きな新機能は予定しておらず、対応に時間が
> かかることがあります。変更点は [CHANGELOG](CHANGELOG.md)、問題の報告は
> [issues](https://github.com/hanafsky/LatticeBoltzmann.jl/issues) へどうぞ。

<p align="center">
  <img src="docs/src/assets/gallery/wake.webp" width="100%"
       alt="LatticeBoltzmann.jl で計算した Re = 100 の円柱後流の渦度">
</p>

| ![Taylor–Green 渦](docs/src/assets/gallery/tgv.jpg) | ![2つの液滴の合体](docs/src/assets/gallery/drop.jpg) | ![二重管のトポロジー最適化](docs/src/assets/gallery/topology.jpg) |
|:---:|:---:|:---:|
| Taylor–Green 渦。D3Q27、Re = 1600、96³、Metal | 表面張力による2つの液滴の合体(`TwoPhase`、D3Q19、96³) | 圧力損失を小さくする二重管のトポロジー最適化(D2Q9、90×60) |

上: 円柱後流の渦の放出(D2Q9、Re = 100、TRT)。どれもこのパッケージで計算した場を、
[`demo/`](demo/) のスクリプトで描いたものです。

> [!NOTE]
> バージョン 0.2 は全面的な書き直しです。旧実装はタグ
> [`v0.1.0`](https://github.com/hanafsky/LatticeBoltzmann.jl/tree/v0.1.0) に残してあります。
> 0.x の間は API が変わることがあります。

この文書は英語版 README の日本語訳です。内容が食い違う場合は英語版を正とします。
コード例のコメントは英語版と同じものにしてあります(テストで両方の例が一致することを確かめています)。

## 機能

**格子と衝突**

- 流体の格子は D2Q9、D3Q19、D3Q27。スカラーの格子は D2Q5、D3Q7。
- 衝突演算子は `BGK`、`TRT`、`Regularized`、`RecursiveRegularized`、`CentralMoment`(cascaded)、
  `Cumulant`。`CentralMoment` と `Cumulant` は D2Q9 と D3Q27 で使え、BGK が発散する低粘性の条件でも走る。
- 渦粘性モデル `Smagorinsky(op)` と `WALE(op)`。6つの衝突演算子のどれでも包める。
- `LearnedCumulant`: D2Q9 の cumulant 演算子の高次の緩和率を、Lux.jl のパラメータを読む節点ごとの小さな
  ネットワークで決める。離散随伴で学習できる。
- 体積力(Guo の方法)。一様でも節点ごとでもよく、ステップの合間に差し替えられる(`set_force!`)。
- streaming は2通り: `TwoGrid()`(配列2本、既定)と `EsotericPull()`(配列1本をその場で書き換える。
  メモリが半分)。
- 既定は `Float32`、`Float64` も指定できる。分布を格子の重みからの偏差として持ち、単精度での丸め誤差を
  抑えている。

**境界と形状**

- 領域の端は既定で周期境界。壁は固体節点で作る halfway bounce-back で、動かせる
  (`wall_velocity`、`set_wall_velocity!`)。
- 曲がった壁を正しい位置に置く補間 bounce-back(線形 Bouzidi)。透過率の計算(`TRT` での遅い流れ)には、
  この壁が格子単位の粘性に依存しなくなる `wall_interpolation = CentralInterpolation()` がある。
- 開境界: 速度を与える流入(`velocity_bc`)と、密度(圧力)を与える流出(`density_bc`)。
  ステップの合間に値を差し替えられる(脈動流、立ち上げのランプ: `set_velocity_bc!`、`set_density_bc!`)。
  スポンジ層(`sponge`、`sponge_layer`)は、緩和時間が 1/2 に近い計算の流出を安定にする。
  緩和時間が小さいときに流出口のモードが育つのは、`outflow = AveragedOutflow()` か
  `ExtrapolatedOutflow()` で抑えられる。`AbsorbingOutflow()` は圧力波を反射せずに逃がす。
- 物体のまわりだけ格子を細かくする局所細分化(`RefinedSimulation`): 入れ子の箱ごとに、格子間隔と時間刻みを半分にする。
  CPU と GPU で動き、衝突則は `RecursiveRegularized` に限る。
- リンクの集合としての速度の開口(`openings`、`VelocityOpening`)。斜めの流入口や、面の一部だけの開口。
- 多孔質: 節点ごとの逆透過率による Brinkman の抵抗 `-α ρ u`(`brinkman`)。
- 形状: 符号付き距離関数(`Sphere`、`Box`、`HalfSpace`、`Cylinder` と、`∪`、`∩`、`\`、`!` による合成)、
  STL ファイル(`read_stl`。メッシュは3次元だけ)、[build123d](https://github.com/gumyr/build123d) で
  作った CAD の形状(`python/lbm_export.py` が領域ごとの STL と `geom.json` を書き出し、
  `read_geometry` で読む。形式は英語の [docs/geom_json.md](docs/geom_json.md))。
- 出力: 物体にかかる力(`wall_force`。`wall_links` で CAD の領域名ごとにも)と ParaView のファイル
  (`write_vti`、`write_pvd`)。`write_vti` はスカラー場、`ThermalFlow` の温度、ほかの配列も書ける(`fields`)。
- 物理単位: `UnitConverter`、`to_lattice`、`to_physical` で SI と格子単位を換算する。`using Unitful` で
  Unitful の量も受け渡しできる。
- Makie での描画(パッケージ拡張。`using CairoMakie` か `GLMakie` で読み込まれる): 壁と形状の輪郭を重ねた場
  (`fieldplot`、`heatmap(sim, :vorticity)`)、3次元の流れの断面、CAD のメッシュ、計算しながらのライブ表示と動画
  (`animate!`)。Plots.jl でも同じ場を描ける。

**GPU**

- `backend` キーワードで KernelAbstractions のバックエンドを選ぶ: `CPU()`(既定)、
  `MetalBackend()`(Metal.jl)、`CUDABackend()`(CUDA.jl)。Metal.jl と CUDA.jl はこのパッケージの
  依存ではないので、使うものを各自で入れる。
- 分布関数の 16-bit での保存(計算は `Float32`。`storage = Float16`、`FP16S`、`FP16C`)。メモリ帯域で
  決まる計算では、`Float32` で保存するより借りた RTX 4090 で 1.6〜2.2 倍、Apple M2(Metal)で 1.1〜1.6 倍速い。

**MPI**(パッケージ拡張。`using MPI` で有効になる)

- `DistributedSimulation` が全体の格子を直交するブロックに分け、ブロックの面を横切る分布だけを
  交換する。流れの場は1つの `Simulation` で進めた計算とビット単位で一致する。
- 対応: 2通りの streaming、静止壁と動く壁、体積力、開境界、スポンジ層、多孔度(`brinkman`)、
  `Smagorinsky`、符号付き距離関数の形状での補間 bounce-back。
- スカラーと熱流体(`ScalarField`、`ThermalFlow`)も、熱を伝える固体を含めて分割して計算できる。
- GPU でも動く: `select_device!` で各ランクに GPU を割り当て、halo は GPU-aware MPI に直接渡すか、
  ホストのバッファを経由して送る(`gpu_aware`)。

**スカラーと気液二相流**

- `ScalarField`: 温度や濃度の移流拡散。流体の速度を受け取る一方向の連成。境界での値の固定、流束、
  流入・流出と、生成項。
- `ThermalFlow`: 熱流体。自然対流・強制対流・混合対流。Boussinesq 近似の浮力はデバイスの上で計算する。
  CAD の名前付き領域に熱の境界条件(壁温、熱流束、断熱、流入、流出)を与え、壁の熱流束、Nusselt 数、
  最高温度とその位置を出力する。曲がった壁を真の位置に置き、熱流束を真の面積あたりで与えられる(`shape`)。固体の中の熱伝導と流れの連成(共役熱伝達、`solids`)。固体の部品は CAD、メッシュ、形状の式で指定できる。入力は格子単位のほか、物理単位(W/m²、W/m³、°C か K)でも渡せる。de Vahl Davis の差温キャビティ、Rayleigh–Bénard 対流の始まり、一様流中の加熱円柱、熱を伝える固体を置いたキャビティで検証済み。
- 電位の `PoissonSolver` と、イオンの濃度・電位・流れを連成する `NernstPlanckPoisson`(電気二重層、
  電気浸透流)。電極の壁での Butler–Volmer の反応(`ButlerVolmerElectrode`)。
- `PhaseField`: conservative Allen–Cahn 方程式による界面の輸送(既定の格子は D2Q9 / D3Q19)。
- `TwoPhase`(**実験的**): phase field と圧力・速度ベースの流体ソルバーの連成。表面張力、重力、
  平らな壁での接触角(`contact_angle`)。
  密度比は 1000 まで確かめてある。

**随伴と最適化**

- 離散随伴: `adjoint_gradient`(非定常。checkpointing も選べる)、`steady_adjoint`(定常)、
  `gradient_check`(差分との比較)。目的関数は運動エネルギー、流量、物体にかかる力、平均圧力、
  Brinkman の散逸、速度場との誤差など。初期状態、体積力、粘性などの緩和のパラメータ、節点ごとの
  逆透過率、補間 bounce-back の壁までの距離についての勾配を求める。
- パラメータの同定: TRT の magic parameter と Smagorinsky 定数についての勾配
  (`magic_parameter_gradient`、`smagorinsky_gradient`)と、観測した速度場との誤差(`VelocityMisfit`)。
- 定常流れのトポロジー最適化: 密度フィルタ、Heaviside 射影、Brinkman の補間(`TopologyDesign`)、
  MMA(`MMA`、制約1本)、`topology_optimize!`。
- 少数のパラメータで表した物体(`FourierShape`)の形状最適化。平滑な多孔度を経る経路(`ShapeDesign`)と、
  補間 bounce-back の壁までの距離を経る経路(`wall_distance_gradient`)。
- どちらの結果も `isosurface` で閉じた STL の面になり(2次元の設計は押し出す)、
  `python/examples/optimized_to_cad.py` が build123d にソリッドとして読み込む。
- これらはすべてパッケージ本体にある。BGK と TRT は手書きの微分で動き、ほかの衝突演算子
  (`Smagorinsky` を含む)は `using Enzyme`(パッケージ拡張)が要る。

## インストール

Julia 1.10 以降が必要です。General レジストリに登録されています。

```julia
using Pkg
Pkg.add("LatticeBoltzmann")
```

開発版は GitHub から入れてください。

```julia
using Pkg
Pkg.add(url = "https://github.com/hanafsky/LatticeBoltzmann.jl")
```

追加の機能に要るパッケージは各自で入れてください: GPU には Metal.jl か CUDA.jl、分割実行には MPI.jl、
BGK と TRT 以外の衝突演算子の随伴には Enzyme.jl。

## 使い方

平行平板間の流れ(Poiseuille 流れ)を体積力で駆動する例です。上下の端の節点を固体にし、壁は固体節点と
流体節点の中間に置かれます。`x` 方向は周期境界です。

```julia
using LatticeBoltzmann

nx, ny = 4, 19
wall(i, j) = j == 1 || j == ny        # the first and last rows are solid nodes

sim = Simulation(D2Q9(), (nx, ny);
                 collision = TRT(ν = 0.1),
                 force = (1e-5, 0),   # uniform body force
                 solid = wall)

step!(sim, 10_000)

u = velocity(sim)   # Array of size (nx, ny, 2)
ρ = density(sim)    # Array of size (nx, ny)

H = ny - 2          # channel width
(simulated = maximum(u[:, :, 1]), analytical = 1e-5 * H^2 / (8 * 0.1))
```

`Simulation` のほかのよく使うキーワード引数: `T = Float64`(既定は `Float32`)、
`streaming = EsotericPull()`、動く壁の `wall_velocity`、`backend`(下記)。

### 円柱まわりの流れ

曲がった壁、開境界、物体にかかる力の例です。Schäfer & Turek の定常のケース 2D-1(Re = 20)を、
円柱の直径 10 格子の粗い格子で計算します。

```julia
using LatticeBoltzmann

N, H = 10, 41                  # cylinder diameter and channel width (lattice units)
nx, ny = 22N + 1, H + 2
umax = 0.06                    # peak inflow velocity
ū = 2umax / 3                  # mean inflow velocity

grid = Grid((nx, ny); origin = (-0.5, -1.0))   # node (i, j) sits at (i - 1, j - 1.5)
wall(i, j) = j == 1 || j == ny
inflow(i, j) = (4umax * (j - 1.5) * (H - (j - 1.5)) / H^2, 0.0)   # parabolic profile

sim = Simulation(D2Q9(), (nx, ny);
                 collision = TRT(ν = ū * N / 20),         # Re = ū N / ν = 20
                 grid,
                 shape = Sphere((2.0N, 2.0N), N / 2),     # interpolated bounce-back
                 solid = wall,
                 velocity = inflow,                       # initial field
                 velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? inflow(i, j) : nothing,
                 density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing)

step!(sim, 10_000)

body = issolid(sim) .& [abs(i - 1 - 2N) <= N && abs(j - 1.5 - 2N) <= N for i in 1:nx, j in 1:ny]
Fx, Fy = wall_force(sim, body)     # force on the cylinder
C_D = 2Fx / (ū^2 * N)              # about 5.7 here; the reference range is 5.57–5.59
write_vti("cylinder.vti", sim; grid)   # open in ParaView
```

### GPU

GPU のパッケージを読み込み、そのバックエンドを渡します。結果はホストに戻ります。

```julia
using LatticeBoltzmann, Metal         # or: using CUDA, and backend = CUDABackend()

sim = Simulation(D3Q19(), (128, 128, 128); collision = TRT(ν = 0.01), backend = MetalBackend())
step!(sim, 1_000)
u = velocity(sim)                     # an Array on the host
```

GPU では `T = Float32` のままにしてください(Metal は `Float64` を扱えません)。
[GPU backends](https://hanafsky.com/LatticeBoltzmann.jl/dev/manual/gpu/) も参照してください。

### MPI

`DistributedSimulation` は `Simulation` と同じ引数を取ります。設定を与える関数は全体の添字で呼ばれます。

```julia
# poiseuille_mpi.jl
using MPI, LatticeBoltzmann
MPI.Init()

nx, ny = 64, 18
sim = DistributedSimulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.1), force = (1e-5, 0),
                            solid = (i, j) -> j == 1 || j == ny)
step!(sim, 10_000)
u = gather(velocity, sim)   # the global array on rank 0, `nothing` on the other ranks
```

MPI.jl が同梱する `mpiexec`(`MPI.mpiexec()` が返すコマンド)で起動します。

```
mpiexec -n 4 julia -t 1 --project poiseuille_mpi.jl
```

[MPI](https://hanafsky.com/LatticeBoltzmann.jl/dev/manual/mpi/) も参照してください。

### 随伴による勾配

40 ステップ後の運動エネルギーの、体積力と粘性についての勾配を求め、粘性についての勾配を差分と比べる例です。

```julia
using LatticeBoltzmann

nx, ny = 16, 12
solid(i, j) = j == 1 || j == ny || (6 <= i <= 8 && 4 <= j <= 7)   # walls and a square obstacle
sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.1), T = Float64,
                 force = (5e-4, 0.0), solid)

obj = KineticEnergy()
r = adjoint_gradient(sim, obj, 40)    # r.value, r.force, r.viscosity, r.initial, ...

# compare dJ/dν with central differences of the forward run
check = gradient_check(ν -> forward_objective(sim, obj, 40; collision = TRT(; ν)), 0.1, r.viscosity)
minimum(check.relative_error)         # about 1e-10
```

[Adjoint and optimization](https://hanafsky.com/LatticeBoltzmann.jl/dev/manual/adjoint_optimization/)
と [Two-phase flow](https://hanafsky.com/LatticeBoltzmann.jl/dev/manual/twophase/) も参照してください。

## エージェント向けスキル

AI エージェント(Claude Code、Codex など)向けの Agent Skills を `skills/` に同梱しています。パッケージと
同じバージョンで配布されます。スキルの `scripts/` の例はテストで実行し、文章中のコードは構文と、呼んでいる
関数・キーワード引数が実在するかを検査しているので、API とずれると CI が落ちます。

- `latticeboltzmann-quickstart`: 最小の計算の組み方、`Simulation` の主な引数、格子単位、CPU / GPU の切り替え
- `latticeboltzmann-simulation-setup`: 格子・衝突演算子・境界・形状・スカラー場・熱流体・phase field・気液二相流・
  随伴・多孔度とトポロジー最適化・MPI の選び方と、併用できない組み合わせ。実行できる例つき
- `latticeboltzmann-troubleshooting`: 発散、結果のずれ、速度、GPU のエラー、拡張や `mpiexec` の問題の切り分け

明示的に呼んだときだけコピーされます。`using LatticeBoltzmann` しただけでは何も書き込みません。

```julia
using LatticeBoltzmann
LatticeBoltzmann.install_skills()                                      # ./.claude/skills (Claude Code)
LatticeBoltzmann.install_skills(joinpath(pwd(), ".agents", "skills"))  # Codex and others
```

- 同名のスキルが既にあれば飛ばします。パッケージを更新したら `force = true` で入れ直してください
  (そのフォルダは置き換わります)。
- シンボリックリンクではなくコピーです。各スキルのフォルダの `.installed-from` に、入れたときの
  バージョンを記録します。
- コピーするのは `latticeboltzmann-` で始まるフォルダだけで、中のスクリプトは実行しません。

スキルの文書は英語です。

## ドキュメント

- [ドキュメント(dev)](https://hanafsky.com/LatticeBoltzmann.jl/dev/)(英語): 入門、チュートリアル、
  機能ごとの説明、API リファレンス。3次元の通しの例はチュートリアル
  [A branching pipe](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/branching_pipe/)
  (build123d の領域、斜めの入口、脈動する流入、流量と力)、熱流体はチュートリアル
  [From build123d to heat transfer](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/cad_to_heat/)
  (空気の流路に置いた発熱ブロック)と
  [A heat sink on a chip](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/heat_sink/)
  (部品の中の熱伝導も解き、チップの最高温度を求める)、マニュアルの
  [Heat transfer](https://hanafsky.com/LatticeBoltzmann.jl/dev/manual/heat_transfer/)、充填層や CT 画像の透過率は
  チュートリアル [Permeability of a porous medium](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/permeability/)、計算が発散したときは
  [Troubleshooting](https://hanafsky.com/LatticeBoltzmann.jl/dev/manual/troubleshooting/) を見てください。
- 検証の計算と、比べた文献の値: [検証](#検証) を参照してください。
- 速さの記録(CPU、Metal、CUDA の MLUPS)と、同じ誤差に達する時間の OpenFOAM、WaterLily.jl との比較: ドキュメントの
  [Performance](https://hanafsky.com/LatticeBoltzmann.jl/dev/manual/performance/) のページと、
  全部の表がある [benchmark/README.md](benchmark/README.md)(どちらも英語)。

## 現状と制約

- **GPU**: GPU のテスト(`test/gpu`)は手動で走らせ、CI では走りません。Metal(Apple M2)で通っています。
  CUDA では借りた RTX 4090(クラウドの GPU)で通っており、RTX A2000 Laptop でも速さを測りました
  (`benchmark/README.md`)。随伴は CPU だけです。GPU での MPI は、Metal(halo はホスト経由)と、
  CUDA-aware な Open MPI を入れた借りた RTX 4090 2 台(ホスト経由と、GPU-aware MPI に直接渡す経路の両方)で
  確かめました。
- **`Simulation` が受け付けない組み合わせ**(`ArgumentError`): 補間 bounce-back(`shape`)と動く壁または
  `EsotericPull()`、開境界と一様な体積力(節点ごとの力として与えれば使える)、開境界に接する動く壁、`brinkman` と `WALE`(Smagorinsky とは併用できる)、D3Q19 での
  `CentralMoment` と `Cumulant`、`EsotericPull()` か動く壁での `wall_force`、
  `CentralInterpolation()` と `openings`・随伴・`DistributedSimulation`。逆透過率 `brinkman` は
  `0 ≤ α < 2` で、開境界の節点では 0 にする。
- **局所細分化**(`RefinedSimulation`): `RecursiveRegularized` だけで使える。箱は壁・物体・開境界から 3 節点以上離す。
  熱、スカラー場、二相流、MPI、随伴とは併用できない。質量は厳密には保存しない。
- **開境界**(`velocity_bc`、`density_bc`)は平らな面に置きます。開境界の節点には、軸方向の隣にただの流体節点がちょうど1つ(その向きが
  内向きの法線)必要で、外側にただの流体節点があってはいけません。1つの節点に `velocity_bc` と
  `density_bc` の両方は指定できません。
- **MPI**: `WALE` と、三角形メッシュと CAD の形状(`TriangleMesh`、`read_geometry`)には
  まだ対応していません。物体にかかる力(`wall_force`)はランクごとの和を足し合わせるので、1つの
  `Simulation` の計算とは丸め誤差の範囲で違います。平均温度・熱流束・ヌセルト数も同じです。熱流体では CAD の
  領域名と、形状・メッシュ・CAD の部品による節点の指定を使えません(関数か `Bool` 配列で指定します)。`TwoPhase`、`PoissonSolver`、`NernstPlanckPoisson` は分割できません。
- **随伴**: CPU の `Array`、`TwoGrid()`、静止壁、周期境界、開境界、`brinkman`、補間 bounce-back。
  体積力と開境界の併用、動く壁、`EsotericPull()`、スポンジ層、`WALE`、`openings`、GPU には対応していません。与えた境界の速度と密度に
  ついての勾配は求めません。`steady_adjoint` は、速度を与える境界にしかつながらない流体の領域を扱えず、
  補間 bounce-back ではすべての流体の領域が密度を与える境界につながっている必要があります。`brinkman`
  つきの計算の目的関数は `KineticEnergy`、`FlowRate`、`BrinkmanDissipation`、`BrinkmanForce`、
  `LinearObjective`、`VelocityMisfit` だけです。複数の時刻で観測した `VelocityMisfit` は
  `steady_adjoint`、`objective_value`、`time = :mean` には使えません。
- **熱流体(`ThermalFlow`)**: 随伴には対応していません。浮力(`gravity`)は
  開境界と併用できますが、密度一定の出口は、重力方向に成層した流出とは矛盾します(`T_ref` の選び方は
  マニュアルの熱流体のページを参照)。流れに補間 bounce-back を使う場合も、`ThermalFlow` に `shape` を渡さない限り、
  温度場の壁は階段状(halfway)で、曲がった壁の `nusselt` には実際の表面積(`area`)が必要です。`shape` を渡しても、
  熱流束を与えた壁と断熱壁の近くの温度は 1 次精度です。乱流モデルを使っても、
  乱流 Prandtl 数(`Pr_t`)を与えない限り、熱拡散率は分子拡散の値のままです。熱を伝える固体(`solids`)の表面は
  階段状(halfway)で、固体は静止している必要があり、温度場の `shape` とは併用できません。
- **気液二相流(`TwoPhase`)は実験的です。**
  - `TwoGrid` の streaming、周期境界、固体節点の halfway bounce-back の壁だけ。壁は中立濡れ(90°)で、
    `contact_angle` を与えると接触角を持ちます。接触角は格子の軸に沿う平らな壁のためのもので(30°〜150° で
    確認)、辺や角の隣では一部の方向にしか効かず、階段状に近似した曲がった壁では正確に課せません。開境界、`shape`、動く壁、`EsotericPull()`、スポンジ層は
    `ArgumentError` になります。`DistributedSimulation` で `TwoPhase` は分割できません。
  - 3次元の動く界面は検証していません(3次元は静止した液滴と、CPU と GPU の一致だけ)。
  - 既定の圧力の扱いでは、結果は圧力の基準(初期の圧力に足した定数)によりません。両相の密度が違うと
    安定のために体積粘性が入り、粘性が小さく速い流れが発散しやすくなります(特に `collision = :trt`)。
    `Float32` では基準を流れの中の圧力の変化と同じ桁にしてください。重い相の圧力は、最大の圧力の
    1% 程度の丸め誤差を持ちます。
  - 速さは単相の `Simulation` の 1/5 前後。既定の圧力の扱いは、以前の形より Metal の D3Q19 で約 35%
    (D2Q9 で約 1 割)遅くなります(隣の節点の圧力も読むため)。
  - 上昇気泡のベンチマーク(Hysing ら 2009)では、格子 320 の重心の高さ(`t = 3`)が参照の範囲の
    下端より 0.15%(ケース1)、0.8%(ケース2)低い。
  - 確かめたパラメータの範囲は `TwoPhase` の docstring を参照してください。
- **開境界の安定性**: 境界での格子 Reynolds 数 `U/ν` による安定限界があります(構築時に分かる範囲で
  超えていれば警告が出ます)。緩和時間が 1/2 に近い計算ではスポンジ層を置いてください。

## 検証

計算結果を文献の値と照合し、その数値をドキュメントに記録してあります。たとえば

- 流路中の円柱まわりの流れの抗力・揚力・Strouhal 数と Schäfer & Turek (1996)
  ([Cylinder in a channel](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/cylinder_benchmark/))
- 側壁加熱キャビティの Nusselt 数と de Vahl Davis (1983)、Rayleigh–Bénard 対流の発生(臨界
  Rayleigh 数 1708)、一様流中の加熱円柱の Nusselt 数と Bharti ら (2007)、
  熱を伝える固体を置いたキャビティの Nusselt 数と House ら (1990)
  ([Heat transfer](https://hanafsky.com/LatticeBoltzmann.jl/dev/manual/heat_transfer/))
- 周期的に並んだ球の抗力と Zick & Homsy (1982)
  ([Three dimensions and GPUs](https://hanafsky.com/LatticeBoltzmann.jl/dev/tutorials/three_d_gpu/))
- 脈動する流路流れの Womersley 解への2次収束
  ([Boundaries and geometry](https://hanafsky.com/LatticeBoltzmann.jl/dev/manual/boundaries_geometry/))

検証の計算は [`scripts/`](scripts/)、実行結果つきの出力は [`notebooks/`](notebooks/) にあります。
文献の値と照合の状態(Ghia, Ghia & Shin (1982) との lid-driven cavity の比較を含む)は
[docs/references.md](docs/references.md)(英語)にまとめてあります。

## ライセンス

MIT。[LICENSE](LICENSE) を参照してください。
