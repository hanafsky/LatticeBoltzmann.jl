---
name: latticeboltzmann-quickstart
description: LatticeBoltzmann.jl(格子ボルツマン法、LBM)で流れの計算を初めて書くときの入門。Simulation の組み立て、step!、velocity / density、write_vti、格子単位(ν と τ、Re、Mach 数)、物理単位との換算(UnitConverter、to_lattice / to_physical)、CPU と GPU(Metal / CUDA)の切り替え。Use when writing a first lattice Boltzmann simulation with LatticeBoltzmann.jl.
metadata:
  compat: "LatticeBoltzmann 0.2"
---

# LatticeBoltzmann.jl 入門

格子ボルツマン法の流体ソルバー。同じカーネルが2次元・3次元、CPU・GPU(KernelAbstractions)で動く。
このスキルは最小の計算を正しく組むためのもの。格子・衝突演算子・境界・形状・スカラー場・随伴の
選び方は `latticeboltzmann-simulation-setup`、発散や結果のずれは `latticeboltzmann-troubleshooting` を読む。

API の正は docstring(`?Simulation`)。このスキルと食い違ったら docstring に従う。
`notebooks/`、`benchmark/`、`docs/`、番号つきの `scripts/NN_…` はパッケージのリポジトリにある
(インストール済みなら `pkgdir(LatticeBoltzmann)` の下、または GitHub の hanafsky/LatticeBoltzmann.jl)。

## インストール

```julia
using Pkg
Pkg.add(url = "https://github.com/hanafsky/LatticeBoltzmann.jl")   # 未登録のパッケージ
```

依存を足すのは利用者の操作。エージェントは環境を変えずに、必要なコマンドを利用者に伝える。

## 最小の例: 平行平板間の Poiseuille 流れ

```julia
using LatticeBoltzmann

nx, ny = 4, 18
wall(i, j) = j == 1 || j == ny              # 上下の端の節点を固体にする

sim = Simulation(D2Q9(), (nx, ny);
                 collision = TRT(ν = 0.1),  # 衝突演算子(必須)
                 force = (1e-5, 0),         # 一様な体積力
                 solid = wall)

step!(sim, 10_000)

u = velocity(sim)   # 大きさ (nx, ny, 2) の Array。固体節点には壁の速度
ρ = density(sim)    # 大きさ (nx, ny) の Array
```

解析解と比べる検証つきの版は
`latticeboltzmann-simulation-setup/scripts/poiseuille_channel.jl` にある。

## `Simulation` の要点

`Simulation(lattice, dims; collision, kwargs...)`。よく使うキーワード:

| キーワード | 既定 | 意味 |
|---|---|---|
| `collision` | 必須 | `BGK(ν = …)`、`TRT(ν = …)` など。`τ = …` でも指定できる(`τ = 3ν + 1/2`) |
| `T` | `Float32` | 計算の精度。解析解との比較や検証は `T = Float64` |
| `backend` | `CPU()` | `MetalBackend()`、`CUDABackend()` |
| `force` | zero | Body force. A tuple of length `D` is uniform; an array `(dims..., D)` or a function of the indices returning a tuple is per node. Change it between steps with `set_force!(sim, F)` |
| `solid` | なし | 固体節点。`Bool` 配列か、添字 `(i, j[, k])` を受けて `Bool` を返す関数 |
| `wall_velocity` | 静止 | 固体節点の壁の速度。添字を受けて速度のタプルを返す関数 |
| `velocity`, `density` | 静止、1 | 初期場。添字を受ける関数(`density` は数でもよい) |
| `shape`, `grid` | なし | 曲がった壁(SDF やメッシュ)と、その座標と節点の対応 |
| `brinkman` | なし | 多孔度モデルの逆透過率 `α`(`0 ≤ α < 2`)。トポロジー最適化に使う |
| `velocity_bc`, `density_bc` | なし | 開境界。境界の節点なら値、そうでなければ `nothing` を返す関数 |

- 領域の端は周期境界。周期でない境界は固体節点か開境界で作る。
- halfway bounce-back の壁は固体節点と流体節点の**中間**にある。上の例の流路幅は `ny - 2`。
- 関数で与える引数は添字(1始まりの整数)を受け取る。物理座標が要るときは `Grid` を使う。

## 結果の取り出しと出力

- `velocity(sim)`、`density(sim)`: ホストの `Array`(GPU でも)。構築直後は与えた初期場、
  `n` ステップ後は時刻 `n` の場。
- `issolid(sim)`: 固体節点の `Bool` 配列。
- `wall_force(sim, body)`: 物体にかかる力(格子単位)。`body` は物体の固体節点を選ぶ `Bool` 配列か関数。
- `write_vti("out.vti", sim)`: ParaView 用の `.vti`。時系列は `write_vti` を繰り返し、
  `write_pvd("out.pvd", files, times)` で索引を書く。

```julia
files, times = String[], Int[]
for n in 1:10
    step!(sim, 1_000)
    push!(files, write_vti("out/step_$n.vti", sim))
    push!(times, sim.nsteps)
end
write_pvd("out/series.pvd", files, times)
```

## 格子単位で考える

入力はすべて格子単位(格子幅 1、時間刻み 1)。物理単位からは無次元数を合わせて決める。

1. 代表長さ `L` を格子数で決める(例: 円柱の直径 20 格子)。
2. 代表流速 `U` を `|u| ≲ 0.1` に収まるように決める(音速は `1/√3`、Mach 数 `U√3`)。
   圧縮性の誤差は流速の2乗に比例する(notebooks/07_cylinder_drag.md: 流入速度を半分にするごとに
   抗力係数の変化がほぼ4分の1に減った)。
3. 動粘性係数を Reynolds 数から `ν = U L / Re`。緩和時間は `τ = 3ν + 1/2`。
4. `τ` が 1/2 に近い(`ν` が小さい)ほど不安定になる。そのときは格子を細かくして `L` を増やすか、
   衝突演算子を替える(`latticeboltzmann-simulation-setup`)。

例: Re = 20、直径 `L = 10`、平均流速 `U = 0.04` → `ν = 0.02`、`τ = 0.56`。

### From physical units (`UnitConverter`)

`UnitConverter` does the steps above from SI inputs. Give the characteristic length, velocity,
kinematic viscosity, density and the cells per length, plus exactly one of `u_lattice` (or `Ma`;
acoustic scaling) and `τ` (diffusive scaling). It warns when `u_lattice > 0.1` or `τ < 0.51`.

```julia
# water past a 1 cm cylinder at 1 cm/s (Re = 100), 20 cells across the diameter
uc = UnitConverter(D2Q9(); L = 0.01, U = 0.01, ν = 1.0e-6, ρ = 1000.0, N = 20, u_lattice = 0.05)
uc.Δx, uc.Δt, uc.τ, uc.Re                         # 5e-4 m, 2.5e-3 s, 0.53, 100
sim = Simulation(D2Q9(), (400, 100); collision = TRT(ν = viscosity(uc)))
nsteps = round(Int, to_lattice(uc, :time, 10.0))  # steps for 10 s
u = to_physical(uc, :velocity, velocity(sim))     # m/s
p = to_physical(uc, :pressure, (density(sim) .- 1) ./ 3)   # gauge pressure, Pa
```

- `:force` converts `wall_force` (N in 3D, N per metre of depth in 2D); the `force` keyword of
  `Simulation` is a `:force_density` (N/m³). The other kinds are listed in `?to_physical`.
- `scalar_parameters(uc, κ)` gives the lattice `κ` of a `ScalarField` and `Pe`, `Sc`.
- Inputs are plain numbers in SI units (no Unitful.jl quantities yet).

## バックエンドと精度

```julia
using LatticeBoltzmann, Metal                    # CUDA なら using CUDA と CUDABackend()
sim = Simulation(D3Q19(), (128, 128, 128); collision = TRT(ν = 0.01), backend = MetalBackend())
```

- GPU は `Float32`(既定)で使う。Metal は Float64 を扱えない(notebooks/01_d2q9_poiseuille.md)。
- Metal.jl / CUDA.jl は LatticeBoltzmann の依存ではない。利用者の環境に入れてもらう。
- 動作を確認しているのは CPU と Metal。CUDA の経路は記録が少ない(`latticeboltzmann-troubleshooting`)。
- `streaming = EsotericPull()` で分布のメモリが半分になる(制約は `latticeboltzmann-simulation-setup`)。

## 動く壁

```julia
U = 0.05
sim = Simulation(D2Q9(), (64, 64); collision = TRT(ν = 0.032),
                 solid = (i, j) -> i == 1 || i == 64 || j == 1 || j == 64,
                 wall_velocity = (i, j) -> j == 64 ? (U, 0) : nothing)   # 蓋が動く cavity
step!(sim, 20_000)
```

時間とともに変わる壁は、ステップの合間に `set_wall_velocity!(sim, f)` で入れ直す
(`sim.u` を直接書き換えない)。
