# LatticeBoltzmann

> **書き直し中です。** 旧実装はタグ [`v0.1.0`](https://github.com/hanafsky/LatticeBoltzmann.jl/tree/v0.1.0) に残してあります。
> 計画は [マイルストーン](https://github.com/hanafsky/LatticeBoltzmann.jl/milestones) を参照してください。

[![CI](https://github.com/hanafsky/LatticeBoltzmann.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/hanafsky/LatticeBoltzmann.jl/actions/workflows/CI.yml)

## 概要

格子ボルツマン法(LBM)の流体ソルバーです。[KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl) で書かれた同じカーネルが、2次元・3次元、CPU・GPUで動きます。

## 現状(Phase 2)

- 格子: D2Q9、D3Q19、D3Q27
- 衝突演算子: BGK、TRT
- 外力: Guoの方法による一様な体積力
- 境界: 領域の端は周期境界。壁は固体節点で作るhalfway bounce-back(動く壁に対応)
- バックエンド: CPUとMetalで動作を確認
- streaming: 配列2本の `TwoGrid()`(既定)と、配列1本をその場で書き換える `EsotericPull()`
- 単精度: 分布を重みを引いた形で持ち、Float32でも丸め誤差が流速の大きさに依らない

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

精度は `T = Float64`(既定は `Float32`)、バックエンドは `backend = MetalBackend()`(Metal.jl を別途読み込む)のようにキーワード引数で指定します。`streaming = EsotericPull()` を渡すと、分布に使うメモリが半分になります。動く壁は `wall_velocity` に、添字を受けて速度のタプルを返す関数を渡します。
