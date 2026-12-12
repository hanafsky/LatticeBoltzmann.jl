# ベンチマーク

`mlups.jl` は1秒あたりの節点更新数(MLUPS、百万節点更新/秒)を測る。計測は BenchmarkTools の
最良値で、`step!` がデバイスを同期してから戻るので GPU でも待ち時間を含む。

リポジトリのルートで `julia --project=scripts -t auto` を起動して使う。環境には BenchmarkTools が
要る。CPU は常に測り、Metal か CUDA が環境に入っていて使えるなら、それも測る(CUDA の経路は
NVIDIA のマシンでまだ実行していない)。

```julia
include("benchmark/mlups.jl")          # 既定のケースを全部測る
measure_mlups(D3Q19(), (120, 120, 120); collision = TRT(ν = 0.05), streaming = EsotericPull())
```

## 記録

Apple M2(性能コア4スレッド)、Julia 1.12.5、KernelAbstractions 0.10.9、Metal 1.13.0、
BenchmarkTools 1.8.0、
2026-12-12 計測。BGK、壁なしの周期領域。単位は MLUPS。

| バックエンド | 格子 | 寸法 | 精度 | TwoGrid | EsotericPull |
|---|---|---|---|---|---|
| CPU | D2Q9 | 1000² | Float32 | 343 | 281 |
| CPU | D2Q9 | 1000² | Float64 | 183 | 131 |
| CPU | D2Q9 | 1024² | Float32 | 190 | 256 |
| CPU | D2Q9 | 1024² | Float64 | 128 | 100 |
| CPU | D3Q19 | 120³ | Float32 | 93 | 120 |
| CPU | D3Q19 | 120³ | Float64 | 63 | 58 |
| CPU | D3Q19 | 128³ | Float32 | 53 | 82 |
| CPU | D3Q19 | 128³ | Float64 | 34 | 39 |
| Metal | D2Q9 | 1000² | Float32 | 1210 | 1207 |
| Metal | D2Q9 | 1024² | Float32 | 1229 | 1201 |
| Metal | D3Q19 | 120³ | Float32 | 548 | 567 |
| Metal | D3Q19 | 128³ | Float32 | 570 | 580 |

## 分かっていること

- CPU の `TwoGrid` は、寸法が2の冪(1024²、128³)だと約半分の速度になる。分布の各方向の配列が
  同じキャッシュセットに重なるためと推測しているが、確かめていない。寸法を2の冪から
  ずらせば避けられる。`EsotericPull` は影響が小さい。
- CPU の倍精度では `EsotericPull` が `TwoGrid` より遅い場合がある(D2Q9 1000² の BGK)。原因は未調査。
- 動く壁のある計算は、CPU では分岐が入るためベクトル化されず、静止壁の計算より遅い。
- 他のコードとの比較値は載せていない。引用するなら原典と照合してからにする。
