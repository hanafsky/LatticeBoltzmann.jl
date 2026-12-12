# 空間に依存する力・線形摩擦と、参照データの粗視化

強制 Kolmogorov 流れのような、場所で変わる体積力と一様な摩擦のある周期流れを組み、高解像度の結果を
粗い格子へ写して比べる道具。データセットの仕様は docs/reference_data.md、生成と解析は
scripts/27_reference_data.jl と notebooks/27。

## 空間に依存する力と摩擦

`force` に、添字を受けて長さ `D` のタプルを返す関数か、`(格子寸法..., D)` の配列を渡す。一様な力は
これまでどおりタプル。`friction = γ` は流体節点に `-γ ρ u` を掛ける(`0 ≤ γ < 2`、格子単位)。

```julia
using LatticeBoltzmann
n = 64
g = kolmogorov_force(n; k = 4, amplitude = 1e-5)   # g_x = A sin(k y_j)、y_j = (j - 1/2) 2π/n
sim = Simulation(D2Q9(), (n, n); collision = Cumulant(ν = 1e-3), force = g, friction = 1e-4)
step!(sim, 1000)
body_force(sim)                                      # 節点ごとの力(一様な部分を除く)
```

- 力は Guo forcing で入り、摩擦は速度について陰的に(閉じた式で)解く。`velocity(sim)` は力の半分を
  引いた、時刻 `n` の速度を返す。
- 併用: `Smagorinsky`、`sponge`、`EsotericPull`、GPU は可。`WALE`、開境界、`brinkman`、随伴、
  `DistributedSimulation` は不可(`ArgumentError`)。場所で変わる摩擦は `brinkman`(一様な力とだけ併用)。
- 一様な `force` だけで `friction = 0` の計算は、これまでとビット単位で同じ。

## 粗視化と比較の道具(2次元の周期領域)

| 関数 | 内容 |
|---|---|
| `block_average(A, r; D = 2)` | 先頭 `D` 次元の `r^D` 節点の平均 |
| `coarse_grain(ρ, u, r)` | `ρ̄ = ⟨ρ⟩`、`ū = ⟨ρu⟩/⟨ρ⟩`。質量と運動量を保つ |
| `fourier_resample(A, n)` | 打ち切ったフーリエ級数をセル中心で評価(粗視化にも補間にも) |
| `vorticity(u)` | 2次の中心差分の渦度(格子幅 1) |
| `vorticity_correlation(a, b)` | `Σab/√(Σa² Σb²)` |
| `decorrelation_time(t, c; threshold = 0.95)` | 相関が初めて閾値を下回る時刻 |
| `energy_spectrum(u)` | 殻ごとの `|û|²/2`(`sum(E) = mean(|u|²)/2`) |
| `random_velocity_field(n; seed, k0, urms)` | 発散のない乱数の速度場(SplitMix64、版によらず同じ) |
| `write_fields(prefix, data; metadata)` / `read_fields(prefix)` | Float32 LE の生のバイト列 + JSON |
| `distribution(sim)` / `set_distribution!(sim, f)` | 分布の取り出しと置き換え(`TwoGrid` だけ) |

位置はすべてセル中心 `(j - 1/2) L / n` の約束。細かい格子の `r × r` のブロックの中心が粗い格子の節点に
重なる。粗い格子の計算は、粗視化した `(ρ, u)` を `density` と `velocity` に渡して
(`nonequilibrium = true` の既定のまま)始めると初期層が小さい(notebooks/27 の4節)。
