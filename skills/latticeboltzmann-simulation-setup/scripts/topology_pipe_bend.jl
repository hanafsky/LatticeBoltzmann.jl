# # トポロジー最適化の最小の例: 小さな pipe bend
#
# Brinkman 多孔度モデル(`brinkman`)、開境界の定常随伴、`TopologyDesign`、`topology_optimize!` を
# 通す最小の構成。左の壁の上側から入り、下の壁の右側から出る流路の形を、流体の体積率 0.25 の
# 制約のもとで、圧力損失が小さくなるように探す。設定は notebooks/20_topology_optimization.md の
# pipe bend(100×100)を 24×24 に縮めたもの。形の良し悪しは見ず、ループが動いて圧力損失が
# 下がることと、最後の設計が体積の制約を満たすことを確かめる。
#
# 数秒で終わる。随伴の対象なので CPU、`TwoGrid`、`T = Float64`、TRT(BGK と TRT は Enzyme なしで動く)。

using LatticeBoltzmann

n = 24                                   # 設計領域の節点数(1辺)
ν, U = 0.1, 0.02
lo, hi = 3 + round(Int, 0.7n), 2 + round(Int, 0.9n)   # 流入・流出の区間(辺に沿った添字)

# 添字 1 の行・列は壁、2 は流入・流出の節点を置く列(左)と行(下)、3 から n + 2 が設計領域。
# 右端と上端の n + 3 は壁(周期で添字 1 の壁と隣り合う)。

inlet(i, j) = i == 2 && lo <= j <= hi
outlet(i, j) = j == 2 && lo <= i <= hi
interior(i, j) = 3 <= i <= n + 2 && 3 <= j <= n + 2
inflow(i, j) = (t = (j - lo + 0.5) / (hi - lo + 1); (4U * t * (1 - t), 0.0))

sim = Simulation(D2Q9(), (n + 3, n + 3); collision = TRT(; ν), T = Float64,
                 brinkman = 0,                   # 多孔度モデルを有効にする(はじめは全部流体)
                 solid = (i, j) -> !(interior(i, j) || inlet(i, j) || outlet(i, j)),
                 velocity_bc = (i, j) -> inlet(i, j) ? inflow(i, j) : nothing,
                 density_bc = (i, j) -> outlet(i, j) ? 1.0 : nothing)

# 設計: 半径 2.5 の密度フィルタ、射影 β = 1、補間 αmax = 0.25、q = 0.1。流入と流出のすぐ内側の
# 2列は流体に固定する。目的関数は流入のすぐ内側の列の平均圧力(流出を基準にした圧力損失)。

near_inlet(i, j, d) = lo <= j <= hi && 1 <= i - 2 <= d
near_outlet(i, j, d) = lo <= i <= hi && 1 <= j - 2 <= d
design = TopologyDesign(sim; radius = 2.5, αmax = 0.25, q = 0.1,
                        fluid = (i, j) -> near_inlet(i, j, 2) || near_outlet(i, j, 2))
objective = pressure_objective(sim, (i, j) -> near_inlet(i, j, 1))

volume = 0.25
γ = fill(volume, size(sim))
history = topology_optimize!(γ, sim, objective, design; volume, iterations = 15,
                             steady = (; tol = 1e-7, maxsteps = 2000),
                             adjoint = (; tol = 1e-5, maxiter = 1000))

# 最後の設計を定常まで計算し直して評価する(`topology_optimize!` の履歴は更新前の値)。

steady_state!(sim; tol = 1e-9, maxsteps = 20_000)
final = objective_value(sim, objective)
initial = history.value[1]
V = volume_fraction(design, γ)

# 検査

final < 0.8 * initial || error("圧力損失が下がっていません: $initial → $final")
V <= volume + 0.02 || error("体積の制約を満たしていません: $V")
(; initial, final, V)
