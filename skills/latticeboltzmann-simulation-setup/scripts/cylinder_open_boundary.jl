# # 流路の中の円柱: 開境界、補間 bounce-back、抗力
#
# Schäfer-Turek 2D-1(Re = 20、定常)を粗い格子(円柱の直径 10 格子)で計算する。
# 流路 2.2 × 0.41、円柱の直径 0.1、中心 (0.2, 0.2)。流入は放物線、流出は密度固定。
# 抗力係数 `C_D = 2 F_x / (ρ Ū² D)` の参照値は 5.5795。同じ設定の記録
# (notebooks/07_cylinder_drag.md)では、この格子で 5.68 前後(残りの差は格子と圧縮性の誤差)。
#
# 数秒で終わる。最後に参照値との差を確かめる。

using LatticeBoltzmann

N = 10                         # 円柱の直径(格子単位)
H = 41                         # 流路の幅(壁の間、4.1 D)
nx, ny = 22N + 1, H + 2
umax = 0.06                    # 流入の最大流速(格子単位)。Mach 数の目安 |u| ≲ 0.1
ū = 2umax / 3                  # 平均流速
ν = ū * N / 20                 # Re = Ū D / ν = 20

# 節点 (i, j) の中心が物理座標 (i - 1, j - 1.5) になるように原点をずらす。
# 流入の節点が x = 0、壁(固体節点との中間)が y = 0 と y = H に来る。

grid = Grid((nx, ny); origin = (-0.5, -1.0))
wall(i, j) = j == 1 || j == ny
profile(i, j) = (4umax * (j - 1.5) * (H - (j - 1.5)) / H^2, 0.0)

sim = Simulation(D2Q9(), (nx, ny);
                 collision = TRT(ν = ν),
                 T = Float64,
                 grid,
                 shape = Sphere((2.0N, 2.0N), N / 2),   # 円柱。shape があると補間 bounce-back
                 solid = wall,                           # 上下の壁(halfway)
                 velocity = profile,                     # 初期場
                 velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? profile(i, j) : nothing,
                 density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing)

# 力を測る物体は、円柱のまわりの箱と固体節点の積で選ぶ(上下の壁を含めない)。

body = issolid(sim) .& [abs(i - 1 - 2N) <= N && abs(j - 1.5 - 2N) <= N for i in 1:nx, j in 1:ny]

cd = Float64[]
for _ in 1:20
    step!(sim, 1_000)
    Fx, Fy = wall_force(sim, body)      # 格子単位の力(1ステップあたりの運動量)
    push!(cd, 2Fx / (ū^2 * N))
end

# 検査: 定常に近づいていて、参照値と 5% 以内。

change = abs(cd[end] - cd[end-1])
rel = abs(cd[end] - 5.5795) / 5.5795
change < 0.02 || error("抗力係数が定常になっていません: 変化 $change")
rel < 0.05 || error("抗力係数が参照値から外れています: C_D = $(cd[end])")
(; cd = cd[end], rel)
