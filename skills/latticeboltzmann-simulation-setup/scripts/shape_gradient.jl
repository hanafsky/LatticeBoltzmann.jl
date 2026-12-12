# # 形状のパラメータについての抗力の勾配(経路A: 多孔度、経路B: 補間 bounce-back)
#
# 流路(速度流入・密度流出)の中の、面積を保つ Fourier の星形 `FourierShape` の物体について、
# 非定常の抗力の、形のパラメータ `p = (a₂, a₃, a₄, a₅)` についての勾配を随伴で求め、中心差分で確かめる。
#
# - 経路A: SDF → 平滑な指示関数 → Brinkman の逆透過率(`ShapeDesign`、`inverse_permeability`)。
#   目的関数は物体が受ける抵抗力の和 `BrinkmanForce`。`design_gradient` で `brinkman_field` を `p` に連鎖。
# - 経路B: SDF → 壁までの距離 `qw` → 補間 bounce-back(`shape`)。目的関数は `wall_force_objective`
#   (補間の計算では `InterpolatedWallForce`)。`wall_distance_gradient` で `wall_distance_field` を `p` に連鎖。
#   勾配は固体節点の配置を固定したもの。差分の両側で配置が変わらないことも確かめる。
#
# 小さな流路(物体の直径 6)なので数秒で終わる。最適化までの例はリポジトリの scripts/22_shape_optimization.jl。

using LatticeBoltzmann

R = 3.0
Db = 2R
H = round(Int, 4.1Db)
nx, ny = round(Int, 8Db) + 1, H + 2
umax = 0.075
ν = (2umax / 3) * Db / 20                         # Re = 20(平均速度と直径で)
grid = Grid((nx, ny); origin = (-0.5, -1.0))      # 節点 (i, j) の中心は (i - 1, j - 1.5)
center = (3Db, H / 2)
wall(i, j) = j == 1 || j == ny
profile(j) = 4umax * (j - 1.5) * (H - (j - 1.5)) / H^2
inflow(i, j) = i == 1 && !wall(i, j) ? (profile(j), 0.0) : nothing
outflow(i, j) = i == nx && !wall(i, j) ? 1.0 : nothing
common = (; collision = TRT(; ν), T = Float64, solid = wall, velocity_bc = inflow, density_bc = outflow,
          velocity = (i, j) -> wall(i, j) ? (0.0, 0.0) : (profile(j), 0.0))

family = FourierBody(center, R)                   # p -> FourierShape(center, R, p)。面積は π R² のまま
porous = Simulation(D2Q9(), (nx, ny); common..., brinkman = 0)
design = ShapeDesign(family, porous; grid, width = 1, αmax = 1.5)
near(i, j) = abs(i - 1 - center[1]) < 3R && abs(j - 1.5 - center[2]) < 3R

p = [0.15, 0.05, -0.04, 0.02]
dir = [0.6, -0.3, 0.5, 0.55]
dir ./= sqrt(sum(abs2, dir))
N = 120

# ## 経路A: 多孔度

set_inverse_permeability!(porous, inverse_permeability(design, p))
step!(porous, 200)
objA = BrinkmanForce(1; region = near)
rA = adjoint_gradient(porous, objA, N)
gA = design_gradient(design, p, rA.brinkman_field)
cA = gradient_check(x -> forward_objective(porous, objA, N; brinkman = inverse_permeability(design, x)), p, gA;
                    direction = dir, steps = [1e-4, 1e-5, 1e-6])

# ## 経路B: 補間 bounce-back

sharp = Simulation(D2Q9(), (nx, ny); common..., grid, shape = family(p))
step!(sharp, 200)
body = issolid(sharp) .& design.active             # 物体の固体節点(流路の壁を除く)
objB = wall_force_objective(sharp, body, 1)
rB = adjoint_gradient(sharp, objB, N)
gB = wall_distance_gradient(design, p, sharp, rB.wall_distance_field)
function JB(x)
    qw = wall_distances(design, x, sharp)          # 配置が p の形と変われば ArgumentError
    return forward_objective(sharp, wall_force_objective(sharp, body, 1; wall_distance = qw), N; wall_distance = qw)
end
stepsB = [1e-4, 1e-5, 1e-6]
cB = gradient_check(JB, p, gB; direction = dir, steps = stepsB)
same = all(h -> body_mask(design, p .+ h .* dir) == body && body_mask(design, p .- h .* dir) == body, stepsB)

# 検査

minimum(cA.relative_error) < 1e-6 || error("経路Aの勾配が差分と合いません: $(cA.relative_error)")
minimum(cB.relative_error) < 1e-6 || error("経路Bの勾配が差分と合いません: $(cB.relative_error)")
same || error("差分の両側で固体節点の配置が変わりました")
(; porous = minimum(cA.relative_error), sharp = minimum(cB.relative_error))
