# # Gradient of the drag with respect to shape parameters (route A: porosity, route B: interpolated bounce-back)
#
# For a body shaped as an area-preserving Fourier star `FourierShape` in a channel (velocity inflow, density outflow),
# compute with the adjoint the gradient of the unsteady drag with respect to the shape parameters `p = (a₂, a₃, a₄, a₅)`,
# and check it with central differences.
#
# - Route A: SDF → smooth indicator function → Brinkman inverse permeability (`ShapeDesign`, `inverse_permeability`).
#   The objective is the total drag force on the body, `BrinkmanForce`. `design_gradient` chains `brinkman_field` to `p`.
# - Route B: SDF → distance to the wall `qw` → interpolated bounce-back (`shape`). The objective is `wall_force_objective`
#   (`InterpolatedWallForce` for interpolated simulations). `wall_distance_gradient` chains `wall_distance_field` to `p`.
#   The gradient is taken with the layout of solid nodes fixed. We also check that the layout does not change on either
#   side of the finite difference.
#
# The channel is small (body diameter 6), so it runs in a few seconds. For a full optimization example, see
# scripts/22_shape_optimization.jl in the repository.

using LatticeBoltzmann

R = 3.0
Db = 2R
H = round(Int, 4.1Db)
nx, ny = round(Int, 8Db) + 1, H + 2
umax = 0.075
ν = (2umax / 3) * Db / 20                         # Re = 20 (from the mean velocity and the diameter)
grid = Grid((nx, ny); origin = (-0.5, -1.0))      # the center of node (i, j) is (i - 1, j - 1.5)
center = (3Db, H / 2)
wall(i, j) = j == 1 || j == ny
profile(j) = 4umax * (j - 1.5) * (H - (j - 1.5)) / H^2
inflow(i, j) = i == 1 && !wall(i, j) ? (profile(j), 0.0) : nothing
outflow(i, j) = i == nx && !wall(i, j) ? 1.0 : nothing
common = (; collision = TRT(; ν), T = Float64, solid = wall, velocity_bc = inflow, density_bc = outflow,
          velocity = (i, j) -> wall(i, j) ? (0.0, 0.0) : (profile(j), 0.0))

family = FourierBody(center, R)                   # p -> FourierShape(center, R, p). The area stays π R²
porous = Simulation(D2Q9(), (nx, ny); common..., brinkman = 0)
design = ShapeDesign(family, porous; grid, width = 1, αmax = 1.5)
near(i, j) = abs(i - 1 - center[1]) < 3R && abs(j - 1.5 - center[2]) < 3R

p = [0.15, 0.05, -0.04, 0.02]
dir = [0.6, -0.3, 0.5, 0.55]
dir ./= sqrt(sum(abs2, dir))
N = 120

# ## Route A: porosity

set_inverse_permeability!(porous, inverse_permeability(design, p))
step!(porous, 200)
objA = BrinkmanForce(1; region = near)
rA = adjoint_gradient(porous, objA, N)
gA = design_gradient(design, p, rA.brinkman_field)
cA = gradient_check(x -> forward_objective(porous, objA, N; brinkman = inverse_permeability(design, x)), p, gA;
                    direction = dir, steps = [1e-4, 1e-5, 1e-6])

# ## Route B: interpolated bounce-back

sharp = Simulation(D2Q9(), (nx, ny); common..., grid, shape = family(p))
step!(sharp, 200)
body = issolid(sharp) .& design.active             # solid nodes of the body (excluding the channel walls)
objB = wall_force_objective(sharp, body, 1)
rB = adjoint_gradient(sharp, objB, N)
gB = wall_distance_gradient(design, p, sharp, rB.wall_distance_field)
function JB(x)
    qw = wall_distances(design, x, sharp)          # ArgumentError if the layout differs from that of the shape at p
    return forward_objective(sharp, wall_force_objective(sharp, body, 1; wall_distance = qw), N; wall_distance = qw)
end
stepsB = [1e-4, 1e-5, 1e-6]
cB = gradient_check(JB, p, gB; direction = dir, steps = stepsB)
same = all(h -> body_mask(design, p .+ h .* dir) == body && body_mask(design, p .- h .* dir) == body, stepsB)

# Checks

minimum(cA.relative_error) < 1e-6 || error("the route A gradient does not match finite differences: $(cA.relative_error)")
minimum(cB.relative_error) < 1e-6 || error("the route B gradient does not match finite differences: $(cB.relative_error)")
same || error("the layout of solid nodes changed on a side of the finite difference")
(; porous = minimum(cA.relative_error), sharp = minimum(cB.relative_error))
