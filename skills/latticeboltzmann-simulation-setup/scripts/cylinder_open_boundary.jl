# # Cylinder in a channel: open boundaries, interpolated bounce-back, drag
#
# Compute Schäfer-Turek 2D-1 (Re = 20, steady) on a coarse lattice (cylinder diameter 10 lattice units).
# Channel 2.2 × 0.41, cylinder diameter 0.1, center (0.2, 0.2). Parabolic inflow, fixed-density outflow.
# The reference value of the drag coefficient `C_D = 2 F_x / (ρ Ū² D)` is 5.5795. The record of the same setup
# (notebooks/07_cylinder_drag.md) gives about 5.68 on this lattice (the remaining difference is lattice and compressibility error).
#
# Runs in a few seconds. At the end, the difference from the reference value is checked.

using LatticeBoltzmann

N = 10                         # cylinder diameter (lattice units)
H = 41                         # channel width (between the walls, 4.1 D)
nx, ny = 22N + 1, H + 2
umax = 0.06                    # maximum inflow velocity (lattice units). Mach number guideline |u| ≲ 0.1
ū = 2umax / 3                  # mean velocity
ν = ū * N / 20                 # Re = Ū D / ν = 20

# Shift the origin so that the center of node (i, j) is at physical coordinates (i - 1, j - 1.5).
# The inflow nodes are at x = 0, and the walls (halfway to the solid nodes) are at y = 0 and y = H.

grid = Grid((nx, ny); origin = (-0.5, -1.0))
wall(i, j) = j == 1 || j == ny
profile(i, j) = (4umax * (j - 1.5) * (H - (j - 1.5)) / H^2, 0.0)

sim = Simulation(D2Q9(), (nx, ny);
                 collision = TRT(ν = ν),
                 T = Float64,
                 grid,
                 shape = Sphere((2.0N, 2.0N), N / 2),   # cylinder. With shape, interpolated bounce-back
                 solid = wall,                           # top and bottom walls (halfway)
                 velocity = profile,                     # initial field
                 velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? profile(i, j) : nothing,
                 density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing)

# Select the body for the force as the intersection of a box around the cylinder and the solid nodes (excluding the top and bottom walls).

body = issolid(sim) .& [abs(i - 1 - 2N) <= N && abs(j - 1.5 - 2N) <= N for i in 1:nx, j in 1:ny]

cd = Float64[]
for _ in 1:20
    step!(sim, 1_000)
    Fx, Fy = wall_force(sim, body)      # force in lattice units (momentum per step)
    push!(cd, 2Fx / (ū^2 * N))
end

# Checks: close to steady, and within 5% of the reference value.

change = abs(cd[end] - cd[end-1])
rel = abs(cd[end] - 5.5795) / 5.5795
change < 0.02 || error("the drag coefficient has not reached steady state: change $change")
rel < 0.05 || error("the drag coefficient is off the reference value: C_D = $(cd[end])")
(; cd = cd[end], rel)
