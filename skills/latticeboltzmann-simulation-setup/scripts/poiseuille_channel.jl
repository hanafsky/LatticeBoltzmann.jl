# # Poiseuille flow between parallel plates (driven by a body force, periodic boundaries, solid-node walls)
#
# The smallest simulation with validation. The flow direction (x) is periodic, and the top and bottom rows of
# nodes are solid. The walls are halfway between the solid and fluid nodes, so the channel width is `H = ny - 2`
# and the distance from the wall is `y = j - 3/2`. The analytical solution is `u(y) = F y (H - y) / (2ν)`.
#
# The dims are chosen so that it runs in a few seconds. At the end, the error against the analytical solution is checked.

using LatticeBoltzmann

nx, ny = 4, 18
H = ny - 2
ν = 0.1
F = 1e-5
wall(i, j) = j == 1 || j == ny

sim = Simulation(D2Q9(), (nx, ny);
                 collision = TRT(ν = ν),   # with TRT (default Λ = 3/16) the wall position does not depend on τ
                 T = Float64,              # default is Float32. Use Float64 to compare with the analytical solution
                 force = (F, 0),
                 solid = wall)

# Run for several viscous time scales H²/ν to reach steady state.

step!(sim, 8_000)

u = velocity(sim)                        # shape (nx, ny, 2)
exact(j) = F * (j - 1.5) * (H - (j - 1.5)) / (2ν)
umax = F * H^2 / (8ν)
err = maximum(abs(u[1, j, 1] - exact(j)) for j in 2:ny-1) / umax

# Checks: with TRT (Λ = 3/16) the wall is exactly halfway between nodes, so the error is only rounding error
# and the remaining convergence error. The Mach number guideline |u| ≲ 0.1 is also met.

err < 1e-3 || error("the Poiseuille error is too large: $err")
umax < 0.1 || error("the velocity is too large: $umax")
(; err, umax)
