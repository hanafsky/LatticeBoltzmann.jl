# # Minimal topology optimization example: a small pipe bend
#
# The minimal setup that goes through the Brinkman porosity model (`brinkman`), the steady adjoint with open
# boundaries, `TopologyDesign` and `topology_optimize!`. Find the shape of a channel that enters at the upper part
# of the left wall and leaves at the right part of the bottom wall, minimizing the pressure loss under a fluid
# volume fraction constraint of 0.25. The setup is the pipe bend (100×100) of notebooks/20_topology_optimization.md
# shrunk to 24×24. We do not judge the quality of the shape; we check that the loop runs and lowers the pressure
# loss, and that the final design satisfies the volume constraint.
#
# Runs in a few seconds. Because the adjoint is used: CPU, `TwoGrid`, `T = Float64`, TRT (BGK and TRT work without Enzyme).

using LatticeBoltzmann

n = 24                                   # number of nodes in the design domain (per side)
ν, U = 0.1, 0.02
lo, hi = 3 + round(Int, 0.7n), 2 + round(Int, 0.9n)   # inflow/outflow range (indices along the side)

# Row/column index 1 is wall, 2 is the column (left) and row (bottom) holding the inflow/outflow nodes,
# and 3 to n + 2 is the design domain. Index n + 3 at the right and top ends is wall (periodically adjacent
# to the wall at index 1).

inlet(i, j) = i == 2 && lo <= j <= hi
outlet(i, j) = j == 2 && lo <= i <= hi
interior(i, j) = 3 <= i <= n + 2 && 3 <= j <= n + 2
inflow(i, j) = (t = (j - lo + 0.5) / (hi - lo + 1); (4U * t * (1 - t), 0.0))

sim = Simulation(D2Q9(), (n + 3, n + 3); collision = TRT(; ν), T = Float64,
                 brinkman = 0,                   # enable the porosity model (all fluid at first)
                 solid = (i, j) -> !(interior(i, j) || inlet(i, j) || outlet(i, j)),
                 velocity_bc = (i, j) -> inlet(i, j) ? inflow(i, j) : nothing,
                 density_bc = (i, j) -> outlet(i, j) ? 1.0 : nothing)

# Design: density filter of radius 2.5, projection β = 1, interpolation αmax = 0.25, q = 0.1. The 2 columns
# just inside the inflow and the outflow are fixed to fluid. The objective is the mean pressure on the column
# just inside the inflow (the pressure loss relative to the outflow).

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

# Rerun the final design to steady state and evaluate it (the history of `topology_optimize!` holds the values before each update).

steady_state!(sim; tol = 1e-9, maxsteps = 20_000)
final = objective_value(sim, objective)
initial = history.value[1]
V = volume_fraction(design, γ)

# Checks

final < 0.8 * initial || error("the pressure loss did not decrease: $initial → $final")
V <= volume + 0.02 || error("the volume constraint is not satisfied: $V")
(; initial, final, V)
