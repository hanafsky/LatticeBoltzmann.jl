# # Compute gradients with the discrete adjoint and check them with finite differences
#
# In a periodic channel with an obstacle, compute the gradient of the kinetic energy after `nsteps` steps
# with respect to the body force and the kinematic viscosity with `adjoint_gradient`, and check it with
# `gradient_check` (comparison with central differences).
# The gradient at steady state is computed with `steady_adjoint` (section 2 below).
#
# The adjoint supports CPU `Array`, `streaming = TwoGrid()`, stationary walls, periodic boundaries,
# open boundaries and interpolated bounce-back (moving walls, sponge layers and turbulence models
# throw ArgumentError). BGK and TRT have hand-written VJPs and work with the package alone. Other
# collision operators need `using Enzyme` (package extension). This example uses TRT, so it does not.
#
# Runs in a few seconds. The gradients are checked in double precision.

using LatticeBoltzmann

nx, ny = 16, 12
ν = 0.1
F = (5e-4, 0.0)
solid(i, j) = j == 1 || j == ny || (6 <= i <= 8 && 4 <= j <= 7)   # top and bottom walls and a rectangular obstacle
make(op, force) = Simulation(D2Q9(), (nx, ny); collision = op, T = Float64, force, solid)

sim = make(TRT(; ν), F)
obj = KineticEnergy()
nsteps = 40

# ## 1. Unsteady: gradient of the objective after nsteps steps
#
# `adjoint_gradient` does not modify `sim`. `forward_objective` evaluates the same objective forward,
# with the body force or the collision operator replaced (used for the finite differences).

r = adjoint_gradient(sim, obj, nsteps)
cF = gradient_check(x -> forward_objective(sim, obj, nsteps; force = x), collect(F), collect(r.force);
                    direction = [0.8, 0.6], steps = [1e-5, 1e-6, 1e-7])
cν = gradient_check(x -> forward_objective(sim, obj, nsteps; collision = TRT(; ν = x)), ν, r.viscosity;
                    steps = [1e-4, 1e-5, 1e-6])

# `TRT(; ν = x)` keeps Λ = 3/16. `r.viscosity` is also the gradient at fixed Λ (viscosity_gradient), so the two can be compared.

# ## 2. Steady: gradient of the flow rate at steady state with respect to the body force
#
# `steady_adjoint` assumes that `sim` has already been run to steady state.

steady = make(TRT(; ν), F)
step!(steady, 4_000)
s = steady_adjoint(steady, FlowRate(1); tol = 1e-12)

# Compare with finite differences, rerunning to steady state with a slightly changed body force.

function steady_flow(force)
    other = make(TRT(; ν), force)
    step!(other, 4_000)
    return objective_value(other, FlowRate(1))
end
cs = gradient_check(steady_flow, collect(F), collect(s.force); direction = [1.0, 0.0], steps = [1e-6])

# Checks

minimum(cF.relative_error) < 1e-6 || error("the gradient with respect to the body force does not match finite differences: $(cF.relative_error)")
minimum(cν.relative_error) < 1e-6 || error("the gradient with respect to the viscosity does not match finite differences: $(cν.relative_error)")
s.converged || error("the steady adjoint iteration did not converge")
minimum(cs.relative_error) < 1e-5 || error("the steady gradient does not match finite differences: $(cs.relative_error)")
(; force = minimum(cF.relative_error), viscosity = minimum(cν.relative_error),
   steady = minimum(cs.relative_error), s.forward_residual)
