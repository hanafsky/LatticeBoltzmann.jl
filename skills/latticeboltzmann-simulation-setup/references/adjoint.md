# Discrete adjoint (gradients, sensitivity analysis)

The discrete adjoint gives the gradient of an objective with respect to the initial state, the uniform force,
the relaxation rates (kinematic viscosity), the per-node inverse permeability (`brinkman`) and the scalars of the
collision operator (`Λ` of `TRT`, the `Smagorinsky` constant `C`). Topology optimization built on it is in
references/topology.md. Identifying parameters from an observed velocity field is in "Parameter identification" below.

## Supported setups

CPU `Array`, `streaming = TwoGrid()`, stationary walls, periodic boundaries, open boundaries (`velocity_bc` / `density_bc`),
`brinkman`, interpolated bounce-back (`shape`), `Smagorinsky`. `sponge` and `WALE` (reads the velocity of neighbouring nodes) are not supported.
Moving walls, `EsotericPull` and GPU all give `ArgumentError` (GPU is stopped by the check `sim.f isa Array`. The adjoint on GPU has
not been tried). With interpolated bounce-back, the adjoint also returns `wall_distance_field`, the sensitivity with respect to the
per-link wall distance `qw` (for the force on the body, `wall_force_objective` returns `InterpolatedWallForce`. The chain rule to the
shape parameters is in references/shape-optimization.md). With interpolated bounce-back, `steady_adjoint` gives
`ArgumentError` if some fluid is not connected to a density boundary (interpolation does not conserve mass exactly).

Notes for simulations with open boundaries:

- No gradient is computed with respect to the prescribed velocity and density.
- A body force cannot be applied, so evaluating with a replaced `force` gives `ArgumentError`. The returned `force` and
  `force_field` are a hypothetical sensitivity "if a force were added at the fluid nodes that are not open-boundary nodes".
  The ones you can check with finite differences are `relaxation`, `viscosity` and `brinkman_field`.
- `steady_adjoint` cannot handle a fluid region that is connected only to velocity boundaries (not to a density boundary)
  (the density reference is undetermined, so `ArgumentError`). Use `density_bc` for the outflow.

VJP of the collision operator (transpose of the collision Jacobian):

- `BGK`, `TRT`: the default `AnalyticVJP()` (hand-written). No extra dependency. There are also hand-written VJPs for
  porous nodes and open-boundary nodes (they agree with the Enzyme version to about 1e-15. notebooks/20).
- `Regularized`, `RecursiveRegularized`, `CentralMoment`, `Cumulant`, `Smagorinsky` (even if the inner operator is BGK or TRT):
  `EnzymeVJP()` is the default, and
  `using Enzyme` (package extension LatticeBoltzmannEnzymeExt) is required. Without it you get
  `ArgumentError`. Enzyme is not a dependency of LatticeBoltzmann, so the user must add it to their environment.

## Functions

| Function | Purpose |
|---|---|
| `adjoint_gradient(sim, obj, nsteps; time = :final, checkpoints = :all)` | Unsteady. Objective after `nsteps` (time average if `:mean`) and its gradient. For `checkpoints` see "Memory" below |
| `steady_adjoint(sim, obj; tol = 1e-10, initial)` | Steady. Call it after running `sim` to the steady state. Passing the previous `adjoint` as `initial` reduces the iterations |
| `forward_objective(sim, obj, nsteps; force, collision, initial, brinkman)` | Forward evaluation with replaced parameters (for finite-difference checks) |
| `steady_state!(sim; tol = 1e-10)` | Run to the steady state (before `steady_adjoint`) |
| `objective_value(sim, obj)` | Value at the current state |
| `gradient_check(J, θ, g)` | Compare the gradient `g` with central differences. Look at `minimum(c.relative_error)` |

Objectives: `KineticEnergy(; region)`, `FlowRate(direction; region)`, `LinearObjective(weights)`,
`wall_force_objective(sim, body, direction)` (a component of the force on the body), `pressure_objective(sim, region)`
(mean pressure over the fluid nodes of `region`. Choosing the column just inside the inflow gives the pressure drop relative to the outflow),
`BrinkmanDissipation(; region)` (dissipation by the porous drag), `VelocityMisfit(target; region)` (squared error `Σ|u - target|²/2`
against an observed velocity field `target` (same shape as `velocity(sim)`). Can be combined with `brinkman` (the velocity is corrected as in `velocity(sim)`). For observations at several times use
`VelocityMisfit(targets, times)` (`targets[k]` is the velocity field after `times[k]` steps. Cannot be combined with `time = :mean`,
and cannot be used with `objective_value` or `steady_adjoint`)).

Main fields of the return value (NamedTuple): `value`, `force` (uniform force; with a per-node force, a uniform increment added
to every node), `viscosity` (`ν`. TRT keeps `Λ` fixed,
`Smagorinsky` keeps `C` fixed), `relaxation` (in the order of `relaxation_rates(op)`. For `Smagorinsky` the last entry is the
gradient with respect to `C`), `force_field` and `relaxation_field` (per node; `force_field` leaves out the explicit
dependence of the objective on the force),
`brinkman_field` (gradient with respect to the per-node inverse permeability. Length 0 in a simulation without `brinkman`),
`initial` (`adjoint_gradient` only). `steady_adjoint` also returns `adjoint` (the adjoint variable λ), `converged`, `iterations`,
`residual` and `forward_residual` (distance from the steady state. A guide to the gradient error).

Convert gradients with respect to the collision operator scalars from `relaxation` (`op` is the operator passed to `collision`):

| Scalar | Operator | Gradient |
|---|---|---|
| `ν` | `BGK`, `TRT` (`Λ` fixed), `Smagorinsky` (`C` fixed) and others | `r.viscosity` (= `viscosity_gradient(op, r.relaxation)`) |
| `Λ` (`ν` fixed) | `TRT`, `Smagorinsky(TRT)` | `magic_parameter_gradient(op, r.relaxation)` |
| `C` | `Smagorinsky` | `smagorinsky_gradient(op, r.relaxation)` |

## Memory (checkpointing)

`adjoint_gradient` uses the forward states `f⁰ … f^N` while going backwards. Choose how to store them with `checkpoints`. One state is
`number of nodes × Q × 8` bytes (double precision).

| `checkpoints` | States held at once | Forward steps |
|---|---|---|
| `:all` (default) | `N + 1` | `N` |
| integer `k` | about `⌈N/k⌉ + k` | `2N - ⌈N/k⌉` |
| `:auto` | about `2√N` (`k = round(√N)`) | about `2N` |
| `BinomialCheckpoints(s)` | at most `s + 2` | about `t N`, for the smallest `t` with `binomial(s + t, s) ≥ N` |

- The forward run is deterministic, so every storage scheme matches full storage bit for bit (the tests check `==`).
- The amount actually stored is in the `checkpointing` field of the return value (`stored_states`, `stored_bytes`, `forward_steps`,
  `recomputed_steps`).
- Rough sizes: 2D 256² × 1000 steps needs 4.7 GB with full storage. 3D 128³ × 100 steps needs 32 GB with full storage, and with `:auto`
  20 states = 6.4 GB. `k ≥ N` uses the same memory as full storage and only adds recomputation.
- `steady_adjoint` keeps no history, so this does not apply to it.

## Procedure

1. Build with small dims and `T = Float64`.
2. Compute the gradient and compare it with finite differences using `gradient_check`. For a correct gradient, the error bottoms out as you vary the step size.
3. With `steady_adjoint`, check `converged` and `forward_residual`. Cases that also conserve momentum, such as a periodic
   domain without walls, cannot be handled.

Example: scripts/adjoint_gradient.jl (TRT, unsteady and steady, comparison with finite differences).

## Parameter identification

Identify one scalar of the collision operator from an observed velocity field by a gradient method (notebooks/24).

```julia
sim = Simulation(D2Q9(), dims; collision = BGK(ν = ν0), T = Float64, velocity = u0,
                 nonequilibrium = false)            # make the initial distributions independent of the parameter
obj = VelocityMisfit(u_obs)                         # observation after N steps
op = Smagorinsky(BGK(ν = ν0); C = c)
r = adjoint_gradient(sim, obj, N; collision = op)   # gradient with the initial state fixed
dJdC = smagorinsky_gradient(op, r.relaxation)
J(c) = forward_objective(sim, obj, N; collision = Smagorinsky(BGK(ν = ν0); C = c))  # finite-difference check
```

- The gradient keeps the initial state `f⁰` fixed. A `Simulation` with `nonequilibrium = true` (default) builds the
  non-equilibrium part of the initial distributions from the viscosity. So if you build a separate `Simulation` with the true value to take
  the observation, a run started from the same `f⁰` cannot reach the observation. Set `nonequilibrium = false` and make the observation
  from the same initial field (`final_velocity` in scripts/24 replaces the operator and returns the final velocity field
  of a run from the same `f⁰`).
- For a positive scalar, move `log x`. With Adam `β₁ = 0.5`, `β₂ = 0.9` and step size `0.1 × 0.97^(k-1)`, `ν` of the Taylor-Green vortex
  and `C` of the double shear layer recovered to the level of rounding error in 100 iterations. With the default `β₁ = 0.9`, `β₂ = 0.999`
  it either oscillated around the optimum or stalled after overshooting, and stopped a few % away from the true value.
- The sensitivity to `C` is set by the ratio of eddy viscosity to molecular viscosity. When `ν_t/ν` is 0.01 to 0.1 the observation barely
  depends on `C`, so first measure how much the velocity field changes when `C` is changed by 10%.
- The `Smagorinsky` adjoint has been checked against finite differences for the gradient in `C` with `adjoint_gradient` (unsteady), in simulations with
  periodic boundaries, walls, open boundaries and interpolated bounce-back. The combination with `steady_adjoint` has not been checked.
- With a longer unroll (3200 steps of the double shear layer) the gradient stays correct, but the objective develops local minima,
  and an identification started from twice the true value fell into a different minimum.

## Record (notebooks/17, Apple M2, double precision)

- 16×12 channel with an obstacle, 40 steps: the gradients of all six operators agree with central differences to relative error 1e-9 or less.
- One adjoint step costs about 3 to 7 times a forward step with the hand-written VJP. The Enzyme VJP costs about 10 times on D2Q9 and about 35 to 50 times on D3Q19.
- By default `adjoint_gradient` stores the forward state of every step (memory is `(nsteps + 1) ×` the distribution array.
  2D 64² × 1000 steps needs 282 MB. notebooks/24). For long unsteady runs or 3D use `checkpoints = :auto` or
  `BinomialCheckpoints(s)` ("Memory" above, notebooks/26).
- notebooks/24: gradients through unrolls of 10 to 100 steps agree with central differences to relative error 1e-8 or less (mostly around 1e-10).
  In 2D (D2Q9): `ν` (BGK, TRT, Smagorinsky(BGK)), `Λ` (TRT), `C` (Smagorinsky(BGK), Smagorinsky(TRT)).
  In 3D (D3Q19, 10 and 30 steps): `ν` (BGK) and `C` (Smagorinsky(BGK)). Re-identification for `ν` (BGK) and `C` (Smagorinsky(BGK)). One adjoint run costs 5.5 to 10 times the forward run (about 9 times for the
  Enzyme version of Smagorinsky).
