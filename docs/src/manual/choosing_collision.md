```@meta
CurrentModule = LatticeBoltzmann
```

# Choosing a collision operator

[Lattices and collision operators](@ref) lists the operators and their parameters. This page
says which one to use. The numbers come from the validation notebooks in the repository
(`notebooks/11_regularized_collision.md`, `15_cumulant_collision.md`,
`19_turbulence_models.md` and `14_open_boundary_stability.md`). They are records of
particular runs on an Apple M2, not guarantees, and **a run that does not diverge is not
necessarily correct**.

## In what order to decide

1. **Laminar flow with walls, ``\tau`` not close to 1/2: `TRT(ν = …)`** (magic parameter
   ``\Lambda = 3/16``, the default). It is the only operator that puts a halfway wall
   exactly halfway between nodes for every relaxation time. This covers channels, ducts,
   porous media, flows past bodies at moderate Reynolds numbers, and the tutorials.
2. **Low viscosity, ``\tau`` close to 1/2** (high Reynolds numbers on a given grid, periodic
   turbulence): `Cumulant(ν = …)` on D2Q9 and D3Q27, or `RecursiveRegularized(ν = …)` on any
   lattice, including D3Q19. Both ran to the end in all the stress tests below, in which `BGK`
   diverged in some cases and `TRT` in all.
3. **Flows the grid cannot resolve** (turbulence beyond the grid scale): wrap the operator of
   step 2 in `Smagorinsky(op)` or `WALE(op)`. Do not use a turbulence model just to stop a
   divergence: `WALE(TRT)` did not stop it, and `Smagorinsky(TRT)` stopped it with a wrong
   solution (below).
4. **With open boundaries,** the ratio ``U/\nu`` at the boundaries matters more than the choice
   of operator. If a run with inlets and outlets diverges, look there first
   ([Complex geometries: troubleshooting](@ref), [Troubleshooting](@ref)).

## The operators

| Operator | Lattices | Accuracy | Notes |
|---|---|---|---|
| `BGK(ν = …)` | all | The position of a halfway wall depends on ``\tau``; the error falls with the square of the spacing | The reference; the fewest operations |
| `TRT(ν = …, Λ = 3/16)` | all | The halfway wall does not move with ``\tau``: Poiseuille flow is exact to round-off at any ``\tau`` | `Λ` is the magic parameter. Recommended default |
| `Regularized(ν = …)` | all | Poiseuille flow exact to round-off at ``\tau = 7/8``; at other ``\tau`` the wall error is that of BGK or smaller | |
| `RecursiveRegularized(ν = …)` | all | As `Regularized` | Robust at low viscosity |
| `CentralMoment(ν = …, ωb = 1, ωh = 1)` | D2Q9, D3Q27 | Large numerical dissipation; with a superposed uniform flow ``U = 0.1``, the effective viscosity is 2.2 % low (BGK: 1.5 %) | Robust at low viscosity |
| `Cumulant(ν = …, ωb = 1, ωh = 1)` | D2Q9, D3Q27 | With the same uniform flow, 0.07 % (Galilean invariance correction); 1.4 % at ``U = (0.2, 0.1)`` against 7.8 % for BGK | Robust at low viscosity |
| [`LearnedCumulant`](@ref) | D2Q9 | Cumulant with higher-order rates from a small trained network | See [Learned closures](@ref) |

- `ωb` (the relaxation rate of the bulk viscosity) and `ωh` (the rate of the third and higher
  orders) must be between 0 and 2. The validation runs above used the default 1 only.
- In the decaying Taylor–Green vortex at N = 64, the effective viscosity is within 0.01 % of the
  prescribed one for `BGK`, the regularized operators, `CentralMoment` and `Cumulant`, and within
  0.05 % for `TRT`; the velocity errors fall with the square of the spacing.
- Cost on the CPU (single precision, `notebooks/11` and `15`; these CPU figures varied by
  20–30 % between runs because other jobs ran on the same machine): `Regularized` runs at
  0.8–0.9 times the speed of `BGK`, `RecursiveRegularized` at about 0.7 times, `CentralMoment`
  and `Cumulant` at 0.8–1.0 times. On GPUs, where the speed is mostly limited by memory traffic, the
  differences are smaller: on an NVIDIA GPU, D2Q9 1024² ran at 2230 MLUPS with `BGK`, 2240 with
  `Cumulant` and 2231 with `RecursiveRegularized`, and D3Q27 96³ at 758 with `BGK`, 751 with
  `RecursiveRegularized` and 635 with `Cumulant` (`benchmark/README.md`).

## Stability records

**Double shear layer** (periodic, D2Q9, Re = 30000, ``U = 0.04`` and ``0.1``, N = 64, 128,
256: six cases, run to ``t = 2N/U``; ``\tau`` = 0.5003–0.5026):

| Operator | Result |
|---|---|
| `BGK` | Diverges at N = 64 and 128 (both speeds); runs at N = 256 |
| `TRT` (``\Lambda = 3/16``) | Diverges in all six cases |
| `Regularized` | Runs at ``U = 0.04``; diverges at ``U = 0.1`` with N = 128 and 256 (`BGK` runs the case N = 256) |
| `RecursiveRegularized`, `CentralMoment`, `Cumulant` | Run in all six cases |

Where they run to the end, the operators agree on the final kinetic energy (97–98 % of the
initial one at ``U = 0.04``). The exception is `Regularized` at ``U = 0.1``, N = 64, with a
maximum speed of 2.2 ``U`` against 1.5–1.6 ``U`` for the others.

**Taylor–Green vortex in 3D** (Re = 1600, D3Q27, ``\tau`` ≈ 0.5005 and 0.501 at N = 32 and 64):
`BGK` and `TRT` diverge partway; `Regularized`, `RecursiveRegularized`, `CentralMoment` and
`Cumulant` run to the end. At N = 64 and ``t = 10 L/U``, the kinetic energy is 45 % of the
initial value with `CentralMoment` and 54–55 % with the other three: `CentralMoment` is the
most dissipative.

**Open boundaries** (`notebooks/11`, `14`): changing the operator did not fix the divergence
of a cylinder in a channel with an inflow and an outflow (10 nodes across the cylinder,
``U/\nu = 15`` at the boundaries). The cause was the open boundaries: ``U/\nu`` was above the
limit of the outflow for `BGK` and the regularized operators, and above the limit of the
inflow for `TRT`. [`sponge_layer`](@ref)s fixed it: in front of the outflow, and with `TRT`
also behind the inflow. The limits of each operator are in the table of
[Complex geometries: troubleshooting](@ref): `TRT` tolerates the highest ``U/\nu`` at a density
outflow (18–22 against 5–8 for `BGK` and the regularized operators), but the lowest at a
velocity inflow (10–14, where the others showed no growth up to 30). The limits of `CentralMoment` and `Cumulant` have not been measured, and no
warning is printed for them. The outflow limit can also be lifted without a layer with
`outflow = ExtrapolatedOutflow()` (`notebooks/60`, [Treatment of the outflow](@ref)): with it,
the same cylinder ran with `BGK`, `Regularized` and `RecursiveRegularized`, and with `TRT`
when a layer is put behind the inflow.

## Eddy-viscosity models: Smagorinsky and WALE

`Smagorinsky(op; C = 0.1)` and `WALE(op; C = 0.325)` add an eddy viscosity to any of the six
operators. `viscosity(sim.collision)` is the molecular viscosity; the eddy viscosity of each node
is [`eddy_viscosity`](@ref)`(sim)`. In a [`ThermalFlow`](@ref) the eddies carry heat only if a turbulent
Prandtl number `Pr_t` is given (see "Turbulent Prandtl number" on the heat transfer page).

| | `Smagorinsky` | `WALE` |
|---|---|---|
| Eddy viscosity from | the non-equilibrium stress at the node | velocity differences between neighbouring nodes |
| Laminar shear flow | non-zero eddy viscosity; the Poiseuille profile is distorted | zero eddy viscosity (to round-off); the profile stays a parabola |
| Cost | 10–40 % slower than without a model on the CPU, at most 20 % on Metal for D2Q9 and D3Q19 | 0.4–0.65 times the speed without a model |

Records (`notebooks/19`):

- In the double shear layer cases where `BGK` diverges (N = 64, 128), `Smagorinsky(BGK)` and
  `WALE(BGK)` run to the end, with final energies close to `Cumulant` without a model.
- `Smagorinsky(TRT)` runs to the end, but its maximum vorticity is 2–3 times that of the other
  runs: it suppresses grid-scale oscillations rather than solving the flow. Do not trust it.
- `WALE(TRT)` diverges in all six cases: WALE gives almost no eddy viscosity in a nearly pure
  shear layer, so it cannot stop the instability of `TRT` there.
- In the 3D Taylor–Green vortex the eddy viscosity shrinks with the grid (on average 0.8–2 times
  the molecular viscosity at N = 32, 0.10–0.15 times at N = 128), as it should.
- `CentralMoment` already dissipates more than `Smagorinsky` with ``C = 0.1`` adds, so a
  turbulence model on top of it is not recommended (this combination has not been run).
- Only one value of each constant has been tried, and there is no near-wall damping.

## Combinations that are not allowed

Each of these raises an `ArgumentError`:

- `CentralMoment` or `Cumulant` with `D3Q19()` (use `D3Q27()`, or `RecursiveRegularized` on
  D3Q19). [`LearnedCumulant`](@ref) is D2Q9 only.
- Nested turbulence models (`Smagorinsky(WALE(op))` and so on).
- `WALE` with `brinkman`, with the adjoint, or in a [`DistributedSimulation`](@ref).
  `Smagorinsky` works with all three.
- The adjoint with `AnalyticVJP()` and an operator other than `BGK` and `TRT`: use
  `EnzymeVJP()` (the default) with `using Enzyme`.

No other combination is rejected because of the operator: walls (halfway, moving and
interpolated), open boundaries, sponge layers, body forces, both streaming schemes and the GPU
backends work with all six operators and with both turbulence models. Two-phase flow
([`TwoPhase`](@ref)) has its own choice of `:bgk`, `:trt` and `:regularized`; see
[Two-phase flow](@ref).

## With other features

- **Wall position.** With halfway walls (solid nodes) and an operator other than `TRT`, the
  effective wall moves slightly with ``\tau``; this matters on coarse grids and when ``\tau``
  is far from 1/2 (it shrinks on finer grids).
- **Open boundaries.** `TRT` tolerates a higher ``U/\nu`` at a density outflow and a lower one
  at a velocity inflow than the other operators; above the limits, add a [`sponge_layer`](@ref). The construction warning about the limit is only printed for `BGK`,
  `TRT`, the regularized operators and the turbulence models wrapping them.
- **Precision.** All operators run in `Float32` (the default) and `Float64`; the distributions
  are stored as deviations from the lattice weights, which keeps `Float32` accurate (see
  [Troubleshooting](@ref)).
