# Choosing a collision operator and a turbulence model

The numbers come from `notebooks/` in the repository (the output of `scripts/`). All of them are records of limited conditions on an Apple M2,
and "did not diverge" is not the same as "the solution is correct".

## Order of decisions

1. Laminar flow, flow with walls (simulations where `τ` is not close to 1/2): `TRT(ν = …)` (default `Λ = 3/16`). Only TRT puts the halfway wall
   at the half-lattice position independently of the relaxation time (notebooks/11).
2. Periodic domains and turbulence (low viscosity) with `τ` close to 1/2: `Cumulant` on D2Q9 / D3Q27, and
   `RecursiveRegularized` on D3Q19. They ran to the end under the conditions in "Stability records" below.
3. High Re that the lattice still cannot resolve: wrap the operator from 2 in `Smagorinsky(op)` or `WALE(op)`.
   Do not use a turbulence model only for stabilization (record below: `WALE(TRT)` did not prevent divergence).
4. With open boundaries: the lattice Reynolds number `U/ν` at the boundary matters more than the choice of operator
   (the table of limits in references/boundaries.md).

## Properties of each operator

| Operator | Lattices | Accuracy (notebooks/11, 15) | Notes |
|---|---|---|---|
| `BGK(ν = …)` | all | the wall position changes with `τ` (the error decreases with the square of the lattice spacing) | reference |
| `TRT(ν = …, Λ = 3/16)` | all | the wall position does not depend on `τ` | `Λ` is the magic parameter |
| `Regularized(ν = …)` | all | reproduces Poiseuille to rounding error at `τ = 7/8`; otherwise about as accurate as BGK | |
| `RecursiveRegularized(ν = …)` | all | about the same as Regularized | about 0.7–0.8 times the speed of BGK on CPU (benchmark/README.md) |
| `CentralMoment(ν = …, ωb = 1, ωh = 1)` | D2Q9, D3Q27 | with a superposed uniform flow `U = 0.1`, the effective viscosity drops by 2.2% (BGK: 1.5%) | large dissipation |
| `Cumulant(ν = …, ωb = 1, ωh = 1)` | D2Q9, D3Q27 | 0.07% under the same conditions (Galilean invariance correction) | |

`ωb` (bulk viscosity) and `ωh` (third and higher orders) are greater than 0 and less than 2. There is no record of changing them from the default 1.

## Stability records

double shear layer (periodic, Re = 30000, U = 0.04 and 0.1, N = 64, 128, 256: six cases. notebooks/11, 15):

- BGK: diverges at N = 64, 128 (N = 256 runs to the end)
- TRT (Λ = 3/16): diverges in all six cases
- `Regularized`: all U = 0.04 cases run to the end. Diverges at U = 0.1 with N = 128, 256
- `RecursiveRegularized`, `CentralMoment`, `Cumulant`: all six cases run to the end

3D Taylor-Green vortex (Re = 1600, D3Q27, τ ≈ 0.5005–0.501, N = 32, 64. notebooks/15):

- BGK and TRT diverge partway. `Regularized`, `RecursiveRegularized`, `CentralMoment`, `Cumulant` run to the end
- Only `CentralMoment` has large dissipation (N = 64: the kinetic energy at `t = 10 L/U` is 45% of the initial value, 54–55% for the others)

Cylinder with open boundaries (notebooks/11): changing the collision operator did not fix the divergence. The cause was the open boundaries
(references/boundaries.md).

## Turbulence models

`Smagorinsky(op; C = 0.1)` and `WALE(op; C = 0.325)`. `op` can be any of the six operators.
They cannot be nested (`Smagorinsky(WALE(op))` throws an `ArgumentError`). `viscosity(sim.collision)` is the molecular viscosity;
the per-node eddy viscosity is `eddy_viscosity(sim)`. A `ThermalFlow` uses it for the temperature only with `Pr_t = …`
(references/coupled-fields.md).

| | Smagorinsky | WALE |
|---|---|---|
| How the eddy viscosity is computed | from the non-equilibrium stress at the node (does not read neighbours) | from differences of the velocity at neighbouring nodes |
| Laminar shear flow | the eddy viscosity does not vanish, and the profile deviates from the parabola | the eddy viscosity is zero (to rounding error) |
| Cost | 10–40% slower than without a model on CPU, at most 20% slower on Metal for D2Q9 and D3Q19 (notebooks/19). 20–50% slower on Metal for D3Q27 with `CentralMoment` and `Cumulant` (benchmark/README.md) | 0.3–0.7 times the speed without a model |
| Combinations | any streaming scheme and backend. Can be combined with sponge, force, open boundaries, shape | `TwoGrid`, `EsotericPull`, CPU and GPU. Can be combined with sponge, force, open boundaries, shape, moving walls |

Records (notebooks/19):

- In the double shear layer cases where BGK diverges (N = 64, 128), both `Smagorinsky(BGK)` and `WALE(BGK)` run to the end.
- `Smagorinsky(TRT)` runs to the end, but its maximum vorticity is 2–3 times that of the others, so the solution cannot be trusted.
- `WALE(TRT)` diverges in all six cases (it produces almost no eddy viscosity in the shear layer).
- Putting a turbulence model on top of `CentralMoment` adds the model's dissipation to the operator's own, so it is not recommended (this combination has not been run).
- Only one value of the constant has been tried: `C = 0.1` (Smagorinsky) and `C = 0.325` (WALE). There is no near-wall damping function.
