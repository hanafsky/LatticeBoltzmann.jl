```@meta
CurrentModule = LatticeBoltzmann
```

# Electrokinetics (Nernst–Planck–Poisson)

[`NernstPlanckPoisson`](@ref) couples three parts that also work on their own:

- the ion species, one [`ScalarField`](@ref) each, with valence ``z_k`` and diffusivity ``D_k``;
- the electric potential, a [`PoissonSolver`](@ref) (see [Poisson equation](poisson.md)) or
  another solver of the [`AbstractPoissonSolver`](@ref) interface;
- optionally the flow, a [`Simulation`](@ref) with a per-node force.

The coupled system is the Nernst–Planck–Poisson–Stokes model of electrolytes. Everything is in
lattice units (node spacing 1, time step 1):

```math
\begin{aligned}
\partial_t c_k + \nabla\cdot\left[c_k\,(\mathbf{u} + \mathbf{u}_{m,k})\right] &= D_k \nabla^2 c_k,
& \mathbf{u}_{m,k} &= \frac{z_k D_k}{V_T}\,\mathbf{E},\\
-\varepsilon \nabla^2 \psi &= \rho_e = e \sum_k z_k c_k,
& \mathbf{E} &= -\nabla\psi + \mathbf{E}_0,\\
\rho\,(\partial_t \mathbf{u} + \mathbf{u}\cdot\nabla\mathbf{u}) &= -\nabla p + \mu\nabla^2\mathbf{u}
  + \rho_e \mathbf{E}.
\end{aligned}
```

``\mathbf{u}_{m,k}`` is the electromigration velocity: the Einstein relation gives the
mobility ``z_k D_k e / k_B T``. ``V_T = k_B T / e`` is the thermal voltage and ``e`` is the
charge per unit of concentration (the Faraday constant if concentrations are molar).
``\mathbf{E}_0`` is a uniform applied field. Each ion field gets the effective velocity
``\mathbf{u} + \mathbf{u}_{m,k}``, through `step!(field, u::AbstractArray)`. The flow gets the
force density ``\rho_e \mathbf{E}`` through [`set_force!`](@ref). None of the three parts is
changed by the coupling.

## Quick start: electroosmotic flow

```julia
using LatticeBoltzmann

nx, ny = 1, 66                     # a channel along x; walls at j = 1 and j = ny
wall(i, j) = j == 1 || j == ny
c₀, λ = 1e-4, 4.0                  # bulk concentration, Debye length (nodes)
ε = 2λ^2 * c₀                      # λ_D = √(ε V_T / (2 e c₀)) with V_T = e = 1
sim = Simulation(D2Q9(), (nx, ny); T = Float64, collision = TRT(ν = 1/6), solid = wall,
                 force = zeros(nx, ny, 2))            # a per-node force is required
H = ny - 2
ψ₀(j) = cosh((j - 1.5 - H / 2) / λ) / cosh(H / (2λ))  # Debye–Hückel estimate of ψ/ζ
cation = ScalarField(sim; κ = 0.05, reference = c₀, initial = (i, j) -> c₀ * exp(-ψ₀(j)))
anion = ScalarField(sim; κ = 0.05, reference = c₀, initial = (i, j) -> c₀ * exp(ψ₀(j)))
poisson = PoissonSolver(sim; ε, wall_value = 1.0)     # ζ = 1 (in units of k_B T / e)
sys = NernstPlanckPoisson(sim, (cation => 1, anion => -1), poisson;
                          applied_field = (0.05, 0.0))
step!(sys, 50_000)
ψ = potential(sys)        # the potential, without the applied field
E = electric_field(sys)   # -∇ψ + E₀, shape (dims..., 2)
ρe = charge_density(sys)
u = velocity(sim)
c = scalar(cation)
```

!!! note "Closed channels need a double layer to start from"
    The ions cannot leave a channel with impermeable walls, so their totals are fixed by the
    initial state, and so is the potential of the bulk (where ``c_+ = c_-``). A wall potential
    ``\zeta`` given by `wall_value` acts only relative to that bulk potential. With uniform
    initial concentrations and ``\psi = \zeta`` on every wall, ``\psi = \zeta`` everywhere is
    already the equilibrium: there is no double layer and no flow. The example therefore starts
    from the Boltzmann distribution ``c_\pm = c_0 e^{\mp\psi_0}`` of a Debye–Hückel estimate
    ``\psi_0``, which puts the bulk near ``\psi = 0`` and ``c_0``. Alternatives are a surface
    charge (`wall_flux` of the potential) with neutralizing counter-ions in the initial state,
    or a reservoir (`wall_value` of the ions) that fixes the bulk.

The ions are given as pairs `field => z`. The fields and the solver are built from `sim`, so they
share its size, precision, backend and solid nodes. The constructor checks that they match. The
diffusivity of each species is that of its field ([`diffusivity`](@ref)). Boundary conditions
stay with the parts:

- **Ions.** A wall without a condition is impermeable for the total flux (advective, diffusive
  and migrative together). Halfway bounce-back returns every population that enters the wall,
  so each species and the charge are conserved to rounding. `wall_value` fixes a concentration,
  for example a reservoir or an electrode that keeps the concentration. `wall_flux` gives a
  reaction flux.
- **Potential.** `wall_value` fixes the wall potential (ζ). `wall_flux` gives the surface charge
  density ``\sigma = -\varepsilon\,\partial\psi/\partial n``. Without a fixed value the problem
  is singular. Then the solver removes the mean charge as a uniform background:
  `sys.poisson_stats.background` (of a `PoissonSolver`) should stay zero when the ions neutralize
  the walls.
- **Flow.** The usual walls of the `Simulation`. Open boundaries cannot be combined with a
  per-node force.

The second form, `NernstPlanckPoisson(ions, poisson)`, has no flow. The ions only diffuse and
migrate, for example to compute an equilibrium double layer.

## Choosing the parameters

With the defaults `thermal_voltage = 1` and `charge = 1`, the potential is measured in units of
``k_B T / e`` (25.7 mV at 25 °C). The dimensionless groups that matter are:

| quantity | lattice value |
|:--|:--|
| Debye length of a symmetric ``z{:}z`` electrolyte | ``\lambda_D = \sqrt{\varepsilon V_T / (2 e z^2 c_0)}`` nodes |
| wall potential | ``\zeta / V_T`` |
| Helmholtz–Smoluchowski velocity | ``u_{HS} = -\varepsilon \zeta E_0 / \mu``, ``\mu = \rho\nu`` |
| osmotic pressure in the double layer | about ``2 e c_0 V_T (\cosh(z\zeta/V_T) - 1)`` |

A practical recipe:

1. Fix ``\lambda_D`` in nodes. 4 nodes gave 1.4% error in ``\psi`` at ``\zeta = 2 V_T``, and the error
   falls as the square of the resolution (see [Validation](@ref npp-validation)).
2. Pick ``c_0`` such that the osmotic pressure is small against the lattice pressure
   ``c_s^2 \rho = 1/3``. For example ``c_0 = 10^{-4}`` with ``V_T = e = 1``.
3. Set ``\varepsilon = 2 \lambda_D^2 e z^2 c_0 / V_T``.
4. Choose ``E_0`` for the desired ``u_{HS}``. The migration velocity of the applied field,
   ``|z| D E_0 / V_T``, must also stay small.

To map a physical problem, keep the dimensionless numbers: ``\lambda_D / H``,
``\zeta e / k_B T``, the Schmidt number ``\nu / D``, and the ratio of ``u_{HS}`` to the diffusive
velocity ``D / H``. [`UnitConverter`](@ref) and [`scalar_parameters`](@ref) give the lattice
viscosity and diffusivities. Potentials scale with ``V_T``.

## Time stepping

One `step!(sys)`:

1. ``\rho_e^n`` from the concentrations ``c_k^n`` of the current time.
2. The effective velocity ``\mathbf{u}^n + z_k D_k \mathbf{E}^n / V_T`` of each species, then
   the species ``n \to n+1``. ``\mathbf{u}^n`` is `velocity(sim)`, including the half-step force
   shift of the last step.
3. The force ``\rho_e^n \mathbf{E}^n`` (plus `body_force`), then the flow ``n \to n+1``.
4. ``\rho_e^{n+1}``, and every `poisson_interval` steps, ``\psi^{n+1}`` and ``\mathbf{E}^{n+1}``.
   The solve is warm-started from ``\psi^n``.

All couplings are evaluated at time ``n``, and every part is then advanced explicitly: the
concentrations reached within a step do not act on the migration and the force of that step.
This is a first-order splitting in time, but steady states do not depend on it: a steady state
of the coupled scheme is a steady state of every part with the same ``\psi``. Because the
potential is solved at the end of the step, [`potential`](@ref) and [`electric_field`](@ref)
belong to the concentrations returned by `scalar(field)`. With `poisson_interval = k > 1` this
holds only after the steps that solve (every ``k``-th); in between they are those of the last
solve.

The explicit coupling resolves the charge relaxation, which takes the Debye time
``\lambda_D^2 / D``. It needs roughly `poisson_interval` ``\times D / \lambda_D^2 \lesssim 1``.
A double layer resolved by a few nodes satisfies this by a wide margin (``D / \lambda_D^2 \approx
0.003`` for ``D = 0.05``, ``\lambda_D = 4``). With `poisson_interval > 1`, the field is held for
that many steps while ``\rho_e`` and the force are still refreshed every step. This saves
Poisson solves in slow transients. A run with `poisson_interval = 3` reached the same steady
state as `poisson_interval = 1` to ``10^{-8}``.

## The velocity limit

The equilibrium of a `ScalarField` is linear in the velocity. The diffusivity along the velocity
becomes ``D (1 - |\mathbf{u}|^2 / c_s^2)``, and the equilibrium turns negative for
``|\mathbf{u}| > c_s^2`` (1/3 on D2Q5, 1/4 on D3Q7). For the ions the velocity includes the
migration. Next to a wall of potential ``\zeta``, the Gouy–Chapman solution gives

```math
|\mathbf{u}_m| = \frac{|z| D |\nabla\psi|}{V_T} \approx \frac{2 D}{\lambda_D}\left|\sinh\frac{z\zeta}{2 V_T}\right|
```

which is 0.18 for ``D = 0.1``, ``\lambda_D = 4`` and ``\zeta = 4 V_T`` (100 mV).
`NernstPlanckPoisson` computes ``\max|\mathbf{u} + \mathbf{u}_{m,k}|`` over the fluid nodes and
the species every `check_interval` steps (default 10). It is stored in `sys.max_speed`, and the
system warns once if the value exceeds `max_velocity` (default 0.1). If the warning appears:

- resolve the double layer with more nodes (``|\nabla\psi|`` per node falls);
- or lower ``D`` in lattice units, which means a smaller time step for the same physical
  diffusivity;
- or lower the applied field.

## [Validation](@id npp-validation)

The analytic solutions below were derived for this page. Convergence is measured against a
numerical reference: the two-point boundary value problem of the nonlinear Poisson–Boltzmann
equation, solved by Newton's method on grids 64 and 128 times finer than the lattice, with Richardson
extrapolation.

### Equilibrium double layer

A wall at potential ``\zeta`` faces a reservoir at distance ``L`` with ``\psi = 0`` and
concentration ``c_0`` (`wall_value` of the ions). At equilibrium each flux
``-D(\nabla c + z c \nabla\psi/V_T)`` vanishes, so ``c_\pm = c_0 e^{\mp\psi/V_T}`` exactly. For a
1:1 electrolyte this gives the Poisson–Boltzmann equation
``\psi'' = (V_T/\lambda_D^2)\sinh(\psi/V_T)``. Multiplying by ``\psi'`` and integrating for
``L \to \infty`` gives ``\psi' = -(2V_T/\lambda_D)\sinh(\psi/2V_T)``, hence the Gouy–Chapman
profile

```math
\tanh\frac{\psi}{4 V_T} = \tanh\frac{\zeta}{4 V_T}\, e^{-x/\lambda_D},
```

and the Debye–Hückel profile ``\psi = \zeta e^{-x/\lambda_D}`` for small ``\zeta``. With
``\zeta = 2 V_T``, ``L = 6\lambda_D`` and ``D = 0.05``, the maximum error of ``\psi`` relative to
``\zeta`` was:

| ``\lambda_D`` (nodes) | error of ``\psi`` | order | Poisson alone | ``\max\lvert u_m\rvert`` |
|:--|:--|:--|:--|:--|
| 2  | ``4.6\times10^{-2}`` | | ``3.6\times10^{-2}`` | 0.036 |
| 4  | ``1.37\times10^{-2}`` | 1.75 | ``1.14\times10^{-2}`` | 0.023 |
| 8  | ``3.5\times10^{-3}`` | 1.95 | ``3.2\times10^{-3}`` | 0.013 |
| 16 | ``8.9\times10^{-4}`` | 2.00 | ``8.4\times10^{-4}`` | 0.007 |

"Poisson alone" is the error of the Poisson solver when it is given the exact charge at the
nodes. Most of the error is that of the Poisson discretization next to the wall: the shift of
about ``\rho_e/(8\varepsilon)`` at a fixed-value wall, described on the
[Poisson page](poisson.md). The scripts are `scripts/40_electric_double_layer.jl` and
`notebooks/40_electric_double_layer.md` in the repository.

### Electroosmotic flow between plates

Two plates at potential ``\zeta`` a distance ``H`` apart, with a field ``E_0`` along them. In
fully developed flow, ``\mu u'' = -\rho_e E_0 = \varepsilon E_0 \psi''``. With ``u = 0`` and
``\psi = \zeta`` on the walls:

```math
u(y) = -\frac{\varepsilon E_0}{\mu}\left(\zeta - \psi(y)\right),
```

for any charge distribution. Far from thin double layers, ``\psi \to 0`` and
``u \to u_{HS} = -\varepsilon\zeta E_0/\mu`` (Helmholtz–Smoluchowski). In the Debye–Hückel
approximation, ``\psi = \zeta \cosh((y - H/2)/\lambda_D) / \cosh(H/2\lambda_D)``.

The ion walls are impermeable, so the totals are fixed by the initial state. Starting from
``c_\pm = c_0 e^{\mp\psi_\mathrm{PB}}`` makes the bulk concentration ``c_0``. With
``\zeta = V_T``, ``H = 12\lambda_D``, ``E_0 = 0.05``, ``c_0 = 10^{-4}`` and ``\nu = 1/6``:

| ``\lambda_D`` | error of ``u`` / ``\lvert u_{HS}\rvert`` | error of ``\psi/\zeta`` |
|:--|:--|:--|
| 2 | ``7.1\times10^{-3}`` | ``2.9\times10^{-2}`` |
| 4 | ``3.8\times10^{-3}`` | ``8.2\times10^{-3}`` |
| 8 | ``1.2\times10^{-3}`` | ``2.2\times10^{-3}`` |

The velocity across the channel, ``|u_y|``, stayed below ``10^{-3} |u_{HS}|``. The force
``\rho_e E_y`` in the double layer is balanced by the pressure. The center velocity approaches
``u_{HS}`` as the double layers get thin. With ``\zeta = 0.25 V_T`` and ``\lambda_D = 4``:

| ``H/\lambda_D`` | ``u_c/u_{HS}`` | ``1 - \psi_\mathrm{PB}(H/2)/\zeta`` | Debye–Hückel ``1 - 1/\cosh(H/2\lambda_D)`` |
|:--|:--|:--|:--|
| 2  | 0.3490 | 0.3482 | 0.3520 |
| 4  | 0.7332 | 0.7326 | 0.7342 |
| 8  | 0.9619 | 0.9631 | 0.9634 |
| 16 | 0.9973 | 0.9993 | 0.9993 |

The scripts are `scripts/41_electroosmotic_flow.jl` and `notebooks/41_electroosmotic_flow.md`.

### Conservation and GPU

With impermeable walls, a surface charge (`wall_flux`) neutralized by counter-ions, and an
applied field, the totals of both species stayed constant to ``10^{-12}`` (Float64) over 1000
steps. The removed background stayed at rounding level. On Metal (GPU tests), a 16 × 26
channel with fixed wall potentials, an applied field and a perturbed initial state agreed after
2000 steps in Float32 with the CPU in Float64 to ``10^{-4}`` in ``\psi`` and ``c`` and to
``10^{-3}`` in ``\mathbf{u}``, and conserved both species to single-precision rounding.

## Building it from the parts

`NernstPlanckPoisson` is a short loop over the public parts. Writing the loop by hand is useful
when a variant is needed, for example reactions or another order within the step. (A
non-uniform permittivity is easier through another Poisson solver, see the next section.)
This loop does what `step!(sys)` does with the default options:

```julia
z = (1, -1)
ions = (cation, anion)
mob = map((f, zk) -> zk * diffusivity(f), ions, z)     # z D / V_T with V_T = 1
ψ = zeros(nx, ny); E = zeros(nx, ny, 2); ueff = zeros(nx, ny, 2)
E0 = (0.05, 0.0)
charge() = sum(zk .* scalar(f) for (f, zk) in zip(ions, z))   # e = 1; solid nodes are ignored
function field!(ρe)
    solve_poisson!(poisson, ψ, ρe)         # warm start from the previous ψ
    electric_field!(E, poisson, ψ)
    E[:, :, 1] .+= E0[1]
    return E
end
ρe = charge()
field!(ρe)
for n in 1:1000
    uⁿ = velocity(sim)
    for (f, m) in zip(ions, mob)
        ueff .= uⁿ .+ m .* E
        step!(f, ueff)                     # Nernst–Planck n → n+1
    end
    set_force!(sim, ρe .* E)               # ρ_e^n E^n
    step!(sim)
    ρe .= charge()
    field!(ρe)                             # ψ^{n+1}, E^{n+1}
end
```

On a GPU, keep `ψ`, `E` and `ueff` on the device: use `similar(sim.u)` for the vector arrays,
`macroscopic!(sim).u` instead of `velocity(sim)` and `macroscopic!(f).φ` instead of `scalar(f)`
(both of which return host arrays). `NernstPlanckPoisson` does this.

## Another Poisson solver

The `poisson` argument may be any [`AbstractPoissonSolver`](@ref), not only a
[`PoissonSolver`](@ref). `NernstPlanckPoisson` calls four of its methods: `size`, `issolid`,
`solve_poisson!` (with `tol` only when `tol` is given) and `electric_field!`. It never reads
the permittivity or the boundary conditions of the potential, which stay with the solver. The
constructor checks the solver against the ions and the flow as it checks a `PoissonSolver`:
same size, dimension and precision, and the same solid nodes (`issolid`). The arrays passed to
the solver have the precision and backend of the ions; a solver that works on the host copies
them at each solve.

```julia
poisson = MySolver(...)                     # a subtype of AbstractPoissonSolver{2,Float64}
sys = NernstPlanckPoisson(sim, (cation => 1, anion => -1), poisson; applied_field = (0.05, 0.0))
step!(sys, 1000)
sys.poisson_stats                           # the NamedTuple of the last solve
```

The methods to write, the contract of each and a complete example (a direct solver between two
plates) are on the Poisson page, [Plugging in another solver](@ref poisson-interface). A
solver that forwards to a `PoissonSolver` gives the same results as the `PoissonSolver` to the
last bit (`test/electrokinetics.jl`). This is the way to a non-uniform permittivity, dielectric
solids or body-fitted walls of the potential, for example with a finite-element package. The
loop of the previous section remains the way to change the coupling itself.

## Cost

The ions cost one `ScalarField` step per species; the Poisson solve usually dominates. In a
128 × 66 channel (Float32, CPU, ``\lambda_D = 4``) during a transient, the warm-started solve
took about 50 conjugate-gradient iterations per step (128 from scratch):

| | time per step |
|:--|:--|
| flow and two ions, not coupled | 0.09–0.16 ms |
| `NernstPlanckPoisson`, `poisson_interval = 1` | 1.9–2.4 ms |
| `NernstPlanckPoisson`, `poisson_interval = 10` | 0.33–0.41 ms |

(the range of the medians of two sessions of three runs each, on a machine shared with other
computations; `scripts/41_electroosmotic_flow.jl`). Use
`poisson_interval` within the limit above, or a looser `tol`, when the transient does not need
the full accuracy of every solve.

## Limitations

- With `PoissonSolver`, the permittivity is uniform and solid nodes are not dielectric (see the
  Poisson page). Another solver can lift both ([Another Poisson solver](@ref)).
- Explicit coupling: no implicit treatment of the charge relaxation, so the Debye time must be
  resolved (see above).
- Not with `DistributedSimulation` (MPI) or the adjoint. Not with open boundaries of the flow,
  which cannot take a per-node force.
- The applied field is uniform. A field from electrodes is given through the `wall_value` of the
  potential.
- The flow's walls with interpolated bounce-back (`shape`) are halfway walls for the ions (as for
  every `ScalarField`), while the potential uses the wall distances when `PoissonSolver(sim)` is
  built from such a `Simulation`. The wall positions then differ by up to half a spacing.

## Earlier work

Lattice Boltzmann schemes for the Nernst–Planck equation coupled with a Poisson solver and a
flow have been published before. This implementation follows none of them in detail. It reuses
the advection–diffusion scheme of [`ScalarField`](@ref) with the migration added to the
advecting velocity.

- M. Wang and Q. Kang, "Modeling electrokinetic flows in microchannels using coupled lattice
  Boltzmann methods", J. Comput. Phys. 229(3), 728–744 (2010). The bibliographic data were
  checked against Crossref. The content was not checked against the paper.
- H. Yoshida, T. Kinjo and H. Washizu, "Analysis of electro-osmotic flow in a microchannel with
  undulated surfaces", Comput. Fluids 124, 237 (2016), arXiv:1605.07022. The bibliographic data
  were checked against arXiv. The scheme for the Nernst–Planck equation was not checked.
- X. Yang, B. Shi, Z. Chai and Z. Guo, "A coupled lattice Boltzmann method to solve
  Nernst–Planck model for simulating electro-osmotic flows", J. Sci. Comput. 61, 222–238
  (2014). The bibliographic data were checked against Crossref. The content was not checked
  against the paper.
