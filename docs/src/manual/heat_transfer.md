```@meta
CurrentModule = LatticeBoltzmann
```

# Heat transfer

[`ThermalFlow`](@ref) couples a flow ([`Simulation`](@ref)) with its temperature, carried by a
[`ScalarField`](@ref) on its own distributions (D2Q5 or D3Q7 by default). It covers

- natural convection, driven by the Boussinesq buoyancy of the temperature;
- forced convection (`gravity = nothing`), where the flow carries the temperature one way, with
  inlets and outlets;
- mixed convection: buoyancy plus a uniform driving force (`body_force`), or buoyancy in a flow driven
  by moving walls.

In lattice units the coupled equations are

```math
\begin{aligned}
\partial_t T + \nabla\cdot((T - T_0)\,\mathbf{u}) &= \kappa \nabla^2 T,\\
\rho\,(\partial_t \mathbf{u} + \mathbf{u}\cdot\nabla\mathbf{u}) &= -\nabla p + \mu\nabla^2\mathbf{u}
  - \beta\,(T - T_\mathrm{ref})\,\mathbf{g} + \mathbf{F}_\mathrm{body},
\end{aligned}
```

with the gravitational acceleration ``\mathbf{g}`` pointing down, the thermal expansion coefficient
``\beta``, the reference temperature ``T_\mathrm{ref}`` and the reference ``T_0`` of the temperature
field (by default ``T_\mathrm{ref}``; in an incompressible flow the first equation is
``\partial_t T + \mathbf{u}\cdot\nabla T = \kappa \nabla^2 T`` for any ``T_0``, see
[Temperature scale](@ref)). The density varies only in the gravity
term (Boussinesq approximation); the hydrostatic part ``\rho_0 \mathbf{g}`` is absorbed into the
pressure, and the lattice reference density is ``\rho_0 = 1``.

## Natural convection

The differentially heated cavity of de Vahl Davis: the left wall hot, the right wall cold, the top and
bottom insulated.

```julia
H, Ra, Pr = 32, 1e4, 0.71
N = H + 2
ν = 0.1 * H * sqrt(Pr / Ra)          # velocity scale √(gβΔT H) = 0.1
κ = ν / Pr
gβ = Ra * ν * κ / H^3                # ΔT = 1
wall(i, j) = i == 1 || i == N || j == 1 || j == N
hot(i, j) = i == 1
cold(i, j) = i == N
sim = Simulation(D2Q9(), (N, N); T = Float64, collision = TRT(ν = ν), solid = wall,
                 force = zeros(N, N, 2))
tf = ThermalFlow(sim; κ, Λ = 3 / 16, gravity = (0, -gβ), T_ref = 0.5, initial = 0.5,
                 boundaries = (hot => WallTemperature(1.0), cold => WallTemperature(0.0)))
step!(tf, 20_000)
nusselt(tf, hot; L = H, ΔT = 1)      # 2.254 (de Vahl Davis: 2.243)
```

Buoyancy needs a `Simulation` built with a per-node force (`force = zeros(dims..., D)` or
`force = (I...) -> nothing`), which `step!` overwrites at every step with
``-\beta (T - T_\mathrm{ref})\,\mathbf{g}`` (plus `body_force`). The force is computed by a
kernel on the backend of the simulation, so nothing goes through the host during a step. A per-node
force cannot be combined with the open boundaries of the flow (`velocity_bc`, `density_bc`), so
buoyancy is not available with them; forced convection is.

### Choosing the parameters

From the Rayleigh and Prandtl numbers, with the height `H` in lattice spacings and the temperature
difference `ΔT`:

- `Pr = ν / κ`, so pick `ν` (through `τ = 3ν + 1/2` of the flow) and set `κ = ν / Pr`;
- `Ra = β |g| ΔT H³ / (ν κ)`, so `β |g| = Ra ν κ / (ΔT H³)`. Only the product `β g` enters, so
  `β = 1` and `gravity = (0, -Ra * ν * κ / (ΔT * H^3))` will do.

Keep the free-fall velocity `√(β |g| ΔT H)` at or below about 0.1. With it fixed, `ν` grows with `H`
(`ν = U₀ H √(Pr/Ra)`, as above); with `ν` fixed instead (diffusive scaling), the velocity falls as `1/H`.

From physical units, with a [`UnitConverter`](@ref) `uc` of the flow:

```julia
uc = UnitConverter(D2Q9(); L = 0.1, U = 0.05, ν = 1.5e-5, ρ = 1.2, N = 64, u_lattice = 0.05)
gravity = to_lattice(uc, :acceleration, (0.0, -9.81))   # lattice units
β = 1 / 300                                              # 1/K (an ideal gas near 300 K)
κ = scalar_parameters(uc, 2.1e-5).κ                       # thermal diffusivity of air, m²/s
```

The temperatures themselves may be in °C or in kelvin (see the next section); only differences enter.

### Temperature scale

Any temperature scale gives the same result, up to rounding: the temperatures in °C, in kelvin, or
dimensionless. The lattice flow is weakly compressible (``\nabla\cdot\mathbf{u} = O(\mathrm{Ma}^2)``),
and in the conservative form ``\nabla\cdot(T\,\mathbf{u})`` a constant offset ``T_0`` of the
temperature would act as a spurious source ``-T_0 \nabla\cdot\mathbf{u}``. So the field carries the
deviation from its `reference` ``T_0`` instead, ``\partial_t T + \nabla\cdot((T - T_0)\,\mathbf{u}) =
\kappa \nabla^2 T`` (`advect_deviation = true` of [`ScalarField`](@ref)), and the buoyancy is computed
from that deviation too. ``T_0`` defaults to `T_ref`; when `T_ref` is not given (forced convection),
to `initial` if it is a number, so start the fluid at the inlet temperature (or give `reference`).
With buoyancy, give `T_ref` in the same scale as the other temperatures (`ThermalFlow(sim; …)` takes 0
when it is not given).
Through inlets and outlets, [`heat_flux`](@ref) counts the heat carried by the flow from ``T_0``: its
advective part is ``(T - T_0)\,\mathbf{u}``.

How much this matters: carrying ``T`` itself (the default of a plain `ScalarField`), shifting every
temperature of the cavity above by 30 lowers the Nusselt number by 70 %, and a shift of 293.15 (kelvin)
makes the run diverge; carrying the deviation, the Nusselt number is the same to all digits in
`Float64` and within about 6×10⁻⁶ in `Float32` (`scripts/69_thermal_offset.jl`). A field built by hand and passed to `ThermalFlow(sim, field)` keeps
its own setting; build it with `ScalarField(sim; …, reference = T₀, advect_deviation = true)`.

## Thermal boundary conditions

`boundaries` gives the conditions as pairs `selector => condition`:

| Condition | Where | Meaning |
|---|---|---|
| [`WallTemperature`](@ref)`(T)` | solid nodes | fixed temperature on the wall halfway between solid and fluid nodes (anti-bounce-back, second order) |
| [`WallHeatFlux`](@ref)`(q)` | solid nodes | heat flux `q` into the fluid per unit wall area (exact on flat walls along the axes) |
| [`Insulated`](@ref)`()` | solid nodes | zero flux, the default of every wall |
| [`InletTemperature`](@ref)`(T)` | open nodes | the temperature carried in (where the flow has `velocity_bc`) |
| [`OutletZeroGradient`](@ref)`()` | open nodes | zero gradient where the fluid leaves (where the flow has `density_bc`) |

A selector is a function of the indices returning `true` on the selected nodes, a `Bool` array, or the
name of a region of a CAD geometry ([`read_geometry`](@ref); pass `geometry` and the `grid` the
simulation was built on). Wall conditions apply to the selected solid nodes and the open ones to the
selected non-solid nodes. Later pairs override earlier ones. They become the `wall_value`, `wall_flux`,
`inflow` and `outflow` of the [`ScalarField`](@ref), so [`set_wall_value!`](@ref) and the other setters
change them between steps.

Forced convection in a heated channel:

```julia
nx, N = 64, 18
wall(i, j) = j == 1 || j == N
sim = Simulation(D2Q9(), (nx, N); collision = TRT(ν = 0.05), solid = wall,
                 velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.03, 0.0) : nothing,
                 density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing)
tf = ThermalFlow(sim; κ = 0.05,
                 boundaries = (wall => WallTemperature(1.0),
                               ((i, j) -> i == 1 && !wall(i, j)) => InletTemperature(0.0),
                               ((i, j) -> i == nx && !wall(i, j)) => OutletZeroGradient()))
step!(tf, 5000)
```

With a CAD geometry the regions of `geom.json` are the selectors. The channel with a cylinder of the
[build123d tutorial](../tutorials/cad_to_flow.md) (its export is in the test data of the package), with
a heated cylinder:

```julia
geom = read_geometry(joinpath(pkgdir(LatticeBoltzmann), "test", "data", "channel_cylinder"))
grid = Grid(geom; spacing = 0.025)
solid = solid_mask(geom, grid)
inlet, outlet = region_nodes(geom, grid, "inlet"), region_nodes(geom, grid, "outlet")
sim = Simulation(D3Q19(), size(grid); collision = TRT(ν = 0.05), solid,
                 velocity_bc = (I...) -> inlet[I...] ? (0.02, 0.0, 0.0) : nothing,
                 density_bc = (I...) -> outlet[I...] ? 1.0 : nothing)
tf = ThermalFlow(sim; κ = 0.05, geometry = geom, grid,
                 boundaries = ("cylinder" => WallTemperature(1.0), "wall" => Insulated(),
                               "inlet" => InletTemperature(0.0), "outlet" => OutletZeroGradient()))
step!(tf, 1000)
heat_flux(tf, "cylinder")
```

A wall region gets the solid nodes behind it: each wall link is labelled with the region of the
triangle it crosses first (as in [`wall_links`](@ref)), and a solid node reached by links of several
regions belongs to the one with the most links. The conditions of a `ScalarField` are per solid node,
so near the edge between two regions a few links carry the condition of the neighbouring region. An
inlet or outlet region gets the open nodes of [`region_nodes`](@ref).

The tutorial [From build123d to heat transfer: cooling a heated block](@ref) goes through a
complete case, from the CAD model to the heat flow in watts, the Nusselt number and the heat
balance.

## Outputs: heat flux and Nusselt number

- [`heat_flux`](@ref)`(tf, selector)`: the heat entering the fluid through the selected boundary during
  the next step, summed link by link (positive into the fluid). Unlike [`boundary_flux`](@ref), which
  sums all the boundary links of each fluid node, two walls meeting at a corner are kept apart.
- [`nusselt`](@ref)`(tf, selector; L, ΔT)`: the mean Nusselt number `Nu = (Q/A) L / (κ ΔT)` with the
  reference length `L` and temperature difference `ΔT` (both required), the heat flow `Q` from
  `heat_flux` and the area `A` (by default the number of axial links through the boundary, the area of
  a flat wall along the axes; give `area` for others). For the cavity, `L = H` and
  `ΔT = T_hot - T_cold` give the Nusselt number of de Vahl Davis; it is negative on the cold wall.
- [`mean_temperature`](@ref)`(tf[, selector])` and [`temperature`](@ref)`(tf)`.

## Time stepping

One `step!(tf)`:

1. the temperature ``T^n`` and the force ``-\beta (T^n - T_\mathrm{ref})\,\mathbf{g}`` (one kernel);
2. the flow ``n \to n+1``;
3. the temperature ``n \to n+1`` in the velocity ``\mathbf{u}^{n+1}``.

This is the order of the loop written by hand with [`set_force!`](@ref) and `step!(field, sim)` (with
`advect_deviation = true` for the field); the two agree to rounding, and give identical temperature and
velocity arrays in a `Float64` cavity with the temperatures around 0 (`T_ref = 0`, `test/thermal.jl`).
`ThermalFlow` computes the force from the deviation `T - T₀` in the precision of the simulation, while
the loop subtracts `T_ref` from the temperature. Both couplings are
explicit. Guo's forcing acts at the middle of the step, so the force uses a temperature half a step
earlier, and the temperature is advanced in a velocity half a step later. Each is an error of order
``\Delta t`` in the coupling, which is ``O(\Delta x^2)`` in the diffusive scaling
(``\Delta t \propto \Delta x^2``), and both vanish in a steady state. In
`scripts/65_thermal_flow_staggering.jl` the wall Nusselt number of the cavity at a fixed time of the
transient converges at second order in the diffusive scaling (ratios of successive differences 4.16 and
4.03 for `H` = 16, 32, 64, 128).

The force of the first step comes from the initial temperature. Until then the `Simulation` keeps the
force it was built with, which also set its initial distributions: building it with the buoyancy of the
initial temperature makes the start consistent; otherwise only the start-up transient differs.

## Validation

Mean Nusselt number of the differentially heated cavity (`Pr = 0.71`, velocity scale 0.1, D2Q9 TRT
flow and D2Q5 TRT temperature, `Float64`, steady state; `scripts/64_thermal_flow_cavity.jl`), against
de Vahl Davis (1983) as tabulated in arXiv:physics/0305049 (Table 1):

| Ra | H | Nu | de Vahl Davis | difference |
|---|---|---|---|---|
| 10³ | 32, 64 | 1.1180, 1.1177 | (not checked) | |
| 10⁴ | 32, 64, 128 | 2.2540, 2.2465, 2.2446 | 2.243 | +0.49 %, +0.16 %, +0.07 % |
| 10⁵ | 64, 128 | 4.5390, 4.5250 | 4.519 | +0.44 %, +0.13 % |
| 10⁶ | 128, 256 | 8.8558, 8.8315 | 8.800 | +0.63 %, +0.36 % |

At `Ra = 10⁴` the differences between successive grids fall by a factor 3.98 (second order) and the
Richardson extrapolation, 2.2440, is within 0.04 % of de Vahl Davis. The hot and cold walls give the same
Nusselt number to the digits shown. The often quoted reference value at `Ra = 10³` (1.118) is not in the
table that was checked, so it is not compared here.

Rayleigh–Bénard onset between rigid walls (`scripts/66_rayleigh_benard_onset.jl`): a small
perturbation of wavenumber ``k = \pi`` (period `2H`) decays at `Ra = 1700` and grows at `Ra = 1720`
for `H` = 16, 32 and 64. The neutral Rayleigh number interpolated between the two is 1708.9, 1708.1 and
1708.0, against the critical value 1708 of linear stability.

## Combinations

| Combination | Allowed |
|---|---|
| `EsotericPull`, turbulence models, moving walls, `shape` (the temperature sees halfway walls), GPU backends | Yes. On Metal the cavity matches the CPU `Float32` run bit for bit; a step launches four kernels, so small grids are limited by the launch time |
| 16-bit storage of the flow | Yes, but natural convection is a slow flow driven by a weak body force: the steady Nusselt number moved by −0.03 % (`Float16`), −0.51 % (`FP16S`) and +0.14 % (`FP16C`) from `Float32` storage at `Ra = 10⁴`, `H = 64` in `scripts/65_thermal_flow_staggering.jl`; check against `Float32` storage |
| Buoyancy (`gravity`) + open boundaries of the flow (`velocity_bc`, `density_bc`) | No (a per-node force excludes them); forced convection works |
| `DistributedSimulation` (MPI), the adjoint | No |

The thermal diffusivity is the molecular `κ` alone: a turbulence model raises the viscosity, but there
is no turbulent Prandtl number yet. Conjugate heat transfer (conduction inside solids) is not covered.

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["thermal.jl"]
Private = false
```
