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
  by moving walls;
- conjugate heat transfer: conduction inside solids, coupled with the fluid ([Conduction in solids](@ref)).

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
kernel on the backend of the simulation, so nothing goes through the host during a step.

### Buoyancy with an inlet and an outlet

Buoyancy works with the open boundaries of the flow (`velocity_bc`, `density_bc`), with every `outflow` treatment
and both streaming schemes. In a vertical channel with walls at two temperatures and Gr/Re = 60 the
velocity at mid height converged to the exact cubic profile at second order: the largest error was
2.9, 0.76 and 0.20 % of the mean velocity with 8, 16 and 32 nodes across
(`scripts/80_buoyancy_open_boundaries.jl`).

A `density_bc` outlet with a constant density is an outlet with a constant pressure. That is right when the
outlet face is normal to gravity and the temperature is the same all over the face, or in a fully developed
vertical flow, where the pressure does not depend on the horizontal position. It is **inconsistent with a
stratified outflow**: when gravity has a component along the face (a horizontal channel with a vertical outlet)
and ``T \ne T_\mathrm{ref}`` there, the pressure has to vary along the face as
``\partial p/\partial y = -\beta (T - T_\mathrm{ref})\, g_y``, and a constant value makes a spurious flow near the
outlet. In a horizontal channel 20 nodes high (`scripts/80_buoyancy_open_boundaries.jl`) it was 2 % of the mean velocity
at the outlet and 0.1 % one channel height upstream. To reduce it:

- Choose `T_ref` close to the temperature of the outflow. If the flow leaves at about the inlet temperature, set `T_ref`
  to the inlet temperature: no force is left there. If the walls change the temperature on the way, the mean temperature expected at the
  outlet is the better choice (with the lower wall heated, the error at the outlet was 0.7 % with the mean temperature
  and 1.9 % with the inlet temperature). The velocity inlet does not fix the pressure, so it sets no condition on `T_ref`.
- Or give `density_bc` the hydrostatic profile, ``\rho = 1 + 3p``. With a uniform temperature this removed the spurious flow
  down to 0.03 %.
- Keep the outlet at least one or two channel heights away from the region you measure.

### Choosing the parameters

From the Rayleigh and Prandtl numbers, with the height `H` in lattice spacings and the temperature
difference `ΔT`:

- `Pr = ν / κ`, so pick `ν` (through `τ = 3ν + 1/2` of the flow) and set `κ = ν / Pr`;
- `Ra = β |g| ΔT H³ / (ν κ)`, so `β |g| = Ra ν κ / (ΔT H³)`. Only the product `β g` enters, so
  `β = 1` and `gravity = (0, -Ra * ν * κ / (ΔT * H^3))` will do.

Keep the free-fall velocity `√(β |g| ΔT H)` at or below about 0.1. With it fixed, `ν` grows with `H`
(`ν = U₀ H √(Pr/Ra)`, as above); with `ν` fixed instead (diffusive scaling), the velocity falls as `1/H`.

### Inputs in physical units

`ThermalFlow(sim, uc; …)`, with the [`UnitConverter`](@ref) `uc` the flow was set up with, takes the same
keywords in SI units and converts them. Air between two plates 1 cm apart, heated from above with 50 W/m²:

```@example heatunits
using LatticeBoltzmann

uc = UnitConverter(D2Q9(); L = 0.01, U = 0.005, ν = 1.5e-5, ρ = 1.2, N = 16, τ = 1.0,
                   c_p = 1005.0)                          # specific heat, J/(kg K)
bottom(i, j) = j == 1
top(i, j) = j == 18
sim = Simulation(D2Q9(), (4, 18); T = Float64, collision = TRT(ν = viscosity(uc)),
                 solid = (i, j) -> bottom(i, j) || top(i, j))
tf = ThermalFlow(sim, uc; κ = 2.1e-5, initial = 20.0,     # m²/s, °C
                 boundaries = (top => WallHeatFlux(50.0), # W/m²
                               bottom => WallTemperature(20.0)))
step!(tf, round(Int, to_lattice(uc, :time, 60.0)))        # 60 s
hot = maximum_temperature(tf)
Q = to_physical(uc, :heat_flow, heat_flux(tf, top))       # W per metre of depth
(; T_max = hot.value, node = Tuple(hot.index), Q)
```

The exact temperature at that node, half a spacing below the top wall, is
``T_w + q (H - \Delta x/2)/(\rho c_p \kappa) = 39.13`` °C, and the plate of 4 nodes (2.5 mm) lets in 0.125 W/m.

| Input | Unit |
|---|---|
| `κ` (``k/(\rho c_p)``) | m²/s |
| `gravity`, `β` | m/s², 1/K (``1/T`` in kelvin for an ideal gas) |
| `body_force` | N/m³ |
| `WallHeatFlux(q)`, `wall_flux` | W/m² (needs `c_p`) |
| `source` | W/m³ (needs `c_p`) |
| all temperatures | °C or K, the same for all |

Heat needs the heat capacity ``\rho c_p``, so a heat flux or a source without `c_p` in the converter is an
`ArgumentError`. `gravity` needs `β` and `T_ref`, and without `T_ref` the `initial` temperature is required: the
defaults of the lattice form (`β = 1`, `T_ref = 0`) would be wrong here.

The result is an ordinary `ThermalFlow`: its temperatures are in the scale of the input and everything
else is in lattice units. [`to_physical`](@ref) converts the outputs, and [`to_lattice`](@ref) the values for
the setters. The kinds are

- `:heat_flow` for the result of [`heat_flux`](@ref): W in 3D, W per metre of depth in 2D;
- `:heat_flux_density` for a flux per area (W/m²), for example `q = to_lattice(uc, :heat_flux_density, 80.0)` and
  then `set_wall_flux!(tf.field, (i, j) -> top(i, j) ? q : nothing)`;
- `:heat_source` for a source (W/m³), as in `set_source!`.

With Unitful.jl loaded all the inputs can be quantities (not run here):

```julia
using Unitful
tf = ThermalFlow(sim, uc; κ = 21u"mm^2/s", initial = 20u"°C",
                 boundaries = (top => WallHeatFlux(5u"mW/cm^2"), bottom => WallTemperature(293.15u"K")))
to_physical(uc, :heat_flow, heat_flux(tf, top), u"mW/m")
```

Temperatures with units, °C included, are converted to kelvin, so the outputs are then in kelvin. A mix
of temperatures with units and plain numbers is an `ArgumentError`, because the scale of the plain ones is
unknown.

In `scripts/77_thermal_physical_units.jl` this conduction problem agrees with the exact temperatures to rounding.
With a uniform source between walls of fixed temperature the profile is a parabola: exact to rounding with
`Λ = 3/16`, and with the default (BGK) 0.6 % of the temperature rise off at 16 nodes at this `κ`, falling at second order.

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
| [`WallTemperature`](@ref)`(T)` | solid nodes | fixed temperature on the wall halfway between solid and fluid nodes (anti-bounce-back, second order), or on the true surface with `shape` |
| [`WallHeatFlux`](@ref)`(q)` | solid nodes | heat flux `q` into the fluid per unit wall area (exact on flat walls along the axes; per true area of curved walls with `shape`) |
| [`Insulated`](@ref)`()` | solid nodes | zero flux, the default of every wall |
| [`InletTemperature`](@ref)`(T)` | open nodes | the temperature carried in (where the flow has `velocity_bc`) |
| [`OutletZeroGradient`](@ref)`()` | open nodes | zero gradient where the fluid leaves (where the flow has `density_bc`) |

A selector is a function of the indices returning `true` on the selected nodes, a `Bool` array, a closed body (the
nodes inside a shape, a triangle mesh or the CAD geometry of a part; pass the `grid` the simulation was built on), or the
name of a region of a CAD geometry ([`read_geometry`](@ref); pass `geometry` and `grid`). Wall conditions apply to the selected solid nodes and the open ones to the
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

## [Curved walls](@id heat_curved_walls)

By default the temperature sees every wall as a staircase halfway between the nodes, also where the flow has
interpolated walls. Give `shape` (and `grid`), the ones the `Simulation` was built with, to put the walls of the
temperature at their true position too:

```julia
grid = Grid((nx, ny))
body = Sphere((10.0D, ny / 2), D / 2)
sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = ν), shape = body, grid)
tf = ThermalFlow(sim; κ, Λ = 1 / 4, shape = body, grid, boundaries = (issolid(sim) => WallTemperature(1.0),))
nusselt(tf, issolid(sim); L = D, ΔT = 1)         # divides by the true area
```

The shape can be a signed-distance shape, a triangle mesh or a CAD geometry; with a CAD geometry
(`shape = geom, grid`) the region names work in `boundaries` as above. [`ScalarField`](@ref) takes the same keywords.

| Condition | What happens on a link that crosses the wall at the fraction `d` | Accuracy |
|---|---|---|
| `WallTemperature` | anti-bounce-back interpolated to the distance `d` | second order; exact for a linear profile at any `d` |
| `WallHeatFlux(q)` | `2 w_q q (c_q·n) / c_s²` enters, `n` the unit normal of the wall into the fluid | the total heat is `q` times the true area; temperatures near the wall first order |
| `Insulated` | bounce-back | no heat passes; temperatures near the wall first order where the temperature varies along the wall |

Conduction in an annulus (radii `R` and `2R`, average over four positions on the lattice, `scripts/81_thermal_curved_walls.jl`):

| Relative error of the heat flow | R = 6 | R = 12 | R = 24 |
|---|---|---|---|
| fixed temperatures, halfway | 1.4 % | 0.69 % | 0.51 % |
| fixed temperatures, `shape` | 0.29 % | 0.070 % | 0.017 % |
| flux on the inner circle, halfway | 26 % | 27 % | 27 % |
| flux on the inner circle, `shape` | 0.61 % | 0.22 % | 0.077 % |

- Use TRT (`Λ = 1/4`) for the temperature. The error of the interpolated walls depends on `κ`; with BGK and `κ = 1` they
  were no better than the staircase in the annulus.
- The heat balance closes to rounding: [`heat_flux`](@ref) and [`boundary_flux`](@ref) use the amounts of the step itself.
- The conditions are still given per solid node, so a wall temperature that varies along a curved wall is taken at the solid node and not at the wall.
- The extra pass over the wall links cost 2 to 9 % of the speed of a `ScalarField` on the CPU
  (`scripts/82_thermal_curved_walls_benchmark.jl`; a circle in 512² and a sphere in 96³ nodes).
- `ArgumentError`: a `Simulation` with moving walls or `openings`, a shape that does not fit the solid nodes or the
  wall distances of the `Simulation`. Not every mismatch is noticed, because solid nodes outside of `shape` are taken for walls of
  `solid`, which stay halfway: a shape that is too small when the `Simulation` was built from `solid` alone, and a part left out of the
  shape whose wall crosses every link exactly at the middle.

## Outputs: heat flux and Nusselt number

- [`heat_flux`](@ref)`(tf, selector)`: the heat entering the fluid through the selected boundary during
  the next step, summed link by link (positive into the fluid). Unlike [`boundary_flux`](@ref), which
  sums all the boundary links of each fluid node, two walls meeting at a corner are kept apart.
- [`nusselt`](@ref)`(tf, selector; L, ΔT)`: the mean Nusselt number `Nu = (Q/A) L / (κ ΔT)` with the
  reference length `L` and temperature difference `ΔT` (both required), the heat flow `Q` from
  `heat_flux` and the area `A` (by default the number of axial links through the boundary, the area of
  a flat wall along the axes; with `shape` the true area; give `area` for others). For the cavity, `L = H` and
  `ΔT = T_hot - T_cold` give the Nusselt number of de Vahl Davis; it is negative on the cold wall.
- [`mean_temperature`](@ref)`(tf[, selector])` and [`temperature`](@ref)`(tf)`.
  The selector is a function, a `Bool` array, a closed body or the name of a planar inlet or outlet region, so `maximum_temperature(tf, chip)` with the CAD geometry of a chip is its hottest node.
- [`maximum_temperature`](@ref)`(tf[, selector])` and [`minimum_temperature`](@ref): the extreme temperature,
  its node and, if `grid` was given, its coordinates, as `(; value, index, position)`. The nodes of conducting solids take part;
  other solid nodes, which hold the reference value, are left out. The value is that of a node; the surface of a heated wall is half a spacing
  further and hotter.
- [`write_vti`](@ref)`(path, tf)`: a ParaView file with the density, velocity, solid mask and
  `temperature` (as is; at solid nodes that do not conduct it holds the reference value of the field). More
  arrays can be added with `fields = ("name" => array, …)`; for a time series, collect the files with
  [`write_pvd`](@ref).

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

## Forced convection: heated cylinder

A circular cylinder of diameter `D`, held at `T_w = 1`, sits in a uniform crossflow of speed `U` and
temperature `T_∞ = 0` (2D, `gravity = nothing`, `Pr = 0.7`). The flow is steady at `Re = U D / ν` = 10,
20 and 40, where the mean Nusselt number is compared with published values
(`scripts/67_heated_cylinder.jl`):

```julia
D, Re, Pr, U = 20, 20, 0.7, 0.05
nx, ny = 30D, 20D                        # 10D upstream, 20D downstream, sides 20D apart
ν = U * D / Re
sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = ν),
                 shape = Sphere((10.0D, ny / 2), D / 2), grid = Grid((nx, ny)),
                 velocity_bc = (i, j) -> i == 1 ? (0.0, 0.0) : nothing,      # start from rest
                 density_bc = (i, j) -> i == nx ? 1.0 : nothing, outflow = AveragedOutflow())
set_velocity_bc!(sim, (i, j) -> i == 1 ? (U, 0.0) : nothing; scale = 0)
cyl = issolid(sim)
tf = ThermalFlow(sim; κ = ν / Pr, Λ = 3 / 16,
                 boundaries = (cyl => WallTemperature(1.0),
                               ((i, j) -> i == 1) => InletTemperature(0.0),
                               ((i, j) -> i == nx) => OutletZeroGradient()))
Tr = round(Int, 60D / U)                 # ramp the inflow up over 60 D/U steps
for n in 1:Tr
    set_velocity_bc!(sim; scale = (1 - cos(π * n / Tr)) / 2)
    step!(tf)
end
set_velocity_bc!(sim; scale = 1)
step!(tf, round(Int, 40D / U))
# the value now; the script averages it over windows and checks that it has settled
nusselt(tf, cyl; L = D, ΔT = 1, area = π * D)
```

The flow sees the circle through interpolated bounce-back (`shape`); the temperature sees a staircase
wall halfway between its solid and fluid nodes, because `ThermalFlow` was not given the shape. The results with
`shape` in both are under "Interpolated walls for the temperature" below. The sides are
periodic, which for this steady, symmetric flow is the same as free-slip planes `20D` apart (blockage
5 %).

**The area of a curved wall.** The default area of [`nusselt`](@ref) is the number of axial links
into the wall. For a staircase circle this is twice the sum of its widths in `x` and `y`: exactly `4D`
for the even diameters and the centre at a cell corner used here, and about `4D` in general, not `π D`.
The default therefore gives `π/4` of the Nusselt number (−21.5 %), and refining the lattice does not
remove the gap. Pass the true area, `area = π * D`; with `L = D` this is `Nu = Q / (π κ ΔT)`. In 3D a
staircase sphere has approximately `1.5 π D²` axial faces.

**Results.** Mean Nusselt number with `area = π * D`, `U = 0.05`, D2Q9 TRT flow and D2Q5 TRT
temperature (`Λ = 3/16`), steady state, `Float32` on a Metal GPU (at `Re = 20`, `Float64` on the CPU
differs by 5e-6 relative at `D = 10` and agrees to four significant figures at `D = 20`). The
references are those tabulated in Table 8 of arXiv:2403.02293 (Pr = 0.7); we did not consult the
original papers or check their own Prandtl numbers:

| Re | D = 10 | D = 20 | D = 40 | Bharti et al. (2007) | difference at D = 40 | four selected studies in Table 8 |
|---|---|---|---|---|---|---|
| 10 | 1.9222 | 1.9012 | 1.8961 | 1.8623 | +1.82 % | 1.81–1.87 |
| 20 | 2.5503 | 2.5123 | 2.5034 | 2.4653 | +1.55 % | 2.41–2.52 |
| 40 | 3.4178 | 3.3504 | 3.3337 | 3.2825 | +1.56 % | 3.20–3.43 |

The four studies are Bharti, Chhabra & Eswaran (2007), Dennis, Hudson & Smith (1968), Lange, Durst &
Breuer (1998) and Soares, Ferreira & Chhabra (2005); the same table lists a correlation of Sparrow et
al. (2004) that is lower (3.08 at Re = 40). Table 2 of arXiv:2303.17562 (Pr = 0.71) gives 2.433–2.448
at Re = 20 (two other studies) and 3.20–3.255 at Re = 40 (three). The drag coefficients at `D = 40`,
3.044, 2.175 and 1.616, compare with 2.69–3.17, 1.95–2.16 and 1.44–1.59 in Table 8.

**Domain size.** At `Re = 20` the effect of the domain size is larger than the scatter between
resolutions with `D ≥ 18`. Doubling the domain (sides 40D
apart, inlet 20D upstream and outlet 40D downstream, blockage 2.5 %) lowers the Nusselt number at
`D = 10` by 1.43 %, 1.23 % and 1.13 % at `Re` = 10, 20 and 40 (by 1.41 % at `D = 20`, `Re = 10`) and the
drag coefficient by 4–5 %; quadrupling it (blockage 1.25 %, `Re = 20`) lowers them by 1.76 % and
6.5 %, which brings the drag (2.038) inside the range of Table 8. Each halving of the blockage takes
off about half as much as the previous one (the inlet and outlet move with the sides, so this is not
the blockage alone). A geometric extrapolation of the three domains at `D = 10` puts an unconfined
cylinder about 2 % below the 5 % domain at `Re = 20`; assuming the same relative correction at fine
resolution gives about 2.44, 1 % below Bharti et al. and inside the 2.41–2.52 of the four studies. The larger domains need a longer ramp and longer averaging windows, in
proportion to their length (the period of the pressure waves grows with it).

**Resolution.** The staircase makes the convergence irregular. At `Re = 20`:

| D | 10 | 12 | 14 | 16 | 18 | 20 | 24 | 28 | 32 | 36 | 40 | 48 | 80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Nu | 2.5503 | 2.4982 | 2.5236 | 2.5499 | 2.5076 | 2.5123 | 2.4848 | 2.4959 | 2.5087 | 2.4975 | 2.5034 | 2.4879 | 2.4889 |
| D_eff / D − 1 | +0.9 % | −0.5 % | +0.7 % | +1.7 % | +0.3 % | +0.3 % | −0.5 % | +0.0 % | +0.5 % | +0.1 % | +0.3 % | −0.2 % | −0.0 % |

`D_eff = √(4 n / π)` is the diameter of the circle with the area of the `n` solid nodes. The
staircases of different `D` are not similar, and the Nusselt number follows their size: `D` = 12 and
24, whose staircases are 0.5 % too small, fall below their neighbours, and `D = 16` (1.7 % too large)
lies above. The sequence 10, 20, 40 alone looks second order (the differences fall by factors of 4.0–4.3
at all three Reynolds numbers), but `D = 80` does not continue it, so do not rely on an order of
convergence. For `D ≥ 18` the values lie within ±0.6 % of 2.499 and for `D ≥ 36` within about ±0.3 % of
2.496 (2.4879 at `D = 48`, 2.4889 at `D = 80`).

**Interpolated walls for the temperature.** The same runs with `ThermalFlow(sim; …, shape, grid)`, again with
`area = π * D` (`scripts/83_heated_cylinder_curved_walls.jl`), at `Re = 20`:

| D | 10 | 12 | 16 | 20 | 24 | 32 | 40 |
|---|---|---|---|---|---|---|---|
| Nu, staircase | 2.5503 | 2.4982 | 2.5499 | 2.5123 | 2.4848 | 2.5087 | 2.5034 |
| Nu, `shape` | 2.4885 | 2.4901 | 2.4851 | 2.4862 | 2.4871 | 2.4856 | 2.4855 |
| Nu, `shape`, default area | 2.4647 | 2.4719 | 2.4732 | 2.4777 | 2.4806 | 2.4814 | 2.4825 |

The irregular scatter is gone: all values lie between 2.4851 and 2.4901, already at `D = 10`, while those of the staircase
scatter between 2.4848 and 2.5503 over the same resolutions (2.4889 at `D = 80`). At `Re` = 10 and 40 the new values are 1.8869 and 3.3070 at `D = 10`,
1.8862 and 3.3030 at `D = 20`. They are 1.3 %, 0.9 % and 0.6 % above Bharti et al. at `Re` = 10, 20 and 40 (`D = 20`). That remaining
difference does not shrink with the resolution; the domain size (above) is larger than it. The default area is the sum over the links, 1 % larger than
`π D` at `D = 10` and 0.2 % at `D = 32`.

**Vortex shedding, `Re = 100`.** Above `Re ≈ 47` the wake sheds vortices and the heat flow oscillates. The same setup with
`shape` for the flow and the temperature (`scripts/84_heated_cylinder_re100.jl`), averaged over a whole number of periods of the
lift (12–26) from `160 D/U` after the start (`320 D/U` in the larger domain) on, gives the time-averaged Nusselt number, the mean drag coefficient and the Strouhal number.
The means of the first and the second half of the periods differ by less than 0.03 %:

| blockage | D | U | Nu | C_D | St |
|---|---|---|---|---|---|
| 5 % | 10 | 0.05 | 5.017 | 1.434 | 0.168 |
| 5 % | 16 | 0.05 | 5.145 | 1.399 | 0.169 |
| 5 % | 20 | 0.05 | 5.171 | 1.407 | 0.169 |
| 5 % | 20 | 0.025 | 5.166 | 1.403 | 0.169 |
| 5 % | 40 | 0.05 | 5.173 | 1.393 | 0.170 |
| 2.5 % | 10 | 0.05 | 4.987 | 1.394 | 0.165 |
| 2.5 % | 20 | 0.05 | 5.132 | 1.366 | 0.166 |

Published simulations with `Pr = 0.7` give 5.13 (Baranyi 2003: 5.132; arXiv:2501.00143: 5.13) with a spread of 5.02–5.21, and the
correlation of Churchill & Bernstein 5.16. `D = 10` is too coarse here (3 % below `D = 40`), while `D = 20` is within 0.1 % of `D = 40` (both at 5 % blockage;
`D = 40` was not run in the larger domain).
Doubling the domain lowers the Nusselt number by 0.6–0.7 %, the drag by 3 % and the Strouhal number by 2 %; the drag at 2.5 % blockage
is still above the 1.32–1.35 of the simulations we read. We found no published value of the effect of the blockage on the heat transfer at 2–5 %.

**Other errors** (`Re = 20`, `D = 20` unless stated):

- Halving the flow speed (`U = 0.025`, with `ν` halved too): −0.07 %, a small sensitivity to the flow speed
  (the relaxation times change too).
- Halfway bounce-back for the flow as well (`interpolated = false`, the flow sees the same staircase):
  −0.59 %, and the drag coefficient +0.5 %.
- BGK for the temperature (`Λ = nothing`, the default of `ThermalFlow` and `ScalarField`) instead of TRT with
  `Λ = 3/16`: +1.90 % at `D = 10` and +0.46 % at `D = 20`, on the CPU in `Float64`.
- `Float64` on the CPU instead of `Float32` on the GPU: 5e-6 at `D = 10`; the same four digits at `D = 20`.
- The steady heat balance closes: the heat from the cylinder and the net heat through the inlet and the
  outlet (time averages) agree to 0.2 % or better in all converged runs.

**Recommendations for curved heated walls.**

- Give `ThermalFlow` the `shape` and `grid` of the flow. Without them the walls of the temperature are a staircase.
- Pass the true area to [`nusselt`](@ref) (`area = π * D` for a cylinder). Without `shape` the default link count is
  the staircase area; with it the default is the true area to 1 % at `D = 10`.
- Use TRT for the temperature. The runs here used `Λ = 3/16`; `1/4`, used in the annulus above, serves as well.
- With staircase walls, resolve the body with about 20 nodes or more; in this benchmark (`Re = 20`) the staircase gave a
  scatter of about ±0.6 % between resolutions (at 10–16 nodes, up to 2.5 % above the fine-lattice values); compare a
  few resolutions instead of extrapolating from two.
- Keep the sides and the open boundaries far away: here the domain size changed the Nusselt number
  by more than the scatter between resolutions with `D ≥ 18`.
- Start the inflow from rest and ramp it up (`set_velocity_bc!(sim; scale)`), and average the outputs
  over time: a sudden start leaves pressure waves between the inlet and the outlet that move the
  Nusselt number by ±0.1 % and the drag by ±2 % for hundreds of thousands of steps.
- Use `outflow = AveragedOutflow()` when you measure the heat leaving through the outlet. With the
  default `RegularizedOutflow()` the velocity of the outlet nodes can alternate from step to step, and
  so does the heat flux through the outlet (its sign changed every step in a small test); the steady
  solution is the same.

## Turbulent Prandtl number

With a turbulence model in the flow, the temperature diffuses with the molecular `κ` alone unless
`Pr_t` is given:

```julia
sim = Simulation(D3Q19(), dims; collision = Smagorinsky(TRT(ν = ν); C = 0.1), solid, force)
tf = ThermalFlow(sim; κ = ν / 0.71, Pr_t = 0.85, boundaries)
```

Then the diffusivity of each node is ``\kappa + \nu_t / Pr_t``, with the eddy viscosity ``\nu_t`` that the
collision of the flow uses in the same step ([`Smagorinsky`](@ref) or [`WALE`](@ref); the extra viscosity of
a sponge layer is left out). There is no default value; about 0.85 is common for air in wall-bounded flows. `Pr_t` without a turbulence
model is an `ArgumentError`.

- `diffusivity(tf.field)` returns the effective diffusivity of the last step as an array.
- `nusselt` keeps dividing by the molecular `κ`, while the heat flux includes the part the eddy
  diffusivity carries.
- The limits of the models carry over: `Smagorinsky` has an eddy viscosity in laminar shear and at walls, so
  there it raises the heat flux too. In a Couette flow (`scripts/78_node_diffusivity.jl`) the Nusselt number is
  ``1 + \nu_t / (Pr_t \kappa)`` to 0.02 %. `Pr_t` has not been compared with measured
  or directly simulated turbulent heat transfer.
- Each step reads the flow once more (`Smagorinsky`) or twice (`WALE`): on the CPU
  the coupled step ran at about 0.5 to 0.75 times the speed without `Pr_t`
  (`scripts/79_node_diffusivity_benchmark.jl`, D2Q9, 256², on a busy machine).

A [`ScalarField`](@ref) of its own also takes a diffusivity per node, `κ` as an array or a function of the
indices, for example for layers of different materials in a fluid at rest.

## Conduction in solids

By default a solid is only a wall: it has a given temperature or lets a given heat flux through. With `solids`
the temperature is solved inside selected solid nodes as well, and heat passes between solid and fluid without any condition at
the surface (conjugate heat transfer). A heated block in a channel, in physical units:

```julia
uc = UnitConverter(D2Q9(); L = 0.01, U = 0.05, ν = 1.5e-5, ρ = 1.2, N = 20, τ = 0.65, c_p = 1005.0)   # air
nx, ny = 120, 42
wall(i, j) = j == 1 || j == ny
chip(i, j) = 30 <= i <= 49 && 2 <= j <= 11                       # 10 mm × 5 mm
inlet(i, j) = i == 1 && !wall(i, j)
outlet(i, j) = i == nx && !wall(i, j)
U = to_lattice(uc, :velocity, 0.05)
sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = viscosity(uc)), solid = (i, j) -> wall(i, j) || chip(i, j),
                 velocity_bc = (i, j) -> inlet(i, j) ? (U, 0.0) : nothing,
                 density_bc = (i, j) -> outlet(i, j) ? 1.0 : nothing, outflow = AveragedOutflow())
silicon = SolidMaterial(conductivity = 150.0, heat_capacity = 1.2e3, heat_source = 1e5)     # W/(m K), J/(m³ K), W/m³
tf = ThermalFlow(sim, uc; κ = 2.1e-5, initial = 20.0, solids = chip => silicon,
                 boundaries = (inlet => InletTemperature(20.0), outlet => OutletZeroGradient()))
step!(tf, 20_000)
maximum_temperature(tf).value                                # °C, inside the chip
to_physical(uc, :heat_flow, heat_flux(tf, chip))             # W per metre of depth: → 5 (what the chip generates)
```

- `solids` takes pairs `selector => SolidMaterial(…)`. A selector is a function of the indices, a `Bool` array or a closed body ([below](@ref conjugate_bodies)) and applies to the solid
  nodes of the flow; a later pair overrides an earlier one. The name of a CAD region is refused, because a region is a surface.
- [`SolidMaterial`](@ref) has a conductivity, a heat capacity per volume (or `density` and `specific_heat`) and, if wanted, a heat source. In
  `ThermalFlow(sim; …)` these are the ratios `k_s / k_f` and `(ρ c_p)_s / (ρ c_p)_f`, and the heat source is in lattice units.
- Solid nodes that are not selected stay thermal walls, also behind a conducting solid.
- `heat_flux(tf, solid)` and `nusselt(tf, solid; L, ΔT)` of a conducting solid give the heat that crosses its surface into the fluid;
  temperatures, their means and extremes include the solid.
- **Steady problems.** The steady temperature does not depend on the heat capacity of a solid, only the time to reach it does. The example gives silicon the heat capacity
  of air (about 1.2 kJ/(m³ K)) in place of 1.6 MJ/(m³ K), which would take over a thousand times as many steps. For a transient, give the real value.
- The edges of the lattice are periodic for the solids too, also with an inlet and an outlet. Leave the end planes of a plate that spans the channel out of `solids`.
- The heat sources of the solids belong to the source of `tf.field`: [`set_source!`](@ref) replaces them too.
- `Λ = 1/4` (TRT) is the default as soon as `solids` is given. Around a cylinder of 1000 times the conductivity of the fluid BGK had 2.5 to 5 times the error,
  with gradients inside the cylinder that are not there.

### [CAD bodies and shapes](@id conjugate_bodies)

Each solid part can be given by its own closed body: a shape (`Box`, `Sphere`, their combinations), a [`TriangleMesh`](@ref) or a
[`CADGeometry`](@ref). From CAD, export one directory for the fluid region and one for each part, all in the same coordinates and unit, the parts with
`interior="solid"`:

```julia
dir = joinpath(pkgdir(LatticeBoltzmann), "test", "data", "heat_sink")
air, sink, chip = (read_geometry(joinpath(dir, part)) for part in ("fluid", "sink", "chip"))
grid = Grid(air; spacing = 1.0)                                          # mm
sim = Simulation(D3Q19(), size(grid); collision = TRT(ν = 0.05), solid = solid_mask(air, grid))
tf = ThermalFlow(sim; κ = 0.07, grid, solids = (sink => SolidMaterial(conductivity = 7800, heat_capacity = 1),
                                                chip => SolidMaterial(conductivity = 80, heat_capacity = 1, heat_source = 1e-4)))
heat_flux(tf, sink), maximum_temperature(tf, chip)
```

A body takes the nodes inside it that are solid in the flow. The solid nodes of the flow come from the fluid region, those of a part from the
part itself, so the two must fit together. Meshes that share a face divide the nodes between them without gap or overlap. The pairs of `solids` given by
bodies are checked:

| Finding | Response |
|---|---|
| Nodes inside the body are fluid in the flow, each of them next to (also diagonally) a solid node of the body | warning with their number; they stay fluid |
| The same, but some lie farther away: a thicker layer, or a fin more than one node tall that is missing in the flow | `ArgumentError` |
| Solid nodes of no body between a body and the fluid, or between two of the solids, one node thick | warning with their number: they insulate |
| The body touches the fluid neither itself nor through other solids | warning |
| A mesh or CAD body extends beyond the lattice | warning: the part outside, and its heat, is cut off. `Grid(geometry; spacing, padding)` with more `padding` makes room |
| No solid node inside the body; a CAD geometry whose inside is fluid; a unit that differs from that of `geometry` or of another body in `solids`; no `grid` | `ArgumentError` |

A gap of two or more nodes between a body and the fluid is not looked for (it may be meant), unless no other way leads from the body to the fluid. Give `geometry` as well: without it the unit of a CAD body
in `heat_flux` or `maximum_temperature` cannot be compared with anything. Nodes exactly on a face shared by two
signed-distance shapes belong to neither; shift the grid or use meshes. To skip the checks give `solid_mask(body, grid)`, a `Bool` array. The same array is the way with MPI:
bodies as selectors are an `ArgumentError` on a [`DistributedSimulation`](@ref).
The heat source is per volume: divide the power by the volume of the part ([`volume`](@ref) of its mesh times `unit_to_m^3`), and check the number of nodes
against that volume, since the heat is generated in the nodes.

The tutorial [A heat sink on a chip: conduction and air cooling](@ref) goes through a complete case.

### Scheme

With the heat capacity ``C`` and the conductivity ``k`` of each node relative to the heat capacity of the fluid the field solves

```math
\partial_t (C T) + \nabla\cdot(C T \mathbf{u}) = \nabla\cdot(k \nabla T) + S
```

with ``C T = \sum_q g_q`` (plus ``S/2`` before the collision, minus ``S/2`` after it, with a source) and the equilibrium

```math
g_q^\mathrm{eq} = w_q \left(C_0 T + C T\, \frac{\mathbf{c}_q\cdot\mathbf{u}}{c_s^2}\right)\ (q \ne 0), \qquad
g_0^\mathrm{eq} = C T - (1 - w_0)\, C_0 T, \qquad k = C_0 c_s^2 \left(\tau - \tfrac12\right).
```

The moving populations carry ``C_0 T`` with one constant ``C_0``, the smallest heat capacity of all nodes, so they mean the same on both sides
of an interface and nothing has to be done there. The method is that of Korba & Li (2019) and arXiv:2410.23802 (see `docs/references.md`).

- The surface of a solid lies halfway between the nodes, a staircase if it is curved. `shape` for the temperature cannot be combined with `solids`.
- The relaxation time follows from the conductivity: a metal in air has ``\tau`` in the thousands. That is stable, and exact for a steady one-dimensional profile.
- The diffusivity along the flow is ``k\,(1 - u^2/(C_0 c_s^2))`` in the fluid. Next to aluminium in water, ``C_0 = 0.58``, that is 5 % less at ``u = 0.1`` (D2Q5).
  With a solid of very small heat capacity the flow must be slow enough, ``u^2 \ll C_0 c_s^2``, or the temperature is unstable; below ``C_0 = 0.1`` a warning is given.
- In single precision the heat a step adds to a metal in air is below the last digit of what the node holds. An extra array keeps the part
  that rounding would lose, so `Float32` works there too.

### Accuracy

Measured in `scripts/87_conjugate_heat.jl`:

| Test | Result |
|---|---|
| Contact of two half-spaces, ratios of `k` and `C` both 4 | temperature of the interface 0.80000 (exact 0.8); largest error 1.0e-3, 2.6e-4, 6.4e-5 with 50, 100, 200 nodes per side |
| Steady layers, ratio of `k` 10⁴ | largest error 1.1e-14 (`Float64`), 2.3e-6 (`Float32`) |
| Fluid layer in motion on a solid layer, temperature of the walls `cos(κx + ωt)` | second order: orders 1.88 and 1.97 at 16, 32, 64 nodes |
| Cylinder of radius `R` = 6, 12, 24 nodes in a uniform gradient (staircase surface) | orders 1.1 to 1.5; error of the temperature 0.40 %, 0.16 %, 0.21 % at `R` = 24 for ratios of `k` 0.1, 10, 1000 |
| Annulus of two layers, radii 1 : 2 : 3, inner radius 6, 12, 24 nodes | error of the heat flow 0.57 %, 0.52 %, 0.27 % (ratio 4), 1.70 %, 0.51 %, 0.28 % (ratio 0.25) |
| Cavity with a conducting square of half the width, `Pr` = 0.71 | see below |

Mean Nusselt number of the cavity against Table 2 of House, Beckermann & Smith (1990), whose own value for the empty cavity lies about 1 % above the benchmark:

| Ra | `k_s / k_f` | H = 64 | H = 128 | House et al. |
|---|---|---|---|---|
| 0 | 0.2, 1, 5 | 0.7067, 1.0000, 1.4134 | 0.7070, 1.0000, 1.4140 | 0.7069, 1.0000, 1.4138 |
| 10⁵ | 0.2, 1, 5 | 4.6399, 4.5199, 4.3356 | 4.6261, 4.5062, 4.3218 | 4.6257, 4.5061, 4.3221 |

At `Ra` = 10⁵ and `H` = 32 the flow itself is unstable in the long run (``\tau`` = 0.526), also in the cavity without a solid.

Speed (`scripts/88_conjugate_heat_benchmark.jl`, Apple M2, `Float32`): a coupled step on the CPU ran at about 0.85 times the speed of the same case with the solid as a wall
(D2Q9, 256²). The temperature alone ran at 0.55 (D2Q5) and 0.87 (D3Q7) times the speed of a diffusivity per node on the CPU, 0.80 and 0.86 on Metal. Without `solids` nothing changes.

A [`ScalarField`](@ref) of its own takes `conducting` (which solid nodes), `capacity` and `κ` per node for the same equation.

## Combinations

| Combination | Allowed |
|---|---|
| `EsotericPull`, turbulence models (also with a turbulent Prandtl number `Pr_t`), moving walls (halfway walls of the temperature only), `shape` (also for the temperature, see "Curved walls"), GPU backends | Yes. On Metal the cavity matches the CPU `Float32` run bit for bit; a step launches four kernels, so small grids are limited by the launch time |
| 16-bit storage of the flow | Yes, but natural convection is a slow flow driven by a weak body force: the steady Nusselt number moved by −0.03 % (`Float16`), −0.51 % (`FP16S`) and +0.14 % (`FP16C`) from `Float32` storage at `Ra = 10⁴`, `H = 64` in `scripts/65_thermal_flow_staggering.jl`; check against `Float32` storage |
| Buoyancy (`gravity`) + open boundaries of the flow (`velocity_bc`, `density_bc`) | Yes. A constant outlet density contradicts a stratified outflow along gravity; choose `T_ref` near the outflow temperature ([Buoyancy with an inlet and an outlet](@ref)) |
| `DistributedSimulation` (MPI) | Yes, see [Heat transfer and scalars](@ref). Not with names of CAD regions, mesh or CAD shapes, closed bodies as selectors, or `WALE` |
| Conducting solids (`solids`) | With everything above except `shape` of the temperature (`ArgumentError`); the flow may have interpolated walls. The solids must be at rest |
| The adjoint | No |

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["thermal.jl"]
Private = false
```
