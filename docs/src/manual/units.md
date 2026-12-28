```@meta
CurrentModule = LatticeBoltzmann
```

# Physical units

Every input of a [`Simulation`](@ref) is in lattice units: the grid spacing, the time step
and the reference density are all 1. A [`UnitConverter`](@ref) picks the scales that map a
problem stated in SI units onto the lattice, and converts results back.

## Choosing the scales

Three scales fix all others: the grid spacing ``\Delta x``, the time step ``\Delta t`` and
the density ``\rho``. The grid spacing comes from the resolution, the number of cells
``N`` across a characteristic length ``L``:

```math
\Delta x = \frac{L}{N}.
```

The time step can be chosen in two ways.

- **Acoustic scaling** fixes the lattice velocity ``u_\mathrm{lb}`` that represents the
  characteristic velocity ``U``: ``\Delta t = u_\mathrm{lb} \Delta x / U``. The Mach number
  ``\mathrm{Ma} = u_\mathrm{lb} / c_s`` (with ``c_s = 1/\sqrt{3}``) stays the same when the
  grid is refined, and the relaxation time moves away from 1/2.
- **Diffusive scaling** fixes the relaxation time ``\tau``, that is the lattice viscosity
  ``\nu_\mathrm{lb} = c_s^2 (\tau - 1/2)``: ``\Delta t = \nu_\mathrm{lb} \Delta x^2 / \nu``.
  Refining the grid lowers the lattice velocity, and with it the compressibility error.

Either way the Reynolds number is the same in both unit systems,
``\mathrm{Re} = U L / \nu = u_\mathrm{lb} N / \nu_\mathrm{lb}``.

## Example: water past a cylinder

Water (``\nu = 1.0 \times 10^{-6}`` m²/s, ``\rho = 1000`` kg/m³) flows at 1 cm/s past a
cylinder of diameter 1 cm, so Re = 100. With 20 cells across the diameter and a lattice
velocity of 0.05:

```@example units
using LatticeBoltzmann

uc = UnitConverter(D2Q9(); L = 0.01, U = 0.01, ν = 1.0e-6, ρ = 1000.0, N = 20,
                   u_lattice = 0.05)
```

The lattice viscosity goes straight into a collision operator. Lengths and times become
numbers of cells and steps:

```@example units
nx = round(Int, to_lattice(uc, :length, 0.2))      # a channel 20 cm long
ny = round(Int, to_lattice(uc, :length, 0.05))     # and 5 cm wide
nsteps = round(Int, to_lattice(uc, :time, 10.0))   # 10 s of flow
u_in = to_lattice(uc, :velocity, 0.01)
sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = viscosity(uc)))
(; nx, ny, nsteps, u_in, ν = viscosity(sim.collision))
```

Results come back with [`to_physical`](@ref). In two dimensions the lattice is a slab of
unit depth, so a force from [`wall_force`](@ref) becomes a force per metre of depth. The
pressure of a `Simulation` is ``c_s^2 (\rho - 1)`` in lattice units:

```@example units
F = to_physical(uc, :force, (2.0e-3, 1.0e-4))    # e.g. wall_force(sim, cylinder), in N/m
p = to_physical(uc, :pressure, (1.0001 - 1) / 3) # from a lattice density of 1.0001, in Pa
(; F, p)
```

The same scales give the lattice diffusivity of a passive scalar. For heat in water
(thermal diffusivity ``1.4 \times 10^{-7}`` m²/s, Prandtl number about 7) the relaxation
time of the scalar on this grid is below the margin of 0.51, and
[`scalar_parameters`](@ref) would warn (silenced here):

```@example units
scalar_parameters(uc, 1.4e-7; warn = false)
```

A finer grid with diffusive scaling moves both relaxation times away from 1/2 while the
lattice velocity stays small:

```@example units
fine = UnitConverter(D2Q9(); L = 0.01, U = 0.01, ν = 1.0e-6, ρ = 1000.0, N = 40, τ = 0.58)
(; u = fine.u_lattice, τ = fine.τ, scalar = scalar_parameters(fine, 1.4e-7))
```

Heat fluxes (W/m²), heat sources (W/m³) and heat flows (W) also need the specific heat: give `c_p` to the
converter. [`ThermalFlow`](@ref)`(sim, uc; …)` then takes its inputs in physical units, see
[Inputs in physical units](@ref):

```@example units
warm = UnitConverter(D2Q9(); L = 0.01, U = 0.01, ν = 1.0e-6, ρ = 1000.0, N = 40, τ = 0.58, c_p = 4180.0)
(; q = to_lattice(warm, :heat_flux_density, 500.0),      # for WallHeatFlux or set_wall_flux!
   Q = to_physical(warm, :heat_flow, 0.01))              # from heat_flux(tf, wall), W per metre of depth
```

Large Schmidt numbers, such as salt in water (``\mathrm{Sc}`` in the hundreds), are out of
reach of a plain grid: the lattice diffusivity becomes tiny and the relaxation time of the
scalar is pinned at 1/2.

## Stability warnings

The constructor warns when the lattice velocity is above 0.1 (Ma ≈ 0.17) or when
``\tau < 0.51``. Both thresholds are empirical; the docstring of [`UnitConverter`](@ref)
gives the records they come from. Pass `warn = false` to silence them, for example when a
`Cumulant` operator is meant to run close to ``\tau = 1/2``.

## Quantities with units

Without further packages, the physical inputs are plain numbers in SI units. With
[Unitful.jl](https://github.com/PainterQubits/Unitful.jl) loaded, a package extension lets
them carry units. Add Unitful to your environment (`] add Unitful`), then:

```julia
using LatticeBoltzmann, Unitful

uc = UnitConverter(D2Q9(); L = 1u"cm", U = 1u"cm/s", ν = 1u"mm^2/s", ρ = 1u"g/cm^3",
                   N = 20, u_lattice = 0.05)   # the same scales as the water cylinder above
```

`L`, `U`, `ν`, `ρ` and `c_p` (and the diffusivity of [`scalar_parameters`](@ref)) are converted to
SI units; plain numbers can still be mixed in and are taken as SI. `N`, `u_lattice`, `Ma`
and `τ` are dimensionless and stay plain numbers.

[`to_lattice`](@ref) takes quantities in any unit of the right dimension, and returns plain
lattice values. A fourth argument of [`to_physical`](@ref) gives the result as a quantity
in that unit:

```julia
nx = round(Int, to_lattice(uc, :length, 20u"cm"))       # 400 cells
nsteps = round(Int, to_lattice(uc, :time, 1u"minute"))  # 24000 steps
g = to_lattice(uc, :acceleration, (0, -981u"cm/s^2"))     # plain numbers are SI
to_physical(uc, :velocity, 0.05, u"cm/s")                # ≈ 1 cm/s
to_physical(uc, :velocity, velocity(sim), u"mm/s")       # an array of quantities
to_physical(uc, :force, wall_force(sim, cylinder), u"mN/m")
```

A quantity of the wrong dimension throws an `ArgumentError` that names the expected unit.
A dynamic viscosity, such as `1u"mPa*s"` for `ν`, is a common slip; the message says to
divide it by the density. Lattice values have no units, so passing a quantity to
`to_physical` is an error too.

These blocks are not run when the documentation is built (Unitful.jl is not a dependency of
the documentation); the same conversions are checked in the test suite.
`DynamicQuantities.jl` is not supported yet.

## Reference

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["units.jl"]
Private = false
```
