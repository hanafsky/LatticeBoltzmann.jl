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

The same scales give the lattice diffusivity of a passive scalar. Salt in water has a
diffusivity of roughly ``1.5 \times 10^{-9}`` m²/s, a Schmidt number near 700, which this
grid cannot resolve: [`scalar_parameters`](@ref) warns that the relaxation time of the
scalar is too close to 1/2. A heat-like diffusivity is fine:

```@example units
scalar_parameters(uc, 1.4e-7)     # thermal diffusivity of water, Pr ≈ 7
```

## Stability warnings

The constructor warns when the lattice velocity is above 0.1 (Ma ≈ 0.17) or when
``\tau < 0.51``. Both thresholds are empirical; the docstring of [`UnitConverter`](@ref)
gives the records they come from. Pass `warn = false` to silence them, for example when a
`Cumulant` operator is meant to run close to ``\tau = 1/2``.

## Quantities with units

Inputs are plain numbers in SI units. Accepting `Unitful.jl` or `DynamicQuantities.jl`
quantities is planned as a package extension.

## Reference

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["units.jl"]
Private = false
```
