# Conversion between physical (SI) units and lattice units.
#
# Lattice units: grid spacing 1, time step 1, reference density 1. A physical problem is
# mapped onto the lattice by three scales, the grid spacing Δx, the time step Δt and the
# density ρ (the "mass scale" is ρ Δx³). Every other quantity follows from its dimension:
#
#     velocity      Δx/Δt          viscosity, diffusivity   Δx²/Δt
#     acceleration  Δx/Δt²         pressure                 ρ Δx²/Δt²
#     force density ρ Δx/Δt²       force (D dimensions)     ρ Δx^(D+1)/Δt²
#
# Temperatures keep their unit (1 K stays 1), so heat needs the heat capacity ρ c_p on top:
#
#     heat flux density ρ c_p Δx/Δt     heat source ρ c_p/Δt     heat flow ρ c_p Δx^D/Δt
#
# Δx comes from the resolution (cells per characteristic length). Δt is chosen either by
# fixing the lattice velocity (acoustic scaling) or the relaxation time (diffusive scaling).

# Thresholds of the stability warnings. See the docstring of `UnitConverter` for where the
# numbers come from.
const MAX_LATTICE_SPEED = 0.1
const MIN_TAU_MARGIN = 0.01
# Both are compared with a relative tolerance of 1e-5, so that inputs given in Float32
# (`0.1f0`, `0.51f0`) count as being at the limit.

"""
    UnitConverter(lattice; L, U, ν, ρ, N, u_lattice | Ma | τ, c_p = nothing, warn = true)

Scales that map a flow given in physical units onto the lattice, and back.

The physical inputs are numbers in SI units (metre, second, kilogram), or quantities with
units when Unitful.jl is loaded (see below):

- `L`: characteristic length [m] (for example the diameter of a cylinder)
- `U`: characteristic velocity [m/s] (for example the inflow speed)
- `ν`: kinematic viscosity [m²/s]
- `ρ`: density [kg/m³]
- `N`: number of lattice cells per `L`, so that the grid spacing is `Δx = L / N`
- `c_p`: specific heat capacity [J/(kg K)], only needed to convert heat fluxes, heat sources and
  heat flows (see [`to_physical`](@ref) and [`ThermalFlow`](@ref))

With Unitful.jl loaded, `L`, `U`, `ν`, `ρ` and `c_p` can also be quantities with units, such as
`L = 1u"cm"` or `ν = 1u"mm^2/s"`. They are converted to SI units, and a quantity of the
wrong dimension (for example a dynamic viscosity in Pa s for `ν`) throws an
`ArgumentError`. `N`, `u_lattice`, `Ma` and `τ` are plain numbers.

The time step `Δt` is chosen by exactly one of

- `u_lattice`: the lattice velocity that represents `U` (*acoustic scaling*),
  `Δt = u_lattice Δx / U`. `Ma = u_lattice √3` can be given instead.
- `τ`: the relaxation time of the flow (*diffusive scaling*),
  `ν_lattice = (τ - 1/2) / 3`, `Δt = ν_lattice Δx² / ν`.

`lattice` is one of the flow lattices (`D2Q9()`, `D3Q19()`, `D3Q27()`). It fixes the
number of dimensions, which the conversion of forces needs, and the speed of sound
`c_s = 1/√3`.

The result has the fields

| field | meaning |
|:--|:--|
| `Δx`, `Δt` | grid spacing [m] and time step [s] |
| `ν_lattice` | lattice kinematic viscosity, to pass as `BGK(ν = …)`, `TRT(ν = …)`, … |
| `τ` | relaxation time `3 ν_lattice + 1/2` |
| `u_lattice` | lattice velocity that represents `U` |
| `Re`, `Ma` | Reynolds number `U L / ν` and Mach number `u_lattice / c_s` |
| `L`, `U`, `ν`, `ρ`, `N`, `c_p` | the inputs (`c_p` is `nothing` when not given) |

`viscosity(uc)` returns `ν_lattice`. Quantities are converted with [`to_lattice`](@ref) and
[`to_physical`](@ref); [`scalar_parameters`](@ref) does the same for the diffusivity of a
[`ScalarField`](@ref).

# Warnings

With `warn = true` (the default) the constructor warns when

- `u_lattice > 0.1` (`Ma > 0.17`). The equilibrium is expanded to second order in the
  velocity, so the compressibility error grows with `Ma²`: in `notebooks/07` halving the
  inflow speed cut the change of the drag coefficient to about a quarter. Peak speeds in
  the flow are higher than `U` (about 1.5 `U` in the shear layer of `notebooks/15`).
  The limit `|u| ≲ 0.1` is the same as in the bundled agent skills.
- `τ < 0.51` (`ν_lattice < 1/300`). In periodic flows, BGK and TRT diverged at
  `τ` = 0.5003–0.5013 and TRT also at 0.5026 (double shear layer at Re = 30000), and both
  at 0.5005–0.501 (Taylor–Green vortex at Re = 1600 on D3Q27), where `Cumulant` and
  `RecursiveRegularized` did not (`notebooks/11`, `notebooks/15`). The cut-off is an
  empirical margin above those records, not a proven bound: flows with open boundaries diverged at larger `τ` (0.506–0.512 in
  `notebooks/11`) through the lattice Reynolds number `u/ν` at the boundary, which
  `Simulation` checks separately.

# Example

Water (`ν = 1.0e-6` m²/s) past a cylinder of diameter 1 cm at 1 cm/s, Re = 100:

```julia
uc = UnitConverter(D2Q9(); L = 0.01, U = 0.01, ν = 1.0e-6, ρ = 1000.0, N = 20, u_lattice = 0.05)
uc.Δx, uc.Δt, uc.τ, uc.Re    # (0.0005, 0.0025, 0.53, 100.0)
sim = Simulation(D2Q9(), (400, 100); collision = TRT(ν = viscosity(uc)))
```
"""
struct UnitConverter{D,T<:AbstractFloat}
    L::T
    U::T
    ν::T
    ρ::T
    N::T
    Δx::T
    Δt::T
    ν_lattice::T
    τ::T
    u_lattice::T
    Re::T
    Ma::T
    scaling::Symbol
    c_p::Union{Nothing,T}
end

# Physical inputs pass through `_si` so that a package extension can accept quantities with
# units by adding a method that checks the dimension of `x` against `kind` and returns the
# value in SI units (ext/LatticeBoltzmannUnitfulExt.jl for Unitful.jl).
_si(x::Real, ::Symbol) = Float64(x)
_si(x, kind::Symbol) =
    throw(ArgumentError("$kind must be a real number in SI units, got $(typeof(x))"))

# Dimensionless inputs. Everything is computed in Float64, so that the squares and the
# ratios of small scales do not underflow in a narrower type.
_real(x::Real, ::String) = Float64(x)
_real(x, name::String) = throw(ArgumentError("$name must be a real number, got $(typeof(x))"))

_positive(x, name) = (isfinite(x) && x > 0) ? x :
    throw(ArgumentError("$name must be a positive finite number, got $x"))

const _FLOW_LATTICES = Union{D2Q9,D3Q19,D3Q27}

function UnitConverter(lattice::AbstractLattice{D}; L, U, ν, ρ, N, u_lattice = nothing,
                       Ma = nothing, τ = nothing, c_p = nothing, warn::Bool = true) where {D}
    lattice isa _FLOW_LATTICES || throw(ArgumentError(
        "UnitConverter needs a flow lattice (D2Q9, D3Q19 or D3Q27), got $(nameof(typeof(lattice)))"))
    L = _positive(_si(L, :length), "L")
    U = _positive(_si(U, :velocity), "U")
    ν = _positive(_si(ν, :viscosity), "ν")
    ρ = _positive(_si(ρ, :density), "ρ")
    N = _positive(_real(N, "N"), "N")
    c_p === nothing || (c_p = _positive(_si(c_p, :specific_heat), "c_p"))
    cs2 = 1 / inv_cs2(lattice, Float64)
    Δx = L / N
    count(!isnothing, (u_lattice, Ma, τ)) == 1 || throw(ArgumentError(
        "give exactly one of u_lattice, Ma (acoustic scaling) and τ (diffusive scaling)"))
    if τ === nothing
        ul = u_lattice === nothing ? _positive(_real(Ma, "Ma"), "Ma") * sqrt(cs2) :
             _positive(_real(u_lattice, "u_lattice"), "u_lattice")
        Δt = ul * Δx / U
        scaling = :acoustic
    else
        τ = _real(τ, "τ")
        isfinite(τ) && τ > 0.5 || throw(ArgumentError("τ must be a finite number above 1/2, got $τ"))
        Δt = cs2 * (τ - 0.5) * Δx^2 / ν
        scaling = :diffusive
    end
    νl = ν * Δt / Δx^2
    ul = U * Δt / Δx
    uc = UnitConverter{D,Float64}(L, U, ν, ρ, N, Δx, Δt, νl, νl / cs2 + 0.5, ul, U * L / ν,
                                  ul / sqrt(cs2), scaling, c_p)
    all(x -> isfinite(x) && x > 0, (Δx, Δt, νl, ul)) || throw(ArgumentError(
        "the scales are not representable in Float64: Δx = $Δx, Δt = $Δt"))
    warn && _warn_stability(uc)
    return uc
end

function _warn_stability(uc::UnitConverter)
    if uc.u_lattice > MAX_LATTICE_SPEED * (1 + 1e-5)
        @warn "The lattice velocity $(uc.u_lattice) (Ma = $(uc.Ma)) is above $MAX_LATTICE_SPEED: " *
              "the compressibility error grows with Ma², and peak speeds exceed the " *
              "characteristic one. " * (uc.scaling === :acoustic ? "Lower u_lattice." :
              "Lower τ, or refine the grid (larger N), which lowers the lattice velocity.")
    end
    if uc.τ - 0.5 < MIN_TAU_MARGIN * (1 - 1e-5)
        @warn "The relaxation time τ = $(uc.τ) is close to 1/2 (ν_lattice = $(uc.ν_lattice)). " *
              "BGK and TRT diverged in shear flows at τ ≈ 0.5003–0.5026. " *
              (uc.scaling === :acoustic ? "Refine the grid (larger N) or raise u_lattice" :
               "Raise τ (refining the grid keeps the lattice velocity small)") *
              ", or use RecursiveRegularized or Cumulant (D2Q9 or D3Q27)."
    end
    return nothing
end

"""
    viscosity(uc::UnitConverter)

Lattice kinematic viscosity `uc.ν_lattice`, to pass to a collision operator, e.g.
`TRT(ν = viscosity(uc))`.
"""
viscosity(uc::UnitConverter) = uc.ν_lattice

# Scale of each kind of quantity: physical value = lattice value × scale.
function _scale(uc::UnitConverter{D}, kind::Symbol) where {D}
    Δx, Δt, ρ = uc.Δx, uc.Δt, uc.ρ
    kind === :length && return Δx
    kind === :time && return Δt
    kind === :frequency && return 1 / Δt
    kind === :velocity && return Δx / Δt
    kind === :acceleration && return Δx / Δt^2
    (kind === :viscosity || kind === :diffusivity) && return Δx^2 / Δt
    kind === :density && return ρ
    kind === :pressure && return ρ * (Δx / Δt)^2
    kind === :force_density && return ρ * Δx / Δt^2
    kind === :force && return ρ * Δx^(D + 1) / Δt^2
    if kind in HEAT_KINDS
        c_p = uc.c_p
        c_p === nothing && throw(ArgumentError(
            "converting a $kind needs the heat capacity ρ c_p: give the specific heat c_p [J/(kg K)] " *
            "to UnitConverter (c_p = …)"))
        kind === :heat_flux_density && return ρ * c_p * Δx / Δt
        kind === :heat_source && return ρ * c_p / Δt
        return ρ * c_p * Δx^D / Δt      # :heat_flow
    end
    throw(ArgumentError(_unknown_kind(kind)))
end

_unknown_kind(kind) = "unknown kind of quantity :$kind; use one of " *
                      join(map(k -> ":$k", (QUANTITY_KINDS..., HEAT_KINDS...)), ", ")

const QUANTITY_KINDS = (:length, :time, :frequency, :velocity, :acceleration, :viscosity,
                        :diffusivity, :density, :pressure, :force_density, :force)
# Kinds that need the specific heat `c_p` of the converter
const HEAT_KINDS = (:heat_flux_density, :heat_source, :heat_flow)

"""
    to_physical(uc::UnitConverter, kind::Symbol, x)

Convert `x` from lattice units to SI units. `x` is a number, a tuple or an array (converted
elementwise). `kind` is one of

| `kind` | lattice quantity | SI unit | scale |
|:--|:--|:--|:--|
| `:length` | number of cells | m | `Δx` |
| `:time` | number of steps | s | `Δt` |
| `:frequency` | per step | 1/s | `1/Δt` |
| `:velocity` | `velocity(sim)` | m/s | `Δx/Δt` |
| `:acceleration` | `gravity` of `TwoPhase` | m/s² | `Δx/Δt²` |
| `:viscosity`, `:diffusivity` | `ν` of collision operators, `κ` of `ScalarField` | m²/s | `Δx²/Δt` |
| `:density` | `density(sim)` | kg/m³ | `ρ` |
| `:pressure` | lattice pressure `c_s² (ρ - 1)` | Pa | `ρ Δx²/Δt²` |
| `:force_density` | the `force` keyword of `Simulation` | N/m³ | `ρ Δx/Δt²` |
| `:force` | `wall_force(sim, body)` | N (3D), N/m (2D) | `ρ Δx^(D+1)/Δt²` |
| `:heat_flux_density` | `WallHeatFlux(q)`, `wall_flux` | W/m² | `ρ c_p Δx/Δt` |
| `:heat_source` | `source` of a temperature | W/m³ | `ρ c_p/Δt` |
| `:heat_flow` | `heat_flux(tf, selector)` | W (3D), W/m (2D) | `ρ c_p Δx^D/Δt` |

Here `Δx`, `Δt` are the scales of `uc` and `ρ` its physical density. The pressure is a
gauge pressure, relative to the reference density 1 of the lattice. For the flow lattices
`c_s² = 1/3`, so the pressure of a `Simulation` is

```julia
p = to_physical(uc, :pressure, (density(sim) .- 1) ./ 3)
```

while `pressure(tp)` of a `TwoPhase` is already a lattice pressure. The body force
`force` is a force per unit volume (it adds `F/2` to the momentum `ρu` of a node); for
a gravity-like body force on a fluid of density about 1 it equals the acceleration.
In two dimensions the lattice describes a slab of unit depth, so `:force` gives a force per
metre of depth.

The last three kinds are for heat, with the lattice temperature in kelvin (or °C, for differences
the same), and need a converter built with the specific heat `c_p`. [`heat_flux`](@ref) returns the
heat through a whole boundary, so its kind is `:heat_flow`, not `:heat_flux_density`.

    to_physical(uc::UnitConverter, kind::Symbol, x, unit)

With Unitful.jl loaded, a fourth argument gives the result as a quantity in `unit`, which
must have the dimension of `kind`:

```julia
to_physical(uc, :velocity, 0.05, u"cm/s")   # ≈ 1 cm/s for the water cylinder above
```

See also [`to_lattice`](@ref).
"""
to_physical(uc::UnitConverter, kind::Symbol, x) = _convert(x, _scale(uc, kind))

"""
    to_lattice(uc::UnitConverter, kind::Symbol, x)

Convert `x` from SI units to lattice units; the inverse of [`to_physical`](@ref), with the
same `kind`s. Times become (fractional) numbers of steps and lengths numbers of cells:

```julia
nsteps = round(Int, to_lattice(uc, :time, 2.0))         # steps for 2 s
F = to_lattice(uc, :force_density, (0.0, -9.81 * 1000))  # gravity on water, N/m³
```

With Unitful.jl loaded, `x` can also be a quantity with units (or a tuple or an array of
them), in any unit of the dimension of `kind`; a quantity of another dimension throws an
`ArgumentError`:

```julia
nx = round(Int, to_lattice(uc, :length, 20u"cm"))
nsteps = round(Int, to_lattice(uc, :time, 2u"minute"))
```
"""
to_lattice(uc::UnitConverter, kind::Symbol, x) = _convert(x, 1 / _scale(uc, kind))

_convert(x, s) = x .* s

"""
    scalar_parameters(uc::UnitConverter, κ; lattice, warn = true)

Lattice parameters of a passive scalar (temperature, concentration) with physical
diffusivity `κ` [m²/s], carried by the flow described by `uc`. With Unitful.jl loaded, `κ`
can also be a quantity with units. Returns a named tuple

- `κ`: lattice diffusivity `κ Δt / Δx²`, to pass as `ScalarField(sim; κ = …)`
- `τ`: relaxation time of the scalar, `κ_lattice / c_s² + 1/2`
- `Pe`: Péclet number `U L / κ`
- `Sc`: Schmidt number `ν / κ` (the Prandtl number when the scalar is a temperature)

`lattice` is the lattice of the `ScalarField`, by default `D2Q5()` in two dimensions and
`D3Q7()` in three. Its speed of sound sets `τ` (`c_s² = 1/3` for D2Q5, 1/4 for D3Q7).

With `warn = true` it warns when `τ < 0.51`, the same margin as for the flow (there is no
separate record for the scalar in this repository). Large Schmidt numbers make `κ_lattice`
small and push `τ` towards 1/2. The diffusivity in the direction of the flow is
`κ (1 - u²/c_s²)` (see `ScalarField`), a further reason to keep the lattice velocity small.
"""
function scalar_parameters(uc::UnitConverter{D}, κ;
                           lattice::AbstractLattice = D == 2 ? D2Q5() : D3Q7(),
                           warn::Bool = true) where {D}
    spacedim(lattice) == D || throw(ArgumentError(
        "the scalar lattice $(nameof(typeof(lattice))) has $(spacedim(lattice)) dimensions, " *
        "the flow has $D"))
    κ = _positive(_si(κ, :diffusivity), "κ")
    κl = κ * uc.Δt / uc.Δx^2
    τ = κl * inv_cs2(lattice, Float64) + 0.5
    if warn && τ - 0.5 < MIN_TAU_MARGIN * (1 - 1e-5)
        @warn "The relaxation time of the scalar τ = $τ is close to 1/2 (κ_lattice = $κl, " *
              "Sc = $(uc.ν / κ)). " * (uc.scaling === :acoustic ?
              "Refine the grid (larger N) or raise u_lattice." :
              "Raise τ of the flow; at fixed τ, refining the grid does not change it.")
    end
    return (; κ = κl, τ, Pe = uc.U * uc.L / κ, Sc = uc.ν / κ)
end

function Base.show(io::IO, uc::UnitConverter{D}) where {D}
    print(io, "UnitConverter{", D, "}(Δx = ", uc.Δx, ", Δt = ", uc.Δt, ", τ = ", uc.τ,
          ", Re = ", uc.Re, ", Ma = ", uc.Ma, ")")
end

function Base.show(io::IO, ::MIME"text/plain", uc::UnitConverter{D}) where {D}
    r(x) = round(x; sigdigits = 4)
    println(io, "UnitConverter (", D, "D, ", uc.scaling, " scaling)")
    println(io, "  physical: L = ", r(uc.L), " m, U = ", r(uc.U), " m/s, ν = ", r(uc.ν),
            " m²/s, ρ = ", r(uc.ρ), " kg/m³",
            uc.c_p === nothing ? "" : ", c_p = $(r(uc.c_p)) J/(kg K)")
    println(io, "  scales:   Δx = ", r(uc.Δx), " m (N = ", r(uc.N), "), Δt = ", r(uc.Δt), " s")
    println(io, "  lattice:  u = ", r(uc.u_lattice), ", ν = ", r(uc.ν_lattice), ", τ = ", r(uc.τ))
    print(io, "  numbers:  Re = ", r(uc.Re), ", Ma = ", r(uc.Ma))
end
