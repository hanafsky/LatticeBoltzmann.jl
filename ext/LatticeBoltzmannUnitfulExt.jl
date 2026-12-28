# Quantities with units (Unitful.jl) for the conversion between physical and lattice units
# (issue #107).
#
# - `UnitConverter(lattice; L = 1u"cm", U = 1u"cm/s", ν = 1u"mm^2/s", ρ = 1u"g/cm^3", …)` and
#   `scalar_parameters(uc, 1.4e-7u"m^2/s")`: the core passes every physical input through `_si`,
#   which here checks the dimension and returns the value in SI units.
# - `to_lattice(uc, kind, x)` with `x` a quantity (or a tuple or array of quantities): the
#   dimension of `x` is checked against `kind`, the result is a plain lattice value. In a
#   tuple, plain numbers can be mixed with quantities and are taken as SI, as everywhere else.
# - `to_physical(uc, kind, x, unit)`: a lattice value as a quantity in `unit`.
# - Temperatures (`WallTemperature(80u"°C")`, the temperatures of `ThermalFlow(sim, uc; …)`) become kelvin.
#   °C is an affine unit, so they never go through the conversion factors used for the other kinds.
#
# The SI unit of a kind depends on a runtime `Symbol`, so the unit itself is not inferable.
# Only conversion factors (`Float64`) leave the helpers below, and the unit asked for by the
# caller is attached at the end, so the results are inferred.
module LatticeBoltzmannUnitfulExt

using LatticeBoltzmann
using LatticeBoltzmann: UnitConverter, _scale, _unknown_kind
import LatticeBoltzmann: _si, to_lattice, to_physical, _condition_value, _has_units
using Unitful
using Unitful: AbstractQuantity, Units, NoDims, dimension, unit, ustrip, @u_str

# SI unit of each kind of quantity, in `D` dimensions (`D` only matters for `:force` and
# `:heat_flow`, which are per metre of depth in two dimensions). `D = 0`: the number of dimensions
# is not known (inputs that pass through `_si`, none of which is a force or a heat flow).
function _si_unit(kind::Symbol, D::Int)
    kind === :length && return u"m"
    kind === :time && return u"s"
    kind === :frequency && return u"s^-1"
    kind === :velocity && return u"m/s"
    kind === :acceleration && return u"m/s^2"
    (kind === :viscosity || kind === :diffusivity) && return u"m^2/s"
    kind === :density && return u"kg/m^3"
    kind === :pressure && return u"Pa"
    kind === :force_density && return u"N/m^3"
    if kind === :force
        D == 3 && return u"N"
        D == 2 && return u"N/m"
        throw(ArgumentError("the unit of a force depends on the number of dimensions"))
    end
    kind === :heat_flux_density && return u"W/m^2"
    kind === :heat_source && return u"W/m^3"
    if kind === :heat_flow
        D == 3 && return u"W"
        D == 2 && return u"W/m"
        throw(ArgumentError("the unit of a heat flow depends on the number of dimensions"))
    end
    ## inputs only (not kinds of `to_lattice`)
    kind === :specific_heat && return u"J/(kg*K)"
    kind === :thermal_conductivity && return u"W/(m*K)"
    kind === :heat_capacity && return u"J/(m^3*K)"
    kind === :thermal_expansion && return u"K^-1"
    kind === :temperature && return u"K"
    throw(ArgumentError(_unknown_kind(kind)))
end

# Number of SI units (of `kind`) in one `u`, after checking that `u` has the right dimension.
function _factor(u::Units, kind::Symbol, D::Int)::Float64
    si = _si_unit(kind, D)
    dimension(u) == dimension(si) || throw(ArgumentError(_dimension_message(u, kind, si)))
    return Float64(ustrip(si, 1.0 * u))
end

function _dimension_message(u, kind, si)
    msg = "expected a $kind in units of $si (dimension $(dimension(si))), " *
          "got a quantity in $u (dimension $(dimension(u)))"
    if (kind === :viscosity || kind === :diffusivity) && dimension(u) == dimension(u"Pa*s")
        msg *= ". This is a dynamic viscosity: divide it by the density to get the " *
               "kinematic viscosity"
    elseif kind === :force && dimension(u) == dimension(u"N") && si == u"N/m"
        msg *= ". In two dimensions the lattice is a slab of unit depth, so a force is a " *
               "force per metre of depth"
    elseif kind === :heat_flow && dimension(u) == dimension(u"W") && si == u"W/m"
        msg *= ". In two dimensions the lattice is a slab of unit depth, so a heat flow is a " *
               "heat flow per metre of depth"
    elseif kind === :diffusivity && dimension(u) == dimension(u"W/(m*K)")
        msg *= ". This is a thermal conductivity: divide it by ρ c_p to get the thermal diffusivity"
    elseif kind === :heat_capacity && dimension(u) == dimension(u"J/(kg*K)")
        msg *= ". This is a specific heat: give it as specific_heat, together with density"
    elseif dimension(u) == NoDims
        msg *= ". A plain number in an array of quantities is promoted to a dimensionless " *
               "quantity: give every element with units, or use a tuple"
    end
    return msg
end

# Value of a quantity in the SI unit of `kind`; plain numbers are already SI.
_si_value(x::AbstractQuantity, kind::Symbol, D::Int) =
    Float64(ustrip(x)) * _factor(unit(x), kind, D)
_si_value(x::Real, ::Symbol, ::Int) = Float64(x)

# Physical inputs of `UnitConverter`, `scalar_parameters` and `ThermalFlow`.
_si(x::AbstractQuantity, kind::Symbol) = kind === :temperature ? _kelvin(x) : _si_value(x, kind, 0)

# A temperature in kelvin. The whole quantity is converted: a factor would be wrong for °C and °F.
function _kelvin(x::AbstractQuantity)::Float64
    dimension(x) == dimension(u"K") || throw(ArgumentError(_dimension_message(unit(x), :temperature, u"K")))
    return ustrip(u"K", Float64(ustrip(x)) * unit(x))      # in Float64 before the offset is added
end

# Values of thermal boundary conditions stay quantities (in SI units), so that `ThermalFlow` can tell them
# from lattice values.
_has_units(::AbstractQuantity) = true
function _condition_value(x::AbstractQuantity, kind::Symbol, name)
    v = _si(x, kind)
    isfinite(v) || throw(ArgumentError("$name must be finite: $x"))
    return v * _si_unit(kind, 0)
end

# ---- to_lattice: quantity → lattice value ----

to_lattice(uc::UnitConverter{D}, kind::Symbol, x::AbstractQuantity) where {D} =
    _si_value(x, kind, D) / _scale(uc, kind)

# Tuples of plain numbers keep the method of the core.
function to_lattice(uc::UnitConverter{D}, kind::Symbol, x::Tuple) where {D}
    any(q -> q isa AbstractQuantity, x) ||
        return invoke(to_lattice, Tuple{UnitConverter,Symbol,Any}, uc, kind, x)
    s = _scale(uc, kind)
    return map(q -> _si_value(q, kind, D) / s, x)
end

function to_lattice(uc::UnitConverter{D}, kind::Symbol,
                    x::AbstractArray{<:AbstractQuantity}) where {D}
    s = _scale(uc, kind)
    Q = eltype(x)
    if isconcretetype(Q)
        # one unit for the whole array: check it once
        f = _factor(unit(Q), kind, D) / s
        return map(q -> Float64(ustrip(q)) * f, x)
    end
    return map(q -> _si_value(q, kind, D) / s, x)
end

# ---- to_physical: lattice value → quantity ----

# The 4-argument form is documented in the docstring of `to_physical` in src/units.jl.
function to_physical(uc::UnitConverter{D}, kind::Symbol, x, u::Units) where {D}
    v = to_physical(uc, kind, x)                 # SI units
    return v .* ((1 / _factor(u, kind, D)) * u)
end

# Lattice values have no units: a quantity here is a mix-up with `to_lattice`.
_lattice_values_error(kind, x) = throw(ArgumentError(
    "to_physical converts lattice values, which are plain numbers, but got a quantity with " *
    "units ($(typeof(x))). Use to_lattice(uc, :$kind, x) to convert a physical quantity to " *
    "lattice units."))
to_physical(::UnitConverter, kind::Symbol, x::Union{AbstractQuantity,AbstractArray{<:AbstractQuantity}}) =
    _lattice_values_error(kind, x)
function to_physical(uc::UnitConverter, kind::Symbol, x::Tuple)
    any(q -> q isa AbstractQuantity, x) && _lattice_values_error(kind, x)
    return invoke(to_physical, Tuple{UnitConverter,Symbol,Any}, uc, kind, x)
end

end # module
