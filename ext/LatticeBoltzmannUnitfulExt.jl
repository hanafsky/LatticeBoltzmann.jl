# Quantities with units (Unitful.jl) for the conversion between physical and lattice units
# (issue #107).
#
# - `UnitConverter(lattice; L = 1u"cm", U = 1u"cm/s", ν = 1u"mm^2/s", ρ = 1u"g/cm^3", …)` and
#   `scalar_parameters(uc, 1.4e-7u"m^2/s")`: the core passes every physical input through `_si`,
#   which here checks the dimension and returns the value in SI units.
# - `to_lattice(uc, kind, x)` with `x` a quantity (or a tuple or array of quantities): the
#   dimension of `x` is checked against `kind`, the result is a plain lattice value.
# - `to_physical(uc, kind, x, unit)`: a lattice value as a quantity in `unit`.
#
# The SI unit of a kind depends on a runtime `Symbol`, so the unit itself is not inferable.
# Only conversion factors (`Float64`) leave the helpers below, and the unit asked for by the
# caller is attached at the end, so the results are inferred.
module LatticeBoltzmannUnitfulExt

using LatticeBoltzmann
using LatticeBoltzmann: UnitConverter, QUANTITY_KINDS, _scale
import LatticeBoltzmann: _si, to_lattice, to_physical
using Unitful
using Unitful: AbstractQuantity, Units, dimension, unit, ustrip, uconvert, @u_str

# SI unit of each kind of quantity, in `D` dimensions (`D` only matters for `:force`, which
# is a force per metre of depth in two dimensions). `D = 0`: the number of dimensions is not
# known (the physical inputs of `UnitConverter`, none of which is a force).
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
    throw(ArgumentError("unknown kind of quantity :$kind; use one of " *
                        join(map(k -> ":$k", QUANTITY_KINDS), ", ")))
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
    end
    return msg
end

# Value of a quantity in the SI unit of `kind`.
_si_value(x::AbstractQuantity, kind::Symbol, D::Int) =
    Float64(ustrip(x)) * _factor(unit(x), kind, D)

# Physical inputs of `UnitConverter` and `scalar_parameters`.
_si(x::AbstractQuantity, kind::Symbol) = _si_value(x, kind, 0)

# ---- to_lattice: quantity → lattice value ----

to_lattice(uc::UnitConverter{D}, kind::Symbol, x::AbstractQuantity) where {D} =
    _si_value(x, kind, D) / _scale(uc, kind)

function to_lattice(uc::UnitConverter{D}, kind::Symbol,
                    x::Tuple{AbstractQuantity,Vararg{AbstractQuantity}}) where {D}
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

"""
    to_physical(uc::UnitConverter, kind::Symbol, x, unit::Unitful.Units)

Convert `x` from lattice units to a quantity in `unit` (for example `u"cm/s"`), which must
have the dimension of `kind`. Available when Unitful.jl is loaded.
"""
function to_physical(uc::UnitConverter{D}, kind::Symbol, x, u::Units) where {D}
    v = to_physical(uc, kind, x)                 # SI units
    return v .* ((1 / _factor(u, kind, D)) * u)
end

# Lattice values have no units: a quantity here is a mix-up with `to_lattice`.
const _QUANTITIES = Union{AbstractQuantity,Tuple{AbstractQuantity,Vararg{AbstractQuantity}},
                          AbstractArray{<:AbstractQuantity}}
to_physical(::UnitConverter, kind::Symbol, x::_QUANTITIES) = throw(ArgumentError(
    "to_physical converts lattice values, which are plain numbers, but got a quantity with " *
    "units ($(typeof(x))). Use to_lattice(uc, :$kind, x) to convert a physical quantity to " *
    "lattice units."))

end # module
