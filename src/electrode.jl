# Electrode reactions with Butler–Volmer kinetics (issue #106).
#
# A redox couple `O + n e⁻ ⇌ R` reacts on the walls of electrode nodes. The net rate of oxidation per unit
# area (an amount per unit area and time; positive when R is oxidized to O) is
#
#     r = k_a c_R,w - k_c c_O,w,
#     k_a = j₀ / (n F c_R*) exp( α_a n η / V_T),   k_c = j₀ / (n F c_O*) exp(-α_c n η / V_T),
#
# with the surface concentrations `c_O,w`, `c_R,w`, the exchange current density `j₀` at the reference
# concentrations `c_O*`, `c_R*`, the overpotential `η` measured from the equilibrium potential of those
# concentrations, and the current density `i = n F r` (anodic positive). O enters the fluid with the flux
# `r`, R with `-r`. The derivation from mass action and the sources are in the docstring of
# `ButlerVolmerElectrode`.
#
# The fluxes go through the flux walls (`BC_WALL`) of the `ScalarField`s: before each step, `react!`
# computes `r` on every electrode node from the concentrations of that time and writes it as the wall flux
# (the boundary value and the wall terms the next pull reads), so the kernels of `ScalarField` are not
# touched. The wall lies halfway between the solid node and its fluid neighbour, and the surface
# concentration is extrapolated from the neighbour as `c_w = c_1 + j / (2κ)` (`j`: flux into the fluid),
# exact for the linear profile of steady diffusion. Inserted in the rate this is linear in `r`:
#
#     r = (k_a c_R,1 - k_c c_O,1) / (1 + k_a / (2κ_R) + k_c / (2κ_O)),
#
# solved in closed form on each node. It is explicit in time (the concentrations of step n give the flux
# of step n → n+1) but implicit in the half-spacing between the node and the wall: for fast reduction
# the flux tends to `-2κ_O c_O,1`, the flux of a fixed value `c_O,w = 0` on the wall (the diffusion-limited
# current), for fast oxidation to `2κ_R c_R,1`, and it never goes beyond these whatever `η`. Removing
# `2κ c_1` in one step empties the node at `κ = 1/2`: above it the concentration next to the electrode
# can turn negative (the constructor warns).

"""
    ButlerVolmerElectrode(; nodes, oxidized, reduced, exchange_current, overpotential = 0,
                          αa = 0.5, αc = 0.5, electrons = 1, reference = (1, 1),
                          thermal_voltage = 1, charge = 1)

An electrode on which the redox couple `O + n e⁻ ⇌ R` reacts with Butler–Volmer kinetics. The
species are [`ScalarField`](@ref)s (or fixed concentrations), and the reaction enters them as the flux
through the walls of the electrode nodes.

With the surface concentrations `c_O`, `c_R`, the net rate of oxidation per unit area is

    r = j₀/(n F) [ (c_R/c_R*) exp(α_a n η / V_T) - (c_O/c_O*) exp(-α_c n η / V_T) ]

and the current density is `i = n F r`, positive for oxidation (anodic). O enters the fluid with the
flux `r` and R with `-r` (amount per unit wall area and time step). At small `η` with the surface at
the reference concentrations, `i ≈ j₀ (α_a + α_c) n η / V_T`: the charge-transfer resistance is
`R_ct = V_T / (n j₀)` when `α_a + α_c = 1`.

Call [`react!`](@ref) before each step of the species (or use `step!(electrode)`, or pass the
electrode to [`NernstPlanckPoisson`](@ref) with `reactions`).

# Keyword arguments
- `nodes`: the electrode, as solid nodes: a function of the indices returning `true` on electrode
  nodes, or a `Bool` array of the shape of the lattice. Every selected node must be solid; those without
  a fluid node among their axial neighbours (inside a body) are skipped, so a whole body may be selected,
  for example `nodes = issolid(sim)` for the solid nodes of a `shape`. An electrode node cannot link to
  an inflow or outflow node of a species (that link takes the open condition, not the wall flux)
- `oxidized`, `reduced`: the species O and R, each a `ScalarField` or a fixed surface concentration (a
  number, e.g. a species in large excess). At least one is a field. The fields must have the same size,
  solid nodes, precision and backend, and be built with boundary conditions (any of the boundary
  keywords, e.g. `wall_flux = (i, j) -> nothing`); the electrode nodes must not have a fixed value
- `exchange_current`: `j₀`, the exchange current density at the reference concentrations (lattice
  units: charge per unit area and time step)
- `overpotential = 0`: `η`, measured from the equilibrium potential at the reference concentrations. A
  number, an array of the shape of the lattice, or a function of the indices (evaluated on the
  electrode nodes). Change it with [`set_overpotential!`](@ref)
- `αa = 0.5`, `αc = 0.5`: the anodic and cathodic transfer coefficients (`α_a + α_c = 1` for a
  single-step reaction)
- `electrons = 1`: `n`, the number of electrons transferred
- `reference = (1, 1)`: the reference concentrations `(c_O*, c_R*)` at which `j₀` is given
- `thermal_voltage = 1`, `charge = 1`: `V_T = RT/F` and `F` (the charge per unit amount) in lattice
  units, as in [`NernstPlanckPoisson`](@ref)

# Numerical scheme
The wall lies halfway between an electrode node and its fluid neighbour (as every wall of a
`ScalarField`). The surface concentration is extrapolated from the neighbour as `c_w = c_1 + j/(2κ)`
(`j`: the flux into the fluid, `κ`: the diffusivity of the field), which is exact for the linear
profile of steady diffusion. Since the rate is linear in the surface concentrations, the rate and the
extrapolation are solved together in closed form on every node:

    r = (k_a c_R,1 - k_c c_O,1) / (1 + k_a/(2κ_R) + k_c/(2κ_O))

with `k_a = j₀ exp(α_a n η/V_T) / (n F c_R*)`, `k_c = j₀ exp(-α_c n η/V_T) / (n F c_O*)` (a fixed
species has no `1/(2κ)` term). The flux is set from the concentrations of time `n` for the step
`n → n+1` (explicit in time, first order in transients; steady states do not depend on it). As
`η → -∞` the rate tends to `-2κ_O c_O,1` (O a field), the flux of a fixed value `c_O = 0` on the wall
(the diffusion-limited current), and as `η → +∞` to `2κ_R c_R,1` (R a field); it never goes beyond
these, so the rate constants do not limit the time step. The diffusivity does: the diffusion-limited
flux `2κ c_1` removes the whole content of the node next to the wall in one step at `κ = 1/2`, and
above it the concentration there can turn negative in transients (BGK diverged beyond `κ ≈ 0.55–0.6` in a
1D test, TRT with `Λ = 1/4` beyond `κ ≈ 0.9`). Keep `κ ≤ 1/2` (`τ ≤ 2` on D2Q5 and D3Q7) for the
reacting species; the constructor warns otherwise. A fixed species is never depleted: when it
is the one consumed, transport does not bound the rate, which grows with the exponential of `η`, and
the other species receives that flux. The rate is formed from the logarithms of the rate constants,
scaled by the largest term of the denominator, so large overpotentials do not overflow and a finite
rate is never lost to underflow (it overflows only if its value is beyond the precision).

An electrode node with several fluid neighbours (a corner, a staircase wall) uses the mean of the
concentrations of its axial fluid neighbours and passes the flux `r` through each of its links into
the fluid, as `wall_flux` does; only flat walls along the lattice axes have been validated. With an advecting velocity at the wall (for example
the migration of [`NernstPlanckPoisson`](@ref)) the extrapolation takes the flux as purely diffusive.

# Formula
The rate follows from mass action for the elementary step: `r = k_a' c_R exp(α_a n η'/V_T) -
k_c' c_O exp(-α_c n η'/V_T)` with `η'` measured from a fixed potential. At equilibrium with the
reference concentrations the two terms are equal (to `j₀/(nF)`); measuring `η` from that equilibrium
gives the form above. With `α_a + α_c = 1` this is the Butler–Volmer equation (Bazant 2013, Eq. 27,
with the exchange current `j₀ ∝ c_O^{α_a} c_R^{α_c}` of Eq. 29 and the Nernst potential of the local
concentrations), there written with the cathodic current positive. M. Z. Bazant, "Theory of chemical
kinetics and charge transfer based on nonequilibrium thermodynamics", Acc. Chem. Res. 46, 1144–1160
(2013), doi:10.1021/ar300145c. The textbooks of Bard & Faulkner and of Newman, which the paper cites
for the equation, were not checked.

# Example
Reduction of O at the wall `i = 1`, with R in large excess and a reservoir of O at `i = N + 2`:
```julia
N = 32
O = ScalarField(D2Q5(), (N + 2, 1); κ = 0.1, T = Float64, solid = (i, j) -> i == 1 || i == N + 2,
                initial = 1.0, wall_value = (i, j) -> i == N + 2 ? 1.0 : nothing)
el = ButlerVolmerElectrode(; nodes = (i, j) -> i == 1, oxidized = O, reduced = 1.0,
                           exchange_current = 1e-3, overpotential = -2.0)
step!(el, 10_000)
i = sum(electrode_current(el))     # negative: cathodic
```
"""
mutable struct ButlerVolmerElectrode{D,T<:AbstractFloat,SO,SR,AI,AN,AW,AV}
    const oxidized::SO
    const reduced::SR
    const exchange_current::T
    const αa::T
    const αc::T
    const electrons::T
    const reference::NTuple{2,T}
    const thermal_voltage::T
    const charge::T
    ## Electrode nodes, their axial fluid neighbours (nodes × 2D; the node itself where there is
    ## none) and the weights of the mean over them (0 where there is none), on the device
    const nodes::AI
    const neighbors::AN
    const neighbor_weights::AW
    ## The area through which each node passes `r` (the sum of `2 w_q / c_s²` over its links into the
    ## fluid; 1 per face of a flat wall) and the indices of the nodes, on the host
    const faces::Vector{T}
    const host_nodes::Vector{CartesianIndex{D}}
    const size::NTuple{D,Int}
    ## Overpotential and the rate of the last `react!`, one per electrode node, on the device
    const overpotential::AV
    const rate::AV
    nreactions::Int
end

# A species on the device, as the kernel sees it: its concentration, the arrays it writes the wall flux
# to, and `1/(2κ)`. A fixed species is its concentration.
struct _ElectrodeSpecies{AR,AK,AV,AG,T}
    φ::AR
    kind::AK
    value::AV
    g::AG
    h::T
end

Adapt.adapt_structure(to, s::_ElectrodeSpecies) =
    _ElectrodeSpecies(Adapt.adapt(to, s.φ), Adapt.adapt(to, s.kind), Adapt.adapt(to, s.value),
                      Adapt.adapt(to, s.g), s.h)

_electrode_species(field::ScalarField{D,Q,T}) where {D,Q,T} =
    _ElectrodeSpecies(field.φ, field.boundary.kind, field.boundary.value, field.g, inv(2 * diffusivity(field)))
_electrode_species(c::AbstractFloat) = c

_species_fields(el::ButlerVolmerElectrode) =
    filter(f -> f isa ScalarField, (el.oxidized, el.reduced))

function Base.show(io::IO, el::ButlerVolmerElectrode{D,T}) where {D,T}
    name(s) = s isa ScalarField ? "field" : string(s)
    print(io, "ButlerVolmerElectrode(", length(el.host_nodes), " nodes, ", T, ", O: ", name(el.oxidized),
          ", R: ", name(el.reduced), ", j₀ = ", el.exchange_current, ", αa = ", el.αa, ", αc = ", el.αc,
          ", n = ", el.electrons, ", ", el.nreactions, " updates)")
end

function _electrode_parameter(name, x; positive = true)
    x isa Real && isfinite(x) && (positive ? x > 0 : x >= 0) || throw(ArgumentError(
        "$name must be a $(positive ? "positive" : "nonnegative") finite number: $x"))
    return x
end
# The same, then in the precision `T` in which the value is stored (it must not overflow, nor, when
# positive, round to zero)
function _electrode_parameter(name, x, ::Type{T}; positive = true) where {T}
    _electrode_parameter(name, x; positive)
    y = T(x)
    isfinite(y) && (positive ? y > 0 : y >= 0) || throw(ArgumentError(
        "$name = $x is $(y) in precision $T; rescale the parameters"))
    return y
end

function ButlerVolmerElectrode(; nodes, oxidized, reduced, exchange_current, overpotential = 0,
                               αa::Real = 0.5, αc::Real = 0.5, electrons::Real = 1, reference = (1, 1),
                               thermal_voltage::Real = 1, charge::Real = 1)
    species = (oxidized, reduced)
    all(s -> s isa Union{ScalarField,Real}, species) || throw(ArgumentError(
        "oxidized and reduced must each be a ScalarField or a number (a fixed concentration)"))
    fields = filter(s -> s isa ScalarField, species)
    isempty(fields) && throw(ArgumentError("at least one of oxidized and reduced must be a ScalarField"))
    length(fields) == 2 && fields[1] === fields[2] && throw(ArgumentError(
        "oxidized and reduced must be different ScalarFields"))
    f1 = first(fields)
    D, T = ndims(f1.flags), eltype(f1)
    sz = size(f1)
    solid = issolid(f1)
    for f in fields
        f isa ScalarField{D,<:Any,T} || throw(ArgumentError(
            "the species differ in dimension or precision"))
        size(f) == sz || throw(ArgumentError("the species have different sizes: $(size(f)) and $sz"))
        typeof(f.g) == typeof(f1.g) || throw(ArgumentError("the species are on different backends"))
        typeof(f.lattice) == typeof(f1.lattice) || throw(ArgumentError(
            "the species use different lattices: $(nameof(typeof(f.lattice))) and $(nameof(typeof(f1.lattice)))"))
        issolid(f) == solid || throw(ArgumentError("the species have different solid nodes"))
        f.boundary === nothing && throw(ArgumentError(
            "the species must be built with boundary conditions: pass at least one of wall_value, wall_flux, " *
            "inflow, outflow to ScalarField (e.g. wall_flux = (i, j) -> nothing)"))
        _check_no_capacity(f, "ButlerVolmerElectrode")
        _uniform_diffusivity(f, "ButlerVolmerElectrode")
        _check_halfway_walls(f, "ButlerVolmerElectrode")
    end
    for s in species
        s isa Real && _electrode_parameter("a fixed concentration", s, T; positive = false)
    end
    for f in fields
        diffusivity(f) > 1 / 2 && @warn "a reacting species has the diffusivity κ = $(diffusivity(f)) > 1/2: " *
            "the diffusion-limited flux 2κ c₁ can remove more than the node next to the electrode holds in " *
            "one step, and the concentration there can turn negative. Use κ ≤ 1/2 (a smaller time step)."
    end
    ## checked as given and in the precision T of the fields, where they are stored
    j0 = _electrode_parameter("exchange_current", exchange_current, T)
    a_a = _electrode_parameter("αa", αa, T; positive = false)
    a_c = _electrode_parameter("αc", αc, T; positive = false)
    a_a + a_c > 0 || throw(ArgumentError("αa and αc cannot both be zero"))
    n_e = _electrode_parameter("electrons", electrons, T)
    VT = _electrode_parameter("thermal_voltage", thermal_voltage, T)
    F = _electrode_parameter("charge", charge, T)
    reference isa Union{Tuple,AbstractVector} && length(reference) == 2 || throw(ArgumentError(
        "reference must be the pair (c_O*, c_R*) of reference concentrations: $reference"))
    ref = map(c -> _electrode_parameter("the reference concentrations", c, T), Tuple(reference))
    ## the rate constants j₀/(n F c*) and the factors α n/V_T, as react! forms them
    for (name, x) in (("j₀/(n F c_R*)", j0 / (n_e * F * ref[2])), ("j₀/(n F c_O*)", j0 / (n_e * F * ref[1])),
                      ("αa n/V_T", a_a * n_e / VT), ("αc n/V_T", a_c * n_e / VT))
        isfinite(x) && (x > 0 || startswith(name, "α")) || throw(ArgumentError(
            "$name = $x is not a positive finite number in precision $T; rescale the parameters"))
    end

    ## the electrode nodes and their axial fluid neighbours
    nodes isa AbstractArray && size(nodes) != sz && throw(ArgumentError(
        "the array nodes must have the size $sz of the lattice, got $(size(nodes))"))
    nodes = nodes isa AbstractArray ? Array(nodes) : nodes    # (a device array is copied, not indexed)
    axes = [SVector{D,Int}(ntuple(d -> s * (d == a), Val(D))) for a in 1:D for s in (1, -1)]
    ## the neighbour I + e (the edges wrap around)
    neighbor(I, e) = upstream(I, -e, sz)
    host_nodes = CartesianIndex{D}[]
    for I in CartesianIndices(sz)
        v = nodes isa AbstractArray ? nodes[I] : nodes(Tuple(I)...)
        (v === nothing || v === false) && continue
        v === true || throw(ArgumentError("nodes must give true, false or nothing: got $v at node $(Tuple(I))"))
        solid[I] || throw(ArgumentError("the electrode node $(Tuple(I)) is not solid"))
        ## solid nodes inside a body, without a fluid face, are not on the surface
        any(e -> !solid[neighbor(I, e)], axes) && push!(host_nodes, I)
    end
    isempty(host_nodes) && throw(ArgumentError(
        "nodes selects no solid node with a fluid node among its axial neighbours"))
    for f in fields, I in host_nodes
        f.boundary_spec === nothing || isnan(f.boundary_spec.wall_value[I]) || throw(ArgumentError(
            "the electrode node $(Tuple(I)) has a fixed value (wall_value) in a species; give it none"))
    end
    M = length(host_nodes)
    nb = Matrix{CartesianIndex{D}}(undef, M, 2D)
    wt = zeros(T, M, 2D)
    faces = zeros(T, M)
    lat = f1.lattice
    c, w, k2 = velocities(lat), weights(lat, Float64), 2 * inv_cs2(lat, Float64)
    kinds = map(f -> Array(f.boundary.kind), fields)
    for (m, I) in enumerate(host_nodes)
        ## a link from the node into an open-boundary node that takes its inward populations from the open
        ## condition (inflow, outflow) would not carry the flux: the current would not match the transport
        for q in 2:nq(lat), (f, kind) in zip(fields, kinds)
            J = neighbor(I, c[q])
            !solid[J] && bc_inward(c[q], kind[J]) > 0 && throw(ArgumentError(
                "the electrode node $(Tuple(I)) is next to the open-boundary node $(Tuple(J)) (inflow or " *
                "outflow) of a species, which does not take the wall flux on that link; keep the electrode " *
                "at least one node away from inflow and outflow nodes"))
        end
        for (k, e) in enumerate(axes)
            J = neighbor(I, e)
            nb[m, k] = solid[J] ? I : J
        end
        nf = count(k -> nb[m, k] != I, 1:2D)
        for k in 1:2D
            nb[m, k] != I && (wt[m, k] = T(1 / nf))
        end
        ## every link from the node into the fluid carries 2 w_q r / c_s² (the wall terms of BC_WALL)
        faces[m] = T(sum(q -> solid[neighbor(I, c[q])] ? 0.0 : k2 * w[q], 2:nq(lat)))
    end
    backend = f1.backend
    η = KA.allocate(backend, T, M)
    rate = KA.allocate(backend, T, M)
    fill!(rate, zero(T))
    O = oxidized isa Real ? T(oxidized) : oxidized
    R = reduced isa Real ? T(reduced) : reduced
    nodes_d, nb_d, wt_d = _to_device(backend, host_nodes), _to_device(backend, nb), _to_device(backend, wt)
    el = ButlerVolmerElectrode{D,T,typeof(O),typeof(R),typeof(nodes_d),typeof(nb_d),typeof(wt_d),typeof(η)}(
        O, R, T(j0), T(αa), T(αc), T(electrons), ref, T(VT), T(F), nodes_d, nb_d, wt_d, faces, host_nodes,
        sz, η, rate, 0)
    set_overpotential!(el, overpotential)
    return el
end

"""
    set_overpotential!(electrode::ButlerVolmerElectrode, η)

Set the overpotential of the electrode, used from the next [`react!`](@ref) on. `η` is a number, an
array of the shape of the lattice (read on the electrode nodes) or a function of the indices
(evaluated on the electrode nodes). The values are copied from the host.
"""
function set_overpotential!(el::ButlerVolmerElectrode{D,T}, η) where {D,T}
    η isa AbstractArray && size(η) != el.size && throw(ArgumentError(
        "the array η must have the size $(el.size) of the lattice, got $(size(η))"))
    ηh = η isa AbstractArray ? Array(η) : η
    v = T[(x = _at(ηh, I); x isa Real ? T(x) : throw(ArgumentError(
              "the overpotential must be a real number: got $x at node $(Tuple(I))"))) for I in el.host_nodes]
    all(isfinite, v) || throw(ArgumentError("the overpotential must be finite in precision $T"))
    copyto!(el.overpotential, v)
    return el
end

# The rate of oxidation per unit area from the concentrations next to the wall (`cO`, `cR`) and `1/(2κ)`
# of the species (`hO`, `hR`; zero for a fixed species), with `k_a = A e^{xa}`, `k_c = C e^{xc}`:
#
#     r = (k_a cR - k_c cO) / (1 + k_a hR + k_c hO)
#
# Formed in logarithms and divided by `e^s`, `s` the largest of 0 and the logarithms of the terms of the
# denominator, so that the denominator is at least 1 and nothing overflows unless the rate itself does. A
# term with no concentration and no `h` (a fixed species of zero concentration) is left out: its
# exponential neither sets the scale nor multiplies 0 by Inf.
@inline function butler_volmer_rate(η::T, cO::T, cR::T, hO::T, hR::T, A::T, C::T, ga::T, gc::T) where {T}
    la, lc = log(A) + ga * η, log(C) - gc * η      # log k_a, log k_c
    ninf = T(-Inf)
    s = max(zero(T), ifelse(hR > 0, la + log(hR), ninf), ifelse(hO > 0, lc + log(hO), ninf))
    ea = ifelse((cR != 0) | (hR > 0), exp(la - s), zero(T))
    ec = ifelse((cO != 0) | (hO > 0), exp(lc - s), zero(T))
    num = ifelse(cR != 0, ea * cR, zero(T)) - ifelse(cO != 0, ec * cO, zero(T))
    return num / (exp(-s) + ifelse(hR > 0, ea * hR, zero(T)) + ifelse(hO > 0, ec * hO, zero(T)))
end

# The mean concentration next to the wall of electrode node `m`, and `1/(2κ)`
@inline function _near_wall(s::_ElectrodeSpecies, nb, wt, m, ::Val{K}) where {K}
    c = tuplesum(ntuple(@inline(k -> @inbounds(wt[m, k] * s.φ[nb[m, k]])), Val(K)))
    return c, s.h
end
@inline _near_wall(c::AbstractFloat, nb, wt, m, ::Val) = c, zero(c)

# Whether the species takes the reaction flux at node `J` (a flux wall; a fixed species always does)
@inline _reactive(s::_ElectrodeSpecies, J) = @inbounds(s.kind[J]) == BC_WALL
@inline _reactive(::AbstractFloat, J) = true

# Write the flux `j` into the fluid as the wall flux of node `J`: its boundary value and the wall terms the
# next pull reads. Only on a flux wall (a node given a fixed value with `set_wall_value!` is left alone).
@inline function _set_electrode_flux!(s::_ElectrodeSpecies, J, j, lat)
    @inbounds if s.kind[J] == BC_WALL
        s.value[J] = j
        store!(s.g, J, bc_wall_terms(BC_WALL, j, lat))
    end
    return nothing
end
@inline _set_electrode_flux!(::AbstractFloat, J, j, lat) = nothing

# The number of axial neighbours, 2D, from the type of the node indices
@inline _axial_neighbors(::AbstractArray{CartesianIndex{D}}) where {D} = Val(2D)

@kernel inbounds = true function butler_volmer_kernel!(rate, @Const(nodes), @Const(nb), @Const(wt), @Const(η),
                                                      O, R, A, C, ga, gc, lat)
    m = @index(Global, Linear)
    J = nodes[m]
    K = _axial_neighbors(nodes)
    cO, hO = _near_wall(O, nb, wt, m, K)
    cR, hR = _near_wall(R, nb, wt, m, K)
    ## a node that is no longer a flux wall in one of the species (set_wall_value!) does not react
    r = ifelse(_reactive(O, J) & _reactive(R, J), butler_volmer_rate(η[m], cO, cR, hO, hR, A, C, ga, gc),
               zero(eltype(rate)))
    rate[m] = r
    _set_electrode_flux!(O, J, r, lat)
    _set_electrode_flux!(R, J, -r, lat)
end

"""
    react!(electrode::ButlerVolmerElectrode)

Compute the reaction rate on every electrode node from the current concentrations of the species and
set it as their wall flux for the next step (O gains `r`, R loses it). Call it once before the species
are advanced, so that all of them see the rate of the same time:

```julia
for n in 1:nsteps
    react!(el)
    step!(O); step!(R)     # or step!(O, sim); step!(R, sim) in a flow
end
```

[`set_wall_flux!`](@ref) and [`set_wall_value!`](@ref) rebuild the boundary arrays of a field and
reset the flux of the electrode nodes until the next `react!`. A node given a fixed value with
`set_wall_value!` in any of the species no longer reacts (its rate is zero).
"""
function react!(el::ButlerVolmerElectrode{D,T}) where {D,T}
    fields = _species_fields(el)
    foreach(macroscopic!, fields)
    f1 = first(fields)
    lat = f1.lattice
    nFO, nFR = el.electrons * el.charge * el.reference[1], el.electrons * el.charge * el.reference[2]
    A, C = el.exchange_current / nFR, el.exchange_current / nFO
    ga, gc = el.αa * el.electrons / el.thermal_voltage, el.αc * el.electrons / el.thermal_voltage
    butler_volmer_kernel!(f1.backend)(el.rate, el.nodes, el.neighbors, el.neighbor_weights, el.overpotential,
                                      _electrode_species(el.oxidized), _electrode_species(el.reduced),
                                      A, C, ga, gc, lat; ndrange = length(el.host_nodes))
    KA.synchronize(f1.backend)
    el.nreactions += 1
    return el
end

"""
    step!(electrode::ButlerVolmerElectrode, n = 1)
    step!(electrode::ButlerVolmerElectrode, sim::Simulation, n = 1)

`n` steps of the species of the electrode, each preceded by [`react!`](@ref). The first form advances
fields that own their velocity (`step!(field)`), the second fields in the flow `sim`
(`step!(field, sim)`; `sim` is not advanced).
"""
function step!(el::ButlerVolmerElectrode, n::Integer = 1)
    _check_scalar_steps(n)
    fields = _species_fields(el)
    for _ in 1:n
        react!(el)
        foreach(step!, fields)
    end
    return el
end

function step!(el::ButlerVolmerElectrode, sim::Simulation, n::Integer = 1)
    _check_scalar_steps(n)
    fields = _species_fields(el)
    for _ in 1:n
        react!(el)
        foreach(f -> step!(f, sim), fields)
    end
    return el
end

"""
    electrode_current(electrode::ButlerVolmerElectrode)

The current through each electrode node from the rate of the last [`react!`](@ref): `n F r` times the
area through which the node passes the flux into the fluid (the sum of `2 w_q / c_s²` over its links
into the fluid, one per face of a flat wall along the axes), as an `Array` of the shape of the lattice
(zero away from the electrode). Positive for oxidation (anodic). The sum is the total current (per unit
depth in two dimensions), equal to `n F` times the amount of O that enters the fluid in the next step.
"""
function electrode_current(el::ButlerVolmerElectrode{D,T}) where {D,T}
    i = zeros(T, el.size)
    r = Array(el.rate)
    nF = el.electrons * el.charge
    for (m, I) in enumerate(el.host_nodes)
        i[I] = nF * r[m] * el.faces[m]
    end
    return i
end
