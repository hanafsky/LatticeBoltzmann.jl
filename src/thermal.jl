# Heat transfer (issue #191): a flow coupled with a temperature carried by a `ScalarField`, with the
# Boussinesq buoyancy, thermal boundary conditions on named regions and the wall heat flux and Nusselt
# number as outputs.
#
# Nothing in `Simulation` is changed. The buoyancy is written by a kernel into the per-node
# force of the flow (the buffer `set_force!` would fill), so no array goes through the host during a step.
#
# The order of one step (`step!(tf)`), the same as the loop written by hand in scripts/30 and scripts/34:
#
#  1. `T^n` from the post-collision distributions of the temperature (`macroscopic!(field)`), and the force
#     `F^n = body_force - β (T^n - T_ref) g` of the flow (only with buoyancy)
#  2. with a turbulent Prandtl number: the diffusivity `κ + ν_t / Pr_t` from the eddy viscosity `ν_t` that the
#     collision of the flow is about to use (`eddy_diffusivity!`, turbulence.jl), written on the device into the
#     diffusivity per node of the temperature field
#  3. the flow n → n+1 with `F^n`
#  4. the temperature n → n+1 in the velocity `u^{n+1}`
#
# Both couplings are explicit. Relative to the middle of the step (where Guo's forcing acts), the force uses
# the temperature of half a step earlier, and the temperature is advanced in the velocity of half a step
# later. Each is an error of order Δt in the coupling terms, which is O(Δx²) in the diffusive scaling of the
# lattice (Δt ∝ Δx²), and both vanish in a steady state. scripts/65_thermal_flow_staggering.jl measures the
# grid convergence of a transient in the diffusive scaling (second order).

# ---- thermal boundary conditions ----

"""
    AbstractThermalCondition

A thermal boundary condition of a [`ThermalFlow`](@ref): [`WallTemperature`](@ref),
[`WallHeatFlux`](@ref), [`Insulated`](@ref) (walls, on solid nodes), [`InletTemperature`](@ref) and
[`OutletZeroGradient`](@ref) (open boundaries, on non-solid nodes).
"""
abstract type AbstractThermalCondition end

_finite_value(x, name) = x isa Real && isfinite(x) ? Float64(x) :
    throw(ArgumentError("$name must be a finite real number: $x"))

# The value of a condition: a plain number (`Float64`), or with Unitful.jl loaded a quantity in SI units
# (K, W/m²), which only `ThermalFlow(sim, uc; …)` accepts (ext/LatticeBoltzmannUnitfulExt.jl)
_condition_value(x, ::Symbol, name) = _finite_value(x, name)
_has_units(x) = false

"""
    WallTemperature(T)

A wall held at the temperature `T` (Dirichlet): `wall_value` of the [`ScalarField`](@ref), anti-bounce-back,
which fixes the temperature on the wall halfway between the solid node and the fluid node (second order), or on the
true surface of the `shape` given to [`ThermalFlow`](@ref).

With Unitful.jl loaded, `T` can be a quantity such as `80u"°C"`, for [`ThermalFlow`](@ref)`(sim, uc; …)`.
"""
struct WallTemperature{V} <: AbstractThermalCondition
    value::V
    function WallTemperature(T)
        v = _condition_value(T, :temperature, "the wall temperature")
        return new{typeof(v)}(v)
    end
end

"""
    WallHeatFlux(q)

A wall that lets the heat flux `q` into the fluid (Neumann; per unit wall area and time step, in lattice
units of temperature × length / time step; negative values take heat out): `wall_flux` of the
[`ScalarField`](@ref). Exact on flat walls along the lattice axes; on curved walls give `shape` to
[`ThermalFlow`](@ref), so that `q` counts per true area. In `ThermalFlow(sim, uc; …)`, `q` is in W/m².

With Unitful.jl loaded, `q` can be a quantity such as `500u"W/m^2"`, for [`ThermalFlow`](@ref)`(sim, uc; …)`.
"""
struct WallHeatFlux{V} <: AbstractThermalCondition
    value::V
    function WallHeatFlux(q)
        v = _condition_value(q, :heat_flux_density, "the wall heat flux")
        return new{typeof(v)}(v)
    end
end

"""
    Insulated()

An adiabatic wall (zero heat flux), the default of every wall. Given explicitly, it takes away a condition
that an earlier pair of `boundaries` set on the same solid nodes.
"""
struct Insulated <: AbstractThermalCondition end

"""
    InletTemperature(T)

The temperature `T` carried in through open boundary nodes (`inflow` of the [`ScalarField`](@ref)): the
distributions entering from outside follow anti-bounce-back with `T`, which fixes the temperature on the
plane half a spacing outside the nodes. The nodes must lie on a flat face with fluid on one side only,
like the open boundaries of the flow (`velocity_bc`).

With Unitful.jl loaded, `T` can be a quantity such as `80u"°C"`, for [`ThermalFlow`](@ref)`(sim, uc; …)`.
"""
struct InletTemperature{V} <: AbstractThermalCondition
    value::V
    function InletTemperature(T)
        v = _condition_value(T, :temperature, "the inlet temperature")
        return new{typeof(v)}(v)
    end
end

"""
    OutletZeroGradient()

Zero gradient of the temperature at open boundary nodes where the fluid leaves (`outflow` of the
[`ScalarField`](@ref)): the distributions entering from outside are copied from the node itself.
"""
struct OutletZeroGradient <: AbstractThermalCondition end

Base.show(io::IO, c::Union{WallTemperature,WallHeatFlux,InletTemperature}) =
    print(io, nameof(typeof(c)), "(", c.value, ")")

_onwalls(::Union{WallTemperature,WallHeatFlux,Insulated}) = true
_onwalls(::Union{InletTemperature,OutletZeroGradient}) = false

# ---- solids that conduct heat ----

"""
    SolidMaterial(; conductivity, heat_capacity, heat_source = 0)
    SolidMaterial(; conductivity, density, specific_heat, heat_source = 0)

The material of a conducting solid, for `solids` of [`ThermalFlow`](@ref).

- `conductivity`: the thermal conductivity. In `ThermalFlow(sim; …)` its ratio to that of the fluid, `k_s / k_f`; in
  `ThermalFlow(sim, uc; …)` in W/(m K)
- `heat_capacity`: the heat capacity per volume `ρ c_p`. As a ratio to that of the fluid, or in J/(m³ K). It can also be given as
  `density` and `specific_heat` (two ratios, or kg/m³ and J/(kg K))
- `heat_source`: heat generated per volume and time in the solid, zero by default. In lattice units over the heat capacity of the
  fluid (temperature per time step, as `source` of [`ScalarField`](@ref)), or in W/m³

The steady temperature does not depend on the heat capacity of a solid, which only sets how long the solid takes to get there. For
a steady problem that of the fluid (ratio 1) in place of the real one of a metal in air saves steps. Values below that of the fluid
raise the relaxation times everywhere and lower the speed the flow may have ("Conduction in solids" in [`ScalarField`](@ref)).

With Unitful.jl loaded the values can be quantities, for `ThermalFlow(sim, uc; …)`.

```julia
SolidMaterial(conductivity = 390, heat_capacity = 0.58)                                   # aluminium in water, as ratios
SolidMaterial(conductivity = 237.0, density = 2700.0, specific_heat = 900.0, heat_source = 1e6)   # in SI units
```
"""
struct SolidMaterial
    ## Plain numbers as given, quantities converted to SI units (`units`)
    conductivity::Float64
    heat_capacity::Float64
    heat_source::Float64
    units::Bool
    function SolidMaterial(; conductivity, heat_capacity = nothing, density = nothing, specific_heat = nothing,
                           heat_source = 0)
        (heat_capacity === nothing) == (density !== nothing && specific_heat !== nothing) &&
            (density === nothing) == (specific_heat === nothing) || throw(ArgumentError(
            "give the heat capacity of a SolidMaterial either as heat_capacity (per volume) or as density and specific_heat"))
        c = heat_capacity === nothing ? _material_value(density, :density) * _material_value(specific_heat, :specific_heat) :
            _material_value(heat_capacity, :heat_capacity)
        k = _material_value(conductivity, :thermal_conductivity)
        q = _si(heat_source, :heat_source)
        c > 0 && isfinite(c) || throw(ArgumentError("the heat capacity of a solid must be positive and finite: $c"))
        isfinite(q) || throw(ArgumentError("the heat source of a solid must be finite: $heat_source"))
        units = any(x -> x !== nothing && _has_units(x), (conductivity, heat_capacity, density, specific_heat, heat_source))
        return new(k, c, q, units)
    end
end

function _material_value(x, kind::Symbol)
    v = _si(x, kind)
    isfinite(v) && v > 0 || throw(ArgumentError("the $(replace(string(kind), '_' => ' ')) of a solid must be positive and finite: $x"))
    return v
end

function Base.show(io::IO, m::SolidMaterial)
    print(io, "SolidMaterial(conductivity = ", m.conductivity, ", heat_capacity = ", m.heat_capacity)
    iszero(m.heat_source) || print(io, ", heat_source = ", m.heat_source)
    print(io, m.units ? ", in SI units)" : ")")
end

_solid_pairs(p::Pair) = _solid_pairs((p,))
function _solid_pairs(ps)
    ps isa Union{Tuple,AbstractVector} && all(p -> p isa Pair && p.second isa SolidMaterial, ps) || throw(ArgumentError(
        "solids must be pairs selector => SolidMaterial(…), e.g. (((i, j) -> i > 10) => SolidMaterial(conductivity = 10, " *
        "heat_capacity = 1),)"))
    any(p -> p.first isa AbstractString, ps) && throw(ArgumentError(
        "the name of a CAD region selects only the solid nodes next to its surface, not the inside of the solid; select " *
        "the nodes of solids with a closed body (a shape, a mesh or the CADGeometry of the part), a function of the indices or " *
        "a Bool array"))
    return Tuple(ps)
end
_no_solids(ps) = ps isa Union{Tuple,AbstractVector} && isempty(ps)

# The keywords of `ScalarField` for the conducting solids: which nodes conduct, the heat capacity and the conductivity
# per node (over the heat capacity of the fluid) and the source with the heat generated in the solids. `κf` is the
# diffusivity of the fluid, a number or an array. Also returns `hits[k]`, whether pair `k` selects any node (on the local
# window of a distributed run it may be none; `label(I)` is the global index of node `I` for the messages). Closed bodies need
# `grid` and are checked against the solid nodes of the flow, which takes the whole lattice: a distributed run refuses them before
function _solid_arrays(sim::Simulation, pairs, κ::Real, κf, source, label = Tuple; geometry = nothing, grid = nothing)
    any(p -> p.second.units, pairs) && throw(ArgumentError(
        "a SolidMaterial has values with units; ThermalFlow(sim; …) takes ratios to the fluid, use " *
        "ThermalFlow(sim, uc; …) with a UnitConverter uc"))
    sz = size(sim)
    conducting, capacity, k, heat = fill(false, sz), ones(sz), κf .* ones(sz), zeros(sz)
    cad = geometry === nothing ? _first_cad(pairs) : geometry      # sets the unit for the others
    bodies = [p.first isa SolidBody for p in pairs]
    part = any(bodies) ? zeros(Int, sz) : nothing      # the pair of each node, for the checks of the bodies
    hits = Bool[]
    for (n, (sel, m)) in enumerate(pairs)
        nodes, open = _thermal_selection(sim, sel, cad, grid, nothing; label)
        sel isa SolidBody && _check_body(sel, nodes, open, grid)
        push!(hits, any(nodes))
        conducting[nodes] .= true
        capacity[nodes] .= m.heat_capacity
        k[nodes] .= κ * m.conductivity
        heat[nodes] .= m.heat_source
        part === nothing || (part[nodes] .= n)
    end
    part === nothing || _check_contacts(part, issolid(sim), bodies, pairs)
    ## From the materials, not from `heat`, so that every rank of a distributed run gets the same kind of source
    all(p -> iszero(p.second.heat_source), pairs) && return (; conducting, capacity, κ = k, source), hits
    unsolved = map((s, c) -> s && !c ? SOLID : FLUID, issolid(sim), conducting)
    base = _host_source(Float64, source, unsolved, label)
    return (; conducting, capacity, κ = k, source = [_host_source_at(base, I) + heat[I] for I in CartesianIndices(sz)]), hits
end

function _check_solids_selected(pairs, hits)
    for ((sel, _), hit) in zip(pairs, hits)
        hit || throw(ArgumentError(
            "the selector $(repr(sel)) of solids selects no solid node (only solid nodes of the flow can be conducting solids)"))
    end
    return nothing
end

# ---- the coupled system ----

# The parts of the diffusivity `κ + ν_t / Pr_t` of the temperature: the molecular `κ` and `Pr_t`
struct EddyDiffusivity{T<:AbstractFloat}
    κ::T
    Pr_t::T
end

"""
    ThermalFlow(sim; κ, gravity = nothing, β = 1, T_ref = nothing, body_force = nothing,
                boundaries = (), geometry = nothing, grid = nothing, initial, reference,
                solids = (), Λ = isempty(solids) ? nothing : 1/4, lattice, nonequilibrium = true, source = nothing, Pr_t = nothing,
                shape = nothing, wall_value = nothing, wall_flux = nothing, inflow = nothing, outflow = nothing)
    ThermalFlow(sim, field; gravity = nothing, β = 1, T_ref = field.reference, body_force = nothing,
                geometry = nothing, grid = nothing)
    ThermalFlow(sim, uc::UnitConverter; κ, gravity = nothing, β, T_ref, …, warn = true)

A flow `sim` ([`Simulation`](@ref)) coupled with its temperature, a [`ScalarField`](@ref): natural
convection (Boussinesq buoyancy), forced convection (`gravity = nothing`: the flow carries the
temperature one way) and mixed convection. [`step!`](@ref) advances both.

The first form builds the temperature field with `ScalarField(sim; κ, …)`: `κ` is the thermal
diffusivity in lattice units, and the keywords `Λ`, `lattice` (`D2Q5()` / `D3Q7()` by default),
`initial`, `reference`, `nonequilibrium`, `source`, `wall_value`, `wall_flux`, `inflow` and `outflow` are
those of [`ScalarField`](@ref). `initial` defaults to `T_ref` (0 when `T_ref` is not given), `reference` as
described under "Temperature scale". The last four give the
boundary conditions node by node; `boundaries` (below) gives them by region. The second form takes a field built with `ScalarField(sim; …)`.
The third form is the first one with its keywords in physical units, see "Physical units".

# Temperature scale
Any temperature scale works: °C, kelvin, or a dimensionless temperature, with the same result up to
rounding. The field is built with `advect_deviation = true`, so it carries the deviation `T - T₀` from its
`reference` `T₀`, and the buoyancy is computed from that deviation too. The lattice flow is weakly
compressible (`∇·u = O(Ma²)`), and in the conservative form `∇·(T u)` a temperature carried as `T₀ + θ`
would get a spurious source `-T₀ ∇·u` that grows with the offset `T₀` (in kelvin, enough to ruin a natural
convection run). `reference` defaults to `T_ref` when `T_ref` is given, otherwise to `initial` when that
is a number, otherwise to 0. So nothing has to be done beyond giving the temperatures in one scale: with
buoyancy, `T_ref` is needed anyway (and must be in that scale: the first form takes 0 when it is not
given); in forced
convection, start the fluid at the inlet temperature with a uniform `initial`, or give `reference` (any
temperature of the problem). A field passed to the second form keeps its own setting: build it with
`ScalarField(sim; …, reference = T₀, advect_deviation = true)` for the same behaviour.

# Buoyancy
In the Boussinesq approximation the density varies only in the gravity term,
`ρ = ρ₀ [1 - β (T - T_ref)]`. With the hydrostatic part `ρ₀ g` absorbed into the pressure and the
lattice reference density `ρ₀ = 1`, the force density on the flow is

    F = body_force - β (T - T_ref) g

- `gravity`: the gravitational acceleration `g` as a vector of length `D` in lattice units, pointing
  down; for example `(0, -g)`, so that hot fluid (`T > T_ref`) rises. Any direction, in 2D and 3D.
  `nothing` (or a zero vector): no buoyancy
- `β`: the thermal expansion coefficient (per unit of temperature). Only the product `β g` enters
- `T_ref`: the reference temperature, where the buoyancy vanishes. When not given: 0 in the first form,
  `field.reference` in the second
- `body_force`: a uniform force density added to the buoyancy (for example the pressure gradient that
  drives a periodic channel in mixed convection). Needs `gravity`; without buoyancy, give the force to
  `Simulation` itself

With buoyancy, `sim` must be built with a per-node force, for example `force = zeros(dims..., D)` or
`force = (I...) -> nothing`; `step!` overwrites it at every step. The force the `Simulation` was built
with acts until the first `step!`; building it with the buoyancy of the initial temperature makes the very
first step consistent (only the start-up transient differs otherwise).

Buoyancy works with the open boundaries of the flow (`velocity_bc`, `density_bc`). A constant outlet density
is a constant pressure, which contradicts buoyancy when gravity has a component along the outlet face (a
horizontal channel with a vertical outlet) and `T ≠ T_ref` there: the pressure then varies along the face as
`∂p/∂y = -β (T - T_ref) g_y`, and imposing a constant makes a spurious flow near the outlet, over about one channel width.
Choose `T_ref` close to the temperature of the outflow: the inlet temperature if the flow leaves at about
that temperature, otherwise the mean temperature expected at the outlet. Or give `density_bc` the
hydrostatic profile (`p = (ρ - 1)/3`), and keep the outlet away from the region you measure. With an outlet face
normal to gravity and the same temperature all over the face there is no contradiction. (Measured in
scripts/80_buoyancy_open_boundaries.jl.)

From dimensionless numbers: with the height `H` (in lattice spacings) and the temperature difference
`ΔT`, `Ra = β |g| ΔT H³ / (ν κ)` and `Pr = ν / κ`, so choose `ν` and set `κ = ν / Pr`,
`β |g| = Ra ν κ / (ΔT H³)`. Keep the velocity scale `√(β |g| ΔT H)` at or below about 0.1.

# Physical units
`ThermalFlow(sim, uc; …)`, with the [`UnitConverter`](@ref) `uc` that `sim` was set up with, takes the
keywords of the first form in SI units and converts them:

| keyword | unit |
|:--|:--|
| `κ` (thermal diffusivity `k / (ρ c_p)`) | m²/s |
| `gravity`, `β` | m/s², 1/K (for an ideal gas `1/T` with `T` in kelvin) |
| `body_force` | N/m³ |
| `source` | W/m³ |
| `SolidMaterial` in `solids`: conductivity, heat capacity, heat source | W/(m K), J/(m³ K), W/m³ |
| `WallHeatFlux(q)` in `boundaries`, `wall_flux` | W/m² |
| `T_ref`, `initial`, `reference`, `WallTemperature(T)`, `InletTemperature(T)`, `wall_value`, `inflow` | all in °C or all in K |

Heat fluxes, sources and solids need `ρ c_p`: build `uc` with the specific heat `c_p` (an `ArgumentError`
otherwise). There are no defaults that would be wrong in physical units: `gravity` needs `β` and `T_ref`;
without `T_ref`, `initial` is required, and if it is not a number, `reference` too. The other keywords
(`Λ`, `lattice`, `geometry`, `grid`, …) are unchanged; `warn = false` silences the warning of
[`scalar_parameters`](@ref) about a relaxation time close to 1/2.

With Unitful.jl loaded every one of these can be a quantity (`WallHeatFlux(0.05u"W/cm^2")`,
`T_ref = 20u"°C"`). Temperatures with units are converted to kelvin, so `temperature(tf)` is then in
kelvin; giving some temperatures with units and others as plain numbers is an error, because the scale of
the plain ones is unknown.

The result is the same `ThermalFlow` as from the first form: temperatures are in the scale of the
input, everything else is in lattice units. Convert with `uc`:

```julia
uc = UnitConverter(D2Q9(); L = 0.01, U = 0.005, ν = 1.5e-5, ρ = 1.2, N = 16, τ = 1.0, c_p = 1005.0)  # air
wall(i, j) = j == 1 || j == 18
sim = Simulation(D2Q9(), (4, 18); T = Float64, collision = TRT(ν = viscosity(uc)), solid = wall)
tf = ThermalFlow(sim, uc; κ = 2.1e-5, initial = 20.0,
                 boundaries = (((i, j) -> j == 1) => WallHeatFlux(50.0),          # W/m²
                               ((i, j) -> j == 18) => WallTemperature(20.0)))     # °C
step!(tf, round(Int, to_lattice(uc, :time, 20.0)))                                # 20 s
maximum_temperature(tf).value                                       # °C, at the nodes next to the hot wall
to_physical(uc, :heat_flow, heat_flux(tf, (i, j) -> j == 1))        # W per metre of depth (W in 3D)
```

The setters that change conditions later take lattice units, for the example above:

```julia
q = to_lattice(uc, :heat_flux_density, 80.0)
set_wall_flux!(tf.field, (i, j) -> j == 1 ? q : nothing)
```

# Thermal boundary conditions
`boundaries` gives conditions as pairs `selector => condition`; the conditions are
[`WallTemperature`](@ref), [`WallHeatFlux`](@ref), [`Insulated`](@ref) (on solid nodes) and
[`InletTemperature`](@ref), [`OutletZeroGradient`](@ref) (on non-solid nodes). A selector is

- a function of the indices `(i, j[, k])` returning `true` on the nodes it selects (`false` or
  `nothing` elsewhere), or a `Bool` array of the shape of the lattice: the wall conditions apply to the
  selected solid nodes, the open ones to the selected non-solid nodes
- a closed body: a shape (`Box`, `Sphere`, …), a [`TriangleMesh`](@ref) or a [`CADGeometry`](@ref) whose inside is solid
  (exported with `interior="solid"`). It selects the nodes inside it, as [`solid_mask`](@ref) does, and needs the `grid` the simulation was
  built on (`geometry` may be left out)
- the name of a region of a CAD geometry ([`read_geometry`](@ref); give `geometry` and the `grid` the
  simulation was built on). Wall conditions apply to the solid nodes behind the region: each wall link
  is labelled with the region of the triangle it crosses first, as in [`wall_links`](@ref), and a solid
  node reached by links of several regions belongs to the region with the most links into it (on a
  tie, the region listed first in `geom.json`; the links of the flow lattice and of the temperature
  lattice are counted). Open conditions apply to the nodes of
  [`region_nodes`](@ref) (a planar region normal to an axis). The conditions of the field are per
  solid node, so near the edge between two regions some links of one region carry the condition (and
  count in the heat flux) of the other, and a region much thinner than the lattice spacing may get no
  node

Pairs are applied in order, so a later pair overrides an earlier one on the nodes both select. Walls
without a condition are insulated. A pair that selects no node of its kind is an error. The resulting
conditions are those of the `ScalarField`, so [`set_wall_value!`](@ref), [`set_wall_flux!`](@ref) and
[`set_inflow!`](@ref) change them between steps.

# Curved walls
By default the temperature sees every wall as a halfway staircase, also where the flow has interpolated walls. With
`shape` (and `grid`, the ones `sim` was built with) the walls of the temperature are put at their true position:
[`WallTemperature`](@ref) is second-order accurate on curved walls, [`WallHeatFlux`](@ref) delivers `q` per true area, and
[`nusselt`](@ref) divides by the true area. Accuracy and limits: "Interpolated walls" in [`ScalarField`](@ref). The shape may be a CAD geometry, whose region names can then
be used without giving `geometry` again. A field for the second form takes `shape` in `ScalarField(sim; shape, …)`.

# Conduction in solids
`solids` gives solid nodes of the flow a [`SolidMaterial`](@ref), and the temperature is solved there too (conjugate heat transfer):

```julia
chip(i, j) = 20 <= i <= 30 && 2 <= j <= 8
tf = ThermalFlow(sim; κ, solids = chip => SolidMaterial(conductivity = 100, heat_capacity = 2, heat_source = 1e-5), …)
```

`solids` is a pair or several pairs `selector => SolidMaterial(…)`; a selector is a function of the indices, a `Bool` array or, with `grid`, a closed
body (a shape, a mesh or the CAD geometry of a part), but not the name of a CAD region, which stands for a surface. A later pair overrides an earlier one. The materials are ratios to the
fluid, or in SI units with a `UnitConverter`. The temperature and the heat flux are continuous at the surface, halfway between the nodes; no condition is
given there, and `boundaries` on a conducting node is an `ArgumentError` (`Insulated()` has no effect). The remaining solid nodes stay
thermal walls. The buoyancy acts in the fluid only, `source` acts in the solids too, and the solids must be at rest. The heat sources of the solids
are part of the source of `tf.field`, so [`set_source!`](@ref) replaces them as well. `Λ` is 1/4 by default
with solids.

```julia
air, sink = read_geometry("air"), read_geometry("sink")      # the fluid region, and a part exported with interior="solid"
grid = Grid(air; spacing = 0.5)
sim = Simulation(D3Q19(), size(grid); solid = solid_mask(air, grid), …)
tf = ThermalFlow(sim, uc; κ, geometry = air, grid, solids = sink => SolidMaterial(conductivity = 200.0, heat_capacity = 1.2e3), …)
maximum_temperature(tf, sink)
```

A body takes the solid nodes of the flow inside it. The flow and the bodies must therefore fit together, which is checked: nodes of the
body that are fluid in the flow give a warning if they form a layer one node thick and an `ArgumentError` otherwise; a warning tells of
solid nodes of no body that separate a body from the fluid or from another solid by one node (they would insulate it), of a body
that touches the fluid neither itself nor through other solids, and of a mesh or CAD body that extends beyond the lattice. The CAD geometries of `solids` must have the unit
of `geometry`, or without `geometry` one common unit. Functions and `Bool` arrays
are taken as they are.

The scheme and its limits: "Conduction in solids" in [`ScalarField`](@ref). Not available together with `shape`.

# Turbulent Prandtl number
With a turbulence model in the flow ([`Smagorinsky`](@ref), [`WALE`](@ref)), `Pr_t` lets the unresolved
eddies carry heat as well as momentum: the temperature then diffuses with

    κ + ν_t / Pr_t

per node, `∇·((κ + ν_t / Pr_t) ∇T)`, where `ν_t` is the eddy viscosity the collision of the flow uses in the
same step (without the extra viscosity of a sponge layer). By default (`nothing`) the temperature diffuses with the molecular `κ` alone, also with a
turbulence model. There is no default value; about 0.85 is common for air in wall-bounded flows. `Pr_t` belongs to the
first form, with `κ` the molecular diffusivity. `diffusivity(tf.field)` returns the effective diffusivity of
the last step as an array. Each step costs one more pass over the distributions of the flow (`Smagorinsky`) or
two over its velocity (`WALE`). Conducting solids keep their own conductivity. A diffusivity per node given by the user is not available in `ThermalFlow`.

# Outputs
[`temperature`](@ref), [`mean_temperature`](@ref), [`maximum_temperature`](@ref) and
[`minimum_temperature`](@ref) (with their places), [`heat_flux`](@ref) and [`nusselt`](@ref) (per
wall or region). `tf.flow` and `tf.field` are the `Simulation` and the `ScalarField`.

# Time stepping
One step: the force from the temperature `T^n`, the flow `n → n+1`, then the temperature `n → n+1` in the
velocity `u^{n+1}`; the same order as the coupling written by hand with [`set_force!`](@ref) (with
`advect_deviation = true` for the field, the two agree to rounding; with the temperatures around
`T_ref = 0` they give identical arrays). Both
couplings are explicit: relative to the middle of the step, the force uses a temperature half a step
earlier and the temperature a velocity half a step later. Each is an error of order `Δt` in the coupling
(`O(Δx²)` in the diffusive scaling, `Δt ∝ Δx²`; a transient converges at second order in
`scripts/65_thermal_flow_staggering.jl`), and both vanish in steady states.

# Combinations
`EsotericPull`, 16-bit storage of the flow, turbulence models, interpolated walls (`shape` of the flow, and of the
temperature, see "Curved walls"), moving walls and GPU backends work, also with `Pr_t` and with conducting solids (which exclude `shape` of
the temperature). 16-bit storage
loses accuracy in slow flows driven by a weak body force, which natural convection is; check against
`Float32` storage. On a [`DistributedSimulation`](@ref) (MPI) `ThermalFlow(dsim; …)` returns a
[`DistributedThermalFlow`](@ref) with the same step and outputs, also with conducting solids; closed bodies
and names of CAD regions are not available as selectors there. Not available for the adjoint.

# Example
The differentially heated cavity (de Vahl Davis) at `Ra = 10⁴`, `Pr = 0.71`:
```julia
H, Ra, Pr = 32, 1e4, 0.71
N = H + 2
ν = 0.1 * H * sqrt(Pr / Ra); κ = ν / Pr; gβ = Ra * ν * κ / H^3      # ΔT = 1
wall(i, j) = i == 1 || i == N || j == 1 || j == N
sim = Simulation(D2Q9(), (N, N); T = Float64, collision = TRT(ν = ν), solid = wall,
                 force = zeros(N, N, 2))
tf = ThermalFlow(sim; κ, Λ = 3 / 16, gravity = (0, -gβ), T_ref = 0.5,
                 boundaries = (((i, j) -> i == 1) => WallTemperature(1.0),
                               ((i, j) -> i == N) => WallTemperature(0.0)))
step!(tf, 50_000)
nusselt(tf, (i, j) -> i == 1; L = H, ΔT = 1)     # ≈ 2.25
```
"""
mutable struct ThermalFlow{D,T<:AbstractFloat,S<:Simulation{D,<:Any,T},F<:ScalarField{D,<:Any,T},G,R}
    const flow::S
    const field::F
    ## -β g: the force is `body_force + coefficient (T - T_ref)`
    const coefficient::SVector{D,T}
    const body_force::SVector{D,T}
    const T_ref::T
    ## `T₀ - T_ref` (`T₀` the reference of the field), taken in double precision before rounding: the force
    ## uses `T - T_ref = (T - T₀) + (T₀ - T_ref)`
    const offset::T
    const buoyancy::Bool
    const geometry::G
    const grid::R
    ## Molecular κ and Pr_t when the temperature diffuses with `κ + ν_t / Pr_t` (`nothing`: κ alone)
    const eddy::Union{Nothing,EddyDiffusivity{T}}
    ## The molecular diffusivity of the fluid
    const κ::T
    ## The region of each solid node (index into `geometry.regions`, 0 for none), built when first needed
    owner::Union{Nothing,Array{Int,D}}
    nsteps::Int
end

function ThermalFlow(sim::Simulation{D,Q,T}; κ, gravity = nothing, β::Real = 1,
                     T_ref::Union{Nothing,Real} = nothing,
                     body_force = nothing, boundaries = (), geometry = nothing, grid = nothing,
                     initial = something(T_ref, 0), reference = _thermal_reference(T_ref, initial), solids = (),
                     Λ = _no_solids(solids) ? nothing : 1 / 4,
                     lattice::AbstractLattice = _default_scalar_lattice(Val(D)), nonequilibrium::Bool = true,
                     source = nothing, wall_value = nothing, wall_flux = nothing, inflow = nothing,
                     outflow = nothing, Pr_t::Union{Nothing,Real} = nothing, shape = nothing) where {D,Q,T}
    ## The regions of a CAD geometry given as the shape can be named without giving it twice
    geometry === nothing && shape isa CADGeometry && (geometry = shape)
    pairs = _checked_pairs(boundaries; wall_value, wall_flux, inflow, outflow)
    ## `grid` belongs to the geometry or the shape (checked again with the shape by ScalarField)
    geometry === nothing && shape !== nothing || _check_geometry(sim, geometry, grid)
    eddy = _eddy_diffusivity(sim, lattice, κ, Λ, Pr_t)
    ## Check the buoyancy before building the field, so that a wrong call fails fast
    _thermal_coefficients(sim, gravity, β, body_force)
    bc, owner = isempty(pairs) ? ((; wall_value, wall_flux, inflow, outflow), nothing) :
                _thermal_boundary_arrays(sim, pairs, geometry, grid, lattice)
    ## With Pr_t the field starts from the eddy viscosity of the current flow; `step!` updates it
    κfield = eddy === nothing ? κ : κ .+ eddy_viscosity(sim) ./ eddy.Pr_t
    media = if _no_solids(solids)
        (; κ = κfield, source)
    else
        spairs = _solid_pairs(solids)
        arrays, hits = _solid_arrays(sim, spairs, κ, κfield, source; geometry, grid)
        _check_solids_selected(spairs, hits)
        arrays
    end
    field = ScalarField(sim; media..., Λ, lattice, initial, reference, nonequilibrium, advect_deviation = true,
                        shape, grid = shape === nothing ? nothing : grid, bc...)
    eddy === nothing || _keep_conductivity!(field, field.capacity)
    tf = _thermal_flow(sim, field, eddy; gravity, β, T_ref = something(T_ref, 0), body_force, geometry, grid)
    tf.owner = owner        # the regions of the solid nodes, if they were needed (reused by the outputs)
    return tf
end

# Keep the conductivity of the solids for `_update_diffusivity!`
_keep_conductivity!(field::ScalarField, ::Nothing) = nothing
function _keep_conductivity!(field::ScalarField, cap::NodeCapacity)
    cap.conductivity = copyto!(similar(field.φ), field.relaxation.κ)
    return nothing
end

# The pairs of `boundaries`, checked together with the conditions given node by node
function _checked_pairs(boundaries; nodewise...)
    pairs = _thermal_pairs(boundaries)
    any(p -> hasproperty(p.second, :value) && _has_units(p.second.value), pairs) && throw(ArgumentError(
        "a boundary condition has a value with units; ThermalFlow(sim; …) takes lattice units, use " *
        "ThermalFlow(sim, uc; …) with a UnitConverter uc"))
    given = [k for (k, v) in nodewise if v !== nothing]
    isempty(pairs) || isempty(given) || throw(ArgumentError(
        "give the thermal boundary conditions either with boundaries or with " * join(given, ", ") * ", not both"))
    return pairs
end

function ThermalFlow(sim::Simulation{D,Q,T}, field::ScalarField; gravity = nothing, β::Real = 1,
                     T_ref::Real = field.reference, body_force = nothing, geometry = nothing,
                     grid = nothing, boundaries = nothing, Pr_t = nothing) where {D,Q,T}
    _check_ready_field(boundaries, Pr_t)
    _fluid_diffusivity(field)
    _check_geometry(sim, geometry, grid)
    return _thermal_flow(sim, field, nothing; gravity, β, T_ref, body_force, geometry, grid)
end

# What cannot be given together with a field that is built already
function _check_ready_field(boundaries, Pr_t)
    boundaries === nothing || throw(ArgumentError(
        "boundaries can only be given when ThermalFlow builds the field (ThermalFlow(sim; κ, boundaries, …)); " *
        "give the conditions of a ready-made field to ScalarField (wall_value, wall_flux, inflow, outflow)"))
    Pr_t === nothing || throw(ArgumentError(
        "Pr_t can only be given when ThermalFlow builds the field (ThermalFlow(sim; κ, Pr_t, …))"))
    return nothing
end

# `κ` is the molecular diffusivity of the fluid. A distributed run gives it, since a rank may have no fluid
function _thermal_flow(sim::Simulation{D,Q,T}, field::ScalarField, eddy; gravity, β, T_ref, body_force, geometry,
                       grid, κ = nothing) where {D,Q,T}
    field isa ScalarField{D,<:Any,T} || throw(ArgumentError(
        "the ScalarField differs from the Simulation in dimension or precision; build it with ScalarField(sim; …)"))
    (isempty(field.u) && _flow_flags(field) === sim.flags) || throw(ArgumentError(
        "the ScalarField was not built from this Simulation; build it with ScalarField(sim; …)"))
    a, b, buoyant = _thermal_coefficients(sim, gravity, β, body_force)
    Tr = T(_finite_value(T_ref, "T_ref"))
    isfinite(Tr) || throw(ArgumentError("T_ref is not finite in precision $T"))
    offset = T(Float64(field.reference) - Float64(T_ref))
    κf = κ !== nothing ? κ : eddy === nothing ? _fluid_diffusivity(field) : eddy.κ
    return ThermalFlow{D,T,typeof(sim),typeof(field),typeof(geometry),typeof(grid)}(
        sim, field, a, b, Tr, offset, buoyant, geometry, grid, eddy, κf, nothing, 0)
end

# The diffusivity of the fluid as a number. With conducting solids it is per node, but must be the same in all the fluid
function _fluid_diffusivity(field::ScalarField)
    field.capacity === nothing && return _uniform_diffusivity(field, "ThermalFlow")
    return _common_diffusivity(_fluid_range(field)...)
end
# The smallest and the largest diffusivity of the fluid (`Inf` and `-Inf` without fluid), and whether its heat capacity is 1
function _fluid_range(field::ScalarField{D,Q,T}) where {D,Q,T}
    fluid = Array(field.flags) .== FLUID
    κ, C = Array(field.relaxation.κ)[fluid], Array(field.capacity.C)[fluid]
    return minimum(κ; init = T(Inf)), maximum(κ; init = T(-Inf)), all(isone, C)
end
function _common_diffusivity(lowest, highest, unit::Bool)
    lowest > highest && throw(ArgumentError("the ScalarField has no fluid node"))
    lowest == highest && unit || throw(ArgumentError(
        "ThermalFlow needs a ScalarField with a uniform diffusivity and the heat capacity 1 in the fluid; only the conducting " *
        "solids may differ"))
    return lowest
end

# The molecular diffusivity and Pr_t in the working precision, checked (`nothing` without Pr_t)
_eddy_diffusivity(sim::Simulation, lattice, κ, Λ, ::Nothing) = _check_molecular(κ)
_check_molecular(κ) = κ isa Real ? nothing :
    throw(ArgumentError("ThermalFlow needs a uniform molecular diffusivity κ (a number)"))
function _eddy_diffusivity(sim::Simulation{D,Q,T}, lattice, κ, Λ, Pr_t::Real) where {D,Q,T}
    _check_molecular(κ)
    turbulence_model(sim.collision) === nothing && throw(ArgumentError(
        "the turbulent Prandtl number Pr_t needs a turbulence model in the Simulation, for example " *
        "collision = Smagorinsky(TRT(ν = …)) or WALE(TRT(ν = …))"))
    isfinite(T(Pr_t)) && T(Pr_t) > 0 && isfinite(1 / T(Pr_t)) || throw(ArgumentError(
        "the turbulent Prandtl number Pr_t must be positive and finite in precision $T: $Pr_t"))
    ## The molecular part must do on its own: it is what is left where the eddy viscosity vanishes
    return EddyDiffusivity{T}(_node_diffusivity(T, lattice, κ, Λ), T(Pr_t))
end

# The molecular diffusivity of the temperature
_molecular_diffusivity(tf::ThermalFlow) = tf.κ

# ---- inputs in physical units ----

function ThermalFlow(sim::Union{Simulation{D},DistributedSimulation{D}}, uc::UnitConverter{DU}; κ,
                     gravity = nothing, β = nothing, T_ref = nothing, body_force = nothing, boundaries = (), initial = nothing, reference = nothing,
                     lattice::AbstractLattice = _default_scalar_lattice(Val(D)), source = nothing, solids = (),
                     wall_value = nothing, wall_flux = nothing, inflow = nothing, warn::Bool = true,
                     kwargs...) where {D,DU}
    D == DU || throw(ArgumentError("the UnitConverter is for $DU dimensions, the Simulation has $D"))
    if gravity !== nothing && (β === nothing || T_ref === nothing)
        throw(ArgumentError("in physical units gravity needs the thermal expansion coefficient β [1/K] and the " *
                            "reference temperature T_ref"))
    end
    T_ref === nothing && initial === nothing && throw(ArgumentError(
        "in physical units give the initial temperature (initial) or T_ref"))
    T_ref === nothing && reference === nothing && !(initial isa Number) && throw(ArgumentError(
        "give reference (any temperature of the problem) when initial is not a number and T_ref is not given"))
    temp = _TemperatureInput()
    flux = _HeatInput(uc, :heat_flux_density)
    pairs = map(p -> p.first => _physical_condition(p.second, temp, flux), _thermal_pairs(boundaries))
    lattice_kwargs = (; κ = scalar_parameters(uc, κ; lattice, warn).κ, lattice,
                      gravity = gravity === nothing ? nothing : to_lattice(uc, :acceleration, gravity),
                      β = β === nothing ? 1 : _si(β, :thermal_expansion),
                      body_force = body_force === nothing ? nothing : to_lattice(uc, :force_density, body_force),
                      T_ref = _nodewise(temp, T_ref), boundaries = pairs,
                      solids = _no_solids(solids) ? () : _lattice_solids(uc, _solid_pairs(solids), _si(κ, :diffusivity)),
                      source = source === nothing ? nothing : _nodewise(_HeatInput(uc, :heat_source), source),
                      wall_value = _nodewise(temp, wall_value),
                      wall_flux = wall_flux === nothing ? nothing : _nodewise(flux, wall_flux),
                      inflow = _nodewise(temp, inflow))
    ## `initial` and `reference` have defaults that depend on the others, so they are passed only when given
    start = initial === nothing ? (;) : (; initial = _nodewise(temp, initial))
    ref = reference === nothing ? (;) : (; reference = _nodewise(temp, reference))
    tf = ThermalFlow(sim; lattice_kwargs..., start..., ref..., kwargs...)
    _check_temperature_units(sim, temp)
    return tf
end

# Materials in SI units as ratios to the fluid, whose heat capacity per volume is `ρ c_p` and whose conductivity `κ ρ c_p`
function _lattice_solids(uc::UnitConverter, pairs, κ::Float64)
    uc.c_p === nothing && throw(ArgumentError(
        "conducting solids in physical units need the heat capacity ρ c_p of the fluid: give the specific heat c_p " *
        "[J/(kg K)] to UnitConverter (c_p = …)"))
    c = uc.ρ * uc.c_p
    return map(p -> p.first => SolidMaterial(conductivity = p.second.conductivity / (κ * c),
                                             heat_capacity = p.second.heat_capacity / c,
                                             heat_source = to_lattice(uc, :heat_source, p.second.heat_source)), pairs)
end

# Converts temperatures: quantities to kelvin, plain numbers as they are. Refuses a mix of the two, since the
# scale of the plain numbers (°C or K) is then ambiguous.
mutable struct _TemperatureInput
    units::Union{Nothing,Bool}      # whether the temperatures seen so far had units
end
_TemperatureInput() = _TemperatureInput(nothing)
function (t::_TemperatureInput)(x::Number)
    units = _has_units(x)
    !units && isnan(x) && return x      # "no condition" in an array of boundary values
    t.units === nothing && (t.units = units)
    t.units == units || throw(ArgumentError(
        "some temperatures have units and others are plain numbers; give all of them with units (converted to " *
        "kelvin), or all as plain numbers in one scale (°C or K)"))
    return units ? _si(x, :temperature) : x
end
_check_temperature_units(::Simulation, ::_TemperatureInput) = nothing      # all temperatures went through `temp`

# Converts heat fluxes or sources; the scale is only looked up (and `c_p` required) when there is one
struct _HeatInput{U<:UnitConverter}
    uc::U
    kind::Symbol
end
(h::_HeatInput)(x::Number) = to_lattice(h.uc, h.kind, x)

# Apply `f` to a value, or node by node to an array or a function of the indices. What is not a number
# (`nothing` for nodes without a condition, or a mistake) is left to the checks of `ScalarField`.
_nodewise(f, x::Number) = f(x)
_nodewise(f, ::Nothing) = nothing
_nodewise(f, x::AbstractArray) = map(v -> v isa Number ? f(v) : v, Array(x))
_nodewise(f, x) = function (I...)
    v = x(I...)
    return v isa Number ? f(v) : v
end

_physical_condition(c::WallTemperature, temp, flux) = WallTemperature(temp(c.value))
_physical_condition(c::InletTemperature, temp, flux) = InletTemperature(temp(c.value))
_physical_condition(c::WallHeatFlux, temp, flux) = WallHeatFlux(flux(c.value))
_physical_condition(c::AbstractThermalCondition, temp, flux) = c

# The default reference of the field (the origin of the advected deviation): `T_ref` when given, otherwise a
# uniform initial temperature, otherwise 0
_thermal_reference(T_ref::Real, initial) = T_ref
_thermal_reference(::Nothing, initial::Real) = initial
_thermal_reference(::Nothing, initial) = 0

# (-β g, body_force, whether there is buoyancy), checked against the force of `sim`
function _thermal_coefficients(sim::Simulation{D,Q,T}, gravity, β, body_force) where {D,Q,T}
    _finite_value(β, "β")
    g = _uniform_vector(Float64, Val(D), gravity, "gravity")
    a = SVector{D,T}(-Float64(β) .* g)
    all(isfinite, a) || throw(ArgumentError("β g is not finite in precision $T"))
    buoyant = !iszero(a)
    if !buoyant
        body_force === nothing || throw(ArgumentError(
            "body_force is added to the buoyancy and needs gravity; without buoyancy give the force to " *
            "Simulation (force = …)"))
    elseif !(sim.force isa NodeForce)
        throw(ArgumentError(
            "the buoyancy needs a Simulation built with a per-node force, for example force = zeros(dims..., $D) " *
            "or force = (I...) -> nothing"))
    end
    return a, _uniform_vector(T, Val(D), body_force, "body_force"), buoyant
end

function _check_geometry(sim::Simulation{D}, geometry, grid) where {D}
    geometry === nothing && grid === nothing && return nothing
    grid === nothing && throw(ArgumentError(
        "give geometry and grid together (the CAD geometry and the Grid the Simulation was built on)"))
    if geometry === nothing          # for shapes as selectors and the positions of the extreme temperatures
        grid isa Grid{D} && size(grid) == size(sim) || throw(ArgumentError(
            "grid must be a Grid of the size $(size(sim)) of the Simulation"))
        return nothing
    end
    geometry isa CADGeometry || throw(ArgumentError("geometry must be a CAD geometry (read_geometry)"))
    D == 3 && grid isa Grid{3} || throw(ArgumentError("a CAD geometry needs a 3D Simulation and a 3D Grid"))
    size(grid) == size(sim) || throw(ArgumentError(
        "the size of grid $(size(grid)) does not match the Simulation $(size(sim))"))
    return nothing
end

_thermal_pairs(p::Pair) = _thermal_pairs((p,))
function _thermal_pairs(ps)
    ps isa Union{Tuple,AbstractVector} || throw(ArgumentError(
        "boundaries must be pairs selector => condition, e.g. (((i, j) -> i == 1) => WallTemperature(1.0),)"))
    all(p -> p isa Pair && p.second isa AbstractThermalCondition, ps) || throw(ArgumentError(
        "boundaries must be pairs selector => condition, the conditions being WallTemperature, " *
        "WallHeatFlux, Insulated, InletTemperature or OutletZeroGradient"))
    return Tuple(ps)
end

# ---- selecting nodes ----

# (solid nodes, non-solid nodes) selected by `sel`, as Bool arrays on the host. `label(I)` is the index of node `I` for
# the messages (the global one on the local window of a distributed run)
function _thermal_selection(sim::Simulation{D}, sel, geometry, grid, owner_of; walls::Bool = true, label = Tuple) where {D}
    solid = issolid(sim)
    sz = size(solid)
    m = if sel isa AbstractString
        geometry === nothing && throw(ArgumentError(
            "the region name \"$sel\" needs the CAD geometry: give geometry and grid"))
        return _region_selection(geometry, grid, sel, walls ? owner_of() : nothing, solid)
    elseif sel isa AbstractArray
        size(sel) == sz && eltype(sel) <: Bool || throw(ArgumentError(
            "a selector array must be a Bool array of the size $sz of the lattice"))
        Array{Bool}(sel)
    elseif sel isa SolidBody
        _nodes_inside(sel, geometry, grid, sz)
    elseif sel isa Function
        map(CartesianIndices(sz)) do I
            v = sel(Tuple(I)...)
            v === nothing && return false
            v isa Bool || throw(ArgumentError(
                "a selector function must return true, false or nothing: got $v at node $(label(I))"))
            v
        end
    else
        throw(ArgumentError("a selector must be a function of the indices, a Bool array, a region name or a closed body (a shape, a mesh or a " *
            "CAD geometry): $sel"))
    end
    return m .& solid, m .& .!solid
end

function _region_selection(g::CADGeometry, grid, name, owner, solid)
    r = region(g, name)                 # throws for an unknown name, listing the available ones
    k = findfirst(x -> x === r, g.regions)
    walls = owner === nothing ? falses(size(solid)) : owner .== k
    ## the open nodes of a planar region normal to an axis (inlets and outlets)
    open = if r.kind !== :wall && r.plane !== nothing &&
              any(d -> abs(abs(r.plane[2][d]) - 1) < 1e-6, 1:3)
        Array{Bool}(region_nodes(g, grid, name; solid))
    else
        falses(size(solid))
    end
    return walls, open
end

# The region of each solid node: the region whose triangles the most links from non-solid nodes into it
# cross first (as in `wall_links`); 0 for solid nodes no link of the mesh reaches. The links are those of
# the flow lattice and of the lattice of the temperature together, so that every link of the temperature
# into a solid node takes part
function _solid_owner(sim::Simulation{3}, g::CADGeometry, grid::Grid{3}, scalar_lattice::AbstractLattice{3})
    flags = Array(sim.flags)
    sz = size(flags)
    tri = _triangle_regions(g)
    links = MeshLinks(g.mesh, grid, flags .== SOLID)
    c = unique(filter(!iszero, vcat(collect(velocities(sim.lattice)), collect(velocities(scalar_lattice)))))
    nreg = length(g.regions)
    counts = Dict{CartesianIndex{3},Vector{Int}}()
    for I in CartesianIndices(flags)
        flags[I] == SOLID && continue
        for cq in c
            J = upstream(I, cq, sz)
            flags[J] == SOLID || continue
            _, k = _link_hit(links, I, -cq)
            k == 0 && (k = _nearest_triangle(links, I, -cq))
            k == 0 && continue
            get!(() -> zeros(Int, nreg), counts, J)[tri[k]] += 1
        end
    end
    owner = zeros(Int, sz)
    for (J, n) in counts
        owner[J] = argmax(n)
    end
    return owner
end

function _owner!(tf::ThermalFlow)
    tf.owner === nothing && (tf.owner = _solid_owner(tf.flow, tf.geometry, tf.grid, tf.field.lattice))
    return tf.owner
end

# The keyword arrays of `ScalarField` (wall_value, wall_flux, inflow, outflow) from the pairs
function _thermal_boundary_arrays(sim::Simulation, pairs, geometry, grid, lattice)
    bc, owner, hits = _thermal_boundary_nodes(sim, pairs, geometry, grid, lattice)
    _check_selected(pairs, hits)
    return bc, owner
end

# `hits[k]`: whether pair `k` selects any node of its kind
function _check_selected(pairs, hits)
    for ((sel, cond), hit) in zip(pairs, hits)
        hit || throw(ArgumentError(
            "the boundary condition $(nameof(typeof(cond))) of $(repr(sel)) selects no " *
            (_onwalls(cond) ? "solid node (wall conditions apply to solid nodes)" :
             "non-solid node (inlet and outlet conditions apply to the open boundary nodes, which are not solid)")))
    end
    return nothing
end

# The arrays, the regions of the solid nodes (if they were needed) and the `hits`, counted on the nodes `owned` only
# (the nodes of the rank in a distributed run)
function _thermal_boundary_nodes(sim::Simulation{D}, pairs, geometry, grid, lattice,
                                 owned::CartesianIndices{D} = CartesianIndices(size(sim)), label = Tuple) where {D}
    sz = size(sim)
    wv, wf, fin = fill(NaN, sz), fill(NaN, sz), fill(NaN, sz)
    fout = fill(false, sz)
    hits = Bool[]
    owner = nothing
    owner_of() = (owner === nothing && (owner = _solid_owner(sim, geometry, grid, lattice)); owner)
    for (sel, cond) in pairs
        walls, open = _thermal_selection(sim, sel, geometry, grid, owner_of; walls = _onwalls(cond), label)
        nodes = _onwalls(cond) ? walls : open
        push!(hits, any(view(nodes, owned)))
        for I in findall(nodes)
            if cond isa WallTemperature
                wv[I], wf[I] = cond.value, NaN
            elseif cond isa WallHeatFlux
                wv[I], wf[I] = NaN, cond.value
            elseif cond isa Insulated
                wv[I], wf[I] = NaN, NaN
            elseif cond isa InletTemperature
                fin[I], fout[I] = cond.value, false
            else
                fin[I], fout[I] = NaN, true
            end
        end
    end
    return (; wall_value = wv, wall_flux = wf, inflow = fin, outflow = fout), owner, hits
end

# ---- stepping ----

Base.size(tf::ThermalFlow) = size(tf.flow)
Base.eltype(::ThermalFlow{D,T}) where {D,T} = T

function Base.show(io::IO, tf::ThermalFlow{D,T}) where {D,T}
    print(io, "ThermalFlow(", join(size(tf), "×"), ", ", T, ", κ = ", _molecular_diffusivity(tf),
          tf.eddy === nothing ? "" : ", Pr_t = $(tf.eddy.Pr_t)",
          tf.field.capacity === nothing || !tf.field.capacity.conducting ? "" : ", conducting solids",
          tf.buoyancy ? ", buoyancy -βg = $(Tuple(tf.coefficient))" : ", no buoyancy",
          tf.field.boundary === nothing ? "" : ", thermal boundaries", ", ", tf.nsteps, " steps)")
end

"""
    step!(tf::ThermalFlow, n = 1)

Advance the flow and the temperature by `n` steps. In each step the buoyancy is computed from the
current temperature on the device (and with `Pr_t` the effective diffusivity from the eddy viscosity), then
the flow and then the temperature (in the new velocity) are advanced; see [`ThermalFlow`](@ref).
"""
function step!(tf::ThermalFlow, n::Integer = 1)
    n >= 0 || throw(ArgumentError("the number of steps must be nonnegative: $n"))
    tf.field.wall_links === nothing || _check_wall_flow(tf.flow)      # before the flow moves on
    _check_conducting_at_rest(tf.field, tf.flow)
    for _ in 1:n
        _advance!(tf)
    end
    return tf
end
# One step without the checks
function _advance!(tf::ThermalFlow)
    tf.buoyancy && _update_buoyancy!(tf)
    tf.eddy === nothing || _update_diffusivity!(tf, tf.eddy)
    step!(tf.flow)
    _step_in_flow!(tf.field, tf.flow)
    tf.nsteps += 1
    return nothing
end

function _update_diffusivity!(tf::ThermalFlow, eddy::EddyDiffusivity)
    eddy_diffusivity!(tf.field.relaxation.κ, tf.flow, eddy.κ, eddy.Pr_t)
    cap = tf.field.capacity
    cap === nothing && return nothing
    ## `eddy_diffusivity!` writes zero on all the solid nodes of the flow
    solid_conductivity_kernel!(tf.flow.backend)(tf.field.relaxation.κ, tf.field.flags, cap.conductivity; ndrange = size(tf))
    KA.synchronize(tf.flow.backend)
    return nothing
end

@kernel inbounds = true function solid_conductivity_kernel!(κ, @Const(flags), @Const(solids))
    I = @index(Global, Cartesian)
    if flags[I] == CONDUCTING
        κ[I] = solids[I]
    end
end

# Write the buoyancy of the current temperature into the force buffer of the next step, as `set_force!`
# does with an array (simulation.jl, `_commit_force!`), but in place on the device. The same kernel computes
# the temperature (`macroscopic!(field)`, the same expression, so `field.φ` is up to date afterwards).
function _update_buoyancy!(tf::ThermalFlow{D,T}) where {D,T}
    sim, field = tf.flow, tf.field
    target = sim.force_pending ? sim.force : sim.last_force
    src = field.source === nothing ? UniformSource{T}(zero(T)) : _macroscopic_source(field)
    ## `T - T_ref = (T - T₀) + (T₀ - T_ref)`: the deviation from the reference `T₀` of the field plus a constant
    ## (zero by default), so that the force does not lose digits to the offset of the temperatures
    if field.capacity === nothing
        buoyancy_kernel!(sim.backend)(target.F, field.φ, field.g, field.flags, field.reference, src, field.lattice,
                                      tf.coefficient, tf.body_force, tf.offset; ndrange = size(field))
    else
        capacity_buoyancy_kernel!(sim.backend)(target.F, field.φ, field.g, field.flags, field.reference, field.capacity.C,
                                               _low_array(field.capacity), src, field.lattice, tf.coefficient, tf.body_force, tf.offset;
                                               ndrange = size(field))
    end
    KA.synchronize(sim.backend)
    if !sim.force_pending
        sim.force, sim.last_force = sim.last_force, sim.force
        sim.force_pending = true
    end
    return nothing
end

# Components of `a` that are zero leave the force at `b` exactly (no `±0` from `0 × (T - T_ref)`)
@inline function _store_buoyancy!(F, I::CartesianIndex{D}, a::SVector{D,T}, b::SVector{D,T}, δ::T) where {D,T}
    ntuple(Val(D)) do d
        @inline
        @inbounds F[I, d] = ifelse(iszero(a[d]), b[d], b[d] + a[d] * δ)
        nothing
    end
    return nothing
end

# The temperature of node `I` (the expression of `scalar_macroscopic!` of `scalar_macroscopic_source_kernel!`:
# `φ₀` on solid nodes, the half-step shift of the source subtracted), then the force from its deviation
# `δφ = T - T₀` plus `offset = T₀ - T_ref` (on solid nodes `δφ = 0`)
@inline function _buoyancy_node!(F, φ, g, flags, φ₀::T, src, ::AbstractLattice{D,Q}, a, b, offset::T,
                                 I::CartesianIndex{D}) where {D,Q,T}
    δφ = tuplesum(ntuple(@inline(q -> @inbounds(g[I, q])), Val(Q))) - source_at(src, I) / 2
    fluid = @inbounds(flags[I]) != SOLID
    @inbounds φ[I] = ifelse(fluid, φ₀ + δφ, φ₀)
    _store_buoyancy!(F, I, a, b, ifelse(fluid, δφ, zero(T)) + offset)
    return nothing
end

@kernel inbounds = true function buoyancy_kernel!(F, φ, @Const(g), @Const(flags), φ₀, @Const(src), lat, a, b, offset)
    I = @index(Global, Cartesian)
    _buoyancy_node!(F, φ, g, flags, φ₀, src, lat, a, b, offset, I)
end

# With conducting solids: their temperature is written too, their force is that of any solid node (not used by the flow)
@inline function _capacity_buoyancy_node!(F, φ, g, flags, φ₀::T, C, low, src, lat, a, b, offset::T, I) where {T}
    δφ = _capacity_deviation(g, flags, C, low, src, lat, I)
    @inbounds φ[I] = φ₀ + δφ
    _store_buoyancy!(F, I, a, b, ifelse(@inbounds(flags[I]) == CONDUCTING, zero(T), δφ) + offset)
    return nothing
end

@kernel inbounds = true function capacity_buoyancy_kernel!(F, φ, @Const(g), @Const(flags), φ₀, @Const(C), @Const(low), @Const(src), lat,
                                                           a, b, offset)
    I = @index(Global, Cartesian)
    _capacity_buoyancy_node!(F, φ, g, flags, φ₀, C, low, src, lat, a, b, offset, I)
end

# ---- outputs ----

"""
    temperature(tf::ThermalFlow)

The current temperature as an `Array` on the host (`scalar(tf.field)`). Solid nodes hold the reference
value of the field, except conducting solids, where the temperature is solved.
"""
temperature(tf::ThermalFlow) = scalar(tf.field)

"""
    mean_temperature(tf::ThermalFlow[, selector])

The mean temperature over the nodes where it is solved, that is the fluid and the conducting solids (each node counts once,
without regard to the heat capacity), or over those of them chosen by `selector`: a function of the indices or a `Bool` array, as in `boundaries` of
[`ThermalFlow`](@ref), or the name of a planar inlet or outlet region of the CAD geometry, which selects
its nodes of [`region_nodes`](@ref), or a closed body such as the CAD geometry of a part (all solved nodes inside it).
"""
function mean_temperature(tf::ThermalFlow, selector = nothing)
    φ = temperature(tf)
    nodes = _solved_nodes(tf, selector)
    any(nodes) || throw(ArgumentError("the selection contains no non-solid node"))
    return sum(Float64, φ[nodes]) / count(nodes)
end

"""
    maximum_temperature(tf::ThermalFlow[, selector])
    minimum_temperature(tf::ThermalFlow[, selector])

The highest (lowest) temperature and where it is, as a named tuple `(; value, index, position)`:

- `value`: the temperature, in the scale of the inputs
- `index`: the node, a `CartesianIndex` (`temperature(tf)[index] == value`); the first one in memory order
  if several nodes share the value
- `position`: the coordinates of the node in the units of the grid, those of the CAD geometry (`position(tf.grid, index)`)
  when `tf` was built with `grid`, otherwise `nothing`

Only nodes where the temperature is solved take part (the fluid and the conducting solids); other solid nodes hold the reference value of the field,
which may lie outside the range of the fluid. `selector` restricts the search as in
[`mean_temperature`](@ref): `maximum_temperature(tf, chip)` is the hottest node of a component given by its shape or CAD geometry. A wall lies half a spacing away from the nodes next to it: next to a heated wall
its surface is hotter than `value`, on a flat wall of flux `q` by about `q / (2κ)` in lattice units.

```julia
hot = maximum_temperature(tf)
hot.value, Tuple(hot.index)
```
"""
maximum_temperature(tf::ThermalFlow, selector = nothing) = _extreme_temperature(findmax, tf, selector)

@doc (@doc maximum_temperature)
minimum_temperature(tf::ThermalFlow, selector = nothing) = _extreme_temperature(findmin, tf, selector)

function _extreme_temperature(find, tf::ThermalFlow, selector)
    nodes = findall(_solved_nodes(tf, selector))
    isempty(nodes) && throw(ArgumentError("the selection contains no node where the temperature is solved"))
    value, n = find(temperature(tf)[nodes])
    index = nodes[n]
    return (; value, index, position = tf.grid === nothing ? nothing : position(tf.grid, index))
end

# The nodes where the temperature is solved (elsewhere `temperature` holds the reference value), all of them
# or those chosen by `selector`. The only place that says which nodes these are: the fluid and the conducting solids.
_solved_nodes(tf::ThermalFlow) = .!issolid(tf.field)
_solved_nodes(tf::ThermalFlow, ::Nothing) = _solved_nodes(tf)
function _solved_nodes(tf::ThermalFlow, selector)
    solid, open = _selection(tf, selector; walls = false)
    return (solid .| open) .& _solved_nodes(tf)
end

_selection(tf::ThermalFlow, sel; walls::Bool = true) =
    _thermal_selection(tf.flow, sel, tf.geometry, tf.grid, () -> _owner!(tf); walls)

"""
    heat_flux(tf::ThermalFlow, selector)

The heat entering the fluid through the boundaries chosen by `selector` during the next step (lattice
units: temperature × volume per time step; in 2D per unit depth). Positive values flow into the fluid.
In watts (W/m in 2D) it is `to_physical(uc, :heat_flow, heat_flux(tf, selector))`, with a
[`UnitConverter`](@ref) `uc` built with the specific heat `c_p`.

`selector` is a function of the indices, a `Bool` array, a closed body or a region name, as in `boundaries` of
[`ThermalFlow`](@ref): the links from fluid nodes into the selected solid nodes, and the links from
outside of the selected open boundary nodes (inlets and outlets of the temperature), are summed. Per
link the amount is that of [`boundary_flux`](@ref) (with the distributions stored as deviations
`g*_q - w_q T₀` from the reference `T₀` of the field): `2 w_q (T_w - T₀) - 2 g*_q̄` on a wall of fixed
temperature `T_w` (`q̄` the direction towards the wall), `2 w_q q / c_s²` on a wall of given flux (so a flat
wall of flux `q` along the axes gives `q` per unit area), the inflow and outflow amounts on open nodes,
and nothing on insulated walls. On interpolated walls (`shape`) it is what their formulas bring in: `2 w_q q |c_q·n| / c_s²`
for a given flux, with `n` the normal of the wall, so `q` per unit of true area. Through inlets and outlets the advective part of the heat is counted
from `T₀`, `(T - T₀) u` per unit area, when the field carries the deviation (`advect_deviation`, as a field
built by `ThermalFlow` does; see "Temperature scale" in [`ThermalFlow`](@ref)); a field in the
conservative form counts `T u`. Unlike `boundary_flux`, which sums all the boundary links of each node,
the links are attributed to the solid node or open node they come from, so two walls meeting at a
corner are kept apart (with a region name, the solid nodes are those of the region as described under
"Thermal boundary conditions" in [`ThermalFlow`](@ref)). Selectors that overlap count the shared links
in each.

For a conducting solid (`solids`) it is the heat that crosses its surface into the fluid, per link the population that comes out
minus the one that goes in. This is what the step moves, so the heat of the solid changes by its source plus what
its walls give, minus this amount, to rounding. Heat passing from one conducting solid to another is not
counted. With conducting solids `T_w - T₀` above is multiplied by the smallest heat capacity `C₀`. For a wall behind a conducting solid it is the heat from the wall into the solid, unless the selector takes both.

Each link is computed in the precision of the field, as in the step, and summed in double precision on
the host (the distributions and boundary arrays are copied to the host).
"""
heat_flux(tf::ThermalFlow, selector) = _heat_flux(tf, _selection(tf, selector)...)[1]

"""
    nusselt(tf::ThermalFlow, selector; L, ΔT, area = nothing)

The mean Nusselt number of the boundary chosen by `selector` (as in [`heat_flux`](@ref)):

    Nu = (Q / A) L / (κ ΔT)

with `Q = heat_flux(tf, selector)`, the reference length `L` and temperature difference `ΔT` (both
required, in lattice units), the area `A` of the boundary and the molecular thermal diffusivity `κ`
(also with a turbulent Prandtl number `Pr_t`: `Q` then includes the heat carried by the eddy diffusivity,
and the scale it is compared with stays molecular conduction).
For a conducting solid `Q` crosses its surface into the fluid, and `A` counts its links to the fluid.
With interpolated walls (`shape` of [`ThermalFlow`](@ref)) `A` is by default the true area of the wall, the sum of
`(2 w_q / c_s²) |c_q·n|` over its links (within 0.6 % of `π D` for a circle of `D = 32`, 0.2 % at `D = 64`).
With halfway walls `A` is by default the number of axial links (along a lattice axis) through the boundary, which is the area
of a flat wall along the lattice axes in lattice units (its length in 2D); give `area` for other walls.
On a curved wall that count is the area of the halfway staircase, which does not approach the true area as
the lattice is refined. In 2D a body whose solid nodes are contiguous along every row and column (a
digitized circle, for example) has `2 (n_x + n_y)` axial links, with `n_x` columns and `n_y` rows of solid
nodes: about `4D` for a circle of diameter `D` (exactly `4D` when its solid nodes span `D` rows and `D`
columns), not `π D`. In 3D a sphere has about `1.5 π D²`. For a circular cylinder pass `area = π * D`
(with `L = D`, which gives `Nu = Q / (π κ ΔT)`); see "Forced convection: heated cylinder" in the heat
transfer manual.
For the differentially heated cavity, `L = H` and `ΔT = T_hot - T_cold` give the Nusselt number of de
Vahl Davis (1983); it is positive on the hot wall and negative on the cold one (heat leaves there).
"""
nusselt(tf::ThermalFlow, selector; L::Real, ΔT::Real, area = nothing) =
    _nusselt(_heat_flux(tf, _selection(tf, selector)...)..., _molecular_diffusivity(tf); L, ΔT, area)

function _nusselt(Q, counted, κ; L, ΔT, area)
    if area === nothing
        counted > 0 || throw(ArgumentError("the boundary has no axial links; give its area"))
        A = counted
    else
        A = _finite_value(area, "area")
        A > 0 || throw(ArgumentError("area must be positive: $area"))
    end
    L > 0 && ΔT != 0 && isfinite(L) && isfinite(ΔT) || throw(ArgumentError(
        "L must be positive and ΔT nonzero and finite: L = $L, ΔT = $ΔT"))
    return Q * L / (κ * ΔT * A)
end

# The heat through the links into the selected solid nodes and from outside of the selected open nodes, and the
# area of the boundary they stand for: the number of axial links, or the true area on interpolated walls
# (`_each_boundary_link` in scalar.jl, over the links entering the nodes `owned`). From selected conducting solids the
# heat into the fluid counts. A link from a selected wall into a selected conducting solid is inside the selection
function _heat_flux(tf::ThermalFlow, walls::AbstractArray{Bool}, open::AbstractArray{Bool},
                    owned = CartesianIndices(size(tf)))
    total, area = Ref(0.0), Ref(0.0)
    _each_boundary_link(tf.field, owned) do I, J, q, amount, a
        (J === nothing ? open[I] : walls[J] && !walls[I]) || return nothing
        total[] += Float64(amount)
        area[] += a
        return nothing
    end
    _each_interface_link(tf.field, owned) do I, J, q, amount, a
        walls[J] || return nothing
        total[] += Float64(amount)
        area[] += a
        return nothing
    end
    return total[], area[]
end
