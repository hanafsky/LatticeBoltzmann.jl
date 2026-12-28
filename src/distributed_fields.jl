# `ScalarField` and `ThermalFlow` on a `DistributedSimulation` (issue #191).
#
# As a `DistributedSimulation` holds a `Simulation` of the local window (the block of the rank plus one halo layer,
# distributed.jl), a `DistributedScalarField` holds a `ScalarField` and a `DistributedThermalFlow` a `ThermalFlow` of
# that window. They are advanced by the unchanged kernels of the single process.
#
# What a node of the rank reads from the halo in a step of the scalar:
# - the distributions `g` that cross a block face, 1 per face node for D2Q5 and D3Q7. They are exchanged before each
#   step by the pack / unpack kernels of the flow (the scalar streams between two arrays, `TwoGrid`)
# - the kind and value of the boundary condition of a solid node, and what that node adds to its links (`g[J, q]` of a
#   solid node, `bc_wall_terms`). The conditions are given with global indices, so the halo has them too, and the
#   exchange never overwrites a solid node
# - on interpolated walls, the distribution `g_q̄(I + c_q)`, which moves towards `I`: one of those exchanged. The pass
#   over the wall links runs after the exchange, inside the step
# - at the surface of a conducting solid (issue #192) nothing more: the scalar streams through it. The halo of the field's
#   own flags (`CONDUCTING`) comes from the global indices
#
# Everything else is local to the node: the velocity, the source, the diffusivity and the heat capacity per node, what the
# rest population lost to rounding (`low`), the open nodes, and the buoyancy. The buoyancy is computed on the whole window,
# and on halo nodes from a meaningless temperature, but no node reads the force of another one, so the temperature need not
# be exchanged for it (test/distributed_fields.jl puts NaN there and gets the same result). The eddy viscosity of
# `Smagorinsky` gathers the distributions of the flow, so the halos of the flow are exchanged before it is computed.
#
# Setup: a function is called with global indices; an array of the global size is cut to the window first (`_window`),
# so that it takes the same path as on a single process (`NaN` for "no condition" is accepted in arrays only, for
# example). Errors that one rank finds are thrown on every rank (`collectively`), and questions about the whole lattice
# ("does this condition apply anywhere?", the smallest heat capacity) are answered by a reduction afterwards, never inside
# `collectively`.

# ---- inputs with global indices ----

# An array that covers the local window already
struct OnWindow{A<:AbstractArray}
    data::A
end

_window(A::AbstractArray, dec::Decomposition) =
    [A[CartesianIndex(global_index(dec, Tuple(I)))] for I in CartesianIndices(window_size(dec))]

# `x` for the functions that build a `ScalarField` on the window: numbers and `nothing` as they are, arrays cut to the
# window, functions called with global indices
_to_window(name, ::Nothing, dec::Decomposition) = nothing
_to_window(name, x::Number, dec::Decomposition) = x
_to_window(name, x::OnWindow, dec::Decomposition) = x.data
function _to_window(name, x::AbstractArray, dec::Decomposition)
    size(x) == dec.dims || throw(ArgumentError(
        "the array $name must have the size $(dec.dims) of the global lattice, got $(size(x))"))
    return _window(Array(x), dec)
end
function _to_window(name, f, dec::Decomposition)
    applicable(f, dec.lo...) || throw(ArgumentError(
        "$name must be a number, an array of the size of the global lattice or a function of the global indices: got $(repr(f))"))
    return (I...) -> f(global_index(dec, I)...)
end

# The global index of a node of the window, for messages
_global_label(dec::Decomposition) = I -> global_index(dec, Tuple(I))

# ---- ScalarField ----

"""
    DistributedScalarField

A [`ScalarField`](@ref) carried by the flow of a [`DistributedSimulation`](@ref), as `ScalarField(dsim; κ, …)` returns it.

```julia
dsim = DistributedSimulation(D2Q9(), (256, 128); collision = TRT(ν = 0.02), force = (1e-6, 0),
                             solid = (i, j) -> j == 1 || j == 128)
field = ScalarField(dsim; κ = 0.02, wall_value = (i, j) -> j == 1 ? 1.0 : 0.0)
for _ in 1:1000
    step!(dsim)
    step!(field, dsim)
end
φ = gather(scalar, field)    # the global array on rank 0, nothing on the other ranks
```

The keywords are those of `ScalarField(sim; …)`, also `conducting` and `capacity`. Functions are called with **global indices** and arrays have the size
of the global lattice; both are given on every rank. `set_source!`, `set_scalar!`, `set_wall_value!`, `set_wall_flux!`
and `set_inflow!` take the same inputs and are called on every rank. `gather(f, field)` and `local_field(f, field)` work
with functions of a `ScalarField` that return an array, such as `scalar` or `boundary_flux`.

The scalar matches the one of a single process bit for bit. Not supported (`ArgumentError`): `shape` as a triangle
mesh or CAD geometry (a signed-distance shape is), and with an interpolated flow a `lattice` that has directions the
lattice of the flow lacks. There is no form without a flow (`ScalarField(lattice, dims; …)`).
"""
struct DistributedScalarField{D,F<:ScalarField{D},X,H<:HaloBuffers,B<:Union{Nothing,HaloBuffers}}
    ## The field on the local window: its indices are those of the window, not global ones
    window::F
    decomposition::Decomposition{D}
    comm::X
    buffers::H
    ## Host mirrors of `buffers` when the exchange goes through host memory (as for the flow), otherwise `nothing`
    host_buffers::B
end

function ScalarField(dsim::DistributedSimulation{D}; κ, capacity = nothing, conducting = nothing,
                     Λ = _default_magic(capacity, conducting),
                     lattice::AbstractLattice = _default_scalar_lattice(Val(D)), initial = 0, reference = 0,
                     nonequilibrium::Bool = true, wall_value = nothing, wall_flux = nothing, inflow = nothing,
                     outflow = nothing, source = nothing, advect_deviation::Bool = false, shape = nothing,
                     grid = nothing) where {D}
    sim, dec, comm = dsim.sim, dsim.decomposition, dsim.comm
    T, owned, label = eltype(sim), interior(dec), _global_label(dec)
    cap, flags = _distributed_capacity(dsim, capacity, conducting, shape)
    c = velocities(lattice)
    names = ("wall_value", "wall_flux", "inflow", "outflow")
    on_solid = (true, true, false, false)
    ## Everything that can fail on one rank only, without talking to the others
    window, crossed, used, misplaced, ends = collectively(comm) do
        spacedim(lattice) == D || throw(ArgumentError(
            "the dimension $(spacedim(lattice)) of lattice does not match the dimension $D of the DistributedSimulation"))
        _check_distributed_shape(shape)
        wgrid = shape === nothing ? _scalar_shape_grid(shape, grid, dec.dims) :
                WindowGrid(_scalar_shape_grid(shape, grid, dec.dims), dec)
        shape === nothing || isempty(sim.qw) || issubset(velocities(lattice), velocities(sim.lattice)) ||
            throw(ArgumentError("interpolated walls of the scalar need a lattice whose directions the lattice of the flow " *
                                "has too in a distributed run (D2Q5 or D3Q7, or the lattice of the flow)"))
        cap === nothing || _check_conducting_at_rest(Array(sim.u), flags, sim)
        relaxation = _host_diffusivity(T, lattice, _to_window("κ", κ, dec), Λ, flags, label, cap)
        given = map((n, x) -> _to_window(n, x, dec), names, (wall_value, wall_flux, inflow, outflow))
        spec = _boundary_spec_nodes(lattice, flags, given...; always = shape !== nothing, owned, label)
        used = spec === nothing ? map(_ -> true, names) :
               map(any, (.!isnan.(view(spec.wall_value, owned)), .!isnan.(view(spec.wall_flux, owned)),
                         .!isnan.(view(spec.inflow, owned)), view(spec.outflow, owned)))
        misplaced = map((n, x, s, u) -> x !== nothing && !u && _misplaced(n, x, flags, s, owned), names, given, on_solid, used)
        edges = cap === nothing || spec === nothing ? nothing :
                map(d -> (_open_end(spec, c, d, dec.dims[d], owned, label), _conducting_ends(flags, dec, d)), 1:D)
        links, crossed = shape === nothing ? (nothing, true) :
                         _scalar_wall_links(sim, lattice, shape, wgrid, flags, spec, owned, label)
        src = _host_source(T, _to_window("source", source, dec), flags, label)
        g = _scalar_distribution(T, lattice, flags, velocity(sim), _to_window("initial", initial, dec), reference,
                                 relaxation, nonequilibrium, src, advect_deviation, (cap === nothing ? () : (cap, owned))...)
        uempty = Array{T}(undef, ntuple(_ -> 0, Val(D + 1)))
        window = _scalarfield(lattice, relaxation, T(reference), advect_deviation, sim.backend, g, flags, uempty,
                              sim.flags, spec, src, links, cap)
        window, crossed, used, misplaced, edges
    end
    links = window.wall_links
    links === nothing || _crossing_links(links, global_any(comm, crossed))
    for k in eachindex(names)
        u, m = global_any(comm, used[k]), global_any(comm, misplaced[k])
        m && !u && all(iszero, dec.coords) && _misplaced_warning(names[k], on_solid[k])
    end
    ends === nothing || for d in 1:D
        open, across = global_any(comm, ends[d][1]), global_any(comm, ends[d][2])
        open && across && all(iszero, dec.coords) && _conducting_edges_warning(d)
    end
    return _distributed_scalar(window, dsim)
end

function _distributed_scalar(window::ScalarField{D,Q,T}, dsim::DistributedSimulation{D}) where {D,Q,T}
    dec = dsim.decomposition
    hb = HaloBuffers(window.backend, T, window.lattice, dec)
    host = dsim.host_buffers === nothing ? nothing : HaloBuffers(CPU(), T, window.lattice, dec)
    return DistributedScalarField(window, dec, dsim.comm, hb, host)
end

# The heat capacity on the window and the flags of the field, as `_host_capacity`: `C₀`, the checks and the warning need the
# whole lattice. A rank may have no conducting node, or nothing but them
function _distributed_capacity(dsim::DistributedSimulation, capacity, conducting, shape)
    sim, dec, comm = dsim.sim, dsim.decomposition, dsim.comm
    capacity === nothing && conducting === nothing && return nothing, Array(sim.flags)
    T = eltype(sim)
    C, own = collectively(comm) do
        _capacity_nodes(T, _to_window("capacity", capacity, dec), _to_window("conducting", conducting, dec),
                        Array(sim.flags), shape, _global_label(dec))
    end
    found, smallest, fluid = _capacity_summary(C, own)
    cap = _node_capacity(C, conducting !== nothing, global_any(comm, found), minimum(global_list(comm, smallest)),
                         maximum(global_list(comm, fluid)); warn = all(iszero, dec.coords))
    return cap, own
end

# Whether conducting nodes meet across the edge of the lattice along axis `d`. The rank with the first plane answers; the
# last plane is its halo, or in its window too when the axis is not split
_conducting_ends(flags::Array{UInt8}, dec::Decomposition, d::Int) =
    dec.lo[d] == 1 && _conducting_ends(flags, d, 1 + dec.halo[d], dec.halo[d] == 0 ? dec.n[d] : 1)

_check_distributed_shape(shape) = shape === nothing || shape isa AbstractShape || throw(ArgumentError(
    "the shape of a scalar in a distributed run must be an SDF shape (Sphere, Box and their combinations); " *
    "mesh and CAD shapes (TriangleMesh, read_geometry) are not supported"))

_spacing(w::WindowGrid) = w.grid.spacing

Base.size(field::DistributedScalarField) = field.decomposition.dims
Base.eltype(field::DistributedScalarField) = eltype(field.window)

function Base.show(io::IO, field::DistributedScalarField)
    dec = field.decomposition
    print(io, "DistributedScalarField(", join(dec.dims, "×"), " split into ", join(dec.procs, "×"),
          ", this rank ", join(dec.n, "×"), " (position ", dec.coords, "), ",
          field.host_buffers === nothing ? "" : "halos staged through the host, ", field.window, ")")
end

function exchange_halos!(field::DistributedScalarField)
    w = field.window
    ## The parity only matters for `EsotericPull`
    _exchange_halos!(field.comm, field.buffers, field.host_buffers, w.g, w.flags, TwoGrid(), w.lattice, w.backend,
                     field.decomposition, true)
    return nothing
end

"""
    step!(field::DistributedScalarField, dsim::DistributedSimulation, n = 1)

`n` steps of the scalar in the current velocity of `dsim` (which is not advanced), exchanging the halos of the scalar
before each. Call it on every rank.
"""
function step!(field::DistributedScalarField, dsim::DistributedSimulation, n::Integer = 1)
    _check_scalar_steps(n)
    _check_conducting_at_rest(field, dsim)
    for k in 1:n
        exchange_halos!(field)
        ## The first step brings the velocity up to date, which does not change after that
        k == 1 ? step!(field.window, dsim.sim, 1) : step!(field.window, dsim.sim.u, 1)
    end
    return field
end

# Walls may have been set in motion after the field was built, and a wrong one may be on some ranks only. Without
# conducting solids or moving walls (the same on every rank) nothing is communicated
function _check_conducting_at_rest(field::DistributedScalarField, dsim::DistributedSimulation)
    cap = field.window.capacity
    cap !== nothing && cap.conducting && dsim.sim.moving_walls || return nothing
    collectively(() -> _check_conducting_at_rest(field.window, dsim.sim), field.comm)
    return nothing
end

function local_field(f, field::DistributedScalarField)
    _exchange_for!(f, field)
    return _owned_block(f(field.window), field.decomposition)
end

function gather(f, field::DistributedScalarField; root::Integer = 0)
    _exchange_for!(f, field)
    ## `f` may throw on one rank only
    A = collectively(() -> _owned_block(f(field.window), field.decomposition), field.comm)
    return gather_blocks(field.comm, A, field.decomposition, root)
end

# On interpolated walls the amounts of the next step need the halo of the current state (so `local_field` is called on
# every rank for them)
_exchange_for!(f, field::DistributedScalarField) = nothing
_exchange_for!(::typeof(boundary_flux), field::DistributedScalarField) =
    field.window.wall_links === nothing ? nothing : exchange_halos!(field)

# The diffusivity of the fluid of the whole lattice. A rank may have no fluid
function _fluid_diffusivity(field::DistributedScalarField)
    w, comm = field.window, field.comm
    w.capacity === nothing && return _uniform_diffusivity(w, "ThermalFlow")
    lowest, highest, unit = _fluid_range(w)
    return _common_diffusivity(minimum(global_list(comm, lowest)), maximum(global_list(comm, highest)), !global_any(comm, !unit))
end

diffusivity(field::DistributedScalarField) = _uniform_diffusivity(field.window, "diffusivity(field) of a distributed run")

# The setters: every rank builds and checks the new values before any rank writes. A single process takes an array of
# the field's own type without checking its values; here the window of an array is passed as a view, which is checked
_checked_window(name, x, dec::Decomposition) = _to_window(name, x, dec)
_checked_window(name, x::AbstractArray, dec::Decomposition{D}) where {D} =
    view(_to_window(name, x, dec), ntuple(_ -> Colon(), Val(D))...)

function set_source!(field::DistributedScalarField, source)
    w, dec = field.window, field.decomposition
    new = collectively(() -> _new_source(w, w.source, _checked_window("source", source, dec), _global_label(dec)), field.comm)
    _commit_source!(w, new)
    return field
end

function set_scalar!(field::DistributedScalarField, φ)
    target, φ₀ = collectively(() -> _scalar_target(field.window, _checked_window("φ", φ, field.decomposition)), field.comm)
    _commit_scalar!(field.window, target, φ₀)
    return field
end

set_wall_value!(field::DistributedScalarField, wall_value) = _set_boundary!(_with_wall_value, field, "wall_value", wall_value)
set_wall_flux!(field::DistributedScalarField, wall_flux) = _set_boundary!(_with_wall_flux, field, "wall_flux", wall_flux)
set_inflow!(field::DistributedScalarField, inflow) = _set_boundary!(_with_inflow, field, "inflow", inflow)
function _set_boundary!(newspec::F, field::DistributedScalarField, name, x) where {F}
    w, dec = field.window, field.decomposition
    spec, kind, value = collectively(field.comm) do
        spec, flags = newspec(w, _to_window(name, x, dec), _global_label(dec))
        spec, _new_boundary(w, spec, flags)...
    end
    _commit_boundary!(w, spec, kind, value)
    return field
end

# ---- ThermalFlow ----

"""
    DistributedThermalFlow

A [`ThermalFlow`](@ref) on a [`DistributedSimulation`](@ref), as `ThermalFlow(dsim; κ, …)`, `ThermalFlow(dsim, field; …)`
and `ThermalFlow(dsim, uc; …)` return it.

```julia
using MPI, LatticeBoltzmann
MPI.Init()
H, Ra, Pr = 128, 1e6, 0.71
N = H + 2
ν = 0.1 * H * sqrt(Pr / Ra); κ = ν / Pr; gβ = Ra * ν * κ / H^3
dsim = DistributedSimulation(D2Q9(), (N, N); T = Float64, collision = TRT(ν = ν), force = (i, j) -> nothing,
                             solid = (i, j) -> i in (1, N) || j in (1, N))
tf = ThermalFlow(dsim; κ, Λ = 3 / 16, gravity = (0, -gβ), T_ref = 0.5,
                 boundaries = (((i, j) -> i == 1) => WallTemperature(1.0),
                               ((i, j) -> i == N) => WallTemperature(0.0)))
step!(tf, 10_000)
Nu = nusselt(tf, (i, j) -> i == 1; L = H, ΔT = 1)     # the same number on every rank
T = gather(temperature, tf)                           # the global array on rank 0, nothing on the other ranks
u = gather(velocity, tf.flow)
```

The keywords, the buoyancy, the boundary conditions, `Pr_t` (with [`Smagorinsky`](@ref)) and the inputs in physical units
and the conducting `solids` are those of [`ThermalFlow`](@ref). Functions, selectors and arrays are given in **global indices** on every rank, and
every function here is called on every rank.

[`mean_temperature`](@ref), [`maximum_temperature`](@ref), [`minimum_temperature`](@ref), [`heat_flux`](@ref) and
[`nusselt`](@ref) return the value for the whole lattice, the same on every rank (`index` is the global node).
The flow, the temperature and the extreme temperatures match a single process bit for bit. The mean, the heat flux and
the Nusselt number are sums that each rank takes over its nodes and that are then added up; the order of the additions
differs, so they agree up to rounding errors of double precision.

`tf.flow` is the `DistributedSimulation` and `tf.field` the [`DistributedScalarField`](@ref) (for [`set_wall_value!`](@ref)
and the other setters).

Not supported (`ArgumentError`): the names of CAD regions as selectors (`geometry`), `shape` as a mesh or CAD geometry
(signed-distance shapes work), selectors of `solids` other than functions and `Bool` arrays, and what a `DistributedSimulation` does not support, such as `WALE`.
"""
struct DistributedThermalFlow{D,S<:DistributedSimulation{D},F<:DistributedScalarField{D},W<:ThermalFlow{D},R}
    flow::S
    field::F
    ## The coupled system on the local window (`window.flow === flow.sim`, `window.field === field.window`)
    window::W
    ## The global grid when one was given, for the positions of the extreme temperatures
    grid::R
end

function ThermalFlow(dsim::DistributedSimulation{D}; κ, gravity = nothing, β::Real = 1,
                     T_ref::Union{Nothing,Real} = nothing, body_force = nothing, boundaries = (), geometry = nothing,
                     grid = nothing, initial = something(T_ref, 0), reference = _thermal_reference(T_ref, initial),
                     solids = (), Λ = _no_solids(solids) ? nothing : 1 / 4, lattice::AbstractLattice = _default_scalar_lattice(Val(D)),
                     nonequilibrium::Bool = true, source = nothing, wall_value = nothing, wall_flux = nothing,
                     inflow = nothing, outflow = nothing, Pr_t::Union{Nothing,Real} = nothing, shape = nothing) where {D}
    sim, dec, comm = dsim.sim, dsim.decomposition, dsim.comm
    owned, label = interior(dec), _global_label(dec)
    pairs, eddy, bc, hits = collectively(comm) do
        _refuse_regions(geometry)
        _check_distributed_shape(shape)
        pairs = _checked_pairs(boundaries; wall_value, wall_flux, inflow, outflow)
        foreach(p -> _refuse_body(p.first), pairs)
        _no_solids(solids) || foreach(p -> _refuse_body(p.first), _solid_pairs(solids))
        _scalar_shape_grid(shape, grid, dec.dims)
        eddy = _eddy_diffusivity(sim, lattice, κ, Λ, Pr_t)
        _thermal_coefficients(sim, gravity, β, body_force)
        isempty(pairs) && return pairs, eddy, (; wall_value, wall_flux, inflow, outflow), Bool[]
        wpairs = map(p -> _window_selector(p.first, dec) => p.second, pairs)
        nodes, _, hits = _thermal_boundary_nodes(sim, wpairs, nothing, nothing, lattice, owned, label)
        pairs, eddy, map(OnWindow, nodes), hits
    end
    _check_selected(pairs, [global_any(comm, h) for h in hits])
    κfield = κ
    if eddy !== nothing
        ## The eddy viscosity of the current flow gathers distributions from the halo. Halo nodes, where it means
        ## nothing, get the molecular diffusivity
        exchange_halos!(dsim)
        κfield = collectively(comm) do
            κe = κ .+ eddy_viscosity(sim) ./ eddy.Pr_t
            OnWindow([I in owned ? κe[I] : oftype(κe[I], κ) for I in CartesianIndices(κe)])
        end
        ## Conducting solids: the initial heat flux between two nodes takes the diffusivity of both
        _no_solids(solids) || _exchange_nodes!(κfield.data, comm, dec)
    end
    media = _no_solids(solids) ? (; κ = κfield, source) : _distributed_solids(dsim, solids, κ, κfield, source)
    field = ScalarField(dsim; media..., Λ, lattice, initial, reference, nonequilibrium,
                        advect_deviation = true, shape, grid, bc...)
    eddy === nothing || _keep_conductivity!(field.window, field.window.capacity)
    return _distributed_thermal(dsim, field, eddy, grid; gravity, β, T_ref = something(T_ref, 0), body_force)
end

# As `_solid_arrays`, on the window
function _distributed_solids(dsim::DistributedSimulation, solids, κ, κfield, source)
    dec, comm = dsim.decomposition, dsim.comm
    pairs, arrays, hits = collectively(comm) do
        given = _solid_pairs(solids)
        wpairs = map(p -> _solid_window_selector(p.first, dec) => p.second, given)
        media, found = _solid_arrays(dsim.sim, wpairs, κ, κfield isa OnWindow ? κfield.data : κfield,
                                     _to_window("source", source, dec), _global_label(dec))
        given, map(x -> x isa AbstractArray ? OnWindow(x) : x, media), found
    end
    _check_solids_selected(pairs, [global_any(comm, h) for h in hits])
    ## Without heat from the solids the source stays as it was given, with global indices
    return arrays.source isa OnWindow ? arrays : (; arrays..., source)
end

# Fill the halo of `A` (one value per node of the window) with the values of the ranks that own those nodes, except the
# nodes that lie in the halo along several axes. Travels as distributions of a lattice with one direction per face
function _exchange_nodes!(A::Array{T,D}, comm, dec::Decomposition{D}) where {T,D}
    lattice = _default_scalar_lattice(Val(D))
    g = repeat(A; outer = (ntuple(_ -> 1, Val(D))..., length(velocities(lattice))))
    hb = HaloBuffers(CPU(), T, lattice, dec)
    _exchange_halos!(comm, hb, nothing, g, fill(FLUID, size(A)), TwoGrid(), lattice, CPU(), dec, true)
    for d in 1:D
        dec.halo[d] == 0 && continue
        for (layer, q) in ((1, hb.up[d][1]), (size(A, d), hb.down[d][1]))
            selectdim(A, d, layer) .= selectdim(selectdim(g, D + 1, q), d, layer)
        end
    end
    return A
end

function ThermalFlow(dsim::DistributedSimulation, field::DistributedScalarField; gravity = nothing, β::Real = 1,
                     T_ref::Real = field.window.reference, body_force = nothing, geometry = nothing, boundaries = nothing,
                     Pr_t = nothing)
    collectively(dsim.comm) do
        _refuse_regions(geometry)
        _check_ready_field(boundaries, Pr_t)
    end
    return _distributed_thermal(dsim, field, nothing, nothing; gravity, β, T_ref, body_force)
end

function _distributed_thermal(dsim, field, eddy, grid; gravity, β, T_ref, body_force)
    κ = eddy === nothing ? _fluid_diffusivity(field) : eddy.κ
    window = collectively(dsim.comm) do
        _thermal_flow(dsim.sim, field.window, eddy; gravity, β, T_ref, body_force, geometry = nothing, grid = nothing, κ)
    end
    return DistributedThermalFlow(dsim, field, window::ThermalFlow, grid)
end

_refuse_regions(geometry) = geometry === nothing || throw(ArgumentError(
    "ThermalFlow on a DistributedSimulation does not support a CAD geometry (geometry); select the nodes with functions " *
    "of the global indices or Bool arrays"))

# A selector for the window. What is neither a string, an array nor a function is left to `_thermal_selection`
_window_selector(sel, dec::Decomposition) = sel
_window_selector(body::SolidBody, dec::Decomposition) = _refuse_body(body)
_window_selector(f::Function, dec::Decomposition) = (I...) -> f(global_index(dec, I)...)
_window_selector(name::AbstractString, dec::Decomposition) = throw(ArgumentError(
    "region names (\"$name\") are not available as selectors on a DistributedSimulation; select the nodes with a " *
    "function of the global indices or a Bool array"))
function _window_selector(A::AbstractArray, dec::Decomposition)
    size(A) == dec.dims && eltype(A) <: Bool || throw(ArgumentError(
        "a selector array must be a Bool array of the size $(dec.dims) of the global lattice"))
    return _window(Array(A), dec)
end

# The checks of a body against the solid nodes of the flow take the whole lattice, and `grid` is not that of a window
_refuse_body(sel) = nothing
_refuse_body(body::SolidBody) = throw(ArgumentError(
    "shapes, meshes and CAD geometries are not available as selectors on a DistributedSimulation: got $(repr(body)). Select the " *
    "nodes with a function of the global indices or a Bool array of the size of the global lattice, for example solid_mask(body, grid)"))

# Only what is known to be given in global indices: any other kind of selector would be read in those of the window
_solid_window_selector(sel::Union{Function,AbstractArray}, dec::Decomposition) = _window_selector(sel, dec)
_solid_window_selector(sel, dec::Decomposition) = throw(ArgumentError(
    "on a DistributedSimulation the nodes of solids are selected with a function of the global indices or a Bool array of " *
    "the size of the global lattice: got $(repr(sel))"))

# Temperatures with and without units on different ranks
function _check_temperature_units(dsim::DistributedSimulation, t::_TemperatureInput)
    with, without = global_any(dsim.comm, t.units === true), global_any(dsim.comm, t.units === false)
    with && without && throw(ArgumentError(
        "some temperatures have units and others are plain numbers; give all of them with units, or all as plain numbers"))
    return nothing
end

Base.size(tf::DistributedThermalFlow) = size(tf.flow)
Base.eltype(tf::DistributedThermalFlow) = eltype(tf.window)

function Base.show(io::IO, tf::DistributedThermalFlow)
    dec = tf.flow.decomposition
    print(io, "DistributedThermalFlow(", join(dec.dims, "×"), " split into ", join(dec.procs, "×"),
          ", this rank ", join(dec.n, "×"), " (position ", dec.coords, "), ", tf.window, ")")
end

"""
    step!(tf::DistributedThermalFlow, n = 1)

Advance the flow and the temperature by `n` steps. Before each, the halos of the flow and of the temperature are
exchanged. Call it the same number of times on every rank.
"""
function step!(tf::DistributedThermalFlow, n::Integer = 1)
    n >= 0 || throw(ArgumentError("the number of steps must be nonnegative: $n"))
    ## The checks of a single process, once before the loop
    tf.field.window.wall_links === nothing || _check_wall_flow(tf.flow.sim)
    _check_conducting_at_rest(tf.field, tf.flow)
    for _ in 1:n
        ## Both states are those of the current time, and the step of the window reads both halos: the eddy viscosity
        ## (`Pr_t`) and the step of the flow that of the flow, the step of the temperature that of the temperature
        exchange_halos!(tf.flow)
        exchange_halos!(tf.field)
        _advance!(tf.window)
    end
    return tf
end

local_field(f, tf::DistributedThermalFlow) = _owned_block(f(tf.window), tf.flow.decomposition)
gather(f, tf::DistributedThermalFlow; root::Integer = 0) =
    gather_blocks(tf.flow.comm, collectively(() -> local_field(f, tf), tf.flow.comm), tf.flow.decomposition, root)

temperature(::DistributedThermalFlow) = throw(ArgumentError(
    "each rank holds only its part of the temperature: gather(temperature, tf) returns the global array on rank 0, " *
    "local_field(temperature, tf) the part of this rank"))

# The nodes of this rank where the temperature is solved, all or those chosen by `selector` (in global indices)
function _owned_solved_nodes(tf::DistributedThermalFlow, selector)
    dec = tf.flow.decomposition
    selector === nothing && return _owned_block(_solved_nodes(tf.window), dec)
    walls, open = _window_selection(tf, selector)
    return _owned_block((walls .| open) .& _solved_nodes(tf.window), dec)
end

_window_selection(tf::DistributedThermalFlow, sel) =
    _thermal_selection(tf.window.flow, _window_selector(sel, tf.flow.decomposition), nothing, nothing, nothing;
                       label = _global_label(tf.flow.decomposition))

function mean_temperature(tf::DistributedThermalFlow, selector = nothing)
    part = collectively(tf.flow.comm) do
        nodes = _owned_solved_nodes(tf, selector)
        SVector(sum(Float64, local_field(temperature, tf)[nodes]; init = 0.0), Float64(count(nodes)))
    end
    total, n = global_sum(tf.flow.comm, part)
    n > 0 || throw(ArgumentError("the selection contains no non-solid node"))
    return total / n
end

maximum_temperature(tf::DistributedThermalFlow, selector = nothing) = _extreme_temperature(findmax, tf, selector)
minimum_temperature(tf::DistributedThermalFlow, selector = nothing) = _extreme_temperature(findmin, tf, selector)

function _extreme_temperature(find::F, tf::DistributedThermalFlow, selector) where {F}
    dec, comm = tf.flow.decomposition, tf.flow.comm
    ## The value of this rank and its place in the memory order of the global array (0: no node selected here). The nodes
    ## of a block are in the same order in the block and in the global array, so the first one of each rank is found
    value, place = collectively(comm) do
        nodes = findall(_owned_solved_nodes(tf, selector))
        isempty(nodes) && return zero(eltype(tf)), 0
        v, n = find(local_field(temperature, tf)[nodes])
        v, LinearIndices(dec.dims)[CartesianIndex(Tuple(nodes[n]) .+ dec.lo .- 1)]
    end
    values, places = global_list(comm, value), global_list(comm, place)
    ranks = sort!(findall(>(0), places); by = r -> places[r])
    isempty(ranks) && throw(ArgumentError("the selection contains no node where the temperature is solved"))
    ## In the order of the global array, so that ties (and NaN) give the node a single process finds
    v, k = find(values[ranks])
    index = CartesianIndices(dec.dims)[places[ranks[k]]]
    return (; value = v, index, position = tf.grid === nothing ? nothing : position(tf.grid, index))
end

heat_flux(tf::DistributedThermalFlow, selector) = _heat_flux(tf, selector)[1]

nusselt(tf::DistributedThermalFlow, selector; L::Real, ΔT::Real, area = nothing) =
    _nusselt(_heat_flux(tf, selector)..., _molecular_diffusivity(tf.window); L, ΔT, area)

function _heat_flux(tf::DistributedThermalFlow, selector)
    ## The amounts on interpolated walls and on conducting solids are computed from the halo too, as in the next step
    w = tf.field.window
    w.wall_links === nothing && w.capacity === nothing || exchange_halos!(tf.field)
    part = collectively(tf.flow.comm) do
        SVector(_heat_flux(tf.window, _window_selection(tf, selector)..., interior(tf.flow.decomposition)))
    end
    return Tuple(global_sum(tf.flow.comm, part::SVector))
end
