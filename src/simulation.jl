"""
    AbstractStreaming

Streaming scheme: how the distributions move to the neighbouring nodes. Chosen with the `streaming`
keyword of `Simulation`.
"""
abstract type AbstractStreaming end

"""
    TwoGrid()

Keeps two distribution arrays, reads from one and writes to the other (the default).
"""
struct TwoGrid <: AbstractStreaming end

"""
    EsotericPull()

Updates a single distribution array in place, so the memory for the distributions is half that of
`TwoGrid`. The results agree with `TwoGrid` to rounding error. The speed is about the same as `TwoGrid`
in single precision, and slower in double precision on the CPU (benchmark/mlups.jl).
"""
struct EsotericPull <: AbstractStreaming end

"""
    Simulation(lattice, dims; collision, kwargs...)

Build a simulation on the lattice `lattice` with dims `dims`. The arguments are accepted with loose
types and converted internally to concrete types of precision `T`.

# Keyword arguments
- `collision`: collision operator (required). `BGK(ν = 0.1)`, `TRT(ν = 0.1)`, `Regularized(ν = 0.1)`,
  `RecursiveRegularized(ν = 0.1)`, `CentralMoment(ν = 0.1)`, `Cumulant(ν = 0.1)`. A turbulence model
  wraps one of these: `Smagorinsky(TRT(ν = 1e-4))`, `WALE(TRT(ν = 1e-4))`
- `T = Float32`: precision of the simulation
- `backend = CPU()`: KernelAbstractions backend. `MetalBackend()` or `CUDABackend()` also work
- `streaming = TwoGrid()`: streaming scheme. `EsotericPull()` saves memory
- `storage`: the format the distributions are stored in. By default the precision `T` itself (storage
  and computation in the same precision). With `T = Float32`, a 16-bit format halves the memory and the
  memory traffic of the distributions while the computation stays in `Float32`: `Float16` (IEEE half),
  [`FP16S`](@ref) (half precision scaled to the range ±2) or [`FP16C`](@ref) (1 sign, 4 exponent and
  11 mantissa bits; the most accurate of the three). The distributions are stored with the weights
  subtracted, and the 16-bit formats rely on that. Their accuracy depends on the flow
  ([16-bit storage](@ref) lists where they can be used); the density must stay well below 2–3 for
  `FP16S` and `FP16C`. Not available with the adjoint (and so topology and shape optimization),
  `steady_state!`, `DistributedSimulation` and `TwoPhase`
- `force`: body force density. A tuple or vector of length `D` gives a uniform force. An array
  of shape `(dims..., D)`, or a function that takes the indices `(i, j[, k])` and returns a tuple
  of length `D` (or `nothing` for zero), gives a per-node force (e.g. buoyancy or an electric
  force). The force enters through Guo's forcing term as the uniform force does, and `velocity(sim)`
  includes the half-step shift with the force of the node. Change it between steps with
  [`set_force!`](@ref). With open boundaries (`velocity_bc`, `density_bc`) the force must be per node; a
  nonzero uniform one is refused. A per-node force cannot be combined with
  `topology_optimize!`, nor with open boundaries in the adjoint, and it doubles the memory for the force (`2 D` numbers per node, to keep
  `velocity(sim)` consistent across [`set_force!`](@ref))
- `solid`: solid nodes. A `Bool` array, or a function that takes the indices `(i, j[, k])` and returns a `Bool`
- `wall_velocity`: wall velocity of the solid nodes. A function that takes the indices and returns a tuple of
  length `D`. The wall correction uses the reference density 1, so keep the fluid density close to 1 (for a
  fluid of density ρ0 it acts as a wall moving at `U/ρ0`)
- `velocity_bc`: velocity boundary (open boundary). A function that takes the indices and returns a velocity
  tuple on boundary nodes and `nothing` elsewhere. Change the values between steps with
  [`set_velocity_bc!`](@ref)
- `density_bc`: density boundary (open boundary). A function that takes the indices and returns the density on
  boundary nodes and `nothing` elsewhere. The pressure is `p = (ρ - 1) / 3`. Change the values between steps
  with [`set_density_bc!`](@ref)
- `outflow = RegularizedOutflow()`: treatment of the density boundary nodes. [`ExtrapolatedOutflow`](@ref)
  and [`AveragedOutflow`](@ref) raise the stability limit described below, and [`AbsorbingOutflow`](@ref) also lets
  pressure waves leave (`TwoGrid` only; see [`AbstractOutflow`](@ref))
- `sponge`: sponge layer. A function that takes the indices and returns the factor applied to the kinematic
  viscosity at that node (a positive number; `nothing` means 1), or an array of factors. [`sponge_layer`](@ref)
  builds a layer in front of the outflow
- `brinkman`: inverse permeability `α` of the Brinkman porosity model (`0 ≤ α < 2`): a number, an array
  of the grid size, or a function of the indices (`nothing` means 0). Each fluid node gets the drag
  `-α ρ u`; `α` must be 0 on open-boundary nodes. Change it later with [`set_inverse_permeability!`](@ref).
  A uniform number gives a linear friction (as in forced Kolmogorov flow). Can be combined with
  `Smagorinsky` (also in the adjoint), not with `WALE`
- `shape`: shape. An SDF (`Sphere`, `Box` and so on, and their combinations), a triangle mesh
  (`TriangleMesh`), or CAD geometry (the return value of `read_geometry`). The solid nodes are given by
  `solid_mask(shape, grid)`; if `solid` is also given, the union is taken. Meshes are 3D only
- `grid = Grid(dims)`: mapping between the coordinates of `shape` and the nodes
- `interpolated`: whether to use interpolated bounce-back (linear Bouzidi) with the distance to the wall.
  Defaults to `true` when `shape` is given. Curved and inclined walls are then no longer restricted to
  halfway between nodes
- `wall_interpolation = BouzidiInterpolation()`: how interpolated bounce-back uses the distance to the wall.
  [`CentralInterpolation`](@ref) makes these walls independent of the viscosity in lattice units in slow flow with `TRT` (for permeabilities).
  Not available with `openings` and the adjoint
- `openings`: openings of the shape, as pairs `key => VelocityOpening(u)`. Each opening is a set of links:
  the links from a fluid node to a solid node that cross the opening. `key` is the name of a region of
  kind `inlet` or `outlet` of a CAD geometry (a link belongs to the region of the triangle it crosses
  first, as in [`wall_links`](@ref)), or, for any shape, a function that takes the point where the link
  crosses the surface (an `SVector` in the coordinates of `shape`) and returns whether it belongs to the
  opening. The links of an opening are bounce-back links of a wall moving at the given velocity, so the
  opening may be inclined, curved, or only part of a face, and its rim may touch the walls. Requires
  interpolated bounce-back (`shape`, with `interpolated = true`). See [`VelocityOpening`](@ref); scale the
  velocities between steps with [`set_openings!`](@ref)
- `density = 1`: initial density. A number, or a function of the indices
- `velocity`: initial velocity. A function that takes the indices and returns a tuple of length `D`
- `nonequilibrium = true`: whether to set the non-equilibrium part of the distributions from the gradient
  of the initial velocity

The edges of the domain are periodic. Non-periodic boundaries are made with solid nodes. Walls lie halfway
between a solid node and a fluid node.

Right after construction, `density(sim)` and `velocity(sim)` match the given initial fields; after `n`
steps they return the fields at time `n`. With `nonequilibrium = true` (the default), the non-equilibrium
part of the distributions is also set from the gradient of the initial velocity (central differences), so
the initial shear stress is consistent with the initial velocity field. With `false` the simulation starts
from the equilibrium distribution only.

Openings (`openings`) are sets of links instead of layers of nodes, so they need neither a flat face nor
an axis-aligned normal; the rules below are for `velocity_bc` and `density_bc`. An opening must not touch
open-boundary nodes, and cannot be combined with the adjoint or shape optimization.

Open-boundary nodes (`velocity_bc`, `density_bc`) are treated as fluid, and at every step their
distributions are rebuilt to match the given values (regularized boundary condition). Place the
open-boundary nodes on a flat face with fluid on one side only: each node needs exactly one plain fluid
node among its axial neighbours, and that direction is the inward normal. With the inflow and outflow at
opposite ends of the domain, the periodic connection across those ends is cut by the open boundaries.
A body force must be given per node (`force` as an array or a function, also when it is the same everywhere): the
reconstruction then includes the force of each boundary node. A density boundary imposes the
pressure (`AbsorbingOutflow` its mean in time). If the force has a component along its face, give the density the hydrostatic
profile, `∂ρ/∂x = 3 F_x` along the face; a constant density then makes a spurious flow near the boundary. Walls touching an open boundary must be
stationary. Open-boundary nodes do not get the non-equilibrium part of the initial fields.

Open boundaries have a stability limit. When the ratio `U/ν` (lattice Reynolds number) of the flow speed
`U` at the boundary to the kinematic viscosity `ν` is large, a mode attached to the boundary grows and the
simulation diverges. For flow leaving through a density boundary the limit is 7–8 for BGK, 5–6 for
`Regularized` and about 20 for TRT (`Λ = 3/16`). With TRT the velocity boundary on the inflow side also has a
limit, 10–14 at `Λ = 3/16` (it rises as `Λ` is made smaller). A warning is issued when a limit is exceeded,
as far as can be seen at construction. In simulations with a relaxation time close to 1/2, put a layer of
increased viscosity near the open boundaries (`sponge`). The viscosity changes inside the layer, so keep
the region you measure (bodies, control surfaces) outside it. For the density boundary, `outflow =
ExtrapolatedOutflow()` removes the limit as far as measured (no growth up to `U/ν = 45`) without a layer,
at the price of a small change of the flow next to the boundary; it does not change the limit of a
velocity inflow.

To change the values of the open boundaries after construction (a pulsating inflow, a ramp), use
[`set_velocity_bc!`](@ref) and [`set_density_bc!`](@ref); the set of open-boundary nodes stays as built.
To change the wall velocity after construction, use [`set_wall_velocity!`](@ref). Writing to `sim.u`
directly skips the kernel reselection and the open-boundary checks (a simulation with only stationary walls
runs a kernel that does not read the wall velocity).
"""
mutable struct Simulation{D,Q,T<:AbstractFloat,L<:AbstractLattice{D,Q},C<:AbstractCollision,
                          S<:AbstractStreaming,B,
                          AF<:AbstractArray{T},AG<:AbstractArray{UInt8,D},AR<:AbstractArray{T,D},
                          FF<:Union{SVector{D,T},NodeForce{D,T}},O<:Union{Nothing,LinkOpenings},V,
                          OF<:AbstractOutflow,AD<:AbstractArray{T},W<:AbstractWallInterpolation}
    const lattice::L
    const collision::C
    const streaming::S
    ## Force of the next step: `SVector{D,T}` (uniform) or `NodeForce` (per node). `set_force!` writes it
    force::FF
    ## Force used by the last completed step, while `set_force!` has set a new one that no step has used
    ## yet (`force_pending`). `macroscopic!` needs it to subtract the half-step shift of that step.
    ## For a `NodeForce`, `set_force!` swaps the two buffers instead of copying.
    last_force::FF
    force_pending::Bool
    const backend::B
    ## The distributions: an array of `T`, or a `StoredArray` with 16-bit storage (`storage`, storage.jl)
    f::AD
    ## Write target of `TwoGrid`. Unused by `EsotericPull`, so of length 0
    ftmp::AD
    const flags::AG
    const ρ::AR
    const u::AF
    ## Wall distances (for interpolated bounce-back). `qw[I, q]` is the distance from `I` to the wall,
    ## divided by the link length, when the upstream node in direction `q` is solid. Length 0 when unused
    const qw::AF
    ## The openings (`openings`) per link, a `LinkOpenings` with arrays of the shape of `qw`; `nothing`
    ## when there are none. Replaced (with the same arrays) by `set_openings!`, which changes its scale
    openings::O
    ## Whether there are moving walls. Set from the wall velocity; selects the kernel variant (kernels.jl).
    ## Changed by `set_wall_velocity!`.
    moving_walls::Bool
    ## Whether there are open-boundary nodes. If so, the general kernel is used
    const open_boundaries::Bool
    ## The open-boundary nodes and their base values, for `set_velocity_bc!` and `set_density_bc!`
    ## (`OpenValues`, open_values.jl); `nothing` when this Simulation has no open-boundary node
    const open_values::V
    ## Treatment of the density boundary nodes (`outflow`, outflow.jl)
    const outflow::OF
    ## Nodes that the branch-free kernel cannot update (`_boundary_nodes`): first the `nopen` open-boundary
    ## nodes, then the other nodes next to a wall. Empty except on the CPU with `TwoGrid`. `nfluid` is the number of
    ## nodes that are not solid
    const boundary_nodes::Vector{CartesianIndex{D}}
    const nopen::Int
    const nfluid::Int
    ## How the wall distances are used (`wall_interpolation`)
    const wall_interpolation::W
    nsteps::Int
end

_at(x::Number, I) = x
_at(x::AbstractArray, I) = x[I]
_at(x, I) = x(Tuple(I)...)

function Simulation(lattice::AbstractLattice{D,Q}, dims; collision::AbstractCollision,
                    T::Type{<:AbstractFloat} = Float32, backend = CPU(),
                    streaming::AbstractStreaming = TwoGrid(),
                    force = ntuple(_ -> 0, Val(D)), solid = nothing, wall_velocity = nothing,
                    density = 1, velocity = nothing, nonequilibrium::Bool = true,
                    velocity_bc = nothing, density_bc = nothing, sponge = nothing,
                    brinkman = nothing, shape = nothing, grid = nothing,
                    interpolated::Bool = shape !== nothing,
                    wall_interpolation::AbstractWallInterpolation = BouzidiInterpolation(), openings = nothing,
                    outflow::AbstractOutflow = RegularizedOutflow(), storage = nothing) where {D,Q}
    return build_simulation(lattice, dims, nothing; collision, T, backend, streaming, force, solid,
                            wall_velocity, density, velocity, nonequilibrium, velocity_bc, density_bc,
                            sponge, brinkman, shape, grid, interpolated, wall_interpolation, openings, outflow, storage)
end

# The body of `Simulation`. `owned` is the range of nodes where the open-boundary layout is checked
# (`nothing` means all nodes). The distributed run (distributed.jl) passes only its own interior nodes of
# the local window: the neighbours of halo nodes wrap around to the other side of the window, and a check
# there would fail wrongly. The layout at a halo node is checked by the rank that owns it as interior.
function build_simulation(lattice::AbstractLattice{D,Q}, dims, owned; collision::AbstractCollision,
                          T::Type{<:AbstractFloat} = Float32, backend = CPU(),
                          streaming::AbstractStreaming = TwoGrid(),
                          force = ntuple(_ -> 0, Val(D)), solid = nothing, wall_velocity = nothing,
                          density = 1, velocity = nothing, nonequilibrium::Bool = true,
                          velocity_bc = nothing, density_bc = nothing, sponge = nothing,
                          brinkman = nothing, shape = nothing, grid = nothing,
                          interpolated::Bool = shape !== nothing,
                          wall_interpolation::AbstractWallInterpolation = BouzidiInterpolation(), openings = nothing,
                          outflow::AbstractOutflow = RegularizedOutflow(), storage = nothing) where {D,Q}
    length(dims) == D || throw(ArgumentError("the length of dims must equal the lattice dimension $D"))
    S = _check_storage(T, storage)
    check_collision(collision, lattice)
    _check_outflow(outflow, streaming)
    sz = ntuple(d -> Int(dims[d]), Val(D))
    outflow = _working_outflow(outflow, T, sz)
    Fh = _host_force(T, force, sz)

    ## Solid nodes from the shape (SDF). If `solid` is also given, take the union
    usersolid = nothing
    if shape === nothing
        interpolated && throw(ArgumentError("interpolated = true requires shape"))
        grid === nothing || throw(ArgumentError("grid must be given together with shape"))
    else
        grid = grid === nothing ? Grid(sz) : grid
        _isgrid(grid, Val(D)) && size(grid) == sz ||
            throw(ArgumentError("the number of nodes of grid $(size(grid)) does not match dims $sz"))
        shape isa AbstractShape && !(shape isa AbstractShape{D}) &&
            throw(ArgumentError("the dimension of shape does not match the lattice dimension $D"))
        shape isa AbstractShape || D == 3 ||
            throw(ArgumentError("mesh shapes can only be used with a 3D lattice"))
        inshape = _shape_mask(shape, grid)
        ## Walls given by `solid` are treated as halfway walls, even where they overlap the shape
        usersolid = solid === nothing ? nothing : [Bool(_at(solid, I)) for I in CartesianIndices(sz)]
        solid = usersolid === nothing ? inshape : inshape .| usersolid
    end
    solid isa AbstractArray && size(solid) != sz &&
        throw(ArgumentError("the size of solid $(size(solid)) does not match dims $sz"))

    ## Initial fields are built on the host, then sent to the backend
    flags = fill(FLUID, sz)
    ρ = Array{T}(undef, sz)
    u = zeros(T, sz..., D)
    f = Array{T}(undef, sz..., Q)
    moving_walls = false
    for I in CartesianIndices(sz)
        issolid = solid !== nothing && _at(solid, I)
        ub = issolid || velocity_bc === nothing ? nothing : velocity_bc(Tuple(I)...)
        ρb = issolid || density_bc === nothing ? nothing : density_bc(Tuple(I)...)
        ub === nothing || ρb === nothing ||
            throw(ArgumentError("node $(Tuple(I)) is given both velocity_bc and density_bc"))
        ## Set only the open-boundary kind now; normals are found once the kinds of all nodes are known
        ub === nothing || (flags[I] = VELOCITY_BC)
        ρb === nothing || (flags[I] = DENSITY_BC)
        ρ[I] = issolid ? one(T) : T(ρb === nothing ? _at(density, I) : ρb)
        v = if issolid
            wall_velocity === nothing ? nothing : wall_velocity(Tuple(I)...)
        elseif ub !== nothing
            ub
        else
            velocity === nothing ? nothing : velocity(Tuple(I)...)
        end
        vI = v === nothing ? zero(SVector{D,T}) : SVector{D,T}(v)
        u[I, :] .= vI
        if issolid
            flags[I] = SOLID
            moving_walls |= !iszero(vI)
            f[I, :] .= zero(T)
        else
            ## Distributions are stored with the weights subtracted (collision.jl). The deviation is taken in
            ## the given type, then rounded.
            f[I, :] .= equilibrium(T((ρb === nothing ? _at(density, I) : ρb) - 1), vI, lattice)
        end
    end
    distributed = owned !== nothing
    owned = owned === nothing ? CartesianIndices(sz) : owned
    open_boundaries = _set_normals!(flags, lattice, owned)
    if open_boundaries
        ## A uniform force is refused (a per-node force is supported)
        _check_open_force(Fh)
        _check_open_neighbors(flags, u, lattice, owned)
    end

    if !(wall_interpolation isa BouzidiInterpolation)
        interpolated || throw(ArgumentError(
            "wall_interpolation requires interpolated bounce-back (shape, with interpolated = true)"))
        openings === nothing || throw(ArgumentError(
            "openings are only available with the default wall_interpolation = BouzidiInterpolation()"))
    end
    ## With openings, the crossings found for the wall distances are kept, unrounded, to classify the links
    hits = Dict{Tuple{CartesianIndex{D},Int},Float64}()
    qw = if interpolated
        moving_walls && throw(ArgumentError("interpolated bounce-back (shape) cannot be combined with moving walls"))
        streaming isa TwoGrid || throw(ArgumentError(
            "interpolated bounce-back (shape) is only available with streaming = TwoGrid()"))
        _wall_distances(T, shape, grid, flags, usersolid, lattice; hits = openings === nothing ? nothing : hits)
    else
        Array{T}(undef, ntuple(_ -> 0, Val(D + 1)))
    end
    oph = if openings === nothing
        nothing
    else
        interpolated || throw(ArgumentError(
            "openings require interpolated bounce-back (shape, with interpolated = true)"))
        _link_openings(T, openings, shape, grid, flags, usersolid, hits, lattice)
    end

    op = with_precision(T, collision)
    ## A relaxation rate valid in the precision of the user's arguments may round to 0 or 2 in `T`
    _check_working_precision(op)
    scale = _viscosity_scale(T, sponge, sz)
    ## `owned === nothing` until here unless built by `DistributedSimulation`, which supports only the default
    ## outflow treatment
    open_boundaries && _check_open_stability(flags, u, lattice, op, scale, owned; treatment = outflow,
                                             suggest_extrapolation = outflow isa RegularizedOutflow &&
                                                                     streaming isa TwoGrid && !distributed)
    if scale !== nothing
        applicable(scale_viscosity, op, one(T)) || throw(ArgumentError(
            "the collision operator $(nameof(typeof(op))) does not support a sponge layer (sponge)"))
        ## The relaxation rates are monotonic in the factor, so the extreme factors give the extreme rates
        foreach(s -> _check_working_precision(scale_viscosity(op, s)), extrema(scale))
        op = LocalViscosity(op, scale)
    end
    α = _brinkman_field(T, brinkman, flags)
    ## Smagorinsky computes its eddy viscosity inside the node collision, from the velocity and force that
    ## `BrinkmanNode` has already corrected, so the two compose. WALE is refused: it reads the velocity
    ## array of the simulation (the velocity before the Brinkman correction), and the binding of its
    ## arrays (`attach_fields`, `before_step!`) does not look inside `Brinkman`.
    α === nothing || !(turbulence_model(op) isa WALE) || throw(ArgumentError(
        "brinkman cannot be combined with WALE (Smagorinsky can)"))
    α === nothing || (op = Brinkman(op, α))
    _to_postcollision!(f, u, flags, lattice, op, Fh, nonequilibrium && velocity !== nothing)
    _check_storage_range(f, S)
    return _simulation(lattice, op, streaming, Fh, backend, f, flags, ρ, u, qw, oph, moving_walls,
                       open_boundaries, outflow, wall_interpolation, S)
end

# A uniform force: a tuple, an `SVector` or a vector (a per-node force array has `D + 1` dimensions)
_isuniform(force) = force isa Union{Tuple,AbstractVector}

# The force on the host: `SVector{D,T}` for a uniform force, `NodeForce` holding an `Array{T}` of shape
# `(sz..., D)` for an array or a function of the indices. Values at solid nodes are kept but never used.
function _host_force(::Type{T}, force, sz::NTuple{D,Int}) where {T,D}
    if _isuniform(force)
        length(force) == D || throw(ArgumentError(
            "a uniform force must have length $D (the lattice dimension), got $(length(force))"))
        return SVector{D,T}(force)
    end
    force isa Number && throw(ArgumentError(
        "force must be a tuple of length $D, an array of size $((sz..., D)), or a function of the indices"))
    F = if force isa AbstractArray
        size(force) == (sz..., D) || throw(ArgumentError(
            "the force array must have size $((sz..., D)) (dims..., D), got $(size(force))"))
        Array{T}(Array(force))
    else
        A = Array{T}(undef, sz..., D)
        for I in CartesianIndices(sz)
            v = force(Tuple(I)...)
            v === nothing || length(v) == D || throw(ArgumentError(
                "the force function must return a tuple of length $D or nothing: got $v at node $(Tuple(I))"))
            vI = v === nothing ? zero(SVector{D,T}) : SVector{D,T}(Tuple(v))
            for d in 1:D
                A[I, d] = vI[d]
            end
        end
        A
    end
    all(isfinite, F) || throw(ArgumentError("the force must be finite"))
    return NodeForce{D,T}(F)
end

# The reconstruction of the open boundaries includes a per-node force (`open_boundary` in kernels.jl). The path of a
# uniform force has none, so that simulations without a force compute nothing for it, and a uniform force must be zero.
_check_open_force(F::SVector) = iszero(F) || throw(ArgumentError(
    "open boundaries (velocity_bc, density_bc) cannot be combined with a body force (force) given as a tuple; " *
    "give it per node when building the Simulation, as an array of shape (dims..., D) or a function of the indices"))
_check_open_force(::NodeForce) = nothing

# Types accepted for `grid` (the grid of a window of the distributed run is added in distributed.jl), and the
# solid nodes of a shape
_isgrid(::Grid{D}, ::Val{D}) where {D} = true
_isgrid(grid, ::Val) = false
_shape_mask(shape, grid::Grid) = solid_mask(shape, grid)

# Wall distances for interpolated bounce-back. For each fluid node whose upstream node in direction `q` is
# solid, find the distance travelled backwards to the surface of the shape. Links where no surface is found
# (walls given by `solid`, links crossing the periodic edge of the domain) get 1/2, i.e. halfway
# bounce-back. If the node at the end of the link is also a wall given by `solid`, take the nearer wall.
# If `hits` is a `Dict`, the distance of every link that crosses the surface is also stored there, in double
# precision and before the comparison with the walls of `solid` (used to classify the links of openings).
function _wall_distances(::Type{T}, shape, grid, flags::Array{UInt8,D}, usersolid,
                         lattice::AbstractLattice{D,Q}; hits = nothing) where {T,D,Q}
    c = velocities(lattice)
    sz = size(flags)
    qw = fill(T(0.5), sz..., Q)
    distance = _link_caster(shape, grid, flags .== SOLID)
    for I in CartesianIndices(flags)
        flags[I] == SOLID && continue
        x = position(grid, I)
        for q in 2:Q
            J = upstream(I, c[q], sz)
            flags[J] == SOLID || continue
            ## Links with no intersection on the mesh keep the halfway wall (0.5)
            d = distance(I, x, -c[q])
            d <= 1 || continue
            hits === nothing || (hits[(I, q)] = Float64(d))
            qw[I, q] = usersolid !== nothing && usersolid[J] ? T(min(d, 0.5)) : T(d)
        end
    end
    return qw
end

# Write the inward normals of the open-boundary nodes. Return `true` if there is any open-boundary node.
# The normal is the axial direction whose neighbour is a plain fluid node; it is undetermined unless there is
# exactly one. At nodes outside `owned` (the halo of the distributed run), an undetermined normal is not an
# error: some axial direction is stored instead (so the kernel never reads an out-of-range index; the results
# at halo nodes are not used).
function _set_normals!(flags::Array{UInt8,D}, lattice::AbstractLattice{D,Q},
                       owned::CartesianIndices{D} = CartesianIndices(flags)) where {D,Q}
    c = velocities(lattice)
    sz = size(flags)
    found = false
    for I in CartesianIndices(flags)
        kind = flags[I]
        (kind == VELOCITY_BC || kind == DENSITY_BC) || continue
        found = true
        ## The neighbour I + c[q] is upstream(I, -c[q]); the edges of the domain wrap around periodically
        inward = [q for q in 2:Q if sum(abs, c[q]) == 1 && flags[upstream(I, -c[q], sz)] == FLUID]
        if length(inward) != 1
            I in owned && throw(ArgumentError(
                "cannot determine the normal of open-boundary node $(Tuple(I)): it has " *
                "$(length(inward)) fluid nodes among its axial neighbours (it needs exactly one)"))
            inward = [findfirst(q -> sum(abs, c[q]) == 1, 2:Q) + 1]
        end
        flags[I] = open_flag(kind, inward[1])
    end
    return found
end

# Check the layout around the open-boundary nodes.
# - If an outward neighbour (a direction with a component opposite to the normal) is plain fluid, that fluid
#   node reads the open-boundary distributions across the periodic edge of the domain.
# - If a neighbouring wall moves, meaningless distributions from outside the domain enter the density used
#   for the wall correction.
# Nodes outside `owned` (the halo of the distributed run) are not checked.
function _check_open_neighbors(flags::Array{UInt8,D}, u, lattice::AbstractLattice{D,Q},
                               owned::CartesianIndices{D} = CartesianIndices(flags)) where {D,Q}
    c = velocities(lattice)
    sz = size(flags)
    for I in owned
        t = flags[I]
        (t == FLUID || t == SOLID) && continue
        n = c[node_normal(t)]
        for q in 2:Q
            J = upstream(I, -c[q], sz)
            if sdot(c[q], n) < 0 && flags[J] == FLUID
                throw(ArgumentError("the node $(Tuple(J)) outside open-boundary node $(Tuple(I)) is fluid; " *
                                    "the open-boundary face must have fluid on one side only"))
            end
            if flags[J] == SOLID && !iszero(view(u, J, :))
                throw(ArgumentError("open-boundary node $(Tuple(I)) touches a moving wall $(Tuple(J)); " *
                                    "walls touching an open boundary must be stationary"))
            end
        end
    end
    return nothing
end

# Rough stability limits of the open boundaries (regularized boundary condition). When the ratio of the flow
# speed `U` at the boundary to the kinematic viscosity `ν` (lattice Reynolds number `U/ν`) exceeds this, a
# mode attached to the boundary (alternating in sign from node to node along the boundary) grows and the
# simulation diverges. The values come from growth rates measured on a uniform flow with a small
# perturbation, and hardly depend on the relaxation time (scripts/14_open_boundary_stability.jl). `inflow`
# is for flow entering through a velocity boundary, `outflow` for flow leaving through a density boundary.
# Operators that were not measured get no limit.
# The functions below return thresholds for the warning, set at or slightly below the lower end of the
# measured range (on the safe side). For TRT the inflow limit is `6 / Λ^(1/4)` (9.1 at Λ = 3/16, 11.2 at
# 1/12, 13.3 at 1/24); the outflow limit is 18 for Λ ≥ 3/16 and, for smaller Λ, 7 as for BGK.
#
# Measured U/ν at which growth starts:
#
# | Operator               | inflow          | outflow |
# |------------------------|-----------------|---------|
# | BGK                    | stable up to 30 | 7–8     |
# | Regularized            | stable up to 30 | 5–6     |
# | RecursiveRegularized   | stable up to 30 | 6–7     |
# | TRT (Λ = 3/16)         | 10–14           | 18–22   |
# | TRT (Λ = 1/12)         | 10–15           | 9–10    |
# | TRT (Λ = 1/24)         | 14–18           | 8–10    |
open_boundary_limits(::AbstractCollision) = (inflow = Inf, outflow = Inf)
open_boundary_limits(::BGK) = (inflow = Inf, outflow = 7.0)
open_boundary_limits(::Regularized) = (inflow = Inf, outflow = 5.0)
open_boundary_limits(::RecursiveRegularized) = (inflow = Inf, outflow = 6.0)
function open_boundary_limits(op::TRT)
    Λ = (1 / op.ωp - 1 / 2) * (1 / op.ωm - 1 / 2)
    return (inflow = 6 / sqrt(sqrt(Λ)), outflow = Λ >= 0.18 ? 18.0 : 7.0)
end

# The limits with a treatment `outflow` of the density boundary nodes (outflow.jl). The inflow limit does not
# depend on it. The outflow limits are the largest U/ν without growth in a uniform flow at τ = 0.506, 0.512
# and 0.524 (scripts/60_outflow_stabilization.jl), measured up to U/ν = 45 (and U ≤ 0.13):
#
# (`AbsorbingOutflow` gave the values of the column `AveragedOutflow` in the same measurement, issue #220.)
#
# | Operator               | AveragedOutflow | ExtrapolatedOutflow |
# |------------------------|-----------------|---------------------|
# | BGK                    | 15 (grows at 22) | 45 (no growth)     |
# | Regularized            | 10 (grows at 15) | 45 (no growth)     |
# | RecursiveRegularized   | 45 (no growth)   | 45 (no growth)     |
# | TRT (Λ = 3/16)         | 30 (grows at 45) | 45 (no growth)     |
# | TRT (Λ = 1/24)         | 15              | 15                  |
#
# With TRT at Λ = 1/24 and U/ν = 22 a mode grew next to the layer put behind the inflow in the
# measurement, not at the outflow; the limit is kept at the last value measured without growth.
open_boundary_limits(op::AbstractCollision, ::RegularizedOutflow) = open_boundary_limits(op)
function open_boundary_limits(op::AbstractCollision, outflow::AbstractOutflow)
    limits = open_boundary_limits(op)
    return (inflow = limits.inflow, outflow = isfinite(limits.outflow) ? outflow_limit(op, outflow) : Inf)
end
outflow_limit(op::AbstractCollision, ::AbstractOutflow) = Inf
outflow_limit(op::BGK, ::Union{AveragedOutflow,AbsorbingOutflow}) = 15.0
outflow_limit(op::Regularized, ::Union{AveragedOutflow,AbsorbingOutflow}) = 10.0
outflow_limit(op::RecursiveRegularized, ::Union{AveragedOutflow,AbsorbingOutflow}) = 45.0
outflow_limit(op::Union{BGK,Regularized,RecursiveRegularized}, ::ExtrapolatedOutflow) = 45.0
function outflow_limit(op::TRT, outflow::Union{AveragedOutflow,AbsorbingOutflow,ExtrapolatedOutflow})
    Λ = (1 / op.ωp - 1 / 2) * (1 / op.ωm - 1 / 2)
    return Λ >= 0.18 ? (outflow isa ExtrapolatedOutflow ? 45.0 : 30.0) : 15.0
end

# Compare the lattice Reynolds number of the open boundaries with the limits, as far as can be seen at
# construction, and warn if a limit is exceeded.
# - Velocity boundary: if the velocity given at the node points inward (positive dot product with the
#   normal), use its magnitude. Flow leaving through a velocity boundary is not checked.
# - Density boundary: neither the direction nor the magnitude of the flow is known before running, so the
#   largest velocity given at open-boundary nodes (velocity-boundary values and initial velocities at
#   density-boundary nodes) is applied to every density-boundary node. This overestimates for density
#   boundaries with inflow or with slow flow.
# `scale` is the viscosity factor of the sponge layer (`nothing` if none). Nodes outside `owned` (the halo of
# the distributed run) are not looked at.
function _check_open_stability(flags::Array{UInt8,D}, u::Array{T}, lattice::AbstractLattice{D},
                               op::AbstractCollision, scale,
                               owned::CartesianIndices{D} = CartesianIndices(flags);
                               treatment::AbstractOutflow = RegularizedOutflow(),
                               suggest_extrapolation::Bool = false) where {D,T}
    limits = open_boundary_limits(op, treatment)
    ## Check nothing for operators without limits (this also passes operators without `viscosity`)
    isfinite(limits.inflow) || isfinite(limits.outflow) || return nothing
    ν = viscosity(op)
    c = velocities(lattice)
    speed(I) = sqrt(sum(abs2, view(u, I, :)))
    at(I) = scale === nothing ? one(T) : scale[I]
    isopen(t) = t != FLUID && t != SOLID
    umax = maximum(I -> isopen(flags[I]) ? speed(I) : zero(T), owned; init = zero(T))
    inflow, outflow = zero(T), zero(T)
    for I in owned
        t = flags[I]
        isopen(t) || continue
        if node_kind(t) == VELOCITY_BC
            inward = sdot(c[node_normal(t)], node_velocity(u, I, T)) > 0
            inward && (inflow = max(inflow, speed(I) / (ν * at(I))))
        else
            outflow = max(outflow, umax / (ν * at(I)))
        end
    end
    if inflow > limits.inflow
        @warn "the lattice Reynolds number |u|/ν at the velocity boundary (velocity_bc) is large, and the inflow " *
              "may diverge. Increase the viscosity near the boundary (sponge) or make Λ of TRT smaller." inflow limit =
            limits.inflow
    end
    if outflow > limits.outflow
        ## `ExtrapolatedOutflow` is suggested only where it can be used (see `build_simulation`)
        hint = suggest_extrapolation ? ", or use outflow = ExtrapolatedOutflow()." : "."
        @warn "the lattice Reynolds number |u|/ν at the density boundary (density_bc) is large, and the outflow " *
              "may diverge. Increase the viscosity in front of the outflow (sponge = sponge_layer(...))" * hint outflow limit =
            limits.outflow
    end
    return nothing
end

# Velocity gradient `g[a] = ∂u/∂x_a` at node `I` by central differences. The edges of the domain wrap around
# periodically. Directions where the difference reaches a solid node are set to zero (the wall is offset by
# half a lattice spacing, so the difference would not fit).
function _velocity_gradient(u::Array{T}, flags::Array{UInt8,D}, I::CartesianIndex{D}) where {T,D}
    sz = size(flags)
    return ntuple(Val(D)) do a
        @inline
        e = SVector{D,Int}(ntuple(d -> Int(d == a), Val(D)))
        Ip, Im = upstream(I, -e, sz), upstream(I, e, sz)
        if flags[Ip] != SOLID && flags[Im] != SOLID
            (node_velocity(u, Ip, T) - node_velocity(u, Im, T)) / 2
        else
            zero(SVector{D,T})
        end
    end
end

# Turn `f`, filled with the equilibrium distribution, into the stored form (the post-collision
# distribution at time 0).
#
# - Collision increases the momentum by `F`. Add a first-order term so that the post-collision momentum is
#   `ρu + F/2`. Then `velocity(sim)` returns the given velocity right after construction (`macroscopic!` in
#   kernels.jl).
# - With `nonequilibrium`, add the first-order non-equilibrium part of the Chapman-Enskog expansion
#   `f¹_q = -3 τ w_q ρ (c_q c_q - I/3) : ∇u` after collision, `(1 - ω) f¹_q`.
#   In terms of stress, the projection of `(1 - ω) Π¹` with `Π¹ = -(τ ρ / 3) (∇u + ∇uᵀ)`.
# - If the collision operator has third- or higher-order components (`RecursiveRegularized`), add them as
#   well (`initial_higher`), so that a uniform flow gives a distribution that collision does not change.
# - Open-boundary nodes get only the first-order term of a per-node force.
function _to_postcollision!(f::Array{T}, u::Array{T}, flags::Array{UInt8,D},
                            lattice::AbstractLattice{D,Q}, op, F::Union{SVector{D,T},NodeForce{D,T}},
                            nonequilibrium::Bool) where {T,D,Q}
    c, w = velocities(lattice), weights(lattice, T)
    for I in CartesianIndices(flags)
        if flags[I] != FLUID
            flags[I] != SOLID && F isa NodeForce || continue
            FI = node_force(F, I)
            for q in 1:Q
                f[I, q] += w[q] * (3 * sdot(c[q], FI) / 2)
            end
            continue
        end
        ## In a sponge layer the relaxation rate differs from node to node
        opI = local_collision(op, I)
        ω = shear_relaxation(opI)
        ρI = node_density(f, I, Val(Q))
        g = nonequilibrium ? _velocity_gradient(u, flags, I) : ntuple(_ -> zero(SVector{D,T}), Val(D))
        divu = sum(ntuple(a -> g[a][a], Val(D)))
        ## Post-collision stress (as a tuple of rows). `g[a][b] = ∂u_b/∂x_a`
        Πo = ntuple(a -> SVector{D,T}(ntuple(b -> -(1 - ω) / ω * ρI / 3 * (g[a][b] + g[b][a]), Val(D))),
                    Val(D))
        high = initial_higher(opI, lattice, ρI, Πo, node_velocity(u, I, T))
        ## At porous-medium nodes, use the force including the drag (porosity.jl)
        FI = local_force(opI, node_force(F, I), ρI, node_velocity(u, I, T))
        for q in 1:Q
            cgc = sum(ntuple(a -> c[q][a] * sdot(c[q], g[a]), Val(D)))
            f[I, q] += w[q] * (3 * sdot(c[q], FI) / 2 - (1 - ω) / ω * 3 * ρI * (cgc - divu / 3)) + high[q]
        end
    end
    return f
end

# Function barrier: from here on, the types are concrete.
function _simulation(lattice::L, collision::C, streaming::S, forceh, backend::B,
                     fh::Array{T}, flagsh::Array{UInt8,D}, ρh::Array{T,D},
                     uh::Array{T}, qwh::Array{T}, oph, moving_walls::Bool,
                     open_boundaries::Bool, outflow::AbstractOutflow,
                     wall_interpolation::AbstractWallInterpolation,
                     ::Type{F}) where {D,Q,T,L<:AbstractLattice{D,Q},C,S,B,F}
    collision = _to_backend(backend, collision)
    flags = KA.allocate(backend, UInt8, size(flagsh))
    ## On backends that run in host memory (CPU), the distribution array may get padding. `F` is the
    ## storage format of the distributions (`T` itself unless 16-bit storage was asked for, storage.jl)
    s = F === T ? sizeof(T) : sizeof(storage_eltype(F))
    pad = flags isa Array ? _storage_padding(lattice, size(flagsh), s) : ntuple(_ -> 0, Val(D))
    fh = _padded(_layout(streaming, fh, lattice), pad)
    f = _allocate_distributions(backend, T, F, size(fh))
    ftmp = _allocate_distributions(backend, T, F, _scratch_size(streaming, size(fh)))
    ρ = KA.allocate(backend, T, size(ρh))
    u = KA.allocate(backend, T, size(uh))
    copyto!(f, fh)
    length(ftmp) == length(fh) && copyto!(ftmp, fh)
    copyto!(flags, flagsh)
    copyto!(ρ, ρh)
    copyto!(u, uh)
    qw = KA.allocate(backend, T, size(qwh))
    isempty(qwh) || copyto!(qw, qwh)
    openings = _openings_to_backend(backend, oph)
    ## Give the arrays to operators that read the velocity array (WALE). A no-op for other operators (turbulence.jl)
    collision = attach_fields(collision, flags, u)
    force, last_force = _force_to_backend(backend, forceh), _force_to_backend(backend, forceh)
    ov = open_boundaries ? OpenValues(backend, flagsh, ρh, uh) : nothing
    return Simulation{D,Q,T,L,typeof(collision),S,B,typeof(u),typeof(flags),typeof(ρ),typeof(force),
                      typeof(openings),typeof(ov),typeof(outflow),typeof(f),typeof(wall_interpolation)}(
        lattice, collision, streaming, force, last_force, false, backend, f, ftmp, flags, ρ, u, qw, openings,
        moving_walls, open_boundaries, ov, outflow, _boundary_nodes(backend, streaming, flagsh, lattice)...,
        count(!=(SOLID), flagsh), wall_interpolation, 0)
end

_openings_to_backend(backend, ::Nothing) = nothing
function _openings_to_backend(backend, o::LinkOpenings{P}) where {P}
    value = KA.allocate(backend, eltype(o.value), size(o.value))
    kind = KA.allocate(backend, UInt8, size(o.kind))
    copyto!(value, o.value)
    copyto!(kind, o.kind)
    return LinkOpenings{P}(value, kind, o.scale)
end

_force_to_backend(backend, F::SVector) = F
function _force_to_backend(backend, F::NodeForce{D,T}) where {D,T}
    A = KA.allocate(backend, T, size(F.F))
    copyto!(A, F.F)
    return NodeForce{D,T}(A)
end

# The force of the last completed step (what `macroscopic!` must subtract half of)
@inline _macroscopic_force(sim::Simulation) = sim.force_pending ? sim.last_force : sim.force

# The outflow treatment for the next step. Some treatments read the velocity of the last step, so they need the force of that
# step besides the one of the next (`ForcedOutflow`, outflow.jl). Call it before `_before_kernel!`, which makes the
# pending force the applied one.
@inline _step_outflow(sim::Simulation) = _with_last_force(sim.outflow, _macroscopic_force(sim))
@inline _step_walls(walls, outflow) = walls
@inline _step_walls(::OpenBoundaries, outflow) = OpenBoundaries(outflow)

# Called before each kernel launch of `step!`: the hook of the collision operator (WALE recomputes the
# velocity with the force of the last step), then the pending force (if any) becomes the applied one.
@inline function _before_kernel!(sim::Simulation, step::Int)
    before_step!(sim, step)
    sim.force_pending = false
    return nothing
end

# Send the arrays held by the collision operator (the factors of the sponge layer) to the backend
_to_backend(backend, op::AbstractCollision) = op
function _to_backend(backend, lv::LocalViscosity)
    scale = KA.allocate(backend, eltype(lv.scale), size(lv.scale))
    copyto!(scale, lv.scale)
    return LocalViscosity(lv.op, scale)
end

Base.size(sim::Simulation) = size(sim.flags)
Base.eltype(::Simulation{D,Q,T}) where {D,Q,T} = T

function Base.show(io::IO, sim::Simulation{D,Q,T}) where {D,Q,T}
    print(io, "Simulation(", nameof(typeof(sim.lattice)), ", ", join(size(sim), "×"), ", ", T,
          sim.f isa StoredArray ? " (stored as $(storage_format(sim)))" : "", ", ", nameof(typeof(base_collision(sim.collision))),
          has_sponge(sim.collision) ? " + sponge" : "",
          sim.collision isa Brinkman ? " + brinkman" : "", sim.force isa NodeForce ? " + force field" : "",
          sim.openings === nothing ? "" : " + openings",
          sim.wall_interpolation isa BouzidiInterpolation ? "" : " + $(nameof(typeof(sim.wall_interpolation)))",
          ", ", nameof(typeof(sim.backend)),
          ", ", sim.nsteps, " steps)")
end

"""
    step!(sim, n = 1)

Advance `n` steps.

`step!` is a method of `CommonSolve.step!`, the function that DifferentialEquations.jl (SciMLBase) also
exports, so loading both packages does not make `step!` ambiguous.
"""
function step!(sim::Simulation, n::Integer = 1)
    n >= 0 || throw(ArgumentError("the number of steps must be non-negative: $n"))
    _step_gather!(sim, _branch_gather(sim.backend), Int(n))
    return sim
end

# How `pull` reads the bounce-back value of the walls (`StaticWalls{B}`, `MovingWalls{B}`, kernels.jl): on GPUs
# only when it is used (a branch, which saves up to `Q` reads per node), on the CPU always, selecting
# without a branch so that the node loop is vectorized. Both give the same values (issue #121). Chosen by the
# type of the backend; tests and scripts/61_gpu_tuning.jl call `_step_gather!` with either form directly.
_branch_gather(::KA.CPU) = Val(false)
_branch_gather(::KA.Backend) = Val(true)

function _step_gather!(sim::Simulation, ::Val{B}, n::Int) where {B}
    if _use_two_passes(sim)
        _step_two_passes!(sim, n)
    else
        _step_one_pass!(sim, Val(B), n)
    end
    return sim
end

function _step_one_pass!(sim::Simulation, ::Val{B}, n::Int) where {B}
    ## The wall treatment is chosen by type. Branching here makes the types concrete from here on.
    if sim.openings !== nothing
        _step!(sim, InterpolatedOpenings(), n)
    elseif !isempty(sim.qw)
        _step!(sim, InterpolatedWalls(), n)
    elseif sim.open_boundaries
        _step!(sim, OpenBoundaries(sim.outflow), n)
    elseif sim.moving_walls
        _step!(sim, MovingWalls{B}(), n)
    else
        _step!(sim, StaticWalls{B}(), n)
    end
    return sim
end

"""
    set_wall_velocity!(sim, wall_velocity)

Reset the wall velocity of the solid nodes. As at construction, `wall_velocity` is a function that takes
the indices and returns a tuple of length `D` (or `nothing` for a stationary wall). It is called for every
solid node.

Called between steps, it handles time-dependent walls (an oscillating plate, an accelerating lid, and so
on). Stationary walls can be set in motion, and moving walls can be stopped.

```julia
for n in 1:1000
    ## This step goes from time n-1 to n, so give the velocity at the midpoint
    set_wall_velocity!(sim, (i, j) -> j == ny ? (U * sin(ω * (n - 0.5)), 0) : nothing)
    step!(sim)
end
```

Constraints:
- Walls with interpolated bounce-back (`shape`) cannot be moved.
- Walls touching an open boundary must be stationary.
- The velocity array is built on the host and transferred, so on a GPU every call includes a transfer.
"""
function set_wall_velocity!(sim::Simulation, wall_velocity)
    u, moving = _wall_velocity_field(sim, wall_velocity, CartesianIndices(size(sim)))
    copyto!(sim.u, u)
    sim.moving_walls = moving
    return sim
end

"""
    set_force!(sim, force)

Replace the body force used from the next step on. Call it between steps.

- A `Simulation` built with a uniform force (a tuple, the default) takes a tuple or vector of
  length `D`.
- A `Simulation` built with a per-node force (`force` given as an array of shape `(dims..., D)`
  or as a function of the indices) takes an array of that shape, a function of the indices
  (returning a tuple of length `D` or `nothing`), or a tuple (the same force on every node).
  An array of the same type as the simulation's own arrays (on a GPU, the device array type,
  e.g. `similar(sim.u)`) is copied on the device without a transfer through the host and without
  checking its values. Any other array or a function is evaluated on the host, checked to be
  finite and copied to the backend.

The kind of force (uniform or per node) is fixed when the `Simulation` is built.

`velocity(sim)` and `density(sim)` keep returning the state of the current time after
`set_force!`: the half-step shift of the velocity uses the force of the step that produced the
current state until the next `step!`.

```julia
## Boussinesq buoyancy from a coupled ScalarField (temperature θ), updated every step
F = zeros(Float32, size(sim)..., 2)
for n in 1:nsteps
    F[:, :, 2] .= gβ .* (scalar(field) .- θ0)
    set_force!(sim, F)
    step!(sim)
    step!(field, sim)
end
```
"""
function set_force!(sim::Simulation{D,Q,T}, force) where {D,Q,T}
    _commit_force!(sim, _new_force(sim, sim.force, force))
    return sim
end

# Keep the force of the last step in `last_force` and make `new` the force of the next step. While a force is
# already pending, overwrite it. For a `NodeForce`, the new values are written into the buffer that is not in
# use (`last_force` holds a stale copy when nothing is pending) before the buffers are swapped, so a failed copy
# leaves the force of the last step intact.
function _commit_force!(sim::Simulation, new::SVector)
    sim.force_pending || (sim.last_force = sim.force)
    sim.force = new
    sim.force_pending = true
    return nothing
end

function _commit_force!(sim::Simulation, new::AbstractArray)
    if sim.force_pending
        copyto!(sim.force.F, new)
    else
        copyto!(sim.last_force.F, new)
        sim.force, sim.last_force = sim.last_force, sim.force
        sim.force_pending = true
    end
    return nothing
end

# Check and prepare the new force without writing anything (a failed call leaves `sim` unchanged)
function _new_force(sim::Simulation{D,Q,T}, ::SVector, force) where {D,Q,T}
    _isuniform(force) || throw(ArgumentError(
        "this Simulation was built with a uniform force, so set_force! takes a tuple of length $D. " *
        "To use a per-node force, pass `force` as an array or a function when building the Simulation"))
    F = _host_force(T, force, size(sim))
    sim.open_boundaries && _check_open_force(F)
    return F
end

function _new_force(sim::Simulation{D,Q,T}, nf::NodeForce, force) where {D,Q,T}
    if force isa typeof(nf.F)
        size(force) == size(nf.F) || throw(ArgumentError(
            "the force array must have size $(size(nf.F)) (dims..., D), got $(size(force))"))
        return force
    end
    F = _host_force(T, force, size(sim))
    return F isa NodeForce ? F.F : _filled_force(F, size(sim))
end

_filled_force(F::SVector{D,T}, sz::NTuple{D,Int}) where {D,T} =
    cat(ntuple(d -> fill(F[d], sz), Val(D))...; dims = D + 1)

# The force on the host (for computations done on the host, e.g. `eddy_viscosity`)
_host_copy(F::SVector) = F
_host_copy(F::NodeForce{D,T}) where {D,T} = NodeForce{D,T}(Array(F.F))
_host_outflow(outflow::AbstractOutflow) = outflow
_host_outflow(o::ForcedOutflow) = ForcedOutflow(o.outflow, _host_copy(o.last_force))

# Return the velocity array (on the host) with the wall velocities filled in, and whether there are moving
# walls. Writes nothing. The open-boundary layout is checked only at the nodes in `owned` (the distributed
# run excludes the halo).
function _wall_velocity_field(sim::Simulation{D,Q,T}, wall_velocity, owned::CartesianIndices{D}) where {D,Q,T}
    isempty(sim.qw) || throw(ArgumentError("walls with interpolated bounce-back (shape) cannot be moved"))
    flags = Array(sim.flags)
    ## `set_velocity_bc!(sim; scale)` writes `u` without waiting for the kernel (open_values.jl)
    KA.synchronize(sim.backend)
    u = Array(sim.u)
    moving = false
    for I in CartesianIndices(flags)
        flags[I] == SOLID || continue
        v = wall_velocity(Tuple(I)...)
        vI = v === nothing ? zero(SVector{D,T}) : SVector{D,T}(v)
        all(isfinite, vI) || throw(ArgumentError("the wall velocity is not finite at node $(Tuple(I))"))
        for d in 1:D
            u[I, d] = vI[d]
        end
        moving |= !iszero(vI)
    end
    ## Write only after the checks pass (on failure nothing changes)
    sim.open_boundaries && _check_open_neighbors(flags, u, sim.lattice, owned)
    return u, moving
end

# Padding of the distribution array.
#
# The kernel advances a read stream and a write stream per direction at the same time (2Q streams in total
# for two-grid pull). The distribution array is laid out as `f[node..., q]`, so the address difference
# between streams is set by the size of the "plane per direction". When the plane size in bytes is close to
# a multiple of the size of one cache way, many streams fall into the same set and evict each other. On the
# Apple M2, for dims that put 9 or more streams into the same set of the L1 data cache (8 ways, 16 KiB per
# way) (1024² and 128³, but also 96³ and 1000×1024), the speed drops to nearly half
# (scripts/13_cpu_performance.jl).
#
# So the spatial dims of the array are taken slightly larger than the domain, to shift the plane size. The
# kernel takes the node range from the size of `flags`, so the padding elements are never read or written
# and the results do not change by a single bit. No padding is added when the overlap is small. The streams
# are counted as for two-grid pull, but with Esoteric pull the read and write streams are spaced by the same
# plane size, so the same padding is used (its effect has been measured).

# Largest number of streams that fall into a window of `width` bytes at the same time, wrapping around with
# a period of `period` bytes.
_crowding(offsets, period, width) =
    maximum(a -> count(b -> mod(b - a, period) < width, offsets), offsets)

# Overlap of streams for an array with spatial dims `psz` and elements of `s` bytes.
# The first value is the number of streams in the same L1 cache set (16 KiB period, 64 B lines), the second
# the number of streams with the same low bits of the page number (1 MiB period, 16 KiB pages). The
# constants are those of the Apple M2.
function _stream_crowding(lattice::AbstractLattice{D,Q}, psz::NTuple{D,Int}, s::Int) where {D,Q}
    c = velocities(lattice)
    stride = ntuple(d -> s * prod(psz[1:d-1]), Val(D))
    plane = s * prod(psz)
    offsets = [(q - 1) * plane - r for q in 1:Q for r in (0, sum(c[q] .* stride))]
    return _crowding(offsets, 16384, 64), _crowding(offsets, 1 << 20, 16384)
end

# Among paddings of 0–4 per direction, choose the smallest one whose overlap is acceptable (up to 4 streams
# per set and 8 per page). If none is, take the one with the smallest overlap.
# When the plane is smaller than one way, streams are naturally close and it does no harm, so no padding is
# added.
function _storage_padding(lattice::AbstractLattice{D}, sz::NTuple{D,Int}, s::Int) where {D}
    best, bestkey = ntuple(_ -> 0, Val(D)), nothing
    s * prod(sz) < 16384 && return best
    for P in CartesianIndices(ntuple(_ -> 0:4, Val(D)))
        pad = Tuple(P)
        sets, pages = _stream_crowding(lattice, sz .+ pad, s)
        key = (max(sets, 4), max(pages, 8), prod(sz .+ pad))
        if bestkey === nothing || key < bestkey
            best, bestkey = pad, key
        end
    end
    return best
end

# Pad the distribution array in the spatial directions. The padding holds zeros (never used).
function _padded(fh::Array{T}, pad::NTuple{D,Int}) where {T,D}
    all(iszero, pad) && return fh
    sz = size(fh)
    A = zeros(T, (ntuple(d -> sz[d], Val(D)) .+ pad)..., sz[D+1])
    copyto!(A, CartesianIndices(sz), fh, CartesianIndices(sz))
    return A
end

# Convert the distributions built on the host (post-collision, per node) to the layout used by the
# streaming scheme.
_layout(::TwoGrid, fh, lattice) = fh
_layout(::EsotericPull, fh, lattice) = esoteric_layout(fh, lattice)
_scratch_size(::TwoGrid, sz) = sz
_scratch_size(::EsotericPull, sz) = map(_ -> 0, sz)

function _step!(sim::Simulation{D,Q,T,L,C,EsotericPull}, walls, n::Int) where {D,Q,T,L,C}
    kernel! = esoteric_step_kernel!(sim.backend)
    nd = size(sim.flags)
    for k in 0:n-1
        _before_kernel!(sim, sim.nsteps + k)
        ## The parity is passed as a type. With an explicit branch, both calls have concrete types
        if isodd(sim.nsteps + k)
            kernel!(sim.f, sim.flags, sim.ρ, sim.u, sim.lattice, sim.collision, sim.force, walls,
                    Val(true);
                    ndrange = nd)
        else
            kernel!(sim.f, sim.flags, sim.ρ, sim.u, sim.lattice, sim.collision, sim.force, walls,
                    Val(false);
                    ndrange = nd)
        end
    end
    KA.synchronize(sim.backend)
    sim.nsteps += n
    return nothing
end

# The step in two passes (CPU, `TwoGrid`)
#
# Open boundaries, moving walls and interpolated bounce-back need branches, and with branches the CPU
# backend does not vectorize the node loop (kernels.jl, "Wall treatment"). One such node used to slow down
# the whole domain by a factor of 1.1 to 3.9 (scripts/70_cpu_two_pass.jl). So the step is split:
#
# 1. the branch-free kernel (`StaticWalls`) updates all nodes, as if every wall were a halfway wall at rest;
# 2. the general kernel updates the nodes for which that is wrong again, and overwrites them.
#
# `TwoGrid` reads one array and writes the other, so the first pass does not disturb the second. The
# results are the same, bit for bit, as those of the general kernel on all nodes.

# The nodes of the second pass: the open-boundary nodes, then the other fluid nodes with a solid upstream node
function _boundary_nodes(::KA.CPU, ::TwoGrid, flags::Array{UInt8,D}, lat::AbstractLattice{D}) where {D}
    c, sz = velocities(lat), size(flags)
    nodes = [I for I in CartesianIndices(flags) if flags[I] != SOLID && flags[I] != FLUID]
    nopen = length(nodes)
    for I in CartesianIndices(flags)
        flags[I] == FLUID && any(cq -> flags[upstream(I, cq, sz)] == SOLID, c) && push!(nodes, I)
    end
    return nodes, nopen
end
_boundary_nodes(backend, streaming, flags::Array{UInt8,D}, lat) where {D} = CartesianIndex{D}[], 0

# Number of nodes of the second pass. Halfway walls at rest are already right after the first one
_second_pass_length(sim::Simulation) =
    sim.moving_walls || !isempty(sim.qw) ? length(sim.boundary_nodes) : sim.nopen

# Whether two passes pay off. The first pass also computes the solid nodes, which the general kernel skips, and
# a second kernel launch costs a few microseconds, so small grids and domains with few fluid nodes keep the
# general kernel. A node costs about 2/3 (`Float64`) or 1/3 (`Float32`) as much in the first pass as in the general
# kernel (scripts/70_cpu_two_pass.jl).
# Always false on GPUs and with `EsotericPull`, for which `boundary_nodes` is empty.
function _use_two_passes(sim::Simulation{D,Q,T}) where {D,Q,T}
    m, n = _second_pass_length(sim), length(sim.flags)
    (m == 0 || n < 4096) && return false
    return m + n * sizeof(T) / 12 < sim.nfluid
end

function _step_two_passes!(sim::Simulation, n::Int)
    nodes = view(sim.boundary_nodes, 1:_second_pass_length(sim))
    first! = stream_collide_kernel!(sim.backend)
    for _ in 1:n
        outflow = _step_outflow(sim)
        _before_kernel!(sim, sim.nsteps)
        first!(sim.ftmp, sim.f, sim.flags, sim.ρ, sim.u, sim.lattice, sim.collision, sim.force, StaticWalls();
               ndrange = size(sim.flags))
        _second_pass!(sim, nodes, outflow)
        sim.f, sim.ftmp = sim.ftmp, sim.f
        sim.nsteps += 1
    end
    KA.synchronize(sim.backend)
    return nothing
end

function _second_pass!(sim::Simulation, nodes, outflow)
    nd = length(nodes)
    if sim.openings !== nothing
        stream_collide_openings_nodes_kernel!(sim.backend)(
            sim.ftmp, sim.f, sim.flags, sim.ρ, sim.u, sim.qw, sim.openings, sim.lattice, sim.collision, sim.force,
            outflow, nodes; ndrange = nd)
    elseif !isempty(sim.qw)
        stream_collide_interpolated_nodes_kernel!(sim.backend)(
            sim.ftmp, sim.f, sim.flags, sim.ρ, sim.u, _distances(sim.wall_interpolation, sim.qw), sim.lattice,
            sim.collision, sim.force, outflow, nodes; ndrange = nd)
    elseif sim.open_boundaries
        stream_collide_nodes_kernel!(sim.backend)(
            sim.ftmp, sim.f, sim.flags, sim.ρ, sim.u, sim.lattice, sim.collision, sim.force,
            OpenBoundaries(outflow), nodes; ndrange = nd)
    else
        stream_collide_nodes_kernel!(sim.backend)(
            sim.ftmp, sim.f, sim.flags, sim.ρ, sim.u, sim.lattice, sim.collision, sim.force, MovingWalls(),
            nodes; ndrange = nd)
    end
    return nothing
end

function _step!(sim::Simulation{D,Q,T,L,C,TwoGrid}, ::InterpolatedWalls, n::Int) where {D,Q,T,L,C}
    kernel! = stream_collide_interpolated_kernel!(sim.backend)
    qw = _distances(sim.wall_interpolation, sim.qw)
    nd = size(sim.flags)
    for _ in 1:n
        outflow = _step_outflow(sim)
        _before_kernel!(sim, sim.nsteps)
        kernel!(sim.ftmp, sim.f, sim.flags, sim.ρ, sim.u, qw, sim.lattice, sim.collision,
                sim.force, outflow;
                ndrange = nd)
        sim.f, sim.ftmp = sim.ftmp, sim.f
    end
    KA.synchronize(sim.backend)
    sim.nsteps += n
    return nothing
end

function _step!(sim::Simulation{D,Q,T,L,C,TwoGrid}, ::InterpolatedOpenings, n::Int) where {D,Q,T,L,C}
    kernel! = stream_collide_openings_kernel!(sim.backend)
    nd = size(sim.flags)
    for _ in 1:n
        outflow = _step_outflow(sim)
        _before_kernel!(sim, sim.nsteps)
        kernel!(sim.ftmp, sim.f, sim.flags, sim.ρ, sim.u, sim.qw, sim.openings, sim.lattice, sim.collision,
                sim.force, outflow;
                ndrange = nd)
        sim.f, sim.ftmp = sim.ftmp, sim.f
    end
    KA.synchronize(sim.backend)
    sim.nsteps += n
    return nothing
end

function _step!(sim::Simulation{D,Q,T,L,C,TwoGrid}, walls, n::Int) where {D,Q,T,L,C}
    kernel! = stream_collide_kernel!(sim.backend)
    nd = size(sim.flags)
    for _ in 1:n
        outflow = _step_outflow(sim)
        _before_kernel!(sim, sim.nsteps)
        kernel!(sim.ftmp, sim.f, sim.flags, sim.ρ, sim.u, sim.lattice, sim.collision, sim.force,
                _step_walls(walls, outflow);
                ndrange = nd)
        sim.f, sim.ftmp = sim.ftmp, sim.f
    end
    KA.synchronize(sim.backend)
    sim.nsteps += n
    return nothing
end

# Per-collision-operator correction of the macroscopic fields written by the kernel. Used only by the
# porosity model (porosity.jl).
correct_macroscopic!(sim, ::AbstractCollision) = nothing

"""
    macroscopic!(sim)

Compute the density and velocity of the fluid nodes and write them to `sim.ρ` and `sim.u`.
"""
function macroscopic!(sim::Simulation{D,Q,T,L,C,TwoGrid}) where {D,Q,T,L,C}
    macroscopic_kernel!(sim.backend)(sim.ρ, sim.u, sim.f, sim.flags, sim.lattice, _macroscopic_force(sim);
                                     ndrange = size(sim.flags))
    KA.synchronize(sim.backend)
    correct_macroscopic!(sim, sim.collision)
    return sim
end

function macroscopic!(sim::Simulation{D,Q,T,L,C,EsotericPull}) where {D,Q,T,L,C}
    kernel! = esoteric_macroscopic_kernel!(sim.backend)
    nd = size(sim.flags)
    if isodd(sim.nsteps)
        kernel!(sim.ρ, sim.u, sim.f, sim.flags, sim.lattice, _macroscopic_force(sim), Val(true); ndrange = nd)
    else
        kernel!(sim.ρ, sim.u, sim.f, sim.flags, sim.lattice, _macroscopic_force(sim), Val(false); ndrange = nd)
    end
    KA.synchronize(sim.backend)
    correct_macroscopic!(sim, sim.collision)
    return sim
end

"""
    density(sim)

Return the current density field as a host `Array`.
"""
density(sim::Simulation) = Array(macroscopic!(sim).ρ)

"""
    velocity(sim)

Return the current velocity field as a host `Array` of shape `(dims..., D)`. Solid nodes hold the wall
velocity.
"""
velocity(sim::Simulation) = Array(macroscopic!(sim).u)

"""
    issolid(sim)

Return a `Bool` array marking the solid nodes, as a host `Array`.
"""
issolid(sim::Simulation) = Array(sim.flags) .== SOLID

"""
    distribution(sim)

Return the current (post-collision, time `sim.nsteps`) distribution `f` as a host `Array` of shape
`(dims..., Q)`. Internally the weights are subtracted; the returned `f` has them added back. Values at solid
nodes are meaningless. Only for `streaming = TwoGrid()`.
"""
distribution(sim::Simulation) = _distribution(sim.streaming, sim)
function _distribution(::TwoGrid, sim::Simulation{D,Q,T}) where {D,Q,T}
    f = Array{T}(undef, size(sim.flags)..., Q)
    R = CartesianIndices(f)
    copyto!(f, R, Array(sim.f), R)
    w = weights(sim.lattice, T)
    for q in 1:Q
        selectdim(f, D + 1, q) .+= w[q]
    end
    return f
end
_distribution(::AbstractStreaming, sim) =
    throw(ArgumentError("distribution is only available with streaming = TwoGrid()"))

"""
    set_distribution!(sim, f)

Replace the distribution by `f` (shape `(dims..., Q)`, a post-collision distribution with the weights
included, as returned by [`distribution`](@ref)). Values at solid nodes are ignored. Used to start from a
coarse-grained distribution. Macroscopic fields are recomputed from `f` by the next `velocity(sim)` etc.
(`sim.u` and `sim.ρ` are not overwritten). Only for `streaming = TwoGrid()`.
"""
set_distribution!(sim::Simulation, f::AbstractArray{<:Real}) = _set_distribution!(sim.streaming, sim, f)
function _set_distribution!(::TwoGrid, sim::Simulation{D,Q,T}, f) where {D,Q,T}
    size(f) == (size(sim.flags)..., Q) || throw(ArgumentError(
        "the size $(size(f)) of f does not match (dims..., Q) = $((size(sim.flags)..., Q))"))
    f = Array(f)                     # one transfer if f lives on a device
    w = weights(sim.lattice, T)
    flags = Array(sim.flags)
    h = zeros(T, size(sim.f))
    for q in 1:Q, I in CartesianIndices(flags)
        flags[I] == SOLID || (h[I, q] = T(f[I, q] - w[q]))
    end
    ## With 16-bit storage the values must lie in the range of the format (storage.jl)
    _check_storage_range(h, storage_format(sim))
    copyto!(sim.f, h)
    return sim
end
_set_distribution!(::AbstractStreaming, sim, f) =
    throw(ArgumentError("set_distribution! is only available with streaming = TwoGrid()"))

"""
    wall_force(sim, body)

Force exerted by the fluid on a body (lattice units, momentum per step). `body` selects the solid nodes of
the body: a `Bool` array, or a function of the indices.

Uses the momentum exchange method (Ladd, J. Fluid Mech. 271, 285 (1994)). For each link `o` from a fluid
node `x` towards the body, the momentum passed to the wall is the sum of the post-collision distribution
heading to the wall and the distribution coming back from the wall (opposite direction `q`):

    F = Σ c_o (f*_o(x) + f_q(x, next step))

The returning distribution is computed with the same wall treatment as the step (halfway or interpolated
bounce-back). The result is the force over the next step from the current state. The distributions are
summed with the weights subtracted: for a closed body surrounded by fluid the contributions of the weights
cancel, so the result is the same and the cancellation error in single precision is smaller. For a
selection that is not closed (a wall on one side only, a body touching other solids), the force has the
reference pressure (density 1) subtracted.

Links leaving open-boundary nodes are not counted (the distribution coming back from the wall is not used
there). Choose bodies away from the open boundaries. Links that cross an opening (`openings`) are counted
like wall links, with the momentum term of the opening, if `body` contains the solid node behind them.

Only available for simulations with stationary walls and `streaming = TwoGrid()`. The distributions are
copied to the host for the computation.
"""
function wall_force(sim::Simulation, body)
    sim.streaming isa TwoGrid ||
        throw(ArgumentError("wall_force is only available with streaming = TwoGrid()"))
    sim.moving_walls && throw(ArgumentError("wall_force is only available when the walls are stationary"))
    f, flags, qw = Array(sim.f), Array(sim.flags), _host_distances(sim)
    openings = _host_openings(sim.openings)
    if body isa AbstractArray
        size(body) == size(flags) ||
            throw(ArgumentError("the size of body $(size(body)) does not match the domain $(size(flags))"))
        body = Array(body)
    end
    return _wall_force(f, flags, qw, sim.lattice, body; openings, force = _host_copy(sim.force))
end

_host_openings(::Nothing) = nothing
_host_openings(o::LinkOpenings{P}) where {P} = LinkOpenings{P}(Array(o.value), Array(o.kind), o.scale)

_host_distances(sim::Simulation) = _distances(sim.wall_interpolation, Array(sim.qw))

# The distributions entering node `I` at the next step, with the wall treatment of `step!` for a simulation
# with stationary walls (on the host). `qw` is empty and `openings` is `nothing` when unused; `F` is the
# force (used by pressure openings).
@inline function _pull_host(f, flags, qw, openings, lat, F, I)
    isempty(qw) && return pull(f, flags, lat, I)
    return openings === nothing ? pull_interpolated(f, flags, qw, lat, I) :
           pull_openings(f, flags, qw, openings, lat, F, I)
end

# `nodes` is the range of fluid nodes to sum over (in the distributed run, the interior without the halo).
function _wall_force(f::Array{T}, flags::Array{UInt8,D}, qw,
                     lat::AbstractLattice{D,Q}, body,
                     nodes::CartesianIndices{D} = CartesianIndices(flags); openings = nothing,
                     force = zero(SVector{D,T})) where {T,D,Q}
    c = velocities(lat)
    sz = size(flags)
    ## Sum in double precision
    F = zero(SVector{D,Float64})
    for I in nodes
        flags[I] == FLUID || continue
        hit = false
        for q in 2:Q
            J = upstream(I, c[q], sz)
            hit |= flags[J] == SOLID && _at(body, J)
        end
        hit || continue
        fl = _pull_host(f, flags, qw, openings, lat, force, I)
        for q in 2:Q
            J = upstream(I, c[q], sz)
            (flags[J] == SOLID && _at(body, J)) || continue
            o = opposite(q)
            F += (Float64(f[I, o]) + Float64(fl[q])) * SVector{D,Float64}(c[o])
        end
    end
    return F
end
