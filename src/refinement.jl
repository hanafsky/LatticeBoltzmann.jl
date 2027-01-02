# Static local grid refinement (issue #122).
#
# Every level is an ordinary `Simulation`; the kernels are not modified. Level `l + 1` covers a box of level
# `l` with half the spacing and takes two steps per step of level `l` (acoustic scaling), so that in lattice
# units `ν_{l+1} = 2 ν_l`, `a_{l+1} = a_l / 2`, and the velocity and density are the same.
#
# The nodes are cell centres: a node of level `l` is split into `2^D` nodes of level `l + 1`, and no nodes
# coincide. Level `l + 1` holds its box plus one layer of ghost nodes. What crosses between the levels is not
# the distributions but the density, the velocity and the velocity gradient. The distributions are rebuilt
# from them with the relaxation rate of the level that receives them, by the expression of the
# initialization (`_to_postcollision!`).
#
# - Coarse to fine: three-point Lagrange interpolation along each axis around the coarse node that contains the ghost
#   node. For the second fine step, the mean of the values before and after the coarse step.
# - Fine to coarse: four-point interpolation along each axis onto the coarse nodes of the second layer inside the box.
#   The first layer keeps the values that the coarse level computed itself.
#
# The overlap of the levels is a fixed number of nodes, so an error `O(h²)` of the exchanged velocity would act
# on the gradient as `O(h)`, and the whole solution would become first order. This is why the plain mean of
# the `2^D` fine nodes, which is off by `h² ∇²u / 32`, is not enough.
#
# Rebuilding from the gradient drops the non-equilibrium parts of third and higher order. With
# `RecursiveRegularized` the collision itself discards them, so nothing is lost. With `BGK` and `TRT`
# corrections would be needed, and with `TRT` they grow without bound at small viscosity
# (scripts/90_grid_refinement.jl), so only `RecursiveRegularized` is accepted.
#
# Nothing forces the exchange to conserve mass. In a domain without an outlet the mean density settles at a
# slightly shifted value.
#
# One step of level `l` (`_advance!`): the values at `t` are in `m0`. Step the level itself, compute the values at
# `t + 1` in `m1`, fill the ghosts from `m0`, step level `l + 1`, fill the ghosts from the mean, step level `l + 1`
# again, write its values back. `m1` is the `m0` of the next step: it is read from nodes that are not written back.

# The exchange between level `l` and `l + 1`. Index lists live on the backend.
struct Interface{D,A<:AbstractVector{CartesianIndex{D}},M<:AbstractMatrix}
    shift::NTuple{D,Int}     # index of a fine node = 2 * (coarse index) - (1 or 0) - shift
    sizes::NTuple{D,Int}     # dims of the coarse window (axes refined over their full length wrap around)
    full::NTuple{D,Bool}     # axes refined over their full length (no ghosts)
    ghosts::A                # ghost nodes of the fine level
    near::A                  # coarse nodes read for the ghosts
    inner::A                 # coarse nodes written back: the second layer inside the box
    fine::A                  # fine nodes read for them
    m0::M                    # (ghost, component): δρ, u, ∇u
    m1::M
end

"""
    RefinedSimulation(lattice, dims; refine, collision, kwargs...)

A simulation whose grid is locally refined by a factor of 2 per level. `refine` is a tuple of boxes, one per
level, each inside the previous one. A box is a tuple of ranges of the nodes of the coarsest level:

```julia
sim = RefinedSimulation(D2Q9(), (220, 43); collision = RecursiveRegularized(ν = 0.01),
                        refine = ((11:45, 12:32),), shape, grid, velocity_bc, density_bc, solid)
step!(sim, 1000)
```

`dims`, `collision` and `force` are those of the coarsest level (level 0). `step!(sim, n)` advances `n` steps of
level 0; level `l` takes `2^l` steps in each. The viscosity and the force of the finer levels are set so that
the physical ones are the same.

Functions of the node (`velocity`, `density`, `solid`, `velocity_bc`, `density_bc`) are called with the
coordinates of level 0. On the finer levels these are fractional: the two fine nodes inside coarse node
`i` are at `i - 1/4` and `i + 1/4`. Inside a box, give ranges that end at the sides of the cells: `9.5 < i < 12.5` for the
nodes 10 to 12, not `i in 10:12`. `grid` is the `Grid` of level 0. `shape` must lie inside the innermost box and
is only seen by the finest level.

Results are read per level: `velocity(sim, l)`, `density(sim, l)`, `issolid(sim, l)`, with the coordinates
`node_coordinates(sim, l)` and the nodes to use `active_nodes(sim, l)`. `sim.levels[l + 1]` is the `Simulation` of level
`l`. `wall_force(sim, body)` returns the force in the lattice units of level 0.

The other keywords are those of [`Simulation`](@ref): `T`, `backend`, `velocity`, `density`, `nonequilibrium`, `solid`, `velocity_bc`,
`density_bc`, `shape`, `grid`, `interpolated`, `wall_interpolation`, `outflow` and `force`.

Constraints (an `ArgumentError` otherwise):
- `collision` must be `RecursiveRegularized`. The streaming is always `TwoGrid()`, and 16-bit storage (`storage`) is not available.
- Along each axis, a box covers either the full length or a range at least 3 nodes away from the ends of the
  level around it. Nodes within 2 nodes of the outer side of a box, and within 3 of the inner side, must be fluid (no walls,
  bodies or open boundaries). Boxes are at least 6 nodes wide
  along axes they do not cover fully. A box cannot cover the whole domain.
- The part of `shape` outside the innermost box is looked for at the nodes of the coarser levels: a body that lies between
  these nodes is not noticed, and ignored.
- `force` must be uniform. `sponge`, `brinkman`, `wall_velocity` and `openings` are not available.
- It cannot be used with `ThermalFlow`, `ScalarField`, the adjoint or `DistributedSimulation`.

The solution is second order in space, also across the interfaces. Mass is not conserved exactly: without an
outlet, the mean density settles at a slightly shifted value.
"""
struct RefinedSimulation{D,S<:Tuple,I<:Tuple}
    levels::S
    interfaces::I
    boxes::Vector{NTuple{D,UnitRange{Int}}}     # box of level `l + 1` in the nodes of level `l`'s window
    origin::Vector{NTuple{D,Float64}}            # level-0 coordinate of index 0 of each level
end

const _REFINE_KEYS = (:T, :backend, :velocity, :density, :nonequilibrium, :solid, :velocity_bc, :density_bc, :shape, :grid,
                      :interpolated, :wall_interpolation, :outflow, :force)

function RefinedSimulation(lattice::AbstractLattice{D}, dims; refine, collision::AbstractCollision, kwargs...) where {D}
    collision isa RecursiveRegularized || throw(ArgumentError(
        "RefinedSimulation requires collision = RecursiveRegularized(...), got $(nameof(typeof(collision)))"))
    for k in keys(kwargs)
        k in _REFINE_KEYS || throw(ArgumentError("RefinedSimulation does not support the keyword $k"))
    end
    length(dims) == D || throw(ArgumentError("the length of dims must equal the lattice dimension $D"))
    force = get(kwargs, :force, ntuple(_ -> 0, Val(D)))
    _isuniform(force) || throw(ArgumentError("RefinedSimulation supports a uniform force only"))
    for k in (:velocity, :velocity_bc, :density_bc, :solid)
        f = get(kwargs, k, nothing)
        f isa AbstractArray && throw(ArgumentError("$k must be a function of the coordinates for a RefinedSimulation"))
    end
    get(kwargs, :density, 1) isa AbstractArray && throw(ArgumentError(
        "density must be a number or a function of the coordinates for a RefinedSimulation"))
    boxes0 = _refine_boxes(refine, Val(D))
    isempty(boxes0) && throw(ArgumentError("refine is empty: use Simulation for a uniform grid"))

    nl = length(boxes0) + 1
    sz = ntuple(d -> Int(dims[d]), Val(D))
    grid = get(kwargs, :grid, nothing)
    grid === nothing || (_isgrid(grid, Val(D)) && size(grid) == sz) ||
        throw(ArgumentError("grid must be a Grid of the coarsest level, of size $sz"))
    any(b -> all(d -> b[d] == 1:sz[d], 1:D), boxes0) && throw(ArgumentError(
        "a box of refine covers the whole domain: use a finer uniform Simulation"))
    origin = [ntuple(_ -> 0.0, D)]; sizes = [sz]; boxes = NTuple{D,UnitRange{Int}}[]
    for l in 1:nl-1
        h = 2.0^-(l - 1)
        ## The box in the indices of the window of level `l - 1`. Coarse node `i` of level 0 spans `i ± 1/2`
        box = ntuple(Val(D)) do d
            r = boxes0[l][d]
            r == 1:sz[d] && return 1:sizes[l][d]
            lo = round(Int, (first(r) - 0.5 - origin[l][d]) / h + 0.5)
            lo:(lo + length(r) * 2^(l - 1) - 1)
        end
        _check_box(box, sizes[l], boxes0[l], l)
        push!(boxes, box)
        full = ntuple(d -> box[d] == 1:sizes[l][d], Val(D))
        push!(sizes, ntuple(d -> 2length(box[d]) + 2 * !full[d], Val(D)))
        ## The first fine node inside the box lies at `first(box) - 1/4`
        push!(origin, ntuple(d -> origin[l][d] + h * (first(box[d]) - 0.25 - 0.5 * (1 + !full[d])), Val(D)))
    end

    levels = ntuple(l -> _build_level(lattice, l, nl, sizes, origin, boxes, collision, force; kwargs...), nl)
    _check_covered(levels, boxes, origin, kwargs)
    interfaces = ntuple(l -> _interface(levels[l], levels[l+1], boxes[l], l), nl - 1)
    sim = RefinedSimulation{D,typeof(levels),typeof(interfaces)}(levels, interfaces, boxes, origin)
    for l in nl-1:-1:1
        _restrict!(interfaces[l], levels[l], levels[l+1])
    end
    return sim
end

_refine_boxes(::Tuple{}, ::Val{D}) where {D} = NTuple{D,UnitRange{Int}}[]
_refine_boxes(refine, ::Val{D}) where {D} = throw(ArgumentError(
    "refine must be a tuple of boxes, each a tuple of $D ranges of nodes, such as " *
    (D == 2 ? "((11:40, 11:30),)" : "((11:40, 11:30, 11:30),)")))
_refine_boxes(box::NTuple{D,AbstractUnitRange{<:Integer}}, v::Val{D}) where {D} = _refine_boxes((box,), v)
_refine_boxes(boxes::Union{Tuple{NTuple{D,AbstractUnitRange{<:Integer}},Vararg{NTuple{D,AbstractUnitRange{<:Integer}}}},
                           AbstractVector{<:NTuple{D,AbstractUnitRange{<:Integer}}}}, ::Val{D}) where {D} =
    [ntuple(d -> Int(first(b[d])):Int(last(b[d])), Val(D)) for b in boxes]

function _check_box(box::NTuple{D}, sz, box0, l) where {D}
    for d in 1:D
        box[d] == 1:sz[d] && continue
        ## A level above 1 has ghosts of its own at the ends of the window, so one node more is needed there
        m = l == 1 ? 3 : 4
        (first(box[d]) > m && last(box[d]) <= sz[d] - m) || throw(ArgumentError(
            "box $l of refine, $(box0[d]) along axis $d, must cover the full length or stay at least 3 nodes away from the ends " *
            "of the level around it"))
        length(box[d]) >= 6 || throw(ArgumentError("box $l of refine, $(box0[d]) along axis $d, must be at least 6 nodes wide"))
    end
end

# A condition such as `i == 10` holds at a node of level `l` but at none of the finer nodes inside it, which lie at
# `i ± 1/4`. Inside a box it would be lost without a message
function _check_covered(levels, boxes::Vector{NTuple{D,UnitRange{Int}}}, origin, kwargs) where {D}
    for (key, set) in ((:solid, ==(true)), (:velocity_bc, !isnothing), (:density_bc, !isnothing))
        f = get(kwargs, key, nothing)
        f === nothing && continue
        for l in eachindex(boxes)
            holds(l, I) = set(f((l == 1 ? I : ntuple(d -> origin[l][d] + 2.0^-(l - 1) * I[d], Val(D)))...))
            hit = Iterators.filter(I -> holds(l, Tuple(I)), CartesianIndices(boxes[l]))
            isempty(hit) && continue
            any(I -> holds(l + 1, Tuple(I)), CartesianIndices(levels[l+1].flags)) || throw(ArgumentError(
                "$key holds at node $(Tuple(first(hit))) of level $(l - 1), inside box $l of refine, but at no node of the finer level, " *
                "whose coordinates are fractional. Give ranges that end at the sides of the cells, such as 9.5 < i < 12.5 for the nodes 10 to 12"))
        end
    end
end

# Depth of node `I` inside the box: 1 in the outermost layer, ≤ 0 outside. Axes refined over their full length do not count
_depth(I, box::NTuple{D}, sz) where {D} = minimum(ntuple(
    d -> box[d] == 1:sz[d] ? typemax(Int) : min(I[d] - first(box[d]), last(box[d]) - I[d]) + 1, Val(D)))

function _build_level(lattice::AbstractLattice{D}, l, nl, sizes, origin, boxes, collision, force; shape = nothing, grid = nothing,
                      interpolated::Bool = shape !== nothing, wall_interpolation = BouzidiInterpolation(),
                      solid = nothing, velocity = nothing, density = 1, velocity_bc = nothing, density_bc = nothing,
                      kwargs...) where {D}
    h = 2.0^-(l - 1); sz = sizes[l]; o = origin[l]
    at(I) = l == 1 ? I : ntuple(d -> o[d] + h * I[d], Val(D))
    here(f) = f === nothing || f isa Number ? f : (I::Vararg{Int,D}) -> f(at(I)...)
    ## The nodes deep under the finer level are not used. They are made solid, so that they are not computed
    solid_here = here(solid)
    covered = l == nl ? nothing : boxes[l]
    issol = covered === nothing ? solid_here :
            (I::Vararg{Int,D}) -> _depth(I, covered, sz) >= 3 || (solid_here !== nothing && solid_here(I...))
    g = l == 1 || shape === nothing ? grid : _level_grid(grid === nothing ? Grid(sizes[1]) : grid, sz, o, h)
    geometry = if shape === nothing
        interpolated && throw(ArgumentError("interpolated = true requires shape"))
        grid === nothing || throw(ArgumentError("grid must be given together with shape"))
        (;)
    elseif l == nl
        (; shape, grid = g, interpolated, wall_interpolation)
    else
        mask = _shape_mask(shape, grid === nothing && l == 1 ? Grid(sizes[1]) : g)
        I = findfirst(I -> mask[I] && _depth(Tuple(I), covered, sz) < 4, CartesianIndices(mask))
        I === nothing || throw(ArgumentError(
            "shape must lie inside box $l of refine, at least 3 nodes away from its sides; it covers the node at $(at(Tuple(I)))"))
        (;)
    end
    rest = NamedTuple(k => v for (k, v) in kwargs if k !== :force)
    ## Viscosity and acceleration in the units of this level
    op = l == 1 ? collision : RecursiveRegularized(ν = viscosity(collision) * 2^(l - 1))
    return Simulation(lattice, sz; collision = op, force = Tuple(force) .* h, solid = issol, velocity = here(velocity),
                      density = here(density), velocity_bc = here(velocity_bc), density_bc = here(density_bc), geometry..., rest...)
end

_level_grid(g::Grid{D}, sz, o, h) where {D} =
    Grid(sz; origin = Tuple(g.origin) .+ (o .+ (h - 1) / 2) .* g.spacing, spacing = g.spacing * h)

function _interface(C::Simulation{D}, F::Simulation{D}, box::NTuple{D,UnitRange{Int}}, l::Int) where {D}
    sz::NTuple{D,Int}, fz::NTuple{D,Int} = size(C.flags), size(F.flags)
    full = ntuple(d -> box[d] == 1:sz[d], Val(D))
    shift = ntuple(d -> 2 * (first(box[d]) - 1) - !full[d], Val(D))
    near = CartesianIndex{D}[]; inner = CartesianIndex{D}[]
    for I in CartesianIndices(sz)
        k = _depth(Tuple(I), box, sz)
        k == 2 && push!(inner, I)
        -1 <= k <= 1 && push!(near, I)
    end
    ghosts = CartesianIndex{D}[I for I in CartesianIndices(fz) if any(d -> !full[d] && (I[d] == 1 || I[d] == fz[d]), 1:D)]
    marked = falses(fz)
    for I in inner, b in CartesianIndices(ntuple(_ -> 4, Val(D)))
        marked[_fine_neighbor(I, b, shift, full, fz)] = true
    end
    fine = CartesianIndex{D}[I for I in CartesianIndices(fz) if marked[I]]
    cf, ff = Array(C.flags), Array(F.flags)
    ## The ghosts and the three outer layers (six on the fine level) inside the box. Solid nodes there would act as walls in the interface
    rim(I) = any(d -> !full[d] && (I[d] <= 7 || I[d] > fz[d] - 7), 1:D)
    all(I -> cf[I] == FLUID, near) && all(I -> cf[I] == FLUID, inner) &&
        all(I -> ff[I] == FLUID || !rim(I), CartesianIndices(ff)) ||
        throw(ArgumentError("box $l of refine is too close to a wall, a body or an open boundary: the nodes within 2 nodes of " *
                            "its outer side and 3 nodes of its inner side must be fluid"))
    ## The annotation is for inference where `D` is not known (JET): the allocation alone is inferred as possibly `Vector{Any}`
    dev(x) = _to_device(C.backend, x)::AbstractVector{CartesianIndex{D}}
    m = KA.allocate(C.backend, eltype(C), length(ghosts), 1 + D + D^2)
    return Interface(shift, sz, full, dev(ghosts), dev(near), dev(inner), dev(fine), m, similar(m))
end

@inline _fine_neighbor(I::CartesianIndex{D}, b, shift, full, fz) where {D} = CartesianIndex(ntuple(Val(D)) do d
    @inline
    j = 2I[d] - 3 + b[d] - shift[d]
    full[d] ? mod1(j, fz[d]) : j
end)

# ---------------------------------------------------------------------------------------
# Interpolation. `w` are the weights of the value and `dw` of the derivative, per node of the source level
# ---------------------------------------------------------------------------------------

# Three points -1, 0, 1, at `s = ±1/4`
@inline function _weights3(s::T) where {T}
    return (s * (s - 1) / 2, 1 - s * s, s * (s + 1) / 2), (s - T(0.5), -2s, s + T(0.5))
end
# Four points -3/2, -1/2, 1/2, 3/2, at 0
@inline _weights4(::Type{T}) where {T} =
    (T(-0.0625), T(0.5625), T(0.5625), T(-0.0625)), (T(1) / 24, T(-9) / 8, T(9) / 8, T(-1) / 24)

# Weight of stencil node `b`; along axis `a` that of the derivative (`a = 0`: of the value)
@inline _stencil_weight(W::NTuple{D}, b::CartesianIndex{D}, a::Int) where {D} =
    prod(ntuple(@inline(d -> @inbounds(d == a ? W[d][2][b[d]] : W[d][1][b[d]])), Val(D)))
@inline _add_gradient(g::NTuple{D}, uJ, W, b) where {D} =
    ntuple(@inline(a -> g[a] + _stencil_weight(W, b, a) * uJ), Val(D))

# Sum over a stencil of `N^D` nodes. `node(b)` is the source node and `W[d] = (w, dw)` the weights along axis `d`.
# `scale` turns derivatives per source node into derivatives per node of the receiving level.
@inline function _gather(ρ::AbstractArray{T}, u, node::F, W::NTuple{D}, scale::T, ::Val{N}) where {T,F,D,N}
    r = zero(T)
    v = zero(SVector{D,T})
    g = ntuple(_ -> zero(SVector{D,T}), Val(D))
    for b in CartesianIndices(ntuple(_ -> N, Val(D)))
        J = node(b)
        uJ = node_velocity(u, J, T)
        w = _stencil_weight(W, b, 0)
        r += w * (@inbounds(ρ[J]) - 1)
        v += w * uJ
        g = _add_gradient(g, uJ, W, b)
    end
    return r, v, map(@inline(x -> scale * x), g)
end

# Ghost node `I` of the fine level from the coarse level
@inline function _gather_ghost(ρ::AbstractArray{T}, u, I::CartesianIndex{D}, shift, full, sizes) where {T,D}
    y = ntuple(@inline(d -> I[d] + shift[d]), Val(D))
    X = ntuple(@inline(d -> fld(y[d] + 1, 2)), Val(D))
    W = ntuple(@inline(d -> _weights3(isodd(y[d]) ? T(-0.25) : T(0.25))), Val(D))
    node = @inline b -> CartesianIndex(ntuple(@inline(d -> full[d] ? mod1(X[d] + b[d] - 2, sizes[d]) : X[d] + b[d] - 2), Val(D)))
    return _gather(ρ, u, node, W, T(0.5), Val(3))
end

# Coarse node `I` from the fine level
@inline function _gather_inner(ρ::AbstractArray{T}, u, I::CartesianIndex{D}, shift, full) where {T,D}
    fz = size(ρ)
    W = ntuple(@inline(_ -> _weights4(T)), Val(D))
    return _gather(ρ, u, @inline(b -> _fine_neighbor(I, b, shift, full, fz)), W, T(2), Val(4))
end

# Post-collision distributions from the density, the velocity and its gradient `g[a] = ∂u/∂x_a`, as in
# `_to_postcollision!`
@inline function _rebuild!(f, I, lat::AbstractLattice{D,Q}, op, F::SVector{D,T}, r::T, v::SVector{D,T}, g) where {D,Q,T}
    c, w = velocities(lat), weights(lat, T)
    ω = shear_relaxation(op)
    divu = sum(ntuple(@inline(a -> g[a][a]), Val(D)))
    k = (1 - ω) / ω * (1 + r)
    Π = ntuple(@inline(a -> SVector{D,T}(ntuple(@inline(b -> -k / 3 * (g[a][b] + g[b][a])), Val(D)))), Val(D))
    high = @inline initial_higher(op, lat, 1 + r, Π, v)
    fl = ntuple(Val(Q)) do q
        @inline
        cgc = sum(ntuple(@inline(a -> c[q][a] * sdot(c[q], g[a])), Val(D)))
        equilibrium(r, v, lat, q) + w[q] * (3 * sdot(c[q], F) / 2 - 3k * (cgc - divu / 3)) + high[q]
    end
    store!(f, I, fl)
    return nothing
end

@inline function _store_values!(m, k, r, v::SVector{D}, g) where {D}
    @inbounds m[k, 1] = r
    ntuple(@inline(d -> (@inbounds m[k, 1+d] = v[d]; nothing)), Val(D))
    ntuple(@inline(i -> (@inbounds m[k, 1+D+i] = g[fld1(i, D)][mod1(i, D)]; nothing)), Val(D * D))
    return nothing
end

# `load(j)` is component `j`
@inline function _unpack(load::F, ::Type{T}, ::Val{D}) where {F,T,D}
    return load(1), SVector{D,T}(ntuple(@inline(d -> load(1 + d)), Val(D))),
           ntuple(@inline(a -> SVector{D,T}(ntuple(@inline(b -> load(1 + D + (a - 1) * D + b)), Val(D)))), Val(D))
end

@inline function _ghost_values!(m, k, ρ, u, I, shift, full, sizes)
    _store_values!(m, k, _gather_ghost(ρ, u, I, shift, full, sizes)...)
end
@inline function _fill_ghost!(f, m::AbstractMatrix{T}, k, I::CartesianIndex{D}, lat, op, F) where {T,D}
    _rebuild!(f, I, lat, op, F, _unpack(@inline(j -> @inbounds(m[k, j])), T, Val(D))...)
end
@inline function _fill_ghost!(f, m0::AbstractMatrix{T}, m1, k, I::CartesianIndex{D}, lat, op, F) where {T,D}
    _rebuild!(f, I, lat, op, F, _unpack(@inline(j -> @inbounds((m0[k, j] + m1[k, j]) / 2)), T, Val(D))...)
end
@inline function _fill_inner!(f, ρ, u, I, shift, full, lat, op, F)
    _rebuild!(f, I, lat, op, F, _gather_inner(ρ, u, I, shift, full)...)
end

@kernel inbounds = true function macroscopic_nodes_kernel!(ρ, u, @Const(f), @Const(flags), lat, F, @Const(nodes))
    k = @index(Global, Linear)
    macroscopic!(ρ, u, f, flags, lat, F, nodes[k])
end
@kernel inbounds = true function ghost_values_kernel!(m, @Const(ρ), @Const(u), @Const(nodes), shift, full, sizes)
    k = @index(Global, Linear)
    _ghost_values!(m, k, ρ, u, nodes[k], shift, full, sizes)
end
@kernel inbounds = true function ghost_fill_kernel!(f, @Const(m), @Const(nodes), lat, op, F)
    k = @index(Global, Linear)
    _fill_ghost!(f, m, k, nodes[k], lat, op, F)
end
@kernel inbounds = true function ghost_fill_mean_kernel!(f, @Const(m0), @Const(m1), @Const(nodes), lat, op, F)
    k = @index(Global, Linear)
    _fill_ghost!(f, m0, m1, k, nodes[k], lat, op, F)
end
@kernel inbounds = true function inner_fill_kernel!(f, @Const(ρ), @Const(u), @Const(nodes), shift, full, lat, op, F)
    k = @index(Global, Linear)
    _fill_inner!(f, ρ, u, nodes[k], shift, full, lat, op, F)
end

# Values for the ghosts from the current state of the coarse level `C`. `C.ρ` and `C.u` serve as scratch at the nodes read
function _ghost_values!(m, x::Interface, C::Simulation)
    macroscopic_nodes_kernel!(C.backend)(C.ρ, C.u, C.f, C.flags, C.lattice, C.force, x.near; ndrange = length(x.near))
    ghost_values_kernel!(C.backend)(m, C.ρ, C.u, x.ghosts, x.shift, x.full, x.sizes; ndrange = length(x.ghosts))
    KA.synchronize(C.backend)
    return nothing
end

_fill_ghosts!(x::Interface, F::Simulation, m) =
    (ghost_fill_kernel!(F.backend)(F.f, m, x.ghosts, F.lattice, F.collision, F.force; ndrange = length(x.ghosts)); nothing)
_fill_ghosts!(x::Interface, F::Simulation, m0, m1) =
    (ghost_fill_mean_kernel!(F.backend)(F.f, m0, m1, x.ghosts, F.lattice, F.collision, F.force; ndrange = length(x.ghosts)); nothing)

function _restrict!(x::Interface, C::Simulation, F::Simulation)
    macroscopic_nodes_kernel!(F.backend)(F.ρ, F.u, F.f, F.flags, F.lattice, F.force, x.fine; ndrange = length(x.fine))
    inner_fill_kernel!(C.backend)(C.f, F.ρ, F.u, x.inner, x.shift, x.full, C.lattice, C.collision, C.force;
                                  ndrange = length(x.inner))
    KA.synchronize(C.backend)
    return nothing
end

# `odd` tells which of the two buffers holds the values at the start of the step
function _advance!(levels::Tuple, interfaces::Tuple, n::Int)
    C, F, x = levels[1], levels[2], interfaces[1]
    step!(C)
    a, b = isodd(C.nsteps) ? (x.m0, x.m1) : (x.m1, x.m0)
    _ghost_values!(b, x, C)
    _fill_ghosts!(x, F, a)
    _advance!(Base.tail(levels), Base.tail(interfaces), 1)
    _fill_ghosts!(x, F, a, b)
    _advance!(Base.tail(levels), Base.tail(interfaces), 1)
    _restrict!(x, C, F)
    return nothing
end
_advance!(levels::Tuple{Simulation}, ::Tuple{}, n::Int) = (step!(levels[1]); nothing)

"""
    step!(sim::RefinedSimulation, n = 1)

Advance `n` steps of the coarsest level (`2^l n` steps of level `l`).
"""
function step!(sim::RefinedSimulation, n::Integer = 1)
    n >= 0 || throw(ArgumentError("the number of steps must be non-negative: $n"))
    n == 0 && return sim
    ## The values of the last step are still in the buffers, unless the state was changed from outside: compute them again
    for (l, x) in enumerate(sim.interfaces)
        _ghost_values!(iseven(sim.levels[l].nsteps) ? x.m0 : x.m1, x, sim.levels[l])
    end
    for _ in 1:n
        _advance!(sim.levels, sim.interfaces, 1)
    end
    return sim
end

# ---------------------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------------------

Base.eltype(sim::RefinedSimulation) = eltype(sim.levels[1])

function _level(sim::RefinedSimulation, l::Integer)
    0 <= l < length(sim.levels) || throw(ArgumentError("level $l does not exist: the levels are 0 to $(length(sim.levels) - 1)"))
    return sim.levels[l+1]
end

density(sim::RefinedSimulation, l::Integer) = density(_level(sim, l))
velocity(sim::RefinedSimulation, l::Integer) = velocity(_level(sim, l))
issolid(sim::RefinedSimulation, l::Integer) = issolid(_level(sim, l))

"""
    node_coordinates(sim::RefinedSimulation, l)

Coordinates of the nodes of level `l`, as a tuple of ranges (one per axis), in the units of the nodes of level 0.
"""
function node_coordinates(sim::RefinedSimulation{D}, l::Integer) where {D}
    n, o, h = size(_level(sim, l).flags), sim.origin[l+1], 2.0^-l
    return ntuple(d -> range(o[d] + h; step = h, length = n[d]), Val(D))
end

"""
    active_nodes(sim::RefinedSimulation, l)

A `Bool` array marking the nodes of level `l` that hold the solution: neither ghost nodes nor nodes covered by
level `l + 1`. Each part of the domain is marked on exactly one level. Solid nodes are included.
"""
function active_nodes(sim::RefinedSimulation{D}, l::Integer) where {D}
    sz = size(_level(sim, l).flags)
    full = l == 0 ? ntuple(_ -> true, Val(D)) : sim.interfaces[l].full
    return [all(d -> full[d] || 1 < I[d] < sz[d], 1:D) && !(l < length(sim.boxes) && all(d -> I[d] in sim.boxes[l+1][d], 1:D))
            for I in CartesianIndices(sz)]
end

"""
    wall_force(sim::RefinedSimulation, body)

Force exerted by the fluid on a body, in the lattice units of level 0. `body` is a function of the coordinates
of level 0. See [`wall_force`](@ref) for a uniform grid.
"""
function wall_force(sim::RefinedSimulation{D}, body) where {D}
    body isa AbstractArray && throw(ArgumentError("body must be a function of the coordinates for a RefinedSimulation"))
    F = zero(SVector{D,Float64})
    for l in 0:length(sim.levels)-1
        x, act, s = node_coordinates(sim, l), active_nodes(sim, l), _level(sim, l)
        mask = [act[I] && body(ntuple(d -> x[d][I[d]], Val(D))...)::Bool for I in CartesianIndices(act)] .& issolid(s)
        ## Force = momentum per time: (1/2)^(D+1) of mass times length, over (1/2)^2
        any(mask) && (F += wall_force(s, mask) / 2.0^(l * (D - 1)))
    end
    return F
end

function Base.show(io::IO, sim::RefinedSimulation{D}) where {D}
    nl = length(sim.levels)
    print(io, "RefinedSimulation(", nl, " levels: ", join((join(size(s.flags), "×") for s in sim.levels), ", "), ", ",
          sum(l -> 2^(l - 1) * length(sim.levels[l].flags), 1:nl), " node updates per step)")
end

export RefinedSimulation, node_coordinates, active_nodes
