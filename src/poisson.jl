# Poisson equation on the lattice of the flow (issue #104): the electric potential of
# Nernst-Planck-Poisson (#105) and similar elliptic problems.
#
#     -ε ∇²ψ = f
#
# Discretization. The unknowns are the values at the fluid nodes of the same node-centred lattice as
# `Simulation` and `ScalarField` (spacing 1, lattice units). The operator is the second-order 5-point
# (2D) / 7-point (3D) difference, written in finite-volume form: each fluid node is a cell, each axial
# link to a neighbour is a face. Per face of fluid node `I` towards neighbour `J`:
#
# - `J` fluid: `ψ_I - ψ_J` (unit face, unit distance)
# - `J` solid with a fixed value `ψ_w` (`wall_value`, Dirichlet): the wall lies at distance `δ` from `I`
#   along the link (`δ = 1/2`, halfway, unless wall distances come from a `shape`), and the face
#   difference is `(ψ_I - ψ_w) / δ`. The coefficient goes to the diagonal and `ψ_w / δ` to the right
#   side, so the matrix stays symmetric. With `δ` from a shape this is the symmetric discretization of
#   Gibou, Fedkiw, Cheng and Kang, "A second-order-accurate symmetric discretization of the Poisson
#   equation on irregular domains", J. Comput. Phys. 176, 205–227 (2002), second order in `ψ`
#   (bibliographic data checked against Crossref; the formula was not checked against the paper.
#   Verified here on a disk and a sphere, scripts/37_poisson.jl)
# - `J` solid with a given flux `j` (`wall_flux`, Neumann; a surface charge for the potential): `j` enters
#   the cell through the face; `j = -ε ∂ψ/∂n` with `n` the normal into the fluid, the same convention as
#   the flux of `ScalarField` (`-κ ∇φ` into the fluid). A solid node without either is a zero-flux wall
#   (`j = 0`), as for `ScalarField`
#
# The edges of the domain are periodic. The matrix `A` (diagonal: number of fluid neighbours plus the
# wall coefficients; off-diagonal: -1 between fluid neighbours) is symmetric positive (semi)definite, and
# the system `A ψ = f/ε + b_wall` is solved by conjugate gradients with the Jacobi preconditioner. All
# the work is done by KernelAbstractions kernels and runs on GPUs as it is.
#
# Without any fixed value in a connected part of the fluid, `A` is singular there (constants are in its
# null space; a periodic box, or walls that all give a flux). The mean of the right side over that part
# is then removed, the analogue of a uniform neutralizing background (and of dropping the k = 0 mode in
# a Fourier solver), and the potential is fixed by a zero mean over that part. Only one such part is
# allowed.
#
# Reductions (dot products) are done in two stages without allocation: a kernel writes partial sums to
# a small buffer the solver owns (contiguous chunks on the CPU, strided on GPUs so that reads coalesce),
# and the host adds them. On the CPU the partial sums are kept in Float64.

# ---- the interface between a Poisson solver and its users (issue #150) ----
# `NernstPlanckPoisson` (electrokinetics.jl) uses only the methods listed in the docstring below, so
# another solver (a finite-element one, #149) can take the place of `PoissonSolver`. If the
# electrochemistry (this file and electrokinetics.jl) moves to a package of its own one day, the
# abstract type and the functions of the interface go with it, and external solvers then extend
# `solve_poisson!` and `electric_field!` of that package instead of `LatticeBoltzmann` (`issolid`
# stays here): a breaking change for them, to be announced.

"""
    AbstractPoissonSolver{D,T}

Supertype of the solvers of `-ε ∇²ψ = f` that [`NernstPlanckPoisson`](@ref) can use for the electric
potential. [`PoissonSolver`](@ref) (finite differences on the lattice, conjugate gradients) is the
solver of the package; another one (for example a finite-element solver with a non-uniform
permittivity or body-fitted walls) is plugged in by subtyping `AbstractPoissonSolver{D,T}` and adding
the methods below. `D` is the dimension of the lattice and `T` the precision of the ions.

The solver works on the nodes of the lattice of the ions and the flow: `ψ`, `f` and `E` are arrays of
the shape of that lattice, whatever the solver does inside (it may interpolate to and from a mesh of
its own).

# Required methods
- `Base.size(s)`: the size of the lattice, an `NTuple{D,Int}`.
- `LatticeBoltzmann.issolid(s)`: the solid nodes, an `AbstractArray{Bool}` on the host.
  `NernstPlanckPoisson` requires them to be the solid nodes of every ion and of the flow.
- `LatticeBoltzmann.solve_poisson!(s, ψ, f; tol)`: solve for the source `f` (the charge density, zero
  on solid nodes) and overwrite `ψ` with the potential. `f` is only read: `NernstPlanckPoisson` uses
  the same array for the force on the flow, so the solver must not change it (copy it to remove a
  mean, for example). On entry `ψ` holds the last solution (zero at the first call), a warm start
  that the solver may ignore. `tol` (a `Float64`) is passed only when it is given to
  `NernstPlanckPoisson`, so a solver without a tolerance need not accept it. Returns a `NamedTuple`
  with at least the keys `converged::Bool` and `residual::Real` (a relative residual, reported in the
  warning when `converged` is `false`). `iterations` and `background` (the charge removed in a
  singular problem) are recommended, as [`solve_poisson!`](@ref) of `PoissonSolver` returns them.
  `NernstPlanckPoisson` keeps the last result in its field `poisson_stats`.
- `LatticeBoltzmann.electric_field!(E, s, ψ)`: write the field `E = -∇ψ` at the nodes into `E`, of
  shape `(dims..., D)`, and return `E`. Every entry must be overwritten: finite values at the fluid
  nodes and zero at the solid nodes, as [`electric_field!`](@ref) of `PoissonSolver` does.
  `NernstPlanckPoisson` adds its applied field to `E` in place after each call (at every node), so
  entries left from the last call would accumulate it.

The first three methods are those of a Poisson solver in general; `electric_field!` is what
`NernstPlanckPoisson` needs in addition. Both `solve_poisson!` and `electric_field!` must have
finished writing when they return (a solver that runs on its own GPU stream synchronizes).

The methods of `issolid`, `solve_poisson!` and `electric_field!` extend the functions of
`LatticeBoltzmann`, so they are defined with the module name (`LatticeBoltzmann.issolid(s::MySolver) = …`).

# Arrays and backends
`NernstPlanckPoisson` allocates `ψ`, `f` and `E` like the distributions of the ions: precision `T`,
and the backend of the ions (device arrays for ions on a GPU). The methods must accept such arrays and
write their results into them in place; a solver that works on the host copies them
(`Array(f)`, then `copyto!(ψ, ψ_host)`). The same three arrays are passed at construction and then
every `poisson_interval` steps, so a solver may keep host buffers between calls. (The backend check
of `NernstPlanckPoisson`, that the ions are on the backend of the solver, applies to `PoissonSolver`
only.)

# What stays with the solver
The permittivity, the boundary conditions of `ψ` (wall potentials, surface charges) and how they are
changed are the solver's alone: `NernstPlanckPoisson` never reads them. ([`set_wall_value!`](@ref)
and [`set_wall_flux!`](@ref) are methods of `PoissonSolver`.)

# Example
A solver that forwards to a `PoissonSolver` and counts the solves:
```julia
mutable struct CountingPoisson{D,T,S<:PoissonSolver{D,T}} <: AbstractPoissonSolver{D,T}
    const inner::S
    solves::Int
end
CountingPoisson(inner::PoissonSolver{D,T}) where {D,T} = CountingPoisson{D,T,typeof(inner)}(inner, 0)
Base.size(s::CountingPoisson) = size(s.inner)
LatticeBoltzmann.issolid(s::CountingPoisson) = issolid(s.inner)
function LatticeBoltzmann.solve_poisson!(s::CountingPoisson, ψ, f; kwargs...)
    s.solves += 1
    return solve_poisson!(s.inner, ψ, f; kwargs...)
end
LatticeBoltzmann.electric_field!(E, s::CountingPoisson, ψ) = electric_field!(E, s.inner, ψ)

sys = NernstPlanckPoisson(sim, ions, CountingPoisson(PoissonSolver(sim; ε, wall_value = 1.0)))
```
The manual page on the Poisson equation, [Plugging in another solver](@ref poisson-interface), has
a solver that does not use `PoissonSolver` at all.
"""
abstract type AbstractPoissonSolver{D,T<:AbstractFloat} end

Base.eltype(::AbstractPoissonSolver{D,T}) where {D,T} = T

# Whether the arrays of a field can be passed to the solver directly. A solver of the interface accepts
# arrays of any backend (it copies them if it needs to); `PoissonSolver` requires its own backend.
_poisson_backend_matches(::AbstractPoissonSolver, field) = true

# Kinds of nodes for the Poisson solver (per node, the shape of the lattice)
const PW_FLUID = 0x00
const PW_FLUX = 0x01    # solid node: given flux into the fluid (zero for a plain wall). The value holds `j`
const PW_VALUE = 0x02   # solid node: fixed value. The value holds `ψ_w`

# Smallest wall distance taken from a shape (a wall closer than this to a node is moved to this distance;
# it only keeps the diagonal finite)
const POISSON_MIN_DISTANCE = 1e-3

# The axial direction `k` (1 to 2D): +e₁, -e₁, +e₂, -e₂, ...
@inline function poisson_axis(::Val{D}, k::Int) where {D}
    a = (k + 1) >> 1
    s = ifelse(isodd(k), 1, -1)
    return SVector{D,Int}(ntuple(d -> ifelse(d == a, s, 0), Val(D)))
end

# Distance from node `I` to the wall along direction `k`: halfway without wall distances
@inline poisson_distance(::Nothing, I, k, ::Type{T}) where {T} = T(1) / 2
@inline poisson_distance(dist::AbstractArray, I, k, ::Type{T}) where {T} = @inbounds dist[I, k]

"""
    PoissonSolver(dims; ε = 1, T = Float32, backend = CPU(), solid, wall_value, wall_flux, shape, grid)
    PoissonSolver(sim::Simulation; ε = 1, wall_value, wall_flux, interpolated)
    PoissonSolver(field::ScalarField; ε = 1, wall_value, wall_flux)

A solver for the Poisson equation `-ε ∇²ψ = f` on the lattice of the flow, for example the electric
potential `ψ` of a charge density `f = ρ_e` with permittivity `ε`. Everything is in lattice units (node
spacing 1). Solve with [`solve_poisson!`](@ref) and get the field `E = -∇ψ` with
[`electric_field!`](@ref).

The first form owns a domain of size `dims` (one to three dimensions). The second and third forms take
the size, precision, backend and solid nodes of a `Simulation` or a `ScalarField`, so that `ψ`, the
concentrations and the force on the flow live on the same nodes.

The unknowns are the values at the fluid nodes; the operator is the second-order 5-point (2D) / 7-point
(3D) difference. The edges of the domain are periodic, walls lie halfway between a solid node and a fluid
node (as for `Simulation` and `ScalarField`). The system is symmetric and solved by conjugate gradients
with the Jacobi preconditioner, in kernels that run on any KernelAbstractions backend.

# Keyword arguments
- `ε = 1`: permittivity (a positive number, uniform)
- `wall_value`: fixed value (Dirichlet) on walls, at the wall position. As for `ScalarField`: a function of
  the indices, evaluated on solid nodes, that returns the value or `nothing` (no fixed value); an array of
  the shape of the lattice (`nothing` or `NaN` for none); or a number for every solid node
- `wall_flux`: given flux through walls (Neumann), given in the same ways: `j = -ε ∂ψ/∂n` with `n` the
  normal into the fluid, per unit wall area. For the potential this is the surface charge density of the
  wall. Solid nodes without `wall_value` or `wall_flux` are zero-flux walls (an uncharged insulator)

First form only:
- `T = Float32`: precision
- `backend = CPU()`: KernelAbstractions backend
- `solid`: solid nodes, a `Bool` array or a function of the indices returning a `Bool`
- `shape`, `grid = Grid(dims)` (2D and 3D): a shape whose inside is solid (added to `solid`). The distance
  from each fluid node to the surface along the axes is used for `wall_value` (second order on curved
  walls instead of first order with staircase walls); `wall_flux` is still applied on the faces of the
  staircase

Second form only:
- `interpolated`: use the wall distances of a `Simulation` built with `shape` (default when it has them),
  so that the walls of `ψ` are where the walls of the flow are. `false` uses halfway walls

# Boundary conditions
- `wall_value`: the face between a fluid node and the wall contributes `(ψ_I - ψ_w)/δ`, `δ = 1/2` for a
  halfway wall. Second order: for a uniform `f` between two flat walls the discrete solution is the
  exact parabola plus `f/(8ε)` (lattice units), so the error falls as the square of the spacing.
- `wall_flux`: the flux enters the node through the face; exact on flat walls along the axes. On
  staircase (curved) walls every face of the staircase counts with unit area, so the total charge of
  a curved wall is larger than `j` times its true area (by about 4/π on a circle); give the flux per
  face accordingly if the total matters.
- No condition in a connected part of the fluid (a periodic box, or only fluxes): the problem is
  singular there. The mean of the right side over that part is removed (a uniform neutralizing
  background, reported as `background` by `solve_poisson!`) and `ψ` has zero mean over it. Two or more
  such parts (for example a closed pocket of fluid besides a periodic channel) are rejected.

Change the conditions later with [`set_wall_value!`](@ref) and [`set_wall_flux!`](@ref).
Not available for `DistributedSimulation` (MPI).

`PoissonSolver` is the default [`AbstractPoissonSolver`](@ref): [`NernstPlanckPoisson`](@ref) takes
it or any other solver of that interface.

# Example
Potential between two plates (`ψ = 0` at the bottom, `ψ = 1` at the top) with a uniform charge:
```julia
n = 34
solver = PoissonSolver((4, n); T = Float64, solid = (i, j) -> j == 1 || j == n,
                       wall_value = (i, j) -> j == n ? 1.0 : 0.0)
ψ = zeros(4, n)
stats = solve_poisson!(solver, ψ, 1e-3)     # f = 1e-3 everywhere
E = zeros(4, n, 2)
electric_field!(E, solver, ψ)
```
"""
mutable struct PoissonSolver{D,T<:AbstractFloat,B,AR<:AbstractArray{T,D},AK<:AbstractArray{UInt8,D},
                             AW<:Union{Nothing,AbstractArray{T}},AP<:AbstractArray,R<:AbstractFloat} <: AbstractPoissonSolver{D,T}
    const backend::B
    const ε::T
    ## Solid flags (`SOLID`), possibly shared with a `Simulation`
    const flags::AK
    ## Per node: kind (`PW_*`) and value of the walls (fixed value or flux on solid nodes)
    const kind::AK
    const value::AR
    ## Diagonal of the matrix and its inverse (the Jacobi preconditioner; zero on solid nodes), and the
    ## contribution of the walls to the right side (`ψ_w/δ` and `j/ε` summed over the faces of a node)
    const diag::AR
    const invdiag::AR
    const bwall::AR
    ## 1 on the nodes of the connected part of the fluid without any fixed value (0 elsewhere), and its
    ## number of nodes (0: none, the system is regular)
    const floating::AR
    nfloating::Int
    ## Wall distances per node and axial direction, `(dims..., 2D)` (`nothing`: halfway)
    const dist::AW
    ## Work arrays of the iteration
    const x::AR
    const b::AR
    const r::AR
    const p::AR
    const Ap::AR
    ## Partial sums of the reductions on the device, `(P, 4)`, and their copy on the host
    const partial::AP
    const partial_host::Matrix{R}
    ## > 0: length of the contiguous chunk of each partial sum (CPU); 0: strided (GPUs)
    const chunk::Int
    ## The conditions as given, on the host (NaN: none), to rebuild the operator in `set_wall_value!`
    const spec_value::Array{Float64,D}
    const spec_flux::Array{Float64,D}
    const flags_host::Array{UInt8,D}
    const dist_host::Union{Nothing,Array{Float64}}
end

function PoissonSolver(dims; ε::Real = 1, T::Type{<:AbstractFloat} = Float32, backend = CPU(),
                       solid = nothing, wall_value = nothing, wall_flux = nothing, shape = nothing,
                       grid = nothing)
    D = length(dims)
    1 <= D <= 3 || throw(ArgumentError("dims must have one to three entries: $dims"))
    sz = ntuple(d -> Int(dims[d]), D)
    all(>(0), sz) || throw(ArgumentError("dims must be positive integers: $sz"))
    solid isa AbstractArray && size(solid) != sz &&
        throw(ArgumentError("the size of solid $(size(solid)) does not match dims $sz"))
    usersolid = solid === nothing ? falses(sz) : [Bool(_at(solid, I)) for I in CartesianIndices(sz)]
    dist = nothing
    if shape === nothing
        grid === nothing || throw(ArgumentError("grid is only used together with shape"))
        mask = usersolid
    else
        D >= 2 || throw(ArgumentError("shape needs a two- or three-dimensional lattice"))
        grid = grid === nothing ? Grid(sz) : grid
        _isgrid(grid, Val(D)) && size(grid) == sz ||
            throw(ArgumentError("the size of grid $(size(grid)) does not match dims $sz"))
        shape isa AbstractShape && !(shape isa AbstractShape{D}) &&
            throw(ArgumentError("the dimension of shape does not match the dimension $D of the lattice"))
        shape isa AbstractShape || D == 3 ||
            throw(ArgumentError("a mesh shape needs a three-dimensional lattice"))
        mask = _shape_mask(shape, grid) .| usersolid
    end
    flags = [mask[I] ? SOLID : FLUID for I in CartesianIndices(sz)]
    if shape !== nothing
        lat = D == 2 ? D2Q5() : D3Q7()
        qw = _wall_distances(Float64, shape, grid, flags, solid === nothing ? nothing : usersolid, lat)
        dist = _poisson_axial_distances(qw, velocities(lat), sz)
    end
    return _poisson_solver(T, backend, ε, flags, nothing, wall_value, wall_flux, dist)
end

function PoissonSolver(sim::Simulation{D,Q,T}; ε::Real = 1, wall_value = nothing, wall_flux = nothing,
                       interpolated::Bool = !isempty(sim.qw)) where {D,Q,T}
    flags = Array(sim.flags)
    dist = nothing
    if interpolated
        isempty(sim.qw) && throw(ArgumentError(
            "interpolated = true needs a Simulation with wall distances (built with shape)"))
        dist = _poisson_axial_distances(Array(sim.qw), velocities(sim.lattice), size(flags))
    end
    return _poisson_solver(T, sim.backend, ε, flags, sim.flags, wall_value, wall_flux, dist)
end

function PoissonSolver(field::ScalarField{D,Q,T}; ε::Real = 1, wall_value = nothing, wall_flux = nothing) where {D,Q,T}
    _check_halfway_walls(field, "PoissonSolver(field)")
    _check_no_capacity(field, "PoissonSolver(field)")
    return _poisson_solver(T, field.backend, ε, Array(field.flags), field.flags, wall_value, wall_flux, nothing)
end

# The distances along the axial directions `k` (`poisson_axis`) from wall distances `qw[I, q]` stored per
# lattice direction `q` (the distance from `I` to the wall when the node `I - c_q` is solid).
function _poisson_axial_distances(qw::Array, c, sz::NTuple{D,Int}) where {D}
    dist = fill(0.5, sz..., 2D)
    for k in 1:2D
        e = poisson_axis(Val(D), k)
        q = findfirst(==(-e), c)
        q === nothing && throw(ArgumentError("the lattice has no axial direction $(Tuple(e))"))
        for I in CartesianIndices(sz)
            dist[I, k] = max(Float64(qw[I, q]), POISSON_MIN_DISTANCE)
        end
    end
    return dist
end

# The conditions as given, evaluated on the solid nodes (NaN: none)
function _poisson_spec(flags::Array{UInt8,D}, wall_value, wall_flux) where {D}
    sz = size(flags)
    _check_boundary_size("wall_value", wall_value, sz)
    _check_boundary_size("wall_flux", wall_flux, sz)
    wv, wf = fill(NaN, sz), fill(NaN, sz)
    for I in CartesianIndices(flags)
        flags[I] == SOLID || continue
        wall_value === nothing || (wv[I] = _boundary_at("wall_value", wall_value, I))
        wall_flux === nothing || (wf[I] = _boundary_at("wall_flux", wall_flux, I))
        isnan(wv[I]) || isnan(wf[I]) || throw(ArgumentError(
            "both wall_value and wall_flux are given for the solid node $(Tuple(I))"))
    end
    _warn_misplaced("wall_value", wall_value, flags, true, any(!isnan, wv))
    _warn_misplaced("wall_flux", wall_flux, flags, true, any(!isnan, wf))
    return wv, wf
end

# The operator on the host (Float64): kinds and values of the nodes, the diagonal, the contribution of
# the walls to the right side, and the connected part of the fluid without a fixed value.
function _poisson_operator(flags::Array{UInt8,D}, wv, wf, dist, ε) where {D}
    sz = size(flags)
    kind, value = fill(PW_FLUID, sz), zeros(sz)
    for I in CartesianIndices(sz)
        flags[I] == SOLID || continue
        if isnan(wv[I])
            kind[I], value[I] = PW_FLUX, isnan(wf[I]) ? 0.0 : wf[I]
        else
            kind[I], value[I] = PW_VALUE, wv[I]
        end
    end
    diag, bwall = zeros(sz), zeros(sz)
    anchored = falses(sz)   # the node has a face with a fixed value
    for I in CartesianIndices(sz), k in 1:2D
        flags[I] == SOLID && continue
        J = upstream(I, -poisson_axis(Val(D), k), sz)
        if flags[J] != SOLID
            ## (along an axis of size 1 the neighbour is the node itself: counted here and subtracted in
            ## `poisson_apply`, which cancels; only the Jacobi scaling sees the larger diagonal)
            diag[I] += 1
        elseif kind[J] == PW_VALUE
            δ = poisson_distance(dist, I, k, Float64)
            diag[I] += 1 / δ
            bwall[I] += value[J] / δ
            anchored[I] = true
        else
            bwall[I] += value[J] / ε
        end
    end
    floating, nfloating = _poisson_floating(flags, anchored)
    return kind, value, diag, bwall, floating, nfloating
end

# Connected parts of the fluid (through the axial faces, across the periodic edges) that have no face with
# a fixed value. Returns a mask of that part and its number of nodes; more than one such part is an error.
function _poisson_floating(flags::Array{UInt8,D}, anchored::BitArray{D}) where {D}
    sz = size(flags)
    label = zeros(Int, sz)
    floating = zeros(sz)
    nfloating, nparts = 0, 0
    stack = CartesianIndex{D}[]
    part = CartesianIndex{D}[]
    ncomp = 0
    for I0 in CartesianIndices(sz)
        (flags[I0] == SOLID || label[I0] != 0) && continue
        ncomp += 1
        label[I0] = ncomp
        push!(stack, I0)
        empty!(part)
        isanchored = false
        while !isempty(stack)
            I = pop!(stack)
            push!(part, I)
            isanchored |= anchored[I]
            for k in 1:2D
                J = upstream(I, -poisson_axis(Val(D), k), sz)
                (flags[J] == SOLID || label[J] != 0) && continue
                label[J] = ncomp
                push!(stack, J)
            end
        end
        isanchored && continue
        nparts += 1
        nparts > 1 && throw(ArgumentError(
            "the fluid has more than one connected part without a fixed value (wall_value): the potential " *
            "of each such part is undetermined. Give a wall_value in each part, or make the isolated part solid " *
            "(parts are connected through the faces of the 5-/7-point stencil, not through diagonals)"))
        for I in part
            floating[I] = 1
        end
        nfloating = length(part)
    end
    return floating, nfloating
end

function _poisson_solver(::Type{T}, backend, ε, flagsh::Array{UInt8,D}, shared_flags, wall_value, wall_flux,
                         disth) where {T,D}
    ε isa Real && isfinite(ε) && ε > 0 || throw(ArgumentError("ε must be a positive finite number: $ε"))
    isfinite(T(ε)) && T(ε) > 0 || throw(ArgumentError("ε = $ε cannot be represented in precision $T"))
    sz = size(flagsh)
    wv, wf = _poisson_spec(flagsh, wall_value, wall_flux)
    ## the permittivity as stored (rounded to T), so that set_wall_value! rebuilds the same operator
    kind, value, diag, bwall, floating, nfloating = _poisson_operator(flagsh, wv, wf, disth, Float64(T(ε)))
    all(isfinite, T.(value)) && all(isfinite, T.(bwall)) ||
        throw(ArgumentError("the boundary values are not finite in precision $T"))
    dev(A) = _to_device(backend, A)
    flags = shared_flags === nothing ? dev(flagsh) : shared_flags
    invdiag = [d > 0 ? 1 / d : 0.0 for d in diag]
    dist = disth === nothing ? nothing : dev(T.(disth))
    zero_array() = (A = KA.allocate(backend, T, sz); fill!(A, zero(T)); A)
    ## Reductions: contiguous chunks with Float64 sums on the CPU, strided T sums on GPUs
    cpu = backend isa CPU
    R = cpu ? Float64 : T
    n = prod(sz)
    P = cpu ? 4 * max(Threads.nthreads(), 1) : 4096
    chunk = cpu ? cld(n, P) : 0
    partial = KA.allocate(backend, R, (P, 4))
    fill!(partial, zero(R))
    x = zero_array()
    return PoissonSolver{D,T,typeof(backend),typeof(x),typeof(flags),typeof(dist),typeof(partial),R}(
        backend, T(ε), flags, dev(kind), dev(T.(value)), dev(T.(diag)), dev(T.(invdiag)), dev(T.(bwall)),
        dev(T.(floating)), nfloating, dist, x, zero_array(), zero_array(), zero_array(), zero_array(),
        partial, zeros(R, P, 4), chunk, wv, wf, copy(flagsh), disth)
end

PoissonSolver(::DistributedSimulation; kwargs...) = throw(ArgumentError(
    "PoissonSolver does not support DistributedSimulation (MPI) yet; solve on a single rank"))

Base.size(s::PoissonSolver) = size(s.flags)
_poisson_backend_matches(s::PoissonSolver, field) = typeof(field.backend) == typeof(s.backend)

function Base.show(io::IO, s::PoissonSolver{D,T}) where {D,T}
    print(io, "PoissonSolver(", join(size(s), "×"), ", ", T, ", ε = ", s.ε,
          s.dist === nothing ? "" : ", wall distances", s.nfloating > 0 ? ", singular (mean removed)" : "",
          ", ", nameof(typeof(s.backend)), ")")
end

"""
    issolid(solver::PoissonSolver)

The solid nodes as a `Bool` array on the host.
"""
issolid(s::PoissonSolver) = s.flags_host .== SOLID

# ---- changing the boundary conditions ----

function _commit_poisson!(s::PoissonSolver{D,T}, wv, wf) where {D,T}
    kind, value, diag, bwall, floating, nfloating = _poisson_operator(s.flags_host, wv, wf, s.dist_host,
                                                                      Float64(s.ε))
    all(isfinite, T.(value)) && all(isfinite, T.(bwall)) ||
        throw(ArgumentError("the boundary values are not finite in precision $T"))
    s.spec_value .= wv
    s.spec_flux .= wf
    copyto!(s.kind, kind)
    copyto!(s.value, T.(value))
    copyto!(s.diag, T.(diag))
    copyto!(s.invdiag, T.([d > 0 ? 1 / d : 0.0 for d in diag]))
    copyto!(s.bwall, T.(bwall))
    copyto!(s.floating, T.(floating))
    s.nfloating = nfloating
    return s
end

"""
    set_wall_value!(solver::PoissonSolver, wall_value)

Replace the fixed values of the walls, given as in the constructor and evaluated on every solid node:
a number makes the node a wall of that value (also if it had a flux), `nothing` takes the fixed value
away (the node keeps its flux if it has one, otherwise it becomes a zero-flux wall). `wall_value =
nothing` takes all fixed values away. For example the
potential of an electrode that changes in time. The operator is rebuilt on the host and copied.
"""
function set_wall_value!(s::PoissonSolver, wall_value)
    _check_boundary_size("wall_value", wall_value, size(s.flags_host))
    wv, wf = copy(s.spec_value), copy(s.spec_flux)
    for I in CartesianIndices(s.flags_host)
        s.flags_host[I] == SOLID || continue
        v = wall_value === nothing ? NaN : _boundary_at("wall_value", wall_value, I)
        wv[I] = v
        isnan(v) || (wf[I] = NaN)
    end
    return _commit_poisson!(s, wv, wf)
end

"""
    set_wall_flux!(solver::PoissonSolver, wall_flux)

Replace the fluxes (surface charges) of the walls, given as in the constructor and evaluated on every
solid node: a number makes the node a wall with that flux (also if it had a fixed value), `nothing` takes
the flux away (the node keeps its fixed value if it has one, otherwise it becomes a zero-flux wall).
`wall_flux = nothing` takes all fluxes away. The operator is rebuilt on the host and copied.
"""
function set_wall_flux!(s::PoissonSolver, wall_flux)
    _check_boundary_size("wall_flux", wall_flux, size(s.flags_host))
    wv, wf = copy(s.spec_value), copy(s.spec_flux)
    for I in CartesianIndices(s.flags_host)
        s.flags_host[I] == SOLID || continue
        v = wall_flux === nothing ? NaN : _boundary_at("wall_flux", wall_flux, I)
        wf[I] = v
        isnan(v) || (wv[I] = NaN)
    end
    return _commit_poisson!(s, wv, wf)
end

# ---- operations on a node ----

"""
    poisson_apply(p, flags, diag, I)

The matrix of the Poisson solver applied to `p` at node `I`: `diag[I] p[I] - Σ p[J]` over the axial
neighbours `J` that are fluid nodes (zero on solid nodes). Values of `p` on solid nodes are never used.
"""
@inline function poisson_apply(p::AbstractArray{T,D}, flags, diag, I::CartesianIndex{D}) where {T,D}
    sz = size(flags)
    s = ntuple(Val(2D)) do k
        @inline
        J = upstream(I, -poisson_axis(Val(D), k), sz)
        @inbounds ifelse(flags[J] == SOLID, zero(T), p[J])
    end
    @inbounds v = diag[I] * p[I] - tuplesum(s)
    return @inbounds ifelse(flags[I] == SOLID, zero(T), v)
end

# The derivative at a node from its two sides along one axis. A side is either a value `v` at distance
# `h` (a fluid neighbour, `h = 1`, or a wall with a fixed value) or a slope `v = ∂ψ/∂x` at distance `h` (a
# wall with a flux). The derivative is that of the parabola through the node and the two sides: second
# order also next to walls.
@inline function poisson_derivative(ψ0::T, vm::T, hm::T, valm::Bool, vp::T, hp::T, valp::Bool) where {T}
    ## value on both sides
    d_vv = (hm^2 * (vp - ψ0) + hp^2 * (ψ0 - vm)) / (hp * hm * (hp + hm))
    ## value on the minus side, slope on the plus side
    b_vs = (vm - ψ0 + vp * hm) / (hm * (2hp + hm))
    d_vs = vp - 2hp * b_vs
    ## slope on the minus side, value on the plus side
    b_sv = (vp - ψ0 - vm * hp) / (hp * (2hm + hp))
    d_sv = vm + 2hm * b_sv
    ## slope on both sides
    d_ss = (vp * hm + vm * hp) / (hp + hm)
    return ifelse(valm, ifelse(valp, d_vv, d_vs), ifelse(valp, d_sv, d_ss))
end

# One side of node `I` along direction `k`: (value or slope, distance, is a value)
@inline function poisson_side(ψ::AbstractArray{T,D}, flags, kind, value, dist, invε::T, I, k) where {T,D}
    sz = size(flags)
    e = poisson_axis(Val(D), k)
    J = upstream(I, -e, sz)
    fluid = @inbounds flags[J] != SOLID
    isvalue = @inbounds kind[J] == PW_VALUE
    ## wall distances apply to fixed values only: fluxes enter through the faces of the staircase
    h = ifelse(fluid, one(T), ifelse(isvalue, poisson_distance(dist, I, k, T), T(1) / 2))
    ## slope ∂ψ/∂x_a at a flux wall: `j = -ε ∂ψ/∂n` with `n` into the fluid, `n = -e`
    sgn = T(sum(e))
    v = @inbounds ifelse(fluid, ψ[J], ifelse(isvalue, value[J], sgn * value[J] * invε))
    return v, h, fluid | isvalue
end

"""
    poisson_gradient(ψ, flags, kind, value, dist, invε, I, a)

The derivative `∂ψ/∂x_a` at the fluid node `I`. Central difference between fluid neighbours. Next to a
wall with a fixed value, the one-sided second-order difference through the node and the next two fluid
nodes away from the wall (the discrete solution is shifted by `O(h²)` near such a wall, by a constant
along a flat wall, and a difference that mixed in the exact wall value would turn that shift into a
first-order error of the field). Next to a wall with a flux, the parabola through the node, the fluid
node on the other side and the slope `-j/ε` at the wall. Where a side lacks those fluid nodes (gaps of
one or two nodes), the parabola through whatever the two sides give (values at their distances, wall
slopes).
"""
@inline function poisson_gradient(ψ::AbstractArray{T,D}, flags, kind, value, dist, invε::T,
                                  I::CartesianIndex{D}, a::Int) where {T,D}
    sz = size(flags)
    e = poisson_axis(Val(D), 2a - 1)
    Jp, Jm = upstream(I, -e, sz), upstream(I, e, sz)
    Jpp, Jmm = upstream(Jp, -e, sz), upstream(Jm, e, sz)
    vp, hp, valp = poisson_side(ψ, flags, kind, value, dist, invε, I, 2a - 1)
    vm, hm, valm = poisson_side(ψ, flags, kind, value, dist, invε, I, 2a)
    @inbounds begin
        ψ0 = ψ[I]
        fp, fm = flags[Jp] != SOLID, flags[Jm] != SOLID
        fpp, fmm = flags[Jpp] != SOLID, flags[Jmm] != SOLID
        general = poisson_derivative(ψ0, vm, hm, valm, vp, hp, valp)
        forward = (-3ψ0 + 4ψ[Jp] - ψ[Jpp]) / 2
        backward = (3ψ0 - 4ψ[Jm] + ψ[Jmm]) / 2
    end
    useforward = !fm & valm & fp & fpp    # a wall with a fixed value on the minus side
    usebackward = !fp & valp & fm & fmm   # and on the plus side
    return ifelse(usebackward, backward, ifelse(useforward, forward, general))
end

# ---- kernels ----

@kernel inbounds = true function poisson_apply_kernel!(y, @Const(p), @Const(flags), @Const(diag))
    I = @index(Global, Cartesian)
    y[I] = poisson_apply(p, flags, diag, I)
end

# r = b - A x on fluid nodes, 0 on solid nodes
@kernel inbounds = true function poisson_residual_kernel!(r, @Const(b), @Const(x), @Const(flags), @Const(diag))
    I = @index(Global, Cartesian)
    r[I] = ifelse(flags[I] == SOLID, zero(eltype(r)), b[I] - poisson_apply(x, flags, diag, I))
end

# The right side `f/ε + b_wall` in place of `f` (zero on solid nodes); the initial guess is zeroed on solid
# nodes (it may hold anything there, NaN included)
@kernel inbounds = true function poisson_rhs_kernel!(b, x, @Const(flags), @Const(bwall), invε)
    I = @index(Global, Cartesian)
    solid = flags[I] == SOLID
    T = eltype(b)
    b[I] = ifelse(solid, zero(T), b[I] * invε + bwall[I])
    x[I] = ifelse(solid, zero(T), x[I])
end

# The result: the mean over the singular part removed, wall values on solid nodes with a fixed value,
# zero on other solid nodes
@kernel inbounds = true function poisson_finish_kernel!(x, @Const(flags), @Const(kind), @Const(value),
                                                        @Const(floating), shift)
    I = @index(Global, Cartesian)
    T = eltype(x)
    v = ifelse(flags[I] == SOLID, zero(T), x[I] - shift * floating[I])
    x[I] = ifelse(kind[I] == PW_VALUE, value[I], v)
end

@kernel inbounds = true function poisson_field_kernel!(E, @Const(ψ), @Const(flags), @Const(kind), @Const(value),
                                                       dist, invε)
    I = @index(Global, Cartesian)
    T = eltype(E)
    solid = flags[I] == SOLID
    for a in 1:ndims(ψ)
        E[I, a] = ifelse(solid, zero(T), -poisson_gradient(ψ, flags, kind, value, dist, invε, I, a))
    end
end

# The range of linear indices of partial sum `i`: a contiguous chunk, or every `P`-th index from `i`
@inline _partial_range(i, n, chunk, P) =
    chunk > 0 ? ((i - 1) * chunk + 1, 1, min(i * chunk, n)) : (i, P, n)

# partial[i, 1] = Σ a b over the indices of `i`
@kernel inbounds = true function poisson_dot_kernel!(partial, @Const(a), @Const(b), n, chunk, P)
    i = @index(Global)
    R = eltype(partial)
    lo, st, hi = _partial_range(i, n, chunk, P)
    acc = zero(R)
    j = lo
    while j <= hi
        acc += R(a[j]) * R(b[j])
        j += st
    end
    partial[i, 1] = acc
end

@inline _mask_at(::Nothing, j, ::Type{R}) where {R} = zero(R)
@inline _mask_at(m::AbstractArray, j, ::Type{R}) where {R} = R(@inbounds m[j])

# x += α p, r -= α Ap, and the partial sums of r M⁻¹ r and r r; with the mask of the singular part, also
# of r and M⁻¹ r over it (to remove the constant from r, see `solve_poisson!`)
@kernel inbounds = true function poisson_update_kernel!(partial, x, r, @Const(p), @Const(Ap), @Const(invdiag),
                                                        mask, α, n, chunk, P)
    i = @index(Global)
    R = eltype(partial)
    lo, st, hi = _partial_range(i, n, chunk, P)
    rz, rr, rm, rmz = zero(R), zero(R), zero(R), zero(R)
    j = lo
    while j <= hi
        x[j] += α * p[j]
        rj = r[j] - α * Ap[j]
        r[j] = rj
        z = R(rj) * R(invdiag[j])
        rz += R(rj) * z
        rr += R(rj) * R(rj)
        mj = _mask_at(mask, j, R)
        rm += mj * R(rj)
        rmz += mj * z
        j += st
    end
    partial[i, 1] = rz
    partial[i, 2] = rr
    partial[i, 3] = rm
    partial[i, 4] = rmz
end

# r -= m mask (the constant over the singular part) and p = M⁻¹ r + β p
@kernel inbounds = true function poisson_direction_kernel!(p, r, @Const(invdiag), @Const(mask), m, β)
    I = @index(Global, Cartesian)
    rI = r[I] - m * mask[I]
    r[I] = rI
    p[I] = invdiag[I] * rI + β * p[I]
end

# Σ (diag x)², from the inverse of the diagonal (zero on solid nodes)
@kernel inbounds = true function poisson_scale_kernel!(partial, @Const(x), @Const(invdiag), n, chunk, P)
    i = @index(Global)
    R = eltype(partial)
    lo, st, hi = _partial_range(i, n, chunk, P)
    xx = zero(R)
    j = lo
    while j <= hi
        m = R(invdiag[j])
        dx = ifelse(m > 0, R(x[j]) / m, zero(R))
        xx += dx * dx
        j += st
    end
    partial[i, 1] = xx
end

_poisson_workgroup(s::PoissonSolver) = s.backend isa CPU ? 1 : 256

# The partial sums on the host
_partial_view(s::PoissonSolver) = s.partial isa Array ? s.partial : copyto!(s.partial_host, s.partial)

function _column_sum(A::AbstractMatrix, j)
    acc = 0.0
    @inbounds for i in axes(A, 1)
        acc += Float64(A[i, j])
    end
    return acc
end

function _poisson_dot(s::PoissonSolver, a, b)
    P = size(s.partial, 1)
    poisson_dot_kernel!(s.backend, _poisson_workgroup(s))(s.partial, a, b, length(a), s.chunk, P; ndrange = P)
    KA.synchronize(s.backend)
    return _column_sum(_partial_view(s), 1)
end

function _poisson_update!(s::PoissonSolver{D,T}, α) where {D,T}
    P = size(s.partial, 1)
    mask = s.nfloating > 0 ? s.floating : nothing
    poisson_update_kernel!(s.backend, _poisson_workgroup(s))(s.partial, s.x, s.r, s.p, s.Ap, s.invdiag, mask,
                                                            T(α), length(s.x), s.chunk, P; ndrange = P)
    KA.synchronize(s.backend)
    H = _partial_view(s)
    return _column_sum(H, 1), _column_sum(H, 2), _column_sum(H, 3), _column_sum(H, 4)
end

# The rounding of the residual b - A x: the true residual of the best solution in precision T is about
# 0.5 eps(T) 2D ‖x‖ in the interior (scripts/37_poisson.jl), that is 0.5 eps(T) ‖diag x‖. The true
# residual of the iteration stagnates somewhat higher (up to 5 times that was seen in Float32 at 512²);
# eight times is taken as attainable. Large diagonals (walls close to nodes) round in proportion.
_poisson_floor(s::PoissonSolver{D,T}, diagx2) where {D,T} = 4 * eps(T) * sqrt(diagx2)

function _poisson_scale(s::PoissonSolver)
    P = size(s.partial, 1)
    poisson_scale_kernel!(s.backend, _poisson_workgroup(s))(s.partial, s.x, s.invdiag, length(s.x), s.chunk, P;
                                                           ndrange = P)
    KA.synchronize(s.backend)
    return _poisson_floor(s, _column_sum(_partial_view(s), 1))
end

function _poisson_residual!(s::PoissonSolver{D,T}) where {D,T}
    poisson_residual_kernel!(s.backend)(s.r, s.b, s.x, s.flags, s.diag; ndrange = size(s.flags))
    KA.synchronize(s.backend)
    if s.nfloating > 0
        ## keep the residual free of the constant (rounding brings it back)
        m = T(_poisson_dot(s, s.floating, s.r) / s.nfloating)
        s.r .-= m .* s.floating
    end
    return s.r
end

_poisson_load!(b::AbstractArray, f::Real) = fill!(b, f)
_poisson_load!(b::AbstractArray, f::AbstractArray) = copyto!(b, f)

_default_poisson_tol(::Type{Float64}) = 1e-10
_default_poisson_tol(::Type{T}) where {T} = 1e-7

"""
    solve_poisson!(solver, ψ, f; tol, maxiter) -> (; iterations, residual, converged, background)

Solve `-ε ∇²ψ = f` with the boundary conditions of `solver` ([`PoissonSolver`](@ref)), overwriting `ψ`.
The values of `ψ` on entry are the initial guess: pass the solution of the previous time step to solve
again in a few iterations. `f` is an array of the shape of the lattice or a number (uniform); its values
on solid nodes are not used. `ψ` and `f` may be host arrays or arrays of the solver's backend (no
transfer then besides the copies into the solver's work arrays).

On return `ψ` holds the solution at the fluid nodes, the wall value at solid nodes with a fixed value
and zero at other solid nodes.

Conjugate gradients with the Jacobi preconditioner, stopped when the residual `‖f/ε + b_wall - Aψ‖₂` is
below `tol` times the norm of the right side; the residual is recomputed from `ψ` before stopping, and
the rounding of `Aψ` (`4 eps(T) ‖diag(A) ψ‖₂`, about `4 eps(T) 2D ‖ψ‖₂`) is added to the bound (if the
true residual still stagnates above it, the iteration stops with `converged = false`). In single precision that rounding
dominates on large lattices (the relative residual of the best Float32 solution grows as the square of
the size, about `1e-4` at 128² nodes), while the error of `ψ` itself stays near `1e-6`. The relative
error of `ψ` is larger than `tol` by the conditioning, up to a factor of 100 to 1000 when the walls carry
most of the right side; the default `tol` is `1e-10` in Float64 and `1e-7` in other precisions (errors of
`ψ` of `1e-5` or less, scripts/37_poisson.jl).
The number of iterations from scratch grows about linearly with the number of nodes along the domain;
`maxiter` defaults to `10 * sum(size(solver)) + 100`. Not converging is not an error: check `converged`.

Returns the number of iterations, the relative residual, whether it converged, and `background`: in a
singular problem (a part of the fluid without any fixed value, such as a periodic box), the mean of `f`
(plus the wall fluxes per node) over that part, which was removed from the source; zero otherwise.
"""
function solve_poisson!(s::PoissonSolver{D,T}, ψ::AbstractArray, f::Union{Real,AbstractArray};
                        tol::Real = _default_poisson_tol(T),
                        maxiter::Integer = 10 * sum(size(s)) + 100) where {D,T}
    size(ψ) == size(s) || throw(ArgumentError("the size of ψ $(size(ψ)) does not match $(size(s))"))
    f isa AbstractArray && size(f) != size(s) &&
        throw(ArgumentError("the size of f $(size(f)) does not match $(size(s))"))
    tol > 0 || throw(ArgumentError("tol must be positive: $tol"))
    maxiter >= 0 || throw(ArgumentError("maxiter must not be negative: $maxiter"))
    backend, nd = s.backend, size(s.flags)
    copyto!(s.x, ψ)
    _poisson_load!(s.b, f)
    poisson_rhs_kernel!(backend)(s.b, s.x, s.flags, s.bwall, inv(s.ε); ndrange = nd)
    KA.synchronize(backend)
    background = 0.0
    if s.nfloating > 0
        m = _poisson_dot(s, s.floating, s.b) / s.nfloating
        s.b .-= T(m) .* s.floating
        background = m * Float64(s.ε)
    end
    bnorm = sqrt(_poisson_dot(s, s.b, s.b))
    isfinite(bnorm) || throw(ArgumentError(
        "the right side f/ε plus the walls is not finite, or its norm overflows in the sums of precision $T"))
    iterations, converged, rr = 0, false, 0.0
    if bnorm == 0
        fill!(s.x, zero(T))
        converged = true
    else
        threshold = Float64(tol) * bnorm
        if s.nfloating > 0
            ## the constant over the singular part is arbitrary: remove it from the initial guess, or a
            ## large constant would hide the update in rounding (and inflate the rounding bound)
            m = T(_poisson_dot(s, s.floating, s.x) / s.nfloating)
            s.x .-= m .* s.floating
        end
        _poisson_residual!(s)
        s.p .= s.invdiag .* s.r
        rz, rr = _poisson_dot(s, s.r, s.p), _poisson_dot(s, s.r, s.r)
        ## In a singular problem the constant over the singular part is removed from r at every iteration:
        ## rounding (of the mean removed from b, in single precision about eps(T) ‖b‖) leaves a component
        ## in the null space that the iteration cannot reduce, and r would stall above tol ‖b‖
        nf = s.nfloating
        mz = nf > 0 ? _poisson_dot(s, s.floating, s.invdiag) : 0.0
        lastcheck = Inf
        while true
            if sqrt(rr) <= threshold
                ## The recursive residual drifts from the true one in rounding: check before stopping.
                ## The true residual cannot fall below the rounding of A ψ (`_poisson_floor`), which in
                ## single precision exceeds tol ‖b‖ on large lattices, so that is added to the bound. (The
                ## recursive residual keeps falling below it, and ψ keeps improving while it does: stopping
                ## as soon as the true residual reaches the rounding left errors ten times larger.)
                _poisson_residual!(s)
                rr = _poisson_dot(s, s.r, s.r)
                isfinite(rr) || throw(ErrorException("the Poisson iteration diverged (residual $rr)"))
                floor = _poisson_scale(s)
                if sqrt(rr) <= threshold + floor
                    converged = true
                    break
                end
                ## not there yet: restart from the true residual (keeping the old search direction with
                ## the replaced residual made the iteration diverge in single precision). Stop if the true
                ## residual stagnates (rounding)
                sqrt(rr) > 0.9 * lastcheck && break
                lastcheck = sqrt(rr)
                s.p .= s.invdiag .* s.r
                rz = _poisson_dot(s, s.r, s.p)
            end
            iterations >= maxiter && break
            poisson_apply_kernel!(backend)(s.Ap, s.p, s.flags, s.diag; ndrange = nd)
            KA.synchronize(backend)
            pAp = _poisson_dot(s, s.p, s.Ap)
            (isfinite(pAp) && pAp > 0) || break
            rznew, rr, rm, rmz = _poisson_update!(s, rz / pAp)
            iterations += 1
            isfinite(rr) || throw(ErrorException("the Poisson iteration diverged (residual $rr)"))
            if nf > 0
                ## the sums of r - m mask, m = Σ r mask / nf
                m = rm / nf
                rr = max(rr - m * rm, 0.0)
                rznew = max(rznew - 2m * rmz + m^2 * mz, 0.0)
                β = T(rznew / rz)
                poisson_direction_kernel!(backend)(s.p, s.r, s.invdiag, s.floating, T(m), β; ndrange = nd)
                KA.synchronize(backend)
            else
                β = T(rznew / rz)
                s.p .= s.invdiag .* s.r .+ β .* s.p
            end
            rz = rznew
        end
    end
    shift = s.nfloating > 0 ? T(_poisson_dot(s, s.floating, s.x) / s.nfloating) : zero(T)
    poisson_finish_kernel!(backend)(s.x, s.flags, s.kind, s.value, s.floating, shift; ndrange = nd)
    KA.synchronize(backend)
    copyto!(ψ, s.x)
    return (; iterations, residual = bnorm == 0 ? 0.0 : sqrt(rr) / bnorm, converged, background)
end

# An array the kernels can write directly: same backend and precision
_poisson_native(s::PoissonSolver{D,T}, A) where {D,T} =
    A isa AbstractArray{T} && typeof(KA.get_backend(A)) == typeof(s.backend)

"""
    electric_field!(E, solver, ψ)

The field `E = -∇ψ` of the potential `ψ` (from [`solve_poisson!`](@ref)) at the nodes, written to `E`
of shape `(dims..., D)` (the layout of `velocity(sim)` and of the `force` array of a `Simulation`, so
that `ρ_e .* E` can be passed to `set_force!`). Zero on solid nodes.

Central differences between fluid nodes. Next to a wall with a fixed value, a one-sided second-order
difference through the next two fluid nodes; next to a wall with a flux, the parabola with the slope
`∂ψ/∂n = -j/ε` at the wall. The field is second order up to flat walls, where the double layer sits.
In gaps of one or two fluid nodes the parabola goes through the wall values instead (first order). `E` and `ψ` may be host arrays or
arrays of the solver's backend; an `E` of another backend or precision (a host `E` with a GPU solver)
goes through a temporary array.
"""
function electric_field!(E::AbstractArray, s::PoissonSolver{D,T}, ψ::AbstractArray) where {D,T}
    size(E) == (size(s)..., D) ||
        throw(ArgumentError("the size of E $(size(E)) does not match $((size(s)..., D))"))
    size(ψ) == size(s) || throw(ArgumentError("the size of ψ $(size(ψ)) does not match $(size(s))"))
    copyto!(s.x, ψ)
    out = _poisson_native(s, E) ? E : KA.allocate(s.backend, T, size(E))
    poisson_field_kernel!(s.backend)(out, s.x, s.flags, s.kind, s.value, s.dist, inv(s.ε); ndrange = size(s))
    KA.synchronize(s.backend)
    out === E || copyto!(E, out)
    return E
end
