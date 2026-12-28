# Domain decomposition and halo exchange (issue #44). The part that does not depend on MPI.
#
# The global lattice is split into rectangular blocks. Each rank holds its block plus one halo layer,
# the "local window", as an ordinary `Simulation` (an implicit global grid in the style of
# ImplicitGlobalGrid.jl). The kernels are not modified:
#
# - The local `Simulation` advances with the existing kernels, with the whole window (halo included)
#   as `ndrange`. The kernels treat the edges of the domain as periodic, so halo nodes read the
#   opposite side of the window and compute meaningless values. Interior nodes read only their
#   neighbours, so they never wrap around the edge of the window.
# - What interior nodes read from the halo is only the distributions that go from a halo node into the
#   interior (the distributions that cross the face). Before each step they are received from the rank
#   that owns that node and overwritten: 3 per face node for D2Q9, 5 for D3Q19, 9 for D3Q27.
# - The solid flags and the wall velocities of solid nodes are not exchanged: the functions given with
#   global indices give them on the halo nodes too. The initialization (the central differences for the
#   non-equilibrium part) uses only the velocities and flags of the halo for interior nodes, so it gives
#   the same values as the global setup.
# - Axes that are not split get no halo. On those axes the periodic wrap of the kernels is the global
#   periodicity itself.
#
# Edges and corners: the axes are exchanged one after the other. The face of a later axis is sent
# together with the halo layers of the axes exchanged before it. A diagonally crossing distribution
# (such as (+1, +1) of D2Q9) enters the neighbour's halo in the exchange of the first axis and reaches
# the diagonal rank in the exchange of the second. Compared with talking directly to the diagonal
# neighbours (8 partners in 2D, 26 in 3D) this needs fewer messages (4 in 2D, 6 in 3D), and a rank
# that is its own neighbour (periodic, one block on the axis) is handled by the same steps. The cost
# is one synchronization per axis, in series.
#
# Where a sent distribution is stored depends on the streaming scheme (`halo_slot`):
# - `TwoGrid`: the post-collision distribution of node y in direction q is `f[y, q]`.
# - `EsotericPull`: the slot depends on the parity P of the previous step (`esoteric_store!` in
#   esoteric.jl). An odd direction o is at `f[y, P ? o : o-1]`, an even direction e at
#   `f[x, P ? e : e+1]` of the receiving node `x = y + c_e`. Even when the slot is on the receiving side,
#   what is sent is "the face-crossing distribution emitted by the sending node", the same set as for
#   the two-grid pull. Halo nodes also write meaningless values into interior slots inside the kernel,
#   but each slot is touched by a single node per step, so overwriting it with the correct value of that
#   node is enough. If the emitting node is solid, the slot is used by the receiving fluid node for
#   bounce-back (it holds the value written by that node), so it is not overwritten.
#
# Open boundaries (issue #78): the update of an open-boundary node (regularized boundary condition) is
# local to the node and reads only whether its neighbours are solid. The checks of the normal and of the
# layout on interior nodes see neighbours inside the window, so they give the same result as the global
# setup. On halo nodes the neighbours wrap to the opposite side of the window, so an undetermined normal
# is not an error there (the rank that owns the node checks it); one of the axis directions is stored
# instead. The kernel variant is made the same on all ranks, also on ranks whose window has no
# open-boundary node (`open_boundaries`).
#
# Shapes (`shape`) and interpolated bounce-back: the nodes of the window get their coordinates on the
# global `Grid`, `position(grid, global_index(dec, I))` (`WindowGrid`). With a `Grid` whose origin is
# shifted, the rounding of the coordinates would differ from the global one unless the origin and the
# spacing are exact in binary, and halo nodes across the global edge would get coordinates outside the
# domain. The wall distances of interior nodes are the same as in the global setup (those of halo nodes
# are not used).

"""
    Decomposition

One rank's part of a decomposition into rectangular blocks.

- `dims`: dims of the global lattice
- `procs`: number of blocks along each axis
- `coords`: position of this rank's block (0-based)
- `lo`: global indices of the first node of this rank
- `n`: number of nodes of this rank
- `halo`: halo width along each axis (0 or 1); 0 on axes that are not split

When the dims are not divisible by the number of blocks, the first blocks get one node more each.
"""
struct Decomposition{D}
    dims::NTuple{D,Int}
    procs::NTuple{D,Int}
    coords::NTuple{D,Int}
    lo::NTuple{D,Int}
    n::NTuple{D,Int}
    halo::NTuple{D,Int}
end

"""
    block_range(N, P, c)

Global index range of block `c` (0-based) when `N` nodes are split into `P` blocks.
"""
function block_range(N::Integer, P::Integer, c::Integer)
    base, extra = divrem(N, P)
    lo = c * base + min(c, extra) + 1
    return lo:(lo + base - 1 + (c < extra))
end

function Decomposition(dims::NTuple{D,Int}, procs::NTuple{D,Int}, coords::NTuple{D,Int};
                       halo::Symbol = :split) where {D}
    halo in (:split, :all) || throw(ArgumentError("halo must be :split or :all, got $halo"))
    for d in 1:D
        1 <= procs[d] <= dims[d] || throw(ArgumentError(
            "the number of blocks $(procs[d]) along axis $d must be between 1 and the size $(dims[d])"))
        0 <= coords[d] < procs[d] || throw(ArgumentError("the block position $(coords[d]) along axis $d is out of range"))
    end
    r = ntuple(d -> block_range(dims[d], procs[d], coords[d]), Val(D))
    h = ntuple(d -> Int(halo === :all || procs[d] > 1), Val(D))
    return Decomposition{D}(dims, procs, coords, map(first, r), map(length, r), h)
end

# Dims of the local window (halo included)
window_size(dec::Decomposition) = dec.n .+ 2 .* dec.halo
# The interior range inside the window
interior(dec::Decomposition{D}) where {D} =
    CartesianIndices(ntuple(d -> (1 + dec.halo[d]):(dec.n[d] + dec.halo[d]), Val(D)))

"""
    global_index(dec, I)

Global indices of the local window indices `I`. They wrap periodically at the global edges.
"""
@inline global_index(dec::Decomposition{D}, I::NTuple{D,Int}) where {D} =
    ntuple(d -> mod1(dec.lo[d] - dec.halo[d] + I[d] - 1, dec.dims[d]), Val(D))

# A function or array given with global indices, made callable with the indices of the local window.
struct GlobalIndexed{F,D}
    f::F
    dec::Decomposition{D}
end
(g::GlobalIndexed{F,D})(I::Vararg{Int,D}) where {F,D} = _at(g.f, CartesianIndex(global_index(g.dec, I)))

_localize(::Nothing, dec) = nothing
_localize(x::Number, dec) = x
_localize(x, dec) = GlobalIndexed(x, dec)

# A per-node force given with global indices (an array of shape `(dims..., D)` or a function), called
# with the indices of the local window. Halo nodes get the value of the node they mirror, as in the
# global computation.
struct GlobalForce{F,D}
    f::F
    dec::Decomposition{D}
end
(g::GlobalForce{F,D})(I::Vararg{Int,D}) where {F,D} = _force_value(g.f, CartesianIndex(global_index(g.dec, I)))
_force_value(f::AbstractArray, I::CartesianIndex{D}) where {D} = ntuple(d -> f[I, d], Val(D))
_force_value(f, I::CartesianIndex) = f(Tuple(I)...)

# A uniform force (or anything that is not a per-node force; `Simulation` reports invalid input) passes as is
function _localize_force(force, dec::Decomposition{D}) where {D}
    (_isuniform(force) || force isa Number) && return force
    force isa AbstractArray && size(force) != (dec.dims..., D) && throw(ArgumentError(
        "the force array must have size $((dec.dims..., D)) (global dims..., D), got $(size(force))"))
    return GlobalForce(force, dec)
end

"""
    WindowGrid(grid, dec)

Gives the nodes of the local window their coordinates on the global grid `grid` (used for the solid
nodes of a `shape` and for the wall distances). The coordinates of node `I` are
`position(grid, global_index(dec, I))`, the same expression and rounding as in the global setup.
"""
struct WindowGrid{D,T}
    grid::Grid{D,T}
    dec::Decomposition{D}
end
Base.size(w::WindowGrid) = window_size(w.dec)
@inline position(w::WindowGrid{D}, I::CartesianIndex{D}) where {D} = position(w.grid, global_index(w.dec, Tuple(I)))
_isgrid(::WindowGrid{D}, ::Val{D}) where {D} = true

# SDF shapes only (the voxelization of a mesh counts crossings along whole columns, so it cannot be
# built window by window)
# Meshes and CAD shapes are refused before a window is made of the grid
_shape_mask(shape, ::WindowGrid) =
    throw(ArgumentError("shape must be an SDF shape for a DistributedSimulation (got $(typeof(shape)))"))
function _shape_mask(shape::AbstractShape{D}, w::WindowGrid{D}) where {D}
    mask = Array{Bool,D}(undef, size(w))
    for I in CartesianIndices(mask)
        mask[I] = sdf(shape, position(w, I)) < 0
    end
    return mask
end
_link_caster(shape::AbstractShape, w::WindowGrid, solid) =
    (I, x, c) -> wall_distance(shape, x, c, w.grid.spacing)

# Marker that makes a rank use `LocalViscosity` when the global setup has a sponge layer but all factors
# in this rank's window are 1 (`scale_viscosity` with factor 1 can differ from the original relaxation
# rate by rounding, which would break the bitwise agreement with the global setup). Read by
# `_viscosity_scale` in sponge.jl.
struct KeepUnitScale{F}
    f::F
end
_at(k::KeepUnitScale, I) = _at(k.f, I)
_keep_unit_scale(::KeepUnitScale) = true

"""
    LocalExchange()

Halo exchange within a single process (every neighbour is the rank itself). It is meant for checking
the decomposition without MPI: `DistributedSimulation(...; comm = LocalExchange(), halo = :all)` keeps
the whole lattice as one block and replaces the periodic wrap by halo exchanges.
"""
struct LocalExchange end

# ---------------------------------------------------------------------------------------
# pack / unpack
# ---------------------------------------------------------------------------------------

"""
    HaloBuffers

Send and receive buffers per axis, and the face ranges. `send_minus[d]` is sent to the neighbour on the
negative side of axis `d`, `recv_minus[d]` arrives from the neighbour on the negative side. The buffers
are backend arrays (allocated with KernelAbstractions). On axes without a halo they have length 0.
"""
struct HaloBuffers{D,M,V<:AbstractVector}
    send_minus::NTuple{D,V}
    send_plus::NTuple{D,V}
    recv_minus::NTuple{D,V}
    recv_plus::NTuple{D,V}
    ## Directions pointing along +d (c_q[d] = +1) and along -d (-1)
    up::NTuple{D,NTuple{M,Int}}
    down::NTuple{D,NTuple{M,Int}}
    ## Start and size of the face range (the component along d is unused / 1)
    face_lo::NTuple{D,NTuple{D,Int}}
    face_size::NTuple{D,NTuple{D,Int}}
end

# Directions moving along axis d with sign s (±1). By the symmetry of the lattice their number is the
# same for every axis and sign.
function crossing_directions(lat::AbstractLattice{D,Q}, d::Int, s::Int) where {D,Q}
    c = velocities(lat)
    M = count(q -> c[q][d] == 1, 1:Q)
    v = [q for q in 1:Q if c[q][d] == s]
    return ntuple(m -> v[m], M)
end

function HaloBuffers(backend, ::Type{T}, lat::AbstractLattice{D}, dec::Decomposition{D}) where {T,D}
    sz = window_size(dec)
    up = ntuple(d -> crossing_directions(lat, d, 1), Val(D))
    down = ntuple(d -> crossing_directions(lat, d, -1), Val(D))
    M = length(up[1])
    ## Axes exchanged earlier (e < d) span the whole window with the halo, later axes (e > d) the interior only
    face_lo = ntuple(d -> ntuple(e -> e < d ? 1 : 1 + dec.halo[e], Val(D)), Val(D))
    face_size = ntuple(d -> ntuple(e -> e == d ? 1 : e < d ? sz[e] : dec.n[e], Val(D)), Val(D))
    len = ntuple(d -> dec.halo[d] == 0 ? 0 : prod(face_size[d]) * M, Val(D))
    buf() = ntuple(d -> KA.zeros(backend, T, len[d]), Val(D))
    return HaloBuffers(buf(), buf(), buf(), buf(), up, down, face_lo, face_size)
end

# A node on the face: layer `layer` along axis d, the other axes from the face range.
@inline face_node(I::CartesianIndex, d::Int, layer::Int, flo::NTuple{D,Int}) where {D} =
    CartesianIndex(ntuple(e -> e == d ? layer : flo[e] + I[e] - 1, Val(D)))

# Position in the buffer (face nodes vary fastest, directions slowest)
@inline function buffer_index(I::CartesianIndex, fsz::NTuple{D,Int}) where {D}
    k = I[D+1] - 1
    for e in D:-1:1
        k = k * fsz[e] + (I[e] - 1)
    end
    return k + 1
end

"""
    halo_slot(streaming, lattice, y, q, sz, halo, P)

Where the post-collision distribution emitted by node `y` in direction `q` is stored in the
distribution array. Returns `(node, component, valid)`. `P` tells whether the previous step was odd.
The slot is invalid if it lies outside the window (beyond the window on an axis with a halo). On axes
without a halo it wraps periodically, as in the kernels.
"""
@inline halo_slot(::TwoGrid, lat, y::CartesianIndex, q::Int, sz, halo, P::Bool) = (y, q, true)

@inline function halo_slot(::EsotericPull, lat::AbstractLattice{D}, y::CartesianIndex{D}, q::Int,
                           sz::NTuple{D,Int}, halo::NTuple{D,Int}, P::Bool) where {D}
    if iseven(q)
        ## Even directions are stored at the receiving node x = y + c_q
        c = @inbounds velocities(lat)[q]
        x = ntuple(Val(D)) do e
            @inline
            k = y[e] + c[e]
            halo[e] == 0 ? ifelse(k < 1, sz[e], ifelse(k > sz[e], 1, k)) : k
        end
        valid = all(ntuple(e -> 1 <= x[e] <= sz[e], Val(D)))
        return CartesianIndex(x), ifelse(P, q, q + 1), valid
    else
        return y, ifelse(P, q, q - 1), true
    end
end

@inline function halo_pack!(buf, f, storage, lat, P::Bool, dirs, d::Int, layer::Int, flo::NTuple{D,Int}, fsz,
                            sz, halo, I::CartesianIndex) where {D}
    y = face_node(I, d, layer, flo)
    K, slot, valid = halo_slot(storage, lat, y, @inbounds(dirs[I[D+1]]), sz, halo, P)
    @inbounds buf[buffer_index(I, fsz)] = valid ? f[K, slot] : zero(eltype(buf))
    return nothing
end

@inline function halo_unpack!(f, buf, flags, storage, lat, P::Bool, dirs, d::Int, layer::Int,
                              flo::NTuple{D,Int}, fsz, sz, halo, I::CartesianIndex) where {D}
    y = face_node(I, d, layer, flo)
    K, slot, valid = halo_slot(storage, lat, y, @inbounds(dirs[I[D+1]]), sz, halo, P)
    ## If the emitting node is solid, the slot belongs to the bounce-back of the receiving node
    @inbounds if valid && flags[y] != SOLID
        f[K, slot] = buf[buffer_index(I, fsz)]
    end
    return nothing
end

@kernel inbounds = true function halo_pack_kernel!(buf, @Const(f), storage, lat, P, dirs, d, layer, flo,
                                                   fsz, sz, halo)
    I = @index(Global, Cartesian)
    halo_pack!(buf, f, storage, lat, P, dirs, d, layer, flo, fsz, sz, halo, I)
end

@kernel inbounds = true function halo_unpack_kernel!(f, @Const(buf), @Const(flags), storage, lat, P, dirs,
                                                     d, layer, flo, fsz, sz, halo)
    I = @index(Global, Cartesian)
    halo_unpack!(f, buf, flags, storage, lat, P, dirs, d, layer, flo, fsz, sz, halo, I)
end

# Fill the send buffers of axis d. The positive side gets the directions with c_q[d] = +1 from the last
# interior layer, the negative side the directions with -1 from the first interior layer.
# `f` holds the distributions of the flow or of a scalar (distributed_fields.jl) on `lattice`, `flags` the solid
# flags they share.
function pack_axis!(hb::HaloBuffers{D,M}, f, flags, streaming, lattice, backend, dec::Decomposition{D}, d::Int,
                    P::Bool) where {D,M}
    kernel! = halo_pack_kernel!(backend)
    sz, h = size(flags), dec.halo
    nd = (hb.face_size[d]..., M)
    kernel!(hb.send_plus[d], f, streaming, lattice, P, hb.up[d], d, dec.n[d] + h[d],
            hb.face_lo[d], hb.face_size[d], sz, h; ndrange = nd)
    kernel!(hb.send_minus[d], f, streaming, lattice, P, hb.down[d], d, 1 + h[d],
            hb.face_lo[d], hb.face_size[d], sz, h; ndrange = nd)
    KA.synchronize(backend)
    return nothing
end

# Write the received buffers into the halo. What arrives from the neighbour on the negative side is what
# that neighbour sent to its positive side (the +1 directions); the emitting nodes are in the halo layer
# on the negative side.
function unpack_axis!(hb::HaloBuffers{D,M}, f, flags, streaming, lattice, backend, dec::Decomposition{D}, d::Int,
                      P::Bool) where {D,M}
    kernel! = halo_unpack_kernel!(backend)
    sz, h = size(flags), dec.halo
    nd = (hb.face_size[d]..., M)
    kernel!(f, hb.recv_minus[d], flags, streaming, lattice, P, hb.up[d], d, 1,
            hb.face_lo[d], hb.face_size[d], sz, h; ndrange = nd)
    kernel!(f, hb.recv_plus[d], flags, streaming, lattice, P, hb.down[d], d, sz[d],
            hb.face_lo[d], hb.face_size[d], sz, h; ndrange = nd)
    KA.synchronize(backend)
    return nothing
end

"""
    exchange!(comm, hb, d)

Send the send buffers of axis `d` to the neighbours and receive into the receive buffers. Defined for
each kind of communicator (`LocalExchange` here, MPI in the extension `LatticeBoltzmannMPIExt`).
"""
function exchange!(::LocalExchange, hb::HaloBuffers, d::Int)
    copyto!(hb.recv_minus[d], hb.send_plus[d])
    copyto!(hb.recv_plus[d], hb.send_minus[d])
    return nothing
end

# Logical or over all ranks (used only at construction)
global_any(::LocalExchange, x::Bool) = x
# Sum over all ranks (`wall_force`). Every rank receives the same value
global_sum(::LocalExchange, x::SVector) = x
# The value `x` of every rank, the same vector on all ranks (`maximum_temperature`)
global_list(::LocalExchange, x) = [x]

# ---------------------------------------------------------------------------------------
# Host staging (issue #45)
# ---------------------------------------------------------------------------------------
#
# On a GPU backend the halo buffers are device arrays. A GPU-aware MPI library reads and writes them
# directly; otherwise they are staged through host mirrors: device → host after the pack kernel, MPI on
# the host buffers, host → device before the unpack kernel. The mirrors are a second `HaloBuffers` on the
# CPU, allocated once. Whether they exist is decided at construction and is part of the type of the
# `DistributedSimulation`, so the step loop has no branch on it.

"""
    host_staging(comm, backend, gpu_aware) -> Bool

Whether the halo buffers are copied through host memory around the exchange. `gpu_aware = false`
always stages. Without MPI (`LocalExchange`) nothing else needs it: `copyto!` works between device
arrays. The MPI method (in `LatticeBoltzmannMPIExt`) also decides `gpu_aware = :auto`.
"""
host_staging(comm, backend, gpu_aware) = gpu_aware === false

# Exchange axis `d`, through the host mirrors `host` when there are any
exchange_axis!(comm, hb::HaloBuffers, ::Nothing, d::Int) = exchange!(comm, hb, d)
function exchange_axis!(comm, hb::HaloBuffers, host::HaloBuffers, d::Int)
    ## The pack kernel has finished (`pack_axis!` synchronizes). Device → host copies are blocking
    copyto!(host.send_minus[d], hb.send_minus[d])
    copyto!(host.send_plus[d], hb.send_plus[d])
    exchange!(comm, host, d)
    ## Host → device. The unpack kernel runs after these copies (same queue) and `unpack_axis!`
    ## synchronizes before the host buffers are written again
    copyto!(hb.recv_minus[d], host.recv_minus[d])
    copyto!(hb.recv_plus[d], host.recv_plus[d])
    return nothing
end

# ---------------------------------------------------------------------------------------
# Device selection (issue #45)
# ---------------------------------------------------------------------------------------

"""
    node_local_rank(comm) -> Int

Rank of this process among the processes on the same node (0-based). The MPI method (in
`LatticeBoltzmannMPIExt`) splits `comm` with `MPI.COMM_TYPE_SHARED`. `LocalExchange` is a single process,
so it returns 0.
"""
node_local_rank(::LocalExchange) = 0
node_local_rank(comm) = throw(ArgumentError(
    "no method to find the node-local rank for $(typeof(comm)); load MPI.jl (using MPI) or pass an MPI communicator"))

"""
    select_device!(backend; comm = MPI.COMM_WORLD) -> Int

Make each rank use its own GPU: rank `r` among the ranks on the same node (the node-local rank) takes
device `r % ndevices + 1` of `backend` (`KernelAbstractions.device!`; device ids start at 1). Returns the
device id. Call it on every rank, after `MPI.Init()` and before the simulation (or any other array) is
created on the device.

```julia
using MPI, CUDA, LatticeBoltzmann
MPI.Init()
select_device!(CUDABackend())
dsim = DistributedSimulation(D3Q19(), (256, 256, 256); backend = CUDABackend(), collision = TRT(ν = 0.02))
```

With more ranks than GPUs on a node, several ranks share a device. The node-local rank needs MPI.jl
(`using MPI`); `comm` defaults to `MPI.COMM_WORLD` once it is loaded. On the CPU, or a backend with one
device, it selects device 1.
"""
function select_device!(backend; comm = nothing)
    comm = comm === nothing ? DEFAULT_COMM[] : comm
    comm === nothing && throw(ArgumentError(
        "no communicator: load MPI.jl (using MPI) or pass comm = LocalExchange()"))
    id = node_local_rank(comm) % KA.ndevices(backend) + 1
    KA.device!(backend, id)
    return id
end

# ---------------------------------------------------------------------------------------
# DistributedSimulation
# ---------------------------------------------------------------------------------------

"""
    DistributedSimulation(lattice, dims; comm, procs, collision, kwargs...)

Run a simulation with global dims `dims` on several processes, split into rectangular blocks. Each rank
holds a local `Simulation` (`dsim.sim`) of its block plus one halo layer, and before each step of
`step!` exchanges only the distributions that cross a block face with the neighbouring ranks.

To use it with MPI, load MPI.jl (package extension `LatticeBoltzmannMPIExt`):

```julia
using MPI, LatticeBoltzmann
MPI.Init()
dsim = DistributedSimulation(D2Q9(), (256, 128); collision = TRT(ν = 0.02),
                             solid = (i, j) -> j == 1 || j == 128, force = (1e-6, 0))
step!(dsim, 1000)
u = gather(velocity, dsim)   # the global array on rank 0, nothing on the other ranks
```

```
mpiexec -n 4 julia --project script.jl
```

# Keyword arguments
- `comm`: the communicator. Defaults to `MPI.COMM_WORLD` when MPI.jl is loaded. `LocalExchange()`
  exchanges within one process (for checking)
- `procs`: number of blocks along each axis. Chosen by `MPI.Dims_create` by default. The product must
  equal the number of ranks
- `halo = :split`: axes that get a halo. `:split` gives one only to the axes that are split, `:all` to
  every axis (an axis with one block then exchanges with the rank itself; for checking)
- `gpu_aware = :auto`: how the halo buffers of a GPU backend reach MPI. `true` passes the device arrays
  to MPI directly (needs a GPU-aware MPI library, see `MPI.has_cuda()`); `false` copies them through
  host buffers allocated once (works with any MPI library; on the CPU it only adds a copy). `:auto`
  passes them directly on the CPU, on `CUDABackend` when `MPI.has_cuda()` is true and on `ROCBackend`
  when `MPI.has_rocm()` is true, and copies through the host otherwise (e.g. on Metal, where `true`
  throws an `ArgumentError`).
  `dsim.host_buffers` is `nothing` when the buffers are passed directly
- The rest are the same as for `Simulation`: `collision`, `T`, `backend`, `streaming`, `force`, `solid`,
  `wall_velocity`, `density`, `velocity`, `nonequilibrium`, `sponge`, `velocity_bc`, `density_bc`,
  `brinkman`, `shape`, `grid`, `interpolated`

The functions given for `solid`, `velocity`, `density`, `wall_velocity`, `sponge`, `velocity_bc`,
`density_bc` and `brinkman` are called with **global indices**. Arrays must have the global dims and are
passed to every rank. `grid` is the global grid (`Grid(dims)` by default), and the coordinates of `shape`
are given as global coordinates.

A per-node `force` (a function, or an array of the global shape `(dims..., D)`) is also given with
global indices; change it with `set_force!(dsim, force)` on every rank.

Not supported (they throw an `ArgumentError`): the turbulence model `WALE` (it reads the velocities of
neighbouring nodes, which would need a halo exchange of the velocity), mesh and CAD shapes
(`TriangleMesh`, `read_geometry`; `shape` must be a signed-distance shape), and arguments not listed
above.

Scalars and heat transfer: `ScalarField(dsim; …)` and `ThermalFlow(dsim; …)` build a [`DistributedScalarField`](@ref) and a
[`DistributedThermalFlow`](@ref).

On GPUs, pick the device of each rank with [`select_device!`](@ref) before building the simulation.

With both `TwoGrid` and `EsotericPull` the result matches, bit for bit, a single `Simulation` of the
whole lattice (each node computes from the same values in the same order). The force on a body is
`wall_force(dsim, body)` (the sums of the ranks are added up, so the order of summation changes and the
result differs from the single-domain one by rounding errors).
"""
mutable struct DistributedSimulation{D,S<:Simulation,X,H<:HaloBuffers,B<:Union{Nothing,HaloBuffers}}
    const sim::S
    const decomposition::Decomposition{D}
    const comm::X
    const buffers::H
    ## Host mirrors of `buffers` when the exchange goes through host memory, otherwise `nothing`
    const host_buffers::B
end

# Loading MPI.jl makes the extension store `MPI.COMM_WORLD` here
const DEFAULT_COMM = Ref{Any}(nothing)

# For each kind of communicator, decide the number of blocks and the position of this rank, and build
# the exchange partner. Returns `(partner, procs, coords)`. The MPI method is in the extension.
function distributed_comm(c::LocalExchange, ::Val{D}, procs) where {D}
    procs === nothing || all(==(1), procs) ||
        throw(ArgumentError("LocalExchange is only available with one block per axis (procs = (1, 1, ...))"))
    return c, ntuple(_ -> 1, Val(D)), ntuple(_ -> 0, Val(D))
end

function DistributedSimulation(lattice::AbstractLattice{D,Q}, dims; comm = nothing, procs = nothing,
                               halo::Symbol = :split, gpu_aware = :auto,
                               collision::AbstractCollision,
                               solid = nothing, velocity = nothing, density = 1, wall_velocity = nothing,
                               sponge = nothing, velocity_bc = nothing, density_bc = nothing,
                               brinkman = nothing, shape = nothing, grid = nothing,
                               interpolated::Bool = shape !== nothing,
                               T::Type{<:AbstractFloat} = Float32, backend = CPU(),
                               streaming::AbstractStreaming = TwoGrid(), force = ntuple(_ -> 0, Val(D)),
                               nonequilibrium::Bool = true, kwargs...) where {D,Q}
    length(dims) == D || throw(ArgumentError("the length of dims must equal the lattice dimension $D"))
    ## Only arguments known not to contain functions of the indices are passed on to the local
    ## `Simulation` as they are. Other arguments would be called with window indices and silently give a
    ## different simulation, so they are rejected
    isempty(kwargs) || throw(ArgumentError(
        "DistributedSimulation does not support the arguments $(join(keys(kwargs), ", ")) yet"))
    gpu_aware isa Bool || gpu_aware === :auto ||
        throw(ArgumentError("gpu_aware must be :auto, true or false, got $(repr(gpu_aware))"))
    gdims = ntuple(d -> Int(dims[d]), Val(D))
    shape === nothing || shape isa AbstractShape || throw(ArgumentError(
        "the shape of a DistributedSimulation must be an SDF shape (Sphere, Box and their combinations); " *
        "mesh and CAD shapes (TriangleMesh, read_geometry) are not supported yet"))
    grid === nothing || grid isa Grid{D} && size(grid) == gdims || throw(ArgumentError(
        "grid must be the grid of the global lattice (a Grid with $gdims nodes)"))
    turbulence_model(collision) isa WALE && throw(ArgumentError(
        "DistributedSimulation does not support WALE yet (it would need an exchange of the velocities " *
        "of neighbouring nodes); Smagorinsky is supported"))
    for (name, x) in (("solid", solid), ("density", density), ("sponge", sponge), ("brinkman", brinkman))
        x isa AbstractArray && size(x) != gdims &&
            throw(ArgumentError("the size of $name $(size(x)) does not match dims $gdims"))
    end
    comm = comm === nothing ? DEFAULT_COMM[] : comm
    comm === nothing && throw(ArgumentError(
        "no communicator: load MPI.jl (using MPI) or pass comm = LocalExchange()"))
    if procs !== nothing
        length(procs) == D && all(d -> 1 <= procs[d] <= gdims[d], 1:D) || throw(ArgumentError(
            "procs = $procs must have length $D, with between 1 and the size $gdims blocks along each axis"))
        procs = ntuple(d -> Int(procs[d]), Val(D))
    end
    xcomm, P, coords = distributed_comm(comm, Val(D), procs)
    dec = Decomposition(gdims, P, coords; halo)
    ## Without a shape, grid is passed on as is (Simulation then throws the "together with shape" error)
    wgrid = grid === nothing ? (shape === nothing ? nothing : WindowGrid(Grid(gdims), dec)) :
            WindowGrid(grid, dec)
    return _distributed(lattice, dec, xcomm, gpu_aware; collision, solid, velocity, density, wall_velocity, sponge,
                        velocity_bc, density_bc, brinkman, shape, grid = wgrid, interpolated,
                        T, backend, streaming, force, nonequilibrium)
end

# Run the per-rank work `f`. If it throws on any rank, throw on every rank (if only some ranks left,
# the others would wait forever in the next collective call).
function collectively(f, xcomm)
    result, err = try
        f(), nothing
    catch e
        nothing, e
    end
    if global_any(xcomm, err !== nothing)
        err === nothing && throw(ArgumentError("failed on another rank (see the exception on that rank)"))
        throw(err)
    end
    return result
end

function _distributed(lattice::AbstractLattice{D}, dec::Decomposition{D}, xcomm, gpu_aware; collision, solid,
                      velocity, density, wall_velocity, sponge, velocity_bc, density_bc, brinkman, force,
                      kwargs...) where {D}
    T = get(kwargs, :T, Float32)
    ## If the sponge factor differs from 1 anywhere in the global lattice, every rank uses
    ## LocalViscosity. As in `Simulation`, the factors are rounded to precision `T` before the test
    lsponge = if sponge === nothing
        nothing
    else
        g = _localize(sponge, dec)
        local_has = collectively(xcomm) do
            any(I -> (s = _at(g, I); s !== nothing && T(s) != one(T)), interior(dec))
        end
        global_any(xcomm, local_has::Bool) ? KeepUnitScale(g) : nothing
    end
    sim = collectively(xcomm) do
        ## The layout of open boundaries is checked on interior nodes only (a halo node is checked by the
        ## rank that owns it)
        build_simulation(lattice, window_size(dec), interior(dec); collision, solid = _localize(solid, dec),
                         velocity = _localize(velocity, dec), density = _localize(density, dec),
                         wall_velocity = _localize(wall_velocity, dec), sponge = lsponge,
                         velocity_bc = _localize(velocity_bc, dec), density_bc = _localize(density_bc, dec),
                         brinkman = _localize(brinkman, dec), force = _localize_force(force, dec), kwargs...)
    end
    return _distributed(sim::Simulation, dec, xcomm, gpu_aware)
end

# Function barrier: the types are concrete from here on
function _distributed(sim::Simulation{D}, dec::Decomposition{D}, xcomm, gpu_aware) where {D}
    ## Whether there are moving walls and open boundaries is made the same on all ranks (so that the
    ## kernel variants agree and the result equals the global setup)
    sim.moving_walls = global_any(xcomm, sim.moving_walls)
    if global_any(xcomm, sim.open_boundaries) && !sim.open_boundaries
        sim = typeof(sim)(sim.lattice, sim.collision, sim.streaming, sim.force, sim.last_force,
                          sim.force_pending, sim.backend, sim.f, sim.ftmp, sim.flags, sim.ρ, sim.u, sim.qw,
                          sim.openings, sim.moving_walls, true, sim.open_values, sim.outflow, sim.boundary_nodes, sim.nopen,
                          sim.nfluid, sim.wall_interpolation, sim.nsteps)
    end
    hb = HaloBuffers(sim.backend, eltype(sim), sim.lattice, dec)
    host = host_staging(xcomm, sim.backend, gpu_aware) ? HaloBuffers(CPU(), eltype(sim), sim.lattice, dec) : nothing
    return DistributedSimulation{D,typeof(sim),typeof(xcomm),typeof(hb),typeof(host)}(sim, dec, xcomm, hb, host)
end

Base.size(dsim::DistributedSimulation) = dsim.decomposition.dims
Base.eltype(dsim::DistributedSimulation) = eltype(dsim.sim)

function Base.show(io::IO, dsim::DistributedSimulation)
    dec = dsim.decomposition
    print(io, "DistributedSimulation(", join(dec.dims, "×"), " split into ", join(dec.procs, "×"),
          ", this rank ", join(dec.n, "×"), " (position ", dec.coords, "), ",
          dsim.host_buffers === nothing ? "" : "halos staged through the host, ", dsim.sim, ")")
end

"""
    exchange_halos!(dsim)

Exchange the halos. `step!` calls it before each step. With `EsotericPull` the slots are chosen from the
parity of the previous step.
"""
function exchange_halos!(dsim::DistributedSimulation)
    sim = dsim.sim
    ## Whether the previous step was odd (right after construction the layout is that after an odd
    ## step: esoteric.jl)
    P = iseven(sim.nsteps)
    _exchange_halos!(dsim.comm, dsim.buffers, dsim.host_buffers, sim.f, sim.flags, sim.streaming, sim.lattice,
                     sim.backend, dsim.decomposition, P)
    return nothing
end

function _exchange_halos!(comm, hb::HaloBuffers, host, f, flags, streaming, lattice, backend, dec::Decomposition{D},
                          P::Bool) where {D}
    for d in 1:D
        dec.halo[d] == 0 && continue
        pack_axis!(hb, f, flags, streaming, lattice, backend, dec, d, P)
        exchange_axis!(comm, hb, host, d)
        unpack_axis!(hb, f, flags, streaming, lattice, backend, dec, d, P)
    end
    return nothing
end

"""
    step!(dsim::DistributedSimulation, n = 1)

Advance `n` steps, exchanging the halos before each step. Call it the same number of times on every rank.
"""
function step!(dsim::DistributedSimulation, n::Integer = 1)
    n >= 0 || throw(ArgumentError("the number of steps must be non-negative: $n"))
    for _ in 1:n
        exchange_halos!(dsim)
        step!(dsim.sim, 1)
    end
    return dsim
end

"""
    local_field(field, dsim)

Return the field on the interior of this rank (halo excluded) as a host `Array`. `field` is a function
that takes a `Simulation` and returns an array, such as `density`, `velocity` or `issolid`. The global
index range is in `dsim.decomposition` (`lo` and `n`).
"""
local_field(field, dsim::DistributedSimulation) = _owned_block(field(dsim.sim), dsim.decomposition)

# The nodes of this rank from an array on the local window (nodes, or nodes and components)
function _owned_block(A::AbstractArray, dec::Decomposition{D}) where {D}
    R = interior(dec)
    return ndims(A) == D ? A[R] : A[R, ntuple(_ -> Colon(), ndims(A) - D)...]
end

"""
    gather(field, dsim; root = 0)

Gather the global field on one rank (`root`). `field` is `density`, `velocity`, `issolid` and so on.
Returns an `Array` of the global dims on `root` and `nothing` on the other ranks. Call it on every rank.
"""
gather(field, dsim::DistributedSimulation; root::Integer = 0) =
    gather_blocks(dsim.comm, local_field(field, dsim), dsim.decomposition, root)

# Put the blocks of all ranks together on `root`. The MPI method is in the extension
gather_blocks(::LocalExchange, A, dec::Decomposition, root::Integer) = A

"""
    set_wall_velocity!(dsim::DistributedSimulation, wall_velocity)

Replace the wall velocities of the solid nodes. `wall_velocity` is called with global indices. Call it on
every rank.
"""
function set_wall_velocity!(dsim::DistributedSimulation, wall_velocity)
    sim, dec = dsim.sim, dsim.decomposition
    g = _localize(wall_velocity, dec)
    ## Check the values on every rank before writing (so that no rank is left un-updated)
    u, moving = collectively(dsim.comm) do
        isempty(sim.qw) || throw(ArgumentError("walls with interpolated bounce-back (shape) cannot be moved"))
        flags = Array(sim.flags)
        for I in CartesianIndices(flags)
            flags[I] == SOLID || continue
            v = g(Tuple(I)...)
            v === nothing || all(isfinite, v) ||
                throw(ArgumentError("the wall velocity is not finite at global node $(global_index(dec, Tuple(I)))"))
        end
        ## Walls next to open boundaries are checked on interior nodes only (the neighbours of halo nodes
        ## wrap to the opposite side of the window)
        _wall_velocity_field(sim, g, interior(dec))
    end
    copyto!(sim.u, u)
    sim.moving_walls = global_any(dsim.comm, moving)
    return dsim
end

"""
    set_force!(dsim::DistributedSimulation, force)

Replace the body force used from the next step on, as [`set_force!`](@ref) for a `Simulation`. A per-node
force is a function of the global indices or an array of the global shape `(dims..., D)` (the same on every
rank). Call it on every rank.
"""
function set_force!(dsim::DistributedSimulation, force)
    sim = dsim.sim
    ## Build and check the new force on every rank before any rank writes it
    new = collectively(dsim.comm) do
        _new_force(sim, sim.force, _localize_force(force, dsim.decomposition))
    end
    _commit_force!(sim, new)
    return dsim
end

"""
    wall_force(dsim::DistributedSimulation, body)

Force of the fluid on a body (the same momentum exchange method as `wall_force(sim, body)`). `body` selects
the solid nodes of the body: a `Bool` array of the global dims, or a function of the global indices. Each
rank sums over its interior fluid nodes and the sums are added over all ranks. Call it on every rank;
every rank returns the same value.

The distributions coming back from the wall include halo distributions, so the halos are exchanged first
(this does not change the result of the next `step!`). The order of summation differs from the
single-domain one, so the result differs from `wall_force(sim, body)` by rounding errors.
As for a single domain, it is only available with `streaming = TwoGrid()` and stationary walls.
"""
function wall_force(dsim::DistributedSimulation{D}, body) where {D}
    sim, dec = dsim.sim, dsim.decomposition
    ## The checks run on all ranks too, so that no rank leaves early and blocks the halo exchange
    collectively(dsim.comm) do
        sim.streaming isa TwoGrid ||
            throw(ArgumentError("wall_force is only available with streaming = TwoGrid()"))
        sim.moving_walls && throw(ArgumentError("wall_force is only available when the walls are stationary"))
        body isa AbstractArray && size(body) != dec.dims &&
            throw(ArgumentError("the size of body $(size(body)) does not match the domain $(dec.dims)"))
    end
    exchange_halos!(dsim)
    F = collectively(dsim.comm) do
        _wall_force(Array(sim.f), Array(sim.flags), _host_distances(sim), sim.lattice, _localize(body, dec),
                    interior(dec))
    end
    return global_sum(dsim.comm, F::SVector{D,Float64})
end

_no_region_force() = throw(ArgumentError(
    "the force on a named region (wall_links) is not available for a DistributedSimulation; " *
    "select the solid nodes of the body with a Bool array or a function of the global indices instead"))
wall_force(::DistributedSimulation, ::WallLinks) = _no_region_force()
wall_force(::DistributedSimulation, ::CADGeometry, ::Grid, ::AbstractString) = _no_region_force()
wall_links(::DistributedSimulation, ::CADGeometry, ::Grid, ::AbstractString) = _no_region_force()

"""
    set_inverse_permeability!(dsim::DistributedSimulation, α)

Replace the inverse permeability. `α` is a number, an array of the global dims, or a function of the global
indices. Call it on every rank.
"""
function set_inverse_permeability!(dsim::DistributedSimulation, brinkman)
    sim, dims = dsim.sim, dsim.decomposition.dims
    ## Build and check the values on every rank before writing (so that no rank is left un-updated)
    α = collectively(dsim.comm) do
        sim.collision isa Brinkman || throw(ArgumentError(
            "set_inverse_permeability! is only available for a DistributedSimulation built with brinkman"))
        brinkman === nothing && throw(ArgumentError("give the inverse permeability α"))
        brinkman isa AbstractArray && size(brinkman) != dims && throw(ArgumentError(
            "the size of brinkman $(size(brinkman)) does not match dims $dims"))
        _brinkman_field(eltype(sim), _localize(brinkman, dsim.decomposition), Array(sim.flags))
    end
    copyto!(sim.collision.α, α)
    return dsim
end
