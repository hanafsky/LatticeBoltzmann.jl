# Halo exchange with MPI (issue #44).
#
# The domain decomposition, the local lattice with halo and the pack / unpack kernels are in the package
# itself (src/distributed.jl) and do not depend on MPI. This file only has the Cartesian process grid
# (`MPI.Cart_create`, periodic on every axis), the exchange with the neighbours, and the gathering of
# global fields.
#
# For each axis, `Isend` to both neighbours and `Irecv!` from both neighbours are posted, then `Waitall`
# waits for them. Every rank handles the same axes in the same order and no send blocks, so there is no
# deadlock. On an axis with 2 blocks both neighbours are the same rank, so the tags differ by direction
# (`2d` for what is sent in the positive direction, `2d + 1` for the negative one).
# GPU backends (issue #45): the halo buffers are device arrays. With a GPU-aware MPI library they are
# passed to MPI as they are; otherwise `exchange_halos!` copies them through host mirrors (see
# `host_staging` in src/distributed.jl). The pack kernel has finished before the sends are posted
# (`pack_axis!` synchronizes), and `Waitall` returns only when the receive buffers are filled.
module LatticeBoltzmannMPIExt

using LatticeBoltzmann
using LatticeBoltzmann: HaloBuffers, Decomposition
import LatticeBoltzmann: distributed_comm, exchange!, global_any, global_sum, global_list, gather_blocks,
                         host_staging, node_local_rank
using LatticeBoltzmann: SVector
using MPI

"""
    MPIExchange

The Cartesian MPI process grid and the two neighbouring ranks along each axis. The requests are reused.
"""
struct MPIExchange{D}
    comm::MPI.Comm
    minus::NTuple{D,Int}
    plus::NTuple{D,Int}
    requests::MPI.MultiRequest
end

function distributed_comm(comm::MPI.Comm, ::Val{D}, procs) where {D}
    MPI.Initialized() || MPI.Init()
    nranks = MPI.Comm_size(comm)
    P = procs === nothing ? Tuple(MPI.Dims_create(nranks, zeros(Int, D))) : procs
    length(P) == D && prod(P) == nranks || throw(ArgumentError(
        "the product of procs = $P does not match the number of ranks $nranks"))
    cart = MPI.Cart_create(comm, collect(P); periodic = fill(true, D), reorder = false)
    coords = Tuple(MPI.Cart_coords(cart))
    shifts = ntuple(d -> MPI.Cart_shift(cart, d - 1, 1), Val(D))
    x = MPIExchange{D}(cart, map(first, shifts), map(last, shifts), MPI.MultiRequest(4))
    return x, ntuple(d -> Int(P[d]), Val(D)), ntuple(d -> Int(coords[d]), Val(D))
end

function exchange!(x::MPIExchange, hb::HaloBuffers, d::Int)
    r = x.requests
    ## Receive what the neighbour on the negative side sent in the positive direction (tag 2d), and what
    ## the neighbour on the positive side sent in the negative direction (2d + 1)
    MPI.Irecv!(hb.recv_minus[d], x.comm, r[1]; source = x.minus[d], tag = 2d)
    MPI.Irecv!(hb.recv_plus[d], x.comm, r[2]; source = x.plus[d], tag = 2d + 1)
    MPI.Isend(hb.send_plus[d], x.comm, r[3]; dest = x.plus[d], tag = 2d)
    MPI.Isend(hb.send_minus[d], x.comm, r[4]; dest = x.minus[d], tag = 2d + 1)
    MPI.Waitall(r)
    return nothing
end

global_any(x::MPIExchange, b::Bool) = MPI.Allreduce(b, |, x.comm)
# Sum of the forces (`wall_force`). Every rank receives the same value
global_sum(x::MPIExchange, v::SVector{D,T}) where {D,T} = SVector{D,T}(MPI.Allreduce(Vector(v), +, x.comm))
# The value of every rank, the same vector on all ranks (`maximum_temperature`)
global_list(x::MPIExchange, v::Union{AbstractFloat,Integer}) = MPI.Allgather(v, x.comm)

# Whether the halo buffers go through host memory. `gpu_aware = :auto` passes device arrays to MPI only
# when the MPI library reports support for that GPU vendor. The backend is recognized by the name of its
# type, so that the package does not depend on CUDA.jl or AMDGPU.jl. MPI.jl has no support for other
# device arrays (e.g. Metal), so they are always staged
function host_staging(::MPIExchange, backend, gpu_aware)
    backend isa LatticeBoltzmann.CPU && return gpu_aware === false
    gpu_aware === false && return true
    name = nameof(typeof(backend))
    if gpu_aware === true
        name in (:CUDABackend, :ROCBackend, :oneAPIBackend) || throw(ArgumentError(
            "gpu_aware = true: MPI.jl cannot pass the arrays of $(typeof(backend)) to MPI; " *
            "use gpu_aware = :auto or false (halos staged through the host)"))
        return false
    end
    name === :CUDABackend && return !MPI.has_cuda()
    name === :ROCBackend && return !MPI.has_rocm()
    return true
end

# Rank among the processes that share memory with this one (the same node)
function node_local_rank(comm::MPI.Comm)
    MPI.Initialized() || MPI.Init()
    shared = MPI.Comm_split_type(comm, MPI.COMM_TYPE_SHARED, MPI.Comm_rank(comm))
    r = MPI.Comm_rank(shared)
    MPI.free(shared)
    return r
end

function gather_blocks(x::MPIExchange, A::AbstractArray, dec::Decomposition, root::Integer)
    comm = x.comm
    ## The BitArray of `issolid` is sent as an array of bytes
    A isa AbstractArray{Bool} && return _tobool(_gather(Array{UInt8}(A), dec, comm, root))
    return _gather(A, dec, comm, root)
end

_tobool(::Nothing) = nothing
_tobool(G::Array{UInt8}) = G .!= 0

function _gather(A::Array, dec::Decomposition{D}, comm::MPI.Comm, root::Integer) where {D}
    ## MPI counts and displacements are Cint. The test depends only on the global number of elements, so
    ## it gives the same result on every rank
    total = prod(dec.dims) * prod(size(A)[D+1:end])
    total <= typemax(Cint) || throw(ArgumentError(
        "the field gathered by gather has $total elements, more than the MPI limit $(typemax(Cint)); " *
        "use local_field on each rank instead"))
    ## Gather the range of each rank (first global index and number of nodes)
    ranges = MPI.Gather([dec.lo..., dec.n...], comm; root)
    counts = MPI.Gather(Cint(length(A)), comm; root)
    if MPI.Comm_rank(comm) == root
        buf = similar(A, sum(counts))
        MPI.Gatherv!(vec(A), MPI.VBuffer(buf, counts), comm; root)
        rest = size(A)[D+1:end]
        G = similar(A, dec.dims..., rest...)
        offset = 0
        for r in 1:length(counts)
            lo = ranges[(r-1)*2D+1:(r-1)*2D+D]
            n = ranges[(r-1)*2D+D+1:r*2D]
            block = reshape(view(buf, offset+1:offset+counts[r]), n..., rest...)
            G[ntuple(d -> lo[d]:lo[d]+n[d]-1, D)..., ntuple(_ -> Colon(), length(rest))...] = block
            offset += counts[r]
        end
        return G
    else
        MPI.Gatherv!(vec(A), nothing, comm; root)
        return nothing
    end
end

function __init__()
    LatticeBoltzmann.DEFAULT_COMM[] = MPI.COMM_WORLD
    return nothing
end

end
