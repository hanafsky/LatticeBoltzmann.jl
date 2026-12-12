# MPI による halo の交換(issue #44)。
#
# 領域分割、halo つきの局所格子、pack / unpack のカーネルは本体(src/distributed.jl)にあり、MPI に
# 依存しない。ここにあるのは、直交するプロセス格子(`MPI.Cart_create`、すべての軸が周期)、隣との
# 送受信、全体の場の収集だけ。
#
# 送受信は軸ごとに、両隣への `Isend` と両隣からの `Irecv!` を出してから `Waitall` で待つ。どのランクも
# 同じ順で同じ軸を処理し、ブロッキングする送信が無いので、デッドロックしない。分割数 2 の軸では
# 両隣が同じランクになるので、向きでタグを分ける(正の向きに送るものは `2d`、負の向きは `2d + 1`)。
# バッファはホストの配列。GPU(issue #45)では、ここでホストに写すか、GPU-aware MPI にそのまま渡す。
module LatticeBoltzmannMPIExt

using LatticeBoltzmann
using LatticeBoltzmann: DistributedSimulation, HaloBuffers, Decomposition, local_field
import LatticeBoltzmann: distributed_comm, exchange!, global_any, global_sum, gather, check_backend
using LatticeBoltzmann: SVector
using MPI

"""
    MPIExchange

MPI の直交プロセス格子と、軸ごとの両隣のランク。要求(request)は使い回す。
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
        "分割数 procs = $P の積がランク数 $nranks と一致しません"))
    cart = MPI.Cart_create(comm, collect(P); periodic = fill(true, D), reorder = false)
    coords = Tuple(MPI.Cart_coords(cart))
    shifts = ntuple(d -> MPI.Cart_shift(cart, d - 1, 1), Val(D))
    x = MPIExchange{D}(cart, map(first, shifts), map(last, shifts), MPI.MultiRequest(4))
    return x, ntuple(d -> Int(P[d]), Val(D)), ntuple(d -> Int(coords[d]), Val(D))
end

function exchange!(x::MPIExchange, hb::HaloBuffers, d::Int)
    r = x.requests
    ## 負の側の隣が正の向きに送ったもの(タグ 2d)を受け、正の側の隣が負の向きに送ったもの(2d + 1)を受ける
    MPI.Irecv!(hb.recv_minus[d], x.comm, r[1]; source = x.minus[d], tag = 2d)
    MPI.Irecv!(hb.recv_plus[d], x.comm, r[2]; source = x.plus[d], tag = 2d + 1)
    MPI.Isend(hb.send_plus[d], x.comm, r[3]; dest = x.plus[d], tag = 2d)
    MPI.Isend(hb.send_minus[d], x.comm, r[4]; dest = x.minus[d], tag = 2d + 1)
    MPI.Waitall(r)
    return nothing
end

global_any(x::MPIExchange, b::Bool) = MPI.Allreduce(b, |, x.comm)
# 力の和(`wall_force`)。どのランクも同じ値を受け取る
global_sum(x::MPIExchange, v::SVector{D,T}) where {D,T} = SVector{D,T}(MPI.Allreduce(Vector(v), +, x.comm))

# バッファをそのまま MPI に渡すので、今はホストのメモリで走るバックエンドだけ(GPU は issue #45)
check_backend(::MPIExchange, backend) = backend isa LatticeBoltzmann.CPU || throw(ArgumentError(
    "DistributedSimulation の MPI での実行は、今は CPU バックエンドだけに対応しています(GPU は issue #45)"))

function gather(field, dsim::DistributedSimulation{D,S,<:MPIExchange}; root::Integer = 0) where {D,S}
    comm = dsim.comm.comm
    dec = dsim.decomposition
    A = local_field(field, dsim)
    ## `issolid` の BitArray は、バイトの配列にして送る
    A isa AbstractArray{Bool} && return _tobool(_gather(Array{UInt8}(A), dec, comm, root))
    return _gather(A, dec, comm, root)
end

_tobool(::Nothing) = nothing
_tobool(G::Array{UInt8}) = G .!= 0

function _gather(A::Array, dec::Decomposition{D}, comm::MPI.Comm, root::Integer) where {D}
    ## MPI の要素数と変位は Cint。全体の要素数で決まるので、すべてのランクで同じ判定になる
    total = prod(dec.dims) * prod(size(A)[D+1:end])
    total <= typemax(Cint) || throw(ArgumentError(
        "gather で集める場の要素数 $total が MPI の上限 $(typemax(Cint)) を超えています。" *
        "local_field でランクごとに扱ってください"))
    ## 各ランクの範囲(全体の添字の始まりと節点数)を集める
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
