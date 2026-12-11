# streamingと、KernelAbstractionsの薄い殻。
#
# 配列の形: 分布 `f` は (格子寸法..., Q)、速度 `u` は (格子寸法..., D)。
# `f` に入っているのは衝突後の分布で、次のステップの冒頭でpullして使う。

const FLUID = 0x00
const SOLID = 0x01

# 上流の節点。領域の端は周期的につなぐ(周期でない境界は固体節点で作る)。
@inline function upstream(I::CartesianIndex{D}, c::SVector{D,Int}, sz::NTuple{D,Int}) where {D}
    return CartesianIndex(ntuple(Val(D)) do d
        s = I[d] - c[d]
        ifelse(s < 1, sz[d], ifelse(s > sz[d], 1, s))
    end)
end

@inline node_velocity(u, I::CartesianIndex{D}, ::Type{T}) where {D,T} =
    SVector{D,T}(ntuple(d -> @inbounds(u[I, d]), Val(D)))

@inline function node_density(f, I, ::Val{Q}) where {Q}
    return sum(ntuple(q -> @inbounds(f[I, q]), Val(Q)))
end

"""
    pull(f, flags, u, lattice, I)

節点 `I` に入ってくる分布を上流から集める。上流が固体なら自分の逆方向の分布を
使い(halfway bounce-back)、壁が動いていれば運動量の補正を加える。
壁の速度は固体節点の `u` に入っている。
"""
@inline function pull(f, flags, u, lat::AbstractLattice{D,Q}, I::CartesianIndex{D}) where {D,Q}
    T = eltype(f)
    c = velocities(lat)
    w = weights(lat, T)
    sz = size(flags)
    return ntuple(Val(Q)) do q
        J = upstream(I, c[q], sz)
        @inbounds if flags[J] == FLUID
            f[J, q]
        else
            fb = f[I, opposite(q)]
            cu = sdot(c[q], node_velocity(u, J, T))
            cu == 0 ? fb : fb + 6 * w[q] * node_density(f, I, Val(Q)) * cu
        end
    end
end

@inline function store!(f, I, fl::NTuple{Q}) where {Q}
    for q in 1:Q
        @inbounds f[I, q] = fl[q]
    end
    return nothing
end

@inline function store_velocity!(u, I, v::SVector{D}) where {D}
    for d in 1:D
        @inbounds u[I, d] = v[d]
    end
    return nothing
end

# streamingと衝突を融合した二格子pullの1ステップ。
@kernel inbounds = true function stream_collide_kernel!(fnew, @Const(f), @Const(flags), @Const(u),
                                                        lat, op, F)
    I = @index(Global, Cartesian)
    if flags[I] == FLUID
        fl = pull(f, flags, u, lat, I)
        ρ, v = moments(fl, lat, F)
        store!(fnew, I, collide(op, fl, ρ, v, lat, F))
    end
end

# 流体節点の密度と速度を書き出す。固体節点の `u`(壁の速度)には触れない。
@kernel inbounds = true function macroscopic_kernel!(ρ, u, @Const(f), @Const(flags), lat, F)
    I = @index(Global, Cartesian)
    if flags[I] == FLUID
        fl = pull(f, flags, u, lat, I)
        ρI, v = moments(fl, lat, F)
        ρ[I] = ρI
        store_velocity!(u, I, v)
    end
end
