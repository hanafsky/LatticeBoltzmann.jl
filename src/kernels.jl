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

# 壁の扱い。カーネルの形を型で選ぶ。
#
# CPUバックエンド(PoCL)は節点のループ(work-itemのループ)をまたいでベクトル化する。
# それが効くのは、節点更新に条件付きの読み書きも内側のループも無いときだけで、
# 効くかどうかでFloat32では2倍以上の差がつく(benchmark/mlups.jl)。
# 動く壁の補正は固体節点の `u` を方向ごとに読むので分岐なしでは割に合わない。そこで
# 壁がすべて静止している計算(大半の計算)には、分岐のない専用の形を使う。
struct StaticWalls end
struct MovingWalls end

"""
    pull(f, flags, lattice, I)

節点 `I` に入ってくる分布を上流から集める。上流が固体なら自分の逆方向の分布を
使う(halfway bounce-back)。壁はすべて静止しているとみなす。
読み込みはすべて無条件で、選択は `ifelse` で行う(分岐を作らない)。
"""
@inline function pull(f, flags, lat::AbstractLattice{D,Q}, I::CartesianIndex{D}) where {D,Q}
    c = velocities(lat)
    sz = size(flags)
    return ntuple(Val(Q)) do q
        J = upstream(I, c[q], sz)
        @inbounds ifelse(flags[J] == FLUID, f[J, q], f[I, opposite(q)])
    end
end

"""
    pull(f, flags, u, lattice, I)

節点 `I` に入ってくる分布を上流から集める。上流が固体なら自分の逆方向の分布を
使い(halfway bounce-back)、壁が動いていれば運動量の補正を加える。
壁の速度は固体節点の `u` に入っている。
"""
@inline function pull(f::AbstractArray{T}, flags, u, lat::AbstractLattice{D,Q},
                      I::CartesianIndex{D}) where {T,D,Q}
    # `T` は型パラメータから取る。`T = eltype(f)` をクロージャに取り込むと、Julia 1.10 では
    # 具体型として伝わらず、カーネルがコンパイルできなくなる。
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

@inline pull(::StaticWalls, f, flags, u, lat, I) = pull(f, flags, lat, I)
@inline pull(::MovingWalls, f, flags, u, lat, I) = pull(f, flags, u, lat, I)

# 書き込みは `for q in 1:Q` で回さず展開する。ループのままだとQ=19では展開されずに残り、
# タプルがスタックに置かれ、節点のループがベクトル化されなくなる。
@inline function store!(f, I, fl::NTuple{Q}) where {Q}
    ntuple(q -> (@inbounds f[I, q] = fl[q]; nothing), Val(Q))
    return nothing
end

@inline function store_velocity!(u, I, v::SVector{D}) where {D}
    ntuple(d -> (@inbounds u[I, d] = v[d]; nothing), Val(D))
    return nothing
end

"""
    stream_collide!(fnew, f, flags, u, lattice, op, F, walls, I)

節点 `I` の1ステップ(pullと衝突)。カーネルの中身で、バックエンドを知らない。

`StaticWalls` では全節点で無条件に計算して書き込む。固体節点には初期化と同じ値
(重み)を書くので、固体節点の中身は書き込まない場合と変わらない。固体節点の分布は
どこからも読まれない。
"""
@inline function stream_collide!(fnew, f, flags, u, lat::AbstractLattice{D,Q}, op, F,
                                 ::StaticWalls, I::CartesianIndex{D}) where {D,Q}
    T = eltype(f)
    fl = pull(f, flags, lat, I)
    ρ, v = moments(fl, lat, F)
    fo = collide(op, fl, ρ, v, lat, F)
    w = weights(lat, T)
    fluid = @inbounds(flags[I]) == FLUID
    store!(fnew, I, ntuple(q -> ifelse(fluid, fo[q], w[q]), Val(Q)))
    return nothing
end

@inline function stream_collide!(fnew, f, flags, u, lat::AbstractLattice{D,Q}, op, F,
                                 ::MovingWalls, I::CartesianIndex{D}) where {D,Q}
    if @inbounds(flags[I]) == FLUID
        fl = pull(f, flags, u, lat, I)
        ρ, v = moments(fl, lat, F)
        store!(fnew, I, collide(op, fl, ρ, v, lat, F))
    end
    return nothing
end

# 流体節点の密度と速度を書き出す。固体節点の `u`(壁の速度)には触れない。
@inline function macroscopic!(ρ, u, f, flags, lat, F, walls, I)
    if @inbounds(flags[I]) == FLUID
        fl = pull(walls, f, flags, u, lat, I)
        ρI, v = moments(fl, lat, F)
        @inbounds ρ[I] = ρI
        store_velocity!(u, I, v)
    end
    return nothing
end

# KernelAbstractionsの殻。本体に添字を使う式を直接書かない: `@kernel` の本体に書いた
# クロージャの中には `inbounds = true` が届かず、境界検査の分岐が残る。

# streamingと衝突を融合した二格子pullの1ステップ。
@kernel inbounds = true function stream_collide_kernel!(fnew, @Const(f), @Const(flags), @Const(u),
                                                        lat, op, F, walls)
    I = @index(Global, Cartesian)
    stream_collide!(fnew, f, flags, u, lat, op, F, walls, I)
end

@kernel inbounds = true function macroscopic_kernel!(ρ, u, @Const(f), @Const(flags), lat, F, walls)
    I = @index(Global, Cartesian)
    macroscopic!(ρ, u, f, flags, lat, F, walls, I)
end
