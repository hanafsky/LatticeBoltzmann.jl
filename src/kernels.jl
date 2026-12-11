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
    return 1 + sum(ntuple(q -> @inbounds(f[I, q]), Val(Q)))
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
    wall_correction(fl, f, flags, u, lattice, I)

動く壁の運動量の補正。`fl` は壁を静止とみなして集めた分布(halfway bounce-back済み)で、
上流が固体の方向に `6 w_q ρ (c_q · u_w)` を加える。壁の速度は固体節点の `u` に入っている。

密度 `ρ` には `fl` の和(補正前の、この節点に入ってくる分布の和)を使う。隣の節点を
読まずに求まるので、配列をその場で書き換えるstreamingでも同じ値になる。
"""
@inline function wall_correction(fl::NTuple{Q,T}, flags, u::AbstractArray{T},
                                 lat::AbstractLattice{D,Q}, I::CartesianIndex{D}) where {T,D,Q}
    # `T` は型パラメータから取る。`T = eltype(f)` をクロージャに取り込むと、Julia 1.10 では
    # 具体型として伝わらず、カーネルがコンパイルできなくなる。
    c = velocities(lat)
    w = weights(lat, T)
    sz = size(flags)
    ρ = 1 + sum(fl)
    return ntuple(Val(Q)) do q
        J = upstream(I, c[q], sz)
        @inbounds if flags[J] == FLUID
            fl[q]
        else
            cu = sdot(c[q], node_velocity(u, J, T))
            cu == 0 ? fl[q] : fl[q] + 6 * w[q] * ρ * cu
        end
    end
end

"""
    pull(f, flags, u, lattice, I)

節点 `I` に入ってくる分布を上流から集める。壁が動いている場合の形。
"""
@inline pull(f, flags, u, lat, I) = wall_correction(pull(f, flags, lat, I), flags, u, lat, I)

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
(重みを引いた形ではゼロ)を書くので、固体節点の中身は書き込まない場合と変わらない。固体節点の分布は
どこからも読まれない。
"""
@inline function stream_collide!(fnew, f, flags, u, lat::AbstractLattice{D,Q}, op, F,
                                 ::StaticWalls, I::CartesianIndex{D}) where {D,Q}
    fl = pull(f, flags, lat, I)
    δρ, v = moments(fl, lat, F)
    fo = collide(op, fl, δρ, v, lat, F)
    fluid = @inbounds(flags[I]) == FLUID
    store!(fnew, I, ntuple(q -> ifelse(fluid, fo[q], zero(fo[q])), Val(Q)))
    return nothing
end

@inline function stream_collide!(fnew, f, flags, u, lat::AbstractLattice{D,Q}, op, F,
                                 ::MovingWalls, I::CartesianIndex{D}) where {D,Q}
    if @inbounds(flags[I]) == FLUID
        fl = pull(f, flags, u, lat, I)
        δρ, v = moments(fl, lat, F)
        store!(fnew, I, collide(op, fl, δρ, v, lat, F))
    end
    return nothing
end

# 流体節点の密度と速度を書き出す。固体節点の `u`(壁の速度)には触れない。
#
# `f` が持つのは衝突後の分布。衝突は質量を変えず、運動量を `F` だけ増やす。Guo forcingの速度は
# 衝突前の運動量に `F/2` を足したものなので、衝突後の運動量から `F/2` を引けば同じ値になる。
# したがって隣を読まずにその節点だけで、同じ時刻の密度と速度が求まる。
@inline function macroscopic!(ρ, u, f, flags, lat::AbstractLattice{D,Q}, F, I) where {D,Q}
    if @inbounds(flags[I]) == FLUID
        fl = ntuple(q -> @inbounds(f[I, q]), Val(Q))
        δρ, v = moments(fl, lat, -F)
        @inbounds ρ[I] = 1 + δρ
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

@kernel inbounds = true function macroscopic_kernel!(ρ, u, @Const(f), @Const(flags), lat, F)
    I = @index(Global, Cartesian)
    macroscopic!(ρ, u, f, flags, lat, F, I)
end
