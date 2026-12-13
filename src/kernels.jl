# streamingと、KernelAbstractionsの薄い殻。
#
# 配列の形: 分布 `f` は (格子寸法..., Q)、速度 `u` は (格子寸法..., D)。
# `f` に入っているのは衝突後の分布で、次のステップの冒頭でpullして使う。

const FLUID = 0x00
const SOLID = 0x01
# 開境界の節点。下位2ビットが種別で、その上に内向きの法線(流体側を向く格子速度の番号)を持つ。
const VELOCITY_BC = 0x02   # 速度を与える。値は `u` に入っている
const DENSITY_BC = 0x03    # 密度(圧力)を与える。値は `ρ` に入っている
@inline node_kind(t::UInt8) = t & 0x03
@inline node_normal(t::UInt8) = Int(t >> 2)
@inline open_flag(kind::UInt8, normal::Integer) = kind | (UInt8(normal) << 2)

# 上流の節点。領域の端は周期的につなぐ(周期でない境界は固体節点で作る)。
@inline function upstream(I::CartesianIndex{D}, c::SVector{D,Int}, sz::NTuple{D,Int}) where {D}
    return CartesianIndex(ntuple(Val(D)) do d
        @inline
        s = I[d] - c[d]
        ifelse(s < 1, sz[d], ifelse(s > sz[d], 1, s))
    end)
end

@inline node_velocity(u, I::CartesianIndex{D}, ::Type{T}) where {D,T} =
    SVector{D,T}(ntuple(@inline(d -> @inbounds(u[I, d])), Val(D)))

@inline function node_density(f, I, ::Val{Q}) where {Q}
    return 1 + tuplesum(ntuple(@inline(q -> @inbounds(f[I, q])), Val(Q)))
end

"""
    NodeForce{D,T}(F)

Per-node body force: `F` is an array of shape `(dims..., D)` and `F[I, d]` is the `d`-th
component of the force density at node `I`. A `Simulation` built with `force` given as an
array or a function holds its force as this type; a uniform force is held as an
`SVector{D,T}`. The kernels read the force of a node with `node_force`, so the uniform
case compiles to the same code as before per-node forces existed.
"""
struct NodeForce{D,T,A<:AbstractArray{T}}
    F::A
end
NodeForce{D,T}(F::AbstractArray{T}) where {D,T} = NodeForce{D,T,typeof(F)}(F)

# Turn the array into its device-side form when the force is passed to a kernel
Adapt.adapt_structure(to, nf::NodeForce{D,T}) where {D,T} = NodeForce{D,T}(Adapt.adapt(to, nf.F))

"""
    node_force(F, I)

The force acting on node `I`: `F` itself for a uniform force (`SVector`), the `I`-th entry of
the array for a [`NodeForce`](@ref). The array is read unconditionally (no branch), so the node
loop can still be vectorized on the CPU.
"""
@inline node_force(F::SVector, I) = F
@inline node_force(F::NodeForce{D,T}, I) where {D,T} = node_velocity(F.F, I, T)

# 壁の扱い。カーネルの形を型で選ぶ。
#
# CPUバックエンド(PoCL)は節点のループ(work-itemのループ)をまたいでベクトル化する。
# それが効くのは、節点更新に条件付きの読み書きも内側のループも無いときだけで、
# 効くかどうかでFloat32では2倍以上の差がつく(benchmark/mlups.jl)。
# 動く壁の補正は固体節点の `u` を方向ごとに読むので分岐なしでは割に合わない。そこで
# 壁がすべて静止している計算(大半の計算)には、分岐のない専用の形を使う。
struct StaticWalls end
struct MovingWalls end
# 開境界(速度・密度を与える節点)がある計算。動く壁も扱う一般形。
struct OpenBoundaries end
# 壁までの距離を使う補間bounce-back。壁は静止。開境界も扱う。
struct InterpolatedWalls end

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
        @inline
        J = upstream(I, c[q], sz)
        @inbounds ifelse(flags[J] != SOLID, f[J, q], f[I, opposite(q)])
    end
end

"""
    wall_correction(fl, f, flags, u, lattice, I)

動く壁の運動量の補正。`fl` は壁を静止とみなして集めた分布(halfway bounce-back済み)で、
上流が固体の方向に `6 w_q ρ_w (c_q · u_w)` を加える。壁の速度は固体節点の `u` に入っている。

壁の密度 `ρ_w` には基準の密度 1(重みを引いた形の基準と同じ)を使い、節点の密度は使わない
(issue #83、scripts/25_cavity_instability.jl)。節点の密度(この節点に入ってくる分布の和)を
使うと、補正に密度の偏差に比例する項 `6 w_q δρ (c_q · u_w)` が加わり、

- lid-driven cavity で、1ステップごとに符号が変わり、x 方向にも1節点ごとに符号が変わる縞状のモード(固有値が -1 に近い)が
  これに押されて成長し、数万〜数十万ステップで発散した。
- 隣りあう壁の節点の斜めのリンクの補正が全体で打ち消し合わなくなり、壁の速度が場所によって
  違うと(cavity の隅を止める、滑らかな速度分布)質量が増減した。

基準の密度を使えば、補正の和は壁の速度だけで決まる。平らな壁が一様な速度で接線方向に動くなら
節点ごとに和がゼロになる。速度が場所によって違うと節点ごとにはゼロにならないが、壁に沿って足すと
隣どうしで打ち消し合い、動く区間の両端の項だけが残る(両端で壁の速度がそろっていればゼロ)。
節点の密度を使う場合との差は O(δρ u_w) で、圧縮性の誤差と同じ程度。初期密度を 1 から大きく
離すと(例えば `density = 2`)、密度 ρ0 の流体には速度 `u_w/ρ0` の壁として働く。
"""
@inline function wall_correction(fl::NTuple{Q,T}, flags, u::AbstractArray{T},
                                 lat::AbstractLattice{D,Q}, I::CartesianIndex{D}) where {T,D,Q}
    # `T` は型パラメータから取る。`T = eltype(f)` をクロージャに取り込むと、Julia 1.10 では
    # 具体型として伝わらず、カーネルがコンパイルできなくなる。
    c = velocities(lat)
    w = weights(lat, T)
    sz = size(flags)
    return ntuple(Val(Q)) do q
        @inline
        J = upstream(I, c[q], sz)
        @inbounds if flags[J] != SOLID
            fl[q]
        else
            cu = sdot(c[q], node_velocity(u, J, T))
            cu == 0 ? fl[q] : fl[q] + 6 * w[q] * cu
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
@inline pull(::OpenBoundaries, f, flags, u, lat, I) = pull(f, flags, u, lat, I)

# 書き込みは `for q in 1:Q` で回さず展開する。ループのままだとQ=19では展開されずに残り、
# タプルがスタックに置かれ、節点のループがベクトル化されなくなる。
@inline function store!(f, I, fl::NTuple{Q}) where {Q}
    ntuple(@inline(q -> (@inbounds f[I, q] = fl[q]; nothing)), Val(Q))
    return nothing
end

@inline function store_velocity!(u, I, v::SVector{D}) where {D}
    ntuple(@inline(d -> (@inbounds u[I, d] = v[d]; nothing)), Val(D))
    return nothing
end

"""
    pull_interpolated(f, flags, qw, lattice, I)

節点 `I` に入ってくる分布を集める。上流が固体の方向は、壁までの距離を使う線形の補間bounce-back
(Bouzidi, Firdaouss & Lallemand, Phys. Fluids 13, 3452 (2001))で与える。

入ってくる方向を `q`、その逆(壁へ向かう方向)を `o` とし、`I` から壁までの距離を1リンクの
長さで割ったものを `d = qw[I, q]` とする(0 < d ≤ 1)。衝突後の分布 `f` から

- `d < 1/2`: `2d f[I, o] + (1 - 2d) f[I + c_q, o]`(壁から遠い側の隣を使う)
- `d ≥ 1/2`: `(f[I, o] + (2d - 1) f[I, q]) / 2d`

`d = 1/2` ではどちらもhalfway bounce-backに一致する。`d < 1/2` で遠い側の隣が固体なら
halfway bounce-backにする。重みの和が1なので、重みを引いた分布のままで成り立つ。
"""
@inline function pull_interpolated(f::AbstractArray{T}, flags, qw, lat::AbstractLattice{D,Q},
                                   I::CartesianIndex{D}) where {T,D,Q}
    c = velocities(lat)
    sz = size(flags)
    return ntuple(Val(Q)) do q
        @inline
        J = upstream(I, c[q], sz)
        @inbounds if flags[J] != SOLID
            f[J, q]
        else
            o = opposite(q)
            d = qw[I, q]
            if d < T(0.5)
                K = upstream(I, -c[q], sz)
                flags[K] != SOLID ? 2d * f[I, o] + (1 - 2d) * f[K, o] : f[I, o]
            else
                (f[I, o] + (2d - 1) * f[I, q]) / (2d)
            end
        end
    end
end

"""
    open_boundary(fl, t, ub, δρb, lattice)

開境界の節点で、入ってくる分布 `fl` を作り直し、密度の偏差と速度と合わせて返す。
`t` は節点のフラグ、`ub` と `δρb` は与えられた速度と密度の偏差(種別に応じて片方だけ使う)。

内向きの法線を `n` とすると、`c·n > 0` の方向の分布は領域の外から来るはずのもので、
集めた値には意味がない。残りの分布から次のように閉じる(regularized境界条件、
Latt & Chopard, Phys. Rev. E 77, 056703 (2008))。

1. 質量の関係 `ρ (1 - u·n) = Σ_{c·n=0} f + 2 Σ_{c·n<0} f` から、速度境界なら密度を、
   密度境界なら法線方向の速度を求める(密度境界では接線方向の速度をゼロとする)。
2. 外から来る方向の非平衡部分を、逆向きの方向の非平衡部分で置き換えて(bounce-back)、
   非平衡の応力 `Π = Σ c c f^neq` を求める。
3. 全方向の分布を `f^eq + (9/2) w (c c - I/3) : Π` で作り直す。

節点の中だけで閉じていて、次元にも格子にもstreamingの方式にもよらない。
外力 `F` は考慮していない。
"""
@inline function open_boundary(fl::NTuple{Q,T}, t::UInt8, ub::SVector{D,T}, δρb::T,
                               lat::AbstractLattice{D,Q}) where {D,Q,T}
    c = velocities(lat)
    n = SVector{D,T}(@inbounds c[node_normal(t)])
    cn = normal_components(c, node_normal(t))
    S = tuplesum(ntuple(@inline(q -> ifelse(cn[q] == 0, fl[q], ifelse(cn[q] < 0, 2 * fl[q], zero(T)))), Val(Q)))
    isvelocity = node_kind(t) == VELOCITY_BC
    δρ = isvelocity ? (S + sdot(n, ub)) / (1 - sdot(n, ub)) : δρb
    ## 1 に近い数どうしの引き算を避けた形(単精度での桁落ちを防ぐ)
    v = isvelocity ? ub : (δρb - S) / (1 + δρb) * n
    feq = equilibrium(δρ, v, lat)
    fneq = ntuple(@inline(q -> ifelse(cn[q] > 0, fl[opposite(q)] - feq[opposite(q)], fl[q] - feq[q])), Val(Q))
    ## 応力の各行 Π[a, :]
    Π = ntuple(@inline(a -> tuplesum(ntuple(@inline(q -> (fneq[q] * c[q][a]) * SVector{D,T}(c[q])), Val(Q)))), Val(D))
    freg = ntuple(@inline(q -> feq[q] + stress_projection(Π, lat, q)), Val(Q))
    return freg, δρ, v
end

# 各格子速度の、法線(格子速度 `k` 番)方向の成分。格子速度の組を引数の型で受けるのは、
# 格子を抽象型のまま解析する静的解析(JET)が、別々の格子の速度どうしの内積を疑わないようにするため。
@inline normal_components(c::Tuple, k::Int) = map(@inline(cq -> sdot(cq, @inbounds(c[k]))), c)

# 節点の種別に応じて、衝突に渡す分布と巨視量を決める。
@inline function node_state(fl::NTuple{Q,T}, t::UInt8, ρ, u::AbstractArray{T}, lat::AbstractLattice{D,Q}, F,
                            I::CartesianIndex{D}) where {D,Q,T}
    if t == FLUID
        δρ, v = moments(fl, lat, F)
        return fl, δρ, v
    else
        return open_boundary(fl, t, node_velocity(u, I, T), @inbounds(ρ[I]) - 1, lat)
    end
end

"""
    stream_collide!(fnew, f, flags, ρ, u, lattice, op, F, walls, I)

節点 `I` の1ステップ(pullと衝突)。カーネルの中身で、バックエンドを知らない。

`StaticWalls` では全節点で無条件に計算して書き込む。固体節点には初期化と同じ値
(重みを引いた形ではゼロ)を書くので、固体節点の中身は書き込まない場合と変わらない。固体節点の分布は
どこからも読まれない。
"""
@inline function stream_collide!(fnew, f, flags, ρ, u, lat::AbstractLattice{D,Q}, op, F,
                                 ::StaticWalls, I::CartesianIndex{D}) where {D,Q}
    fl = pull(f, flags, lat, I)
    FI = node_force(F, I)
    δρ, v = moments(fl, lat, FI)
    fo = collide(local_collision(op, I), fl, δρ, v, lat, FI)
    fluid = @inbounds(flags[I]) == FLUID
    store!(fnew, I, ntuple(@inline(q -> ifelse(fluid, fo[q], zero(fo[q]))), Val(Q)))
    return nothing
end

@inline function stream_collide!(fnew, f, flags, ρ, u, lat::AbstractLattice{D,Q}, op, F,
                                 ::MovingWalls, I::CartesianIndex{D}) where {D,Q}
    if @inbounds(flags[I]) == FLUID
        fl = pull(f, flags, u, lat, I)
        FI = node_force(F, I)
        δρ, v = moments(fl, lat, FI)
        store!(fnew, I, collide(local_collision(op, I), fl, δρ, v, lat, FI))
    end
    return nothing
end

@inline function stream_collide!(fnew, f, flags, ρ, u, lat::AbstractLattice{D,Q}, op, F,
                                 ::OpenBoundaries, I::CartesianIndex{D}) where {D,Q}
    t = @inbounds flags[I]
    if t != SOLID
        FI = node_force(F, I)
        fl, δρ, v = node_state(pull(f, flags, u, lat, I), t, ρ, u, lat, FI, I)
        store!(fnew, I, collide(local_collision(op, I), fl, δρ, v, lat, FI))
    end
    return nothing
end

# 補間bounce-backの1ステップ。固体でない節点だけを更新する。
@inline function stream_collide_interpolated!(fnew, f, flags, ρ, u, qw, lat::AbstractLattice{D,Q},
                                              op, F, I::CartesianIndex{D}) where {D,Q}
    t = @inbounds flags[I]
    if t != SOLID
        FI = node_force(F, I)
        fl, δρ, v = node_state(pull_interpolated(f, flags, qw, lat, I), t, ρ, u, lat, FI, I)
        store!(fnew, I, collide(local_collision(op, I), fl, δρ, v, lat, FI))
    end
    return nothing
end

# 流体節点の密度と速度を書き出す。固体節点の `u`(壁の速度)には触れない。開境界の節点では、
# 与えられた値(速度境界の `u`、密度境界の `ρ`)を上書きしない。
#
# `f` が持つのは衝突後の分布。衝突は質量を変えず、運動量を `F` だけ増やす。Guo forcingの速度は
# 衝突前の運動量に `F/2` を足したものなので、衝突後の運動量から `F/2` を引けば同じ値になる。
# したがって隣を読まずにその節点だけで、同じ時刻の密度と速度が求まる。
@inline function macroscopic!(ρ, u, f, flags, lat::AbstractLattice{D,Q}, F, I) where {D,Q}
    t = @inbounds flags[I]
    if t != SOLID
        fl = ntuple(@inline(q -> @inbounds(f[I, q])), Val(Q))
        write_macroscopic!(ρ, u, t, I, moments(fl, lat, -node_force(F, I))...)
    end
    return nothing
end

@inline function write_macroscopic!(ρ, u, t::UInt8, I, δρ, v)
    node_kind(t) == DENSITY_BC || (@inbounds ρ[I] = 1 + δρ)
    node_kind(t) == VELOCITY_BC || store_velocity!(u, I, v)
    return nothing
end

# KernelAbstractionsの殻。本体に添字を使う式を直接書かない: `@kernel` の本体に書いた
# クロージャの中には `inbounds = true` が届かず、境界検査の分岐が残る。

# streamingと衝突を融合した二格子pullの1ステップ。
@kernel inbounds = true function stream_collide_kernel!(fnew, @Const(f), @Const(flags), @Const(ρ),
                                                        @Const(u), lat, op, F, walls)
    I = @index(Global, Cartesian)
    stream_collide!(fnew, f, flags, ρ, u, lat, op, F, walls, I)
end

@kernel inbounds = true function macroscopic_kernel!(ρ, u, @Const(f), @Const(flags), lat, F)
    I = @index(Global, Cartesian)
    macroscopic!(ρ, u, f, flags, lat, F, I)
end

@kernel inbounds = true function stream_collide_interpolated_kernel!(fnew, @Const(f), @Const(flags),
                                                                     @Const(ρ), @Const(u), @Const(qw),
                                                                     lat, op, F)
    I = @index(Global, Cartesian)
    stream_collide_interpolated!(fnew, f, flags, ρ, u, qw, lat, op, F, I)
end
