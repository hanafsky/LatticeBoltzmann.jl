# Esoteric pull: 分布の配列1本だけで、その場で書き換えながら進めるstreaming。
# M. Lehmann, "Esoteric Pull and Esoteric Push: Two Simple In-Place Streaming Schemes for the
# Lattice Boltzmann Method on GPUs", Computation 10, 92 (2022) の方式を、論文の記述から実装した。
#
# 速度は逆向きの対 `(i, i+1)`(`i` は偶数、`c_{i+1} = -c_i`)に並んでいる。節点 `x` と、その
# 「正の隣」`p = x + c_i` に注目する。節点 `x` が1ステップで触るのは、対ごとに次の2か所だけ:
#
#   偶数ステップ: 読む `f_i ← A[x, i]`,   `f_{i+1} ← A[p, i+1]`
#                 書く `A[x, i] ← f*_{i+1}`, `A[p, i+1] ← f*_i`
#   奇数ステップ: 読む `f_i ← A[x, i+1]`, `f_{i+1} ← A[p, i]`
#                 書く `A[x, i+1] ← f*_{i+1}`, `A[p, i] ← f*_i`
#
# (`f` は入ってくる分布、`f*` は衝突後の分布。)読む場所と書く場所が同じで、どの場所も
# ちょうど1つの節点からしか触られないので、節点をどの順で(並列に)処理してもよい。
# 書いた値は次のステップで、読むべき節点がちょうど読む場所に置かれている。
#
# 壁(halfway bounce-back): 上流の節点が固体のとき、入ってくる分布は自分が1ステップ前に書いた
# 逆向きの分布になる。それは同じ節点の、対のもう一方のスロットに入っている。つまり
# 「上流が固体ならスロットを入れ替えて読む」だけでよい。読む節点は変わらない。
#
# ステップの偶奇は型 `Val(P)` で渡し、偶数用と奇数用のカーネルを別々にコンパイルする。

"""
    esoteric_pull(walls, f, flags, u, lattice, I, Val(P))

節点 `I` に入ってくる分布を集める。`P` はステップが奇数かどうか。
"""
@inline function esoteric_pull(::StaticWalls, f, flags, u, lat::AbstractLattice{D,Q},
                               I::CartesianIndex{D}, ::Val{P}) where {D,Q,P}
    c = velocities(lat)
    sz = size(flags)
    return ntuple(Val(Q)) do q
        if q == 1
            @inbounds f[I, 1]
        else
            ## 偶数の q は自分の節点から、奇数の q は正の隣(q の上流)から読む。
            ## どちらも上流 `J` が固体ならスロットを入れ替える。両方読んでから選ぶ(分岐を作らない)
            J = upstream(I, c[q], sz)
            K = iseven(q) ? I : J
            r = iseven(q) ? q + 1 : q - 1
            swap = P ⊻ (@inbounds(flags[J]) != FLUID)
            @inbounds ifelse(swap, f[K, r], f[K, q])
        end
    end
end

@inline esoteric_pull(::MovingWalls, f, flags, u, lat, I, par::Val) =
    wall_correction(esoteric_pull(StaticWalls(), f, flags, u, lat, I, par), flags, u, lat, I)

"""
    esoteric_own(f, flags, lattice, I, Val(P))

節点 `I` 自身の、直前のステップの衝突後の分布を集める。`P` は次のステップが奇数かどうか。
ここで読む場所はステップの途中で隣の節点に書き換えられるので、ステップの合間にだけ使える。
"""
@inline function esoteric_own(f, flags, lat::AbstractLattice{D,Q}, I::CartesianIndex{D},
                              ::Val{P}) where {D,Q,P}
    c = velocities(lat)
    sz = size(flags)
    return ntuple(Val(Q)) do q
        if q == 1
            @inbounds f[I, 1]
        elseif iseven(q)
            ## 正の方向の分布は正の隣に置いてある
            @inbounds f[upstream(I, c[q+1], sz), P ? q + 1 : q]
        else
            @inbounds f[I, P ? q - 1 : q]
        end
    end
end

# 衝突後の分布 `fo` を、読んだのと同じ場所に書き戻す。
@inline function esoteric_store!(f, flags, lat::AbstractLattice{D,Q}, I::CartesianIndex{D},
                                 fo::NTuple{Q}, ::Val{P}) where {D,Q,P}
    c = velocities(lat)
    sz = size(flags)
    ntuple(Val(Q)) do q
        if q == 1
            @inbounds f[I, 1] = fo[1]
        elseif iseven(q)
            @inbounds f[I, P ? q + 1 : q] = fo[q+1]
        else
            @inbounds f[upstream(I, c[q], sz), P ? q - 1 : q] = fo[q-1]
        end
        nothing
    end
    return nothing
end

"""
    esoteric_step!(f, flags, u, lattice, op, F, walls, I, Val(P))

節点 `I` の1ステップ。`f` をその場で書き換える。

`StaticWalls` では全節点で無条件に計算して書き込む(kernels.jl と同じ理由)。固体節点は
読んだ値をそのまま同じ場所に書き戻す。固体節点が読み書きする場所のうち流体節点も使うものは、
流体節点がこのステップでは読むだけの場所なので、同じ値の書き戻しは結果を変えない。
"""
@inline function esoteric_step!(f, flags, u, lat::AbstractLattice{D,Q}, op, F,
                                walls::StaticWalls, I::CartesianIndex{D}, par::Val) where {D,Q}
    fl = esoteric_pull(walls, f, flags, u, lat, I, par)
    δρ, v = moments(fl, lat, F)
    fo = collide(op, fl, δρ, v, lat, F)
    fluid = @inbounds(flags[I]) == FLUID
    esoteric_store!(f, flags, lat, I, ntuple(q -> ifelse(fluid, fo[q], fl[opposite(q)]), Val(Q)), par)
    return nothing
end

@inline function esoteric_step!(f, flags, u, lat::AbstractLattice{D,Q}, op, F,
                                walls::MovingWalls, I::CartesianIndex{D}, par::Val) where {D,Q}
    if @inbounds(flags[I]) == FLUID
        fl = esoteric_pull(walls, f, flags, u, lat, I, par)
        δρ, v = moments(fl, lat, F)
        esoteric_store!(f, flags, lat, I, collide(op, fl, δρ, v, lat, F), par)
    end
    return nothing
end

@inline function esoteric_macroscopic!(ρ, u, f, flags, lat, F, I, par::Val)
    if @inbounds(flags[I]) == FLUID
        δρ, v = moments(esoteric_own(f, flags, lat, I, par), lat, -F)
        @inbounds ρ[I] = 1 + δρ
        store_velocity!(u, I, v)
    end
    return nothing
end

@kernel inbounds = true function esoteric_step_kernel!(f, @Const(flags), @Const(u), lat, op, F,
                                                       walls, par)
    I = @index(Global, Cartesian)
    esoteric_step!(f, flags, u, lat, op, F, walls, I, par)
end

@kernel inbounds = true function esoteric_macroscopic_kernel!(ρ, u, @Const(f), @Const(flags), lat, F,
                                                              par)
    I = @index(Global, Cartesian)
    esoteric_macroscopic!(ρ, u, f, flags, lat, F, I, par)
end

# 節点ごとの衝突後の分布(二格子pullの配列と同じ並び)を、偶数ステップの前の配置に並べ替える。
function esoteric_layout(fh::Array{T}, lat::AbstractLattice{D,Q}) where {T,D,Q}
    c = velocities(lat)
    sz = size(fh)[1:D]
    A = similar(fh)
    for I in CartesianIndices(sz), q in 1:Q
        K = q > 1 && iseven(q) ? upstream(I, c[q+1], sz) : I
        A[K, q] = fh[I, q]
    end
    return A
end
