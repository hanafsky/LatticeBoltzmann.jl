# モーメント空間の衝突。分布をモーメントに変換し、モーメントを緩和し、分布に戻す。
#
# 節点ごとの衝突 `collide` を3つの段に分けるだけの薄い層で、カーネルからの呼び出し口は
# BGK・TRTと同じ。演算子ごとに次の3つを定義する(引数の並びは `collide` に合わせてある):
#
#     m  = to_moments(op, hl, δρ, u, lattice, F)      # 変換
#     m′ = relax(op, m, δρ, u, lattice, F)            # 緩和
#     h′ = from_moments(op, m′, δρ, u, lattice, F)    # 逆変換
#
# モーメントの表現 `m` は演算子が決める(isbitsであればよい)。ここにあるregularized系は
# 非平衡の応力だけを持つ。保存量(`δρ`、`u`)は引数で別に渡るので `m` に含めなくてよい。

"""
    AbstractMomentCollision <: AbstractCollision

モーメント空間で緩和する衝突演算子。`to_moments`、`relax`、`from_moments` を定義すれば
`collide` はその合成になる。
"""
abstract type AbstractMomentCollision <: AbstractCollision end

"""
    to_moments(op, hl, δρ, u, lattice, F)

重みを引いた分布 `hl` を、演算子 `op` が緩和するモーメントに変換する。
"""
function to_moments end

"""
    relax(op, m, δρ, u, lattice, F)

モーメント `m` を緩和して、衝突後のモーメントを返す。
"""
function relax end

"""
    from_moments(op, m, δρ, u, lattice, F)

衝突後のモーメント `m` から、衝突後の分布(重みを引いた形)を `NTuple{Q,T}` で組み立てる。
"""
function from_moments end

@inline function collide(op::AbstractMomentCollision, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                         lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T}
    m = to_moments(op, fl, δρ, u, lat, F)
    return from_moments(op, relax(op, m, δρ, u, lat, F), δρ, u, lat, F)
end

# ---------------------------------------------------------------------------------------
# 2次のモーメント(応力)
#
# 対称テンソルは行の組 `NTuple{D,SVector{D,T}}` で持つ(`Π[a][b]`)。
# ---------------------------------------------------------------------------------------

"""
    nonequilibrium_stress(hl, δρ, u, lattice, F)

非平衡の応力 `Π = Σ_q c_q c_q (f_q - f^eq_q) + (uF + Fu)/2`。

`f` は計算で持っている分布(Guo forcingでは、運動量が `ρu - F/2` になる分布)、`S` は外力項。
`g = f - f^eq + S/2` と置くと、`g` の0次と1次のモーメントは消え、2次のモーメントがこの `Π` になる。

2次のHermite多項式 `c_a c_b - δ_ab/3` との内積として求める。平衡分布の寄与は `ρ u u` で、
重み(静止状態)の寄与は消えるので、重みを引いた分布のまま計算できる。
"""
@inline function nonequilibrium_stress(fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                                       lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T}
    c = velocities(lat)
    ρ = 1 + δρ
    return ntuple(Val(D)) do a
        @inline
        SVector{D,T}(ntuple(Val(D)) do b
            @inline
            raw = tuplesum(ntuple(@inline(q -> hermite2(c[q], a, b, T) * fl[q]), Val(Q)))
            raw - ρ * u[a] * u[b] + (u[a] * F[b] + F[a] * u[b]) / 2
        end)
    end
end

@inline hermite2(c::SVector{D,Int}, a::Int, b::Int, ::Type{T}) where {D,T} =
    a == b ? T(3 * c[a] * c[a] - 1) / 3 : T(c[a] * c[b])

"""
    stress_projection(Π, lattice, q)

応力 `Π` だけを持つ分布 `(9/2) w_q (c_q c_q - I/3) : Π` の方向 `q` の値。
2次のHermite多項式への射影で、0次と1次のモーメントは消え、2次のモーメントは `Π` になる。
"""
@inline function stress_projection(Π::Tuple{SVector{D,T},Vararg{SVector{D,T}}}, lat::AbstractLattice{D},
                                   q) where {D,T}
    ## 引数の型を `NTuple{D,SVector{D,T}}` と書くと、空のタプルで `T` が決まらない
    c = velocities(lat)[q]
    w = weights(lat, T)[q]
    cΠc = tuplesum(ntuple(@inline(a -> c[a] * sdot(c, Π[a])), Val(D)))
    trΠ = tuplesum(ntuple(@inline(a -> Π[a][a]), Val(D)))
    return w * T(9) / 2 * (cΠc - trΠ / 3)
end

# ---------------------------------------------------------------------------------------
# Regularized BGK
# ---------------------------------------------------------------------------------------

"""
    Regularized(; ν) / Regularized(; τ)

Regularized BGK(Latt & Chopard, Math. Comput. Simul. 72, 165 (2006))。分布の非平衡部分を
2次のモーメント(非平衡の応力 `Π`)に射影してから緩和する:

    f*_q = f^eq_q + (1 - ω) (9/2) w_q (c_q c_q - I/3) : Π

BGKでは高次の非平衡成分(ghost mode)も応力と同じ緩和率で緩和され、`1 - ω` 倍になって残る
(緩和時間が 1/2 に近いと、符号を変えてほぼそのまま残る)。ここではそれを毎ステップ捨てる。
周期領域のせん断層の計算では BGK・TRT より発散しにくいが、常にそうとは限らない
(scripts/11_regularized_collision.jl)。粘性は BGK と同じ `ν = (τ - 1/2) / 3`。

外力(Guo forcing)と併用できる。外力項を `S` として `g = f - f^eq + S/2` を応力に射影し、
最後に `S/2` を足す(`g` の1次のモーメントは消えているので、射影で運動量は変わらない)。

壁の位置について: 高次の成分を緩和率1で平衡に戻すのは、TRTの反対称成分を緩和時間1で
緩和するのに近い。halfway bounce-backの壁がちょうど半格子の位置に来る条件
(magic parameter 3/16)は `τ = 7/8` にあたり、それ以外では壁の位置が `τ` に依存してずれる
(誤差は格子幅の2乗で減る)。
"""
struct Regularized{T<:AbstractFloat} <: AbstractMomentCollision
    ω::T
end
Regularized(; ν = nothing, τ = nothing) = Regularized(1 / _relaxation_time(ν, τ))

"""
    RecursiveRegularized(; ν) / RecursiveRegularized(; τ)

Recursive regularized BGK(Malaspinas, arXiv:1505.06900 (2015))。[`Regularized`](@ref) に加えて、
格子が表せる3次以上のHermite係数も使う。

- 平衡分布: 係数 `a^eq_n = ρ u^n` の項を足す(2次の平衡分布の拡張)。
- 非平衡部分: 高次の係数を、非平衡の応力 `Π` と速度から再帰式で作る。再帰式を解くと、
  添字から2つを選んで `Π` に渡し、残りを速度に渡す選び方すべての和になる。たとえば
  `a_xxy = 2 u_x Π_xy + u_y Π_xx`、`a_xxyy = u_y² Π_xx + u_x² Π_yy + 4 u_x u_y Π_xy`。

使う項は格子による。

- `D2Q9`: 3次(xxy、xyy)と4次(xxyy)。この格子が表せるすべて。
- `D3Q27`: 3次(xxy型6個とxyz)と4次(xxyy型3個とxxyz型3個)。5次と6次は使わない。
- `D3Q19`: 3次の6個の組み合わせ(xxy ± yzz など)。D3Q19では xxy と yzz のHermite多項式が
  直交しないので、和と差に組み替えて射影する。xyz はこの格子では恒等的にゼロ。4次の多項式は
  2次以下の多項式と直交しないので、この実装では使わない。

粘性は BGK と同じ `ν = (τ - 1/2) / 3`。外力(Guo forcing)と併用できるが、外力項は
2次までのまま(高次の平衡分布に合わせた補正はしていない)。
"""
struct RecursiveRegularized{T<:AbstractFloat} <: AbstractMomentCollision
    ω::T
end
RecursiveRegularized(; ν = nothing, τ = nothing) = RecursiveRegularized(1 / _relaxation_time(ν, τ))

const RegularizedFamily{T} = Union{Regularized{T},RecursiveRegularized{T}}

viscosity(op::RegularizedFamily) = (1 / op.ω - 1 // 2) / 3
shear_relaxation(op::RegularizedFamily) = op.ω
with_precision(::Type{T}, op::Regularized) where {T} = Regularized{T}(T(op.ω))
with_precision(::Type{T}, op::RecursiveRegularized) where {T} = RecursiveRegularized{T}(T(op.ω))

@inline to_moments(::RegularizedFamily{T}, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                   lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T} =
    nonequilibrium_stress(fl, δρ, u, lat, F)

@inline relax(op::RegularizedFamily{T}, Π::NTuple{D,SVector{D,T}}, δρ::T, u::SVector{D,T},
              lat::AbstractLattice{D}, F::SVector{D,T}) where {D,T} = map(@inline(row -> (1 - op.ω) * row), Π)

# BGKの衝突 `f* = f - ω (f - f^eq) + (1 - ω/2) S` は、`g = f - f^eq + S/2` を使うと
# `f* = f^eq + (1 - ω) g + S/2` と書ける。`g` を応力への射影で置き換えたものがregularized。
@inline function from_moments(::Regularized{T}, Π::NTuple{D,SVector{D,T}}, δρ::T, u::SVector{D,T},
                              lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T}
    return ntuple(Val(Q)) do q
        @inline
        Sp, Sm = guo_source(u, F, lat, q)
        equilibrium(δρ, u, lat, q) + stress_projection(Π, lat, q) + (Sp + Sm) / 2
    end
end

@inline function from_moments(::RecursiveRegularized{T}, Π::NTuple{D,SVector{D,T}}, δρ::T,
                              u::SVector{D,T}, lat::AbstractLattice{D,Q},
                              F::SVector{D,T}) where {D,Q,T}
    x = higher_coefficients(lat, 1 + δρ, Π, u)
    return ntuple(Val(Q)) do q
        @inline
        Sp, Sm = guo_source(u, F, lat, q)
        equilibrium(δρ, u, lat, q) + stress_projection(Π, lat, q) + higher_part(lat, x, q) +
        (Sp + Sm) / 2
    end
end

# 3次以上の項の、方向 `q` の値。`x` は `higher_coefficients` が返す係数の組。
@inline higher_part(lat::AbstractLattice, x::Tuple{T,Vararg{T}}, q) where {T} =
    weights(lat, T)[q] * tuplesum(map(*, higher_basis(lat, velocities(lat)[q], T), x))

"""
    initial_higher(op, lattice, ρ, Π, u)

初期分布のうち、2次の平衡分布と応力の項のほかに演算子 `op` が持つ成分。`Π` は衝突後の応力。
`Simulation` の初期化が、構築直後の分布を衝突後の形にそろえるのに使う。
"""
initial_higher(::AbstractCollision, lat::AbstractLattice{D,Q}, ρ::T, Π::NTuple{D,SVector{D,T}},
               u::SVector{D,T}) where {D,Q,T} = ntuple(_ -> zero(T), Val(Q))

function initial_higher(::RecursiveRegularized, lat::AbstractLattice{D,Q}, ρ::T,
                        Π::NTuple{D,SVector{D,T}}, u::SVector{D,T}) where {D,Q,T}
    x = higher_coefficients(lat, ρ, Π, u)
    return ntuple(q -> higher_part(lat, x, q), Val(Q))
end

# ---------------------------------------------------------------------------------------
# 3次以上のHermite展開
#
# 多重添字 `n = (n_x, n_y[, n_z])`(各成分は0〜2)のHermite多項式は、1次元の多項式
# `1, c, c² - 1/3` の積。D2Q9 と D3Q27 ではこれらが重みつき内積で直交し、ノルムの2乗は
# `Π_d n_d! / 3^|n|`。分布の展開は `f_q = w_q Σ_n a_n H_n(c_q) / ‖H_n‖²`。
#
# 添字は型 `Val{n}` で渡す。添字についての分岐がコンパイル時に決まり、節点の更新には
# 浮動小数の積和だけが残る(実行時の分岐が残ると、CPUで節点のループがベクトル化されなくなる)。
# ---------------------------------------------------------------------------------------

@inline hermite1(c::Int, n::Int, ::Type{T}) where {T} =
    n == 0 ? one(T) : n == 1 ? T(c) : T(3 * c * c - 1) / 3

@inline hermite(c::SVector{D,Int}, ::Val{n}, ::Type{T}) where {D,n,T} =
    prod(ntuple(@inline(d -> hermite1(c[d], n[d], T)), Val(D)))

# 直交する格子でのノルムの2乗の逆数 `3^|n| / Π_d n_d!`
@inline inverse_norm(::Val{n}, ::Type{T}) where {n,T} =
    prod(map(@inline(m -> m == 0 ? one(T) : m == 1 ? T(3) : T(9) / 2), n))

@inline upow(u::T, m::Int) where {T} = m <= 0 ? one(T) : m == 1 ? u : u * u

"""
    hermite_coefficient(ρ, Π, u, Val(n))

多重添字 `n` のHermite係数。平衡部分 `ρ u^n` と、応力 `Π` から再帰式で作る非平衡部分の和。

非平衡部分は、添字から2つ `(a, b)` を選んで `Π[a][b]` に、残りを速度に渡したものの和。
選び方の数は、`a = b` なら `n_a = 2` のとき1通り、`a ≠ b` なら `n_a n_b` 通り。
`Π` を緩和後の応力にしておけば、和がそのまま衝突後の係数になる(再帰式は `Π` について線形)。
"""
@inline function hermite_coefficient(ρ::T, Π::NTuple{D,SVector{D,T}}, u::SVector{D,T},
                                     ::Val{n}) where {D,T,n}
    eq = ρ * prod(ntuple(@inline(d -> upow(u[d], n[d])), Val(D)))
    neq = tuplesum(ntuple(Val(D)) do a
        @inline
        tuplesum(ntuple(Val(D)) do b
            @inline
            ## 対 (a, b) は a ≤ b の側で1回だけ数える
            mult = a == b ? Int(n[a] == 2) : a < b ? n[a] * n[b] : 0
            rest = prod(ntuple(@inline(d -> upow(u[d], n[d] - Int(d == a) - Int(d == b))), Val(D)))
            mult == 0 ? zero(T) : mult * Π[a][b] * rest
        end)
    end)
    return eq + neq
end

# 格子ごとの高次の項。`higher_basis(lattice, c, T)` が基底関数の値の組、
# `higher_coefficients(lattice, ρ, Π, u)` がそれに掛ける係数(ノルムで割ったもの)の組を返す。

higher_orders(::D2Q9) = (Val((2, 1)), Val((1, 2)), Val((2, 2)))
higher_orders(::D3Q27) = (Val((2, 1, 0)), Val((1, 2, 0)), Val((2, 0, 1)), Val((1, 0, 2)), Val((0, 2, 1)),
                          Val((0, 1, 2)), Val((1, 1, 1)), Val((2, 2, 0)), Val((2, 0, 2)), Val((0, 2, 2)),
                          Val((2, 1, 1)), Val((1, 2, 1)), Val((1, 1, 2)))

@inline higher_basis(lat::Union{D2Q9,D3Q27}, c::SVector{D,Int}, ::Type{T}) where {D,T} =
    map(@inline(n -> hermite(c, n, T)), higher_orders(lat))

@inline higher_coefficients(lat::Union{D2Q9,D3Q27}, ρ::T, Π::NTuple{D,SVector{D,T}},
                            u::SVector{D,T}) where {D,T} =
    map(@inline(n -> inverse_norm(n, T) * hermite_coefficient(ρ, Π, u, n)), higher_orders(lat))

# D3Q19 では3次の xxy 型のうち、(xxy, yzz)、(xyy, xzz)、(xxz, yyz) の対がそれぞれ直交しない
# (内積が -1/27、各々のノルムの2乗は 2/27)。和と差は互いに直交し、2次以下の多項式とも直交する。
# ノルムの2乗は和が 2/27、差が 6/27。和と差の係数 `a_n ± a_m` に合うように射影する。
higher_pairs(::D3Q19) = ((Val((2, 1, 0)), Val((0, 1, 2))), (Val((1, 2, 0)), Val((1, 0, 2))),
                         (Val((2, 0, 1)), Val((0, 2, 1))))

@inline function higher_basis(lat::D3Q19, c::SVector{3,Int}, ::Type{T}) where {T}
    plus = map(@inline(p -> hermite(c, p[1], T) + hermite(c, p[2], T)), higher_pairs(lat))
    minus = map(@inline(p -> hermite(c, p[1], T) - hermite(c, p[2], T)), higher_pairs(lat))
    return (plus..., minus...)
end

@inline function higher_coefficients(lat::D3Q19, ρ::T, Π::NTuple{3,SVector{3,T}},
                                     u::SVector{3,T}) where {T}
    a = map(@inline(p -> (hermite_coefficient(ρ, Π, u, p[1]), hermite_coefficient(ρ, Π, u, p[2]))),
            higher_pairs(lat))
    plus = map(@inline(ab -> T(27) / 2 * (ab[1] + ab[2])), a)
    minus = map(@inline(ab -> T(9) / 2 * (ab[1] - ab[2])), a)
    return (plus..., minus...)
end
