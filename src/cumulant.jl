# central-moment(cascaded)衝突と cumulant 衝突。
#
# 速度集合が1次元の {-1, 0, 1} の直積になっている格子(D2Q9、D3Q27)用。moments.jl の3段
# (`to_moments`、`relax`、`from_moments`)に乗せてある。
#
# 2つの演算子は同じモーメントの表現を共有する。多重添字 `n = (n_x, n_y[, n_z])`(各成分 0〜2)に
# ついて、流速 `u` のまわりの central Hermite モーメント
#
#     k_n = Σ_q f_q Π_d H_{n_d}(c_qd - u_d),   H_0 = 1, H_1(ξ) = ξ, H_2(ξ) = ξ² - 1/3
#
# を使う。ふつうの central moment `κ_n = Σ_q f_q Π_d (c_qd - u_d)^{n_d}` とは、方向ごとの
# 「2次から 0次の 1/3 を引く」という線形の変換で移り合う。こちらを使う理由は2つある。
#
# - 平衡(連続のMaxwell分布の central moment、`κ^eq = ρ Π_d (1, 0, 1/3)[n_d]`)は `k^eq_0 = ρ` だけで、
#   残りはすべてゼロ。`to_moments` は平衡からの差(0次の成分をゼロにしたもの)を返すので、
#   モーメントはどれも小さな量で、単精度でも `1/9` のような定数との引き算が現れない。
# - 重み `w_q`(静止状態)の `k_n` は `Π_d (-u_d)^{n_d}` になる(静止した質点の central moment と同じ)。
#   分布は重みを引いた形 `h = f - w` で持っているので、`h` を変換してからこれを足せばよく、
#   重みを足し戻す必要がない。
# - cumulant と central moment の関係式(Geier et al. 2015)は、モーメント母関数の対数の展開係数の
#   間の恒等式なので、母関数に `exp(-|ξ|²/6)` を掛けたもの(その展開係数が `k_n`)にもそのまま
#   成り立つ。変わるのは2次の対角成分の cumulant だけで、`ρ/3` が引かれて平衡でゼロになる。
#   したがって `k_n` にふつうの関係式を当てれば、積の項どうしの桁落ち(`κ_220 - κ_200 κ_020 / ρ` は
#   `ρ/9 - ρ/9` の形)が起きない。
#
# 外力: 流速は `u = (Σ c f + F/2) / ρ`(Guo forcing と同じ)なので、衝突前の分布の1次の central
# moment は `-F/2`。外力の半分を先に加え、衝突し、残りの半分を加えると考えると、衝突は1次の
# central moment がゼロの分布に作用し、衝突後の1次の central moment は `+F/2` になる。外力が
# 変えるのは1次の `k_n` だけで(Maxwell分布を `F` だけずらす外力項の `k_n` は1次のほかゼロ)、
# 高次の外力項は要らない。`to_moments` は1次の成分をゼロにして返し、`from_moments` が `F/2` を入れる。

# ---------------------------------------------------------------------------------------
# 直積の並び
#
# 位置 `p = 1 + Σ_d n_d 3^(d-1)`(`n_d` は 0〜2)。分布では `n_d = c_d + 1`、モーメントでは
# `n_d` が方向 `d` の次数。
# ---------------------------------------------------------------------------------------

@inline tensor_stride(d::Int) = d == 1 ? 1 : d == 2 ? 3 : 9
@inline tensor_digit(p::Int, d::Int) = (p - 1) ÷ tensor_stride(d) % 3
@inline tensor_digits(p::Int, ::Val{D}) where {D} = ntuple(@inline(d -> tensor_digit(p, d)), Val(D))
@inline moment_order(p::Int, v::Val) = tuplesum(tensor_digits(p, v))
# 次数がちょうど2の方向(無ければ0)。2次の対角成分の方向を引くのに使う
@inline squared_axis(p::Int, v::Val{D}) where {D} =
    tuplesum(ntuple(@inline(d -> d * Int(tensor_digit(p, d) == 2)), Val(D)))

function _tensor_order(lat::AbstractLattice{D,Q}) where {D,Q}
    c = velocities(lat)
    return ntuple(p -> findfirst(==(SVector{D,Int}(tensor_digits(p, Val(D)) .- 1)), c)::Int, Val(Q))
end
_inverse_order(t::NTuple{Q,Int}) where {Q} = ntuple(q -> findfirst(==(q), t)::Int, Val(Q))

const TENSOR_ORDER_D2Q9 = _tensor_order(D2Q9())
const TENSOR_ORDER_D3Q27 = _tensor_order(D3Q27())
const LATTICE_ORDER_D2Q9 = _inverse_order(TENSOR_ORDER_D2Q9)
const LATTICE_ORDER_D3Q27 = _inverse_order(TENSOR_ORDER_D3Q27)

# 直積の並びの位置 `p` にある格子速度の番号と、その逆
@inline tensor_order(::D2Q9) = TENSOR_ORDER_D2Q9
@inline tensor_order(::D3Q27) = TENSOR_ORDER_D3Q27
@inline lattice_order(::D2Q9) = LATTICE_ORDER_D2Q9
@inline lattice_order(::D3Q27) = LATTICE_ORDER_D3Q27

@inline setat(t::NTuple{N,T}, v::T, i::Int) where {N,T} = ntuple(@inline(j -> j == i ? v : @inbounds(t[j])), Val(N))

# ---------------------------------------------------------------------------------------
# 1次元の変換を方向ごとに掛ける
#
# `sweep(f, a, u, Val(S))` は、歩幅 `S` の方向に並ぶ3つ組 `(a[b], a[b+S], a[b+2S])` ごとに
# `f(3つ組..., u, α)`(`α` は 0〜2、出力の位置)を計算する。位置の計算は定数に畳み込まれ、
# 節点の更新には浮動小数の演算だけが残る。
# ---------------------------------------------------------------------------------------

@inline function sweep(f::F, a::NTuple{N,T}, u::T, ::Val{S}) where {F,N,T,S}
    return ntuple(Val(N)) do p
        @inline
        α = (p - 1) ÷ S % 3
        b = p - α * S
        @inbounds f(a[b], a[b+S], a[b+2S], u, α)
    end
end

@inline sweeps(f::F, a::NTuple{N,T}, u::SVector{2,T}) where {F,N,T} =
    sweep(f, sweep(f, a, u[1], Val(1)), u[2], Val(3))
@inline sweeps(f::F, a::NTuple{N,T}, u::SVector{3,T}) where {F,N,T} =
    sweep(f, sweep(f, sweep(f, a, u[1], Val(1)), u[2], Val(3)), u[3], Val(9))

# 分布 (c = -1, 0, 1 の値) → central Hermite モーメント (0次, 1次, 2次)
@inline function central_forward(lo::T, mid::T, hi::T, u::T, α::Int) where {T}
    s, d = hi + lo, hi - lo
    k0 = s + mid
    k1 = d - u * k0
    ## 2次: s - 2u d + u² k0 - k0/3
    return α == 0 ? k0 : α == 1 ? k1 : s - k0 / 3 - u * (d + k1)
end

# central Hermite モーメント → 分布
@inline function central_inverse(k0::T, k1::T, k2::T, u::T, α::Int) where {T}
    d = k1 + u * k0
    s = k2 + k0 / 3 + u * (d + k1)
    return α == 0 ? (s - d) / 2 : α == 1 ? k0 - s : (s + d) / 2
end

# central Hermite モーメント ↔ ふつうの central moment(どちらも平衡からの差)。`u` は使わない
@inline to_raw(k0::T, k1::T, k2::T, ::T, α::Int) where {T} = α == 0 ? k0 : α == 1 ? k1 : k2 + k0 / 3
@inline from_raw(k0::T, k1::T, k2::T, ::T, α::Int) where {T} = α == 0 ? k0 : α == 1 ? k1 : k2 - k0 / 3

# 重み(静止状態)の central Hermite モーメント `Π_d (-u_d)^{n_d}`
@inline rest_power(u::T, n::Int) where {T} = n == 0 ? one(T) : n == 1 ? -u : u * u
@inline rest_moment(u::SVector{D,T}, p::Int) where {D,T} =
    prod(ntuple(@inline(d -> rest_power(@inbounds(u[d]), tensor_digit(p, d))), Val(D)))

# ---------------------------------------------------------------------------------------
# 演算子
# ---------------------------------------------------------------------------------------

"""
    CentralMoment(; ν, ωb = 1, ωh = 1) / CentralMoment(; τ, ωb = 1, ωh = 1)

central-moment 衝突(cascaded LBM)。流速とともに動く座標系でのモーメント
`κ_n = Σ_q f_q Π_d (c_qd - u_d)^{n_d}` を、連続のMaxwell分布の値
`κ^eq_n = ρ Π_d (1, 0, 1/3)[n_d]` へ緩和する。`D2Q9` と `D3Q27` で使える。

- Geier, Greiner & Korvink, Phys. Rev. E 73, 066705 (2006)(cascaded LBM)
- De Rosis, EPL 116, 44003 (2016)、Phys. Rev. E 95, 013310 (2017)(直交化しない central moment。
  ここの定式化はこちらに近い)

緩和率は3つ。

- `ν`(または `τ`): せん断の緩和。2次の非対角成分と、対角成分の差に使う。粘性は BGK と同じ
  `ν = (τ - 1/2) / 3`
- `ωb`: 2次の対角成分の和(体積粘性を決める)の緩和率
- `ωh`: 3次以上の緩和率

`ωb` と `ωh` の既定は 1(平衡の値にする)。`ωh = 1` で外力が無ければ、衝突後の3次以上の
central moment は `ρ Π_d (1, 0, 1/3)[n_d]` になる(外力があると、1次の central moment `F/2` に
比例する分だけずれる)。

一様な流れの不動点は、方向ごとの平衡分布の積(`D3Q27` なら速度の6次までの項を持つ)で、
2次の平衡分布ではない。`Simulation` の初期化はこの形に合わせる。

外力(Guo forcing)と併用できる。流速に外力の半分を含め、衝突の前後で1次の central moment を
`-F/2` から `+F/2` に変える(Fei & Luo, Phys. Rev. E 96, 053307 (2017) の整合的な外力項と同じ結果に
なる)。`D3Q19` では使えない(速度集合が直積でない)。
"""
struct CentralMoment{T<:AbstractFloat} <: AbstractMomentCollision
    ω::T
    ωb::T
    ωh::T
end

"""
    Cumulant(; ν, ωb = 1, ωh = 1) / Cumulant(; τ, ωb = 1, ωh = 1)

cumulant 衝突(Geier, Schönherr, Pasquali & Krafczyk, Comput. Math. Appl. 70, 507 (2015))。
分布の cumulant(モーメント母関数の対数の展開係数)を緩和する。平衡では、密度・運動量と
2次の対角成分(`ρ/3`)のほかはすべてゼロ。`D3Q27` と `D2Q9` で使える。

3次までの cumulant は central moment と同じで、4次以上が違う。たとえば

    C_220 = κ_220 - (κ_200 κ_020 + 2 κ_110²) / ρ

[`CentralMoment`](@ref) は `κ_220` を平衡の値 `ρ/9` に緩和するが、こちらは `C_220` をゼロに
緩和するので、`ωh = 1` なら衝突後の `κ_220` は衝突後の2次のモーメントの積
`(κ_200 κ_020 + 2 κ_110²) / ρ` になる(非平衡の応力が高次のモーメントに反映される)。`D2Q9` では4次の `C_22` だけがこの形で、
`D3Q27` では4次(6個)、5次(3個)、6次(1個)にある。

緩和率は [`CentralMoment`](@ref) と同じ3つ(`ν` または `τ`、`ωb`、`ωh`)。既定の `ωb = ωh = 1` は、
論文の「せん断の緩和率 ω₁ のほかはすべて 1」という標準の設定にあたる。論文は3次以上の緩和率を
次数と対称性ごとに分けているが(ω₃〜ω₁₀)、ここでは1つの `ωh` にまとめてある。
パラメータ化された版(Geier, Pasquali & Schönherr, J. Comput. Phys. 348, 862 (2017))の
4次の cumulant の補正と、3次の cumulant の制限器は入れていない。

2次の対角成分には、論文と同じく Galilei 不変性の補正を入れる。格子速度が3値なので3次の
モーメント `Σ c_x³ f` は独立でなく、法線応力の粘性が流速に依存する(誤差は `u_x² ∂u_x/∂x` に
比例)。速度の勾配 `∂u_a/∂x_a` を衝突前の2次の cumulant から見積もり、衝突後の対角成分から
`3ρ (1 - ω/2) u_a² ∂u_a/∂x_a` を引く(対角成分の差には `ω`、和には `ωb` を使う)。

外力の扱いと不動点は [`CentralMoment`](@ref) と同じ。`D3Q19` では使えない。
"""
struct Cumulant{T<:AbstractFloat} <: AbstractMomentCollision
    ω::T
    ωb::T
    ωh::T
end

const CentralFamily{T} = Union{CentralMoment{T},Cumulant{T}}

function _central_rates(ν, τ, ωb, ωh)
    all(ω -> 0 < ω < 2, (ωb, ωh)) ||
        throw(ArgumentError("緩和率 ωb、ωh は 0 より大きく 2 より小さくしてください: ωb = $ωb, ωh = $ωh"))
    ## 型はせん断の緩和率に合わせる(既定の整数の 1 が倍精度への昇格を起こさないように)
    ω, b, h = promote(1 / _relaxation_time(ν, τ), ωb, ωh)
    return ω, b, h
end
CentralMoment(; ν = nothing, τ = nothing, ωb = 1, ωh = 1) = CentralMoment(_central_rates(ν, τ, ωb, ωh)...)
Cumulant(; ν = nothing, τ = nothing, ωb = 1, ωh = 1) = Cumulant(_central_rates(ν, τ, ωb, ωh)...)

viscosity(op::CentralFamily) = (1 / op.ω - 1 // 2) / 3
shear_relaxation(op::CentralFamily) = op.ω
with_precision(::Type{T}, op::CentralMoment) where {T} = CentralMoment{T}(T(op.ω), T(op.ωb), T(op.ωh))
with_precision(::Type{T}, op::Cumulant) where {T} = Cumulant{T}(T(op.ω), T(op.ωb), T(op.ωh))

"""
    check_collision(op, lattice)

衝突演算子 `op` が格子 `lattice` で使えなければ `ArgumentError` を投げる。`Simulation` の構築時に呼ばれる。
"""
check_collision(::AbstractCollision, ::AbstractLattice) = nothing
check_collision(::CentralFamily, ::Union{D2Q9,D3Q27}) = nothing
check_collision(op::CentralFamily, lat::AbstractLattice) = throw(ArgumentError(
    "$(nameof(typeof(op))) は D2Q9 と D3Q27 でだけ使えます(速度集合が {-1, 0, 1} の直積の格子)。" *
    "$(nameof(typeof(lat))) では使えません"))

# ---------------------------------------------------------------------------------------
# 変換
# ---------------------------------------------------------------------------------------

# 流速 `u` のまわりの central Hermite モーメントの、平衡からの差。直積の並びの `NTuple{Q,T}` で、
# 0次と1次の成分はゼロにしてある(0次は平衡と同じ `ρ`、1次は外力の半分を加えた分布ではゼロ)。
@inline function to_moments(::CentralFamily{T}, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                            lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T}
    t = tensor_order(lat)
    k = sweeps(central_forward, ntuple(@inline(p -> @inbounds(fl[t[p]])), Val(Q)), u)
    return ntuple(@inline(p -> moment_order(p, Val(D)) < 2 ? zero(T) : @inbounds(k[p]) + rest_moment(u, p)), Val(Q))
end

@inline function from_moments(::CentralFamily{T}, m::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                              lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T}
    ## 重みを引いた分布のモーメントに直す。0次は δρ、1次は `F/2 - (-u)`
    k = ntuple(Val(Q)) do p
        @inline
        o = moment_order(p, Val(D))
        a = tuplesum(ntuple(@inline(d -> d * tensor_digit(p, d)), Val(D)))   # 1次の成分の方向(o == 1 のとき)
        o == 0 ? δρ : o == 1 ? @inbounds(F[a] / 2 + u[a]) : @inbounds(m[p]) - rest_moment(u, p)
    end
    h = sweeps(central_inverse, k, u)
    l = lattice_order(lat)
    return ntuple(@inline(q -> @inbounds(h[l[q]])), Val(Q))
end

# ---------------------------------------------------------------------------------------
# 緩和
#
# central Hermite モーメント `m` を、演算子が緩和する量(`CentralMoment` はふつうの central
# moment、`Cumulant` は cumulant)に直し、次数ごとの緩和率を掛け、元に戻す。どちらの量も、
# 2次までは `m` と同じ値になる。
# ---------------------------------------------------------------------------------------

@inline to_relaxed(::CentralMoment{T}, m::NTuple{Q,T}, u::SVector{D,T}, ρinv::T) where {D,Q,T} =
    sweeps(to_raw, m, u)
@inline from_relaxed(::CentralMoment{T}, x::NTuple{Q,T}, u::SVector{D,T}, ρinv::T) where {D,Q,T} =
    sweeps(from_raw, x, u)
@inline to_relaxed(::Cumulant{T}, m::NTuple{Q,T}, u::SVector{D,T}, ρinv::T) where {D,Q,T} =
    to_cumulants(m, ρinv)
@inline from_relaxed(::Cumulant{T}, x::NTuple{Q,T}, u::SVector{D,T}, ρinv::T) where {D,Q,T} =
    from_cumulants(x, ρinv)

@inline function relax(op::CentralFamily{T}, m::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                       lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T}
    ρinv = 1 / (1 + δρ)
    x = to_relaxed(op, m, u, ρinv)
    normal = SVector{D,T}(ntuple(@inline(a -> @inbounds(x[1+2*tensor_stride(a)])), Val(D)))
    relaxed = relax_normal(op, normal, u)
    xo = ntuple(Val(Q)) do p
        @inline
        o = moment_order(p, Val(D))
        a = squared_axis(p, Val(D))
        o < 2 ? zero(T) : o > 2 ? (1 - op.ωh) * @inbounds(x[p]) :
        a == 0 ? (1 - op.ω) * @inbounds(x[p]) : @inbounds(relaxed[a])
    end
    return from_relaxed(op, xo, u, ρinv)
end

# 2次の対角成分(平衡からの差)。差(偏差成分)はせん断の緩和率、和は `ωb` で緩和する。
@inline function relax_normal(op::CentralMoment{T}, x::SVector{D,T}, u::SVector{D,T}) where {D,T}
    mean = sum(x) / D
    return (1 - op.ω) * (x .- mean) .+ (1 - op.ωb) * mean
end

# cumulant では Galilei 不変性の補正が付く(Geier et al. 2015)。速度の勾配は、衝突前の2次の
# cumulant と Chapman-Enskog 展開の関係 `x_a - mean = -(2ρ / 3ω)(∂_a u_a - ∇·u / D)`、
# `mean = -(2ρ / 3ωb) ∇·u / D` から求める。`g[a] = ρ u_a² ∂_a u_a`。
@inline function relax_normal(op::Cumulant{T}, x::SVector{D,T}, u::SVector{D,T}) where {D,T}
    mean = sum(x) / D
    g = -T(3) / 2 * (u .* u) .* (op.ω * (x .- mean) .+ op.ωb * mean)
    gmean = sum(g) / D
    return (1 - op.ω) * (x .- mean) .+ (1 - op.ωb) * mean .-
           3 * ((1 - op.ω / 2) * (g .- gmean) .+ (1 - op.ωb / 2) * gmean)
end

# ---------------------------------------------------------------------------------------
# cumulant と central moment の関係(Geier et al. 2015 の付録の式)
#
# 1次の central moment がゼロのとき、3次までは一致し、4次以上は低次のモーメントの積を引く。
# 引数 `s1, s2, s3` は方向の歩幅(1, 3, 9 の並べ替え)で、`k[1 + a s1 + b s2 + c s3]` が
# その並べ替えでの添字 `(a, b, c)` の成分。同じ形の式を方向の入れ替えで使い回す。
# ここの `k` は central Hermite モーメント(平衡からの差)で、式の形はふつうの central moment のものと
# 同じ(ファイル冒頭の説明)。
# ---------------------------------------------------------------------------------------

# C_220 = k_220 - (k_200 k_020 + 2 k_110²) / ρ
@inline products_220(k::Tuple, s1::Int, s2::Int) =
    @inbounds k[1+2s1] * k[1+2s2] + 2 * k[1+s1+s2]^2

# C_211 = k_211 - (k_200 k_011 + 2 k_110 k_101) / ρ
@inline products_211(k::Tuple, s1::Int, s2::Int, s3::Int) =
    @inbounds k[1+2s1] * k[1+s2+s3] + 2 * k[1+s1+s2] * k[1+s1+s3]

# C_122 = k_122 - (k_002 k_120 + k_020 k_102 + 4 k_011 k_111 + 2 (k_101 k_021 + k_110 k_012)) / ρ
@inline products_122(k::Tuple, s1::Int, s2::Int, s3::Int) =
    @inbounds k[1+2s3] * k[1+s1+2s2] + k[1+2s2] * k[1+s1+2s3] + 4 * k[1+s2+s3] * k[1+s1+s2+s3] +
              2 * (k[1+s1+s3] * k[1+2s2+s3] + k[1+s1+s2] * k[1+s2+2s3])

# C_222 = k_222 - products_222 / ρ + products_222_cubic / ρ²
@inline products_222(k::NTuple{27,T}) where {T} =
    @inbounds 4 * k[14]^2 + k[3] * k[25] + k[7] * k[21] + k[19] * k[9] +
              4 * (k[13] * k[15] + k[11] * k[17] + k[5] * k[23]) +
              2 * (k[8] * k[20] + k[6] * k[22] + k[12] * k[16])
@inline products_222_cubic(k::NTuple{27,T}) where {T} =
    @inbounds 16 * k[5] * k[11] * k[13] + 4 * (k[11]^2 * k[7] + k[13]^2 * k[3] + k[5]^2 * k[19]) +
              2 * k[3] * k[7] * k[19]

# 位置 `p` の成分に `w * (積の項)` を足す。`x` が書き換える組、`k` が積の項を計算する組
@inline function shift_220(x::NTuple{N,T}, k::NTuple{N,T}, w::T, s1::Int, s2::Int) where {N,T}
    p = 1 + 2s1 + 2s2
    return setat(x, @inbounds(x[p]) + w * products_220(k, s1, s2), p)
end
@inline function shift_211(x::NTuple{27,T}, k::NTuple{27,T}, w::T, s1::Int, s2::Int, s3::Int) where {T}
    p = 1 + 2s1 + s2 + s3
    return setat(x, @inbounds(x[p]) + w * products_211(k, s1, s2, s3), p)
end
@inline function shift_122(x::NTuple{27,T}, k::NTuple{27,T}, w::T, s1::Int, s2::Int, s3::Int) where {T}
    p = 1 + s1 + 2s2 + 2s3
    return setat(x, @inbounds(x[p]) + w * products_122(k, s1, s2, s3), p)
end

# D2Q9: 4次の C_22 だけが central moment と違う
@inline to_cumulants(k::NTuple{9,T}, ρinv::T) where {T} = shift_220(k, k, -ρinv, 1, 3)
@inline from_cumulants(c::NTuple{9,T}, ρinv::T) where {T} = shift_220(c, c, ρinv, 1, 3)

# D3Q27: 4次が 220 型3個と 211 型3個、5次が 122 型3個、6次が1個。積の項はすべて衝突前の `k` から作る
@inline function to_cumulants(k::NTuple{27,T}, ρinv::T) where {T}
    w = -ρinv
    c = shift_220(shift_220(shift_220(k, k, w, 1, 3), k, w, 1, 9), k, w, 3, 9)
    c = shift_211(shift_211(shift_211(c, k, w, 1, 3, 9), k, w, 3, 1, 9), k, w, 9, 1, 3)
    c = shift_122(shift_122(shift_122(c, k, w, 1, 3, 9), k, w, 3, 1, 9), k, w, 9, 1, 3)
    return setat(c, @inbounds(k[27]) - products_222(k) * ρinv + products_222_cubic(k) * ρinv^2, 27)
end

# 逆向き。積の項には衝突後の低次のモーメントを使うので、次数の低い方から順に戻す
# (4次の式は2次だけ、5次の式は3次まで、6次の式は4次までを使う)。
@inline function from_cumulants(c::NTuple{27,T}, ρinv::T) where {T}
    k = shift_220(c, c, ρinv, 1, 3)
    k = shift_220(k, k, ρinv, 1, 9)
    k = shift_220(k, k, ρinv, 3, 9)
    k = shift_211(k, k, ρinv, 1, 3, 9)
    k = shift_211(k, k, ρinv, 3, 1, 9)
    k = shift_211(k, k, ρinv, 9, 1, 3)
    k = shift_122(k, k, ρinv, 1, 3, 9)
    k = shift_122(k, k, ρinv, 3, 1, 9)
    k = shift_122(k, k, ρinv, 9, 1, 3)
    return setat(k, @inbounds(k[27]) + products_222(k) * ρinv - products_222_cubic(k) * ρinv^2, 27)
end

# ---------------------------------------------------------------------------------------
# 初期分布
# ---------------------------------------------------------------------------------------

# 衝突後の応力が `Π` で、3次以上の緩和する量(central moment の平衡からの差、または cumulant)が
# ゼロの分布から、2次の平衡分布と応力の項を引いたもの。一様な流れでは、方向ごとの平衡分布の積と
# 2次の平衡分布の差になり、衝突の不動点になる。
#
# 呼び出し側(`_to_postcollision!`)は、応力の全成分をせん断の緩和率 `ω` で作って渡す
# (`Π = -((1 - ω)/ω)(ρ/3)(∇u + ∇uᵀ)`)。この演算子では対角成分の和は `ωb` で緩和されるので、
# 和の部分を `(1 - ωb)/ωb` の形に直す(既定の `ωb = 1` ではゼロになる)。`ω = 1` のときは `Π` が
# ゼロで速度の勾配を取り出せないので、直さない。`Cumulant` の Galilei 不変性の補正(`u² ∇u` に比例)と、
# 外力と流速の積の項(呼び出し側が足す外力の項は、流速のまわりの2次のモーメントを `-(uF + Fu)/2`
# だけずらす。既存の演算子の初期化と同じ程度の近似)は入れていない。
function initial_higher(op::CentralFamily, lat::AbstractLattice{D,Q}, ρ::T, Π::NTuple{D,SVector{D,T}},
                        u::SVector{D,T}) where {D,Q,T}
    opT = with_precision(T, op)
    δρ, F = ρ - 1, zero(SVector{D,T})
    ratio = opT.ω == 1 ? one(T) : (1 - opT.ωb) / opT.ωb * opT.ω / (1 - opT.ω)
    shift = (ratio - 1) * sum(ntuple(a -> Π[a][a], Val(D))) / D
    x = ntuple(Val(Q)) do p
        @inline
        n = tensor_digits(p, Val(D))
        a, b = something(findfirst(>(0), n), 1), something(findlast(>(0), n), 1)
        sum(n) == 2 ? Π[a][b] + (a == b) * shift : zero(T)
    end
    h = from_moments(opT, from_relaxed(opT, x, u, 1 / ρ), δρ, u, lat, F)
    return ntuple(q -> h[q] - equilibrium(δρ, u, lat, q) - stress_projection(Π, lat, q), Val(Q))
end
