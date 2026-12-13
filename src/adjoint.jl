# 離散随伴の基盤(issue #48)。
#
# 順方向の1ステップは、節点ごとの衝突 `C` と、線形のstreaming `P`(pullとhalfway bounce-back、
# 領域の端は周期)の合成になる。配列 `f` が持つのは衝突後の分布なので
#
#     f^{n+1} = Φ(f^n; θ) = M C(P f^n; θ)
#
# (`M` は固体節点をゼロにするマスク、`θ` は緩和率と外力)。目的関数 `J` に対する離散随伴は
#
#     λ^n = Pᵀ C'(P f^n)ᵀ λ^{n+1} + ∂J/∂f^n,      dJ/dθ = Σ_n (∂C/∂θ)ᵀ λ^{n+1} + ∂J/∂θ
#
# 微分が要るのは節点ごとの衝突だけで、そこだけを自動微分(Enzyme、パッケージ拡張)か手書きの
# ヤコビアンの転置で求める。`Pᵀ` は逆向きのシフトとbounce-backの転置で、手で書く。
#
# 多孔度(porosity.jl の `Brinkman`)つきの計算では、節点ごとの逆透過率 `α` も `θ` に入る。開境界
# (`velocity_bc`、`density_bc`)の節点では、衝突の前に分布を作り直す(kernels.jl の `open_boundary`)。
# これも節点の中で閉じた写像なので、`C` をその合成に置き換えるだけでよい。
#
# 補間bounce-back(`shape`)では、streaming `P` が壁までの距離 `qw` に依存する線形写像になる。
# その転置(`adjoint_stream_interpolated!`)を手で書き、`qw` についての感度 `(∂P/∂qw)ᵀ μ` も求める
# (issue #51)。固体節点の配置は固定したまま、距離だけを動かしたときの感度。
#
# The force may be uniform or given per node (`NodeForce`, issue #55): the node collision and the objectives
# read the force of their node with `node_force(F, I)`, as the forward kernels do.
#
# 対象は CPU の `Array`、`TwoGrid`、静止壁、周期境界、開境界、補間bounce-back。動く壁、
# `EsotericPull`、スポンジ層は扱わない。
#
# 乱流モデルのうち `Smagorinsky` は節点の中で閉じた衝突なので、そのまま `C` に入る。モデル定数 `C` も
# 緩和率と同じ `θ` の並び(`relaxation_rates`)に置き、`(∂C/∂θ)ᵀ λ` を Enzyme で求める(issue #53)。
# 隣の節点の速度を読む `WALE` は扱わない。

# ---------------------------------------------------------------------------------------
# 勾配チェック
# ---------------------------------------------------------------------------------------

"""
    GradientCheck

[`gradient_check`](@ref) の結果。

- `adjoint`: 調べる勾配 `g` から求めた方向微分 `g·d`
- `steps`: 差分の刻み幅
- `finite_difference`: 刻み幅ごとの中心差分 `(J(θ + h d) - J(θ - h d)) / 2h`
- `relative_error`: 刻み幅ごとの相対誤差 `|差分 - g·d| / max(|差分|, |g·d|)`

`minimum(check.relative_error)` がいちばん合う刻み幅での誤差。`show` は表を出す。
"""
struct GradientCheck
    adjoint::Float64
    steps::Vector{Float64}
    finite_difference::Vector{Float64}
    relative_error::Vector{Float64}
end

function Base.show(io::IO, ::MIME"text/plain", c::GradientCheck)
    println(io, "GradientCheck: 随伴の方向微分 = ", c.adjoint)
    println(io, "         h          中心差分          相対誤差")
    for k in eachindex(c.steps)
        println(io, "  ", rpad(c.steps[k], 9), "  ", rpad(c.finite_difference[k], 24), "  ",
                c.relative_error[k])
    end
    print(io, "  最小の相対誤差 = ", minimum(c.relative_error; init = Inf))
end

"""
    gradient_check(J, θ, g; direction = 擬似乱数, steps = 10.0 .^ (-2:-1:-8))

スカラーの目的関数 `J(θ)` の勾配 `g`(随伴などで求めたもの)を、中心差分と比べる。

設計変数の数だけ差分を取るのは高くつくので、1つの方向 `d` についての方向微分 `g·d` と
`(J(θ + h d) - J(θ - h d)) / 2h` を比べる。刻み幅 `h` を振って誤差の表を作る: 打ち切り誤差は
`h²` で減り、丸め誤差は `1/h` で増えるので、正しい勾配なら誤差は途中で底を打つ。
`h` を小さくしても誤差が減らなければ、勾配が間違っている。

`θ` は実数の配列か実数。`direction` は `θ` と同じ形で、省略すると擬似乱数の単位ベクトル(呼ぶたびに同じ方向)。
`J` は `θ` と同じ形の配列(`θ` が実数なら実数)を受けてスカラーを返す関数。
結果は [`GradientCheck`](@ref)。
"""
function gradient_check(J, θ::AbstractArray{<:Real}, g::AbstractArray{<:Real};
                        direction::AbstractArray{<:Real} = _random_direction(θ),
                        steps = 10.0 .^ (-2:-1:-8))
    size(g) == size(θ) && size(direction) == size(θ) ||
        throw(ArgumentError("θ、g、direction の形 $(size(θ))、$(size(g))、$(size(direction)) " *
                            "が一致しません"))
    predicted = sum(Float64(g[k]) * Float64(direction[k]) for k in eachindex(θ, g, direction);
                    init = 0.0)
    hs = Float64[h for h in steps]
    fd = Float64[(Float64(J(θ .+ h .* direction)) - Float64(J(θ .- h .* direction))) / 2h for h in hs]
    relerr = Float64[abs(d - predicted) / max(abs(d), abs(predicted), floatmin(Float64)) for d in fd]
    return GradientCheck(predicted, hs, fd, relerr)
end

gradient_check(J, θ::Real, g::Real; steps = 10.0 .^ (-2:-1:-8)) =
    gradient_check(x -> J(x[1]), [float(θ)], [float(g)]; direction = [1.0], steps)

# 既定の方向。呼ぶたびに同じ方向を返す(乱数の状態に依存すると、方向によっては有向微分が
# 小さく相対誤差の検査がたまに落ちるため)。成分は [-1, 1) の擬似乱数(xorshift64*)。
function _random_direction(θ::AbstractArray{<:Real})
    d = Array{Float64}(undef, size(θ))
    x = 0x9e3779b97f4a7c15
    for k in eachindex(d)
        x ⊻= x >> 12
        x ⊻= x << 25
        x ⊻= x >> 27
        d[k] = 2 * ((x * 0x2545f4914f6cdd1d) >> 11) / 2.0^53 - 1
    end
    return d ./ sqrt(sum(abs2, d))
end

# ---------------------------------------------------------------------------------------
# 衝突の局所VJP
# ---------------------------------------------------------------------------------------

"""
    relaxation_rates(op)

衝突演算子の緩和率のタプル。随伴が返す緩和率についての感度はこの並びになる。
`BGK`、`Regularized`、`RecursiveRegularized` は `(ω,)`、`TRT` は `(ωp, ωm)`、
`CentralMoment` と `Cumulant` は `(ω, ωb, ωh)`。

[`Smagorinsky`](@ref) は、中の演算子の並びの末尾にモデル定数 `C` を足したもの(`Smagorinsky(BGK)` なら
`(ω, C)`、`Smagorinsky(TRT)` なら `(ωp, ωm, C)`)。随伴が返す `relaxation` の末尾が `dJ/dC` になる
([`smagorinsky_gradient`](@ref))。緩和率ではないが、衝突演算子の持つスカラーとして同じ並びに置く。
"""
relaxation_rates(op::BGK) = (op.ω,)
relaxation_rates(op::TRT) = (op.ωp, op.ωm)
relaxation_rates(op::RegularizedFamily) = (op.ω,)
relaxation_rates(op::CentralFamily) = (op.ω, op.ωb, op.ωh)
relaxation_rates(b::Union{Brinkman,BrinkmanNode}) = relaxation_rates(b.op)
relaxation_rates(sm::Smagorinsky) = (relaxation_rates(sm.op)..., sm.constant)

"""
    viscosity_gradient(op, g)

緩和率についての感度 `g`([`relaxation_rates`](@ref) の並び)を、動粘性係数 `ν` についての
感度に直す。`TRT` では magic parameter `Λ = (1/ωp - 1/2)(1/ωm - 1/2)` を固定して `ν` を動かす。
`CentralMoment` と `Cumulant` では `ωb` と `ωh` を固定する。[`Smagorinsky`](@ref) では、モデル定数 `C` を
固定して分子粘性(中の演算子の `ν`)を動かす。
"""
viscosity_gradient(op::Union{BGK,RegularizedFamily,CentralFamily}, g) = -3 * op.ω^2 * g[1]
function viscosity_gradient(op::TRT, g)
    ## τp = 3ν + 1/2、τm = Λ / (3ν) + 1/2 なので dωp/dν = -3 ωp²、dωm/dν = ωm² (τm - 1/2) / ν
    dωm = op.ωm^2 * (1 / op.ωm - 1 // 2) / viscosity(op)
    return -3 * op.ωp^2 * g[1] + dωm * g[2]
end
viscosity_gradient(b::Union{Brinkman,BrinkmanNode}, g) = viscosity_gradient(b.op, g)
viscosity_gradient(sm::Smagorinsky, g) = viscosity_gradient(sm.op, Base.front(Tuple(g)))

"""
    magic_parameter_gradient(op, g)

緩和率についての感度 `g`([`relaxation_rates`](@ref) の並び)を、`TRT` の magic parameter
`Λ = (1/ωp - 1/2)(1/ωm - 1/2)` についての感度に直す。粘性(`ωp`)は固定する。
`op` は `TRT`、または `TRT` を包んだ `Smagorinsky`・`Brinkman`。
"""
function magic_parameter_gradient(op::TRT, g)
    ## τm = Λ / (τp - 1/2) + 1/2 なので dωm/dΛ = -ωm² / (τp - 1/2)
    return -op.ωm^2 / (1 / op.ωp - 1 // 2) * g[2]
end
magic_parameter_gradient(b::Union{Brinkman,BrinkmanNode}, g) = magic_parameter_gradient(b.op, g)
magic_parameter_gradient(sm::Smagorinsky, g) = magic_parameter_gradient(sm.op, Base.front(Tuple(g)))
magic_parameter_gradient(op::AbstractCollision, g) = throw(ArgumentError(
    "magic parameter Λ を持つのは TRT だけです: $(nameof(typeof(op)))"))

"""
    smagorinsky_gradient(op, g)

緩和率についての感度 `g`([`relaxation_rates`](@ref) の並び)から、[`Smagorinsky`](@ref) のモデル定数 `C`
についての感度を取り出す(並びの末尾)。分子粘性は固定。`op` は `Smagorinsky` か、それを包んだ `Brinkman`。
"""
smagorinsky_gradient(::Smagorinsky, g) = Tuple(g)[end]
smagorinsky_gradient(b::Union{Brinkman,BrinkmanNode}, g) = smagorinsky_gradient(b.op, g)
smagorinsky_gradient(op::AbstractCollision, g) = throw(ArgumentError(
    "モデル定数 C を持つのは Smagorinsky だけです: $(nameof(typeof(op)))"))

"""
    node_collide(op, hl, lattice, F)

節点1つ分の衝突。入ってくる分布 `hl`(重みを引いた形)から巨視量を求めて衝突させ、衝突後の
分布を返す。随伴で微分するのはこの関数で、`moments` と `collide` の合成。
"""
@inline function node_collide(op::AbstractCollision, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                              F::SVector{D,T}) where {D,Q,T}
    δρ, u = moments(fl, lat, F)
    return collide(op, fl, δρ, u, lat, F)
end

"""
    AbstractVJP

衝突のベクトル-ヤコビアン積の求め方。[`AnalyticVJP`](@ref) と [`EnzymeVJP`](@ref)。
"""
abstract type AbstractVJP end

"""
    AnalyticVJP()

手書きのヤコビアンの転置。`BGK` と `TRT` で使える。Enzyme を読み込まなくても動く。
"""
struct AnalyticVJP <: AbstractVJP end

"""
    EnzymeVJP()

Enzyme の逆モードで求める。どの衝突演算子でも使える。`using Enzyme` でパッケージ拡張が
読み込まれている必要がある。
"""
struct EnzymeVJP <: AbstractVJP end

"""
    default_vjp(op)

衝突演算子 `op` の既定のVJP。手書きがある `BGK` と `TRT` は `AnalyticVJP()`、
ほかは `EnzymeVJP()`。
"""
default_vjp(::Union{BGK,TRT}) = AnalyticVJP()
default_vjp(::AbstractCollision) = EnzymeVJP()
default_vjp(b::Union{Brinkman,BrinkmanNode}) = default_vjp(b.op)

"""
    collision_vjp(vjp, op, hl, lattice, F, λ) -> (λin, gω, gF)

節点ごとの衝突 `h′ = node_collide(op, hl, lattice, F)` のベクトル-ヤコビアン積。
衝突後の分布についての随伴 `λ`(`NTuple{Q}`)を受けて、次の3つを返す。

- `λin = (∂h′/∂hl)ᵀ λ`: 入ってくる分布についての随伴(`NTuple{Q}`)
- `gω = (∂h′/∂ω)ᵀ λ`: 緩和率についての感度([`relaxation_rates`](@ref) の並びのタプル)
- `gF = (∂h′/∂F)ᵀ λ`: 外力についての感度(`SVector{D}`)

巨視量(密度と速度)が `hl` と `F` に依存する分も含む。

`op` が [`BrinkmanNode`](@ref)(多孔質の節点)なら、抵抗力 `-α ρ u` を通る経路も含み、`F` は一様な
外力 `G` を指す。逆透過率 `α` についての感度も要るときは `node_vjp` を使う。
"""
function collision_vjp end

# Enzyme 版の中身。型を付けたメソッドをパッケージ拡張(ext/LatticeBoltzmannEnzymeExt.jl)が定義する。
enzyme_collision_vjp(op, fl, lat, F, λ) = throw(ArgumentError(
    "EnzymeVJP を使うには Enzyme を読み込んでください(using Enzyme)"))

_enzyme_loaded() = Base.get_extension(@__MODULE__, :LatticeBoltzmannEnzymeExt) !== nothing

@inline collision_vjp(::EnzymeVJP, op::AbstractCollision, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                      F::SVector{D,T}, λ::NTuple{Q,T}) where {D,Q,T} =
    enzyme_collision_vjp(op, fl, lat, F, λ)

# 平衡分布と外力項を通る経路の逆伝播。`ēq`、`s̄p`、`s̄m` は方向ごとの平衡分布、外力項の対称部分、
# 反対称部分についての随伴。入ってくる分布についての随伴に足す分と、外力についての感度を返す。
#
#     δρ = Σ h_q,   j = Σ h_q c_q + F/2,   u = j / (1 + δρ)
#     heq_q = w_q (δρ + ρ (3 c·u + 9/2 (c·u)² - 3/2 u·u))
#     Sp_q = w_q (9 (c·u)(c·F) - 3 u·F),   Sm_q = 3 w_q c·F
@inline function _macroscopic_pullback(fl::NTuple{Q,T}, lat::AbstractLattice{D,Q}, F::SVector{D,T},
                                       ēq::NTuple{Q,T}, s̄p::NTuple{Q,T},
                                       s̄m::NTuple{Q,T}) where {D,Q,T}
    c = velocities(lat)
    w = weights(lat, T)
    δρ, u = moments(fl, lat, F)
    ρ = 1 + δρ
    uu = sdot(u, u)
    ## 方向ごとの (δρ、u、F) への寄与
    δρ̄q = ntuple(Val(Q)) do q
        @inline
        cu = sdot(c[q], u)
        ēq[q] * w[q] * (1 + 3 * cu + T(9) / 2 * cu * cu - T(3) / 2 * uu)
    end
    ūq = ntuple(Val(Q)) do q
        @inline
        cq = SVector{D,T}(c[q])
        cu, cF = sdot(cq, u), sdot(cq, F)
        (ēq[q] * w[q] * ρ) * (3 * cq + 9 * cu * cq - 3 * u) + (s̄p[q] * w[q]) * (9 * cF * cq - 3 * F)
    end
    F̄q = ntuple(Val(Q)) do q
        @inline
        cq = SVector{D,T}(c[q])
        (s̄p[q] * w[q]) * (9 * sdot(cq, u) * cq - 3 * u) + (3 * s̄m[q] * w[q]) * cq
    end
    ū = sum(ūq)
    ## u = j / ρ
    j̄ = ū / ρ
    δρ̄ = sum(δρ̄q) - sdot(ū, u) / ρ
    add = ntuple(q -> δρ̄ + sdot(c[q], j̄), Val(Q))
    return add, sum(F̄q) + j̄ / 2
end

@inline function collision_vjp(::AnalyticVJP, op::BGK{T}, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                               F::SVector{D,T}, λ::NTuple{Q,T}) where {D,Q,T}
    ## h′_q = h_q - ω (h_q - heq_q) + (1 - ω/2) (Sp_q + Sm_q)
    ω = op.ω
    δρ, u = moments(fl, lat, F)
    s̄ = map(l -> (1 - ω / 2) * l, λ)
    add, F̄ = _macroscopic_pullback(fl, lat, F, map(l -> ω * l, λ), s̄, s̄)
    λin = ntuple(q -> (1 - ω) * λ[q] + add[q], Val(Q))
    ω̄ = sum(ntuple(Val(Q)) do q
        @inline
        Sp, Sm = guo_source(u, F, lat, q)
        -λ[q] * ((fl[q] - equilibrium(δρ, u, lat, q)) + (Sp + Sm) / 2)
    end)
    return λin, (ω̄,), F̄
end

@inline function collision_vjp(::AnalyticVJP, op::TRT{T}, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                               F::SVector{D,T}, λ::NTuple{Q,T}) where {D,Q,T}
    ## h′_q = h_q - ωp n⁺_q - ωm n⁻_q + (1 - ωp/2) Sp_q + (1 - ωm/2) Sm_q
    ## n±_q = (h_q ± h_q̄)/2 - (heq_q ± heq_q̄)/2 なので、転置は λ の対称・反対称部分 λ± を通る
    ωp, ωm = op.ωp, op.ωm
    δρ, u = moments(fl, lat, F)
    ## ωp λ⁺_q + ωm λ⁻_q
    mix = ntuple(Val(Q)) do q
        @inline
        qb = opposite(q)
        ωp * (λ[q] + λ[qb]) / 2 + ωm * (λ[q] - λ[qb]) / 2
    end
    add, F̄ = _macroscopic_pullback(fl, lat, F, mix, map(l -> (1 - ωp / 2) * l, λ),
                                    map(l -> (1 - ωm / 2) * l, λ))
    λin = ntuple(q -> λ[q] - mix[q] + add[q], Val(Q))
    ω̄ = ntuple(Val(Q)) do q
        @inline
        qb = opposite(q)
        feq, feqb = equilibrium(δρ, u, lat, q), equilibrium(δρ, u, lat, qb)
        np = (fl[q] + fl[qb]) / 2 - (feq + feqb) / 2
        nm = (fl[q] - fl[qb]) / 2 - (feq - feqb) / 2
        Sp, Sm = guo_source(u, F, lat, q)
        (-λ[q] * (np + Sp / 2), -λ[q] * (nm + Sm / 2))
    end
    return λin, (sum(map(first, ω̄)), sum(map(last, ω̄))), F̄
end

# ---------------------------------------------------------------------------------------
# 多孔質の節点と開境界の節点のVJP
# ---------------------------------------------------------------------------------------

"""
    node_vjp(vjp, op, hl, lattice, G, λ) -> (λin, gω, gG, gα)

[`collision_vjp`](@ref) に、逆透過率 `α` についての感度 `gα = (∂h′/∂α)ᵀ λ` を加えたもの。
`op` が [`BrinkmanNode`](@ref) でなければ `gα = 0`。

多孔質の節点の衝突は、中の演算子の衝突に、力を `F = G - a n`(`n = Σ c h + G/2`、
`a = α / (1 + α/2)`)として渡したものに等しい(`moments(hl, lattice, F)` が返す速度が
`n / (ρ (1 + α/2))` になる)。そこで中の演算子のVJPを `F` で呼び、`F` が `hl`、`G`、`α` に
依存する分を連鎖律で足す。中のVJPは手書きでも Enzyme でもよい。
"""
@inline function node_vjp(vjp::AbstractVJP, op::AbstractCollision, fl::NTuple{Q,T},
                          lat::AbstractLattice{D,Q}, F::SVector{D,T}, λ::NTuple{Q,T}) where {D,Q,T}
    λin, gω, gF = collision_vjp(vjp, op, fl, lat, F, λ)
    return λin, gω, gF, zero(T)
end

@inline function node_vjp(vjp::AbstractVJP, b::BrinkmanNode{C,T}, fl::NTuple{Q,T},
                          lat::AbstractLattice{D,Q}, G::SVector{D,T}, λ::NTuple{Q,T}) where {C,D,Q,T}
    c = velocities(lat)
    s = 1 / (1 + b.α / 2)
    a = b.α * s
    n = tuplesum(ntuple(q -> fl[q] * c[q], Val(Q))) + G / 2
    λ0, gω, F̄ = collision_vjp(vjp, b.op, fl, lat, G - a * n, λ)
    ## F = G - a n、n = Σ c h + G/2、da/dα = s²
    n̄ = -a * F̄
    λin = ntuple(q -> λ0[q] + sdot(c[q], n̄), Val(Q))
    return λin, gω, F̄ + n̄ / 2, -s * s * sdot(F̄, n)
end

@inline function collision_vjp(vjp::AbstractVJP, b::BrinkmanNode{C,T}, fl::NTuple{Q,T},
                               lat::AbstractLattice{D,Q}, F::SVector{D,T},
                               λ::NTuple{Q,T}) where {C,D,Q,T}
    λin, gω, gF, _ = node_vjp(vjp, b, fl, lat, F, λ)
    return λin, gω, gF
end

"""
    open_node_collide(op, hl, t, ub, δρb, lattice, F)

開境界の節点1つ分の更新: 入ってくる分布を作り直して(`open_boundary`)、衝突させる。
`t` は節点のフラグ、`ub` と `δρb` は与えられた速度と密度の偏差。順方向のカーネルと同じ合成で、
随伴で微分するのはこの関数。
"""
@inline function open_node_collide(op::AbstractCollision, fl::NTuple{Q,T}, t::UInt8, ub::SVector{D,T},
                                   δρb::T, lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T}
    freg, δρ, v = open_boundary(fl, t, ub, δρb, lat)
    return collide(op, freg, δρ, v, lat, F)
end

"""
    open_collision_vjp(vjp, op, hl, t, ub, δρb, lattice, F, λ) -> (λin, gω)

開境界の節点の更新 [`open_node_collide`](@ref) のベクトル-ヤコビアン積。入ってくる分布についての
随伴と、緩和率についての感度を返す。与えた速度 `ub` と密度 `δρb` についての感度は求めない。
開境界のある計算では外力 `F` はゼロ(`Simulation` が確かめている)。
"""
function open_collision_vjp end

enzyme_open_vjp(op, fl, t, ub, δρb, lat, F, λ) = throw(ArgumentError(
    "EnzymeVJP を使うには Enzyme を読み込んでください(using Enzyme)"))

@inline open_collision_vjp(::EnzymeVJP, op::AbstractCollision, fl::NTuple{Q,T}, t::UInt8,
                           ub::SVector{D,T}, δρb::T, lat::AbstractLattice{D,Q}, F::SVector{D,T},
                           λ::NTuple{Q,T}) where {D,Q,T} = enzyme_open_vjp(op, fl, t, ub, δρb, lat, F, λ)

# せん断の緩和率についての感度を、`relaxation_rates` の並びに置く。
@inline _shear_sensitivity(::BGK, x) = (x,)
@inline _shear_sensitivity(::TRT, x) = (x, zero(x))

# 手書き。作り直した分布は `h_q = heq_q(δρ, v) + P_q(Π)`(`P_q(Π) = (9/2) w_q (c_q c_q - I/3) : Π`)で、
# 非平衡部分 `P_q(Π)` は方向の反転について対称なので、BGK でも TRT でも(`F = 0` なら)
#
#     h′_q = heq_q(δρ, v) + (1 - ω) P_q(Π),      ω はせん断の緩和率(TRT では ωp)
#
# `Π = Σ_q c_q c_q g_q`、`g_q = h_r - heq_r`(`r` は、外から来る方向 `c_q·n > 0` では逆向き、ほかでは
# `q` 自身)。`δρ`、`v` は `S = Σ a_q h_q`(`a_q` は `c_q·n` が 0、負、正で 1、2、0)から決まる。
@inline function open_collision_vjp(::AnalyticVJP, op::Union{BGK{T},TRT{T}}, fl::NTuple{Q,T}, t::UInt8,
                                    ub::SVector{D,T}, δρb::T, lat::AbstractLattice{D,Q},
                                    F::SVector{D,T}, λ::NTuple{Q,T}) where {D,Q,T}
    c = velocities(lat)
    w = weights(lat, T)
    ω = shear_relaxation(op)
    n = SVector{D,T}(@inbounds c[node_normal(t)])
    cn = normal_components(c, node_normal(t))
    a = ntuple(q -> ifelse(cn[q] == 0, one(T), ifelse(cn[q] < 0, T(2), zero(T))), Val(Q))
    ## 順方向(open_boundary と同じ)
    S = tuplesum(ntuple(q -> a[q] * fl[q], Val(Q)))
    isvelocity = node_kind(t) == VELOCITY_BC
    nu = sdot(n, ub)
    δρ = isvelocity ? (S + nu) / (1 - nu) : δρb
    v = isvelocity ? ub : (δρb - S) / (1 + δρb) * n
    ρ = 1 + δρ
    vv = sdot(v, v)
    feq = equilibrium(δρ, v, lat)
    fneq = ntuple(q -> ifelse(cn[q] > 0, fl[opposite(q)] - feq[opposite(q)], fl[q] - feq[q]), Val(Q))
    Π = ntuple(d -> tuplesum(ntuple(q -> (fneq[q] * c[q][d]) * SVector{D,T}(c[q]), Val(Q))), Val(D))
    ## 逆伝播。Π̄ = (1 - ω) Σ_q λ_q (9/2) w_q (c_q c_q - I/3)
    Π̄ = ntuple(Val(D)) do d
        @inline
        tuplesum(ntuple(Val(Q)) do q
            @inline
            cq = SVector{D,T}(c[q])
            e = SVector{D,T}(ntuple(b -> b == d ? one(T) : zero(T), Val(D)))
            ((1 - ω) * λ[q] * w[q] * T(9) / 2) * (cq[d] * cq - e / 3)
        end)
    end
    ## ḡ_q = c_q·Π̄·c_q。方向の反転について対称なので、h_r と heq_r が受け取るのは a_r ḡ_r
    ḡ = ntuple(q -> sum(ntuple(d -> c[q][d] * sdot(c[q], Π̄[d]), Val(D))), Val(Q))
    ēq = ntuple(q -> λ[q] - a[q] * ḡ[q], Val(Q))
    δρ̄ = tuplesum(ntuple(Val(Q)) do q
        @inline
        cv = sdot(c[q], v)
        ēq[q] * w[q] * (1 + 3 * cv + T(9) / 2 * cv * cv - T(3) / 2 * vv)
    end)
    v̄ = tuplesum(ntuple(Val(Q)) do q
        @inline
        cq = SVector{D,T}(c[q])
        (ēq[q] * w[q] * ρ) * (3 * cq + 9 * sdot(cq, v) * cq - 3 * v)
    end)
    S̄ = isvelocity ? δρ̄ / (1 - nu) : -sdot(v̄, n) / (1 + δρb)
    λin = ntuple(q -> a[q] * (ḡ[q] + S̄), Val(Q))
    ω̄ = -tuplesum(ntuple(q -> λ[q] * stress_projection(Π, lat, q), Val(Q)))
    return λin, _shear_sensitivity(op, ω̄)
end

# ---------------------------------------------------------------------------------------
# 随伴の1ステップ: 衝突の転置(節点ごと)と streaming の転置
# ---------------------------------------------------------------------------------------

@inline function accumulate!(g, I, v::NTuple{N}) where {N}
    ntuple(k -> (@inbounds g[I, k] += v[k]; nothing), Val(N))
    return nothing
end

# Zero the components of `v` at a non-fluid node. Written with `ntuple` rather than `map`, which is not type
# stable for tuples longer than 32 (the weights of a `LearnedCumulant` in `relaxation_rates`).
@inline _masked(fluid::Bool, v::Tuple) = ntuple(k -> ifelse(fluid, @inbounds(v[k]), zero(@inbounds(v[k]))), Val(length(v)))

@inline accumulate_brinkman!(gα, ::AbstractCollision, I, v) = nothing
@inline accumulate_brinkman!(gα, ::Brinkman, I, v) = (@inbounds gα[I] += v; nothing)

"""
    adjoint_collide!(μ, gω, gF, gα, λ, f, flags, ρ, u, lattice, op, F, vjp, walls, I)

節点 `I` での衝突の転置。順方向と同じく `f`(衝突後の分布)から入ってくる分布を集め、そこでの
衝突のVJPを `λ[I, :]` に掛けて `μ[I, :]` に書く。緩和率と外力についての感度は `gω[I, :]` と
`gF[I, :]` に、逆透過率についての感度は(`op` が `Brinkman` なら)`gα[I]` に足し込む。
固体節点では何も伝えない(順方向で固体節点の出力をゼロにしているため)。

`walls` は順方向のカーネルと同じ型で、`StaticWalls()` なら分岐のない形、`OpenBoundaries()` なら
節点の種別で分ける形(開境界の節点では `open_collision_vjp`。与えた値は `ρ` と `u` から読む)。
"""
@inline function adjoint_collide!(μ, gω, gF, gα, λ, f, flags, ρ, u, lat::AbstractLattice{D,Q}, op, F,
                                  vjp, ::StaticWalls, I::CartesianIndex{D}) where {D,Q}
    fl = pull(f, flags, lat, I)
    λl = ntuple(q -> @inbounds(λ[I, q]), Val(Q))
    λin, dω, dF, dα = node_vjp(vjp, local_collision(op, I), fl, lat, node_force(F, I), λl)
    fluid = @inbounds(flags[I]) == FLUID
    store!(μ, I, _masked(fluid, λin))
    accumulate!(gω, I, _masked(fluid, dω))
    accumulate!(gF, I, _masked(fluid, Tuple(dF)))
    accumulate_brinkman!(gα, op, I, ifelse(fluid, dα, zero(dα)))
    return nothing
end

@inline function adjoint_collide!(μ, gω, gF, gα, λ, f::AbstractArray{T}, flags, ρ, u,
                                  lat::AbstractLattice{D,Q}, op, F, vjp, ::OpenBoundaries,
                                  I::CartesianIndex{D}) where {T,D,Q}
    t = @inbounds flags[I]
    λl = ntuple(q -> @inbounds(λ[I, q]), Val(Q))
    if t == FLUID
        λin, dω, dF, dα = node_vjp(vjp, local_collision(op, I), pull(f, flags, lat, I), lat, node_force(F, I), λl)
        store!(μ, I, λin)
        accumulate!(gω, I, dω)
        accumulate!(gF, I, Tuple(dF))
        accumulate_brinkman!(gα, op, I, dα)
    elseif t != SOLID
        ## 開境界の節点では α = 0 なので、包んでいない演算子を使う
        λin, dω = open_collision_vjp(vjp, base_collision(op), pull(f, flags, lat, I), t,
                                     node_velocity(u, I, T), @inbounds(ρ[I]) - 1, lat, node_force(F, I), λl)
        store!(μ, I, λin)
        accumulate!(gω, I, dω)
    else
        store!(μ, I, map(zero, λl))
    end
    return nothing
end

"""
    InterpolatedAdjoint(qw)

随伴での壁の扱い: 壁までの距離 `qw`(`sim.qw` と同じ形)を使う補間bounce-back。開境界も扱う。
順方向の `InterpolatedWalls` に対応する。
"""
struct InterpolatedAdjoint{A}
    qw::A
end

# カーネルに渡すとき、中の配列をデバイス側の表現に直す
Adapt.adapt_structure(to, w::InterpolatedAdjoint) = InterpolatedAdjoint(Adapt.adapt(to, w.qw))

@inline function adjoint_collide!(μ, gω, gF, gα, λ, f::AbstractArray{T}, flags, ρ, u,
                                  lat::AbstractLattice{D,Q}, op, F, vjp, walls::InterpolatedAdjoint,
                                  I::CartesianIndex{D}) where {T,D,Q}
    t = @inbounds flags[I]
    λl = ntuple(q -> @inbounds(λ[I, q]), Val(Q))
    if t == FLUID
        λin, dω, dF, dα = node_vjp(vjp, local_collision(op, I), pull_interpolated(f, flags, walls.qw, lat, I),
                                   lat, node_force(F, I), λl)
        store!(μ, I, λin)
        accumulate!(gω, I, dω)
        accumulate!(gF, I, Tuple(dF))
        accumulate_brinkman!(gα, op, I, dα)
    elseif t != SOLID
        λin, dω = open_collision_vjp(vjp, base_collision(op), pull_interpolated(f, flags, walls.qw, lat, I), t,
                                     node_velocity(u, I, T), @inbounds(ρ[I]) - 1, lat, node_force(F, I), λl)
        store!(μ, I, λin)
        accumulate!(gω, I, dω)
    else
        store!(μ, I, map(zero, λl))
    end
    return nothing
end

"""
    adjoint_stream!(λ, μ, flags, lattice, I)

streaming(pullとhalfway bounce-back)の転置 `λ = Pᵀ μ` の、節点 `I` の分。

順方向の `pull` は、方向 `q` の上流 `J = I - c_q` が固体でなければ `f[J, q]` を、固体なら
`f[I, q̄]` を読む。転置では、読まれた側が読んだ側の値を受け取る。

- `f[I, q]` は下流の節点 `N = I + c_q` に読まれる(`I` が固体でなければ)→ `μ[N, q]`
- `f[I, q]` は同じ節点の逆方向 `q̄` に読まれる(`q̄` の上流 `N = I + c_q` が固体なら)→ `μ[I, q̄]`

書き込み先ごとに集める形なので、節点どうしで書き込みが重ならない。
"""
@inline function adjoint_stream!(λ, μ, flags, lat::AbstractLattice{D,Q}, I::CartesianIndex{D}) where {D,Q}
    c = velocities(lat)
    sz = size(flags)
    open_here = @inbounds(flags[I]) != SOLID
    store!(λ, I, ntuple(Val(Q)) do q
        @inline
        N = upstream(I, -c[q], sz)
        @inbounds begin
            a = μ[N, q]
            b = μ[I, opposite(q)]
            ifelse(open_here, a, zero(a)) + ifelse(flags[N] == SOLID, b, zero(b))
        end
    end)
    return nothing
end

"""
    adjoint_stream_interpolated!(λ, μ, flags, qw, lattice, I)

補間bounce-back([`pull_interpolated`](@ref))の転置 `λ = Pᵀ μ` の、節点 `I` の分。

順方向で `f[I, p]` を読むのは次の4通り(`p̄` は `p` の逆向き、`d` は壁までの距離)。

1. 下流の節点 `N = I + c_p` の方向 `p`(`I` が固体でなければ。ふつうの streaming)
2. `I` 自身の方向 `p̄`(`p̄` の上流 `N` が固体のとき)。`d = qw[I, p̄]` が 1/2 未満なら重み `2d`
   (遠い側の隣 `I - c_p` が固体なら 1)、1/2 以上なら `1/2d`
3. `N` の方向 `p̄`(`N` の `p̄` の上流 `I + 2c_p` が固体で、`d = qw[N, p̄] < 1/2`、`I` が固体でないとき)。
   `N` から見て `I` が遠い側の隣で、重みは `1 - 2d`
4. `I` 自身の方向 `p`(`p` の上流 `I - c_p` が固体で、`d = qw[I, p] ≥ 1/2` のとき)。重み `(2d - 1)/2d`

読まれた側に集める形なので、節点どうしで書き込みが重ならない。`qw` がすべて 1/2 なら
[`adjoint_stream!`](@ref) と同じになる。
"""
@inline function adjoint_stream_interpolated!(λ, μ::AbstractArray{T}, flags, qw, lat::AbstractLattice{D,Q},
                                              I::CartesianIndex{D}) where {T,D,Q}
    c = velocities(lat)
    sz = size(flags)
    open_here = @inbounds(flags[I]) != SOLID
    store!(λ, I, ntuple(Val(Q)) do p
        @inline
        pb = opposite(p)
        N = upstream(I, -c[p], sz)       # I + c_p
        B = upstream(I, c[p], sz)        # I - c_p
        NN = upstream(N, -c[p], sz)      # I + 2c_p
        @inbounds begin
            ## 1. ふつうの streaming
            a = ifelse(open_here, μ[N, p], zero(T))
            ## 2. 自分の逆方向の補間
            solidN = flags[N] == SOLID
            d2 = qw[I, pb]
            w2 = ifelse(d2 < T(0.5), ifelse(flags[B] != SOLID, 2 * d2, one(T)), 1 / (2 * d2))
            a += ifelse(solidN, w2 * μ[I, pb], zero(T))
            ## 3. 下流の節点の補間の、遠い側の隣
            d3 = qw[N, pb]
            use3 = open_here & !solidN & (flags[NN] == SOLID) & (d3 < T(0.5))
            a += ifelse(use3, (1 - 2 * d3) * μ[N, pb], zero(T))
            ## 4. 自分の同じ方向の補間
            d4 = qw[I, p]
            use4 = (flags[B] == SOLID) & (d4 >= T(0.5))
            a += ifelse(use4, (2 * d4 - 1) / (2 * d4) * μ[I, p], zero(T))
        end
        a
    end)
    return nothing
end

"""
    interpolation_derivative(f, flags, qw, lattice, I, q)

補間bounce-backで節点 `I` に入ってくる方向 `q` の分布([`pull_interpolated`](@ref))の、壁までの距離
`d = qw[I, q]` についての導関数。`q` の上流が固体でなければ 0。`o` を `q` の逆向きとして

- `d < 1/2`: `2 (f[I, o] - f[I + c_q, o])`(遠い側の隣が固体なら 0)
- `d ≥ 1/2`: `(f[I, q] - f[I, o]) / 2d²`

`d = 1/2` で導関数は不連続(値は連続)。
"""
@inline function interpolation_derivative(f::AbstractArray{T}, flags, qw, lat::AbstractLattice{D,Q},
                                          I::CartesianIndex{D}, q::Int) where {T,D,Q}
    c = velocities(lat)
    sz = size(flags)
    J = upstream(I, c[q], sz)
    @inbounds begin
        flags[J] == SOLID || return zero(T)
        o = opposite(q)
        d = qw[I, q]
        if d < T(0.5)
            K = upstream(I, -c[q], sz)
            return flags[K] != SOLID ? 2 * (f[I, o] - f[K, o]) : zero(T)
        else
            return (f[I, q] - f[I, o]) / (2 * d * d)
        end
    end
end

# 壁までの距離についての感度 `(∂P/∂qw)ᵀ μ` の、節点 `I` の分を `gq` に足す。固体節点では μ = 0。
@inline function adjoint_wall_distance!(gq, μ, f, flags, qw, lat::AbstractLattice{D,Q},
                                        I::CartesianIndex{D}) where {D,Q}
    @inbounds flags[I] == SOLID && return nothing
    for q in 2:Q
        @inbounds gq[I, q] += μ[I, q] * interpolation_derivative(f, flags, qw, lat, I, q)
    end
    return nothing
end

@kernel inbounds = true function adjoint_stream_interpolated_kernel!(λ, @Const(μ), @Const(flags), @Const(qw), lat)
    I = @index(Global, Cartesian)
    adjoint_stream_interpolated!(λ, μ, flags, qw, lat, I)
end

@kernel inbounds = true function adjoint_wall_distance_kernel!(gq, @Const(μ), @Const(f), @Const(flags),
                                                               @Const(qw), lat)
    I = @index(Global, Cartesian)
    adjoint_wall_distance!(gq, μ, f, flags, qw, lat, I)
end

@kernel inbounds = true function adjoint_collide_kernel!(μ, gω, gF, gα, @Const(λ), @Const(f),
                                                         @Const(flags), @Const(ρ), @Const(u), lat, op,
                                                         F, vjp, walls)
    I = @index(Global, Cartesian)
    adjoint_collide!(μ, gω, gF, gα, λ, f, flags, ρ, u, lat, op, F, vjp, walls, I)
end

@kernel inbounds = true function adjoint_stream_kernel!(λ, @Const(μ), @Const(flags), lat)
    I = @index(Global, Cartesian)
    adjoint_stream!(λ, μ, flags, lat, I)
end

# Enzyme が作る導関数は、CPUバックエンド(PoCL)のカーネルの中からは呼べない
# (カーネルのコンパイルが InvalidIRError になる)。Enzyme 版の衝突の転置は、ホストのループで回す。
_in_kernel(::AnalyticVJP) = true
_in_kernel(::AbstractVJP) = false

# 最後の軸で分けてスレッドに配る。書き込みは節点 `I` の成分だけなので、スレッドどうしで重ならない。
function _adjoint_collide_host!(μ::Array{T}, gω::Array{T}, gF::Array{T}, gα::Array{T}, λ::Array{T},
                                f::Array{T}, flags::Array{UInt8,D}, ρ::Array{T}, u::Array{T},
                                lat::AbstractLattice{D}, op, F, vjp, walls) where {T,D}
    Threads.@threads for k in axes(flags, D)
        for I in CartesianIndices(ntuple(d -> d == D ? (k:k) : axes(flags, d), Val(D)))
            adjoint_collide!(μ, gω, gF, gα, λ, f, flags, ρ, u, lat, op, F, vjp, walls, I)
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# 目的関数
# ---------------------------------------------------------------------------------------

"""
    AbstractObjective

状態(衝突後の分布)から決まるスカラーの目的関数。[`KineticEnergy`](@ref)、[`FlowRate`](@ref)、
[`BrinkmanDissipation`](@ref)、[`BrinkmanForce`](@ref)、[`LinearObjective`](@ref)、
[`InterpolatedWallForce`](@ref)、[`VelocityMisfit`](@ref)(壁にかかる力は
[`wall_force_objective`](@ref)、平均圧力は [`pressure_objective`](@ref))。

節点ごとの和で書ける目的関数を足すには、節点の分布 `hl`(衝突後、重みを引いた形)について

    node_objective(obj, hl, lattice, F)            # 節点の寄与
    node_objective_gradient(obj, hl, lattice, F)   # (∂/∂hl, ∂/∂F) の組

を定義し、フィールド `region` を持たせる。和を取るのはただの流体節点だけ(固体節点と開境界の節点は
数えない)。多孔度(`brinkman`)つきの計算でも使うには、節点の演算子 `BrinkmanNode` を受ける
`node_value(obj, hl, lattice, F, node)` と `node_gradient`(`(∂/∂hl, ∂/∂F, ∂/∂α)` の組)も定義して
`supports_brinkman(obj) = true` にする(多孔質の節点では速度の求め方が変わるため)。
"""
abstract type AbstractObjective end

"""
    KineticEnergy(; region = nothing)

運動エネルギー `Σ ρ |u|² / 2`。`region` は和を取る節点を選ぶ `Bool` の配列か、添字を受ける関数
(省略すると流体節点すべて)。固体節点は数えない。
"""
struct KineticEnergy{R} <: AbstractObjective
    region::R
end
KineticEnergy(; region = nothing) = KineticEnergy(region)

"""
    FlowRate(direction; region = nothing)

軸 `direction` 方向の質量流量 `Σ ρ u_d`(節点についての和)。`region` は [`KineticEnergy`](@ref) と同じ。
断面1枚を選べばその断面を通る流量、領域全体なら流量に流れ方向の節点数を掛けたものになる。
"""
struct FlowRate{R} <: AbstractObjective
    direction::Int
    region::R
end
FlowRate(direction::Integer; region = nothing) = FlowRate(Int(direction), region)

"""
    BrinkmanDissipation(; region = nothing)

多孔質の抵抗による散逸 `Σ α ρ |u|²`(抵抗力 `-α ρ u` が単位時間にする仕事の符号を変えたもの)。
`region` は [`KineticEnergy`](@ref) と同じ。逆透過率 `α` に陽に依存する目的関数で、多孔度
(`brinkman`)を指定していない計算ではゼロ。
"""
struct BrinkmanDissipation{R} <: AbstractObjective
    region::R
end
BrinkmanDissipation(; region = nothing) = BrinkmanDissipation(region)

"""
    BrinkmanForce(direction; region = nothing)

多孔質の物体が流体から受ける力の `direction` 成分 `Σ α ρ u_d`(抵抗力 `-α ρ u` の反作用の和)。
多孔質(`brinkman`)で表した物体の抗力で、鋭い壁の物体の momentum exchange([`wall_force`](@ref))に
あたる。`region` は [`KineticEnergy`](@ref) と同じ(物体のまわりだけを選べば、その物体の力)。
多孔度を指定していない計算ではゼロ。
"""
struct BrinkmanForce{R} <: AbstractObjective
    direction::Int
    region::R
end
BrinkmanForce(direction::Integer; region = nothing) = BrinkmanForce(Int(direction), region)

"""
    LinearObjective(weights)

分布の1次式 `Σ weights[I, q] h[I, q]`(流体節点についての和)。`weights` は `(格子寸法..., Q)` の配列。
固体節点の重みは使わない(固体節点の分布は計算に現れない)。
"""
struct LinearObjective{A<:AbstractArray} <: AbstractObjective
    weights::A
end

"""
    VelocityMisfit(target; region = nothing)
    VelocityMisfit(targets, times; region = nothing)

観測した速度場 `target` との2乗誤差 `(1/2) Σ |u - target|²`(流体節点についての和)。`target` は
[`velocity`](@ref) と同じ `(格子寸法..., D)` の配列。`region` は [`KineticEnergy`](@ref) と同じで、観測の
ある節点だけを選ぶのに使う。速度は [`velocity`](@ref) と同じく、衝突後の分布から `ρu = Σ h c - F/2` で求める。

観測データから衝突演算子のパラメータ(粘性、Smagorinsky 定数など)を同定するための目的関数(issue #53)。
`adjoint_gradient(sim, VelocityMisfit(u_obs), nsteps)` が、`nsteps` ステップ後の速度を観測と比べたときの
勾配を返す。With `brinkman` (porous nodes, or a uniform linear drag such as the friction of the forced
Kolmogorov flow) the velocity is corrected as in [`velocity`](@ref), and the gradient includes the explicit
dependence on the inverse permeability.

2つ目の形は複数の時刻の観測: `targets[k]` が `times[k]` ステップ後の速度場で、
`J = Σ_k (1/2) Σ |u(times[k]) - targets[k]|²`。`times` は重複のない 0 以上の整数(0 は初期状態)で、
[`adjoint_gradient`](@ref) と [`forward_objective`](@ref) の `nsteps` 以下にする。時刻は目的関数が持つので、
`time = :mean` とは併用できない(`time` は既定の `:final` のままにする)。[`objective_value`](@ref) と
[`steady_adjoint`](@ref) には使えない。
"""
struct VelocityMisfit{A<:AbstractArray,R,S<:Union{Nothing,Vector{Int}}} <: AbstractObjective
    target::A
    region::R
    ## 複数の時刻の観測では、`target` が速度場のベクトルで、`times` がその時刻(1つの観測では nothing)
    times::S
end
VelocityMisfit(target::AbstractArray, region) = VelocityMisfit(target, region, nothing)
VelocityMisfit(target::AbstractArray; region = nothing) = VelocityMisfit(target, region, nothing)
function VelocityMisfit(targets::AbstractVector{<:AbstractArray}, times::AbstractVector{<:Integer};
                        region = nothing)
    length(targets) == length(times) || throw(ArgumentError(
        "targets の数 $(length(targets)) と times の数 $(length(times)) が一致しません"))
    isempty(times) && throw(ArgumentError("times が空です"))
    all(>=(0), times) || throw(ArgumentError("times は0以上の整数にしてください: $times"))
    allunique(times) || throw(ArgumentError("times に重複があります: $times"))
    return VelocityMisfit(collect(targets), region, Vector{Int}(times))
end

# 1つの時刻の観測と、複数の時刻の観測。
const SingleVelocityMisfit = VelocityMisfit{<:AbstractArray,<:Any,Nothing}
const VelocityMisfitSeries = VelocityMisfit{<:AbstractVector{<:AbstractArray},<:Any,Vector{Int}}

"""
    wall_force_objective(sim, body, direction; wall_distance = sim.qw)

物体 `body` にかかる力([`wall_force`](@ref))の `direction` 成分を表す目的関数。

halfway bounce-backでは [`LinearObjective`](@ref): 壁へ向かう衝突後の分布がそのまま戻ってくるので、
力は分布の1次式 `Σ 2 c_o h[I, o]`(物体へ向かうリンクについての和)になる。

補間bounce-back(`shape`)の計算では [`InterpolatedWallForce`](@ref): 戻ってくる分布が壁までの距離
`qw` による補間なので、力は分布の1次式だが、係数が `qw` に依存する。`wall_distance` に `qw` を
差し替えた配列を渡すと、その距離での力になる(随伴に渡す `wall_distance` と同じものを渡す)。
"""
function wall_force_objective end

"""
    InterpolatedWallForce

補間bounce-backの計算で、物体にかかる力([`wall_force`](@ref))の1成分を表す目的関数。
[`wall_force_objective`](@ref) で作る。フィールドは方向 `direction`、物体の固体節点 `body`
(`Bool` の配列)、壁までの距離 `qw`。

分布についての勾配に加えて、`qw` についての陽な勾配(戻ってくる分布の補間の係数を通る分)を
随伴の `wall_distance_field` に足す。
"""
struct InterpolatedWallForce{M<:AbstractArray{Bool},A<:AbstractArray} <: AbstractObjective
    direction::Int
    body::M
    qw::A
end
function wall_force_objective(sim::Simulation{D,Q,T}, body, direction::Integer;
                              wall_distance = nothing) where {D,Q,T}
    _check_adjoint(sim)
    1 <= direction <= D || throw(ArgumentError("direction は 1 から $D の範囲で指定してください"))
    flags = sim.flags
    if body isa AbstractArray
        size(body) == size(flags) ||
            throw(ArgumentError("body の大きさ $(size(body)) が計算領域 $(size(flags)) と一致しません"))
    end
    if !isempty(sim.qw)
        mask = Bool[flags[I] == SOLID && Bool(_at(body, I)) for I in CartesianIndices(flags)]
        return InterpolatedWallForce(Int(direction), mask, _wall_distance_array(sim, wall_distance))
    end
    wall_distance === nothing ||
        throw(ArgumentError("wall_distance は補間bounce-back(shape)の計算でだけ指定できます"))
    c = velocities(sim.lattice)
    sz = size(flags)
    weights = zeros(T, sz..., Q)
    for I in CartesianIndices(flags)
        flags[I] == FLUID || continue
        for q in 2:Q
            J = upstream(I, c[q], sz)
            (flags[J] == SOLID && _at(body, J)) || continue
            o = opposite(q)
            weights[I, o] += 2 * c[o][direction]
        end
    end
    return LinearObjective(weights)
end

"""
    pressure_objective(sim, region)

`region`(`Bool` の配列か、添字を受ける関数)に入る流体節点での平均圧力 `(1/N) Σ (ρ - 1)/3` を表す
[`LinearObjective`](@ref)。密度は分布の和なので、分布の1次式になる。

速度を与える流入と、密度(圧力)を与える流出のある流路では、流入のすぐ内側の断面を `region` に選べば、
流出の圧力を基準にした圧力損失になる。開境界の節点そのものは数えないので、隣の列を選ぶ。
"""
function pressure_objective(sim::Simulation{D,Q,T}, region) where {D,Q,T}
    _check_adjoint(sim)
    flags = sim.flags
    if region isa AbstractArray
        size(region) == size(flags) || throw(ArgumentError(
            "region の大きさ $(size(region)) が計算領域 $(size(flags)) と一致しません"))
    end
    nodes = [I for I in CartesianIndices(flags) if flags[I] == FLUID && _inregion(region, I)]
    isempty(nodes) && throw(ArgumentError("region に流体節点がありません"))
    weights = zeros(T, size(flags)..., Q)
    for I in nodes, q in 1:Q
        weights[I, q] = 1 / (3 * length(nodes))
    end
    return LinearObjective(weights)
end

_inregion(::Nothing, I) = true
_inregion(region, I) = Bool(_at(region, I))

# 衝突後の分布から求めた運動量 `ρu = Σ h c - F/2` と密度(kernels.jl の `macroscopic!` と同じ)。
@inline function node_objective(::KineticEnergy, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                                F::SVector{D,T}) where {D,Q,T}
    δρ, u = moments(fl, lat, -F)
    return (1 + δρ) * sdot(u, u) / 2
end

@inline function node_objective_gradient(::KineticEnergy, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                                         F::SVector{D,T}) where {D,Q,T}
    ## e = j·j / 2ρ なので ∂e/∂j = u、∂e/∂ρ = -u·u/2。j は F に -1/2 で依存する
    c = velocities(lat)
    _, u = moments(fl, lat, -F)
    uu = sdot(u, u)
    return ntuple(q -> sdot(c[q], u) - uu / 2, Val(Q)), -u / 2
end

@inline function node_objective(obj::FlowRate, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                                F::SVector{D,T}) where {D,Q,T}
    δρ, u = moments(fl, lat, -F)
    return (1 + δρ) * u[obj.direction]
end

@inline function node_objective_gradient(obj::FlowRate, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                                         F::SVector{D,T}) where {D,Q,T}
    c = velocities(lat)
    d = obj.direction
    return ntuple(q -> T(c[q][d]), Val(Q)), SVector{D,T}(ntuple(a -> a == d ? -T(1) / 2 : zero(T), Val(D)))
end

# 多孔度の無い節点では、散逸はゼロ。
@inline node_objective(::BrinkmanDissipation, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                       F::SVector{D,T}) where {D,Q,T} = zero(T)
@inline node_objective_gradient(::BrinkmanDissipation, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                                F::SVector{D,T}) where {D,Q,T} = map(zero, fl), zero(F)

"""
    node_value(obj, hl, lattice, F, node)
    node_gradient(obj, hl, lattice, F, node) -> (∂/∂hl, ∂/∂F, ∂/∂α)

節点の演算子 `node`(`local_collision(op, I)` の戻り値)での、目的関数の節点の寄与とその勾配。
多孔質の節点([`BrinkmanNode`](@ref))でなければ `node_objective` と `node_objective_gradient` そのもの。

多孔質の節点では、衝突後の分布から求めた運動量 `m* - F/2` が `(1 - α/2) ρu` なので
(porosity.jl)、速度は `s = 1/(1 - α/2)` 倍になる。速度の `k` 次式である目的関数は `s^k` 倍。
"""
@inline node_value(obj::AbstractObjective, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q}, F::SVector{D,T},
                   ::AbstractCollision) where {D,Q,T} = node_objective(obj, fl, lat, F)

@inline function node_gradient(obj::AbstractObjective, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                               F::SVector{D,T}, ::AbstractCollision) where {D,Q,T}
    df, dF = node_objective_gradient(obj, fl, lat, F)
    return df, dF, zero(T)
end

# 速度についての次数。
velocity_degree(::KineticEnergy) = 2
velocity_degree(::FlowRate) = 1

@inline function node_value(obj::Union{KineticEnergy,FlowRate}, fl::NTuple{Q,T},
                            lat::AbstractLattice{D,Q}, F::SVector{D,T},
                            b::BrinkmanNode{C,T}) where {C,D,Q,T}
    return brinkman_velocity_factor(b.α)^velocity_degree(obj) * node_objective(obj, fl, lat, F)
end

@inline function node_gradient(obj::Union{KineticEnergy,FlowRate}, fl::NTuple{Q,T},
                               lat::AbstractLattice{D,Q}, F::SVector{D,T},
                               b::BrinkmanNode{C,T}) where {C,D,Q,T}
    k = velocity_degree(obj)
    s = brinkman_velocity_factor(b.α)
    sk = s^k
    df, dF = node_objective_gradient(obj, fl, lat, F)
    ## ds/dα = s²/2
    return map(x -> sk * x, df), sk * dF, (k * sk * s / 2) * node_objective(obj, fl, lat, F)
end

# α ρ |u|² = 2 α s² e₀(e₀ は補正前の運動エネルギー)
@inline function node_value(::BrinkmanDissipation, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                            F::SVector{D,T}, b::BrinkmanNode{C,T}) where {C,D,Q,T}
    s = brinkman_velocity_factor(b.α)
    return (2 * b.α * s * s) * node_objective(KineticEnergy(), fl, lat, F)
end

@inline function node_gradient(::BrinkmanDissipation, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                               F::SVector{D,T}, b::BrinkmanNode{C,T}) where {C,D,Q,T}
    s = brinkman_velocity_factor(b.α)
    a = 2 * b.α * s * s
    df, dF = node_objective_gradient(KineticEnergy(), fl, lat, F)
    ## d(2 α s²)/dα = 2 s² + 2 α s³
    return map(x -> a * x, df), a * dF,
           (2 * s * s + 2 * b.α * s * s * s) * node_objective(KineticEnergy(), fl, lat, F)
end

# 多孔度の無い節点では、物体の力はゼロ。
@inline node_objective(::BrinkmanForce, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                       F::SVector{D,T}) where {D,Q,T} = zero(T)
@inline node_objective_gradient(::BrinkmanForce, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                                F::SVector{D,T}) where {D,Q,T} = map(zero, fl), zero(F)

# α ρ u_d = α s j_d(j = Σ c h - F/2 は補正前の運動量、s = 1/(1 - α/2))
@inline function node_value(obj::BrinkmanForce, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                            F::SVector{D,T}, b::BrinkmanNode{C,T}) where {C,D,Q,T}
    s = brinkman_velocity_factor(b.α)
    return (b.α * s) * node_objective(FlowRate(obj.direction), fl, lat, F)
end

@inline function node_gradient(obj::BrinkmanForce, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                               F::SVector{D,T}, b::BrinkmanNode{C,T}) where {C,D,Q,T}
    s = brinkman_velocity_factor(b.α)
    a = b.α * s
    flow = FlowRate(obj.direction)
    df, dF = node_objective_gradient(flow, fl, lat, F)
    ## d(α s)/dα = s + α s²/2 = s²
    return map(x -> a * x, df), a * dF, s * s * node_objective(flow, fl, lat, F)
end

"""
    supports_brinkman(obj)

目的関数 `obj` が多孔度(`brinkman`)つきの計算で使えるか。
"""
supports_brinkman(::AbstractObjective) = false
supports_brinkman(::Union{KineticEnergy,FlowRate,BrinkmanDissipation,BrinkmanForce,LinearObjective,VelocityMisfit}) = true

# 目的関数の値。和は倍精度で取る。
function _objective(obj::AbstractObjective, f::Array{T}, flags::Array{UInt8,D},
                    lat::AbstractLattice{D,Q}, F, op) where {T,D,Q}
    J = 0.0
    for I in CartesianIndices(flags)
        (flags[I] == FLUID && _inregion(obj.region, I)) || continue
        fl = ntuple(q -> @inbounds(f[I, q]), Val(Q))
        J += Float64(node_value(obj, fl, lat, node_force(F, I), local_collision(op, I)))
    end
    return J
end

function _objective(obj::LinearObjective, f::Array{T}, flags::Array{UInt8,D},
                    lat::AbstractLattice{D,Q}, F, op) where {T,D,Q}
    J = 0.0
    for q in 1:Q, I in CartesianIndices(flags)
        flags[I] == FLUID || continue
        J += Float64(obj.weights[I, q]) * Float64(f[I, q])
    end
    return J
end

# `g` に `a ∂J/∂f` を、`gα` に `a ∂J/∂α`(逆透過率への陽な依存)を足し、`a ∂J/∂F`(外力への陽な依存)を返す。
function _add_objective_gradient!(g::Array{T}, gα::Array{T}, obj::AbstractObjective, f::Array{T},
                                  flags::Array{UInt8,D}, lat::AbstractLattice{D,Q}, F,
                                  op, a::Real) where {T,D,Q}
    dF = zero(SVector{D,Float64})
    for I in CartesianIndices(flags)
        (flags[I] == FLUID && _inregion(obj.region, I)) || continue
        fl = ntuple(q -> @inbounds(f[I, q]), Val(Q))
        df, dFI, dα = node_gradient(obj, fl, lat, node_force(F, I), local_collision(op, I))
        for q in 1:Q
            g[I, q] += T(a) * df[q]
        end
        accumulate_brinkman!(gα, op, I, T(a) * dα)
        dF += a * SVector{D,Float64}(dFI)
    end
    return dF
end

function _add_objective_gradient!(g::Array{T}, gα::Array{T}, obj::LinearObjective, f::Array{T},
                                  flags::Array{UInt8,D}, lat::AbstractLattice{D,Q}, F,
                                  op, a::Real) where {T,D,Q}
    for q in 1:Q, I in CartesianIndices(flags)
        flags[I] == FLUID || continue
        g[I, q] += T(a) * T(obj.weights[I, q])
    end
    return zero(SVector{D,Float64})
end

# 観測した速度との2乗誤差。目標が節点ごとに違うので、節点の関数(`node_objective`)の口は使わない。
# At a porous node (`BrinkmanNode`) the velocity is `s u₀` with `s = 1/(1 - α/2)` and `u₀ = (Σ c h - F/2)/ρ`,
# as returned by `velocity(sim)` (porosity.jl). Elsewhere `s = 1`.
@inline _misfit_velocity_factor(::AbstractCollision, ::Type{T}) where {T} = one(T)
@inline _misfit_velocity_factor(b::BrinkmanNode, ::Type{T}) where {T} = T(brinkman_velocity_factor(b.α))

function _objective(obj::SingleVelocityMisfit, f::Array{T}, flags::Array{UInt8,D}, lat::AbstractLattice{D,Q},
                    F, op) where {T,D,Q}
    J = 0.0
    for I in CartesianIndices(flags)
        (flags[I] == FLUID && _inregion(obj.region, I)) || continue
        fl = ntuple(q -> @inbounds(f[I, q]), Val(Q))
        _, u0 = moments(fl, lat, -node_force(F, I))
        s = _misfit_velocity_factor(local_collision(op, I), Float64)
        J += sum(d -> abs2(s * Float64(u0[d]) - Float64(obj.target[I, d])), 1:D) / 2
    end
    return J
end

function _add_objective_gradient!(g::Array{T}, gα::Array{T}, obj::SingleVelocityMisfit, f::Array{T},
                                  flags::Array{UInt8,D}, lat::AbstractLattice{D,Q}, F,
                                  op, a::Real) where {T,D,Q}
    ## e = |s u₀ - t|²/2、u₀ = j/ρ、j = Σ c h - F/2、ρ = 1 + Σ h なので(r = s u₀ - t)
    ## ∂e/∂h_q = s r·(c_q - u₀)/ρ、∂e/∂F = -s r/(2ρ)、∂e/∂α = r·u₀ ds/dα = r·u₀ s²/2
    c = velocities(lat)
    dF = zero(SVector{D,Float64})
    for I in CartesianIndices(flags)
        (flags[I] == FLUID && _inregion(obj.region, I)) || continue
        fl = ntuple(q -> @inbounds(f[I, q]), Val(Q))
        δρ, uT = moments(fl, lat, -node_force(F, I))
        s = _misfit_velocity_factor(local_collision(op, I), Float64)
        ## 残差は目的関数の値と同じく倍精度で取る(観測を計算の精度に丸めてから引かない)
        u0 = SVector{D,Float64}(uT)
        r = s * u0 - SVector{D,Float64}(ntuple(d -> Float64(obj.target[I, d]), Val(D)))
        ρ = 1 + Float64(δρ)
        for q in 1:Q
            g[I, q] += T(a * s * sdot(r, SVector{D,Float64}(c[q]) - u0) / ρ)
        end
        accumulate_brinkman!(gα, op, I, T(a * sdot(r, u0) * s * s / 2))
        dF -= a * s * r / (2 * ρ)
    end
    return dF
end

_objective(obj::InterpolatedWallForce, f::Array{T}, flags::Array{UInt8,D}, lat::AbstractLattice{D,Q},
           F, op) where {T,D,Q} = _wall_force(f, flags, obj.qw, lat, obj.body)[obj.direction]

# 力 `Σ c_o (f[I, o] + fl_q)`(`fl_q` は補間bounce-backで戻ってくる分布)の、分布についての勾配。
function _add_objective_gradient!(g::Array{T}, gα::Array{T}, obj::InterpolatedWallForce, f::Array{T},
                                  flags::Array{UInt8,D}, lat::AbstractLattice{D,Q}, F,
                                  op, a::Real) where {T,D,Q}
    c = velocities(lat)
    sz = size(flags)
    qw = obj.qw
    for I in CartesianIndices(flags)
        flags[I] == FLUID || continue
        for q in 2:Q
            J = upstream(I, c[q], sz)
            (flags[J] == SOLID && obj.body[J]) || continue
            o = opposite(q)
            w = T(a) * T(c[o][obj.direction])
            d = qw[I, q]
            g[I, o] += w
            if d < T(0.5)
                K = upstream(I, -c[q], sz)
                if flags[K] != SOLID
                    g[I, o] += w * 2d
                    g[K, o] += w * (1 - 2d)
                else
                    g[I, o] += w
                end
            else
                g[I, o] += w / 2d
                g[I, q] += w * (2d - 1) / 2d
            end
        end
    end
    return zero(SVector{D,Float64})
end

# 目的関数の、壁までの距離についての陽な勾配 `a ∂J/∂qw` を `gq` に足す。ほとんどの目的関数は依存しない。
_add_objective_wall_gradient!(gq, obj::AbstractObjective, f, flags, lat, a) = nothing

function _add_objective_wall_gradient!(gq::Array{T}, obj::InterpolatedWallForce, f::Array{T},
                                       flags::Array{UInt8,D}, lat::AbstractLattice{D,Q}, a::Real) where {T,D,Q}
    c = velocities(lat)
    sz = size(flags)
    for I in CartesianIndices(flags)
        flags[I] == FLUID || continue
        for q in 2:Q
            J = upstream(I, c[q], sz)
            (flags[J] == SOLID && obj.body[J]) || continue
            w = T(a) * T(c[opposite(q)][obj.direction])
            gq[I, q] += w * interpolation_derivative(f, flags, obj.qw, lat, I, q)
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# 順方向の計算(sim を書き換えずに、自前の配列で進める)
# ---------------------------------------------------------------------------------------

# Used by `topology_optimize!`, whose steady-state path is tested with uniform forces only
_check_uniform_force(sim::Simulation) = sim.force isa SVector || throw(ArgumentError(
    "topology_optimize! does not support a per-node force (force given as an array or a function); " *
    "build the Simulation with a uniform force"))

function _check_adjoint(sim::Simulation)
    sim.streaming isa TwoGrid ||
        throw(ArgumentError("随伴は streaming = TwoGrid() の計算でだけ使えます"))
    sim.moving_walls && throw(ArgumentError("随伴は動く壁に対応していません"))
    has_sponge(sim.collision) && throw(ArgumentError("随伴はスポンジ層(sponge)に対応していません"))
    _check_adjoint_collision(base_collision(sim.collision))
    sim.f isa Array || throw(ArgumentError("随伴は CPU の Array でだけ使えます(GPUは未対応)"))
    ## The objective of the current state would need the force of the last step, the forward steps the new one
    sim.force_pending && throw(ArgumentError(
        "the adjoint cannot start right after set_force!; advance the Simulation with step! first"))
    return nothing
end

# 乱流モデルでは、緩和率が分布(Smagorinsky)や隣の節点の速度(WALE)に依存する。Smagorinsky は節点の
# 中で閉じているので、衝突の VJP(Enzyme)がそのまま使える(issue #53)。WALE は隣の節点の速度を読むので、
# 節点の中で閉じた VJP では表せず、受け付けない
_check_adjoint_collision(::AbstractCollision) = nothing
_check_adjoint_collision(::AbstractTurbulenceModel) =
    throw(ArgumentError("随伴は WALE に対応していません(隣の節点の速度を読むため)。Smagorinsky は使えます"))
_check_adjoint_collision(sm::Smagorinsky) = _check_adjoint_collision(sm.op)

function _check_vjp(vjp::AbstractVJP, op::AbstractCollision)
    base = base_collision(op)
    vjp isa AnalyticVJP && !(base isa Union{BGK,TRT}) && throw(ArgumentError(
        "AnalyticVJP は BGK と TRT でだけ使えます。$(nameof(typeof(base))) には EnzymeVJP() を使ってください"))
    vjp isa EnzymeVJP && !_enzyme_loaded() && throw(ArgumentError(
        "EnzymeVJP を使うには Enzyme を読み込んでください(using Enzyme)"))
    return nothing
end

_check_objective(obj::AbstractObjective, sim::Simulation) = nothing
function _check_objective(obj::FlowRate, sim::Simulation{D}) where {D}
    1 <= obj.direction <= D || throw(ArgumentError("FlowRate の方向は 1 から $D の範囲で指定してください"))
    return nothing
end
function _check_objective(obj::BrinkmanForce, sim::Simulation{D}) where {D}
    1 <= obj.direction <= D || throw(ArgumentError("BrinkmanForce の方向は 1 から $D の範囲で指定してください"))
    return nothing
end
function _check_objective(obj::LinearObjective, sim::Simulation{D,Q}) where {D,Q}
    size(obj.weights) == (size(sim.flags)..., Q) || throw(ArgumentError(
        "LinearObjective の weights の大きさ $(size(obj.weights)) が (格子寸法..., Q) と一致しません"))
    return nothing
end
function _check_objective(obj::VelocityMisfit, sim::Simulation{D,Q}) where {D,Q}
    for target in (obj.times === nothing ? (obj.target,) : obj.target)
        size(target) == (size(sim.flags)..., D) || throw(ArgumentError(
            "VelocityMisfit の target の大きさ $(size(target)) が (格子寸法..., D) = " *
            "$((size(sim.flags)..., D)) と一致しません"))
    end
    if obj.region isa AbstractArray
        size(obj.region) == size(sim.flags) || throw(ArgumentError(
            "region の大きさ $(size(obj.region)) が計算領域 $(size(sim.flags)) と一致しません"))
    end
    return nothing
end
function _check_objective(obj::InterpolatedWallForce, sim::Simulation{D,Q}) where {D,Q}
    isempty(sim.qw) && throw(ArgumentError(
        "InterpolatedWallForce は補間bounce-back(shape)の計算でだけ使えます"))
    size(obj.qw) == size(sim.qw) && size(obj.body) == size(sim.flags) || throw(ArgumentError(
        "InterpolatedWallForce の大きさが計算と一致しません"))
    1 <= obj.direction <= D || throw(ArgumentError("direction は 1 から $D の範囲で指定してください"))
    return nothing
end

# 目的関数が使う壁までの距離が、流れの計算に使う距離と同じかを確かめる。
_check_wall_distance(obj::AbstractObjective, qw) = nothing
_check_wall_distance(obj::InterpolatedWallForce, qw) = obj.qw == qw || throw(ArgumentError(
    "目的関数の壁までの距離が、流れの計算に使う距離と違います。wall_force_objective に同じ " *
    "wall_distance を渡してください"))

# 補間bounce-backの壁までの距離。差し替えるなら `sim.qw` と同じ形で、値は (0, 1]。
function _wall_distance_array(sim::Simulation{D,Q,T}, wall_distance) where {D,Q,T}
    wall_distance === nothing && return Array(sim.qw)
    isempty(sim.qw) && throw(ArgumentError("wall_distance は補間bounce-back(shape)の計算でだけ指定できます"))
    size(wall_distance) == size(sim.qw) || throw(ArgumentError(
        "wall_distance の大きさ $(size(wall_distance)) が (格子寸法..., Q) = $(size(sim.qw)) と一致しません"))
    all(d -> isfinite(d) && 0 < d <= 1, wall_distance) || throw(ArgumentError(
        "wall_distance(壁までの距離)は 0 < d ≤ 1 の範囲で指定してください"))
    return Array{T}(wall_distance)
end

# 多孔質の節点では速度の求め方が変わるので、それを知っている目的関数だけを通す。
function _check_objective(obj::AbstractObjective, sim::Simulation, op::AbstractCollision)
    _check_objective(obj, sim)
    op isa Brinkman && !supports_brinkman(obj) && throw(ArgumentError(
        "目的関数 $(nameof(typeof(obj))) は多孔度(brinkman)つきの計算に対応していません"))
    return nothing
end

# 余白を除いた分布の写し。
function _state(sim::Simulation{D,Q,T}) where {D,Q,T}
    f = Array{T}(undef, size(sim.flags)..., Q)
    R = CartesianIndices(f)
    copyto!(f, R, sim.f, R)
    return f
end

function _initial_state(sim::Simulation{D,Q,T}, initial) where {D,Q,T}
    initial === nothing && return _state(sim)
    size(initial) == (size(sim.flags)..., Q) || throw(ArgumentError(
        "initial の大きさ $(size(initial)) が (格子寸法..., Q) と一致しません"))
    return Array{T}(initial)
end

# 差し替えた衝突演算子・外力・逆透過率を、計算の精度に揃える。`collision` は中の演算子を差し替える。
# 逆透過率は `brinkman` があればそれを、無ければ `sim` のものを使う。
function _parameters(sim::Simulation{D,Q,T}, collision, force, brinkman) where {D,Q,T}
    has_sponge(collision) && throw(ArgumentError("随伴はスポンジ層(sponge)に対応していません"))
    base = base_collision(collision)
    _check_adjoint_collision(base)
    ## 差し替えた衝突演算子も、構築時と同じく格子に合うかを調べる
    check_collision(base, sim.lattice)
    ## A uniform force (tuple or vector of length D) or a per-node force (an array of size `(dims..., D)`,
    ## or the `NodeForce` of `sim.force`); the per-node force is copied to the host
    F = _host_force(T, force isa NodeForce ? Array(force.F) : force, size(sim.flags))
    sim.open_boundaries && !(F isa SVector && iszero(F)) && throw(ArgumentError(
        "開境界(velocity_bc、density_bc)と外力 force は併用できません"))
    op = with_precision(T, base)
    ## 外から渡した逆透過率は、構築時と同じ検査(大きさ、範囲、開境界でゼロ)を通す
    α = brinkman !== nothing ? _brinkman_field(T, brinkman, sim.flags) :
        collision isa Brinkman && collision !== sim.collision ? _brinkman_field(T, Array(collision.α), sim.flags) :
        sim.collision isa Brinkman ? sim.collision.α : nothing
    ## Brinkman with Smagorinsky is allowed: the VJP of `BrinkmanNode` wraps the (Enzyme) VJP of the inner
    ## Smagorinsky collision. WALE was refused above by `_check_adjoint_collision`.
    return (α === nothing ? op : Brinkman(op, α)), F
end

# 1ステップ。開境界のカーネルは固体節点に書かないので、`fnew` はゼロで埋めた配列を渡す。
function _forward_step!(fnew::Array{T}, f::Array{T}, sim::Simulation, op, F, qw = sim.qw) where {T}
    kernel! = stream_collide_kernel!(sim.backend)
    if !isempty(qw)
        stream_collide_interpolated_kernel!(sim.backend)(fnew, f, sim.flags, sim.ρ, sim.u, qw, sim.lattice,
                                                         op, F; ndrange = size(sim.flags))
    elseif sim.open_boundaries
        kernel!(fnew, f, sim.flags, sim.ρ, sim.u, sim.lattice, op, F, OpenBoundaries();
                ndrange = size(sim.flags))
    else
        kernel!(fnew, f, sim.flags, sim.ρ, sim.u, sim.lattice, op, F, StaticWalls();
                ndrange = size(sim.flags))
    end
    KA.synchronize(sim.backend)
    return fnew
end

# 時刻 n の目的関数に掛ける重み(n = 0 は現在の状態で、数えない)。
function _time_weight(time::Symbol, n::Int, nsteps::Int)
    if time === :final
        return n == nsteps ? 1.0 : 0.0
    elseif time === :mean
        nsteps >= 1 || throw(ArgumentError("time = :mean には nsteps ≥ 1 が必要です"))
        return n >= 1 ? 1 / nsteps : 0.0
    else
        throw(ArgumentError("time は :final か :mean で指定してください: $time"))
    end
end

# 時刻 n(0 ≤ n ≤ N)の目的関数に掛ける重みと、その時刻に評価する目的関数。
_objective_at(obj::AbstractObjective, time::Symbol, n::Int, N::Int) = (_time_weight(time, n, N), obj)
function _objective_at(obj::VelocityMisfitSeries, time::Symbol, n::Int, N::Int)
    k = findfirst(==(n), obj.times)
    k === nothing && return (0.0, VelocityMisfit(first(obj.target), obj.region, nothing))
    return (1.0, VelocityMisfit(obj.target[k], obj.region, nothing))
end

# `time` と `nsteps` の組み合わせを調べる。
_check_times(obj::AbstractObjective, time::Symbol, N::Int) = (_time_weight(time, 0, N); nothing)
function _check_times(obj::VelocityMisfitSeries, time::Symbol, N::Int)
    time === :final || throw(ArgumentError(
        "複数の時刻の VelocityMisfit は時刻を自分で持つので、time(:$time)は指定しないでください"))
    maximum(obj.times) <= N || throw(ArgumentError(
        "VelocityMisfit の観測の時刻 $(maximum(obj.times)) がステップ数 $N を超えています"))
    return nothing
end

# 時刻を持たない評価(現在の状態、定常状態)に使えるか。
_check_single_time(obj::AbstractObjective) = nothing
_check_single_time(obj::VelocityMisfitSeries) = throw(ArgumentError(
    "複数の時刻の VelocityMisfit は adjoint_gradient と forward_objective でだけ使えます"))

"""
    objective_value(sim, objective)

現在の状態での目的関数の値。
"""
function objective_value(sim::Simulation, obj::AbstractObjective)
    _check_adjoint(sim)
    _check_objective(obj, sim, sim.collision)
    _check_single_time(obj)
    _check_wall_distance(obj, Array(sim.qw))
    return _objective(obj, _state(sim), sim.flags, sim.lattice, sim.force, sim.collision)
end

"""
    forward_objective(sim, objective, nsteps; time = :final, initial = 現在の状態,
                      collision = sim.collision, force = sim.force, brinkman = sim の逆透過率,
                      wall_distance = sim.qw)

`nsteps` ステップ進めたときの目的関数の値。`sim` は書き換えない(自前の配列で進める)。

`initial`(`(格子寸法..., Q)` の衝突後の分布)、`collision`、`force`、`brinkman`(節点ごとの逆透過率。
`Simulation` の `brinkman` と同じ形)、`wall_distance`(補間bounce-backの壁までの距離。`sim.qw` と
同じ形で、値は `0 < d ≤ 1`。固体節点の配置は変えない)を差し替えて評価できるので、[`adjoint_gradient`](@ref) の勾配を
差分で確かめるのに使う([`gradient_check`](@ref))。`time` は [`adjoint_gradient`](@ref) と同じ。
"""
function forward_objective(sim::Simulation, obj::AbstractObjective, nsteps::Integer;
                           time::Symbol = :final, initial = nothing,
                           collision::AbstractCollision = sim.collision, force = sim.force,
                           brinkman = nothing, wall_distance = nothing)
    _check_adjoint(sim)
    nsteps >= 0 || throw(ArgumentError("ステップ数は0以上にしてください: $nsteps"))
    op, F = _parameters(sim, collision, force, brinkman)
    _check_objective(obj, sim, op)
    qw = _wall_distance_array(sim, wall_distance)
    _check_wall_distance(obj, qw)
    _check_times(obj, time, Int(nsteps))
    return _forward_objective(sim, obj, Int(nsteps), time, _initial_state(sim, initial), op, F, qw)
end

function _forward_objective(sim::Simulation, obj, nsteps::Int, time::Symbol, f::Array, op, F, qw)
    fnew = zero(f)
    a0, o0 = _objective_at(obj, time, 0, nsteps)
    J = a0 * _objective(o0, f, sim.flags, sim.lattice, F, op)
    for n in 1:nsteps
        _forward_step!(fnew, f, sim, op, F, qw)
        f, fnew = fnew, f
        a, o = _objective_at(obj, time, n, nsteps)
        a == 0 || (J += a * _objective(o, f, sim.flags, sim.lattice, F, op))
    end
    return J
end

# ---------------------------------------------------------------------------------------
# 随伴sweep
# ---------------------------------------------------------------------------------------

"""
    AdjointWorkspace(sim; collision = sim.collision, force = sim.force, brinkman = sim の逆透過率,
                     wall_distance = sim.qw, vjp = default_vjp(collision))

随伴sweepの作業配列。

- `λ`: 随伴変数(`(格子寸法..., Q)`)
- `relaxation_field`: 節点ごとの緩和率についての感度の累積(`(格子寸法..., 緩和率の数)`)
- `force_field`: 節点ごとの外力についての感度の累積(`(格子寸法..., D)`)
- `brinkman_field`: 節点ごとの逆透過率についての感度の累積(格子寸法。多孔度の無い計算では長さ0)
- `wall_distance_field`: リンクごとの壁までの距離 `qw[I, q]` についての感度の累積(`(格子寸法..., Q)`。
  補間bounce-backでない計算では長さ0)

[`adjoint_step!`](@ref) で1ステップずつ逆向きに進める。
"""
mutable struct AdjointWorkspace{T,D,L<:AbstractLattice{D},C<:AbstractCollision,V<:AbstractVJP,B,W,
                                A<:Array{T},FF<:Union{SVector{D,T},NodeForce{D,T}}}
    const lattice::L
    const collision::C
    ## uniform force (`SVector`) or per-node force (`NodeForce` holding a host `Array`)
    const force::FF
    const vjp::V
    const backend::B
    ## 順方向のカーネルと同じ壁の扱い(`StaticWalls()`、`OpenBoundaries()`、`InterpolatedAdjoint`)
    const walls::W
    const flags::Array{UInt8,D}
    ## 開境界の節点に与えた密度と速度(`sim.ρ`、`sim.u`)
    const ρ::Array{T,D}
    const u::A
    λ::A
    ## streaming の転置の書き込み先。1ステップごとに `λ` と入れ替える
    λnext::A
    ## 衝突の転置を掛けたもの
    const μ::A
    const relaxation_field::A
    const force_field::A
    const brinkman_field::Array{T,D}
    ## 補間bounce-backの壁までの距離と、それについての感度(使わないときは長さ0)
    const qw::A
    const wall_distance_field::A
end

function AdjointWorkspace(sim::Simulation{D,Q,T}; collision::AbstractCollision = sim.collision,
                          force = sim.force, brinkman = nothing, wall_distance = nothing,
                          vjp::AbstractVJP = default_vjp(collision)) where {D,Q,T}
    _check_adjoint(sim)
    op, F = _parameters(sim, collision, force, brinkman)
    _check_vjp(vjp, op)
    sz = size(sim.flags)
    P = length(relaxation_rates(op))
    qw = _wall_distance_array(sim, wall_distance)
    walls = !isempty(qw) ? InterpolatedAdjoint(qw) : sim.open_boundaries ? OpenBoundaries() : StaticWalls()
    gα = zeros(T, op isa Brinkman ? sz : ntuple(_ -> 0, Val(D)))
    return AdjointWorkspace(sim.lattice, op, F, vjp, sim.backend, walls, sim.flags, sim.ρ, sim.u,
                            zeros(T, sz..., Q), zeros(T, sz..., Q), zeros(T, sz..., Q),
                            zeros(T, sz..., P), zeros(T, sz..., D), gα, qw, zeros(T, size(qw)))
end

# 衝突の転置: `ws.λ` に掛けて `ws.μ` に書き、パラメータの感度を足し込む。
function _adjoint_collide!(ws::AdjointWorkspace{T}, f::Array{T}) where {T}
    if _in_kernel(ws.vjp)
        adjoint_collide_kernel!(ws.backend)(ws.μ, ws.relaxation_field, ws.force_field,
                                            ws.brinkman_field, ws.λ, f, ws.flags, ws.ρ, ws.u,
                                            ws.lattice, ws.collision, ws.force, ws.vjp, ws.walls;
                                            ndrange = size(ws.flags))
        KA.synchronize(ws.backend)
    else
        _adjoint_collide_host!(ws.μ, ws.relaxation_field, ws.force_field, ws.brinkman_field, ws.λ, f,
                               ws.flags, ws.ρ, ws.u, ws.lattice, ws.collision, ws.force, ws.vjp,
                               ws.walls)
    end
    return nothing
end

"""
    adjoint_step!(ws, f)

随伴を1ステップ逆向きに進める: `λ ← Pᵀ C'(P f)ᵀ λ`。`f` は、順方向でそのステップの入力だった
状態(衝突後の分布、`(格子寸法..., Q)` 以上の大きさの `Array`)。緩和率、外力、逆透過率についての
感度 `(∂C/∂θ)ᵀ λ` を `ws.relaxation_field`、`ws.force_field`、`ws.brinkman_field` に足し込む。
補間bounce-backの計算では、壁までの距離についての感度 `(∂P/∂qw)ᵀ C'ᵀ λ` を `ws.wall_distance_field` に
足し込む。

目的関数の寄与 `∂J/∂f` は含まないので、呼び出し側が `ws.λ` に足す。
"""
function adjoint_step!(ws::AdjointWorkspace{T}, f::Array{T}) where {T}
    all(size(f) .>= size(ws.λ)) ||
        throw(ArgumentError("f の大きさ $(size(f)) が随伴変数の大きさ $(size(ws.λ)) より小さい"))
    _adjoint_collide!(ws, f)
    if ws.walls isa InterpolatedAdjoint
        _adjoint_wall_distance!(ws, f)
        adjoint_stream_interpolated_kernel!(ws.backend)(ws.λnext, ws.μ, ws.flags, ws.qw, ws.lattice;
                                                        ndrange = size(ws.flags))
    else
        adjoint_stream_kernel!(ws.backend)(ws.λnext, ws.μ, ws.flags, ws.lattice; ndrange = size(ws.flags))
    end
    KA.synchronize(ws.backend)
    ws.λ, ws.λnext = ws.λnext, ws.λ
    return ws
end

# 壁までの距離についての感度を足し込む(`ws.μ` は衝突の転置を掛けたあと)。
function _adjoint_wall_distance!(ws::AdjointWorkspace{T}, f::Array{T}) where {T}
    adjoint_wall_distance_kernel!(ws.backend)(ws.wall_distance_field, ws.μ, f, ws.flags, ws.qw, ws.lattice;
                                              ndrange = size(ws.flags))
    KA.synchronize(ws.backend)
    return nothing
end

_sum_components(A::Array{T}, ::Val{N}) where {T,N} =
    ntuple(k -> sum(Float64, selectdim(A, ndims(A), k); init = 0.0), Val(N))

# 感度をまとめて返す。`dF` は目的関数の外力への陽な依存。
function _sensitivities(ws::AdjointWorkspace{T,D}, dF::SVector{D,Float64}) where {T,D}
    relaxation = _sum_components(ws.relaxation_field, Val(length(relaxation_rates(ws.collision))))
    force = SVector{D,Float64}(_sum_components(ws.force_field, Val(D))) + dF
    return (; force, force_field = ws.force_field, relaxation, relaxation_field = ws.relaxation_field,
            viscosity = Float64(viscosity_gradient(ws.collision, relaxation)),
            brinkman_field = ws.brinkman_field, wall_distance_field = ws.wall_distance_field)
end

"""
    adjoint_gradient(sim, objective, nsteps; time = :final, vjp = default_vjp(collision),
                     initial = 現在の状態, collision = sim.collision, force = sim.force,
                     brinkman = sim の逆透過率, wall_distance = sim.qw, checkpoints = :all)

`sim` の現在の状態から `nsteps` ステップ進めたときの目的関数 `J` と、その勾配を離散随伴で求める。
`sim` は書き換えない。

`time = :final` なら `J = j(f^N)`、`:mean` なら `J = (1/N) Σ_{n=1}^N j(f^n)`(`j` は `objective`)。

戻り値は `NamedTuple`:

- `value`: `J`
- `initial`: 初期状態(衝突後の分布 `f^0`)についての勾配 `∂J/∂f^0`。形は `(格子寸法..., Q)`
- `force`: 一様な外力 `F` についての勾配(`SVector{D}`)。With a per-node force, the gradient with respect to
  a uniform increment added to every node
- `force_field`: 節点ごとに外力を変えたときの勾配(`(格子寸法..., D)`)。目的関数の外力への
  陽な依存(速度の定義に入る `F/2`)は含まない
- `relaxation`: 緩和率についての勾配([`relaxation_rates`](@ref) の並び。`Smagorinsky` では末尾がモデル定数 `C`)
- `relaxation_field`: 節点ごとに緩和率を変えたときの勾配(`(格子寸法..., 緩和率の数)`)
- `viscosity`: 動粘性係数 `ν` についての勾配([`viscosity_gradient`](@ref))。`TRT` の `Λ` についての勾配は
  [`magic_parameter_gradient`](@ref)、`Smagorinsky` の `C` についての勾配は [`smagorinsky_gradient`](@ref) で
  `relaxation` から求める
- `brinkman_field`: 節点ごとの逆透過率 `α` についての勾配(格子寸法)。目的関数の `α` への陽な依存も
  含む。多孔度(`brinkman`)の無い計算では長さ0の配列
- `wall_distance_field`: 補間bounce-back(`shape`)の、リンクごとの壁までの距離 `qw[I, q]` についての
  勾配(`(格子寸法..., Q)`)。固体節点の配置は固定したまま距離だけを動かしたときのもので、目的関数の
  `qw` への陽な依存([`InterpolatedWallForce`](@ref))も含む。補間bounce-backでない計算では長さ0の配列
- `checkpointing`: 状態の保存の記録。`schedule`(下の `checkpoints` を直したもの)、`stored_states`(同時に
  持った状態の配列の数。初期状態を含む)、`state_bytes`(状態の配列1つのバイト数)、`stored_bytes`(持った状態の
  配列の `Base.summarysize` の和)、`forward_steps`(順方向の
  ステップ数。計算し直しを含む)、`recomputed_steps`(そのうち計算し直した分)

パラメータについての勾配は、初期状態 `f^0` を固定したときのもの(`Simulation` の構築は
外力と緩和率に応じて `f^0` を変えるが、その分は含まない)。

開境界(`velocity_bc`、`density_bc`)のある計算も扱える。与えた速度と密度についての勾配は求めない。
開境界のある計算は外力を掛けられないので、`force` と `force_field` は「開境界でない流体節点に力を
足したら」という仮の感度になる(差分で確かめられるのは、外力の無い計算の `relaxation` と
`brinkman_field`)。

衝突演算子は `Smagorinsky` も使える(既定の `vjp` は `EnzymeVJP()` で、`using Enzyme` が要る)。`WALE` は使えない。

逆向きに進むには順方向の状態 `f^0 … f^N` が要る。`checkpoints` でその持ち方を選ぶ([`checkpoint_schedule`](@ref))。

| `checkpoints` | 同時に持つ状態の数 | 順方向のステップ数 |
|---|---|---|
| `:all`(既定) | `N + 1` | `N` |
| 整数 `k` | `⌈N/k⌉ + k` 程度 | `2N - ⌈N/k⌉` |
| `:auto` | `k = round(√N)` で `2√N` 程度 | `2N - √N` 程度 |
| [`BinomialCheckpoints`](@ref)`(s)` | `s + 2` 以下 | `β(s, t) ≥ N` となる最小の `t` について `t N` 程度 |

状態の配列1つは `格子点数 × Q × sizeof(T)` バイト。順方向は決定的なので、どの持ち方でも結果はビット単位で同じ。
`k ≥ N` は全保存と同じメモリで計算し直しが増えるだけなので、使う意味がない。
"""
function adjoint_gradient(sim::Simulation{D,Q,T}, obj::AbstractObjective, nsteps::Integer;
                          time::Symbol = :final, initial = nothing,
                          collision::AbstractCollision = sim.collision, force = sim.force,
                          brinkman = nothing, wall_distance = nothing,
                          vjp::AbstractVJP = default_vjp(collision), checkpoints = :all) where {D,Q,T}
    nsteps >= 0 || throw(ArgumentError("ステップ数は0以上にしてください: $nsteps"))
    N = Int(nsteps)
    schedule = checkpoint_schedule(checkpoints, N)
    ws = AdjointWorkspace(sim; vjp, collision, force, brinkman, wall_distance)
    _check_objective(obj, sim, ws.collision)
    _check_wall_distance(obj, ws.qw)
    _check_times(obj, time, N)
    return _adjoint_gradient(ws, sim, obj, N, time, _initial_state(sim, initial), schedule)
end

function _adjoint_gradient(ws::AdjointWorkspace{T,D}, sim::Simulation, obj, N::Int, time::Symbol,
                           f0::Array{T}, schedule = UniformCheckpoints(1)) where {T,D}
    lat, flags, op, F = ws.lattice, ws.flags, ws.collision, ws.force
    gα, gq = ws.brinkman_field, ws.wall_distance_field
    J = Ref(0.0)
    dF = Ref(zero(SVector{D,Float64}))
    step! = (fnew, f) -> _forward_step!(fnew, f, sim, op, F, ws.qw)
    ## 順方向: 状態が初めてできたときに目的関数を足す(計算し直した状態では足さない)
    onforward = function (n, f)
        a, o = _objective_at(obj, time, n, N)
        a == 0 || (J[] += a * _objective(o, f, flags, lat, F, op))
        return nothing
    end
    ## 逆方向: λ^N = a_N ∂j/∂f(f^N)、λ^n = Pᵀ C'ᵀ λ^{n+1} + a_n ∂j/∂f(f^n)
    onreverse = function (n, f)
        n < N && adjoint_step!(ws, f)
        a, o = _objective_at(obj, time, n, N)
        a == 0 && return nothing
        dF[] += _add_objective_gradient!(ws.λ, gα, o, f, flags, lat, F, op, a)
        _add_objective_wall_gradient!(gq, o, f, flags, lat, a)
        return nothing
    end
    tape = _reverse_sweep!(schedule, f0, N, step!, onforward, onreverse)
    ## 状態の配列 1 つの大きさ。`stored_states` は同時に持った状態の数(初期状態を含む)
    ## 終わったときには、テープが確保した配列はすべて `pool` に戻っている
    checkpointing = (; schedule, stored_states = tape.allocated + 1, state_bytes = sizeof(f0),
                     stored_bytes = Base.summarysize(tape.pool) + Base.summarysize(f0),
                     forward_steps = tape.steps, recomputed_steps = tape.steps - N)
    return (; value = J[], initial = ws.λ, _sensitivities(ws, dF[])..., checkpointing)
end

# 流体節点の連結成分。格子速度のリンクでつながる流体節点(領域の端は周期)に同じ番号を付ける。
# 固体節点は 0。分布はリンクに沿ってしか動かず、固体節点では跳ね返るので、質量は成分ごとに保存する。
function _fluid_components(flags::Array{UInt8,D}, lat::AbstractLattice{D,Q}) where {D,Q}
    c = velocities(lat)
    sz = size(flags)
    labels = zeros(Int, sz)
    ncomponents = 0
    stack = CartesianIndex{D}[]
    for I0 in CartesianIndices(flags)
        (flags[I0] == FLUID && labels[I0] == 0) || continue
        ncomponents += 1
        labels[I0] = ncomponents
        push!(stack, I0)
        while !isempty(stack)
            I = pop!(stack)
            for q in 2:Q
                J = upstream(I, c[q], sz)
                if flags[J] == FLUID && labels[J] == 0
                    labels[J] = ncomponents
                    push!(stack, J)
                end
            end
        end
    end
    return labels, ncomponents
end

# 質量が保存する連結成分だけを残す。密度を与える境界(`density_bc`)につながる成分は、境界から質量が
# 出入りするので番号を 0 にする(平均を引かない)。速度を与える境界にしかつながらない成分は、密度の
# 基準が決まらず(一様な密度を足しても定常状態)、しかも一様な `λ` は固有ベクトルにならないので、
# 平均を引く方法が使えない。その形は受け付けない。
function _closed_components(flags::Array{UInt8,D}, lat::AbstractLattice{D,Q}) where {D,Q}
    labels, ncomponents = _fluid_components(flags, lat)
    c = velocities(lat)
    sz = size(flags)
    isopen, haspressure = falses(ncomponents), falses(ncomponents)
    for I in CartesianIndices(flags)
        k = labels[I]
        k == 0 && continue
        for q in 2:Q
            t = flags[upstream(I, c[q], sz)]
            t == FLUID || t == SOLID || (isopen[k] = true)
            node_kind(t) == DENSITY_BC && (haspressure[k] = true)
        end
    end
    any(isopen .& .!haspressure) && throw(ArgumentError(
        "steady_adjoint は、速度を与える境界(velocity_bc)にしかつながらない流体の領域を扱えません" *
        "(密度の基準が決まらない)。密度を与える境界(density_bc)を置いてください"))
    for I in CartesianIndices(flags)
        k = labels[I]
        k != 0 && isopen[k] && (labels[I] = 0)
    end
    return labels, ncomponents
end

# 流体節点の連結成分ごとに、成分の平均を引く。
function _remove_mean!(λ::Array{T}, labels::Array{Int,D}, ncomponents::Int) where {T,D}
    Q = size(λ, D + 1)
    s, n = zeros(ncomponents), zeros(Int, ncomponents)
    for q in 1:Q, I in CartesianIndices(labels)
        k = labels[I]
        k == 0 && continue
        s[k] += Float64(λ[I, q])
        n[k] += 1
    end
    for q in 1:Q, I in CartesianIndices(labels)
        k = labels[I]
        k == 0 || (λ[I, q] -= T(s[k] / n[k]))
    end
    return λ
end

_maxabs(A) = maximum(abs, A; init = zero(eltype(A)))
_maxdiff(A, B) = mapreduce((a, b) -> abs(a - b), max, A, B; init = zero(eltype(A)))

"""
    steady_adjoint(sim, objective; tol = 1e-10, maxiter = 1_000_000, check = 10,
                   vjp = default_vjp(sim.collision), initial = nothing)

定常状態での目的関数 `J = j(f*)` の勾配を、随伴の固定点反復で求める。`sim` は定常状態
`f* = Φ(f*)` まで進めてあること(`sim` は書き換えない)。順方向の履歴は要らない。

    λ ← Pᵀ C'(P f*)ᵀ λ + ∂j/∂f

を繰り返し、`check` 回ごとに、1回の反復での `λ` の変化(最大ノルム)が `tol × max|λ|` 以下に
なったかを調べる。`initial` に前回の随伴変数(戻り値の `adjoint`)を渡すと、そこから反復を始める
(最適化の反復のように、少しずつ変わる問題を続けて解くときに反復が減る)。

反復の行列(順方向のヤコビアンの転置)には、減衰しない固有値が2種類ある。

- 固有値 1: 質量が保存するので、定常状態は全質量を固定してはじめて一意に決まる。固有ベクトルは
  流体節点で一様な `λ`。毎回 `λ` から流体節点での平均を引いてこの成分を除く。一様な `λ` は
  パラメータの感度に寄与しない(質量はパラメータによらず保存する)ので結果は変わらず、得られる
  勾配は「全質量を固定したときの定常状態」の勾配になる。流体が壁で分かれていれば、質量は
  連結成分ごとに保存するので、平均も連結成分ごとに引く。密度を与える境界(`density_bc`)につながる
  成分では、境界から質量が出入りしてこの固有値が無いので、平均を引かない。速度を与える境界にしか
  つながらない成分は、密度の基準が決まらないので扱えない(`ArgumentError`)。補間bounce-back
  (`shape`)の計算は質量を厳密には保存しないので、すべての流体が密度を与える境界につながっている
  必要がある(そうでなければ `ArgumentError`)。
- 固有値 -1: 節点の偶奇で符号を変えた運動量 `Σ (-1)^{i+n} ρu_x` は、streaming と halfway
  bounce-back で保存する(格子ボルツマン法の staggered invariant)。この成分は反復で符号を
  変えるだけで減衰しないので、`check` 回ごとに続けた2回の反復の平均を取って落とす
  (平均は固定点の値に一致する)。

壁の無い周期領域のように運動量も保存する場合は扱えない。順方向の計算も同じ固有値 -1 を持ち、
初期条件によっては2ステップ周期の成分が残る。その場合は `forward_residual` がゼロにならず、
固定点での勾配にはならない(静止状態から始めた計算では残らない)。

反復の収束の速さは順方向の定常状態への収束と同じ(反復の行列が順方向のヤコビアンの転置)。

戻り値は [`adjoint_gradient`](@ref) の `force`、`force_field`、`relaxation`、`relaxation_field`、
`viscosity`、`brinkman_field`、`wall_distance_field`、`value` に加えて(壁までの距離は `sim.qw` を使う。
差し替えるときは `sim.qw` を書き換えてから定常状態を求め直す)

- `adjoint`: 随伴変数 `λ`
- `iterations`、`converged`、`residual`: 反復回数、収束したか、最後の反復での相対変化
  (`maxiter` で打ち切ったときも、最後の反復で測り直す)
- `forward_residual`: `max|Φ(f*) - f*|`。定常状態からのずれで、勾配の誤差の目安になる
"""
function steady_adjoint(sim::Simulation{D,Q,T}, obj::AbstractObjective; tol::Real = 1e-10,
                        maxiter::Integer = 1_000_000, check::Integer = 10,
                        vjp::AbstractVJP = default_vjp(sim.collision), initial = nothing) where {D,Q,T}
    check >= 1 || throw(ArgumentError("check は1以上にしてください: $check"))
    ws = AdjointWorkspace(sim; vjp)
    _check_objective(obj, sim, ws.collision)
    _check_single_time(obj)
    _check_wall_distance(obj, ws.qw)
    if initial !== nothing
        size(initial) == size(ws.λ) || throw(ArgumentError(
            "initial の大きさ $(size(initial)) が (格子寸法..., Q) と一致しません"))
        copyto!(ws.λ, initial)
    end
    return _steady_adjoint(ws, sim, obj, Float64(tol), Int(maxiter), Int(check), _state(sim),
                           initial !== nothing)
end

function _steady_adjoint(ws::AdjointWorkspace{T,D}, sim::Simulation, obj, tol::Float64, maxiter::Int,
                         check::Int, f::Array{T}, warm::Bool) where {T,D}
    lat, flags, op, F = ws.lattice, ws.flags, ws.collision, ws.force
    forward_residual = Float64(_maxdiff(_forward_step!(zero(f), f, sim, op, F, ws.qw), f))
    g = zeros(T, size(f))
    dF = _add_objective_gradient!(g, ws.brinkman_field, obj, f, flags, lat, F, op, 1.0)
    ## 目的関数の逆透過率への陽な依存。反復のあとで感度に足す
    explicit = copy(ws.brinkman_field)
    labels, ncomponents = _closed_components(flags, lat)
    ## 補間bounce-backは質量を厳密には保存しないので、一様な λ を引く扱いが成り立たない
    ws.walls isa InterpolatedAdjoint && any(!=(0), labels) && throw(ArgumentError(
        "steady_adjoint は、補間bounce-back(shape)の計算では、密度を与える境界(density_bc)に" *
        "つながらない流体の領域を扱えません"))
    warm || (ws.λ .= g)
    _remove_mean!(ws.λ, labels, ncomponents)
    previous = copy(ws.λ)
    iterations, converged, residual = 0, false, Inf
    while iterations < maxiter && !converged
        ## 打ち切る直前の反復でも判定して、返す残差を最後の反復のものにする
        checking = (iterations + 1) % check == 0 || iterations + 1 == maxiter
        checking && copyto!(previous, ws.λ)
        adjoint_step!(ws, f)
        ws.λ .+= g
        _remove_mean!(ws.λ, labels, ncomponents)
        iterations += 1
        if checking
            ## 1回分の変化で判定する(2回周期の成分を見落とさない)
            residual = Float64(_maxdiff(ws.λ, previous)) / max(Float64(_maxabs(ws.λ)), floatmin(Float64))
            converged = residual <= tol
            ## 続けた2回の平均を取って、固有値 -1 の成分を落とす
            ws.λ .= (ws.λ .+ previous) ./ 2
        end
    end
    ## 収束した λ でパラメータの感度を取り直す(反復の途中で足し込んだ分は捨てる)
    fill!(ws.relaxation_field, zero(T))
    fill!(ws.force_field, zero(T))
    fill!(ws.brinkman_field, zero(T))
    fill!(ws.wall_distance_field, zero(T))
    _adjoint_collide!(ws, f)
    ws.walls isa InterpolatedAdjoint && _adjoint_wall_distance!(ws, f)
    _add_objective_wall_gradient!(ws.wall_distance_field, obj, f, flags, lat, 1.0)
    ws.brinkman_field .+= explicit
    isfinite(residual) || iterations == 0 || throw(ErrorException("随伴の反復が発散しました($iterations 反復)"))
    return (; value = _objective(obj, f, flags, lat, F, op), _sensitivities(ws, dF)..., adjoint = ws.λ,
            iterations, converged, residual, forward_residual)
end
