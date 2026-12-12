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
# 対象は CPU の `Array`、`TwoGrid`、静止壁と周期境界だけ。開境界、補間bounce-back、動く壁、
# `EsotericPull`、スポンジ層は扱わない。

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
    gradient_check(J, θ, g; direction = 乱数, steps = 10.0 .^ (-2:-1:-8))

スカラーの目的関数 `J(θ)` の勾配 `g`(随伴などで求めたもの)を、中心差分と比べる。

設計変数の数だけ差分を取るのは高くつくので、1つの方向 `d` についての方向微分 `g·d` と
`(J(θ + h d) - J(θ - h d)) / 2h` を比べる。刻み幅 `h` を振って誤差の表を作る: 打ち切り誤差は
`h²` で減り、丸め誤差は `1/h` で増えるので、正しい勾配なら誤差は途中で底を打つ。
`h` を小さくしても誤差が減らなければ、勾配が間違っている。

`θ` は実数の配列か実数。`direction` は `θ` と同じ形で、省略すると正規乱数の単位ベクトル。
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

function _random_direction(θ::AbstractArray{<:Real})
    d = randn(Float64, size(θ))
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
"""
relaxation_rates(op::BGK) = (op.ω,)
relaxation_rates(op::TRT) = (op.ωp, op.ωm)
relaxation_rates(op::RegularizedFamily) = (op.ω,)
relaxation_rates(op::CentralFamily) = (op.ω, op.ωb, op.ωh)

"""
    viscosity_gradient(op, g)

緩和率についての感度 `g`([`relaxation_rates`](@ref) の並び)を、動粘性係数 `ν` についての
感度に直す。`TRT` では magic parameter `Λ = (1/ωp - 1/2)(1/ωm - 1/2)` を固定して `ν` を動かす。
`CentralMoment` と `Cumulant` では `ωb` と `ωh` を固定する。
"""
viscosity_gradient(op::Union{BGK,RegularizedFamily,CentralFamily}, g) = -3 * op.ω^2 * g[1]
function viscosity_gradient(op::TRT, g)
    ## τp = 3ν + 1/2、τm = Λ / (3ν) + 1/2 なので dωp/dν = -3 ωp²、dωm/dν = ωm² (τm - 1/2) / ν
    dωm = op.ωm^2 * (1 / op.ωm - 1 // 2) / viscosity(op)
    return -3 * op.ωp^2 * g[1] + dωm * g[2]
end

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

"""
    collision_vjp(vjp, op, hl, lattice, F, λ) -> (λin, gω, gF)

節点ごとの衝突 `h′ = node_collide(op, hl, lattice, F)` のベクトル-ヤコビアン積。
衝突後の分布についての随伴 `λ`(`NTuple{Q}`)を受けて、次の3つを返す。

- `λin = (∂h′/∂hl)ᵀ λ`: 入ってくる分布についての随伴(`NTuple{Q}`)
- `gω = (∂h′/∂ω)ᵀ λ`: 緩和率についての感度([`relaxation_rates`](@ref) の並びのタプル)
- `gF = (∂h′/∂F)ᵀ λ`: 外力についての感度(`SVector{D}`)

巨視量(密度と速度)が `hl` と `F` に依存する分も含む。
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
# 随伴の1ステップ: 衝突の転置(節点ごと)と streaming の転置
# ---------------------------------------------------------------------------------------

@inline function accumulate!(g, I, v::NTuple{N}) where {N}
    ntuple(k -> (@inbounds g[I, k] += v[k]; nothing), Val(N))
    return nothing
end

"""
    adjoint_collide!(μ, gω, gF, λ, f, flags, lattice, op, F, vjp, I)

節点 `I` での衝突の転置。順方向と同じく `f`(衝突後の分布)から入ってくる分布を集め、そこでの
衝突のVJPを `λ[I, :]` に掛けて `μ[I, :]` に書く。緩和率と外力についての感度は `gω[I, :]` と
`gF[I, :]` に足し込む。固体節点では何も伝えない(順方向で固体節点の出力をゼロにしているため)。
"""
@inline function adjoint_collide!(μ, gω, gF, λ, f, flags, lat::AbstractLattice{D,Q}, op, F, vjp,
                                  I::CartesianIndex{D}) where {D,Q}
    fl = pull(f, flags, lat, I)
    λl = ntuple(q -> @inbounds(λ[I, q]), Val(Q))
    λin, dω, dF = collision_vjp(vjp, op, fl, lat, F, λl)
    fluid = @inbounds(flags[I]) == FLUID
    store!(μ, I, map(x -> ifelse(fluid, x, zero(x)), λin))
    accumulate!(gω, I, map(x -> ifelse(fluid, x, zero(x)), dω))
    accumulate!(gF, I, map(x -> ifelse(fluid, x, zero(x)), Tuple(dF)))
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

@kernel inbounds = true function adjoint_collide_kernel!(μ, gω, gF, @Const(λ), @Const(f),
                                                         @Const(flags), lat, op, F, vjp)
    I = @index(Global, Cartesian)
    adjoint_collide!(μ, gω, gF, λ, f, flags, lat, op, F, vjp, I)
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
function _adjoint_collide_host!(μ::Array{T}, gω::Array{T}, gF::Array{T}, λ::Array{T}, f::Array{T},
                                flags::Array{UInt8,D}, lat::AbstractLattice{D}, op, F::SVector{D,T},
                                vjp) where {T,D}
    Threads.@threads for k in axes(flags, D)
        for I in CartesianIndices(ntuple(d -> d == D ? (k:k) : axes(flags, d), Val(D)))
            adjoint_collide!(μ, gω, gF, λ, f, flags, lat, op, F, vjp, I)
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
[`LinearObjective`](@ref)(壁にかかる力は [`wall_force_objective`](@ref))。

節点ごとの和で書ける目的関数を足すには、節点の分布 `hl`(衝突後、重みを引いた形)について

    node_objective(obj, hl, lattice, F)            # 節点の寄与
    node_objective_gradient(obj, hl, lattice, F)   # (∂/∂hl, ∂/∂F) の組

を定義し、フィールド `region` を持たせる。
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
    LinearObjective(weights)

分布の1次式 `Σ weights[I, q] h[I, q]`(流体節点についての和)。`weights` は `(格子寸法..., Q)` の配列。
固体節点の重みは使わない(固体節点の分布は計算に現れない)。
"""
struct LinearObjective{A<:AbstractArray} <: AbstractObjective
    weights::A
end

"""
    wall_force_objective(sim, body, direction)

物体 `body` にかかる力([`wall_force`](@ref))の `direction` 成分を表す [`LinearObjective`](@ref)。
halfway bounce-backでは、壁へ向かう衝突後の分布がそのまま戻ってくるので、力は分布の1次式
`Σ 2 c_o h[I, o]`(物体へ向かうリンクについての和)になる。
"""
function wall_force_objective(sim::Simulation{D,Q,T}, body, direction::Integer) where {D,Q,T}
    _check_adjoint(sim)
    1 <= direction <= D || throw(ArgumentError("direction は 1 から $D の範囲で指定してください"))
    flags = sim.flags
    if body isa AbstractArray
        size(body) == size(flags) ||
            throw(ArgumentError("body の大きさ $(size(body)) が計算領域 $(size(flags)) と一致しません"))
    end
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

# 目的関数の値。和は倍精度で取る。
function _objective(obj::AbstractObjective, f::Array{T}, flags::Array{UInt8,D},
                    lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {T,D,Q}
    J = 0.0
    for I in CartesianIndices(flags)
        (flags[I] == FLUID && _inregion(obj.region, I)) || continue
        fl = ntuple(q -> @inbounds(f[I, q]), Val(Q))
        J += Float64(node_objective(obj, fl, lat, F))
    end
    return J
end

function _objective(obj::LinearObjective, f::Array{T}, flags::Array{UInt8,D},
                    lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {T,D,Q}
    J = 0.0
    for q in 1:Q, I in CartesianIndices(flags)
        flags[I] == FLUID || continue
        J += Float64(obj.weights[I, q]) * Float64(f[I, q])
    end
    return J
end

# `g` に `a ∂J/∂f` を足し、`a ∂J/∂F`(外力への陽な依存)を返す。
function _add_objective_gradient!(g::Array{T}, obj::AbstractObjective, f::Array{T},
                                  flags::Array{UInt8,D}, lat::AbstractLattice{D,Q}, F::SVector{D,T},
                                  a::Real) where {T,D,Q}
    dF = zero(SVector{D,Float64})
    for I in CartesianIndices(flags)
        (flags[I] == FLUID && _inregion(obj.region, I)) || continue
        fl = ntuple(q -> @inbounds(f[I, q]), Val(Q))
        df, dFI = node_objective_gradient(obj, fl, lat, F)
        for q in 1:Q
            g[I, q] += T(a) * df[q]
        end
        dF += a * SVector{D,Float64}(dFI)
    end
    return dF
end

function _add_objective_gradient!(g::Array{T}, obj::LinearObjective, f::Array{T},
                                  flags::Array{UInt8,D}, lat::AbstractLattice{D,Q}, F::SVector{D,T},
                                  a::Real) where {T,D,Q}
    for q in 1:Q, I in CartesianIndices(flags)
        flags[I] == FLUID || continue
        g[I, q] += T(a) * T(obj.weights[I, q])
    end
    return zero(SVector{D,Float64})
end

# ---------------------------------------------------------------------------------------
# 順方向の計算(sim を書き換えずに、自前の配列で進める)
# ---------------------------------------------------------------------------------------

function _check_adjoint(sim::Simulation)
    sim.streaming isa TwoGrid ||
        throw(ArgumentError("随伴は streaming = TwoGrid() の計算でだけ使えます"))
    isempty(sim.qw) || throw(ArgumentError("随伴は補間bounce-back(shape)に対応していません"))
    sim.open_boundaries && throw(ArgumentError("随伴は開境界(velocity_bc、density_bc)に対応していません"))
    sim.moving_walls && throw(ArgumentError("随伴は動く壁に対応していません"))
    sim.collision isa LocalViscosity && throw(ArgumentError("随伴はスポンジ層(sponge)に対応していません"))
    _check_adjoint_collision(sim.collision)
    sim.f isa Array || throw(ArgumentError("随伴は CPU の Array でだけ使えます(GPUは未対応)"))
    return nothing
end

# 乱流モデルでは、緩和率が分布(Smagorinsky)や隣の節点の速度(WALE)に依存する。WALE は節点の中で
# 閉じた VJP では表せず、Smagorinsky も随伴では検証していないので、どちらも受け付けない
_check_adjoint_collision(::AbstractCollision) = nothing
_check_adjoint_collision(::AbstractTurbulenceModel) =
    throw(ArgumentError("随伴は乱流モデル(Smagorinsky、WALE)に対応していません"))

function _check_vjp(vjp::AbstractVJP, op::AbstractCollision)
    vjp isa AnalyticVJP && !(op isa Union{BGK,TRT}) && throw(ArgumentError(
        "AnalyticVJP は BGK と TRT でだけ使えます。$(nameof(typeof(op))) には EnzymeVJP() を使ってください"))
    vjp isa EnzymeVJP && !_enzyme_loaded() && throw(ArgumentError(
        "EnzymeVJP を使うには Enzyme を読み込んでください(using Enzyme)"))
    return nothing
end

_check_objective(obj::AbstractObjective, sim::Simulation) = nothing
function _check_objective(obj::FlowRate, sim::Simulation{D}) where {D}
    1 <= obj.direction <= D || throw(ArgumentError("FlowRate の方向は 1 から $D の範囲で指定してください"))
    return nothing
end
function _check_objective(obj::LinearObjective, sim::Simulation{D,Q}) where {D,Q}
    size(obj.weights) == (size(sim.flags)..., Q) || throw(ArgumentError(
        "LinearObjective の weights の大きさ $(size(obj.weights)) が (格子寸法..., Q) と一致しません"))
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

function _parameters(sim::Simulation{D,Q,T}, collision, force) where {D,Q,T}
    collision isa LocalViscosity && throw(ArgumentError("随伴はスポンジ層(sponge)に対応していません"))
    _check_adjoint_collision(collision)
    ## 差し替えた衝突演算子も、構築時と同じく格子に合うかを調べる
    check_collision(collision, sim.lattice)
    length(force) == D || throw(ArgumentError("force の長さは格子の次元 $D と一致させてください"))
    return with_precision(T, collision), SVector{D,T}(force)
end

function _forward_step!(fnew::Array{T}, f::Array{T}, sim::Simulation, op, F) where {T}
    stream_collide_kernel!(sim.backend)(fnew, f, sim.flags, sim.ρ, sim.u, sim.lattice, op, F,
                                        StaticWalls(); ndrange = size(sim.flags))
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

"""
    objective_value(sim, objective)

現在の状態での目的関数の値。
"""
function objective_value(sim::Simulation, obj::AbstractObjective)
    _check_adjoint(sim)
    _check_objective(obj, sim)
    return _objective(obj, _state(sim), sim.flags, sim.lattice, sim.force)
end

"""
    forward_objective(sim, objective, nsteps; time = :final, initial = 現在の状態,
                      collision = sim.collision, force = sim.force)

`nsteps` ステップ進めたときの目的関数の値。`sim` は書き換えない(自前の配列で進める)。

`initial`(`(格子寸法..., Q)` の衝突後の分布)、`collision`、`force` を差し替えて評価できるので、
[`adjoint_gradient`](@ref) の勾配を差分で確かめるのに使う([`gradient_check`](@ref))。
`time` は [`adjoint_gradient`](@ref) と同じ。
"""
function forward_objective(sim::Simulation, obj::AbstractObjective, nsteps::Integer;
                           time::Symbol = :final, initial = nothing,
                           collision::AbstractCollision = sim.collision, force = sim.force)
    _check_adjoint(sim)
    _check_objective(obj, sim)
    nsteps >= 0 || throw(ArgumentError("ステップ数は0以上にしてください: $nsteps"))
    op, F = _parameters(sim, collision, force)
    return _forward_objective(sim, obj, Int(nsteps), time, _initial_state(sim, initial), op, F)
end

function _forward_objective(sim::Simulation, obj, nsteps::Int, time::Symbol, f::Array, op, F)
    fnew = similar(f)
    J = _time_weight(time, 0, nsteps) * _objective(obj, f, sim.flags, sim.lattice, F)
    for n in 1:nsteps
        _forward_step!(fnew, f, sim, op, F)
        f, fnew = fnew, f
        a = _time_weight(time, n, nsteps)
        a == 0 || (J += a * _objective(obj, f, sim.flags, sim.lattice, F))
    end
    return J
end

# ---------------------------------------------------------------------------------------
# 随伴sweep
# ---------------------------------------------------------------------------------------

"""
    AdjointWorkspace(sim; collision = sim.collision, force = sim.force,
                     vjp = default_vjp(collision))

随伴sweepの作業配列。

- `λ`: 随伴変数(`(格子寸法..., Q)`)
- `relaxation_field`: 節点ごとの緩和率についての感度の累積(`(格子寸法..., 緩和率の数)`)
- `force_field`: 節点ごとの外力についての感度の累積(`(格子寸法..., D)`)

[`adjoint_step!`](@ref) で1ステップずつ逆向きに進める。
"""
mutable struct AdjointWorkspace{T,D,L<:AbstractLattice{D},C<:AbstractCollision,V<:AbstractVJP,B,
                                A<:Array{T}}
    const lattice::L
    const collision::C
    const force::SVector{D,T}
    const vjp::V
    const backend::B
    const flags::Array{UInt8,D}
    λ::A
    ## streaming の転置の書き込み先。1ステップごとに `λ` と入れ替える
    λnext::A
    ## 衝突の転置を掛けたもの
    const μ::A
    const relaxation_field::A
    const force_field::A
end

function AdjointWorkspace(sim::Simulation{D,Q,T}; collision::AbstractCollision = sim.collision,
                          force = sim.force, vjp::AbstractVJP = default_vjp(collision)) where {D,Q,T}
    _check_adjoint(sim)
    op, F = _parameters(sim, collision, force)
    _check_vjp(vjp, op)
    sz = size(sim.flags)
    P = length(relaxation_rates(op))
    return AdjointWorkspace(sim.lattice, op, F, vjp, sim.backend, sim.flags, zeros(T, sz..., Q),
                            zeros(T, sz..., Q), zeros(T, sz..., Q), zeros(T, sz..., P),
                            zeros(T, sz..., D))
end

# 衝突の転置: `ws.λ` に掛けて `ws.μ` に書き、パラメータの感度を足し込む。
function _adjoint_collide!(ws::AdjointWorkspace{T}, f::Array{T}) where {T}
    if _in_kernel(ws.vjp)
        adjoint_collide_kernel!(ws.backend)(ws.μ, ws.relaxation_field, ws.force_field, ws.λ, f,
                                            ws.flags, ws.lattice, ws.collision, ws.force, ws.vjp;
                                            ndrange = size(ws.flags))
        KA.synchronize(ws.backend)
    else
        _adjoint_collide_host!(ws.μ, ws.relaxation_field, ws.force_field, ws.λ, f, ws.flags,
                               ws.lattice, ws.collision, ws.force, ws.vjp)
    end
    return nothing
end

"""
    adjoint_step!(ws, f)

随伴を1ステップ逆向きに進める: `λ ← Pᵀ C'(P f)ᵀ λ`。`f` は、順方向でそのステップの入力だった
状態(衝突後の分布、`(格子寸法..., Q)` 以上の大きさの `Array`)。緩和率と外力についての感度
`(∂C/∂θ)ᵀ λ` を `ws.relaxation_field` と `ws.force_field` に足し込む。

目的関数の寄与 `∂J/∂f` は含まないので、呼び出し側が `ws.λ` に足す。
"""
function adjoint_step!(ws::AdjointWorkspace{T}, f::Array{T}) where {T}
    all(size(f) .>= size(ws.λ)) ||
        throw(ArgumentError("f の大きさ $(size(f)) が随伴変数の大きさ $(size(ws.λ)) より小さい"))
    _adjoint_collide!(ws, f)
    adjoint_stream_kernel!(ws.backend)(ws.λnext, ws.μ, ws.flags, ws.lattice; ndrange = size(ws.flags))
    KA.synchronize(ws.backend)
    ws.λ, ws.λnext = ws.λnext, ws.λ
    return ws
end

_sum_components(A::Array{T}, ::Val{N}) where {T,N} =
    ntuple(k -> sum(Float64, selectdim(A, ndims(A), k); init = 0.0), Val(N))

# 感度をまとめて返す。`dF` は目的関数の外力への陽な依存。
function _sensitivities(ws::AdjointWorkspace{T,D}, dF::SVector{D,Float64}) where {T,D}
    relaxation = _sum_components(ws.relaxation_field, Val(length(relaxation_rates(ws.collision))))
    force = SVector{D,Float64}(_sum_components(ws.force_field, Val(D))) + dF
    return (; force, force_field = ws.force_field, relaxation, relaxation_field = ws.relaxation_field,
            viscosity = Float64(viscosity_gradient(ws.collision, relaxation)))
end

"""
    adjoint_gradient(sim, objective, nsteps; time = :final, vjp = default_vjp(collision),
                     initial = 現在の状態, collision = sim.collision, force = sim.force)

`sim` の現在の状態から `nsteps` ステップ進めたときの目的関数 `J` と、その勾配を離散随伴で求める。
`sim` は書き換えない。

`time = :final` なら `J = j(f^N)`、`:mean` なら `J = (1/N) Σ_{n=1}^N j(f^n)`(`j` は `objective`)。

戻り値は `NamedTuple`:

- `value`: `J`
- `initial`: 初期状態(衝突後の分布 `f^0`)についての勾配 `∂J/∂f^0`。形は `(格子寸法..., Q)`
- `force`: 一様な外力 `F` についての勾配(`SVector{D}`)
- `force_field`: 節点ごとに外力を変えたときの勾配(`(格子寸法..., D)`)。目的関数の外力への
  陽な依存(速度の定義に入る `F/2`)は含まない
- `relaxation`: 緩和率についての勾配([`relaxation_rates`](@ref) の並び)
- `relaxation_field`: 節点ごとに緩和率を変えたときの勾配(`(格子寸法..., 緩和率の数)`)
- `viscosity`: 動粘性係数 `ν` についての勾配([`viscosity_gradient`](@ref))

パラメータについての勾配は、初期状態 `f^0` を固定したときのもの(`Simulation` の構築は
外力と緩和率に応じて `f^0` を変えるが、その分は含まない)。

順方向の状態を全ステップ保存する(メモリは `(nsteps + 1) × 分布の配列`)。チェックポイントは未実装。
"""
function adjoint_gradient(sim::Simulation{D,Q,T}, obj::AbstractObjective, nsteps::Integer;
                          time::Symbol = :final, initial = nothing,
                          collision::AbstractCollision = sim.collision, force = sim.force,
                          vjp::AbstractVJP = default_vjp(collision)) where {D,Q,T}
    nsteps >= 0 || throw(ArgumentError("ステップ数は0以上にしてください: $nsteps"))
    ws = AdjointWorkspace(sim; vjp, collision, force)
    _check_objective(obj, sim)
    N = Int(nsteps)
    _time_weight(time, 0, N)
    return _adjoint_gradient(ws, sim, obj, N, time, _initial_state(sim, initial))
end

function _adjoint_gradient(ws::AdjointWorkspace{T,D}, sim::Simulation, obj, N::Int, time::Symbol,
                           f0::Array{T}) where {T,D}
    lat, flags, op, F = ws.lattice, ws.flags, ws.collision, ws.force
    ## 順方向: 状態 f^0 … f^N をすべて保存する
    states = Vector{typeof(f0)}(undef, N + 1)
    states[1] = f0
    J = 0.0
    for n in 1:N
        states[n+1] = _forward_step!(similar(f0), states[n], sim, op, F)
        a = _time_weight(time, n, N)
        a == 0 || (J += a * _objective(obj, states[n+1], flags, lat, F))
    end
    N == 0 && (J = _objective(obj, f0, flags, lat, F))
    ## 逆方向: λ^N = a_N ∂j/∂f(f^N)、λ^n = Pᵀ C'ᵀ λ^{n+1} + a_n ∂j/∂f(f^n)
    dF = _add_objective_gradient!(ws.λ, obj, states[N+1], flags, lat, F, N == 0 ? 1.0 : _time_weight(time, N, N))
    for n in N-1:-1:0
        adjoint_step!(ws, states[n+1])
        a = _time_weight(time, n, N)
        a == 0 || (dF += _add_objective_gradient!(ws.λ, obj, states[n+1], flags, lat, F, a))
    end
    return (; value = J, initial = ws.λ, _sensitivities(ws, dF)...)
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
                   vjp = default_vjp(sim.collision))

定常状態での目的関数 `J = j(f*)` の勾配を、随伴の固定点反復で求める。`sim` は定常状態
`f* = Φ(f*)` まで進めてあること(`sim` は書き換えない)。順方向の履歴は要らない。

    λ ← Pᵀ C'(P f*)ᵀ λ + ∂j/∂f

を繰り返し、`check` 回ごとに、1回の反復での `λ` の変化(最大ノルム)が `tol × max|λ|` 以下に
なったかを調べる。

反復の行列(順方向のヤコビアンの転置)には、減衰しない固有値が2種類ある。

- 固有値 1: 質量が保存するので、定常状態は全質量を固定してはじめて一意に決まる。固有ベクトルは
  流体節点で一様な `λ`。毎回 `λ` から流体節点での平均を引いてこの成分を除く。一様な `λ` は
  パラメータの感度に寄与しない(質量はパラメータによらず保存する)ので結果は変わらず、得られる
  勾配は「全質量を固定したときの定常状態」の勾配になる。流体が壁で分かれていれば、質量は
  連結成分ごとに保存するので、平均も連結成分ごとに引く。
- 固有値 -1: 節点の偶奇で符号を変えた運動量 `Σ (-1)^{i+n} ρu_x` は、streaming と halfway
  bounce-back で保存する(格子ボルツマン法の staggered invariant)。この成分は反復で符号を
  変えるだけで減衰しないので、`check` 回ごとに続けた2回の反復の平均を取って落とす
  (平均は固定点の値に一致する)。

壁の無い周期領域のように運動量も保存する場合は扱えない。順方向の計算も同じ固有値 -1 を持ち、
初期条件によっては2ステップ周期の成分が残る。その場合は `forward_residual` がゼロにならず、
固定点での勾配にはならない(静止状態から始めた計算では残らない)。

反復の収束の速さは順方向の定常状態への収束と同じ(反復の行列が順方向のヤコビアンの転置)。

戻り値は [`adjoint_gradient`](@ref) の `force`、`force_field`、`relaxation`、`relaxation_field`、
`viscosity`、`value` に加えて

- `adjoint`: 随伴変数 `λ`
- `iterations`、`converged`、`residual`: 反復回数、収束したか、最後の反復での相対変化
  (`maxiter` で打ち切ったときも、最後の反復で測り直す)
- `forward_residual`: `max|Φ(f*) - f*|`。定常状態からのずれで、勾配の誤差の目安になる
"""
function steady_adjoint(sim::Simulation{D,Q,T}, obj::AbstractObjective; tol::Real = 1e-10,
                        maxiter::Integer = 1_000_000, check::Integer = 10,
                        vjp::AbstractVJP = default_vjp(sim.collision)) where {D,Q,T}
    check >= 1 || throw(ArgumentError("check は1以上にしてください: $check"))
    ws = AdjointWorkspace(sim; vjp)
    _check_objective(obj, sim)
    return _steady_adjoint(ws, sim, obj, Float64(tol), Int(maxiter), Int(check), _state(sim))
end

function _steady_adjoint(ws::AdjointWorkspace{T,D}, sim::Simulation, obj, tol::Float64, maxiter::Int,
                         check::Int, f::Array{T}) where {T,D}
    lat, flags, op, F = ws.lattice, ws.flags, ws.collision, ws.force
    forward_residual = Float64(_maxdiff(_forward_step!(similar(f), f, sim, op, F), f))
    g = zeros(T, size(f))
    dF = _add_objective_gradient!(g, obj, f, flags, lat, F, 1.0)
    labels, ncomponents = _fluid_components(flags, lat)
    ws.λ .= g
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
    _adjoint_collide!(ws, f)
    return (; value = _objective(obj, f, flags, lat, F), _sensitivities(ws, dF)..., adjoint = ws.λ,
            iterations, converged, residual, forward_residual)
end
