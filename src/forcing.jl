# 空間に依存する体積力と、一様な線形摩擦(issue #54)。
#
# `Simulation(...; force = (i, j) -> (A sin(k y_j), 0), friction = γ)` で、節点ごとの力 `g(x)` と
# 摩擦 `-γ ρ u` を掛ける。強制 Kolmogorov 流れ(Kochkov et al., PNAS 118, e2101784118 (2021) の
# `f = sin(4y) x̂ - 0.1 u`)を、格子の単位でそのまま書くための拡張。
#
# 形は多孔度(porosity.jl の `Brinkman`)と同じく衝突演算子を包む形で、カーネルには手を入れていない。
# `local_collision(op, I)` がその節点の力と摩擦係数を持った `BodyForceNode` を返し、その `collide` が
# 速度と力を直してから中の演算子を呼ぶ。一様な外力 `F`(`sim.force`)はこれまでどおりカーネルに
# 渡るので、`force` が一様なタプルの計算は、生成されるコードも結果も変わらない。
#
# Guo forcing の速度は `ρu = m + F_tot/2`(`m = Σ c f` は入ってくる分布の運動量)。全体の力は
# `F_tot = F + g - γ ρ u` で、速度に1次で依存するので閉じた形に解ける:
#
#     ρu = (m + (F + g)/2) / (1 + γ/2)
#
# これは `Brinkman` と同じ式で、逆透過率 `α` を一様な `γ` に、一様な外力を `F + g` に置き換えた
# ものになる。そこで節点の衝突は `BrinkmanNode(op, γ)` に、速度に `g/(2ρ)` を足し、力に `g` を
# 足して渡す。`γ = 0` では `BrinkmanNode` は中の演算子とビット単位で同じ結果を返す(porosity.jl)。
#
# `Brinkman` を直接使わない理由: `Brinkman` は乱流モデルとの併用を受け付けない(WALE に速度の配列が
# 渡らないため)。Kolmogorov 流れの基準線には Smagorinsky が要るので、ここでは包む位置を
# いちばん外にして、Smagorinsky(節点の中で閉じている)を中に入れられるようにした。WALE は
# `before_step!` が外側の型で選ばれ、速度の補正も通らないので受け付けない。

"""
    BodyForce(op, g, γ)

衝突演算子 `op` と、節点ごとの体積力 `g`(形は `(格子寸法..., D)` の配列)、一様な線形摩擦の係数 `γ` の
組。`Simulation` の `force` に関数か配列を、または `friction` に正の数を渡すと、`sim.collision` がこの
型になる。節点にかかる力は `F + g(x) - γ ρ u`(`F` は一様な外力 `sim.force`)。
"""
struct BodyForce{C<:AbstractCollision,A,T<:AbstractFloat} <: AbstractCollision
    op::C
    g::A
    γ::T
end

"""
    BodyForceNode(op, g, γ)

節点1つ分の [`BodyForce`](@ref): 衝突演算子 `op`、その節点の力 `g`(`SVector`)、摩擦の係数 `γ`。isbits。
"""
struct BodyForceNode{C<:AbstractCollision,D,T<:AbstractFloat} <: AbstractCollision
    op::C
    g::SVector{D,T}
    γ::T
end

Adapt.adapt_structure(to, b::BodyForce) = BodyForce(Adapt.adapt(to, b.op), Adapt.adapt(to, b.g), b.γ)

viscosity(b::Union{BodyForce,BodyForceNode}) = viscosity(b.op)
shear_relaxation(b::Union{BodyForce,BodyForceNode}) = shear_relaxation(b.op)
base_collision(b::Union{BodyForce,BodyForceNode}) = base_collision(b.op)
has_sponge(b::BodyForce) = has_sponge(b.op)
turbulence_model(b::BodyForce) = turbulence_model(b.op)
initial_higher(b::BodyForceNode, lat::AbstractLattice{D,Q}, ρ::T, Π::NTuple{D,SVector{D,T}},
               u::SVector{D,T}) where {D,Q,T} = initial_higher(b.op, lat, ρ, Π, u)

@inline function local_collision(b::BodyForce{C,A,T}, I::CartesianIndex{D}) where {C,A,T,D}
    g = SVector{D,T}(ntuple(d -> @inbounds(b.g[I, d]), Val(D)))
    return BodyForceNode(local_collision(b.op, I), g, b.γ)
end

# 渡ってくる `u` は `(m + F/2)/ρ`(`moments`)。`g/(2ρ)` を足せば `(m + (F + g)/2)/ρ` になり、
# あとは一様な逆透過率 `γ` の多孔度と同じ(`BrinkmanNode` が `1/(1 + γ/2)` を掛け、`-γ ρ u` を足す)。
@inline function collide(b::BodyForceNode{C,D,T}, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                         lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {C,D,Q,T}
    return collide(BrinkmanNode(b.op, b.γ), fl, δρ, u + b.g / (2 * (1 + δρ)), lat, F + b.g)
end

@inline local_force(b::BodyForceNode, F, ρ, u) = local_force(BrinkmanNode(b.op, b.γ), F + b.g, ρ, u)

# Smagorinsky の渦粘性(`eddy_viscosity(sim)` が節点ごとに呼ぶ)。衝突と同じ速度と力で求める
@inline function eddy_viscosity(b::BodyForceNode{C,D,T}, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                                lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {C,D,Q,T}
    ρ = 1 + δρ
    v = (u + b.g / (2ρ)) / (1 + b.γ / 2)
    return eddy_viscosity(b.op, fl, δρ, v, lat, F + b.g - (b.γ * ρ) * v)
end

# `force` が一様な外力(長さ `D` のタプルやベクトル)か。そうでなければ、添字を受ける関数か
# `(格子寸法..., D)` の配列として扱う
_uniform_force(force, ::Val{D}) where {D} =
    force isa Union{Tuple,AbstractVector} && length(force) == D && all(x -> x isa Number, force)

# 節点ごとの力の配列を作る。固体節点ではゼロ
function _force_field(::Type{T}, force, flags::Array{UInt8,D}) where {T,D}
    sz = size(flags)
    g = zeros(T, sz..., D)
    if force isa AbstractArray
        size(force) == (sz..., D) || throw(ArgumentError(
            "force の配列の大きさ $(size(force)) が (dims..., $D) = $((sz..., D)) と一致しません"))
    end
    for I in CartesianIndices(sz)
        flags[I] == SOLID && continue
        v = force isa AbstractArray ? ntuple(d -> force[I, d], Val(D)) : force(Tuple(I)...)
        length(v) == D || throw(ArgumentError("force が節点 $(Tuple(I)) で長さ $D でない値 $v を返しました"))
        for d in 1:D
            x = T(v[d])
            isfinite(x) || throw(ArgumentError("force が節点 $(Tuple(I)) で有限でない値 $v を返しました"))
            g[I, d] = x
        end
    end
    return g
end

function _check_friction(γ)
    γ isa Real && isfinite(γ) && 0 <= γ < 2 ||
        throw(ArgumentError("friction(線形摩擦の係数 γ)は 0 ≤ γ < 2 の範囲で指定してください: $γ"))
    return nothing
end

function _to_backend(backend, b::BodyForce)
    g = KA.allocate(backend, eltype(b.g), size(b.g))
    copyto!(g, b.g)
    return BodyForce(_to_backend(backend, b.op), g, b.γ)
end

"""
    body_force(sim)

節点ごとの体積力 `g`(一様な外力 `sim.force` を除いた部分)をホストの `Array` で返す。形は
`(格子寸法..., D)`。`force` に関数や配列を渡していない計算ではゼロの配列。
"""
body_force(sim::Simulation{D,Q,T}) where {D,Q,T} =
    sim.collision isa BodyForce ? Array(sim.collision.g) : zeros(T, size(sim.flags)..., D)

# 速度の補正。`macroscopic!` のカーネルは `(m* - F/2)/ρ` を書く(`m*` は衝突後の運動量)。衝突後の
# 運動量は `m* = ρu + (F + g)/2 - γ ρ u / 2` なので、`g/(2ρ)` を引いて `1/(1 - γ/2)` を掛ける。
@inline function body_force_velocity!(u, ρ, flags, g, γ, ::Val{D}, I) where {D}
    if @inbounds(flags[I]) == FLUID
        s = 1 / (1 - γ / 2)
        r = @inbounds ρ[I]
        ntuple(d -> (@inbounds u[I, d] = (u[I, d] - g[I, d] / (2r)) * s; nothing), Val(D))
    end
    return nothing
end

@kernel inbounds = true function body_force_velocity_kernel!(u, @Const(ρ), @Const(flags), @Const(g), γ, dim)
    I = @index(Global, Cartesian)
    body_force_velocity!(u, ρ, flags, g, γ, dim, I)
end

function correct_macroscopic!(sim::Simulation{D}, b::BodyForce) where {D}
    body_force_velocity_kernel!(sim.backend)(sim.u, sim.ρ, sim.flags, b.g, b.γ, Val(D);
                                             ndrange = size(sim.flags))
    KA.synchronize(sim.backend)
    return nothing
end
