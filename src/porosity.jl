# Brinkman 多孔度モデル(issue #49): 節点ごとの逆透過率 `α(x)` による抵抗力。
#
# 流体に、速度に比例する抵抗力 `F = G - α ρ u` を掛ける(`G` は一様な外力)。`α = 0` はただの流体、
# `α` が大きい節点は流れを通しにくい多孔質で、固体の近似になる。トポロジー最適化では、設計変数から
# `α` を作って、固体と流体の配置を連続な量で表す(Borrvall & Petersson, Int. J. Numer. Meth. Fluids
# 41, 77 (2003))。
#
# Guo forcing の速度は `ρu = Σ c f + F/2` で、力が速度に依存するので陰的な式になるが、1次式なので
# 閉じた形に解ける。入ってくる分布の運動量を `m = Σ c f` とすると
#
#     ρu = (m + G/2) / (1 + α/2),      F = G - α ρ u
#
# 衝突は運動量を `F` だけ増やすので、衝突後の運動量は `m* = m + F`、つまり
#
#     m* - G/2 = (1 - α/2) ρu
#
# 1ステップで運動量(から `G/2` を引いたもの)が `(1 - α/2)/(1 + α/2)` 倍になる。`α = 2` で衝突後の
# `m* - G/2` がゼロになり、これがいちばん強い抵抗。そこでは衝突後の分布から速度が求まらない
# (`0/0`)。`α > 2` では衝突のたびに `m* - G/2` の符号が変わる。それで `0 ≤ α < 2` に限る。
# `α` が 2 に近いと、衝突後の分布から速度を求める割り算 `1/(1 - α/2)` の条件が悪くなる。
#
# `α = 0` では包まない計算と同じ値になる(`s = 1` を掛け、`0 × v` を引くだけ)。ただし符号つきの
# ゼロは別で、外力の成分が `-0.0` のとき `-0.0 - (-0.0) = +0.0` になる(値としては等しい)。
#
# 順方向の経路は、スポンジ層(sponge.jl の `LocalViscosity`)と同じく衝突演算子を包む形にした。
# カーネルは `collide(local_collision(op, I), hl, δρ, u, lattice, G)` を呼ぶので、`local_collision` が
# 節点の `α` を持った `BrinkmanNode` を返し、その `collide` が速度と力を直してから中の演算子を呼ぶ。
# カーネル(kernels.jl、esoteric.jl)は変えていない。多孔度を使わない計算では `local_collision` が
# 演算子をそのまま返すので、生成されるコードも結果も変わらない。
#
# 比べた別の形は、カーネルに節点ごとの力の配列を渡す形。力が速度に依存するので配列には `α` を
# 入れることになり、すべてのカーネル(壁の扱い4種類 × streaming 2種類)の引数と中身を変える
# 必要がある。包む形なら、壁の扱いにもstreamingの方式にもバックエンドにもよらずに動く。

"""
    Brinkman(op, α)

衝突演算子 `op` と、節点ごとの逆透過率 `α`(格子と同じ寸法の配列)の組。`Simulation` に `brinkman` を
指定すると、`sim.collision` がこの型になる。抵抗力は `F = -α ρ u`。
"""
struct Brinkman{C<:AbstractCollision,A} <: AbstractCollision
    op::C
    α::A
end

"""
    BrinkmanNode(op, α)

節点1つ分の [`Brinkman`](@ref): 衝突演算子 `op` と、その節点の逆透過率 `α`(数)。isbits で、
`collide`、`node_collide`、`collision_vjp` にそのまま渡せる。
"""
struct BrinkmanNode{C<:AbstractCollision,T<:AbstractFloat} <: AbstractCollision
    op::C
    α::T
end

# カーネルに渡すとき、中の配列をデバイス側の表現に直す
Adapt.adapt_structure(to, b::Brinkman) = Brinkman(Adapt.adapt(to, b.op), Adapt.adapt(to, b.α))

viscosity(b::Union{Brinkman,BrinkmanNode}) = viscosity(b.op)
shear_relaxation(b::Union{Brinkman,BrinkmanNode}) = shear_relaxation(b.op)
base_collision(b::Union{Brinkman,BrinkmanNode}) = base_collision(b.op)
initial_higher(b::BrinkmanNode, lat::AbstractLattice{D,Q}, ρ::T, Π::NTuple{D,SVector{D,T}},
               u::SVector{D,T}) where {D,Q,T} = initial_higher(b.op, lat, ρ, Π, u)

turbulence_model(b::Brinkman) = turbulence_model(b.op)

has_sponge(::AbstractCollision) = false
has_sponge(::LocalViscosity) = true
has_sponge(b::Brinkman) = has_sponge(b.op)

@inline local_collision(b::Brinkman, I) = BrinkmanNode(local_collision(b.op, I), @inbounds(b.α[I]))

# 節点の速度と力を直してから、中の演算子で衝突させる。渡ってくる `u` は `(m + G/2)/ρ`(`moments`)
# なので、`1/(1 + α/2)` を掛ければ抵抗力を含めた速度になる。開境界の節点では `u` は与えられた速度で、
# そこでは `α = 0`(構築時に確かめる)なので何も変わらない。`α = 0` なら `s = 1`、`F = G` が丸め誤差
# なしで成り立ち、結果は包まない演算子とビット単位で一致する。
@inline function collide(b::BrinkmanNode{C,T}, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                         lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {C,D,Q,T}
    s = 1 / (1 + b.α / 2)
    v = s * u
    return collide(b.op, fl, δρ, v, lat, F - (b.α * (1 + δρ)) * v)
end

# Smagorinsky eddy viscosity of a porous node (`eddy_viscosity(sim)` calls it per node): the same corrected
# velocity and force as `collide` above.
@inline function eddy_viscosity(b::BrinkmanNode{C,T}, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                                lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {C,D,Q,T}
    s = 1 / (1 + b.α / 2)
    v = s * u
    return eddy_viscosity(b.op, fl, δρ, v, lat, F - (b.α * (1 + δρ)) * v)
end

"""
    local_force(op, F, ρ, u)

節点の演算子 `op`(`local_collision(op, I)` の戻り値)、一様な外力 `F`、密度 `ρ`、速度 `u` から、
その節点にかかる力を返す。多孔度が無ければ `F` そのもの。初期の分布を組むときに使う。
"""
@inline local_force(::AbstractCollision, F, ρ, u) = F
@inline local_force(b::BrinkmanNode, F, ρ, u) = F - (b.α * ρ) * u

# 衝突後の分布から求めた `(m* - G/2)/ρ` を速度に直す倍率。
@inline brinkman_velocity_factor(α) = 1 / (1 - α / 2)

# `brinkman`(関数・配列・数)から、節点ごとの逆透過率の配列を作る。固体節点では使わないので 0 にする。
function _brinkman_field(::Type{T}, brinkman, flags::Array{UInt8,D}) where {T,D}
    brinkman === nothing && return nothing
    sz = size(flags)
    brinkman isa AbstractArray && size(brinkman) != sz &&
        throw(ArgumentError("brinkman の大きさ $(size(brinkman)) が dims $sz と一致しません"))
    α = zeros(T, sz)
    for I in CartesianIndices(sz)
        flags[I] == SOLID && continue
        a = _at(brinkman, I)
        a = a === nothing ? zero(T) : T(a)
        _check_inverse_permeability(a, flags[I], I)
        α[I] = a
    end
    return α
end

function _check_inverse_permeability(a::Real, t::UInt8, I)
    isfinite(a) && 0 <= a < 2 || throw(ArgumentError(
        "brinkman(逆透過率 α)は 0 ≤ α < 2 の範囲で指定してください: 節点 $(Tuple(I)) で $a"))
    t == FLUID || t == SOLID || iszero(a) || throw(ArgumentError(
        "開境界の節点 $(Tuple(I)) では brinkman(逆透過率 α)を 0 にしてください"))
    return nothing
end

function _to_backend(backend, b::Brinkman)
    α = KA.allocate(backend, eltype(b.α), size(b.α))
    copyto!(α, b.α)
    return Brinkman(_to_backend(backend, b.op), α)
end

"""
    inverse_permeability(sim)

節点ごとの逆透過率 `α` をホストの `Array` で返す。`brinkman` を指定していない計算ではゼロの配列。
"""
inverse_permeability(sim::Simulation{D,Q,T}) where {D,Q,T} =
    sim.collision isa Brinkman ? Array(sim.collision.α) : zeros(T, size(sim.flags))

"""
    set_inverse_permeability!(sim, α)

節点ごとの逆透過率を入れ直す。`α` は構築時の `brinkman` と同じく、数、格子と同じ寸法の配列、
添字を受ける関数のどれか。`Simulation` を `brinkman` つきで作ってあること(はじめは流体だけなら
`brinkman = 0`)。分布は変えないので、最適化の反復で前の流れ場から計算を続けられる。
"""
function set_inverse_permeability!(sim::Simulation{D,Q,T}, brinkman) where {D,Q,T}
    sim.collision isa Brinkman || throw(ArgumentError(
        "set_inverse_permeability! は brinkman を指定して作った Simulation でだけ使えます"))
    brinkman === nothing && throw(ArgumentError("逆透過率 α を指定してください"))
    copyto!(sim.collision.α, _brinkman_field(T, brinkman, Array(sim.flags)))
    return sim
end

# 多孔質の節点の速度の補正。`macroscopic!` のカーネルは `(m* - G/2)/ρ` を書くので、
# `1/(1 - α/2)` を掛けて直す。流体節点だけ(開境界の節点では α = 0)。
@inline function brinkman_velocity!(u, flags, α, ::Val{D}, I) where {D}
    if @inbounds(flags[I]) == FLUID
        s = brinkman_velocity_factor(@inbounds(α[I]))
        ntuple(d -> (@inbounds u[I, d] *= s; nothing), Val(D))
    end
    return nothing
end

@kernel inbounds = true function brinkman_velocity_kernel!(u, @Const(flags), @Const(α), dim)
    I = @index(Global, Cartesian)
    brinkman_velocity!(u, flags, α, dim, I)
end

function correct_macroscopic!(sim::Simulation{D}, b::Brinkman) where {D}
    brinkman_velocity_kernel!(sim.backend)(sim.u, sim.flags, b.α, Val(D); ndrange = size(sim.flags))
    KA.synchronize(sim.backend)
    return nothing
end
