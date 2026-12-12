# スポンジ層: 節点ごとに粘性を変える。
#
# 衝突演算子を、節点ごとの粘性の倍率の配列と一緒に包む(`LocalViscosity`)。カーネルは衝突の直前に
# `local_collision(op, I)` で「その節点の演算子」を取り出す。ふつうの演算子では何もせずそのまま返るので、
# スポンジを使わない計算のコードは変わらない。`collide` の呼び出し口も変わらない。
#
# 衝突演算子の側に要るのは `scale_viscosity(op, s)`(粘性を `s` 倍にした演算子を返す)だけ。

"""
    scale_viscosity(op, s)

動粘性係数を `s` 倍にした衝突演算子を返す。`s = 1` なら元と同じ。スポンジ層(`Simulation` の
`sponge`)で節点ごとに呼ばれるので、isbitsの値を返す分岐のない関数にする。

衝突演算子を追加するときは、これを定義すればスポンジ層に対応する(定義しなければ、その演算子で
`sponge` を指定するとエラーになる)。
"""
function scale_viscosity end

# 緩和時間 τ = 1/ω について τ - 1/2 を s 倍にする: ω' = 2ω / (ω + s (2 - ω))
@inline scaled_rate(ω::T, s::T) where {T} = 2 * ω / (ω + s * (2 - ω))

@inline scale_viscosity(op::BGK{T}, s::T) where {T} = BGK{T}(scaled_rate(op.ω, s))
# magic parameter Λ = (τ⁺ - 1/2)(τ⁻ - 1/2) を保つ: τ⁻ - 1/2 は 1/s 倍になる
@inline scale_viscosity(op::TRT{T}, s::T) where {T} =
    TRT{T}(scaled_rate(op.ωp, s), scaled_rate(op.ωm, 1 / s))
@inline scale_viscosity(op::Regularized{T}, s::T) where {T} = Regularized{T}(scaled_rate(op.ω, s))
@inline scale_viscosity(op::RecursiveRegularized{T}, s::T) where {T} =
    RecursiveRegularized{T}(scaled_rate(op.ω, s))
# せん断の緩和率だけを変え、体積粘性(`ωb`)と高次のモーメント(`ωh`)の緩和率は保つ。
# この2つの演算子では開境界の安定限界を測っていないので、`open_boundary_limits` は定義して
# いない(構築時の警告は出ない)。
@inline scale_viscosity(op::CentralMoment{T}, s::T) where {T} =
    CentralMoment{T}(scaled_rate(op.ω, s), op.ωb, op.ωh)
@inline scale_viscosity(op::Cumulant{T}, s::T) where {T} = Cumulant{T}(scaled_rate(op.ω, s), op.ωb, op.ωh)

"""
    LocalViscosity(op, scale)

衝突演算子 `op` と、節点ごとの粘性の倍率 `scale`(格子と同じ寸法の配列)の組。
`Simulation` に `sponge` を指定すると、`sim.collision` がこの型になる。
"""
struct LocalViscosity{C<:AbstractCollision,A} <: AbstractCollision
    op::C
    scale::A
end

# カーネルに渡すとき、中の配列をデバイス側の表現に直す
Adapt.adapt_structure(to, lv::LocalViscosity) = LocalViscosity(lv.op, Adapt.adapt(to, lv.scale))

viscosity(lv::LocalViscosity) = viscosity(lv.op)
shear_relaxation(lv::LocalViscosity) = shear_relaxation(lv.op)
base_collision(op::AbstractCollision) = op
base_collision(lv::LocalViscosity) = lv.op

"""
    local_collision(op, I)

節点 `I` で使う衝突演算子。スポンジ層が無ければ `op` そのもの。
"""
@inline local_collision(op::AbstractCollision, I) = op
@inline local_collision(lv::LocalViscosity, I) = scale_viscosity(lv.op, @inbounds(lv.scale[I]))

"""
    sponge_layer(n, width, factor; axis = 1, power = 2)

`Simulation` の `sponge` に渡す関数を作る。軸 `axis` の上端(添字 `n`)の手前 `width` 節点で、粘性の
倍率を 1 から `factor` まで `power` 乗の曲線で上げる(添字 `n - width` 以下では 1、`n` で `factor`)。

```julia
Simulation(D2Q9(), (nx, ny); collision = TRT(ν = ν), sponge = sponge_layer(nx, 20, 5), ...)
```
"""
function sponge_layer(n::Integer, width::Integer, factor::Real; axis::Integer = 1, power::Real = 2)
    width >= 1 || throw(ArgumentError("width は1以上にしてください: $width"))
    factor > 0 || throw(ArgumentError("factor は正にしてください: $factor"))
    isfinite(power) && power > 0 || throw(ArgumentError("power は正の有限の値にしてください: $power"))
    return (I...) -> 1 + (factor - 1) * clamp((I[axis] - (n - width)) / width, 0, 1)^power
end

# `sponge`(関数・配列・数)から、節点ごとの倍率の配列を作る。すべて1なら `nothing`。
function _viscosity_scale(::Type{T}, sponge, sz::NTuple{D,Int}) where {T,D}
    sponge === nothing && return nothing
    sponge isa AbstractArray && size(sponge) != sz &&
        throw(ArgumentError("sponge の大きさ $(size(sponge)) が dims $sz と一致しません"))
    scale = Array{T}(undef, sz)
    for I in CartesianIndices(sz)
        s = _at(sponge, I)
        s = s === nothing ? one(T) : T(s)
        isfinite(s) && s > 0 ||
            throw(ArgumentError("sponge(粘性の倍率)は正の有限の値にしてください: 節点 $(Tuple(I)) で $s"))
        scale[I] = s
    end
    return all(isone, scale) && !_keep_unit_scale(sponge) ? nothing : scale
end

# 倍率がすべて 1 でも配列を残すか。分割した計算(distributed.jl)の印だけが `true` を返す。
_keep_unit_scale(sponge) = false
