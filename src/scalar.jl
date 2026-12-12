# スカラー場(温度、濃度、phase field)の移流拡散。
#
# 流体の分布とは別の分布 `g_q` を持ち、与えられた速度場 `u` で
#
#     ∂φ/∂t + ∇·(φ u) = κ ∇²φ
#
# を解く。平衡分布は速度について線形:
#
#     g_q^eq = w_q φ (1 + c_q·u / c_s²)
#
# 流体の `Simulation` とは独立した型で、流体のカーネルには手を入れていない。配列の形、
# streaming(二格子pull)、固体節点でのhalfway bounce-backは流体と同じで、kernels.jl の
# `pull`、`store!` をそのまま使う。
#
# 分布は基準値を引いた形 `g_q - w_q φ₀` で持つ(流体の `h_q = f_q - w_q` と同じ考え方)。
# 基準値 `φ₀`(`reference`)のまわりの小さな変動を、単精度でも桁落ちなく扱える。

"""
    ScalarField(lattice, dims; κ, kwargs...)
    ScalarField(sim::Simulation; κ, kwargs...)

速度場に運ばれて拡散するスカラー場 `φ`(温度、濃度など)。移流拡散方程式
`∂φ/∂t + ∇·(φ u) = κ ∇²φ` を、流体とは別の分布で解く。

1つ目の形は、寸法 `dims` の領域と速度場を自分で持つ。2つ目の形は流体の計算 `sim` に
合わせて作る: 寸法、精度、バックエンドを `sim` に合わせ、固体節点は `sim` のものを共有し、
速度は進めるたびに `sim` から受け取る(`step!(field, sim)`)。

# キーワード引数
- `κ`: 格子単位の拡散係数(必須)
- `Λ = nothing`: 衝突の種類。`nothing` は単一緩和時間(BGK)。数を渡すと二緩和時間(TRT)で、
  その数がmagic parameterになる。拡散係数は反対称成分の緩和時間 `τ = κ / c_s² + 1/2` で決まり、
  TRTでは対称成分の緩和時間が `Λ = (τ_s - 1/2)(τ - 1/2)` から決まる。どちらも2次精度。
  純拡散と壁のある流れ(Taylor分散)ではTRT(`Λ = 1/6` から `1/4`)の誤差が小さく、壁のない
  一様流中の移流拡散ではBGKの誤差が小さかった(scripts/12_advection_diffusion.jl)
- `initial = 0`: 初期値。数か、配列か、添字 `(i, j[, k])` を受ける関数
- `reference = 0`: 基準値 `φ₀`。分布を `φ₀` からの偏差で持つ。`φ` が `φ₀` のまわりで
  小さく変動する計算(単精度)で桁落ちを防ぐ。結果は丸め誤差を除いて `φ₀` によらない
- `nonequilibrium = true`: 初期値の勾配(中心差分)から、拡散の流束にあたる分布の非平衡部分も
  与えるか。`false` では平衡分布だけで始める
- `lattice`(2つ目の形だけ): 既定は2次元で `D2Q5()`、3次元で `D3Q7()`

1つ目の形だけ:
- `T = Float32`: 計算の精度
- `backend = CPU()`: KernelAbstractionsのバックエンド
- `solid`: 固体節点。`Bool` の配列か、添字を受けて `Bool` を返す関数
- `velocity`: 速度場。長さ `D` のタプル(一様)、添字を受けて長さ `D` のタプルを返す関数、
  形 `(dims..., D)` の配列のいずれか。既定は静止

領域の端は周期的につながる。固体節点との間はhalfway bounce-backで、壁(固体節点と
流体節点の中間)を通る流束がゼロになる。したがって流体節点での `φ` の総和は保存する。

流体の計算と組むときの、流体側の境界の扱い:
- 開境界(`velocity_bc`、`density_bc`)の節点は、ただの流体節点として扱う。スカラーの流入・流出の
  境界条件はまだ無く、領域の端は周期的につながったままになる
- 補間bounce-back(`shape`)の壁距離は使わない。スカラーの壁は節点の中間にあり、流体の壁の
  位置と最大で半格子ずれる
- 動く壁は、動かない壁と同じに扱う(壁の速度による補正は無い)。壁に沿って動く壁なら流束ゼロの
  ままで正しい

格子は `D2Q5()`、`D3Q7()` のほか、流体用の `D2Q9()` なども使える。

平衡分布が速度について線形なので、流れの方向の拡散係数が `κ (1 - u²/c_s²)` になる
(`u = 0.1` で約3%小さい)。速度は格子単位で小さく保つ。

# 例
```julia
sim = Simulation(D2Q9(), (64, 32); collision = TRT(ν = 0.1), force = (1e-5, 0),
                 solid = (i, j) -> j == 1 || j == 32)
field = ScalarField(sim; κ = 0.05, initial = (i, j) -> i < 8 ? 1 : 0)
for _ in 1:1000
    step!(sim)           ## 流体を1ステップ
    step!(field, sim)    ## その速度場でスカラーを1ステップ
end
φ = scalar(field)
```
"""
mutable struct ScalarField{D,Q,T<:AbstractFloat,L<:AbstractLattice{D,Q},B,
                           AF<:AbstractArray{T},AG<:AbstractArray{UInt8,D},AR<:AbstractArray{T,D}}
    const lattice::L
    ## 方向反転に対して対称な成分と反対称な成分の緩和率。拡散係数は `ωa` が決める。
    ## BGKは `ωs == ωa`
    const ωs::T
    const ωa::T
    const reference::T
    const backend::B
    ## 衝突後の分布から `w_q φ₀` を引いたもの。形は (格子寸法..., Q)
    g::AF
    gtmp::AF
    const flags::AG
    const φ::AR
    ## 自分で持つ速度場。`Simulation` から作った場合は長さ0(速度は毎回 `sim` から受け取る)
    const u::AF
    nsteps::Int
end

# 緩和率の組 (ωs, ωa) を計算の精度 `T` で返す。丸めた後も緩和率が (0, 2) に入っていることを確かめる
# (単精度で `κ` が極端に小さいと ωa が 2 に丸まり、拡散係数がゼロになる)。
function _scalar_relaxation(::Type{T}, lattice::AbstractLattice, κ, Λ) where {T}
    κ isa Real && isfinite(κ) && κ > 0 ||
        throw(ArgumentError("拡散係数 κ は正の有限の数にしてください: $κ"))
    Λ === nothing || (Λ isa Real && isfinite(Λ) && Λ > 0) ||
        throw(ArgumentError("magic parameter Λ は正の有限の数か nothing にしてください: $Λ"))
    τa = float(κ) * inv_cs2(lattice, Float64) + 0.5
    ωa = T(1 / τa)
    ωs = Λ === nothing ? ωa : T(1 / (float(Λ) / (τa - 0.5) + 0.5))
    0 < ωa < 2 && 0 < ωs < 2 || throw(ArgumentError(
        "κ = $κ" * (Λ === nothing ? "" : "、Λ = $Λ") * " の緩和率が精度 $T で表せません"))
    return ωs, ωa
end

_default_scalar_lattice(::Val{2}) = D2Q5()
_default_scalar_lattice(::Val{3}) = D3Q7()

# 速度の指定(タプル、関数、配列)から節点 `I` の速度を取り出す。
_scalar_velocity(::Nothing, I::CartesianIndex{D}) where {D} = ntuple(_ -> 0, Val(D))
_scalar_velocity(v::Union{Tuple,SVector}, I::CartesianIndex) = v
_scalar_velocity(v::AbstractArray, I::CartesianIndex{D}) where {D} = ntuple(d -> v[I, d], Val(D))
_scalar_velocity(v, I::CartesianIndex) = v(Tuple(I)...)

function ScalarField(lattice::AbstractLattice{D,Q}, dims; κ, Λ = nothing,
                     T::Type{<:AbstractFloat} = Float32, backend = CPU(), solid = nothing,
                     velocity = nothing, initial = 0, reference = 0, nonequilibrium::Bool = true) where {D,Q}
    length(dims) == D || throw(ArgumentError("dims の長さは格子の次元 $D と一致させてください"))
    sz = ntuple(d -> Int(dims[d]), Val(D))
    solid isa AbstractArray && size(solid) != sz &&
        throw(ArgumentError("solid の大きさ $(size(solid)) が dims $sz と一致しません"))
    velocity isa AbstractArray && !(velocity isa SVector) && size(velocity) != (sz..., D) &&
        throw(ArgumentError("velocity の大きさ $(size(velocity)) が $((sz..., D)) と一致しません"))
    velocity isa Union{Tuple,SVector} && length(velocity) != D &&
        throw(ArgumentError("velocity の長さは格子の次元 $D と一致させてください"))
    all(>(0), sz) || throw(ArgumentError("dims は正の整数にしてください: $sz"))
    ωs, ωa = _scalar_relaxation(T, lattice, κ, Λ)

    flags = fill(FLUID, sz)
    u = zeros(T, sz..., D)
    for I in CartesianIndices(sz)
        if solid !== nothing && _at(solid, I)
            flags[I] = SOLID
        else
            v = SVector{D,T}(_scalar_velocity(velocity, I))
            all(isfinite, v) || throw(ArgumentError("速度が有限ではありません: 節点 $(Tuple(I))"))
            u[I, :] .= v
        end
    end
    g = _scalar_distribution(T, lattice, flags, u, initial, reference, ωa, nonequilibrium)
    return _scalarfield(lattice, ωs, ωa, T(reference), backend, g, flags, u, nothing)
end

function ScalarField(sim::Simulation{D,Q,T}; κ, Λ = nothing,
                     lattice::AbstractLattice = _default_scalar_lattice(Val(D)),
                     initial = 0, reference = 0, nonequilibrium::Bool = true) where {D,Q,T}
    spacedim(lattice) == D ||
        throw(ArgumentError("lattice の次元 $(spacedim(lattice)) が Simulation の次元 $D と一致しません"))
    ωs, ωa = _scalar_relaxation(T, lattice, κ, Λ)
    flags = Array(sim.flags)
    g = _scalar_distribution(T, lattice, flags, velocity(sim), initial, reference, ωa, nonequilibrium)
    uempty = Array{T}(undef, ntuple(_ -> 0, Val(D + 1)))
    return _scalarfield(lattice, ωs, ωa, T(reference), sim.backend, g, flags, uempty, sim.flags)
end

# 初期の分布(時刻0の衝突後の分布)。
#
# 平衡分布は衝突で変わらない。`nonequilibrium` なら、Chapman-Enskog展開の1次の非平衡部分
# `g¹_q = -τ w_q c_q·∇φ`(拡散の流束を担う)を衝突させたもの `(1 - ω) g¹_q = -(τ - 1) w_q c_q·∇φ`
# を足す。平衡分布だけで始めると、拡散の流束が立ち上がるまでの数ステップ分、広がりが
# `2τ(1 - τ) c_s²` だけずれる。勾配は中心差分で、領域の端は周期で折り返す。差分が固体節点に
# かかる方向はゼロとする。偏差 `φ - φ₀` は浮動小数で引いてから計算の精度に丸める。
function _scalar_distribution(::Type{T}, lattice::AbstractLattice{D,Q}, flags::Array{UInt8,D},
                              u::Array{T}, initial, reference, ωa, nonequilibrium::Bool) where {T,D,Q}
    reference isa Real && isfinite(T(reference)) ||
        throw(ArgumentError("reference は精度 $T で有限の数にしてください: $reference"))
    initial isa AbstractArray && size(initial) != size(flags) &&
        throw(ArgumentError("initial の大きさ $(size(initial)) が $(size(flags)) と一致しません"))
    sz = size(flags)
    c, w = velocities(lattice), weights(lattice, Float64)
    ## 固体節点の値は使わない。浮動小数に直してから引く(符号なし整数の引き算があふれないように)
    φ = [flags[I] == SOLID ? 0.0 : Float64(float(_at(initial, I)) - float(reference))
         for I in CartesianIndices(flags)]
    all(x -> isfinite(T(x)), φ) || throw(ArgumentError("初期値が精度 $T で有限ではありません"))
    g = zeros(T, sz..., Q)
    for I in CartesianIndices(flags)
        flags[I] == SOLID && continue
        geq = scalar_equilibrium(T(φ[I]), T(φ[I] + reference), node_velocity(u, I, T), lattice)
        ∇φ = SVector{D,Float64}(ntuple(Val(D)) do a
            @inline
            e = SVector{D,Int}(ntuple(d -> Int(d == a), Val(D)))
            Ip, Im = upstream(I, -e, sz), upstream(I, e, sz)
            nonequilibrium && flags[Ip] != SOLID && flags[Im] != SOLID ? (φ[Ip] - φ[Im]) / 2 : 0.0
        end)
        for q in 1:Q
            g[I, q] = geq[q] - T((1 / ωa - 1) * w[q] * sdot(c[q], ∇φ))
        end
    end
    return g
end

# 関数バリア: ここから先は型が確定している。`shared_flags` があれば、固体のフラグは
# 流体の計算のものをそのまま使う(バックエンド上の同じ配列)。
function _scalarfield(lattice::L, ωs::T, ωa::T, reference::T, backend::B, gh::Array{T},
                      flagsh::Array{UInt8,D}, uh::Array{T},
                      shared_flags) where {D,Q,T,L<:AbstractLattice{D,Q},B}
    g = KA.allocate(backend, T, size(gh))
    gtmp = KA.allocate(backend, T, size(gh))
    copyto!(g, gh)
    copyto!(gtmp, gh)
    flags = if shared_flags === nothing
        fl = KA.allocate(backend, UInt8, size(flagsh))
        copyto!(fl, flagsh)
        fl
    else
        shared_flags
    end
    φ = KA.allocate(backend, T, size(flagsh))
    fill!(φ, reference)
    u = KA.allocate(backend, T, size(uh))
    isempty(uh) || copyto!(u, uh)
    return ScalarField{D,Q,T,L,B,typeof(g),typeof(flags),typeof(φ)}(
        lattice, ωs, ωa, reference, backend, g, gtmp, flags, φ, u, 0)
end

Base.size(field::ScalarField) = size(field.flags)
Base.eltype(::ScalarField{D,Q,T}) where {D,Q,T} = T

function Base.show(io::IO, field::ScalarField{D,Q,T}) where {D,Q,T}
    print(io, "ScalarField(", nameof(typeof(field.lattice)), ", ", join(size(field), "×"), ", ", T,
          ", κ = ", diffusivity(field), ", ", field.ωs == field.ωa ? "BGK" : "TRT", ", ",
          nameof(typeof(field.backend)), ", ", field.nsteps, " steps)")
end

"""
    diffusivity(field)

格子単位の拡散係数 `κ = c_s² (τ - 1/2)`。
"""
diffusivity(field::ScalarField{D,Q,T}) where {D,Q,T} =
    (1 / field.ωa - T(1) / 2) / inv_cs2(field.lattice, T)

"""
    issolid(field::ScalarField)

固体節点を示す `Bool` 配列をホストの `Array` で返す。
"""
issolid(field::ScalarField) = Array(field.flags) .== SOLID

# D2Q5 と D3Q7 は流体には使えない(せん断応力を表せず、D3Q7 は音速も違う)。黙って誤った
# 計算が進まないよう、流体の計算の組み立てを断る。
Simulation(lattice::Union{D2Q5,D3Q7}, dims; kwargs...) = build_simulation(lattice, dims, nothing; kwargs...)
build_simulation(lattice::Union{D2Q5,D3Q7}, dims, owned; kwargs...) = throw(ArgumentError(
    "$(nameof(typeof(lattice))) はスカラーの移流拡散(ScalarField)用の格子で、流体の計算には使えません"))

# ---- 節点ごとの演算 ----

"""
    scalar_equilibrium(δφ, φ, u, lattice)

スカラーの平衡分布 `w_q φ (1 + c_q·u / c_s²)` から `w_q φ₀` を引いたもの。
`δφ = φ - φ₀` と `φ` の両方を渡す(引き算をここでやり直さない)。
"""
@inline function scalar_equilibrium(δφ::T, φ::T, u::SVector{D,T},
                                    lat::AbstractLattice{D,Q}) where {D,Q,T}
    c = velocities(lat)
    w = weights(lat, T)
    k = inv_cs2(lat, T)
    return ntuple(q -> w[q] * (δφ + φ * k * sdot(c[q], u)), Val(Q))
end

"""
    scalar_collide(gl, δφ, φ, u, lattice, ωs, ωa)

スカラーの分布の衝突。分布を方向反転に対して対称な成分と反対称な成分に分け、それぞれ
`ωs`、`ωa` で平衡へ緩和する(TRT。`ωs == ωa` でBGK)。平衡分布の対称成分は `w_q φ`、
反対称成分は `w_q φ c_q·u / c_s²`。`φ` は変えない。
"""
@inline function scalar_collide(gl::NTuple{Q,T}, δφ::T, φ::T, u::SVector{D,T},
                                lat::AbstractLattice{D,Q}, ωs::T, ωa::T) where {D,Q,T}
    c = velocities(lat)
    w = weights(lat, T)
    k = inv_cs2(lat, T)
    return ntuple(Val(Q)) do q
        @inline
        qb = opposite(q)
        ns = (gl[q] + gl[qb]) / 2 - w[q] * δφ
        na = (gl[q] - gl[qb]) / 2 - w[q] * (φ * k * sdot(c[q], u))
        gl[q] - ωs * ns - ωa * na
    end
end

# 節点 `I` の1ステップ(pullと衝突)。流体の `StaticWalls` と同じく全節点で無条件に計算し、
# 固体節点にはゼロを書く(固体節点の分布はどこからも読まれない)。固体でない節点は、流体の
# 開境界の節点も含めて、すべて同じ扱い。
@inline function scalar_stream_collide!(gnew, g, flags, u::AbstractArray{T}, lat::AbstractLattice{D,Q},
                                        ωs::T, ωa::T, φ₀::T, I::CartesianIndex{D}) where {D,Q,T}
    gl = pull(g, flags, lat, I)
    δφ = tuplesum(gl)
    go = scalar_collide(gl, δφ, φ₀ + δφ, node_velocity(u, I, T), lat, ωs, ωa)
    fluid = @inbounds(flags[I]) != SOLID
    store!(gnew, I, ntuple(q -> ifelse(fluid, go[q], zero(T)), Val(Q)))
    return nothing
end

# `φ` を書き出す。衝突は `φ` を変えないので、衝突後の分布の和がその時刻の `φ - φ₀` になる。
# 固体節点の分布はゼロなので、固体節点には `φ₀` が入る。
@inline function scalar_macroscopic!(φ, g, φ₀, ::AbstractLattice{D,Q}, I::CartesianIndex{D}) where {D,Q}
    @inbounds φ[I] = φ₀ + tuplesum(ntuple(q -> @inbounds(g[I, q]), Val(Q)))
    return nothing
end

@kernel inbounds = true function scalar_stream_collide_kernel!(gnew, @Const(g), @Const(flags),
                                                               @Const(u), lat, ωs, ωa, φ₀)
    I = @index(Global, Cartesian)
    scalar_stream_collide!(gnew, g, flags, u, lat, ωs, ωa, φ₀, I)
end

@kernel inbounds = true function scalar_macroscopic_kernel!(φ, @Const(g), φ₀, lat)
    I = @index(Global, Cartesian)
    scalar_macroscopic!(φ, g, φ₀, lat, I)
end

# ---- 時間発展 ----

_check_scalar_steps(n::Integer) =
    n >= 0 || throw(ArgumentError("ステップ数は0以上にしてください: $n"))

"""
    step!(field::ScalarField, n = 1)

自分の持つ速度場(構築時の `velocity`)で `n` ステップ進める。
"""
function step!(field::ScalarField, n::Integer = 1)
    isempty(field.u) && throw(ArgumentError(
        "Simulation から作った ScalarField は速度場を持ちません。step!(field, sim) で進めてください"))
    _check_scalar_steps(n)
    _scalar_step!(field, field.u, Int(n))
    return field
end

"""
    step!(field::ScalarField, u::AbstractArray, n = 1)

速度場 `u` で `n` ステップ進める。`u` は形 `(格子寸法..., D)` で、`field` の分布と同じ型の配列
(同じ精度、同じバックエンド。CPUなら `Array`)でなければならない。
"""
function step!(field::ScalarField{D,Q,T}, u::AbstractArray, n::Integer = 1) where {D,Q,T}
    ## カーネルは境界検査なしで読むので、型(添字の始点、精度、バックエンド)と大きさをここで確かめる
    u isa typeof(field.g) || throw(ArgumentError(
        "速度場の型 $(typeof(u)) が ScalarField の配列の型 $(typeof(field.g)) と一致しません"))
    size(u) == (size(field.flags)..., D) || throw(ArgumentError(
        "速度場の大きさ $(size(u)) が $((size(field.flags)..., D)) と一致しません"))
    _check_scalar_steps(n)
    _scalar_step!(field, u, Int(n))
    return field
end

"""
    step!(field::ScalarField, sim::Simulation, n = 1)

流体の計算 `sim` の現在の速度場で `n` ステップ進める。`sim` は進めない(速度場を
`macroscopic!(sim)` で更新するだけ)。流体と交互に呼べば一方向の連成になる:

```julia
step!(sim)           ## 時刻 n → n+1
step!(field, sim)    ## 時刻 n+1 の速度で、スカラーを n → n+1
```
"""
function step!(field::ScalarField, sim::Simulation, n::Integer = 1)
    size(field) == size(sim) || throw(ArgumentError(
        "ScalarField の大きさ $(size(field)) が Simulation の大きさ $(size(sim)) と一致しません"))
    ## Simulation から作ったものは、その Simulation(固体のフラグを共有している)とだけ組む
    isempty(field.u) && field.flags !== sim.flags && throw(ArgumentError(
        "この ScalarField は別の Simulation から作られています"))
    macroscopic!(sim)
    return step!(field, sim.u, n)
end

function _scalar_step!(field::ScalarField, u, n::Int)
    kernel! = scalar_stream_collide_kernel!(field.backend)
    nd = size(field.flags)
    for _ in 1:n
        kernel!(field.gtmp, field.g, field.flags, u, field.lattice, field.ωs, field.ωa,
                field.reference;
                ndrange = nd)
        field.g, field.gtmp = field.gtmp, field.g
    end
    KA.synchronize(field.backend)
    field.nsteps += n
    return nothing
end

"""
    macroscopic!(field::ScalarField)

スカラー場を計算して `field.φ` に書き込む。
"""
function macroscopic!(field::ScalarField)
    scalar_macroscopic_kernel!(field.backend)(field.φ, field.g, field.reference, field.lattice;
                                              ndrange = size(field.flags))
    KA.synchronize(field.backend)
    return field
end

"""
    scalar(field)

現在のスカラー場 `φ` をホストの `Array` で返す。固体節点には基準値 `reference` が入る。
"""
scalar(field::ScalarField) = Array(macroscopic!(field).φ)
