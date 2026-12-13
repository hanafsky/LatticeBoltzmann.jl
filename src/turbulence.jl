# 乱流モデル(渦粘性モデル): Smagorinsky と WALE。
#
# どちらも衝突演算子を包む型で、節点ごとに渦粘性 `ν_t` を求め、粘性を `ν + ν_t` にした演算子で
# 衝突させる。包まれる演算子に要るのは `scale_viscosity`(スポンジ層と同じ)と `shear_relaxation`
# だけなので、BGK・TRT・regularized 系・central-moment・cumulant のどれとも組み合わせられる。
#
# - `Smagorinsky`: ひずみ速度を、その節点の非平衡応力から求める(Hou et al. 1996)。隣の節点を
#   読まず、`collide` の中で閉じている。カーネルにも `Simulation` にも手を入れていない。
# - `WALE`: 速度勾配の全成分(回転を含む)が要る。非平衡応力から分かるのは対称な部分だけなので、
#   速度の配列 `sim.u` を隣の節点と差分する。`step!` が毎ステップ、衝突の前に `sim.u` を
#   更新する(`before_step!`)。カーネルは `local_collision(op, I)` で「その節点の演算子」を
#   取り出すので、スポンジ層と同じ口に乗る。
#
# 実装は公開論文の式による:
# - S. Hou, J. Sterling, S. Chen, G. D. Doolen, "A lattice Boltzmann subgrid model for high Reynolds
#   number flows", Fields Inst. Commun. 6, 151 (1996)
# - J. Smagorinsky, Mon. Weather Rev. 91, 99 (1963)
# - F. Nicoud, F. Ducros, "Subgrid-scale stress modelling based on the square of the velocity
#   gradient tensor", Flow Turbul. Combust. 62, 183 (1999)

"""
    AbstractTurbulenceModel <: AbstractCollision

衝突演算子を包んで、節点ごとの渦粘性を足す型([`Smagorinsky`](@ref)、[`WALE`](@ref))。
"""
abstract type AbstractTurbulenceModel <: AbstractCollision end

function _check_turbulence_arguments(op::AbstractCollision, C)
    op isa AbstractTurbulenceModel && throw(ArgumentError("乱流モデルは重ねられません"))
    op isa LocalViscosity &&
        throw(ArgumentError("スポンジ層は Simulation の sponge で指定してください(乱流モデルと併用できます)"))
    applicable(shear_relaxation, op) && applicable(scale_viscosity, op, shear_relaxation(op)) ||
        throw(ArgumentError("衝突演算子 $(nameof(typeof(op))) は乱流モデルに対応していません" *
                            "(scale_viscosity と shear_relaxation が要ります)"))
    0 < shear_relaxation(op) < 2 ||
        throw(ArgumentError("乱流モデルには正の動粘性係数(緩和時間 τ > 1/2)が要ります"))
    C isa Real && isfinite(C) && C >= 0 ||
        throw(ArgumentError("モデル定数 C は0以上の有限の値にしてください: $C"))
    return nothing
end

# ---------------------------------------------------------------------------------------
# Smagorinsky
# ---------------------------------------------------------------------------------------

"""
    Smagorinsky(op; C = 0.1)

衝突演算子 `op` に Smagorinsky の渦粘性 `ν_t = (C Δ)² |S|` を足す(`Δ = 1` は格子幅、
`|S| = √(2 S:S)` はひずみ速度の大きさ)。

```julia
Simulation(D3Q19(), dims; collision = Smagorinsky(TRT(ν = 1e-4); C = 0.1), ...)
```

ひずみ速度は、その節点の非平衡応力 `Π` から求める(Hou et al. 1996)。Chapman-Enskog 展開の1次で
`Π = -(2/3) ρ τ S`(`τ` は渦粘性を含む実効的な緩和時間)なので、`τ = τ₀ + 3 ν_t` と合わせると `τ` の
2次方程式になり、閉じた式で解ける:

    τ = (τ₀ + √(τ₀² + 18 C² Q / ρ)) / 2,   Q = √(2 Π′:Π′)

`Π′` は `Π` からトレースを除いたもの(体積粘性の緩和率によらないようにするため)。隣の節点を
読まないので、どの streaming・どのバックエンドでも、スポンジ層・外力・開境界・補間bounce-backと
併用できる。`op` は `BGK`、`TRT`、`Regularized`、`RecursiveRegularized`、`CentralMoment`、`Cumulant`。
変えるのはせん断の緩和率だけで、`TRT` の magic parameter や、`CentralMoment`・`Cumulant` の `ωb`、`ωh` は保つ。

定数の目安: 一様等方性乱流の理論値(Lilly)は約 0.17。せん断のある流れ(流路、後流)では散逸が
大きすぎるので 0.1 前後がよく使われる。`C = 0` なら `op` と同じ結果になる。

使いどころと限界:

- 格子で解像できない高 Reynolds 数の流れを、発散させずに走らせる。渦粘性は格子幅程度の渦を
  減衰させるので、解像できている流れ(層流を含む)でも粘性が上がる。層流のせん断流でも
  `ν_t = C² |∂u/∂y|` がゼロにならない(壁の近くで減衰させる補正は入れていない)。
  壁の近くや遷移の途中で渦粘性がゼロになってほしい場合は [`WALE`](@ref) を使う。
- `viscosity(sim.collision)` が返すのは分子粘性(`op` の粘性)。節点ごとの渦粘性は
  [`eddy_viscosity`](@ref) で取り出せる。
- 初期分布の非平衡部分は分子粘性だけで作る。
"""
struct Smagorinsky{C<:AbstractCollision,T<:AbstractFloat} <: AbstractTurbulenceModel
    op::C
    constant::T
end
function Smagorinsky(op::AbstractCollision; C = 0.1)
    _check_turbulence_arguments(op, C)
    return Smagorinsky(op, float(C))
end

"""
    stress_norm(Π)

非平衡応力 `Π` からトレースを除いた部分 `Π′` の大きさ `√(2 Π′:Π′)`。
`Π′ = -(2/3) ρ τ S′` なので、ひずみ速度の大きさは `|S| = √(2 S′:S′) = 3 stress_norm(Π) / (2 ρ τ)`。
"""
@inline function stress_norm(Π::Tuple{SVector{D,T},Vararg{SVector{D,T}}}) where {D,T}
    ## 引数の型を `NTuple{D,SVector{D,T}}` と書くと、空のタプルで `T` が決まらない(moments.jl と同じ)
    tr = sum(ntuple(a -> Π[a][a], Val(D)))
    sq = sum(ntuple(a -> sum(abs2, Π[a]), Val(D)))
    s = 2 * (sq - tr * tr / D)
    ## ひずみがゼロの節点で、自動微分(随伴の EnzymeVJP)が √ の導関数 ∞ に 0 を掛けて NaN を作らない
    ## ように、0 以下の値は √ に渡さない。値は `sqrt(max(s, 0))` と同じ(`s` が NaN なら NaN のまま)
    nonpositive = s <= zero(T)
    return ifelse(nonpositive, zero(T), sqrt(ifelse(nonpositive, one(T), s)))
end

"""
    smagorinsky_time(ω, C, Q, ρ)

Smagorinsky の渦粘性による緩和時間の増分 `τ_t = 3 ν_t`。`ω = 1/τ₀` は元のせん断の緩和率、
`Q = stress_norm(Π)`。`τ = τ₀ + τ_t` が `τ = τ₀ + 9 C² Q / (2 ρ τ)` を満たす。

`(√(τ₀² + x) - τ₀) / 2` をそのまま計算すると、`x` が小さいとき単精度で桁落ちするので、
`x / (2 (τ₀ + √(τ₀² + x)))` の形にしてある。
"""
@inline function smagorinsky_time(ω::T, C::T, Q::T, ρ::T) where {T}
    τ0 = 1 / ω
    x = 18 * C * C * Q / ρ
    return x / (2 * (τ0 + sqrt(τ0 * τ0 + x)))
end

# 緩和時間の増分 `τt = 3 ν_t` を、粘性の倍率 `1 + ν_t / ν` に直す(`ν = (1/ω - 1/2) / 3`)
@inline viscosity_scale(ω::T, τt::T) where {T} = 1 + 2 * ω * τt / (2 - ω)

"""
    eddy_viscosity(model, hl, δρ, u, lattice, F)

節点の分布 `hl`(衝突の前)から、Smagorinsky の渦粘性 `ν_t` を求める。
"""
@inline function eddy_viscosity(sm::Smagorinsky{C,T}, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                                lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {C,D,Q,T}
    Π = nonequilibrium_stress(fl, δρ, u, lat, F)
    return smagorinsky_time(shear_relaxation(sm.op), sm.constant, stress_norm(Π), 1 + δρ) / 3
end

@inline function collide(sm::Smagorinsky{C,T}, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                         lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {C,D,Q,T}
    ω = shear_relaxation(sm.op)
    s = viscosity_scale(ω, 3 * eddy_viscosity(sm, fl, δρ, u, lat, F))
    return collide(scale_viscosity(sm.op, s), fl, δρ, u, lat, F)
end

with_precision(::Type{T}, sm::Smagorinsky) where {T} = Smagorinsky(with_precision(T, sm.op), T(sm.constant))
# スポンジ層は分子粘性を変える。渦粘性はその上に足される
@inline scale_viscosity(sm::Smagorinsky{C,T}, s::T) where {C,T} =
    Smagorinsky(scale_viscosity(sm.op, s), sm.constant)

# ---------------------------------------------------------------------------------------
# WALE
# ---------------------------------------------------------------------------------------

"""
    WALE(op; C = 0.325)

衝突演算子 `op` に WALE(wall-adapting local eddy-viscosity、Nicoud & Ducros 1999)の渦粘性を足す:

    ν_t = (C Δ)² (Sᵈ:Sᵈ)^(3/2) / ((S:S)^(5/2) + (Sᵈ:Sᵈ)^(5/4))

`g = ∇u` を速度勾配、`S` をその対称部分として、`Sᵈ` は `g²` の対称部分からトレースの 1/3 を
引いたもの(2次元でも 1/3。2次元の流れを、3次元で一様な流れとみなす)。`Sᵈ:Sᵈ` は純粋なせん断
(`g² = 0`)でゼロになるので、**層流のせん断流では渦粘性がゼロ**になり、壁の近くでは壁からの
距離の3乗で減る(減衰関数が要らない)。回転が支配的な所(渦の中心)では効く: 剛体回転 `Ω` で
`ν_t = (2/3)^(1/4) C² |Ω|`。

```julia
Simulation(D3Q19(), dims; collision = WALE(TRT(ν = 1e-4)), ...)
```

速度勾配は、速度の配列を隣の節点と差分して求める(2次の中心差分。領域の端は周期)。`step!` が
毎ステップ、衝突の前に速度を計算し直すので(`macroscopic!` と同じカーネルを1回余分に走らせる)、
[`Smagorinsky`](@ref) より遅い(benchmark/README.md)。差分に使う速度は1ステップ前の衝突後のもの。

- 壁(固体節点)にかかる差分は、壁が節点の中間(半格子の位置)にあり、そこで流速が壁の速度に
  等しいとして、不等間隔の3点の式にする。補間bounce-back(`shape`)でも壁は半格子の位置として
  扱う(壁までの距離 `qw` は使っていない)。
- 開境界の節点では渦粘性をゼロにする(外側に差分を取る相手がいない)。
- `TwoGrid` と `EsotericPull`、CPU と GPU のどちらでも使える。スポンジ層・外力・開境界・
  補間bounce-back・動く壁と併用できる。

定数の目安: Nicoud & Ducros は一様等方性乱流で Smagorinsky 定数 `C_s` と同じ散逸になる値として
`C² ≈ 10.6 C_s²` を挙げている。`C_s = 0.1` に対して `C ≈ 0.325`(既定)、`C_s = 0.18` に対して
`C ≈ 0.55〜0.6`(これらの数値は記憶によるもので、原典と照合していない)。`C = 0` なら `op` と同じ
結果になる。

`viscosity(sim.collision)` が返すのは分子粘性。節点ごとの渦粘性は [`eddy_viscosity`](@ref)。
"""
struct WALE{C<:AbstractCollision,T<:AbstractFloat,AU,AG} <: AbstractTurbulenceModel
    op::C
    constant::T
    ## 速度とフラグの配列(`Simulation` のものと同じ配列)。`Simulation` に入るまでは `nothing`
    u::AU
    flags::AG
end
function WALE(op::AbstractCollision; C = 0.325)
    _check_turbulence_arguments(op, C)
    return WALE(op, float(C), nothing, nothing)
end

const UnboundWALE{C,T} = WALE{C,T,Nothing,Nothing}

with_precision(::Type{T}, w::WALE) where {T} = WALE(with_precision(T, w.op), T(w.constant), w.u, w.flags)
@inline scale_viscosity(w::WALE{C,T}, s::T) where {C,T} =
    WALE(scale_viscosity(w.op, s), w.constant, w.u, w.flags)
# カーネルに渡すとき、中の配列をデバイス側の表現に直す
Adapt.adapt_structure(to, w::WALE) = WALE(w.op, w.constant, Adapt.adapt(to, w.u), Adapt.adapt(to, w.flags))
Adapt.adapt_structure(to, lv::LocalViscosity{<:WALE}) =
    LocalViscosity(Adapt.adapt(to, lv.op), Adapt.adapt(to, lv.scale))

"""
    velocity_gradient(u, flags, I)

節点 `I` での速度勾配。`g[a][b] = ∂u_b/∂x_a`。隣が2つとも固体でなければ中心差分
`(u(x+1) - u(x-1)) / 2`。隣が固体なら、壁が半格子の位置にあり、流速がそこで固体節点の `u`
(壁の速度)に等しいとして、位置 `-1/2, 0, 1` の3点を通る2次式の微分
`-(4/3) u_w + u(x) + (1/3) u(x+1)` を使う(逆側も同様)。領域の端は周期で折り返す。
選択は `ifelse` で行い、分岐を作らない。
"""
@inline function velocity_gradient(u::AbstractArray{T}, flags, I::CartesianIndex{D}) where {T,D}
    sz = size(flags)
    v0 = node_velocity(u, I, T)
    return ntuple(Val(D)) do a
        @inline
        e = SVector{D,Int}(ntuple(d -> Int(d == a), Val(D)))
        Ip, Im = upstream(I, -e, sz), upstream(I, e, sz)
        wp, wm = @inbounds(flags[Ip]) == SOLID, @inbounds(flags[Im]) == SOLID
        cp = ifelse(wp, ifelse(wm, one(T), T(4) / 3), ifelse(wm, T(1) / 3, T(1) / 2))
        cm = ifelse(wm, ifelse(wp, one(T), T(4) / 3), ifelse(wp, T(1) / 3, T(1) / 2))
        c0 = ifelse(wp == wm, zero(T), ifelse(wm, one(T), -one(T)))
        cp * node_velocity(u, Ip, T) + c0 * v0 - cm * node_velocity(u, Im, T)
    end
end

"""
    wale_operator(g)

速度勾配 `g` から、WALE の渦粘性を `C²` で割ったもの
`(Sᵈ:Sᵈ)^(3/2) / ((S:S)^(5/2) + (Sᵈ:Sᵈ)^(5/4))` を求める。

`a = S:S`、`s = √(Sᵈ:Sᵈ)`、`m = max(a, s)`、`α = a / m`、`β = s / m` と置くと
`√m β³ / (α^(5/2) + β^(5/2))` に等しい。`α` と `β` の一方は1なので分母は1以上で、速度勾配が
小さくても大きくても、ひずみと回転のどちらかがゼロでも、単精度でオーバーフローもゼロ割りもしない。
純粋なせん断(`s = 0`)ではゼロ、ひずみのない回転(`a = 0`)では `√s`。勾配がゼロならゼロ。
"""
@inline function wale_operator(g::Tuple{SVector{D,T},Vararg{SVector{D,T}}}) where {D,T}
    a = sum(ntuple(i -> sum(ntuple(j -> abs2((g[i][j] + g[j][i]) / 2), Val(D))), Val(D)))
    ## h = g²
    h = ntuple(i -> SVector{D,T}(ntuple(j -> sum(ntuple(k -> g[i][k] * g[k][j], Val(D))), Val(D))), Val(D))
    tr = sum(ntuple(i -> h[i][i], Val(D)))
    hh = sum(ntuple(i -> sum(ntuple(j -> abs2((h[i][j] + h[j][i]) / 2), Val(D))), Val(D)))
    sd = sqrt(max(hh - tr * tr / 3, zero(T)))
    m = max(a, sd)
    minv = ifelse(m > 0, 1 / ifelse(m > 0, m, one(T)), zero(T))
    α, β = a * minv, sd * minv
    den = α * α * sqrt(α) + β * β * sqrt(β)
    return ifelse(m > 0, sqrt(m) * β * β * β / ifelse(m > 0, den, one(T)), zero(T))
end

"""
    eddy_viscosity(model::WALE, I)

節点 `I` での WALE の渦粘性。開境界の節点と固体節点ではゼロ。
"""
@inline function eddy_viscosity(w::WALE{C,T}, I::CartesianIndex) where {C,T}
    νt = w.constant * w.constant * wale_operator(velocity_gradient(w.u, w.flags, I))
    return ifelse(@inbounds(w.flags[I]) == FLUID, νt, zero(T))
end

# 配列をまだ持っていない(`Simulation` の初期化の途中の)WALE は、元の演算子として振る舞う
@inline local_collision(w::UnboundWALE, I) = w.op
@inline function local_collision(w::WALE{C,T}, I) where {C,T}
    ω = shear_relaxation(w.op)
    return scale_viscosity(w.op, viscosity_scale(ω, 3 * eddy_viscosity(w, I)))
end

# スポンジ層と併用する場合。スポンジ層の倍率は分子粘性に掛け、渦粘性はその上に足す
@inline local_collision(lv::LocalViscosity{<:AbstractTurbulenceModel}, I) =
    local_collision(scale_viscosity(lv.op, @inbounds(lv.scale[I])), I)

# ---------------------------------------------------------------------------------------
# 共通の委譲
# ---------------------------------------------------------------------------------------

viscosity(m::AbstractTurbulenceModel) = viscosity(m.op)
shear_relaxation(m::AbstractTurbulenceModel) = shear_relaxation(m.op)
check_collision(m::AbstractTurbulenceModel, lat::AbstractLattice) = check_collision(m.op, lat)
# 開境界の安定限界は元の演算子のものを使う(渦粘性の分だけ安全側)
open_boundary_limits(m::AbstractTurbulenceModel) = open_boundary_limits(m.op)
initial_higher(m::AbstractTurbulenceModel, lat::AbstractLattice{D,Q}, ρ::T, Π::NTuple{D,SVector{D,T}},
               u::SVector{D,T}) where {D,Q,T} = initial_higher(m.op, lat, ρ, Π, u)

# ---------------------------------------------------------------------------------------
# Simulation との接続
# ---------------------------------------------------------------------------------------

"""
    attach_fields(collision, flags, u)

衝突演算子に、計算の配列(フラグと速度)を持たせる。`Simulation` の組み立ての最後に呼ばれる。
ふつうの演算子では何もしない。
"""
attach_fields(op::AbstractCollision, flags, u) = op
attach_fields(w::WALE, flags, u) = WALE(w.op, w.constant, u, flags)
attach_fields(lv::LocalViscosity{<:WALE}, flags, u) = LocalViscosity(attach_fields(lv.op, flags, u), lv.scale)

"""
    before_step!(sim, step)

ステップ番号 `step`(0始まり)のカーネルを走らせる直前に呼ばれる。ふつうの演算子では何もしない。
`WALE` では速度の配列 `sim.u` を現在の分布から計算し直す。
"""
@inline before_step!(sim::Simulation, step::Int) = before_step!(sim.collision, sim, step)
@inline before_step!(::AbstractCollision, sim, step) = nothing
@inline before_step!(::Union{WALE,LocalViscosity{<:WALE}}, sim, step) = refresh_velocity!(sim, step)

function refresh_velocity!(sim::Simulation{D,Q,T,L,C,TwoGrid}, step::Int) where {D,Q,T,L,C}
    macroscopic_kernel!(sim.backend)(sim.ρ, sim.u, sim.f, sim.flags, sim.lattice, _macroscopic_force(sim);
                                     ndrange = size(sim.flags))
    return nothing
end

function refresh_velocity!(sim::Simulation{D,Q,T,L,C,EsotericPull}, step::Int) where {D,Q,T,L,C}
    kernel! = esoteric_macroscopic_kernel!(sim.backend)
    nd = size(sim.flags)
    if isodd(step)
        kernel!(sim.ρ, sim.u, sim.f, sim.flags, sim.lattice, _macroscopic_force(sim), Val(true); ndrange = nd)
    else
        kernel!(sim.ρ, sim.u, sim.f, sim.flags, sim.lattice, _macroscopic_force(sim), Val(false); ndrange = nd)
    end
    return nothing
end

turbulence_model(op::AbstractCollision) = nothing
turbulence_model(m::AbstractTurbulenceModel) = m
turbulence_model(lv::LocalViscosity) = turbulence_model(lv.op)

"""
    eddy_viscosity(sim)

節点ごとの渦粘性 `ν_t`(格子単位)をホストの `Array` で返す。次のステップの衝突で使われる値で、
固体節点ではゼロ。乱流モデルを使っていない計算ではすべてゼロ。実効的な粘性は、分子粘性
(`viscosity(sim.collision)`。スポンジ層があればその倍率を掛けたもの)との和。

可視化と検証のための関数で、分布をホストに写して計算する。
"""
function eddy_viscosity(sim::Simulation{D,Q,T}) where {D,Q,T}
    model = turbulence_model(sim.collision)
    model === nothing && return zeros(T, size(sim))
    macroscopic!(sim)
    flags, u = Array(sim.flags), Array(sim.u)
    return _eddy_viscosity(model, sim, flags, u)
end

function _eddy_viscosity(model::WALE, sim::Simulation{D,Q,T}, flags::Array{UInt8,D}, u::Array{T}) where {D,Q,T}
    host = WALE(model.op, model.constant, u, flags)
    return [eddy_viscosity(host, I) for I in CartesianIndices(flags)]
end

function _eddy_viscosity(::Smagorinsky, sim::Simulation{D,Q,T}, flags::Array{UInt8,D},
                         u::Array{T}) where {D,Q,T}
    incoming = _incoming(sim, Array(sim.f), flags, u, Array(sim.qw))
    op = Adapt.adapt(Array, sim.collision)
    ## The eddy viscosity of the next step: the force of the next step (`sim.force`), on the host
    return _smagorinsky_field(op, incoming, flags, Array(sim.ρ), u, sim.lattice, _host_copy(sim.force))
end

function _smagorinsky_field(op, incoming::F, flags::Array{UInt8,D}, ρ::Array{T,D}, u::Array{T},
                            lat::AbstractLattice{D,Q},
                            force::Union{SVector{D,T},NodeForce{D,T}}) where {F,D,Q,T}
    νt = zeros(T, size(flags))
    for I in CartesianIndices(flags)
        t = flags[I]
        t == SOLID && continue
        FI = node_force(force, I)
        fl, δρ, v = node_state(incoming(I), t, ρ, u, lat, FI, I)
        νt[I] = eddy_viscosity(local_collision(op, I), fl, δρ, v, lat, FI)
    end
    return νt
end

# 次のステップで節点に入ってくる分布を返す関数。`step!` と同じ壁の扱いを選ぶ。
function _incoming(sim::Simulation{D,Q,T,L,C,TwoGrid}, f, flags, u, qw) where {D,Q,T,L,C}
    lat = sim.lattice
    isempty(qw) || return I -> pull_interpolated(f, flags, qw, lat, I)
    return sim.open_boundaries || sim.moving_walls ? (I -> pull(f, flags, u, lat, I)) :
           (I -> pull(f, flags, lat, I))
end

function _incoming(sim::Simulation{D,Q,T,L,C,EsotericPull}, f, flags, u, qw) where {D,Q,T,L,C}
    lat = sim.lattice
    walls = sim.open_boundaries || sim.moving_walls ? MovingWalls() : StaticWalls()
    par = Val(isodd(sim.nsteps))
    return I -> esoteric_pull(walls, f, flags, u, lat, I, par)
end
