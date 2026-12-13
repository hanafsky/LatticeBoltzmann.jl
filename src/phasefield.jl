# conservative Allen-Cahn 方程式による phase field(界面の輸送)。
#
# 秩序変数 `φ`(0 と 1 が2つの相、その間が界面)を、与えられた速度場 `u` で運ぶ:
#
#     ∂φ/∂t + ∇·(φ u) = ∇·[ M (∇φ - (4/W) φ(1 - φ) n) ],   n = ∇φ / |∇φ|
#
# 右辺の第2項は界面を鋭くする流束で、拡散と釣り合って界面を幅 `W` の tanh 形
# `φ = (1 + tanh(2d/W)) / 2`(`d` は界面からの符号つき距離)に保つ。曲率によらず釣り合うので、
# Cahn-Hilliard 方程式と違って、流れのない界面は(円でも)動かない。
#
# 定式化は Geier, Fakhari & Lee, Phys. Rev. E 91, 063309 (2015) と
# Fakhari, Mitchell, Leonardi & Bolster, Phys. Rev. E 96, 053301 (2017) による:
# 移流拡散の平衡分布の1次のモーメント(流束)に、鋭くする流束を足す。
#
#     g_q^eq = w_q [ φ (1 + e_q(u)) + c_q·(φ u + M (4/W) φ(1 - φ) n) / c_s² ],   M = c_s² (τ - 1/2)
#
# `e_q(u) = (c_q·u)²/(2c_s⁴) - u²/(2c_s²)` は流体の平衡分布と同じ速度の2次の項。
#
# 分布、streaming、固体節点でのhalfway bounce-backは `ScalarField`(scalar.jl)と同じ。違いは
# 平衡分布の反対称成分に足す項と、そのために `∇φ` を隣の節点から求めること。
#
# 1ステップは2つのカーネルからなる:
#
# 1. 上流から集めた分布の和で、新しい時刻の `φ` を全節点に書く(`phase_pull_sum!`)
# 2. もう一度集めて、`φ` の勾配から法線を求め、衝突して書く(`phase_stream_collide!`)
#
# 法線は衝突と同じ時刻の `φ` から求める(論文の手順どおり)。1つ前の時刻の `φ` で済ませれば
# カーネルは1つになるが、動く界面で形の誤差が増える(scripts/16_phase_field.jl で比較)。

"""
    PhaseField(lattice, dims; mobility, width, kwargs...)
    PhaseField(sim::Simulation; mobility, width, kwargs...)

conservative Allen-Cahn 方程式に従う phase field `φ`。`φ = 0` と `φ = 1` が2つの相で、界面は
幅 `width` の tanh 形に保たれる:

    ∂φ/∂t + ∇·(φ u) = ∇·[ M (∇φ - (4/W) φ(1 - φ) n) ],   n = ∇φ / |∇φ|

与えられた速度場で界面を運ぶだけで、流体への反作用(表面張力、密度差)は無い。

1つ目の形は、寸法 `dims` の領域と速度場を自分で持つ。2つ目の形は流体の計算 `sim` に合わせて
作り(寸法、精度、バックエンド、固体節点)、速度は進めるたびに `sim` から受け取る
(`step!(phase, sim)`)。

# キーワード引数
- `mobility`: 移動度 `M`(格子単位、必須)。`M = c_s² (τ - 1/2)`
- `width`: 界面幅 `W`(格子単位、必須)。`φ` が 0.12 から 0.88 まで変わる距離が `W`
- `initial = 0`: 初期値。数か、配列か、添字 `(i, j[, k])` を受ける関数。界面は
  [`interface_profile`](@ref) で tanh 形にしておく(段差で始めても数千ステップで tanh 形になる)
- `stencil`: 勾配 `∇φ ≈ (1/c_s²) Σ w_q c_q φ(x + c_q)` に使う格子。既定は2次元で `D2Q9()`、
  3次元で `D3Q19()`(等方的な差分)。軸方向だけの `D2Q5()` / `D3Q7()`(中心差分)は、法線の向きの
  誤差が方向によって違い、静止した円でも形の誤差が数倍になる
- `lattice`(2つ目の形だけ): 分布の格子。既定は2次元で `D2Q9()`、3次元で `D3Q19()`。
  `D2Q5()` / `D3Q7()` も使えて節点あたりの計算は軽いが、速度の2次の項を表しきれず、動く界面の
  形の誤差が1〜2桁大きい
- `Λ = nothing`: 衝突の種類。`nothing` はBGK、数を渡すとTRTでその数がmagic parameter
  ([`ScalarField`](@ref) と同じ)。検証した範囲では BGK が一番良かった(下の指針)

1つ目の形だけ: `T = Float32`、`backend = CPU()`、`solid`、`velocity`([`ScalarField`](@ref) と同じ)。

領域の端は周期的につながる。固体節点との間はhalfway bounce-backで、壁を通る流束はゼロ。
したがって `φ` の総和は丸め誤差の範囲で保存する。壁は中立濡れ(接触角90°): 勾配の差分が
固体節点にかかる方向は、壁の面(節点の中間)で折り返した位置の値を使う(壁の面で、法線方向の
勾配がゼロ)。速度場は壁で法線成分がゼロであること(壁に向かう速度があると、保存形の移流なので
壁際に `φ` が積もって 1 を超える)。

流体の計算と組むときの流体側の境界の扱いは [`ScalarField`](@ref) と同じ: 開境界の節点はただの
流体節点として扱い(`φ` の流入・流出の境界条件は無く、領域の端は周期的につながる)、補間
bounce-back の壁距離は使わず、動く壁は動かない壁と同じに扱う。

`φ` は厳密には 0 と 1 の間に収まらない(下の指針の範囲で、はみ出しは 1e-3 以下)。界面から遠い所の
`φ` は 1e-8 程度の大きさで揺らぐ(勾配が丸め誤差の大きさになり、法線の向きが定まらないため)。

# `width` と `mobility` の選び方

検証(scripts/16_phase_field.jl、notebooks/16_phase_field.md)からの指針。`U` は界面が動く速さ
(格子単位)。

- `width`: 4 を標準にする。5 にすると `φ` のはみ出しが 1e-5 以下に減るが、細い形が消えやすくなる。
  3 は細い形が残りやすいが、はみ出しが 1e-3 程度に増える。2 は使えない(形の誤差が1桁大きく、
  はみ出しが数%)。解像したい形の最小の幅(切り欠き、膜、滴の直径)は `2.5 W` 以上にする。
  幅が `W` 程度の形は拡散して消え、その分の `φ` は近くの界面に移る(総量は保存する)
- `mobility`: `0.005` から `0.02`。界面の Péclet 数 `Pe = U W / M` で 10 から 40(`U = 0.05`、
  `W = 4` のとき)。大きい(`M ≥ 0.05`)と、角が丸まり、引き伸ばされた細い帯が早くちぎれ、
  一様流で運ぶだけでも形の誤差がたまる(`M` を5倍にすると約10倍)。小さい(`M ≤ 0.002`)と、流れに
  引き伸ばされる界面を鋭くする流束が追いつかず、界面幅が場所によって変わり、はみ出しが増える。
  `M = 0.0005`(`τ = 0.5015`)は発散した
- 衝突は BGK(既定)にする。TRT で `Λ` を固定すると、`M` が小さいとき対称成分の緩和時間
  `1/2 + Λ c_s² / M` が大きくなり、動く界面で誤差とはみ出しが増えた
- 速度は `|u| ≲ 0.1`。静止から急に動かすと、界面の位置が流れの方向に `τ |u|` だけ遅れる

# 例
```julia
sim = Simulation(D2Q9(), (128, 128); collision = TRT(ν = 0.1))
phase = PhaseField(sim; mobility = 0.01, width = 4,
                   initial = (i, j) -> interface_profile(20 - hypot(i - 64, j - 64), 4))
for _ in 1:1000
    step!(sim)           ## 流体を1ステップ
    step!(phase, sim)    ## その速度場で界面を1ステップ
end
φ = scalar(phase)
```
"""
mutable struct PhaseField{D,Q,T<:AbstractFloat,L<:AbstractLattice{D,Q},S<:AbstractLattice{D},B,WL,
                          AF<:AbstractArray{T},AG<:AbstractArray{UInt8,D},AR<:AbstractArray{T,D}}
    const lattice::L
    ## 勾配の差分に使う格子
    const stencil::S
    ## 固体節点があるか(`Val(true)` か `Val(false)`)。無ければ、勾配の差分で固体かどうかを調べない
    const walls::WL
    ## 対称成分と反対称成分の緩和率。移動度は `ωa` が決める。BGKは `ωs == ωa`
    const ωs::T
    const ωa::T
    const width::T
    ## 鋭くする流束の係数 `4M / W`
    const sharpening::T
    const backend::B
    ## 衝突後の分布。形は (格子寸法..., Q)
    g::AF
    gtmp::AF
    const flags::AG
    ## 現在の時刻の `φ`。ステップのたびに書き直す(勾配の計算に使う)
    const φ::AR
    ## 自分で持つ速度場。`Simulation` から作った場合は長さ0
    const u::AF
    nsteps::Int
end

"""
    interface_profile(d, width)

界面から符号つき距離 `d` だけ離れた点での、平衡な界面の値 `(1 + tanh(2d / width)) / 2`。
`d > 0` の側が `φ = 1`。[`PhaseField`](@ref) の初期値を作るのに使う。
"""
interface_profile(d::Real, width::Real) = (1 + tanh(2 * float(d) / width)) / 2

_default_phase_lattice(::Val{2}) = D2Q9()
_default_phase_lattice(::Val{3}) = D3Q19()

# 緩和率、界面幅、鋭くする流束の係数を計算の精度 `T` で返す。
function _phase_parameters(::Type{T}, lattice::AbstractLattice{D}, stencil, mobility, width, Λ) where {T,D}
    mobility isa Real && isfinite(mobility) && mobility > 0 ||
        throw(ArgumentError("移動度 mobility は正の有限の数にしてください: $mobility"))
    width isa Real && isfinite(width) && width > 0 ||
        throw(ArgumentError("界面幅 width は正の有限の数にしてください: $width"))
    stencil isa AbstractLattice{D} ||
        throw(ArgumentError("stencil は $D 次元の格子にしてください: $stencil"))
    ωs, ωa = _scalar_relaxation(T, lattice, mobility, Λ)
    W, a = T(width), T(4 * float(mobility) / float(width))
    isfinite(W) && W > 0 && isfinite(a) && a > 0 || throw(ArgumentError(
        "mobility = $(mobility)、width = $(width) の組が精度 $T で表せません"))
    return ωs, ωa, W, a
end

function PhaseField(lattice::AbstractLattice{D,Q}, dims; mobility, width, Λ = nothing,
                    stencil = _default_phase_lattice(Val(D)),
                    T::Type{<:AbstractFloat} = Float32, backend = CPU(), solid = nothing,
                    velocity = nothing, initial = 0) where {D,Q}
    length(dims) == D || throw(ArgumentError("dims の長さは格子の次元 $D と一致させてください"))
    sz = ntuple(d -> Int(dims[d]), Val(D))
    solid isa AbstractArray && size(solid) != sz &&
        throw(ArgumentError("solid の大きさ $(size(solid)) が dims $sz と一致しません"))
    velocity isa AbstractArray && !(velocity isa SVector) && size(velocity) != (sz..., D) &&
        throw(ArgumentError("velocity の大きさ $(size(velocity)) が $((sz..., D)) と一致しません"))
    velocity isa Union{Tuple,SVector} && length(velocity) != D &&
        throw(ArgumentError("velocity の長さは格子の次元 $D と一致させてください"))
    all(>(0), sz) || throw(ArgumentError("dims は正の整数にしてください: $sz"))
    params = _phase_parameters(T, lattice, stencil, mobility, width, Λ)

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
    g, φ = _phase_distribution(T, lattice, stencil, flags, u, initial, params[4])
    return _phasefield(lattice, stencil, params..., backend, g, φ, flags, u, nothing)
end

function PhaseField(sim::Simulation{D,Q,T}; mobility, width, Λ = nothing,
                    lattice::AbstractLattice = _default_phase_lattice(Val(D)),
                    stencil = _default_phase_lattice(Val(D)), initial = 0) where {D,Q,T}
    spacedim(lattice) == D ||
        throw(ArgumentError("lattice の次元 $(spacedim(lattice)) が Simulation の次元 $D と一致しません"))
    params = _phase_parameters(T, lattice, stencil, mobility, width, Λ)
    flags = Array(sim.flags)
    g, φ = _phase_distribution(T, lattice, stencil, flags, velocity(sim), initial, params[4])
    uempty = Array{T}(undef, ntuple(_ -> 0, Val(D + 1)))
    return _phasefield(lattice, stencil, params..., sim.backend, g, φ, flags, uempty, sim.flags)
end

# 初期の分布(時刻0の衝突後の分布)と `φ`。平衡分布で始める。平衡な界面では拡散の流束と
# 鋭くする流束が打ち消し合うので、非平衡部分は(tanh 形の初期値なら)小さい。
function _phase_distribution(::Type{T}, lattice::AbstractLattice{D,Q}, stencil, flags::Array{UInt8,D},
                             u::Array{T}, initial, sharpening::T) where {T,D,Q}
    initial isa AbstractArray && size(initial) != size(flags) &&
        throw(ArgumentError("initial の大きさ $(size(initial)) が $(size(flags)) と一致しません"))
    φ = T[flags[I] == SOLID ? 0 : _at(initial, I) for I in CartesianIndices(flags)]
    all(isfinite, φ) || throw(ArgumentError("初期値が精度 $T で有限ではありません"))
    g = zeros(T, size(flags)..., Q)
    for I in CartesianIndices(flags)
        flags[I] == SOLID && continue
        s = phase_sharpening_flux(φ[I], phase_gradient(φ, flags, stencil, I), sharpening)
        geq = phase_equilibrium(φ[I], node_velocity(u, I, T), s, lattice)
        for q in 1:Q
            g[I, q] = geq[q]
        end
    end
    return g, φ
end

# 関数バリア: ここから先は型が確定している。`shared_flags` があれば、固体のフラグは
# 流体の計算のものをそのまま使う(バックエンド上の同じ配列)。
function _phasefield(lattice::L, stencil::S, ωs::T, ωa::T, width::T, sharpening::T, backend::B,
                     gh::Array{T}, φh::Array{T,D}, flagsh::Array{UInt8,D}, uh::Array{T},
                     shared_flags) where {D,Q,T,L<:AbstractLattice{D,Q},S<:AbstractLattice{D},B}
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
    φ = KA.allocate(backend, T, size(φh))
    copyto!(φ, φh)
    u = KA.allocate(backend, T, size(uh))
    isempty(uh) || copyto!(u, uh)
    walls = Val(any(==(SOLID), flagsh))
    return PhaseField{D,Q,T,L,S,B,typeof(walls),typeof(g),typeof(flags),typeof(φ)}(
        lattice, stencil, walls, ωs, ωa, width, sharpening, backend, g, gtmp, flags, φ, u, 0)
end

Base.size(field::PhaseField) = size(field.flags)
Base.eltype(::PhaseField{D,Q,T}) where {D,Q,T} = T

function Base.show(io::IO, field::PhaseField{D,Q,T}) where {D,Q,T}
    print(io, "PhaseField(", nameof(typeof(field.lattice)), ", ", join(size(field), "×"), ", ", T,
          ", M = ", mobility(field), ", W = ", field.width, ", ",
          field.ωs == field.ωa ? "BGK" : "TRT", ", ", nameof(typeof(field.backend)), ", ",
          field.nsteps, " steps)")
end

"""
    mobility(phase)

格子単位の移動度 `M = c_s² (τ - 1/2)`。
"""
mobility(field::PhaseField{D,Q,T}) where {D,Q,T} =
    (1 / field.ωa - T(1) / 2) / inv_cs2(field.lattice, T)

"""
    interface_width(phase)

格子単位の界面幅 `W`。
"""
interface_width(field::PhaseField) = field.width

"""
    issolid(phase::PhaseField)

固体節点を示す `Bool` 配列をホストの `Array` で返す。
"""
issolid(field::PhaseField) = Array(field.flags) .== SOLID

# ---- 節点ごとの演算 ----

# 勾配の差分で、隣 `I + c` が固体節点のときに代わりに読む節点。壁の面(節点の中間)で折り返した
# 位置にあたる: `c` の成分のうち、その軸方向の隣が固体であるものをゼロにする。平らな壁に面した
# 斜めの方向では、壁に沿って1つずれた節点になる(`I` 自身ではない。そうしないと、壁に沿った `φ` の
# 変化が壁の法線方向の勾配として現れる)。軸方向では `I` 自身になる。
@inline function mirror_node(I::CartesianIndex{D}, cq::SVector{D,Int}, flags, sz::NTuple{D,Int}) where {D}
    cm = SVector{D,Int}(ntuple(Val(D)) do a
        @inline
        Ja = upstream(I, SVector{D,Int}(ntuple(@inline(d -> ifelse(d == a, -cq[a], 0)), Val(D))), sz)
        ifelse(@inbounds(flags[Ja]) != SOLID, cq[a], 0)
    end)
    return upstream(I, -cm, sz)
end

"""
    phase_gradient(φ, flags, stencil, I, walls = Val(true))

節点 `I` での `∇φ`。格子 `stencil` の重みを使う差分 `(1/c_s²) Σ w_q c_q (φ(x + c_q) - φ(x))`
(`Σ w_q c_q = 0` なので `φ(x)` を引いても同じ。一様な場で厳密にゼロになる)。領域の端は周期。

隣が固体節点の方向は、壁の面(節点の中間)で折り返した位置の値を使う(中立濡れ: 壁の法線方向の
勾配がゼロ)。折り返した先も固体なら(角)`φ(x)` を使う。固体節点の `φ` は読まない。

`walls = Val(false)` は固体節点の無い領域用で、固体かどうかを調べない(分岐が無く、CPUで節点の
ループがベクトル化される)。
"""
@inline function phase_gradient(φ::AbstractArray{T}, flags, st::AbstractLattice{D,Q},
                                I::CartesianIndex{D}, ::Val{true} = Val(true)) where {T,D,Q}
    c = velocities(st)
    w = weights(st, T)
    sz = size(flags)
    φI = @inbounds φ[I]
    terms = ntuple(Val(Q)) do q
        @inline
        J = upstream(I, -c[q], sz)
        ## 折り返しは壁に面した節点でしか要らないので、分岐にする(無条件に読むと、斜めの方向の
        ## 多い格子で2倍以上遅くなる)
        φn = @inbounds if flags[J] != SOLID
            φ[J]
        else
            Jm = mirror_node(I, c[q], flags, sz)
            flags[Jm] != SOLID ? φ[Jm] : φI
        end
        (w[q] * (φn - φI)) * SVector{D,T}(c[q])
    end
    return inv_cs2(st, T) * tuplesum(terms)
end

@inline function phase_gradient(φ::AbstractArray{T}, flags, st::AbstractLattice{D,Q},
                                I::CartesianIndex{D}, ::Val{false}) where {T,D,Q}
    c = velocities(st)
    w = weights(st, T)
    sz = size(flags)
    φI = @inbounds φ[I]
    terms = ntuple(Val(Q)) do q
        @inline
        (w[q] * (@inbounds(φ[upstream(I, -c[q], sz)]) - φI)) * SVector{D,T}(c[q])
    end
    return inv_cs2(st, T) * tuplesum(terms)
end

"""
    phase_sharpening_flux(φ, ∇φ, a)

界面を鋭くする流束 `a φ(1 - φ) n`、`n = ∇φ / |∇φ|`、`a = 4M / W`。勾配がゼロの所ではゼロ。
"""
@inline function phase_sharpening_flux(φ::T, ∇φ::SVector{D,T}, a::T) where {D,T}
    ## 分母の小さな数は、勾配ゼロでの 0/0 を避けるためのもの(単精度でも2乗が表せる大きさ)
    return (a * φ * (1 - φ) / sqrt(sdot(∇φ, ∇φ) + T(1e-24))) * ∇φ
end

# 平衡分布の対称成分の、速度の2次の項 `e_q`(対称成分は `w_q φ (1 + e_q)`)。平衡分布の2次の
# モーメントを `φ (c_s² δ_ab + u_a u_b)` にして、流れの方向の拡散係数が `M (1 - u²/c_s²)` に
# 減る誤差を消す。これが残ると、拡散と鋭くする流束の釣り合いが界面の向きによって崩れ、界面に
# 沿った流束で形がゆがむ(誤差は `M u² t` に比例)。
# 軸方向だけの格子(D2Q5、D3Q7)は `u_a u_b` の非対角成分を表せないので、対角成分だけ合わせる。
@inline phase_quadratic(::AbstractLattice, q::Int, cu::T, uu::T, k::T) where {T} =
    (k * k * cu * cu - k * uu) / 2
@inline phase_quadratic(::Union{D2Q5,D3Q7}, q::Int, cu::T, uu::T, k::T) where {T} =
    ifelse(q == 1, -k * uu, k * cu * cu)

"""
    phase_equilibrium(φ, u, s, lattice)

phase field の平衡分布 `w_q [φ (1 + e_q(u)) + c_q·(φ u + s) / c_s²]`。`s` は鋭くする流束、
`e_q` は速度の2次の項(`(c_q·u)²/(2c_s⁴) - u²/(2c_s²)`。軸方向だけの格子 D2Q5 / D3Q7 では
`(c_q·u)²/c_s²`、静止の方向は `-u²/c_s²`)。
"""
@inline function phase_equilibrium(φ::T, u::SVector{D,T}, s::SVector{D,T},
                                   lat::AbstractLattice{D,Q}) where {D,Q,T}
    c = velocities(lat)
    w = weights(lat, T)
    k = inv_cs2(lat, T)
    j = φ * u + s
    uu = sdot(u, u)
    return ntuple(@inline(q -> w[q] * (φ * (1 + phase_quadratic(lat, q, sdot(c[q], u), uu, k)) +
                                       k * sdot(c[q], j))), Val(Q))
end

"""
    phase_collide(gl, φ, u, s, lattice, ωs, ωa)

phase field の分布の衝突。`scalar_collide` と同じく対称成分と反対称成分を別々に緩和する。
平衡分布の反対称成分 `w_q c_q·(φ u + s) / c_s²` に、鋭くする流束 `s` が入る。`φ` は変えない。
"""
@inline function phase_collide(gl::NTuple{Q,T}, φ::T, u::SVector{D,T}, s::SVector{D,T},
                               lat::AbstractLattice{D,Q}, ωs::T, ωa::T) where {D,Q,T}
    c = velocities(lat)
    w = weights(lat, T)
    k = inv_cs2(lat, T)
    j = φ * u + s
    uu = sdot(u, u)
    out = ntuple(Val(Q)) do q
        @inline
        qb = opposite(q)
        ns = (gl[q] + gl[qb]) / 2 - w[q] * (φ * (1 + phase_quadratic(lat, q, sdot(c[q], u), uu, k)))
        na = (gl[q] - gl[qb]) / 2 - w[q] * (k * sdot(c[q], j))
        gl[q] - ωs * ns - ωa * na
    end
    ## 静止の分布は、残りの和から決め直す。厳密な算術では上の値と同じだが、浮動小数では重みの和が
    ## ちょうど 1 にならず、`φ ≈ 1` の節点で毎ステップ同じ向きの丸め誤差が出て、単精度の長い計算で
    ## 総量がずれていく。こうすると誤差は和の丸め1回分になり、向きがそろわない
    rest = Base.tail(out)
    return (φ - tuplesum(rest), rest...)
end

# 上流から集めた分布の和(新しい時刻の `φ`)を書く。固体節点にはゼロを書く。
@inline function phase_pull_sum!(φ, g::AbstractArray{T}, flags, lat::AbstractLattice{D,Q},
                                 I::CartesianIndex{D}) where {D,Q,T}
    s = tuplesum(pull(g, flags, lat, I))
    @inbounds φ[I] = ifelse(flags[I] != SOLID, s, zero(T))
    return nothing
end

# 節点 `I` の1ステップ(pullと衝突)。`φ` には同じ時刻の値(`phase_pull_sum!` の結果)が
# 入っていること。全節点で無条件に計算し、固体節点にはゼロを書く。
@inline function phase_stream_collide!(gnew, g, φ, flags, u::AbstractArray{T},
                                       lat::AbstractLattice{D,Q}, st::AbstractLattice{D}, walls,
                                       ωs::T, ωa::T, a::T, I::CartesianIndex{D}) where {D,Q,T}
    gl = pull(g, flags, lat, I)
    φI = tuplesum(gl)
    s = phase_sharpening_flux(φI, phase_gradient(φ, flags, st, I, walls), a)
    go = phase_collide(gl, φI, node_velocity(u, I, T), s, lat, ωs, ωa)
    fluid = @inbounds(flags[I]) != SOLID
    store!(gnew, I, ntuple(@inline(q -> ifelse(fluid, go[q], zero(T))), Val(Q)))
    return nothing
end

@kernel inbounds = true function phase_pull_sum_kernel!(φ, @Const(g), @Const(flags), lat)
    I = @index(Global, Cartesian)
    phase_pull_sum!(φ, g, flags, lat, I)
end

@kernel inbounds = true function phase_stream_collide_kernel!(gnew, @Const(g), @Const(φ),
                                                              @Const(flags), @Const(u), lat, st,
                                                              walls, ωs, ωa, a)
    I = @index(Global, Cartesian)
    phase_stream_collide!(gnew, g, φ, flags, u, lat, st, walls, ωs, ωa, a, I)
end

# ---- 時間発展 ----

"""
    step!(phase::PhaseField, n = 1)

自分の持つ速度場(構築時の `velocity`)で `n` ステップ進める。
"""
function step!(field::PhaseField, n::Integer = 1)
    isempty(field.u) && throw(ArgumentError(
        "Simulation から作った PhaseField は速度場を持ちません。step!(phase, sim) で進めてください"))
    _check_scalar_steps(n)
    _phase_step!(field, field.u, Int(n))
    return field
end

"""
    step!(phase::PhaseField, u::AbstractArray, n = 1)

速度場 `u` で `n` ステップ進める。`u` は形 `(格子寸法..., D)` で、`phase` の分布と同じ型の配列
(同じ精度、同じバックエンド)でなければならない。時間とともに変わる速度場は、1ステップごとに
`u` を書き換えて呼ぶ。
"""
function step!(field::PhaseField{D,Q,T}, u::AbstractArray, n::Integer = 1) where {D,Q,T}
    u isa typeof(field.g) || throw(ArgumentError(
        "速度場の型 $(typeof(u)) が PhaseField の配列の型 $(typeof(field.g)) と一致しません"))
    size(u) == (size(field.flags)..., D) || throw(ArgumentError(
        "速度場の大きさ $(size(u)) が $((size(field.flags)..., D)) と一致しません"))
    _check_scalar_steps(n)
    _phase_step!(field, u, Int(n))
    return field
end

"""
    step!(phase::PhaseField, sim::Simulation, n = 1)

流体の計算 `sim` の現在の速度場で `n` ステップ進める。`sim` は進めない。流体と交互に呼べば
一方向の連成になる(`step!(sim); step!(phase, sim)`)。
"""
function step!(field::PhaseField, sim::Simulation, n::Integer = 1)
    size(field) == size(sim) || throw(ArgumentError(
        "PhaseField の大きさ $(size(field)) が Simulation の大きさ $(size(sim)) と一致しません"))
    isempty(field.u) && field.flags !== sim.flags && throw(ArgumentError(
        "この PhaseField は別の Simulation から作られています"))
    macroscopic!(sim)
    return step!(field, sim.u, n)
end

function _phase_step!(field::PhaseField, u, n::Int)
    pullsum! = phase_pull_sum_kernel!(field.backend)
    collide! = phase_stream_collide_kernel!(field.backend)
    nd = size(field.flags)
    for _ in 1:n
        pullsum!(field.φ, field.g, field.flags, field.lattice; ndrange = nd)
        collide!(field.gtmp, field.g, field.φ, field.flags, u, field.lattice, field.stencil,
                 field.walls, field.ωs, field.ωa, field.sharpening; ndrange = nd)
        field.g, field.gtmp = field.gtmp, field.g
    end
    KA.synchronize(field.backend)
    field.nsteps += n
    return nothing
end

"""
    macroscopic!(phase::PhaseField)

`φ` を分布から計算して `phase.φ` に書き込む。
"""
function macroscopic!(field::PhaseField{D,Q,T}) where {D,Q,T}
    scalar_macroscopic_kernel!(field.backend)(field.φ, field.g, zero(T), field.lattice;
                                              ndrange = size(field.flags))
    KA.synchronize(field.backend)
    return field
end

"""
    scalar(phase::PhaseField)

現在の `φ` をホストの `Array` で返す。固体節点には 0 が入る。
"""
scalar(field::PhaseField) = Array(macroscopic!(field).φ)
