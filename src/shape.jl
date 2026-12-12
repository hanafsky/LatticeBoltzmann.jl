# 少数パラメータの形状最適化(issue #51)。
#
# 形状のパラメータ `p` から SDF `d(x; p)` を作り、流れの計算に2つの経路で渡す。
#
# - 経路A(SDF → 平滑な多孔度): 物体の指示関数を `χ = (1 - tanh(d/ε))/2` で滑らかにし、逆透過率
#   `α = α_max χ` にする(porosity.jl の Brinkman モデル)。随伴が返す `α` についての感度
#   (`brinkman_field`)に `∂α/∂p` を掛けて足せば、`p` についての勾配になる。固体節点の配置は変わらない
#   ので、`p` について滑らか。
# - 経路B(SDF → 壁までの距離 q → 補間bounce-back): ふつうの `Simulation(...; shape)` の計算。随伴が返す
#   リンクごとの `qw` についての感度(`wall_distance_field`)に `∂q/∂p` を掛けて足す。`∂q/∂p` は、
#   壁の点 `x - q c Δ` で `d = 0` が成り立つことから陰関数の定理で求める(二分法は微分しない)。
#   `p` を動かすと固体と流体の節点が入れ替わる(配置が変わる)ので、目的関数は区分的にしか滑らかでない。
#   勾配は配置を固定したときのもの。
#
# `∂d/∂p` は、ここで定義する `FourierShape` では手で書いた式で求める。ほかの形状の族(`p` を受けて
# 形状を返す関数)では `p` についての中心差分で求める。SDF は安い関数なので差分でも速いが、刻み幅の
# 選び方で精度が決まる(scripts/22_shape_optimization.jl で、手書き・中心差分・Enzyme を比べた)。

# ---------------------------------------------------------------------------------------
# 形状: 面積を保つ Fourier の星形
# ---------------------------------------------------------------------------------------

"""
    FourierShape(center, radius, coefficients)

中心 `center`、面積 `π radius²` の2次元の星形。極座標 `(ρ, φ)`(中心から測る)で表面が

    r(φ) = r₀ (1 + Σ_k a_k cos(k φ)),      k = 2, 3, …, N + 1

になる(`a = coefficients` の長さが `N`)。`r₀ = radius / √(1 + Σ a_k²/2)` に選ぶので、係数によらず
面積は `π radius²` のまま(面積を保つパラメータ化)。cos の項だけなので、中心を通る `x` 軸について
対称。`k = 1` は平行移動にほぼ等しいので入れていない(ただし `center` は極座標の原点で、重心は
係数によって少し動く)。`k = 2` は縦横比、`k = 3` は前後の非対称、
`k ≥ 4` は先端の尖り具合を変える。`Σ |a_k| < 1`(`r > 0`)でなければ `ArgumentError`。

`sdf` は厳密な距離ではなく `(ρ - r(φ)) / √(1 + (r′/r)²)`(表面の近くで距離に1次で一致する)。
符号と零点(表面の位置)は正しい。
"""
struct FourierShape{N,T<:AbstractFloat} <: AbstractShape{2}
    center::SVector{2,T}
    radius::T
    coefficients::SVector{N,T}
    r0::T
    function FourierShape{N,T}(center, radius, a) where {N,T<:AbstractFloat}
        radius > 0 && isfinite(radius) || throw(ArgumentError("radius は正の有限の値にしてください"))
        all(isfinite, a) || throw(ArgumentError("coefficients は有限の値にしてください"))
        sum(abs, a; init = zero(T)) < 1 || throw(ArgumentError(
            "coefficients は Σ|a_k| < 1 の範囲で指定してください(半径が正になるように)"))
        r0 = radius / sqrt(1 + sum(abs2, a; init = zero(T)) / 2)
        return new{N,T}(center, radius, a, r0)
    end
end

function FourierShape(center::PointLike{2}, radius::Real, coefficients)
    N = length(coefficients)
    T = _floattype(center, radius, coefficients...)
    return FourierShape{N,T}(SVector{2,T}(Tuple(center)), T(radius), SVector{N,T}(Tuple(coefficients)))
end

"""
    surface_radius(shape::FourierShape, φ)

角度 `φ` での表面までの距離 `r(φ)`。
"""
surface_radius(s::FourierShape{N,T}, φ::Real) where {N,T} = s.r0 * _fourier_sums(s, φ)[1]

# S(φ) = 1 + Σ a_k cos kφ と S′(φ) = -Σ k a_k sin kφ。
@inline function _fourier_sums(s::FourierShape{N,T}, φ) where {N,T}
    S, dS = one(T), zero(T)
    for k in 1:N
        m = k + 1
        S += s.coefficients[k] * cos(m * φ)
        dS -= m * s.coefficients[k] * sin(m * φ)
    end
    return S, dS
end

@inline function sdf(s::FourierShape, x::SVector{2})
    v = x - s.center
    ρ = _norm(v)
    φ = atan(v[2], v[1])
    S, dS = _fourier_sums(s, φ)
    t = dS / S
    return (ρ - s.r0 * S) / sqrt(1 + t * t)
end

"""
    sdf_parameter_gradient(shape::FourierShape, x)

`sdf(shape, x)` の係数 `a_k` についての勾配(`SVector{N}`)。中心と面積は固定。手で書いた式で、
`r₀` が係数に依存する分も含む。
"""
function sdf_parameter_gradient(s::FourierShape{N,T}, x::SVector{2}) where {N,T}
    v = x - s.center
    ρ = _norm(v)
    φ = atan(v[2], v[1])
    S, dS = _fourier_sums(s, φ)
    t = dS / S
    g = sqrt(1 + t * t)
    r = s.r0 * S
    ## r₀ = R / √(1 + Σa²/2) なので ∂r₀/∂a_k = -r₀ (a_k/2) / (1 + Σa²/2)
    A = 1 + sum(abs2, s.coefficients; init = zero(T)) / 2
    return SVector{N}(ntuple(Val(N)) do k
        @inline
        m = k + 1
        a = s.coefficients[k]
        dr = -s.r0 * (a / 2) / A * S + s.r0 * cos(m * φ)
        dt = (-m * sin(m * φ) * S - dS * cos(m * φ)) / (S * S)
        dg = t * dt / g
        -dr / g - (ρ - r) * dg / (g * g)
    end)
end

"""
    FourierBody(center, radius)

パラメータ `a`(係数のベクトル)を受けて [`FourierShape`](@ref)`(center, radius, a)` を返す形状の族。
[`ShapeDesign`](@ref) に渡すと、SDF のパラメータ微分に手で書いた式を使う。
"""
struct FourierBody{T<:AbstractFloat}
    center::SVector{2,T}
    radius::T
end
function FourierBody(center::PointLike{2}, radius::Real)
    T = _floattype(center, radius)
    return FourierBody{T}(SVector{2,T}(Tuple(center)), T(radius))
end
(b::FourierBody)(a) = FourierShape(b.center, b.radius, a)

# SDF の値と、パラメータについての勾配を点ごとに返す。族が `FourierBody` なら手書きの式、それ以外は
# パラメータについての中心差分(刻み幅 `step`)。
function sdf_with_gradient(family, p::AbstractVector{<:Real}, xs::AbstractVector{<:SVector}; step::Real = 1e-6)
    shape = family(p)
    n = length(p)
    d = [Float64(sdf(shape, x)) for x in xs]
    G = zeros(length(xs), n)
    for k in 1:n
        e = [j == k ? Float64(step) : 0.0 for j in 1:n]
        plus, minus = family(p .+ e), family(p .- e)
        for (i, x) in enumerate(xs)
            G[i, k] = (Float64(sdf(plus, x)) - Float64(sdf(minus, x))) / (2 * step)
        end
    end
    return d, G
end

function sdf_with_gradient(family::FourierBody, p::AbstractVector{<:Real}, xs::AbstractVector{<:SVector};
                           step::Real = 1e-6)
    shape = family(p)
    d = [Float64(sdf(shape, x)) for x in xs]
    G = zeros(length(xs), length(p))
    for (i, x) in enumerate(xs)
        G[i, :] .= sdf_parameter_gradient(shape, x)
    end
    return d, G
end

# ---------------------------------------------------------------------------------------
# 設計: パラメータから流れの計算への写像
# ---------------------------------------------------------------------------------------

"""
    ShapeDesign(family, sim; grid = Grid(size(sim)), width = 1, αmax = 1.5, step = 1e-6)

形状の族 `family`(パラメータのベクトル `p` を受けて形状を返す。たとえば [`FourierBody`](@ref))を、
流れの計算に渡す写像。`sim` は物体を置かない計算(流路の壁と開境界だけ)で、そのただの流体節点が
物体を置ける領域になる。`grid` は形状の座標と節点の対応(`Simulation` の `grid` と同じもの)。

- 経路A(平滑な多孔度): [`body_fraction`](@ref)、[`inverse_permeability`](@ref)、[`design_gradient`](@ref)。
  `width` は指示関数 `χ = (1 - tanh(d/ε))/2` の幅 `ε`(格子単位)、`αmax` は物体の中の逆透過率(`< 2`)
- 経路B(壁までの距離): [`body_mask`](@ref)、[`wall_distances`](@ref)、[`wall_distance_gradient`](@ref)

`step` は SDF のパラメータ微分を中心差分で求めるときの刻み幅(`FourierBody` では使わない)。
"""
struct ShapeDesign{D,F,G<:Grid{D}}
    family::F
    grid::G
    active::Array{Bool,D}
    width::Float64
    αmax::Float64
    step::Float64
end

function ShapeDesign(family, sim::Simulation{D}; grid::Grid{D} = Grid(size(sim)), width::Real = 1,
                     αmax::Real = 1.5, step::Real = 1e-6) where {D}
    size(grid) == size(sim) || throw(ArgumentError("grid の節点数 $(size(grid)) が計算領域 $(size(sim)) と一致しません"))
    width > 0 && isfinite(width) || throw(ArgumentError("width は正の有限の値にしてください: $width"))
    0 <= αmax < 2 || throw(ArgumentError("αmax は 0 ≤ αmax < 2 の範囲で指定してください: $αmax"))
    step > 0 || throw(ArgumentError("step は正にしてください: $step"))
    active = Array(sim.flags) .== FLUID
    return ShapeDesign{D,typeof(family),typeof(grid)}(family, grid, active, Float64(width), Float64(αmax),
                                                      Float64(step))
end

Base.size(design::ShapeDesign) = size(design.active)

function Base.show(io::IO, design::ShapeDesign)
    print(io, "ShapeDesign(", join(size(design), "×"), ", ", nameof(typeof(design.family)), ", ε = ",
          design.width, ", αmax = ", design.αmax, ")")
end

# 指示関数の値が丸め誤差より小さくなる範囲(|d/ε| > 20 では sech² < 1e-17)の外は計算しない。
const _SMOOTH_CUTOFF = 20.0

# 設計領域の節点の位置と添字。
_nodes(design::ShapeDesign) = [I for I in CartesianIndices(design.active) if design.active[I]]
_points(design::ShapeDesign, nodes) = [SVector{length(Tuple(I)),Float64}(position(design.grid, I)) for I in nodes]

"""
    body_fraction(design, p)

経路Aの、節点ごとの物体の割合 `χ = (1 - tanh(d/ε))/2`(`d` はパラメータ `p` の形状の SDF)。
物体の中で 1、外で 0。設計領域の外(流路の壁、開境界)では 0。
"""
function body_fraction(design::ShapeDesign, p::AbstractVector{<:Real})
    shape = design.family(p)
    χ = zeros(size(design))
    ε = design.width
    for I in CartesianIndices(χ)
        design.active[I] || continue
        χ[I] = (1 - tanh(Float64(sdf(shape, position(design.grid, I))) / ε)) / 2
    end
    return χ
end

"""
    inverse_permeability(design::ShapeDesign, p)

経路Aの逆透過率 `α = αmax χ`([`body_fraction`](@ref))。`Simulation` の `brinkman` や
[`set_inverse_permeability!`](@ref) に渡す。

開境界の節点では 0 にする(設計領域の外)。物体が開境界に近いと、開境界の隣で `χ` が 0 にならず、
指示関数が途中で切れる。物体は開境界から `20 ε` 以上離すとよい。
"""
inverse_permeability(design::ShapeDesign, p::AbstractVector{<:Real}) = design.αmax .* body_fraction(design, p)

"""
    body_area(design, p)

経路Aの物体の面積(体積) `Σ χ × spacing^D`。指示関数で滑らかにしたぶん、形状の面積
(`FourierShape` では `π radius²`)より大きい。厳密な SDF なら、2次元の閉曲線で `(π² ε²/24) ∮ κ ds =
π³ ε²/12`(`κ` は曲率)だけ大きく、`ε²` の次数までは形によらない(円では `π (R² + π² ε²/12)`)。
`FourierShape` の SDF は表面から離れると距離からずれるので、形によって少し変わる。
"""
body_area(design::ShapeDesign{D}, p::AbstractVector{<:Real}) where {D} =
    sum(body_fraction(design, p)) * Float64(design.grid.spacing)^D

"""
    design_gradient(design::ShapeDesign, p, gα)

逆透過率についての感度 `gα`(随伴の `brinkman_field`)を、形状のパラメータ `p` についての勾配に直す:

    dJ/dp = Σ_I gα[I] ∂α_I/∂p,      ∂α/∂p = -(αmax / 2ε) sech²(d/ε) ∂d/∂p

`∂d/∂p` は [`FourierBody`](@ref) では手で書いた式、それ以外の族では中心差分。
"""
function design_gradient(design::ShapeDesign{D}, p::AbstractVector{<:Real},
                         gα::AbstractArray{<:Real,D}) where {D}
    size(gα) == size(design) || throw(ArgumentError(
        "gα の大きさ $(size(gα)) が設計領域 $(size(design)) と一致しません"))
    shape = design.family(p)
    ε = design.width
    ## 指示関数が変わる帯の中の節点だけ
    nodes = [I for I in _nodes(design) if abs(Float64(sdf(shape, position(design.grid, I)))) < _SMOOTH_CUTOFF * ε]
    grad = zeros(length(p))
    isempty(nodes) && return grad
    d, G = sdf_with_gradient(design.family, p, _points(design, nodes); step = design.step)
    for (i, I) in enumerate(nodes)
        dα = -design.αmax / (2ε) * sech(d[i] / ε)^2
        for k in eachindex(grad)
            grad[k] += Float64(gα[I]) * dα * G[i, k]
        end
    end
    return grad
end

# ---------------------------------------------------------------------------------------
# 経路B: 壁までの距離
# ---------------------------------------------------------------------------------------

"""
    body_mask(design, p)

経路Bの物体の固体節点: 設計領域の中で、パラメータ `p` の形状の SDF が負の節点(`solid_mask` と同じ規約)。
"""
function body_mask(design::ShapeDesign, p::AbstractVector{<:Real})
    shape = design.family(p)
    return Bool[design.active[I] && sdf(shape, position(design.grid, I)) < 0 for I in CartesianIndices(design.active)]
end

# 補間bounce-backの計算 `sim` の固体節点の配置が、パラメータ `p` の形状と合っているか。
function _check_layout(design::ShapeDesign, p, sim::Simulation)
    isempty(sim.qw) && throw(ArgumentError("sim は補間bounce-back(shape)の計算にしてください"))
    size(sim) == size(design) || throw(ArgumentError(
        "計算領域 $(size(sim)) が設計領域 $(size(design)) と一致しません"))
    flags = Array(sim.flags)
    shape = design.family(p)
    for I in CartesianIndices(flags)
        inside = sdf(shape, position(design.grid, I)) < 0
        if design.active[I]
            inside == (flags[I] == SOLID) || throw(ArgumentError(
                "固体節点の配置がパラメータの形状と合いません(節点 $(Tuple(I)))。配置が変わったら " *
                "Simulation を作り直してください"))
        else
            inside && throw(ArgumentError("形状が設計領域の外の節点 $(Tuple(I)) にかかっています"))
        end
    end
    return flags
end

# 物体へ向かうリンク `(I, q)`(`I` は固体でない節点、上流 `I - c_q` が物体の固体節点)。
function _body_links(design::ShapeDesign{D}, flags::Array{UInt8,D}, lat::AbstractLattice{D,Q}) where {D,Q}
    c = velocities(lat)
    sz = size(flags)
    links = Tuple{CartesianIndex{D},Int}[]
    for I in CartesianIndices(flags)
        flags[I] == SOLID && continue
        for q in 2:Q
            J = upstream(I, c[q], sz)
            flags[J] == SOLID && design.active[J] && push!(links, (I, q))
        end
    end
    return links
end

"""
    wall_distances(design, p, sim)

経路Bの、パラメータ `p` の形状での壁までの距離。`sim`(補間bounce-backの計算)の `qw` と同じ形の配列で、
物体へ向かうリンクだけを `p` の形状で計算し直す(ほかのリンクは `sim.qw` のまま)。
`adjoint_gradient`、`forward_objective`、`wall_force_objective` の `wall_distance` に渡せる。

固体節点の配置は `sim` のまま変えないので、`p` の形状の配置([`body_mask`](@ref))が `sim` と違えば
`ArgumentError`。
"""
function wall_distances(design::ShapeDesign{D}, p::AbstractVector{<:Real}, sim::Simulation{D,Q,T}) where {D,Q,T}
    flags = _check_layout(design, p, sim)
    shape = design.family(p)
    c = velocities(sim.lattice)
    qw = Array(sim.qw)
    for (I, q) in _body_links(design, flags, sim.lattice)
        t = wall_distance(shape, SVector{D,Float64}(position(design.grid, I)), -c[q], Float64(design.grid.spacing))
        t <= 1 || throw(ArgumentError("節点 $(Tuple(I)) の方向 $q のリンクで壁が見つかりません"))
        qw[I, q] = T(t)
    end
    return qw
end

"""
    wall_distance_gradient(design, p, sim, gq; step = 1e-6)

壁までの距離についての感度 `gq`(随伴の `wall_distance_field`)を、形状のパラメータ `p` についての
勾配に直す(経路B)。物体へ向かうリンク `(I, q)` の距離 `t = qw[I, q]` は、壁の点
`x* = x_I - t c_q Δ` で `d(x*; p) = 0` を満たすので、陰関数の定理から

    ∂t/∂p = -(∂d/∂p)(x*) / (d/dt) d(x_I - t c_q Δ)

`∂d/∂p` は [`design_gradient`](@ref) と同じ方法、リンクに沿った微分は刻み幅 `step`(リンクの長さに
対する比)の中心差分。固体節点の配置を固定したときの勾配で、配置が変わるところでは目的関数が跳ぶ。
"""
function wall_distance_gradient(design::ShapeDesign{D}, p::AbstractVector{<:Real}, sim::Simulation{D,Q},
                                gq::AbstractArray{<:Real}; step::Real = 1e-6) where {D,Q}
    size(gq) == size(sim.qw) || throw(ArgumentError(
        "gq の大きさ $(size(gq)) が壁までの距離の配列 $(size(sim.qw)) と一致しません"))
    qw = wall_distances(design, p, sim)
    links = _body_links(design, Array(sim.flags), sim.lattice)
    shape = design.family(p)
    c = velocities(sim.lattice)
    h = Float64(design.grid.spacing)
    xs = SVector{D,Float64}[]
    slopes = Float64[]
    for (I, q) in links
        x = SVector{D,Float64}(position(design.grid, I))
        link = -SVector{D,Float64}(c[q]) * h
        t = Float64(qw[I, q])
        push!(xs, x + t * link)
        push!(slopes, (Float64(sdf(shape, x + (t + step) * link)) - Float64(sdf(shape, x + (t - step) * link))) / (2step))
    end
    grad = zeros(length(p))
    isempty(links) && return grad
    _, G = sdf_with_gradient(design.family, p, xs; step = design.step)
    for (i, (I, q)) in enumerate(links)
        for k in eachindex(grad)
            grad[k] -= Float64(gq[I, q]) * G[i, k] / slopes[i]
        end
    end
    return grad
end

export FourierShape, FourierBody, surface_radius, sdf_parameter_gradient, sdf_with_gradient
export ShapeDesign, body_fraction, body_area, body_mask, wall_distances, wall_distance_gradient
