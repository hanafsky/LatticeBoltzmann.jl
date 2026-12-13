# トポロジー最適化の部品(issue #49、#50)。
#
# 設計変数 `γ ∈ [0, 1]`(1 が流体、0 が固体)から逆透過率 `α` までを、3つの写像の合成で作る。
#
#     γ  →  γ̃ = 密度フィルタ(γ)  →  γ̄ = Heaviside 射影(γ̃)  →  α = α_max q (1 - γ̄) / (q + γ̄)
#
# - 密度フィルタ: 半径 `R` の線形(円錐)の重みでの加重平均。細かすぎる構造と市松模様を抑える
#   (Bruns & Tortorelli, Comput. Methods Appl. Mech. Engrg. 190, 3443 (2001);
#   Bourdin, Int. J. Numer. Meth. Engng 50, 2143 (2001))
# - Heaviside 射影: tanh による滑らかな階段関数。フィルタでぼけた中間の値を 0 と 1 に寄せる
#   (Wang, Lazarov & Sigmund, Struct. Multidisc. Optim. 43, 767 (2011))
# - 補間: Borrvall & Petersson, Int. J. Numer. Meth. Fluids 41, 77 (2003) の有理式
#
# 随伴が返すのは `α` についての感度(`brinkman_field`)なので、それぞれの写像の転置を逆順に掛けて
# `γ` についての感度に直す([`design_gradient`](@ref))。転置はすべて手書き。
#
# 更新則は MMA(Svanberg, Int. J. Numer. Meth. Engng 24, 359 (1987))を、制約1本の場合に限って
# 論文から実装した。

# ---------------------------------------------------------------------------------------
# 射影と補間(節点ごと)
# ---------------------------------------------------------------------------------------

"""
    heaviside_projection(x, β, η = 0.5)

tanh による滑らかな Heaviside 射影

    (tanh(β η) + tanh(β (x - η))) / (tanh(β η) + tanh(β (1 - η)))

`x = 0` で 0、`x = 1` で 1。`β` が大きいほど、しきい値 `η` での階段に近づく。`β → 0` では恒等写像
(`β ≤ 1e-8` は恒等写像として扱う)。
"""
function heaviside_projection(x::Real, β::Real, η::Real = 0.5)
    β <= 1e-8 && return float(x)
    return (tanh(β * η) + tanh(β * (x - η))) / (tanh(β * η) + tanh(β * (1 - η)))
end

"""
    heaviside_projection_derivative(x, β, η = 0.5)

[`heaviside_projection`](@ref) の `x` についての導関数。
"""
function heaviside_projection_derivative(x::Real, β::Real, η::Real = 0.5)
    β <= 1e-8 && return one(float(x))
    return β * sech(β * (x - η))^2 / (tanh(β * η) + tanh(β * (1 - η)))
end

"""
    brinkman_interpolation(γ, αmax, q = 0.1)

設計変数(1 が流体、0 が固体)から逆透過率への補間 `α = αmax q (1 - γ) / (q + γ)`
(Borrvall & Petersson 2003)。`γ = 1` で 0、`γ = 0` で `αmax`。`q` が小さいほど、中間の `γ` での
抵抗が小さくなる(曲線が下に凸になる)。
"""
brinkman_interpolation(γ::Real, αmax::Real, q::Real = 0.1) = αmax * q * (1 - γ) / (q + γ)

"""
    brinkman_interpolation_derivative(γ, αmax, q = 0.1)

[`brinkman_interpolation`](@ref) の `γ` についての導関数。
"""
brinkman_interpolation_derivative(γ::Real, αmax::Real, q::Real = 0.1) = -αmax * q * (1 + q) / (q + γ)^2

# ---------------------------------------------------------------------------------------
# 密度フィルタ
# ---------------------------------------------------------------------------------------

"""
    DensityFilter(active, radius; periodic = false)

半径 `radius`(格子単位)の線形(円錐)の密度フィルタ。`active`(`Bool` の配列)が真の節点
(設計領域)だけで平均を取る:

    x̃_i = Σ_j w_ij x_j / Σ_j w_ij,      w_ij = max(0, R - |x_i - x_j|)

和は `active` な節点 `j` についてで、壁の近くでは届く節点だけで正規化する。`active` でない節点の
値はそのまま返す。`periodic` は領域の端を周期としてつなぐか(`Bool` か、軸ごとのタプル)。

[`filter_density`](@ref) で掛け、[`filter_density_transpose`](@ref) で感度を戻す。
"""
struct DensityFilter{D}
    radius::Float64
    active::Array{Bool,D}
    periodic::NTuple{D,Bool}
    offsets::Vector{CartesianIndex{D}}
    weights::Vector{Float64}
    ## 節点ごとの重みの和 Σ_j w_ij
    normalization::Array{Float64,D}
end

function DensityFilter(active::AbstractArray{Bool,D}, radius::Real; periodic = false) where {D}
    isfinite(radius) && radius > 0 || throw(ArgumentError("radius は正の有限の値にしてください: $radius"))
    per = periodic isa Bool ? ntuple(_ -> periodic, Val(D)) : NTuple{D,Bool}(periodic)
    R = Float64(radius)
    n = ceil(Int, R) - 1
    offsets, weights = CartesianIndex{D}[], Float64[]
    for O in CartesianIndices(ntuple(_ -> -n:n, Val(D)))
        w = R - sqrt(sum(abs2, Tuple(O)))
        w > 0 || continue
        push!(offsets, O)
        push!(weights, w)
    end
    act = Array{Bool,D}(active)
    filter = DensityFilter{D}(R, act, per, offsets, weights, zeros(size(act)))
    for I in CartesianIndices(act)
        act[I] || continue
        for k in eachindex(offsets)
            J = _filter_neighbor(filter, I, k)
            J === nothing || (filter.normalization[I] += weights[k])
        end
    end
    return filter
end

# `I + offsets[k]`。領域の外か、`active` でない節点なら `nothing`。
function _filter_neighbor(filter::DensityFilter{D}, I::CartesianIndex{D}, k::Int) where {D}
    sz = size(filter.active)
    O = filter.offsets[k]
    J = ntuple(Val(D)) do d
        j = I[d] + O[d]
        filter.periodic[d] ? mod1(j, sz[d]) : j
    end
    all(d -> 1 <= J[d] <= sz[d], 1:D) || return nothing
    JI = CartesianIndex(J)
    return filter.active[JI] ? JI : nothing
end

function _check_filter_size(filter::DensityFilter, x::AbstractArray)
    size(x) == size(filter.active) || throw(ArgumentError(
        "配列の大きさ $(size(x)) がフィルタの領域 $(size(filter.active)) と一致しません"))
    return nothing
end

"""
    filter_density(filter, x)

密度フィルタを掛けた配列を返す([`DensityFilter`](@ref))。
"""
function filter_density(filter::DensityFilter{D}, x::AbstractArray{<:Real,D}) where {D}
    _check_filter_size(filter, x)
    out = Array{Float64,D}(x)
    for I in CartesianIndices(filter.active)
        filter.active[I] || continue
        s = 0.0
        for k in eachindex(filter.offsets)
            J = _filter_neighbor(filter, I, k)
            J === nothing || (s += filter.weights[k] * Float64(x[J]))
        end
        out[I] = s / filter.normalization[I]
    end
    return out
end

"""
    filter_density_transpose(filter, g)

密度フィルタの転置。フィルタ後の値についての感度 `g` を、フィルタ前の値についての感度に直す:
`⟨filter_density(filter, x), g⟩ = ⟨x, filter_density_transpose(filter, g)⟩`。
"""
function filter_density_transpose(filter::DensityFilter{D}, g::AbstractArray{<:Real,D}) where {D}
    _check_filter_size(filter, g)
    out = Array{Float64,D}(g)
    for I in CartesianIndices(filter.active)
        filter.active[I] && (out[I] = 0.0)
    end
    for I in CartesianIndices(filter.active)
        filter.active[I] || continue
        gi = Float64(g[I]) / filter.normalization[I]
        for k in eachindex(filter.offsets)
            J = _filter_neighbor(filter, I, k)
            J === nothing || (out[J] += filter.weights[k] * gi)
        end
    end
    return out
end

# ---------------------------------------------------------------------------------------
# 設計変数から逆透過率まで
# ---------------------------------------------------------------------------------------

"""
    TopologyDesign(active; radius, αmax, q = 0.1, β = 1, η = 0.5, fluid = nothing, solid = nothing,
                   periodic = false)
    TopologyDesign(sim; kwargs...)

設計変数 `γ`(格子と同じ寸法の配列。1 が流体、0 が固体)から逆透過率 `α` への写像。

- `active`: 設計領域(`Bool` の配列)。`Simulation` を渡すと、ただの流体節点(固体節点でも開境界の
  節点でもない節点)になる。設計領域の外では `α = 0`
- `radius`: 密度フィルタの半径([`DensityFilter`](@ref))
- `αmax`、`q`: 補間([`brinkman_interpolation`](@ref))。`αmax < 2`
- `β`、`η`: 射影([`heaviside_projection`](@ref))
- `fluid`、`solid`: 設計しない節点(`Bool` の配列か、添字を受ける関数)。`fluid` は流体(`γ = 1`)に、
  `solid` は固体(`γ = 0`、`α = αmax`)に固定する。流入と流出の近くを流体に固定するのに使う。
  固定した節点も密度フィルタには加わる(まわりの設計変数に影響する)

`β`、`η`、`αmax`、`q` はあとから書き換えられる(`design.β = 4` のように。射影を段階的に鋭くする
continuation に使う)。

[`physical_density`](@ref)、[`inverse_permeability`](@ref)、[`design_gradient`](@ref)、
[`volume_fraction`](@ref)、[`volume_gradient`](@ref) で使う。
"""
mutable struct TopologyDesign{D}
    const filter::DensityFilter{D}
    const fluid::Array{Bool,D}
    const solid::Array{Bool,D}
    αmax::Float64
    q::Float64
    β::Float64
    η::Float64
end

function TopologyDesign(active::AbstractArray{Bool,D}; radius::Real, αmax::Real, q::Real = 0.1,
                        β::Real = 1, η::Real = 0.5, fluid = nothing, solid = nothing,
                        periodic = false) where {D}
    0 <= αmax < 2 || throw(ArgumentError("αmax は 0 ≤ αmax < 2 の範囲で指定してください: $αmax"))
    q > 0 && isfinite(q) || throw(ArgumentError("q は正の有限の値にしてください: $q"))
    β >= 0 && isfinite(β) || throw(ArgumentError("β は0以上の有限の値にしてください: $β"))
    any(active) || throw(ArgumentError("設計領域(active)に節点がありません"))
    0 < η < 1 || throw(ArgumentError("η は 0 < η < 1 の範囲で指定してください: $η"))
    filter = DensityFilter(active, radius; periodic)
    mask(m) = Bool[filter.active[I] && m !== nothing && Bool(_at(m, I)) for I in CartesianIndices(filter.active)]
    for m in (fluid, solid)
        m isa AbstractArray && size(m) != size(active) && throw(ArgumentError(
            "fluid、solid の大きさ $(size(m)) が設計領域 $(size(active)) と一致しません"))
    end
    fl, so = mask(fluid), mask(solid)
    any(fl .& so) && throw(ArgumentError("fluid と solid の両方に入っている節点があります"))
    return TopologyDesign{D}(filter, fl, so, Float64(αmax), Float64(q), Float64(β), Float64(η))
end

TopologyDesign(sim::Simulation; kwargs...) = TopologyDesign(Array(sim.flags) .== FLUID; kwargs...)

Base.size(design::TopologyDesign) = size(design.filter.active)

function Base.show(io::IO, design::TopologyDesign)
    print(io, "TopologyDesign(", join(size(design), "×"), ", 設計節点 ", count(_free(design)),
          ", R = ", design.filter.radius, ", αmax = ", design.αmax, ", q = ", design.q, ", β = ",
          design.β, ", η = ", design.η, ")")
end

# 動かせる設計変数(設計領域の中で、固定していない節点)。
_free(design::TopologyDesign) = design.filter.active .& .!design.fluid .& .!design.solid

function _check_design_size(design::TopologyDesign, x::AbstractArray)
    size(x) == size(design) || throw(ArgumentError(
        "配列の大きさ $(size(x)) が設計領域 $(size(design)) と一致しません"))
    return nothing
end

# 固定した節点の値を入れた写し。
function _fixed(design::TopologyDesign{D}, γ::AbstractArray{<:Real,D}) where {D}
    x = Array{Float64,D}(γ)
    x[design.fluid] .= 1.0
    x[design.solid] .= 0.0
    return x
end

"""
    filtered_density(design, γ)

設計変数に密度フィルタを掛けたもの `γ̃`(固定した節点の値を入れてから掛ける)。
"""
function filtered_density(design::TopologyDesign, γ::AbstractArray{<:Real})
    _check_design_size(design, γ)
    return filter_density(design.filter, _fixed(design, γ))
end

"""
    physical_density(design, γ)

フィルタと射影を通した密度 `γ̄`(1 が流体、0 が固体)。逆透過率を決めるのはこの値。
固定した節点では 1(`fluid`)か 0(`solid`)。設計領域の外の節点は `γ` のまま。
"""
function physical_density(design::TopologyDesign, γ::AbstractArray{<:Real})
    x = filtered_density(design, γ)
    for I in CartesianIndices(x)
        design.filter.active[I] || continue
        x[I] = design.fluid[I] ? 1.0 : design.solid[I] ? 0.0 : heaviside_projection(x[I], design.β, design.η)
    end
    return x
end

"""
    inverse_permeability(design, γ)

設計変数 `γ` から作った節点ごとの逆透過率 `α`(`Simulation` の `brinkman` や
[`set_inverse_permeability!`](@ref) に渡す)。設計領域の外では 0。
"""
function inverse_permeability(design::TopologyDesign, γ::AbstractArray{<:Real})
    x = physical_density(design, γ)
    for I in CartesianIndices(x)
        x[I] = design.filter.active[I] ? brinkman_interpolation(x[I], design.αmax, design.q) : 0.0
    end
    return x
end

# 射影後の密度についての感度 `g` を、設計変数についての感度に直す(射影とフィルタの転置)。
function _density_pullback(design::TopologyDesign{D}, γ::AbstractArray{<:Real,D},
                           g::Array{Float64,D}) where {D}
    x = filtered_density(design, γ)
    free = _free(design)
    for I in CartesianIndices(g)
        g[I] = free[I] ? g[I] * heaviside_projection_derivative(x[I], design.β, design.η) : 0.0
    end
    out = filter_density_transpose(design.filter, g)
    for I in CartesianIndices(out)
        free[I] || (out[I] = 0.0)
    end
    return out
end

"""
    design_gradient(design, γ, gα)

逆透過率についての感度 `gα`(随伴の `brinkman_field`)を、設計変数 `γ` についての感度に直す。
補間、射影、密度フィルタの転置を順に掛ける。設計領域の外と固定した節点ではゼロ。
"""
function design_gradient(design::TopologyDesign{D}, γ::AbstractArray{<:Real,D},
                         gα::AbstractArray{<:Real,D}) where {D}
    _check_design_size(design, γ)
    _check_design_size(design, gα)
    x = physical_density(design, γ)
    g = zeros(size(design))
    for I in CartesianIndices(g)
        design.filter.active[I] || continue
        g[I] = Float64(gα[I]) * brinkman_interpolation_derivative(x[I], design.αmax, design.q)
    end
    return _density_pullback(design, γ, g)
end

"""
    volume_fraction(design, γ)

流体の体積率: 設計領域での `physical_density` の平均(固定した節点も数える)。
"""
function volume_fraction(design::TopologyDesign, γ::AbstractArray{<:Real})
    x = physical_density(design, γ)
    return sum(x[design.filter.active]) / count(design.filter.active)
end

"""
    volume_gradient(design, γ)

[`volume_fraction`](@ref) の設計変数 `γ` についての勾配。
"""
function volume_gradient(design::TopologyDesign, γ::AbstractArray{<:Real})
    _check_design_size(design, γ)
    g = zeros(size(design))
    g[design.filter.active] .= 1 / count(design.filter.active)
    return _density_pullback(design, γ, g)
end

# ---------------------------------------------------------------------------------------
# MMA(制約1本)
# ---------------------------------------------------------------------------------------

"""
    MMA(n; move = 0.2, asyinit = 0.5, asydecr = 0.7, asyincr = 1.2)

Method of Moving Asymptotes(Svanberg, Int. J. Numer. Meth. Engng 24, 359 (1987))の状態。
設計変数 `n` 個、不等式制約1本(`g(x) ≤ 0`)の問題に限った実装。[`mma_update!`](@ref) で1回更新する。

- `move`: 1回の更新で動かせる幅(変数の範囲に対する比)
- `asyinit`: はじめの2回の漸近線の位置(現在の値からの距離。変数の範囲に対する比)
- `asydecr`、`asyincr`: 変数が振動したとき・同じ向きに動き続けたときに、漸近線までの距離に掛ける倍率
  (Svanberg の後年の版の経験則)。漸近線までの距離は、変数の範囲の 0.01 倍から 10 倍に収める

目的関数の近似は、勾配の符号の側の項だけを持つ(逆側には凸に保つための小さな項しか入れない)ので、
変数ごとにほぼ単調で、変数は毎回、動ける範囲の端の近くまで動く。制約が効いている変数は
双対変数を通して決まるので速く収束するが、制約が効かない内点の最小値には、漸近線の最小幅
(範囲の 1%)の精度でしか近づかない。
"""
mutable struct MMA
    const n::Int
    const move::Float64
    const asyinit::Float64
    const asydecr::Float64
    const asyincr::Float64
    iteration::Int
    const xold1::Vector{Float64}
    const xold2::Vector{Float64}
    const low::Vector{Float64}
    const upp::Vector{Float64}
end

function MMA(n::Integer; move::Real = 0.2, asyinit::Real = 0.5, asydecr::Real = 0.7,
             asyincr::Real = 1.2)
    n >= 1 || throw(ArgumentError("変数の数は1以上にしてください: $n"))
    0 < move <= 1 || throw(ArgumentError("move は 0 < move ≤ 1 の範囲で指定してください: $move"))
    return MMA(Int(n), Float64(move), Float64(asyinit), Float64(asydecr), Float64(asyincr), 0,
               zeros(n), zeros(n), zeros(n), zeros(n))
end

# 双対変数 `λ` を与えたときの部分問題の解を `xnew` に書き、制約の近似 `g̃(xnew)` を返す。
function _mma_primal!(xnew, x, λ, p0, q0, p1, q1, low, upp, a, b, g)
    gt = g
    for j in eachindex(xnew)
        P, Q = p0[j] + λ * p1[j], q0[j] + λ * q1[j]
        sp, sq = sqrt(P), sqrt(Q)
        xj = sp + sq > 0 ? (sp * low[j] + sq * upp[j]) / (sp + sq) : Float64(x[j])
        xj = clamp(xj, a[j], b[j])
        xnew[j] = xj
        gt += p1[j] * (1 / (upp[j] - xj) - 1 / (upp[j] - x[j])) +
              q1[j] * (1 / (xj - low[j]) - 1 / (x[j] - low[j]))
    end
    return gt
end

"""
    mma_update!(opt, x, df0, g, dg; lower = 0, upper = 1) -> λ

MMA の更新を1回行って `x` を書き換える。`df0` は目的関数の勾配、`g` は制約の値(`g ≤ 0` が許容)、
`dg` は制約の勾配(どれも `x` と同じ形)。`lower`、`upper` は変数の範囲。戻り値は制約の双対変数。

目的関数と制約を、変数ごとの漸近線 `L_j < x_j < U_j` を使った凸な近似

    Σ_j p_j / (U_j - x_j) + q_j / (x_j - L_j) + 定数

に置き換え、その部分問題を解く。変数ごとに分離しているので、双対変数 `λ` を決めれば解は閉じた式で
求まり、制約の近似は `λ` について単調に減る。`λ` は二分法で決める。勾配がゼロの変数は動かない。

変数の動ける範囲では制約の近似を満たせないとき(制約を破った点から始めて、1回では戻れないとき)は、
制約の近似がいちばん小さくなる点へ動く。制約の勾配がすべてゼロなら、制約は無いものとして扱う。
勾配や制約の値が有限でなければ `ArgumentError`。
"""
function mma_update!(opt::MMA, x::AbstractArray{<:Real}, df0::AbstractArray{<:Real}, g::Real,
                     dg::AbstractArray{<:Real}; lower::Real = 0, upper::Real = 1)
    n = opt.n
    length(x) == n && length(df0) == n && length(dg) == n ||
        throw(ArgumentError("x、df0、dg の長さが MMA の変数の数 $n と一致しません"))
    upper > lower || throw(ArgumentError("upper は lower より大きくしてください"))
    isfinite(g) && all(isfinite, df0) && all(isfinite, dg) ||
        throw(ArgumentError("勾配と制約の値は有限にしてください(感度に NaN や Inf が入っています)"))
    range = Float64(upper - lower)
    low, upp = opt.low, opt.upp
    opt.iteration += 1
    ## 漸近線
    for j in 1:n
        xj = Float64(x[j])
        if opt.iteration <= 2
            low[j], upp[j] = xj - opt.asyinit * range, xj + opt.asyinit * range
        else
            sign = (xj - opt.xold1[j]) * (opt.xold1[j] - opt.xold2[j])
            factor = sign < 0 ? opt.asydecr : sign > 0 ? opt.asyincr : 1.0
            dl = clamp(factor * (opt.xold1[j] - low[j]), 0.01 * range, 10 * range)
            du = clamp(factor * (upp[j] - opt.xold1[j]), 0.01 * range, 10 * range)
            low[j], upp[j] = xj - dl, xj + du
        end
    end
    ## 部分問題の係数と、変数の動ける範囲
    p0, q0, p1, q1 = zeros(n), zeros(n), zeros(n), zeros(n)
    a, b = zeros(n), zeros(n)
    ## 目的関数の近似を狭義凸に保つ小さな項(勾配の大きさに対する比で入れる)
    ε = max(1e-6 * maximum(abs, df0; init = 0.0), 1e-30)
    for j in 1:n
        xj = Float64(x[j])
        ux, xl = upp[j] - xj, xj - low[j]
        d0, d1 = Float64(df0[j]), Float64(dg[j])
        p0[j] = ux^2 * (max(d0, 0.0) + ε)
        q0[j] = xl^2 * (max(-d0, 0.0) + ε)
        p1[j] = ux^2 * max(d1, 0.0)
        q1[j] = xl^2 * max(-d1, 0.0)
        a[j] = max(lower, low[j] + 0.1 * xl, xj - opt.move * range)
        b[j] = min(upper, upp[j] - 0.1 * ux, xj + opt.move * range)
        ## 範囲の外から始まった変数は、範囲の端へ動けるようにする
        a[j], b[j] = min(a[j], b[j]), max(a[j], b[j])
    end
    xnew = zeros(n)
    xv = Float64[x[j] for j in 1:n]
    λ = 0.0
    dgmax = maximum(abs, dg; init = 0.0)
    if _mma_primal!(xnew, xv, 0.0, p0, q0, p1, q1, low, upp, a, b, Float64(g)) > 0 && dgmax > 0
        ## 制約が効く。g̃(x(λ)) = 0 になる λ を二分法で探す
        hi = max(maximum(abs, df0; init = 0.0), ε) / dgmax
        lo = 0.0
        doublings = 0
        ## 動ける範囲で制約を満たせないときは、λ を大きくしても g̃ > 0 のまま。有限の λ で打ち切る
        ## (そのときの解は、制約の近似をいちばん小さくする点にほぼ一致する)
        while _mma_primal!(xnew, xv, hi, p0, q0, p1, q1, low, upp, a, b, Float64(g)) > 0 &&
              doublings < 60 && isfinite(2 * hi)
            lo, hi = hi, 2 * hi
            doublings += 1
        end
        for _ in 1:200
            hi - lo <= 1e-12 * hi && break
            mid = (lo + hi) / 2
            if _mma_primal!(xnew, xv, mid, p0, q0, p1, q1, low, upp, a, b, Float64(g)) > 0
                lo = mid
            else
                hi = mid
            end
        end
        λ = hi
        ## 許容側の端で解を確定する(動ける範囲で制約を満たせないときは、打ち切った λ での解)
        _mma_primal!(xnew, xv, λ, p0, q0, p1, q1, low, upp, a, b, Float64(g))
    end
    copyto!(opt.xold2, opt.xold1)
    copyto!(opt.xold1, xv)
    for j in 1:n
        x[j] = xnew[j]
    end
    return λ
end

# ---------------------------------------------------------------------------------------
# 定常状態と最適化のループ
# ---------------------------------------------------------------------------------------

"""
    steady_state!(sim; tol = 1e-10, maxsteps = 1_000_000, check = 100)

Advance `sim` to a steady state. Every `check` steps, test whether the change of the distributions over one
step (maximum norm) is at most `tol × max|f|` (the distributions are stored with the weights subtracted, so
they are zero at rest). Only for `streaming = TwoGrid()`.

Before the step that is measured, the distributions are replaced by the average of the last two steps. This
removes the period-2 component (eigenvalue close to -1) that a density boundary (`density_bc`) leaves near the
outlet: its amplitude is set by the initial transient and hardly decays (`1 - |λ|` ranges from about 1e-10 to
1e-3 depending on `U/ν` at the outlet), so without the average the one-step change stalls far above `tol`
(issue #79). The average is taken only in chunks of at least 2 steps: with `check = 1` the period-2 component
is not removed. The average does not move a steady state. The
change is measured over the step after the average, so a converged state is a fixed point of one step to
within `tol`: a period-2 oscillation is never mistaken for convergence. Since the average damps period-2
components, a steady state that is unstable to such a component in plain time stepping may still be reached. The
intermediate states are not a time-accurate history (each average shifts the state by half a step), so do not
use `steady_state!` to advance by a given number of physical steps.

Returns `(; steps, residual, converged)`: the number of steps taken, the last relative change, and whether it
converged.
"""
function steady_state!(sim::Simulation; tol::Real = 1e-10, maxsteps::Integer = 1_000_000,
                       check::Integer = 100)
    sim.streaming isa TwoGrid ||
        throw(ArgumentError("steady_state! は streaming = TwoGrid() の計算でだけ使えます"))
    check >= 1 || throw(ArgumentError("check は1以上にしてください: $check"))
    steps, residual, converged = 0, Inf, false
    while steps < maxsteps && !converged
        n = min(check, maxsteps - steps)
        if n >= 2
            step!(sim, n - 1)
            ## With the two-grid pull, the previous step's distributions are still in the scratch array.
            ## Averaging two consecutive steps removes the period-2 component (issue #79).
            sim.f .= (sim.f .+ sim.ftmp) ./ 2
            step!(sim, 1)
        else
            step!(sim, n)
        end
        steps += n
        change, scale = Float64(_maxdiff(sim.f, sim.ftmp)), Float64(_maxabs(sim.f))
        isfinite(change) || throw(ErrorException("計算が発散しました($(sim.nsteps) ステップ)"))
        residual = change / max(scale, floatmin(Float64))
        converged = residual <= tol
    end
    return (; steps, residual, converged)
end

"""
    topology_optimize!(γ, sim, objective, design; volume, iterations = 50, opt = MMA(length(γ)),
                       steady = (; tol = 1e-8, maxsteps = 20_000),
                       adjoint = (; tol = 1e-6, maxiter = 20_000), callback = nothing)

定常流れのトポロジー最適化。`objective`([`AbstractObjective`](@ref))を、流体の体積率
`volume_fraction(design, γ) ≤ volume` の制約のもとで小さくするように、設計変数 `γ` を書き換える。
`sim` は `brinkman` つきで作った `Simulation`(逆透過率と流れ場が書き換わる)。

1回の反復は次のとおり。

1. `γ` から逆透過率を作って `sim` に入れる([`inverse_permeability`](@ref))
2. 前の反復の流れ場から定常状態まで進める([`steady_state!`](@ref)。キーワードは `steady`)
3. 定常随伴で逆透過率についての感度を求め([`steady_adjoint`](@ref)。キーワードは `adjoint`。
   前の反復の随伴変数から始める)、[`design_gradient`](@ref) で `γ` についての感度に直す
4. MMA で `γ` を更新する([`mma_update!`](@ref)。目的関数の勾配は、はじめの反復での最大値で割って渡す)

`steady` と `adjoint` の許容誤差が緩ければ、感度は近似になる(反復が進むと、流れ場も随伴も前の
反復から少ししか変わらなくなる)。

`steady` と `adjoint` の反復が上限に届いて収束しなかった反復も、そのまま更新に使う(戻り値の
`converged` に残る)。流れ場や感度が有限でなくなったら例外を投げる。

`callback(k, state)` は反復のたび、`γ` を更新したあとに呼ばれる。`state` は `(; value, volume,
change, forward, adjoint)`(更新前の `γ` での目的関数と体積率、この更新での `γ` の最大の変化、
`steady_state!` と `steady_adjoint` の戻り値)。`design.β` を書き換えれば、次の反復から射影が
鋭くなる。`true` を返すとそこで打ち切る。

戻り値は `(; value, volume, change, converged)`(反復ごとの履歴のベクトル。`value` と `volume` は
更新前の `γ` での値、`change` はその反復の更新での `γ` の最大の変化、`converged` は順方向と随伴の
両方が収束したか)。

終わったとき、`sim` の逆透過率は最後の `γ` のものになっている(流れ場は1つ前の設計のまま)。
最後の `γ` での目的関数は履歴に入らないので、必要なら [`steady_state!`](@ref) で流れ場を進めてから
[`objective_value`](@ref) で評価する。
"""
function topology_optimize!(γ::AbstractArray{<:Real}, sim::Simulation, obj::AbstractObjective,
                            design::TopologyDesign; volume::Real, iterations::Integer = 50,
                            opt::MMA = MMA(length(γ)),
                            steady = (; tol = 1e-8, maxsteps = 20_000),
                            adjoint = (; tol = 1e-6, maxiter = 20_000), callback = nothing)
    _check_design_size(design, γ)
    size(sim) == size(design) || throw(ArgumentError(
        "設計領域の大きさ $(size(design)) が計算領域 $(size(sim)) と一致しません"))
    ## Reject a per-node force before the first forward run (this path is tested with uniform forces only)
    _check_uniform_force(sim)
    values, volumes, changes, flags = Float64[], Float64[], Float64[], Bool[]
    λ = nothing
    scale = 0.0
    for k in 1:iterations
        set_inverse_permeability!(sim, inverse_permeability(design, γ))
        forward = steady_state!(sim; steady...)
        r = steady_adjoint(sim, obj; adjoint..., initial = λ)
        λ = r.adjoint
        V = volume_fraction(design, γ)
        push!(values, r.value)
        push!(volumes, V)
        dJ = design_gradient(design, γ, r.brinkman_field)
        scale == 0 && (scale = max(maximum(abs, dJ), floatmin(Float64)))
        dJ ./= scale
        previous = copy(γ)
        mma_update!(opt, γ, dJ, V - volume, volume_gradient(design, γ))
        change = maximum(abs, γ .- previous)
        push!(changes, change)
        push!(flags, forward.converged && r.converged)
        callback === nothing ||
            callback(k, (; value = r.value, volume = V, change, forward, adjoint = r)) === true && break
    end
    ## 最後の設計を sim に入れておく
    set_inverse_permeability!(sim, inverse_permeability(design, γ))
    return (; value = values, volume = volumes, change = changes, converged = flags)
end
