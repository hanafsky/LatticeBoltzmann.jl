# Shape optimization with a few parameters (issue #51).
#
# An SDF `d(x; p)` is built from the shape parameters `p` and passed to the flow simulation along two paths.
#
# - Path A (SDF → smooth porosity): the indicator function of the body is smoothed as
#   `χ = (1 - tanh(d/ε))/2` and turned into the inverse permeability `α = α_max χ` (the Brinkman model
#   of porosity.jl). Multiplying the sensitivity to `α` returned by the adjoint (`brinkman_field`) by
#   `∂α/∂p` and summing gives the gradient with respect to `p`. The layout of solid nodes does not
#   change, so this is smooth in `p`.
# - Path B (SDF → wall distance q → interpolated bounce-back): an ordinary `Simulation(...; shape)`
#   simulation. Multiply the per-link sensitivity to `qw` returned by the adjoint (`wall_distance_field`)
#   by `∂q/∂p` and sum. `∂q/∂p` follows from the implicit function theorem, since `d = 0` holds at the
#   wall point `x - q c Δ` (the bisection is not differentiated).
#   Moving `p` swaps solid and fluid nodes (the layout changes), so the objective is only piecewise smooth.
#   The gradient is the one for a fixed layout.
#
# `∂d/∂p` uses a hand-written formula for `FourierShape` defined here. For other shape families
# (functions taking `p` and returning a shape) it uses central differences in `p`. The SDF is cheap, so
# differences are fast too, but the accuracy depends on the choice of step size
# (scripts/22_shape_optimization.jl compares hand-written, central-difference and Enzyme derivatives).

# ---------------------------------------------------------------------------------------
# Shape: area-preserving Fourier star shape
# ---------------------------------------------------------------------------------------

"""
    FourierShape(center, radius, coefficients)

A 2D star shape with center `center` and area `π radius²`. In polar coordinates `(ρ, φ)` (measured from
the center) its surface is

    r(φ) = r₀ (1 + Σ_k a_k cos(k φ)),      k = 2, 3, …, N + 1

(`a = coefficients` has length `N`). `r₀ = radius / √(1 + Σ a_k²/2)` is chosen so that the area stays
`π radius²` whatever the coefficients (an area-preserving parametrization). There are only cos terms,
so the shape is symmetric about the `x` axis through the center. `k = 1` is left out because it is
nearly a translation (but `center` is the origin of the polar coordinates, and the centroid moves a
little with the coefficients). `k = 2` changes the aspect ratio, `k = 3` the fore-aft asymmetry, and
`k ≥ 4` the sharpness of the tip. Throws an `ArgumentError` unless `Σ |a_k| < 1` (`r > 0`).

`sdf` is not the exact distance but `(ρ - r(φ)) / √(1 + (r′/r)²)` (which agrees with the distance to
first order near the surface). The sign and the zero level (the position of the surface) are correct.
"""
struct FourierShape{N,T<:AbstractFloat} <: AbstractShape{2}
    center::SVector{2,T}
    radius::T
    coefficients::SVector{N,T}
    r0::T
    function FourierShape{N,T}(center, radius, a) where {N,T<:AbstractFloat}
        radius > 0 && isfinite(radius) || throw(ArgumentError("radius must be a positive finite value"))
        all(isfinite, a) || throw(ArgumentError("coefficients must be finite"))
        sum(abs, a; init = zero(T)) < 1 || throw(ArgumentError(
            "coefficients must satisfy Σ|a_k| < 1 (so that the radius stays positive)"))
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

The distance `r(φ)` to the surface at angle `φ`.
"""
surface_radius(s::FourierShape{N,T}, φ::Real) where {N,T} = s.r0 * _fourier_sums(s, φ)[1]

# S(φ) = 1 + Σ a_k cos kφ and S′(φ) = -Σ k a_k sin kφ.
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

The gradient of `sdf(shape, x)` with respect to the coefficients `a_k` (an `SVector{N}`), with the
center and the area fixed. A hand-written formula that includes the dependence of `r₀` on the coefficients.
"""
function sdf_parameter_gradient(s::FourierShape{N,T}, x::SVector{2}) where {N,T}
    v = x - s.center
    ρ = _norm(v)
    φ = atan(v[2], v[1])
    S, dS = _fourier_sums(s, φ)
    t = dS / S
    g = sqrt(1 + t * t)
    r = s.r0 * S
    ## r₀ = R / √(1 + Σa²/2), so ∂r₀/∂a_k = -r₀ (a_k/2) / (1 + Σa²/2)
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

A shape family that takes parameters `a` (a vector of coefficients) and returns
[`FourierShape`](@ref)`(center, radius, a)`. When passed to [`ShapeDesign`](@ref), the parameter
derivatives of the SDF use a hand-written formula.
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

# Return the SDF values and their gradients with respect to the parameters at each point. A hand-written
# formula if the family is `FourierBody`, otherwise central differences in the parameters (step size `step`).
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
# Design: the map from parameters to the flow simulation
# ---------------------------------------------------------------------------------------

"""
    ShapeDesign(family, sim; grid = Grid(size(sim)), width = 1, αmax = 1.5, step = 1e-6)

The map that passes a shape family `family` (which takes a parameter vector `p` and returns a shape,
for example [`FourierBody`](@ref)) to the flow simulation. `sim` is a simulation without the body (only
the channel walls and open boundaries); its plain fluid nodes form the domain where the body may be
placed. `grid` maps shape coordinates to nodes (the same as the `grid` of `Simulation`).

- Path A (smooth porosity): [`body_fraction`](@ref), [`inverse_permeability`](@ref), [`design_gradient`](@ref).
  `width` is the width `ε` (in lattice units) of the indicator function `χ = (1 - tanh(d/ε))/2`, and
  `αmax` is the inverse permeability inside the body (`< 2`)
- Path B (wall distances): [`body_mask`](@ref), [`wall_distances`](@ref), [`wall_distance_gradient`](@ref)

`step` is the step size of the central differences for the parameter derivatives of the SDF (not used
for `FourierBody`).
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
    size(grid) == size(sim) || throw(ArgumentError("the size of grid $(size(grid)) does not match the domain $(size(sim))"))
    width > 0 && isfinite(width) || throw(ArgumentError("width must be a positive finite value: $width"))
    0 <= αmax < 2 || throw(ArgumentError("αmax must satisfy 0 ≤ αmax < 2: $αmax"))
    step > 0 || throw(ArgumentError("step must be positive: $step"))
    _check_plain_storage(sim, "shape optimization (ShapeDesign)")
    active = Array(sim.flags) .== FLUID
    return ShapeDesign{D,typeof(family),typeof(grid)}(family, grid, active, Float64(width), Float64(αmax),
                                                      Float64(step))
end

Base.size(design::ShapeDesign) = size(design.active)

function Base.show(io::IO, design::ShapeDesign)
    print(io, "ShapeDesign(", join(size(design), "×"), ", ", nameof(typeof(design.family)), ", ε = ",
          design.width, ", αmax = ", design.αmax, ")")
end

# Skip the range where the indicator function falls below rounding error (sech² < 1e-17 for |d/ε| > 20).
const _SMOOTH_CUTOFF = 20.0

# Indices and positions of the nodes of the design domain.
_nodes(design::ShapeDesign) = [I for I in CartesianIndices(design.active) if design.active[I]]
_points(design::ShapeDesign, nodes) = [SVector{length(Tuple(I)),Float64}(position(design.grid, I)) for I in nodes]

"""
    body_fraction(design, p)

The per-node body fraction of path A, `χ = (1 - tanh(d/ε))/2` (`d` is the SDF of the shape with
parameters `p`). 1 inside the body, 0 outside. 0 outside the design domain (channel walls, open boundaries).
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

The inverse permeability of path A, `α = αmax χ` ([`body_fraction`](@ref)). Pass it to the `brinkman`
of `Simulation` or to [`set_inverse_permeability!`](@ref).

It is 0 at open boundary nodes (outside the design domain). If the body is close to an open boundary,
`χ` does not reach 0 next to the open boundary and the indicator function is cut off. Keep the body at
least `20 ε` away from open boundaries.
"""
inverse_permeability(design::ShapeDesign, p::AbstractVector{<:Real}) = design.αmax .* body_fraction(design, p)

"""
    body_area(design, p)

The area (volume) of the body of path A, `Σ χ × spacing^D`. Because of the smoothing by the indicator
function, it is larger than the area of the shape (`π radius²` for `FourierShape`). With an exact SDF,
for a closed curve in 2D it is larger by `(π² ε²/24) ∮ κ ds =
π³ ε²/12` (`κ` is the curvature), independent of the shape up to order `ε²` (for a circle, `π (R² + π² ε²/12)`).
The SDF of `FourierShape` deviates from the distance away from the surface, so this varies slightly with the shape.
"""
body_area(design::ShapeDesign{D}, p::AbstractVector{<:Real}) where {D} =
    sum(body_fraction(design, p)) * Float64(design.grid.spacing)^D

"""
    design_gradient(design::ShapeDesign, p, gα)

Convert the sensitivity `gα` to the inverse permeability (the `brinkman_field` of the adjoint) into the
gradient with respect to the shape parameters `p`:

    dJ/dp = Σ_I gα[I] ∂α_I/∂p,      ∂α/∂p = -(αmax / 2ε) sech²(d/ε) ∂d/∂p

`∂d/∂p` uses a hand-written formula for [`FourierBody`](@ref) and central differences for other families.
"""
function design_gradient(design::ShapeDesign{D}, p::AbstractVector{<:Real},
                         gα::AbstractArray{<:Real,D}) where {D}
    size(gα) == size(design) || throw(ArgumentError(
        "the size of gα $(size(gα)) does not match the design domain $(size(design))"))
    shape = design.family(p)
    ε = design.width
    ## only nodes in the band where the indicator function varies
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
# Path B: wall distances
# ---------------------------------------------------------------------------------------

"""
    body_mask(design, p)

The solid nodes of the body of path B: the nodes in the design domain where the SDF of the shape with
parameters `p` is negative (the same convention as `solid_mask`).
"""
function body_mask(design::ShapeDesign, p::AbstractVector{<:Real})
    shape = design.family(p)
    return Bool[design.active[I] && sdf(shape, position(design.grid, I)) < 0 for I in CartesianIndices(design.active)]
end

# Whether the layout of solid nodes of the interpolated bounce-back simulation `sim` matches the shape
# with parameters `p`.
function _check_layout(design::ShapeDesign, p, sim::Simulation)
    isempty(sim.qw) && throw(ArgumentError("sim must be a simulation with interpolated bounce-back (shape)"))
    sim.openings === nothing || throw(ArgumentError("shape optimization does not support openings (openings)"))
    size(sim) == size(design) || throw(ArgumentError(
        "the domain $(size(sim)) does not match the design domain $(size(design))"))
    flags = Array(sim.flags)
    shape = design.family(p)
    for I in CartesianIndices(flags)
        inside = sdf(shape, position(design.grid, I)) < 0
        if design.active[I]
            inside == (flags[I] == SOLID) || throw(ArgumentError(
                "the layout of solid nodes does not match the shape of the parameters (node $(Tuple(I))); " *
                "rebuild the Simulation when the layout changes"))
        else
            inside && throw(ArgumentError("the shape covers node $(Tuple(I)) outside the design domain"))
        end
    end
    return flags
end

# Links `(I, q)` towards the body (`I` is a non-solid node and the upstream node `I - c_q` is a solid
# node of the body).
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

The wall distances of path B for the shape with parameters `p`. An array of the same shape as the `qw`
of `sim` (a simulation with interpolated bounce-back), in which only the links towards the body are
recomputed with the shape of `p` (other links keep `sim.qw`).
Can be passed as `wall_distance` to `adjoint_gradient`, `forward_objective` and `wall_force_objective`.

The layout of solid nodes stays that of `sim`, so an `ArgumentError` is thrown if the layout of the
shape of `p` ([`body_mask`](@ref)) differs from `sim`.
"""
function wall_distances(design::ShapeDesign{D}, p::AbstractVector{<:Real}, sim::Simulation{D,Q,T}) where {D,Q,T}
    flags = _check_layout(design, p, sim)
    shape = design.family(p)
    c = velocities(sim.lattice)
    qw = Array(sim.qw)
    for (I, q) in _body_links(design, flags, sim.lattice)
        t = wall_distance(shape, SVector{D,Float64}(position(design.grid, I)), -c[q], Float64(design.grid.spacing))
        t <= 1 || throw(ArgumentError("no wall found on the link from node $(Tuple(I)) in direction $q"))
        qw[I, q] = T(t)
    end
    return qw
end

"""
    wall_distance_gradient(design, p, sim, gq; step = 1e-6)

Convert the sensitivity `gq` to the wall distances (the `wall_distance_field` of the adjoint) into the
gradient with respect to the shape parameters `p` (path B). The distance `t = qw[I, q]` of a link
`(I, q)` towards the body satisfies `d(x*; p) = 0` at the wall point `x* = x_I - t c_q Δ`, so by the
implicit function theorem

    ∂t/∂p = -(∂d/∂p)(x*) / (d/dt) d(x_I - t c_q Δ)

`∂d/∂p` is computed as in [`design_gradient`](@ref); the derivative along the link uses central
differences with step size `step` (relative to the link length). The gradient is for a fixed layout of
solid nodes; the objective jumps where the layout changes.
"""
function wall_distance_gradient(design::ShapeDesign{D}, p::AbstractVector{<:Real}, sim::Simulation{D,Q},
                                gq::AbstractArray{<:Real}; step::Real = 1e-6) where {D,Q}
    size(gq) == size(sim.qw) || throw(ArgumentError(
        "the size of gq $(size(gq)) does not match the wall distance array $(size(sim.qw))"))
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
