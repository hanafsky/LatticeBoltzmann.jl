# Building blocks of topology optimization (issues #49, #50).
#
# The map from the design variable `γ ∈ [0, 1]` (1 is fluid, 0 is solid) to the inverse permeability
# `α` is the composition of three maps:
#
#     γ  →  γ̃ = density filter(γ)  →  γ̄ = Heaviside projection(γ̃)  →  α = α_max q (1 - γ̄) / (q + γ̄)
#
# - Density filter: a weighted average with linear (cone) weights of radius `R`. Suppresses overly fine
#   structures and checkerboard patterns
#   (Bruns & Tortorelli, Comput. Methods Appl. Mech. Engrg. 190, 3443 (2001);
#   Bourdin, Int. J. Numer. Meth. Engng 50, 2143 (2001))
# - Heaviside projection: a smooth step function using tanh. Pushes the intermediate values blurred by
#   the filter towards 0 and 1
#   (Wang, Lazarov & Sigmund, Struct. Multidisc. Optim. 43, 767 (2011))
# - Interpolation: the rational function of Borrvall & Petersson, Int. J. Numer. Meth. Fluids 41, 77 (2003)
#
# The adjoint returns the sensitivity with respect to `α` (`brinkman_field`), so the transposes of the
# maps are applied in reverse order to convert it into the sensitivity with respect to `γ`
# ([`design_gradient`](@ref)). All transposes are written by hand.
#
# The update rule is MMA (Svanberg, Int. J. Numer. Meth. Engng 24, 359 (1987)), implemented from the
# paper for the case of a single constraint.

# ---------------------------------------------------------------------------------------
# Projection and interpolation (per node)
# ---------------------------------------------------------------------------------------

"""
    heaviside_projection(x, β, η = 0.5)

Smooth Heaviside projection using tanh

    (tanh(β η) + tanh(β (x - η))) / (tanh(β η) + tanh(β (1 - η)))

0 at `x = 0` and 1 at `x = 1`. The larger `β`, the closer it is to a step at the threshold `η`. As
`β → 0` it becomes the identity (`β ≤ 1e-8` is treated as the identity).
"""
function heaviside_projection(x::Real, β::Real, η::Real = 0.5)
    β <= 1e-8 && return float(x)
    return (tanh(β * η) + tanh(β * (x - η))) / (tanh(β * η) + tanh(β * (1 - η)))
end

"""
    heaviside_projection_derivative(x, β, η = 0.5)

The derivative of [`heaviside_projection`](@ref) with respect to `x`.
"""
function heaviside_projection_derivative(x::Real, β::Real, η::Real = 0.5)
    β <= 1e-8 && return one(float(x))
    return β * sech(β * (x - η))^2 / (tanh(β * η) + tanh(β * (1 - η)))
end

"""
    brinkman_interpolation(γ, αmax, q = 0.1)

Interpolation from the design variable (1 is fluid, 0 is solid) to the inverse permeability,
`α = αmax q (1 - γ) / (q + γ)` (Borrvall & Petersson 2003). 0 at `γ = 1` and `αmax` at `γ = 0`. The
smaller `q`, the smaller the drag at intermediate `γ` (the curve becomes convex).
"""
brinkman_interpolation(γ::Real, αmax::Real, q::Real = 0.1) = αmax * q * (1 - γ) / (q + γ)

"""
    brinkman_interpolation_derivative(γ, αmax, q = 0.1)

The derivative of [`brinkman_interpolation`](@ref) with respect to `γ`.
"""
brinkman_interpolation_derivative(γ::Real, αmax::Real, q::Real = 0.1) = -αmax * q * (1 + q) / (q + γ)^2

# ---------------------------------------------------------------------------------------
# Density filter
# ---------------------------------------------------------------------------------------

"""
    DensityFilter(active, radius; periodic = false)

A linear (cone) density filter of radius `radius` (in lattice units). The average is taken only over
the nodes where `active` (a `Bool` array) is true (the design domain):

    x̃_i = Σ_j w_ij x_j / Σ_j w_ij,      w_ij = max(0, R - |x_i - x_j|)

The sum is over the `active` nodes `j`; near walls it is normalized by the nodes within reach only.
Values at nodes that are not `active` are returned unchanged. `periodic` says whether the domain edges
are joined periodically (a `Bool`, or a tuple with one `Bool` per axis).

Apply it with [`filter_density`](@ref) and pull sensitivities back with [`filter_density_transpose`](@ref).
"""
struct DensityFilter{D}
    radius::Float64
    active::Array{Bool,D}
    periodic::NTuple{D,Bool}
    offsets::Vector{CartesianIndex{D}}
    weights::Vector{Float64}
    ## per-node sum of the weights Σ_j w_ij
    normalization::Array{Float64,D}
end

function DensityFilter(active::AbstractArray{Bool,D}, radius::Real; periodic = false) where {D}
    isfinite(radius) && radius > 0 || throw(ArgumentError("radius must be positive and finite: $radius"))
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

# `I + offsets[k]`; `nothing` if outside the domain or not an `active` node.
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
        "the size of the array $(size(x)) does not match the filter domain $(size(filter.active))"))
    return nothing
end

"""
    filter_density(filter, x)

Return the array with the density filter applied ([`DensityFilter`](@ref)).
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

The transpose of the density filter. Converts the sensitivity `g` with respect to the filtered values
into the sensitivity with respect to the unfiltered values:
`⟨filter_density(filter, x), g⟩ = ⟨x, filter_density_transpose(filter, g)⟩`.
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
# From the design variable to the inverse permeability
# ---------------------------------------------------------------------------------------

"""
    TopologyDesign(active; radius, αmax, q = 0.1, β = 1, η = 0.5, fluid = nothing, solid = nothing,
                   periodic = false)
    TopologyDesign(sim; kwargs...)

The map from the design variable `γ` (an array with the same dims as the lattice; 1 is fluid, 0 is
solid) to the inverse permeability `α`.

- `active`: the design domain (a `Bool` array). Passing a `Simulation` gives the plain fluid nodes
  (neither solid nodes nor open-boundary nodes). `α = 0` outside the design domain
- `radius`: the radius of the density filter ([`DensityFilter`](@ref))
- `αmax`, `q`: the interpolation ([`brinkman_interpolation`](@ref)). `αmax < 2`
- `β`, `η`: the projection ([`heaviside_projection`](@ref))
- `fluid`, `solid`: nodes that are not designed (a `Bool` array or a function of the indices). `fluid`
  fixes them to fluid (`γ = 1`), `solid` to solid (`γ = 0`, `α = αmax`). Used to keep the
  neighbourhood of the inlet and outlet fluid. Fixed nodes still take part in the density filter
  (they affect the surrounding design variables)

`β`, `η`, `αmax` and `q` can be changed afterwards (as in `design.β = 4`; used for continuation, which
sharpens the projection step by step).

Used by [`physical_density`](@ref), [`inverse_permeability`](@ref), [`design_gradient`](@ref),
[`volume_fraction`](@ref) and [`volume_gradient`](@ref).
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
    0 <= αmax < 2 || throw(ArgumentError("αmax must satisfy 0 ≤ αmax < 2: $αmax"))
    q > 0 && isfinite(q) || throw(ArgumentError("q must be positive and finite: $q"))
    β >= 0 && isfinite(β) || throw(ArgumentError("β must be non-negative and finite: $β"))
    any(active) || throw(ArgumentError("the design domain (active) contains no nodes"))
    0 < η < 1 || throw(ArgumentError("η must satisfy 0 < η < 1: $η"))
    filter = DensityFilter(active, radius; periodic)
    mask(m) = Bool[filter.active[I] && m !== nothing && Bool(_at(m, I)) for I in CartesianIndices(filter.active)]
    for m in (fluid, solid)
        m isa AbstractArray && size(m) != size(active) && throw(ArgumentError(
            "the size of fluid or solid $(size(m)) does not match the design domain $(size(active))"))
    end
    fl, so = mask(fluid), mask(solid)
    any(fl .& so) && throw(ArgumentError("some nodes are in both fluid and solid"))
    return TopologyDesign{D}(filter, fl, so, Float64(αmax), Float64(q), Float64(β), Float64(η))
end

TopologyDesign(sim::Simulation; kwargs...) = TopologyDesign(Array(sim.flags) .== FLUID; kwargs...)

Base.size(design::TopologyDesign) = size(design.filter.active)

function Base.show(io::IO, design::TopologyDesign)
    print(io, "TopologyDesign(", join(size(design), "×"), ", free nodes ", count(_free(design)),
          ", R = ", design.filter.radius, ", αmax = ", design.αmax, ", q = ", design.q, ", β = ",
          design.β, ", η = ", design.η, ")")
end

# The design variables that can move (nodes in the design domain that are not fixed).
_free(design::TopologyDesign) = design.filter.active .& .!design.fluid .& .!design.solid

function _check_design_size(design::TopologyDesign, x::AbstractArray)
    size(x) == size(design) || throw(ArgumentError(
        "the size of the array $(size(x)) does not match the design domain $(size(design))"))
    return nothing
end

# A copy with the values of the fixed nodes filled in.
function _fixed(design::TopologyDesign{D}, γ::AbstractArray{<:Real,D}) where {D}
    x = Array{Float64,D}(γ)
    x[design.fluid] .= 1.0
    x[design.solid] .= 0.0
    return x
end

"""
    filtered_density(design, γ)

The design variable with the density filter applied, `γ̃` (applied after filling in the values of the
fixed nodes).
"""
function filtered_density(design::TopologyDesign, γ::AbstractArray{<:Real})
    _check_design_size(design, γ)
    return filter_density(design.filter, _fixed(design, γ))
end

"""
    physical_density(design, γ)

The density after the filter and the projection, `γ̄` (1 is fluid, 0 is solid). This value determines
the inverse permeability. 1 (`fluid`) or 0 (`solid`) at fixed nodes. Nodes outside the design domain
keep their `γ`.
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

The per-node inverse permeability `α` built from the design variable `γ` (to pass to the `brinkman`
of a `Simulation` or to [`set_inverse_permeability!`](@ref)). 0 outside the design domain.
"""
function inverse_permeability(design::TopologyDesign, γ::AbstractArray{<:Real})
    x = physical_density(design, γ)
    for I in CartesianIndices(x)
        x[I] = design.filter.active[I] ? brinkman_interpolation(x[I], design.αmax, design.q) : 0.0
    end
    return x
end

# Convert the sensitivity `g` with respect to the projected density into the sensitivity with respect to
# the design variable (transposes of the projection and the filter).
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

Convert the sensitivity `gα` with respect to the inverse permeability (the `brinkman_field` of the
adjoint) into the sensitivity with respect to the design variable `γ`. The transposes of the
interpolation, the projection and the density filter are applied in turn. Zero outside the design
domain and at fixed nodes.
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

The fluid volume fraction: the mean of `physical_density` over the design domain (fixed nodes are
counted too).
"""
function volume_fraction(design::TopologyDesign, γ::AbstractArray{<:Real})
    x = physical_density(design, γ)
    return sum(x[design.filter.active]) / count(design.filter.active)
end

"""
    volume_gradient(design, γ)

The gradient of [`volume_fraction`](@ref) with respect to the design variable `γ`.
"""
function volume_gradient(design::TopologyDesign, γ::AbstractArray{<:Real})
    _check_design_size(design, γ)
    g = zeros(size(design))
    g[design.filter.active] .= 1 / count(design.filter.active)
    return _density_pullback(design, γ, g)
end

# ---------------------------------------------------------------------------------------
# MMA (single constraint)
# ---------------------------------------------------------------------------------------

"""
    MMA(n; move = 0.2, asyinit = 0.5, asydecr = 0.7, asyincr = 1.2)

State of the Method of Moving Asymptotes (Svanberg, Int. J. Numer. Meth. Engng 24, 359 (1987)).
The implementation is restricted to problems with `n` design variables and one inequality constraint
(`g(x) ≤ 0`). [`mma_update!`](@ref) performs one update.

- `move`: the step allowed in one update (as a fraction of the variable range)
- `asyinit`: the position of the asymptotes in the first two iterations (distance from the current
  value, as a fraction of the variable range)
- `asydecr`, `asyincr`: the factors applied to the distance to the asymptotes when a variable
  oscillates or keeps moving in the same direction (a heuristic from Svanberg's later versions). The
  distance to the asymptotes is kept between 0.01 and 10 times the variable range

The approximation of the objective has only the term on the side of the sign of the gradient (the
other side gets only a small term that keeps it convex), so it is nearly monotone in each variable and
the variables move close to the edge of their allowed range every time. Variables on which the
constraint is active are determined through the dual variable and converge quickly, but an interior
minimum where the constraint is inactive is approached only to the accuracy of the minimum asymptote
width (1% of the range).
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
    n >= 1 || throw(ArgumentError("the number of variables must be at least 1: $n"))
    0 < move <= 1 || throw(ArgumentError("move must satisfy 0 < move ≤ 1: $move"))
    return MMA(Int(n), Float64(move), Float64(asyinit), Float64(asydecr), Float64(asyincr), 0,
               zeros(n), zeros(n), zeros(n), zeros(n))
end

# Write the solution of the subproblem for a given dual variable `λ` to `xnew`, and return the
# constraint approximation `g̃(xnew)`.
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

Perform one MMA update, overwriting `x`. `df0` is the gradient of the objective, `g` the value of the
constraint (`g ≤ 0` is feasible) and `dg` the gradient of the constraint (`df0` and `dg` have the same
shape as `x`). `lower` and `upper` are the variable range. Returns the dual variable of the constraint.

The objective and the constraint are replaced by convex approximations using per-variable asymptotes
`L_j < x_j < U_j`,

    Σ_j p_j / (U_j - x_j) + q_j / (x_j - L_j) + constant

and that subproblem is solved. It is separable in the variables, so once the dual variable `λ` is fixed
the solution has a closed form, and the constraint approximation decreases monotonically in `λ`. `λ`
is found by bisection. Variables with zero gradient do not move.

When the constraint approximation cannot be satisfied within the allowed range of the variables
(starting from an infeasible point that cannot be recovered in one update), the variables move to the
point that minimizes the constraint approximation. If the constraint gradient is all zero, the
constraint is treated as absent. `ArgumentError` if a gradient or the constraint value is not finite.
"""
function mma_update!(opt::MMA, x::AbstractArray{<:Real}, df0::AbstractArray{<:Real}, g::Real,
                     dg::AbstractArray{<:Real}; lower::Real = 0, upper::Real = 1)
    n = opt.n
    length(x) == n && length(df0) == n && length(dg) == n ||
        throw(ArgumentError("the lengths of x, df0 and dg do not match the number of MMA variables $n"))
    upper > lower || throw(ArgumentError("upper must be greater than lower"))
    isfinite(g) && all(isfinite, df0) && all(isfinite, dg) ||
        throw(ArgumentError("the gradients and the constraint value must be finite (the sensitivities contain NaN or Inf)"))
    range = Float64(upper - lower)
    low, upp = opt.low, opt.upp
    opt.iteration += 1
    ## asymptotes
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
    ## coefficients of the subproblem and the allowed range of the variables
    p0, q0, p1, q1 = zeros(n), zeros(n), zeros(n), zeros(n)
    a, b = zeros(n), zeros(n)
    ## small term keeping the approximation of the objective strictly convex (relative to the gradient magnitude)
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
        ## let a variable that starts outside the range move to the edge of the range
        a[j], b[j] = min(a[j], b[j]), max(a[j], b[j])
    end
    xnew = zeros(n)
    xv = Float64[x[j] for j in 1:n]
    λ = 0.0
    dgmax = maximum(abs, dg; init = 0.0)
    if _mma_primal!(xnew, xv, 0.0, p0, q0, p1, q1, low, upp, a, b, Float64(g)) > 0 && dgmax > 0
        ## the constraint is active. Find λ with g̃(x(λ)) = 0 by bisection
        hi = max(maximum(abs, df0; init = 0.0), ε) / dgmax
        lo = 0.0
        doublings = 0
        ## if the constraint cannot be satisfied within the allowed range, g̃ > 0 however large λ is. Stop at a
        ## finite λ (the solution then nearly coincides with the point minimizing the constraint approximation)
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
        ## fix the solution at the feasible end (the solution at the truncated λ if the constraint cannot be
        ## satisfied within the allowed range)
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
# Steady state and the optimization loop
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
is not removed. The average does not move a steady state. The change is measured over the step after the
average, so a converged state is a fixed point of one step to within `tol`: a period-2 oscillation is never
mistaken for convergence. Since the average damps period-2 components, a steady state that is unstable to such
a component in plain time stepping may still be reached. The intermediate states are not a time-accurate
history (each average shifts the state by half a step), so do not use `steady_state!` to advance by a given
number of physical steps.

Returns `(; steps, residual, converged)`: the number of steps taken, the last relative change, and whether it
converged.
"""
function steady_state!(sim::Simulation; tol::Real = 1e-10, maxsteps::Integer = 1_000_000,
                       check::Integer = 100)
    sim.streaming isa TwoGrid ||
        throw(ArgumentError("steady_state! is only available with streaming = TwoGrid()"))
    ## A relative change of `tol` cannot be resolved by 16-bit numbers
    _check_plain_storage(sim, "steady_state!")
    check >= 1 || throw(ArgumentError("check must be at least 1: $check"))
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
        isfinite(change) || throw(ErrorException("the simulation diverged ($(sim.nsteps) steps)"))
        residual = change / max(scale, floatmin(Float64))
        converged = residual <= tol
    end
    return (; steps, residual, converged)
end

"""
    topology_optimize!(γ, sim, objective, design; volume, iterations = 50, opt = MMA(length(γ)),
                       steady = (; tol = 1e-8, maxsteps = 20_000),
                       adjoint = (; tol = 1e-6, maxiter = 20_000), callback = nothing)

Topology optimization of steady flow. Modify the design variable `γ` so as to reduce `objective` (an
[`AbstractObjective`](@ref)) under the constraint on the fluid volume fraction
`volume_fraction(design, γ) ≤ volume`. `sim` is a `Simulation` built with `brinkman` (its inverse
permeability and flow field are overwritten).

One iteration is:

1. Build the inverse permeability from `γ` and set it in `sim` ([`inverse_permeability`](@ref))
2. Advance from the flow field of the previous iteration to the steady state ([`steady_state!`](@ref); keywords `steady`)
3. Compute the sensitivity with respect to the inverse permeability with the steady adjoint
   ([`steady_adjoint`](@ref); keywords `adjoint`; starting from the adjoint variable of the previous
   iteration), and convert it into the sensitivity with respect to `γ` with [`design_gradient`](@ref)
4. Update `γ` with MMA ([`mma_update!`](@ref); in every iteration the gradient of the objective is divided by the largest absolute value it had in the first iteration)

With loose tolerances for `steady` and `adjoint` the sensitivity is approximate (as the iterations
proceed, both the flow field and the adjoint change only a little from the previous iteration).

Iterations in which `steady` or `adjoint` reached the iteration limit without converging are still
used for the update (recorded in `converged` of the return value). An exception is thrown if the flow
field or the sensitivity becomes non-finite.

`callback(k, state)` is called on every iteration after `γ` is updated. `state` is `(; value, volume,
change, forward, adjoint)` (the objective and the volume fraction at `γ` before the update, the
largest change of `γ` in this update, and the return values of `steady_state!` and
`steady_adjoint`). Changing `design.β` sharpens the projection from the next iteration on. Returning
`true` stops there.

Returns `(; value, volume, change, converged)` (vectors of the per-iteration history: `value` and
`volume` at `γ` before the update, `change` the largest change of `γ` in that update, and `converged`
whether both the forward and the adjoint computations converged).

At the end, the inverse permeability of `sim` corresponds to the last `γ` (the flow field is still that
of the previous design). The objective at the last `γ` is not in the history; if needed, advance the
flow field with [`steady_state!`](@ref) and evaluate it with [`objective_value`](@ref).
"""
function topology_optimize!(γ::AbstractArray{<:Real}, sim::Simulation, obj::AbstractObjective,
                            design::TopologyDesign; volume::Real, iterations::Integer = 50,
                            opt::MMA = MMA(length(γ)),
                            steady = (; tol = 1e-8, maxsteps = 20_000),
                            adjoint = (; tol = 1e-6, maxiter = 20_000), callback = nothing)
    _check_design_size(design, γ)
    size(sim) == size(design) || throw(ArgumentError(
        "the size of the design domain $(size(design)) does not match the domain $(size(sim))"))
    ## Reject a per-node force before the first forward run (this path is tested with uniform forces only)
    _check_uniform_force(sim)
    ## and a treatment of the outflow that the adjoint does not support, and 16-bit storage
    _check_adjoint_outflow(sim)
    _check_plain_storage(sim, "topology_optimize!")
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
    ## leave the last design in sim
    set_inverse_permeability!(sim, inverse_permeability(design, γ))
    return (; value = values, volume = volumes, change = changes, converged = flags)
end
