# Central-moment (cascaded) collision and cumulant collision.
#
# For lattices whose velocity set is a tensor product of the one-dimensional {-1, 0, 1} (D2Q9, D3Q27).
# Built on the three stages of moments.jl (`to_moments`, `relax`, `from_moments`).
#
# The two operators share the same representation of the moments. For the multi-index
# `n = (n_x, n_y[, n_z])` (each component 0–2) they use the central Hermite moments about the flow velocity `u`
#
#     k_n = Σ_q f_q Π_d H_{n_d}(c_qd - u_d),   H_0 = 1, H_1(ξ) = ξ, H_2(ξ) = ξ² - 1/3
#
# They are related to the ordinary central moments `κ_n = Σ_q f_q Π_d (c_qd - u_d)^{n_d}` by a linear
# transform per direction, "subtract 1/3 of the zeroth order from the second order". There are three reasons
# to use these instead.
#
# - The equilibrium (the central moments of the continuous Maxwell distribution, `κ^eq = ρ Π_d (1, 0, 1/3)[n_d]`)
#   has only `k^eq_0 = ρ`; all the others are zero. `to_moments` returns the difference from equilibrium (with
#   the zeroth-order component set to zero), so all moments are small quantities, and no subtraction of a
#   constant such as `1/9` appears, even in single precision.
# - For the weights `w_q` (the rest state), `k_n` is `Π_d (-u_d)^{n_d}` (the same as the central moments of a
#   point mass at rest). The distributions are stored minus the weights, `h = f - w`, so it suffices to
#   transform `h` and then add this; the weights need not be added back.
# - The relations between cumulants and central moments (Geier et al. 2015) are identities between the
#   expansion coefficients of the logarithm of the moment generating function, so they hold as they are for
#   the generating function multiplied by `exp(-|ξ|²/6)` (whose expansion coefficients are `k_n`). Only the
#   cumulants of the second-order diagonal components change: `ρ/3` is subtracted and they become zero at
#   equilibrium. So applying the ordinary relations to `k_n` avoids cancellation between product terms
#   (`κ_220 - κ_200 κ_020 / ρ` has the form `ρ/9 - ρ/9`).
#
# Force: the flow velocity is `u = (Σ c f + F/2) / ρ` (as with Guo forcing), so the first-order central
# moments of the pre-collision distributions are `-F/2`. Thinking of it as adding half the force first,
# colliding, then adding the other half, the collision acts on distributions with zero first-order central
# moments, and the post-collision first-order central moments are `+F/2`. The force changes only the
# first-order `k_n` (the force term that shifts a Maxwell distribution by `F` has zero `k_n` except at first
# order), so no higher-order force terms are needed. `to_moments` returns the first-order components set to
# zero, and `from_moments` puts in `F/2`.

# ---------------------------------------------------------------------------------------
# Tensor-product ordering
#
# Position `p = 1 + Σ_d n_d 3^(d-1)` (`n_d` is 0–2). For distributions `n_d = c_d + 1`; for moments `n_d` is
# the order in direction `d`.
# ---------------------------------------------------------------------------------------

@inline tensor_stride(d::Int) = d == 1 ? 1 : d == 2 ? 3 : 9
@inline tensor_digit(p::Int, d::Int) = (p - 1) ÷ tensor_stride(d) % 3
@inline tensor_digits(p::Int, ::Val{D}) where {D} = ntuple(@inline(d -> tensor_digit(p, d)), Val(D))
@inline moment_order(p::Int, v::Val) = tuplesum(tensor_digits(p, v))
# The direction whose order is exactly 2 (0 if none). Used to look up the direction of a second-order diagonal component
@inline squared_axis(p::Int, v::Val{D}) where {D} =
    tuplesum(ntuple(@inline(d -> d * Int(tensor_digit(p, d) == 2)), Val(D)))

function _tensor_order(lat::AbstractLattice{D,Q}) where {D,Q}
    c = velocities(lat)
    return ntuple(p -> findfirst(==(SVector{D,Int}(tensor_digits(p, Val(D)) .- 1)), c)::Int, Val(Q))
end
_inverse_order(t::NTuple{Q,Int}) where {Q} = ntuple(q -> findfirst(==(q), t)::Int, Val(Q))

const TENSOR_ORDER_D2Q9 = _tensor_order(D2Q9())
const TENSOR_ORDER_D3Q27 = _tensor_order(D3Q27())
const LATTICE_ORDER_D2Q9 = _inverse_order(TENSOR_ORDER_D2Q9)
const LATTICE_ORDER_D3Q27 = _inverse_order(TENSOR_ORDER_D3Q27)

# Index of the lattice velocity at position `p` of the tensor-product ordering, and its inverse
@inline tensor_order(::D2Q9) = TENSOR_ORDER_D2Q9
@inline tensor_order(::D3Q27) = TENSOR_ORDER_D3Q27
@inline lattice_order(::D2Q9) = LATTICE_ORDER_D2Q9
@inline lattice_order(::D3Q27) = LATTICE_ORDER_D3Q27

@inline setat(t::NTuple{N,T}, v::T, i::Int) where {N,T} = ntuple(@inline(j -> j == i ? v : @inbounds(t[j])), Val(N))

# ---------------------------------------------------------------------------------------
# Apply a one-dimensional transform direction by direction
#
# `sweep(f, a, u, Val(S))` computes `f(triple..., u, α)` (`α` is 0–2, the output position) for each triple
# `(a[b], a[b+S], a[b+2S])` along the direction with stride `S`. The position arithmetic is folded into
# constants, and the node update is left with floating-point operations only.
# ---------------------------------------------------------------------------------------

@inline function sweep(f::F, a::NTuple{N,T}, u::T, ::Val{S}) where {F,N,T,S}
    return ntuple(Val(N)) do p
        @inline
        α = (p - 1) ÷ S % 3
        b = p - α * S
        @inbounds f(a[b], a[b+S], a[b+2S], u, α)
    end
end

@inline sweeps(f::F, a::NTuple{N,T}, u::SVector{2,T}) where {F,N,T} =
    sweep(f, sweep(f, a, u[1], Val(1)), u[2], Val(3))
@inline sweeps(f::F, a::NTuple{N,T}, u::SVector{3,T}) where {F,N,T} =
    sweep(f, sweep(f, sweep(f, a, u[1], Val(1)), u[2], Val(3)), u[3], Val(9))

# Distributions (values at c = -1, 0, 1) → central Hermite moments (zeroth, first, second order)
@inline function central_forward(lo::T, mid::T, hi::T, u::T, α::Int) where {T}
    s, d = hi + lo, hi - lo
    k0 = s + mid
    k1 = d - u * k0
    ## Second order: s - 2u d + u² k0 - k0/3
    return α == 0 ? k0 : α == 1 ? k1 : s - k0 / 3 - u * (d + k1)
end

# Central Hermite moments → distributions
@inline function central_inverse(k0::T, k1::T, k2::T, u::T, α::Int) where {T}
    d = k1 + u * k0
    s = k2 + k0 / 3 + u * (d + k1)
    return α == 0 ? (s - d) / 2 : α == 1 ? k0 - s : (s + d) / 2
end

# Central Hermite moments ↔ ordinary central moments (both as differences from equilibrium). `u` is not used
@inline to_raw(k0::T, k1::T, k2::T, ::T, α::Int) where {T} = α == 0 ? k0 : α == 1 ? k1 : k2 + k0 / 3
@inline from_raw(k0::T, k1::T, k2::T, ::T, α::Int) where {T} = α == 0 ? k0 : α == 1 ? k1 : k2 - k0 / 3

# Central Hermite moments of the weights (the rest state), `Π_d (-u_d)^{n_d}`
@inline rest_power(u::T, n::Int) where {T} = n == 0 ? one(T) : n == 1 ? -u : u * u
@inline rest_moment(u::SVector{D,T}, p::Int) where {D,T} =
    prod(ntuple(@inline(d -> rest_power(@inbounds(u[d]), tensor_digit(p, d))), Val(D)))

# ---------------------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------------------

"""
    CentralMoment(; ν, ωb = 1, ωh = 1) / CentralMoment(; τ, ωb = 1, ωh = 1)

Central-moment collision (cascaded LBM). The moments in the frame moving with the flow,
`κ_n = Σ_q f_q Π_d (c_qd - u_d)^{n_d}`, relax towards the values of the continuous Maxwell distribution,
`κ^eq_n = ρ Π_d (1, 0, 1/3)[n_d]`. Available on `D2Q9` and `D3Q27`.

- Geier, Greiner & Korvink, Phys. Rev. E 73, 066705 (2006) (cascaded LBM)
- De Rosis, EPL 116, 44003 (2016), Phys. Rev. E 95, 013310 (2017) (non-orthogonalized central moments; the
  formulation here is closer to this one)

There are three relaxation rates.

- `ν` (or `τ`): shear relaxation. Used for the off-diagonal second-order components and the differences of
  the diagonal ones. The viscosity is the same as for BGK, `ν = (τ - 1/2) / 3`
- `ωb`: relaxation rate of the sum of the second-order diagonal components (sets the bulk viscosity)
- `ωh`: relaxation rate of third and higher order

`ωb` and `ωh` default to 1 (set to the equilibrium value). With `ωh = 1` and no force, the post-collision
central moments of third and higher order are `ρ Π_d (1, 0, 1/3)[n_d]` (with a force they deviate by an
amount proportional to the first-order central moments `F/2`).

The fixed point of a uniform flow is the product of per-direction equilibria (on `D3Q27` it has terms up
to sixth order in the velocity), not the second-order equilibrium. The initialization of `Simulation`
follows this form.

It can be combined with a body force (Guo forcing). Half the force is included in the flow velocity, and
the collision changes the first-order central moments from `-F/2` to `+F/2` (this gives the same result as
the consistent force term of Fei & Luo, Phys. Rev. E 96, 053307 (2017)). Not available on `D3Q19` (its
velocity set is not a tensor product).
"""
struct CentralMoment{T<:AbstractFloat} <: AbstractMomentCollision
    ω::T
    ωb::T
    ωh::T
end

"""
    Cumulant(; ν, ωb = 1, ωh = 1) / Cumulant(; τ, ωb = 1, ωh = 1)

Cumulant collision (Geier, Schönherr, Pasquali & Krafczyk, Comput. Math. Appl. 70, 507 (2015)).
It relaxes the cumulants of the distributions (the expansion coefficients of the logarithm of the moment
generating function). At equilibrium all are zero except the density, the momentum and the second-order
diagonal components (`ρ/3`). Available on `D3Q27` and `D2Q9`.

Up to third order the cumulants equal the central moments; from fourth order on they differ. For example

    C_220 = κ_220 - (κ_200 κ_020 + 2 κ_110²) / ρ

[`CentralMoment`](@ref) relaxes `κ_220` to its equilibrium value `ρ/9`, whereas this operator relaxes
`C_220` to zero, so with `ωh = 1` the post-collision `κ_220` is the product of post-collision second-order moments
`(κ_200 κ_020 + 2 κ_110²) / ρ` (the non-equilibrium stress is reflected in the higher-order moments). On `D2Q9` only the fourth-order `C_22` has this form;
on `D3Q27` there are such terms at fourth order (6), fifth order (3) and sixth order (1).

The relaxation rates are the same three as for [`CentralMoment`](@ref) (`ν` or `τ`, `ωb`, `ωh`). The defaults
`ωb = ωh = 1` correspond to the standard setting of the paper, "all rates 1 except the shear relaxation rate
ω₁". The paper uses separate rates of third and higher order per order and symmetry (ω₃–ω₁₀); here they
are merged into a single `ωh`. The fourth-order cumulant correction and the third-order cumulant limiter of
the parametrized version (Geier, Pasquali & Schönherr, J. Comput. Phys. 348, 862 (2017)) are not included.

As in the paper, the second-order diagonal components get a Galilean invariance correction. The lattice
velocities take only three values, so the third-order moment `Σ c_x³ f` is not independent and the
viscosity of the normal stresses depends on the flow velocity (the error is proportional to
`u_x² ∂u_x/∂x`). The velocity gradient `∂u_a/∂x_a` is estimated from the pre-collision second-order
cumulants, and `3ρ (1 - ω/2) u_a² ∂u_a/∂x_a` is subtracted from the post-collision diagonal components
(`ω` for the differences of the diagonal components, `ωb` for their sum).

The treatment of the force and the fixed point are the same as for [`CentralMoment`](@ref). Not available on `D3Q19`.
"""
struct Cumulant{T<:AbstractFloat} <: AbstractMomentCollision
    ω::T
    ωb::T
    ωh::T
end

const CentralFamily{T} = Union{CentralMoment{T},Cumulant{T}}

function _central_rates(ν, τ, ωb, ωh)
    all(ω -> 0 < ω < 2, (ωb, ωh)) ||
        throw(ArgumentError("the relaxation rates ωb and ωh must be greater than 0 and less than 2: ωb = $ωb, ωh = $ωh"))
    ## The type follows the shear relaxation rate (so that the default integer 1 does not promote to double precision)
    ω, b, h = promote(1 / _relaxation_time(ν, τ), ωb, ωh)
    ## Checked again after the promotion: with a `Float32` τ, a rational ωb just below 2 can round to 2
    all(ω -> 0 < ω < 2, (b, h)) || throw(ArgumentError(
        "the relaxation rates ωb and ωh round to ωb = $b, ωh = $h in $(typeof(b)); they must be greater than 0 " *
        "and less than 2 (give τ or ν in Float64, or rates farther from 0 and 2)"))
    return ω, b, h
end
CentralMoment(; ν = nothing, τ = nothing, ωb = 1, ωh = 1) = CentralMoment(_central_rates(ν, τ, ωb, ωh)...)
Cumulant(; ν = nothing, τ = nothing, ωb = 1, ωh = 1) = Cumulant(_central_rates(ν, τ, ωb, ωh)...)

viscosity(op::CentralFamily) = (1 / op.ω - 1 // 2) / 3
shear_relaxation(op::CentralFamily) = op.ω
with_precision(::Type{T}, op::CentralMoment) where {T} = CentralMoment{T}(T(op.ω), T(op.ωb), T(op.ωh))
with_precision(::Type{T}, op::Cumulant) where {T} = Cumulant{T}(T(op.ω), T(op.ωb), T(op.ωh))
function _check_working_precision(op::CentralFamily)
    _check_shear_rate(op.ω, "ω")
    hint = "use T = Float64 or a rate farther from 0 and 2"
    _check_rate(op.ωb, "the relaxation rate of the bulk viscosity ωb", hint)
    _check_rate(op.ωh, "the relaxation rate of the higher-order moments ωh", hint)
end

"""
    check_collision(op, lattice)

Throw an `ArgumentError` if the collision operator `op` is not available on the lattice `lattice`. Called when a `Simulation` is built.
"""
check_collision(::AbstractCollision, ::AbstractLattice) = nothing
check_collision(::CentralFamily, ::Union{D2Q9,D3Q27}) = nothing
check_collision(op::CentralFamily, lat::AbstractLattice) = throw(ArgumentError(
    "$(nameof(typeof(op))) is only available on D2Q9 and D3Q27 (lattices whose velocity set is a tensor product of {-1, 0, 1}); " *
    "it cannot be used on $(nameof(typeof(lat)))"))

# ---------------------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------------------

# Central Hermite moments about the flow velocity `u`, as differences from equilibrium. An `NTuple{Q,T}` in
# tensor-product ordering, with the zeroth- and first-order components set to zero (zeroth order is `ρ`, the
# same as equilibrium; first order is zero for the distributions with half the force added).
@inline function to_moments(::CentralFamily{T}, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                            lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T}
    t = tensor_order(lat)
    k = sweeps(central_forward, ntuple(@inline(p -> @inbounds(fl[t[p]])), Val(Q)), u)
    return ntuple(@inline(p -> moment_order(p, Val(D)) < 2 ? zero(T) : @inbounds(k[p]) + rest_moment(u, p)), Val(Q))
end

@inline function from_moments(::CentralFamily{T}, m::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                              lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T}
    ## Convert to the moments of the distributions minus the weights. Zeroth order is δρ, first order `F/2 - (-u)`
    k = ntuple(Val(Q)) do p
        @inline
        o = moment_order(p, Val(D))
        a = tuplesum(ntuple(@inline(d -> d * tensor_digit(p, d)), Val(D)))   # direction of the first-order component (when o == 1)
        o == 0 ? δρ : o == 1 ? @inbounds(F[a] / 2 + u[a]) : @inbounds(m[p]) - rest_moment(u, p)
    end
    h = sweeps(central_inverse, k, u)
    l = lattice_order(lat)
    return ntuple(@inline(q -> @inbounds(h[l[q]])), Val(Q))
end

# ---------------------------------------------------------------------------------------
# Relaxation
#
# Convert the central Hermite moments `m` to the quantities the operator relaxes (ordinary central moments
# for `CentralMoment`, cumulants for `Cumulant`), multiply by the relaxation rate of each order, and convert
# back. Up to second order both quantities equal `m`.
# ---------------------------------------------------------------------------------------

@inline to_relaxed(::CentralMoment{T}, m::NTuple{Q,T}, u::SVector{D,T}, ρinv::T) where {D,Q,T} =
    sweeps(to_raw, m, u)
@inline from_relaxed(::CentralMoment{T}, x::NTuple{Q,T}, u::SVector{D,T}, ρinv::T) where {D,Q,T} =
    sweeps(from_raw, x, u)
@inline to_relaxed(::Cumulant{T}, m::NTuple{Q,T}, u::SVector{D,T}, ρinv::T) where {D,Q,T} =
    to_cumulants(m, ρinv)
@inline from_relaxed(::Cumulant{T}, x::NTuple{Q,T}, u::SVector{D,T}, ρinv::T) where {D,Q,T} =
    from_cumulants(x, ρinv)

@inline function relax(op::CentralFamily{T}, m::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                       lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T}
    ρinv = 1 / (1 + δρ)
    x = to_relaxed(op, m, u, ρinv)
    normal = SVector{D,T}(ntuple(@inline(a -> @inbounds(x[1+2*tensor_stride(a)])), Val(D)))
    relaxed = relax_normal(op, normal, u)
    xo = ntuple(Val(Q)) do p
        @inline
        o = moment_order(p, Val(D))
        a = squared_axis(p, Val(D))
        o < 2 ? zero(T) : o > 2 ? (1 - op.ωh) * @inbounds(x[p]) :
        a == 0 ? (1 - op.ω) * @inbounds(x[p]) : @inbounds(relaxed[a])
    end
    return from_relaxed(op, xo, u, ρinv)
end

# Second-order diagonal components (differences from equilibrium). The differences (deviatoric part) relax with the shear relaxation rate, the sum with `ωb`.
@inline function relax_normal(op::CentralMoment{T}, x::SVector{D,T}, u::SVector{D,T}) where {D,T}
    mean = sum(x) / D
    return (1 - op.ω) * (x .- mean) .+ (1 - op.ωb) * mean
end

# The cumulant operator adds a Galilean invariance correction (Geier et al. 2015). The velocity gradient is
# obtained from the pre-collision second-order cumulants through the Chapman-Enskog relations
# `x_a - mean = -(2ρ / 3ω)(∂_a u_a - ∇·u / D)` and `mean = -(2ρ / 3ωb) ∇·u / D`. `g[a] = ρ u_a² ∂_a u_a`.
@inline function relax_normal(op::Cumulant{T}, x::SVector{D,T}, u::SVector{D,T}) where {D,T}
    mean = sum(x) / D
    g = -T(3) / 2 * (u .* u) .* (op.ω * (x .- mean) .+ op.ωb * mean)
    gmean = sum(g) / D
    return (1 - op.ω) * (x .- mean) .+ (1 - op.ωb) * mean .-
           3 * ((1 - op.ω / 2) * (g .- gmean) .+ (1 - op.ωb / 2) * gmean)
end

# ---------------------------------------------------------------------------------------
# Relations between cumulants and central moments (the equations in the appendix of Geier et al. 2015)
#
# When the first-order central moments are zero, they agree up to third order; from fourth order on, products
# of lower-order moments are subtracted. The arguments `s1, s2, s3` are the strides of the directions (a
# permutation of 1, 3, 9), and `k[1 + a s1 + b s2 + c s3]` is the component with indices `(a, b, c)` in that
# permutation. The same formula is reused for permuted directions.
# Here `k` is the central Hermite moments (differences from equilibrium); the formulas have the same form as
# for ordinary central moments (see the explanation at the top of the file).
# ---------------------------------------------------------------------------------------

# C_220 = k_220 - (k_200 k_020 + 2 k_110²) / ρ
@inline products_220(k::Tuple, s1::Int, s2::Int) =
    @inbounds k[1+2s1] * k[1+2s2] + 2 * k[1+s1+s2]^2

# C_211 = k_211 - (k_200 k_011 + 2 k_110 k_101) / ρ
@inline products_211(k::Tuple, s1::Int, s2::Int, s3::Int) =
    @inbounds k[1+2s1] * k[1+s2+s3] + 2 * k[1+s1+s2] * k[1+s1+s3]

# C_122 = k_122 - (k_002 k_120 + k_020 k_102 + 4 k_011 k_111 + 2 (k_101 k_021 + k_110 k_012)) / ρ
@inline products_122(k::Tuple, s1::Int, s2::Int, s3::Int) =
    @inbounds k[1+2s3] * k[1+s1+2s2] + k[1+2s2] * k[1+s1+2s3] + 4 * k[1+s2+s3] * k[1+s1+s2+s3] +
              2 * (k[1+s1+s3] * k[1+2s2+s3] + k[1+s1+s2] * k[1+s2+2s3])

# C_222 = k_222 - products_222 / ρ + products_222_cubic / ρ²
@inline products_222(k::NTuple{27,T}) where {T} =
    @inbounds 4 * k[14]^2 + k[3] * k[25] + k[7] * k[21] + k[19] * k[9] +
              4 * (k[13] * k[15] + k[11] * k[17] + k[5] * k[23]) +
              2 * (k[8] * k[20] + k[6] * k[22] + k[12] * k[16])
@inline products_222_cubic(k::NTuple{27,T}) where {T} =
    @inbounds 16 * k[5] * k[11] * k[13] + 4 * (k[11]^2 * k[7] + k[13]^2 * k[3] + k[5]^2 * k[19]) +
              2 * k[3] * k[7] * k[19]

# Add `w * (product terms)` to the component at position `p`. `x` is the tuple to update, `k` the tuple the product terms are computed from
@inline function shift_220(x::NTuple{N,T}, k::NTuple{N,T}, w::T, s1::Int, s2::Int) where {N,T}
    p = 1 + 2s1 + 2s2
    return setat(x, @inbounds(x[p]) + w * products_220(k, s1, s2), p)
end
@inline function shift_211(x::NTuple{27,T}, k::NTuple{27,T}, w::T, s1::Int, s2::Int, s3::Int) where {T}
    p = 1 + 2s1 + s2 + s3
    return setat(x, @inbounds(x[p]) + w * products_211(k, s1, s2, s3), p)
end
@inline function shift_122(x::NTuple{27,T}, k::NTuple{27,T}, w::T, s1::Int, s2::Int, s3::Int) where {T}
    p = 1 + s1 + 2s2 + 2s3
    return setat(x, @inbounds(x[p]) + w * products_122(k, s1, s2, s3), p)
end

# D2Q9: only the fourth-order C_22 differs from the central moment
@inline to_cumulants(k::NTuple{9,T}, ρinv::T) where {T} = shift_220(k, k, -ρinv, 1, 3)
@inline from_cumulants(c::NTuple{9,T}, ρinv::T) where {T} = shift_220(c, c, ρinv, 1, 3)

# D3Q27: at fourth order 3 of type 220 and 3 of type 211, at fifth order 3 of type 122, at sixth order 1. All product terms are built from the pre-collision `k`
@inline function to_cumulants(k::NTuple{27,T}, ρinv::T) where {T}
    w = -ρinv
    c = shift_220(shift_220(shift_220(k, k, w, 1, 3), k, w, 1, 9), k, w, 3, 9)
    c = shift_211(shift_211(shift_211(c, k, w, 1, 3, 9), k, w, 3, 1, 9), k, w, 9, 1, 3)
    c = shift_122(shift_122(shift_122(c, k, w, 1, 3, 9), k, w, 3, 1, 9), k, w, 9, 1, 3)
    return setat(c, @inbounds(k[27]) - products_222(k) * ρinv + products_222_cubic(k) * ρinv^2, 27)
end

# The inverse. The product terms use the post-collision lower-order moments, so the orders are restored
# from low to high (the fourth-order formulas use only second order, fifth order up to third, sixth order up to fourth).
@inline function from_cumulants(c::NTuple{27,T}, ρinv::T) where {T}
    k = shift_220(c, c, ρinv, 1, 3)
    k = shift_220(k, k, ρinv, 1, 9)
    k = shift_220(k, k, ρinv, 3, 9)
    k = shift_211(k, k, ρinv, 1, 3, 9)
    k = shift_211(k, k, ρinv, 3, 1, 9)
    k = shift_211(k, k, ρinv, 9, 1, 3)
    k = shift_122(k, k, ρinv, 1, 3, 9)
    k = shift_122(k, k, ρinv, 3, 1, 9)
    k = shift_122(k, k, ρinv, 9, 1, 3)
    return setat(k, @inbounds(k[27]) + products_222(k) * ρinv - products_222_cubic(k) * ρinv^2, 27)
end

# ---------------------------------------------------------------------------------------
# Initial distributions
# ---------------------------------------------------------------------------------------

# The distributions whose post-collision stress is `Π` and whose relaxed quantities of third and higher
# order (differences of the central moments from equilibrium, or cumulants) are zero, minus the second-order
# equilibrium and the stress term. For a uniform flow this is the difference between the product of
# per-direction equilibria and the second-order equilibrium, and it is a fixed point of the collision.
#
# The caller (`_to_postcollision!`) builds all components of the stress with the shear relaxation rate `ω`
# (`Π = -((1 - ω)/ω)(ρ/3)(∇u + ∇uᵀ)`). In this operator the sum of the diagonal components relaxes with `ωb`,
# so that part is rewritten in the form `(1 - ωb)/ωb` (zero for the default `ωb = 1`). When `ω = 1`, `Π` is
# zero and the velocity gradient cannot be recovered, so nothing is rewritten. Not included: the Galilean
# invariance correction of `Cumulant` (proportional to `u² ∇u`), and the product terms of force and flow
# velocity (the force term added by the caller shifts the second-order moments about the flow velocity by
# `-(uF + Fu)/2`; an approximation of the same level as the initialization of the existing operators).
function initial_higher(op::CentralFamily, lat::AbstractLattice{D,Q}, ρ::T, Π::NTuple{D,SVector{D,T}},
                        u::SVector{D,T}) where {D,Q,T}
    opT = with_precision(T, op)
    δρ, F = ρ - 1, zero(SVector{D,T})
    ratio = opT.ω == 1 ? one(T) : (1 - opT.ωb) / opT.ωb * opT.ω / (1 - opT.ω)
    shift = (ratio - 1) * sum(ntuple(a -> Π[a][a], Val(D))) / D
    x = ntuple(Val(Q)) do p
        @inline
        n = tensor_digits(p, Val(D))
        a, b = something(findfirst(>(0), n), 1), something(findlast(>(0), n), 1)
        sum(n) == 2 ? Π[a][b] + (a == b) * shift : zero(T)
    end
    h = from_moments(opT, from_relaxed(opT, x, u, 1 / ρ), δρ, u, lat, F)
    return ntuple(q -> h[q] - equilibrium(δρ, u, lat, q) - stress_projection(Π, lat, q), Val(Q))
end
