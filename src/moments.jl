# Collisions in moment space: transform the distributions to moments, relax the moments, transform back.
#
# A thin layer that only splits the per-node collision `collide` into three stages; the kernels call it
# the same way as BGK and TRT. Each operator defines the following three (the arguments follow `collide`):
#
#     m  = to_moments(op, hl, δρ, u, lattice, F)      # transform
#     m′ = relax(op, m, δρ, u, lattice, F)            # relax
#     h′ = from_moments(op, m′, δρ, u, lattice, F)    # inverse transform
#
# The operator chooses the representation `m` of the moments (it only has to be isbits). The regularized
# family here keeps only the non-equilibrium stress. The conserved quantities (`δρ`, `u`) are passed as
# separate arguments, so `m` need not contain them.

"""
    AbstractMomentCollision <: AbstractCollision

Collision operator that relaxes in moment space. Once `to_moments`, `relax` and `from_moments` are
defined, `collide` is their composition.
"""
abstract type AbstractMomentCollision <: AbstractCollision end

"""
    to_moments(op, hl, δρ, u, lattice, F)

Transform the distributions minus the weights, `hl`, to the moments that the operator `op` relaxes.
"""
function to_moments end

"""
    relax(op, m, δρ, u, lattice, F)

Relax the moments `m` and return the post-collision moments.
"""
function relax end

"""
    from_moments(op, m, δρ, u, lattice, F)

Build the post-collision distributions (minus the weights) as an `NTuple{Q,T}` from the post-collision moments `m`.
"""
function from_moments end

@inline function collide(op::AbstractMomentCollision, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                         lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T}
    m = to_moments(op, fl, δρ, u, lat, F)
    return from_moments(op, relax(op, m, δρ, u, lat, F), δρ, u, lat, F)
end

# ---------------------------------------------------------------------------------------
# Second-order moments (stress)
#
# A symmetric tensor is stored as a tuple of rows `NTuple{D,SVector{D,T}}` (`Π[a][b]`).
# ---------------------------------------------------------------------------------------

"""
    nonequilibrium_stress(hl, δρ, u, lattice, F)

Non-equilibrium stress `Π = Σ_q c_q c_q (f_q - f^eq_q) + (uF + Fu)/2`.

`f` is the distributions held by the simulation (with Guo forcing, the distributions whose momentum is
`ρu - F/2`), and `S` is the force term. With `g = f - f^eq + S/2`, the zeroth- and first-order moments of `g`
vanish and its second-order moment is this `Π`.

It is computed as the inner product with the second-order Hermite polynomial `c_a c_b - δ_ab/3`. The
equilibrium contributes `ρ u u` and the weights (the rest state) contribute nothing, so the distributions
minus the weights can be used as they are.
"""
@inline function nonequilibrium_stress(fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                                       lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T}
    c = velocities(lat)
    ρ = 1 + δρ
    return ntuple(Val(D)) do a
        @inline
        SVector{D,T}(ntuple(Val(D)) do b
            @inline
            raw = tuplesum(ntuple(@inline(q -> hermite2(c[q], a, b, T) * fl[q]), Val(Q)))
            raw - ρ * u[a] * u[b] + (u[a] * F[b] + F[a] * u[b]) / 2
        end)
    end
end

@inline hermite2(c::SVector{D,Int}, a::Int, b::Int, ::Type{T}) where {D,T} =
    a == b ? T(3 * c[a] * c[a] - 1) / 3 : T(c[a] * c[b])

"""
    stress_projection(Π, lattice, q)

Value in direction `q` of the distributions `(9/2) w_q (c_q c_q - I/3) : Π` that carry only the stress `Π`.
This is the projection onto the second-order Hermite polynomials: the zeroth- and first-order moments
vanish and the second-order moment is `Π`.
"""
@inline function stress_projection(Π::Tuple{SVector{D,T},Vararg{SVector{D,T}}}, lat::AbstractLattice{D},
                                   q) where {D,T}
    ## With the argument type written as `NTuple{D,SVector{D,T}}`, `T` cannot be determined for an empty tuple
    c = velocities(lat)[q]
    w = weights(lat, T)[q]
    cΠc = tuplesum(ntuple(@inline(a -> c[a] * sdot(c, Π[a])), Val(D)))
    trΠ = tuplesum(ntuple(@inline(a -> Π[a][a]), Val(D)))
    return w * T(9) / 2 * (cΠc - trΠ / 3)
end

# ---------------------------------------------------------------------------------------
# Regularized BGK
# ---------------------------------------------------------------------------------------

"""
    Regularized(; ν) / Regularized(; τ)

Regularized BGK (Latt & Chopard, Math. Comput. Simul. 72, 165 (2006)). The non-equilibrium part of the
distributions is projected onto the second-order moments (the non-equilibrium stress `Π`) before relaxing:

    f*_q = f^eq_q + (1 - ω) (9/2) w_q (c_q c_q - I/3) : Π

In BGK the higher-order non-equilibrium components (ghost modes) relax at the same rate as the stress
and survive multiplied by `1 - ω` (with a relaxation time close to 1/2 they survive almost unchanged, with
the sign flipped). Here they are discarded at every step. In simulations of a shear layer in a periodic
domain it diverges less readily than BGK and TRT, but not always
(scripts/11_regularized_collision.jl). The viscosity is the same as for BGK, `ν = (τ - 1/2) / 3`.

It can be combined with a body force (Guo forcing). With the force term `S`, `g = f - f^eq + S/2` is
projected onto the stress and `S/2` is added at the end (the first-order moment of `g` vanishes, so the
projection does not change the momentum).

On the wall position: returning the higher-order components to equilibrium with relaxation rate 1 is
close to relaxing the antisymmetric part of TRT with relaxation time 1. The condition for the wall of the
halfway bounce-back to lie exactly halfway between nodes (magic parameter 3/16) corresponds to `τ = 7/8`;
for other `τ` the wall position shifts with `τ` (the error decreases with the square of the grid spacing).
"""
struct Regularized{T<:AbstractFloat} <: AbstractMomentCollision
    ω::T
end
Regularized(; ν = nothing, τ = nothing) = Regularized(1 / _relaxation_time(ν, τ))

"""
    RecursiveRegularized(; ν) / RecursiveRegularized(; τ)

Recursive regularized BGK (Malaspinas, arXiv:1505.06900 (2015)). In addition to [`Regularized`](@ref), it
uses the Hermite coefficients of third and higher order that the lattice can represent.

- Equilibrium: the terms with coefficients `a^eq_n = ρ u^n` are added (an extension of the second-order
  equilibrium).
- Non-equilibrium part: the higher-order coefficients are built from the non-equilibrium stress `Π` and
  the velocity by a recursion. Solved, the recursion is the sum over all ways to pick two of the indices
  for `Π` and give the rest to the velocity. For example
  `a_xxy = 2 u_x Π_xy + u_y Π_xx`, `a_xxyy = u_y² Π_xx + u_x² Π_yy + 4 u_x u_y Π_xy`.

The terms used depend on the lattice.

- `D2Q9`: third order (xxy, xyy) and fourth order (xxyy). Everything this lattice can represent.
- `D3Q27`: third order (6 of type xxy, and xyz) and fourth order (3 of type xxyy and 3 of type xxyz).
  Fifth and sixth order are not used.
- `D3Q19`: 6 combinations of third order (xxy ± yzz and so on). On D3Q19 the Hermite polynomials xxy and
  yzz are not orthogonal, so they are recombined into sums and differences before projecting. xyz is
  identically zero on this lattice. The fourth-order polynomials are not orthogonal to the polynomials of
  second and lower order, so this implementation does not use them.

The viscosity is the same as for BGK, `ν = (τ - 1/2) / 3`. It can be combined with a body force (Guo
forcing), but the force term stays at second order (it is not corrected for the higher-order equilibrium).
"""
struct RecursiveRegularized{T<:AbstractFloat} <: AbstractMomentCollision
    ω::T
end
RecursiveRegularized(; ν = nothing, τ = nothing) = RecursiveRegularized(1 / _relaxation_time(ν, τ))

const RegularizedFamily{T} = Union{Regularized{T},RecursiveRegularized{T}}

viscosity(op::RegularizedFamily) = (1 / op.ω - 1 // 2) / 3
shear_relaxation(op::RegularizedFamily) = op.ω
with_precision(::Type{T}, op::Regularized) where {T} = Regularized{T}(T(op.ω))
with_precision(::Type{T}, op::RecursiveRegularized) where {T} = RecursiveRegularized{T}(T(op.ω))
_check_working_precision(op::RegularizedFamily) = _check_shear_rate(op.ω, "ω")

@inline to_moments(::RegularizedFamily{T}, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                   lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T} =
    nonequilibrium_stress(fl, δρ, u, lat, F)

@inline relax(op::RegularizedFamily{T}, Π::NTuple{D,SVector{D,T}}, δρ::T, u::SVector{D,T},
              lat::AbstractLattice{D}, F::SVector{D,T}) where {D,T} = map(@inline(row -> (1 - op.ω) * row), Π)

# The BGK collision `f* = f - ω (f - f^eq) + (1 - ω/2) S` can be written with `g = f - f^eq + S/2` as
# `f* = f^eq + (1 - ω) g + S/2`. Replacing `g` by its projection onto the stress gives the regularized one.
@inline function from_moments(::Regularized{T}, Π::NTuple{D,SVector{D,T}}, δρ::T, u::SVector{D,T},
                              lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T}
    return ntuple(Val(Q)) do q
        @inline
        Sp, Sm = guo_source(u, F, lat, q)
        equilibrium(δρ, u, lat, q) + stress_projection(Π, lat, q) + (Sp + Sm) / 2
    end
end

@inline function from_moments(::RecursiveRegularized{T}, Π::NTuple{D,SVector{D,T}}, δρ::T,
                              u::SVector{D,T}, lat::AbstractLattice{D,Q},
                              F::SVector{D,T}) where {D,Q,T}
    x = higher_coefficients(lat, 1 + δρ, Π, u)
    return ntuple(Val(Q)) do q
        @inline
        Sp, Sm = guo_source(u, F, lat, q)
        equilibrium(δρ, u, lat, q) + stress_projection(Π, lat, q) + higher_part(lat, x, q) +
        (Sp + Sm) / 2
    end
end

# Value in direction `q` of the terms of third and higher order. `x` is the tuple of coefficients returned by `higher_coefficients`.
@inline higher_part(lat::AbstractLattice, x::Tuple{T,Vararg{T}}, q) where {T} =
    weights(lat, T)[q] * tuplesum(map(*, higher_basis(lat, velocities(lat)[q], T), x))

"""
    initial_higher(op, lattice, ρ, Π, u)

The part of the initial distributions that the operator `op` carries besides the second-order
equilibrium and the stress term. `Π` is the post-collision stress. The initialization of `Simulation` uses it
to bring the distributions right after construction into post-collision form.
"""
initial_higher(::AbstractCollision, lat::AbstractLattice{D,Q}, ρ::T, Π::NTuple{D,SVector{D,T}},
               u::SVector{D,T}) where {D,Q,T} = ntuple(_ -> zero(T), Val(Q))

function initial_higher(::RecursiveRegularized, lat::AbstractLattice{D,Q}, ρ::T,
                        Π::NTuple{D,SVector{D,T}}, u::SVector{D,T}) where {D,Q,T}
    x = higher_coefficients(lat, ρ, Π, u)
    return ntuple(@inline(q -> higher_part(lat, x, q)), Val(Q))
end

# ---------------------------------------------------------------------------------------
# Hermite expansion of third and higher order
#
# The Hermite polynomial of the multi-index `n = (n_x, n_y[, n_z])` (each component 0–2) is a product of
# the one-dimensional polynomials `1, c, c² - 1/3`. On D2Q9 and D3Q27 these are orthogonal in the weighted
# inner product, with squared norm `Π_d n_d! / 3^|n|`. The distributions expand as
# `f_q = w_q Σ_n a_n H_n(c_q) / ‖H_n‖²`.
#
# The index is passed as a type `Val{n}`. Branches on the index are resolved at compile time, and the node
# update is left with floating-point multiply-adds only (a branch left at run time stops the vectorization
# of the node loop on the CPU).
# ---------------------------------------------------------------------------------------

@inline hermite1(c::Int, n::Int, ::Type{T}) where {T} =
    n == 0 ? one(T) : n == 1 ? T(c) : T(3 * c * c - 1) / 3

@inline hermite(c::SVector{D,Int}, ::Val{n}, ::Type{T}) where {D,n,T} =
    prod(ntuple(@inline(d -> hermite1(c[d], n[d], T)), Val(D)))

# Inverse squared norm on the orthogonal lattices, `3^|n| / Π_d n_d!`
@inline inverse_norm(::Val{n}, ::Type{T}) where {n,T} =
    prod(map(@inline(m -> m == 0 ? one(T) : m == 1 ? T(3) : T(9) / 2), n))

@inline upow(u::T, m::Int) where {T} = m <= 0 ? one(T) : m == 1 ? u : u * u

"""
    hermite_coefficient(ρ, Π, u, Val(n))

Hermite coefficient of the multi-index `n`: the sum of the equilibrium part `ρ u^n` and the
non-equilibrium part built from the stress `Π` by the recursion.

The non-equilibrium part is the sum over picking two indices `(a, b)` for `Π[a][b]` and giving the rest to
the velocity. The number of ways is 1 for `a = b` when `n_a = 2`, and `n_a n_b` for `a ≠ b`.
With `Π` set to the relaxed stress, the sum is directly the post-collision coefficient (the recursion is
linear in `Π`).
"""
@inline function hermite_coefficient(ρ::T, Π::NTuple{D,SVector{D,T}}, u::SVector{D,T},
                                     ::Val{n}) where {D,T,n}
    eq = ρ * prod(ntuple(@inline(d -> upow(u[d], n[d])), Val(D)))
    neq = tuplesum(ntuple(Val(D)) do a
        @inline
        tuplesum(ntuple(Val(D)) do b
            @inline
            ## Count the pair (a, b) once, on the side a ≤ b
            mult = a == b ? Int(n[a] == 2) : a < b ? n[a] * n[b] : 0
            rest = prod(ntuple(@inline(d -> upow(u[d], n[d] - Int(d == a) - Int(d == b))), Val(D)))
            mult == 0 ? zero(T) : mult * Π[a][b] * rest
        end)
    end)
    return eq + neq
end

# Higher-order terms per lattice. `higher_basis(lattice, c, T)` returns the tuple of basis function values,
# and `higher_coefficients(lattice, ρ, Π, u)` the tuple of coefficients (divided by the norm) they multiply.

higher_orders(::D2Q9) = (Val((2, 1)), Val((1, 2)), Val((2, 2)))
higher_orders(::D3Q27) = (Val((2, 1, 0)), Val((1, 2, 0)), Val((2, 0, 1)), Val((1, 0, 2)), Val((0, 2, 1)),
                          Val((0, 1, 2)), Val((1, 1, 1)), Val((2, 2, 0)), Val((2, 0, 2)), Val((0, 2, 2)),
                          Val((2, 1, 1)), Val((1, 2, 1)), Val((1, 1, 2)))

@inline higher_basis(lat::Union{D2Q9,D3Q27}, c::SVector{D,Int}, ::Type{T}) where {D,T} =
    map(@inline(n -> hermite(c, n, T)), higher_orders(lat))

@inline higher_coefficients(lat::Union{D2Q9,D3Q27}, ρ::T, Π::NTuple{D,SVector{D,T}},
                            u::SVector{D,T}) where {D,T} =
    map(@inline(n -> inverse_norm(n, T) * hermite_coefficient(ρ, Π, u, n)), higher_orders(lat))

# On D3Q19, among the third-order polynomials of type xxy, the pairs (xxy, yzz), (xyy, xzz) and (xxz, yyz)
# are not orthogonal (inner product -1/27, each with squared norm 2/27). Their sums and differences are
# orthogonal to each other and to the polynomials of second and lower order. The squared norm is 2/27 for
# the sum and 6/27 for the difference. The projection is set up to give the coefficients `a_n ± a_m` of the sum and the difference.
higher_pairs(::D3Q19) = ((Val((2, 1, 0)), Val((0, 1, 2))), (Val((1, 2, 0)), Val((1, 0, 2))),
                         (Val((2, 0, 1)), Val((0, 2, 1))))

@inline function higher_basis(lat::D3Q19, c::SVector{3,Int}, ::Type{T}) where {T}
    plus = map(@inline(p -> hermite(c, p[1], T) + hermite(c, p[2], T)), higher_pairs(lat))
    minus = map(@inline(p -> hermite(c, p[1], T) - hermite(c, p[2], T)), higher_pairs(lat))
    return (plus..., minus...)
end

@inline function higher_coefficients(lat::D3Q19, ρ::T, Π::NTuple{3,SVector{3,T}},
                                     u::SVector{3,T}) where {T}
    a = map(@inline(p -> (hermite_coefficient(ρ, Π, u, p[1]), hermite_coefficient(ρ, Π, u, p[2]))),
            higher_pairs(lat))
    plus = map(@inline(ab -> T(27) / 2 * (ab[1] + ab[2])), a)
    minus = map(@inline(ab -> T(9) / 2 * (ab[1] - ab[2])), a)
    return (plus..., minus...)
end
