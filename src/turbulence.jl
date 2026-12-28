# Turbulence models (eddy-viscosity models): Smagorinsky and WALE.
#
# Both are types that wrap a collision operator: they compute the eddy viscosity `ν_t` per node and collide
# with the operator whose viscosity is set to `ν + ν_t`. The wrapped operator only needs `scale_viscosity`
# (as for the sponge layer) and `shear_relaxation`, so they combine with BGK, TRT, the regularized family,
# central-moment and cumulant alike.
#
# - `Smagorinsky`: the strain rate is obtained from the non-equilibrium stress of the node itself (Hou et al.
#   1996). It does not read neighbouring nodes and is self-contained in `collide`. Neither the kernels nor
#   `Simulation` were changed for it.
# - `WALE`: needs all components of the velocity gradient (including rotation). The non-equilibrium stress
#   gives only the symmetric part, so the velocity array `sim.u` is differenced with the neighbouring
#   nodes. `step!` updates `sim.u` at every step before the collision (`before_step!`). The kernels take
#   "the operator of this node" with `local_collision(op, I)`, so it uses the same entry point as the sponge layer.
#
# The implementation follows the equations of the published papers:
# - S. Hou, J. Sterling, S. Chen, G. D. Doolen, "A lattice Boltzmann subgrid model for high Reynolds
#   number flows", Fields Inst. Commun. 6, 151 (1996)
# - J. Smagorinsky, Mon. Weather Rev. 91, 99 (1963)
# - F. Nicoud, F. Ducros, "Subgrid-scale stress modelling based on the square of the velocity
#   gradient tensor", Flow Turbul. Combust. 62, 183 (1999)

"""
    AbstractTurbulenceModel <: AbstractCollision

A type that wraps a collision operator and adds a per-node eddy viscosity ([`Smagorinsky`](@ref), [`WALE`](@ref)).
"""
abstract type AbstractTurbulenceModel <: AbstractCollision end

function _check_turbulence_arguments(op::AbstractCollision, C)
    op isa AbstractTurbulenceModel && throw(ArgumentError("turbulence models cannot be nested"))
    op isa LocalViscosity &&
        throw(ArgumentError("give the sponge layer with the sponge keyword of Simulation (it can be combined with a turbulence model)"))
    applicable(shear_relaxation, op) && applicable(scale_viscosity, op, shear_relaxation(op)) ||
        throw(ArgumentError("the collision operator $(nameof(typeof(op))) does not support turbulence models" *
                            " (it needs scale_viscosity and shear_relaxation)"))
    0 < shear_relaxation(op) < 2 ||
        throw(ArgumentError("a turbulence model needs a positive kinematic viscosity (relaxation time τ > 1/2)"))
    C isa Real && isfinite(C) && C >= 0 ||
        throw(ArgumentError("the model constant C must be finite and non-negative: $C"))
    return nothing
end

# ---------------------------------------------------------------------------------------
# Smagorinsky
# ---------------------------------------------------------------------------------------

"""
    Smagorinsky(op; C = 0.1)

Add the Smagorinsky eddy viscosity `ν_t = (C Δ)² |S|` to the collision operator `op` (`Δ = 1` is the grid
spacing, `|S| = √(2 S:S)` the magnitude of the strain rate).

```julia
Simulation(D3Q19(), dims; collision = Smagorinsky(TRT(ν = 1e-4); C = 0.1), ...)
```

The strain rate is obtained from the non-equilibrium stress `Π` of the node itself (Hou et al. 1996). At
first order of the Chapman-Enskog expansion `Π = -(2/3) ρ τ S` (`τ` is the effective relaxation time
including the eddy viscosity), so together with `τ = τ₀ + 3 ν_t` this gives a quadratic equation in `τ`
with a closed-form solution:

    τ = (τ₀ + √(τ₀² + 18 C² Q / ρ)) / 2,   Q = √(2 Π′:Π′)

`Π′` is `Π` with the trace removed (so that the result does not depend on the relaxation rate of the bulk
viscosity). It does not read neighbouring nodes, so it can be combined with the sponge layer, a body force,
open boundaries and interpolated bounce-back, with either streaming scheme and on any backend. `op` is one of
`BGK`, `TRT`, `Regularized`, `RecursiveRegularized`, `CentralMoment`, `Cumulant`.
Only the shear relaxation rate is changed; the magic parameter of `TRT` and `ωb`, `ωh` of `CentralMoment` and `Cumulant` are kept.

Choosing the constant: the theoretical value for homogeneous isotropic turbulence (Lilly) is about 0.17. In
sheared flows (channels, wakes) this dissipates too much, so values around 0.1 are common. With `C = 0` the
result is the same as with `op`.

Uses and limits:

- Runs flows at high Reynolds numbers that the lattice cannot resolve, without diverging. The eddy
  viscosity damps eddies of about the grid spacing, so it raises the viscosity in resolved flows too
  (laminar ones included). Even in a laminar shear flow `ν_t = C² |∂u/∂y|` is not zero (no damping near
  walls is included). If the eddy viscosity should vanish near walls or during transition, use [`WALE`](@ref).
- `viscosity(sim.collision)` returns the molecular viscosity (the viscosity of `op`). The per-node eddy
  viscosity is available from [`eddy_viscosity`](@ref).
- The non-equilibrium part of the initial distributions is built with the molecular viscosity only.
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

Magnitude `√(2 Π′:Π′)` of the traceless part `Π′` of the non-equilibrium stress `Π`.
Since `Π′ = -(2/3) ρ τ S′`, the magnitude of the strain rate is `|S| = √(2 S′:S′) = 3 stress_norm(Π) / (2 ρ τ)`.
"""
@inline function stress_norm(Π::Tuple{SVector{D,T},Vararg{SVector{D,T}}}) where {D,T}
    ## With the argument type written as `NTuple{D,SVector{D,T}}`, `T` cannot be determined for an empty tuple (as in moments.jl)
    tr = sum(ntuple(a -> Π[a][a], Val(D)))
    sq = sum(ntuple(a -> sum(abs2, Π[a]), Val(D)))
    s = 2 * (sq - tr * tr / D)
    ## Values ≤ 0 are not passed to √, so that at nodes with zero strain automatic differentiation (EnzymeVJP
    ## of the adjoint) does not multiply the derivative ∞ of √ by 0 and produce NaN. The value equals
    ## `sqrt(max(s, 0))` (NaN stays NaN if `s` is NaN)
    nonpositive = s <= zero(T)
    return ifelse(nonpositive, zero(T), sqrt(ifelse(nonpositive, one(T), s)))
end

"""
    smagorinsky_time(ω, C, Q, ρ)

Increase `τ_t = 3 ν_t` of the relaxation time due to the Smagorinsky eddy viscosity. `ω = 1/τ₀` is the
original shear relaxation rate and `Q = stress_norm(Π)`. `τ = τ₀ + τ_t` satisfies `τ = τ₀ + 9 C² Q / (2 ρ τ)`.

Computing `(√(τ₀² + x) - τ₀) / 2` directly loses digits in single precision when `x` is small, so it is
written as `x / (2 (τ₀ + √(τ₀² + x)))`.
"""
@inline function smagorinsky_time(ω::T, C::T, Q::T, ρ::T) where {T}
    τ0 = 1 / ω
    x = 18 * C * C * Q / ρ
    return x / (2 * (τ0 + sqrt(τ0 * τ0 + x)))
end

# Convert the increase `τt = 3 ν_t` of the relaxation time to the viscosity factor `1 + ν_t / ν` (`ν = (1/ω - 1/2) / 3`)
@inline viscosity_scale(ω::T, τt::T) where {T} = 1 + 2 * ω * τt / (2 - ω)

"""
    eddy_viscosity(model, hl, δρ, u, lattice, F)

Smagorinsky eddy viscosity `ν_t` from the distributions `hl` of a node (before the collision).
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
_check_working_precision(m::AbstractTurbulenceModel) = _check_working_precision(m.op)
# The sponge layer changes the molecular viscosity. The eddy viscosity is added on top of it
@inline scale_viscosity(sm::Smagorinsky{C,T}, s::T) where {C,T} =
    Smagorinsky(scale_viscosity(sm.op, s), sm.constant)

# ---------------------------------------------------------------------------------------
# WALE
# ---------------------------------------------------------------------------------------

"""
    WALE(op; C = 0.325)

Add the WALE (wall-adapting local eddy-viscosity, Nicoud & Ducros 1999) eddy viscosity to the collision operator `op`:

    ν_t = (C Δ)² (Sᵈ:Sᵈ)^(3/2) / ((S:S)^(5/2) + (Sᵈ:Sᵈ)^(5/4))

With the velocity gradient `g = ∇u` and its symmetric part `S`, `Sᵈ` is the symmetric part of `g²` minus
1/3 of its trace (1/3 in two dimensions too; a two-dimensional flow is treated as a three-dimensional flow
that is uniform in the third direction). `Sᵈ:Sᵈ` vanishes in pure shear (`g² = 0`), so **the eddy viscosity
is zero in a laminar shear flow**, and near walls it decreases with the cube of the wall distance (no damping
function is needed). It acts where rotation dominates (vortex cores): for a rigid rotation `Ω`,
`ν_t = (2/3)^(1/4) C² |Ω|`.

```julia
Simulation(D3Q19(), dims; collision = WALE(TRT(ν = 1e-4)), ...)
```

The velocity gradient is obtained by differencing the velocity array with the neighbouring nodes
(second-order central differences; periodic at the domain edges). `step!` recomputes the velocity at every
step before the collision (running the same kernel as `macroscopic!` one extra time), so it is slower than
[`Smagorinsky`](@ref) (benchmark/README.md). The velocity used for the differences is the post-collision one
from the previous step.

- Differences that reach a wall (solid node) assume the wall lies halfway between nodes and that the flow
  velocity there equals the wall velocity, and use a three-point formula with unequal spacing. With
  interpolated bounce-back (`shape`) the wall is also treated as lying halfway (the wall distance `qw` is
  not used).
- The eddy viscosity is set to zero at open-boundary nodes (there is no outside node to difference with).
- Available with `TwoGrid` and `EsotericPull`, on the CPU and on the GPU. It can be combined with the sponge
  layer, a body force, open boundaries, interpolated bounce-back and moving walls.

Choosing the constant: `C² ≈ 10.6 C_s²` gives the same mean dissipation as the Smagorinsky constant `C_s` in
isotropic turbulence (Ducros, Nicoud & Poinsot, "Wall-adapting local eddy-viscosity models for simulations in
complex geometries", conference paper, section 5, PDF at https://imag.umontpellier.fr/~nicoud/PDF/ICFD_WALE.pdf;
checked against that PDF, whose venue was not confirmed. It cites the manuscript of Nicoud & Ducros then
submitted to Flow Turbul. Combust., published in 1999, which was not accessible). `C_s = 0.1` gives
`C = √10.6 × 0.1 ≈ 0.325` (the default), `C_s = 0.18` gives `C ≈ 0.59`. With `C = 0` the result is the same
as with `op`.

`viscosity(sim.collision)` returns the molecular viscosity. The per-node eddy viscosity is available from [`eddy_viscosity`](@ref).
"""
struct WALE{C<:AbstractCollision,T<:AbstractFloat,AU,AG} <: AbstractTurbulenceModel
    op::C
    constant::T
    ## The velocity and flag arrays (the same arrays as those of the `Simulation`). `nothing` until attached to a `Simulation`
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
# When passed to a kernel, convert the arrays inside to their device-side representation
Adapt.adapt_structure(to, w::WALE) = WALE(w.op, w.constant, Adapt.adapt(to, w.u), Adapt.adapt(to, w.flags))
Adapt.adapt_structure(to, lv::LocalViscosity{<:WALE}) =
    LocalViscosity(Adapt.adapt(to, lv.op), Adapt.adapt(to, lv.scale))

"""
    velocity_gradient(u, flags, I)

Velocity gradient at node `I`, `g[a][b] = ∂u_b/∂x_a`. If neither neighbour is solid, the central difference
`(u(x+1) - u(x-1)) / 2`. If a neighbour is solid, the wall is taken to lie halfway, with the flow velocity
there equal to the `u` of the solid node (the wall velocity), and the derivative of the quadratic through the
three points at `-1/2, 0, 1`, `-(4/3) u_w + u(x) + (1/3) u(x+1)`, is used (likewise on the other side). The
domain edges wrap around periodically. The choice is made with `ifelse`, without branches.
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

The WALE eddy viscosity divided by `C²`, `(Sᵈ:Sᵈ)^(3/2) / ((S:S)^(5/2) + (Sᵈ:Sᵈ)^(5/4))`, from the
velocity gradient `g`.

With `a = S:S`, `s = √(Sᵈ:Sᵈ)`, `m = max(a, s)`, `α = a / m`, `β = s / m` it equals
`√m β³ / (α^(5/2) + β^(5/2))`. One of `α` and `β` is 1, so the denominator is at least 1, and there is
neither overflow nor division by zero in single precision, whether the velocity gradient is small or
large, or either strain or rotation is zero. Zero in pure shear (`s = 0`), `√s` for rotation without
strain (`a = 0`). Zero if the gradient is zero.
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

WALE eddy viscosity at node `I`. Zero at open-boundary nodes and solid nodes.
"""
@inline function eddy_viscosity(w::WALE{C,T}, I::CartesianIndex) where {C,T}
    νt = w.constant * w.constant * wale_operator(velocity_gradient(w.u, w.flags, I))
    return ifelse(@inbounds(w.flags[I]) == FLUID, νt, zero(T))
end

# A WALE without arrays yet (during the initialization of a `Simulation`) behaves as the wrapped operator
@inline local_collision(w::UnboundWALE, I) = w.op
@inline function local_collision(w::WALE{C,T}, I) where {C,T}
    ω = shear_relaxation(w.op)
    return scale_viscosity(w.op, viscosity_scale(ω, 3 * eddy_viscosity(w, I)))
end

# Combined with a sponge layer. The sponge factor multiplies the molecular viscosity; the eddy viscosity is added on top
@inline local_collision(lv::LocalViscosity{<:AbstractTurbulenceModel}, I) =
    local_collision(scale_viscosity(lv.op, @inbounds(lv.scale[I])), I)

# ---------------------------------------------------------------------------------------
# Common delegation
# ---------------------------------------------------------------------------------------

viscosity(m::AbstractTurbulenceModel) = viscosity(m.op)
shear_relaxation(m::AbstractTurbulenceModel) = shear_relaxation(m.op)
check_collision(m::AbstractTurbulenceModel, lat::AbstractLattice) = check_collision(m.op, lat)
# The stability limits of open boundaries are those of the wrapped operator (on the safe side by the eddy viscosity)
open_boundary_limits(m::AbstractTurbulenceModel) = open_boundary_limits(m.op)
outflow_limit(m::AbstractTurbulenceModel, outflow::AbstractOutflow) = outflow_limit(m.op, outflow)
initial_higher(m::AbstractTurbulenceModel, lat::AbstractLattice{D,Q}, ρ::T, Π::NTuple{D,SVector{D,T}},
               u::SVector{D,T}) where {D,Q,T} = initial_higher(m.op, lat, ρ, Π, u)

# ---------------------------------------------------------------------------------------
# Connection to Simulation
# ---------------------------------------------------------------------------------------

"""
    attach_fields(collision, flags, u)

Give the collision operator the arrays of the simulation (flags and velocity). Called at the end of
building a `Simulation`. Does nothing for ordinary operators.
"""
attach_fields(op::AbstractCollision, flags, u) = op
attach_fields(w::WALE, flags, u) = WALE(w.op, w.constant, u, flags)
attach_fields(lv::LocalViscosity{<:WALE}, flags, u) = LocalViscosity(attach_fields(lv.op, flags, u), lv.scale)

"""
    before_step!(sim, step)

Called right before running the kernel of step number `step` (starting at 0). Does nothing for ordinary
operators. For `WALE` it recomputes the velocity array `sim.u` from the current distributions.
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

Return the per-node eddy viscosity `ν_t` (in lattice units) as a host `Array`. These are the values used by
the collision of the next step; zero at solid nodes. All zero for a simulation without a turbulence model.
The effective viscosity is the sum with the molecular viscosity (`viscosity(sim.collision)`, multiplied by
the sponge factor if there is a sponge layer).

Meant for visualization and validation; it copies the distributions to the host to compute.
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
    f = Array(sim.f)
    incoming = _incoming(sim, f, flags, u, _host_distances(sim), _host_openings(sim.openings))
    op = Adapt.adapt(Array, sim.collision)
    ## The eddy viscosity of the next step: the force of the next step (`sim.force`), on the host
    return _smagorinsky_field(op, incoming, flags, Array(sim.ρ), u, sim.lattice, _host_copy(sim.force);
                              outflow = _host_outflow(_step_outflow(sim)), f)
end

# `outflow` and `f` (the post-collision distributions on the host) give the treatment of the density
# boundary nodes, as in the kernels
function _smagorinsky_field(op, incoming::F, flags::Array{UInt8,D}, ρ::Array{T,D}, u::Array{T},
                            lat::AbstractLattice{D,Q},
                            force::Union{SVector{D,T},NodeForce{D,T}};
                            outflow::AbstractOutflow = RegularizedOutflow(), f = nothing) where {F,D,Q,T}
    νt = zeros(T, size(flags))
    for I in CartesianIndices(flags)
        t = flags[I]
        t == SOLID && continue
        FI = node_force(force, I)
        fl, δρ, v = node_state(outflow, incoming(I), t, ρ, u, lat, force, I, f, incoming, op)
        νt[I] = eddy_viscosity(local_collision(op, I), fl, δρ, v, lat, FI)
    end
    return νt
end

# A function that returns the distributions entering a node at the next step. It picks the same wall treatment as `step!`.
function _incoming(sim::Simulation{D,Q,T,L,C,TwoGrid}, f, flags, u, qw, openings) where {D,Q,T,L,C}
    lat = sim.lattice
    F = _host_copy(sim.force)
    isempty(qw) || return I -> _pull_host(f, flags, qw, openings, lat, F, I)
    return sim.open_boundaries || sim.moving_walls ? (I -> pull(f, flags, u, lat, I)) :
           (I -> pull(f, flags, lat, I))
end

function _incoming(sim::Simulation{D,Q,T,L,C,EsotericPull}, f, flags, u, qw, openings) where {D,Q,T,L,C}
    lat = sim.lattice
    walls = sim.open_boundaries || sim.moving_walls ? MovingWalls() : StaticWalls()
    par = Val(isodd(sim.nsteps))
    return I -> esoteric_pull(walls, f, flags, u, lat, I, par)
end

# ---------------------------------------------------------------------------------------
# Eddy diffusivity on the device (turbulent Prandtl number of `ThermalFlow`, issue #191)
# ---------------------------------------------------------------------------------------

"""
    eddy_diffusivity!(κ, sim, κ₀, Pr_t)

Write `κ₀ + ν_t / Pr_t` to the device array `κ` (zero on solid nodes), with the eddy viscosity `ν_t` of the
collision in the next step of `sim`, the values [`eddy_viscosity`](@ref)`(sim)` returns. `ν_t` leaves out
the extra viscosity of a sponge layer. Runs on the backend of `sim`, without a copy to the host.

A step gathers the distributions and then collides, so called right before `step!(sim)` this is the `ν_t` of
the state that step leaves behind (the time of the velocity after it). For `WALE` it is, as in the collision,
the one of the velocity before the step.
"""
function eddy_diffusivity!(κ::AbstractArray{T}, sim::Simulation{D,Q,T}, κ₀::T, Pr_t::T) where {D,Q,T}
    _eddy_diffusivity!(κ, turbulence_model(sim.collision), sim, κ₀, 1 / Pr_t)
    KA.synchronize(sim.backend)
    return κ
end

function _eddy_diffusivity!(κ, model::WALE, sim::Simulation, κ₀, r)
    refresh_velocity!(sim, sim.nsteps)
    wale_diffusivity_kernel!(sim.backend)(κ, sim.flags, model, κ₀, r; ndrange = size(sim.flags))
    return nothing
end

# The wall treatment and the parity are chosen as in `step!` (`_step_one_pass!`, `_step!`)
function _eddy_diffusivity!(κ, ::Smagorinsky, sim::Simulation, κ₀, r)
    if sim.openings !== nothing
        _smagorinsky_diffusivity!(κ, sim, InterpolatedOpenings(), sim.qw, sim.openings, κ₀, r)
    elseif !isempty(sim.qw)
        _smagorinsky_diffusivity!(κ, sim, InterpolatedWalls(), _distances(sim.wall_interpolation, sim.qw), nothing, κ₀, r)
    elseif sim.open_boundaries
        _smagorinsky_diffusivity!(κ, sim, OpenBoundaries(sim.outflow), nothing, nothing, κ₀, r)
    elseif sim.moving_walls
        _smagorinsky_diffusivity!(κ, sim, MovingWalls(), nothing, nothing, κ₀, r)
    else
        _smagorinsky_diffusivity!(κ, sim, StaticWalls(), nothing, nothing, κ₀, r)
    end
    return nothing
end

_smagorinsky_diffusivity!(κ, sim::Simulation{D,Q,T,L,C,TwoGrid}, walls, qw, openings, κ₀, r) where {D,Q,T,L,C} =
    _launch_smagorinsky!(κ, sim, walls, qw, openings, κ₀, r, nothing)
function _smagorinsky_diffusivity!(κ, sim::Simulation{D,Q,T,L,C,EsotericPull}, walls, qw, openings, κ₀, r) where {D,Q,T,L,C}
    if isodd(sim.nsteps)
        _launch_smagorinsky!(κ, sim, walls, qw, openings, κ₀, r, Val(true))
    else
        _launch_smagorinsky!(κ, sim, walls, qw, openings, κ₀, r, Val(false))
    end
    return nothing
end

function _launch_smagorinsky!(κ, sim::Simulation, walls, qw, openings, κ₀, r, par)
    smagorinsky_diffusivity_kernel!(sim.backend)(κ, sim.f, sim.flags, sim.ρ, sim.u, qw, openings, sim.lattice,
                                                 sim.collision, sim.force, walls, _step_outflow(sim), κ₀, r, par;
                                                 ndrange = size(sim.flags))
    return nothing
end

# The distributions entering node `I` in the next step. `par` is the parity of the step for `EsotericPull` and
# `nothing` for `TwoGrid`
@inline _gather(walls, f, flags, u, qw, openings, lat, F, I, ::Nothing) = pull(walls, f, flags, u, lat, I)
@inline _gather(::InterpolatedWalls, f, flags, u, qw, openings, lat, F, I, ::Nothing) =
    pull_interpolated(f, flags, qw, lat, I)
@inline _gather(::InterpolatedOpenings, f, flags, u, qw, openings, lat, F, I, ::Nothing) =
    pull_openings(f, flags, qw, openings, lat, F, I)
@inline _gather(walls, f, flags, u, qw, openings, lat, F, I, par::Val) = esoteric_pull(walls, f, flags, u, lat, I, par)

# With walls at rest every node is computed, without a branch, as in `stream_collide!`
@inline function smagorinsky_diffusivity!(κ, f, flags, ρ, u, qw, openings, lat, op, F, walls::StaticWalls, outflow,
                                          κ₀::T, r::T, par, I) where {T}
    FI = node_force(F, I)
    fl = _gather(walls, f, flags, u, qw, openings, lat, F, I, par)
    δρ, v = moments(fl, lat, FI)
    νt = eddy_viscosity(local_collision(op, I), fl, δρ, v, lat, FI)
    @inbounds κ[I] = ifelse(flags[I] != SOLID, κ₀ + r * νt, zero(T))
    return nothing
end

@inline function smagorinsky_diffusivity!(κ, f, flags, ρ, u, qw, openings, lat, op, F, walls, outflow,
                                          κ₀::T, r::T, par, I) where {T}
    t = @inbounds flags[I]
    if t == SOLID
        @inbounds κ[I] = zero(T)
    else
        FI = node_force(F, I)
        incoming = @inline(J -> _gather(walls, f, flags, u, qw, openings, lat, F, J, par))
        fl, δρ, v = node_state(outflow, incoming(I), t, ρ, u, lat, F, I, f, incoming, op)
        @inbounds κ[I] = κ₀ + r * eddy_viscosity(local_collision(op, I), fl, δρ, v, lat, FI)
    end
    return nothing
end

@kernel inbounds = true function smagorinsky_diffusivity_kernel!(κ, @Const(f), @Const(flags), @Const(ρ), @Const(u),
                                                                 @Const(qw), @Const(openings), lat, op, F, walls,
                                                                 outflow, κ₀, r, par)
    I = @index(Global, Cartesian)
    smagorinsky_diffusivity!(κ, f, flags, ρ, u, qw, openings, lat, op, F, walls, outflow, κ₀, r, par, I)
end

@kernel inbounds = true function wale_diffusivity_kernel!(κ, @Const(flags), model, κ₀, r)
    I = @index(Global, Cartesian)
    κ[I] = ifelse(flags[I] != SOLID, κ₀ + r * eddy_viscosity(model, I), zero(κ₀))
end
