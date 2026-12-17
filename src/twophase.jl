# Gas-liquid two-phase flow: a pressure- and velocity-based LBE for the flow, with surface tension.
#
# The interface is carried by the conservative Allen-Cahn `PhaseField` (phasefield.jl). This file is the
# flow side, which solves the incompressible Navier-Stokes equations with a density that varies with `φ`:
#
#     ∇·u = 0
#     ρ (∂u/∂t + u·∇u) = -∇p + ∇·[μ (∇u + ∇uᵀ)] + F_s + F_b
#
# The formulation follows Fakhari, Mitchell, Leonardi & Bolster, Phys. Rev. E 96, 053301 (2017).
# The moments of the distributions are not density and momentum but the pressure divided by the density,
# `p* = p / (ρ c_s²)`, and the velocity `u`:
#
#     g_q^eq = w_q [ p* + c_q·u/c_s² + (c_q·u)²/(2c_s⁴) - u²/(2c_s²) ]
#
# (the paper's `p* w_q + (Γ_q - w_q)`. The distributions vanish at rest with zero pressure, so, like the
# single-phase "distributions minus the weights", they do not lose digits in single precision.) The density
# does not enter the distributions, so their magnitude does not change between the phases even at large
# density ratios. Instead, the terms arising from the density gradient are added as forces:
#
#     F = F_s + F_b + F_μ  (+ F_p only with pressure_coupling = :force)
#     F_s = μ_φ ∇φ                                   surface tension (chemical-potential form)
#     μ_φ = 4β φ(φ - 1)(φ - 1/2) - κ ∇²φ,  β = 12σ/W,  κ = 3σW/2
#     F_b = ρ g + F_ext                              gravity and uniform body force
#     F_μ = ν [∇u + ∇uᵀ]·∇ρ                          correction for dividing the viscous term by ρ
#     F_p = -p* c_s² ∇ρ                              correction for dividing p by ρ (paper form)
#
# The force enters as `F_q = w_q c_q·F / (ρ c_s²)` (trapezoidal rule), and the velocity is
# `u = Σ c_q g_q + F/(2ρ)`. The strain rate in `F_μ` is computed not by differences but from the
# non-equilibrium second moment of the distributions (local):
#
#     ν [∇u + ∇uᵀ] = -(1 - ω/2) Π^neq,   Π^neq = Σ c_q c_q g_q - p* c_s² I - u u
#
# One step (one call of `step!`) is
#
# 1. Streaming of the phase field, which sets `φⁿ⁺¹` (kernel of phasefield.jl)
# 2. The flow from `n → n+1`. From `φⁿ⁺¹` and its differences, the density, relaxation rate and force are
#    computed per node and the collision is done (one kernel, which also writes `uⁿ⁺¹` and `p*`)
# 3. Collision of the phase field, using `φⁿ⁺¹` and `uⁿ⁺¹` at the same time (kernel of phasefield.jl)
#
# Differences from the paper:
#
# - The pressure correction is not applied as a force `F_p`; instead the pressure part of each population
#   arriving from a neighbour is replaced (default `pressure_coupling = :invariant`, see "Pressure
#   coupling" below). With the paper's `F_p`, `p*` varies like `1/ρ` across the interface, so at large
#   density ratios the result depended on the pressure gauge (the added constant) (issue #76,
#   scripts/27_two_phase_pressure_gauge.jl). The replacing form is gauge independent (to roundoff).
# - When the densities differ, the trace of the non-equilibrium stress (the part proportional to `∇·u`)
#   is relaxed with a separate rate `ωb = 1` (`bulk_relaxation = :auto`). This bulk viscosity damps
#   acoustic modes and is needed for the stability of the replacing form. Side effect: low viscosity and
#   fast flow diverge more easily (especially `:trt`).
# - `∇ρ/ρ` in `F_μ` is by default the difference of `ln ρ` (`density_gradient`)
# - The default collision is regularized, and the default viscosity interpolation is linear in the dynamic
#   viscosity `μ`
#
# It is a type separate from the single-phase `Simulation`; the single-phase kernels (kernels.jl) are
# untouched. Streaming and walls reuse `pull` / `store!` of kernels.jl (two-array, halfway bounce-back) as they are.

# ---- viscosity interpolation ----
#
# How the kinematic viscosity `ν(φ)` inside the interface is determined. All give the value of each phase
# at `φ = 0, 1`.

# In every type, `a` is the value of the `φ = 0` phase and `b` that of the `φ = 1` phase (the interpolated
# quantity itself). Interpolation uses the form `(1 - φ) a + φ b` (with `a + φ (b - a)`, the end values lose
# digits in single precision when the two values differ by orders of magnitude).

# Linear interpolation of the kinematic viscosity (relaxation time): ν = (1 - φ) ν₀ + φ ν₁
struct KinematicLinear{T}
    a::T
    b::T
end
# Linear interpolation of the inverse kinematic viscosity: 1/ν = (1 - φ)/ν₀ + φ/ν₁
struct KinematicHarmonic{T}
    a::T
    b::T
end
# Linear interpolation of the dynamic viscosity μ = ρν: μ = (1 - φ) μ₀ + φ μ₁, ν = μ/ρ
struct DynamicLinear{T}
    a::T
    b::T
end
# Linear interpolation of the inverse dynamic viscosity: 1/μ = (1 - φ)/μ₀ + φ/μ₁, ν = μ/ρ
struct DynamicHarmonic{T}
    a::T
    b::T
end

@inline node_viscosity(v::KinematicLinear, φ, ρ) = (1 - φ) * v.a + φ * v.b
@inline node_viscosity(v::KinematicHarmonic, φ, ρ) = 1 / ((1 - φ) * v.a + φ * v.b)
@inline node_viscosity(v::DynamicLinear, φ, ρ) = ((1 - φ) * v.a + φ * v.b) / ρ
@inline node_viscosity(v::DynamicHarmonic, φ, ρ) = 1 / (((1 - φ) * v.a + φ * v.b) * ρ)

function _viscosity_interpolation(::Type{T}, kind::Symbol, ρ1, ρ0, ν1, ν0) where {T}
    ρ1, ρ0, ν1, ν0 = Float64(ρ1), Float64(ρ0), Float64(ν1), Float64(ν0)
    if kind === :kinematic
        return KinematicLinear{T}(T(ν0), T(ν1))
    elseif kind === :kinematic_harmonic
        return KinematicHarmonic{T}(T(1 / ν0), T(1 / ν1))
    elseif kind === :dynamic
        return DynamicLinear{T}(T(ρ0 * ν0), T(ρ1 * ν1))
    elseif kind === :harmonic
        return DynamicHarmonic{T}(T(1 / (ρ0 * ν0)), T(1 / (ρ1 * ν1)))
    else
        throw(ArgumentError("interpolation must be one of :dynamic, :harmonic, :kinematic, " *
                            ":kinematic_harmonic: $(repr(kind))"))
    end
end

# ---- collision types ----

# Each type holds in `ωb` the relaxation rate of the isotropic part (trace) of the non-equilibrium stress;
# `nothing` means the shear rate `ω`. The trace is proportional to `∇·u`, nearly zero in incompressible
# flow, so a separate rate leaves the flow unchanged (at leading order) and only changes the damping of
# sound (bulk viscosity). `ωb = 1` removes the non-equilibrium trace in one step. When `ω` is close to 2
# (low viscosity), `ωb ≠ ω` makes fast flows diverge more easily (pronounced for `:trt`; section 5 of
# scripts/27_two_phase_pressure_gauge.jl).
#
# Single relaxation time
struct TwoPhaseBGK{B}
    ωb::B
end
TwoPhaseBGK() = TwoPhaseBGK(nothing)
# Two relaxation times. Per node, the rate of the symmetric part comes from the viscosity and that of the
# antisymmetric part from the magic parameter `Λ`
struct TwoPhaseTRT{T,B}
    Λ::T
    ωb::B
end
TwoPhaseTRT{T}(Λ) where {T} = TwoPhaseTRT{T,Nothing}(T(Λ), nothing)
# Project the non-equilibrium part onto the second moment (stress) before relaxing it (regularized)
struct TwoPhaseRegularized{B}
    ωb::B
end
TwoPhaseRegularized() = TwoPhaseRegularized(nothing)

# ---- Pressure coupling ----
#
# `p*` is divided by each node's own density, so the question is how to treat the pressure part of a
# population arriving from a neighbour with a different density (issue #76,
# scripts/27_two_phase_pressure_gauge.jl). The pressure part of the population arriving at node `I` from
# sender `J` in direction `q` is `w_q p*_J` (`p*_J = p_J/(ρ_J c_s²)`). The first three types replace it by
#
#     w_q [p_I/(ρ_I c_s²) + κ (p_J - p_I)/c_s²]
#
# (`p_I`, `p_J`: pressure of the previous step; `ρ_I`, `ρ_J`: densities at the new time). A uniform
# pressure `p₀` then only adds `w_q p₀/(ρ_I c_s²)` in each direction (the pressure part of the equilibrium),
# which streaming and collision leave unchanged (gauge independent). The first moment becomes a difference
# of `∇p` weighted by `-κ`, and no pressure-correction force `F_p` is needed. The choice of `κ` sets the
# stability:
#
# - `InvariantPressure` (default): `κ = 2/(ρ_I + ρ_J)` (divide by the link-midpoint density); bounded
# - `SenderPressure`: `κ = 1/ρ_J` (divide by the sender's density); diverges when the interface moves.
#   For comparison
# - `TransportedPressure`: `κ = 1/ρ_I` (stream `p` itself); interface acoustic modes grow (at density
#   ratio 1000 even with bulk viscosity). For comparison
#
# The other two are the paper's form (up to PR #75) and depend on the gauge:
#
# - `PressureForce`: use the arriving populations as they are and add `F_p = -p* c_s² ∇ρ` as a force
#   (`∇ρ/ρ` is the density difference divided by the density); rescale `p*` by the density ratio when the
#   node density changes. For comparison
# - `ReciprocalPressureForce`: `PressureForce` with `∇ρ/ρ` taken as the difference of `-ρ ∇(1/ρ)`.
#   For comparison
struct InvariantPressure end
struct SenderPressure end
struct TransportedPressure end
struct PressureForce end
struct ReciprocalPressureForce end

"""
    TwoPhaseParameters

The set of constants passed to the two-phase flow kernel (isbits). `ρ0` and `ρ1` are the densities of
the `φ = 0` and `φ = 1` phases, `viscosity` the viscosity interpolation, `collision` the collision type,
`density_gradient` how the density gradient for the viscous correction is computed, `coupling` the
treatment of the pressure (pressure coupling, e.g. `InvariantPressure`), `β4 = 4β`, `κ` the free-energy
coefficient, `gravity` the gravitational acceleration and `force` the uniform body force.
"""
struct TwoPhaseParameters{D,T,V,C,G,K}
    ρ0::T
    ρ1::T
    viscosity::V
    collision::C
    density_gradient::G
    coupling::K
    β4::T
    κ::T
    gravity::SVector{D,T}
    force::SVector{D,T}
end

"""
    TwoPhase(lattice, dims; density, viscosity, surface_tension, width, mobility, kwargs...)

Simulation of two immiscible fluids (gas-liquid two-phase flow). The interface is carried by a
conservative Allen-Cahn phase field ([`PhaseField`](@ref)), and the flow is solved with a pressure- and
velocity-based LBE (Fakhari et al., Phys. Rev. E 96, 053301 (2017)). One `step!(tp)` advances both the
interface and the flow by one step.

`φ = 1` is the first phase and `φ = 0` the second. The density is `ρ = ρ₀ + φ (ρ₁ - ρ₀)`.

# Keyword arguments
- `density = (ρ₁, ρ₀)`: densities of the two phases (required). The first is the `φ = 1` phase. In
  lattice units; the lighter one is usually set to 1
- `viscosity = (ν₁, ν₀)`: kinematic viscosities of the two phases (required, lattice units). The dynamic
  viscosity is `μ = ρν`
- `surface_tension`: surface tension `σ` (required, lattice units, 0 or more)
- `width`: interface width `W` (required). As in [`PhaseField`](@ref)
- `mobility`: mobility `M` (required). As in [`PhaseField`](@ref)
- `phase = 0`: initial value of `φ`. A number, an array, or a function of the node indices `(i, j[, k])`.
  Give the interface the tanh profile with [`interface_profile`](@ref)
- `velocity`: initial velocity. A tuple of length `D` (uniform) or a function of the node indices
  returning a tuple of length `D`. At rest by default
- `pressure = 0`: initial pressure `p`. A number, an array, or a function of the node indices. With
  gravity, starting from the hydrostatic pressure avoids the sound waves of the start-up. Adding a
  constant does not change the result (see "Pressure gauge" below)
- `gravity`: gravitational acceleration (length `D`). Gives the body force `ρ g`
- `force`: uniform body force (length `D`, a force density independent of the density). Used for flows
  driven by a pressure gradient
- `interpolation = :dynamic`: how the viscosity inside the interface is set. `:dynamic` (dynamic
  viscosity `μ` linear in `φ`), `:harmonic` (inverse of `μ` linear), `:kinematic` (kinematic viscosity
  `ν`, i.e. the relaxation time, linear), `:kinematic_harmonic` (inverse of `ν` linear)
- `collision = :regularized`: collision type. `:regularized`, `:trt` (magic parameter `Λ`) or `:bgk`
- `Λ = 3/16`: magic parameter of `:trt`
- `density_gradient = :log`: how `∇ρ/ρ` for the viscous correction is computed. `:log` (difference of
  `ln ρ`) or `:linear` (density difference divided by the density; the paper's form)
- `pressure_coupling = :invariant`: how the pressure part of populations arriving from a neighbour with a
  different density is treated (see "Pressure gauge" below). Besides `:invariant` (default), the options
  are for comparison: `:force` is the paper's form (the default up to PR #75; depends on the pressure
  gauge), `:force_reciprocal`, `:sender`, `:transport`.
- `bulk_relaxation = :auto`: relaxation rate of the trace of the non-equilibrium stress (the part
  proportional to `∇·u`). A number in (0, 2), `nothing` (same rate as shear; the behaviour up to PR #75),
  or `:auto` (1 when the coupling replaces the pressure part and the two densities differ, otherwise
  `nothing`). The value 1 is a bulk viscosity that damps sound and is needed for the stability of
  `:invariant` (with `nothing`, interface acoustic modes grow). It does not change incompressible results
  at leading order, but makes low-viscosity fast flows diverge more easily (see "Parameter guidelines" below).
- `solid`: solid nodes. An array of `Bool` or a function of the node indices returning a `Bool`
- `contact_angle = 90`: contact angle of the walls in degrees, in (0, 180), measured inside the `φ = 1`
  phase (below 90° the `φ = 1` phase wets the walls). See "Contact angle" below
- `T = Float32`: precision of the simulation
- `backend = CPU()`: KernelAbstractions backend
- `phase_lattice`, `stencil`: lattice of the phase-field distributions and lattice of the differences
  (`lattice` and `stencil` of [`PhaseField`](@ref)). The default is `D2Q9()` in 2D and `D3Q19()` in 3D

The edges of the domain are periodic. Solid nodes are bounded by halfway bounce-back (no slip, wall
halfway between nodes). The walls have neutral wetting (contact angle 90°) unless `contact_angle` is
given. Only two-array streaming is supported. Open boundaries, interpolated bounce-back (`shape`),
moving walls, `EsotericPull`, sponge layers and 16-bit storage (`storage`, see [`Simulation`](@ref)) are
not supported (passing them throws an `ArgumentError`, also together with `contact_angle`).

# Contact angle
The wall condition is `∂φ/∂n = (4/W) φ(1 - φ) cos θ` (`n` the normal pointing into the wall; Benioug,
Appl. Comput. Mech. 19 (2025) 21, eq. 3), which the tanh interface profile satisfies exactly where a
straight interface meets a flat wall at the angle `θ`. It sets the value of `φ` at the solid neighbours
read by the differences of `φ` (`∇φ` and `∇²φ` in the surface tension and in the normal of the phase
field, and the neighbour densities of the viscous correction). That value is the condition integrated exactly along the wall normal from the mirrored fluid
node, `logit φ_solid = logit φ_mirror + 4 cos θ / W`. The phase-field populations still bounce back,
so the total of `φ` is conserved to roundoff.

The condition is meant for flat walls along the lattice axes. It is applied per direction of the
stencil: where exactly one component of the lattice velocity points into a solid axial neighbour. The
other directions that reach a solid node (towards a concave edge or corner, or a convex corner) keep the
neutral treatment, so nodes next to edges and corners get the angle only partly, and staircase
approximations of curved walls do not get it accurately.

A 2D droplet on a flat wall (density ratio 1, `W = 4`, `scripts/57_contact_angle.jl`) relaxed to within
1.8° of the set angle for 30°–150° (within 0.6° for 60°–150°), with initial radii of 20 and 40 nodes.
The angle is slightly smaller than the set value on the wetting side (28.3° and 28.5° for 30°); this
error does not shrink with the droplet size at fixed `W` but does with a wider interface. At density
ratio 1000 (droplet heavy, kinematic viscosities 0.002 and 0.1) it came within 0.6° for 60° and 120°
(with a liquid viscosity of 0.01 the angle was still moving after 150,000 steps), and in 3D (D3Q19,
radius 12) within 0.7° for 60° and 120°. Below 30° and above 150° it was not checked. The angle relaxes slowly: with `M = 0.02`,
`ν = 0.1` and `σ = 0.01` it took 25,000–170,000 steps for an initial radius of 20 nodes (longer for
smaller angles), and about twice as many for 40 nodes.

# Parameter guidelines
The values are the range checked with `scripts/18_two_phase_flow.jl` (mainly D2Q9). Values for the
current default are from `scripts/27_two_phase_pressure_gauge.jl`.

- **Interface width** `W = 4`–`5`. At density ratio 1 the relative error of the Laplace pressure jump
  is `-16/(15 W²)` (-7% for `W = 4`; error of the differences of `∇φ`). `W = 3` in the
  density-ratio-1000 rising bubble diverged with the PR #75 form and runs with the current default.
- **Mobility** `M = 0.02`–`0.1`. Too small and the interface cannot keep its shape (`M = 0.002` in the
  density-ratio-1000 rising bubble diverged with the PR #75 form and runs with the current default).
  Too large and the interface does not follow the flow
- **Velocity** `|u| ≲ 0.1`. For flows with gravity, make the characteristic velocity `√(g L)`
  0.005–0.04. With bulk viscosity
  (`bulk_relaxation = 1`, the default when the densities differ) the limit drops at low viscosity: in a
  Poiseuille flow between walls (uniform viscosity, started from the parabolic profile) `:regularized`
  ran up to a peak velocity of 0.15 at kinematic viscosity 0.002, 0.1 at 0.001 and 0.05 at 0.0003
  (0.2 in all cases with `nothing`).
- **Surface tension** `σ` from 1e-4 to 1e-2 was checked. The spurious currents, as a capillary number
  `μ |u| / σ`, are 2e-4 (density ratio 1) to 8e-4 (density ratio 1000). They decrease with larger `W`
- **Viscosity** Kinematic viscosity down to about 0.002 in both phases. In the density-ratio-1000
  rising bubble (a slow flow), liquid `ν = 0.0005` (`Re = 300`) and `0.00016` (`Re = 1000`) diverged with the PR #75 form and run with
  the current default.
- **Viscosity interpolation** The default `:dynamic` is robust for moving interfaces. In steady flows
  dominated by shear along the interface (layered flows), `:harmonic` is one order of magnitude more
  accurate (closer to the sharp-interface solution). However, with `:harmonic` the kinematic viscosity
  inside the interface becomes smaller than in either phase (by a factor of about `4/r` at density
  ratio `r`), so the velocity error is large for moving interfaces
- **Collision** The default `:regularized` is the most robust. Combined with bulk viscosity, `:trt`
  diverges easily in fast flows (Poiseuille flow between walls: diverges even at peak velocity 0.02 for kinematic viscosity 0.002
  or below; runs up to 0.05 at 0.01 and 0.2 at 0.03). Keep the velocity small when using `:trt` with
  different densities. `:bgk` diverged in the density-ratio-1000 rising bubble with the PR #75 form and
  runs with the current default.
- **Density ratio** 1 to 1000 was checked (a rising bubble also ran at 10000). It runs in single
  precision too (in the rising bubble, the difference from double precision is about 1e-3 in `φ`)

# Pressure gauge
Adding a constant `p₀` to the initial pressure leaves the velocity and `φ` unchanged to roundoff and
shifts the pressure by `p₀` (default `pressure_coupling = :invariant`, `bulk_relaxation = :auto`). The
populations carry `p* = p/(ρ c_s²)`, so the pressure part `w_q p*_J` of a population arriving from a
neighbour does not by itself re-divide the neighbour's pressure by the local density. The pressure part
of each arriving population is therefore replaced by
`w_q [p_I/(ρ_I c_s²) + 2 (p_J - p_I)/((ρ_I + ρ_J) c_s²)]` (`p_I`, `p_J`: pressure of the previous step;
`ρ`: density at the new time). A uniform `p₀` only adds `w_q p₀/(ρ_I c_s²)`, i.e. it changes the pressure
part of the equilibrium by the same amount and does not affect the velocity. Pressure differences are
divided by the mean density of the two sides of the link. On its own this lets acoustic modes across the
interface grow, so when the densities differ the trace of the stress is relaxed with rate 1
(`bulk_relaxation = :auto`).

With the form up to PR #75 (the paper's form, `pressure_coupling = :force, bulk_relaxation = nothing`),
the heavy-phase pressure of a static flat interface settled to a constant multiple of the light-phase
pressure (about 1/4 at density ratio 1000, `W = 4`), and the centroid height at `t = 3` of the
density-ratio-1000 rising bubble changed by about 10% (160 cells across) with the gauge. With the current
default the change is below 1e-5 (scripts/27_two_phase_pressure_gauge.jl).

In single precision (`T = Float32`) keep the gauge of the same order as the pressure variations in the
flow. The populations exclude the pressure part, but the pressure `P = p/c_s²` itself is part of the
state, so when `|p₀|` is much larger than the variations the subtraction `P_J - P_I` loses digits (if
`|p₀|` is 1e4 times the variation, 4 of the 7 significant digits are lost). In single precision the
heavy-phase pressure carries roundoff of about 1% of the maximum pressure (compared with double
precision).

# Results
- [`scalar`](@ref)`(tp)`: `φ`
- [`velocity`](@ref)`(tp)`: velocity, of shape `(dims..., D)`
- [`pressure`](@ref)`(tp)`: pressure `p`
- [`density`](@ref)`(tp)`: density `ρ(φ)`
- `tp.phase`: the [`PhaseField`](@ref) carrying the interface (read only; do not advance the interface
  alone with `step!(tp.phase)`)

# Examples
```julia
## A droplet at rest (density ratio 1000). The pressure inside is higher by σ/R
N, R, W = 128, 25, 4
tp = TwoPhase(D2Q9(), (N, N); density = (1000, 1), viscosity = (0.1, 0.1),
              surface_tension = 1e-3, width = W, mobility = 0.02,
              phase = (i, j) -> interface_profile(R - hypot(i - N / 2, j - N / 2), W))
step!(tp, 20000)
p = pressure(tp)
p[N ÷ 2, N ÷ 2] - p[1, 1]    ## ≈ σ/R
```
"""
mutable struct TwoPhase{D,Q,T<:AbstractFloat,L<:AbstractLattice{D,Q},P<:PhaseField{D},
                        PR<:TwoPhaseParameters{D,T},B,AF<:AbstractArray{T},AR<:AbstractArray{T,D}}
    const lattice::L
    ## The phase field carrying the interface. The flow also uses the solid flags `phase.flags`, the
    ## array of `φ` `phase.φ` and the velocity array `phase.u` held here
    const phase::P
    const parameters::PR
    const surface_tension::T
    const backend::B
    ## Post-collision populations, of shape (dims..., Q). For couplings that replace the pressure part (the default
    ## `:invariant` etc.) this is the post-collision population minus its pressure part `w_q p*`
    ## (`stores_pressure_free`)
    g::AF
    gtmp::AF
    ## Pressure divided by `c_s²`, `P = p/c_s² = p* ρ`; rewritten every step
    p::AR
    ## Array receiving the next step's `P` (neighbours are read, so writes go to a separate array)
    ptmp::AR
    ## Density at the last fluid update (used only by `:force` and `:force_reciprocal` to rescale `p*`
    ## when the node density changes)
    const ρ::AR
    nsteps::Int
end

function _twophase_collision(::Type{T}, kind::Symbol, Λ, ωb) where {T}
    Λ isa Real && isfinite(Λ) && Λ > 0 ||
        throw(ArgumentError("the magic parameter Λ must be a positive finite number: $(Λ)"))
    ωb === nothing || (ωb isa Real && 0 < ωb < 2) ||
        throw(ArgumentError("bulk_relaxation must be :auto, a number in (0, 2), or nothing: $(repr(ωb))"))
    b = ωb === nothing ? nothing : T(ωb)
    b === nothing || 0 < b < 2 ||
        throw(ArgumentError("bulk_relaxation = $(ωb) is not in (0, 2) in precision $T"))
    if kind === :bgk
        return TwoPhaseBGK(b)
    elseif kind === :trt
        isfinite(T(Λ)) && T(Λ) > 0 ||
            throw(ArgumentError("the magic parameter Λ = $(Λ) cannot be represented in precision $T"))
        return TwoPhaseTRT{T,typeof(b)}(T(Λ), b)
    elseif kind === :regularized
        return TwoPhaseRegularized(b)
    else
        throw(ArgumentError("collision must be one of :bgk, :trt, :regularized: $(repr(kind))"))
    end
end

_neutral_angle(θ) = θ isa Real && θ == 90

_pair(x, name) = x isa Union{Tuple,AbstractVector} && length(x) == 2 && all(v -> v isa Real, x) ?
                 (x[1], x[2]) : throw(ArgumentError("$name must be a pair of values for the two phases (φ = 1 phase, φ = 0 phase): $x"))

function TwoPhase(lattice::AbstractLattice{D,Q}, dims; density, viscosity, surface_tension, width,
                  mobility, phase = 0, velocity = nothing, pressure = 0,
                  gravity = ntuple(_ -> 0, Val(D)), force = ntuple(_ -> 0, Val(D)),
                  interpolation::Symbol = :dynamic, collision::Symbol = :regularized, Λ = 3 / 16,
                  density_gradient::Symbol = :log, pressure_coupling::Symbol = :invariant, bulk_relaxation = :auto,
                  solid = nothing, T::Type{<:AbstractFloat} = Float32, backend = CPU(),
                  phase_lattice::AbstractLattice = _default_phase_lattice(Val(D)),
                  stencil = _default_phase_lattice(Val(D)),
                  streaming::AbstractStreaming = TwoGrid(), wall_velocity = nothing,
                  velocity_bc = nothing, density_bc = nothing, shape = nothing,
                  interpolated::Bool = false, sponge = nothing, contact_angle = 90,
                  storage = nothing) where {D,Q}
    storage === nothing || storage === T || throw(ArgumentError(
        "TwoPhase does not support 16-bit storage (storage = $storage); its distributions are stored in T = $T"))
    inv_cs2(lattice, Float64) == 3 && Q > 2D + 1 || throw(ArgumentError(
        "the lattice of the two-phase flow must be one of D2Q9, D3Q19, D3Q27: $(nameof(typeof(lattice)))"))
    streaming isa TwoGrid ||
        throw(ArgumentError("TwoPhase is only available with streaming = TwoGrid()" *
                            (_neutral_angle(contact_angle) ? "" : " (also with a contact angle)")))
    velocity_bc === nothing && density_bc === nothing ||
        throw(ArgumentError("TwoPhase does not support open boundaries (velocity_bc, density_bc)"))
    shape === nothing && !interpolated ||
        throw(ArgumentError("TwoPhase does not support interpolated bounce-back (shape, interpolated)" *
                            (_neutral_angle(contact_angle) ? "" : "; the contact angle is only imposed on walls of solid nodes")))
    wall_velocity === nothing || throw(ArgumentError("TwoPhase does not support moving walls (wall_velocity)"))
    sponge === nothing || throw(ArgumentError("TwoPhase does not support sponge layers (sponge)"))
    length(gravity) == D || throw(ArgumentError("gravity must have length $D (the lattice dimension)"))
    length(force) == D || throw(ArgumentError("force must have length $D (the lattice dimension)"))
    spacedim(phase_lattice) == D ||
        throw(ArgumentError("the dimension of phase_lattice does not match the lattice dimension $D"))
    ρ1, ρ0 = _pair(density, "density")
    ν1, ν0 = _pair(viscosity, "viscosity")
    all(x -> isfinite(x) && x > 0, (ρ1, ρ0)) ||
        throw(ArgumentError("the densities must be positive finite numbers: $density"))
    all(x -> isfinite(x) && x > 0, (ν1, ν0)) ||
        throw(ArgumentError("the kinematic viscosities must be positive finite numbers: $viscosity"))
    surface_tension isa Real && isfinite(surface_tension) && surface_tension >= 0 ||
        throw(ArgumentError("the surface tension must be a finite number, 0 or more: $surface_tension"))

    ## Interface. PhaseField checks the arguments (dims, mobility, width, solid, velocity, initial value)
    field = PhaseField(phase_lattice, dims; mobility, width, stencil, T, backend, solid, velocity,
                       initial = phase, contact_angle)
    σ, W = Float64(surface_tension), Float64(width)
    visc = _viscosity_interpolation(T, interpolation, ρ1, ρ0, ν1, ν0)
    dg = density_gradient === :log ? LogDensityGradient() :
         density_gradient === :linear ? LinearDensityGradient() :
         throw(ArgumentError("density_gradient must be :log or :linear: $(repr(density_gradient))"))
    pc = pressure_coupling === :invariant ? InvariantPressure() :
         pressure_coupling === :sender ? SenderPressure() :
         pressure_coupling === :transport ? TransportedPressure() :
         pressure_coupling === :force ? PressureForce() :
         pressure_coupling === :force_reciprocal ? ReciprocalPressureForce() :
         throw(ArgumentError("pressure_coupling must be one of :invariant, :sender, :transport, :force, " *
                             ":force_reciprocal: $(repr(pressure_coupling))"))
    ## Bulk viscosity stabilizes the couplings that replace the pressure part (with equal densities
    ## `κ = 1/ρ` coincides with the paper's form, so it is not needed)
    ωb = bulk_relaxation === :auto ? (stores_pressure_free(pc) && ρ1 != ρ0 ? 1 : nothing) : bulk_relaxation
    op = _twophase_collision(T, collision, Λ, ωb)
    prm = TwoPhaseParameters{D,T,typeof(visc),typeof(op),typeof(dg),typeof(pc)}(
        T(ρ0), T(ρ1), visc, op, dg, pc, T(4 * 12σ / W), T(3σ * W / 2),
        SVector{D,T}(gravity), SVector{D,T}(force))
    all(isfinite, (prm.ρ0, prm.ρ1, prm.β4, prm.κ)) && all(isfinite, prm.gravity) &&
        all(isfinite, prm.force) && prm.ρ0 > 0 && prm.ρ1 > 0 ||
        throw(ArgumentError("the density, surface tension, gravity or body force cannot be represented in precision $T"))
    ## Check the relaxation rate inside the interface too (with `:harmonic` the kinematic viscosity there is smaller than in either phase)
    for φ in range(zero(T), one(T); length = 101)
        ω = twophase_relaxation(prm, φ, twophase_density(prm, φ))
        isfinite(ω) && 0 < ω < 2 || throw(ArgumentError(
            "with viscosity = $(viscosity), density = $(density), interpolation = " *
            "$(repr(interpolation)), the relaxation rate $(ω) at φ = $(φ) is not in (0, 2) in precision $T"))
        if op isa TwoPhaseTRT
            ωm = trt_antisymmetric_rate(op, ω)
            isfinite(ωm) && 0 < ωm < 2 || throw(ArgumentError(
                "with Λ = $(Λ), the antisymmetric relaxation rate $(ωm) at φ = $(φ) is not in (0, 2) in precision $T"))
        end
    end

    flags, φ, u = Array(field.flags), Array(field.φ), Array(field.u)
    g, p = _twophase_distribution(lattice, field.stencil, flags, φ, u, pressure, prm, field.walls)
    return _twophase(lattice, field, prm, T(σ), backend, g, p)
end

# Initial populations (post-collision populations at time 0). Starts from the equilibrium of the given
# pressure and velocity. The post-collision first moment is `u + F/(2ρ)`, so that part is added (`F` is
# surface tension, gravity, and the pressure correction for `:force`; the viscous correction is zero at
# equilibrium).
function _twophase_distribution(lattice::AbstractLattice{D,Q}, stencil, flags::Array{UInt8,D},
                                φ::Array{T,D}, u::Array{T}, pressure,
                                prm::TwoPhaseParameters{D,T}, walls) where {D,Q,T}
    pressure isa AbstractArray && size(pressure) != size(flags) &&
        throw(ArgumentError("the size of pressure $(size(pressure)) does not match $(size(flags))"))
    g = zeros(T, size(flags)..., Q)
    p = zeros(T, size(flags))
    c, w = velocities(lattice), weights(lattice, T)
    for I in CartesianIndices(flags)
        flags[I] == SOLID && continue
        ∇φ, Δφ, _, Gp = twophase_derivatives(φ, flags, stencil, I, walls, prm)
        ρ = twophase_density(prm, φ[I])
        p[I] = T(3 * _at(pressure, I))
        ps = p[I] / ρ
        isfinite(ps) || throw(ArgumentError("the initial pressure is not finite in precision $T at node $(Tuple(I))"))
        a = (twophase_chemical_potential(prm, φ[I], Δφ) / ρ) * ∇φ + prm.gravity + prm.force / ρ - (ps / 3) * Gp
        geq = pressure_equilibrium(ps, node_velocity(u, I, T), lattice)
        free = stores_pressure_free(prm.coupling)
        for q in 1:Q
            g[I, q] = geq[q] + w[q] * 3 * sdot(c[q], a) / 2 - ifelse(free, w[q] * ps, zero(T))
        end
    end
    return g, p
end

# Function barrier: types are concrete from here on.
function _twophase(lattice::L, field::P, prm::PR, σ::T, backend::B, gh::Array{T},
                   ph::Array{T,D}) where {D,Q,T,L<:AbstractLattice{D,Q},P<:PhaseField{D},
                                          PR<:TwoPhaseParameters{D,T},B}
    g = KA.allocate(backend, T, size(gh))
    gtmp = KA.allocate(backend, T, size(gh))
    copyto!(g, gh)
    copyto!(gtmp, gh)
    ρh = map(φ -> twophase_density(prm, φ), Array(field.φ))
    p, ptmp, ρ = ntuple(_ -> KA.allocate(backend, T, size(ph)), 3)
    copyto!(p, ph)
    copyto!(ptmp, ph)
    copyto!(ρ, ρh)
    return TwoPhase{D,Q,T,L,P,PR,B,typeof(g),typeof(p)}(lattice, field, prm, σ, backend, g, gtmp, p, ptmp, ρ, 0)
end

Base.size(tp::TwoPhase) = size(tp.phase)
Base.eltype(::TwoPhase{D,Q,T}) where {D,Q,T} = T

function Base.show(io::IO, tp::TwoPhase{D,Q,T}) where {D,Q,T}
    prm = tp.parameters
    print(io, "TwoPhase(", nameof(typeof(tp.lattice)), ", ", join(size(tp), "×"), ", ", T,
          ", ρ = (", prm.ρ1, ", ", prm.ρ0, "), σ = ", tp.surface_tension,
          ", W = ", tp.phase.width, ", ", nameof(typeof(tp.backend)), ", ", tp.nsteps, " steps)")
end

"""
    surface_tension(tp::TwoPhase)

The surface tension `σ` in lattice units.
"""
surface_tension(tp::TwoPhase) = tp.surface_tension

mobility(tp::TwoPhase) = mobility(tp.phase)
interface_width(tp::TwoPhase) = interface_width(tp.phase)

"""
    issolid(tp::TwoPhase)

The solid nodes as a `Bool` array on the host.
"""
issolid(tp::TwoPhase) = issolid(tp.phase)

# ---- per-node operations ----

# How the density gradient divided by the density, `∇ρ/ρ = ∇ln ρ`, used for the viscous correction is
# computed.
#
# - `LogDensityGradient`: difference of `ln ρ`, `(1/c_s²) Σ w_q c_q ln(ρ(x + c_q)/ρ(x))`
# - `LinearDensityGradient`: density difference divided by the density,
#   `(1/c_s²) Σ w_q c_q (ρ(x + c_q) - ρ(x)) / ρ(x)` (the paper's form)
#
# At large density ratios, in the tail on the light side of the interface the density changes by a factor
# of `e^(4/W)` per node (the tail of the tanh profile is exponential). The central difference of an
# exponential `e^(ax)` divided by its own value is `sinh(a)`, which for `W = 4` (`a = 1`) is 18% larger
# than the true `a`. The difference of `ln ρ` is exact in this tail.
struct LogDensityGradient end
struct LinearDensityGradient end

# `ln(a/b)` by the series of `2 atanh(z)`, `z = (a - b)/(a + b)` (up to z¹¹). Faster than calling `log`
# (flow and interface together: 45 → 60 MLUPS for single-precision D2Q9 on the CPU). The relative error is
# 3e-4 for a density ratio of 4 between neighbouring nodes (diagonal neighbour in the tail of a `W = 4`
# interface) and 3e-3 for 7 (`W = 3`). Large ratios are underestimated (-23% at 100; this happens for
# interfaces started from a step or sharper than `W`, and the error weakens the viscous correction).
@inline function log_ratio(a::T, b::T) where {T}
    z = (a - b) / (a + b)
    z2 = z * z
    return 2 * z * (1 + z2 * (T(1) / 3 + z2 * (T(1) / 5 + z2 * (T(1) / 7 + z2 * (T(1) / 9 + z2 * (T(1) / 11))))))
end

"""
    twophase_derivatives(φ, flags, stencil, I, walls, prm)

`∇φ` and `∇²φ` at node `I`, two versions of the density gradient divided by the density (for the
viscous correction and for the pressure correction),
and the neighbour densities used in the differences (per `stencil` direction; mirrored at walls for solid
directions).
Isotropic differences with the weights of the lattice `stencil`:

    ∇φ  ≈ (1/c_s²) Σ w_q c_q (φ(x + c_q) - φ(x))
    ∇²φ ≈ (2/c_s²) Σ w_q (φ(x + c_q) - φ(x))

The `∇ρ/ρ` for the viscous correction follows `prm.density_gradient` (default: difference of `ln ρ`).
The one for the pressure
correction follows `prm.coupling`: zero for the default `:invariant` (and `:sender`, `:transport`), which
use no pressure-correction force; for `:force`, the density difference divided by the density,
`(1/c_s²) Σ w_q c_q (ρ(x + c_q) - ρ(x)) / ρ(x)` (paper form). Both use densities with the overshoot of `φ` clamped.

The edges of the domain are periodic. In directions where the neighbour is a solid node, the value at the
position mirrored at the wall face is used, as in [`phase_gradient`](@ref) (neutral wetting), or with
`walls = WettingWalls(a)` the ghost value of the contact angle.
`walls = Val(false)` is for domains without solid nodes and skips the solid test.
"""
@inline function twophase_derivatives(φ::AbstractArray{T}, flags, st::AbstractLattice{D,Q},
                                      I::CartesianIndex{D}, walls,
                                      prm::TwoPhaseParameters{D,T}) where {T,D,Q}
    c = velocities(st)
    w = weights(st, T)
    d = phase_differences(φ, flags, st, I, walls)
    k = inv_cs2(st, T)
    φI = @inbounds φ[I]
    ρ = twophase_density(prm, φI)
    ρn = ntuple(@inline(q -> twophase_density(prm, φI + d[q])), Val(Q))
    ∇φ = k * tuplesum(ntuple(@inline(q -> (w[q] * d[q]) * SVector{D,T}(c[q])), Val(Q)))
    Δφ = 2 * k * tuplesum(ntuple(@inline(q -> w[q] * d[q]), Val(Q)))
    Gμ = log_density_gradient(prm.density_gradient, ρ, ρn, st)
    Gp = pressure_density_gradient(prm.coupling, ρ, ρn, st)
    return ∇φ, Δφ, Gμ, Gp, ρn
end

# `Gp` (difference of `∇ρ/ρ`) for the pressure-correction force `F_p/ρ = -(p*/3) Gp`. Zero for the
# couplings that replace the pressure part (`InvariantPressure`, `SenderPressure`, `TransportedPressure`).
@inline pressure_density_gradient(::Union{InvariantPressure,SenderPressure,TransportedPressure}, ρ::T, ρn::NTuple{Q,T}, st::AbstractLattice{D,Q}) where {D,Q,T} =
    zero(SVector{D,T})
@inline pressure_density_gradient(::PressureForce, ρ::T, ρn::NTuple{Q,T}, st::AbstractLattice{D,Q}) where {D,Q,T} =
    log_density_gradient(LinearDensityGradient(), ρ, ρn, st)
@inline function pressure_density_gradient(::ReciprocalPressureForce, ρ::T, ρn::NTuple{Q,T},
                                           st::AbstractLattice{D,Q}) where {D,Q,T}
    c = velocities(st)
    w = weights(st, T)
    return inv_cs2(st, T) * tuplesum(ntuple(@inline(q -> (w[q] * (1 - ρ / ρn[q])) * SVector{D,T}(c[q])), Val(Q)))
end

@inline function log_density_gradient(::LinearDensityGradient, ρ::T, ρn::NTuple{Q,T},
                                      st::AbstractLattice{D,Q}) where {D,Q,T}
    c = velocities(st)
    w = weights(st, T)
    return (inv_cs2(st, T) / ρ) * tuplesum(ntuple(@inline(q -> (w[q] * (ρn[q] - ρ)) * SVector{D,T}(c[q])), Val(Q)))
end

@inline function log_density_gradient(::LogDensityGradient, ρ::T, ρn::NTuple{Q,T},
                                      st::AbstractLattice{D,Q}) where {D,Q,T}
    c = velocities(st)
    w = weights(st, T)
    return inv_cs2(st, T) * tuplesum(ntuple(@inline(q -> (w[q] * log_ratio(ρn[q], ρ)) * SVector{D,T}(c[q])), Val(Q)))
end

# Difference from the neighbour in each direction, `φ(x + c_q) - φ(x)`. Solid nodes are handled as in `phase_gradient`.
@inline function phase_differences(φ::AbstractArray{T}, flags, st::AbstractLattice{D,Q},
                                   I::CartesianIndex{D}, walls::Union{Val{true},WettingWalls}) where {T,D,Q}
    c = velocities(st)
    sz = size(flags)
    φI = @inbounds φ[I]
    return ntuple(@inline(q -> wall_neighbour(φ, flags, I, c[q], sz, φI, walls) - φI), Val(Q))
end

@inline function phase_differences(φ::AbstractArray{T}, flags, st::AbstractLattice{D,Q},
                                   I::CartesianIndex{D}, ::Val{false}) where {T,D,Q}
    c = velocities(st)
    sz = size(flags)
    φI = @inbounds φ[I]
    return ntuple(@inline(q -> @inbounds(φ[upstream(I, -c[q], sz)]) - φI), Val(Q))
end

# Density. The overshoot of `φ` (below 0, above 1) is clamped: at large density ratios a slightly negative
# `φ` would make the density negative.
@inline twophase_density(prm::TwoPhaseParameters{D,T}, φ::T) where {D,T} =
    (φc = clamp(φ, zero(T), one(T)); (1 - φc) * prm.ρ0 + φc * prm.ρ1)

# Shear relaxation rate `ω = 1 / (ν/c_s² + 1/2)`.
@inline twophase_relaxation(prm::TwoPhaseParameters{D,T}, φ::T, ρ::T) where {D,T} =
    1 / (3 * node_viscosity(prm.viscosity, clamp(φ, zero(T), one(T)), ρ) + T(1) / 2)

# Chemical potential `μ_φ = 4β φ(φ - 1)(φ - 1/2) - κ ∇²φ`.
@inline twophase_chemical_potential(prm::TwoPhaseParameters{D,T}, φ::T, Δφ::T) where {D,T} =
    prm.β4 * φ * (φ - 1) * (φ - T(1) / 2) - prm.κ * Δφ

"""
    pressure_equilibrium(p, u, lattice)

The pressure- and velocity-based equilibrium `w_q [p* + c_q·u/c_s² + (c_q·u)²/(2c_s⁴) - u²/(2c_s²)]`.
`p` is the pressure divided by the density, `p* = p / (ρ c_s²)`. The zeroth moment is `p*`, the first `u`
and the second `p* c_s² I + u u`.
"""
@inline function pressure_equilibrium(p::T, u::SVector{D,T}, lat::AbstractLattice{D,Q}) where {D,Q,T}
    c = velocities(lat)
    w = weights(lat, T)
    uu = sdot(u, u)
    return ntuple(Val(Q)) do q
        @inline
        cu = sdot(c[q], u)
        w[q] * (p + 3 * cu + T(9) / 2 * cu * cu - T(3) / 2 * uu)
    end
end

"""
    twophase_moments(gl, φ, ∇φ, Δφ, Gμ, Gp, lattice, prm)

From the gathered populations `gl` and, at that node, `φ`, `∇φ`, `∇²φ` and the density gradient divided
by the density (`Gμ` for the viscous correction, `Gp` for the pressure correction), return the scaled
pressure `p* = p/(ρ c_s²)`, the velocity `u`, the shear relaxation rate `ω`, the force divided by the
density (acceleration) `a = F/ρ`, and the non-equilibrium stress `Π^neq = Σ c_q c_q g_q - p* c_s² I - u u`.

The velocity is `u = Σ c_q g_q + a/2`. The viscous-correction part of the acceleration,
`-(1 - ω/2) Π^neq·∇ρ/ρ` (for collisions that relax
the trace with a separate rate `ωb`, the trace part uses the factor `1 - ωb/2`), depends on `u` (through
`u u` in `Π^neq`), so it is evaluated with the velocity obtained from the acceleration without the
viscous correction (one iteration; the remaining error is of the size `|u| |Π^neq| |∇ρ/ρ|²`). The
returned `Π^neq` is re-evaluated with the final `u`.
"""
@inline function twophase_moments(gl::NTuple{Q,T}, φ::T, ∇φ::SVector{D,T}, Δφ::T, Gμ::SVector{D,T},
                                  Gp::SVector{D,T}, lat::AbstractLattice{D,Q},
                                  prm::TwoPhaseParameters{D,T}) where {D,Q,T}
    c = velocities(lat)
    ρ = twophase_density(prm, φ)
    ω = twophase_relaxation(prm, φ, ρ)
    p = tuplesum(gl)
    j = tuplesum(ntuple(@inline(q -> gl[q] * c[q]), Val(Q)))
    ## Surface tension, gravity, uniform body force, pressure correction
    a0 = (twophase_chemical_potential(prm, φ, Δφ) / ρ) * ∇φ + prm.gravity + prm.force / ρ - (p / 3) * Gp
    u0 = j + a0 / 2
    ## Second moment minus its isotropic part (a tuple of rows). The second moment of the force term `w_q c_q·F` is zero
    S = ntuple(Val(D)) do a
        @inline
        SVector{D,T}(ntuple(Val(D)) do b
            @inline
            tuplesum(ntuple(@inline(q -> (c[q][a] * c[q][b]) * gl[q]), Val(Q))) - ifelse(a == b, p / 3, zero(T))
        end)
    end
    S0 = ntuple(@inline(a -> S[a] - u0[a] * u0), Val(D))
    ## When the trace is relaxed with a separate rate `ωb`, its factor is `1 - ωb/2`
    tb = bulk_stress(prm.collision, S0, ω)
    ## `(1 - ω/2) S0_dev + (1 - ωb/2) (tr S0/D) I = (1 - ω/2) S0 + tb/2`
    aμ = -SVector{D,T}(ntuple(@inline(a -> sdot((1 - ω / 2) * S0[a] + tb[a] / 2, Gμ)), Val(D)))
    acc = a0 + aμ
    u = j + acc / 2
    Π = ntuple(@inline(a -> S[a] - u[a] * u), Val(D))
    return p, u, ω, acc, Π
end

"""
    twophase_collide(collision, gl, p, u, ω, a, Π, lattice)

Collision of the pressure- and velocity-based populations. `p` is the scaled pressure
`p* = p/(ρ c_s²)`, `ω` the shear relaxation rate, `a = F/ρ` the acceleration and `Π` the non-equilibrium stress (used
only by `:regularized`). The equilibrium is [`pressure_equilibrium`](@ref), and the force
`F_q = w_q c_q·a / c_s²` enters by the trapezoidal rule (half before the relaxation, half after). `p*` is
unchanged and the first moment increases by `a`.

When the collision operator has `ωb` (not `nothing`), only the trace part `(tr Π/D) I` of `Π` is relaxed
with `ωb` (bulk viscosity). The zeroth and first moments are unchanged.
"""
function twophase_collide end

@inline function twophase_collide(op::TwoPhaseBGK, gl::NTuple{Q,T}, p::T, u::SVector{D,T}, ω::T,
                                  acc::SVector{D,T}, Π, lat::AbstractLattice{D,Q}) where {D,Q,T}
    c = velocities(lat)
    w = weights(lat, T)
    geq = pressure_equilibrium(p, u, lat)
    a = 3 * acc
    Πb = bulk_stress(op, Π, ω)
    return ntuple(@inline(q -> gl[q] - ω * (gl[q] - geq[q]) + (1 - ω / 2) * w[q] * sdot(c[q], a) +
                               stress_projection(Πb, lat, q)), Val(Q))
end

# Stress added so that the trace is relaxed with `ωb`: `(ω - ωb) (tr Π / D) I` (turns the trace relaxed
# with the shear rate `ω` into one relaxed with `ωb`). Zero for `ωb = nothing`.
@inline bulk_stress(::Union{TwoPhaseBGK{Nothing},TwoPhaseTRT{<:Any,Nothing},TwoPhaseRegularized{Nothing}},
                    Π::NTuple{D,SVector{D,T}}, ω::T) where {D,T} = ntuple(@inline(_ -> zero(SVector{D,T})), Val(D))
@inline function bulk_stress(op, Π::NTuple{D,SVector{D,T}}, ω::T) where {D,T}
    s = (ω - op.ωb) * tuplesum(ntuple(@inline(a -> Π[a][a]), Val(D))) / D
    return ntuple(@inline(a -> s * SVector{D,T}(ntuple(@inline(b -> ifelse(a == b, one(T), zero(T))), Val(D)))), Val(D))
end

# Relaxation rate of the antisymmetric part. Λ = (1/ω - 1/2)(1/ωm - 1/2)
@inline trt_antisymmetric_rate(op::TwoPhaseTRT{T}, ω::T) where {T} =
    1 / (op.Λ / (1 / ω - T(1) / 2) + T(1) / 2)

@inline function twophase_collide(op::TwoPhaseTRT{T}, gl::NTuple{Q,T}, p::T, u::SVector{D,T},
                                  ω::T, acc::SVector{D,T}, Π, lat::AbstractLattice{D,Q}) where {D,Q,T}
    c = velocities(lat)
    w = weights(lat, T)
    ωm = trt_antisymmetric_rate(op, ω)
    a = 3 * acc
    uu = sdot(u, u)
    Πb = bulk_stress(op, Π, ω)
    return ntuple(Val(Q)) do q
        @inline
        qb = opposite(q)
        cu = sdot(c[q], u)
        ns = (gl[q] + gl[qb]) / 2 - w[q] * (p + T(9) / 2 * cu * cu - T(3) / 2 * uu)
        na = (gl[q] - gl[qb]) / 2 - w[q] * (3 * cu)
        gl[q] - ω * ns - ωm * na + (1 - ωm / 2) * w[q] * sdot(c[q], a) + stress_projection(Πb, lat, q)
    end
end

@inline function twophase_collide(op::TwoPhaseRegularized, gl::NTuple{Q,T}, p::T, u::SVector{D,T},
                                  ω::T, acc::SVector{D,T}, Π, lat::AbstractLattice{D,Q}) where {D,Q,T}
    c = velocities(lat)
    w = weights(lat, T)
    geq = pressure_equilibrium(p, u, lat)
    a = (T(3) / 2) * acc
    ## The pre-collision populations are `g^eq - F_q/2 + g^neq`. Replace `g^neq` by its projection onto the stress and relax
    ## With a separate trace rate `ωb`:
    ## `(1 - ω) Π_dev + (1 - ωb) (tr Π / D) I = (1 - ω) Π + (ω - ωb) (tr Π / D) I`
    Πb = bulk_stress(op, Π, ω)
    Πr = ntuple(@inline(a -> (1 - ω) * Π[a] + Πb[a]), Val(D))
    return ntuple(@inline(q -> geq[q] + w[q] * sdot(c[q], a) + stress_projection(Πr, lat, q)), Val(Q))
end

"""
    twophase_pull(coupling, g, p, ρ, ρn, φ, flags, ρnew, lattice, stencil, I, prm)

Gather the populations entering node `I` (halfway bounce-back as in [`pull`](@ref)). `p` holds the
previous step's `P = p/c_s² = p* ρ`, `φ` the values at the new time, `ρnew` the new density of `I`, and
`ρn` the new neighbour densities used by [`twophase_derivatives`](@ref).

For the couplings that replace the pressure part (`InvariantPressure`, `SenderPressure`,
`TransportedPressure`), `g` holds the populations without their pressure part. With `J` the sender of
direction `q` (`I` itself if upstream is solid) and `ρ_J'` the new density of `J`, the pressure part

    w_q [P_I/ρnew + κ (P_J - P_I)]

is added, with `κ = 2/(ρnew + ρ_J')` for `InvariantPressure`, `1/ρ_J'` for `SenderPressure` and `1/ρnew`
for `TransportedPressure` (then `w_q P_J/ρnew`). `ρ` is not used.

Adding a uniform constant to `P` only adds `w_q P₀/ρnew` in each direction, which is exactly the pressure
part of the equilibrium (zero first moment and zero non-equilibrium second moment). Directions with a
solid upstream (`J = I`) and the change of the node density (`ρnew ≠ ρ_I`) are covered by the same
expression (`P_I/ρnew`).

For `PressureForce` and `ReciprocalPressureForce`, `g` includes the pressure part and only the change of
the density of `I` is corrected (`ρ` is the previous density of `I`; the pressure part scaled by the same
ratio `ρ_I / ρnew` is added in every direction).
"""
@inline function twophase_pull(pc::Union{InvariantPressure,SenderPressure,TransportedPressure}, g, p, ρ, ρn,
                               φ, flags, ρnew::T, lat::AbstractLattice{D,Q}, st::AbstractLattice,
                               I::CartesianIndex{D}, prm::TwoPhaseParameters{D,T}) where {T,D,Q}
    c = velocities(lat)
    w = weights(lat, T)
    sz = size(flags)
    PI = @inbounds p[I]
    base = PI / ρnew
    return ntuple(Val(Q)) do q
        @inline
        J = upstream(I, c[q], sz)
        fluid = @inbounds flags[J] != SOLID
        K = ifelse(fluid, J, I)
        hq = @inbounds ifelse(fluid, g[J, q], g[I, opposite(q)])
        PK = @inbounds p[K]
        ρK = ifelse(fluid, upstream_density(ρn, φ, K, q, lat, st, prm), ρnew)
        hq + w[q] * (base + pressure_weight(pc, ρK, ρnew) * (PK - PI))
    end
end

# New density of the upstream node `K`. When the stencil equals the fluid lattice, reuse the neighbour
# density from `twophase_derivatives` (the upstream of direction `q` is stencil direction `opposite(q)`)
# instead of reading `φ` again.
@inline upstream_density(ρn, φ, K, q, ::L, ::L, prm) where {L<:AbstractLattice} = @inbounds ρn[opposite(q)]
@inline upstream_density(ρn, φ, K, q, lat, st, prm) = twophase_density(prm, @inbounds(φ[K]))

# `κ` (an inverse density) multiplying the pressure difference `P_K - P_I`. Gauge independence does not
# depend on the value of `κ`, so `newton_inv` is used instead of an exact division (slow on GPUs: the whole
# step became about 40% slower on Metal D3Q19). The GPU fast division (`div_fast`) differs from the CPU in
# the last bit, which grew into a 0.5% difference in the single-precision pressure (section 6 of
# scripts/27_two_phase_pressure_gauge.jl). `newton_inv` uses only integer operations and `fma`, so CPU and
# GPU give the same value.
@inline pressure_weight(::InvariantPressure, ρK::T, ρnew::T) where {T} = 2 * newton_inv(ρnew + ρK)
@inline pressure_weight(::SenderPressure, ρK::T, ρnew::T) where {T} = newton_inv(ρK)
@inline pressure_weight(::TransportedPressure, ρK::T, ρnew::T) where {T} = newton_inv(ρnew)

# Reciprocal of a positive `x`: a bit-trick initial guess (relative error below 5%) followed by Newton
# steps `y ← y + y(1 - xy)`, three in single and four in double precision (error at most 1 ulp, checked
# for 0.5 to 4000).
@inline _newton_step(x, y) = fma(y, fma(-x, y, one(x)), y)
@inline function newton_inv(x::Float32)
    y = reinterpret(Float32, 0x7ef311c7 - reinterpret(UInt32, x))
    return _newton_step(x, _newton_step(x, _newton_step(x, y)))
end
@inline function newton_inv(x::Float64)
    y = reinterpret(Float64, 0x7fde623822835eea - reinterpret(UInt64, x))
    return _newton_step(x, _newton_step(x, _newton_step(x, _newton_step(x, y))))
end
@inline newton_inv(x) = inv(x)

@inline function twophase_pull(::Union{PressureForce,ReciprocalPressureForce}, g, p, ρ, ρn, φ, flags, ρnew::T,
                               lat::AbstractLattice{D,Q}, st, I::CartesianIndex{D}, prm) where {T,D,Q}
    w = weights(lat, T)
    gs = pull(g, flags, lat, I)
    δ = tuplesum(gs) * (@inbounds(ρ[I]) / ρnew - 1)
    return ntuple(@inline(q -> gs[q] + w[q] * δ), Val(Q))
end

# Whether the populations are stored without their pressure part (couplings that replace it)
stores_pressure_free(::Union{InvariantPressure,SenderPressure,TransportedPressure}) = true
stores_pressure_free(::Union{PressureForce,ReciprocalPressureForce}) = false

# Populations to store: subtract `w_q p*` for the pressure-free couplings
@inline function stored_distribution(pc, go::NTuple{Q,T}, p::T, lat::AbstractLattice{D,Q}) where {D,Q,T}
    stores_pressure_free(pc) || return go
    w = weights(lat, T)
    return ntuple(@inline(q -> go[q] - w[q] * p), Val(Q))
end
# Previous-step density (used only by `:force`); each node reads and writes only its own value
@inline store_density!(::Union{PressureForce,ReciprocalPressureForce}, ρ, I, ρI) = (@inbounds ρ[I] = ρI; nothing)
@inline store_density!(pc, ρ, I, ρI) = nothing

# One step of node `I` (pull and collision). `φ` must hold the new values, `p` the previous `P = p* ρ`,
# and `ρ` (for `:force`) the previous density. Writes the new velocity and `P` (`pnew`); for `:force` it
# also overwrites `ρ` with the new density. Every node is computed unconditionally; solid nodes get zero
# populations, velocity and `P`.
@inline function twophase_stream_collide!(gnew, pnew, u, g, p, ρ, φ::AbstractArray{T}, flags,
                                          lat::AbstractLattice{D,Q}, st::AbstractLattice{D}, walls,
                                          prm::TwoPhaseParameters{D,T}, I::CartesianIndex{D}) where {D,Q,T}
    ∇φ, Δφ, Gμ, Gp, ρn = twophase_derivatives(φ, flags, st, I, walls, prm)
    φI = @inbounds φ[I]
    ρI = twophase_density(prm, φI)
    gl = twophase_pull(prm.coupling, g, p, ρ, ρn, φ, flags, ρI, lat, st, I, prm)
    pI, v, ω, acc, Π = twophase_moments(gl, φI, ∇φ, Δφ, Gμ, Gp, lat, prm)
    go = stored_distribution(prm.coupling, twophase_collide(prm.collision, gl, pI, v, ω, acc, Π, lat), pI, lat)
    fluid = @inbounds(flags[I]) != SOLID
    store!(gnew, I, ntuple(@inline(q -> ifelse(fluid, go[q], zero(T))), Val(Q)))
    store_velocity!(u, I, ifelse(fluid, v, zero(v)))
    @inbounds pnew[I] = ifelse(fluid, pI * ρI, zero(T))
    store_density!(prm.coupling, ρ, I, ρI)
    return nothing
end

@kernel inbounds = true function twophase_stream_collide_kernel!(gnew, pnew, u, @Const(g), @Const(p), ρ,
                                                                 @Const(φ), @Const(flags), lat, st, walls, prm)
    I = @index(Global, Cartesian)
    twophase_stream_collide!(gnew, pnew, u, g, p, ρ, φ, flags, lat, st, walls, prm, I)
end

# ---- time stepping ----

"""
    step!(tp::TwoPhase, n = 1)

Advance the interface and the flow by `n` steps. One step is, in order: streaming of the phase field
(new `φ`), the flow (collision with the density, viscosity and force from the new `φ`; new velocity),
and collision of the phase field (new `φ` and velocity).
"""
function step!(tp::TwoPhase, n::Integer = 1)
    _check_scalar_steps(n)
    _twophase_step!(tp, tp.phase, Int(n))
    return tp
end

function _twophase_step!(tp::TwoPhase, field::PhaseField, n::Int)
    pullsum! = phase_pull_sum_kernel!(tp.backend)
    sharpen! = phase_stream_collide_kernel!(tp.backend)
    fluid! = twophase_stream_collide_kernel!(tp.backend)
    nd = size(field.flags)
    for _ in 1:n
        ## Streaming of the interface: write φⁿ⁺¹ to `field.φ`
        pullsum!(field.φ, field.g, field.flags, field.lattice; ndrange = nd)
        ## Flow: n → n+1. Read φⁿ⁺¹ and write uⁿ⁺¹ to `field.u`
        fluid!(tp.gtmp, tp.ptmp, field.u, tp.g, tp.p, tp.ρ, field.φ, field.flags, tp.lattice,
               field.stencil, field.walls, tp.parameters; ndrange = nd)
        tp.g, tp.gtmp = tp.gtmp, tp.g
        tp.p, tp.ptmp = tp.ptmp, tp.p
        ## Collision of the interface, with φⁿ⁺¹ and uⁿ⁺¹ at the same time
        sharpen!(field.gtmp, field.g, field.φ, field.flags, field.u, field.lattice, field.stencil,
                 field.walls, field.ωs, field.ωa, field.sharpening; ndrange = nd)
        field.g, field.gtmp = field.gtmp, field.g
    end
    KA.synchronize(tp.backend)
    field.nsteps += n
    tp.nsteps += n
    return nothing
end

# ---- results ----

"""
    scalar(tp::TwoPhase)

The current `φ` as an `Array` on the host. Solid nodes hold 0.
"""
scalar(tp::TwoPhase) = Array(tp.phase.φ)

"""
    velocity(tp::TwoPhase)

The current velocity field as an `Array` on the host, of shape `(dims..., D)`. Zero at solid nodes.
"""
velocity(tp::TwoPhase) = Array(tp.phase.u)

"""
    density(tp::TwoPhase)

The current density field `ρ = ρ₀ + φ (ρ₁ - ρ₀)` as an `Array` on the host (the overshoot of `φ` is
clamped). Solid nodes hold the density of the `φ = 0` phase.
"""
density(tp::TwoPhase) = (prm = tp.parameters; map(φ -> twophase_density(prm, φ), scalar(tp)))

"""
    pressure(tp::TwoPhase)

Return the current pressure field `p = P c_s² = p* ρ c_s²` as a host `Array`. Only differences are
physical; the gauge is set by the initial value (with the default settings the result does not depend on
it; see "Pressure gauge" in [`TwoPhase`](@ref)). Solid nodes are zero.
"""
pressure(tp::TwoPhase) = Array(tp.p) ./ 3
