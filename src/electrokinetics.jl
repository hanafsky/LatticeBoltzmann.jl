# Nernst–Planck–Poisson coupling (issue #105): ions as `ScalarField`s, the electric potential from a
# Poisson solver (`PoissonSolver`, or any `AbstractPoissonSolver`, #150), and the electric body force on
# the flow of a `Simulation`.
#
# Each ion species `k` (valence `z_k`, diffusivity `D_k`) obeys the Nernst–Planck equation
#
#     ∂c_k/∂t + ∇·[c_k (u + u_m,k)] = D_k ∇²c_k,   u_m,k = z_k D_k E / V_T,
#
# where `E = -∇ψ + E₀` (`E₀`: a uniform applied field), `V_T = k_B T / e` is the thermal voltage in
# lattice units, and `u_m` is the electromigration (drift) velocity of the Einstein relation. The
# potential solves `-ε ∇²ψ = ρ_e`, `ρ_e = e Σ_k z_k c_k` (`e`: charge per unit of concentration), and
# the flow feels the force density `ρ_e E`. Nothing in `ScalarField`, the Poisson solver or `Simulation`
# is changed: the effective velocity `u + u_m,k` is the velocity array passed to
# `step!(field, u::AbstractArray)`, and the force is set with `set_force!`.
#
# The order of one step (all couplings from the state at time n, then every field is advanced):
#
#  0. the electrode reactions (`reactions`) from `c_k^n`, as wall fluxes of the species
#  1. `ρ_e^n` from the concentrations `c_k^n` (kept from the end of the previous step)
#  2. the effective velocity `u^n + z_k D_k E^n / V_T` of each species, then the species n → n+1
#  3. the force `ρ_e^n E^n` on the flow, then the flow n → n+1
#  4. `ρ_e^{n+1}` and, every `poisson_interval` steps, `ψ^{n+1}` (warm start) and `E^{n+1}`
#
# Solving at the end of the step keeps `potential(sys)` and `electric_field(sys)` consistent with the
# concentrations returned by `scalar(field)` (with `poisson_interval > 1`, only after the steps that solve).

"""
    NernstPlanckPoisson(sim, ions, poisson; thermal_voltage = 1, charge = 1, kwargs...)
    NernstPlanckPoisson(ions, poisson; thermal_voltage = 1, charge = 1, kwargs...)

Couples ion species ([`ScalarField`](@ref)s), the electric potential (a [`PoissonSolver`](@ref), or
any other [`AbstractPoissonSolver`](@ref)) and, in the first form, the flow `sim`
([`Simulation`](@ref)). [`step!`](@ref) advances all of them. The second form has no flow (the ions
only diffuse and migrate).

`ions` gives the species with their valences as pairs `field => z`, for example
`(cation => 1, anion => -1)`. The diffusivity of each species is the one of its field
([`diffusivity`](@ref)).

In lattice units, species `k` obeys
`∂c_k/∂t + ∇·[c_k (u + z_k D_k E / V_T)] = D_k ∇²c_k`, the potential `-ε ∇²ψ = ρ_e` with
`ρ_e = e Σ_k z_k c_k`, and the flow feels the force density `ρ_e E` (plus `body_force`).
`E = -∇ψ + E₀` (`E₀`: `applied_field`). The permittivity `ε` and the boundary conditions of `ψ`
(fixed potential `wall_value`, surface charge `wall_flux`) are those of `poisson`. The Debye length of
a symmetric `z:z` electrolyte of bulk concentration `c₀` is `λ_D = √(ε V_T / (2 e z² c₀))`.

# Keyword arguments
- `thermal_voltage = 1`: `V_T = k_B T / e` in lattice units of the potential. With the default, `ψ`
  is measured in units of `k_B T / e`
- `charge = 1`: `e`, the charge carried by a unit of concentration of a monovalent species (the
  Faraday constant when concentrations are molar)
- `applied_field = nothing`: a uniform applied field `E₀` (a tuple of length `D`), added to `-∇ψ`.
  A uniform field is not periodic as a potential, so it is given here rather than through walls
- `body_force = nothing`: a uniform force density (tuple) added to `ρ_e E` (for example a pressure
  gradient). First form only
- `poisson_interval = 1`: solve for `ψ` every that many steps (`ρ_e` and the force are refreshed
  every step). See "Time stepping"
- `tol = nothing`: tolerance of [`solve_poisson!`](@ref) (`nothing`: its default)
- `max_velocity = 0.1`: warn (once per system) when the effective velocity `|u + u_m|` of a species
  exceeds this in lattice units. `Inf` turns the check off
- `check_interval = 10`: check the velocity every that many steps (a reduction over the lattice)
- `reactions = ()`: electrode reactions ([`ButlerVolmerElectrode`](@ref)s, a tuple), updated with
  [`react!`](@ref) at the start of every step, before the species are advanced. Their species must be
  among `ions`, no two reactions may act on the same species at the same node, and their
  `thermal_voltage` and `charge` must be those of the system. The overpotential is that of the
  electrode ([`set_overpotential!`](@ref)); it does not follow the potential `ψ` of the solution by
  itself

# Requirements
All fields have the size, precision and backend of `sim` and the same solid nodes (a solver other
than `PoissonSolver` receives arrays of the backend of the ions; see [`AbstractPoissonSolver`](@ref)
for what it must provide). `sim` must be built with a per-node force (`force = zeros(dims..., D)`),
which `step!` overwrites with `ρ_e E`.
Build the fields with `ScalarField(sim; …)` and `PoissonSolver(sim; …)` so that they share the solid
nodes of the flow. Ion walls without a condition are impermeable (zero total flux, advective plus
diffusive plus migrative), which conserves every species and the charge to rounding. Not for
`DistributedSimulation` (MPI) or the adjoint.

# Time stepping
At every step the couplings are taken from the state at time `n`: `ρ_e^n`, the field `E^n`, and the
flow velocity `u^n` (`velocity(sim)`); then the species and the flow are advanced to `n + 1`, and
`ψ^{n+1}` is solved for the new concentrations (warm start from `ψ^n`). The coupling is explicit:
the concentrations reached within a step do not act on the migration of that step (first order in
time), and steady states do not depend on it. With `poisson_interval = k > 1`, `ψ` and `E` are those
of the last step that solved (every `k`-th), while `ρ_e` and the force are refreshed every step.
The charge relaxes on the Debye time `λ_D² / D`; the explicit coupling needs
`poisson_interval × D / λ_D² ≲ 1`, which a Debye layer resolved by a few nodes satisfies by far.

# Velocity limit
The equilibrium of the ions is linear in the velocity, so the error of the scheme grows with
`|u + u_m|² / c_s²` (the diffusivity along the velocity is `D (1 - |u|²/c_s²)`), and the
equilibrium turns negative at `|u| > c_s²` (1/3 for D2Q5). In a Debye layer
`|u_m| = |z| D |∇ψ| / V_T` reaches `(2 D / λ_D) |sinh(z ζ / 2V_T)|` at a wall of potential `ζ` (a
symmetric electrolyte): resolve the layer with more nodes or lower `D` in lattice units (a shorter
time step) if the warning appears.

# Example
Electroosmotic flow between charged plates (fixed wall potential `ζ`, applied field along x):
```julia
nx, ny = 1, 66
wall(i, j) = j == 1 || j == ny
c₀, λ = 1e-3, 4.0
ε = 2λ^2 * c₀                              # λ_D = √(ε V_T / (2 e c₀)) with V_T = e = 1
sim = Simulation(D2Q9(), (nx, ny); T = Float64, collision = TRT(ν = 1/6), solid = wall,
                 force = zeros(nx, ny, 2))
H = ny - 2
ψ₀(j) = cosh((j - 1.5 - H / 2) / λ) / cosh(H / (2λ))  # Debye–Hückel estimate of ψ/ζ
cation = ScalarField(sim; κ = 0.05, reference = c₀, initial = (i, j) -> c₀ * exp(-ψ₀(j)))
anion = ScalarField(sim; κ = 0.05, reference = c₀, initial = (i, j) -> c₀ * exp(ψ₀(j)))
poisson = PoissonSolver(sim; ε, wall_value = 1.0)        # ζ = 1 (in units of k_B T / e)
sys = NernstPlanckPoisson(sim, (cation => 1, anion => -1), poisson; applied_field = (1e-3, 0.0))
step!(sys, 1000)
ψ, u = potential(sys), velocity(sim)
```
"""
mutable struct NernstPlanckPoisson{D,T<:AbstractFloat,N,S<:Union{Nothing,Simulation},I<:Tuple,
                                   P<:AbstractPoissonSolver{D,T},AR<:AbstractArray{T,D},AF<:AbstractArray{T},
                                   RX<:Tuple}
    const flow::S
    const ions::I
    const valences::NTuple{N,T}
    ## z_k D_k / V_T: the electromigration velocity of species k is this times E
    const mobilities::NTuple{N,T}
    const poisson::P
    const thermal_voltage::T
    const charge::T
    const applied_field::SVector{D,T}
    const body_force::SVector{D,T}
    ## Potential (warm start of the next solve), charge density, field, effective velocity, force
    const ψ::AR
    const ρe::AR
    const E::AF
    const ueff::AF
    const F::AF
    const poisson_interval::Int
    const tol::Union{Nothing,Float64}
    const max_velocity::Float64
    const check_interval::Int
    const reactions::RX
    ## Largest |u + u_m| over the species at the last check (lattice units), and whether the velocity
    ## check and the Poisson solve have warned (once each per system)
    max_speed::Float64
    warned::Bool
    warned_poisson::Bool
    ## Result of the last `solve_poisson!`
    poisson_stats::NamedTuple
    nsteps::Int
end

NernstPlanckPoisson(sim::DistributedSimulation, ions, poisson; kwargs...) = throw(ArgumentError(
    "NernstPlanckPoisson is not available for DistributedSimulation (MPI)"))

NernstPlanckPoisson(ions, poisson::AbstractPoissonSolver; kwargs...) = NernstPlanckPoisson(nothing, ions, poisson; kwargs...)

_ion_pairs(p::Pair) = (p,)
_ion_pairs(ps::Union{Tuple,AbstractVector}) = Tuple(ps)
_ion_pairs(x) = throw(ArgumentError("ions must be given as pairs field => valence, e.g. (cation => 1, anion => -1)"))

function _uniform_vector(::Type{T}, ::Val{D}, x, name) where {T,D}
    x === nothing && return zero(SVector{D,T})
    x isa Union{Tuple,AbstractVector} && length(x) == D ||
        throw(ArgumentError("$name must be a tuple of length $D (the lattice dimension), got $x"))
    v = SVector{D,T}(x isa AbstractVector ? Array(x) : x)   # (a device vector is copied, not indexed)
    all(isfinite, v) || throw(ArgumentError("$name must be finite in precision $T: $x"))
    return v
end

function _positive_number(x, name)
    x isa Real && isfinite(x) && x > 0 || throw(ArgumentError("$name must be a positive finite number: $x"))
    return x
end

function NernstPlanckPoisson(sim::Union{Nothing,Simulation}, ions, poisson::AbstractPoissonSolver{D,T}; thermal_voltage::Real = 1, charge::Real = 1,
              applied_field = nothing, body_force = nothing, poisson_interval::Integer = 1,
              tol = nothing, max_velocity::Real = 0.1, check_interval::Integer = 10,
              reactions = ()) where {D,T}
    pairs = _ion_pairs(ions)
    isempty(pairs) && throw(ArgumentError("give at least one ion species"))
    all(p -> p isa Pair && p.first isa ScalarField && p.second isa Real, pairs) || throw(ArgumentError(
        "ions must be given as pairs field::ScalarField => valence::Real, e.g. (cation => 1, anion => -1)"))
    fields = map(first, pairs)
    allunique(map(objectid, fields)) || throw(ArgumentError("the same ScalarField is given twice"))
    VT = T(_positive_number(thermal_voltage, "thermal_voltage"))
    e = T(_positive_number(charge, "charge"))
    isfinite(VT) && isfinite(e) && VT > 0 && e > 0 ||
        throw(ArgumentError("thermal_voltage and charge must be representable in precision $T"))
    z = map(p -> T(p.second), pairs)
    all(isfinite, z) || throw(ArgumentError("the valences must be finite in precision $T"))
    poisson_interval >= 1 || throw(ArgumentError("poisson_interval must be at least 1: $poisson_interval"))
    check_interval >= 1 || throw(ArgumentError("check_interval must be at least 1: $check_interval"))
    max_velocity > 0 || throw(ArgumentError("max_velocity must be positive: $max_velocity"))
    tol === nothing || (tol isa Real && isfinite(tol) && tol > 0) ||
        throw(ArgumentError("tol must be a positive finite number: $tol"))
    sim === nothing && body_force !== nothing &&
        throw(ArgumentError("body_force needs a flow (the first form, with a Simulation)"))
    rx = reactions isa ButlerVolmerElectrode ? (reactions,) : reactions
    rx isa Tuple && all(r -> r isa ButlerVolmerElectrode, rx) || throw(ArgumentError(
        "reactions must be a tuple of ButlerVolmerElectrodes"))
    seen = Dict{Tuple{UInt,CartesianIndex{D}},Int}()
    for (k, r) in enumerate(rx), f in _species_fields(r)
        any(g -> g === f, fields) || throw(ArgumentError(
            "a species of an electrode reaction is not among the ions; give it in ions (valence 0 for a neutral species)"))
        for I in r.host_nodes
            get!(seen, (objectid(f), I), k) == k || throw(ArgumentError(
                "two electrode reactions act on the same species at the node $(Tuple(I)); a node can carry one reaction"))
        end
    end
    for r in rx
        r.thermal_voltage ≈ thermal_voltage && r.charge ≈ charge || throw(ArgumentError(
            "the thermal_voltage and charge of an electrode reaction must be those of the system"))
    end

    sz = size(poisson)
    solid = issolid(poisson)
    for (k, f) in enumerate(fields)
        f isa ScalarField{D,<:Any,T} || throw(ArgumentError(
            "ion $k differs from the Poisson solver ($D dimensions, precision $T) in dimension or precision"))
        size(f) == sz || throw(ArgumentError(
            "the size $(size(f)) of ion $k does not match the size $sz of the Poisson solver"))
        _poisson_backend_matches(poisson, f) || throw(ArgumentError(
            "ion $k and the Poisson solver are on different backends"))
        _check_no_capacity(f, "NernstPlanckPoisson")
        issolid(f) == solid || throw(ArgumentError(
            "the solid nodes of ion $k differ from those of the Poisson solver; build both from the same " *
            "Simulation (ScalarField(sim; …), PoissonSolver(sim; …))"))
        typeof(f.g) == typeof(first(fields).g) || throw(ArgumentError(
            "the arrays of ion $k are of another type than those of ion 1"))
        _check_halfway_walls(f, "NernstPlanckPoisson")
        ## the electromigration velocity has a divergence of its own (the charge density), so the ions must
        ## carry their whole concentration
        f.advect_deviation && !iszero(f.reference) && throw(ArgumentError(
            "ion $k carries the deviation from its reference (advect_deviation = true), which would drop " *
            "the electromigration of the reference concentration; build the ions with advect_deviation = false"))
    end
    if sim !== nothing
        sim isa Simulation{D,<:Any,T} || throw(ArgumentError(
            "the Simulation and the Poisson solver differ in dimension or precision"))
        size(sim) == sz || throw(ArgumentError(
            "the size $(size(sim)) of the Simulation does not match the size $sz of the Poisson solver"))
        typeof(sim.u) == typeof(first(fields).g) || throw(ArgumentError(
            "the velocity array of the Simulation ($(typeof(sim.u))) is of another type than the " *
            "distributions of the ions ($(typeof(first(fields).g))): use the same precision and backend"))
        issolid(sim) == solid || throw(ArgumentError(
            "the solid nodes of the Simulation differ from those of the Poisson solver; build it with " *
            "PoissonSolver(sim; …)"))
        sim.force isa NodeForce || throw(ArgumentError(
            "the Simulation needs a per-node force for the electric force ρ_e E: build it with " *
            "force = zeros(dims..., $D)"))
        ## The Poisson solver treats the edges of the domain as periodic and knows nothing of the open boundaries
        sim.open_boundaries && throw(ArgumentError(
            "NernstPlanckPoisson does not support a Simulation with open boundaries (velocity_bc, density_bc)"))
    end
    mob = ntuple(k -> z[k] * T(_uniform_diffusivity(fields[k], "NernstPlanckPoisson")) / VT, length(fields))
    all(isfinite, mob) && all(isfinite, map(zk -> e * zk, z)) || throw(ArgumentError(
        "the mobilities z D / V_T or the charges e z overflow in precision $T"))
    ## every array, ψ and ρ_e (passed to the solver) included, is of the precision and backend of the ions
    proto = first(fields).g
    ψ = similar(proto, sz)
    fill!(ψ, zero(T))
    ρe = similar(proto, sz)
    E = similar(proto, sz..., D)
    ueff = similar(proto, sz..., D)
    F = sim === nothing ? similar(proto, ntuple(_ -> 0, D + 1)) : similar(proto, sz..., D)
    fill!(E, zero(T)); fill!(ueff, zero(T)); fill!(F, zero(T))
    sys = NernstPlanckPoisson{D,T,length(fields),typeof(sim),typeof(fields),typeof(poisson),typeof(ψ),typeof(E),
                              typeof(rx)}(
        sim, fields, z, mob, poisson, VT, e, _uniform_vector(T, Val(D), applied_field, "applied_field"),
        _uniform_vector(T, Val(D), body_force, "body_force"), ψ, ρe, E, ueff, F, Int(poisson_interval),
        tol === nothing ? nothing : Float64(tol), Float64(max_velocity), Int(check_interval), rx, 0.0, false, false,
        (; iterations = 0, residual = 0.0, converged = true, background = 0.0), 0)
    _charge_density!(sys)
    _solve_potential!(sys)
    return sys
end

function Base.show(io::IO, sys::NernstPlanckPoisson{D,T,N}) where {D,T,N}
    print(io, "NernstPlanckPoisson(", join(size(sys.poisson), "×"), ", ", T, ", ", N, " species, z = ",
          sys.valences, sys.flow === nothing ? ", no flow" : ", with flow", ", ", sys.nsteps, " steps)")
end

Base.size(sys::NernstPlanckPoisson) = size(sys.poisson)

# ρ_e = e Σ z_k c_k on fluid nodes, zero on solid nodes
function _charge_density!(sys::NernstPlanckPoisson{D,T}) where {D,T}
    ρ = sys.ρe
    fill!(ρ, zero(T))
    for (k, field) in enumerate(sys.ions)
        macroscopic!(field)
        a = sys.charge * sys.valences[k]
        ρ .+= a .* field.φ
    end
    ρ .= ifelse.(first(sys.ions).flags .== SOLID, zero(T), ρ)   # (the solid nodes of every field are the same)
    return ρ
end

# ψ for the current ρ_e (warm start from the last ψ), then E = -∇ψ + E₀
function _solve_potential!(sys::NernstPlanckPoisson{D,T}) where {D,T}
    stats = sys.tol === nothing ? solve_poisson!(sys.poisson, sys.ψ, sys.ρe) :
            solve_poisson!(sys.poisson, sys.ψ, sys.ρe; tol = sys.tol)
    if !stats.converged && !sys.warned_poisson
        sys.warned_poisson = true
        @warn "NernstPlanckPoisson: the Poisson solve did not converge at step $(sys.nsteps) " *
              "(relative residual $(stats.residual)); use a larger tol or check the boundary conditions (warned once)"
    end
    sys.poisson_stats = stats
    electric_field!(sys.E, sys.poisson, sys.ψ)
    _add_uniform!(sys.E, sys.applied_field)
    return stats
end

# Add a uniform vector to an array of shape (dims..., D)
function _add_uniform!(A::AbstractArray, v::SVector{D}) where {D}
    iszero(v) && return A
    for d in 1:D
        iszero(v[d]) || (selectdim(A, D + 1, d) .+= v[d])
    end
    return A
end

"""
    step!(sys::NernstPlanckPoisson, n = 1)

Advance the ions, the flow (if any) and the potential by `n` steps. See [`NernstPlanckPoisson`](@ref)
for the order within a step.
"""
function step!(sys::NernstPlanckPoisson, n::Integer = 1)
    n >= 0 || throw(ArgumentError("the number of steps must be nonnegative: $n"))
    for _ in 1:n
        _npp_step!(sys)
    end
    return sys
end

function _npp_step!(sys::NernstPlanckPoisson{D,T}) where {D,T}
    sim = sys.flow
    check = sys.max_velocity < Inf && sys.nsteps % sys.check_interval == 0
    if sim !== nothing
        macroscopic!(sim)    # u^n, with the half-step shift of the force of the last step
    end
    ## the electrode reactions from c^n (the wall fluxes of the step)
    foreach(react!, sys.reactions)
    ## the species n → n+1 in u^n + z D E^n / V_T
    speed = 0.0
    for (k, field) in enumerate(sys.ions)
        a = sys.mobilities[k]
        if sim === nothing
            sys.ueff .= a .* sys.E
        else
            sys.ueff .= sim.u .+ a .* sys.E
        end
        check && (speed = max(speed, _max_speed(sys.ueff, first(sys.ions).flags, Val(D))))
        step!(field, sys.ueff)
    end
    if check
        sys.max_speed = speed
        if speed > sys.max_velocity && !sys.warned
            sys.warned = true
            @warn "NernstPlanckPoisson: the effective velocity |u + u_m| of the ions reached " *
                  "$(round(speed; sigdigits = 3)) (lattice units) at step $(sys.nsteps), above " *
                  "max_velocity = $(sys.max_velocity). The equilibrium of the ions is linear in the " *
                  "velocity: the error grows with |u|²/c_s² and the scheme becomes unstable towards " *
                  "|u| = c_s². Resolve the Debye layer with more nodes, lower the diffusivity in lattice " *
                  "units, or lower the applied field."
        end
    end
    ## the flow n → n+1 with the force ρ_e^n E^n
    if sim !== nothing
        sys.F .= sys.ρe .* sys.E
        _add_uniform!(sys.F, sys.body_force)
        set_force!(sim, sys.F)
        step!(sim)
    end
    sys.nsteps += 1
    ## ρ_e^{n+1}, and ψ^{n+1}, E^{n+1} every poisson_interval steps
    _charge_density!(sys)
    sys.nsteps % sys.poisson_interval == 0 && _solve_potential!(sys)
    return nothing
end

# max |v| over the fluid nodes of an array of shape (dims..., D)
function _max_speed(v::AbstractArray{T}, flags, ::Val{D}) where {T,D}
    s2 = dropdims(sum(abs2, v; dims = D + 1); dims = D + 1)
    return sqrt(Float64(maximum(ifelse.(flags .== SOLID, zero(T), s2))))
end

"""
    potential(sys::NernstPlanckPoisson)

The electric potential `ψ` as an `Array` on the host, for the concentrations of the current time
(solved at the end of the last step; with `poisson_interval > 1`, at the last step that solved). With
a [`PoissonSolver`](@ref), solid nodes hold the wall potential where it is fixed and zero elsewhere
(another solver decides what it writes there). Does not include the applied uniform field.
"""
potential(sys::NernstPlanckPoisson) = Array(sys.ψ)

"""
    electric_field(sys::NernstPlanckPoisson)

The field `E = -∇ψ + E₀` (with the applied field `E₀`) as an `Array` of shape `(dims..., D)`, from the
same solve as [`potential`](@ref). Solid nodes hold `E₀`.
"""
electric_field(sys::NernstPlanckPoisson) = Array(sys.E)

"""
    charge_density(sys::NernstPlanckPoisson)

The charge density `ρ_e = e Σ_k z_k c_k` of the current concentrations as an `Array` on the host
(zero on solid nodes).
"""
charge_density(sys::NernstPlanckPoisson) = Array(_charge_density!(sys))
