# Advection-diffusion of a scalar (temperature, concentration, phase field).
#
# The scalar has its own distributions `g_q`, separate from those of the flow, and solves
#
#     ∂φ/∂t + ∇·(φ u) = κ ∇²φ + S
#
# in a given velocity field `u` (`∇·(κ ∇φ)` in place of `κ ∇²φ` when `κ` is given per node). The equilibrium is linear in the velocity:
#
#     g_q^eq = w_q φ (1 + c_q·u / c_s²)
#
# It is a type of its own, independent of `Simulation`; the kernels of the flow are untouched. The array
# layout, the streaming (two-array pull) and the halfway bounce-back at solid nodes are those of the flow,
# and `pull` and `store!` of kernels.jl are reused as they are.
#
# The distributions are stored minus `w_q φ₀` (the same idea as `h_q = f_q - w_q` of the flow), so that
# small variations around the reference `φ₀` (`reference`) do not lose digits in single precision.
#
# With `advect_deviation = true` the deviation is carried instead, `∂φ/∂t + ∇·((φ - φ₀) u) = κ ∇²φ + S`:
# the advective part of the equilibrium becomes `w_q (φ - φ₀) c_q·u / c_s²`. The flow of the lattice is
# weakly compressible (`∇·u = O(Ma²)`), so the conservative form carries a source `-φ₀ ∇·u` that depends on
# the origin of `φ`; carrying the deviation removes it, and the whole computation then depends on `φ - φ₀`
# only (a temperature gives the same result in °C and in kelvin). The step kernels take the value added to
# the post-collision sum `φ - φ₀` in the advective part: `φ₀` by default, zero with `advect_deviation`, so
# the default goes through the same arithmetic as before the option existed.
#
# Boundary conditions (fixed value, given flux, inflow and outflow) are held per node in arrays the field
# owns (`ScalarBoundaries`); they never touch the solid flags, which a field built from a `Simulation`
# shares with it. The source term (`UniformSource`, `NodeSource`) enters the collision in the second-order
# form derived below `scalar_source_term`. Without boundary conditions and source the field is advanced by
# the same kernel as before they existed.
#
# With `conducting` or `capacity` the field solves `∂(C φ)/∂t + ∇·(C φ u) = ∇·(κ ∇φ) + S` with a heat capacity `C` per
# node, and the solid nodes marked `CONDUCTING` in its own flags take part. The scheme and its kernels are in
# scalar_capacity.jl; the kernels here are not involved.

# ---- boundary conditions (issue #102) ----

# The boundary conditions are kept per node in two arrays the field owns: a kind (`UInt8`) that takes the
# place of the solid flags in the kernel, and a value (precision `T`). Solid nodes carry the condition of
# the wall between them and their fluid neighbours, open nodes (inflow, outflow) their own. Each link entering
# a fluid node `I` along direction `q` takes the condition of its upstream solid node, or of `I` itself if
# `I` is open and the link comes from outside, so walls of different kinds may meet at corners.
#
# The distributions of solid nodes are never used otherwise, so a solid node `J` keeps there what its walls
# add to the links leaving it: `g[J, q] = 2 w_q (φ_w - φ₀)` or `2 w_q j / c_s²`, rewritten from its own
# value at every step. A fluid node then reads, per link, the same two numbers as the halfway bounce-back
# of a plain field (the kind and the distribution of the upstream node). A second read from the upstream
# node per link stopped the vectorization of the node loop on the CPU backend (3-4 times slower;
# scripts/35_scalar_bc_benchmark.jl).
#
# - `BC_NONE`: a plain fluid node
# - `BC_WALL` (solid): halfway bounce-back plus `2 w_q j / c_s²`, which lets the flux `j` into the fluid
#   (the value; zero for an impermeable wall)
# - `BC_VALUE` (solid): anti-bounce-back, `g_q = -g*_q̄ + 2 w_q φ_w`, which fixes `φ = φ_w` on the wall
#   halfway between the solid node and the fluid node. The value holds `φ_w - φ₀`
# - `BC_INFLOW` (open): anti-bounce-back with the inflow value for the links from outside. The value holds
#   `φ_in - φ₀`
# - `BC_OUTFLOW` (open): the links from outside copy the node's own distribution of the same direction,
#   `g_q = g*_q(I)` (zero gradient)
# Open nodes keep their inward normal, an axis `a` and a sign, in the upper bits of the kind (bits 3-4: `a`,
# bit 5: set for the negative direction). A link `q` comes from outside if `c_q[a]` has the sign of the
# normal; testing that with selects over the compile-time velocities keeps the kernel free of branches and of
# indexing by a value read from memory.
const BC_NONE = 0x00
const BC_WALL = 0x01
const BC_VALUE = 0x02
const BC_INFLOW = 0x03
const BC_OUTFLOW = 0x04
@inline bc_code(t::UInt8) = t & 0x07
@inline bc_issolid(t::UInt8) = (t == BC_WALL) | (t == BC_VALUE)
@inline bc_axis(t::UInt8) = Int((t >> 3) & 0x03)
@inline bc_sign(t::UInt8) = ifelse(t & 0x20 != 0, -1, 1)
# The kind of an open node with inward normal `n` (an axial lattice velocity)
@inline function bc_open(code::UInt8, n::SVector{D,Int}) where {D}
    a = findfirst(!iszero, n)
    return code | UInt8(a << 3) | ifelse(n[a] < 0, 0x20, 0x00)
end
# The component of `c` along the normal of an open node of kind `t` (zero for other nodes, whose axis is 0)
@inline function bc_inward(c::SVector{D,Int}, t::UInt8) where {D}
    a = bc_axis(t)
    return bc_sign(t) * tuplesum(ntuple(@inline(d -> ifelse(d == a, c[d], 0)), Val(D)))
end
# What a solid node of kind `t` and value `v` adds to each link leaving it (zero for other nodes)
@inline function bc_wall_terms(t::UInt8, v::T, lat::AbstractLattice{D,Q}) where {T,D,Q}
    w = weights(lat, T)
    a = ifelse(t == BC_VALUE, 2 * v, ifelse(t == BC_WALL, 2 * inv_cs2(lat, T) * v, zero(T)))
    return ntuple(@inline(q -> w[q] * a), Val(Q))
end

"""
    ScalarBoundaries(kind, value)

Boundary conditions of a [`ScalarField`](@ref) on the device: per node, the kind of condition
(`BC_NONE` for fluid nodes, `BC_WALL`, `BC_VALUE` for solid nodes, `BC_INFLOW`, `BC_OUTFLOW` with the
inward normal for open nodes) and its value, both of the shape of the lattice. Built from the `wall_value`, `wall_flux`,
`inflow` and `outflow` keywords of `ScalarField`; not meant to be built by hand.
"""
struct ScalarBoundaries{AK<:AbstractArray{UInt8},AV<:AbstractArray}
    kind::AK
    value::AV
end

Adapt.adapt_structure(to, b::ScalarBoundaries) = ScalarBoundaries(Adapt.adapt(to, b.kind), Adapt.adapt(to, b.value))

# The boundary conditions as given, per node, on the host (NaN: none). Kept to rebuild the boundary arrays when
# one kind is changed with `set_wall_value!`, `set_wall_flux!` or `set_inflow!`.
struct ScalarBoundarySpec{D}
    wall_value::Array{Float64,D}   # solid nodes
    wall_flux::Array{Float64,D}    # solid nodes
    inflow::Array{Float64,D}       # open (non-solid) nodes
    outflow::Array{Bool,D}         # open (non-solid) nodes
    normal::Array{Int,D}           # inward normal (index of a lattice velocity) of the open nodes, 0 elsewhere
end

# ---- heat capacity per node (issue #192) ----

# The flag of a solid node of the flow in which the scalar is solved too. It occurs only in the flags a field with
# `conducting` holds of its own, never in those of a `Simulation`. Everything that tests `== SOLID` takes such a node for
# one where the scalar is solved. The value differs from every flag of the flow (`node_kind` of an open node is 2 or 3)
const CONDUCTING = 0x05

# The heat capacity `C` per node relative to the fluid (1 on nodes where the scalar is not solved), the reference
# capacity `C₀ = min(C)`, the solid flags of the `Simulation` the field was built from (`nothing` without one), and
# whether any node is `CONDUCTING`. `low` is the part of the rest population below its last digit (scalar_capacity.jl; empty in
# double precision), `conductivity` the conductivity of the solids for a `ThermalFlow` that updates `κ` at every step (empty
# otherwise). All arrays have the type of `φ`, and the flags are only compared by identity: `ScalarField` needs no more type
# parameters this way (each one costs JET a multiple of its time)
mutable struct NodeCapacity{T<:AbstractFloat,A<:AbstractArray{T}}
    const C::A
    const reference::T
    const flow_flags::Any
    const conducting::Bool
    const low::A
    conductivity::A
end
# What the kernels take for `low`
_low_array(::NodeCapacity{Float64}) = nothing
_low_array(c::NodeCapacity) = c.low

# ---- source term (issue #103) ----

"""
    UniformSource(S)

A source term that is the same on every node.
"""
struct UniformSource{T<:AbstractFloat}
    S::T
end

"""
    NodeSource(S)

A source term per node: `S` is an array of the shape of the lattice.
"""
struct NodeSource{T<:AbstractFloat,A<:AbstractArray{T}}
    S::A
end

Adapt.adapt_structure(to, s::NodeSource) = NodeSource(Adapt.adapt(to, s.S))

@inline source_at(s::UniformSource, I) = s.S
@inline source_at(s::NodeSource, I) = @inbounds s.S[I]

# ---- diffusivity (issue #191) ----

"""
    UniformDiffusivity(ωs, ωa)

A diffusivity that is the same on every node, held as the relaxation rates of the symmetric and the
antisymmetric part of the distributions. `ωa` sets the diffusivity; BGK has `ωs == ωa`.
"""
struct UniformDiffusivity{T<:AbstractFloat}
    ωs::T
    ωa::T
end

"""
    NodeDiffusivity(κ, Λ)

A diffusivity per node: `κ` is an array of the shape of the lattice (zero on solid nodes). `Λ` is the magic
parameter of TRT, which every node keeps, or `nothing` for BGK.
"""
struct NodeDiffusivity{T<:AbstractFloat,A<:AbstractArray{T},M<:Union{Nothing,T}}
    κ::A
    Λ::M
end

Adapt.adapt_structure(to, d::NodeDiffusivity) = NodeDiffusivity(Adapt.adapt(to, d.κ), d.Λ)

# The relaxation rates (ωs, ωa) of node `I`. Per node they come from `x = κ_I / c_s² = 1/ωa - 1/2`, the
# distance of the relaxation time from 1/2: `ωa = 2 / (1 + 2x)`, and with TRT `1/ωs - 1/2 = Λ / x`.
#
# The equation solved is the flux form, `∂φ/∂t + ∇·(φ u) = ∇·(κ ∇φ) + S`. At first order of the Chapman-Enskog
# expansion the nonequilibrium first moment is `Σ c_q g¹_q = -τ c_s² ∇φ` with the `τ = 1/ωa` of the node, and
# at second order the zeroth moment gets the divergence of `(1 - ωa/2) Σ c_q g¹_q = -c_s² (τ - 1/2) ∇φ`: the
# rate of the node stays inside the divergence. In a steady 1D profile without a source the flux between two
# nodes is `(φ_i - φ_{i+1}) / (1/(2κ_i) + 1/(2κ_{i+1}))` to rounding, for BGK and TRT (test/scalar_diffusivity.jl).
@inline relaxation_at(d::UniformDiffusivity, lat, I) = (d.ωs, d.ωa)
@inline relaxation_at(d::NodeDiffusivity, lat, I) = _node_rates(@inbounds(d.κ[I]), d.Λ, lat)
@inline function _node_rates(κ::T, Λ, lat) where {T}
    x = κ * inv_cs2(lat, T)
    ωa = 2 / (1 + 2 * x)
    return _symmetric_rate(Λ, x, ωa), ωa
end
@inline _symmetric_rate(::Nothing, x, ωa) = ωa
@inline _symmetric_rate(Λ::T, x::T, ωa::T) where {T<:AbstractFloat} = 2 * x / (2 * Λ + x)

# ---- interpolated walls (issue #191) ----

# The links of a `ScalarField` through the walls of a `shape`, on the device, one entry per link: the
# fluid node `I` (`node`), the solid node `J` it comes from (`solid`) and the next node `I + c_q` away from the
# wall (`far`), all as linear indices, the direction `q` that enters `I` (`direction`), the distance `d` from `I`
# to the wall as a fraction of the link (`distance`), `|c_q·n|` with `n` the unit normal of the wall there
# (`projection`), and `2 w_q` (`weight`). Where the node `far` is solid as well (a gap one node wide),
# `far_distance` and `far_projection` are those of the link to it. `far == node` marks a link whose opposite
# direction enters an open node from outside.
struct ScalarWallLinks{AI<:AbstractVector{Int32},AT<:AbstractVector}
    node::AI
    solid::AI
    far::AI
    direction::AI
    weight::AT
    distance::AT
    projection::AT
    far_distance::AT
    far_projection::AT
end

Adapt.adapt_structure(to, l::ScalarWallLinks) =
    ScalarWallLinks(Adapt.adapt(to, l.node), Adapt.adapt(to, l.solid), Adapt.adapt(to, l.far),
                    Adapt.adapt(to, l.direction), Adapt.adapt(to, l.weight), Adapt.adapt(to, l.distance),
                    Adapt.adapt(to, l.projection), Adapt.adapt(to, l.far_distance), Adapt.adapt(to, l.far_projection))
Base.length(l::ScalarWallLinks) = length(l.node)

# The step kernels read one number per link from the solid node `J` upstream, `g[J, q]`, and use `g[J, q] - g*_q̄(I)`
# on walls of fixed value and `g*_q̄(I) + g[J, q]` on flux walls (`scalar_pull`). Each of these slots belongs to
# exactly one link, so an interpolated wall is a matter of what is written there: a pass over the list of links
# before each step (`_update_wall_links!`) replaces the terms of the halfway walls (`bc_wall_terms`). The step
# kernels, and with them the speed and the results of fields without interpolated walls, are untouched.
#
# Fixed value. The scheme is the interpolated bounce-back of Bouzidi, Firdaouss & Lallemand with the sign of the
# anti-bounce-back (as given in Gruszczyński & Łaniewski-Wołłk, arXiv:2203.01316, Eq. 27). With
# `d` the distance from `I` to the wall and `y = g_q̄(I, t+1) = g*_q̄(I + c_q, t)`:
#
#     d < 1/2:   g_q(I, t+1) = 2 w_q φ_w - 2d g*_q̄(I) - (1 - 2d) y
#     d ≥ 1/2:   g_q(I, t+1) = [2 w_q φ_w - g*_q̄(I) + (2d - 1) g*_q(I)] / (2d)
#
# Check for a linear profile, `φ(I) = φ_w + d G` with `G = c_q·∇φ`, at the relaxation time `τ` of node `I`. The
# distributions entering the node are `g_q = w_q (φ - τ G)`, `g_q̄ = w_q (φ + τ G)`, the ones leaving it
# `g*_q = w_q (φ - (τ - 1) G)`, `g*_q̄ = w_q (φ + (τ - 1) G)` (Chapman-Enskog, first order; the advective part
# `±w_q φ c_q·u / c_s²` is odd in `q` and carried over with the right sign by both formulas). What has to come out is
# `w_q (φ_w + (d - τ) G)`:
#
#     d < 1/2:   2φ_w - 2d [φ_w + (d + τ - 1) G] - (1 - 2d) [φ_w + (d + τ) G] = φ_w + (d - τ) G
#     d ≥ 1/2:   {φ_w - (d + τ - 1) G + (2d - 1) [φ_w + (d - τ + 1) G]} / 2d = φ_w + (d - τ) G
#
# So a linear profile is exact at any distance and any `τ`, and the first error is of second order (the curvature of
# `φ`). `y` was written above as what enters node `I`: only the `τ` of that node appears, so with a diffusivity
# per node the steady 1D profile stays exact also next to a jump of `κ`. The absolute values of the coefficients of
# the distributions add up to 1 for every `d` in (0, 1]; neither limit is singular. At `d = 1/2` both are the
# anti-bounce-back of the halfway walls.
#
# In a gap one node wide `y` comes from the other wall. If that wall has a fixed value at a distance `d′ < 1/2` as
# well, the two formulas for `g_q` and `y` are solved together; the determinant `1 - (1 - 2d)(1 - 2d′)` only vanishes
# with the gap itself (`MIN_GAP_DISTANCE`).
#
# Given flux. The halfway rule adds `2 w_q j / c_s²` to every link, which delivers `j` per link area: too much on a
# wall inclined to the lattice. Here each link gets `2 w_q j |c_q·n| / c_s²`, `n` the unit normal of the wall. Per
# unit area of a plane wall `c_q·n` links of direction `q` cross it (one node per unit volume), so the wall delivers
#
#     Σ_{c_q·n > 0} (2 w_q / c_s²) (c_q·n)² j = (1 / c_s²) Σ_q w_q (c_q·n)² j = j
#
# per unit of its true area, on any lattice with `Σ_q w_q c_q c_q = c_s² 1`. For the same reason the links measure the
# area: `Σ (2 w_q / c_s²) |c_q·n|` (`_link_area`). On a wall along the axes `c_q·n = 1` and nothing changes. The exact link
# amount is `(2 w_q / c_s²) c_q·J` with the whole flux vector `J = j n + J_t`; the tangential part `J_t` is left out. It
# cancels in the sum over a plane wall (`Σ_q w_q (c_q·n)(c_q·J_t) = 0`) but not link by link, and the wall sits
# halfway along the link and not at `d`. So the total heat is right and the temperature near the wall is first-order
# accurate. The same holds for insulated walls (`j = 0`), which are the plain bounce-back.
const MIN_GAP_DISTANCE = 0.001

# What the solid node of link `n` adds to it (written to `g[J, q]`)
@inline function interpolated_wall_term(g::AbstractArray{T}, kind, value, l::ScalarWallLinks, lat, n) where {T}
    @inbounds begin
        N = length(kind)
        I, J, F, q = Int(l.node[n]), Int(l.solid[n]), Int(l.far[n]), Int(l.direction[n])
        W, d = l.weight[n], l.distance[n]
        back = g[I + (opposite(q) - 1) * N]   # leaves `I` towards the wall
        kind[J] == BC_VALUE || return W * inv_cs2(lat, T) * l.projection[n] * value[J]
        fwd = g[I + (q - 1) * N]              # leaves `I` away from the wall
        d >= T(0.5) && return _far_wall_value(W * value[J], back, fwd, d) + back
        tF = kind[F]
        y = if F == I
            ifelse(bc_code(tF) == BC_INFLOW, W * value[I] - fwd, back)
        elseif !bc_issolid(tF)
            g[F + (opposite(q) - 1) * N]
        elseif tF == BC_WALL
            fwd + W * inv_cs2(lat, T) * l.far_projection[n] * value[F]
        elseif l.far_distance[n] >= T(0.5)
            _far_wall_value(W * value[F], fwd, back, l.far_distance[n])
        else
            d, e = max(d, T(MIN_GAP_DISTANCE)), max(l.far_distance[n], T(MIN_GAP_DISTANCE))
            b, b′ = W * value[J] - 2 * d * back, W * value[F] - 2 * e * fwd
            (b′ - (1 - 2 * e) * b) / (2 * d + 2 * e - 4 * d * e)
        end
        return W * value[J] - 2 * d * back - (1 - 2 * d) * y + back
    end
end
# The case `d ≥ 1/2`: `towards` and `away` are the distributions leaving the node towards and away from the wall
@inline _far_wall_value(Wφ::T, towards::T, away::T, d::T) where {T} = (Wφ - towards + (2 * d - 1) * away) / (2 * d)

@kernel inbounds = true function scalar_wall_links_kernel!(g, @Const(kind), @Const(value), @Const(links), lat)
    n = @index(Global, Linear)
    g[Int(links.solid[n]) + (Int(links.direction[n]) - 1) * length(kind)] =
        interpolated_wall_term(g, kind, value, links, lat, n)
end

"""
    ScalarField(lattice, dims; κ, kwargs...)
    ScalarField(sim::Simulation; κ, kwargs...)

A scalar `φ` (temperature, concentration, ...) carried by a velocity field and diffusing. Solves the
advection-diffusion equation `∂φ/∂t + ∇·(φ u) = κ ∇²φ + S` on distributions of its own, separate from
those of the flow.

The first form owns a domain of size `dims` and its velocity field. The second form is built for the flow
`sim`: size, precision and backend follow `sim`, the solid nodes are those of `sim` (shared), and the
velocity is taken from `sim` at every step (`step!(field, sim)`).

# Keyword arguments
- `κ`: diffusivity in lattice units (required). A number, or a diffusivity per node: an array of the shape
  of the lattice or a function of the indices returning a number (evaluated on non-solid nodes, positive).
  See "Diffusivity per node" below
- `Λ`: collision. `nothing` (the default without `conducting` and `capacity`) is a single relaxation time (BGK). A number
  selects two relaxation times (TRT) with that magic parameter; with `conducting` or `capacity` the default is `1/4`. The diffusivity is set by the relaxation time of the
  antisymmetric part, `τ = κ / c_s² + 1/2`; with TRT the symmetric one follows from
  `Λ = (τ_s - 1/2)(τ - 1/2)`. Both are second order. For pure diffusion and flows with walls (Taylor
  dispersion) TRT (`Λ = 1/6` to `1/4`) had smaller errors; for advection-diffusion in a uniform flow
  without walls BGK did (scripts/12_advection_diffusion.jl)
- `initial = 0`: initial value. A number, an array, or a function of the indices `(i, j[, k])`
- `reference = 0`: reference value `φ₀`. The distributions are stored as deviations from `φ₀`, which keeps
  digits when `φ` varies little around `φ₀` (single precision). Without `advect_deviation` the result does
  not depend on `φ₀` beyond rounding
- `advect_deviation = false`: carry the deviation from the reference instead of `φ` itself, that is solve
  `∂φ/∂t + ∇·((φ - φ₀) u) = κ ∇²φ + S`. The two forms differ by `φ₀ ∇·u`, which vanishes in an
  incompressible flow but not in the weakly compressible flow of the lattice (`∇·u = O(Ma²)`): with the
  conservative form, adding a constant to `φ` everywhere adds a spurious source proportional to it. With
  `advect_deviation = true` the result depends only on `φ - φ₀`, so shifting `φ`, `reference` and the
  boundary values together shifts the result and changes nothing else (a temperature in °C or in kelvin;
  [`ThermalFlow`](@ref) builds its field this way, with `reference` at the reference temperature). Keep the
  conservative form where the velocity itself has a divergence that matters, such as the electromigration
  velocity of [`NernstPlanckPoisson`](@ref)
- `nonequilibrium = true`: whether to start with the nonequilibrium part that carries the diffusive flux
  of the initial gradient (central differences). `false` starts from the equilibrium
- `wall_value`: fixed value (Dirichlet) on walls. A function of the indices, evaluated on solid nodes, that
  returns the value of the wall or `nothing` (a zero-flux wall); or an array of the shape of the lattice
  (`nothing` or `NaN` for none), or a number for every solid node. See "Boundary conditions" below
- `wall_flux`: given flux (Neumann) through walls, given in the same ways as `wall_value`: the flux into
  the fluid (per unit wall area and time step) or `nothing`
- `inflow`: fixed value where the domain is cut open. Given in the same ways, evaluated on non-solid
  nodes: the value carried in or `nothing`
- `outflow`: zero gradient where the domain is cut open. A function of the indices of non-solid nodes that
  returns `true` on outflow nodes (`false` or `nothing` elsewhere), or an array of `Bool`
- `source`: source term `S` (amount per node and time step). A number (uniform), an array of the shape of
  the lattice, or a function of the indices returning a number. Change it between steps with
  [`set_source!`](@ref)
- `shape = nothing`: a shape ([`Sphere`](@ref), …, combined with `∪`, `∩`, `\\`, `!`), a triangle mesh or a CAD
  geometry whose walls are put at their true position instead of halfway between the nodes. See "Interpolated walls" below
- `grid = Grid(dims)`: the [`Grid`](@ref) that places `shape` on the nodes (only with `shape`)
- `conducting = nothing`: the solid nodes where `φ` is solved too (heat conduction in a solid). A `Bool` array or a function of
  the indices of solid nodes that returns `true` there (`false` or `nothing` elsewhere). See "Conduction in solids" below
- `capacity = nothing`: heat capacity per node relative to that of the fluid, positive, 1 in the fluid. An array of the shape
  of the lattice or a function of the indices (evaluated where `φ` is solved)
- `lattice` (second form only): `D2Q5()` in two dimensions and `D3Q7()` in three by default

`sim` can also be a [`DistributedSimulation`](@ref) (MPI): `ScalarField(dsim; …)` takes the keywords of the second form with
global indices and returns a [`DistributedScalarField`](@ref).

First form only:
- `T = Float32`: precision
- `backend = CPU()`: KernelAbstractions backend
- `solid`: solid nodes. A `Bool` array or a function of the indices returning a `Bool`. The nodes inside `shape` are
  solid as well
- `velocity`: velocity field. A tuple of length `D` (uniform), a function of the indices returning a
  tuple of length `D`, or an array of shape `(dims..., D)`. At rest by default

# Boundary conditions
The edges of the domain are periodic. Walls lie halfway between a solid node and a fluid node. By default
a wall is impermeable (halfway bounce-back, zero flux), so the sum of `φ` over the fluid nodes is
conserved.

- `wall_value`: anti-bounce-back, `g_q = -g*_q̄ + 2 w_q φ_w`, fixes `φ = φ_w` on the wall, halfway between
  the solid node and the fluid node (second order; the linear profile between two walls is reproduced to
  rounding). Each link takes the value of its own solid node, so walls of different temperatures may meet
  at corners.
- `wall_flux`: bounce-back plus `2 w_q j / c_s²` on every link through the wall. On a flat wall along the
  lattice axes the flux into the fluid is exactly `j` per unit area, for any lattice; at corners and on
  staircase walls the links are counted as they come, without a geometric correction (`shape` corrects them).
- `inflow` and `outflow` cut the domain open, typically where the flow has its open boundaries
  (`velocity_bc`, `density_bc`). Such nodes must lie on a plane with fluid on one side only: each needs
  exactly one axial neighbour that is a plain fluid node (its direction is the inward normal), and the
  node outside must not be a plain fluid node. On an inflow node the distributions entering from outside
  are given by anti-bounce-back with the inflow value, which fixes `φ` on the plane half a spacing
  outside the inflow nodes. On an outflow node they are copied from the same direction of the node itself
  (zero gradient).
  Give both ends of a cut, or the check above fails.

Give at least one of these keywords (a function returning `nothing` everywhere is enough) to change the
boundary conditions later with [`set_wall_value!`](@ref), [`set_wall_flux!`](@ref) and
[`set_inflow!`](@ref). [`boundary_flux`](@ref) returns the flux through the boundaries.

Without these keywords, open boundaries of the flow are plain fluid nodes for the scalar and the edges
stay periodic, as in earlier versions. Interpolated walls of the flow (`shape` of the `Simulation`) are halfway
walls for the scalar unless `shape` is given here too (the wall position may differ by up to half a spacing). Moving
walls are treated as walls at rest; a wall moving along itself keeps the zero flux exact.

# Interpolated walls
With `shape` the links from the fluid into the solid nodes of the shape use the distance `d` (a fraction of the link)
and the normal `n` of the wall they cross, found on the lattice of the scalar. Give the `shape` and `grid` the
`Simulation` was built with; the flow itself may have interpolated or halfway walls.

- `wall_value`: interpolated anti-bounce-back (formulas and derivation at `ScalarWallLinks` in `src/scalar.jl`). Second order,
  and exact for a linear profile at any distance, also with a diffusivity per node. Use TRT (`Λ = 1/4`): the error grows with
  `κ`, and BGK with `κ` near 1 was no better than halfway walls.
- `wall_flux`: each link lets `2 w_q j |c_q·n| / c_s²` in, which adds up to `j` per *true* area of the wall (`π D j` for a
  circle, about `4D j` with halfway walls). The value next to the wall is first-order accurate, also at walls without a condition.
- The values are given per solid node. Links that cross no surface (walls of `solid`, links of an SDF shape across a
  periodic edge) stay halfway walls.
- Not available with a `Simulation` that has moving walls or `openings`, nor for [`NernstPlanckPoisson`](@ref),
  [`ButlerVolmerElectrode`](@ref) and `PoissonSolver(field)` (`ArgumentError`).

# Diffusivity per node
With `κ` given as an array or a function the field solves the flux form `∂φ/∂t + ∇·(φ u) = ∇·(κ ∇φ) + S`.
Each node relaxes with the rate of its own `κ`, and with TRT the symmetric rate follows it at the fixed `Λ`.
Between two neighbouring nodes a steady one-dimensional flux meets the resistance
`1/(2κ_i) + 1/(2κ_{i+1})` (the harmonic mean), so two layers whose interface lies halfway between nodes are
exact to rounding, and a smooth `κ` converges at second order. [`diffusivity`](@ref) returns the array. The
values are fixed when the field is built, except in a [`ThermalFlow`](@ref) with a turbulent Prandtl number
(`Pr_t`), which updates them at every step. Such a field takes boundary conditions and sources as usual; it is up to about
20 % slower than one with a number on the CPU, and [`NernstPlanckPoisson`](@ref) and [`ButlerVolmerElectrode`](@ref) do not accept it.

# Conduction in solids
With `conducting` or `capacity` the field solves

    ∂(C φ)/∂t + ∇·(C φ u) = ∇·(κ ∇φ) + S

on the fluid and on the conducting solid nodes, where `u = 0` whatever the flow holds there. `C` is the `capacity`, and `κ`
(a number, or per node) is the conductivity over the heat capacity of the fluid: the diffusivity in the fluid, `k_s / (ρ c_p)_f`
in a solid. `source` is the heat per volume over the heat capacity of the fluid.

- `φ` and the flux are continuous across the surface of the solid, which lies halfway between the nodes, without any condition
  there. Between two materials a steady one-dimensional profile is exact to rounding, and transients are second order on
  surfaces along the lattice axes. A curved surface is a staircase (about first order).
- The other solid nodes stay walls with `wall_value`, `wall_flux` or no flux, also towards conducting solid nodes. A condition
  given by a function or an array must be `nothing` on conducting nodes (`ArgumentError`).
- The relaxation time is `τ = κ / (C₀ c_s²) + 1/2` with `C₀` the smallest `C`. A solid with a smaller heat capacity than the
  fluid therefore raises `τ` in the fluid too, and the speed of the flow must stay well below `c_s √C₀` (a warning is
  given for `C₀ < 0.1`).
- A steady state does not depend on `C` in solids, so for a steady problem `C = 1` there gets to it in fewer steps than the
  heat capacity of a metal in air. (Below 1 that holds with TRT only, and nothing is gained.)
- The edges of the lattice are periodic for the solids too, also where the fluid has an inlet and an outlet. Leave the nodes of the
  end planes out of `conducting` (they are insulated walls then); a warning reminds of it.
- Keep `Λ = 1/4`: around a cylinder of 1000 times the conductivity of the fluid the error of `φ` was 2.5 to 5 times larger with BGK,
  which also made gradients inside the cylinder that are not there (scripts/87_conjugate_heat.jl).
- In single precision one more array keeps what the rounding of the large populations of a solid loses.
- `conducting` nodes must be at rest: a wall velocity on them is an `ArgumentError` when the field is built or stepped.
- Not available with `shape`, on a [`DistributedSimulation`](@ref), nor for [`NernstPlanckPoisson`](@ref),
  [`ButlerVolmerElectrode`](@ref) and `PoissonSolver(field)` (`ArgumentError`).

```julia
plate(i, j) = j <= 9                                   # node 1 is the wall, nodes 2 to 9 conduct
field = ScalarField(D2Q5(), (64, 34); T = Float64, κ = (i, j) -> plate(i, j) ? 5.0 : 0.05,
                    capacity = (i, j) -> plate(i, j) ? 2.0 : 1.0,
                    solid = (i, j) -> plate(i, j) || j == 34, conducting = (i, j) -> 2 <= j <= 9,
                    wall_value = (i, j) -> j == 1 ? 1.0 : j == 34 ? 0.0 : nothing)
```

# Source term
With `source = S` the collision adds `w_q S [(1 - ω_s/2) + (1 - ω_a/2) c_q·u / c_s²]` and uses
`φ = Σ g + S/2` in the equilibrium, the analogue of Guo's forcing for the flow; second order (see
`scalar_source_term`). [`scalar`](@ref) returns `φ = Σ g* - S/2` of the post-collision distributions, so
it is the value at the current time also when `S` changes. A source that depends on `φ` (a reaction)
can be refreshed every step from `scalar(field)` with [`set_source!`](@ref); reactions between several
fields can also be split from the transport with [`set_scalar!`](@ref).

Lattices: `D2Q5()`, `D3Q7()`, and the lattices of the flow such as `D2Q9()`.

With the equilibrium linear in the velocity, the diffusivity along the flow is `κ (1 - u²/c_s²)`
(about 3% smaller at `u = 0.1`). Keep the lattice velocity small. With a smallest heat capacity `C₀` ("Conduction in solids") it is
`κ (1 - u²/(C₀ c_s²))` in the fluid.

# Example
```julia
sim = Simulation(D2Q9(), (64, 32); collision = TRT(ν = 0.1), force = (1e-5, 0),
                 solid = (i, j) -> j == 1 || j == 32)
field = ScalarField(sim; κ = 0.05, initial = (i, j) -> i < 8 ? 1 : 0)
for _ in 1:1000
    step!(sim)           ## one step of the flow
    step!(field, sim)    ## one step of the scalar in that velocity field
end
φ = scalar(field)
```

Heated bottom wall, cooled top wall and a uniform heat source:
```julia
field = ScalarField(D2Q5(), (64, 34); κ = 0.1, T = Float64, solid = (i, j) -> j == 1 || j == 34,
                    wall_value = (i, j) -> j == 1 ? 1.0 : 0.0, source = 1e-4)
```
"""
mutable struct ScalarField{D,Q,T<:AbstractFloat,L<:AbstractLattice{D,Q},B,
                           AF<:AbstractArray{T},AG<:AbstractArray{UInt8,D},AR<:AbstractArray{T,D},
                           BC<:Union{Nothing,ScalarBoundaries},
                           SR<:Union{Nothing,UniformSource{T},NodeSource{T}},
                           DF<:Union{UniformDiffusivity{T},NodeDiffusivity{T}},
                           WL<:Union{Nothing,ScalarWallLinks}}
    const lattice::L
    ## Relaxation rates of the parts symmetric and antisymmetric under reversal of the direction, uniform
    ## or from a diffusivity per node
    const relaxation::DF
    const reference::T
    ## Whether `φ - φ₀` is carried by the velocity instead of `φ` (`advect_deviation`)
    const advect_deviation::Bool
    const backend::B
    ## Post-collision distributions minus `w_q φ₀`, of shape (dims..., Q)
    g::AF
    gtmp::AF
    const flags::AG
    const φ::AR
    ## The velocity field the field owns. Empty for a field built from a `Simulation` (the velocity is
    ## taken from `sim` at every step)
    const u::AF
    ## Per-link boundary conditions on the device (`nothing`: none) and as given, on the host
    const boundary::BC
    const boundary_spec::Union{Nothing,ScalarBoundarySpec{D}}
    ## The links through interpolated walls (`shape`), `nothing` when every wall is halfway
    const wall_links::WL
    ## The heat capacity per node (`capacity`, `conducting`), `nothing` when it is the same everywhere
    const capacity::Union{Nothing,NodeCapacity{T,AR}}
    ## Source of the next step (`nothing`: none). `last_source` is the source of the last completed step
    ## while `set_source!` has set one no step has used yet (`source_pending`); `macroscopic!` needs it to
    ## subtract the half-step shift of that step. For a `NodeSource` the two buffers are swapped.
    source::SR
    last_source::SR
    source_pending::Bool
    nsteps::Int
end

# Relaxation rates (ωs, ωa) in the precision `T`. Checks that they are in (0, 2) after rounding (in single
# precision a very small `κ` rounds ωa to 2, which makes the diffusivity zero).
function _scalar_relaxation(::Type{T}, lattice::AbstractLattice, κ, Λ) where {T}
    κ isa Real && isfinite(κ) && κ > 0 ||
        throw(ArgumentError("the diffusivity κ must be a positive finite number: $κ"))
    Λ === nothing || (Λ isa Real && isfinite(Λ) && Λ > 0) ||
        throw(ArgumentError("the magic parameter Λ must be a positive finite number or nothing: $Λ"))
    τa = float(κ) * inv_cs2(lattice, Float64) + 0.5
    ωa = T(1 / τa)
    ωs = Λ === nothing ? ωa : T(1 / (float(Λ) / (τa - 0.5) + 0.5))
    0 < ωa < 2 && 0 < ωs < 2 || throw(ArgumentError(
        "the relaxation rates of κ = $κ" * (Λ === nothing ? "" : ", Λ = $Λ") *
        " cannot be represented in precision $T"))
    return ωs, ωa
end

# The diffusivity on the host: uniform rates for a number, otherwise an array in the precision `T` with zeros
# on solid nodes. Every value is checked as the number is.
function _host_diffusivity(::Type{T}, lattice::AbstractLattice, κ::Number, Λ, flags::Array{UInt8}, label = Tuple,
                           capacity::Nothing = nothing) where {T}
    return UniformDiffusivity{T}(_scalar_relaxation(T, lattice, κ, Λ)...)
end
# With a heat capacity per node the kernel reads the diffusivity per node too
_host_diffusivity(::Type{T}, lattice::AbstractLattice, κ::Number, Λ, flags::Array{UInt8}, label, capacity::NodeCapacity) where {T} =
    _host_diffusivity(T, lattice, fill(κ, size(flags)), Λ, flags, label, capacity)
function _host_diffusivity(::Type{T}, lattice::AbstractLattice, κ, Λ, flags::Array{UInt8}, label = Tuple, capacity = nothing) where {T}
    κ isa AbstractArray || applicable(κ, Tuple(first(CartesianIndices(flags)))...) || throw(ArgumentError(
        "the diffusivity κ must be a positive finite number, an array or a function of the indices: got $(repr(κ))"))
    κ isa AbstractArray && size(κ) != size(flags) && throw(ArgumentError(
        "the diffusivity array κ must have the size $(size(flags)) of the lattice, got $(size(κ))"))
    κh = κ isa AbstractArray ? Array(κ) : κ
    a = zeros(T, size(flags))
    for I in CartesianIndices(flags)
        flags[I] == SOLID && continue
        v = _at(κh, I)
        v isa Real && isfinite(v) && v > 0 || throw(ArgumentError(
            "the diffusivity κ must be a positive finite number on every non-solid node: got $v at node $(label(I))"))
        ## With a heat capacity the rates follow from `κ / C₀`
        a[I] = if capacity === nothing
            _node_diffusivity(T, lattice, v, Λ)
        else
            κT = T(v)
            isfinite(κT) || throw(ArgumentError("κ = $v at node $(label(I)) is not finite in precision $T"))
            _node_diffusivity(T, lattice, κT / capacity.reference, Λ)
            κT
        end
    end
    return NodeDiffusivity(a, Λ === nothing ? nothing : T(Λ))
end

# `κ` of a node in the precision `T`. Checked as the uniform one is, and with the rates as the kernel computes
# them: it does so in `T`, where a small `κ` rounds `ωa` to 2 (no diffusivity) somewhat earlier
function _node_diffusivity(::Type{T}, lattice::AbstractLattice, κ, Λ) where {T}
    _scalar_relaxation(T, lattice, κ, Λ)
    all(ω -> 0 < ω < 2, _node_rates(T(κ), Λ === nothing ? nothing : T(Λ), lattice)) || throw(ArgumentError(
        "the relaxation rates of κ = $κ" * (Λ === nothing ? "" : ", Λ = $Λ") * " cannot be represented in precision $T"))
    return T(κ)
end

_default_scalar_lattice(::Val{2}) = D2Q5()
_default_scalar_lattice(::Val{3}) = D3Q7()

# The velocity of node `I` from the given velocity (tuple, function or array).
_scalar_velocity(::Nothing, I::CartesianIndex{D}) where {D} = ntuple(_ -> 0, Val(D))
_scalar_velocity(v::Union{Tuple,SVector}, I::CartesianIndex) = v
_scalar_velocity(v::AbstractArray, I::CartesianIndex{D}) where {D} = ntuple(d -> v[I, d], Val(D))
_scalar_velocity(v, I::CartesianIndex) = v(Tuple(I)...)

function ScalarField(lattice::AbstractLattice{D,Q}, dims; κ, capacity = nothing, conducting = nothing,
                     Λ = _default_magic(capacity, conducting),
                     T::Type{<:AbstractFloat} = Float32, backend = CPU(), solid = nothing,
                     velocity = nothing, initial = 0, reference = 0, nonequilibrium::Bool = true,
                     wall_value = nothing, wall_flux = nothing, inflow = nothing, outflow = nothing,
                     source = nothing, advect_deviation::Bool = false, shape = nothing, grid = nothing) where {D,Q}
    length(dims) == D || throw(ArgumentError("dims must have length $D (the lattice dimension)"))
    sz = ntuple(d -> Int(dims[d]), Val(D))
    solid isa AbstractArray && size(solid) != sz &&
        throw(ArgumentError("the size of solid $(size(solid)) does not match dims $sz"))
    velocity isa AbstractArray && !(velocity isa SVector) && size(velocity) != (sz..., D) &&
        throw(ArgumentError("the size of velocity $(size(velocity)) does not match $((sz..., D))"))
    velocity isa Union{Tuple,SVector} && length(velocity) != D &&
        throw(ArgumentError("velocity must have length $D (the lattice dimension)"))
    all(>(0), sz) || throw(ArgumentError("dims must be positive integers: $sz"))

    grid = _scalar_shape_grid(shape, grid, sz)
    inshape = shape === nothing ? nothing : _shape_mask(shape, grid)
    flags = fill(FLUID, sz)
    u = zeros(T, sz..., D)
    for I in CartesianIndices(sz)
        if (solid !== nothing && _at(solid, I)) || (inshape !== nothing && inshape[I])
            flags[I] = SOLID
        else
            v = SVector{D,T}(_scalar_velocity(velocity, I))
            all(isfinite, v) || throw(ArgumentError("the velocity is not finite at node $(Tuple(I))"))
            u[I, :] .= v
        end
    end
    cap, flags = _host_capacity(T, capacity, conducting, flags, shape)
    relaxation = _host_diffusivity(T, lattice, κ, Λ, flags, Tuple, cap)
    spec = _boundary_spec(lattice, flags, wall_value, wall_flux, inflow, outflow; always = shape !== nothing)
    links = shape === nothing ? nothing :
            _crossing_links(_scalar_wall_links(T, lattice, shape, grid, flags, spec,
                                               (I, J, q, d) -> solid !== nothing && Bool(_at(solid, J)) && _beyond_halfway(d))...)
    src = _host_source(T, source, flags)
    g = _scalar_distribution(T, lattice, flags, u, initial, reference, relaxation, nonequilibrium, src,
                             advect_deviation, cap)
    return _scalarfield(lattice, relaxation, T(reference), advect_deviation, backend, g, flags, u, nothing, spec, src, links, cap)
end

function ScalarField(sim::Simulation{D,Q,T}; κ, capacity = nothing, conducting = nothing,
                     Λ = _default_magic(capacity, conducting),
                     lattice::AbstractLattice = _default_scalar_lattice(Val(D)),
                     initial = 0, reference = 0, nonequilibrium::Bool = true,
                     wall_value = nothing, wall_flux = nothing, inflow = nothing, outflow = nothing,
                     source = nothing, advect_deviation::Bool = false, shape = nothing, grid = nothing) where {D,Q,T}
    spacedim(lattice) == D || throw(ArgumentError(
        "the dimension $(spacedim(lattice)) of lattice does not match the dimension $D of the Simulation"))
    cap, flags = _host_capacity(T, capacity, conducting, Array(sim.flags), shape)
    cap === nothing || _check_conducting_at_rest(Array(sim.u), flags, sim)
    relaxation = _host_diffusivity(T, lattice, κ, Λ, flags, Tuple, cap)
    spec = _boundary_spec(lattice, flags, wall_value, wall_flux, inflow, outflow; always = shape !== nothing)
    grid = _scalar_shape_grid(shape, grid, size(flags))
    links = shape === nothing ? nothing : _crossing_links(_scalar_wall_links(sim, lattice, shape, grid, flags, spec)...)
    src = _host_source(T, source, flags)
    g = _scalar_distribution(T, lattice, flags, velocity(sim), initial, reference, relaxation, nonequilibrium, src,
                             advect_deviation, cap)
    uempty = Array{T}(undef, ntuple(_ -> 0, Val(D + 1)))
    return _scalarfield(lattice, relaxation, T(reference), advect_deviation, sim.backend, g, flags, uempty, sim.flags,
                        spec, src, links, cap)
end

# ---- building the boundary conditions on the host ----
#
# A field of a distributed run (distributed_fields.jl) is built by the same functions on the local window of a rank, the
# halo included. `label(I)` is then the global index of node `I`, for the messages (`Tuple` otherwise), and `owned` the
# nodes of the rank: the layout is checked there only, because the neighbours of halo nodes wrap to the other side of
# the window. What only the whole lattice can tell (does a condition apply anywhere?) is returned to the caller.

# A value given for a node: `nothing` or a finite real number (NaN stands for none in the spec arrays)
function _boundary_number(name, v, I, label = Tuple)
    v === nothing && return NaN
    v isa Real && isfinite(v) || throw(ArgumentError(
        "$name must return a finite number or nothing: got $v at node $(label(I))"))
    return Float64(v)
end

# The value of a boundary keyword at node `I`: a function of the indices, an array of the shape of the
# lattice (where `nothing` and `NaN` stand for none) or a number (the same everywhere)
_boundary_at(name, x::Number, I, label = Tuple) = _boundary_number(name, x, I, label)
function _boundary_at(name, x::AbstractArray, I, label = Tuple)
    v = x[I]
    return v isa AbstractFloat && isnan(v) ? NaN : _boundary_number(name, v, I, label)
end
_boundary_at(name, x, I, label = Tuple) = _boundary_number(name, x(Tuple(I)...), I, label)

function _outflow_at(x, I, label = Tuple)
    o = x isa AbstractArray ? x[I] : x(Tuple(I)...)
    o === nothing && return false
    o isa Bool || throw(ArgumentError("outflow must give true, false or nothing: got $o at node $(label(I))"))
    return o
end

function _check_boundary_size(name, x, sz)
    x isa AbstractArray && size(x) != sz && throw(ArgumentError(
        "the array $name must have the size $sz of the lattice, got $(size(x))"))
    return nothing
end

# A keyword that gives no node of its kind a condition, but would give some to nodes of the other kind (for
# example `wall_value` with the solid nodes forgotten), is most likely a mistake
function _warn_misplaced(name, x, flags, want_solid::Bool, used::Bool)
    (x === nothing || used) && return nothing
    _misplaced(name, x, flags, want_solid) && _misplaced_warning(name, want_solid)
    return nothing
end

# Whether the keyword would give a condition to a node (of `owned`) of the other kind
function _misplaced(name, x, flags, want_solid::Bool, owned = CartesianIndices(flags))
    other = filter(I -> (flags[I] == SOLID) != want_solid, owned)
    return any(other) do I
        v = try
            name == "outflow" ? _outflow_at(x, I) : !isnan(_boundary_at(name, x, I))
        catch
            false
        end
        v === true
    end
end

_misplaced_warning(name, want_solid::Bool) =
    @warn "$name gives no $(want_solid ? "solid" : "non-solid") node a condition but would give some to " *
          "$(want_solid ? "fluid" : "solid") nodes, where it does not apply (are the solid nodes as intended?)"

# Evaluate the boundary keywords on the nodes they apply to and find the inward normals of the open nodes.
# `nothing` when no keyword is given (the field then has no boundary conditions at all), unless `always`.
function _boundary_spec(lattice::AbstractLattice{D,Q}, flags::Array{UInt8,D}, wall_value, wall_flux,
                        inflow, outflow; always::Bool = false) where {D,Q}
    spec = _boundary_spec_nodes(lattice, flags, wall_value, wall_flux, inflow, outflow; always)
    spec === nothing && return nothing
    _warn_misplaced("wall_value", wall_value, flags, true, any(!isnan, spec.wall_value))
    _warn_misplaced("wall_flux", wall_flux, flags, true, any(!isnan, spec.wall_flux))
    _warn_misplaced("inflow", inflow, flags, false, any(!isnan, spec.inflow))
    _warn_misplaced("outflow", outflow, flags, false, any(spec.outflow))
    _warn_conducting_edges(flags, spec, velocities(lattice))
    return spec
end

function _boundary_spec_nodes(lattice::AbstractLattice{D,Q}, flags::Array{UInt8,D}, wall_value, wall_flux,
                              inflow, outflow; always::Bool = false, owned::CartesianIndices{D} = CartesianIndices(flags),
                              label = Tuple) where {D,Q}
    !always && all(isnothing, (wall_value, wall_flux, inflow, outflow)) && return nothing
    sz = size(flags)
    for (name, x) in (("wall_value", wall_value), ("wall_flux", wall_flux), ("inflow", inflow), ("outflow", outflow))
        _check_boundary_size(name, x, sz)
    end
    wv, wf, fin = fill(NaN, sz), fill(NaN, sz), fill(NaN, sz)
    fout = fill(false, sz)
    for I in CartesianIndices(flags)
        if flags[I] == SOLID
            wall_value === nothing || (wv[I] = _boundary_at("wall_value", wall_value, I, label))
            wall_flux === nothing || (wf[I] = _boundary_at("wall_flux", wall_flux, I, label))
            isnan(wv[I]) || isnan(wf[I]) || throw(ArgumentError(
                "both wall_value and wall_flux are given for the solid node $(label(I))"))
        elseif flags[I] == CONDUCTING
            _refuse_wall_condition("wall_value", wall_value, I, label)
            _refuse_wall_condition("wall_flux", wall_flux, I, label)
        else
            inflow === nothing || (fin[I] = _boundary_at("inflow", inflow, I, label))
            outflow === nothing || (fout[I] = _outflow_at(outflow, I, label))
            isnan(fin[I]) || !fout[I] || throw(ArgumentError(
                "both inflow and outflow are given for the node $(label(I))"))
        end
    end
    return ScalarBoundarySpec{D}(wv, wf, fin, fout, _open_normals(lattice, flags, fin, fout, owned, label))
end

# A conducting solid node is no thermal wall. A number stands for all the thermal walls, so it is not refused
_refuse_wall_condition(name, x::Union{Nothing,Number}, I, label = Tuple) = nothing
_refuse_wall_condition(name, x, I, label = Tuple) = isnan(_boundary_at(name, x, I, label)) || throw(ArgumentError(
    "a wall condition ($name) is given for the node $(label(I)), a conducting solid node, where the scalar is solved; " *
    "wall conditions belong to solid nodes that do not conduct (give nothing on the others)"))

# Inward normals of the inflow and outflow nodes, with the same rules as the open boundaries of the flow
# (`_set_normals!`, `_check_open_neighbors`): exactly one axial neighbour is a plain fluid node, and no plain
# fluid node lies outside along any link from outside (it would read the boundary node across the periodic
# edge). Open nodes outside `owned` are not checked and get some axial direction: a rank never uses the normals of its
# halo, only that those nodes are open.
function _open_normals(lattice::AbstractLattice{D,Q}, flags::Array{UInt8,D}, fin, fout, owned, label) where {D,Q}
    c = velocities(lattice)
    sz = size(flags)
    isopen(I) = !isnan(fin[I]) || fout[I]
    plain(I) = flags[I] != SOLID && !isopen(I)
    fluid(I) = plain(I) && flags[I] != CONDUCTING      # a conducting solid may touch the open face from the side
    normal = zeros(Int, sz)
    axial = findfirst(cq -> sum(abs, cq) == 1, c)
    for I in CartesianIndices(flags)
        isopen(I) || continue
        if !(I in owned)
            normal[I] = axial
            continue
        end
        ## the neighbour I + c[q] is upstream(I, -c[q]); the edges wrap around
        inward = [q for q in 2:Q if sum(abs, c[q]) == 1 && fluid(upstream(I, -c[q], sz))]
        length(inward) == 1 || throw(ArgumentError(
            "cannot find the inward normal of the inflow/outflow node $(label(I)): it has " *
            "$(length(inward)) axial neighbours that are plain fluid nodes (exactly one is needed)"))
        n = inward[1]
        for q in 2:Q
            sum(c[q] .* c[n]) > 0 || continue   # a link from outside
            outside = upstream(I, c[q], sz)
            plain(outside) && throw(ArgumentError(
                "the node $(label(outside)) outside the inflow/outflow node $(label(I)) is a plain fluid node" *
                (flags[outside] == CONDUCTING ? " or conducting solid; " : "; ") *
                "cut the domain on both ends (give inflow or outflow there too) or put a wall there"))
        end
        normal[I] = n
    end
    return normal
end

# The node arrays (kind, value) from the spec, in the precision `T`. Values are deviations from `φ₀` taken
# in Float64 before rounding (fluxes are not). With a heat capacity per node the symmetric part of the equilibrium is
# `w_q C₀ φ`, so fixed values are held times `C₀`; a flux is an amount of heat and stays as it is.
function _boundary_nodes(::Type{T}, lattice::AbstractLattice{D}, flags::Array{UInt8,D},
                         spec::ScalarBoundarySpec{D}, reference, C₀::Float64 = 1.0) where {T,D}
    c = velocities(lattice)
    sz = size(flags)
    φ₀ = Float64(reference)
    kind = fill(BC_NONE, sz)
    value = zeros(T, sz)
    for I in CartesianIndices(flags)
        if flags[I] == SOLID
            kind[I] = isnan(spec.wall_value[I]) ? BC_WALL : BC_VALUE
            value[I] = isnan(spec.wall_value[I]) ? (isnan(spec.wall_flux[I]) ? zero(T) : T(spec.wall_flux[I])) :
                       T(C₀ * (spec.wall_value[I] - φ₀))
        elseif !isnan(spec.inflow[I])
            kind[I], value[I] = bc_open(BC_INFLOW, c[spec.normal[I]]), T(C₀ * (spec.inflow[I] - φ₀))
        elseif spec.outflow[I]
            kind[I] = bc_open(BC_OUTFLOW, c[spec.normal[I]])
        end
    end
    all(isfinite, value) || throw(ArgumentError("the boundary values are not finite in precision $T"))
    return kind, value
end

# ---- building the source on the host ----

# `nothing`, a `UniformSource` or a `NodeSource` holding an `Array{T}` (values on solid nodes are zero)
_host_source(::Type{T}, ::Nothing, flags::Array{UInt8,D}, label = Tuple) where {T,D} = nothing
function _host_source(::Type{T}, source, flags::Array{UInt8,D}, label = Tuple) where {T,D}
    if source isa Number
        source isa Real && isfinite(T(source)) || throw(ArgumentError(
            "a uniform source must be a real number, finite in precision $T: got $source"))
        return UniformSource{T}(T(source))
    end
    S = zeros(T, size(flags))
    if source isa AbstractArray
        size(source) == size(flags) || throw(ArgumentError(
            "the source array must have the size $(size(flags)) of the lattice, got $(size(source))"))
        src = Array(source)
        for I in CartesianIndices(flags)
            flags[I] == SOLID || (S[I] = T(src[I]))
        end
    else
        for I in CartesianIndices(flags)
            flags[I] == SOLID && continue
            v = source(Tuple(I)...)
            v isa Real || throw(ArgumentError(
                "the source function must return a real number: got $v at node $(label(I))"))
            S[I] = T(v)
        end
    end
    all(isfinite, S) || throw(ArgumentError("the source must be finite in precision $T"))
    return NodeSource(S)
end

_host_source_at(::Nothing, I) = 0.0
_host_source_at(s::UniformSource, I) = Float64(s.S)
_host_source_at(s::NodeSource, I) = Float64(s.S[I])

# Initial distributions (post-collision distributions of time 0).
#
# The equilibrium does not change in a collision. With `nonequilibrium`, the first-order nonequilibrium
# part of the Chapman-Enskog expansion `g¹_q = -τ w_q c_q·∇φ` (it carries the diffusive flux) after a
# collision, `(1 - ω) g¹_q = -(τ - 1) w_q c_q·∇φ`, is added. Starting from the equilibrium alone shifts the
# spreading by `2τ(1 - τ) c_s²` during the few steps the diffusive flux takes to build up. The gradient is a
# central difference, wrapping around the edges; directions whose difference touches a solid node use zero.
# The deviation `φ - φ₀` is taken in floating point before rounding to the precision of the computation.
#
# With a source `S`, `w_q S/2` is added, so that the post-collision sum is `φ + S/2` as after a step and
# `scalar(field)` returns `initial` right after construction. With `advect_deviation` the advective part of
# the equilibrium carries `φ - φ₀` instead of `φ`.
function _scalar_distribution(::Type{T}, lattice::AbstractLattice{D,Q}, flags::Array{UInt8,D},
                              u::Array{T}, initial, reference, relaxation, nonequilibrium::Bool,
                              src = nothing, advect_deviation::Bool = false, ::Nothing = nothing) where {T,D,Q}
    φ, shift = _initial_deviation(T, flags, initial, reference, advect_deviation)
    sz = size(flags)
    c, w = velocities(lattice), weights(lattice, Float64)
    g = zeros(T, sz..., Q)
    for I in CartesianIndices(flags)
        flags[I] == SOLID && continue
        geq = scalar_equilibrium(T(φ[I]), T(φ[I] + shift), node_velocity(u, I, T), lattice)
        ∇φ = SVector{D,Float64}(ntuple(Val(D)) do a
            @inline
            e = SVector{D,Int}(ntuple(d -> Int(d == a), Val(D)))
            Ip, Im = upstream(I, -e, sz), upstream(I, e, sz)
            nonequilibrium && flags[Ip] != SOLID && flags[Im] != SOLID ? (φ[Ip] - φ[Im]) / 2 : 0.0
        end)
        S = _host_source_at(src, I)
        ωa = relaxation_at(relaxation, lattice, I)[2]
        for q in 1:Q
            g[I, q] = geq[q] - T((1 / ωa - 1) * w[q] * sdot(c[q], ∇φ))
            src === nothing || (g[I, q] += T(w[q] * S / 2))
        end
    end
    return g
end

# The initial `φ - φ₀` in double precision, and the value added to it in the advective part (`reference` itself by
# default, as it always was)
function _initial_deviation(::Type{T}, flags, initial, reference, advect_deviation::Bool) where {T}
    reference isa Real && isfinite(T(reference)) ||
        throw(ArgumentError("reference must be a number, finite in precision $T: $reference"))
    initial isa AbstractArray && size(initial) != size(flags) &&
        throw(ArgumentError("the size of initial $(size(initial)) does not match $(size(flags))"))
    ## Values on solid nodes are not used. Convert to floating point before subtracting (so that the
    ## subtraction of unsigned integers cannot overflow). With `advect_deviation` the deviation is taken
    ## from the reference as stored (rounded to `T`), as for the boundary values (`_boundary_nodes`), so
    ## that an initial value equal to a boundary value has the same deviation in any precision
    φref = advect_deviation ? Float64(T(reference)) : float(reference)
    φ = [flags[I] == SOLID ? 0.0 : Float64(float(_at(initial, I)) - φref)
         for I in CartesianIndices(flags)]
    all(x -> isfinite(T(x)), φ) || throw(ArgumentError("the initial value is not finite in precision $T"))
    return φ, advect_deviation ? 0 : reference
end

# Function barrier: types are concrete from here on. With `shared_flags`, the solid flags are those of the
# flow (the same array on the backend).
function _scalarfield(lattice::L, relaxationh, reference::T, advect_deviation::Bool, backend::B, gh::Array{T},
                      flagsh::Array{UInt8,D}, uh::Array{T}, shared_flags,
                      spec::Union{Nothing,ScalarBoundarySpec{D}} = nothing,
                      srch = nothing, linksh = nothing, caph = nothing) where {D,Q,T,L<:AbstractLattice{D,Q},B}
    g = _to_device(backend, gh)
    gtmp = _to_device(backend, gh)
    ## With a heat capacity per node the field has flags of its own (they mark the conducting solids)
    flags = shared_flags === nothing || caph !== nothing ? _to_device(backend, flagsh) : shared_flags
    φ = KA.allocate(backend, T, size(flagsh))
    fill!(φ, reference)
    capacity = _capacity_to_device(φ, caph, shared_flags)
    u = KA.allocate(backend, T, size(uh))
    isempty(uh) || copyto!(u, uh)
    boundary = if spec === nothing
        nothing
    else
        kind, value = _boundary_nodes(T, lattice, flagsh, spec, reference, _reference_capacity(caph))
        bc = ScalarBoundaries(_to_device(backend, kind), _to_device(backend, value))
        _write_wall_terms!(g, bc, lattice, backend)
        _write_wall_terms!(gtmp, bc, lattice, backend)
        bc
    end
    source, last_source = _source_to_device(backend, srch), _source_to_device(backend, srch)
    relaxation = _diffusivity_to_device(backend, relaxationh)
    links = _links_to_device(backend, linksh)
    return ScalarField{D,Q,T,L,B,typeof(g),typeof(flags),typeof(φ),typeof(boundary),typeof(source),typeof(relaxation),
                       typeof(links)}(
        lattice, relaxation, reference, advect_deviation, backend, g, gtmp, flags, φ, u, boundary, spec, links, capacity, source,
        last_source, false, 0)
end

function _to_device(backend, A::Array)
    B = KA.allocate(backend, eltype(A), size(A))
    copyto!(B, A)
    return B
end

_diffusivity_to_device(backend, d::UniformDiffusivity) = d
_diffusivity_to_device(backend, d::NodeDiffusivity) = NodeDiffusivity(_to_device(backend, d.κ), d.Λ)

_links_to_device(backend, ::Nothing) = nothing
_links_to_device(backend, l::ScalarWallLinks) =
    ScalarWallLinks(ntuple(k -> _to_device(backend, getfield(l, k)), Val(fieldcount(ScalarWallLinks)))...)

_source_to_device(backend, ::Nothing) = nothing
_source_to_device(backend, s::UniformSource) = s
_source_to_device(backend, s::NodeSource) = NodeSource(_to_device(backend, s.S))

Base.size(field::ScalarField) = size(field.flags)
Base.eltype(::ScalarField{D,Q,T}) where {D,Q,T} = T

function Base.show(io::IO, field::ScalarField{D,Q,T}) where {D,Q,T}
    print(io, "ScalarField(", nameof(typeof(field.lattice)), ", ", join(size(field), "×"), ", ", T,
          ", κ ", _diffusivity_label(field.relaxation, field), ", ", _is_bgk(field.relaxation) ? "BGK" : "TRT",
          field.advect_deviation ? " + deviation advected" : "",
          field.boundary === nothing ? "" : " + boundaries",
          field.wall_links === nothing ? "" : " + interpolated walls",
          field.capacity === nothing ? "" : field.capacity.conducting ? " + conducting solids" : " + heat capacity per node", field.source === nothing ? "" : " + source",
          ", ", nameof(typeof(field.backend)), ", ", field.nsteps, " steps)")
end

_is_bgk(d::UniformDiffusivity) = d.ωs == d.ωa
_is_bgk(d::NodeDiffusivity) = d.Λ === nothing
_diffusivity_label(::UniformDiffusivity, field) = string("= ", diffusivity(field))
_diffusivity_label(::NodeDiffusivity, field) = "per node"

"""
    diffusivity(field)

The diffusivity in lattice units, `κ = c_s² (τ - 1/2)` (with a heat capacity per node the conductivity `κ = C₀ c_s² (τ - 1/2)`, see
"Conduction in solids" in [`ScalarField`](@ref)): a number, or for a field built with a diffusivity
per node or conducting solids an `Array` on the host (zero on solid nodes that do not conduct). In a [`ThermalFlow`](@ref) with a turbulent Prandtl
number the array is the effective diffusivity `κ + ν_t / Pr_t` of the last step.
"""
diffusivity(field::ScalarField) = _diffusivity(field.relaxation, field)
_diffusivity(d::UniformDiffusivity{T}, field) where {T} = (1 / d.ωa - T(1) / 2) / inv_cs2(field.lattice, T)
_diffusivity(d::NodeDiffusivity, field) = Array(d.κ)

# For code that needs a single number
_uniform_diffusivity(field::ScalarField, what) = field.relaxation isa UniformDiffusivity ? diffusivity(field) :
    throw(ArgumentError("$what needs a ScalarField with a uniform diffusivity (κ given as a number), not one per node"))

# Whether interpolated walls of a scalar can go with the flow `sim`. Also checked at every step: the walls may have been
# set in motion after the field was built (`set_wall_velocity!`)
function _check_wall_flow(sim::Simulation)
    sim.openings === nothing || throw(ArgumentError(
        "interpolated walls of a ScalarField (shape) cannot be combined with a Simulation with openings"))
    sim.moving_walls && throw(ArgumentError(
        "interpolated walls of a ScalarField (shape) cannot be combined with a Simulation with moving walls"))
    return nothing
end

# For code that places the walls halfway between the nodes
_check_halfway_walls(field::ScalarField, what) = field.wall_links === nothing || throw(ArgumentError(
    "$what does not support a ScalarField with interpolated walls (shape); build the field without shape (halfway walls)"))

"""
    issolid(field::ScalarField)

The solid nodes as a `Bool` array on the host. Conducting solid nodes (`conducting`), where the scalar is solved, are not
among them.
"""
issolid(field::ScalarField) = Array(field.flags) .== SOLID

# D2Q5 and D3Q7 cannot be used for the flow (they cannot represent the shear stress, and D3Q7 has another
# speed of sound). Refuse to build a flow with them rather than silently compute something wrong.
Simulation(lattice::Union{D2Q5,D3Q7}, dims; kwargs...) = build_simulation(lattice, dims, nothing; kwargs...)
build_simulation(lattice::Union{D2Q5,D3Q7}, dims, owned; kwargs...) = throw(ArgumentError(
    "$(nameof(typeof(lattice))) is a lattice for the advection-diffusion of a scalar (ScalarField) " *
    "and cannot be used for the flow"))

# ---- operations on a node ----

"""
    scalar_equilibrium(δφ, φ, u, lattice)

The equilibrium of the scalar, `w_q φ (1 + c_q·u / c_s²)`, minus `w_q φ₀`. Takes both `δφ = φ - φ₀` and
`φ` (the subtraction is not redone here). The second argument is the value carried by the velocity: `φ`
for the conservative form, `δφ` with `advect_deviation` (then the equilibrium is
`w_q (φ + δφ c_q·u / c_s²)` minus `w_q φ₀`).
"""
@inline function scalar_equilibrium(δφ::T, φ::T, u::SVector{D,T},
                                    lat::AbstractLattice{D,Q}) where {D,Q,T}
    c = velocities(lat)
    w = weights(lat, T)
    k = inv_cs2(lat, T)
    return ntuple(@inline(q -> w[q] * (δφ + φ * k * sdot(c[q], u))), Val(Q))
end

"""
    scalar_collide(gl, δφ, φ, u, lattice, ωs, ωa)

Collision of the scalar distributions. The distributions are split into the parts symmetric and
antisymmetric under reversal of the direction, relaxed to the equilibrium with `ωs` and `ωa` (TRT;
`ωs == ωa` is BGK). The symmetric part of the equilibrium is `w_q φ`, the antisymmetric part
`w_q φ c_q·u / c_s²`. Leaves `φ` unchanged.
"""
@inline function scalar_collide(gl::NTuple{Q,T}, δφ::T, φ::T, u::SVector{D,T},
                                lat::AbstractLattice{D,Q}, ωs::T, ωa::T) where {D,Q,T}
    c = velocities(lat)
    w = weights(lat, T)
    k = inv_cs2(lat, T)
    return ntuple(Val(Q)) do q
        @inline
        qb = opposite(q)
        ns = (gl[q] + gl[qb]) / 2 - w[q] * δφ
        na = (gl[q] - gl[qb]) / 2 - w[q] * (φ * k * sdot(c[q], u))
        gl[q] - ωs * ns - ωa * na
    end
end

"""
    scalar_source_term(S, u, lattice, ωs, ωa)

The source term added to the post-collision distributions, `w_q S [(1 - ωs/2) + (1 - ωa/2) c_q·u / c_s²]`,
for a source `S` (amount per node and time step). It goes with `φ = Σ g + S/2` in the equilibrium of the
collision and `φ = Σ g* - S/2` for the post-collision distributions, like Guo's forcing of the flow.

Derivation (Chapman-Enskog expansion, done here; the literature form is not checked against a paper):
with `R_q` added after the collision and `φ = Σ g + S/2`, the zeroth moment at first order gives
`∂_t φ + ∇·(φ u) = S` when `Σ R_q = (1 - ωs/2) S`, and the `∂_t S` terms cancel at second order. At second
order the flux picks up `(1/ωa - 1/2) ∂_t(φ u) - Σ c_q R_q / ωa`; the first moment
`Σ c_q R_q = (1 - ωa/2) u S` cancels the part `(κ/c_s²) u S` of `∂_t(φ u)` that the source brings in.
What remains is the error of the linear equilibrium that exists without a source (the diffusivity along
the flow is `κ (1 - u²/c_s²)`). `w_q S` is symmetric and relaxes with `ωs`; `w_q S c_q·u / c_s²` is
antisymmetric and relaxes with `ωa`.
"""
@inline function scalar_source_term(S::T, u::SVector{D,T}, lat::AbstractLattice{D,Q},
                                    ωs::T, ωa::T) where {D,Q,T}
    c = velocities(lat)
    w = weights(lat, T)
    k = inv_cs2(lat, T)
    as, aa = 1 - ωs / 2, (1 - ωa / 2) * k
    return ntuple(@inline(q -> w[q] * S * (as + aa * sdot(c[q], u))), Val(Q))
end

"""
    scalar_pull(g, flags, boundary, lattice, I)

The distributions entering node `I`. Without boundary conditions (`nothing`) this is [`pull`](@ref)
(halfway bounce-back at solid nodes). With [`ScalarBoundaries`](@ref) a link from outside an open node
follows the condition of that node, and a link from a solid node the condition of the solid node. All
reads are unconditional and the choice is made with `ifelse` (no branch).
"""
@inline scalar_pull(g, flags, ::Nothing, lat, I) = pull(g, flags, lat, I)

@inline function scalar_pull(g::AbstractArray{T}, flags, bc::ScalarBoundaries, lat::AbstractLattice{D,Q},
                             I::CartesianIndex{D}) where {T,D,Q}
    c = velocities(lat)
    w = weights(lat, T)
    sz = size(flags)
    tI = @inbounds bc.kind[I]
    vI = @inbounds bc.value[I]
    return ntuple(Val(Q)) do q
        @inline
        J = upstream(I, c[q], sz)
        @inbounds begin
            tJ = bc.kind[J]
            gJ = g[J, q]   # for a solid node: what its wall adds to this link (`bc_wall_terms`)
            back = g[I, opposite(q)]
            wall = ifelse(tJ == BC_VALUE, gJ - back, ifelse(tJ == BC_WALL, back + gJ, gJ))
            open = ifelse(bc_code(tI) == BC_INFLOW, 2 * w[q] * vI - back, g[I, q])
            ifelse(bc_inward(c[q], tI) > 0, open, wall)
        end
    end
end

# One step of node `I` (pull and collision). As `StaticWalls` of the flow, computed on every node without
# a condition; solid nodes get zeros (their distributions are never read). Non-solid nodes, including the
# open-boundary nodes of the flow, are all treated alike. `φ₀` is only used for the value carried by the
# velocity, `φ₀ + (φ - φ₀)`: the step kernels get `_advection_shift(field)` (zero with `advect_deviation`).
@inline function scalar_stream_collide!(gnew, g, flags, u::AbstractArray{T}, lat::AbstractLattice{D,Q},
                                        ωs::T, ωa::T, φ₀::T, I::CartesianIndex{D}) where {D,Q,T}
    scalar_stream_collide!(gnew, g, flags, u, lat, ωs, ωa, φ₀, nothing, nothing, I)
end

@inline function scalar_stream_collide!(gnew, g, flags, u::AbstractArray{T}, lat::AbstractLattice{D,Q},
                                        ωs::T, ωa::T, φ₀::T, bc, src, I::CartesianIndex{D}) where {D,Q,T}
    gl = scalar_pull(g, flags, bc, lat, I)
    go = _scalar_collide_source(gl, tuplesum(gl), node_velocity(u, I, T), lat, ωs, ωa, φ₀, src, I)
    store!(gnew, I, _scalar_store(go, flags, bc, lat, I))
    return nothing
end

# What node `I` stores: the post-collision distributions on fluid nodes; zeros on solid nodes without
# boundary conditions, and the wall terms on solid nodes with them
@inline function _scalar_store(go::Tuple, flags, ::Nothing, ::AbstractLattice{D,Q}, I) where {D,Q}
    fluid = @inbounds(flags[I]) != SOLID
    return ntuple(@inline(q -> ifelse(fluid, go[q], zero(go[q]))), Val(Q))
end

@inline function _scalar_store(go::Tuple, flags, bc::ScalarBoundaries, lat::AbstractLattice{D,Q}, I) where {D,Q}
    t = @inbounds bc.kind[I]
    wt = bc_wall_terms(t, @inbounds(bc.value[I]), lat)
    solid = bc_issolid(t)
    return ntuple(@inline(q -> ifelse(solid, wt[q], go[q])), Val(Q))
end

# Write the wall terms of the solid nodes into `g` (at construction and when the values change)
_write_wall_terms!(g, ::Nothing, lat, backend) = g
function _write_wall_terms!(g, bc::ScalarBoundaries, lat, backend)
    scalar_wall_terms_kernel!(backend)(g, bc.kind, bc.value, lat; ndrange = size(bc.kind))
    KA.synchronize(backend)
    return g
end

@kernel inbounds = true function scalar_wall_terms_kernel!(g, @Const(kind), @Const(value), lat)
    I = @index(Global, Cartesian)
    t = kind[I]
    bc_issolid(t) && store!(g, I, bc_wall_terms(t, value[I], lat))
end

@inline _scalar_collide_source(gl::NTuple{Q,T}, Σ::T, v, lat, ωs, ωa, φ₀, ::Nothing, I) where {Q,T} =
    scalar_collide(gl, Σ, φ₀ + Σ, v, lat, ωs, ωa)

@inline function _scalar_collide_source(gl::NTuple{Q,T}, Σ::T, v, lat, ωs, ωa, φ₀, src, I) where {Q,T}
    S = source_at(src, I)
    δφ = Σ + S / 2
    go = scalar_collide(gl, δφ, φ₀ + δφ, v, lat, ωs, ωa)
    R = scalar_source_term(S, v, lat, ωs, ωa)
    return ntuple(@inline(q -> go[q] + R[q]), Val(Q))
end

# Write `φ`. The collision leaves `φ` unchanged, so the post-collision sum is `φ - φ₀` of that time.
# Solid nodes have zero distributions and get `φ₀`.
@inline function scalar_macroscopic!(φ, g, φ₀, ::AbstractLattice{D,Q}, I::CartesianIndex{D}) where {D,Q}
    @inbounds φ[I] = φ₀ + tuplesum(ntuple(@inline(q -> @inbounds(g[I, q])), Val(Q)))
    return nothing
end

# With a source the post-collision sum is `φ - φ₀ + S/2` (`S` of the step that produced it)
@inline function scalar_macroscopic!(φ, g, flags, φ₀::T, src, ::AbstractLattice{D,Q},
                                     I::CartesianIndex{D}) where {D,Q,T}
    δφ = tuplesum(ntuple(@inline(q -> @inbounds(g[I, q])), Val(Q))) - source_at(src, I) / 2
    @inbounds φ[I] = ifelse(flags[I] != SOLID, φ₀ + δφ, φ₀)
    return nothing
end

@kernel inbounds = true function scalar_stream_collide_kernel!(gnew, @Const(g), @Const(flags),
                                                               @Const(u), lat, ωs, ωa, φ₀)
    I = @index(Global, Cartesian)
    scalar_stream_collide!(gnew, g, flags, u, lat, ωs, ωa, φ₀, I)
end

# `@Const` on the boundary arrays and the source matters: without it the reads through the structs may alias
# the writes to `gnew` for the compiler, and the node loop of the CPU backend was not vectorized (3-4 times
# slower; scripts/35_scalar_bc_benchmark.jl). KernelAbstractions constifies the arrays inside the structs
# through their `Adapt.adapt_structure`.
@kernel inbounds = true function scalar_stream_collide_bc_kernel!(gnew, @Const(g), @Const(flags),
                                                                  @Const(u), lat, ωs, ωa, φ₀, @Const(bc),
                                                                  @Const(src))
    I = @index(Global, Cartesian)
    scalar_stream_collide!(gnew, g, flags, u, lat, ωs, ωa, φ₀, bc, src, I)
end

# With a diffusivity per node: one more read (of the node itself) and the rates computed from it. The general
# form for all cases, also without boundary conditions and source (`nothing`).
@kernel inbounds = true function scalar_stream_collide_node_kernel!(gnew, @Const(g), @Const(flags), @Const(u), lat,
                                                                    @Const(relaxation), φ₀, @Const(bc), @Const(src))
    I = @index(Global, Cartesian)
    ωs, ωa = relaxation_at(relaxation, lat, I)
    scalar_stream_collide!(gnew, g, flags, u, lat, ωs, ωa, φ₀, bc, src, I)
end

@kernel inbounds = true function scalar_macroscopic_kernel!(φ, @Const(g), φ₀, lat)
    I = @index(Global, Cartesian)
    scalar_macroscopic!(φ, g, φ₀, lat, I)
end

@kernel inbounds = true function scalar_macroscopic_source_kernel!(φ, @Const(g), @Const(flags), φ₀, @Const(src),
                                                                   lat)
    I = @index(Global, Cartesian)
    scalar_macroscopic!(φ, g, flags, φ₀, src, lat, I)
end

# ---- time stepping ----

_check_scalar_steps(n::Integer) =
    n >= 0 || throw(ArgumentError("the number of steps must be nonnegative: $n"))

"""
    step!(field::ScalarField, n = 1)

`n` steps in the velocity field the field owns (`velocity` of the constructor).
"""
function step!(field::ScalarField, n::Integer = 1)
    isempty(field.u) && throw(ArgumentError(
        "a ScalarField built from a Simulation has no velocity field of its own; advance it with step!(field, sim)"))
    _check_scalar_steps(n)
    _scalar_step!(field, field.u, Int(n))
    return field
end

"""
    step!(field::ScalarField, u::AbstractArray, n = 1)

`n` steps in the velocity field `u`, of shape `(dims..., D)` and of the same array type as the
distributions of `field` (same precision and backend; `Array` on the CPU).
"""
function step!(field::ScalarField{D,Q,T}, u::AbstractArray, n::Integer = 1) where {D,Q,T}
    ## The kernel reads without bounds checks: check the type (first index, precision, backend) and size here
    u isa typeof(field.g) || throw(ArgumentError(
        "the type $(typeof(u)) of the velocity field does not match the array type $(typeof(field.g)) of the ScalarField"))
    size(u) == (size(field.flags)..., D) || throw(ArgumentError(
        "the size $(size(u)) of the velocity field does not match $((size(field.flags)..., D))"))
    _check_scalar_steps(n)
    _scalar_step!(field, u, Int(n))
    return field
end

"""
    step!(field::ScalarField, sim::Simulation, n = 1)

`n` steps in the current velocity field of the flow `sim`. `sim` is not advanced (its velocity is only
refreshed with `macroscopic!(sim)`). Called alternately with the flow, this is a one-way coupling:

```julia
step!(sim)           ## time n → n+1
step!(field, sim)    ## the scalar n → n+1 in the velocity of time n+1
```
"""
function step!(field::ScalarField, sim::Simulation, n::Integer = 1)
    size(field) == size(sim) || throw(ArgumentError(
        "the size $(size(field)) of the ScalarField does not match the size $(size(sim)) of the Simulation"))
    ## A field built from a Simulation (sharing its solid flags) goes only with that Simulation
    isempty(field.u) && _flow_flags(field) !== sim.flags && throw(ArgumentError(
        "this ScalarField was built from another Simulation"))
    field.wall_links === nothing || _check_wall_flow(sim)
    _check_conducting_at_rest(field, sim)
    return _step_in_flow!(field, sim, n)
end
# Without the checks, for `step!` of a `ThermalFlow`, which makes them once before its loop
function _step_in_flow!(field::ScalarField, sim::Simulation, n::Integer = 1)
    macroscopic!(sim)
    return step!(field, sim.u, n)
end

# What the step kernels add to `φ - φ₀` (the post-collision sum) to get the value carried by the velocity:
# `φ₀` for the conservative form, zero with `advect_deviation`
@inline _advection_shift(field::ScalarField{D,Q,T}) where {D,Q,T} =
    field.advect_deviation ? zero(T) : field.reference

# Write what the interpolated walls add to their links in the next step into the solid nodes of `g`, from the
# current post-collision distributions. Only slots of solid nodes are written and only fluid nodes are read, so
# calling it again changes nothing (the outputs do, to read the same numbers as the step).
function _update_wall_links!(field::ScalarField)
    l = field.wall_links
    (l === nothing || length(l) == 0) && return nothing
    scalar_wall_links_kernel!(field.backend)(field.g, field.boundary.kind, field.boundary.value, l, field.lattice;
                                             ndrange = length(l))
    return nothing
end

_scalar_step!(field::ScalarField, u, n::Int) =
    field.capacity === nothing ? _scalar_step!(field, field.relaxation, u, n) : _capacity_step!(field, field.capacity, u, n)

function _scalar_step!(field::ScalarField, relaxation::NodeDiffusivity, u, n::Int)
    kernel! = scalar_stream_collide_node_kernel!(field.backend)
    for _ in 1:n
        _update_wall_links!(field)
        kernel!(field.gtmp, field.g, field.flags, u, field.lattice, relaxation, _advection_shift(field), field.boundary,
                field.source; ndrange = size(field.flags))
        field.g, field.gtmp = field.gtmp, field.g
        field.source_pending = false
    end
    KA.synchronize(field.backend)
    field.nsteps += n
    return nothing
end

function _scalar_step!(field::ScalarField, relaxation::UniformDiffusivity, u, n::Int)
    (; ωs, ωa) = relaxation
    nd = size(field.flags)
    shift = _advection_shift(field)
    if field.boundary === nothing && field.source === nothing
        ## Without boundary conditions and source: the kernel as it was before they existed
        kernel! = scalar_stream_collide_kernel!(field.backend)
        for _ in 1:n
            kernel!(field.gtmp, field.g, field.flags, u, field.lattice, ωs, ωa, shift;
                    ndrange = nd)
            field.g, field.gtmp = field.gtmp, field.g
        end
    else
        kernel_bc! = scalar_stream_collide_bc_kernel!(field.backend)
        for _ in 1:n
            _update_wall_links!(field)
            kernel_bc!(field.gtmp, field.g, field.flags, u, field.lattice, ωs, ωa,
                       shift, field.boundary, field.source;
                       ndrange = nd)
            field.g, field.gtmp = field.gtmp, field.g
            field.source_pending = false
        end
    end
    KA.synchronize(field.backend)
    field.nsteps += n
    return nothing
end

# The source of the last completed step (what `macroscopic!` subtracts half of)
@inline _macroscopic_source(field::ScalarField) = field.source_pending ? field.last_source : field.source

"""
    macroscopic!(field::ScalarField)

Compute the scalar and write it to `field.φ`.
"""
function macroscopic!(field::ScalarField{D,Q,T}) where {D,Q,T}
    if field.capacity !== nothing
        _capacity_macroscopic!(field, field.capacity)
    elseif field.source === nothing && field.boundary === nothing
        scalar_macroscopic_kernel!(field.backend)(field.φ, field.g, field.reference, field.lattice;
                                                  ndrange = size(field.flags))
    else
        ## Solid nodes hold the wall terms when there are boundary conditions: test the flags
        src = field.source === nothing ? UniformSource{T}(zero(T)) : _macroscopic_source(field)
        scalar_macroscopic_source_kernel!(field.backend)(field.φ, field.g, field.flags, field.reference, src,
                                                         field.lattice; ndrange = size(field.flags))
    end
    KA.synchronize(field.backend)
    return field
end

"""
    scalar(field)

The current scalar `φ` as an `Array` on the host. Solid nodes hold the reference value `reference`, except conducting ones,
where `φ` is solved.
"""
scalar(field::ScalarField) = Array(macroscopic!(field).φ)

# ---- changing the source ----

"""
    set_source!(field::ScalarField, source)

Replace the source term used from the next step on. Call it between steps.

- A field built with a uniform source (a number) takes a number.
- A field built with a source per node (an array or a function of the indices) takes an array of the
  shape of the lattice, a function of the indices, or a number (the same source on every node). An array
  of the same type as the field's own arrays (on a GPU the device array type, e.g. `similar(field.φ)`) is
  copied on the device without a transfer through the host and without checking its values (values on
  solid nodes are ignored). Any other array or a function is evaluated on the host, checked to be finite
  and copied to the backend.

In a [`ThermalFlow`](@ref) the source of the field includes the `heat_source` of its `solids`, and a new source replaces
both: give the heat of the solids again.

The kind of source (none, uniform, per node) is fixed when the field is built. `scalar(field)` keeps
returning the value of the current time after `set_source!`: the half-step shift uses the source of the
step that produced the current state until the next `step!`.

A first-order reaction `S = -λ φ`, refreshed every step (the source lags by one step, which keeps the
scheme second order in the diffusive scaling):
```julia
field = ScalarField(D2Q5(), (64, 1); κ = 0.1, T = Float64, source = zeros(64, 1), initial = …)
for n in 1:nsteps
    set_source!(field, -λ .* scalar(field))
    step!(field)
end
```
"""
function set_source!(field::ScalarField{D,Q,T}, source) where {D,Q,T}
    _commit_source!(field, _new_source(field, field.source, source))
    return field
end

_new_source(field::ScalarField, ::Nothing, source, label = Tuple) = throw(ArgumentError(
    "this ScalarField was built without a source; pass `source` (a number, an array or a function) " *
    "when building it"))

function _new_source(field::ScalarField{D,Q,T}, ::UniformSource, source, label = Tuple) where {D,Q,T}
    source isa Number || throw(ArgumentError(
        "this ScalarField was built with a uniform source, so set_source! takes a number. " *
        "To use a source per node, pass `source` as an array or a function when building the ScalarField"))
    return _host_source(T, source, Array{UInt8,D}(undef, ntuple(_ -> 0, Val(D))))
end

function _new_source(field::ScalarField{D,Q,T}, ns::NodeSource, source, label = Tuple) where {D,Q,T}
    if source isa typeof(ns.S)
        size(source) == size(ns.S) || throw(ArgumentError(
            "the source array must have the size $(size(ns.S)) of the lattice, got $(size(source))"))
        return source
    end
    flags = Array(field.flags)
    if source isa Number
        source isa Real && isfinite(T(source)) || throw(ArgumentError(
            "the source must be a real number, finite in precision $T: got $source"))
        return fill(T(source), size(flags))
    end
    return _host_source(T, source, flags, label).S
end

function _commit_source!(field::ScalarField, new::UniformSource)
    field.source_pending || (field.last_source = field.source)
    field.source = new
    field.source_pending = true
    return nothing
end

function _commit_source!(field::ScalarField, new::AbstractArray)
    if field.source_pending
        copyto!(field.source.S, new)
    else
        ## Write into the buffer not in use, then swap, so that a failed copy leaves the last source intact
        copyto!(field.last_source.S, new)
        field.source, field.last_source = field.last_source, field.source
        field.source_pending = true
    end
    return nothing
end

# ---- changing the scalar (operator splitting) ----

"""
    set_scalar!(field::ScalarField, φ)

Set the scalar to `φ` on every node where it is solved (non-solid and conducting solid nodes): `w_q (φ - φ_old)` (with a heat
capacity per node `w_q C₀ (φ - φ_old)`, and the rest of `C (φ - φ_old)` on the population at rest) is added to the distributions of each
node, so the nonequilibrium part (the diffusive flux) is kept. `φ` is a number, an array of the shape of
the lattice, or a function of the indices (called on non-solid nodes). An array of the field's own type
(`similar(field.φ)`, also a plain `Array` of precision `T` on the CPU) is used as it is, on the device and
without checking that it is finite; other inputs are checked and converted (with `advect_deviation`,
the deviation `φ - φ₀` of an input on the host is taken in double precision before rounding).

Meant for operator splitting: advance the reactions between several fields on their own, then put the
result back. For `A + B → C` with rate `k`:
```julia
for n in 1:nsteps
    foreach(step!, (A, B, C))
    a, b, c = scalar(A), scalar(B), scalar(C)
    r = k .* a .* b                     ## explicit Euler over one time step
    set_scalar!(A, a .- r); set_scalar!(B, b .- r); set_scalar!(C, c .+ r)
end
```
The increment enters the symmetric part only (no advective flux for the step it is added), which is first
order in the time step for the reaction; Strang splitting (half a reaction step before and after the
transport) or a source with [`set_source!`](@ref) are more accurate.
"""
function set_scalar!(field::ScalarField, φ)
    _commit_scalar!(field, _scalar_target(field, φ)...)
    return field
end

# The values to set, on the backend, and what the kernel subtracts from them. Writes nothing
function _scalar_target(field::ScalarField{D,Q,T}, φ) where {D,Q,T}
    sz = size(field.flags)
    ## With `advect_deviation`, the deviation of an input on the host is taken in double precision from the
    ## reference as stored, as at construction (`_scalar_distribution`); the kernel then subtracts zero
    φ₀ = field.reference
    target = if φ isa typeof(field.φ)
        size(φ) == sz || throw(ArgumentError("φ must have the size $sz of the lattice, got $(size(φ))"))
        φ
    elseif field.advect_deviation
        flags = Array(field.flags)
        r = Float64(field.reference)
        h = if φ isa Number
            fill(T(Float64(φ) - r), sz)
        elseif φ isa AbstractArray
            size(φ) == sz || throw(ArgumentError("φ must have the size $sz of the lattice, got $(size(φ))"))
            a = Array(φ)
            T[T(Float64(a[I]) - r) for I in CartesianIndices(sz)]
        else
            T[flags[I] == SOLID ? zero(T) : T(Float64(φ(Tuple(I)...)) - r) for I in CartesianIndices(sz)]
        end
        all(isfinite, h) || throw(ArgumentError("φ must be finite in precision $T"))
        φ₀ = zero(T)
        _to_device(field.backend, h)
    else
        h = if φ isa Number
            fill(T(φ), sz)
        elseif φ isa AbstractArray
            size(φ) == sz || throw(ArgumentError("φ must have the size $sz of the lattice, got $(size(φ))"))
            Array{T}(Array(φ))
        else
            flags = Array(field.flags)
            T[flags[I] == SOLID ? field.reference : T(φ(Tuple(I)...)) for I in CartesianIndices(sz)]
        end
        all(isfinite, h) || throw(ArgumentError("φ must be finite in precision $T"))
        _to_device(field.backend, h)
    end
    return target, φ₀
end

function _commit_scalar!(field::ScalarField{D,Q,T}, target, φ₀::T) where {D,Q,T}
    src = field.source === nothing ? UniformSource{T}(zero(T)) : _macroscopic_source(field)
    field.capacity === nothing || return _capacity_commit!(field, field.capacity, target, φ₀, src)
    scalar_set_kernel!(field.backend)(field.g, field.flags, target, φ₀, src, field.lattice;
                                      ndrange = size(field.flags))
    KA.synchronize(field.backend)
    return nothing
end

@inline function scalar_set!(g, flags, φ, φ₀::T, src, lat::AbstractLattice{D,Q},
                             I::CartesianIndex{D}) where {D,Q,T}
    w = weights(lat, T)
    gl = ntuple(@inline(q -> @inbounds(g[I, q])), Val(Q))
    δ = (@inbounds(φ[I]) - φ₀) - (tuplesum(gl) - source_at(src, I) / 2)
    @inbounds(flags[I]) != SOLID && store!(g, I, ntuple(@inline(q -> gl[q] + w[q] * δ), Val(Q)))
    return nothing
end

@kernel inbounds = true function scalar_set_kernel!(g, @Const(flags), @Const(φ), φ₀, src, lat)
    I = @index(Global, Cartesian)
    scalar_set!(g, flags, φ, φ₀, src, lat, I)
end

# ---- changing the boundary conditions ----

function _boundary_spec_of(field::ScalarField)
    field.boundary_spec === nothing && throw(ArgumentError(
        "this ScalarField was built without boundary conditions; pass at least one of wall_value, " *
        "wall_flux, inflow, outflow when building it (a function returning nothing everywhere is enough)"))
    return field.boundary_spec
end

# Rebuild the boundary arrays from `spec` (checked first; a failure leaves the field unchanged) and copy them. The
# `_with_…` functions below return the changed conditions and the solid flags they had to copy to the host
_set_boundary!(field::ScalarField, (spec, flags)) = _commit_boundary!(field, spec, _new_boundary(field, spec, flags)...)
_new_boundary(field::ScalarField{D,Q,T}, spec::ScalarBoundarySpec{D}, flags::Array{UInt8,D}) where {D,Q,T} =
    _boundary_nodes(T, field.lattice, flags, spec, field.reference, _reference_capacity(field.capacity))
function _commit_boundary!(field::ScalarField{D}, spec::ScalarBoundarySpec{D}, kind, value) where {D}
    copyto!(field.boundary.kind, kind)
    copyto!(field.boundary.value, value)
    ## The next step reads the wall terms from the solid nodes of `g`
    _write_wall_terms!(field.g, field.boundary, field.lattice, field.backend)
    for (dst, src) in ((field.boundary_spec.wall_value, spec.wall_value),
                       (field.boundary_spec.wall_flux, spec.wall_flux),
                       (field.boundary_spec.inflow, spec.inflow))
        copyto!(dst, src)
    end
    return field
end

"""
    set_wall_value!(field::ScalarField, wall_value)

Replace the fixed values of the walls. `wall_value` is given as in the constructor (a function of the
indices, an array or a number) and is evaluated on every solid node: a number makes the node a wall of
that value (also if it had a flux), `nothing` takes the fixed value away (the node keeps its flux if it has one, otherwise it becomes
a zero-flux wall). The field must have been built with boundary conditions.

```julia
for n in 1:nsteps
    set_wall_value!(field, (i, j) -> j == 1 ? 1 + 0.1 * sin(ω * n) : nothing)
    step!(field)
end
```
The boundary arrays are rebuilt on the host and copied, so on a GPU every call transfers them.
"""
set_wall_value!(field::ScalarField, wall_value) = _set_boundary!(field, _with_wall_value(field, wall_value))

function _with_wall_value(field::ScalarField, wall_value, label = Tuple)
    old = _boundary_spec_of(field)
    flags = Array(field.flags)
    _check_boundary_size("wall_value", wall_value, size(flags))
    wv, wf = copy(old.wall_value), copy(old.wall_flux)
    for I in CartesianIndices(flags)
        flags[I] == CONDUCTING && _refuse_wall_condition("wall_value", wall_value, I, label)
        flags[I] == SOLID || continue
        v = _boundary_at("wall_value", wall_value, I, label)
        wv[I] = v
        isnan(v) || (wf[I] = NaN)
    end
    return ScalarBoundarySpec(wv, wf, old.inflow, old.outflow, old.normal), flags
end

"""
    set_wall_flux!(field::ScalarField, wall_flux)

Replace the fluxes through the walls. `wall_flux` is given as in the constructor (a function of the
indices, an array or a number) and is evaluated on every solid node: a number makes the node a wall with that flux into the fluid
(also if it had a fixed value), `nothing` takes the flux away (the node keeps its fixed value if it has
one, otherwise it becomes a zero-flux wall). The field must have been built with boundary conditions.
The boundary arrays are rebuilt on the host and copied, so on a GPU every call transfers them.
"""
set_wall_flux!(field::ScalarField, wall_flux) = _set_boundary!(field, _with_wall_flux(field, wall_flux))

function _with_wall_flux(field::ScalarField, wall_flux, label = Tuple)
    old = _boundary_spec_of(field)
    flags = Array(field.flags)
    _check_boundary_size("wall_flux", wall_flux, size(flags))
    wv, wf = copy(old.wall_value), copy(old.wall_flux)
    for I in CartesianIndices(flags)
        flags[I] == CONDUCTING && _refuse_wall_condition("wall_flux", wall_flux, I, label)
        flags[I] == SOLID || continue
        v = _boundary_at("wall_flux", wall_flux, I, label)
        wf[I] = v
        isnan(v) || (wv[I] = NaN)
    end
    return ScalarBoundarySpec(wv, wf, old.inflow, old.outflow, old.normal), flags
end

"""
    set_inflow!(field::ScalarField, inflow)

Replace the values carried in at the inflow nodes. `inflow` is a function of the indices, an array or a
number, evaluated on every inflow node of the field, and must give a number there. The set of inflow and outflow nodes is
fixed when the field is built.
"""
set_inflow!(field::ScalarField, inflow) = _set_boundary!(field, _with_inflow(field, inflow))

function _with_inflow(field::ScalarField, inflow, label = Tuple)
    old = _boundary_spec_of(field)
    flags = Array(field.flags)
    _check_boundary_size("inflow", inflow, size(flags))
    fin = copy(old.inflow)
    for I in CartesianIndices(flags)
        isnan(old.inflow[I]) && continue
        v = _boundary_at("inflow", inflow, I, label)
        isnan(v) && throw(ArgumentError(
            "inflow must return a number on every inflow node: got nothing at node $(label(I))"))
        fin[I] = v
    end
    return ScalarBoundarySpec(old.wall_value, old.wall_flux, fin, old.outflow, old.normal), flags
end

"""
    boundary_flux(field::ScalarField)

The amount of the scalar entering each node through its boundary links during the next step, as an
`Array` on the host of the shape of the lattice (zero away from the boundaries). It is computed from the
current post-collision distributions: per link, the distribution that enters minus the one that leaves.
Fixed-value walls and inflow nodes give `2 w_q φ_b - 2 g*_q̄`, flux walls `2 w_q j / c_s²`, outflow nodes
`g*_q - g*_q̄`, and zero-flux walls nothing; links through interpolated walls (`shape`) give the amounts of their own
formulas, read from where the step finds them. Positive values flow into the fluid.

Over the next step the sum of `φ` over the non-solid nodes changes by exactly `sum(boundary_flux(field))`
plus the source, `(S_last + S_next) / 2` summed over the non-solid nodes (with conducting solids or a `capacity`: the sum of
`C φ` over all nodes where `φ` is solved; links between fluid and conducting solids are not boundaries) (`S_last` the source of the last
step, `S_next` the one for the next step; they differ after [`set_source!`](@ref)). Sum over a part of the boundary (e.g. the nodes next to one wall) for the flux through
it; a node touching two kinds of boundary (a corner) counts both.
"""
function boundary_flux(field::ScalarField{D,Q,T}) where {D,Q,T}
    flux = zeros(T, size(field.flags))
    field.boundary === nothing && return flux
    _each_boundary_link((I, J, q, amount, area) -> (flux[I] += amount), field)
    return flux
end

# Call `f(I, J, q, amount, area)` for every boundary link of the field, on the host: the direction `q` enters the
# non-solid node `I` from the solid node `J`, or from outside of the open node `I` (then `J === nothing`). `amount` is what the next
# step brings in through the link (what enters minus what leaves), `area` the part of the boundary it stands
# for: `(2 w_q / c_s²) |c_q·n|` on interpolated walls, otherwise 1 on links along an axis and 0 on diagonal ones.
# Only the nodes `I` in `owned` are visited (all of them by default; the nodes of the rank in a distributed run).
# The only place with the formulas of the links outside of the step (`scalar_pull`, `bc_wall_terms`); the
# amounts of interpolated walls are read from where the step finds them.
function _each_boundary_link(f::F, field::ScalarField{D,Q,T}, owned = CartesianIndices(field.flags)) where {F,D,Q,T}
    sz = size(field.flags)
    links = field.wall_links
    if links !== nothing
        _update_wall_links!(field)
        KA.synchronize(field.backend)
    end
    area = _link_areas(field, links)
    bc = field.boundary
    g, flags = Array(field.g), Array(field.flags)
    kind = bc === nothing ? fill(BC_NONE, sz) : Array(bc.kind)
    value = bc === nothing ? zeros(T, sz) : Array(bc.value)
    _each_boundary_link(f, g, flags, kind, value, area, field.lattice, owned)
    return nothing
end

function _each_boundary_link(f::F, g::Array{T}, flags::Array{UInt8,D}, kind, value, area,
                             lat::AbstractLattice{D,Q}, owned) where {F,T,D,Q}
    sz = size(flags)
    c, w, k = velocities(lat), weights(lat, T), inv_cs2(lat, T)
    L = LinearIndices(sz)
    for I in owned
        flags[I] == SOLID && continue
        tI = kind[I]
        for q in 2:Q
            J = upstream(I, c[q], sz)
            back = g[I, opposite(q)]
            halfway_area = Float64(sum(abs, c[q]) == 1)
            if bc_inward(c[q], tI) > 0
                f(I, nothing, q, bc_code(tI) == BC_INFLOW ? 2 * w[q] * value[I] - 2 * back : g[I, q] - back, halfway_area)
            elseif flags[J] == SOLID
                a = area === nothing ? nothing : get(area, (L[I], q), nothing)
                tJ = kind[J]
                amount = if a !== nothing
                    tJ == BC_VALUE ? g[J, q] - 2 * back : g[J, q]
                else
                    tJ == BC_VALUE ? 2 * w[q] * value[J] - 2 * back : tJ == BC_WALL ? 2 * w[q] * k * value[J] : zero(T)
                end
                f(I, J, q, amount, something(a, halfway_area))
            end
        end
    end
    return nothing
end

# The area of each interpolated link, `(node, direction) => area`
_link_areas(field::ScalarField, ::Nothing) = nothing
function _link_areas(field::ScalarField, l::ScalarWallLinks)
    k = inv_cs2(field.lattice, Float64)
    w = weights(field.lattice, Float64)
    return Dict((Int(I), Int(q)) => 2 * w[q] * k * Float64(p)
                for (I, q, p) in zip(Array(l.node), Array(l.direction), Array(l.projection)))
end
