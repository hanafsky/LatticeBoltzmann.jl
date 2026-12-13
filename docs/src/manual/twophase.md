```@meta
CurrentModule = LatticeBoltzmann
```

# Two-phase flow

Two-phase flow builds on two lighter pieces. A [`ScalarField`](@ref) carries a
temperature or a concentration on its own distributions (D2Q5 or D3Q7), driven one way
by the velocity of the flow. A [`PhaseField`](@ref) moves an interface with the
conservative Allen–Cahn equation. [`TwoPhase`](@ref) couples the phase field with a
pressure- and velocity-based flow solver, with surface tension, gravity and density
ratios up to 1000.

!!! warning "Experimental"
    `TwoPhase` supports only the two-array streaming, periodic edges and halfway
    bounce-back walls with neutral wetting. Moving interfaces in 3D have not been
    validated. With the default settings the result does not depend on the reference
    pressure, but the bulk viscosity added when the densities differ makes fast flows at
    low viscosity diverge more easily; see the docstring of `TwoPhase`.

## Buoyancy (Boussinesq approximation)

A temperature carried by a [`ScalarField`](@ref) drives the flow back through a per-node
force: build the `Simulation` with an array for `force` and refresh it every step with
[`set_force!`](@ref). With `ρ₀ = 1`, the buoyancy is `F_y = g β (T - T_m)`.

```julia
F = zeros(Float32, size(sim)..., 2)
for n in 1:nsteps
    F[:, :, 2] .= gβ .* (scalar(field) .- Tm)
    set_force!(sim, F)
    step!(sim)
    step!(field, sim)
end
```

On a GPU, compute `F` from `macroscopic!(field).φ` in a device array (`similar(sim.u)`), so
that nothing goes through the host. The differentially heated cavity of de Vahl Davis is
reproduced in `scripts/30_boussinesq_cavity.jl` in the repository. The hot and cold walls are
`wall_value` boundaries of the `ScalarField` (see below; `scripts/34_boussinesq_wall_value.jl`
checks that they give bitwise the same fields as the distributions edited by hand in that
script).

## Boundary conditions and sources of a scalar

Without boundary keywords, the solid nodes of a [`ScalarField`](@ref) are impermeable walls
(halfway bounce-back, zero flux) and the edges of the box are periodic. Each solid node can
instead carry a condition for the wall between it and its fluid neighbours, given as a
function of the node indices (returning `nothing` for nodes without it) or as an array:

```julia
N = 34
wall(i, j) = j == 1 || j == N
field = ScalarField(D2Q5(), (64, N); κ = 0.05, solid = wall, initial = 0.5,
                    wall_value = (i, j) -> j == 1 ? 1.0 : nothing,   # fixed value (Dirichlet)
                    wall_flux = (i, j) -> j == N ? 1e-4 : nothing)   # flux into the fluid (Neumann)
step!(field, 1000)
```

- `wall_value`: anti-bounce-back, which fixes the value on the wall halfway between the
  solid node and the fluid node, second-order accurate.
- `wall_flux`: the flux entering the fluid through the wall (per unit wall area, positive
  into the fluid; zero is the default impermeable wall). Exact on flat walls along the axes.
- `inflow` and `outflow` are conditions of open fluid nodes on the edges of the box, the
  scalar's counterpart of the fluid's `velocity_bc` and `density_bc`: `inflow` fixes the
  value half a spacing outside the node (anti-bounce-back), `outflow = (i, j) -> i == nx`
  lets the scalar leave with zero gradient. The links from outside are those along the
  inward normal, found from the neighbouring nodes as for the fluid.

`set_wall_value!`, `set_wall_flux!` and `set_inflow!` change the values between steps (for
a field built with boundary conditions); `boundary_flux(field)` returns, per fluid node, the
amount entering through the boundaries in the next step, which closes the mass balance of a
channel. The walls are halfway walls even next to a curved `shape` of the flow, so that the
zero-flux walls conserve the total amount exactly.

A source term `S` (amount per unit volume and time) enters with second-order accuracy:
`source` takes a number, an array of the shape of the lattice or a function of the indices,
and [`set_source!`](@ref) replaces it between steps, like `set_force!` for the flow. A
reaction that depends on the scalar itself, or one between several fields, can be advanced
by operator splitting:

```julia
k = 1e-3
A, B, C = (ScalarField(D2Q5(), (64, 64); κ = 0.05, initial) for initial in (1.0, 0.5, 0.0))
for n in 1:1000
    step!(A); step!(B); step!(C)
    ## A + B -> C at the rate k a b, integrated exactly over one step (a - b does not change)
    a, b, c = scalar(A), scalar(B), scalar(C)
    d = a .- b
    anew = @. ifelse(abs(d) < 1e-12, a / (1 + k * a), d * a / (a - b * exp(-k * d)))
    r = a .- anew
    set_scalar!(A, anew); set_scalar!(B, b .- r); set_scalar!(C, c .+ r)
end
```

`set_scalar!(field, φ)` overwrites the scalar and keeps the non-equilibrium part of the
distributions. Use D2Q5 or D3Q7 for fields with `wall_value`, `inflow` or `outflow` in a
shear flow: D2Q9 shows errors of about 1% at the corners of an outflow. Validation:
`scripts/32_scalar_boundaries.jl` (linear and exponential profiles, constant flux, mass
balance of a channel) and `scripts/33_scalar_source.jl` (first-order reaction, time-varying
source, A + B → C).

## Advection–diffusion of a scalar

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["scalar.jl"]
Private = false
```

## Phase field

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["phasefield.jl"]
Private = false
```

## Coupled phase field and flow

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["twophase.jl"]
Private = false
```
