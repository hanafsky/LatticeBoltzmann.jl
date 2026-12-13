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
reproduced in `scripts/30_boussinesq_cavity.jl` in the repository; `ScalarField` has no
fixed-temperature wall yet, so that script imposes the wall temperatures by editing the
distributions next to the walls.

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
