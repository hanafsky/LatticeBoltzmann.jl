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
