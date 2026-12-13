```@meta
CurrentModule = LatticeBoltzmann
```

# Lattices and collision operators

A simulation is defined by a velocity set (the lattice) and a collision operator.
The flow uses D2Q9, D3Q19 or D3Q27. Scalars default to D2Q5 or D3Q7, and the phase
field to D2Q9 or D3Q19.
The collision operator is passed with the `collision` keyword of [`Simulation`](@ref).

The available operators are BGK, TRT, regularized and recursive regularized BGK,
central-moment (cascaded) and cumulant. The central-moment and cumulant operators work
on D2Q9 and D3Q27 and stay stable at low viscosity where BGK diverges.
`Smagorinsky(op)` and `WALE(op)` wrap any of these operators with an eddy viscosity.
[`LearnedCumulant`](@ref) is a cumulant operator whose higher-order relaxation rates come
from a small trained network (see [Learned closures](@ref)).

## Lattices

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["lattices.jl"]
Private = false
```

## Collision operators

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["collision.jl", "moments.jl", "cumulant.jl"]
Private = false
```

## Turbulence models

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["turbulence.jl"]
Private = false
```
