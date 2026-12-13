```@meta
CurrentModule = LatticeBoltzmann
```

# Adjoint and optimization

The discrete adjoint gives the gradient of an objective (kinetic energy, flow rate, the
force on a body, a velocity misfit) with respect to the initial state, the body force,
the viscosity and other parameters. [`adjoint_gradient`](@ref) handles unsteady runs,
with optional checkpointing; [`steady_adjoint`](@ref) handles steady flows;
[`gradient_check`](@ref) compares a gradient with finite differences.
BGK and TRT work with the package alone; the other collision operators need
`using Enzyme` (package extension). The WALE model is not supported by the adjoint.
The force may be uniform or given per node, and [`VelocityMisfit`](@ref) works with
`brinkman` (porous nodes or a uniform linear drag). The weights of a [`LearnedCumulant`](@ref)
are among the parameters, which is how a learned closure is trained (see
[Learned closures](@ref)).

On top of the adjoint, the package provides topology optimization (density filter,
Heaviside projection, Brinkman interpolation and the method of moving asymptotes) and
shape optimization of bodies described by a few parameters.
Steady states are reached with [`steady_state!`](@ref), which also removes the period-2
component that a density outlet leaves (see [Boundaries and geometry](@ref)).

## Adjoint gradients

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["adjoint.jl"]
Private = false
```

## Checkpointing

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["checkpointing.jl"]
Private = false
```

## Topology optimization

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["topology.jl"]
Private = false
```

## Shape optimization

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["shape.jl"]
Private = false
```
