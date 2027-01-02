```@meta
CurrentModule = LatticeBoltzmann
```

# API reference

## Index

```@index
```

## Package

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["LatticeBoltzmann.jl"]
Private = false
```

## Simulation

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["simulation.jl", "outflow.jl", "node_force.jl", "kernels.jl", "esoteric.jl", "storage.jl"]
Private = false
```

## Functions for local grid refinement

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["refinement.jl"]
Private = false
```

## Poisson equation and electrokinetics

See [API reference: Poisson equation and electrokinetics](@ref).

## Heat transfer

[`ThermalFlow`](@ref), its boundary conditions ([`WallTemperature`](@ref), [`WallHeatFlux`](@ref),
[`Insulated`](@ref), [`InletTemperature`](@ref), [`OutletZeroGradient`](@ref)), the [`SolidMaterial`](@ref) of conducting solids and outputs
([`temperature`](@ref), [`mean_temperature`](@ref), [`maximum_temperature`](@ref),
[`minimum_temperature`](@ref), [`heat_flux`](@ref), [`nusselt`](@ref)) are
documented on the manual page [Heat transfer](manual/heat_transfer.md), like the electrode reactions.
For runs with MPI, [`DistributedThermalFlow`](@ref) and [`DistributedScalarField`](@ref) are on the page [MPI](@ref).

## Output

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["vtk.jl"]
Private = false
```

## Fields for plotting

The plotting functions are defined by the package extensions for Makie
([Visualization with Makie](@ref)) and Plots.jl ([Visualization with Plots.jl](@ref)).

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["fields2d.jl", "visualization.jl"]
Private = false
```

## Reference data and coarse-graining

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["reference.jl"]
Private = false
```

## Agent skills

The package ships Agent Skills for AI coding agents. `LatticeBoltzmann.install_skills`
copies them into a project; it is not exported, and its docstring is listed in
[Internals](@ref).
