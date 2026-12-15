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
Pages = ["simulation.jl", "kernels.jl", "esoteric.jl"]
Private = false
```

## Poisson equation

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["poisson.jl"]
Private = false
```

## Electrokinetics

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["electrokinetics.jl"]
Private = false
```

## Output

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["vtk.jl"]
Private = false
```

## Plots and derived fields

The plotting functions are defined by the Makie extension; see [Visualization](@ref).

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["visualization.jl"]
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
