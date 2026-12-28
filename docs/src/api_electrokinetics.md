```@meta
CurrentModule = LatticeBoltzmann
```

# API reference: Poisson equation and electrokinetics

The index of all docstrings is in the [API reference](@ref).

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

## Electrode reactions

[`ButlerVolmerElectrode`](@ref), [`react!`](@ref), [`set_overpotential!`](@ref) and
[`electrode_current`](@ref) are documented on the manual page, under
[Electrode reactions (Butler–Volmer)](@ref electrode-reactions).
