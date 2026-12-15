```@meta
CurrentModule = LatticeBoltzmann
```

# LatticeBoltzmann.jl

LatticeBoltzmann.jl is a lattice Boltzmann solver for fluid flow written in Julia.
The same [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl)
kernels run in two and three dimensions, on the CPU and on GPUs.

!!! warning "Work in progress"
    Version 0.2 is a complete rewrite and this documentation is a skeleton. The API may
    still change between 0.x releases. The legacy implementation is kept at the git tag
    `v0.1.0`.

## Features

- Lattices D2Q9, D3Q19 and D3Q27 for the flow, D2Q5 and D3Q7 for scalars
- Collision operators: BGK, TRT, regularized and recursive regularized BGK,
  central-moment and cumulant, with Smagorinsky and WALE eddy-viscosity models
- Walls by halfway bounce-back, curved walls by interpolated bounce-back,
  velocity inlets, pressure outlets and sponge layers
- Geometry from signed distance functions, STL files and CAD exports
- Advection–diffusion of scalars, a conservative phase field and two-phase flow
  (experimental)
- Discrete adjoint gradients, topology optimization and shape optimization
- Domain decomposition with MPI (package extension)
- Output of forces and of ParaView `.vti` / `.pvd` files

## Where to go next

- [Getting started](@ref) runs a first simulation.
- The Tutorials go through complete cases:
  [a geometry made with build123d](@ref "From build123d to a flow simulation"),
  [a branching pipe with an inclined inlet, a pulsating inflow and the forces on the junction](@ref "A branching pipe: pulsating inflow and forces on the junction"),
  [the flow past a cylinder in a channel](@ref "Cylinder in a channel"),
  [three-dimensional flow on a GPU](@ref "Three dimensions and GPUs"), and
  [what to check when a complex geometry gives trouble](@ref "Complex geometries: troubleshooting").
- The Manual explains each part of the package, how to
  [choose a collision operator](@ref "Choosing a collision operator"), and what to do when a
  run diverges or a geometry does not load ([Troubleshooting](@ref)).
- The [API reference](@ref) lists the docstrings that are not covered in the Manual,
  and [Internals](@ref) the docstrings of names that are not exported.

The validation runs live in the `scripts/` folder of the repository, and their outputs
(in Japanese) in `notebooks/`.
