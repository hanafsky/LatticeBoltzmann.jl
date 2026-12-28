```@meta
CurrentModule = LatticeBoltzmann
```

# LatticeBoltzmann.jl

LatticeBoltzmann.jl is a lattice Boltzmann solver for fluid flow written in Julia.
The same [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl)
kernels run in two and three dimensions, on the CPU and on GPUs.

```@raw html
<figure style="margin: 1em 0;">
  <img src="assets/gallery/wake.webp" style="width: 100%;"
       alt="Vorticity behind a circular cylinder at Re = 100">
  <figcaption>Vortex shedding behind a cylinder (D2Q9, Re = 100, TRT).</figcaption>
</figure>
<div style="display: flex; gap: 0.5em; flex-wrap: wrap;">
  <figure style="flex: 1 1 30%; margin: 0;">
    <img src="assets/gallery/tgv.jpg" style="width: 100%;" alt="Taylor–Green vortex">
    <figcaption>Taylor–Green vortex (D3Q27, Re = 1600, 96³ on Metal)</figcaption>
  </figure>
  <figure style="flex: 1 1 30%; margin: 0;">
    <img src="assets/gallery/drop.jpg" style="width: 100%;" alt="Two merging droplets">
    <figcaption>Two droplets merging by surface tension (TwoPhase, D3Q19, 96³)</figcaption>
  </figure>
  <figure style="flex: 1 1 30%; margin: 0;">
    <img src="assets/gallery/topology.jpg" style="width: 100%;" alt="Topology optimization of a double pipe">
    <figcaption>Topology optimization of a double pipe (D2Q9, 90×60)</figcaption>
  </figure>
</div>
```

The fields were computed with this package and rendered with the scripts in the
[`demo/`](https://github.com/hanafsky/LatticeBoltzmann.jl/tree/main/demo) folder of the repository.

!!! note "Version 0.x and maintenance status"
    Version 0.2 was a complete rewrite; the legacy implementation is kept at the git tag
    `v0.1.0`. The API may still change between 0.x releases; see the
    [changelog](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/CHANGELOG.md).

    The package is feature-complete for its stated scope and is in maintenance mode. Bug reports
    and pull requests are welcome on the
    [issue tracker](https://github.com/hanafsky/LatticeBoltzmann.jl/issues); no new large features
    are planned.

## Features

- Lattices D2Q9, D3Q19 and D3Q27 for the flow, D2Q5 and D3Q7 for scalars
- Collision operators: BGK, TRT, regularized and recursive regularized BGK,
  central-moment and cumulant, with Smagorinsky and WALE eddy-viscosity models
- Walls by halfway bounce-back, curved walls by interpolated bounce-back,
  velocity inlets, pressure outlets, inclined and partial velocity openings and sponge
  layers; outflow treatments for low relaxation times; open-boundary values and body
  forces that change between steps
- Geometry from signed distance functions, STL files and CAD exports
- Advection–diffusion of scalars, a conservative phase field and two-phase flow
  with a contact angle on flat walls (experimental)
- Heat transfer: natural, forced and mixed convection with Boussinesq buoyancy, thermal boundary
  conditions on named regions, wall heat fluxes and Nusselt numbers, and conduction inside solid
  parts coupled with the flow (conjugate heat transfer)
- A Poisson solver and Nernst–Planck–Poisson coupling with Butler–Volmer electrode
  reactions (electrokinetics)
- Conversion between physical and lattice units, with a Unitful.jl extension
- Discrete adjoint gradients, topology optimization and shape optimization
- 16-bit storage of the distributions, faster on GPUs
- Domain decomposition with MPI (package extension), also across several GPUs
- Output of forces and of ParaView `.vti` / `.pvd` files, with scalar fields and temperatures

## Where to go next

- [Getting started](@ref) runs a first simulation.
- The Tutorials go through complete cases:
  [a geometry made with build123d](@ref "From build123d to a flow simulation"),
  [cooling a heated block drawn in build123d](@ref "From build123d to heat transfer: cooling a heated block"),
  [the temperature of a chip under a heat sink](@ref "A heat sink on a chip: conduction and air cooling"),
  [a branching pipe with an inclined inlet, a pulsating inflow and the forces on the junction](@ref "A branching pipe: pulsating inflow and forces on the junction"),
  [an optimized design turned back into a CAD solid](@ref "From an optimized design back to CAD"),
  [the flow past a cylinder in a channel](@ref "Cylinder in a channel"),
  [three-dimensional flow on a GPU](@ref "Three dimensions and GPUs"), the
  [permeability of a porous medium](@ref "Permeability of a porous medium"), and
  [what to check when a complex geometry gives trouble](@ref "Complex geometries: troubleshooting").
- The Manual explains each part of the package, how to
  [choose a collision operator](@ref "Choosing a collision operator"), and what to do when a
  run diverges or a geometry does not load ([Troubleshooting](@ref)). Measured speeds on the
  CPU, Metal and CUDA, and comparisons with OpenFOAM and WaterLily.jl, are collected in [Performance](@ref).
- The [API reference](@ref) lists the docstrings that are not covered in the Manual,
  and [Internals](@ref) the docstrings of names that are not exported.

The validation runs live in the `scripts/` folder of the repository, and their outputs
(in Japanese) in `notebooks/`.
