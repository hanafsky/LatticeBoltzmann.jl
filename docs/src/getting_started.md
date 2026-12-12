# Getting started

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/hanafsky/LatticeBoltzmann.jl")
```

## A first simulation: Poiseuille flow

A body force drives the flow between two parallel plates. The top and bottom rows of
nodes are solid; the walls sit halfway between a solid node and its fluid neighbour.
The domain is periodic in `x`.

```@example poiseuille
using LatticeBoltzmann

nx, ny = 4, 19
wall(i, j) = j == 1 || j == ny        # the first and last rows are solid nodes

sim = Simulation(D2Q9(), (nx, ny);
                 collision = TRT(ν = 0.1),
                 force = (1e-5, 0),   # uniform body force
                 solid = wall)

step!(sim, 10_000)

u = velocity(sim)   # Array of size (nx, ny, 2)
ρ = density(sim)    # Array of size (nx, ny)
size(u)
```

The channel width is `H = ny - 2` lattice units, so the analytical centreline velocity
is `F H^2 / (8 ν)`:

```@example poiseuille
H = ny - 2
(simulated = maximum(u[:, :, 1]), analytical = 1e-5 * H^2 / (8 * 0.1))
```

## Common keyword arguments

- `T = Float64` sets the precision of the distributions (the default is `Float32`).
- `backend = MetalBackend()` (or another KernelAbstractions backend) runs on a GPU;
  see [GPU backends](@ref).
- `streaming = EsotericPull()` halves the memory used by the distributions.
- `wall_velocity` takes a function of the node indices that returns a velocity tuple,
  for moving walls.

See the docstring of [`Simulation`](@ref) for the full list.
