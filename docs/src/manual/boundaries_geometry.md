```@meta
CurrentModule = LatticeBoltzmann
```

# Boundaries and geometry

The edges of the domain are periodic unless something else is set. Walls are made of
solid nodes with halfway bounce-back, and a wall can move. Curved walls are placed at
their true position by interpolated bounce-back, using a signed distance function or a
triangle mesh (STL, or a CAD export from [build123d](https://github.com/gumyr/build123d)).
Open boundaries prescribe a velocity (inlet) or a density (outlet), and a sponge layer
damps waves near an outlet. A porous medium is modelled by a Brinkman drag term.

A density outlet keeps a period-2 oscillation bound to the outlet: the distributions
alternate in sign from node to node along the outlet normal and from step to step, the
amplitude is set by the start-up transient and hardly decays (`1 - |λ|` is about 1e-10 to
1e-3 per step, depending on `U/ν` at the outlet). The one-step change of a steady
run therefore never drops to round-off, and a large amplitude (starting from rest) shifts
the mean flow near the outlet. [`steady_state!`](@ref) removes it by averaging two
consecutive steps (`TwoGrid` only); when stepping by hand, average two consecutive states
taken with [`distribution`](@ref) and put back with [`set_distribution!`](@ref) (with
`EsotericPull` the raw arrays of odd and even steps have different layouts), or start from
the inflow profile to keep the amplitude small (issue #79, `scripts/43_steady_open_boundary.jl`).

## Grid

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["geometry/grid.jl"]
Private = false
```

## Shapes from signed distance functions

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["geometry/sdf.jl", "geometry/links.jl"]
Private = false
```

## Triangle meshes (STL)

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["geometry/stl.jl"]
Private = false
```

## CAD geometry

The exchange format written by `python/lbm_export.py` is specified in `docs/geom_json.md`
in the repository.

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["geometry/cad.jl", "geometry/wall_links.jl"]
Private = false
```

## Body forces

The keyword `force` of [`Simulation`](@ref) sets a body force density. A tuple such as
`force = (1e-5, 0)` is the same on every node. An array of shape `(dims..., D)`, or a
function of the node indices that returns a tuple, gives a force that varies from node to
node, for example buoyancy or an electric force. Both enter through Guo's forcing term, and
`velocity(sim)` includes the half-step shift `F/(2ρ)` with the force of each node (as for the
uniform force, `ρu = Σ c f + F/2`).

```julia
L = 64
k = 2π / L
sim = Simulation(D2Q9(), (4, L); collision = TRT(ν = 0.1), T = Float64,
                 force = (i, j) -> (1e-6 * sin(k * (j - 1)), 0.0))   # Kolmogorov forcing
step!(sim, 30_000)
```

[`set_force!`](@ref) replaces the force between steps. Whether the force is uniform or per
node is fixed when the `Simulation` is built: pass an array or a function (for example
`zeros(dims..., D)`) to `force` if the force will vary in space later. On a GPU, an array of
the simulation's own array type (such as `similar(sim.u)`) is copied on the device without
going through the host. A per-node force keeps two arrays of `D` numbers per node, so that
`velocity(sim)` still refers to the force of the last step until the next `step!`.

A per-node force works with every collision operator, the turbulence models, both streaming
schemes, moving and interpolated walls, sponge layers, porosity and `DistributedSimulation`
(where the array or function uses global indices). Two combinations throw an
`ArgumentError`: open boundaries, at construction (the open-boundary reconstruction does not
include a force), and the adjoint (`adjoint_gradient` and related functions), when it is
called.

A linear friction `-γ ρ u`, uniform or per node, is the Brinkman drag described under
[Porous media (Brinkman)](@ref) (`brinkman = γ`, with `0 ≤ γ < 2`) and can be combined with a per-node force.

## Sponge layers

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["sponge.jl"]
Private = false
```

## Porous media (Brinkman)

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["porosity.jl"]
Private = false
```
