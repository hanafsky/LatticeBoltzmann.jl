```@meta
CurrentModule = LatticeBoltzmann
```

# Complex geometries: troubleshooting

Real geometries bring thin features, many walls, open boundaries in awkward places and
flows that are faster than in textbook cases. This page collects what to check, in roughly
the order it usually matters. The numbers come from the validation runs in the `scripts/`
and `notebooks/` folders of the repository. Problems that are not specific to geometries
(divergence in general, `Float32` or `Float64`, a slow first run, the Julia version, a mesh
that is not watertight) are collected by symptom in [Troubleshooting](@ref), and the choice of
the collision operator in [Choosing a collision operator](@ref).

## Before anything else

1. **Make the problem small.** Reduce the grid, use `T = Float64` on the CPU, and see whether
   the symptom stays.
2. **Write the parameters down in lattice units:** the spacing in nodes per characteristic
   length, the viscosity ``\nu`` and the relaxation time ``\tau = 3\nu + 1/2``, the largest
   speed, and at each open boundary the ratio ``U/\nu``. For the speed:
   `u = velocity(sim); maximum(sqrt.(sum(abs2, u; dims = ndims(u))))`.
3. **Read the warnings printed when the `Simulation` is built.** One of them reports open
   boundaries whose ``U/\nu`` is above their stability limit. It is estimated from the
   initial and boundary velocities, so it does not see the flow speeding up later.

## Resolution

- Count nodes across the **smallest feature that matters for the flow**: a gap, a wire, the
  body whose drag you want. In the tutorials, with interpolated bounce-back, 10 nodes across
  a cylinder gave the drag coefficient within 1.9 % of the reference (2D benchmark) or
  within 0.8 % of a twice finer grid (CAD channel), and 5 nodes were clearly too few
  ([Cylinder in a channel](@ref), [From build123d to a flow simulation](@ref)).
- A feature thinner than the spacing may disappear in the voxelization, or a narrow gap may
  close. Compare `count(issolid(sim))` with the volume you expect, and look at the `solid`
  field written by [`write_vti`](@ref) in ParaView.
- At a fixed Reynolds number a finer grid also helps stability: with more nodes per length,
  ``\nu = U L / Re`` grows and ``\tau`` moves away from 1/2.
- Confirm important results on a second, finer grid. Interpolated bounce-back converges
  roughly with the square of the spacing ([Three dimensions and GPUs](@ref)).

## Voxelization and walls

- Walls given as solid nodes (`solid`) sit halfway between a solid and a fluid node, which
  turns curved and inclined walls into staircases. Pass the geometry as `shape` (a signed
  distance function such as [`Sphere`](@ref), a triangle mesh from `read_stl`, or a CAD
  geometry from [`read_geometry`](@ref)) to place the walls at their true positions by
  interpolated bounce-back. In the 2D-1 benchmark with 10 nodes across the cylinder,
  the staircase gives a drag coefficient of 5.88, interpolated bounce-back 5.69, against
  a reference of 5.58.
- Interpolated bounce-back works only with static walls and `streaming = TwoGrid()`.
  Moving walls use solid nodes and `wall_velocity`.
- A mesh must be watertight to tell inside from outside. Meshes exported with
  `python/lbm_export.py` are checked; for other STL files, check `iswatertight(mesh)` before
  using them.
- With TRT (the recommended operator, magic parameter ``\Lambda = 3/16``) the position of a
  halfway wall does not depend on ``\tau``; with BGK, the regularized operators and the
  cumulant operator it moves slightly with ``\tau`` (less on finer grids).

## Open boundaries

`velocity_bc` (prescribed velocity) and `density_bc` (prescribed density, pressure
``p = (\rho - 1)/3``) take functions of the node indices that return a value on boundary
nodes and `nothing` elsewhere. Placement rules (breaking them raises an `ArgumentError` that
names the node):

- The boundary nodes form a flat layer. Each has exactly one ordinary fluid neighbour along
  the coordinate axes: that is the inward direction. Nothing outside the layer is fluid.
- A node cannot have both a velocity and a density. The functions are not called for
  solid nodes, but excluding the walls explicitly keeps the intent clear, as in
  `i == 1 && !wall(i, j) ? (u, 0.0) : nothing`.
- A body force `force` must be given per node (an array or a function, not a tuple), and the walls
  next to open boundaries must be static.

Open boundaries have a **stability limit** on the ratio of the boundary speed to the
viscosity, ``U/\nu`` (a grid Reynolds number). Above it, a checkerboard mode grows at the
boundary and the run diverges, almost independently of ``\tau``. Measured in a 2D channel
(`notebooks/14_open_boundary_stability.md`):

| Collision operator | density outflow | velocity inflow |
|---|---|---|
| `BGK` | 7–8 | no growth up to 30 |
| `Regularized` | 5–6 | no growth up to 30 |
| `RecursiveRegularized` | 6–7 | no growth up to 30 |
| `TRT` (``\Lambda = 3/16``) | 18–22 | 10–14 |
| `TRT` (``\Lambda = 1/24``) | 8–10 | 14–18 |

The limits of `CentralMoment` and `Cumulant` have not been measured and no warning is
printed for them. `Smagorinsky(op)` and `WALE(op)` warn with the limits of the wrapped
operator `op`; their own limits have not been measured. Nor have the limits in three
dimensions.

When a boundary is above its limit, add a **sponge layer**: a band in front of the boundary
where the viscosity is raised. [`sponge_layer`](@ref)`(n, width, factor)` raises it from 1
to `factor` over the last `width` nodes along an axis:

```julia
nx, ny, ν, U = 200, 42, 0.004, 0.05      # U/ν = 12.5 at the outflow: above the BGK limit
wall(i, j) = j == 1 || j == ny
inflow(i, j) = i == 1 && !wall(i, j) ? (U, 0.0) : nothing
outflow(i, j) = i == nx && !wall(i, j) ? 1.0 : nothing
sim = Simulation(D2Q9(), (nx, ny); collision = BGK(ν = ν), solid = wall,
                 velocity = (i, j) -> (U, 0.0), velocity_bc = inflow, density_bc = outflow,
                 sponge = sponge_layer(nx, 20, 5))   # up to 5 ν over the last 20 nodes
```

Without the `sponge` line, building this simulation prints the warning about the outflow.

Choose `factor` so that ``U/(\nu \cdot \text{factor})`` at the boundary is well below the
limit. With TRT, an inflow above its limit needs a layer there as well; `sponge` also
accepts an array of factors or your own function of the indices. The flow inside the layer
is not physical, so keep the bodies and sections you measure outside it. In the 2D channel
the layer made the simulation 5–10 % slower.

For a density outflow there is another way: `outflow = ExtrapolatedOutflow()` rebuilds the
boundary nodes by non-equilibrium extrapolation from the inner neighbour, and showed no growth
up to ``U/\nu = 45`` with any of the four operators above, without a layer. It changes the
flow next to the boundary by about `1e-3` of the maximum velocity, and is only available with
`streaming = TwoGrid()` (see [Treatment of the outflow](@ref)). It does not change the velocity
inflow: `TRT` above its inflow limit still needs a layer there.

## Stability: τ, Mach number and the collision operator

- **Speed.** Keep the largest velocity in lattice units below about 0.1. The method is weakly
  compressible: the error grows with the square of the speed (halving the inflow speed in
  the cylinder benchmark reduced the change of the result to about a quarter each time). If
  the flow speeds up a lot in a narrowing passage, the maximum there is what counts. To
  lower the speed at a fixed Reynolds number, lower ``U`` and ``\nu`` together; this brings
  ``\tau`` closer to 1/2, so it may need a finer grid.
- **Relaxation time close to 1/2** (low viscosity). `BGK` and `TRT` diverged in a double
  shear layer and in the Taylor–Green vortex at Re = 1600; `Cumulant` (D2Q9 and D3Q27) and
  `RecursiveRegularized` (also D3Q19) are more robust there (`notebooks/11`, `notebooks/15`).
  For flows that the grid cannot resolve, wrap the operator in an eddy-viscosity model,
  `Smagorinsky(op)` or `WALE(op)`. Do not use Smagorinsky for laminar flows: it adds viscosity
  in any shear.
- **Starting transient.** Switching on an inflow in a fluid at rest sends a strong pressure
  wave back and forth between the open boundaries, which can be enough to diverge at low
  viscosity. Start from the inflow velocity (`velocity = ...`) instead.
- **Stopping divergence is not the same as being right.** When a run finally completes, check
  the result against a different operator or a finer grid.

## Checking results

- **Precision**: run the same case with `T = Float64` once; the default is `Float32`.
- **Steady state**: compare the quantity of interest at two times far apart.
- **Conservation**: with an inlet and an outlet, the mass flux through both should agree once
  the transient has left the domain.
- **Forces**: give [`wall_force`](@ref) the solid nodes of the body only, not the channel
  walls; for example `issolid(sim) .& (box around the body)`. For a CAD geometry, export the
  body as a `wall` region of its own and use its name ([`wall_links`](@ref)). Keep the body
  away from the open boundaries.
- **Compressibility**: halve the flow speed (and ``\nu`` with it) and see whether the result
  moves.

## Speed

- Start Julia with threads (`julia -t auto`); the CPU kernels use them.
- [`velocity`](@ref), [`density`](@ref), [`wall_force`](@ref) and [`write_vti`](@ref) copy
  data to the host. Advance many steps with `step!(sim, n)` between calls.
- On a GPU, keep `T = Float32`; see [Three dimensions and GPUs](@ref).
- To compare speeds, `benchmark/mlups.jl` in the repository measures million lattice
  updates per second (MLUPS).
