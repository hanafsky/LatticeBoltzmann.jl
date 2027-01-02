# Local grid refinement

[`RefinedSimulation`](@ref) puts finer grids where they are needed, usually around a body, and keeps the rest of
the domain coarse. Each level halves the spacing and the time step of the level around it.

## Example

Flow past a cylinder at ``Re = 100``. The coarse grid has 10 nodes across the cylinder, the box around it 20:

```julia
using LatticeBoltzmann

D, U = 10, 0.06                       # nodes across the cylinder and inflow velocity, on the coarse grid
dims = (200, 100)
sim = RefinedSimulation(D2Q9(), dims; collision = RecursiveRegularized(ν = U * D / 100),
                        refine = ((41:80, 36:65),),                 # one box: nodes of the coarse grid
                        shape = Sphere((50.0, 50.3), D / 2), grid = Grid(dims),
                        velocity = (i, j) -> (U, 0.0),
                        velocity_bc = (i, j) -> i == 1 ? (U, 0.0) : nothing,
                        density_bc = (i, j) -> i == dims[1] ? 1.0 : nothing,
                        outflow = AbsorbingOutflow())
step!(sim, 5000)                      # steps of the coarse grid; the box takes two in each

F = wall_force(sim, (i, j) -> true)   # force on all solid nodes, in the units of the coarse grid
Cd = 2F[1] / (U^2 * D)
```

Everything is given in the units of the coarsest grid: the viscosity, the force, the shape and the coordinates
that the functions receive. Inside a box the coordinates are fractional: the two fine nodes inside coarse node
`i` are at `i - 1/4` and `i + 1/4`. Conditions such as `i == 1` therefore only hold on the coarse grid, which is where the
open boundaries are. For solid nodes inside a box, give ranges that end at the sides of the cells: `9.5 < i < 12.5` for the
nodes 10 to 12. (`10 <= i <= 12` would be a body of 2 cells instead of 3, and `i in 10:12` holds at no fine node, which is an error.)

More levels are more boxes, each inside the previous one and also given in nodes of the coarsest grid:
`refine = ((41:80, 36:65), (44:60, 42:59))`.

## Results

Each level has its own arrays. Use [`node_coordinates`](@ref) and [`active_nodes`](@ref) to put them together:

```julia
for l in 0:1
    x, y = node_coordinates(sim, l)   # in nodes of the coarse grid
    u = velocity(sim, l)              # also density(sim, l) and issolid(sim, l)
    use = active_nodes(sim, l)        # false at ghost nodes and at nodes covered by a finer level
    println("level ", l, ": largest speed ", maximum(hypot(u[I, 1], u[I, 2]) for I in findall(use)))
end
```

The values at the other nodes are not part of the solution. `write_vti(file, sim.levels[l + 1])` writes one level, including those
nodes and in the coordinates of its own array.

## Where to put the boxes

- A box needs about 3 coarse nodes between its sides and the body, and must stay 3 nodes away from walls, open boundaries and the sides
  of the box around it. Otherwise the constructor throws an `ArgumentError`. Along an axis a box may also cover the full length.
- A wider box is not automatically better. For the cylinder below, a box that also covered the wake gave the same
  forces as one that ended 2 diameters behind the cylinder, and took about twice as long.
- Compare two sizes of the box, as you would compare two grids.

## What it gains

Time per step of the coarse grid, against a uniform grid as fine as the finest level. Apple M2, nothing else running, median of 3 to 5
runs (`scripts/90_grid_refinement.jl` and `scripts/92_refined_sphere.jl`):

| Case | Grid | Uniform fine | Refined | Faster |
|---|---|---|---|---|
| Cylinder in a channel, ``Re = 100`` (2D-2), CPU | D = 20, 1 box to 40 | 2.48 ms | 0.58 ms | 4.3 times |
| Sphere, ``Re = 100``, CPU | D = 8, 1 box to 16 | 47.8 ms | 10.5 ms | 4.6 times |
| same, Metal | D = 8, 1 box to 16 | 12.2 ms | 5.2 ms | 2.4 times |
| same, Metal | D = 8, 2 boxes to 32 | 160 ms | 14.3 ms | 11 times |

The CPU rows are `Float64` on 4 threads, the Metal rows `Float32`. The forces, for the cylinder with one box:

| | Uniform fine | Refined | Uniform coarse |
|---|---|---|---|
| Cylinder, largest lift coefficient | 0.995 to 1.012 | 1.003 | 0.951 |
| Cylinder, largest drag coefficient | 3.260 to 3.276 | 3.265 | 3.278 |
| Sphere, drag coefficient, 1 box | 1.180 to 1.181 | 1.180 | 1.311 |
| Sphere, drag coefficient, 2 boxes | 1.154 to 1.155 | 1.155 | 1.311 |

The range of the uniform fine grid comes from the position of the inflow: its nodes lie half a spacing to either side of those of the
coarse grid. The refined result is inside the range or within 0.1 % of it. For the drag of the cylinder the coarse grid alone is already close.

The agreement is not always this good, since the grid outside the boxes stays coarse. With the inflow nodes at the same place and half the inflow speed, the lift of the same
cylinder was 1.1 % lower than on the uniform fine grid. [Compared with OpenFOAM](@ref) shows the time to a given error.

- The gain is the ratio of the number of node updates, minus the cost of the exchange. On a GPU small levels run
  less efficiently, so the gain is smaller there until the grids are large.
- These differences measure the refinement only. The errors that the uniform grid has as well, such as that of the weakly
  compressible flow, remain.

## Accuracy

The velocity and the pressure converge to second order with flow across the sides and corners of the boxes, in 2D and 3D
(`D2Q9`, `D3Q19`, `D3Q27`; `scripts/91_refined_simulation.jl`).

- **Mass is not conserved exactly.** In a closed or periodic domain the total mass shifts at the start and then settles.
  In a test box it settled at 0.001 % (`ν` = 0.02) and 0.007 % (`ν` = 0.002) of the mass, and did not grow over 76 800 steps. With an outlet at a given density this does
  not accumulate. The mean pressure of a closed domain is affected, pressure differences much less.
- **Sound** is reflected at the interfaces to a small extent.

## How it works

Each level is an ordinary [`Simulation`](@ref), and the finer one has one layer of ghost nodes around its box. The levels exchange
the density, the velocity and the velocity gradient, interpolated between the nodes, and rebuild the distributions from them for
the relaxation time of the receiving level. This drops what the distributions contain beyond the stress. `RecursiveRegularized` drops the same
in every collision, so nothing is lost. With `BGK` and `TRT` terms are missing, and `TRT` became unstable at
``Re`` ≥ 1000 in the tests. Other operators have not been tried. This is why only `RecursiveRegularized` is accepted.

## Limitations

An `ArgumentError` is thrown for:

- collision operators other than `RecursiveRegularized`, including the eddy-viscosity models;
- `EsotericPull`, 16-bit storage, `sponge`, `brinkman`, `openings`, moving walls and a force that varies in space;
- walls, bodies or open boundaries close to the sides of a box.

There is no method for `ThermalFlow`, `ScalarField`, `TwoPhase`, the adjoint and `DistributedSimulation`. The boxes are fixed: they do not follow
the flow.
