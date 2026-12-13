```@meta
CurrentModule = LatticeBoltzmann
```

# Poisson equation (electric potential)

[`PoissonSolver`](@ref) solves

```math
-\varepsilon \nabla^2 \psi = f
```

on the lattice of a [`Simulation`](@ref): the same nodes, the same solid nodes and the same
halfway walls. It is the building block for the electric potential of Nernst–Planck–Poisson
problems: the charge density ``f = \rho_e`` comes from the concentrations of the ions
([`ScalarField`](@ref)), and the field ``\mathbf{E} = -\nabla\psi`` gives the force
``\rho_e \mathbf{E}`` on the flow (a per-node `force`, [`set_force!`](@ref)) and the
electrophoretic velocity of the ions. Everything is in lattice units (node spacing 1);
``\varepsilon`` is a positive number, uniform in the domain.

## Quick start

```julia
using LatticeBoltzmann

n = 34
solver = PoissonSolver((4, n); T = Float64, solid = (i, j) -> j == 1 || j == n,
                       wall_value = (i, j) -> j == n ? 1.0 : 0.0)   # ψ = 0 below, 1 above
ψ = zeros(4, n)
stats = solve_poisson!(solver, ψ, 1e-3)    # f: a number or an array of the shape of the lattice
stats.converged, stats.iterations
E = zeros(4, n, 2)                        # the layout of velocity(sim) and of a force array
electric_field!(E, solver, ψ)
```

[`solve_poisson!`](@ref) overwrites `ψ` and uses its values on entry as the initial guess.
It returns `(; iterations, residual, converged, background)`; not converging is not an
error. [`electric_field!`](@ref) writes ``-\nabla\psi`` at every node (zero on solid nodes).

The solver can also be built for an existing flow or scalar field, taking its size,
precision, backend and solid nodes (the solid flags are shared, not copied):

```julia
poisson = PoissonSolver(sim; ε = 1.0, wall_flux = σ)
poisson = PoissonSolver(field; ε = 1.0, wall_value = 0.0)   # field::ScalarField
```

## Discretization and boundary conditions

The unknowns are the values at the fluid nodes. The operator is the second-order 5-point (2D)
or 7-point (3D) difference, written as a finite-volume balance over the faces between a fluid
node and its axial neighbours. The edges of the domain are periodic. Each face to a solid
node is a wall, given in the same ways as the boundaries of a [`ScalarField`](@ref): a
function of the indices evaluated on solid nodes (returning `nothing` for no condition), an
array of the shape of the lattice (`nothing` or `NaN` for none), or a number.

- `wall_value`: a fixed potential on the wall, halfway between the solid and the fluid node.
  The face contributes ``(\psi_I - \psi_w)/\delta`` with ``\delta = 1/2``. For a uniform
  ``f`` between two flat walls the discrete solution is the exact parabola plus
  ``f/(8\varepsilon)``, so the error falls as the square of the spacing.
- `wall_flux`: a given flux ``j = -\varepsilon\,\partial\psi/\partial n`` into the fluid
  (``n`` is the normal pointing into the fluid), the same convention as the flux of a
  `ScalarField`. For the potential this is the surface charge density of the wall. Exact on
  flat walls.
- Solid nodes without either are zero-flux walls (an uncharged insulator).

The matrix is symmetric, so the system is solved by conjugate gradients with the Jacobi
preconditioner. The kernels are KernelAbstractions kernels and run on any backend; the
reductions use small buffers owned by the solver, so `solve_poisson!` and `electric_field!`
do not allocate on the CPU when `E` has the precision of the solver.

[`set_wall_value!`](@ref) and [`set_wall_flux!`](@ref) change the conditions between solves,
for example the potential of an electrode that follows an applied voltage. The operator is
rebuilt on the host and copied.

### Singular problems: periodic boxes and charged walls

Without any fixed value in a connected part of the fluid (a periodic box, or a channel whose
walls only carry charges), the potential is defined up to a constant and the source must be
neutral there. The solver removes the mean of the source (plus the wall fluxes per node) over
that part, the analogue of a uniform neutralizing background and of dropping the
``k = 0`` mode in a Fourier solver, and fixes the potential by a zero mean over it. The
removed mean is returned as `background` (in units of ``f``): check it if the problem is meant
to be neutral. Two or more such parts (for example a closed pocket of fluid next to a periodic
channel) are rejected with an `ArgumentError`; parts are connected through the faces of the
stencil, not through diagonals.

### The field next to walls

[`electric_field!`](@ref) uses central differences between fluid nodes. Next to a wall with a
fixed value it uses the one-sided second-order difference through the next two fluid nodes:
the discrete solution is shifted by ``O(h^2)`` near such a wall (by the constant
``f/(8\varepsilon)`` along a flat wall), and mixing the exact wall value with the node values
would turn that shift into a first-order error of the field, right where the electric double
layer sits. Next to a wall with a flux it uses the parabola with the slope given by the flux.
On flat walls the field of a quadratic potential is exact to rounding, as long as there are
three fluid nodes across; in gaps of one or two fluid nodes the parabola goes through the wall
values (first order).

### Curved walls

| walls | ``\psi`` | ``\mathbf{E}`` (max norm) |
|:------|:---------|:--------------------------|
| staircase (`solid`, halfway) | first order | ``O(1)`` errors at isolated nodes next to the wall |
| `shape` (wall distances) | second order | first order next to the wall, second order away from it |

With `shape` (and `grid`) in the first form, or with a `Simulation` built with `shape`, the
distance ``\delta`` from each fluid node to the surface along the axes replaces ``1/2`` for
`wall_value` (the symmetric discretization of F. Gibou, R. P. Fedkiw, L.-T. Cheng and M. Kang,
"A second-order-accurate symmetric discretization of the Poisson equation on irregular
domains", J. Comput. Phys. 176, 205–227 (2002); the bibliographic data were checked against
Crossref, the formula was not checked against the paper). On a disk and a sphere the error of
``\psi`` falls by 4 per refinement with the wall distances and by 2 with staircase walls
(`scripts/37_poisson.jl` in the repository). `wall_flux` is applied on the faces of the
staircase in both cases: every face counts with unit area, so the total charge of a curved
wall is larger than ``j`` times its true area (by ``4/\pi`` on a circle). Scale the flux per
face if the total charge matters.

## Iterations, tolerance and warm starts

`solve_poisson!` stops when ``\lVert f/\varepsilon + b_\mathrm{wall} - A\psi \rVert_2`` is below
`tol` times the norm of the right side, checked on the residual recomputed from ``\psi``. The
defaults are `tol = 1e-10` in Float64 and `1e-7` in Float32. The error of ``\psi`` is larger
than `tol` by the conditioning, up to a factor of 100 to 1000 when the walls carry most of the
right side; with the default the error of a Float32 solution was below about ``10^{-5}``
relative to its maximum. In single precision the residual itself cannot fall below the
rounding of ``A\psi``, which grows with the size of the lattice, so that rounding is added to
the bound.

The number of iterations from scratch grows linearly with the number of nodes along the domain
(a box with fixed values on all walls and a smooth charge, CPU with 4 threads; timings are
noisy):

| box | Float64, `tol = 1e-10` | Float32, `tol = 1e-7` |
|:----|:-----------------------|:----------------------|
| 64² | 198 iterations, 5 ms | 164 iterations, 5 ms |
| 256² | 769, 0.15 s | 1162, 0.24 s |
| 512² | 1545, 1.5 s | 2440, 1.8 s |
| 64³ | 255, 0.3 s | 214, 0.16 s |
| 128³ | 512, 3.7 s | 433, 2.4 s |

In a time-dependent problem pass the potential of the previous step as `ψ`. The iteration
then only has to reduce the residual of the change, from about the relative change of the
charge down to `tol`, instead of from 1: after a relative change of ``10^{-3}`` it took 25 to
75% of the iterations from scratch in Float32 at the default `tol` (191 instead of 433 at 128³)
and 30 to 90% in Float64 at `tol = 1e-10`. A looser `tol` gains more when the coupled problem
does not need the full accuracy. Relaxing a diffusion LBM to steady state instead takes a
number of steps that grows as the square of the size (2160, 8620 and 34490 steps for 16, 32
and 64 nodes between the walls, against 8, 16 and 32 iterations).

## Coupling with the flow

```julia
nx, ny = 64, 34
wall(i, j) = j == 1 || j == ny
sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.1), solid = wall,
                 force = zeros(Float32, nx, ny, 2))
poisson = PoissonSolver(sim; ε = 1.0, wall_flux = -1e-4)      # charged walls
ψ, E = zeros(Float32, nx, ny), zeros(Float32, nx, ny, 2)
E0 = (1f-3, 0f0)                                               # applied uniform field
for n in 1:1000
    ρe = charge_density()                 # from the ion concentrations (ScalarField)
    solve_poisson!(poisson, ψ, ρe)        # warm start from the previous ψ
    electric_field!(E, poisson, ψ)
    E[:, :, 1] .+= E0[1]
    set_force!(sim, ρe .* E)              # the force density ρ_e E
    step!(sim)
end
```

A uniform applied field is not periodic as a potential; add it to `E` as above rather than
through `wall_value`. On a GPU pass device arrays (`similar(sim.u)` for `E`) to avoid
transfers; host arrays work and are copied.

## Limitations

- ``\varepsilon`` is uniform. Dielectric solids (a field inside the solid) are not modelled:
  solid nodes are boundaries.
- Not available for `DistributedSimulation` (MPI): the constructor throws an `ArgumentError`.
- The number of iterations grows with the size of the lattice (no multigrid). For periodic
  boxes a Fourier solver (FFTW, with the discrete eigenvalues of the 5- or 7-point stencil so
  that it agrees with this solver to rounding) would solve in one pass; it would need a
  package extension and is not implemented.
