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

## [Plugging in another solver](@id poisson-interface)

`PoissonSolver` is one implementation of [`AbstractPoissonSolver`](@ref).
[`NernstPlanckPoisson`](@ref) calls only four methods of its Poisson solver, so another solver
can take its place: for example a finite-element solver that lifts the limitations below (a
non-uniform permittivity, dielectric solids, body-fitted walls). Such a solver still works on
the nodes of the lattice: it receives the charge density at the nodes and returns the potential
and the field at the nodes, whatever it does in between (interpolating to and from a mesh of
its own, for instance).

| method | what it must do |
|:--|:--|
| `Base.size(s)` | the size of the lattice, an `NTuple{D,Int}` |
| `LatticeBoltzmann.issolid(s)` | the solid nodes, a `Bool` array on the host; they must be those of the ions and the flow |
| `LatticeBoltzmann.solve_poisson!(s, ψ, f; tol)` | overwrite `ψ` with the solution for the source `f`; return a `NamedTuple` with at least `converged::Bool` and `residual::Real` |
| `LatticeBoltzmann.electric_field!(E, s, ψ)` | write ``-\nabla\psi`` into `E` of shape `(dims..., D)`, zero on solid nodes; return `E` |

The solver is a subtype of `AbstractPoissonSolver{D,T}`, with `D` the dimension of the lattice
and `T` the precision of the ions. The contract in detail:

- On entry to `solve_poisson!`, `ψ` holds the last solution (zero at the first call), a warm
  start that the solver may ignore. `f` is ``\rho_e``, zero on solid nodes, and is only read:
  `NernstPlanckPoisson` uses the same array for the force on the flow.
- `tol` is passed only when it is given to `NernstPlanckPoisson`; a solver without a tolerance
  need not accept the keyword.
- The statistics need `converged` and `residual` (a relative residual, reported in the warning
  when `converged` is `false`). `iterations` and `background` are recommended, as
  [`solve_poisson!`](@ref) returns them. `NernstPlanckPoisson` keeps the last result in
  `sys.poisson_stats`.
- `electric_field!` overwrites every entry of `E` with ``-\nabla\psi`` (zero on solid nodes);
  `NernstPlanckPoisson` then adds the applied field in place.
- The arrays `ψ`, `f` and `E` have the precision and the backend of the ions (device arrays
  when the ions are on a GPU). A solver that works on the host copies them (`Array(f)`, then
  `copyto!(ψ, ψ_host)`). The same three arrays are passed at every call, so host buffers can be
  kept between calls. On a GPU such a solver copies `f` to the host and `ψ` and `E` back at every
  solve (the example below copies `ψ` once more); `poisson_interval` spaces the solves.
- The permittivity and the boundary conditions of ``\psi`` belong to the solver;
  `NernstPlanckPoisson` never reads them.

The extended functions are those of `LatticeBoltzmann`, so their methods are defined with the
module name. A solver that forwards to a `PoissonSolver` (to count or time the solves, say) is in
the docstring of [`AbstractPoissonSolver`](@ref); it gives the same results as the
`PoissonSolver` to the last bit. The solver below does not use `PoissonSolver` at all. It solves
for the potential between two plates (a lattice of size `(1, n)`, walls at `j = 1` and `j = n`,
`n ≥ 6`) directly on the host, with the discretization of `PoissonSolver`:

```julia
using LatticeBoltzmann

struct PlatesPoisson{T} <: AbstractPoissonSolver{2,T}
    n::Int
    ε::Float64
    ψlo::Float64
    ψhi::Float64
end
PlatesPoisson(n; T = Float64, ε = 1.0, ψlo = 0.0, ψhi = 0.0) = PlatesPoisson{T}(n, ε, ψlo, ψhi)
Base.size(s::PlatesPoisson) = (1, s.n)
LatticeBoltzmann.issolid(s::PlatesPoisson) = [j == 1 || j == s.n for i in 1:1, j in 1:s.n]
function LatticeBoltzmann.solve_poisson!(s::PlatesPoisson, ψ, f)
    n = s.n
    b = Float64.(Array(f)[1, 2:n-1]) ./ s.ε        # the fluid nodes 2:n-1
    b[1] += 2s.ψlo                                   # halfway walls: ψ_w / (1/2)
    b[end] += 2s.ψhi
    d = fill(2.0, n - 2); d[1] = d[end] = 3.0        # -ψ[j-1] + d[j] ψ[j] - ψ[j+1] = b[j]
    for j in 2:n-2                                   # Thomas algorithm (off-diagonals -1)
        w = 1 / d[j-1]
        d[j] -= w
        b[j] += w * b[j-1]
    end
    x = similar(b)
    x[end] = b[end] / d[end]
    for j in n-3:-1:1
        x[j] = (b[j] + x[j+1]) / d[j]
    end
    copyto!(ψ, reshape(eltype(ψ).([s.ψlo; x; s.ψhi]), 1, n))
    return (; converged = true, residual = 0.0)
end
function LatticeBoltzmann.electric_field!(E, s::PlatesPoisson, ψ)
    p, n = Array(ψ)[1, :], s.n
    Eh = zeros(eltype(E), 1, n, 2)                   # E_x = 0, and zero on the walls
    for j in 2:n-1
        Eh[1, j, 2] = j == 2     ? (3p[2] - 4p[3] + p[4]) / 2 :          # one-sided next to the walls
                      j == n - 1 ? -(3p[n-1] - 4p[n-2] + p[n-3]) / 2 :
                                   -(p[j+1] - p[j-1]) / 2
    end
    return copyto!(E, Eh)
end

n, c₀, λ = 26, 1e-3, 3.0
plates(i, j) = j == 1 || j == n
ion() = ScalarField(D2Q5(), (1, n); κ = 0.05, T = Float64, solid = plates, initial = c₀)
cation, anion = ion(), ion()
sys = NernstPlanckPoisson((cation => 1, anion => -1), PlatesPoisson(n; ε = 2λ^2 * c₀, ψlo = 1.0))
step!(sys, 500)
potential(sys)
```

After 500 steps it agrees with the same system on
`PoissonSolver(cation; ε, wall_value = (i, j) -> j == 1 ? 1.0 : 0.0)` (with `tol = 1e-13`) to
rounding: relative differences of about ``10^{-14}`` in ``\psi``, ``\mathbf{E}`` and the
concentrations (`scripts/47_pluggable_poisson.jl`, `test/electrokinetics.jl`).

A finite-element solver with walls fitted to a `shape` puts the walls of ``\psi`` where the
shape is. The ions (a [`ScalarField`](@ref)) still see halfway walls between their solid and
fluid nodes, so that offset of up to half a spacing remains on the side of the ions.

## Limitations

- ``\varepsilon`` is uniform. Dielectric solids (a field inside the solid) are not modelled:
  solid nodes are boundaries.
  A solver that models them can be given to `NernstPlanckPoisson` instead
  ([Plugging in another solver](@ref poisson-interface)).
- Not available for `DistributedSimulation` (MPI): the constructor throws an `ArgumentError`.
- The number of iterations grows with the size of the lattice (no multigrid). For periodic
  boxes a Fourier solver (FFTW, with the discrete eigenvalues of the 5- or 7-point stencil so
  that it agrees with this solver to rounding) would solve in one pass; it would need a
  package extension and is not implemented.
