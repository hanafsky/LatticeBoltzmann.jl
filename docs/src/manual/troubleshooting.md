```@meta
CurrentModule = LatticeBoltzmann
```

# Troubleshooting

This page is organized by symptom. Problems specific to complex geometries (resolution,
voxelization, the placement rules of open boundaries, checking results) are treated in more
detail in [Complex geometries: troubleshooting](@ref); this page links there instead of
repeating it.

## The run diverges

A diverging run fills the fields with `NaN` or `Inf`, usually within a few hundred steps of
the first growth. To find when and where it starts, check every few hundred steps:

```julia
u = velocity(sim)
all(isfinite, u) || error("diverged before step $(sim.nsteps)")
speed = sqrt.(sum(abs2, u; dims = ndims(u)))
umax, I = findmax(speed)           # the fastest node: is it next to a boundary?
```

A growth that starts at an outlet or an inlet, often as a checkerboard pattern, points to the
open boundaries; a growth in the bulk of the flow points to the relaxation time or the Mach
number. In order of how often they are the cause:

### The relaxation time is close to 1/2

``\tau = 3\nu + 1/2`` in lattice units. At a fixed Reynolds number ``Re = U L / \nu``, a low
lattice speed ``U`` or few nodes across ``L`` give a small ``\nu`` and a ``\tau`` close to 1/2.
In shear flows `BGK` and `TRT` diverged at ``\tau`` ≈ 0.5003–0.5026, while
`RecursiveRegularized` and `Cumulant` ran (see [Choosing a collision operator](@ref)).
[`UnitConverter`](@ref) warns when ``\tau - 1/2 < 0.01``, and the collision operators throw an
`ArgumentError` for ``\tau \le 1/2`` (``\nu \le 0``).

- Refine the grid at the same Reynolds number: ``\nu`` grows with the number of nodes across
  ``L``, so ``\tau`` moves away from 1/2.
  If only a small region needs it, see [Local grid refinement](@ref).
- Switch to `RecursiveRegularized` (any lattice) or `Cumulant` (D2Q9, D3Q27).
- If the grid cannot resolve the flow, add an eddy-viscosity model, `Smagorinsky(op)` or
  `WALE(op)`, to one of those operators.

### The flow is too fast

Keep the largest speed in lattice units below about 0.1 (Mach number 0.17). The error of the
method grows with the square of the speed, and higher speeds make a run more likely to become
unstable; 0.1 is a guideline, not a sharp limit. The largest speed can be several times the
inflow speed: in a narrowing passage, in a jet, or at the centre of a Poiseuille profile (twice
the mean in a circular pipe, 1.5 times between parallel plates). [`UnitConverter`](@ref) warns when the
characteristic lattice speed is above 0.1. To lower the speed at a fixed Reynolds number, lower
``U`` and ``\nu`` together; this brings ``\tau`` closer to 1/2, so it may need a finer grid.

### An open boundary is unstable

Open boundaries have a limit on the lattice Reynolds number ``U/\nu`` at the boundary
(around 5–8 for a density outflow with `BGK` and the regularized operators, 18–22 with `TRT`;
the full table is in [Complex geometries: troubleshooting](@ref)). Above it a checkerboard
mode grows at the boundary, almost independently of ``\tau``. Building the `Simulation`
prints a warning such as

```
Warning: the lattice Reynolds number |u|/ν at the density boundary (density_bc) is large, and the
outflow may diverge. Increase the viscosity in front of the outflow (sponge = sponge_layer(...)), or
use outflow = ExtrapolatedOutflow().
```

- Add a [`sponge_layer`](@ref) in front of the boundary, so that ``U/(\nu \cdot \text{factor})``
  at the boundary is well below the limit, and keep the bodies and sections you measure out of
  the layer.
- For a density outflow, `outflow = ExtrapolatedOutflow()` (`TwoGrid` only) removes the limit
  as far as measured, without a layer; it changes the flow slightly next to the boundary (see
  [Treatment of the outflow](@ref)). It does not help a `TRT` velocity inflow.
- The warning is estimated from the initial and boundary velocities at construction. It does
  not see the flow speeding up later, and it is not repeated when the values change with
  [`set_velocity_bc!`](@ref): keep the largest velocity of the whole run in mind.
- The limits of `CentralMoment` and `Cumulant`, of velocity openings
  ([`VelocityOpening`](@ref)), and all limits in three dimensions have not been measured.

### The start is too abrupt

Switching on an inflow in a fluid at rest sends a pressure wave back and forth between the
open boundaries. At low viscosity this is enough to diverge, and even when it is not, a density
outlet keeps a period-2 oscillation whose amplitude is set by the start (see
[Boundaries and geometry](@ref)).

- For a steady inflow, start the whole field from the inflow velocity (`velocity = ...`).
- Otherwise, raise the inflow smoothly over a few thousand steps:
  `set_velocity_bc!(sim; scale = s)` for `velocity_bc`, `set_openings!(sim; scale = s)` for
  openings, with for example ``s = (1 - \cos(\pi t / T_r))/2``. If a pulsation follows, multiply
  it by the ramp rather than starting it at the end of the ramp, so that the slope of ``s`` has
  no jump ([A branching pipe: pulsating inflow and forces on the junction](@ref)).
- If the drag of a body in an external flow keeps oscillating with these waves, let them leave
  through the outlet with `outflow = AbsorbingOutflow()` ([Pressure waves](@ref)).

A run that no longer diverges is not necessarily right: check the result against a finer grid
or a different operator.

## `read_geometry` says the mesh is not watertight

```
ArgumentError: the mesh of all regions together is not watertight: DIR. `uv run python/lbm_export.py
check DIR` lists the holes with their position and size; for STL files of another tool, make the
directory with `uv run python/lbm_export.py import`, which welds nearly coincident vertices
```

[`read_geometry`](@ref) needs the regions together to form one closed surface whose shared
vertices coincide exactly, to tell inside from outside.

- **Find the holes:** `uv run python/lbm_export.py check DIR` prints the position, size and width
  of each hole and the regions next to it.
- **STL files from another tool** (Gmsh, snappyHexMesh, one file per patch) usually have no
  `geom.json`, and the patches may not share their border vertices bit for bit. Make the
  directory with `uv run python/lbm_export.py import ... --unit mm`, which welds nearly
  coincident vertices (`--weld-tol`), splits triangles at T-junctions, renames or merges patches
  (`--rename`) and reverses patches whose normals point inwards (`--flip`). See
  [Your own geometry](@ref) and the example in
  [A branching pipe: pulsating inflow and forces on the junction](@ref).
- **A model from build123d** is checked when it is exported, and `lbm_export.py export` refuses
  to write an open surface. If it refuses, make sure the shape is a single closed solid; a
  boolean operation that leaves a shell or a gap is the usual cause.
- A seam where two patches approximate the same curve by different polygons cannot be closed
  by welding; mesh the surface again with matching divisions along the border.

Related errors of [`region_nodes`](@ref): "region ... is not planar" and "the normal ... is not
along a coordinate axis" mean the face cannot be a flat layer of boundary nodes. For an inlet,
use `openings = ("name" => VelocityOpening(u),)`; an outlet has to be a face normal to a
coordinate axis.

## Float32 or Float64

The default precision is `Float32`. The distributions are stored as their deviations from the
lattice weights (``f_q - w_q``, sometimes called DDF shifting), so small changes of the flow do
not drown in the rounding error of numbers close to the weights. In the validation runs
(`notebooks/03_float32_precision.md`):

- Poiseuille flow with `TRT`, whose exact discrete solution is the parabola: the largest error
  relative to the maximum speed is ``2.1 \times 10^{-5}`` in `Float32` and
  ``3.5 \times 10^{-15}`` in `Float64`.
- Decaying Taylor–Green vortex: the relative difference between the `Float32` and `Float64`
  velocity fields is ``4 \times 10^{-6}`` at N = 32 and ``1.5 \times 10^{-5}`` at N = 64, the
  same for velocity amplitudes from 0.1 down to ``10^{-4}``.
- In the [branching pipe](@ref "A branching pipe: pulsating inflow and forces on the junction")
  with 2 mm spacing, the flow rates and forces agree to four digits.

So `Float32` is usually enough. Run a case once with `T = Float64` on the CPU when you need
differences smaller than about ``10^{-5}`` of the values, or to check that rounding is not the
problem.

On GPUs:

- Metal has no `Float64`.
- Many NVIDIA GPUs for desktops and laptops run double-precision arithmetic at 1/64 of the
  single-precision rate. The kernels are then limited by arithmetic instead of memory traffic,
  and `Float64` is much more than twice as slow: on an NVIDIA RTX A2000 Laptop GPU (BGK, periodic,
  `benchmark/README.md`), D2Q9 ran at about 2250 MLUPS in `Float32` and 314–325 in `Float64`, and
  D3Q19 at about 1070 and 141–143; `TRT` in `Float64` is about 30 % slower than `BGK`. Use
  `Float32` on such GPUs.
- `Float64` also doubles the memory of the distributions.

## The first run is slow

Julia compiles each method the first time it is called with new argument types ("time to
first X"). On an Apple M2 with Julia 1.12, `using LatticeBoltzmann` took 0.7 s, the first
`Simulation` 1.1 s and the first `step!` 1.0 s for D2Q9 with `TRT` on the CPU; the next 10 steps
of the same 64 × 64 problem took 0.3 ms. A new combination of lattice, collision operator,
precision, boundaries or backend compiles again (about 1 s each on the CPU, about 5 s for the
first step on the Metal GPU).

- Work in one long-running Julia session (the REPL with Revise.jl, Jupyter or Pluto) rather than
  starting `julia script.jl` again for every change.
- Try a small grid first: compilation does not depend on the size of the problem.
- Do not measure speed with the first call. `benchmark/mlups.jl` warms up before it measures.

## Julia version

The package needs Julia 1.10 or later (the lower bound in `Project.toml`); the package
manager refuses to install it on an older Julia. The tests run on Julia 1.10 (the long-term
support release) and on the latest release. GPU backends have their own requirements; see the
documentation of Metal.jl or CUDA.jl.

## Other problems

- **The result looks wrong but the run does not diverge:** see the checks of resolution, walls,
  conservation and forces in [Complex geometries: troubleshooting](@ref).
- **A permeability or a drag in slow flow changes with `ν` or `τ`:** use [`TRT`](@ref), and with interpolated walls
  `wall_interpolation = CentralInterpolation()`; see [Viscosity and the wall position](@ref).
- **The run is slow:** start Julia with threads (`julia -t auto`), call [`velocity`](@ref),
  [`wall_force`](@ref) and [`write_vti`](@ref) only every few tens of steps or less often (they
  copy data to the host), and see [GPU backends](@ref). On Apple silicon with Julia 1.12, `-t auto`
  starts one thread per performance core only. The CPU kernels use only about a third of the
  memory bandwidth, and on an Apple M2 (4 performance and 4 efficiency cores) giving them every
  core with `julia -t 8` made them 1.1–1.5 times faster in most cases (`benchmark/README.md`,
  issue #119).
- **An `ArgumentError` about a combination of features:** some features cannot be combined
  (for example interpolated bounce-back and moving walls, or open boundaries and a uniform
  body force); the message says which. For the collision operators, see
  [Choosing a collision operator](@ref).
