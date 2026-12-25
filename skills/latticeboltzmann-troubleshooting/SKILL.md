---
name: latticeboltzmann-troubleshooting
description: Diagnosing a LatticeBoltzmann.jl simulation that behaves wrongly. Divergence (NaN), results that do not match an analytical solution or reference values, divergence and the pressure reference in two-phase flow (TwoPhase), Nusselt numbers of heat transfer (ThermalFlow), errors from 16-bit storage (FP16S, FP16C), slowness (MLUPS, CPU threads), GPU (Metal / CUDA) compile errors, ArgumentError, Enzyme or MPI extensions that do not load, mpiexec that does not start. Use when a LatticeBoltzmann.jl / LBM simulation diverges, gives wrong results, runs slowly or fails to compile on GPU.
metadata:
  compat: "LatticeBoltzmann 0.6"
---

# LatticeBoltzmann.jl: troubleshooting

For each symptom, check the items from the top down. The numbers come from `notebooks/` in the repository.
Details of the options (collision operators, limits of open boundaries, combination constraints) are in
`latticeboltzmann-simulation-setup`.
`notebooks/`, `benchmark/`, `docs/` and the numbered `scripts/NN_…` are in the package repository
(under `pkgdir(LatticeBoltzmann)` once installed, or hanafsky/LatticeBoltzmann.jl on GitHub).

## First

1. Make the reproduction small: shrink the dims, use `T = Float64` and the CPU, and see whether the same symptom appears.
2. Write the settings down as numbers: `ν` (and `τ = 3ν + 1/2`), the characteristic velocity `U`
   (`maximum(abs, velocity(sim))`), and `U/ν` at the open boundaries. `viscosity(sim.collision)` gives the molecular viscosity.
3. Check that you did not skip the `@warn` at construction (the lattice Reynolds number at open boundaries).

## Divergence (NaN, velocity keeps growing)

In this order:

1. **Velocity too large**: is `|u|` well above 0.1? Lower the inflow velocity or the body force, and adjust
   `ν` to keep the Reynolds number.
2. **Open boundaries**: if the divergence starts near the outflow (density boundary) or the inflow
   (velocity boundary), compare `U/ν` at the boundary with the limits (7 to 8 for a BGK outflow, 10 to 14 for
   a TRT (Λ = 3/16) inflow, and so on; notebooks/14). The remedy is to raise the viscosity in front of the
   boundary with `sponge = sponge_layer(nx, width, factor)`. Changing the collision operator did not fix it
   in the records (notebooks/11). For the outflow, `outflow = ExtrapolatedOutflow()` (`TwoGrid` only) also
   removes the growth, up to `U/ν = 45` in the records (notebooks/60); it does not help a TRT inflow.
3. **`τ` close to 1/2** (small `ν`): for periodic domains and turbulence, use `Cumulant` (D2Q9 / D3Q27) or
   `RecursiveRegularized`. BGK and TRT diverged in the double shear layer and the Re = 1600 Taylor-Green
   vortex (notebooks/11, 15).
4. **Lattice too coarse**: increase the number of nodes across the characteristic length (at the same Re,
   `ν` grows and `τ` moves away from 1/2).
5. If you knowingly run a high Re that is not resolved, use `Smagorinsky(op)` / `WALE(op)`. However,
   `WALE(TRT)` did not stop the divergence of the double shear layer (notebooks/19).

6. **A closed domain with moving walls (lid-driven cavity and so on) diverges after a long time**: in the
   version whose wall correction used the density of the node (before the fix of issue #83), a striped mode
   that changes sign every step, and also every node along x, grew along the lid, and N = 32, Re = 100,
   U = 0.1 diverged after about 110,000 steps. Changing the collision operator, streaming or precision did
   not fix it. The current version uses the reference density 1, so it does not happen (notebooks/25). If a
   similar symptom appears with the current version, check whether two consecutive one-step differences
   (between times t+1 and t, and between t+2 and t+1) have opposite signs (a mode that changes sign every step).
7. **Two-phase flow (`TwoPhase`)**: go back to the default `:regularized` and `:dynamic`, an interface width
   of 4 to 5, a mobility of 0.02 to 0.1, and a kinematic viscosity of 0.002 or more. With gravity, put the
   hydrostatic pressure into the initial `pressure`. If a fast flow (velocity 0.05 or more) with different
   densities and low viscosity diverges, the bulk viscosity added by default (`bulk_relaxation = :auto` → 1)
   can be the cause. With `:trt`, switch to `:regularized` and lower the velocity (notebooks/27).
   `bulk_relaxation = nothing` is not recommended: with different densities, sound waves at the interface grow.

8. **16-bit storage**: with `storage = FP16C` a diverging run saturates instead of turning into NaN, so watch
   `maximum(abs, velocity(sim))` and the density. In a shear layer at Re = 10⁴, the edge of stability for `TRT` with
   Float32 storage, `TRT` with 16-bit storage diverged (except `FP16C` on Metal): keep a margin, or omit `storage`.

Stopping the divergence and getting a correct solution are different things. Once the run finishes,
compare the maximum vorticity or the total energy with another operator and a finer lattice.

## Results do not match

- **Precision**: the default is `T = Float32`. First run the same simulation with `T = Float64` and look at
  the difference. The error of Poiseuille (n = 34) is 3.5e-15 in Float64 and 2.1e-5 in Float32 (notebooks/03).
  The distributions are stored with the weights subtracted, so the Float32 rounding error does not depend on
  the size of the velocity.
- **16-bit storage** (`storage = Float16`, `FP16S`, `FP16C`): in slow flows driven by a weak body force the
  per-step change of the distributions falls below the 16-bit rounding step and is lost; the error then *grows*
  with resolution (Poiseuille: second order lost from about 18 nodes across, 16–31% of `u_max` at 66). Steady
  runs stall at a noise floor. Rerun with `storage` omitted (Float32 storage) to see whether it is the cause.
- **Moving walls and the initial density**: the moving-wall correction uses the reference density 1. If the
  fluid density is uniformly ρ0, the velocity the wall gives the fluid becomes `U/ρ0` (5% smaller for
  ρ0 = 1.05 in a measured Couette flow; notebooks/25). Keep the initial density close to 1 in simulations
  with moving walls.
- **Wall position**: a halfway wall lies halfway between a solid node and a fluid node. If `j == 1` and
  `j == ny` are solid, the channel width is `ny - 2` and the distance from the wall is `j - 3/2`. With BGK,
  the Regularized family and Cumulant, the wall position shifts slightly with `τ` (decreasing with the square
  of the node spacing). Only TRT (Λ = 3/16) is independent of `τ`.
- **Curved walls**: a staircase of solid nodes gives too large a drag for a circle. Use `shape` (interpolated
  bounce-back). For Schäfer-Turek 2D-1 (diameter 10 nodes), C_D is 5.88 with halfway, 5.68 with interpolated,
  and the reference value is 5.5795 (notebooks/07).
- **Compressibility error**: proportional to the square of the velocity. Check that each halving of the inflow
  velocity cuts the change in the result to about a quarter (notebooks/07).
- **Initial transient**: check that the steady state is reached from the difference of two values taken some time apart.
- **Steady run with a density outlet does not converge**: a period-2 oscillation bound to the outflow
  (sign alternating per node along the outlet normal and per step; eigenvalue -1 + ε with ε about 1e-10
  to 1e-3 depending on `U/ν` at the outlet) keeps the one-step change at
  3e-4 (from the inflow profile) to 0.35 (from rest) of `max|f|`, for every collision operator and streaming
  scheme. Use `steady_state!` (`TwoGrid` only), which averages two consecutive steps. When stepping by
  hand, compare or average two consecutive states (take them with `distribution(sim)` and put the average
  back with `set_distribution!`; with `EsotericPull` the raw arrays of odd and even steps differ in layout), and prefer starting from the inflow profile: from rest, the oscillation
  also shifts the time-averaged flow near the outlet (cylinder drag by 1e-4) (issue #79, notebooks/43).
- **The drag of a body in an external flow oscillates too much or settles very slowly**: pressure waves run between the velocity inlet
  and the density outlet, which both reflect them. Use `outflow = AbsorbingOutflow()` (`TwoGrid` only; not for the adjoint,
  `DistributedSimulation` or an outlet pressure prescribed in time), and raise the inflow smoothly.
- **Heat transfer (`ThermalFlow`)**: a Nusselt number about 21 % too small on a circular cylinder, at any
  resolution, comes from the default area of `nusselt` (the halfway staircase, about `4D`): pass `area = π * D`.
  Shifting every temperature (T_ref included; °C or K) shifts the result to rounding, unless a hand-built field lacks `advect_deviation = true`.
- **Force evaluation**: check that the `body` of `wall_force` does not include nodes near walls or open boundaries.
- **Turbulence models**: Smagorinsky produces eddy viscosity even in laminar shear flow and moves it away from
  the parabola. Do not use it for laminar flow (use WALE if a model is needed).
- **Two-phase flow (`TwoPhase`)**: with the default settings, the result does not depend on the pressure
  reference (the constant added to the initial `pressure`) (issue #76, notebooks/27). If the result changes
  with the reference, check that you did not pass `pressure_coupling = :force` or `bulk_relaxation = nothing`
  (the form up to PR #75). In single precision, a reference much larger than the pressure changes loses digits
  when nearly equal pressures are subtracted (keep the reference of the same order as the changes). The Laplace
  pressure jump is a few % too small at interface width 4. For layered shear flow use
  `interpolation = :harmonic`. Details are in latticeboltzmann-simulation-setup/references/two-phase.md.

## Slow

- **Number of CPU threads**: the KernelAbstractions CPU backend runs in parallel on Julia threads. Check
  `Threads.nthreads()` against the number of cores. On Apple silicon with Julia 1.12, `julia -t auto` starts
  one thread per performance core only (4 on an Apple M2); giving every core with `julia -t 8` made the CPU
  kernels 1.1–1.5× faster in most cases, but some were slower (D3Q19 128³ BGK Float64: 69 → 63 MLUPS).
  Measure both for your case (benchmark/README.md, issue #119).
- **Dims**: dims where the read and write streams of the directions fall on the same cache sets (powers of 2,
  96³ and so on) are slow. On the CPU the arrays get automatic padding to avoid this (constants tuned for the
  Apple M2; not measured on other CPUs; benchmark/README.md).
- **Moving, interpolated or open boundaries on the CPU**: up to 0.6.0 they slowed down the whole domain (1.1–3.9×). Since 0.6.1 `TwoGrid` avoids most of this on
  grids of 4096 nodes or more, if the fluid nodes away from such boundaries are more than about two thirds of the grid in `Float64` (one third in
  `Float32`); `EsotericPull` does not.
- **`EsotericPull` and Float64**: slower than `TwoGrid` on the CPU in Float64 (benchmark/README.md).
- **Float64 on the GPU**: use Float32 on the GPU (Metal cannot handle Float64).
- **GPU memory bandwidth**: `step!` on a GPU is limited by memory traffic. For unsteady flows, 16-bit storage
  (`storage = FP16C`, `Float16` or `FP16S`) was 1.6–2.2× faster on a rented RTX 4090 and 1.1–1.6× on Apple M2
  (limits in `latticeboltzmann-quickstart`, "16-bit storage"). Not measured on the CPU.
- **Copies to the host**: `velocity`, `density`, `wall_force`, `eddy_viscosity` and `write_vti` copy to the
  host every time. Do not call them every step; advance in batches with `step!(sim, n)`.
- **WALE**: adds one velocity kernel; 0.3 to 0.7 times the speed without a model (benchmark/README.md).
- MLUPS records (Apple M2, with other computations running on the same machine): about 300 for D2Q9 1000²
  Float32 on the CPU, about 1200 on Metal (benchmark/README.md). To compare, measure the same conditions with
  `benchmark/mlups.jl`.

## Out of memory (adjoint)

By default (`checkpoints = :all`) `adjoint_gradient` keeps every forward state, so it needs
`(nsteps + 1) × number of nodes × Q × 8` bytes (double precision) of memory (4.7 GB for 2D 256² × 1000 steps,
32 GB for 3D 128³ × 100 steps). If that is not available, it becomes extremely slow from swapping or stops with
an `OutOfMemoryError`.

- Pass `checkpoints = :auto`. About `2√nsteps` states are kept. The forward pass runs almost twice, but most
  of the adjoint is the backward pass, so the time hardly grows (in the measurements of notebooks/26 it was
  faster than storing every step). The result is bit for bit the same as storing every step.
- If that is still not enough, use `checkpoints = BinomialCheckpoints(s)`. At most `s + 2` states are kept,
  regardless of the length of the rollout. A smaller `s` means more recomputation of the forward pass.
- `checkpointing.stored_states` and `checkpointing.stored_bytes` in the return value show how much was actually kept.
- `steady_adjoint` keeps no history, so use it for steady problems.

## GPU errors

- **Compile error (Float64)**: Metal cannot handle Float64. Use `T = Float32` (the default). Your own functions
  (`solid`, `velocity` and so on) are evaluated on the host and are fine, but if you write your own kernels or
  collision operators, make floating-point literals with `T(…)` (notebooks/01).
- **Slow on CUDA**: Float32 runs at the copy bandwidth of the GPU. D3Q19 128³ BGK `TwoGrid` gave about 1070 MLUPS
  on an RTX A2000 Laptop and about 5990 on a rented RTX 4090 (cloud GPU) (benchmark/README.md). Float64 is limited by
  arithmetic on consumer GPUs (RTX 4090: 33–49% of the copy bandwidth). If CUDA is much slower, measure MLUPS
  with `benchmark/mlups.jl` under the same conditions and compare.
- The result arrays (`velocity` and so on) are returned as host `Array`s. Fields such as `sim.u` are device arrays.

## ArgumentError

The message gives the reason. Common ones:

- A collision operator with `τ ≤ 1/2` (`ν ≤ 0`), a `ν` so small that `τ` rounds to 1/2, or a non-finite value;
  `TRT` with a magic parameter `Λ ≤ 0`. Raise `ν` (more nodes across at the same Re); give `TRT` a positive `Λ`.
- Open boundaries combined with `force` (per-node force included), `set_force!` with an array on a `Simulation` built with a uniform force, an open-boundary normal that cannot be determined (not exactly one fluid neighbour along the axes).
- Interpolated bounce-back (the default for `shape`) combined with moving walls or `EsotericPull`; `CentralMoment` / `Cumulant` with `D3Q19()`.
- Outside the scope of the adjoint (moving walls, `sponge`, `WALE`, GPU, `EsotericPull`). Open boundaries,
  interpolated bounce-back and `Smagorinsky` are supported. Not allowed: open boundaries with a body force,
  and `steady_adjoint` for a fluid region connected only to velocity boundaries.
- The range of `brinkman` (`0 ≤ α < 2`, 0 at open-boundary nodes); `brinkman` combined with `WALE` (it can be combined with `Smagorinsky`).
- Open boundaries, `shape`, moving walls, `EsotericPull`, `sponge` or 16-bit `storage` passed to `TwoPhase` (none are supported).
- 16-bit `storage` with `T = Float64`, the adjoint (also topology and shape optimization) or `steady_state!`;
  initial distributions out of the ±2 range of `FP16S` / `FP16C` (an initial density far above 1; keep it well below 2–3).
- `ThermalFlow` with buoyancy (`gravity`) on a `Simulation` with open boundaries or built with a uniform `force`
  (buoyancy needs a per-node `force` array; forced convection, `gravity = nothing`, works with open boundaries),
  `ThermalFlow` on a `DistributedSimulation`, and a `boundaries` pair that selects no node it applies to
  (wall conditions apply to solid nodes, `InletTemperature` and `OutletZeroGradient` to non-solid nodes).
- Outside the scope of `DistributedSimulation` (`WALE`, mesh and CAD shapes, 16-bit `storage`). A mistake in
  the placement of open boundaries gives the same message as for a single domain, but the node indices are
  those of the rank's window (including the halo).

The full set of combination constraints is the table in `latticeboltzmann-simulation-setup`.

## Environment

- **`EnzymeVJP requires Enzyme to be loaded (using Enzyme)`**: run `using Enzyme` first. If
  `Base.get_extension(LatticeBoltzmann, :LatticeBoltzmannEnzymeExt) === nothing` even after loading it, the
  environment's Manifest is out of date. Ask the user to run `] resolve` (or `] instantiate`).
- **`no communicator: load MPI.jl (using MPI) or pass comm = LocalExchange()` (`DistributedSimulation`)**:
  the MPI extension is not active. Run `using MPI` first. If
  `Base.get_extension(LatticeBoltzmann, :LatticeBoltzmannMPIExt) === nothing` even after loading it, the
  LatticeBoltzmann entry of the Manifest does not know the MPI extension (a Manifest made before the MPI
  extension was added). Ask the user to run `] resolve`. There are two extensions: Enzyme and MPI.
- **Starting `mpiexec` from the shell cannot find a shared library (dylib)**: the `mpiexec` bundled with MPI.jl
  expects the library search path to be passed in an environment variable. Do not start it by writing the
  path directly; start it with the command (with environment variables) that `MPI.mpiexec()` returns inside
  Julia (example in latticeboltzmann-simulation-setup/references/distributed.md). Use one thread per rank (`-t 1`).
- **Developing LatticeBoltzmann itself and source edits are not picked up (Revise)**: right after an edit the
  change can be picked up late. Call `Revise.revise()` before the tests. Restart Julia after adding a new file
  to an `include` or changing a struct definition.
