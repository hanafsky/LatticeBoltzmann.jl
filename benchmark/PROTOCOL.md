# Benchmark protocol

This document fixes the test cases, the measurement rules and the reporting format for comparing
LatticeBoltzmann.jl with itself (across machines, backends and versions) and with other codes.
It was written before the measurements (issue #111) so that the conditions are not chosen after
seeing the results.

The scripts that implement it are in this directory:

| Script | Measures | Section |
|---|---|---|
| `mlups.jl` | speed (MLUPS), memory traffic, memory per node, copy bandwidth | [Speed](#1-speed-mlups), [Memory](#3-memory-per-node) |
| `accuracy.jl` | Schäfer–Turek 2D-1 and the 3D Taylor–Green vortex at Re = 1600: error and run time | [Cost per accuracy](#2-cost-per-accuracy) |
| `openfoam/run_cylinder.jl` | 2D-1 with OpenFOAM, alternating with the LBM | [OpenFOAM, 2D-1](#openfoam-2d-1) |
| `openfoam/run_cylinder2d2.jl` | 2D-2 with OpenFOAM and the LBM | [OpenFOAM, 2D-2](#openfoam-2d-2) |
| `common.jl` | statistics, traffic model, environment record, JSON output | [Environment](#4-environment-record) |

Every run writes a JSON file (by default to `benchmark/results/`, named after the kind and the
UTC time) that holds the environment record, the settings and one entry per case.

## 0. General rules

These apply to every measurement in this document.

1. **A quiet machine.** Nothing else heavy runs on the machine (CPU or GPU) during a measurement:
   no other simulations, builds, test suites, agents or video calls. This is not a formality. In
   the development of this package, measurements taken while other worker sessions were computing
   on the same Mac moved by 10–20 % from run to run, in the worst case came out at about half the
   speed of a quiet run, and produced impossible orderings such as a turbulence model running
   faster than the same operator without it (see the remarks in `benchmark/README.md` and
   `scripts/19_turbulence_models.jl`). The result file records
   the load average at the start, at the end and before every round; a 1-minute load average above
   about 1 before the run starts means something else is running. Laptops run on mains power, in
   the default (not low-power) mode, with the lid open. Write anything unusual in the `note` field
   (`LBM_BENCH_NOTE` environment variable or the `note` keyword).
2. **What is timed.** Only the time stepping (`step!`). The construction of the simulation
   (geometry, allocation, initial state), compilation, post-processing and output are not timed.
   Diagnostics that the cost-per-accuracy cases need (forces, kinetic energy) are timed
   separately and reported as `diagnostics_s`, not added to the step time.
3. **Synchronization.** The clock stops after the device has finished. `step!` synchronizes the
   backend before it returns; codes that launch work asynchronously (JAX, PyTorch, CUDA) must be
   synchronized explicitly (`block_until_ready`, `torch.cuda.synchronize`, ...).
4. **Warm-up.** Before the first timed sample, untimed steps run to compile the kernels and touch
   all memory (`warmup = 10` steps for speed). The accuracy cases compile the kernels and the
   diagnostics on a small copy of the case first, so that the measured run starts from its initial
   state and every one of its steps is timed.
5. **Repetition and statistics.** Speed cases are measured in `rounds` interleaved rounds (every
   case once per round; every other round in reverse order) of `samples` samples each, by default
   3 × 5 = 15 samples. Interleaving spreads slow drifts of the machine (other load, heating) over
   all cases instead of penalizing the cases measured last. Every sample is converted to MLUPS, and
   the statistics are those of the per-sample MLUPS: report the **median and the best**, and the
   quartiles. The relative spread `(q3 − q1) / median` is in the result file; if it is above 10 %,
   find the cause (usually other load) and measure again rather than publishing. The raw sample
   times are kept in the order measured, with their round. Accuracy runs are long and are run once;
   repeat a run whose time looks out of line.
6. **Samples long enough.** A speed sample should take at least 0.1 s; increase the steps per
   sample otherwise (`mlups.jl` prints a warning). The defaults give 0.1–0.5 s on the machines
   measured so far.
7. **No tuning for the benchmark.** Use the package as a user would, with the defaults of a
   release (or a recorded commit). Settings that differ from the defaults are recorded.
8. **Record everything.** Every published number comes from a result file, with its environment
   record. Numbers that are not in a result file are not published.

## 1. Speed (MLUPS)

MLUPS = million lattice-node updates per second = `nodes × steps / time / 10⁶`. In this protocol
all nodes count, including solid ones. A code that reports fluid nodes only is converted to this
definition before comparison (and the conversion is written down).

### Cases

| Item | Setting |
|---|---|
| Lattices | D2Q9 and D3Q19. D3Q27 is optional (needed for the operators that require it). |
| Sizes | D2Q9: 1024² and 1000². D3Q19: 128³ and 120³. Power-of-two and other sizes are both measured, because cache-set conflicts can halve the CPU speed at power-of-two sizes (`scripts/13_cpu_performance.jl`). On GPUs with a large last-level cache the D2Q9 sizes can fit in it (one Float32 copy at 1024² is 38 MB; the RTX 4090 has 72 MB of L2), which shows as a fraction of copy above 1; there, also report a size several times the cache (for example 4096²) and say which result is the memory-bound one. |
| Collision | BGK (primary: every LBM code has it). TRT as the second case. Other operators only for internal comparisons. |
| Precision | Float32 on every backend; Float64 on the CPU and CUDA (Metal has no Float64). Storage and arithmetic in the same precision. |
| Streaming | Both `TwoGrid` (two arrays, pull) and `EsotericPull` (one array, in place). Other codes are compared with the pattern of the same kind (two arrays vs in place); see [Comparisons](#5-comparisons-with-other-codes). |
| Boundaries | Primary: fully periodic box (no boundary work, the pure kernel). Secondary: `:walls`, solid first and last layers in every direction but `x` (channel or square duct, halfway bounce-back on static walls). |
| Initial state | A small shear wave `u_x = 0.01 sin(2π y / n_y)` rather than a fluid at rest, so that the kernel does not run on exact zeros. ν = 0.05. |
| Steps per sample | CPU: 50 (D2Q9) and 20 (D3Q19). GPUs: 5 times as many. |
| Warm-up, statistics | 10 steps; 3 rounds × 5 samples (every other round in reverse order); median, best and quartiles of the per-sample MLUPS. |
| CPU threads | `julia -t auto` for the headline number (all logical cores; on Apple silicon Julia 1.12 counts the performance cores only, 4 on an M2, so the efficiency cores are not used); a sweep over 1, 2, 4, ... threads for scaling (add the physical core count with `LBM_BASELINE_THREADS` when it is not a power of two). The thread count is in the result file. |

### Memory traffic and bandwidth

The fused stream-and-collide kernel reads `Q` distributions and writes `Q` per node and step, and
reads the one-byte node flag. For periodic and static-wall domains it neither reads nor writes
density or velocity. The nominal traffic per node update (the data of one node, counted once) is
therefore

    B = 2 Q s + 1 bytes      (s = 4 for Float32, 8 for Float64)

for both streaming patterns: 73 B (D2Q9, Float32), 145 B (D2Q9, Float64), 153 B (D3Q19, Float32),
305 B (D3Q19, Float64). This is an idealized count of the data, not of the load and store
instructions the kernel issues (the halfway bounce-back selects between two candidate values) nor
of the actual DRAM traffic. The real traffic is higher by the write-allocate reads on CPUs (a write
to a line that is not in the cache first reads it, up to `Q s` more per node for `TwoGrid`) and by
neighbour reads that miss the cache. Next to solid nodes the count is not exact either. Use it as
the common yardstick it is, not as a measured quantity.

The effective bandwidth is `B × MLUPS × 10⁶` bytes/s. It is compared with a ceiling measured on
the same machine just before the cases: a plain copy between two 256 MiB arrays on the same
backend, timed both with a KernelAbstractions kernel (same programming model as the solver) and
with `copyto!`, counting the read and the write. The result file has both and uses the larger best
value as the ceiling for `fraction_of_copy`. The fraction is a guide, not a diagnosis. A fraction
near 1 is consistent with a kernel limited by memory bandwidth; a much lower fraction suggests that
something else (arithmetic, latency, occupancy, irregular access) limits it. A copy and an LBM
kernel differ in access pattern and cache use, so the fraction can even exceed 1. Establishing the
actual limit needs hardware counters or a profiler.

Other codes may count the traffic differently (with or without flags, or with a storage format of
fewer bytes per distribution). Compare bandwidths only after converting to the same definition,
and always compare MLUPS directly as well.

## 2. Cost per accuracy

Speed alone rewards fast but inaccurate methods. These cases measure the run time needed to reach a
given error against a reference value. For each run, record the error, the time in `step!`, the
number of nodes and the number of steps, and plot **error against time to solution** (log–log, one
line per code, backend and precision, points labelled with the resolution). A code is better at a
given accuracy if its line lies to the left.

### Reference values

Only reference values whose source has been checked (`docs/references.md`, checked 2026-12-13)
are used. The status words are those of `docs/references.md`.

| Case | Values used | Source | Status |
|---|---|---|---|
| 2D-1 | C_D = 5.57953523384, C_L = 0.010618948146 | FEATFLOW benchmark page, listing the spectral results of Nabh (1998) | official data (the FEATFLOW page was checked; Nabh's report was not seen) |
| 2D-1 | ranges C_D 5.57–5.59, C_L 0.0104–0.0110 | Schäfer & Turek (1996), Table 3 | original source |
| 2D-2 | C_Dmax = 3.22739, C_Lmax = 0.98658, C_Lmin = −1.02129, St = 0.30184 | FEATFLOW, New reference results (2014), file `bdforces_q2_lv6_dt4`, evaluated by us | computed from official data |
| TGV Re = 1600 | dissipation rate ε = −dE/dt (units U³/L) at t = 4, 6, 8, 9, 10, 12, 16: 0.0021, 0.0055, 0.0104, 0.0129, 0.0113, 0.0084, 0.0036; maximum 0.012858 at t = 8.97; E(10)/E(0) = 0.596 | HiOCFD reference data `spectral_Re1600_512.gdiag` (pseudo-spectral, 512³) | official data, checked on copies (the original host no longer serves the file; three third-party copies agree) |

The repository contains only the values above, not the full reference curve (2000 rows). The
tabulated ε values are given to four decimal places, so differences below about 5 × 10⁻⁵ are not
resolved. A comparison with the full curve needs the reference file; its licence has not been
checked, so it is not committed. Obtain it from one of the copies listed in `docs/references.md`
if needed.

### Schäfer–Turek 2D-1 (steady, Re = 20)

- **Set-up** as in `docs/src/tutorials/cylinder_benchmark.md`: D2Q9, channel 2.2 × 0.41 with the
  cylinder (diameter 0.1) at (0.2, 0.2), `N` nodes across the cylinder (`nx = 22N + 1`,
  `ny = 4.1N + 2`), parabolic inflow (velocity nodes), fixed density at the outflow, halfway
  bounce-back on the channel walls, interpolated bounce-back (linear Bouzidi) on the cylinder, TRT
  with the default magic parameter, Float64 on the CPU and CUDA (Float32 on Metal, recorded). The
  fluid starts with the inflow profile everywhere. C = 2F / (ρ Ū² D), forces by momentum exchange
  (`wall_force`).
- **Resolutions** N = 10, 20, 40, and 80 on GPUs. On the CPU, series A up to N = 40 only.
- **Inflow speed.** Two series. (A) Fixed Mach number: `umax = 0.06` at every N (τ grows with N).
  The error then levels off at the compressibility error of `umax = 0.06`: C_D is 1.3 % high at
  N = 40, and halving `umax` at N = 20 lowers it by about 1 % (`scripts/07_cylinder_drag.jl`).
  (B) Fixed τ: `umax = 0.6 / N` (τ = 0.56 at every N), for which the error keeps decreasing, but
  the steps per flow-through grow as N² and the node updates per flow-through as N⁴. Series A is
  the primary one; B shows what converged accuracy costs.
- **Stopping rule.** Run in chunks of one flow-through time (`nx / Ū` steps) and stop when C_D
  changes by less than 10⁻⁴ (relative) over one chunk, after at least 3 and at most 40 chunks.
  The forces are evaluated once per chunk (timed separately). Runs that do not meet the rule
  within the maximum are marked `converged = false`.
- **Error.** Relative error of C_D (primary) and of C_L, stored with their sign; plots and rankings
  use the absolute value. C_L is small (0.0106), so its relative error is large and sensitive; it
  is reported but not used for the ranking.
- **Known systematic differences.** The benchmark prescribes a do-nothing outflow; this code fixes
  the density at the outflow, which is not exactly the same condition. Other codes have their own
  outflow and inflow conditions; record them.

### 3D Taylor–Green vortex (Re = 1600)

- **Set-up** as in `scripts/15_cumulant_collision.jl` and `scripts/19_turbulence_models.jl`:
  periodic cube of `N³` nodes, `L = N / 2π`, `u = U (sin x cos y cos z, −cos x sin y cos z, 0)` with
  the matching pressure, `U = 0.05`, `ν = U L / 1600`. Time in units of `L / U`, run to `t = 20`.
- **Lattice and operators.** D3Q27 with BGK (the operator every code has) and `Cumulant` (the most
  robust operator of this package without a turbulence model). D3Q19 with BGK is allowed for
  codes without D3Q27 and is reported as such. BGK diverges at N = 32 and 64 on D3Q27 and runs at
  N = 128 (`scripts/19_turbulence_models.jl`). **A diverged run is a result**: it is kept in the
  result file (`completed = false`, with the time reached) and shown in the tables, not dropped.
  A run counts as diverged when the kinetic energy becomes non-finite or grows more than 1 % above
  its initial value (it can stay finite after blowing up).
- **Resolutions** N = 64 and 128 on the CPU (Float64); N = 64, 128, 192 and 256 on GPUs (Float32,
  and Float64 on CUDA where it fits; `streaming = EsotericPull()` if `TwoGrid` does not fit, which
  halves the memory of the distributions; recorded in the result).
- **Diagnostics.** The kinetic energy `E = ⟨|u|²⟩ / 2U²` about every `Δt = 0.25`. The samples
  fall on whole steps, so the exact time of each sample (`steps × U / L`) is recorded and used:
  ε is the difference quotient of consecutive samples, placed at their mid-time, and linearly
  interpolated to the reference times (likewise E at t = 10).
- **Error.** The maximum absolute difference of ε from the reference at the seven tabulated times
  (primary, units U³/L; also divided by the peak 0.012858), the relative error of the peak value,
  the error of the peak time (resolved only to Δt = 0.25) and the error of E(10)/E(0). Absolute
  rather than relative errors, because the tabulated values have four decimal places and
  ε(4) = 0.0021 has a rounding floor of about 2 %. Diverged runs have no errors.
- **Not compared.** Energy spectra, enstrophy-based dissipation and vortex structures (no checked
  reference for them in the repository).

## 3. Memory per node

- **Allocated bytes per node**: the device memory held by the simulation's arrays (distributions,
  the second grid of `TwoGrid`, flags, density, velocity, wall distances) divided by the number of
  nodes. For D3Q19 Float32 this is 169 B with `TwoGrid` and 93 B with `EsotericPull`, plus the
  padding that the library adds on the CPU. `mlups.jl` records it for every case.
- **Largest grid that fits**: device memory divided by the bytes per node (`max_nodes_estimate`
  and the edge of the largest square or cube, `max_edge_estimate`). For Metal the device memory is
  the recommended working-set size (memory is shared with the CPU).
- **Confirmation** (part of #112, on a quiet machine only): build and step the largest cube of the
  estimate, then 5 % larger, on the GPU, for D3Q19 Float32 with both streaming patterns, and record
  the largest that runs. Do not search for the limit while other work uses the same GPU: running
  out of memory can disturb it.
- Other codes: report their own figure the same way (allocated device memory / nodes, from the
  device's memory query before and after constructing the simulation), and the largest cube that
  runs. The difference of free memory includes memory pools and workspace that a code reserves, so
  it is not the same quantity as the array sizes above; record which one was measured. The largest
  cube that runs is the comparable figure.

## 4. Environment record

Every result file contains an `environment` object. The scripts fill in everything except `note`:

| Field | Content |
|---|---|
| `date_utc`, `git_commit`, `git_dirty` | when, and which code (a dirty tree is allowed only for development runs) |
| `os`, `arch`, `machine`, `cpu`, `cpu_threads_logical`, `cpu_cores`, `memory_bytes` | machine (`cpu_cores`: physical, performance and efficiency cores on macOS; sockets, cores, threads per core and NUMA nodes from `lscpu` on Linux) |
| `julia`, `julia_threads_default`, `julia_threads_interactive` | Julia and its threads |
| `ka_cpu_backend`, `ka_cpu_workers` | the KernelAbstractions CPU backend (POCL) and its worker count |
| `packages` | versions of LatticeBoltzmann, KernelAbstractions, JSON |
| `gpu.metal` | device name, working-set size, Metal.jl version |
| `gpu.cuda` | device name, compute capability, memory, driver and runtime versions, CUDA.jl version |
| `python` | for the Python codes (#113): Python version and the versions of the package, of JAX or PyTorch, and of CUDA as reported by them |
| `loadavg_start`, `loadavg_end` | 1-, 5- and 15-minute load averages |
| `note` | free text: power mode, other load, anything unusual |

No host name, user name or local path is recorded. For other codes, the comparison scripts write
the same fields, plus the code's name, version (release or commit), licence, build options
(compiler and flags for C++) and how it was installed.

## 5. Comparisons with other codes

### Rules

1. Same machine, same session, quiet machine, the same cases and sizes, the same precision.
   Measure the codes alternately (A, B, A, B, ...) rather than one after the other, like the rounds
   above.
2. Each code is run in two configurations when they differ: **matched** (as close as possible to
   the conditions of this protocol: lattice, operator, precision, boundaries) and **recommended**
   (the code's own defaults or documented fastest settings). Both are reported.
3. When a condition cannot be matched (an operator or boundary condition the code does not have, a
   different streaming pattern, compressed storage, a different outflow condition), run the
   closest configuration and write the difference next to the number. Do not leave such numbers
   out, and do not adjust them.
4. Use only the public interface and documented examples or benchmark scripts of the other code.
   Its code is not copied into this repository. Its licence and version are recorded.
5. Before installing or building another code, ask the user (issues #113–#115).
6. The same amount of work per step. Per-step output, computing and storing density and velocity
   every step, force evaluation and other diagnostics are switched off for speed runs in every
   code, unless the code cannot do without them (then it is written down).
7. The same synchronization. Time a block of many steps and synchronize once at its end, as
   `step!(sim, n)` does; do not synchronize after every step in one code and not in another.
8. The same arithmetic. Record compiler flags and settings that change the arithmetic: fast-math,
   FMA contraction, TF32 or other reduced-precision matrix modes (PyTorch, JAX), mixed precision,
   compressed storage. Comparisons are made at the same storage and arithmetic precision; other
   settings are reported as separate rows.
9. The same hardware resources. CPU comparisons use the same number of cores (physical cores,
   not hyper-threads, unless stated), with the thread or rank placement recorded; on Apple silicon,
   note whether efficiency cores are used. GPU runs note the clock or power limits if they were
   changed and run after the GPU has warmed up.
10. Failed runs. Diverged or not converged runs are shown in the tables but have no place in the
    ranking: a run that stopped early is not "fast".

### Codes

Licences were checked on 2026-12-13 against the repository metadata and licence files (GitHub,
GitLab). Statements marked "(README)" were checked in the code's README on the same date.
Statements marked *unverified* are from memory and must be checked in the code's documentation
before the comparison and corrected here.

| Code | Language, hardware | Licence | Notes on matching the conditions |
|---|---|---|---|
| XLB | Python; JAX, NVIDIA Warp and Neon backends (README) | Apache-2.0 | The README says the Warp backend gives the best single-GPU performance and that JAX GPU support is not available on macOS, so GPU comparisons run on the NVIDIA machine. KBC appears in its showcase; BGK and D2Q9/D3Q19/D3Q27 *unverified*. Compare the Warp backend (fastest) and the JAX backend (differentiable), both recorded. |
| Lettuce | Python, PyTorch; optional native CUDA extension (README) | MIT | Has a `lettuce benchmark` command (README); what it times must be checked before using its numbers. Operators (BGK, TRT, KBC, regularized) and lattices *unverified*. Measure with and without the native extension. |
| Palabos | C++, MPI; a GPU version *unverified* | AGPL-3.0 | CPU comparison with MPI at the same core count as our threads. Operators and boundary conditions *unverified*. Run only; no code is taken into this repository. |
| OpenLB | C++, MPI, GPU (CUDA) *unverified* | GPL-2.0-or-later | As Palabos. |
| WaterLily.jl | Julia; unsteady incompressible Navier–Stokes on a Cartesian grid, pressure Poisson equation by geometric multigrid, solid bodies by the Boundary Data Immersion Method, serial, multi-threaded CPU or GPU backends (README). Not LBM. | MIT | MLUPS is not comparable. Compare cost per accuracy only, on the cylinder cases of #115 (C_D at Re = 20, Strouhal number at Re = 100). State the differences: incompressible vs weakly compressible, and how the time step is chosen (adaptive from a CFL-type condition vs fixed by the lattice). Rules in [WaterLily.jl, cylinder in a uniform stream](#waterlilyjl-cylinder-in-a-uniform-stream). |
| OpenFOAM (openfoam.com, v2612) | C++, MPI; finite volumes on unstructured meshes, not LBM | GPL-3.0-or-later | MLUPS is not comparable. Compare cost per accuracy only, on 2D-1 and 2D-2 (#173). Rules in [OpenFOAM, 2D-1](#openfoam-2d-1) and [OpenFOAM, 2D-2](#openfoam-2d-2). Run only; the case files in `benchmark/openfoam/` are our own, nothing is copied from OpenFOAM's source or tutorials. |
| FluidX3D | OpenCL on GPUs and CPUs (repository description) | "Free for non-commercial use" (repository description); not an OSI licence | Its code is not read, run or ported (repository policy). Only its published numbers are quoted, with the source (URL, date, version) and labelled as published values. Its published numbers may use reduced-precision storage of the distributions (*unverified*); record the storage precision that the source states for each quoted number. |

### OpenFOAM, 2D-1

Written after the solver settings and the mesh had been chosen on development runs, and before the
timed runs. The script is `benchmark/openfoam/run_cylinder.jl`, the case `benchmark/openfoam/cylinder2d1/`.

- **Problem.** The geometry, viscosity, mean velocity and reference values of
  [2D-1](#schäferturek-2d-1-steady-re--20) in physical units, parabolic inflow at the inlet faces,
  `p = 0` and zero normal gradient of the velocity at the outlet. The initial velocity is the inflow
  profile everywhere, as in the LBM runs.
- **Method.** `simpleFoam` (steady, incompressible, laminar), second-order schemes, on a body-fitted
  `blockMesh` mesh. Five meshes, `n` = 8 to 128 cells per quarter of the cylinder, each with
  half the cell size of the one before. The settings are chosen on `n` = 32 and 64 and are then the
  same on every mesh; the settings tried are in a result file.
- **Stopping rule.** One flow-through time has no meaning for a steady solver. The counterpart is a
  window of 20 SIMPLE iterations: stop when C_D changes by less than 10⁻⁴ (relative) between
  two checks 20 iterations apart, after at least 3 checks. The iteration is found on a run that is
  continued to convergence (C_D of the last 100 iterations constant) and records C_D at
  every iteration. The timed runs do that number of iterations. Both errors, at the stop and
  converged, are reported, and a second set with 10⁻⁵, to show what the rule contributes.
- **Timing.** Wall time from the start of the iteration loop to the end of the last iteration, without
  reading the mesh, field output and force evaluation (as `step!` for the LBM). Mesh generation and
  domain decomposition are reported separately.
- **Hardware.** 1 process against 1 thread and 4 MPI processes against 4 threads, in `Float64` on both
  sides. Processes and threads are not pinned to the performance
  cores; their placement is left to the scheduler. The LBM in `Float32` and on the GPU is shown, labelled as such, and is not
  the like-for-like comparison.
- **Repetition.** Three rounds, OpenFOAM and the LBM alternating; in every round 3 runs of each
  OpenFOAM case (1 at `n` = 128) and 1 of each LBM case. The median is reported. Outside the rounds: the LBM on
  1 thread (3 runs, after them) and the LBM at N = 80 on Metal (1 run). (This sentence was added after
  the measurement.) The CPU times of the LBM were measured again after 0.6.0, without OpenFOAM in between: 3 runs for N ≤ 20 and
  1 run at N = 40, checked by two shorter samples.
- **Same accuracy.** A code reaches an error if its |C_D error| is at most that at one resolution and
  at every finer one, so that a sign change of the error is not counted as accuracy.

### OpenFOAM, 2D-2

Written after the solver settings, the mesh and the LBM cases had been chosen on development runs, and before the
measurement. The script is `benchmark/openfoam/run_cylinder2d2.jl`; the case is `cylinder2d1/` with the files of
`cylinder2d2/` copied over it.

- **Problem.** The channel of 2D-1 at Re = 100 (mean velocity Ū = 1 m/s, D = 0.1 m, ν = 10⁻³ m²/s): periodic vortex
  shedding with a period of 0.3313 s. Both codes start from the inflow profile everywhere and use the boundary
  conditions of the 2D-1 comparison.
- **Quantities.** The maximum of C_D, the maximum and the minimum of C_L, and the Strouhal number St = D / (Ū × period).
  A period runs from one upward zero crossing of C_L to the next (linear interpolation; a crossing less than half a
  period after the last one is skipped). The extrema are taken in every period from the parabola through the three samples around the
  peak, and are then averaged over the last 5 periods, as is the period. The same function evaluates both codes and the
  reference data. OpenFOAM is sampled every step, the LBM about 200 times per period.
- **Reference.** The finest FEATFLOW data (level 6, time step 1/1600), because they come with a series of
  levels and time steps that shows how far they are converged: from level 5 to 6 the four values change by 0.007 to 0.04 %, and
  from a time step of 1/400 to 1/1600 by at most 0.02 %. Errors below about 0.05 % are therefore not ranked. The
  ranges of Schäfer & Turek (1996) are too wide for this comparison and do not contain the C_Lmax of the finest data.
- **Error.** The largest magnitude of the four relative errors. A single quantity can cross the reference
  as the resolution grows (C_Lmax does); all four at once are less likely to. The four errors are tabulated too.
- **Periodic state.** Every run goes to t = 15 s (150 D/Ū, about 45 periods). It counts as periodic if none of the four
  quantities varies by more than 0.5 % over the last 5 periods; other runs are shown and marked. The time from which on every period
  stays within 0.5 % of the final values is reported.
- **Headline time: wall time per shedding period in the periodic state.** It does not depend on how long
  the transient is or on how it is started. Also reported: the wall time of the whole run to
  t = 15 s, the same physical time from the same initial state for both codes.
- **Timing.** Time stepping only, without force evaluation or output, continued from the end
  of the accuracy run: 1 to 5 periods per sample, 3 rounds, all cases once per round, OpenFOAM and the LBM alternating; the
  median is reported. The whole runs are done once. The OpenFOAM whole runs compute C_D and C_L in every step within the solver, so
  their time includes it; the LBM ones exclude it. Meshing and domain decomposition are reported separately.
- **Hardware.** 4 MPI processes against 4 threads in `Float64` is the like-for-like comparison; 1 process against 1 thread
  for the smaller cases (the CPU times of the LBM were measured again after 0.6.0, 3 rounds from the initial state, without
  OpenFOAM in between; added after the measurement: these LBM runs start from the initial state; the work per step is the same). The LBM in `Float32` and on the GPU is shown and labelled.
- **OpenFOAM settings.** `pimpleFoam`, second order in time and space, fixed time step proportional to the cell size, 0.004 s at `n` = 20 and
  on the coarser meshes. The settings tried are in a result file. The effect of halving the time step and of tighter solver
  tolerances is measured separately and reported next to the error. (Changed after the measurement: the first version said that the time step is halved with the cell
  size everywhere, and that these effects are smaller than the error, which does not hold at `n` = 30 and 40.)
- **Meshes.** `n` = 10, 20, 40 and 80 cells per quarter of the cylinder. (Added after the main measurement: `n` = 16 and 30, run
  and timed in the same way, so that the coarsest mesh that reaches an error is not up to twice finer than needed.)
- **LBM settings.** Defaults of the package (`TRT`, `TwoGrid`) in two series: (A) `umax = 0.06`, (B) `umax = 1.2/N`.
  A run with a higher inflow speed (N = 20, `umax = 0.1`), the only other setting tried that was both faster and closer to
  the reference at one N, is a separate row labelled "tuned".
- **Same accuracy.** As for 2D-1: a code reaches an error if its error is at most that at one resolution and at every
  finer one.
- **Local grid refinement** (part `refined`; written on 2027-01-02, before its measurement, when `RefinedSimulation` had been added). Problem, quantities,
  reference, error and timing as above. `RecursiveRegularized`, the only operator available there, and `AbsorbingOutflow`, in `Float64` on 4 threads. Cases: one box with
  N = 10, 20 and 30 on the coarse level, and two boxes with N = 10 and 20, each with `umax = 1.2 / N` for the N of the finest level; and one
  box with N = 20 at `umax = 0.06`. The size of the boxes was chosen on development runs, in which a box that covers the wake did
  not change the forces. All cases are reported, also those that diverge. Two runs on uniform grids with the same operator and outflow
  (N = 20 and 40) separate their effect from that of the refinement. OpenFOAM with `n` = 16, 20, 30 and 40 is run again in the same session, alternating with the LBM.

### OpenFOAM, sphere pack

Written after a trial on a smaller pack (32 spheres, duct 3D × 3D, `scripts/72_porous_sphere_pack.jl`), on which the settings of both codes were
chosen, and before the measurement. The trial had already shown that the LBM is faster there with meshing included.
The script is `benchmark/openfoam/run_porous.jl`, the OpenFOAM case `benchmark/openfoam/porous/`, the geometry and
the LBM case `benchmark/openfoam/porous_case.jl`.

- **Problem.** 90 spheres of diameter D at random positions, at least 0.8 D apart, so that neighbours overlap and form necks (a sintered
  pack), in a square duct 4D × 4D with no-slip walls. The pack is 4D long, with 1D of empty duct on both sides. A pressure
  difference drives a slow flow (Re = U D/ν about 0.008). Both codes read the same table of sphere centers.
- **Why not periodic.** The faces of a snapped mesh do not match across periodic sides, which would put OpenFOAM at a disadvantage.
- **Quantity.** The pressure drop at a given flow rate, `Δp D / (ν U)`, with U the mean velocity over the whole cross-section. The permeability
  is proportional to its inverse.
- **Reference.** None in the literature. It is estimated from the finest grids of both codes, which approach it in different ways; the
  spread between their extrapolations is reported as its uncertainty, and errors below it are not ranked.
- **Method, OpenFOAM.** `snappyHexMesh` on the exact spheres (no STL), refined at the spheres only, then `simpleFoam` with second-order schemes. The resolution
  is varied with the background mesh, at refinement level 2. In the trial, the refinement at the surface set
  the result; the refinement inside the pores, explicit feature lines along the necks and the settings of the snapping
  changed it by less than 0.5 %, and the solver settings by up to 2 %. On the pack of 90 spheres the scheme `corrected` diverged; `limited 0.5` is used on all meshes.
- **Method, LBM.** D3Q19, `TRT` with the default Λ, ν = 1/6, `TwoGrid`, interpolated walls (the default) and halfway walls. With interpolated walls the
  permeability depends on ν; runs with ν = 0.05, which was closer to the finer grids in the trial, are separate rows labelled "tuned".
- **Stopping rule.** Each case is first run far past the point where it settles, with the pressure drop recorded (OpenFOAM: 100 iterations, every
  iteration; LBM: 3000 steps, every 50). The timed runs do the number of iterations or steps after which the pressure drop stays
  within 10⁻³ of its last value.
- **Time.** Preparation and solution are reported separately, and their sum is the headline number. OpenFOAM: the wall time of `blockMesh`, `decomposePar`
  and `snappyHexMesh` (4 processes) with their start, then the wall time of the iteration loop. LBM: building the `Simulation` (solid nodes and wall
  distances), then the steps. Not included: starting Julia and compiling (reported once), starting `simpleFoam` and reading the mesh, `checkMesh`.
- **Hardware.** 4 MPI processes against 4 threads in `Float64` is the like-for-like comparison. The LBM on the GPU in `Float32` is shown and labelled.
- **Repetition.** Three rounds, OpenFOAM and the LBM alternating; the finest case of each series in the first round only. The median is reported.
- **Effort.** Lines of the case files and meshes or runs that failed are reported too.
- **Same accuracy.** As for 2D-1: a code reaches an error if its error is at most that at one resolution and at every finer one.

### WaterLily.jl, cylinder in a uniform stream

Written after development runs of both codes had shown their accuracy at Re = 20 and 100, and before the timed
measurement (issue #115). The scripts are in `benchmark/waterlily/`; `run_waterlily.jl` runs everything.

- **Problem.** A cylinder of diameter D in a uniform stream U, 2D: box 16 D x 8 D, the cylinder 4 D behind the inlet at mid
  height, periodic sides. Re = 20 (steady) and Re = 100 (vortex shedding). Chosen because both codes express it without
  additional code, not because it is an unbounded stream: the box changes C_D by more than 20 %.
- **The inlets differ.** LatticeBoltzmann.jl gives both velocity components at the inlet. WaterLily gives the normal one and
  has a zero normal gradient of the tangential one. In this box that changes C_D by 3 %. So **each code is
  compared with a reference for its own inlet**, computed with OpenFOAM on the same box (`openfoam_reference/`). A
  first comparison with one common reference gave WaterLily errors of 4 to 5 % that hardly fell with the resolution; they
  were the difference between the two problems.
- **The outlets differ too:** fixed density against a convective outflow. In OpenFOAM, the kind of outlet and a box twice
  as long change C_D by less than 0.01 % and the amplitude of C_L by less than 0.05 %.
- **Reference values** (uncertainty). Both velocity components given: Re = 20 C_D 2.5744 (0.01 %); Re = 100 mean C_D 1.5576
  (0.04 %), C_L amplitude 0.3772 (0.3 %), St 0.18485 (0.04 %), swing of C_D (max - min) 0.0235. Normal component given: Re = 20
  C_D 2.4911 (0.03 %); Re = 100 mean C_D 1.5053 (0.07 %), C_L amplitude 0.3640 (0.5 %), St 0.1811 (0.1 %), swing 0.0220.
- **Settings.** WaterLily: its defaults (QUICK, body smoothed over one cell, adaptive time step from its CFL condition, multigrid
  tolerance 2e-3), force from `total_force`. LatticeBoltzmann.jl: `TRT`, D2Q9, interpolated bounce-back, `TwoGrid`, at (D, U) =
  (16, 0.1), (16, 0.05), (32, 0.05), (64, 0.05). WaterLily: D = 16, 32, 64.
- **Pressure waves.** The inlet and the outlet of the LBM reflect pressure waves, and the package had no boundary condition
  that absorbs them. (Added after the measurement: `AbsorbingOutflow` of #220 does. The LBM cases were measured again with it and an inflow that
  rises over 100 U D/U, and are reported separately.) Its flow therefore starts from rest with an inflow that rises over 400 U D/U (U in lattice units), 3.6
  periods of the longest wave, and its coefficients are averages in time. WaterLily is incompressible and has no such waves; it
  starts impulsively. The rest of the waves shows in the swing of C_D, which is reported as a separate column.
- **Quantities at Re = 100.** Mean C_D, amplitude of C_L and St over the last 5 periods of a run to t = 150 D/U, sampled every
  0.05 D/U, by the function that evaluates the reference. The errors are shown one by one and not combined.
- **Time at Re = 20:** from the start to the steady state, which is reached when the means of C_D over two consecutive
  windows of 11 D/U (two periods of the longest wave at U = 0.05) differ by less than 0.1 %. C_D is sampled every
  0.25 D/U and this is part of the time. 3 rounds, the median. (Added after the measurement: the D = 16 cases were
  measured again in a separate run of 3 rounds, because one sample of the main run had been disturbed.)
- **Time at Re = 100:** wall time per D/U in the periodic state without force evaluation, over 11 D/U (2.75 for D = 64). 3 rounds,
  the median, both codes alternating. The start-up is not part of it; its triggers differ (a spot of cross flow in WaterLily, a pulse
  of cross flow at the inlet in the LBM).
- **Hardware.** One process per code, never both at work, 4 threads. Both use the KernelAbstractions CPU backend, and both
  keep 4.9 cores busy with 4 threads (CPU time over wall time, recorded). `Float64` and `Float32` on the CPU, `Float32` on the GPU
  (Metal).
- **Same accuracy.** A speed ratio at equal error is stated only where the errors of the two codes overlap; otherwise
  the errors and times stand next to each other.

## 6. Publishing the results

- Publish **all** measured cases, including those where LatticeBoltzmann.jl is slower or less
  accurate. A comparison table that only shows wins is not published.
- Keep **measured** values (by us, from a result file, on a named machine) and **published**
  values (quoted from another code's paper or website) in separate tables or clearly marked
  columns. Published values carry their source and are never mixed into our plots as if measured.
- Give the median and the best for every speed number, the machine, the backend, the precision
  and the streaming pattern, and the commit or version of each code.
- Write down every condition that could not be matched (section 5) next to the affected numbers.
- Commit the result files (`benchmark/results/`) that a published table or plot is made from, and
  name them in the text.
- Numbers measured on a busy machine are not published, even with a remark. Measure again.

## 7. Running the scripts

The whole baseline of a machine (speed on every backend, the CPU thread sweep and the cost-per-accuracy
studies with the resolutions above) runs with one command from the repository root:

```sh
julia --project=scripts -t auto benchmark/run_baseline.jl
```

`benchmark/README.md` lists its environment variables (parts, backends, thread counts, output
directory, note, and a quick smoke test) and the files it writes.

The scripts can also be used one by one, in an environment with LatticeBoltzmann, KernelAbstractions
and JSON (and Metal or CUDA to measure a GPU), for example `julia --project=scripts -t auto`:

```julia
include("benchmark/mlups.jl")        # speed, bandwidth and memory for all default cases
include("benchmark/accuracy.jl")     # 2D-1 (N = 10, 20, 40) and TGV (N = 64, 128) on the CPU
```

Set `MLUPS_NO_AUTORUN = true` or `ACCURACY_NO_AUTORUN = true` before `include` to load the
functions without running them, then call `run_mlups`, `run_cylinder` and `run_tgv` with other
settings, for example:

```julia
run_mlups(; rounds = 5, boundaries = (:periodic, :walls))
run_cylinder(; Ns = (10, 20, 40, 80), umax = N -> 0.6 / N, T = Float32, backend = CUDABackend())
run_tgv(; Ns = (64, 128, 192, 256), T = Float32, backend = MetalBackend())
```

Each call prints a table and writes a JSON file (pass `output = nothing` to write none, or a path).
