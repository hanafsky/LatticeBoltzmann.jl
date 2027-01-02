```@meta
CurrentModule = LatticeBoltzmann
```

# Performance

This page collects the speed measurements of the package: how they are made, what a single CPU or
GPU reaches, what two GPUs reach with MPI, and what is still open. Every number here comes from
[`benchmark/README.md`](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/benchmark/README.md)
or from a result file in `benchmark/results/` that is named next to it; the full tables (every
case, the best samples, the spreads and the environment of each run) are there.

## How speed is measured

The measurement rules are fixed in
[`benchmark/PROTOCOL.md`](https://github.com/hanafsky/LatticeBoltzmann.jl/blob/main/benchmark/PROTOCOL.md),
written before the measurements. In short:

- **MLUPS** (million lattice updates per second) is `nodes × steps / time / 10⁶`. All nodes count,
  solid ones included. Only [`step!`](@ref) is timed; it synchronizes the device before it returns.
- **Statistics.** After 10 untimed warm-up steps, every case is measured in 3 interleaved rounds of
  5 samples (every other round in reverse order). The tables give the **median** (and, where
  shown, the best) of the 15 samples. If the spread `(q3 − q1) / median` is above 10 %, the cause
  is looked for and the case measured again; such rows are marked † below.
- **Cases.** D2Q9 at 1024² and 1000², D3Q19 at 128³ and 120³ (power-of-two and other sizes, because
  cache-set conflicts can slow the CPU at power-of-two sizes); BGK and TRT; `Float32` everywhere and
  `Float64` on the CPU and CUDA; `TwoGrid` and `EsotericPull`; a fully periodic box (the pure
  kernel) and a box with walls. With walls the medians stayed within 5 % of the periodic box on
  the Apple M2 (except one bimodal Metal case) and within 1.6 % on the RTX A2000 Laptop GPU.
- **A quiet machine.** Nothing else heavy runs during a measurement; the load average is recorded
  in every result file. Numbers measured on a busy machine are not published.

### The copy-bandwidth ceiling

The fused stream-and-collide kernel reads `Q` distributions and writes `Q` per node and step, and
reads a one-byte node flag. The nominal traffic per node update is therefore

```text
B = 2 Q s + 1 bytes      (s = 4 for Float32, 8 for Float64)
```

that is 73 B for D2Q9 `Float32`, 145 B for D2Q9 `Float64`, 153 B for D3Q19 `Float32`, 305 B for
D3Q19 `Float64` and 217 B for D3Q27 `Float32`, for both streaming patterns. `B × MLUPS × 10⁶` is
the effective bandwidth, and "% copy" in the tables below divides it by the bandwidth of a plain
copy between two 256 MiB arrays, measured on the same device just before the cases (the better of
a KernelAbstractions kernel and `copyto!`). A kernel near 100 % is limited by memory bandwidth.
The traffic is a nominal count, so a fraction somewhat above 100 % is possible; far above 100 %
means the data stayed in a cache.

### Running the benchmark

From the repository root, in an environment with LatticeBoltzmann, KernelAbstractions and JSON
(and Metal or CUDA to measure a GPU):

```sh
LBM_BENCH_QUICK=1 julia --project=<env> -t auto benchmark/run_baseline.jl   # smoke test, minutes
julia --project=<env> -t auto benchmark/run_baseline.jl                      # the whole baseline
```

The whole baseline (speed on every backend, a CPU thread sweep and two cost-per-accuracy studies)
takes about 2–2.5 hours on an Apple M2 and about 5.3 hours on the RTX A2000 Laptop machine below.
`LBM_BASELINE_PARTS=mlups` runs the speed part alone, `LBM_BENCH_BACKENDS=CUDA` restricts the
backends, and `LBM_BENCH_NOTE` stores a remark (machine, power mode) in every result file. One
case can be measured on its own:

```julia
MLUPS_NO_AUTORUN = true
include("benchmark/mlups.jl")
measure_mlups(D3Q19(), (120, 120, 120); collision = TRT(ν = 0.05), streaming = EsotericPull())
```

`benchmark/mpi_weak_scaling.jl` measures several GPUs with MPI; see [Checks and weak scaling](@ref).

## Single-device speed

The machines:

| Machine | Device | Copy bandwidth | Software | Result file |
|---|---|---:|---|---|
| Apple M2 (Mac mini, 4 performance + 4 efficiency cores, 24 GB) | CPU, 4 threads (`-t auto`) | 78.6 GB/s | Julia 1.12.5, LatticeBoltzmann 0.2.0 | `mlups-20261213-232859.json` |
| same | Metal | 89.4 GB/s | Metal.jl 1.13.0 | same file |
| An NVIDIA RTX A2000 Laptop GPU (4 GiB, Intel Core i7-11370H, WSL2) | CUDA | 156.9 GB/s | Julia 1.13.3, CUDA.jl 6.6.0, LatticeBoltzmann 0.2.0 | `mlups-20261214-053717.json` |
| A rented RTX 4090 (cloud GPU; 24 GiB, 72 MB of L2 cache) | CUDA | 906 GB/s | Julia 1.12.7, CUDA.jl 6.6.0, LatticeBoltzmann 0.3.0 | `mlups-20261217-130011.json` |

The tables show the median / best MLUPS of selected rows, periodic box; every case is in the result
file and in `benchmark/README.md`.

**Apple M2, CPU, 4 threads** (`benchmark/README.md`, "Baseline on Apple M2", Speed):

| Lattice | Size | Op | T | TwoGrid | % copy | EsotericPull | % copy |
|---|---|---|---|---|---|---|---|
| D2Q9 | 1000² | BGK | Float32 | 341 / 343 | 32 % | 282 / 285 | 26 % |
| D2Q9 | 1000² | TRT | Float32 | 281 / 293 | 26 % | 251 / 254 | 23 % |
| D2Q9 | 1000² | BGK | Float64 | 159 / 162 | 29 % | 127 / 128 | 23 % |
| D2Q9 | 1000² | TRT | Float64 | 145 / 147 | 27 % | 174 / 176 | 32 % |
| D3Q19 | 120³ | BGK | Float32 | 101 / 113 | 20 % | 126 / 132 | 25 % |
| D3Q19 | 120³ | TRT | Float32 | 90 / 107 | 18 % | 113 / 116 | 22 % |
| D3Q19 | 120³ | BGK | Float64 | 63 / 64 | 24 % | 57 / 57 | 22 % |
| D3Q19 | 120³ | TRT | Float64 | 57 / 59 | 22 % | 76 / 79 | 29 % |

With all 8 cores (`-t 8`) the CPU is faster still; see [CPU kernels and threads](@ref).

**Apple M2, Metal, `Float32`** (same section and file):

| Lattice | Size | Op | TwoGrid | % copy | EsotericPull | % copy |
|---|---|---|---|---|---|---|
| D2Q9 | 1000² | BGK | 1229 / 1232 | 100 % | 1210 / 1214 | 99 % |
| D2Q9 | 1000² | TRT | 1226 / 1230 | 100 % | 1208 / 1212 | 99 % |
| D3Q19 | 120³ | BGK | 588 / 591 | 101 % | 586 / 589 | 100 % |
| D3Q19 | 120³ | TRT | 588 / 591 | 101 % | 585 / 588 | 100 % |

At 128³ with `TwoGrid`, Metal D3Q19 is bimodal (medians 465–528, best 569–585 MLUPS in repeated
runs); use 120³ or `EsotericPull` for stable timings of that size.

**NVIDIA RTX A2000 Laptop GPU, CUDA** (`benchmark/README.md`, "Baseline on an NVIDIA GPU", Speed):

| Lattice | Size | Op | T | TwoGrid | % copy | EsotericPull | % copy |
|---|---|---|---|---|---|---|---|
| D2Q9 | 1000² | BGK | Float32 | 2248 / 2254 | 105 % | 2214 / 2239 | 103 % |
| D2Q9 | 1000² | TRT | Float32 | 2249 / 2254 | 105 % | 2233 / 2239 | 104 % |
| D2Q9 | 1000² | BGK | Float64 | 314 / 318 † | 29 % | 312 / 313 | 29 % |
| D2Q9 | 1000² | TRT | Float64 | 218 / 218 | 20 % | 220 / 220 | 20 % |
| D3Q19 | 120³ | BGK | Float32 | 1073 / 1074 | 105 % | 1069 / 1071 | 104 % |
| D3Q19 | 120³ | TRT | Float32 | 1069 / 1070 | 104 % | 1070 / 1072 | 104 % |
| D3Q19 | 120³ | BGK | Float64 | 141 / 141 | 27 % | 145 / 145 | 28 % |
| D3Q19 | 120³ | TRT | Float64 | 102 / 103 | 20 % | 106 / 106 | 21 % |

The 8-thread CPU of the same machine ran D3Q19 120³ BGK `Float32` at 66 MLUPS (25–42 % of its
37.5 GB/s copy bandwidth over all cases, with large spreads).

**A rented RTX 4090 (cloud GPU), CUDA** (`benchmark/README.md`, "CUDA speed on an RTX 4090"):

| Lattice | Size | Op | T | TwoGrid | % copy | EsotericPull | % copy |
|---|---|---|---|---|---|---|---|
| D3Q19 | 128³ | BGK | Float32 | 5986 / 6019 | 101 % | 5980 / 5999 | 101 % |
| D3Q19 | 120³ | BGK | Float32 | 5965 / 5990 | 101 % | 5931 / 5950 | 100 % |
| D3Q19 | 120³ | TRT | Float32 | 5933 / 5943 | 100 % | 5936 / 5941 | 100 % |
| D3Q19 | 120³ | BGK | Float64 | 1380 / 1381 | 46 % | 1421 / 1421 | 48 % |
| D3Q19 | 120³ | TRT | Float64 | 1013 / 1013 | 34 % | 1041 / 1041 | 35 % |
| D2Q9 | 1000² | BGK | Float32 | 29647 / 29739 ‡ | 239 % | 36508 / 36691 ‡ | 294 % |

‡ One `Float32` copy of the D2Q9 distributions at 1024² is 38 MB (at 1000² slightly less), below the
72 MB L2 cache of this GPU, so the protocol's D2Q9 sizes measure the cache, not the memory (188–308
% of the copy bandwidth), and are not comparable with GPUs of a small L2 cache. On grids several
times the cache, D2Q9 BGK `Float32` ran at **12 591 MLUPS at 2048² and 12 675 at 4096² with
`TwoGrid`, 12 566 and 12 655 with `EsotericPull`**, about 920 GB/s or 101–102 % of the copy
bandwidth (measured separately, outside the protocol: median of 5 samples, not in a result file).
The 16-bit storage study measured the same case under the protocol at 4096²: 12 404 MLUPS with
`TwoGrid` and 12 381 with `EsotericPull` (`storage16-CUDA-20261217-205226.json`, copy bandwidth 879
GB/s in that run; see [16-bit storage](@ref)).

What the tables show:

- **GPUs in `Float32` are limited by memory bandwidth.** Metal, the RTX A2000 Laptop GPU and the
  RTX 4090 all reach 97–105 % of their copy bandwidth for D2Q9 and D3Q19 (the 4090 for D2Q9 on
  grids beyond its L2 cache). TRT costs nothing over BGK, the two streaming patterns run at the same
  speed, and D2Q9 / D3Q19 ≈ 2.1, the ratio of the traffic per node. Across GPUs the speed follows
  the copy bandwidth: D3Q19 `Float32` is 5.6× faster on the RTX 4090 than on the RTX A2000 Laptop
  GPU (5986 against 1073 MLUPS for BGK 128³ `TwoGrid`), close to the ratio of the copy bandwidths
  (5.8×).
- **`Float64` on these consumer GPUs is limited by arithmetic**: 20–30 % of the copy bandwidth on
  the RTX A2000 Laptop GPU and 33–49 % on the RTX 4090, both of which run `Float64` at 1/64 of
  their `Float32` rate (on the RTX A2000 Laptop GPU this is the probable cause; it was not
  confirmed with a profiler). TRT, which has more arithmetic, runs at 0.68–0.73 of the BGK speed in
  `Float64` on the RTX A2000 Laptop GPU. Use `Float32` on such GPUs unless the problem needs
  `Float64`. Data-centre GPUs with a high `Float64` rate have not been measured.
- **The CPU is not limited by memory bandwidth**: 18–32 % of the copy bandwidth on the M2 with 4
  threads; see [CPU kernels and threads](@ref).

## Fewer bytes per update: 16-bit storage

Since the GPU kernels are limited by memory traffic, storing the distributions in 16 bits
(`storage = Float16`, `FP16S` or `FP16C`, with `Float32` arithmetic) makes them faster. On the
RTX 4090 the measured cases run 1.55–2.22× faster than with `Float32` storage (D2Q9 4096² at
1.97–1.99×, up to 24 713 MLUPS; `FP16C` in D3Q19 `TwoGrid` gains least, because its conversion is
no longer hidden behind the memory traffic). On the Apple M2 with Metal the gain is 1.13–1.63×,
because there the 16-bit kernels reach only 68–80 % of the copy bandwidth (`FP16C` 55–62 %). The
full speed table, the accuracy tests and where 16-bit storage cannot be used are in
[16-bit storage](@ref) (`storage16-Metal-20261217-200928.json`,
`storage16-CUDA-20261217-205226.json`).

## Collision operators and speed

On a GPU in `Float32`, where the memory traffic sets the speed, the choice of the collision operator
changes the speed little. Earlier measurements on the RTX A2000 Laptop GPU (before the protocol; no
result files, for reference only) gave D2Q9 1024² at 2230 MLUPS with `BGK`, 2240 with `Cumulant` and
2231 with `RecursiveRegularized`, and D3Q27 96³ at 758 with `BGK`, 751 with `RecursiveRegularized`
and 635 with `Cumulant`. Under the protocol, the 3D Taylor–Green study ran D3Q27 at 128³ in
`Float32` at 730 MLUPS with `BGK` (101 % of the copy bandwidth) and 603 with `Cumulant` on that GPU;
on the M2 with Metal the same study ran D3Q27 at 274–298 MLUPS (about 70 % of the copy
bandwidth). In `Float64` on the RTX A2000 Laptop GPU, `Cumulant` ran at only 39–46 MLUPS (11–13 %
of the copy bandwidth), against 96–104 for `BGK` (`benchmark/README.md`, the two sections "Cost per
accuracy: 3D Taylor–Green vortex").

In the kernel tuning runs on the RTX 4090, D3Q27 at 128³ ran at 3444 MLUPS with `BGK` and 3443
with `Cumulant`, 96 % of the copy bandwidth ([Kernel tuning](@ref); printed only, not in a result
file). On the CPU, which is limited by arithmetic, the operators differ more. Which operator to
use for accuracy and stability is in [Choosing a collision operator](@ref); how the GPU kernels
read the bounce-back values, and the tuning that was tried and not adopted, in
[Kernel tuning](@ref).

## Weak scaling over two GPUs (MPI)

[`DistributedSimulation`](@ref) on a rented machine with two RTX 4090 (cloud GPU) on PCIe, without
NVLink or peer-to-peer access. Open MPI 5.0.6 built with CUDA support, Julia 1.12.7, `Float32`, TRT,
`TwoGrid`, 200 timed steps. Each rank holds the same block; the 2-rank runs split axis 1.
Efficiency is the per-rank MLUPS of 2 ranks over the MLUPS of 1 rank (the mean of two runs), and
"halo" is the time of the halo exchange alone, timed separately, relative to a step
(`benchmark/README.md`, "Multi-GPU weak scaling on 2× RTX 4090"; raw lines in
`mpi-weak-scaling-CUDA-20261218.txt`):

| Lattice | Block per rank | 1 rank (MLUPS) | 2 ranks, host-staged | 2 ranks, direct (GPU-aware) |
|---|---|---|---|---|
| D2Q9 | 4096² | 12 292 | 23 043 total, 93.7 %, halo 5.2 % | 22 710 total, 92.4 %, halo 6.4 % |
| D3Q19 | 256³ | 5 898 | 8 299 total, 70.4 %, halo 29.8 % | 7 525 total, 63.8 %, halo 35.2 % |

- Every run matched a single-domain run bit for bit.
- Staging the halos through the host was faster than passing device buffers to the CUDA-aware MPI:
  without peer-to-peer access, the MPI library copies through the host anyway, with more overhead.
  On GPUs with NVLink or PCIe peer access the direct path is expected to win; this was not measured.
- **D3Q19 loses 30–35 % of a step to the halo exchange**: a face of 256² nodes carries 5 directions
  (1.3 MB per side), and the exchange does not yet overlap with the update of the interior.
  Overlapping them is tracked in
  [issue #196](https://github.com/hanafsky/LatticeBoltzmann.jl/issues/196).

How to set up and run several GPUs is in [Multi-GPU](@ref).

## CPU kernels and threads

On the CPU the same KernelAbstractions kernels are compiled through PoCL. They use only 18–37 % of
the copy bandwidth (M2, 4 and 8 threads; `benchmark/README.md`, "CPU kernels and thread count on the
Apple M2", issue #119):

- **Where the time goes.** PoCL vectorizes across the nodes in `x` and the arithmetic is vectorized,
  but every upstream distribution and flag is loaded lane by lane, because the periodic wrap of the
  upstream index hides that the addresses are contiguous; registers also spill heavily.
- **Open boundaries, moving walls and interpolated walls.** Their updates branch, and a kernel with branches
  is not vectorized. With `TwoGrid`, a step on the CPU therefore first runs the branch-free kernel on all
  nodes, then the general kernel again on the open-boundary nodes and, if any wall moves or is interpolated, on all
  nodes next to walls. The results are the same bit for bit. Up to 0.6.0 the general kernel ran on every node; the step
  in two passes (since 0.6.1) is 1.1–3.2× faster in `Float64` and 1.8–3.9× in `Float32` (M2, 4 threads, open
  channels, D2Q9, D3Q19 and D3Q27; `scripts/70_cpu_two_pass.jl`). Grids below 4096 nodes keep the single pass, and so do
  domains with few fluid nodes (roughly under two thirds of the nodes in `Float64`, one third in `Float32`), where it is
  usually faster. `EsotericPull` and GPUs are not affected.
- **A plain Julia loop was tried and not adopted.** With `x` innermost and the wrap done once per
  row, the loads become vector loads and the result is bit-for-bit the same, but the gain is small,
  because the bound is the arithmetic per node: 1.24–1.38× for D2Q9 `Float32`, 0.96–1.47× for D3Q19
  `Float32`, 1.07–1.30× for D2Q9 `Float64`, and slower for D3Q19 `Float64` (0.72–0.99×). That is
  mostly below the 1.3× set as the threshold, so the library keeps the KernelAbstractions kernel on
  the CPU.
- **This array layout cannot reach the copy bandwidth anyway.** The kernel moves `2Q` streams at
  once, and a copy split over 1, 9 and 19 concurrent streams runs at 74, 48 and 27 GB/s on one
  thread. A kernel that only moves the distributions (no flags, no arithmetic) reaches 59 % of the
  copy for D2Q9 `Float32` and 44–46 % for D3Q19 `Float32` with 4 threads; the current kernel is at
  54 % (D2Q9) and 43–49 % (D3Q19 `Float32`) of that.
- **Skipping the force term when there is no force** was the one large lever in the prototype
  (1.6–1.9× for D2Q9 BGK `Float32`), but it is not bit-identical (it can change the sign of exact
  zeros). Tried in the kernels themselves, it was dropped: no change on Metal, 0.57–1.70× on the
  CPU, and wrong results for D3Q19 open boundaries on Linux x86_64 CI (`CHANGELOG.md`, 0.5.0;
  pull request #198).

**Use all cores.** On Apple silicon, Julia 1.12's `-t auto` starts one thread per performance core
(4 on an M2). With `julia -t 8` the efficiency cores join; PoCL hands its many work-groups to
whichever thread is free, so the slower cores do not hold up the fast ones. Median MLUPS on the M2
(`mlups-CPU-t4-20261218-072241.json`, `mlups-CPU-t8-20261218-073331.json`; D3Q19 from
`mlups-CPU-D3Q19-t4-20261218-093153.json` and `mlups-CPU-D3Q19-t8-20261218-094605.json`):

| Case | T | Streaming | `-t 4` | `-t 8` | 8 / 4 |
|---|---|---|---|---|---|
| D2Q9 1000² BGK | Float32 | TwoGrid | 339 | 365 | 1.08 |
| D2Q9 2048² BGK | Float32 | TwoGrid | 289 | 379 | 1.31 |
| D2Q9 1000² BGK | Float64 | TwoGrid | 161 | 199 | 1.23 |
| D2Q9 1000² BGK | Float32 | EsotericPull | 284 | 381 | 1.34 |
| D3Q19 128³ BGK | Float32 | TwoGrid | 113 | 148 | 1.31 |
| D3Q19 120³ BGK | Float32 | EsotericPull | 127 | 158 | 1.25 |
| D3Q19 120³ TRT | Float64 | EsotericPull | 78 | 101 | 1.30 |

Over all cases with spreads of 10 % or less, 8 / 4 is 1.08–1.49. One case was slower with 8
threads in both runs (D3Q19 128³ BGK `Float64` `TwoGrid`: 69 MLUPS with 4, 63 and 64 with 8, all
with spreads above 10 %). On the Intel Core i7-11370H of the RTX A2000 Laptop machine (4 cores, 8
hardware threads), going from 4 to 8 threads adds only the second hardware thread of each core and
gave 0.84–1.22×, so there it does not reliably help. See also [Troubleshooting](@ref).

The CPU arrays are padded against cache-set conflicts, so power-of-two sizes run about as fast as
others (on the M2, 1024² and 128³ as fast as 1000² and 120³). The padding constants are tuned to the
M2 and have not been measured on x86 CPUs.

## Compared with OpenFOAM

MLUPS says nothing about how long a given accuracy takes. This was measured against OpenFOAM on one steady and one
unsteady flow past a cylinder and on the flow through a pack of sintered spheres. **On the CPU, OpenFOAM is faster for both cylinders**: far faster on the steady one, by a factor of 1.5
to 4.6 on the unsteady one at errors above 1.5 % (default settings), and by more at higher accuracy. **For the porous pack this package reaches the same result 7 to 10 times sooner**, because it needs no mesh.

As a rule of thumb from these three cases: a simple body that a structured mesh fits well is a case for OpenFOAM; a complicated geometry whose mesh costs more than the solution is a case for this package.

![Error against wall time of OpenFOAM and LatticeBoltzmann.jl for the steady case 2D-1 and the unsteady case 2D-2](../assets/openfoam_error_time.svg)

### Steady flow (2D-1)

On the steady Schäfer–Turek case 2D-1 (flow past a
cylinder in a channel, Re = 20) the time to the same error of the drag coefficient was measured against OpenFOAM
v2612 (`simpleFoam`, body-fitted mesh) on the Apple M2, both in `Float64`, 4 processes against 4 threads:

| LatticeBoltzmann.jl | C_D error | Time | OpenFOAM | C_D error | Time |
|---|---|---:|---|---|---:|
| 9 503 nodes | 1.89 % | 2.23 s | 640 cells | 1.17 % | 0.037 s |
| 37 044 nodes | 0.52 % | 24.0 s | 2 560 cells | 0.30 % | 0.065 s |
| 146 246 nodes | 0.117 % | 245 s | 10 240 cells | 0.068 % | 0.21 s |

**OpenFOAM is faster by a factor of about 60 to 1150**, more so the higher the accuracy, and it is also faster than this
package on the M2's GPU (`Float32`: 0.61, 3.91 and 38.3 s for the same three runs). For a case like
this one, use a steady solver. The reasons are the method and the mesh: OpenFOAM iterates directly to the
steady state on a mesh graded towards the cylinder, while the LBM marches through the transient in small explicit steps on a uniform grid.
The times leave out meshing (under 0.3 s for these meshes) and the construction of the simulation. The case takes 28 lines
here and 276 in 11 files for OpenFOAM.

### Vortex shedding (2D-2)

At Re = 100 the flow is periodic and both codes must follow it in time. The error is the largest of the relative errors of
the maximum of C_D, the maximum and minimum of C_L, and the Strouhal number; the time is the wall time per shedding period
(`pimpleFoam`, otherwise as above; next to each LBM run the coarsest OpenFOAM mesh that is at least as accurate):

| LatticeBoltzmann.jl | Error | Time, CPU | Time, M2 GPU (`Float32`) | OpenFOAM | Error | Time, CPU |
|---|---|---:|---:|---|---|---:|
| 37 044 nodes | 4.9 % | 0.45 s | 0.075 s | 4 080 cells | 1.9 % | 0.31 s |
| 82 625 nodes | 1.6 % | 2.12 s | 0.31 s | 9 180 cells | 0.56 % | 1.02 s |
| 146 246 nodes | 0.73 % | 6.17 s | 0.98 s | 9 180 cells | 0.56 % | 1.02 s |
| 327 608 nodes | 0.27 % | 34.4 s | 4.8 s | 16 320 cells | 0.21 % | 1.99 s |

**OpenFOAM is 1.5 to 2 times faster in the first two rows, 6 times in the third and 17 times in the last.** Its small errors in the last two rows partly come
from errors that cancel; against the next finer mesh each time (16 320 cells, 1.99 s; 65 280 cells, 22.6 s) the factors are 3 and 1.5. On the GPU, this package is faster than OpenFOAM on
the CPU in the first two rows, equal in the third and slower in the last; that compares different hardware and precision.
The flow also takes about twice as long to become periodic here (8–10 s against about 4 s of physical time), which these times leave out.
In the runs above the inflow speed falls with the grid spacing; at a fixed speed (`umax = 0.06`) the error stops at 2.2 % because of the Mach number.

With [Local grid refinement](@ref), the same comparison (CPU; the operator is `RecursiveRegularized`, and OpenFOAM was timed again in the same session):

| LatticeBoltzmann.jl, nodes across the cylinder | Error | Time | OpenFOAM | Error | Time |
|---|---|---:|---|---|---:|
| 10, box with 20 | 5.5 % | 0.19 s | 4 080 cells | 1.9 % | 0.30 s |
| 10, boxes with 20 and 40 | 2.7 % | 0.80 s | 4 080 cells | 1.9 % | 0.30 s |
| 30, box with 60 | 0.70 % | 9.07 s | 9 180 cells | 0.55 % | 1.03 s |
| 20, boxes with 40 and 80 | 0.32 % | 8.86 s | 16 320 cells | 0.21 % | 1.93 s |

At about 0.3 % the refinement makes this package about 4 times faster than its uniform grid, and at 1.5 to 3 % it gains nothing over `TRT` on a uniform grid. OpenFOAM remains faster below
about 3 %. All eight runs, including one that looks better through errors that cancel, are in `benchmark/README.md`.

The CPU times of this package in both tables are those of 0.6.1, in which a step with open boundaries or interpolated walls is
faster on the CPU with the same results (see [CPU kernels and threads](@ref)). 0.6.0 took 3.06, 32.7 and 561 s in the
steady case and 0.63, 2.96, 14.1 and 88 s here.

### Flow through a sintered sphere pack

90 overlapping spheres of diameter D in a square duct, slow flow driven by a pressure difference. The quantity is the pressure drop at a given flow rate (its inverse is
proportional to the permeability). The time includes the preparation: meshing with `snappyHexMesh` for OpenFOAM, building the `Simulation` here. Apple M2, `Float64`, 4 processes against 4 threads, default (interpolated) walls:

| OpenFOAM | Pressure drop | Preparation + solution | LatticeBoltzmann.jl | Pressure drop | Preparation + solution |
|---|---:|---:|---|---:|---:|
| 225 484 cells | 6192 | 24 + 3.0 s | 8 nodes per D | 5987 | 0.6 + 1.0 s |
| 443 510 cells | 6466 | 51 + 7.1 s | 12 nodes per D | 6429 | 1.4 + 5.4 s |
| 1 116 577 cells | 6644 | 111 + 20 s | 16 nodes per D | 6643 | 2.7 + 10.7 s |
| 2 119 875 cells | 6770 | 216 + 44 s | 24 nodes per D | 6858 | 6.4 + 42 s |

- **At the same pressure drop this package is 7 to 10 times faster in total** (its times interpolated between the grids). Counted by whole grids, the factor for a given error is between 3 and 10.
- **The advantage is the mesh, not the solver.** The solutions alone take 0.8 to 1.8 times as long in OpenFOAM. If you solve many flows on one mesh, most of the advantage is gone.
- **There is no literature value.** The reference, 7070 ± 1.7 %, comes from extrapolating the finest grids of both codes, so errors below about 2 % cannot be ranked.
- **On the M2's GPU** (`Float32`) the four runs of this package take 1.2, 3.3, 6.8 and 21 s in total.
- **For a permeability, use `wall_interpolation = CentralInterpolation()`** ([Viscosity and the wall position](@ref)). The default walls make the pressure drop depend on the viscosity in lattice units and leave it
  about 6 % too low with 16 nodes per diameter. The central ones were added because of this comparison (in 0.6.2) and measured afterwards:

| Nodes per D | Pressure drop | Preparation + solution, CPU | Total, M2 GPU (`Float32`) |
|---|---:|---:|---:|
| 8 | 6859 (−3.0 %) | 0.6 + 1.2 s | 1.1 s |
| 12 | 7057 (−0.2 %) | 1.4 + 4.9 s | 2.9 s |
| 16 | 7085 (+0.2 %) | 2.6 + 11 s | 6.0 s |

With them the grid of 8 nodes per diameter is closer to the reference than the finest OpenFOAM mesh above (−4.2 %), in 1.8 s instead of 260 s. The errors from 12 nodes on are below the uncertainty of the reference.

### Conditions and files

The cylinders are two small 2D cases on one machine, with a simple body that a structured mesh fits well. The full tables, the settings tried and the
differences between the two set-ups are in `benchmark/README.md`, sections "Cost per accuracy against OpenFOAM"
(result files `cylinder2d1-openfoam-20261221-222515.json`, `cylinder2d1-lbm-20261221-222515.json`,
`cylinder2d2-openfoam-20261222-031243.json`, `cylinder2d2-openfoam-levels-20261222-063247.json` and `cylinder2d2-lbm-20261222-031243.json`,
and `cylinder2d1-lbm-retime-20261223-025210.json` and `cylinder2d2-lbm-retime-20261222-233450.json` for the CPU times).
The sphere pack is one geometry, meshed with one mesher (files `porous-history-20261225-112437.json`, `porous-reference-20261225-120108.json` and
`porous-compare-20261225-123613.json`; with `CentralInterpolation` `porous-central-history-20261225-220411.json` and `porous-central-compare-20261225-221338.json`).

## Compared with WaterLily.jl

[WaterLily.jl](https://github.com/WaterLily-jl/WaterLily.jl) is an incompressible Navier–Stokes solver in Julia, also on a Cartesian grid. Both codes computed a
cylinder in a uniform stream (2D, box 16 D × 8 D) on the Apple M2 with 4 threads or on its GPU. **Neither wins everywhere.** The table shows the vortex shedding at
Re = 100, with D the number of cells across the cylinder, the LBM at an inflow speed of 0.05 in lattice units, and the time per D/U (a shedding period is about 5.5 D/U):

| Code | D | Mean C_D | C_L amplitude | Swing of C_D (reference) | CPU `Float64` | GPU `Float32` |
|---|---|---|---|---|---:|---:|
| LatticeBoltzmann.jl | 16 | +3.1 % | +5.3 % | 0.239 (0.0235) | 0.061 s | 0.014 s |
| LatticeBoltzmann.jl | 32 | +0.9 % | +1.2 % | 0.126 (0.0235) | 0.52 s | 0.084 s |
| LatticeBoltzmann.jl | 64 | +0.6 % | +0.7 % | 0.079 (0.0235) | 4.5 s | 0.67 s |
| WaterLily.jl | 16 | −0.9 % | −6.8 % | 0.020 (0.0220) | 0.058 s | 0.19 s |
| WaterLily.jl | 32 | −2.0 % | −5.7 % | 0.020 (0.0220) | 0.47 s | 0.72 s |
| WaterLily.jl | 64 | −1.2 % | −3.2 % | 0.021 (0.0220) | 5.8 s | 4.9 s |

- **Speed.** At the same D the two are within 30 % of each other on the CPU, and this package is 7 to 14 times faster on the GPU. To the steady state at Re = 20,
  WaterLily takes 1.1 to 3.9 times as long on the CPU and 7 to 19 times on the GPU; its explicit viscous term makes that case unfavourable for it.
- **Accuracy.** The amplitude of the lift is more accurate here. For the mean drag at Re = 100 within 2 %, WaterLily gets by with D = 16 and is 9 times cheaper on
  the CPU in `Float64`; on the GPU this package is 2.3 times cheaper.
- **Pressure waves.** The LBM is weakly compressible, and its inlet and default outlet reflect pressure waves, which make the drag oscillate 3 to 10 times too much in the
  table. [`AbsorbingOutflow`](@ref), added because of this comparison, removes them: the same runs then give a swing of 0.026, 0.0237 and 0.0234 for D = 16, 32 and 64, with the other errors
  changed by at most 0.7 points and the time per D/U by −1 to +17 %. Use it when the time history of the force matters.

The inlets of the two codes differ, which changes C_D by 3 % in this box, so each is compared with an OpenFOAM reference for its own inlet. This is one small 2D case; it says
nothing about large 3D runs or moving bodies. The full tables and conditions are in `benchmark/README.md`, section "Cost per accuracy against WaterLily.jl"
(result files `waterlily-re20-20261223-190307.json`, `waterlily-re20-20261223-215925.json` and `waterlily-re100-20261223-205049.json`; with `AbsorbingOutflow`
`waterlily-re20-20261224-222922.json` and `waterlily-re100-20261224-224535.json`).

## What is left

- **Bandwidth-bound GPU runs are at the limit of this algorithm.** In `Float32`, D2Q9 and D3Q19 run
  at the copy bandwidth on every GPU measured, so faster code will not make them faster; only fewer
  bytes per update will. 16-bit storage already does this (1.6–2.2× on the RTX 4090).
- **`Float64` on consumer GPUs** is held back by their low double-precision rate (see above), not by
  memory traffic.
- **CPU kernels** use 18–37 % of the copy bandwidth. The known fixes gave too little (see above),
  so no CPU-only kernel is planned.
- **Overlapping the halo exchange with the interior update** on several GPUs, which costs D3Q19
  about a third of a step today
  ([issue #196](https://github.com/hanafsky/LatticeBoltzmann.jl/issues/196)).
- **Compute-heavy collision operators** fall below the copy bandwidth where arithmetic is scarce:
  in `Float64` on the RTX A2000 Laptop GPU, D3Q27 `Cumulant` reaches 11–13 % of the copy bandwidth
  against 27–29 % for `BGK`. In `Float32` on the RTX 4090 it keeps up with `BGK`
  ([Kernel tuning](@ref)), so this matters on GPUs with little arithmetic per byte.
- No comparison with other LBM codes has been measured yet (OpenFOAM and WaterLily.jl, above, are not LBM codes); it will follow the rules of section 5
  of `benchmark/PROTOCOL.md`.
