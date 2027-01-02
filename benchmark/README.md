# Benchmarks

**Measurement protocol: [PROTOCOL.md](PROTOCOL.md)** (cases, timing rules, statistics, memory traffic,
environment record, comparisons with other codes and how results are published). Every number in
the tables below marked as a PROTOCOL result comes from a result file in [`results/`](results/),
named next to the table.

- `run_baseline.jl`: the whole baseline (issue #112) in one command: speed on every backend, the CPU
  thread sweep and the cost-per-accuracy studies.
- `mlups.jl`: speed in MLUPS (million lattice updates per second), with the median and best of
  interleaved samples, the effective memory bandwidth and its fraction of a plain copy, and the memory
  per node.
- `mpi_weak_scaling.jl`: weak scaling of `DistributedSimulation` over several GPUs (or CPU
  processes) with MPI, run with `mpiexecjl -n <ranks>`: fixed block per rank, a bit-for-bit check
  against a single domain, MLUPS in total and per rank, and the share of the halo exchange. Options
  are listed at the top of the file; see "Multi-GPU" in the MPI manual page.
- `accuracy.jl`: cost per accuracy, error against verified references versus run time
  (Schäfer–Turek 2D-1 and the 3D Taylor–Green vortex at Re = 1600).
- `openfoam/`: 2D-1 with OpenFOAM next to the LBM: the case (`cylinder2d1/`) and the script that meshes,
  runs and times it (`run_cylinder.jl`); the same for 2D-2 (`run_cylinder2d2.jl`) and a sintered
  sphere pack (`porous/`, `run_porous.jl`).
- `waterlily/`: a cylinder in a uniform stream with WaterLily.jl next to the LBM (`run_waterlily.jl`), with OpenFOAM
  references for both inlets (`openfoam_reference/`). Has its own environment.
- `common.jl`: shared helpers (statistics, environment record, JSON output).

## Running

From the repository root, in an environment with LatticeBoltzmann, KernelAbstractions and JSON, and
Metal or CUDA to measure a GPU (the `scripts` environment has all of them on a Mac):

```sh
julia --project=scripts -t auto benchmark/run_baseline.jl
```

This takes about 2–2.5 hours on an Apple M2 and about 5.3 hours on the NVIDIA GPU machine below.
It writes one JSON file per study to `benchmark/results/`.
Environment variables:

| Variable | Effect |
|---|---|
| `LBM_BENCH_QUICK=1` | smoke test with tiny cases (about 2 minutes); files go to a new temporary directory |
| `LBM_BASELINE_PARTS` | subset of `mlups,threads,cylinder,tgv` (default: all), to run the parts separately |
| `LBM_BENCH_BACKENDS` | subset of `CPU,Metal,CUDA` (default: all that work in the session) |
| `LBM_BASELINE_THREADS` | CPU thread counts of the sweep, e.g. `1,2,4,8` (default: powers of two up to `Sys.CPU_THREADS`, and this process's count) |
| `LBM_BENCH_OUTDIR` | directory of the result files |
| `LBM_BENCH_NOTE` | free text stored in every result file: machine, power mode, other load |

The parts:

| Part | What | Files |
|---|---|---|
| `mlups` | every backend at this process's thread count; D2Q9 1024² and 1000², D3Q19 128³ and 120³; BGK and TRT; Float32 and Float64 (Float32 only on Metal); `TwoGrid` and `EsotericPull`; periodic box and walls | `mlups-<stamp>.json` |
| `threads` | the CPU alone at each thread count, each in a new Julia process; periodic box | `mlups-CPU-t<n>-<stamp>.json` |
| `cylinder` | Schäfer–Turek 2D-1: series A (`umax = 0.06`) on every backend, N = 10–40 on the CPU and 10–80 on GPUs; series B (`umax = 0.6/N`, fixed τ) on GPUs, N = 10–80. Float64, except Float32 on Metal | `cylinder2d1-<backend>-<T>-<series>-<stamp>.json` |
| `tgv` | Taylor–Green vortex, Re = 1600, D3Q27, BGK and Cumulant: N = 64, 128 on the CPU (Float64); N = 64–256 on GPUs (Float32, and Float64 on CUDA); `EsotericPull` where `TwoGrid` does not fit; sizes that do not fit at all are skipped and written to the note | `tgv1600-<backend>-<T>-<stamp>.json` |

The individual scripts can also be used alone, e.g.
`include("benchmark/mlups.jl")` (all default speed cases) or, after `MLUPS_NO_AUTORUN = true`,
`measure_mlups(D3Q19(), (120, 120, 120); collision = TRT(ν = 0.05), streaming = EsotericPull())`.

## Baseline on Apple M2 (issue #112)

Mac mini (Apple M2, 4 performance + 4 efficiency cores, 24 GB), macOS (Darwin 27.0), mains power,
low-power mode off. Julia 1.12.5, KernelAbstractions 0.10.9 (CPU backend POCL), Metal.jl 1.13.0,
LatticeBoltzmann 0.2.0 (commits 4d967c1 to 1b337c3 of this branch; `src/` is the same in all of
them). Measured 2026-12-14 (UTC 2026-12-13 23:29 to 2026-12-14 02:40) by `run_baseline.jl` and its
functions, with no other computation on the machine. A Parallels virtual machine was running in the
background (about 10 % of one core). The 1-minute load average was 0.97 at the start of the
headline speed run (`mlups-20261213-232859.json`). The other files start at 1.1–5.6
(`loadavg_start` in each file): every one of them was started right after the previous run of the
benchmark, whose own threads were still in the 1-minute average, and `top` showed no other program
above a few percent of one core at those times (Spotlight indexing once, see the thread sweep). The
per-round and per-run load averages in the files include the benchmark's own threads.

### Speed

`-t auto` gives 4 threads on this Mac (Julia 1.12 counts the performance cores only), so the
headline CPU numbers use 4 threads; the efficiency cores were not used. Units are MLUPS, median /
best of 15 samples (3 interleaved rounds × 5), BGK and TRT, periodic box.
Result file: `results/mlups-20261213-232859.json`. The copy bandwidth measured just before (best of
a KernelAbstractions kernel and `copyto!`, 256 MiB) was **78.6 GB/s on the CPU** and **89.4 GB/s on
Metal**; "% copy" is the median effective bandwidth (nominal traffic `2Qs + 1` bytes per update,
PROTOCOL.md section 1) divided by it.

CPU, 4 threads:

| Lattice | Size | Op | T | TwoGrid | % copy | EsotericPull | % copy |
|---|---|---|---|---|---|---|---|
| D2Q9 | 1024² | BGK | Float32 | 336 / 338 | 31 % | 283 / 288 | 26 % |
| D2Q9 | 1024² | BGK | Float64 | 172 / 173 | 32 % | 126 / 128 | 23 % |
| D2Q9 | 1024² | TRT | Float32 | 273 / 282 | 25 % | 250 / 256 | 23 % |
| D2Q9 | 1024² | TRT | Float64 | 155 / 157 | 29 % | 165 / 167 | 30 % |
| D2Q9 | 1000² | BGK | Float32 | 341 / 343 | 32 % | 282 / 285 | 26 % |
| D2Q9 | 1000² | BGK | Float64 | 159 / 162 | 29 % | 127 / 128 | 23 % |
| D2Q9 | 1000² | TRT | Float32 | 281 / 293 | 26 % | 251 / 254 | 23 % |
| D2Q9 | 1000² | TRT | Float64 | 145 / 147 | 27 % | 174 / 176 | 32 % |
| D3Q19 | 128³ | BGK | Float32 | 109 / 113 | 21 % | 110 / 115 | 21 % |
| D3Q19 | 128³ | BGK | Float64 | 70 / 73 | 27 % | 54 / 55 | 21 % |
| D3Q19 | 128³ | TRT | Float32 | 104 / 106 | 20 % | 116 / 119 | 23 % |
| D3Q19 | 128³ | TRT | Float64 | 63 / 64 | 25 % | 70 / 71 | 27 % |
| D3Q19 | 120³ | BGK | Float32 | 101 / 113 | 20 % | 126 / 132 | 25 % |
| D3Q19 | 120³ | BGK | Float64 | 63 / 64 | 24 % | 57 / 57 | 22 % |
| D3Q19 | 120³ | TRT | Float32 | 90 / 107 | 18 % | 113 / 116 | 22 % |
| D3Q19 | 120³ | TRT | Float64 | 57 / 59 | 22 % | 76 / 79 | 29 % |

Metal, Float32:

| Lattice | Size | Op | TwoGrid | % copy | EsotericPull | % copy |
|---|---|---|---|---|---|---|
| D2Q9 | 1024² | BGK | 1229 / 1238 | 100 % | 1190 / 1219 | 97 % |
| D2Q9 | 1024² | TRT | 1224 / 1240 | 100 % | 1202 / 1223 | 98 % |
| D2Q9 | 1000² | BGK | 1229 / 1232 | 100 % | 1210 / 1214 | 99 % |
| D2Q9 | 1000² | TRT | 1226 / 1230 | 100 % | 1208 / 1212 | 99 % |
| D3Q19 | 128³ | BGK | 563 / 586 † | 96 % | 577 / 583 | 99 % |
| D3Q19 | 128³ | TRT | 494 / 574 † | 85 % | 575 / 585 | 98 % |
| D3Q19 | 120³ | BGK | 588 / 591 | 101 % | 586 / 589 | 100 % |
| D3Q19 | 120³ | TRT | 588 / 591 | 101 % | 585 / 588 | 100 % |

† Spread `(q3 − q1) / median` above 10 %. A few other rows of the files exceed 10 % too (D3Q19 with
4 and 8 threads); they were not measured again, since no row changes the conclusion below. This is not other load: measured again with 6 rounds
(`results/mlups-Metal-D3Q19-6rounds-20261214-004857.json`), Metal D3Q19 128³ with `TwoGrid` again
had spreads of 16–23 % (medians 465–528, best 569–585 MLUPS), while 120³ and `EsotericPull` at 128³,
interleaved with it, stayed within 0.1–2.4 %. Within a round (one newly built simulation, 5
samples) the speed either stays near 570, or starts near 440–480 and stays there or climbs back to
570 within the round. The cause (perhaps where the two power-of-two arrays of `TwoGrid` lie relative
to each other) has not been established. Use 120³, or `EsotericPull`, for stable timings of this size on Metal.

With walls (`:walls`, solid first and last layers in every direction but `x`) the medians are within
5 % of the periodic box in every case (same file), except Metal D3Q19 128³ `TwoGrid`, whose bimodal
behaviour is described above.

Readings:

- **Metal is limited by memory bandwidth**: D2Q9 and D3Q19 reach 97–103 % of the copy bandwidth
  (above 100 % is possible: the traffic is a nominal count, PROTOCOL.md section 1). The two streaming
  patterns run at the same speed, and TRT costs nothing over BGK. D2Q9 / D3Q19 ≈ 2.1, the ratio of
  the traffic per node.
- **The CPU is not limited by memory bandwidth**: 18–32 % of the copy bandwidth, and a single
  thread already copies at 75–78 GB/s. The kernel is limited by the work per node (vectorization,
  address arithmetic); see "Earlier findings" below for what is known.
- On the CPU, `EsotericPull` is slower than `TwoGrid` in 2D with BGK (0.73–0.84×) and with TRT in
  Float32 (0.89–0.91×), and in 3D with BGK in Float64 (0.77–0.90×); it is faster with TRT in Float64
  (1.06–1.35×) and with Float32 in 3D (1.00–1.31×). The CPU Float64 + BGK +
  `EsotericPull` combination is the slowest relative to its traffic (see "Earlier findings").
- The CPU padding against cache-set conflicts works: 1024² and 128³ run as fast as 1000² and 120³
  (D3Q19 Float32 `TwoGrid` is even 8 % faster at 128³ than at 120³).

### CPU thread scaling

Periodic box, CPU only, each thread count in its own process (`run_baseline.jl`, part `threads`).
Median MLUPS. Files: `results/mlups-CPU-t1-20261213-234557.json`,
`results/mlups-CPU-t2-20261213-235918.json`, `results/mlups-CPU-t4-20261214-023149.json`.

| Lattice | Size | Op | T | Streaming | 1 | 2 | 4 | 4 / 1 |
|---|---|---|---|---|---|---|---|---|
| D2Q9 | 1024² | BGK | Float32 | TwoGrid | 99 | 188 | 336 | 3.38 |
| D2Q9 | 1024² | BGK | Float32 | EsotericPull | 85 | 160 | 281 | 3.31 |
| D2Q9 | 1024² | BGK | Float64 | TwoGrid | 52 | 97 | 170 | 3.29 |
| D2Q9 | 1024² | BGK | Float64 | EsotericPull | 38 | 72 | 126 | 3.29 |
| D2Q9 | 1024² | TRT | Float32 | TwoGrid | 87 | 164 | 290 | 3.33 |
| D2Q9 | 1024² | TRT | Float64 | TwoGrid | 46 | 87 | 155 | 3.37 |
| D3Q19 | 128³ | BGK | Float32 | TwoGrid | 35 | 66 | 108 | 3.09 |
| D3Q19 | 128³ | BGK | Float32 | EsotericPull | 38 | 72 | 108 | 2.86 |
| D3Q19 | 128³ | BGK | Float64 | TwoGrid | 24 | 44 | 70 | 2.98 |
| D3Q19 | 128³ | BGK | Float64 | EsotericPull | 17 | 33 | 54 | 3.08 |
| D3Q19 | 120³ | BGK | Float32 | TwoGrid | 34 | 65 | 98 | 2.89 |
| D3Q19 | 120³ | BGK | Float32 | EsotericPull | 38 | 73 | 127 | 3.30 |
| D3Q19 | 120³ | TRT | Float32 | TwoGrid | 31 | 59 | 91 | 2.93 |
| D3Q19 | 120³ | TRT | Float64 | EsotericPull | 24 | 45 | 77 | 3.28 |

(Every other case is in the files; all lie between 2.86 and 3.38 at 4 threads.) From 1 to 2 threads
the speed nearly doubles (1.87–1.91×); from 2 to 4 it grows by 1.50–1.80×. Since a single thread
already reaches the copy bandwidth, the loss is not the shared memory bandwidth; where it goes
(the kernel launch and synchronization of POCL per step, or the cache shared by the cores) has not
been measured. A first 4-thread run (not used) was slowed in its third round by Spotlight indexing
(two cases above 10 % spread) and was repeated.

### Memory per node

From the same speed file (`allocated_bytes_per_node`; the largest grid is the device memory, or for
Metal its recommended working set of 17.8 GiB, divided by it):

| Backend | Lattice | T | TwoGrid B/node | largest edge | EsotericPull B/node | largest edge |
|---|---|---|---|---|---|---|
| Metal | D2Q9 | Float32 | 85.0 | 14978² | 49.0 | 19727² |
| Metal | D3Q19 | Float32 | 169.0 | 483³ | 93.0 | 589³ |
| CPU | D3Q19 | Float32 | 171.4 | 531³ | 94.2 | 649³ |
| CPU | D3Q19 | Float64 | 344.2 | 421³ | 188.6 | 515³ |

The CPU figures include the padding of the distribution arrays. The confirmation that PROTOCOL.md
section 3 asks for (build and step the largest cube on the GPU) was **not done**: the estimate needs
about 18 GB, and with the other programs on this Mac only about 9 GB of memory was free, so the
attempt would have measured swapping rather than the limit.

### Cost per accuracy: Schäfer–Turek 2D-1

Reference C_D = 5.57953523384 (FEATFLOW page listing Nabh's spectral results; status "official
data"). Error is the relative error of C_D; every run met the stopping rule (change of C_D below 10⁻⁴
over one flow-through). Time is the time in `step!`.
Files: `results/cylinder2d1-CPU-Float64-A-20261214-005534.json`,
`results/cylinder2d1-Metal-Float32-A-20261214-010035.json`,
`results/cylinder2d1-Metal-Float32-B-20261214-010316.json`,
`results/cylinder2d1-Metal-Float32-B-N80-20261214-010408.json`.

| Series | N | nodes | umax | τ | steps | C_D error | C_L error | Metal Float32 time | CPU Float64 time |
|---|---|---|---|---|---|---|---|---|---|
| A | 10 | 9 503 | 0.06 | 0.56 | 33 150 | +1.89 % | +11 % | 0.60 s | 3.1 s |
| A | 20 | 37 044 | 0.06 | 0.62 | 66 150 | +1.45 % | +2.4 % | 2.9 s | 27.5 s |
| A | 40 | 146 246 | 0.06 | 0.74 | 132 150 | +1.30 % | +0.3 % | 17.7 s | 264 s |
| A | 80 | 581 130 | 0.06 | 0.98 | 264 150 | +1.28 % | +0.7 % | 139 s | |
| B | 20 | 37 044 | 0.03 | 0.56 | 88 200 | +0.52 % | +1.5 % | 3.8 s | |
| B | 40 | 146 246 | 0.015 | 0.56 | 264 300 | +0.116 % | −0.9 % | 35.5 s | |
| B | 80 | 581 130 | 0.0075 | 0.56 | 1 408 800 | +0.027 % | +0.3 % | 743 s | |

(Series B at N = 10 is the same run as series A.) The CPU in Float64 and Metal in Float32 give the
same C_D to five digits. In series A the error stops at about +1.3 % from N = 40 on (the
compressibility error of `umax = 0.06`, as PROTOCOL.md says), so N = 80 costs 8× the time of N = 40
for nothing. Series B converges at about second order (the error falls by 3.6×, 4.5× and 4.3× per
doubling of N), but the time grows by about 6×, 9× and 21× per doubling (steps ∝ N², nodes ∝ N²):
on Metal, 0.5 % costs 4 s, 0.1 % 35 s and 0.03 % 12 minutes. Metal runs these grids at 510–530 MLUPS at
N = 10 (too small to fill the GPU) and 860–1100 MLUPS from N = 20 on; the CPU at 73–103 MLUPS in
Float64.

### Cost per accuracy: 3D Taylor–Green vortex, Re = 1600

D3Q27, `U = 0.05`, run to t = 20 (units L/U). Error is the largest absolute difference of the
dissipation rate ε from the reference at the seven tabulated times, divided by the peak 0.012858
(HiOCFD `spectral_Re1600_512.gdiag`; status "official data, checked on copies"). All runs used
`TwoGrid` (everything fit).
Files: `results/tgv1600-Metal-Float32-N64-192-20261214-011647.json`,
`results/tgv1600-Metal-Float32-N256-BGK-20261214-012924.json`,
`results/tgv1600-Metal-Float32-N256-Cumulant-20261214-014609.json`,
`results/tgv1600-CPU-Float64-N64-20261214-020328.json`,
`results/tgv1600-CPU-Float64-N128-20261214-020434.json`.

| N | Op | max \|Δε\| / peak | peak ε (ref. 0.012858) | at t (ref. 8.97) | E(10)/E(0) (ref. 0.596) | Metal Float32 time | CPU Float64 time |
|---|---|---|---|---|---|---|---|
| 64 | BGK | diverged at t = 14.25 | | | | (2.0 s) | (21.4 s) |
| 64 | Cumulant | 14.6 % | 0.01232 | 8.38 | 0.544 | 3.6 s | 31.1 s |
| 128 | BGK | 4.1 % | 0.01285 | 8.87 | 0.589 | 61.6 s | 426 s |
| 128 | Cumulant | 12.2 % | 0.01186 | 8.62 | 0.597 | 57.3 s | 477 s |
| 192 | BGK | 2.4 % | 0.01313 | 8.87 | 0.592 | 296 s | |
| 192 | Cumulant | 1.7 % | 0.01299 | 8.87 | 0.594 | 291 s | |
| 256 | BGK | 1.1 % | 0.01300 | 8.87 | 0.594 | 979 s | |
| 256 | Cumulant | 1.4 % | 0.01310 | 8.87 | 0.593 | 999 s | |

- Metal Float32 and CPU Float64 give the same errors to the digits shown, at N = 64 and 128.
- BGK diverges at N = 64 (both backends, at the same step), as PROTOCOL.md says; Cumulant runs but
  is 15 % off. At N = 128 Cumulant is less accurate than BGK (it under-predicts the peak), from 192
  on both are within 2.5 %, and at 256 within 1.5 % of the peak. The peak time 8.87 is the nearest
  sample of the Δt = 0.25 grid to the reference 8.97.
- Cost: about 1 % of the peak takes 16 minutes on Metal (N = 256) and 2.5 % about 5 minutes
  (N = 192). Metal runs D3Q27 at 274–298 MLUPS (about 70 % of the copy bandwidth with 217 bytes per
  update); the CPU at 34–40 MLUPS in Float64, 7–8× longer than Metal at N = 128.

## Cost per accuracy against OpenFOAM: Schäfer–Turek 2D-1 (issue #173)

**On this steady case OpenFOAM is far faster at the same accuracy.** With 4 processes against 4 threads in
`Float64`, OpenFOAM needed 0.07 s for a C_D error of 0.3 %, where the LBM needed 24 s for 0.5 %, and
0.21 s for 0.07 %, where the LBM needed 245 s (four minutes) for 0.12 %. It also stays ahead of the LBM on the GPU of the
same chip.

Same Mac mini (Apple M2) as the baseline above, macOS (Darwin 27.0), mains power. LatticeBoltzmann 0.6.0
(commit f331b07), Julia 1.12.5, Metal.jl 1.13.0; OpenFOAM v2612 (openfoam.com, native arm64 build,
double precision, Open MPI 5.0.11). Measured 2026-12-22 by `openfoam/run_cylinder.jl` with the rules of
PROTOCOL.md, section 5, "OpenFOAM, 2D-1". Files: `results/cylinder2d1-openfoam-20261221-222515.json`,
`results/cylinder2d1-lbm-20261221-222515.json` (4 threads and Metal, alternating with OpenFOAM),
`results/cylinder2d1-lbm-t1-20261222-002323.json` (1 thread) and
`results/cylinder2d1-lbm-B-N80-Metal-20261222-003614.json`.
The CPU times of the LBM were measured again on 2026-12-23 (`OF_PARTS=lbm-retime`) with the faster CPU step for open boundaries and
interpolated walls (#216, released in 0.6.1): `results/cylinder2d1-lbm-retime-20261223-025210.json` and, for 1 thread,
`results/cylinder2d1-lbm-retime-t1-20261223-030924.json`. C_D, C_L and the number of steps are identical to those of 0.6.0 in every run.
OpenFOAM and Metal were not repeated. To check that the machine was as fast as before, the kernel of 0.6.0 was timed too, over a twelfth of the steps: 100 MLUPS
against 95 in the earlier session at N = 20 (series A) and 69 against 69 at N = 40 (series B). So up to 6 % of the gain at N = 20 may come from the machine.
A desktop session was open. In the first session the 1-minute load average was 3.0 at the
start, with no other program above a quarter of a core in `top`; later values (2.6 to 7.5) include the
benchmark's own processes.

**OpenFOAM** (`simpleFoam`, body-fitted mesh, `Float64`), stopped when C_D changes by less than 10⁻⁴
over 20 iterations. Median wall time of the iterations of 9 runs (3 at n = 128). The errors at the
stop are those of the run with 4 processes.

| n | cells | iterations | C_D error | C_D error, converged | C_L error | C_L error, converged | 1 process | 4 processes |
|---|---|---|---|---|---|---|---|---|
| 8 | 640 | 80 | −1.171 % | −1.171 % | +16.1 % | +19.6 % | 0.035 s | 0.037 s |
| 16 | 2 560 | 80 | −0.296 % | −0.294 % | +1.4 % | +3.5 % | 0.114 s | 0.065 s |
| 32 | 10 240 | 80 | −0.068 % | −0.067 % | +0.13 % | +0.63 % | 0.61 s | 0.21 s |
| 64 | 40 960 | 160 | −0.016 % | −0.013 % | +1.1 % | +0.14 % | 8.1 s | 2.5 s |
| 128 | 163 840 | 420 | −0.026 % | −0.002 % | −0.4 % | +0.035 % | 127 s | 37 s |
| 128, stop at 10⁻⁵ | 163 840 | 580 (560 with 1 process) | −0.004 % | −0.002 % | +0.7 % | +0.035 % | 165 s | 51 s |

**LatticeBoltzmann.jl** (the case of `accuracy.jl` with its default settings, stopped when C_D changes by
less than 10⁻⁴ over one flow-through). Median time in `step!` of 3 runs (1 at N = 80, and 1 at N = 40 on the CPU,
where two shorter samples gave the same rate within 4 %). The last column is
a GPU in single precision, for reference, and not the like-for-like comparison.

| Series | N | nodes | steps | C_D error | C_L error | CPU `Float64`, 1 thread | CPU `Float64`, 4 threads | CPU `Float32`, 4 threads | Metal `Float32` (GPU) |
|---|---|---|---|---|---|---|---|---|---|
| A | 10 | 9 503 | 33 150 | +1.89 % | +10.9 % | 7.2 s | 2.23 s | 1.53 s | 0.61 s |
| A | 20 | 37 044 | 66 150 | +1.45 % | +2.5 % | 53 s | 18.1 s | 11.1 s | 2.93 s |
| A | 40 | 146 246 | 132 150 | +1.30 % | +0.3 % | | 128 s | 77.6 s | 19.1 s |
| B | 20 | 37 044 | 88 200 | +0.52 % | +1.8 % | 70 s | 24.0 s | 14.8 s | 3.91 s |
| B | 40 | 146 246 | 264 300 | +0.117 % | −0.4 % | | 245 s | 153 s | 38.3 s |
| B | 80 | 581 130 | 1 408 800 | +0.027 % | +0.3 % | | | | 770 s |

With 0.6.0 the five runs took 3.06, 25.9, 281, 32.7 and 561 s with 4 threads in `Float64`: the new step is 1.4 times faster at N = 10 and 20 and
2.2 to 2.3 times at N = 40 (`Float32`: 2.0 to 2.5 times).

(C_L errors are those of `Float64` on the CPU, of Metal at N = 80. Series B on the CPU goes beyond the protocol, which
asks for series A only, because series A levels off at 1.3 %; N = 80 would take well over an hour on the CPU and was not run.)

**Time to the same accuracy.** Series A at N = 10 and series B (series A at N = 40 is slower and less accurate than
series B at N = 20; at N = 20 it takes three quarters of the time of series B for nearly three times the error, 490× the time of n = 8), next to the coarsest OpenFOAM mesh from which on the
error is at most as large. No interpolation, so the OpenFOAM error is always the smaller one.

| LBM run, C_D error | LBM, 4 threads `Float64` | OpenFOAM, C_D error | OpenFOAM, 4 processes | Ratio | Ratio with 0.6.0 | Ratio, 1 thread / 1 process | LBM on Metal / OpenFOAM, 4 processes |
|---|---|---|---|---|---|---|---|
| A, N = 10: 1.89 % | 2.23 s | n = 8: 1.17 % | 0.037 s | 60× | 80× | 200× | 17× |
| B, N = 20: 0.52 % | 24.0 s | n = 16: 0.30 % | 0.065 s | 370× | 500× | 620× | 60× |
| B, N = 40: 0.117 % | 245 s | n = 32: 0.068 % | 0.21 s | 1150× | 2600× | | 180× |
| B, N = 80: 0.027 % | | n = 64: 0.016 % | 2.5 s | | | | 310× |

The ratio of the CPU runs grows with the accuracy. The smallest OpenFOAM times are below the 0.1 s
that the protocol asks of a sample, and those with 4 processes spread more (0.035 to 0.042 s at n = 8), so
read the first ratios as orders of magnitude. The clock
reads the solver's output as it arrives, which adds the delay of a pipe (and of `mpirun`); the median CPU time that the solver
reports itself, which also includes its start, is within 0.03 s of it at every n
up to 64. At n = 8 with 4 processes that is 0.05 s against 0.037 s, which would make the first ratio 45× instead of 60×.

**Not in the times.** OpenFOAM's `blockMesh` took 0.12–0.24 s up to n = 64 (0.62 s at n = 128),
`setExprFields` 0.11–0.16 s and `decomposePar` 0.18–0.40 s, all with the start of the program. On the
coarse meshes that is more than the solution itself; with all three added, n = 32 takes 0.7 s, still
about 350 times less than the LBM run next to it. The construction of the LBM simulation and Julia's compilation are not timed either.

**Checks.**

- *Convergence.* The converged C_D of OpenFOAM approaches the reference from below and its error
  falls by 4.0×, 4.4×, 5.0× and 7.6× per level. The differences between successive meshes
  fall by 3.9×, 4.2× and 4.6×, that is order 1.9 to 2.2. Extrapolated, C_D ends about 0.002 % above
  the reference, so the −0.002 % at n = 128 partly comes from crossing it and should not be read as
  its accuracy. The cause of this offset was not looked for. `checkMesh` passes on every
  mesh (non-orthogonality at most 31°, skewness at most 0.48).
- *Stopping rule, OpenFOAM.* Up to n = 32 the C_D at the stop differs from the converged one by
  at most 6 × 10⁻⁵, and at n = 64 by 3 × 10⁻⁵, a fifth of the discretization error there. At
  n = 128 it differs by 2.5 × 10⁻⁴, far more than the discretization error: 10⁻⁴ is too loose for that mesh, hence the
  row with 10⁻⁵. No ratio above uses n = 128. Stopping at 10⁻⁵ on the other meshes costs 15–35 %
  more time with 4 processes and 17–75 % with 1 (rows in the result file), which changes no conclusion. C_L converges later than C_D:
  at the stop its error is up to 4 points away from the converged value.
- *Runs with 4 processes are not identical.* The errors at the stop come from the run that records C_D, not from the
  timed ones, and the path to convergence varies from run to run with MPI (the converged values do not). In repeated
  sessions on n = 8 and 16 the C_D error at the stop moved by less than 0.01 points, but that of C_L by about one
  point, and the 10⁻⁵ rule stopped at n = 8 after 100 or 140 iterations (printed only, not in the result files).
- *Stopping rule, LBM.* Followed for 12 flow-throughs at intervals of a tenth, C_D stays within 10⁻⁴ of its
  last value from 3.0 (series B, N = 20) and 2.5 flow-throughs (B, N = 40) on; the rule stopped these
  runs after 4 and 3. An ideal rule would save at most a quarter of the time
  (`results/cylinder2d1-lbm-history-20261221-221229.json`).

**What was tried for OpenFOAM** (`results/cylinder2d1-openfoam-tuning-20261221-213257.json`; 1 process,
one run each; time until C_D stays within 10⁻⁴ of its converged value). The settings were chosen
on n = 32 and 64 and kept for every mesh. At n = 32: SIMPLEC with a velocity relaxation
of 0.97 (used) 0.48 s; 0.99, 0.95, 0.9 and 0.8 took 0.48, 0.57, 0.97 and 1.73 s; SIMPLE with 0.7 / 0.3 took 2.69 s.
GAMG for the pressure (used) against PCG: 0.48 and 0.94 s, and 7.0 and 12.8 s at n = 64. At n = 64 a relaxation of
0.99 was faster (4.7 instead of 7.0 s), so the fine meshes are not at their optimum. `linearUpwind` for
the convection gave smaller C_D errors (+0.21 %, −0.01 %, −0.004 % at n = 8, 16, 32), but with a sign change and a larger
C_L error; `linear`, with its regular second-order convergence, was kept. A simpler
mesh of five blocks was dropped because, with these schemes, C_D did not converge regularly on it (skewed cells
on the block diagonals). So OpenFOAM can be made somewhat faster than shown here.

**Fairness.** The two codes do not solve the problem in the same way, and this case favours OpenFOAM:

- *Steady solver against time marching.* `simpleFoam` iterates directly towards the steady state of the
  incompressible equations with an implicit pressure solver, in 80 to 160 iterations up to n = 64. The LBM is explicit
  and marches through the transient with a time step tied to the cell size and the Mach number: 33 000 to
  1.4 million steps. The unsteady case 2D-2, where both codes must resolve time, is in the next section.
- *Mesh.* The mesh of OpenFOAM follows the cylinder, is graded, and its cells grow 12-fold towards the outlet. The LBM
  uses a uniform Cartesian grid without local refinement, with interpolated bounce-back on the cylinder. In the third
  row of the table above it has 14 times as many nodes as OpenFOAM has cells, for a larger error.
- *Compressibility.* The LBM is weakly compressible. In series A its error stops at 1.3 % because of the
  fixed Mach number; series B lowers the Mach number with the cell size and pays with more steps.
- *Outflow.* OpenFOAM: zero pressure and zero normal gradient of the velocity. LBM: fixed density. Neither is
  exactly the do-nothing condition of the reference.
- *Precision and parallelism.* Both in `Float64` in the comparison; MPI processes against
  threads. From 1 to 4, OpenFOAM gains 2.8× at n = 32 and 3.3× at n = 64, the LBM 2.9–3.2× at N = 10 and 20.
- *Settings.* The LBM ran with the settings of `accuracy.jl`, while the OpenFOAM settings
  were tuned as described. No faster LBM settings were searched for: other inflow speeds, other operators, `EsotericPull` and
  8 threads were not tried.

**Set-up effort**, counted as non-blank lines (in brackets: without comment lines).
OpenFOAM: 276 (267) lines in 11 files, of which the mesh takes 73 (66), and 4 steps (mesh, initial field, solve, read the
coefficients), 5 in parallel. LatticeBoltzmann.jl: 28 (27) lines in one file for the same case with C_D
and C_L (`docs/src/tutorials/cylinder_benchmark.md`, the first two code blocks) and 2 steps (build the simulation, run and evaluate). The
OpenFOAM count includes 7 lines of header per file and the switches that the driver script sets; the driver itself is
not counted. Mesh design is the real difference: the LBM needs none, OpenFOAM's took several attempts here.

To repeat: `julia --project=scripts -t auto benchmark/openfoam/run_cylinder.jl`
(about 2 hours; `OF_PARTS` selects parts, see the top of the script).

## Cost per accuracy against OpenFOAM: Schäfer–Turek 2D-2 (issue #173)

**With vortex shedding, OpenFOAM is still faster on the CPU at the same accuracy, by much less than on the steady
case.** With 4 processes against 4 threads in `Float64` it needs less time per shedding period by a factor of 1.5 to 2.1 at
errors of 1.6 to 5 % (4.6 for one run at a fixed inflow speed), and, depending on how the OpenFOAM error is judged, 3 to 6 at 0.7 % and 1.5 to 17 at 0.3 %.
One LBM run tuned to N = 20, which profits from errors that cancel, is 1.1 times faster than OpenFOAM. The LBM on the GPU of the same chip
(`Float32`, not a like-for-like comparison) is faster than OpenFOAM on the CPU at errors above about 1 %, equal at 0.7 % and slower below.

![Error against time, 2D-1 and 2D-2](../docs/src/assets/openfoam_error_time.svg)

Same machine and versions as for 2D-1. Measured 2026-12-22 by `openfoam/run_cylinder2d2.jl` with the rules of PROTOCOL.md,
section 5, "OpenFOAM, 2D-2". Files: `results/cylinder2d2-openfoam-20261222-031243.json`,
`results/cylinder2d2-openfoam-levels-20261222-063247.json` (n = 16 and 30, added afterwards, see below),
`results/cylinder2d2-lbm-20261222-031243.json`, `results/cylinder2d2-lbm-t1-20261222-055634.json` (1 thread),
`results/cylinder2d2-openfoam-tuning-20261222-063042.json`, `results/cylinder2d2-openfoam-checks-20261222-065944.json`,
`results/cylinder2d2-lbm-tuning-20261222-030803.json` and `results/cylinder2d2-lbm-rates-20261222-070640.json`. The
1-minute load average was 5.0 at the start: a test run of ours had just ended, and the file indexer of macOS was using half a core. No other
computation was started during the runs. The three rounds agree within 6 %.

**The CPU times of the LBM were measured again on 2026-12-23**, after the step on the CPU had been made faster for domains with open boundaries
or interpolated walls (#216, released in 0.6.1; the values are the same bit for bit): `results/cylinder2d2-lbm-retime-20261222-233450.json` and, for 1 thread,
`results/cylinder2d2-lbm-t1-20261222-233632.json`. The part is `OF_PARTS=lbm-retime,lbm1`. The errors are those of the first measurement; the whole run
at N = 20 was repeated and gave identical values. To check that the machine was as fast as the day before, the kernel of 0.6.0 was timed too:
0.610 s at N = 20 and 7.08 s at N = 40 (series A) against 0.628 and 6.80 s. The timing runs start from the initial state, since every step does the
same work; continued from the periodic state N = 20 took 0.458 s instead of 0.450 s. 0.6.0 needed 0.628, 2.96, 14.1 and 88.4 s for the runs of series B,
1.4 to 2.6 times as much. The times of OpenFOAM and of Metal are those of 2026-12-22.

The error is the largest of the four relative errors (maximum of C_D, maximum and minimum of C_L, St). The times are the median
of 3 rounds per shedding period (0.33 s of physical time), and the wall time of the whole run
from the inflow profile to t = 15 s (45 periods). All runs shown are periodic by the rule of the protocol.

**OpenFOAM** (`pimpleFoam`, second order in space and time, body-fitted mesh, `Float64`)

| n | cells | steps per period | C_Dmax | C_Lmax | C_Lmin | St | Error | Per period, 1 process | Per period, 4 processes | Whole run, 4 processes |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 1 020 | 83 | −1.26 % | −19.0 % | +18.5 % | −8.03 % | 19.0 % | 0.175 s | 0.130 s | 6.0 s |
| 16 | 2 688 | 83 | −0.63 % | −6.27 % | +6.09 % | −3.20 % | 6.27 % | 0.466 s | 0.227 s | 10.6 s |
| 20 | 4 080 | 83 | −0.18 % | −1.88 % | +1.76 % | −1.91 % | 1.91 % | 0.716 s | 0.309 s | 14.1 s |
| 30 | 9 180 | 124 | −0.00 % | −0.40 % | +0.33 % | −0.56 % | 0.56 % | 2.49 s | 1.02 s | 45.9 s |
| 40 | 16 320 | 166 | +0.04 % | +0.04 % | −0.07 % | −0.21 % | 0.21 % | 6.00 s | 1.99 s | 91 s |
| 80 | 65 280 | 331 | +0.03 % | −0.07 % | +0.05 % | −0.03 % | 0.07 % | 53.3 s | 22.6 s | 1023 s |

**LatticeBoltzmann.jl** (default settings: `TRT`, `TwoGrid`). Series A: `umax = 0.06`; series B: `umax = 1.2/N`, for which N = 20 is the
run of series A. The errors are those of `Float64` on the CPU (of Metal at N = 80); those in `Float32` differ by at most 0.01 points.
The whole runs are those of the CPU in `Float64` with 0.6.0 and were not repeated. Metal is a GPU in single precision, for reference.

| Series | N | nodes | steps per period | C_Dmax | C_Lmax | C_Lmin | St | Error | Per period, CPU `Float64`, 1 thread | Per period, CPU `Float64`, 4 threads | Per period, CPU `Float32`, 4 threads | Per period, Metal `Float32` (GPU) | Whole run, 0.6.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A, B | 20 | 37 044 | 1 657 | +1.47 % | −4.71 % | +4.88 % | −0.12 % | 4.88 % | 1.31 s | 0.450 s | 0.278 s | 0.075 s | 28 s |
| A | 30 | 82 625 | 2 485 | +1.93 % | +2.64 % | −2.54 % | −0.16 % | 2.64 % | | 1.44 s | 0.877 s | 0.205 s | 90 s |
| A | 40 | 146 246 | 3 313 | +1.36 % | +2.22 % | −2.22 % | −0.01 % | 2.22 % | 9.82 s | 3.13 s | 1.92 s | 0.490 s | 314 s |
| A | 80 | 581 130 | 6 626 | +1.11 % | +2.20 % | −2.13 % | +0.10 % | 2.20 % | | | | 3.68 s | |
| B | 30 | 82 625 | 3 727 | +1.33 % | +1.59 % | −1.57 % | −0.22 % | 1.59 % | | 2.12 s | 1.31 s | 0.306 s | 135 s |
| B | 40 | 146 246 | 6 626 | +0.65 % | +0.73 % | −0.70 % | −0.10 % | 0.73 % | 19.6 s | 6.17 s | 3.82 s | 0.975 s | 614 s |
| B | 60 | 327 608 | 14 909 | +0.26 % | +0.27 % | −0.26 % | −0.02 % | 0.27 % | | 34.4 s | | 4.77 s | 3833 s |
| B | 80 | 581 130 | 26 504 | +0.22 % | +0.12 % | −0.08 % | −0.03 % | 0.22 % | | | | 14.6 s | |
| tuned: `umax = 0.1` | 20 | 37 044 | 994 | +3.57 % | −0.24 % | +0.45 % | +0.27 % | 3.57 % | | 0.270 s | 0.167 s | | 17 s |

**Time to the same accuracy**, per shedding period: each LBM run next to the coarsest OpenFOAM mesh from which on the error is
at most as large (the OpenFOAM error is therefore always the smaller one). Series A at N = 40 is left out because
series B at N = 30 is faster and more accurate.

| LBM run, error | LBM, 4 threads `Float64` | OpenFOAM, error | OpenFOAM, 4 processes | Ratio | Ratio with 0.6.0 | LBM on Metal / OpenFOAM, 4 processes |
|---|---|---|---|---|---|---|
| tuned, N = 20: 3.57 % | 0.270 s | n = 20: 1.91 % | 0.309 s | 0.87× | 1.2× | |
| A, N = 20: 4.88 % | 0.450 s | n = 20: 1.91 % | 0.309 s | 1.5× | 2.0× | 0.24× |
| A, N = 30: 2.64 % | 1.44 s | n = 20: 1.91 % | 0.309 s | 4.6× | 6.5× | 0.66× |
| B, N = 30: 1.59 % | 2.12 s | n = 30: 0.56 % | 1.02 s | 2.1× | 2.9× | 0.30× |
| B, N = 40: 0.73 % | 6.17 s | n = 30: 0.56 % | 1.02 s | 6.0× (3.1× against n = 40, see below) | 14× | 0.96× |
| B, N = 60: 0.27 % | 34.4 s | n = 40: 0.21 % | 1.99 s | 17× (1.5× against n = 80, see below) | 44× | 2.4× |
| B, N = 80: 0.22 % | | n = 40: 0.21 % | 1.99 s | | | 7.3× |

With 1 process against 1 thread the ratio is 1.8× for series A, N = 20 and 7.9× for series B, N = 40.

**How far to trust the errors.**

- *Part of the small errors of OpenFOAM is luck.* Errors of the time step, the splitting and the mesh have different signs. Runs to t = 7 s:

  | n | Change | Error | C_Lmax |
  |---|---|---|---|
  | 20 | half the time step | 1.92 → 2.06 % | −1.84 → −2.06 % |
  | 30 | half the time step | 0.55 → 0.76 % | −0.38 → −0.76 % |
  | 40 | half the time step | 0.21 → 0.25 % | +0.01 → −0.25 % |
  | 40 | three loops per step | 0.21 → 0.46 % | +0.01 → −0.46 % |
  | 40 | far tighter solver tolerances | 0.21 → 0.21 % | +0.01 → +0.04 % |
  | 80 | half the time step | 0.06 → 0.02 % | −0.06 → −0.00 % |
  | 80 | ten times tighter solver tolerances | 0.06 → 0.11 % | −0.06 → +0.09 % |

  So the time step dominates the error neither at n = 20 nor at n = 80, but at n = 30 and 40 its effect on the lift is as large as
  the error shown, and n = 80 is good to 0.1–0.2 % rather than 0.07 %. If n = 30 is not credited with 0.73 %, the ratio in that row
  falls from 6.0× to 3.1× (n = 40); if n = 40 is not credited with 0.27 %, the last one on the CPU falls from 17× to 1.5× (n = 80).
- *The reference* is converged to about 0.02–0.04 %, so the last digits at n = 80 mean little.
- *Series A of the LBM levels off at 2.2 %* because of the fixed Mach number. That also settles an open remark in
  `scripts/08_cylinder_vortex_shedding.jl`: C_Lmax at N = 40 and `umax = 0.06` overshoots in `Float64` just as in `Float32`, and the
  overshoot shrinks with the inflow speed. In series B halving `umax` again changes the error from 0.73 to 0.56 % at N = 40.
- *Tuned row.* `umax = 0.1` at N = 20 profits from a cancellation: too low a lift from the coarse grid, too high a lift from the
  Mach number. At N = 30 and 40 the same speed gives 7.8 and 7.6 %.

**Start of the flow.** Every period is within 0.5 % of the final state after 3.5 to 4.5 s in OpenFOAM and 8.4 to 9.7 s in the LBM, in which the
drag peak of the sudden start decays more slowly; pressure waves between the open boundaries are the likely reason, not checked here. The
times above give both codes the same 15 s. If each code ran only until its flow is periodic, the ratios would be about 2 times larger.

**With local grid refinement** (`RefinedSimulation`, #122; measured 2027-01-02, `OF_PARTS=refined`, rules in PROTOCOL.md). `RecursiveRegularized` and
`AbsorbingOutflow`, `Float64`, 4 threads; N counts the nodes across the cylinder. OpenFOAM was run again in the same session and gave 0.223, 0.304, 1.03
and 1.93 s for n = 16, 20, 30 and 40. Files: `results/cylinder2d2-refined-lbm-20270102-152807.json`,
`results/cylinder2d2-refined-openfoam-20270102-152806.json`.

| Grid | `umax` | C_Dmax | C_Lmax | C_Lmin | St | Error | Per period | OpenFOAM at least as accurate | Ratio |
|---|---|---|---|---|---|---|---|---|---|
| N = 10, box 20 | 0.06 | +0.75 % | −5.55 % | +5.23 % | +0.03 % | 5.55 % | 0.190 s | n = 20: 1.91 %, 0.304 s | 0.62× |
| N = 10, boxes 20 and 40 | 0.03 | −0.85 % | −2.72 % | +2.44 % | +0.54 % | 2.72 % | 0.802 s | n = 20: 1.91 %, 0.304 s | 2.6× |
| N = 20, box 40 | 0.03 | −0.20 % | −2.46 % | +2.45 % | +0.06 % | 2.46 % | 1.91 s | n = 20: 1.91 %, 0.304 s | 6.3× |
| N = 20, box 40 | 0.06 | +0.70 % | −0.08 % | +0.10 % | +0.12 % | 0.70 % | 0.954 s | n = 30: 0.55 %, 1.03 s | 0.93× (luck, see below) |
| N = 30, box 60 | 0.02 | −0.04 % | −0.69 % | +0.70 % | +0.02 % | 0.70 % | 9.07 s | n = 30: 0.55 %, 1.03 s | 8.8× |
| N = 20, boxes 40 and 80 | 0.015 | −0.24 % | −0.29 % | +0.32 % | +0.06 % | 0.32 % | 8.86 s | n = 40: 0.21 %, 1.93 s | 4.6× |
| uniform N = 20, same operator and outflow | 0.06 | +1.06 % | −6.56 % | +6.45 % | −0.06 % | 6.56 % | 0.560 s | n = 20: 1.91 %, 0.304 s | 1.8× |
| uniform N = 40, same operator and outflow | 0.03 | +0.09 % | −1.41 % | +1.41 % | +0.06 % | 1.41 % | 8.41 s | n = 30: 0.55 %, 1.03 s | 8.2× |

- **OpenFOAM stays faster on the CPU at errors below about 3 %.** The refined LBM is faster at 5.5 % (1.6 times). Its run at 0.70 % and equal time is not
  evidence of equal speed: half the inflow speed on the same grid raises the error to 2.46 %, so the errors of the grid and of the Mach number
  cancel there, as in the tuned row above.
- **The refinement pays at high accuracy.** Two boxes at N = 20 reach 0.32 % in 8.86 s; the uniform grid with `TRT` took 34.4 s for 0.27 %
  (N = 60). At 1.5 to 3 % there is no gain over `TRT` on a uniform grid (N = 30: 1.59 % in 2.12 s).
- **Part of the gain is lost to the operator.** On the same uniform grid (N = 40, `umax = 0.03`) the error is 1.41 % with `RecursiveRegularized` and 0.73 %
  with `TRT`, which `RefinedSimulation` does not accept.
- **The coarse part of the grid costs some accuracy.** N = 20 with a box of 40 is 4.4 times faster than the uniform N = 40, but its lift is 1.1 points further from the
  reference (2.46 against 1.41 %).

**What was tried for OpenFOAM** (runs to t = 7 s with 4 processes, one each; errors and times slightly different from the 15 s runs).

- *One loop per step (PISO, `nOuterCorrectors 1`)*: the error is 26 % at n = 40 with the time step used, and falls only in proportion to the time
  step (13 % at half of it). Two loops per step cost about twice as much and bring it to 0.2 %. `icoFoam` was not run.
- *Time step*: at n = 40, 0.004 s gives 1.1 % and 0.001 s 0.25 %. n = 10 with 0.008 s stops with a floating-point exception.
- *One pressure correction per loop* stops with a floating-point exception at n = 40; three cost slightly more without a gain. *PCG* takes 1.8 times as long as GAMG. In development runs
  without a result file, GAMG with the `DIC` smoother was the fastest of the eleven combinations tried.
- *Schemes* at n = 40: `linearUpwind` 0.37 %, `LUST` 0.22 %; `linear` was kept.
- *Mesh.* The mesh of 2D-1 is a poor one for this flow: 8.5 % at 10 240 cells. Meshes with shorter cells behind the cylinder did better. Of
  six proportions tried at two levels each, the one used (more cells in the near wake and across the channel) had the smallest error at the finer level: 0.21 % against
  1.1 to 2.7 % for the others with the near wake refined. The mesh was
  thus chosen by its error against the reference, on n = 20 and 40, and n = 80 was run afterwards with the same proportions.

**What was tried for the LBM** (N = 20 unless stated; runs to t = 15 s). `BGK`, `Regularized`, `RecursiveRegularized`,
`CentralMoment` and `Cumulant` have errors of 5.0 to 7.7 % against 4.9 % for `TRT`; the fastest, `CentralMoment`, takes 0.51 s per period (0.6.0). `umax = 0.15` gives
7.7 % and is not periodic by the rule (0.7 % variation between periods). `EsotericPull` cannot run this case: it does not support interpolated walls. N = 10 diverges
at Re = 100 without a sponge layer and was not included. At N = 20 the package warns that the outflow is near its stability limit.

**With 0.6.0 the LBM ran well below its usual speed on this case.** In million node updates per second (MLUPS), D2Q9 `TRT`, `TwoGrid`, 4 threads, on the grids of the case:

| N | T | periodic box | channel walls | walls and open boundaries | walls and interpolated cylinder | the case |
|---|---|---|---|---|---|---|
| 20 | Float64 | 151 | 151 | 95 | 91 | 99 |
| 30 | Float64 | 166 | 166 | 106 | 105 | 105 |
| 40 | Float64 | 170 | 170 | 74 | 77 | 76 |
| 60 | Float64 | 156 | 154 | 54 | 57 | 58 |
| 20 | Float32 | 261 | 260 | 104 | 104 | 104 |
| 60 | Float32 | 304 | 307 | 104 | 108 | 108 |

Open boundaries or an interpolated wall, although they concern few nodes, slowed the whole domain to between a third and two thirds of the speed of the
plain box. The cause was found afterwards: kernels with branches are not vectorized on the CPU. With the fix (#216, `scripts/70_cpu_two_pass.jl`) the case runs
at 135–162 MLUPS in `Float64`; the CPU times above include it.

**Fairness.** The notes on the mesh, compressibility, outflow and precision of the 2D-1 section hold here too. The difference is
that both codes now march in time. OpenFOAM takes 83 to 331 implicit steps per period, the LBM 994 to 26 504 explicit ones. OpenFOAM's
settings and mesh were tuned longer than those of the LBM, which has fewer to tune. The meshes n = 16 and 30 were added after the main measurement,
because n = 40 alone would have overstated the cost of OpenFOAM next to the LBM runs at 0.7 and 1.6 %. From 1 to 4 processes OpenFOAM gains 2.3× at n = 20, 3.0× at n = 40 and 2.4×
at n = 80; the LBM 2.9 to 3.2× with 4 threads. OpenFOAM's whole runs include C_D and C_L at every step (at most 3 % of the time).

**Not in the times.** `blockMesh` 0.12–0.37 s, `setExprFields` 0.12–0.14 s, `decomposePar` 0.18–0.29 s; construction of the LBM simulation and
compilation. **Set-up effort**, counted as for 2D-1: OpenFOAM 283 (274) lines in 11 files; for the LBM the function of 2D-1 with `Re = 100`
and 11 lines that record the history.

To repeat: `julia --project=scripts -t 4 benchmark/openfoam/run_cylinder2d2.jl` (about 2.7 hours; `OF_PARTS` selects other parts). The
figure: `julia --project=scripts benchmark/openfoam/plot_error_time.jl`.

## Cost per accuracy against OpenFOAM: sintered sphere pack (issue #223)

**On this porous geometry LatticeBoltzmann.jl reaches the same pressure drop 7 to 10 times sooner than OpenFOAM on the CPU, because it needs no mesh.**
By the stepwise rule set before the measurement the factor is 3 to 10, depending on the error asked for. The solution alone takes a similar time in both codes (0.8 to 1.8 times as long in OpenFOAM at the same pressure drop); 83 to 93 % of the time of OpenFOAM is
meshing. Anyone who solves many flows on one mesh loses most of this advantage.

90 overlapping spheres of diameter D in a square duct (4D × 4D, porosity of the pack about 0.41), slow flow driven by a pressure difference. The quantity is the pressure drop at a given flow
rate, `Δp D / (ν U)`. Rules: PROTOCOL.md, section 5, "OpenFOAM, sphere pack", committed before the measurement and after a trial on 32 spheres
that had already shown the LBM ahead. Measured 2026-12-25 on the Apple M2 by `openfoam/run_porous.jl` with OpenFOAM v2612 and LatticeBoltzmann.jl 0.6.1:
`results/porous-history-20261225-112437.json`, `results/porous-reference-20261225-120108.json` and `results/porous-compare-20261225-123613.json`.

**Reference: 7070 ± 120 (1.7 %).** There is no literature value. First- and second-order extrapolation from the two finest grids gives 6951 to 7101 for OpenFOAM
(64 and 80 cells per D at the surface), 7004 to 7014 for the LBM with interpolated walls and 7084 to 7186 with halfway walls (N = 48 and 64).
The reference is the middle of this range and the uncertainty half its width. The runs with N = 64 were still changing by about 0.1 % at the end; those with ν = 0.05 by
0.3 %, and they are not used. **Errors below about 2 % are not ranked.**

Preparation is meshing for OpenFOAM and the construction of the `Simulation` for the LBM. Seconds, median of 3 rounds (*: one run); 4 processes
against 4 threads, `Float64`:

| Code | Grid | Pressure drop | Error | Preparation | Solution | Total |
|---|---|---:|---:|---:|---:|---:|
| OpenFOAM | 84 578 cells | 5997 | −15.2 % | 11.8 | 0.89 | 13.0 |
| OpenFOAM | 225 484 cells | 6192 | −12.4 % | 23.9 | 3.01 | 26.9 |
| OpenFOAM | 443 510 cells | 6466 | −8.5 % | 50.8 | 7.09 | 57.5 |
| OpenFOAM | 1 116 577 cells | 6644 | −6.0 % | 110.5 | 19.7 | 131 |
| OpenFOAM * | 2 119 875 cells | 6770 | −4.2 % | 216 | 43.7 | 260 |
| LBM, interpolated | N = 8, 55 488 nodes | 5987 | −15.3 % | 0.60 | 1.04 | 1.65 |
| LBM, interpolated | N = 12, 180 000 nodes | 6429 | −9.1 % | 1.44 | 5.35 | 6.79 |
| LBM, interpolated | N = 16, 418 176 nodes | 6643 | −6.0 % | 2.67 | 10.7 | 13.3 |
| LBM, interpolated | N = 24, 1 382 976 nodes | 6858 | −3.0 % | 6.42 | 41.8 | 48.3 |
| LBM, interpolated * | N = 32, 3 244 800 nodes | 6928 | −2.0 % | 11.8 | 125 | 137 |
| LBM, halfway | N = 8 | 6581 | −6.9 % | 0.02 | 1.11 | 1.13 |
| LBM, halfway | N = 12 | 6965 | −1.5 % | 0.07 | 4.95 | 5.02 |
| LBM, halfway | N = 16 | 7162 | +1.3 % | 0.16 | 11.7 | 11.8 |
| LBM, halfway | N = 24 | 7339 | +3.8 % | 0.57 | 43.4 | 44.0 |
| LBM, halfway * | N = 32 | 7358 | +4.1 % | 1.27 | 129 | 130 |
| LBM, interpolated, tuned (ν = 0.05) | N = 12 | 6839 | −3.3 % | 1.48 | 2.71 | 4.18 |
| LBM, interpolated, tuned (ν = 0.05) | N = 16 | 6939 | −1.9 % | 2.66 | 7.44 | 10.1 |
| LBM, interpolated, tuned (ν = 0.05) | N = 24 | 7035 | −0.5 % | 6.34 | 30.4 | 36.7 |

Time to the same accuracy with the default settings (interpolated walls, ν = 1/6):

| Error at most | OpenFOAM | LBM | Ratio of the totals | Ratio of the solutions |
|---|---:|---:|---:|---:|
| 10 % | 57.5 s | 6.79 s | 8.5 | 1.3 |
| 6.1 % | 131 s | 13.3 s | 9.8 | 1.8 |
| 5 % | 260 s | 48.3 s | 5.4 | 1.0 |

**These ratios jump with the threshold**, because each code has only five grids. Over all thresholds from 4.3 to 15 % the ratio of the totals lies between 2.7 and 9.8 and that of the solutions
between 0.5 and 1.8 (at 9 %, for example, 4.3 and 0.7). The reference moves the thresholds too: with 7190 instead of 7070 the 6.1 % row becomes 5.4, and OpenFOAM does not reach 5 %.

A comparison at the same pressure drop needs no reference. Both series approach it from below, and the time of the LBM is interpolated (its logarithm, linearly in the pressure drop) between its grids. This was added after the
measurement, because of the jumps:

| OpenFOAM | Pressure drop | OpenFOAM, total | LBM, total (interpolated) | Ratio of the totals | Ratio of the solutions |
|---|---:|---:|---:|---:|---:|
| 84 578 cells | 5997 | 13.0 s | 1.70 s | 7.7 | 0.8 |
| 225 484 cells | 6192 | 26.9 s | 3.18 s | 8.4 | 1.4 |
| 443 510 cells | 6466 | 57.5 s | 7.63 s | 7.5 | 1.2 |
| 1 116 577 cells | 6644 | 131 s | 13.4 s | 9.8 | 1.8 |
| 2 119 875 cells | 6770 | 260 s | 28.5 s | 9.1 | 1.8 |

On the GPU of the same chip (`Float32`, not a like-for-like comparison) the LBM with interpolated walls takes 1.23, 3.29, 6.80, 20.8 and 51.2 s in total for N = 8 to 32, with halfway walls 0.39, 1.09, 2.52,
8.17 and 23.0 s. The pressure drops agree with those in `Float64` to 0.01 %.

### With `CentralInterpolation` (issue #225)

The dependence on the viscosity described below led to a second kind of interpolated walls, `wall_interpolation = CentralInterpolation()` (released in 0.6.2). **With it the coarsest grid, N = 8, is closer to
the reference than the finest OpenFOAM mesh of the timed runs, in 1.8 s instead of 260 s.** Added after the comparison and measured on 2026-12-26 by the part `OF_PARTS=central`:
`results/porous-central-history-20261225-220411.json` and `results/porous-central-compare-20261225-221338.json` (dates in UTC). Seconds, median of 3 rounds (*: one run):

| Grid | Pressure drop | Error | Preparation | Solution, CPU `Float64` | Total | Total, GPU `Float32` |
|---|---:|---:|---:|---:|---:|---:|
| N = 8 | 6859 | −3.0 % | 0.61 | 1.17 | 1.79 | 1.07 |
| N = 12 | 7057 | −0.2 % | 1.43 | 4.94 | 6.37 | 2.86 |
| N = 16 | 7085 | +0.2 % | 2.65 | 11.2 | 13.9 | 6.04 |
| N = 24 | 7113 | +0.6 % | 6.32 | 44.0 | 50.3 | 17.2 |
| N = 32 * | 7089 | +0.3 % | 12.0 | 111 | 123 | 42.3 |
| N = 12, ν = 0.05 | 7057 | −0.2 % | 1.46 | 3.06 | 4.50 | 2.25 |

- From N = 12 on, the errors are below the uncertainty of the reference (1.7 %) and cannot be ranked. N = 48 gives 7071 (one run on the GPU, still changing by 0.06 %). The reference was fixed before these walls existed and was not changed.
- ν = 0.05 and 1/6 give the same pressure drop to 0.01 %; with the default walls they differ by 6 % at N = 12.
- One case of the first measurement was timed again to compare the speed of the machine: N = 16 with the default walls took 14.4 s in total against 13.3 s.
- OpenFOAM was not measured again, and no counterpart to this change was looked for there. The ratio holds for this geometry; how fine a grid is needed depends on the width of the pores.

**What not to read into the table.**

- **The halfway walls look best on coarse grids by coincidence.** Their value passes through the reference, overshoots it by 4 % at N = 32 and comes back only at N = 48 and 64 (7321 and 7262).
  Neither this series nor its small errors at N = 12 and 16 are used for the ratios.
- **With interpolated walls the result depends on the viscosity**, which it should not: on the trial pack at N = 16 the pressure drop fell by 6 % from ν = 0.05
  to ν = 0.3. It is a property of these walls with `TRT`; halfway walls and `CentralInterpolation` do not show it. The rows with ν = 0.05 profit from it and are labelled "tuned". (Their finest case was timed in all three rounds, not only in the first as the rules say.)
- **One mesher, one machine.** Only `snappyHexMesh` was tried. Another mesher could change the preparation time, which decides the comparison.
- **Slow flow, about uniform length scales.** At higher Reynolds numbers, or with fine regions in a large domain, a graded mesh has advantages that do not show here.

**Effort.** `snappyHexMesh` produced a usable mesh at the first setting. `checkMesh` reports 2 to 4 strongly skewed faces (skewness above 4) on every mesh; the solver converged
all the same. A discretization chosen on the trial pack (`corrected`) diverged on the 90 spheres; `limited 0.5` converged on all
meshes. Meshing variants (feature lines along the necks, faster snapping, other refinement inside the pores) changed the result by less than 0.5 %. The OpenFOAM case has 226 lines in 11 files, without the list of
spheres, which the script writes. The LBM case has 41, 23 of them the distance function of the pack.

**Not in the times.** Starting Julia and compiling: about 7 s (a fresh process needs 8.8 s for N = 8 instead of 1.7 s), once per session. For OpenFOAM: the start of `simpleFoam`, reading the
mesh, and `checkMesh`.

To repeat: `OF_PARTS=history,compare,reference julia --project=scripts -t 4 benchmark/openfoam/run_porous.jl` (about 1.5 hours).

## Cost per accuracy against WaterLily.jl: cylinder in a uniform stream (issue #115)

**Neither code wins everywhere.** On this 2D cylinder, with the LBM at U = 0.05 (U = 0.1 is about twice as fast at Re = 100
and less accurate):

- **On the CPU the two are close per unit of time at Re = 100** (within 30 % at the same number of cells per diameter), and WaterLily takes 1.1 to 3.9
  times as long to the steady state at Re = 20.
- **On the GPU of the M2 LatticeBoltzmann.jl is 7 to 19 times faster** at the same number of cells per diameter.
- **Accuracy depends on the quantity.** At the same D and U = 0.05, LatticeBoltzmann.jl has the smaller error in the drag at Re = 20 and in the amplitude of the
  lift. WaterLily has the smaller error in the mean drag at Re = 100 on the coarsest grid.
- **The oscillation of the drag needs `AbsorbingOutflow` in the LBM.** WaterLily's swing at Re = 100 is within 10 % of the reference, while that of
  LatticeBoltzmann.jl with its default outflow is 3 to 10 times too large, which we attribute to pressure waves between its inlet and outlet (on development runs it
  depended on how the inflow was started). `AbsorbingOutflow`, added after
  this comparison (#220), brings it within 1 % of the reference at D = 32 and 64; see the end of this section.

WaterLily.jl 1.13.0 solves the incompressible Navier–Stokes equations on a Cartesian grid, with the body smoothed over about a
cell. Apple M2, Julia 1.12.5, 4 threads. Measured 2026-12-24 (local time) by `waterlily/run_waterlily.jl` with the rules of PROTOCOL.md, section 5,
"WaterLily.jl, cylinder in a uniform stream". Files: `results/waterlily-re20-20261223-190307.json` (D = 32 and 64),
`results/waterlily-re20-20261223-215925.json` (D = 16) and `results/waterlily-re100-20261223-205049.json`. The D = 16 cases at Re = 20 were measured
again right after the main run, because one of its samples had been disturbed (6.9 s instead of 1.5 s, on 1.3 cores instead of 4.7); the
coefficients were the same.

**Each code is compared with a reference for its own inlet.** LatticeBoltzmann.jl gives both velocity components at the inlet, WaterLily only the
normal one, and in this box that changes C_D by 3 %. The references were computed with OpenFOAM on the same box
(`waterlily/openfoam_reference/`, results `waterlily-reference-openfoam-*.json`). The box is small (16 D x 8 D), so the values are not
those of a cylinder in an unbounded stream.

**Re = 20, steady.** Wall time from the start to the steady state, including the evaluation of the force every 0.25 D/U; median of 3 rounds.
"Rest of the waves" is half the range of C_D in the last window, relative to its mean; the error is that of the mean.

| Code | D | U | Steps | C_D | Error | Rest of the waves | CPU `Float64` | CPU `Float32` | Metal `Float32` |
|---|---|---|---|---|---|---|---|---|---|
| LatticeBoltzmann.jl | 16 | 0.1 | 8 720 | 2.6209 | +1.81 % | ±0.6 % | 2.37 s | 1.48 s | 2.17 s |
| LatticeBoltzmann.jl | 16 | 0.05 | 14 160 | 2.5884 | +0.54 % | ±1.5 % | 3.30 s | 2.09 s | 1.89 s |
| LatticeBoltzmann.jl | 32 | 0.05 | 28 320 | 2.5856 | +0.43 % | ±1.0 % | 24.6 s | 15.0 s | 6.71 s |
| LatticeBoltzmann.jl | 64 | 0.05 | 46 400 | 2.5855 | +0.43 % | ±1.0 % | 172 s | 97.8 s | 29.3 s |
| WaterLily.jl | 16 | | 2 830 | 2.4179 | −2.94 % | < 0.01 % | 3.67 s | 3.01 s | 14.1 s |
| WaterLily.jl | 32 | | 9 633 | 2.4505 | −1.63 % | < 0.01 % | 41.2 s | 26.5 s | 68.0 s |
| WaterLily.jl | 64 | | 35 262 | 2.4697 | −0.86 % | < 0.01 % | 666 s | 357 s | 550 s |

(Steps, C_D and errors of the `Float64` runs. Those in `Float32` differ by at most 0.01 points.)

- The error of WaterLily falls steadily, by a factor of 1.8 to 1.9 per halving of the cell. That of LatticeBoltzmann.jl stops at 0.43 % at
  U = 0.05. We did not separate the causes; the finite Mach number is one candidate.
- For an error within 2 %, LatticeBoltzmann.jl needs D = 16 with U = 0.1 (1.81 %) and WaterLily D = 32 (1.63 %): 2.37 s
  against 41.2 s on the CPU in `Float64` (17 times faster) and 2.17 s against 68.0 s on Metal (31 times). This holds for the mean of C_D; a single value
  of the LBM is off by the rest of the waves as well.
- At this low Reynolds number the explicit viscous term limits WaterLily's time step, so its number of steps per D/U grows almost fourfold per halving of the cell and
  is about that of the LBM at D = 64. **Re = 20 is therefore an unfavourable case for WaterLily.**

**Re = 100, vortex shedding.** Errors over the last 5 periods of a run to 150 D/U; wall time per D/U in the periodic state without force evaluation,
median of 3 rounds. One shedding period is about 5.5 D/U.

| Code | D | U | Mean C_D | C_L amplitude | St | Swing of C_D / reference | CPU `Float64` | CPU `Float32` | Metal `Float32` |
|---|---|---|---|---|---|---|---|---|---|
| LatticeBoltzmann.jl | 16 | 0.1 | +5.03 % | +7.97 % | +0.10 % | 0.098 / 0.0235 | 0.0305 s | 0.0189 s | 0.0071 s |
| LatticeBoltzmann.jl | 16 | 0.05 | +3.08 % | +5.34 % | −0.46 % | 0.239 / 0.0235 | 0.0606 s | 0.0373 s | 0.0142 s |
| LatticeBoltzmann.jl | 32 | 0.05 | +0.86 % | +1.17 % | −0.00 % | 0.126 / 0.0235 | 0.522 s | 0.274 s | 0.0841 s |
| LatticeBoltzmann.jl | 64 | 0.05 | +0.58 % | +0.71 % | +0.11 % | 0.079 / 0.0235 | 4.54 s | 2.63 s | 0.670 s |
| WaterLily.jl | 16 | | −0.93 % | −6.79 % | +0.39 % | 0.020 / 0.0220 | 0.0582 s | 0.0414 s | 0.195 s |
| WaterLily.jl | 32 | | −1.97 % | −5.66 % | +0.79 % | 0.020 / 0.0220 | 0.468 s | 0.292 s | 0.718 s |
| WaterLily.jl | 64 | | −1.20 % | −3.16 % | +0.49 % | 0.021 / 0.0220 | 5.83 s | 2.79 s | 4.88 s |

- **Mean drag within 2 %: WaterLily is cheaper on the CPU, LatticeBoltzmann.jl on the GPU.** It stays within 2 % from D = 16 on (0.058 s); LatticeBoltzmann.jl needs D = 32
  (0.522 s, error 0.86 %), 9 times as long in `Float64` and 6.6 times in `Float32`. On Metal it is the other way round, 0.084 s against 0.195 s. WaterLily's error does not fall steadily here, so its 0.93 % at D = 16 is not taken as converged.
- **Amplitude of the lift: LatticeBoltzmann.jl is cheaper.** D = 32 gives 1.2 % in 0.522 s; WaterLily has 3.2 % at D = 64 in 5.83 s.
- **Strouhal number:** all runs are within 0.8 %.
- **Swing of C_D: only WaterLily gets it right** with the default outflow of the LBM used in this table. If the time history of the drag matters, use
  `AbsorbingOutflow` (below).
- WaterLily takes 41, 108 and 318 steps per D/U, the LBM at U = 0.05 takes 320, 640 and 1 280; each step of WaterLily solves for the pressure
  (2 multigrid cycles per step at D = 16) and costs more.

**Limits of the comparison.** One small 2D geometry on one machine; the GPU is that of a laptop chip and the largest grid has 0.5 million cells, so nothing follows for large 3D
runs or other GPUs. WaterLily runs with its default settings. The outlets differ (fixed density against a convective outflow), and so do
the starts: the LBM needs an inflow that rises slowly to limit the pressure waves, WaterLily starts at once. The transient at Re = 100 is not in the times.
Moving bodies, which WaterLily is made for, are not part of this comparison.

### With `AbsorbingOutflow` (issue #220)

Added after the comparison, because of its result: the same LBM cases with `outflow = AbsorbingOutflow()` (default averaging time) and an inflow that rises over 100 U
D/U instead of 400 U. Measured 2026-12-25 (local time) by the same script with `WL_OUTFLOW=absorbing`, 3 rounds, without WaterLily in between:
`results/waterlily-re20-20261224-222922.json` and `results/waterlily-re100-20261224-224535.json`.

| D | U | Re = 20: C_D error | Rest of the waves | CPU `Float64` | CPU `Float32` | Metal `Float32` |
|---|---|---|---|---|---|---|
| 16 | 0.1 | +1.34 % | ±0.6 % | 1.78 s | 1.10 s | 0.86 s |
| 16 | 0.05 | +0.51 % | ±0.02 % | 2.51 s | 1.58 s | 0.87 s |
| 32 | 0.05 | +0.41 % | ±0.02 % | 18.0 s | 11.1 s | 3.87 s |
| 64 | 0.05 | +0.40 % | ±0.02 % | 154 s | 87.5 s | 25.3 s |

| D | U | Re = 100: mean C_D | C_L amplitude | St | Swing of C_D (default outflow; reference 0.0235) | CPU `Float64` | CPU `Float32` | Metal `Float32` |
|---|---|---|---|---|---|---|---|---|
| 16 | 0.1 | +4.79 % | +7.70 % | +0.08 % | 0.0317 (0.098) | 0.0347 s | 0.0219 s | 0.0077 s |
| 16 | 0.05 | +3.10 % | +4.71 % | −0.47 % | 0.0261 (0.239) | 0.0694 s | 0.0438 s | 0.0140 s |
| 32 | 0.05 | +0.90 % | +1.27 % | +0.02 % | 0.0237 (0.126) | 0.519 s | 0.314 s | 0.0888 s |
| 64 | 0.05 | +0.60 % | +0.93 % | +0.14 % | 0.0234 (0.079) | 4.53 s | 2.61 s | 0.686 s |

- The swing of C_D is that of the reference within 1 % from D = 32 on, and the residual waves at Re = 20 are 60 to 75 times smaller at U = 0.05. The other errors change by at most
  0.7 points.
- The steady state at Re = 20 is reached in 10 to 27 % less time on the CPU, mostly because the inflow can rise faster.
- A step costs 14 to 17 % more on the CPU at D = 16 and 15 % in `Float32` at D = 32, nothing measurable at D = 64, and up to 8 % more on Metal.

## Baseline on an NVIDIA GPU (issue #112)

NVIDIA GPU machine: RTX A2000 Laptop GPU (compute capability 8.6, 4 GiB), Intel Core i7-11370H
(4 cores, 8 threads), 15.5 GiB of memory visible to Linux, Windows with WSL2 (Linux
5.15.167.4-microsoft-standard-WSL2). Julia 1.13.3 (`-t auto` gives 8 threads), KernelAbstractions
0.10.9 (CPU backend POCL, 8 workers), CUDA.jl 6.6.0, which reports CUDA driver API 13.2 and runtime
13.5; LatticeBoltzmann 0.2.0 at main cde155c with no local changes (`git_dirty = false` in every
file). Measured by the user with `run_baseline.jl` on 2026-12-14; every file has the note
"RTX A2000 Laptop, WSL2, mains power, other programs closed" (the CUDA Float64 Taylor–Green file
adds the size it skipped). Start times (UTC, `date_utc`) and
durations: `mlups` 05:37 (about 34 minutes), `threads` 06:11 (about 51 minutes), `cylinder` 11:59
(about 1 hour 45 minutes), `tgv` CPU Float64 and CUDA Float32 13:44 (about 1 hour 5 minutes).
The CUDA Float64 Taylor–Green file comes from a separate run started at 22:51 (about 64 minutes): the
first run of the `tgv` part was stopped by a restart of the computer during N = 192 in Float64, so
the same procedure (`baseline_tgv`) was run again for CUDA Float64 alone, from N = 64. Its N = 64
and 128 errors agreed with the stopped run to the digits shown (as reported by the user; the stopped
run is not included here). The `cylinder` part was also stopped once early on and run again from the
start; only the complete run is here. The 1-minute load average was 0.22 at the start of the
headline speed run; the other files start at 0.3–9.7 (`loadavg_start`), the high values (8.9 and
9.7) in files started right after a CPU run of the benchmark, whose own threads were still in the
average. Under WSL2 the load average does not see programs running on the Windows side.

### Speed

Units are MLUPS, median / best of 15 samples (3 interleaved rounds × 5), periodic box, at 8 CPU
threads. Result file: `results/mlups-20261214-053717.json`. The copy bandwidth measured just before
(best of a KernelAbstractions kernel and `copyto!`, 256 MiB) was **156.9 GB/s on CUDA** and
**37.5 GB/s on the CPU**; "% copy" is the median effective bandwidth (nominal traffic `2Qs + 1`
bytes per update, PROTOCOL.md section 1) divided by it. † marks a spread `(q3 − q1) / median` above
10 %.

CUDA:

| Lattice | Size | Op | T | TwoGrid | % copy | EsotericPull | % copy |
|---|---|---|---|---|---|---|---|
| D2Q9 | 1024² | BGK | Float32 | 2249 / 2254 | 105 % | 2216 / 2247 | 103 % |
| D2Q9 | 1024² | TRT | Float32 | 2227 / 2251 | 104 % | 2232 / 2238 | 104 % |
| D2Q9 | 1000² | BGK | Float32 | 2248 / 2254 | 105 % | 2214 / 2239 | 103 % |
| D2Q9 | 1000² | TRT | Float32 | 2249 / 2254 | 105 % | 2233 / 2239 | 104 % |
| D3Q19 | 128³ | BGK | Float32 | 1073 / 1074 | 105 % | 1059 / 1061 | 103 % |
| D3Q19 | 128³ | TRT | Float32 | 1068 / 1070 | 104 % | 1057 / 1059 | 103 % |
| D3Q19 | 120³ | BGK | Float32 | 1073 / 1074 | 105 % | 1069 / 1071 | 104 % |
| D3Q19 | 120³ | TRT | Float32 | 1069 / 1070 | 104 % | 1070 / 1072 | 104 % |
| D2Q9 | 1024² | BGK | Float64 | 325 / 326 | 30 % | 317 / 318 | 29 % |
| D2Q9 | 1024² | TRT | Float64 | 222 / 222 | 21 % | 225 / 225 † | 21 % |
| D2Q9 | 1000² | BGK | Float64 | 314 / 318 † | 29 % | 312 / 313 | 29 % |
| D2Q9 | 1000² | TRT | Float64 | 218 / 218 | 20 % | 220 / 220 | 20 % |
| D3Q19 | 128³ | BGK | Float64 | 143 / 143 | 28 % | 145 / 145 | 28 % |
| D3Q19 | 128³ | TRT | Float64 | 104 / 104 | 20 % | 106 / 106 | 21 % |
| D3Q19 | 120³ | BGK | Float64 | 141 / 141 | 27 % | 145 / 145 | 28 % |
| D3Q19 | 120³ | TRT | Float64 | 102 / 103 | 20 % | 106 / 106 | 21 % |

CPU, 8 threads:

| Lattice | Size | Op | T | TwoGrid | % copy | EsotericPull | % copy |
|---|---|---|---|---|---|---|---|
| D2Q9 | 1024² | BGK | Float32 | 152 / 177 † | 29 % | 128 / 161 † | 25 % |
| D2Q9 | 1024² | BGK | Float64 | 91 / 99 † | 35 % | 96 / 111 † | 37 % |
| D2Q9 | 1024² | TRT | Float32 | 142 / 164 † | 28 % | 128 / 149 | 25 % |
| D2Q9 | 1024² | TRT | Float64 | 88 / 94 | 34 % | 88 / 102 | 34 % |
| D2Q9 | 1000² | BGK | Float32 | 163 / 194 † | 32 % | 137 / 153 | 27 % |
| D2Q9 | 1000² | BGK | Float64 | 108 / 116 † | 42 % | 100 / 110 † | 39 % |
| D2Q9 | 1000² | TRT | Float32 | 144 / 166 † | 28 % | 135 / 146 | 26 % |
| D2Q9 | 1000² | TRT | Float64 | 93 / 104 | 36 % | 81 / 99 † | 31 % |
| D3Q19 | 128³ | BGK | Float32 | 69 / 75 † | 28 % | 71 / 78 † | 29 % |
| D3Q19 | 128³ | BGK | Float64 | 42 / 44 | 34 % | 49 / 54 | 40 % |
| D3Q19 | 128³ | TRT | Float32 | 64 / 69 | 26 % | 66 / 70 | 27 % |
| D3Q19 | 128³ | TRT | Float64 | 38 / 45 † | 31 % | 45 / 49 | 37 % |
| D3Q19 | 120³ | BGK | Float32 | 66 / 77 † | 27 % | 66 / 74 | 27 % |
| D3Q19 | 120³ | BGK | Float64 | 41 / 44 | 33 % | 50 / 53 | 40 % |
| D3Q19 | 120³ | TRT | Float32 | 63 / 76 | 26 % | 62 / 69 † | 25 % |
| D3Q19 | 120³ | TRT | Float64 | 38 / 41 † | 31 % | 43 / 47 † | 35 % |

With walls (`:walls`, same file) the CUDA medians are within 1.6 % of the periodic box in every
case (0.99–1.02×). The CPU medians are within 0.91–1.10× of the periodic box, which is within the
noise of the CPU on this machine (17 of the 32 periodic CPU cases above have spreads above 10 %).

Readings:

- **CUDA Float32 is limited by memory bandwidth**: D2Q9 and D3Q19 reach 103–105 % of the copy
  bandwidth (above 100 % is possible: the traffic is a nominal count, PROTOCOL.md section 1). The
  two streaming patterns run at the same speed (`EsotericPull` / `TwoGrid` = 0.98–1.00), TRT costs
  nothing over BGK, and D2Q9 / D3Q19 ≈ 2.1, the ratio of the traffic per node.
- **CUDA Float64 uses only 20–30 % of the copy bandwidth**, and TRT is about 30 % slower than BGK
  (TRT / BGK = 0.68–0.73), whereas in Float32 the two run at the same speed. Float64 runs at
  0.13–0.14 of the Float32 speed with BGK. This GPU (GA10x Ampere, compute capability 8.6) has a
  ratio of FP32 to FP64 throughput of 64:1 (CUDA Programming Guide, "Compute Capabilities"
  appendix, checked), so the Float64 kernels are probably limited by double-precision
  arithmetic rather than by memory; this has not been confirmed with a profiler. Use Float32 on
  this GPU unless the problem needs Float64.
- **The CPU is not limited by memory bandwidth** (25–42 % of the copy bandwidth), and its timings
  are noisy: the spreads reach 34 % in the periodic box. The 1-minute load average during the
  rounds rose to 7–8, which is the benchmark's own 8 threads. `EsotericPull` / `TwoGrid` is 0.84–1.04 in Float32 and 0.87–1.21 in
  Float64.

### CPU thread scaling

Periodic box, CPU only, each thread count in its own process (`run_baseline.jl`, part `threads`).
Median MLUPS. Files: `results/mlups-CPU-t1-20261214-061127.json`,
`results/mlups-CPU-t2-20261214-063130.json`, `results/mlups-CPU-t4-20261214-064356.json`,
`results/mlups-CPU-t8-20261214-065307.json`.

| Lattice | Size | Op | T | Streaming | 1 | 2 | 4 | 8 | 4 / 1 | 8 / 4 |
|---|---|---|---|---|---|---|---|---|---|---|
| D2Q9 | 1024² | BGK | Float32 | TwoGrid | 60 | 111 | 144 | 138 | 2.41 | 0.96 |
| D2Q9 | 1024² | BGK | Float32 | EsotericPull | 49 | 96 | 134 | 123 | 2.74 | 0.92 |
| D2Q9 | 1024² | BGK | Float64 | TwoGrid | 31 | 58 | 69 | 84 | 2.24 | 1.21 |
| D2Q9 | 1024² | BGK | Float64 | EsotericPull | 31 | 61 | 89 | 98 | 2.89 | 1.09 |
| D2Q9 | 1024² | TRT | Float32 | TwoGrid | 53 | 102 | 141 | 137 | 2.65 | 0.97 |
| D2Q9 | 1024² | TRT | Float64 | TwoGrid | 30 | 52 | 75 | 65 | 2.53 | 0.87 |
| D3Q19 | 128³ | BGK | Float32 | TwoGrid | 24 | 45 | 66 | 55 | 2.73 | 0.84 |
| D3Q19 | 128³ | BGK | Float32 | EsotericPull | 21 | 43 | 64 | 64 | 3.03 | 1.00 |
| D3Q19 | 128³ | BGK | Float64 | TwoGrid | 13 | 23 | 33 | 40 | 2.54 | 1.22 |
| D3Q19 | 128³ | BGK | Float64 | EsotericPull | 14 | 28 | 42 | 47 | 2.94 | 1.11 |
| D3Q19 | 120³ | BGK | Float32 | TwoGrid | 24 | 44 | 68 | 61 | 2.82 | 0.90 |
| D3Q19 | 120³ | BGK | Float32 | EsotericPull | 23 | 41 | 63 | 64 | 2.75 | 1.02 |
| D3Q19 | 120³ | TRT | Float32 | TwoGrid | 24 | 39 | 65 | 62 | 2.75 | 0.95 |
| D3Q19 | 120³ | TRT | Float64 | EsotericPull | 13 | 22 | 40 | 41 | 3.01 | 1.03 |

(The same rows as the M2 table; every case is in the files.) Over all 32 cases, from 1 to 2 threads
the speed grows by 1.60–2.07×, from 2 to 4 by 1.20–1.83× (4 / 1 = 2.24–3.16), and from 4 to 8
threads, which adds the second hardware thread of each core, by 0.84–1.22×: the 8 threads of
`-t auto` do not reliably help over 4. A single thread copies at 39.2 GB/s with `copyto!`
(37–40 GB/s in every file), but the KernelAbstractions copy kernel reaches only 17.8 GB/s with 1
worker, 28.9 with 2 and 39.9 with 4 (on the M2 one worker already reached 76 GB/s, file
`mlups-CPU-t1-20261213-234557.json`). The 8-thread medians of this sweep are 0.74–1.03× those of
the headline file (for example 138 against 152 for D2Q9 1024² BGK Float32 `TwoGrid`), another
sign of the noise of this CPU.

### Memory per node

From the same speed file, D2Q9 1024² and D3Q19 128³ (`allocated_bytes_per_node`; the largest grid
is the device memory, 4 GiB on CUDA and the 15.5 GiB visible to WSL2 on the CPU, divided by it):

| Backend | Lattice | T | TwoGrid B/node | largest edge | EsotericPull B/node | largest edge |
|---|---|---|---|---|---|---|
| CUDA | D2Q9 | Float32 | 85.0 | 7107² | 49.0 | 9361² |
| CUDA | D2Q9 | Float64 | 169.0 | 5040² | 97.0 | 6653² |
| CUDA | D3Q19 | Float32 | 169.0 | 293³ | 93.0 | 358³ |
| CUDA | D3Q19 | Float64 | 337.0 | 233³ | 185.0 | 285³ |
| CPU | D3Q19 | Float32 | 171.4 | 459³ | 94.2 | 561³ |
| CPU | D3Q19 | Float64 | 344.2 | 364³ | 188.6 | 445³ |

The estimate uses the whole device memory; the free memory is smaller (the Taylor–Green study
below chooses the streaming pattern from 80 % of the free memory). The confirmation by building
and stepping the largest cube (PROTOCOL.md section 3) was not done.

### Cost per accuracy: Schäfer–Turek 2D-1

Same reference and stopping rule as on the M2 (every run met it). Float64 on both backends, TRT.
Time is the time in `step!`. Files: `results/cylinder2d1-CPU-Float64-A-20261214-115941.json`,
`results/cylinder2d1-CUDA-Float64-A-20261214-121137.json`,
`results/cylinder2d1-CUDA-Float64-B-20261214-122632.json`.

| Series | N | nodes | umax | τ | steps | C_D error | C_L error | CUDA Float64 time | MLUPS | CPU Float64 time | MLUPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 10 | 9 503 | 0.06 | 0.56 | 33 150 | +1.89 % | +10.9 % | 3.0 s | 105 | 13.2 s | 24 |
| A | 20 | 37 044 | 0.06 | 0.62 | 66 150 | +1.45 % | +2.5 % | 15.7 s | 156 | 94.4 s | 26 |
| A | 40 | 146 246 | 0.06 | 0.74 | 132 150 | +1.30 % | +0.3 % | 99.2 s | 195 | 598 s | 32 |
| A | 80 | 581 130 | 0.06 | 0.98 | 264 150 | +1.28 % | +0.6 % | 771 s | 199 | | |
| B | 20 | 37 044 | 0.03 | 0.56 | 88 200 | +0.52 % | +1.8 % | 24.1 s | 136 | | |
| B | 40 | 146 246 | 0.015 | 0.56 | 264 300 | +0.117 % | −0.4 % | 229 s | 169 | | |
| B | 80 | 581 130 | 0.0075 | 0.56 | 1 408 800 | +0.030 % | +0.1 % | 4408 s | 186 | | |

(Series B at N = 10 is the same case as series A; its run in the B file took 3.3 s.) The CPU and
CUDA in Float64 give the same C_D and C_L (relative differences below 2 × 10⁻¹³). The C_D errors
are those of the M2 runs (series A to the digits shown; series B within 0.003 percentage points,
the M2 GPU ran Float32). Series B
converges at about second order (the error falls by 3.6×, 4.4× and 3.9× per doubling of N), and
the time grows by 7.3×, 9.5× and 19× per doubling: on this GPU in Float64, 0.5 % costs 24 s, 0.1 %
4 minutes and 0.03 % 73 minutes. CUDA runs these grids at 95–105 MLUPS at N = 10 and 136–199 MLUPS
from N = 20 on, near the 218–225 MLUPS of the D2Q9 TRT Float64 speed cases. The CPU runs them at
only 24–32 MLUPS, 0.26–0.40 of its 81–93 MLUPS for D2Q9 TRT Float64 in the periodic box (on the
M2 the same ratio was 0.42–0.71: 73–103 against 145–174 MLUPS); the cause has not been investigated.

### Cost per accuracy: 3D Taylor–Green vortex, Re = 1600

Same case and reference as on the M2. The error columns are those of CUDA Float32; CUDA Float64 and
the CPU (Float64) give the same values to the digits shown. ‡ `EsotericPull` (`TwoGrid` did not fit in 80 % of the free device memory);
every other run used `TwoGrid`. Float64 at N = 256 does not fit even with `EsotericPull` and was
skipped (written to the note of its file). Files: `results/tgv1600-CPU-Float64-20261214-134420.json`,
`results/tgv1600-CUDA-Float32-20261214-141239.json`,
`results/tgv1600-CUDA-Float64-20261214-225059.json`.

| N | Op | max \|Δε\| / peak | peak ε (ref. 0.012858) | at t (ref. 8.97) | E(10)/E(0) (ref. 0.596) | CUDA Float32 time | CUDA Float64 time | CPU Float64 time |
|---|---|---|---|---|---|---|---|---|
| 64 | BGK | diverged at t = 14.25 | | | | (1.5 s) | (7.6 s) | (68.5 s) |
| 64 | Cumulant | 14.6 % | 0.01232 | 8.38 | 0.544 | 2.0 s | 23.7 s | 66.6 s |
| 128 | BGK | 4.1 % | 0.01285 | 8.87 | 0.589 | 23.4 s | 164 s | 641 s |
| 128 | Cumulant | 12.2 % | 0.01186 | 8.62 | 0.597 | 28.3 s | 371 s | 887 s |
| 192 | BGK | 2.4 % | 0.01313 | 8.87 | 0.592 | 240 s | 898 s ‡ | |
| 192 | Cumulant | 1.7 % | 0.01299 | 8.87 | 0.594 | 172 s | 2239 s ‡ | |
| 256 | BGK | 1.1 % | 0.01300 | 8.87 | 0.594 | 454 s ‡ | skipped | |
| 256 | Cumulant | 1.4 % | 0.01310 | 8.87 | 0.593 | 574 s ‡ | skipped | |

- The errors are those of the M2 table: BGK diverges at N = 64 on all three (at the same step,
  2954), Cumulant is 15 % off there, and from N = 192 on both operators are within 2.5 % of the peak.
- Cost: about 1 % of the peak takes 8 minutes in Float32 (N = 256, BGK), 2.5 % 3–4 minutes
  (N = 192). In Float64 the GPU is slow: at N = 192, 2.4 % takes 15 minutes with BGK and
  1.7 % 37 minutes with Cumulant.
- Speed: CUDA Float32 runs D3Q27 at 514–534 MLUPS at N = 64, 730 (BGK, 101 % of the copy bandwidth
  with 217 bytes per update) and 603 (Cumulant) at N = 128, and 477–602 at N = 256 with
  `EsotericPull`. At N = 192, Float32 BGK ran at only 361 MLUPS, slower than Cumulant at the same
  size (503) and than BGK at N = 128 and 256; the cause has not been established. CUDA Float64 runs
  BGK at 96–104 MLUPS (27–29 % of the copy bandwidth with 433 bytes per update) and Cumulant at only
  39–46 MLUPS (11–13 %), as expected if double-precision arithmetic is the limit (Cumulant does
  much more arithmetic per node). The CPU runs at 11–27 MLUPS in Float64, against 38–50 for its D3Q19
  Float64 speed cases (on the M2 34–40 against 54–76; D3Q27 has more work per node; not
  investigated).

### Compared with the Apple M2

The same tasks and the same scripts (main cde155c here; the M2 runs used commits 4d967c1 to 1b337c3,
see above):

- **Speed in Float32**: CUDA is 1.82–1.90× Metal in every D2Q9 and D3Q19 case (2.16× for D3Q19 128³
  TRT `TwoGrid`, where Metal is bimodal, see above), close to the ratio of the copy bandwidths
  156.9 / 89.4 = 1.76. Both GPUs are limited by memory bandwidth.
- **Float64** (Metal has none): CUDA Float64 runs at 0.17–0.27 of the M2's Metal Float32 speed.
  For 2D-1, CUDA Float64 takes 5.0–6.4× as long as Metal Float32 (both give the same C_D to
  4 digits); for the Taylor–Green vortex at N = 128 it takes 2.7× (BGK) and 6.5× (Cumulant) as long.
- **Taylor–Green in Float32**: CUDA takes 0.4–0.8× the time of Metal at N = 128–256 (for example
  454 s against 979 s for BGK at N = 256, with `EsotericPull` on CUDA and `TwoGrid` on Metal).
- **CPU**: the i7-11370H at 8 threads runs the speed cases at 0.45–0.90× the M2 at 4 threads
  (0.45–0.70× in Float32), and the accuracy studies 1.5–4.3× slower (for example 2D-1 N = 40 in
  598 s against 264 s).

### How to run on an NVIDIA GPU machine

What is needed: Julia 1.10 or later, an NVIDIA driver that CUDA.jl supports, and a Julia environment
with LatticeBoltzmann (this checkout), CUDA, KernelAbstractions and **JSON**. The environment
`test/gpu` that was set up for issue #23 (`] dev .`, `] add CUDA KernelAbstractions BenchmarkTools
Test`) has everything except JSON; add it once:

```sh
git pull                                   # a checkout of main that contains benchmark/run_baseline.jl
julia --project=test/gpu -e 'using Pkg; Pkg.add("JSON")'
```

Then, from the repository root, first a smoke test (about 5 minutes, files in a temporary
directory; it checks that the CUDA paths work):

```sh
LBM_BENCH_QUICK=1 julia --project=test/gpu -t auto benchmark/run_baseline.jl
```

and then the baseline, on a quiet machine (other programs closed, mains power, high-performance power
mode; under WSL2 the load average does not see programs running on the Windows side):

```sh
LBM_BENCH_NOTE="RTX A2000 Laptop, WSL2, mains power, other programs closed" \
  julia --project=test/gpu -t auto benchmark/run_baseline.jl 2>&1 | tee baseline-cuda.log
```

It writes to `benchmark/results/`:

- `mlups-<stamp>.json`: CPU and CUDA (Float32 and Float64), both streaming patterns, periodic and walls;
- `mlups-CPU-t1-…`, `-t2-…`, `-t4-…`, `-t8-…`: the CPU thread sweep (powers of two up to the logical
  cores, plus the `-t auto` count);
- `cylinder2d1-CPU-Float64-A-…`, `cylinder2d1-CUDA-Float64-A-…`, `cylinder2d1-CUDA-Float64-B-…`;
- `tgv1600-CPU-Float64-…`, `tgv1600-CUDA-Float32-…`, `tgv1600-CUDA-Float64-…`.

Time measured on the RTX A2000 Laptop machine above: `mlups` about 34 minutes, `threads` about
51 minutes, `cylinder` about 1 hour 45 minutes (series B at N = 80 in Float64 alone 73 minutes),
`tgv` about 2 hours 10 minutes (CPU Float64 and CUDA Float32 about 1 hour 5 minutes, CUDA Float64
about 64 minutes). In total about 5.3 hours; the parts can be run one at a time with
`LBM_BASELINE_PARTS=mlups,threads`, then `=cylinder`, then `=tgv`. On a 4 GiB GPU the
Taylor–Green N = 256 runs in Float32 with `EsotericPull`, Float64 N = 192 also with `EsotericPull`,
and Float64 N = 256 is skipped (it does not fit); the choice depends on the free memory at the
start of the study and is recorded per row.

If a run fails, the error is recorded as a row of the result file and the other runs go on; please
send the log as well.

### Earlier CUDA measurements (for reference only)

Before PROTOCOL.md, the user measured this machine by hand (issue #23 and the comments of issue
#129; no result files, no recorded spread, **not PROTOCOL results**). The baseline above reproduces
the CUDA Float32 speeds of main e490bac (2026-12-13, BGK, periodic) within 1.2 % and replaces them.
Its CUDA Float64 speeds are 8–12 % higher than those earlier ones, and its 8-thread CPU speeds
9–21 % lower; the copy bandwidth was 165.7 GB/s then and 156.9 GB/s now. The other collision
operators have not been measured under PROTOCOL.md on CUDA; the earlier numbers, Float32, `TwoGrid`, after
the `@inline` of the closures in the kernels (PR #132, main f6070dc; medians of 7 runs), were:
D2Q9 1024² BGK 2230, Cumulant 2240, RecursiveRegularized 2231 MLUPS; D3Q19 RecursiveRegularized
1066; D3Q27 96³ BGK 758, RecursiveRegularized 751, Cumulant 635 (83 % of the bandwidth; 350 before
the change).

## CUDA speed on an RTX 4090 (cloud GPU)

A rented cloud GPU: NVIDIA GeForce RTX 4090 (compute capability 8.9, 24 GiB, 72 MB of L2 cache) in a
Linux container with 21 virtual CPUs on an AMD EPYC 7452 host (Linux 6.8). Julia 1.12.7, CUDA.jl
6.6.0 (CUDA driver and runtime 13.5), KernelAbstractions 0.10.9, LatticeBoltzmann 0.3.0 at main
9d097b8 with no local changes. Measured on 2026-12-17 (UTC 13:00, about 12 minutes) with
`LBM_BASELINE_PARTS=mlups LBM_BENCH_BACKENDS=CUDA julia -t 16 benchmark/run_baseline.jl`; the CPU
part and the accuracy studies were not run. The host is shared: its 1-minute load average was 11–16
during the run, which does not affect the GPU kernels measurably (spreads below 1 % in Float32). Before
it, `test/gpu/runtests.jl` passed on this GPU (1476 tests, `LBM_TEST_BACKEND=CUDA`).

### Speed

Units are MLUPS, median / best of 15 samples (3 interleaved rounds × 5), periodic box. Result file:
`results/mlups-20261217-130011.json`. The copy bandwidth measured just before (256 MiB) was
**906 GB/s** (KernelAbstractions kernel, best; `copyto!` 884 GB/s).

| Lattice | Size | Op | T | TwoGrid | % copy | EsotericPull | % copy |
|---|---|---|---|---|---|---|---|
| D2Q9 | 1024² | BGK | Float32 | 23300 / 23337 | 188 % | 38187 / 38346 | 308 % |
| D2Q9 | 1024² | TRT | Float32 | 23200 / 23514 | 187 % | 38215 / 38344 | 308 % |
| D2Q9 | 1000² | BGK | Float32 | 29647 / 29739 | 239 % | 36508 / 36691 | 294 % |
| D2Q9 | 1000² | TRT | Float32 | 29473 / 29647 | 237 % | 36500 / 36551 | 294 % |
| D3Q19 | 128³ | BGK | Float32 | 5986 / 6019 | 101 % | 5980 / 5999 | 101 % |
| D3Q19 | 128³ | TRT | Float32 | 5972 / 5996 | 101 % | 5981 / 6022 | 101 % |
| D3Q19 | 120³ | BGK | Float32 | 5965 / 5990 | 101 % | 5931 / 5950 | 100 % |
| D3Q19 | 120³ | TRT | Float32 | 5933 / 5943 | 100 % | 5936 / 5941 | 100 % |
| D2Q9 | 1024² | BGK | Float64 | 3051 / 3138 | 49 % | 2953 / 3146 | 47 % |
| D2Q9 | 1024² | TRT | Float64 | 2158 / 2164 | 35 % | 2163 / 2167 | 35 % |
| D2Q9 | 1000² | BGK | Float64 | 3048 / 3064 | 49 % | 3057 / 3084 | 49 % |
| D2Q9 | 1000² | TRT | Float64 | 2079 / 2082 | 33 % | 2138 / 2139 | 34 % |
| D3Q19 | 128³ | BGK | Float64 | 1414 / 1415 | 48 % | 1436 / 1437 | 48 % |
| D3Q19 | 128³ | TRT | Float64 | 1036 / 1037 | 35 % | 1059 / 1060 | 36 % |
| D3Q19 | 120³ | BGK | Float64 | 1380 / 1381 | 46 % | 1421 / 1421 | 48 % |
| D3Q19 | 120³ | TRT | Float64 | 1013 / 1013 | 34 % | 1041 / 1041 | 35 % |

- **D2Q9 at 1024² and 1000² stays in the L2 cache.** One Float32 copy of the D2Q9 distributions at
  1024² is 38 MB, below the 72 MB L2 of this GPU, so these cases measure the cache, not the memory
  (188–308 % of the copy bandwidth, and `EsotericPull`, with one array, is faster than `TwoGrid`, with
  two). They are not comparable with GPUs of a small L2 (4 MB on the RTX A2000 Laptop above). Measured
  separately, outside the protocol (BGK, Float32, median of 5 samples, not in a result file): **12 591
  MLUPS at 2048² and 12 675 at 4096² with `TwoGrid`, 12 566 and 12 655 with `EsotericPull`**, that is
  about 920 GB/s, 101–102 % of the copy bandwidth.
- **Float32 is limited by memory bandwidth**: D3Q19 (159 MB per copy) and D2Q9 beyond the L2 run at
  100–103 % of the copy bandwidth. Larger gains on this GPU need less traffic per node (issue #120), not
  faster arithmetic or indexing.
- **Float64 is limited by arithmetic**: the RTX 4090 runs Float64 at 1/64 of its Float32 rate, so
  Float64 reaches 46–49 % of the copy bandwidth with BGK and 33–36 % with TRT, which has more
  arithmetic. Data-centre GPUs (A100, H100) have a much higher Float64 rate.
- Against the RTX A2000 Laptop (156.9 GB/s of copy bandwidth): D3Q19 Float32 is 5.6× faster
  (5986 against 1073 MLUPS for BGK 128³ `TwoGrid`), close to the ratio of the copy bandwidths (5.8×).

## Multi-GPU weak scaling on 2× RTX 4090 (cloud GPU, issue #45)

`mpi_weak_scaling.jl` on a rented machine with two RTX 4090 (cloud GPU) on PCIe, without NVLink
(`nvidia-smi topo -m`: PHB). Open MPI 5.0.6 built with CUDA support (`MPI.has_cuda()` is true after
`MPI.Init()`), Julia 1.12.7, CUDA.jl runtime 13.5, Float32, TRT, `TwoGrid`, 200 timed steps,
`JULIA_CUDA_MEMORY_POOL=none`. Each rank holds the same block; the 2-rank runs split axis 1. The
1-rank figure is the mean of two runs. Efficiency is the per-rank MLUPS of 2 ranks over the MLUPS of
1 rank. Raw lines: `results/mpi-weak-scaling-CUDA-20261218.txt`.

| Lattice | Block per rank | 1 rank (MLUPS) | 2 ranks, host-staged | 2 ranks, direct (GPU-aware) |
|---|---|---|---|---|
| D2Q9 | 4096² | 12 292 | 23 043 total, 93.7 %, halo 5.2 % | 22 710 total, 92.4 %, halo 6.4 % |
| D3Q19 | 256³ | 5 898 | 8 299 total, 70.4 %, halo 29.8 % | 7 525 total, 63.8 %, halo 35.2 % |

"halo" is the time of `exchange_halos!` alone, timed separately, relative to a step.

- **Both paths are correct**: `test/gpu/mpi.jl` with 2 ranks on the two GPUs gave 13 of 13
  combinations bit-identical to a single-domain run (D2Q9 and D3Q19, `TwoGrid` and `EsotericPull`,
  `gpu_aware = :auto`, `true` and `false`; `:auto` picked the direct path), and every benchmark run
  passed its bit-for-bit check. `select_device!` gave the ranks devices 1 and 2.
- **The direct path is slower here**: these consumer GPUs have no peer-to-peer access, so the
  CUDA-aware MPI copies through the host anyway, with more overhead than the explicit staging. On
  GPUs with NVLink or PCIe peer access the direct path is expected to win; it was not measured.
- **D3Q19 loses 30 % to the halo**: a face of 256² nodes carries 5 directions (1.3 MB per side) and the
  exchange does not overlap with the collision. Overlapping the interior update with the exchange is
  the next step for multi-GPU speed.

## CPU kernels and thread count on the Apple M2 (issue #119)

Same Mac mini M2 as the baseline, mains power, low-power mode off, Julia 1.12.5, KernelAbstractions
0.10.9 (POCL), measured 2026-12-18 (UTC 07:22–10:51) with no other computation. The 1-minute load
average at the start of each file is 2.9–5.8; it did not fall below 1.5 within 10 minutes between
runs, and it includes the benchmark process run just before. Besides the benchmark, the window
server and an animated desktop wallpaper with its video decoder used roughly 5–20 % of one core
each. The study, with the prototype kernels, is `scripts/63_cpu_kernels.jl` (notes in
`notebooks/63_cpu_kernels.md`). Rows whose spread `(q3 − q1) / median` is above 10 % are not quoted
here; they are marked † where a table needs them.

**Where the CPU time goes.** The CPU backend compiles the kernels through PoCL, which vectorizes
across the work-items in `x` (4 nodes per vector in Float32, 2 in Float64). Disassembling the
kernel objects that PoCL caches shows that the arithmetic is vectorized, but every upstream
distribution and flag is loaded lane by lane (per loop iteration, D2Q9 Float32: 27 `ld1.s` and 36
`ld1.b`; D3Q19 Float32: 57 and 76; the `pocl_instructions` rows of the result files), because the
periodic wrap of the upstream index hides that the addresses are contiguous; registers also spill
heavily. A plain Julia loop with `x` innermost and the wrap done once per row (`select`) turns these
into 16-byte vector loads and gives **bit-for-bit the same distributions** (16 combinations of
D2Q9/D3Q19, Float32/Float64, BGK/TRT, periodic box and walls with a force, odd and even sizes, an
initial velocity that varies along every axis; checked with `isequal`, and a deliberately wrong
prototype fails the check). It is still limited by the arithmetic of the node update, not by
memory, so it is only modestly faster.

Speed of the current kernel (KA) and of the prototypes, interleaved in the same process (median
MLUPS, TwoGrid, periodic box). `select` reads what the current CPU form reads, so it also handles
static walls. `noforce` is `select` without the Guo force term (see below; not bit-identical).
`shift` makes the same reads and writes of the distributions without the flag reads, the reads of
the opposite slot and the arithmetic: a rough upper bound for this array layout. The KA kernel is
called one step at a time there; its speed agrees with `mlups.jl` within 1.4 % with 4 threads and
4 % with 8. Files: `results/cpu-kernels-t1-20261218-083514.json`,
`results/cpu-kernels-t4-20261218-102216.json`, `results/cpu-kernels-t8-20261218-105044.json` (1024²
and 120³ are in the files too).

| Case | Threads | KA | select | noforce | shift | select / KA | noforce / KA | KA: GB/s, % of copy |
|---|---|---|---|---|---|---|---|---|
| D2Q9 1000² Float32 BGK | 1 | 102 | 127 | 188 | 535 | 1.25 | 1.85 | 7, 10 % |
| D2Q9 1000² Float32 BGK | 4 | 338 | 435 | 611 | 627 | 1.29 | 1.81 | 25, 32 % |
| D2Q9 1000² Float32 BGK | 8 | 365 | 456 | 587 | 654 | 1.25 | 1.61 | 27, 34 % |
| D2Q9 1000² Float32 TRT | 4 | 293 | 395 | 386 | 628 | 1.35 | 1.32 | 21, 28 % |
| D2Q9 1000² Float64 BGK | 1 | 50 | 55 | 78 | 256 | 1.10 | 1.54 | 7, 9 % |
| D2Q9 1000² Float64 BGK | 4 | 160 | 194 | 258 | 330 | 1.21 | 1.61 | 23, 30 % |
| D2Q9 1000² Float64 BGK | 8 | 199 | 214 | 267 | 326 | 1.07 | 1.34 | 29, 37 % |
| D3Q19 128³ Float32 BGK | 1 | 35 | 44 | 52 | 117 | 1.24 | 1.47 | 5, 7 % |
| D3Q19 128³ Float32 BGK | 4 | 113 | 124 | 136 | 231 | 1.10 | 1.20 | 17, 22 % |
| D3Q19 128³ Float32 BGK | 8 | 146 | 141 | 155 | 252 | 0.97 | 1.06 | 22, 29 % |
| D3Q19 128³ Float64 BGK | 1 | 24 | 23 | 26 | 63 | 0.97 | 1.12 | 7, 9 % |
| D3Q19 128³ Float64 BGK | 4 | 69 | 49 | 52 | 119 | 0.72 | 0.76 | 21, 27 % |
| D3Q19 128³ Float64 BGK | 8 | 70 † | 68 | 66 | 126 | 0.97 | 0.94 | 21, 28 % |

Over all the cases of the files with spreads of 10 % or less, `select / KA` is:

| Threads | D2Q9 Float32 | D2Q9 Float64 | D3Q19 Float32 | D3Q19 Float64 |
|---|---|---|---|---|
| 1 | 1.24–1.29 | 1.09–1.14 | 1.20–1.28 | 0.97–0.99 |
| 4 | 1.29–1.38 | 1.19–1.30 | 1.10–1.47 | 0.72–0.87 |
| 8 | 1.25–1.29 | 1.07–1.11 | 0.96–1.14 | 0.91 |

- **No CPU kernel in the library (yet).** Bit-identical, the prototype gains 1.24–1.38× for D2Q9
  Float32, 0.96–1.47× for D3Q19 Float32 and 1.07–1.30× for D2Q9 Float64, and it makes D3Q19 Float64
  slower (0.72–0.99×). That is far from the 2–4× aimed at in #119 and mostly below the 1.3× set as
  the threshold, so the library keeps the KernelAbstractions kernel on the CPU.
- **The one large lever is not bit-identical.** When the body force is zero, the Guo force term
  (`F/2` in the momentum, `(1 − ω/2)(S⁺ + S⁻)` in the collision) only adds zeros, yet it is about
  half of the arithmetic of a D2Q9 BGK update. Skipping it changes nothing but the sign of exact
  zeros (`-0.0 + 0.0 == +0.0`; and NaN/Inf after a divergence); on the test cases the results were
  `isequal` to `step!`, but that is not guaranteed. `noforce` is 1.6–1.9× the KA kernel for D2Q9
  BGK Float32 (1.85× on one thread, 1.81× with 4, where it reaches 97 % of `shift`) and 1.3–1.6× in
  Float64; the skip alone gives 1.25–1.49× over `select` for D2Q9 BGK, but only 1.15–1.37× for D2Q9 TRT and 1.05–1.52× for D3Q19 Float32 (less with more
  threads), and D3Q19 Float64 is still slower than KA with 4 threads (0.76–0.90×). The same skip could be made in the shared kernels (a simulation without a
  force field), not only in a CPU kernel; that was not measured. It needs a decision on whether the
  sign of zero must be kept.
- **The bound is the arithmetic per node** (shown for D2Q9 BGK on one thread). On a grid that fits
  in cache (D2Q9 256×64; `in_cache` rows of the 1-thread file) KA runs at 96 MLUPS in Float32,
  `select` at 114, `noforce` at 162; in Float64 53, 61 and 85, far below the 535 and 256 MLUPS of
  `shift` on the large grid. With 4 and 8 threads KA stays at 18–37 % of the copy.
- **The bandwidth ceiling of this layout is below the copy.** The kernel moves `2Q` streams at
  once. A copy split over 1, 9 and 19 concurrent streams runs at 74, 48 and 27 GB/s on one thread
  (`copy_streams` rows), and `shift` reaches 46 GB/s for D2Q9 Float32 (59 % of the copy) and
  34–35 GB/s for D3Q19 Float32 (44–46 %) with 4 threads and BGK. The current kernel is at 54 %
  (D2Q9) and 43–49 % (D3Q19 Float32) of `shift` there.
- **Non-temporal stores were not put into a kernel.** LLVM drops `!nontemporal` inside the loop.
  With `STNP` written as inline assembly, the 9-stream copy rises from 42–48 to 66–68 GB/s, but the
  19-stream copy falls from 43 to 33 GB/s with 4 threads; the kernels are far from the bandwidth
  limit, and the stores would need inline assembly and hand-written vectors. Not tried further.
- Variants tried and dropped (all bit-identical): skipping the flag reads in rows with no solid
  node near (`clean`: 0.84–1.48× KA; faster than `select` with TRT in Float32 but slower with BGK on the
  large grids, for no clear reason), two nodes per iteration (`interleave2`, no gain), reloading the
  distributions before the collision to cut spills (`reload`: D2Q9 BGK Float32 1.45–1.61× KA, but
  slower than `select` with TRT, and not vectorized by LLVM for D3Q19), software prefetch (slower;
  not in the files).
- With 8 threads the prototype gains less than with 4, probably because `Threads.@threads` cuts the
  rows into one chunk per thread, so the chunks on the efficiency cores finish last, while PoCL hands
  out many small work-groups (not measured per core).

**Thread count: use all cores.** On the M2, `julia -t auto` gives 4 threads (the performance cores).
With `-t 8` the efficiency cores join; PoCL hands its many work-groups to whichever thread is free,
so the slower cores do not hold up the fast ones. The current kernels, `mlups.jl`
(`results/mlups-CPU-t4-20261218-072241.json` and `results/mlups-CPU-t8-20261218-073331.json`; D3Q19
from `results/mlups-CPU-D3Q19-t4-20261218-093153.json` and
`results/mlups-CPU-D3Q19-t8-20261218-094605.json`, measured again), median MLUPS:

| Case | T | Streaming | `-t 4` | `-t 8` | 8 / 4 |
|---|---|---|---|---|---|
| D2Q9 1000² BGK | Float32 | TwoGrid | 339 | 365 | 1.08 |
| D2Q9 2048² BGK | Float32 | TwoGrid | 289 | 379 | 1.31 |
| D2Q9 1000² BGK | Float64 | TwoGrid | 161 | 199 | 1.23 |
| D2Q9 1000² BGK | Float32 | EsotericPull | 284 | 381 | 1.34 |
| D3Q19 128³ BGK | Float32 | TwoGrid | 113 | 148 | 1.31 |
| D3Q19 120³ BGK | Float32 | EsotericPull | 127 | 158 | 1.25 |
| D3Q19 120³ TRT | Float64 | EsotericPull | 78 | 101 | 1.30 |

Over all cases with spreads of 10 % or less, 8 / 4 is 1.08–1.42 for D2Q9 `TwoGrid`, 1.31–1.49 for
D2Q9 `EsotericPull`, 1.25–1.44 for D3Q19 `EsotericPull` and 1.30–1.36 for D3Q19 `TwoGrid`. In both
runs, five of the eight D3Q19 `TwoGrid` cases have spreads above 10 % with 4 or 8 threads (not
quite the same five; the samples switch between levels, for example 89 and 105 MLUPS at 120³ BGK
Float32 with 4 threads). That they recur suggests a cause in these cases, but the light background
load above is not ruled out. Among them,
128³ BGK Float64 was slower with 8 threads in both runs (69 MLUPS with 4; 63 and 64 with 8, both
with spreads above 10 %).

**Power-of-two sizes (#59).** With the padding of the distribution array (#61), the same files give
339, 330, 300 and 289 MLUPS for 1000², 1024², 2000² and 2048² (D2Q9 BGK Float32 `TwoGrid`, 4
threads; 25, 24, 22 and 21 GB/s, 27–32 % of the copy) and 365, 357, 379 and 379 with 8 threads
(27–28 GB/s, 34–36 %);
unpadded 2048² ran at 174 before. The padding constants are tuned to the M2 and have not been
measured on x86 CPUs.

## Earlier findings (before PROTOCOL.md)

These come from `scripts/13_cpu_performance.jl` (issue #59). **The numbers were measured before
PROTOCOL.md, partly while other computations ran on the same Mac, and do not meet its conditions**;
they are kept for the comparisons between variants, which were measured alternately in the same
session. The old tables of operators with turbulence models (issue #37) and of the closure
`@inline` change (issue #129) were removed for the same reason; see `notebooks/19_turbulence_models.md`
and `notebooks/38_gpu_inline_closures.md` for those measurements.

### Array size and CPU speed

The distributions are stored as `f[node..., q]`, and the kernel advances the read and write streams of
all directions at once (2Q streams with `TwoGrid`). The planes of two directions `q` are
"nodes × element size" bytes apart. When this is a multiple of 16 KiB (one way of the M2's L1 data
cache), all Q write streams fall into the same cache set and evict each other (8 ways). When the
plane is also a multiple of 1 MiB it gets slower still (a structure indexed by the page number,
probably the data TLB; not confirmed). This also happens at sizes that are not powers of two, such as
96³ and 1000×1024.

D2Q9, Float32, `TwoGrid`, arrays allocated as they are; "sets" is the number of streams that fall into
the same L1 set:

| Size | 1000² | 1016² | 1024² | 1032² | 1000×1024 | 1024×1001 | 2040² | 2048² |
|---|---|---|---|---|---|---|---|---|
| MLUPS | 345 | 313 | 158 | 298 | 256 | 316 | 318 | 187 |
| sets | 2 | 2 | 12 | 2 | 12 | 6 | 2 | 12 |

On the CPU the library therefore pads the spatial dimensions of the distribution arrays by 0–4
elements to shift the plane size (`_storage_padding` in `src/simulation.jl`; sizes with little
overlap get none). The padding is never read or written, so results are bit-for-bit the same.
With and without padding, measured alternately (BGK):

| Lattice | Size | T | Streaming | Padding | Without | With |
|---|---|---|---|---|---|---|
| D2Q9 | 1024² | Float32 | TwoGrid | 4,1 | 169 | 238 |
| D2Q9 | 1024² | Float64 | TwoGrid | 2,2 | 104 | 134 |
| D2Q9 | 1024² | Float32 | EsotericPull | 4,1 | 196 | 227 |
| D2Q9 | 2048² | Float32 | TwoGrid | 4,2 | 174 | 300 |
| D3Q19 | 128³ | Float32 | TwoGrid | 1,1,0 | 59 | 109 |
| D3Q19 | 128³ | Float64 | TwoGrid | 1,1,1 | 33 | 71 |
| D3Q19 | 128³ | Float32 | EsotericPull | 1,1,0 | 84 | 119 |
| D3Q19 | 128³ | Float64 | EsotericPull | 1,1,1 | 39 | 57 |
| D3Q19 | 96³ | Float32 | TwoGrid | 1,1,0 | 65 | 109 |

(The 2D rows were measured while the machine was busy; 1000² gave 238 at the same time with and
without padding.) The constants of the padding rule are tuned to the M2's caches and have not been
measured on other CPUs. Putting the direction first (`f[q, node...]`) runs at 1/3 of the speed
regardless of the size, so it is not used.

### Float64 with `EsotericPull` on the CPU

On the CPU with Float64 and BGK, `EsotericPull` is slower than `TwoGrid` (confirmed by the baseline
above). `EsotericPull` discards the writes of solid nodes by choosing the write address from the
node's flag, and vectorizing the node loop then needs a scatter. Changing only the form of the
write in an experimental kernel (D2Q9 1000², no walls):

| Precision | Collision | choose the address (current) | skip with a branch | write a selected value to the same place |
|---|---|---|---|---|
| Float32 | BGK | 245–284 | 117 | 261–323 |
| Float32 | TRT | 242–263 | 118 | 281 |
| Float64 | BGK | 127–131 | 131 | 218–222 |
| Float64 | TRT | 153–176 | 113 | 178–195 |

Only for Float64 + BGK does the current form run at the speed of the branching form (which is not
vectorized), so POCL apparently does not vectorize the current form in that combination (the
generated code was not inspected; why only this combination is not known).

Writing a selected value to the same place (a solid node reads the value currently at its write
location and writes it back) would be 1.7× faster for Float64 + BGK, but it is not used: on Metal it
makes 3D 5–8 % slower, and the location a solid node writes back to is read by a neighbouring fluid
node in the same step (the value does not change, but it is formally a data race and breaks the
current guarantee that reads and writes of different nodes do not overlap).

### Other

- Simulations with moving walls are slower than those with static walls on the CPU, because the
  branch prevents vectorization.
- Turbulence models (issue #37, `scripts/19_turbulence_models.jl`, measured on a busy machine):
  `Smagorinsky` stays within the node and cost 0–15 % on Metal in D2Q9 and D3Q19 and 10–30 % on the
  CPU; `WALE` runs the velocity kernel once more every step and reads the neighbours' velocities, and
  ran at 0.3–0.7 times the speed of the same operator without a model.
- No numbers of other codes are given here; they will be added under the rules of PROTOCOL.md
  section 5.
