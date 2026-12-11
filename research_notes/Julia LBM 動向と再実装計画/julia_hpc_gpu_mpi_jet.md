# Julia HPC stack (CPU / GPU / MPI) and LBM performance techniques for a portable Julia LBM package — state as of 2026-12-11

Reading notes for the report writer:

- "Registry check 2026-12-11" means I read the package's `Versions.toml` / `Compat.toml` / `WeakDeps.toml` in the Julia General registry on that date; release dates come from the GitHub releases API on the same date. These are the most reliable version claims in this file.
- Several web pages were read through an automated page summarizer. Numbers taken that way (FluidX3D benchmark table, esoteric-pull paper table) are marked "extracted via summarizer — re-check against the original before quoting".
- Anything in an "Inferences" block is my own reasoning or prior knowledge and was NOT confirmed against a source in this session unless a link is given.
- I ran about 22 tool calls (over the suggested 15); the remaining holes are listed under each "Gaps" block.

## 1. GPU portability layers: status, versions, limitations, and what the big packages actually use

### Takeaway
KernelAbstractions.jl (KA) is the de facto portability layer: Oceananigans, WaterLily, Trixi, AcceleratedKernels and GPUArrays itself all build on it, and vendor back-ends are loaded as weak dependencies. The main hazard in late 2026 is the KA 0.9 -> 0.10 transition: Metal.jl >= 1.12.1 and GPUArrays >= 12.3 require KA 0.10, while the latest Oceananigans is still capped at KA 0.9, and WaterLily reported a 2.5x slowdown for one loop shape after a KA version change.

### Cited Findings

Versions (registry check 2026-12-11):

| Package | Latest version | Release date (GitHub API) | Julia compat of current series |
|---|---|---|---|
| KernelAbstractions | 0.10.9 | 2026-11-25 | 1.10+ (for 0.10) |
| CUDA | 6.6.0 | 2026-12-05 | 1.10+ (verified for 5.8.3–6 row) |
| AMDGPU | 2.13.1 | not checked | 1.10+ |
| Metal | 1.13.0 | 2026-12-04 | 1.10+ |
| oneAPI | 2.11.0 | not checked | 1.10+ |
| GPUArrays | 12.4.0 | not checked | 1.10+ |
| ParallelStencil | 0.17.2 | 2026-11-01 | 1.10+ |
| AcceleratedKernels | 0.5.15 | not checked | 1.10+ |
| OpenCL | 1.0.0 | not checked | not checked |
| Oceananigans | 0.119.0 | not checked | 1.10+ |
| WaterLily | 1.12.0 | 2026-11-26 | 1.11+ (for 1.9 and later) |
| Trixi | 0.18.9 | not checked | 1.10+ |
| Chmy | 0.1.28 | not checked | 1.10+ |

- Sources for the table: General registry files, e.g. [KernelAbstractions Versions.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/K/KernelAbstractions/Versions.toml), [Metal Compat.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/M/Metal/Compat.toml), [WaterLily Compat.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/W/WaterLily/Compat.toml); release dates from the [KernelAbstractions releases page](https://github.com/JuliaGPU/KernelAbstractions.jl/releases) and the equivalent GitHub releases API for the other repositories.
- KA 0.9 and 0.10 are maintained in parallel: v0.9.46–0.9.48 were published as backports on 11–16 Nov 2026 between v0.10.7 (9 Nov) and v0.10.8 (18 Nov) — [KernelAbstractions releases](https://github.com/JuliaGPU/KernelAbstractions.jl/releases)
- KA 0.10.x release notes are dominated by POCL work on the host side: "POCL runs kernels on Julia's threads (#906)", cheaper host kernel launches (#941), "ports isbits support to the CPU backend (#943)", POCL BFloat16 support, POCL exception reporting; 0.10.8 "re-adds Enzyme support"; 0.10.9 works around a Julia 1.12 bug in tests. A new sub-package `KernelInterface` (v0.4.7, 2026-11-20) is released from the same repository — [KernelAbstractions releases](https://github.com/JuliaGPU/KernelAbstractions.jl/releases)
- A downstream PR migrating to KA 0.10 notes that "on KernelAbstractions 0.10.7, `GPU === Backend` and `CPU() isa GPU` are both true", i.e. code that dispatches on `KernelAbstractions.GPU` vs `CPU` to distinguish device from host no longer works as before (third-party developer note, not KA documentation) — [GeometricOptimizers.jl PR #183](https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/183)
- Ecosystem split on the KA version (registry check 2026-12-11):
  - Metal >= 1.12.1 requires `KernelAbstractions = 0.10`; Metal 1.12+ requires `GPUArrays = 12.1–12` — [Metal Compat.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/M/Metal/Compat.toml)
  - GPUArrays >= 12.3 requires `KernelAbstractions = 0.10` — [GPUArrays Compat.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/G/GPUArrays/Compat.toml)
  - Oceananigans (0.101 and all later versions) requires `KernelAbstractions = 0.9.39 – 0.9`, i.e. it has not moved to 0.10 — [Oceananigans Compat.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/O/Oceananigans/Compat.toml)
  - WaterLily >= 1.11 accepts `0.9.1 – 0.9` and `0.10.2 – 0.10` — [WaterLily Compat.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/W/WaterLily/Compat.toml)
  - Trixi >= 0.17.22 accepts `0.9.38 – 0.10`; AcceleratedKernels 0.5+ accepts `0.9.43 – 0.10` — [Trixi Compat.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/T/Trixi/Compat.toml), [AcceleratedKernels Compat.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/A/AcceleratedKernels/Compat.toml)
- WaterLily issue: a KA version change made time steps about 2.5x slower than on KA 0.9 for 4-D loops over vector fields; KA PR #912 ("Launch ndranges with more than three dimensions on the N-d grid") addresses it (as reported by search summary; I did not read the issue body) — [WaterLily issue #410](https://github.com/WaterLily-jl/WaterLily.jl/issues/410), [KernelAbstractions PR #912](https://github.com/JuliaGPU/KernelAbstractions.jl/pull/912)
- GPUArrays itself was ported onto KA in v11 (post dated 2025-01-07), so array broadcasting/mapreduce on all back-ends runs through KA kernels (title and date seen; body not read) — [GPUArrays v11: Port to KernelAbstractions.jl](https://juliagpu.org/post/2025-01-07-gpuarrays-11/)
- KA is "not a superset of the vendor-specific Julia parallel implementations but rather the common denominator"; CUDA.jl features are not always available through KA — [Evaluation of Juliana Tool (FGCS, 2025)](https://www.sciencedirect.com/science/article/pii/S0167739X25001086)

Metal.jl / Apple Silicon:

- Apple GPUs have no double-precision arithmetic; Float64 cannot be used in GPU code, and `mtl` converts data to Float32. Metal.jl requires an Apple-silicon Mac (M1 or newer), macOS 15 or later, and the native arm64 Julia build — [JuliaGPU Apple Metal page](https://juliagpu.org/backends/metal/)
- In kernels the failure appears as `InvalidIRError: ... unsupported use of double value`; the docs say to use Float32 literals (`2f0 * x`, not `2.0 * x`) and recommend KA with `MetalBackend()` for portable kernels — [Metal.jl kernel programming docs](https://metal.juliagpu.org/dev/usage/kernel/)
- Creating an `MtlArray` from Float64 data errors early with "Metal does not support Float64 values, try using Float32 instead" — [AcceleratedKernels debugging docs](https://juliagpu.github.io/AcceleratedKernels.jl/dev/debugging)
- Float64 can sneak in from library code even when user data is Float32 (example: inverting `ComplexF32`) and triggers the same error — [Julia Discourse thread](https://discourse.julialang.org/t/inverting-complexf32-with-metal-jl-throws-an-error/137991)
- I found no 2026 release note adding Float64 support to Metal.jl — [JuliaGPU Apple Metal page](https://juliagpu.org/backends/metal/)

What the large packages use:

- Oceananigans: "most of Oceananigans.jl software is hardware-agnostic through the Julia package KernelAbstractions.jl, which enables performance portability targeting CPUs and different GPU vendors" — [Oceananigans arXiv 2309.06662](https://arxiv.org/pdf/2309.06662)
- Oceananigans declares CUDA, AMDGPU, Metal, oneAPI, GPUArrays, Enzyme, Reactant and NCCL as weak dependencies (registry check 2026-12-11) — [Oceananigans WeakDeps.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/O/Oceananigans/WeakDeps.toml)
- Oceananigans performance claims: runs on 64 A100 GPUs (16 nodes); a 16 km sea-ice simulation reaches 1.5 simulated years per day on one H100; authors estimate a 20–80x efficiency gain over the state of the art (authors' own estimate) — [Silvestri et al., JAMES 2025](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2024MS004465), [Wagner et al. arXiv 2502.14148](https://arxiv.org/pdf/2502.14148)
- WaterLily: uses KA to multi-thread on CPU and run on GPU back-ends; CUDA and AMDGPU are weak dependencies (no Metal or oneAPI weak dependency in the registry) — [WaterLily README](https://github.com/WaterLily-jl/WaterLily.jl/blob/master/README.md), [WaterLily WeakDeps.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/W/WaterLily/WeakDeps.toml)
- WaterLily performance: up to two orders of magnitude speed-up on a supercomputer GPU versus serial CPU, and 1.57 ns per degree of freedom per time step on the largest grid on an NVIDIA H100; CPU execution stagnates at log2(N)=21 while GPU still improves at the finest grid — [Weymouth & Font, arXiv 2407.16032](https://arxiv.org/pdf/2407.16032)
- Earlier WaterLily paper: up to 182x speed-up using CUDA kernels — [Weymouth & Font, arXiv 2304.08159](https://arxiv.org/pdf/2304.08159)
- Trixi: main package now carries a KA dependency (`0.9.38 – 0.10`) and weak dependencies on CUDA, CUDACore, AMDGPU and Metal, which indicates in-tree KA-based GPU support rather than only a side project (registry check 2026-12-11) — [Trixi Compat.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/T/Trixi/Compat.toml), [Trixi WeakDeps.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/T/Trixi/WeakDeps.toml)
- TrixiCUDA is not registered in the General registry (lookup returned nothing on 2026-12-11) — [General registry path T/TrixiCUDA](https://raw.githubusercontent.com/JuliaRegistries/General/master/T/TrixiCUDA/Versions.toml)
- ParallelStencil: back-ends listed are Threads, Polyester, CUDA, AMDGPU and Metal, with KernelAbstractions noted as a further option; back-end, float type and dimension are fixed by `@init_parallel_stencil(Threads, Float64, 3)`; claims "performance similar to CUDA C / HIP" (no benchmark on the README) and Enzyme differentiation of kernels — [ParallelStencil README](https://raw.githubusercontent.com/omlins/ParallelStencil.jl/main/README.md)
- ParallelStencil weak dependencies: AMDGPU, CUDA, Metal, oneAPI, KernelAbstractions, Polyester, Enzyme (registry check 2026-12-11) — [ParallelStencil WeakDeps.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/P/ParallelStencil/WeakDeps.toml)
- AcceleratedKernels: cross-architecture parallel algorithms built on KA, with weak dependencies on CUDA, CUDACore, AMDGPU, Metal, oneAPI and OpenCL — [AcceleratedKernels paper, arXiv 2507.16710](https://arxiv.org/pdf/2507.16710), [AcceleratedKernels WeakDeps.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/A/AcceleratedKernels/WeakDeps.toml)
- A package named `CUDACore` now appears as a weak dependency of Trixi and AcceleratedKernels, suggesting CUDA.jl 6 was split into a core package plus the full package — [Trixi WeakDeps.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/T/Trixi/WeakDeps.toml)

### Inferences
- Recommended approach for a new stencil/LBM package: write kernels directly with KA `@kernel` (as Oceananigans, WaterLily and Trixi do), keep arrays generic (`AbstractArray` parameters, `KernelAbstractions.get_backend(f)`), and load CUDA/AMDGPU/Metal through package extensions. ParallelStencil is the alternative when one wants its ready-made communication hiding with ImplicitGlobalGrid, at the cost of a module-level, macro-time choice of back-end and float type, which fits a "loosely typed front-end, runtime back-end choice" design poorly.
- Set the package's KA compat to cover both `0.9` and `0.10` (as WaterLily, Trixi and AcceleratedKernels do) and test both in CI. Local Metal testing forces KA 0.10 (Metal >= 1.12.1), while a user environment that also contains Oceananigans is held at KA 0.9.
- Do not dispatch on `KernelAbstractions.CPU` vs `KernelAbstractions.GPU` to choose algorithms; under KA 0.10 that distinction reportedly collapsed. Dispatch on the concrete back-end type or on a package-owned trait.
- Benchmark the host back-end on both KA series before choosing a loop shape. The WaterLily regression was specific to 4-D ndranges; an LBM kernel should launch over the 2-D/3-D spatial range and unroll the Q direction inside the kernel, which sidesteps that case.
- Because Metal has no Float64, the float type must be a type parameter everywhere (`T<:AbstractFloat`), all literals must be written as `T(…)`/`one(T)`/rationals, and lattice weights must be stored in `T`. Metal then acts as a free local lint for accidental Float64 promotion that CUDA would silently accept (and run slower).
- GPUArrays broadcasting is adequate for initialisation, macroscopic-moment output and diagnostics, but a fused stream–collide step needs neighbour indexing and should be an explicit kernel.

### Gaps
- I did not read the KA v0.10.0 release notes themselves; the "POCL becomes the host back-end" and "`CPU() isa GPU`" picture is assembled from 0.10.5–0.10.9 notes and one third-party PR. Confirm in the KA changelog before relying on it.
- KA compat of CUDA.jl 6.x was not verified (the registry row I parsed covers CUDA 5.8.3–5.x: `KernelAbstractions = 0.9.38 – 0.9`; CUDA 6 may declare it via CUDACore). Whether CUDA 6 + Metal 1.13 can be co-installed with one KA version is therefore unconfirmed.
- TrixiCUDA.jl status (repository activity, whether it is superseded by in-tree KA support) was not checked; no Trixi GPU paper was read.
- oneAPI.jl and AMDGPU.jl limitations, and current Metal.jl limitations other than Float64 (e.g. unified-memory behaviour, maximum buffer size), were not researched.
- Chmy.jl (KA-based successor work from the ParallelStencil group) is registered at 0.1.28 but was not researched.
- No JuliaCon 2025/2026 talk was consulted.

## 2. Distributed memory: MPI.jl, halo-exchange packages, GPU-aware MPI, multi-GPU scaling

### Takeaway
MPI.jl 0.20 with a system GPU-aware MPI is the base layer; `CuArray` and `ROCArray` can be passed directly as buffers. ImplicitGlobalGrid.jl is the most proven halo-exchange package for regular grids (93–95%+ weak-scaling efficiency on 1000–2000 P100 GPUs), but those numbers come from one group on old hardware and rely on communication hiding.

### Cited Findings
- Versions (registry check 2026-12-11): MPI 0.20.29; ImplicitGlobalGrid 0.18.0 (released 2026-11-02, Julia 1.10+, requires `MPI = 0.20`); MPIHaloArrays 0.4.1; PartitionedArrays 0.5.14; PencilArrays 0.19.13; HaloArrays 0.17.1 — [MPI Versions.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/M/MPI/Versions.toml), [ImplicitGlobalGrid Compat.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/I/ImplicitGlobalGrid/Compat.toml)
- GPU-aware MPI "requires in most cases to use a system provided MPI installation"; `CUDA.CuArray` and `AMDGPU.ROCArray` can be passed directly as send/receive buffers for point-to-point and collective operations; one-sided operations are often unsupported — [MPI.jl usage docs](https://juliaparallel.org/MPI.jl/stable/usage/)
- Checks: `MPI.has_cuda()` / `MPI.has_rocm()` (OpenMPI), plus test scripts `alltoall_test_cuda.jl`, `alltoall_test_cuda_multigpu.jl`, `alltoall_test_rocm.jl`. For oneAPI no MPI implementation offers a query; `MPI.has_oneapi()` only reads `JULIA_MPI_HAS_ONEAPI` — [MPI.jl usage docs](https://juliaparallel.org/MPI.jl/stable/usage/)
- On Cray systems a preload may be needed (`preloads = ["libmpi_gtl_hsa.so"]`, `preloads_env_switch = "MPICH_GPU_SUPPORT_ENABLED"`) — [MPI.jl usage docs](https://juliaparallel.org/MPI.jl/stable/usage/)
- Multiple GPUs per node: split a node-local communicator with `MPI.COMM_TYPE_SHARED` and select the device by local rank, or control visibility through the scheduler / `CUDA_VISIBLE_DEVICES` / `ROCM_VISIBLE_DEVICES` — [MPI.jl usage docs](https://juliaparallel.org/MPI.jl/stable/usage/)
- `mpiexecjl` (Unix only, installed by `MPI.install_mpiexecjl()`) takes `--project` to pick the MPI binary configured for that project — [MPI.jl usage docs](https://juliaparallel.org/MPI.jl/stable/usage/)
- The MPI.jl usage page documents no Metal/`MtlArray` buffer support — [MPI.jl usage docs](https://juliaparallel.org/MPI.jl/stable/usage/)
- ImplicitGlobalGrid + ParallelStencil scaling: parallel efficiency over 95% on up to 1024 GPUs for a nonlinear 3-D poro-visco-elastic two-phase flow solver, and 93% on 2197 GPUs for 3-D heat diffusion, on Piz Daint (NVIDIA P100) — [Omlin, Räss, Utkin, "Distributed Parallelization of xPU Stencil Computations in Julia", arXiv 2211.15716](https://ar5iv.labs.arxiv.org/html/2211.15716)
- Those efficiencies are relative to the best known single-GPU implementation (CUDA C and Julia), so single-GPU efficiency is itself below 100% because of communication/computation overlap — [arXiv 2211.15716](https://ar5iv.labs.arxiv.org/html/2211.15716)
- `@hide_communication` (needed for near-ideal weak scaling) was described on the forum as a GPU-only capability of the ParallelStencil + ImplicitGlobalGrid combination — [Julia Discourse: ParallelStencil + ImplicitGlobalGrid with multiple GPUs](https://discourse.julialang.org/t/parallelstencil-implicitglobalgrid-with-multiple-gpus/96585)
- Counter-example on CPU: a user measured 57% and 35% efficiency on 2 and 4 cores for the diffusion example; the reply attributed it to poor CPU-thread scaling, not to the GPU path (thread from 2021) — [Julia Discourse: Poor scaling results with ImplicitGlobalGrid.jl](https://discourse.julialang.org/t/poor-scaling-results-with-implicitglobalgrid-jl/65170)
- ImplicitGlobalGrid weak dependencies are CUDA, AMDGPU, Polyester, LoopVectorization and StaticArrays; there is no Metal weak dependency (registry check 2026-12-11) — [ImplicitGlobalGrid WeakDeps.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/I/ImplicitGlobalGrid/WeakDeps.toml)
- Oceananigans requires `MPI = 0.20.6 – 0.20` and lists NCCL as a weak dependency; Trixi requires `MPI = 0.20.27 – 0.20` as a hard dependency — [Oceananigans Compat.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/O/Oceananigans/Compat.toml), [Trixi Compat.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/T/Trixi/Compat.toml)
- For comparison, FluidX3D does multi-GPU by domain decomposition over PCIe within one machine, across vendors, without MPI (extracted via summarizer) — [FluidX3D README](https://github.com/ProjectPhysX/FluidX3D/blob/master/README.md)

### Inferences
- Make MPI a package extension (weak dependency), not a hard dependency, so the macOS development machine and single-GPU users never need to configure MPI. Trixi's hard dependency is the counter-example; Oceananigans also has it as a hard dependency.
- Since neither MPI.jl nor ImplicitGlobalGrid documents Metal buffers, local MPI testing on the Mac should run with the CPU back-end (2–8 ranks); MPI + GPU can only be tested on the cluster. The halo layer therefore needs a host-staging fallback (pack on device with a KA kernel, copy to a host buffer, `MPI.Isend`) in addition to the GPU-aware path.
- For LBM the halo exchange only has to carry the populations that cross each face (5 of 19 for D3Q19 faces, fewer for edges), so a custom pack/unpack kernel is cheaper than exchanging full ghost layers with a generic package. ImplicitGlobalGrid's `update_halo!` exchanges whole arrays; whether it can be fed a subset per direction was not checked.
- In-place streaming schemes (AA, esoteric pull) change which populations sit in the halo on even and odd steps; this complicates reuse of generic halo packages and is an argument for owning the exchange code.

### Gaps
- MPIHaloArrays.jl and PartitionedArrays.jl were only version-checked; their GPU support and suitability for structured-grid LBM were not researched.
- No multi-GPU scaling result on current hardware (A100/H100/MI300) for ParallelStencil/ImplicitGlobalGrid was found; the cited numbers are P100-era. Oceananigans' and Trixi's own MPI scaling curves were not read in detail.
- MPI.jl + Julia threads interaction (`MPI.Init(threadlevel=…)`) is not covered on the page I read.
- No published multi-GPU scaling for any Julia LBM code was found.

## 3. LBM memory layouts and streaming schemes; reported MLUPS; what is realistic in Julia with KernelAbstractions

### Takeaway
LBM on GPUs is memory-bandwidth-bound, so the bytes moved per node per step decide performance: two-lattice pull moves 171 B (D3Q19, FP32) and stores 169 B/node, esoteric pull moves 153 B and stores 93 B, and FP16 storage cuts that to 77 B / 55 B. On dedicated GPUs the streaming scheme changes speed by only a few percent, so the benefit of in-place schemes is memory capacity, not speed. I found no published MLUPS figure for any Julia LBM code.

### Cited Findings
- Storage and bandwidth per scheme for D3Q19, FP32 (formulas from the paper's Table 1; extracted via summarizer — re-check): One-Step Pull/Push `8q+4d+5` = 169 B/node storage, `9q` = 171 B/node/step traffic; AA-pattern 93 B storage, 171 B traffic; Esoteric Twist and Esoteric Pull/Push 93 B storage, `8q+1` = 153 B traffic. With FP32 arithmetic and FP16 storage: 55 B storage, 77 B traffic — [Lehmann, "Esoteric Pull and Esoteric Push", Computation 10(6):92, 2022](https://www.mdpi.com/2079-3197/10/6/92)
- Esoteric pull mechanics: in each `stream_collide`, only negative-direction populations are pulled from regular streaming neighbours before collision and only positive-direction populations are pushed after it; on odd steps the same slots are read in opposite orientation. Populations are always written back to the locations they were read from, so one copy suffices. Results are stated to be bitwise identical to Esoteric Twist — [Lehmann 2022](https://www.mdpi.com/2079-3197/10/6/92)
- Esoteric pull gives implicit bounce-back: boundary nodes are skipped by a guard clause so their populations are never flipped, and fluid nodes need not read neighbour flags (saving `q−1` bytes per node per step) — [Lehmann 2022](https://www.mdpi.com/2079-3197/10/6/92)
- Implementation size: the streaming is "two four-line loops", generic over velocity sets, about one tenth of the code of the existing scheme; Esoteric Twist by contrast needs manually written indices per velocity set — [Lehmann 2022](https://www.mdpi.com/2079-3197/10/6/92)
- AA-pattern: single buffer; one step parity does collision plus a double streaming, the other only collides; the asymmetry does not force duplicate kernels because load/store helpers can switch on step parity — [Lehmann 2022](https://www.mdpi.com/2079-3197/10/6/92); original AA-pattern paper: [Bailey et al. 2009, "Accelerating Lattice Boltzmann Fluid Flow Simulations Using Graphics Processors"](https://www2.cs.arizona.edu/~pbailey/Accelerating_GPU_LBM.pdf)
- Bailey et al. report a GPU D3Q19 simulation reaching 300 MLUPS (2009 hardware) — [Bailey et al. 2009](https://www2.cs.arizona.edu/~pbailey/Accelerating_GPU_LBM.pdf)
- Shift-and-Swap Streaming and Periodic Shift are described as AA-pattern-like variants that benefit languages with pointer arithmetic — [Lehmann 2022](https://www.mdpi.com/2079-3197/10/6/92)
- Scheme comparison on an NVIDIA A100 40 GB, D3Q19 SRT, FP32, in MLUPs/s (extracted via summarizer — re-check against the paper's figure): One-Step Pull 8816; One-Step Push 8675; AA-pattern 8269; Esoteric Twist 8483; Esoteric Pull 8522 — [Lehmann 2022](https://www.mdpi.com/2079-3197/10/6/92)
- On most dedicated GPUs esoteric pull differs only insignificantly from One-Step Pull; on integrated GPUs and CPUs it is noticeably faster — [Lehmann 2022 (Bayreuth copy of PRE/Computation material)](https://epub.uni-bayreuth.de/6559/1/EN11981.pdf)
- Free-surface extension with esoteric pull: memory drops from 181 to 105 B/node with about a 20% performance loss — [Lehmann 2022](https://www.mdpi.com/2079-3197/10/6/92)
- DDF shifting: store `f_i − w_i` instead of `f_i` and adapt the equilibrium; this "substantially reduc[es] numerical loss of significance at no additional computational cost", most visibly for FP16 — [Lehmann et al., "On the accuracy and performance of the lattice Boltzmann method with 64-bit, 32-bit and novel 16-bit number formats", arXiv 2112.08926](https://ar5iv.labs.arxiv.org/html/2112.08926)
- FP16 schemes keep arithmetic in FP32 and only store populations in 16 bits (FP16S, FP16C; posit16 also evaluated) — [arXiv 2112.08926](https://ar5iv.labs.arxiv.org/html/2112.08926)
- FluidX3D memory: 55 B/cell with esoteric pull + FP16 (about 19 million cells per GB) versus about 344 B/cell for a traditional FP64 code (about 3 million cells per GB); traffic 153 B (FP32/FP32) or 77 B (FP32/FP16) per step; 363 / 406 / 1275 FLOPs per step for FP32, FP16S, FP16C; performance "only limited by memory bandwidth" — [FluidX3D README](https://github.com/ProjectPhysX/FluidX3D/blob/master/README.md)
- FluidX3D single-device benchmarks, D3Q19 SRT, MLUPs/s, FP32/FP32 | FP32/FP16S | FP32/FP16C (extracted via summarizer — re-check): RTX 4090 5624 | 11091 | 11496; RTX 5090 9522 | 18459 | 19141; A100 SXM4 40 GB 8522 | 16013 | 11251; H100 SXM5 80 GB 17602 | 29561 | 20227; AMD MI300X 22867 | 41327 | 31670 — [FluidX3D README](https://github.com/ProjectPhysX/FluidX3D/blob/master/README.md)
- FluidX3D on Apple GPUs, best of the three precisions, MLUPs/s (extracted via summarizer — re-check): M1 759; M1 Pro 2329; M1 Max 4496; M1 Ultra 8418; M2 Pro 2374; M2 Max 4641; M2 Ultra 8769; M3 Ultra 8174; M5 1613 — [FluidX3D README](https://github.com/ProjectPhysX/FluidX3D/blob/master/README.md)
- FluidX3D on dual-socket CPUs, best precision, MLUPs/s (measured before its v3.9 CPU optimisations; extracted via summarizer): 2x Xeon 6979P 8135; 2x EPYC 9754 5179; 2x EPYC 9654 4092 — [FluidX3D README](https://github.com/ProjectPhysX/FluidX3D/blob/master/README.md)
- Older CUDA reference points: 682 MLUPS on a GTX Titan for D3Q19 double precision (72% of peak memory bandwidth) in a memory-layout study for sparse 3-D geometries; over 1036 MLUPS on K5000M/K20C in another study — [Memory layout in GPU implementation of LBM for sparse 3D geometries](https://www.researchgate.net/publication/309766280_Memory_layout_in_GPU_implementation_of_lattice_Boltzmann_method_for_sparse_3D_geometries)
- Sparse-geometry GPU implementations (indirect addressing / tiles) are an established line of work — [A new GPU implementation for lattice-Boltzmann simulations on sparse geometries, arXiv 1611.02445](https://arxiv.org/pdf/1611.02445)
- Julia LBM landscape (GitHub search for "lattice boltzmann" language:Julia, sorted by stars, 2026-12-11): the most-starred repository has 31 stars (Swalbe.jl, thin-film LBM, last push 2026-10-29); others include lbxflow (21 stars, last push 2024), LatBo.jl (21, 2017), OpenLUDWIG ("experimental GPU-native" solver, 16 stars, last push 2026-02), OPEN_Ludwig forks (D3Q27/D3Q39 entropic KBC), LBMengine.jl (3 stars, 2026-09). No general-purpose, widely adopted GPU/MPI Julia LBM package appears — [GitHub repository search](https://api.github.com/search/repositories?q=lattice+boltzmann+language:Julia&sort=stars&per_page=25)
- No package named LatticeBoltzmann, TrixiLBM or Lattice_Boltzmann_Method is registered in General (lookups returned nothing on 2026-12-11) — [General registry path L/LatticeBoltzmann](https://raw.githubusercontent.com/JuliaRegistries/General/master/L/LatticeBoltzmann/Versions.toml)

### Inferences
- Bandwidth estimate for planning: MLUPS ≈ usable memory bandwidth / bytes per node per step. At 171 B (two-lattice FP32 D3Q19) a device delivering 100 GB/s tops out near 585 MLUPS; at 153 B near 650; at 77 B near 1300. FluidX3D reaches 80–88% of that roofline on RTX 4090/5090; a first KA implementation should be judged against the same roofline, not against CPU serial speed-up.
- Realistic implementation order in Julia + KA:
  1. Two-lattice (AB) pull, fused stream–collide, SoA layout, Float32. Simplest, no parity logic, easiest halo exchange, easiest to validate; costs 2x population memory.
  2. Esoteric pull, selected by a type parameter (e.g. `Streaming` singleton). The scheme is index arithmetic plus step parity in a single kernel with one array, which KA can express; it needs no pointer swaps. Race-freedom relies on each slot being read and written by exactly one node per step, which holds for the scheme as described.
  3. DDF shifting: an algebraic change to the equilibrium and moments, back-end independent, worthwhile from the start for Float32 accuracy (Metal forces Float32 anyway).
  4. FP16 storage with FP32 arithmetic: store `Float16` arrays and convert on load/store inside the kernel. Whether `Float16` load/store compiles efficiently on every back-end (Metal, CUDA, AMDGPU, host) was not verified; FluidX3D's FP16C is a custom format that would need a hand-written codec.
- Swap-based and shift-and-swap schemes rely on in-kernel pointer tricks or sequential ordering and are a poor fit for data-parallel KA kernels; skip them.
- Layout: SoA is the natural choice on GPU. In Julia either a single `Array{T,D+1}` with Q as the last dimension (column-major keeps each population contiguous in space) or a tuple of Q arrays. One array with a trailing Q dimension is simpler for `adapt`, halo packing and I/O.
- For porous media, indirect addressing (a fluid-node list plus a neighbour index table of `Int32`) costs an extra 4·(q−1) bytes of index traffic per node per step unless combined with AA/esoteric indexing; it pays off only below a porosity threshold. Treat it as a separate `AbstractLattice`/grid type sharing the collision code, not as a variant of the dense kernel.
- Since there is no established Julia GPU LBM package and no published Julia MLUPS, the package's own benchmark (MLUPS and % of roofline on M-series via Metal and on an NVIDIA card) would be new information; FluidX3D's Apple numbers (e.g. M1 Max 4496, M2 Max 4641 MLUPs/s at best precision) are the reference to compare against.

### Gaps
- Geier & Schönherr 2017 (Esoteric Twist) was not read directly; everything about it here comes from Lehmann's comparison.
- The A100 five-scheme table and the FluidX3D per-device numbers were produced by a page summarizer; the summarizer could not read the FluidX3D per-precision rows for Apple GPUs and CPUs, nor the multi-GPU benchmark section.
- No measurement of any Julia LBM kernel (KA, CUDA.jl or ParallelStencil) in MLUPS was found; "Julia can reach X% of FluidX3D" cannot be sourced.
- Whether OpenLUDWIG / OPEN_Ludwig use KA, CUDA.jl directly, or something else, and their performance, was not checked.
- Sparse/indirect-addressing papers were identified by title and snippet only; no quantitative porosity break-even was extracted.
- SoA vs AoS: no source read this session quantifies the difference; the recommendation above is prior knowledge.

## 4. Julia language design: lattice descriptors, type-stable GPU-compilable kernels, loose front-end to concrete back-end; relevant Julia versions

### Takeaway
As of 2026-12-11 the Julia release lines are 1.13.5 (current stable), 1.12.7, 1.11.9 and 1.10.14 (LTS); the whole GPU stack requires Julia 1.10+, WaterLily already requires 1.11+, and current JET requires 1.12+. `--trim`/juliac shipped as experimental in 1.12 and I found no evidence that it has left experimental status. Design guidance for singleton lattice types, `Val`, unrolled loops and function barriers is standard Julia practice, but I did not source it from documentation in this session (see Inferences).

### Cited Findings
- Latest stable patch per minor series (official versions manifest, 2026-12-11): 1.10.14, 1.11.9, 1.12.7, 1.13.5 — [Julia versions.json](https://julialang-s3.julialang.org/bin/versions.json)
- Julia 1.13 highlights were published 2026-09-10; 1.13 is claimed to take roughly 30% less time to precompile packages than 1.12 and roughly 10–20% less than 1.10 (LTS) — [Julia 1.13 Highlights](https://julialang.org/blog/2026/09/julia-1.13-highlights/)
- 1.10 is still referred to as the LTS series in 2026 (1.10.13 announced as "the thirteenth patch release in the 1.10 long-term support (LTS) series") — [Julia v1.10.13 release announcement](https://discourse.julialang.org/t/julia-v1-10-13-has-been-released/141683)
- Julia 1.12 added the experimental `--trim` option, which creates smaller binaries by removing code not proven reachable from entry points — [Julia v1.12 release notes](https://docs.julialang.org/en/v1.12-dev/NEWS), [Julia 1.12 highlights](https://julialang.org/blog/2025/10/julia-1.12-highlights/)
- Users report on the order of 100 trim-verify errors on nightly/rc builds for non-trivial code, i.e. trim-clean code is not guaranteed — [Julia Discourse, trimming tag](https://discourse.julialang.org/tag/trimming)
- Minimum Julia versions imposed by dependencies (registry check 2026-12-11): KA 0.10, CUDA, AMDGPU, Metal, oneAPI, GPUArrays, AcceleratedKernels, ImplicitGlobalGrid, ParallelStencil, Oceananigans and Trixi all require Julia 1.10+; WaterLily 1.9+ requires Julia 1.11+; JET 0.12+ requires Julia 1.12+ — [KernelAbstractions Compat.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/K/KernelAbstractions/Compat.toml), [WaterLily Compat.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/W/WaterLily/Compat.toml), [JET Compat.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/J/JET/Compat.toml)
- StaticArrays is at 1.9.26 and is a dependency of Oceananigans, Trixi and WaterLily — [StaticArrays Versions.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/S/StaticArrays/Versions.toml), [Trixi Compat.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/T/Trixi/Compat.toml)
- GPU kernels reject Float64 on Metal with an `InvalidIRError`, and the docs prescribe Float32 literals; this is a concrete constraint on how generic kernels must write constants — [Metal.jl kernel programming docs](https://metal.juliagpu.org/dev/usage/kernel/)
- KA 0.10.5 "ports isbits support to the CPU backend", consistent with kernel arguments having to be isbits on the host back-end as well as on GPUs under KA 0.10 — [KernelAbstractions releases](https://github.com/JuliaGPU/KernelAbstractions.jl/releases)
- WaterLily tracks "various small inlining/closure fixes" as an issue, showing that closures and inlining in KA kernels are a recurring practical concern in a production KA code — [WaterLily issue #410](https://github.com/WaterLily-jl/WaterLily.jl/issues/410)
- JET's optimisation analysis explicitly detects captured variables and runtime dispatch — [JET optimisation analysis docs](https://aviatesk.github.io/JET.jl/dev/optanalysis/)

### Inferences
All points below are standard Julia practice from my prior knowledge; none was checked against a source in this session.

- Lattice descriptor: singleton types `struct D2Q9 <: AbstractLattice{2,9} end`, `struct D3Q19 <: AbstractLattice{3,19} end`, with D and Q as type parameters of the abstract supertype so `ndims`/`Q` are compile-time constants. Velocities and weights are returned by pure functions of the type (`velocities(::D2Q9) = (SVector(0,0), …)` as an `NTuple{Q,SVector{D,Int}}`; `weights(::D2Q9, ::Type{T}) where T = T.((4//9, 1//9, …))`). Rationals converted to `T` avoid Float64 literals and so compile on Metal.
- Pass the lattice as a value (`lat::D2Q9`) rather than `Val(:D2Q9)`; singleton instances dispatch like `Val` and read better. Reserve `Val{N}` for integers that must reach the type domain (e.g. unroll counts).
- Loop over Q inside the kernel with `ntuple(q -> …, Val(Q))` or `Base.Cartesian.@nexprs`/`@generated` so the loop is unrolled and results stay in tuples/`SVector`s (no heap allocation, GPU-compilable). Prefer `ntuple` + `@inline`; use `@generated` only where inference of `ntuple` closures fails, because `@generated` code is harder for tools to analyse and may be hostile to `--trim`.
- Collision operators (`BGK{T}`, `TRT{T}`, `MRT`, forcing terms) and boundary conditions as small immutable isbits structs, dispatched inside the kernel through `@inline` methods. All kernel arguments must be isbits after `Adapt.adapt` (no `Array`, `String`, `Function`-typed fields without a type parameter, no abstract fields).
- Avoid closures that capture variables which are reassigned (boxing); pass everything as explicit kernel arguments. Never reference non-`const` globals in kernels.
- Function barrier / loose front-end: user-facing constructors accept loosely typed input (`Real`, keyword arguments, `AbstractArray`, symbols) and do all normalisation once: promote to `T`, `adapt(backend, …)`, build a fully concretely parameterised `Simulation{L,T,A,C,B}`. `step!(sim)` then specialises on that concrete type; everything below `step!` is inferable. Type instability is allowed only above that barrier (setup, I/O, plotting).
- The float type `T` should come from the population array's `eltype`, never from literals; `Float32` is the default for GPU work and mandatory for Metal. Offer `Float64` for CPU/CUDA validation runs.
- Minimum supported Julia: 1.10 (LTS) is what the GPU stack requires and is a sensible floor; develop and run QA tooling on 1.12/1.13. If WaterLily-style reliance on newer features is wanted, 1.11 is the floor that package chose.
- `--trim`/juliac is not relevant to the core design now (GPU back-ends JIT-compile kernels at run time through GPUCompiler); writing fully inferable code keeps the option open for a CPU-only static binary later.
- Use `Adapt.jl` (4.8.1 in the registry) `@adapt_structure` on the simulation struct so one definition moves all fields to any back-end.

### Gaps
- Whether `--trim` is still experimental in Julia 1.13 was not confirmed from the 1.13 release notes.
- 1.11-specific (`Memory` type, `public` keyword) and 1.12-specific (threading changes, binding partitions) features relevant to this design were not researched beyond the `--trim` note.
- No source was fetched for the Julia performance tips, StaticArrays GPU behaviour, or `@generated` restrictions in GPU kernels; the Inferences list should be checked against the Julia manual and the CUDA.jl/KA documentation before being presented as cited fact.
- How Oceananigans/WaterLily/Trixi concretely structure their kernel argument types and front-end barriers (source-level reading) was not done.

## 5. Static analysis and QA tooling: JET, Aqua, AllocCheck, DispatchDoctor, Cthulhu, ExplicitImports, PrecompileTools, benchmarks; JET limits with GPU kernels

### Takeaway
JET is at 0.13.7 (2026-12-08) and moves fast: every release line is tied to specific Julia versions (JET 0.12+ needs Julia 1.12+; 0.13 added 1.14 support), so JET checks belong in a separate CI job pinned to one Julia version. `@test_opt` analyses a concrete call signature statically and stops at non-inferable calls; I found no documentation on applying JET to code compiled for a GPU target, so device-side checks have to come from the back-ends' own compilers.

### Cited Findings
- Versions (registry check 2026-12-11): JET 0.13.7; Aqua 0.8.19; AllocCheck 0.2.8 (Julia 1.10+); DispatchDoctor 0.4.29 (Julia 1.10+); Cthulhu 3.0.2; ExplicitImports 1.15.0; PrecompileTools 1.4.0; Chairmarks 1.3.1; BenchmarkTools 1.8.0; GPUCompiler 2.28.0 — [JET Versions.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/J/JET/Versions.toml), [AllocCheck Compat.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/A/AllocCheck/Compat.toml), [DispatchDoctor Compat.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/D/DispatchDoctor/Compat.toml)
- JET release cadence: v0.13.5 on 2026-11-24, v0.13.6 on 2026-12-07, v0.13.7 on 2026-12-08 — [JET.jl releases (GitHub)](https://github.com/aviatesk/JET.jl/releases)
- JET and Julia versions: JET 0.10.0 dropped Julia 1.11 and added 1.12 (1.11 users were told to stay on JET 0.9); 0.12.0 added Julia 1.13; 0.13.0 added Julia 1.14 — [JET CHANGELOG](https://raw.githubusercontent.com/aviatesk/JET.jl/master/CHANGELOG.md)
- The registry requires Julia 1.12+ for JET 0.12 and later, and Julia 1.11 for JET 0.9.19–0.9.x — [JET Compat.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/J/JET/Compat.toml)
- JET 0.11.0 breaking changes: `report_package` takes a `Module` instead of a package-name string, is reimplemented on Revise (Revise becomes a required dependency, incremental caching), and can no longer analyse packages that fail to load; `target_modules`/`ignored_modules` now include submodules by default. 0.11.2 parallelised `report_package` — [JET CHANGELOG](https://raw.githubusercontent.com/aviatesk/JET.jl/master/CHANGELOG.md), [ANN: JET v0.11](https://discourse.julialang.org/t/ann-jet-v0-11/133366)
- JET 0.10.7 removed the `ReportPass` interface and temporarily removed the Cthulhu extension — [JET CHANGELOG](https://raw.githubusercontent.com/aviatesk/JET.jl/master/CHANGELOG.md)
- JET 0.13.0: adds `AmbiguousMethodErrorReport`, `invoke` method-error reports and `@test`/`@test_throws` checks; top-level analysis stops at the first fatal error — [JET CHANGELOG](https://raw.githubusercontent.com/aviatesk/JET.jl/master/CHANGELOG.md)
- JET 0.13.7 fixes a segfault and spurious `ReadOnlyMemoryError` from `@generated` functions that throw on some runs; 0.13.5 makes `report_opt` report runtime dispatch in code passed to macros such as `@testset`; 0.13.4 fixes `@overlay` on `@MethodTable` methods (the mechanism GPU back-ends use for device overrides) in top-level analysis — [JET CHANGELOG](https://raw.githubusercontent.com/aviatesk/JET.jl/master/CHANGELOG.md)
- `@report_opt f(args...)` analyses the whole call graph for the argument types of that call; `@test_opt [broken=…] [skip=…] f(args...)` integrates with `Test`; function forms `report_opt(f, types)` / `test_opt` exist; there is no top-level entry point for optimisation analysis — [JET optimisation analysis docs](https://aviatesk.github.io/JET.jl/dev/optanalysis/)
- Configuration: `target_modules` limits reports to given modules; `ignored_modules` suppresses e.g. `Base`; `function_filter` exempts functions with intentional dispatch; `skip_noncompileable_calls` (default `true`) skips reports inside calls Julia would not compile for the inferred signature — [JET optimisation analysis docs](https://aviatesk.github.io/JET.jl/dev/optanalysis/)
- Limitation: the analysis terminates at non-inferable nodes and so can miss dispatch in their callees; it detects captured variables, runtime dispatch and optimisation abandoned for unresolvable recursion — [JET optimisation analysis docs](https://aviatesk.github.io/JET.jl/dev/optanalysis/)
- JET results can vary significantly with the Julia version, and JET often breaks on nightly — [Julia Discourse: Testing type stability across Julia and JET versions](https://discourse.julialang.org/t/testing-type-stability-across-julia-and-jet-versions/116289)
- Packages have failed PkgEval because of JET-based tests, a known ecosystem friction point — [Julia Discourse: What to do when packages fail PkgEval because of JET?](https://discourse.julialang.org/t/what-to-do-when-packages-fail-pkgeval-because-of-jet/123525)
- JET + KA in practice: a package's JET checks had to be changed when moving to KA 0.10 because of the `GPU === Backend` change; another package reports CPU and QA CI passing with KA 0.9.45 + JET 0.12.3 while its CUDA CI failed at dependency resolution — [GeometricOptimizers.jl PR #183](https://github.com/JuliaGNI/GeometricOptimizers.jl/pull/183), [ParallelParticleSwarms.jl PR #158](https://github.com/SciML/ParallelParticleSwarms.jl/pull/158)
- `@test_opt broken=true` is used in the wild and flipped to plain `@test_opt` once fixed (LinearSolve.jl) — [SciML/LinearSolve.jl PR #814](https://github.com/SciML/LinearSolve.jl/pull/814)
- KA open issues affect host-side analysis and behaviour, e.g. nested loops around `@synchronize` (fixed in 0.10.8, #894) — [KernelAbstractions releases](https://github.com/JuliaGPU/KernelAbstractions.jl/releases)

### Inferences
- JET sees host-compiled Julia. It can check (a) the front-end and driver code, and (b) the kernel body when the body is factored into an ordinary function that the `@kernel` merely calls. It does not see what GPUCompiler does for a device target (method-table overlays, the Float64 ban on Metal, intrinsics). I found no source stating this explicitly; it follows from how `@report_opt` takes a host call signature.
- Practical pattern: write each kernel as `@kernel function k!(f, …); I = @index(Global, Cartesian); @inbounds stream_collide!(f, …, I); end` and put the physics in `@inline stream_collide!(…)`. Then:
  - `@test_opt target_modules=(LatticeBoltzmann,) stream_collide!(f, lat, coll, I)` with `Array{Float32}` and `Array{Float64}` arguments — type stability of the kernel body;
  - AllocCheck `@check_allocs` (or `@test (@allocated step!(sim)) == 0` after warm-up) on the same function — allocation freedom;
  - a small real launch on `MetalBackend()` locally and on `CUDABackend()` in cluster/Buildkite CI — the only check of device compilability. Failures appear as `InvalidIRError`; `@device_code_warntype` from the back-end package shows device-side inference.
- Analysing the launch `k!(backend)(args…; ndrange)` itself with `@test_opt` is likely to produce reports from KA/back-end internals; restrict with `target_modules` or analyse only below the launch.
- CI layout: (1) test matrix on Julia 1.10 (LTS), 1.12, 1.13 for functionality; (2) one "QA" job pinned to a single Julia (1.12 or 1.13) running Aqua (`Aqua.test_all`), ExplicitImports checks, `JET.test_package`/`report_package` and the `@test_opt` set, placed in a separate test environment or guarded by a version check so a JET release or Julia upgrade cannot break the main matrix; (3) GPU job on self-hosted or Buildkite runners. On 1.10/1.11 current JET cannot be installed at all (registry compat), which makes the pinning mandatory, not optional.
- DispatchDoctor `@stable` is a good fit for the front-end/back-end barrier: wrap the back-end module so any unstable return type errors in tests, and disable it via Preferences in release for zero overhead. It complements JET (run-time check on actual calls vs static check on chosen signatures). Whether `@stable` can wrap functions called inside GPU kernels was not verified; keep it off kernel-inner functions until tested.
- Cthulhu (3.0.2) is the interactive tool for chasing a JET report down the call tree; note that JET temporarily removed its Cthulhu extension in 0.10.7.
- PrecompileTools `@compile_workload` should cover a tiny CPU run for each lattice/collision combination; GPU-kernel compilation cannot be cached the same way, so first-step latency on GPU remains.
- Chairmarks for quick micro-benchmarks and BenchmarkTools for a tracked `benchmark/` suite; report MLUPS, not just time, and synchronise the device (`KernelAbstractions.synchronize(backend)`) before stopping the clock.

### Gaps
- No source was found that documents JET's behaviour on KA `@kernel` functions or on GPU-target code; the limitation statement is inferred. This was an explicit question and remains unverified.
- How Oceananigans, Trixi, WaterLily or SciML packages configure JET/Aqua/AllocCheck in CI was not read from their repositories (only two incidental PRs were seen). "How major packages use them in CI" is therefore largely unanswered.
- Aqua, AllocCheck, DispatchDoctor, ExplicitImports, Cthulhu, PrecompileTools, Chairmarks: only version numbers were verified; none of their documentation was read this session. The registry suggested PrecompileTools >= 1.3.3 requires Julia 1.12+, but my parse of that row was crude — verify before setting compat.
- `JET.test_package` current signature/keywords under 0.13 were not checked (the 0.11 change to `Module` arguments for `report_package` suggests checking).
- JET's dated release list beyond the last three versions was not retrieved; the changelog itself carries no dates.

## 6. Development workflow: package extensions for back-ends, Literate.jl docs, Revise

### Takeaway
Every major KA-based package ships GPU back-ends as weak dependencies with package extensions, which is the model to copy; MPI can be handled the same way. Revise is now also a hard dependency of JET's `report_package`, so it is part of the QA tool chain as well as the interactive workflow.

### Cited Findings
- Weak-dependency patterns in the registry (2026-12-11): Oceananigans — CUDA, AMDGPU, Metal, oneAPI, Enzyme, Reactant, Makie, NCDatasets and others; WaterLily — CUDA, AMDGPU, Makie/GLMakie, Plots, WriteVTK, ReadVTK, JLD2, Meshing; Trixi — CUDA, CUDACore, AMDGPU, Metal, Makie, Plots; ParallelStencil — CUDA, AMDGPU, Metal, oneAPI, KernelAbstractions, Polyester, Enzyme; ImplicitGlobalGrid — CUDA, AMDGPU, Polyester, LoopVectorization, StaticArrays — [Oceananigans WeakDeps.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/O/Oceananigans/WeakDeps.toml), [WaterLily WeakDeps.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/W/WaterLily/WeakDeps.toml), [Trixi WeakDeps.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/T/Trixi/WeakDeps.toml), [ParallelStencil WeakDeps.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/P/ParallelStencil/WeakDeps.toml), [ImplicitGlobalGrid WeakDeps.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/I/ImplicitGlobalGrid/WeakDeps.toml)
- WaterLily keeps output and plotting (WriteVTK, JLD2, Makie, Plots) as weak dependencies too, so the core package stays light — [WaterLily WeakDeps.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/W/WaterLily/WeakDeps.toml)
- Versions (registry check 2026-12-11): Literate 2.21.1; Revise 3.18.0 (Julia 1.10+); Adapt 4.8.1 — [Literate Versions.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/L/Literate/Versions.toml), [Revise Versions.toml](https://raw.githubusercontent.com/JuliaRegistries/General/master/R/Revise/Versions.toml)
- Since JET 0.11.0, `report_package` is implemented on Revise and Revise is a required dependency of JET — [JET CHANGELOG](https://raw.githubusercontent.com/aviatesk/JET.jl/master/CHANGELOG.md)
- Metal.jl needs macOS 15+ and native arm64 Julia; this bounds the local GPU test environment — [JuliaGPU Apple Metal page](https://juliagpu.org/backends/metal/)
- Local state of the target repository (read 2026-12-11): `Project.toml` has version 0.1.0 with dependencies Chain, FromFile and Lazy, `julia = "1"` compat, only `Test` in extras, and no `[weakdeps]`/`[extensions]` — file `/Users/hanafusakei/dev/julia/LatticeBoltzmann.jl/Project.toml` (local; no URL)

### Inferences
- Suggested `Project.toml` shape: hard dependencies KernelAbstractions, Adapt, StaticArrays (plus PrecompileTools); `[weakdeps]` CUDA, AMDGPU, Metal, oneAPI, MPI, WriteVTK/HDF5, Makie; `[extensions]` `LatticeBoltzmannCUDAExt = "CUDA"`, `LatticeBoltzmannMetalExt = "Metal"`, `LatticeBoltzmannMPIExt = "MPI"`, etc. With KA most back-end extensions are nearly empty (default device selection, back-end-specific synchronisation or memory queries), because `get_backend(array)` already routes kernels.
- Raise `julia = "1"` to `julia = "1.10"`: every GPU dependency already requires it, and package extensions need 1.9+.
- Given that TrixiCUDA is unregistered while Trixi gained in-tree KA weak dependencies, a separate "LatticeBoltzmannCUDA.jl" side package is the pattern to avoid; one code base with extensions is where the ecosystem converged.
- Test environments: keep GPU and QA dependencies out of the main `test/Project.toml` (e.g. `test/gpu/`, `test/qa/` sub-environments), since Metal can only install on macOS arm64 and JET only on Julia 1.12+.
- Literate.jl examples (Poiseuille, lid-driven cavity, cylinder) should run on the CPU back-end at small size in docs CI; the same scripts accept a `backend` variable so they double as Metal/CUDA smoke tests. This matches the repository owner's convention of Literate-format scripts under `scripts/`.
- Revise works for `src/` edits, but changing struct definitions (e.g. lattice or simulation type parameters) still needs a session restart on Julia versions without struct redefinition support; settle the core type layout early.

### Gaps
- The package-extension documentation (Pkg manual) and any guidance on extension pitfalls (e.g. extensions depending on two weak dependencies such as CUDA + MPI for GPU-aware halo exchange) were not consulted.
- Literate.jl and Revise were only version-checked; no feature claims about them are sourced. Whether Julia 1.12/1.13 support struct redefinition under Revise was not checked.
- How the reference packages organise GPU CI (Buildkite JuliaGPU runners, self-hosted) was not researched.
