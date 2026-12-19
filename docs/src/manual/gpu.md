```@meta
CurrentModule = LatticeBoltzmann
```

# GPU backends

The kernels are written with [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl),
so the same code runs on the CPU and on GPUs. The backend is chosen with the `backend`
keyword of [`Simulation`](@ref); the default is `CPU()`. Load the GPU package first and
pass its backend:

```julia
using LatticeBoltzmann, Metal

sim = Simulation(D2Q9(), (256, 256); collision = TRT(ν = 0.01), backend = MetalBackend())
step!(sim, 1_000)
u = velocity(sim)   # copied back to the host as an Array
```

The GPU tests are run by hand (not in CI) and pass on Metal. `CUDABackend()` from CUDA.jl
has been run by a user on one NVIDIA GPU; the test adjustments made after that run have
not been re-run on CUDA yet. Metal does not support `Float64`, so keep the default
`T = Float32` there.

Changing a per-node body force between steps with [`set_force!`](@ref) does not need a
transfer through the host when the new force is a device array of the simulation's own type
(`similar(sim.u)`); see [Body forces](@ref). Scaling the open boundaries between steps
(`set_velocity_bc!(sim; scale)`, `set_density_bc!(sim; scale)`, `set_openings!(sim; scale)`)
needs no transfer either; see [Open boundaries that change in time](@ref).

Two streaming schemes are available: `TwoGrid()` (two arrays, the default) and
`EsotericPull()`, which updates a single array in place and halves the memory used by
the distributions. Their docstrings are in the [API reference](@ref). Measured speeds on the CPU, Metal and CUDA are
collected in [Performance](@ref).

## 16-bit storage

With `T = Float32`, the distributions can be stored in 16 bits while all arithmetic stays in `Float32`.
The fused stream-and-collide kernel is limited by memory traffic on GPUs, so halving the bytes of the
distributions makes it faster; it also halves their memory:

```julia
sim = Simulation(D3Q19(), (256, 256, 256); collision = TRT(ν = 0.001), backend = CUDABackend(),
                 storage = FP16C)
storage_format(sim)   # FP16C
```

Three formats are available. They follow Lehmann et al., Phys. Rev. E 106, 015308 (2022); how the
paper was checked is noted in `docs/references.md` in the repository:

| `storage` | bits (sign, exponent, mantissa) | range | rounding step near 1 | out of range |
|---|---|---:|---:|---|
| (default) `T` | as `T` | | | |
| `Float16` | 1, 5, 10 (IEEE half) | ±65504 | 9.8e-4 | `Inf` |
| [`FP16S`](@ref) | 1, 5, 10, scaled by 2⁻¹⁵ | ±1.999 | 9.8e-4 | `Inf` |
| [`FP16C`](@ref) | 1, 4, 11 | ±1.9995 | 4.9e-4 | saturates |

The distributions are stored with the lattice weights subtracted (`f - w`, "DDF shifting"), so they are
small numbers around zero, where these formats are accurate. `FP16S` and `FP16C` only reach ±2: keep the
density well below 2 (the constructor and [`set_distribution!`](@ref) refuse values out of range). With
`FP16C` a diverging simulation saturates instead of turning into NaN, so watch the density and velocity.
The conversions of `FP16C` are integer bit operations; the CPU and Metal give the same bits.

Not available with 16-bit storage (an `ArgumentError` is thrown): `T = Float64`, the adjoint
([`AdjointWorkspace`](@ref), `forward_objective` and so topology and shape optimization),
[`steady_state!`](@ref), [`DistributedSimulation`](@ref) and [`TwoPhase`](@ref). Open boundaries,
interpolated bounce-back, moving walls, sponge layers, turbulence models, `EsotericPull` and coupled
[`ScalarField`](@ref)s work as with `Float32` storage.

### Accuracy

Measured with `scripts/62_storage16.jl` (see `notebooks/62_storage16.md`), all with `T = Float32`, on
an Apple M2 with Metal (`benchmark/results/storage16-Metal-20261217-195157.json`) and on a rented
RTX 4090 (cloud GPU) with CUDA (`benchmark/results/storage16-CUDA-20261217-205226.json`).
"Difference" is the change caused by the storage format alone, relative to `Float32` storage.

| test | GPU | `Float32` storage | `Float16` | `FP16S` | `FP16C` |
|---|---|---:|---:|---:|---:|
| Poiseuille, D2Q9 BGK, `u_max = 0.05`, error / `u_max`, n = 10 | Metal | 8.1e-3 | 1.7e-2 | 1.7e-2 | 1.2e-2 |
| same, n = 34 | Metal | 5.2e-4 | 0.10 | 0.098 | 0.055 |
| same, n = 66 | Metal | 2.9e-4 | 0.26 | 0.30 | 0.19 |
| same, n = 66 | CUDA | 1.2e-4 | 0.30 | 0.31 | 0.16 |
| 2D Taylor-Green, N = 128, U = 0.05, L2 error at 1/e decay | Metal | 1.72e-2 | 1.74e-2 | 1.74e-2 | 1.72e-2 |
| same, difference | Metal | | 1.3e-3 | 2.1e-3 | 9.3e-4 |
| same, difference | CUDA | | 1.7e-3 | 3.1e-3 | 9.4e-4 |
| Schäfer-Turek 2D-1 `C_D`, N = 20, difference | Metal | | −0.05% | −0.05% | +0.007% |
| same, N = 40, difference | Metal | | +0.02% | −0.14% | −0.10% |
| same, N = 40, difference | CUDA | | +0.15% | −0.30% | −0.015% |
| 3D Taylor-Green Re = 1600, D3Q27 `Cumulant`, 128³, `E(10)/E(0)` | Metal | 0.5968 | 0.5965 | 0.5966 | 0.5969 |
| same | CUDA | 0.5968 | 0.5967 | 0.5966 | 0.5969 |
| same, largest error of the dissipation rate against the reference / its maximum | Metal | 0.122 | 0.121 | 0.120 | 0.123 |
| same, largest difference of the dissipation rate at t = 4, 6, …, 16 | both | | 2.3% | 2.3% | 0.5% |
| Shear layer (κ = 80, 128²), highest stable Re with `TRT` | Metal | 10⁴ | 3 × 10³ | 3 × 10³ | 10⁴ |
| same | CUDA | 10⁴ | 3 × 10³ | 3 × 10³ | 3 × 10³ |
| same, with BGK; with `Cumulant` | both | 10⁴; ≥ 10⁵ | 10⁴; ≥ 10⁵ | 10⁴; ≥ 10⁵ | 10⁴; ≥ 10⁵ |

On the CPU and on Metal the stored values agree bit for bit. On CUDA, some `Float32` results differ from
the CPU (probably through fused multiply-add); after rounding to 16 bits only a few stored values differ
(after one step on 48², none with `Float16`, 12 of 20736 with `FP16S` and 6 with `FP16C`).

Where 16-bit storage can be used:

- Unsteady flows driven by boundaries or initial conditions, at the usual lattice velocities
  (0.01–0.1): vortex decay, wakes, transitional and turbulent flows. In the 2D Taylor-Green vortex the
  storage changes the velocity field by about 10⁻³ (relative L2), less than the discretization error;
  the drag changes by 0.3% or less (`FP16C` 0.1% or less) and the kinetic energy of the 3D Taylor-Green
  vortex by less than 3 × 10⁻⁴. The dissipation rate at given times changes by up to 2.3% with
  `Float16` and `FP16S` and 0.5% with `FP16C`, small against its 12% error from the reference at this
  resolution. `FP16C` is the closest to `Float32` storage in nearly every test.
- With BGK and `Cumulant` the stability limit in the shear layer did not change. With `TRT`, Re = 10⁴ is
  at the edge of stability with `Float32` storage, and 16-bit storage diverged there, except `FP16C` on
  Metal. At the edge of stability the outcome can change between backends (probably through fused
  multiply-add and similar differences), so keep a margin.
- In flows that are sensitive to small perturbations the trajectory separates: in the shear layer the
  velocity field differs from the one with `Float32` storage by 1% or less (relative L2) at Re = 10³,
  1–11% at 10⁴ and 6–27% at 10⁵, while the decay of the kinetic energy stays within 1%.

Where it cannot be used:

- Slow flows driven by a small body force, and steady flows on fine grids. A distribution changes per
  step by about the force density, which for Poiseuille flow is `8 ν u_max / H²`; once this falls below
  the rounding step of the stored value, the increments are lost. The error then grows with the
  resolution instead of falling (second-order convergence is lost from n ≈ 18), up to 16–31% at
  n = 66. The paper reports the same rise with the channel radius.
- Convergence to tight steady-state tolerances: the rounding noise sets a floor (the drag on the
  cylinder kept changing by more than 10⁻⁴ per flow-through after 40 flow-throughs with `Float16` and
  `FP16C` at N = 10 on Metal, and with `Float16` at N = 20 on CUDA).
- Densities near or above 2 with `FP16S` and `FP16C` (compressible flows, large pressure differences).

### Speed

Median MLUPS, measured with `scripts/62_storage16.jl` under the protocol of `benchmark/PROTOCOL.md`;
the speed relative to `Float32` storage is in parentheses. Metal: Apple M2, copy bandwidth 90 GB/s,
`benchmark/results/storage16-Metal-20261217-200928.json` (other programs were running, so compare the
ratios rather than the absolute values). CUDA: a rented RTX 4090 (cloud GPU), copy bandwidth 879 GB/s,
`benchmark/results/storage16-CUDA-20261217-205226.json`. The sizes do not fit in the 72 MB L2 cache of
the RTX 4090 with `Float32` storage (D2Q9 1024², which does, is in the result files only).

| case | GPU | `Float32` | `Float16` | `FP16S` | `FP16C` |
|---|---|---:|---:|---:|---:|
| D2Q9 BGK 4096², `TwoGrid` | Metal | 1192 | 1948 (1.63×) | 1906 (1.60×) | 1510 (1.27×) |
| same | CUDA | 12404 | 24626 (1.99×) | 24617 (1.98×) | 24713 (1.99×) |
| D2Q9 BGK 4096², `EsotericPull` | Metal | 1179 | 1759 (1.49×) | 1737 (1.47×) | 1386 (1.18×) |
| same | CUDA | 12381 | 24392 (1.97×) | 24339 (1.97×) | 24526 (1.98×) |
| D3Q19 BGK 128³, `TwoGrid` | Metal | 566 | 883 (1.56×) | 860 (1.52×) | 690 (1.22×) |
| same | CUDA | 5893 | 11403 (1.93×) | 11454 (1.94×) | 9455 (1.60×) |
| D3Q19 BGK 128³, `EsotericPull` | Metal | 566 | 828 (1.46×) | 804 (1.42×) | 637 (1.13×) |
| same | CUDA | 5854 | 12988 (2.22×) | 12992 (2.22×) | 12992 (2.22×) |
| D3Q19 TRT 128³, `TwoGrid` | Metal | 563 | 819 (1.46×) | 788 (1.40×) | 647 (1.15×) |
| same | CUDA | 5888 | 11424 (1.94×) | 11309 (1.92×) | 9148 (1.55×) |

- On the RTX 4090 all kernels with `Float32` storage, and the D2Q9 kernels with every 16-bit format,
  run at 102–104% of the copy bandwidth, so there the conversion of `FP16C` is hidden behind the memory
  traffic. In D3Q19 `TwoGrid`, `Float16` and `FP16S` stay at 99–100% but `FP16C` drops to 80–83%,
  consistent with the conversion of 19 values per node in software no longer being hidden (instruction
  counts and register use were not measured).
- D3Q19 `EsotericPull` with 16-bit storage is more than twice as fast, at 114% of the copy bandwidth,
  probably because part of its single 80 MB array stays in the 72 MB L2 cache.
- On the M2 the 16-bit kernels reach only 68–80% of the copy bandwidth (`FP16C` 55–62%), against 96–97%
  with `Float32` storage, so the arithmetic, and for `FP16C` the conversion, become visible. The paper
  reports the same for `FP16C` on GPUs with little arithmetic throughput per byte of bandwidth.

## Kernel tuning

The kernels of `step!` read the distributions in a different way on GPUs than on the CPU. With
`TwoGrid` and stationary or moving walls (not open boundaries or interpolated bounce-back), each
node gathers from its upstream nodes and uses its own distribution in the opposite direction
where the upstream node is solid (halfway bounce-back). On the CPU both values are read and one
is selected without a branch, which keeps the loop over the nodes vectorized. On GPUs the
bounce-back value is read only where it is used, which saves up to `Q` reads per node. Both give
bit-for-bit the same result, and the choice follows the type of the backend; there is no setting.

Measured on the same `Simulation`, switching between the two forms (`TwoGrid`, 128³, `Float32`,
median MLUPS; Apple M2 with Metal, and a rented RTX 4090 (cloud GPU) with CUDA):

| case | Metal, select | Metal, branch | CUDA, select | CUDA, branch |
|---|---:|---:|---:|---:|
| D3Q19 BGK | 555 | 572 (+3%) | 4923 | 4954 (+0.6%) |
| D3Q19 TRT | 552 | 571 (+3%) | 4899 | 4957 (+1.2%) |
| D3Q27 BGK | 264 | 398 (+51%) | 3439 | 3444 (+0.2%) |
| D3Q27 Cumulant | 286 | 310 (+8%) | 3435 | 3443 (+0.2%) |

The Metal values move from run to run, mostly those of the select form (four runs gave +3% to
+10% for D3Q19 and +8% to +17% for D3Q27 `Cumulant`). On Metal the select form of D3Q27 BGK at 128³ runs at either about
376 or about 190–265 MLUPS, depending on the allocation; at 120³ it does not vary and the branch
form is 5% faster. On the
RTX 4090 the D3Q27 kernels run at 96% of the copy bandwidth with either form, and D2Q9 at 1024²
(which largely runs from the L2 cache) is 0.5% slower with the branch form.

### Tried and not adopted

These were measured on the branch of issue #121 and then removed: on CUDA at commit `15f1c8e`,
on Metal at commits `d2f9e07` to `fbd984d` (until `15f1c8e` only the bounds checks and a type
signature of the Int32 code changed). To measure again, check out `15f1c8e` and run
`scripts/61_gpu_tuning.jl`. The runs that build a new `Simulation` for every configuration are in
`benchmark/results/gpu-tuning-Metal-20261217-134212.json` and
`benchmark/results/gpu-tuning-CUDA-20261217-171030.json`; the runs that switch on the same
`Simulation` (the tables above and the D3Q19 and D3Q27 rows on Metal below) were printed only.

- **Int32 offsets.** KernelAbstractions already computes the work-item index in `Int32` on GPUs;
  computing the array offsets and the periodic wrap in `Int32` as well removed all 64-bit integer
  arithmetic from the LLVM IR (84 operations for D3Q19 BGK) and raised the largest workgroup the
  kernel can be launched with (Metal 512 → 768, CUDA 896 → 1024). The speed did not follow
  (ratio to `Int` offsets, default workgroup):

  | case | Metal | CUDA |
  |---|---:|---:|
  | D2Q9 1024² BGK, TRT, `TwoGrid` | −2% to +0.4% | −1.5% to −0.6% |
  | D2Q9 1024² BGK, TRT, `EsotericPull` | −2% to +0.8% | +4% to +6% |
  | D3Q19 128³ BGK, TRT, `TwoGrid` (branch) | −1% to −0.2% | −3% |
  | D3Q19 128³ BGK, TRT, `EsotericPull` | −0.5% to +0.3% | −1.7% to −0.8% |
  | D3Q27 128³ BGK (branch) | −11% to 0% | −0.3% |
  | D3Q27 128³ `Cumulant` (branch) | +12% to +16% | +0.1% |

  In the Metal runs with a new `Simulation` per configuration, which also carry the variation
  between allocations, D3Q27 BGK was −20% and `Cumulant` +2%. Only D3Q27 `Cumulant` on Metal and
  the cache-resident D2Q9 `EsotericPull` on CUDA gained, and
  the offsets would have needed a fallback for arrays with `typemax(Int32)` elements or more.
- **Fixed workgroup sizes** ((32, 4), (128, 1), (256, 1), with a trailing 1 in 3D) against the
  size KernelAbstractions chooses:

  | case | Metal | CUDA |
  |---|---:|---:|
  | D2Q9 1024² `TwoGrid` | −6% to −5% | −3% to −1% |
  | D2Q9 1024² `EsotericPull` | −6% to −4% | −1% to +2.5% |
  | D3Q19 128³ `TwoGrid` (branch) | −0.7% to −0.1% | −2% to −0.1% |
  | D3Q19 128³ `EsotericPull` | +0.5% to +1.1% | −3% to −0.6% |

  The only clear gain was (256, 1) for D2Q9 `EsotericPull` on CUDA (+2.5% with BGK, +1.7% with
  TRT), again a case that fits in the cache.
- **Skipping the solid flags.** A prototype kernel for domains without solid nodes, which reads
  neither the flags nor the bounce-back value, against the branch form: Metal D2Q9 +2%, D3Q19
  +0.5%, D3Q27 −11%; CUDA D2Q9 +4%, D3Q19 −1.7%, D3Q27 −0.3%. It would only apply to domains
  without walls. The prototype is kept in `scripts/61_gpu_tuning.jl`.
