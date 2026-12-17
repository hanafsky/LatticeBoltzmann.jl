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
the distributions. Their docstrings are in the [API reference](@ref).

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

The Metal values move from run to run, mostly those of the select form (other runs gave +4% to
+10% for D3Q19 and +13% to +17% for D3Q27 `Cumulant`). On Metal the select form of D3Q27 BGK at 128³ runs at either about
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
