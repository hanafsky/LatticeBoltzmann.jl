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

The flow kernels of `step!` have a few settings that change only the generated code and the
launch, never the result (every combination gives bit-for-bit the same distributions). They are
internal and global, read with `LatticeBoltzmann.kernel_tuning()` and changed with
`LatticeBoltzmann.set_kernel_tuning!` (see [`KernelTuning`](@ref)):

```julia
old = LatticeBoltzmann.set_kernel_tuning!(; index32 = true)   # Int32 offsets on GPUs
step!(sim, 1_000)
LatticeBoltzmann.set_kernel_tuning!(old)                      # back to the previous settings
```

- `gather`: on GPUs (the default `:auto`), the `TwoGrid` pull with stationary or moving walls reads
  the bounce-back value only where the upstream node is solid; on the CPU it reads both candidates
  and selects one without a branch, which keeps the loop over the nodes vectorized. Open
  boundaries, interpolated bounce-back and `EsotericPull` are not affected.
- `index32`: computes the array offsets in `Int32` on GPUs. It uses fewer registers, but was
  faster only for compute-heavy operators (D3Q27 `Cumulant`, 12–16% on an Apple M2), so it is off
  by default. Simulations whose arrays have `typemax(Int32)` elements or more keep `Int`.
- `workgroupsize`: `nothing` (the default) lets KernelAbstractions choose.

The measurements behind these defaults are in `scripts/61_gpu_tuning.jl`.
