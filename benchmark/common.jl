# Shared helpers for the benchmark scripts (`mlups.jl`, `accuracy.jl`).
#
# The rules these helpers implement are in `benchmark/PROTOCOL.md`: what is timed, the statistics
# reported, the memory-traffic model, and the environment record written with every result file.
#
# Loaded with `include`; including it twice is harmless.

using LatticeBoltzmann
using KernelAbstractions
using JSON
using Printf
using Dates

const KA_ = KernelAbstractions

# GPU packages are loaded only when the active environment has them.
const HAS_METAL = Base.find_package("Metal") !== nothing
const HAS_CUDA = Base.find_package("CUDA") !== nothing
HAS_METAL && @eval using Metal
HAS_CUDA && @eval using CUDA

metal_backend() =
    HAS_METAL && Base.invokelatest(Metal.functional) ? Base.invokelatest(Metal.MetalBackend) : nothing
cuda_backend() =
    HAS_CUDA && Base.invokelatest(CUDA.functional) ? Base.invokelatest(CUDA.CUDABackend) : nothing

"""
    available_backends(; cpu_types = (Float32, Float64), only = get(ENV, "LBM_BENCH_BACKENDS", ""))

`(name, backend, element types)` for every backend that works in this session: always the CPU,
plus Metal (Float32 only) and CUDA (Float32 and Float64) when they are installed and functional.
`only` restricts the list to the comma-separated names it contains (`"CPU"`, `"Metal"`, `"CUDA"`,
case ignored); an empty string keeps every backend.
"""
function available_backends(; cpu_types = (Float32, Float64), only = get(ENV, "LBM_BENCH_BACKENDS", ""))
    list = Any[("CPU", CPU(), cpu_types)]
    mb = metal_backend()
    mb === nothing || push!(list, ("Metal", mb, (Float32,)))   # Metal has no Float64
    cb = cuda_backend()
    cb === nothing || push!(list, ("CUDA", cb, (Float32, Float64)))
    wanted = [lowercase(strip(s)) for s in split(only, ',') if !isempty(strip(s))]
    for w in wanted
        w in ("cpu", "metal", "cuda") || throw(ArgumentError("unknown backend $(repr(w)); use CPU, Metal or CUDA"))
    end
    isempty(wanted) || filter!(b -> lowercase(b[1]) in wanted, list)
    isempty(list) && @warn "none of the backends $(repr(only)) works in this session"
    return list
end

backend_name(::CPU) = "CPU"
backend_name(b) = string(nameof(typeof(b)))

# ## Statistics of repeated samples

# Linear-interpolation quantile of a sorted vector (same as `Statistics.quantile` with its default).
function _quantile_sorted(x, p)
    n = length(x)
    n == 1 && return float(x[1])
    h = (n - 1) * p + 1
    lo = floor(Int, h)
    hi = min(lo + 1, n)
    return x[lo] + (h - lo) * (x[hi] - x[lo])
end

"""
    sample_stats(times, work)

Summary of repeated timings `times` (seconds, in the order measured) of a fixed amount of `work`
(node updates). Every sample is converted to a rate (million node updates per second) first, and
the statistics are those of the rates: median, best, worst, quartiles and the relative spread
`(q3 - q1) / median`. The raw times are returned unsorted.
"""
function sample_stats(times, work)
    t = collect(Float64, times)
    r = sort(work ./ t ./ 1e6)
    med = _quantile_sorted(r, 0.5)
    q1, q3 = _quantile_sorted(r, 0.25), _quantile_sorted(r, 0.75)
    return (; median = med, best = r[end], worst = r[1], q1, q3, spread = (q3 - q1) / med,
            nsamples = length(t), times = t)
end

# ## Memory per node and memory traffic

"""
    allocated_bytes(sim)

Bytes of device memory held by the arrays of `sim` (distributions, the second grid of `TwoGrid`,
flags, density, velocity and wall distances). On the CPU this includes the padding the library adds
to the distribution arrays.
"""
allocated_bytes(sim) = sum(a -> length(a) * sizeof(eltype(_stored(a))), (sim.f, sim.ftmp, sim.flags, sim.ρ, sim.u, sim.qw))
# The array as held in memory (the 16-bit data of distributions built with `storage`)
_stored(a) = a isa LatticeBoltzmann.StoredArray ? a.data : a

"""
    nominal_traffic(lattice, T, storage = nothing)

Nominal bytes moved per node update by the fused stream-and-collide kernel: the node's `Q`
distributions read once and written once (both streaming patterns), plus its one-byte flag.
Density and velocity are neither read nor written by the kernel for periodic and static-wall
domains. This is an idealized count of the data, not of the load and store instructions or of the
actual DRAM traffic, which also include write-allocate reads on CPUs and re-reads that miss the
cache. With a 16-bit `storage` (`Simulation`'s keyword) the distributions take 2 bytes each.
"""
nominal_traffic(lattice, ::Type{T}, storage = nothing) where {T} =
    2 * nq(lattice) * (storage === nothing || storage === T ? sizeof(T) : 2) + 1

"""
    device_memory(backend)

Total memory of the device in bytes, or `nothing` if unknown. For Metal this is the
recommended working-set size (the GPU shares memory with the CPU).
"""
device_memory(::CPU) = Int(Sys.total_memory())
function device_memory(b)
    n = backend_name(b)
    if n == "MetalBackend"
        return Int(Base.invokelatest(() -> Metal.device().recommendedMaxWorkingSetSize))
    elseif n == "CUDABackend"
        return Int(Base.invokelatest(() -> CUDA.totalmem(CUDA.device())))
    end
    return nothing
end

"""
    free_device_memory(backend)

Memory that can still be allocated on the device, in bytes: the free memory reported by CUDA after
a garbage collection, and [`device_memory`](@ref) otherwise (Metal and the CPU have no comparable
query).
"""
function free_device_memory(b)
    if backend_name(b) == "CUDABackend"
        GC.gc()
        ## `CUDA.free_memory` is public since CUDA.jl 6 (checked in v6.6.0); fall back to the total
        return _try(() -> Int(Base.invokelatest(() -> (CUDA.reclaim(); CUDA.free_memory()))), device_memory(b))
    end
    return device_memory(b)
end

@kernel inbounds = true function _copy_kernel!(dst, @Const(src))
    i = @index(Global, Linear)
    dst[i] = src[i]
end

"""
    copy_bandwidth(backend; bytes = 2^28, T = Float32, samples = 10)

Ceiling for the memory bandwidth: a plain copy of `bytes` between two arrays on `backend`, timed
with a KernelAbstractions kernel (the same programming model as the solver) and with `copyto!`.
Bandwidth counts the read and the write (`2 bytes / time`). Returns GB/s (1e9 bytes per second) at
the median and best sample for both methods.
"""
function copy_bandwidth(backend; bytes = 2^28, T = Float32, samples = 10)
    n = bytes ÷ sizeof(T)
    src = KA_.allocate(backend, T, n)
    dst = KA_.allocate(backend, T, n)
    fill!(src, one(T))
    fill!(dst, zero(T))
    kernel! = _copy_kernel!(backend)
    function timeit(f)
        f(); KA_.synchronize(backend)                     # warm-up (compilation, first touch)
        ts = Float64[]
        for _ in 1:samples
            t0 = time_ns()
            f()
            KA_.synchronize(backend)
            push!(ts, (time_ns() - t0) / 1e9)
        end
        sort!(ts)
        gbs(t) = 2 * n * sizeof(T) / t / 1e9
        return (; median = gbs(_quantile_sorted(ts, 0.5)), best = gbs(ts[1]))
    end
    kernel = timeit(() -> kernel!(dst, src; ndrange = n))
    copy = timeit(() -> copyto!(dst, src))
    return (; bytes = n * sizeof(T), kernel, copyto = copy)
end

# ## Environment record

_try(f, default = nothing) = try
    f()
catch
    default
end

_cmd(c) = _try(() -> strip(read(c, String)))

function _gpu_info()
    info = Dict{String,Any}()
    if metal_backend() !== nothing
        info["metal"] = Dict("device" => _try(() -> string(Base.invokelatest(() -> Metal.device().name))),
                             "working_set_bytes" => device_memory(metal_backend()),
                             "Metal.jl" => string(pkgversion(Metal)))
    end
    if cuda_backend() !== nothing
        info["cuda"] = Dict("device" => _try(() -> Base.invokelatest(() -> CUDA.name(CUDA.device()))),
                            "capability" => _try(() -> string(Base.invokelatest(() -> CUDA.capability(CUDA.device())))),
                            "memory_bytes" => device_memory(cuda_backend()),
                            "driver" => _try(() -> string(Base.invokelatest(CUDA.driver_version))),
                            "runtime" => _try(() -> string(Base.invokelatest(CUDA.runtime_version))),
                            "CUDA.jl" => string(pkgversion(CUDA)))
    end
    return info
end

# Physical cores (and performance / efficiency cores on Apple silicon), as reported by the OS.
function _cpu_cores()
    if Sys.isapple()
        sysctl(k) = _try(() -> parse(Int, _cmd(`sysctl -n $k`)))
        return Dict("physical" => sysctl("hw.physicalcpu"), "performance" => sysctl("hw.perflevel0.physicalcpu"),
                    "efficiency" => sysctl("hw.perflevel1.physicalcpu"))
    elseif Sys.islinux()
        ## sockets, cores per socket, threads per core, NUMA nodes
        return Dict("lscpu" => _cmd(pipeline(`lscpu`, `grep -E "^(Socket|Core|Thread|NUMA node\(s\))"`)))
    end
    return nothing
end

"""
    environment(; note = get(ENV, "LBM_BENCH_NOTE", ""))

Record of the machine and software, written into every result file (see PROTOCOL.md). `note` is
free text for what the protocol asks to record by hand (other load on the machine, power mode,
whether the laptop was on battery, ...). No host name, user name or path is recorded.
"""
function environment(; note = get(ENV, "LBM_BENCH_NOTE", ""))
    root = joinpath(@__DIR__, "..")
    commit = _cmd(`git -C $root rev-parse HEAD`)
    dirty = _try(() -> !isempty(read(`git -C $root status --porcelain --untracked-files=no`, String)))
    cpu = Sys.cpu_info()
    return Dict{String,Any}(
        "date_utc" => string(now(UTC)),
        "git_commit" => commit,
        "git_dirty" => dirty,
        "os" => string(Sys.KERNEL, " ", _cmd(`uname -r`)),
        "arch" => string(Sys.ARCH),
        "machine" => Sys.MACHINE,
        "cpu" => isempty(cpu) ? nothing : cpu[1].model,
        "cpu_threads_logical" => Sys.CPU_THREADS,
        "cpu_cores" => _cpu_cores(),
        "memory_bytes" => Int(Sys.total_memory()),
        "julia" => string(VERSION),
        "julia_threads_default" => Threads.nthreads(:default),
        "julia_threads_interactive" => Threads.nthreads(:interactive),
        "ka_cpu_backend" => string(nameof(typeof(CPU()))),
        "ka_cpu_workers" => _try(() -> KA_.KernelInterface.multiprocessor_count(CPU())),
        "packages" => Dict("LatticeBoltzmann" => string(pkgversion(LatticeBoltzmann)),
                           "KernelAbstractions" => string(pkgversion(KernelAbstractions)),
                           "JSON" => string(pkgversion(JSON))),
        "gpu" => _gpu_info(),
        "python" => nothing,            # filled in by the Python comparisons (#113)
        "loadavg_start" => collect(Sys.loadavg()),
        "note" => note)
end

# JSON has no NaN or Inf: write them as `null`.
json_safe(x::AbstractFloat) = isfinite(x) ? x : nothing
json_safe(x::AbstractDict) = Dict{String,Any}(string(k) => json_safe(v) for (k, v) in x)
json_safe(x::Union{AbstractVector,Tuple}) = [json_safe(v) for v in x]
json_safe(x::NamedTuple) = json_safe(Dict(pairs(x)))
json_safe(x) = x

"""
    write_results(path, kind, env, rows; settings = Dict())

Write a result file: the environment record (with the load average at the end added), the
settings of the run and one entry per measured case. Non-finite numbers are written as `null`.
Creates the directory if needed and returns `path`.
"""
function write_results(path, kind, env, rows; settings = Dict{String,Any}())
    env = copy(env)
    env["loadavg_end"] = collect(Sys.loadavg())
    data = Dict{String,Any}("schema" => "LatticeBoltzmann.jl benchmark v1", "kind" => kind,
                            "protocol" => "benchmark/PROTOCOL.md", "environment" => env,
                            "settings" => settings, "results" => rows) |> json_safe
    mkpath(dirname(path))
    open(io -> JSON.json(io, data; pretty = true), path, "w")
    return path
end

"""
    default_result_path(kind; tag = "", dir = get(ENV, "LBM_BENCH_OUTDIR", joinpath(@__DIR__, "results")))

`dir/kind[-tag]-yyyymmdd-HHMMSS.json` with the current UTC time. The directory can be changed with
the `LBM_BENCH_OUTDIR` environment variable.
"""
default_result_path(kind; tag = "", dir = get(ENV, "LBM_BENCH_OUTDIR", joinpath(@__DIR__, "results"))) =
    joinpath(dir, string(kind, isempty(tag) ? "" : "-" * tag, "-", Dates.format(now(UTC), "yyyymmdd-HHMMSS"),
                         ".json"))

function print_environment(io, env)
    println(io, "Julia ", env["julia"], " / ", env["cpu"], " / ", env["machine"])
    println(io, "Julia threads: ", env["julia_threads_default"], " (default) + ",
            env["julia_threads_interactive"], " (interactive); KA CPU backend ", env["ka_cpu_backend"],
            " with ", env["ka_cpu_workers"], " workers")
    println(io, "commit ", something(env["git_commit"], "unknown"), env["git_dirty"] === true ? " (dirty)" : "",
            "; load average ", join((@sprintf("%.2f", x) for x in env["loadavg_start"]), " "))
    for (k, v) in env["gpu"]
        println(io, k, ": ", v["device"])
    end
end
