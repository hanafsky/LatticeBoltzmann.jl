# The baseline of this package (issue #112) in one command: speed on every backend, the CPU
# thread sweep and the cost-per-accuracy studies, all as described in `benchmark/PROTOCOL.md`.
#
# From the repository root, in an environment with LatticeBoltzmann, KernelAbstractions and JSON
# (and Metal or CUDA for a GPU):
#
#     julia --project=<env> -t auto benchmark/run_baseline.jl
#
# Environment variables:
#
# - `LBM_BENCH_QUICK=1`: a smoke test with tiny cases (a few minutes). Its files go to a temporary
#   directory unless `LBM_BENCH_OUTDIR` is set. Its numbers are not measurements.
# - `LBM_BASELINE_PARTS`: comma-separated subset of `mlups,threads,cylinder,tgv` (default: all).
# - `LBM_BENCH_BACKENDS`: comma-separated subset of `CPU,Metal,CUDA` (default: all that work).
# - `LBM_BASELINE_THREADS`: comma-separated CPU thread counts of the `threads` part (default: the
#   powers of two up to `Sys.CPU_THREADS`, except this process's count).
# - `LBM_BENCH_OUTDIR`: directory of the result files (default `benchmark/results`).
# - `LBM_BENCH_NOTE`: free text stored in every result file (power mode, other load, ...).
#
# Parts:
#
# - `mlups`: every backend at this process's thread count, BGK and TRT, both streaming patterns,
#   periodic box and walls (`mlups-<stamp>.json`).
# - `threads`: the CPU alone at other thread counts, each in a new Julia process, periodic box
#   (`mlups-CPU-t<n>-<stamp>.json`).
# - `cylinder`: Schäfer–Turek 2D-1. Series A (`umax = 0.06`) on every backend; series B
#   (`umax = 0.6 / N`, fixed τ) on GPUs (`cylinder2d1-<backend>-<T>-<series>-<stamp>.json`).
# - `tgv`: Taylor–Green vortex at Re = 1600, D3Q27, BGK and Cumulant (`tgv1600-<backend>-<T>-<stamp>.json`).
#   `EsotericPull` is used for the sizes at which `TwoGrid` would not fit in the device memory, and
#   sizes at which neither fits are skipped (printed).
#
# The resolutions per backend are in `baseline_plan` below. Set `BASELINE_NO_AUTORUN = true` before
# `include` to load the functions without running.

MLUPS_NO_AUTORUN = true
ACCURACY_NO_AUTORUN = true
include(joinpath(@__DIR__, "mlups.jl"))
include(joinpath(@__DIR__, "accuracy.jl"))

baseline_quick() = get(ENV, "LBM_BENCH_QUICK", "") in ("1", "true", "yes")

"""
    baseline_plan(name; quick = baseline_quick())

Settings of the accuracy studies for backend `name` (`"CPU"`, `"Metal"` or `"CUDA"`): element
types and resolutions. The CPU runs only the smaller resolutions of PROTOCOL.md (2D-1 up to N = 40,
the Taylor–Green vortex at N = 64); the GPUs run all of them.
"""
function baseline_plan(name; quick = baseline_quick())
    if quick
        T = name == "Metal" ? Float32 : Float64
        return (; cylinder = [(T, "A", (10,))], tgv = [(T, (16,))], tmax = 1.0, max_flowthroughs = 3)
    end
    full = (; tmax = 20, max_flowthroughs = 40)
    if name == "CPU"
        return (; full..., cylinder = [(Float64, "A", (10, 20, 40))], tgv = [(Float64, (64,))])
    elseif name == "Metal"                                  # Metal has no Float64
        return (; full..., cylinder = [(Float32, "A", (10, 20, 40, 80)), (Float32, "B", (10, 20, 40))],
                tgv = [(Float32, (64, 128, 192, 256))])
    else                                                    # CUDA
        return (; full..., cylinder = [(Float64, "A", (10, 20, 40, 80)), (Float64, "B", (10, 20, 40))],
                tgv = [(Float32, (64, 128, 192, 256)), (Float64, (64, 128, 192))])
    end
end

# Settings of the speed runs: the defaults of `mlups.jl`, or tiny cases for the smoke test.
function mlups_settings(; quick = baseline_quick())
    quick || return (;)
    return (; cases = ((D2Q9(), (128, 128), 10), (D3Q19(), (32, 32, 32), 5)), collisions = (BGK(ν = 0.05),),
            rounds = 1, samples = 2)
end

baseline_parts() = [strip(s) for s in split(get(ENV, "LBM_BASELINE_PARTS", "mlups,threads,cylinder,tgv"), ',')
                    if !isempty(strip(s))]

# Bytes per node of a D3Q27 Taylor–Green simulation (distributions, flags, density, velocity).
tgv_bytes_per_node(T, streaming) = (streaming isa TwoGrid ? 2 : 1) * 27 * sizeof(T) + 1 + 4 * sizeof(T)

# `TwoGrid` if it fits in 80 % of the device memory, otherwise `EsotericPull`, otherwise `nothing`.
function tgv_streaming(N, T, backend)
    mem = device_memory(backend)
    for s in (TwoGrid(), EsotericPull())
        (mem === nothing || N^3 * tgv_bytes_per_node(T, s) < 0.8 * mem) && return s
    end
    return nothing
end

"""
    baseline_mlups(; backends = available_backends(), boundaries = (:periodic, :walls), tag = "")

The speed runs of the baseline at this process's thread count.
"""
baseline_mlups(; backends = available_backends(), boundaries = (:periodic, :walls), tag = "") =
    run_mlups(; mlups_settings()..., backends, boundaries, output = default_result_path("mlups"; tag))

"""
    baseline_threads(; counts = nothing)

The CPU speed runs (periodic box) at other thread counts, each in a new Julia process with the
same project. By default the powers of two up to `Sys.CPU_THREADS`, except this process's thread
count (measured by `baseline_mlups`), or the comma-separated counts in `LBM_BASELINE_THREADS`.
`Sys.CPU_THREADS` is the number of logical cores; on Apple silicon Julia 1.12 reports the
performance cores only (4 on an M2), which is also what `-t auto` uses.
"""
function baseline_threads(; counts = nothing)
    if counts === nothing && haskey(ENV, "LBM_BASELINE_THREADS")
        counts = [parse(Int, s) for s in split(ENV["LBM_BASELINE_THREADS"], ',') if !isempty(strip(s))]
    elseif counts === nothing
        counts = [2^k for k in 0:floor(Int, log2(Sys.CPU_THREADS))]
        filter!(!=(Threads.nthreads(:default)), counts)
    end
    script = @__FILE__
    for n in counts
        println("\n=== CPU, $n thread(s), new process ===")
        code = "BASELINE_NO_AUTORUN = true; include($(repr(script))); " *
               "baseline_mlups(; backends = available_backends(only = \"CPU\"), boundaries = (:periodic,), " *
               "tag = \"CPU-t$n\")"
        cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) -t $n -e $code`
        flush(stdout)                                   # keep the order of the output in a log file
        run(cmd)
    end
end

"""
    baseline_cylinder(; backends = available_backends())

Schäfer–Turek 2D-1 on every backend with the settings of [`baseline_plan`](@ref).
"""
function baseline_cylinder(; backends = available_backends())
    for (name, backend, _) in backends
        plan = baseline_plan(name)
        for (T, series, Ns) in plan.cylinder
            umax = series == "A" ? 0.06 : (N -> 0.6 / N)
            run_cylinder(; Ns, umax, T, backend, max_flowthroughs = plan.max_flowthroughs,
                         output = default_result_path("cylinder2d1"; tag = "$name-$T-$series"))
            GC.gc()
        end
    end
end

"""
    baseline_tgv(; backends = available_backends())

The Taylor–Green vortex (D3Q27, BGK and Cumulant) on every backend with the settings of
[`baseline_plan`](@ref).
"""
function baseline_tgv(; backends = available_backends())
    for (name, backend, _) in backends
        plan = baseline_plan(name)
        for (T, Ns) in plan.tgv
            fits = [N for N in Ns if tgv_streaming(N, T, backend) !== nothing]
            for N in setdiff(Ns, fits)
                println("skipped: Taylor–Green N = $N, $T on $name does not fit in the device memory")
            end
            isempty(fits) && continue
            run_tgv(; Ns = Tuple(fits), T, backend, streaming = N -> tgv_streaming(N, T, backend), tmax = plan.tmax,
                    output = default_result_path("tgv1600"; tag = "$name-$T"))
            GC.gc()
        end
    end
end

function run_baseline(; parts = baseline_parts())
    if baseline_quick() && !haskey(ENV, "LBM_BENCH_OUTDIR")
        ENV["LBM_BENCH_OUTDIR"] = mktempdir()          # the subprocesses inherit it
    end
    println("parts: ", join(parts, ", "), baseline_quick() ? " (quick smoke test)" : "")
    println("results: ", get(ENV, "LBM_BENCH_OUTDIR", joinpath(@__DIR__, "results")))
    t0 = time()
    for part in parts
        println("\n##### ", part, " (", round(Int, time() - t0), " s since the start)")
        part == "mlups" ? baseline_mlups() :
        part == "threads" ? baseline_threads() :
        part == "cylinder" ? baseline_cylinder() :
        part == "tgv" ? baseline_tgv() : error("unknown part $(repr(part)); use mlups, threads, cylinder or tgv")
    end
    println("\ndone in ", round(Int, time() - t0), " s; results in ",
            get(ENV, "LBM_BENCH_OUTDIR", joinpath(@__DIR__, "results")))
end

if !@isdefined(BASELINE_NO_AUTORUN) || !BASELINE_NO_AUTORUN
    run_baseline()
end
