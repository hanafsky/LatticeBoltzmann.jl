# Speed in million lattice updates per second (MLUPS), measured as described in
# `benchmark/PROTOCOL.md` (section "Speed").
#
# Usage (from the repository root, in an environment with LatticeBoltzmann and JSON, and Metal or
# CUDA to measure a GPU; for example `julia --project=scripts -t auto`):
#
#     include("benchmark/mlups.jl")          # measures the default cases and writes a JSON file
#     run_mlups(; rounds = 5)                # measure again with other settings
#     measure_mlups(D2Q9(), (1024, 1024); collision = BGK(ν = 0.05), T = Float32)
#
# Set `MLUPS_NO_AUTORUN = true` before `include` to load the functions without measuring.
#
# Rules (details in PROTOCOL.md):
# - Construction of the `Simulation` and post-processing are not timed. Only `step!` is timed;
#   it synchronizes the device before it returns, so GPU times include the wait.
# - A warm-up (compilation, first touch of the memory) runs before the first timed sample.
# - Cases are measured in `rounds` interleaved rounds of `samples` samples each (every other round
#   in reverse order), so that slow drifts of the machine's load spread over all cases. Each sample
#   is converted to MLUPS; the median and the best are both reported, with the quartiles.
# - On the CPU the numbers depend strongly on `julia -t N` (KernelAbstractions runs CPU kernels on
#   Julia's default thread pool). The thread count is recorded in the result file.

# Loaded once when both mlups.jl and accuracy.jl are included (redefining it would replace its docstrings)
@isdefined(write_results) || include(joinpath(@__DIR__, "common.jl"))

"""
    benchmark_simulation(lattice, dims; collision, T, backend, streaming, boundary, storage = nothing)

The `Simulation` measured by [`measure_mlups`](@ref). `boundary = :periodic` is a fully periodic
box; `boundary = :walls` makes the first and last layer in every direction except `x` solid
(a channel in 2D, a square duct in 3D; halfway bounce-back on static walls). The fluid starts with
a small shear wave instead of at rest, so that the kernel does not work on exact zeros.
`storage` is the storage format of the distributions (`Simulation`'s keyword; the default stores them
in `T`).
"""
function benchmark_simulation(lattice, dims; collision, T = Float32, backend = CPU(), streaming = TwoGrid(),
                              boundary = :periodic, storage = nothing)
    D = length(dims)
    ny = dims[2]
    shear(I...) = ntuple(d -> d == 1 ? 0.01 * sinpi(2 * (I[2] - 0.5) / ny) : 0.0, D)
    solid = if boundary === :periodic
        nothing
    elseif boundary === :walls
        (I...) -> any(d -> I[d] == 1 || I[d] == dims[d], 2:D)
    else
        throw(ArgumentError("boundary must be :periodic or :walls, got $(repr(boundary))"))
    end
    return Simulation(lattice, dims; collision, T, backend, streaming, solid, velocity = shear, storage)
end

# `samples` timings (seconds) of `step!(sim, steps)`.
function time_steps!(sim, steps, samples)
    times = Float64[]
    for _ in 1:samples
        t0 = time_ns()
        step!(sim, steps)                 # synchronizes the device before returning
        push!(times, (time_ns() - t0) / 1e9)
    end
    return times
end

"""
    measure_mlups(lattice, dims; collision, T = Float32, backend = CPU(), streaming = TwoGrid(),
                  boundary = :periodic, warmup = 10, steps = 50, samples = 5, storage = nothing)

Measure one case: build the simulation, run `warmup` untimed steps, then time `samples` runs of
`steps` steps. Returns the statistics of [`sample_stats`](@ref) (rates in MLUPS) with the memory
figures of the case. The state of the simulation keeps advancing between samples.
"""
function measure_mlups(lattice, dims; collision, T = Float32, backend = CPU(), streaming = TwoGrid(),
                       boundary = :periodic, warmup = 10, steps = 50, samples = 5, storage = nothing)
    sim = benchmark_simulation(lattice, dims; collision, T, backend, streaming, boundary, storage)
    step!(sim, warmup)
    times = time_steps!(sim, steps, samples)
    ## a diverged run has no meaningful speed (checked outside the timing)
    ρ, u = density(sim), velocity(sim)
    (all(isfinite, ρ) && all(isfinite, u) && minimum(ρ) > 0 && maximum(abs, u) < 0.1) ||
        error("the simulation diverged: $sim")
    stats = sample_stats(times, prod(dims) * steps)
    return (; stats..., bytes_per_node = allocated_bytes(sim) / prod(dims),
            traffic_per_update = nominal_traffic(lattice, T, storage), collision = string(sim.collision))
end

# Default cases: (lattice, dims, steps per sample on the CPU).
#
# Both power-of-two sizes and others are measured. Without padding, 1024^2 and 128^3 run at about
# half the speed of 1000^2 and 120^3 on the CPU (cache-set conflicts, scripts/13_cpu_performance.jl);
# the library pads the arrays to avoid this, and measuring both sizes watches that it keeps working.
default_cases() = (
    (D2Q9(), (1024, 1024), 50),
    (D2Q9(), (1000, 1000), 50),
    (D3Q19(), (128, 128, 128), 20),
    (D3Q19(), (120, 120, 120), 20),
)

default_collisions() = (BGK(ν = 0.05), TRT(ν = 0.05))

"""
    run_mlups(; rounds = 3, samples = 5, cases = default_cases(), collisions = default_collisions(),
              streamings = (TwoGrid(), EsotericPull()), boundaries = (:periodic,),
              backends = available_backends(), gpu_step_factor = 5, copy_bytes = 2^28,
              output = default_result_path("mlups"), note = "")

Measure every combination of backend, case, collision operator, element type, streaming pattern
and boundary, print a table and write a JSON file to `output` (`nothing` writes no file). Returns
the rows. Cases are visited `rounds` times in turn (every other round in reverse order), `samples`
samples per visit; GPU cases run
`gpu_step_factor` times as many steps per sample. The copy bandwidth of each backend is measured
once at the start with arrays of `copy_bytes` bytes.
"""
function run_mlups(; io = stdout, rounds = 3, samples = 5, warmup = 10, cases = default_cases(),
                   collisions = default_collisions(), streamings = (TwoGrid(), EsotericPull()),
                   boundaries = (:periodic,), backends = available_backends(), gpu_step_factor = 5,
                   copy_bytes = 2^28, output = default_result_path("mlups"),
                   note = get(ENV, "LBM_BENCH_NOTE", ""))
    env = environment(; note)
    print_environment(io, env)

    ceilings = Dict{String,Any}()
    for (name, backend, _) in backends
        bw = copy_bandwidth(backend; bytes = copy_bytes)
        ceilings[name] = bw
        @printf(io, "%s copy bandwidth (GB/s, median / best): kernel %.1f / %.1f, copyto! %.1f / %.1f\n",
                name, bw.kernel.median, bw.kernel.best, bw.copyto.median, bw.copyto.best)
    end

    configs = [(; name, backend, lat, dims, steps = backend isa CPU ? steps : gpu_step_factor * steps, op, T,
                streaming, boundary)
               for (name, backend, Ts) in backends for (lat, dims, steps) in cases for op in collisions
               for T in Ts for streaming in streamings for boundary in boundaries]
    times = [Float64[] for _ in configs]
    sample_round = [Int[] for _ in configs]
    extra = Vector{Any}(undef, length(configs))
    loads = [Float64[] for _ in configs]
    for round in 1:rounds
        ## every other round in reverse order, so that no case is always measured first or last
        order = isodd(round) ? eachindex(configs) : reverse(eachindex(configs))
        for k in order
            c = configs[k]
            push!(loads[k], Sys.loadavg()[1])
            m = measure_mlups(c.lat, c.dims; collision = c.op, c.T, c.backend, c.streaming, c.boundary, warmup,
                              c.steps, samples)
            append!(times[k], m.times)
            append!(sample_round[k], fill(round, length(m.times)))
            extra[k] = m
            GC.gc()                        # free the previous case before building the next one
        end
    end

    @printf(io, "\n%-6s %-6s %-13s %-4s %-8s %-13s %-9s %9s %9s %7s %8s %6s\n", "backend", "lattice", "dims",
            "op", "T", "streaming", "boundary", "MLUPS med", "best", "spread", "GB/s med", "%copy")
    rows = Dict{String,Any}[]
    for (k, c) in enumerate(configs)
        s = sample_stats(times[k], prod(c.dims) * c.steps)
        traffic = extra[k].traffic_per_update
        bw = ceilings[c.name]
        ceiling = max(bw.kernel.best, bw.copyto.best)
        gbs_med, gbs_best = s.median * 1e6 * traffic / 1e9, s.best * 1e6 * traffic / 1e9
        mem = device_memory(c.backend)
        bpn = extra[k].bytes_per_node
        maxnodes = mem === nothing ? nothing : floor(Int, mem / bpn)
        row = Dict{String,Any}(
            "backend" => c.name, "lattice" => string(nameof(typeof(c.lat))), "dims" => collect(c.dims),
            "nodes" => prod(c.dims), "collision" => string(nameof(typeof(c.op))),
            "collision_parameters" => extra[k].collision, "T" => string(c.T),
            "streaming" => string(nameof(typeof(c.streaming))), "boundary" => string(c.boundary),
            "steps_per_sample" => c.steps, "warmup_steps" => warmup, "rounds" => rounds,
            "samples_per_round" => samples,
            "mlups" => Dict("median" => s.median, "best" => s.best, "worst" => s.worst, "q1" => s.q1,
                            "q3" => s.q3, "spread" => s.spread, "nsamples" => s.nsamples),
            "sample_times_s" => s.times, "sample_round" => sample_round[k],
            "loadavg_1min_per_round" => loads[k],
            "traffic_bytes_per_update" => traffic,
            "bandwidth_GBps" => Dict("median" => gbs_med, "best" => gbs_best),
            "fraction_of_copy" => Dict("median" => gbs_med / ceiling, "best" => gbs_best / ceiling),
            "allocated_bytes_per_node" => bpn, "device_memory_bytes" => mem,
            "max_nodes_estimate" => maxnodes,
            "max_edge_estimate" => maxnodes === nothing ? nothing : floor(Int, maxnodes^(1 / length(c.dims))))
        push!(rows, row)
        short = sort(s.times)[(end + 1) ÷ 2] < 0.1
        @printf(io, "%-6s %-6s %-13s %-4s %-8s %-13s %-9s %9.1f %9.1f %6.1f%% %8.1f %5.0f%%\n", c.name,
                row["lattice"], join(c.dims, "x"), row["collision"], string(c.T), row["streaming"],
                row["boundary"], s.median, s.best, 100s.spread, gbs_med, 100gbs_med / ceiling)
        short && println(io, "  warning: samples shorter than 0.1 s; increase the steps (PROTOCOL.md, section 0)")
    end
    if output !== nothing
        settings = Dict{String,Any}("rounds" => rounds, "samples" => samples, "warmup" => warmup,
                                    "gpu_step_factor" => gpu_step_factor,
                                    "copy_bandwidth_GBps" => Dict(k => Dict("kernel" => Dict(pairs(v.kernel)),
                                                                            "copyto" => Dict(pairs(v.copyto)),
                                                                            "bytes" => v.bytes)
                                                                  for (k, v) in ceilings))
        write_results(output, "mlups", env, rows; settings)
        println(io, "\nwrote ", output)
    end
    return rows
end

if !@isdefined(MLUPS_NO_AUTORUN) || !MLUPS_NO_AUTORUN
    run_mlups()
end
