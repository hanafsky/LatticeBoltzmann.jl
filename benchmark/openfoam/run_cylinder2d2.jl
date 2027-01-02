# Cost per accuracy of OpenFOAM and LatticeBoltzmann.jl on the unsteady Schäfer–Turek case 2D-2
# (periodic vortex shedding, Re = 100; issue #173). Rules: `benchmark/PROTOCOL.md`, section 5,
# "OpenFOAM, 2D-2".
#
# The OpenFOAM case is `cylinder2d1/` with the files of `cylinder2d2/` copied over it. The functions that
# build and mesh a case are those of `run_cylinder.jl`, where `OPENFOAM`, `OF_WORKDIR` and
# `OF_INSTALLED_AS` are explained. Usage, from the repository root:
#
#     julia --project=scripts -t 4 benchmark/openfoam/run_cylinder2d2.jl
#
# `OF_PARTS` is a comma-separated subset of the parts (default `compare`):
#
# - `compare`: every case once from the start to t = 15 s for the accuracy and the total time, OpenFOAM
#   and the LBM alternating, then `OF_ROUNDS` (3) rounds that time a few shedding periods of each
# - `levels`: OpenFOAM on two meshes between those of `compare`, evaluated and timed in the same way
# - `refined`: the LBM with local grid refinement (`RefinedSimulation`), evaluated and timed like `compare`, alternating with OpenFOAM
#   on the meshes of similar accuracy
# - `lbm1`: the smaller LBM cases on one thread, in a new Julia process
# - `lbm-retime`: the CPU times of the LBM cases of `compare` again, for a version of the package that computes the
#   same values faster; the errors are taken from the result file of `compare`
# - `checks`: OpenFOAM with half the time step at n = 30 and 80
# - `tuning`: the settings tried for OpenFOAM
# - `lbm-tuning`: the settings tried for the LBM
# - `lbm-rates`: MLUPS of the LBM case next to simpler boundaries on the same grid
#
# Units of the case: D = 0.1 m and mean inflow velocity Ū = 1 m/s, so 1 s is 10 D/Ū.

include(joinpath(@__DIR__, "run_cylinder.jl"))

const OVERLAY = joinpath(@__DIR__, "cylinder2d2")

# ## Reference and evaluation

# FEATFLOW, 2014 reference data `bdforces_q2_lv6_dt4`, evaluated with `shedding_cycles` below
# (docs/references.md)
const REFERENCE = (cdmax = 3.22739, clmax = 0.98658, clmin = -1.02129, st = 0.30184)
const PERIOD = 0.1 / REFERENCE.st   # shedding period [s]
const T_END = 15.0                  # simulated time of the accuracy runs [s], 45 periods
const CYCLES = 5                    # cycles evaluated at the end of a run

"Times and values of the local maxima of `x`, by the parabola through three equally spaced samples."
function local_maxima(t, x)
    tm, xm = Float64[], Float64[]
    for i in 2:length(x)-1
        x[i-1] < x[i] >= x[i+1] || continue
        a, b = (x[i-1] - 2x[i] + x[i+1]) / 2, (x[i+1] - x[i-1]) / 2
        push!(tm, t[i] - b / 2a * (t[i+1] - t[i]))
        push!(xm, x[i] - b^2 / 4a)
    end
    return tm, xm
end

"""
    shedding_cycles(t, cd, cl)

Split the history of the coefficients into shedding cycles, from one upward zero crossing of C_L
(linear interpolation) to the next; a crossing less than half a period after the one before is
taken as ripple and skipped. For every cycle: its start and length, the maxima of C_D and C_L and
the minimum of C_L (parabola through three samples). C_D has two maxima of slightly different height
per cycle; the larger one counts.
"""
function shedding_cycles(t, cd, cl)
    up = Float64[]
    for i in 1:length(t)-1
        cl[i] < 0 <= cl[i+1] || continue
        tc = t[i] - cl[i] * (t[i+1] - t[i]) / (cl[i+1] - cl[i])
        (isempty(up) || tc - up[end] > PERIOD / 2) && push!(up, tc)
    end
    largest((tm, x), a, b) = maximum(x[a .<= tm .<= b]; init = -Inf)
    d, h, l = local_maxima(t, cd), local_maxima(t, cl), local_maxima(t, -cl)
    return [(; start = a, period = b - a, cdmax = largest(d, a, b), clmax = largest(h, a, b), clmin = -largest(l, a, b))
            for (a, b) in zip(up, up[2:end])]
end

"""
    evaluate(t, cd, cl)

Means over the last `CYCLES` cycles of C_Dmax, C_Lmax, C_Lmin and the Strouhal number, their relative
errors (`(value - reference) / |reference|`), the combined error (the largest magnitude of the four),
the spread of the cycles (largest minus smallest, relative, the worst of the four; the state counts as
periodic below 0.5 %), and the time from which on every cycle stays within 0.5 % of the means.
Returns `nothing` if the run diverged (a coefficient is not finite).
"""
function evaluate(t, cd, cl)
    all(isfinite, cd) && all(isfinite, cl) || return nothing
    cycles = shedding_cycles(t, cd, cl)
    length(cycles) > 2CYCLES || error("only $(length(cycles)) shedding cycles; increase the simulated time")
    last = cycles[end-CYCLES+1:end]
    q = (cdmax = c -> c.cdmax, clmax = c -> c.clmax, clmin = c -> c.clmin, st = c -> 0.1 / c.period)
    v = map(f -> sum(f, last) / CYCLES, q)
    v = merge(v, (; st = 0.1CYCLES / sum(c -> c.period, last)))
    e = map((a, b) -> (a - b) / abs(b), v, REFERENCE)
    spread = maximum(map((f, m) -> (maximum(f, last) - minimum(f, last)) / abs(m), q, v))
    far(c) = any(map((f, m) -> abs(f(c) - m) > 5e-3abs(m), values(q), values(v)))
    k = something(findlast(far, cycles), 0) + 1
    return (; v..., cdmax_error = e.cdmax, clmax_error = e.clmax, clmin_error = e.clmin, st_error = e.st,
            error = maximum(abs, e), cycle_spread = spread, periodic = spread < 5e-3,
            settled_time = k > length(cycles) ? NaN : cycles[k].start)
end

const COLUMNS = @sprintf("%-46s %8s %8s | %8s %8s %8s %8s %7s | %7s %7s", "", "s/period", "total s", "C_Dmax", "C_Lmax",
                         "C_Lmin", "St", "error", "spread", "settled")
function print_row(io, name, period_s, total_s, e)
    e === nothing && return println(io, rpad(name, 46), " diverged")
    @printf(io, "%-46s %8.3f %8.1f | %+7.3f%% %+7.3f%% %+7.3f%% %+7.3f%% %6.3f%% | %6.3f%% %6.2fs%s\n", name, period_s, total_s,
            100e.cdmax_error, 100e.clmax_error, 100e.clmin_error, 100e.st_error, 100e.error, 100e.cycle_spread,
            e.settled_time, e.periodic ? "" : " (not periodic)")
    flush(io)
end

string_dict(x) = Dict{String,Any}(string(k) => v for (k, v) in pairs(x))

# ## OpenFOAM

"""
    march(dir, ranks; steps, forces, decompose = true)

Continue the case for `steps` time steps from its latest time. The wall time runs from the solver's
message "Starting time loop" to the last line of the last step, as in `solve`. Also returned: the
wall time at the end of every step, C_D and C_L of every step if `forces`, the iterations of the
pressure solver per step and the largest Courant number after the first step.
"""
function march(dir, ranks; steps, forces, decompose = true)
    parameter(name) = strip(match(Regex("^$name +([^;]*);", "m"), read(joinpath(dir, "system", "parameters"), String))[1])
    application = parameter("application")
    set_parameters(dir; duration = @sprintf("%.12g", steps * parse(Float64, parameter("deltaT"))), forces, ranks)
    rm(joinpath(dir, "postProcessing"); recursive = true, force = true)
    decompose_s = 0.0
    if ranks > 1 && decompose
        foreach(p -> rm(p; recursive = true), filter(p -> startswith(basename(p), "processor"), readdir(dir; join = true)))
        err = joinpath(dir, "times")
        run(pipeline(shell(dir, "TIMEFORMAT='seconds %R'; time decomposePar -latestTime > log.decomposePar"); stderr = err))
        decompose_s = parse(Float64, match(r"seconds ([\d.]+)", read(err, String))[1])
    end
    command = ranks == 1 ? application : "mpirun -np $ranks $application -parallel"
    t0, execution, times, iterations, courant = UInt64(0), 0.0, Float64[], 0, 0.0
    open(shell(dir, command)) do io
        for line in eachline(io)
            if startswith(line, "Starting time loop")
                t0 = time_ns()
            elseif startswith(line, "ExecutionTime")
                push!(times, (time_ns() - t0) / 1e9)
                execution = parse(Float64, split(line)[3])
            elseif occursin("Solving for p,", line)
                iterations += parse(Int, split(line)[end])
            elseif startswith(line, "Courant Number") && !isempty(times)
                courant = max(courant, parse(Float64, split(line)[end]))
            end
        end
    end
    length(times) == steps || error("$application stopped after $(length(times)) of $steps steps")
    t, cd, cl = Float64[], Float64[], Float64[]
    if forces
        root = joinpath(dir, "postProcessing", "coefficients")
        for line in eachline(joinpath(root, only(readdir(root)), "coefficient.dat"))
            startswith(line, "#") && continue
            columns = split(line)
            push!(t, parse(Float64, columns[1]))
            push!(cd, parse(Float64, columns[2]))
            push!(cl, parse(Float64, columns[5]))
        end
        length(t) == steps || error("$(length(t)) force samples for $steps steps")
    end
    return (; wall_s = times[end], times, execution_s = execution, t, cd, cl, decompose_s,
            p_iterations_per_step = iterations / steps, courant_max = courant)
end

# Meshes (cells per quarter of the cylinder) and time steps [s]. The time step is halved with the cell size,
# except that n = 10 diverges with 8e-3
const OF_LEVELS = ((10, 4e-3), (20, 4e-3), (40, 2e-3), (80, 1e-3))

"One run from the initial state to `t_end` with 4 processes; the state at the end is kept for the timed runs."
function openfoam_run(name; n, deltaT, t_end = T_END, ranks = 4, mesh = (;), parameters...)
    case = make_case(name; overlay = OVERLAY, mesh, n, deltaT, parameters...)
    load = Sys.loadavg()[1]
    r = march(case.dir, ranks; steps = round(Int, t_end / deltaT), forces = true)
    e = evaluate(r.t, r.cd, r.cl)
    changed = merge(NamedTuple(parameters), mesh)
    print_row(stdout, "OpenFOAM n = $n, dt = $deltaT " * join(["$k=$v" for (k, v) in pairs(changed)], " "),
              r.wall_s / t_end * PERIOD, r.wall_s, e)
    row = merge(string_dict(Base.structdiff(case, (dir = 0,))), e === nothing ? Dict{String,Any}() : string_dict(e),
                Dict{String,Any}("n" => n, "deltaT" => deltaT, "steps_per_period" => PERIOD / deltaT, "t_end" => t_end,
                                 "total_s" => r.wall_s, "total_processes" => ranks, "total_with_forces" => true,
                                 "total_execution_s" => r.execution_s, "decomposePar_s" => r.decompose_s,
                                 "period_s_with_forces" => (r.times[end] - r.times[end-round(Int, 5PERIOD / deltaT)]) / 5,
                                 "p_iterations_per_step" => r.p_iterations_per_step, "courant_max" => r.courant_max,
                                 "changed" => Dict(string(k) => string(v) for (k, v) in pairs(changed)),
                                 "diverged" => e === nothing, "loadavg_1min" => load))
    return (; case.dir, row)
end

# ## LatticeBoltzmann.jl

"The physical time of one step [s], and the number of steps between two force samples (about 200 per period)."
function lbm_units(c)
    unit = 0.1c.ū / c.D
    return unit, max(1, round(Int, PERIOD / unit / 200))
end

"One run from the inflow profile to `t_end`. The simulation is kept for the timed runs."
function lbm_run(series, N; umax, T = Float64, backend = CPU(), t_end = T_END, operator = "TRT", build = cylinder_2d1, kwargs...)
    w = build(20; umax = 0.06, Re = 100, T, backend, kwargs...)      # compilation
    step!(w.sim, 2)
    wall_force(w.sim, w.body)
    c = build(N; umax, Re = 100, T, backend, kwargs...)
    load = Sys.loadavg()[1]
    unit, every = lbm_units(c)
    t, cd, cl, step_s, force_s = Float64[], Float64[], Float64[], 0.0, 0.0
    for k in 1:ceil(Int, t_end / unit / every)
        t0 = time_ns()
        step!(c.sim, every)
        t1 = time_ns()
        F = wall_force(c.sim, c.body)
        step_s += (t1 - t0) / 1e9
        force_s += (time_ns() - t1) / 1e9
        push!(t, k * every * unit)
        push!(cd, 2F[1] / (c.ū^2 * c.D))
        push!(cl, 2F[2] / (c.ū^2 * c.D))
        all(isfinite, F) || break
    end
    e = evaluate(t, cd, cl)
    name = @sprintf("LBM %s N = %d, umax = %g, %s %s %s", series, N, umax, operator, T, backend_name(backend))
    print_row(stdout, name, step_s / t[end] * PERIOD, step_s, e)
    row = merge(e === nothing ? Dict{String,Any}() : string_dict(e),
                Dict{String,Any}("series" => series, "N" => N, "umax" => umax, "T" => string(T), "operator" => operator,
                                 "backend" => backend_name(backend), "threads" => Threads.nthreads(:default),
                                 "nodes" => c.nx * c.ny, "tau" => 3c.ν + 0.5, "steps_per_period" => PERIOD / unit,
                                 "steps" => length(t) * every, "t_end" => t[end], "total_s" => step_s, "diagnostics_s" => force_s,
                                 "diverged" => e === nothing, "loadavg_1min" => load))
    return (; c, row)
end

# ## Comparison

"Append the wall time per shedding period (and its round) to `row[key]`."
function add_time!(row, key, round, seconds)
    push!(get!(row, key, Float64[]), seconds)
    push!(get!(row, key * "_round", Int[]), round)
    push!(get!(row, key * "_loadavg_1min", Float64[]), Sys.loadavg()[1])
end

function time_openfoam!(run, round; ranks)
    n, dt = run.row["n"], run.row["deltaT"]
    periods = n <= 20 ? 5 : n <= 40 ? 2 : 1
    steps = Base.round(Int, periods * PERIOD / dt)
    ## one step more, so that the time does not include writing the final state
    r = march(run.dir, ranks; steps = steps + 1, forces = false, decompose = false)
    add_time!(run.row, "period_s_$(ranks)p", round, r.times[steps] / (steps * dt) * PERIOD)
end

"Steps that take `periods` periods; one step of the LBM always costs the same work."
function time_lbm!(run, round; periods, key = "period_s")
    unit, _ = lbm_units(run.c)
    steps = ceil(Int, periods * PERIOD / unit)
    t0 = time_ns()
    step!(run.c.sim, steps)
    add_time!(run.row, key, round, (time_ns() - t0) / 1e9 / (steps * unit) * PERIOD)
end

# (series, N, umax). A: fixed Mach number. B: umax falls as 1/N (τ fixed); its N = 20 is that of series A.
# "tuned": a higher inflow speed, the only change of settings that was faster at a smaller error at one N.
const SERIES_A = [("A", N, 0.06) for N in (20, 30, 40)]
const SERIES_B = [("B", N, 1.2 / N) for N in (30, 40, 60)]
const TUNED = [("tuned", 20, 0.1)]

const SETTINGS = Dict{String,Any}("case" => "Schäfer–Turek 2D-2", "reference" => string_dict(REFERENCE),
                                  "reference_source" => "FEATFLOW bdforces_q2_lv6_dt4", "reference_status" => "official data",
                                  "period_s_physical" => PERIOD, "t_end" => T_END, "cycles_evaluated" => CYCLES,
                                  "error" => "largest magnitude of the relative errors of C_Dmax, C_Lmax, C_Lmin and St")

case_text() = Dict(f => read(joinpath(OVERLAY, "system", f), String) for f in ("parameters", "blockMeshDict", "fvSolution", "fvSchemes"))

"The LBM cases, the shorter ones first: CPU in `Float64`, CPU in `Float32` up to N = 40, and Metal."
function lbm_cases_2d2(metal)
    cases = NamedTuple[]
    for (series, N, umax) in (TUNED..., SERIES_A..., SERIES_B...), T in (Float64, Float32)
        T == Float32 && N > 40 && continue
        push!(cases, (; series, N, umax, T, backend = CPU()))
    end
    metal === nothing || for (series, N, umax) in (SERIES_A..., SERIES_B..., ("A", 80, 0.06), ("B", 80, 0.015))
        push!(cases, (; series, N, umax, T = Float32, backend = metal))
    end
    return sort(cases; by = c -> c.N^3 / c.umax * (c.backend isa CPU ? 1 : 0.1))
end

"Shedding periods per timing sample: 1 to 5, so that a sample takes about a second or more where possible."
sample_periods(row) = clamp(round(Int, 1.0 / (row["total_s"] / row["t_end"] * PERIOD)), 1, 5)

function compare_2d2(; rounds = parse(Int, get(ENV, "OF_ROUNDS", "3")))
    env = openfoam_environment()
    print_environment(stdout, env)
    of_file, lbm_file = default_result_path("cylinder2d2"; tag = "openfoam"), default_result_path("cylinder2d2"; tag = "lbm")
    of, lbm = [], []
    settings = merge(SETTINGS, Dict{String,Any}("case_files" => case_text()))
    function save()
        write_results(of_file, "openfoam-cylinder2d2", env, [r.row for r in of]; settings)
        write_results(lbm_file, "cylinder2d2", env, [r.row for r in lbm]; settings = SETTINGS)
    end
    println("\n### whole runs to t = $T_END s\n", COLUMNS)
    pending = Any[lbm_cases_2d2(metal_backend())...]
    for (n, deltaT) in OF_LEVELS
        push!(of, openfoam_run("n$n"; n, deltaT))
        run(shell(of[end].dir, "reconstructPar -latestTime > log.reconstructPar"))      # for the runs with 1 process
        for _ in 1:cld(length(pending), length(OF_LEVELS) - length(of) + 1)
            c = popfirst!(pending)
            push!(lbm, lbm_run(c.series, c.N; Base.structdiff(c, (series = 0, N = 0))...))
        end
        save()
    end
    for round in 1:rounds
        println("### round $round of $rounds")
        order = isodd(round) ? identity : reverse
        jobs = Any[]
        for i in 1:max(length(of), length(lbm))
            i <= length(of) && append!(jobs, [() -> time_openfoam!(of[i], round; ranks) for ranks in (4, 1)])
            i <= length(lbm) && push!(jobs, () -> lbm[i].row["diverged"] || time_lbm!(lbm[i], round; periods = sample_periods(lbm[i].row)))
        end
        foreach(job -> job(), order(jobs))
        save()
    end
    for r in of, key in ("period_s_4p", "period_s_1p")
        @printf("OpenFOAM n = %2d %s: %s\n", r.row["n"], key, join((@sprintf("%.3f", x) for x in r.row[key]), " "))
    end
    for r in lbm
        r.row["diverged"] || @printf("LBM %s N = %d %s %s: %s\n", r.row["series"], r.row["N"], r.row["T"], r.row["backend"],
                                     join((@sprintf("%.3f", x) for x in r.row["period_s"]), " "))
    end
end

"""
Two meshes between the levels of `compare`, added after it: with a factor of 2 between the meshes, the
coarsest one that reaches the error of an LBM run can be much finer than needed.
"""
function intermediate_levels(; rounds = 3)
    env = openfoam_environment()
    println(COLUMNS)
    runs = [openfoam_run("n$n"; n, deltaT) for (n, deltaT) in ((16, 4e-3), (30, 0.008 / 3))]
    foreach(r -> run(shell(r.dir, "reconstructPar -latestTime > log.reconstructPar")), runs)
    for round in 1:rounds, r in runs, ranks in (4, 1)
        time_openfoam!(r, round; ranks)
    end
    foreach(r -> println("n = ", r.row["n"], ": ", r.row["period_s_4p"], " ", r.row["period_s_1p"]), runs)
    write_results(default_result_path("cylinder2d2"; tag = "openfoam-levels"), "openfoam-cylinder2d2", env, [r.row for r in runs];
                  settings = merge(SETTINGS, Dict{String,Any}("case_files" => case_text())))
end

"The smaller LBM cases on one thread, timed only (their results do not depend on the number of threads)."
function one_thread_2d2(; rounds = 3)
    if Threads.nthreads(:default) != 1
        return run(addenv(`$(Base.julia_cmd()) --project=$(Base.active_project()) -t 1 $(@__FILE__)`, "OF_PARTS" => "lbm1"))
    end
    env = environment()
    runs = map((("A", 20, 0.06), ("A", 40, 0.06), ("B", 40, 0.03))) do (series, N, umax)
        c = cylinder_2d1(N; umax, Re = 100)
        step!(c.sim, 20)
        (; c, row = Dict{String,Any}("series" => series, "N" => N, "umax" => umax, "T" => "Float64", "backend" => "CPU",
                                     "operator" => "TRT", "threads" => 1, "nodes" => c.nx * c.ny))
    end
    for round in 1:rounds, r in runs
        time_lbm!(r, round; periods = 1)
        @printf("LBM %s N = %d, 1 thread: %.3f s per period\n", r.row["series"], r.row["N"], r.row["period_s"][end])
    end
    write_results(default_result_path("cylinder2d2"; tag = "lbm-t1"), "cylinder2d2", env, [r.row for r in runs]; settings = SETTINGS)
end

"The CPU times of the LBM again (part `lbm-retime`), with the errors of an earlier result file of `compare`."
function lbm_retime(; rounds = 3, accuracy = "cylinder2d2-lbm-20261222-031243.json")
    env = environment()
    old = filter(r -> r["backend"] == "CPU", JSON.parsefile(joinpath(@__DIR__, "..", "results", accuracy))["results"])
    ## The values must be those of the accuracy file: one whole run is repeated and compared
    whole = lbm_run("A", 20; umax = 0.06)
    before = only(r for r in old if r["series"] == "A" && r["N"] == 20 && r["T"] == "Float64")
    keys_checked = ("cdmax", "clmax", "clmin", "st")
    all(whole.row[k] == before[k] for k in keys_checked) || error("the values differ from $accuracy; run `compare` instead")
    println("whole run at N = 20: same values as in $accuracy")
    runs = map(old) do r
        c = cylinder_2d1(r["N"]; umax = r["umax"], Re = 100, T = r["T"] == "Float32" ? Float32 : Float64)
        step!(c.sim, 20)
        kept = ("series", "N", "umax", "T", "backend", "operator", "nodes", "error", "steps_per_period", keys_checked...)
        row = Dict{String,Any}(k => r[k] for k in kept)
        merge!(row, Dict("threads" => Threads.nthreads(:default), "accuracy_from" => accuracy, "periodic_state" => false))
        (; c, row)
    end
    ## Controls: N = 20 from the periodic state, and the kernel used up to 0.6.0 on two grids
    time_one_pass(c) = (n = round(Int, PERIOD / first(lbm_units(c))); t0 = time_ns();
                        LatticeBoltzmann._step_one_pass!(c.sim, Val(false), n); (time_ns() - t0) / 1e9)
    for round in 1:rounds
        for r in (isodd(round) ? runs : reverse(runs))
            time_lbm!(r, round; periods = r.row["N"] <= 30 ? 3 : 1)
            if r.row["T"] == "Float64" && (r.row["series"], r.row["N"]) in (("A", 20), ("A", 40))
                push!(get!(r.row, "period_one_pass_s", Float64[]), time_one_pass(r.c))
            end
        end
        time_lbm!(whole, round; periods = 3)
    end
    whole.row["series"], whole.row["periodic_state"] = "A, whole run", true
    for (; row) in [runs; whole]
        @printf("LBM %-12s N = %d %s: %s%s\n", row["series"], row["N"], row["T"], join((@sprintf("%.3f", x) for x in row["period_s"]), " "),
                haskey(row, "period_one_pass_s") ? "  (one pass: " * join((@sprintf("%.3f", x) for x in row["period_one_pass_s"]), " ") * ")" : "")
    end
    write_results(default_result_path("cylinder2d2"; tag = "lbm-retime"), "cylinder2d2", env, [[r.row for r in runs]; whole.row]; settings = SETTINGS)
end

# ## Local grid refinement

"""
The case of `cylinder_2d1` with the grid refined around the cylinder: `N` nodes across it on the coarsest level, `2N` in the
outer box, and `4N` in the inner box if `levels` is 2. The boxes are 3.5 D × 2.1 D and 2 D × 1.6 D. The inflow nodes lie at x = 0, as there.
"""
function cylinder_refined(N; levels = 1, umax, Re = 100, T = Float64, backend = CPU())
    H = 41 * (N ÷ 10)
    nx, ny = 22N + 1, H + 2
    ū = 2umax / 3
    ν = ū * N / Re
    wall(i, j) = j < 1.5 || j > ny - 0.5
    profile(j) = 4umax * (j - 1.5) * (H - (j - 1.5)) / H^2
    ## Coarse node (i, j) covers x from i - 1.5 to i - 0.5 and y from j - 2 to j - 1
    box((xa, xb), (ya, yb)) = (round(Int, xa * N) + 2:round(Int, xb * N) + 1, round(Int, ya * N) + 2:round(Int, yb * N) + 1)
    sim = RefinedSimulation(D2Q9(), (nx, ny); collision = RecursiveRegularized(; ν), T, backend,
                            refine = (box((1.0, 4.5), (1.0, 3.1)), box((1.2, 3.2), (1.2, 2.8)))[1:levels],
                            grid = Grid((nx, ny); origin = (-0.5, -1.0)), shape = Sphere((2.0N, 2.0N), N / 2), solid = wall,
                            velocity = (i, j) -> wall(i, j) ? (0.0, 0.0) : (profile(j), 0.0),
                            velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (profile(j), 0.0) : nothing,
                            density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing, outflow = AbsorbingOutflow())
    return (; sim, body = (i, j) -> !wall(i, j), ū, D = N, ν, nx, ny)
end

node_updates(sim) = sum(2^(l - 1) * length(s.flags) for (l, s) in enumerate(sim.levels))

# (series, N on the coarsest level, levels, umax). RB: `umax = 1.2 / N` with the N of the finest level, as in series B. RA: 0.06
const REFINED = (("RB1", 10, 1, 0.06), ("RB1", 20, 1, 0.03), ("RB1", 30, 1, 0.02), ("RA1", 20, 1, 0.06),
                 ("RB2", 10, 2, 0.03), ("RB2", 20, 2, 0.015))

function refined_2d2(; rounds = 3)
    env = openfoam_environment()
    print_environment(stdout, env)
    println("\n### whole runs to t = $T_END s\n", COLUMNS)
    lbm = Any[]
    for (series, N, levels, umax) in REFINED
        r = lbm_run(series, N; umax, operator = "RecursiveRegularized", build = cylinder_refined, levels)
        merge!(r.row, Dict("levels" => levels, "N_finest" => 2^levels * N, "node_updates_per_step" => node_updates(r.c.sim), "outflow" => "AbsorbingOutflow"))
        push!(lbm, r)
    end
    ## Controls on the uniform grid: what the operator and the outflow change by themselves
    for (N, umax) in ((20, 0.06), (40, 0.03))
        push!(lbm, lbm_run("uniform", N; umax, operator = "RecursiveRegularized", collision = ν -> RecursiveRegularized(; ν), outflow = AbsorbingOutflow()))
    end
    of = [openfoam_run("n$n"; n, deltaT) for (n, deltaT) in ((16, 4e-3), (20, 4e-3), (30, 0.008 / 3), (40, 2e-3))]
    for round in 1:rounds
        println("### round $round of $rounds")
        jobs = Any[]
        for i in 1:max(length(of), length(lbm))
            i <= length(of) && push!(jobs, () -> time_openfoam!(of[i], round; ranks = 4))
            i <= length(lbm) && push!(jobs, () -> lbm[i].row["diverged"] || time_lbm!(lbm[i], round; periods = sample_periods(lbm[i].row)))
        end
        foreach(job -> job(), isodd(round) ? jobs : reverse(jobs))
    end
    for (; row) in of
        @printf("OpenFOAM n = %2d: %s\n", row["n"], join((@sprintf("%.3f", x) for x in row["period_s_4p"]), " "))
    end
    for (; row) in lbm
        row["diverged"] || @printf("LBM %s N = %d: %s\n", row["series"], row["N"], join((@sprintf("%.3f", x) for x in row["period_s"]), " "))
    end
    write_results(default_result_path("cylinder2d2"; tag = "refined-openfoam"), "openfoam-cylinder2d2", env, [r.row for r in of];
                  settings = merge(SETTINGS, Dict{String,Any}("case_files" => case_text())))
    write_results(default_result_path("cylinder2d2"; tag = "refined-lbm"), "cylinder2d2", env, [r.row for r in lbm]; settings = SETTINGS)
end

# ## Settings tried

"One change at a time, evaluated over the last cycles of a run to t = 7 s with 4 processes."
function tuning_2d2(; t_end = 7.0)
    env = openfoam_environment()
    println(COLUMNS)
    G, G2 = "((0.25 0.55 3)(0.75 0.45 5))", "((0.15 0.5 2)(0.85 0.5 10))"
    piso, tight = (nOuter = 1,), (pTol = 1e-7, pRelTol = 0.01, uTol = 1e-9)
    trials = Any[]
    ## time step, with two loops per step and with one (PISO)
    append!(trials, [(n, dt, p) for n in (20, 40) for p in ((;), piso) for dt in (4e-3, 2e-3, 1e-3)])
    append!(trials, [(10, 8e-3, (;)), (10, 2e-3, (;)), (80, 2e-3, (;)), (80, 1e-3, (pTol = 1e-6, uTol = 1e-7))])
    ## number of corrections, solver tolerances, linear solver, schemes
    append!(trials, [(40, 2e-3, p) for p in ((nCorr = 1,), (nCorr = 3,), (nOuter = 3,), tight, (pTol = 1e-4,), (pSolver = "PCG",),
                                             (ddt = "CrankNicolson 0.9",), (convection = "Gauss linearUpwind grad(U)",),
                                             (convection = "Gauss LUST grad(U)",))])
    rows = Dict{String,Any}[]
    function trial(n, deltaT, parameters, mesh = (;))
        row = try
            openfoam_run("tuning"; n, deltaT, t_end, mesh, parameters...).row
        catch err
            err isa InterruptException && rethrow()
            println("n = $n, dt = $deltaT $parameters failed")
            Dict{String,Any}("n" => n, "deltaT" => deltaT, "changed" => Dict(string(k) => string(v) for (k, v) in pairs(parameters)),
                             "failed" => true)
        end
        push!(rows, row)
    end
    foreach(t -> trial(t...), trials)
    ## meshes: the counts of the 2D-1 mesh, then variants of the one chosen
    meshes = [(n = 1.0, nr = 1.0, h = 0.5, m = 2.0, gr = 2, gx = 12), (n = 1.0, nr = 0.625, h = 0.5, m = 3.0, gr = 4, gx = G),
              (n = 1.0, nr = 0.5, h = 0.4, m = 2.0, gr = 3, gx = G), (n = 1.0, nr = 0.5, h = 0.4, m = 2.4, gr = 4, gx = G),
              (n = 1.0, nr = 0.5, h = 1/3, m = 4/3, gr = 3, gx = G2), (n = 1.0, nr = 0.5, h = 1/3, m = 2.0, gr = 4, gx = G)]
    counts = ((16, 32), (16, 32), (20, 40), (20, 40), (24, 48), (24, 48))
    for (m, ns) in zip(meshes, counts), (n, dt) in zip(ns, (4e-3, 2e-3))
        trial(n, dt, (;), (nr = round(Int, m.nr * n), h = round(Int, m.h * n), m = round(Int, m.m * n), m.gr, m.gx))
    end
    write_results(default_result_path("cylinder2d2"; tag = "openfoam-tuning"), "openfoam-cylinder2d2-tuning", env, rows;
                  settings = merge(SETTINGS, Dict{String,Any}("t_end" => t_end, "case_files" => case_text())))
end

"The time-step error of the meshes that `tuning_2d2` leaves out, with runs to t = 7 s as there."
function time_step_checks(; t_end = 7.0)
    env = openfoam_environment()
    println(COLUMNS)
    cases = ((30, 0.008 / 3), (30, 0.004 / 3), (80, 1e-3), (80, 5e-4))
    rows = [openfoam_run("check"; n, deltaT, t_end).row for (n, deltaT) in cases]
    write_results(default_result_path("cylinder2d2"; tag = "openfoam-checks"), "openfoam-cylinder2d2-checks", env, rows;
                  settings = merge(SETTINGS, Dict{String,Any}("t_end" => t_end, "case_files" => case_text())))
end

"Other inflow speeds and collision operators for the LBM, in `Float64` with this process's threads, and on Metal."
function lbm_tuning_2d2()
    env = environment()
    println(COLUMNS)
    rows = Dict{String,Any}[]
    operators = (("TRT", nothing), ("BGK", ν -> BGK(; ν)), ("Regularized", ν -> Regularized(; ν)),
                 ("RecursiveRegularized", ν -> RecursiveRegularized(; ν)), ("CentralMoment", ν -> CentralMoment(; ν)),
                 ("Cumulant", ν -> Cumulant(; ν)))
    for (operator, collision) in operators
        push!(rows, lbm_run("tuning", 20; umax = 0.06, operator, collision).row)
    end
    for (N, umax) in ((20, 0.03), (20, 0.1), (20, 0.15), (30, 0.06), (30, 0.1), (40, 0.1))
        push!(rows, lbm_run("tuning", N; umax).row)
    end
    metal = metal_backend()
    metal === nothing || for (N, umax) in ((40, 0.015), (80, 0.03))     # is the Mach number of series B low enough?
        push!(rows, lbm_run("tuning", N; umax, T = Float32, backend = metal).row)
    end
    write_results(default_result_path("cylinder2d2"; tag = "lbm-tuning"), "cylinder2d2-tuning", env, rows; settings = SETTINGS)
end

"""
MLUPS on the CPU of the grid of the case with, in turn: no boundaries (periodic box), channel walls, walls
and open boundaries, walls and the interpolated cylinder, and the whole case. Best of 3 samples.
"""
function lbm_rates()
    env = environment()
    rows = Dict{String,Any}[]
    for T in (Float64, Float32), N in (20, 30, 40, 60)
        nx, ny = 22N + 1, 41 * (N ÷ 10) + 2
        steps = round(Int, 1e6 / N^2)
        wall(i, j) = j == 1 || j == ny
        base = (; collision = TRT(ν = 0.01), T, velocity = (i, j) -> (0.01, 0.0))
        open = (; velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.01, 0.0) : nothing,
                density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing)
        cylinder = (; grid = Grid((nx, ny); origin = (-0.5, -1.0)), shape = Sphere((2.0N, 2.0N), N / 2), interpolated = true)
        box(; kwargs...) = Simulation(D2Q9(), (nx, ny); base..., kwargs...)
        row = Dict{String,Any}("N" => N, "T" => string(T), "nodes" => nx * ny, "threads" => Threads.nthreads(:default))
        for (name, build) in (("periodic", () -> box()), ("walls", () -> box(; solid = wall)),
                              ("walls_open", () -> box(; solid = wall, open...)),
                              ("walls_cylinder", () -> box(; solid = wall, cylinder...)),
                              ("case", () -> cylinder_2d1(N; umax = 1.2 / N, Re = 100, T).sim))
            sim = build()
            step!(sim, 20)
            seconds = [(t0 = time_ns(); step!(sim, steps); (time_ns() - t0) / 1e9) for _ in 1:3]
            row[name * "_mlups"] = nx * ny * steps / minimum(seconds) / 1e6
        end
        println("N = $N $T: ", join(["$k $(round(Int, v))" for (k, v) in row if endswith(k, "mlups")], ", "))
        push!(rows, row)
    end
    write_results(default_result_path("cylinder2d2"; tag = "lbm-rates"), "cylinder2d2-rates", env, rows)
end

if abspath(PROGRAM_FILE) == @__FILE__
    parts = split(get(ENV, "OF_PARTS", "compare"), ',')
    runners = Dict("compare" => compare_2d2, "levels" => intermediate_levels, "refined" => refined_2d2, "lbm1" => one_thread_2d2, "lbm-retime" => lbm_retime, "checks" => time_step_checks,
                   "tuning" => tuning_2d2, "lbm-tuning" => lbm_tuning_2d2, "lbm-rates" => lbm_rates)
    all(in(keys(runners)), parts) || throw(ArgumentError("OF_PARTS must be a subset of $(join(sort(collect(keys(runners))), ", "))"))
    foreach(p -> runners[p](), parts)
end
