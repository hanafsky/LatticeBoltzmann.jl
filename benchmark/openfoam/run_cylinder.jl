# Cost per accuracy of OpenFOAM on Schäfer–Turek 2D-1 (steady, Re = 20), next to the LBM runs of
# `benchmark/accuracy.jl` (issue #173). Rules: `benchmark/PROTOCOL.md`, section 5, "OpenFOAM".
#
# The case is the directory `cylinder2d1/`. This script copies it, changes `system/parameters`,
# meshes it, runs `simpleFoam` and reads the drag and the wall time. It needs OpenFOAM
# (openfoam.com, v2612 was used); `OPENFOAM` is the command that runs a shell command in the
# OpenFOAM environment as `<command> -c "<shell command>"` (default `openfoam2612`).
#
# Usage, from the repository root:
#
#     julia --project=scripts -t auto benchmark/openfoam/run_cylinder.jl
#
# The runs go to a new temporary directory that is deleted at the end, or to a new subdirectory of
# `OF_WORKDIR` that is kept. `OF_INSTALLED_AS` is stored in the result file (how OpenFOAM was installed).
# `OF_PARTS` is a comma-separated subset of the parts (default `compare,lbm1`):
#
# - `compare`: OpenFOAM with 1 and 4 processes and the LBM on the CPU (this process's threads) and
#   on Metal, alternating, in `OF_ROUNDS` (3) rounds
# - `lbm1`: the smaller LBM cases on one thread, in a new Julia process
# - `lbm-retime`: the CPU times of the LBM cases of `compare` and `lbm1` again, for a version of the package that
#   computes the same values in less time; stops if C_D, C_L or the number of steps differ
# - `fine`: the LBM of series B at N = 80 on Metal, once (on the CPU it would take hours)
# - `history`: C_D against time of one LBM case, to check its stopping rule
# - `tuning`: the solver settings that were tried for OpenFOAM

ACCURACY_NO_AUTORUN = true
include(joinpath(@__DIR__, "..", "accuracy.jl"))

const OPENFOAM = get(ENV, "OPENFOAM", "openfoam2612")
const CASE = joinpath(@__DIR__, "cylinder2d1")
# A new directory per session, so that nothing that exists is overwritten; it is kept if `OF_WORKDIR` is set
const WORKDIR = haskey(ENV, "OF_WORKDIR") ? mktempdir(mkpath(ENV["OF_WORKDIR"]); cleanup = false) : mktempdir()

# ## Running OpenFOAM

shell(dir, script) = `$OPENFOAM -c "cd '$dir' && $script"`

"""
    make_case(name; overlay = nothing, mesh = (;), parameters...)

Copy the case to `WORKDIR/name` (and over it the files of the directory `overlay`, if given), set the
given entries of `system/parameters` and, from `mesh`, of `system/blockMeshDict`, build the mesh and
the initial field, and check the mesh. Returns the directory, the number of cells, the mesh quality
and the wall times of `blockMesh` and `setExprFields`.
"""
function make_case(name; overlay = nothing, mesh = (;), parameters...)
    dir = joinpath(WORKDIR, name)
    rm(dir; recursive = true, force = true)
    cp(CASE, dir)
    overlay === nothing || for (root, _, files) in walkdir(overlay), file in files
        cp(joinpath(root, file), joinpath(dir, relpath(root, overlay), file); force = true)
    end
    cp(joinpath(dir, "0.orig"), joinpath(dir, "0"))
    set_parameters(dir; parameters...)
    set_parameters(dir; file = "blockMeshDict", mesh...)
    out = read(shell(dir, "TIMEFORMAT='seconds %R'; time blockMesh > log.blockMesh && " *
                          "time setExprFields > log.setExprFields && checkMesh > log.checkMesh") |>
               c -> pipeline(c; stderr = joinpath(dir, "times")), String)
    seconds = [parse(Float64, m[1]) for m in eachmatch(r"seconds ([\d.]+)", read(joinpath(dir, "times"), String))]
    log = read(joinpath(dir, "log.checkMesh"), String)
    number(r) = parse(Float64, match(r, log)[1])
    return (; dir, cells = Int(number(r"cells: +(\d+)")), mesh_ok = occursin("Mesh OK", log),
            max_nonorthogonality = number(r"non-orthogonality Max: ([\d.e+-]+)"),
            max_skewness = number(r"Max skewness = ([\d.e+-]+)"),
            max_aspect_ratio = number(r"Max aspect ratio = ([\d.e+-]+)"),
            blockMesh_s = seconds[1], setExprFields_s = seconds[2])
end

function set_parameters(dir; file = "parameters", parameters...)
    file = joinpath(dir, "system", file)
    text = read(file, String)
    for (key, value) in parameters
        entry = Regex("^$key +[^;]*;", "m")
        occursin(entry, text) || throw(ArgumentError("no entry $key in $(basename(file))"))
        text = replace(text, entry => "$key $value;")
    end
    write(file, text)
end

"""
    solve(dir, ranks; iterations, forces)

Run `simpleFoam` for a fixed number of iterations with 1 process or with MPI. The wall time runs
from the solver's message "Starting time loop" (mesh and fields are read) to the last line of the
last iteration, by the clock of this process, which reads the solver's output as it is written.
Also returned: the solver's own CPU time (`ExecutionTime`, from the start of the program, master
process), the wall time at the end of every iteration, and C_D and C_L of every iteration if
`forces`.
"""
function solve(dir, ranks; iterations, forces)
    set_parameters(dir; iterations, forces, ranks)
    rm(joinpath(dir, "postProcessing"); recursive = true, force = true)
    decompose = 0.0
    if ranks > 1
        foreach(p -> rm(p; recursive = true), filter(p -> startswith(basename(p), "processor"), readdir(dir; join = true)))
        err = joinpath(dir, "times")
        run(pipeline(shell(dir, "TIMEFORMAT='seconds %R'; time decomposePar > log.decomposePar"); stderr = err))
        decompose = parse(Float64, match(r"seconds ([\d.]+)", read(err, String))[1])
    end
    command = ranks == 1 ? "simpleFoam" : "mpirun -np $ranks simpleFoam -parallel"
    t0, execution, times = UInt64(0), 0.0, Float64[]
    open(shell(dir, command)) do io
        for line in eachline(io)
            if startswith(line, "Starting time loop")
                t0 = time_ns()
            elseif startswith(line, "ExecutionTime")
                push!(times, (time_ns() - t0) / 1e9)
                execution = parse(Float64, split(line)[3])
            end
        end
    end
    t0 == 0 && error("simpleFoam did not start its time loop")
    length(times) == iterations || error("simpleFoam stopped after $(length(times)) of $iterations iterations")
    cd, cl = Float64[], Float64[]
    if forces
        file = joinpath(dir, "postProcessing", "coefficients", "0", "coefficient.dat")
        for line in eachline(file)
            startswith(line, "#") && continue
            columns = split(line)
            push!(cd, parse(Float64, columns[2]))
            push!(cl, parse(Float64, columns[5]))
        end
        length(cd) == iterations || error("$(length(cd)) force samples for $iterations iterations")
    end
    return (; wall_s = times[end], execution_s = execution, times, cd, cl, decompose_s = decompose)
end

# ## Stopping rule

const WINDOW = 20           # iterations between two checks of C_D

"""
    stop_iteration(cd; tol)

The first check at which C_D changed by less than `tol` (relative) since the previous check. The
checks are `WINDOW` iterations apart and the first three always run, as in the rule of the LBM runs
(one flow-through between checks, at least three).
"""
function stop_iteration(cd; tol)
    for k in 3:length(cd)÷WINDOW
        new, old = cd[k*WINDOW], cd[(k-1)*WINDOW]
        abs(new - old) < tol * abs(new) && return k * WINDOW
    end
    return nothing
end

"First iteration from which C_D stays within `tol` (relative) of its last value."
settled_iteration(cd; tol) = something(findlast(c -> abs(c - cd[end]) > tol * abs(cd[end]), cd), 0) + 1

relative_error(cd, cl) = (; cd_error = (cd - CYLINDER_CD) / CYLINDER_CD, cl_error = (cl - CYLINDER_CL) / CYLINDER_CL)

# ## Comparison

const LEVELS = (8, 16, 32, 64, 128)
const TIGHT = Dict(8 => 600, 16 => 600, 32 => 600, 64 => 1000, 128 => 2000)    # iterations of the converged runs

"""
    prepare_openfoam(; levels = LEVELS, ranks = (1, 4), tols = (1e-4, 1e-5))

For every mesh and number of processes: a tightly converged run that records C_D at every iteration.
The iteration at which the stopping rule is met is read from it, and the timed runs do exactly that
many iterations without computing forces. One row per mesh, number of processes and tolerance.
"""
function prepare_openfoam(; levels = LEVELS, ranks = (1, 4), tols = (1e-4, 1e-5))
    rows = Dict{String,Any}[]
    for n in levels
        case = make_case("n$n"; n)
        for r in ranks
            tight = solve(case.dir, r; iterations = TIGHT[n], forces = true)
            final_cd, final_cl = tight.cd[end], tight.cl[end]
            drift = maximum(abs, tight.cd[end-99:end] .- final_cd) / final_cd
            @printf("n = %d, %d processes: %d cells, tight C_D %.7f (%+.4f %%), C_L %.7f (%+.3f %%), drift %.1e\n",
                    n, r, case.cells, final_cd, 100relative_error(final_cd, final_cl).cd_error, final_cl,
                    100relative_error(final_cd, final_cl).cl_error, drift)
            for tol in tols
                k = stop_iteration(tight.cd; tol)
                row = Dict{String,Any}(string(key) => v for (key, v) in pairs(case) if key !== :dir)
                merge!(row, Dict("n" => n, "processes" => r, "tol" => tol, "converged" => k !== nothing,
                                 "decomposePar_s" => tight.decompose_s,
                                 "tight_iterations" => TIGHT[n], "tight_cd" => final_cd, "tight_cl" => final_cl,
                                 "tight_cd_error" => relative_error(final_cd, final_cl).cd_error,
                                 "tight_cl_error" => relative_error(final_cd, final_cl).cl_error,
                                 "tight_last_100_change" => drift,
                                 "settled_iteration_1e-4" => settled_iteration(tight.cd; tol = 1e-4),
                                 "settled_iteration_1e-5" => settled_iteration(tight.cd; tol = 1e-5),
                                 "wall_s" => Float64[], "execution_s" => Float64[], "round" => Int[],
                                 "loadavg_1min" => Float64[]))
                if k !== nothing
                    e = relative_error(tight.cd[k], tight.cl[k])
                    merge!(row, Dict("iterations" => k, "cd" => tight.cd[k], "cl" => tight.cl[k],
                                     "cd_error" => e.cd_error, "cl_error" => e.cl_error,
                                     "iterative_error_cd" => (tight.cd[k] - final_cd) / final_cd))
                end
                push!(rows, row)
            end
        end
    end
    return rows
end

function time_openfoam!(rows, round; repetitions = n -> n <= 64 ? 3 : 1)
    for row in rows
        row["converged"] || continue
        for _ in 1:repetitions(row["n"])
            push!(row["loadavg_1min"], Sys.loadavg()[1])
            s = solve(joinpath(WORKDIR, "n$(row["n"])"), row["processes"]; iterations = row["iterations"], forces = false)
            push!(row["wall_s"], s.wall_s)
            push!(row["execution_s"], s.execution_s)
            push!(row["round"], round)
        end
    end
end

function summarize_openfoam!(rows)
    @printf("%4s %7s %3s %6s %5s %9s %9s %9s %8s %8s\n", "n", "cells", "np", "tol", "iter", "err C_D", "tight", "err C_L",
            "median s", "best s")
    for row in rows
        row["converged"] || continue
        t = sort(row["wall_s"])
        row["wall_median_s"], row["wall_best_s"], row["wall_worst_s"] = _quantile_sorted(t, 0.5), t[1], t[end]
        @printf("%4d %7d %3d %6.0e %5d %+8.4f%% %+8.4f%% %+8.3f%% %8.3f %8.3f\n", row["n"], row["cells"], row["processes"],
                row["tol"], row["iterations"], 100row["cd_error"], 100row["tight_cd_error"], 100row["cl_error"],
                row["wall_median_s"], t[1])
    end
end

const FIXED_TAU = N -> 0.6 / N          # series B; series A is umax = 0.06

"The LBM cases of one round as rows of `run_cylinder`, with the series and the round added."
function lbm_cases(round, cases)
    rows = Dict{String,Any}[]
    for (series, Ns, T, backend) in cases
        new = run_cylinder(; Ns, T, backend, umax = series == "A" ? 0.06 : FIXED_TAU, output = nothing)
        foreach(r -> (r["series"] = series; r["round"] = round; r["threads"] = Threads.nthreads(:default)), new)
        append!(rows, new)
    end
    return rows
end

const LBM_SETTINGS = Dict{String,Any}("case" => "Schäfer–Turek 2D-1", "reference_cd" => CYLINDER_CD,
                                      "reference_cl" => CYLINDER_CL, "reference_status" => "official data",
                                      "tol" => 1e-4, "min_flowthroughs" => 3, "max_flowthroughs" => 40,
                                      "series_A" => "umax = 0.06", "series_B" => "umax = 0.6 / N")

function openfoam_environment()
    env = environment()
    out = read(`$OPENFOAM -c 'echo "@ $FOAM_API $WM_OPTIONS"; mpirun --version | head -1'`, String)
    v = match(r"@ (\S+) (\S+)", out)
    env["openfoam"] = Dict("name" => "OpenFOAM (openfoam.com)", "version" => "v" * v[1], "build" => v[2],
                           "licence" => "GPL-3.0-or-later",
                           "mpi" => something(match(r"Open MPI\)? ([\d.]+)", out), [nothing])[1],
                           "installed_as" => get(ENV, "OF_INSTALLED_AS", nothing))
    return env
end

function compare(; rounds = parse(Int, get(ENV, "OF_ROUNDS", "3")))
    env = openfoam_environment()
    print_environment(stdout, env)
    of = prepare_openfoam()
    metal = metal_backend()
    cases = Any[("A", (10, 20, 40), Float64, CPU()), ("B", (20, 40), Float64, CPU()),
                ("A", (10, 20, 40), Float32, CPU()), ("B", (20, 40), Float32, CPU())]
    metal === nothing || push!(cases, ("A", (10, 20, 40), Float32, metal), ("B", (20, 40), Float32, metal))
    lbm = Dict{String,Any}[]
    settings = Dict{String,Any}("case" => "Schäfer–Turek 2D-1", "solver" => "simpleFoam", "reference_cd" => CYLINDER_CD,
                                "reference_cl" => CYLINDER_CL, "reference_status" => "official data",
                                "window_iterations" => WINDOW, "min_checks" => 3,
                                "parameters" => read(joinpath(CASE, "system", "parameters"), String))
    of_file, lbm_file = default_result_path("cylinder2d1"; tag = "openfoam"), default_result_path("cylinder2d1"; tag = "lbm")
    for round in 1:rounds
        println("\n### round $round of $rounds")
        time_openfoam!(of, round)
        summarize_openfoam!(of)
        append!(lbm, lbm_cases(round, cases))
        ## written after every round, so that an interrupted session keeps its complete rounds
        write_results(of_file, "openfoam-cylinder2d1", env, of; settings)
        write_results(lbm_file, "cylinder2d1", env, lbm; settings = LBM_SETTINGS)
    end
end

function lbm_only(tag, rounds, cases)
    env = environment()
    print_environment(stdout, env)
    rows = reduce(vcat, [lbm_cases(round, cases) for round in 1:rounds])
    write_results(default_result_path("cylinder2d1"; tag), "cylinder2d1", env, rows; settings = LBM_SETTINGS)
end

function one_thread()
    if Threads.nthreads(:default) == 1
        lbm_only("lbm-t1", 3, [("A", (10, 20), Float64, CPU()), ("B", (20,), Float64, CPU())])
    else
        run(addenv(`$(Base.julia_cmd()) --project=$(Base.active_project()) -t 1 $(@__FILE__)`, "OF_PARTS" => "lbm1"))
    end
end

"""
    lbm_retime(; accuracy)

The CPU times of the LBM again (part `lbm-retime`), next to the values of an earlier result file. Whole runs: 3 rounds
for N <= 20 and one for N = 40. Every N = 40 case and the controls are also timed over a twelfth of the steps
(`segment_mlups`, 2 times); the controls are the kernel used up to 0.6.0 (`one_pass_mlups`), which shows whether the
machine is as fast as in the earlier session.
"""
function lbm_retime(; accuracy = Threads.nthreads(:default) == 1 ? "cylinder2d1-lbm-t1-20261222-002323.json" :
                                                                  "cylinder2d1-lbm-20261221-222515.json")
    env = environment()
    print_environment(stdout, env)
    threads = Threads.nthreads(:default)
    old = filter(r -> r["backend"] == "CPU" && r["round"] == 1, JSON.parsefile(joinpath(@__DIR__, "..", "results", accuracy))["results"])
    path = default_result_path("cylinder2d1"; tag = threads == 1 ? "lbm-retime-t1" : "lbm-retime")
    settings = merge(LBM_SETTINGS, Dict{String,Any}("values_checked_against" => accuracy))
    rows = Dict{String,Any}[]
    for round in 1:3, r in (isodd(round) ? old : reverse(old))
        r["N"] > 20 && round > 1 && continue
        T = r["T"] == "Float32" ? Float32 : Float64
        row = only(lbm_cases(round, Any[(r["series"], (r["N"],), T, CPU())]))
        for k in ("cd", "cl", "steps")
            row[k] == r[k] || error("$k = $(row[k]) differs from $(r[k]) in $accuracy; run `compare` instead")
        end
        push!(rows, row)
        write_results(path, "cylinder2d1", env, rows; settings)
    end
    if threads > 1
        for row in rows
            control = row["T"] == "Float64" && (row["series"], row["N"]) in (("A", 20), ("B", 40))
            row["round"] == 1 && (row["N"] == 40 || control) || continue
            c = cylinder_2d1(row["N"]; umax = row["umax"], T = row["T"] == "Float32" ? Float32 : Float64)
            n = row["steps"] ÷ 12
            step!(c.sim, 20)
            rate(f) = (t0 = time_ns(); f(); row["nodes"] * n / ((time_ns() - t0) / 1e3))
            row["segment_mlups"] = [rate(() -> step!(c.sim, n)) for _ in 1:2]
            if control
                old_step(k) = LatticeBoltzmann._step_one_pass!(c.sim, Val(false), k)
                old_step(20)
                row["one_pass_mlups"] = [rate(() -> old_step(n)) for _ in 1:2]
            end
            println(row["series"], " ", row["N"], " ", row["T"], ": whole ", row["mlups"], ", segments ", row["segment_mlups"],
                    ", one pass ", get(row, "one_pass_mlups", nothing))
        end
        write_results(path, "cylinder2d1", env, rows; settings)
        run(addenv(`$(Base.julia_cmd()) --project=$(Base.active_project()) -t 1 $(@__FILE__)`, "OF_PARTS" => "lbm-retime"))
    end
end

function fine()
    metal = metal_backend()
    metal === nothing && error("no Metal device")
    lbm_only("lbm-B-N80-Metal", 1, [("B", (80,), Float32, metal)])
end

"C_D of the LBM every tenth of a flow-through, for twelve flow-throughs."
function history(; cases = (("A", 20, 0.06), ("B", 20, 0.03), ("B", 40, 0.015)))
    env = environment()
    rows = map(cases) do (series, N, umax)
        c = cylinder_2d1(N; umax)
        chunk = round(Int, c.nx / c.ū / 10)
        cd = map(1:120) do _
            step!(c.sim, chunk)
            2wall_force(c.sim, c.body)[1] / (c.ū^2 * c.D)
        end
        settled = settled_iteration(cd; tol = 1e-4) / 10
        at3 = (cd[30] - cd[end]) / cd[end]
        @printf("series %s, N = %d: C_D within 1e-4 of the last value from %.1f flow-throughs; %+.1e at 3\n", series, N,
                settled, at3)
        Dict{String,Any}("series" => series, "N" => N, "umax" => umax, "T" => "Float64", "steps_per_sample" => chunk,
                         "cd" => cd, "settled_flowthroughs_1e-4" => settled, "difference_at_3_flowthroughs" => at3)
    end
    write_results(default_result_path("cylinder2d1"; tag = "lbm-history"), "cylinder2d1-history", env, collect(rows))
end

"The solver settings tried, one at a time around the settings of the case, each run once."
function tuning()
    env = openfoam_environment()
    simple = (algorithm = "no", relaxU = 0.7, relaxP = 0.3)
    trials = [(32, (;)), (32, simple), (32, (relaxU = 0.8,)), (32, (relaxU = 0.9,)), (32, (relaxU = 0.95,)),
              (32, (relaxU = 0.99,)), (32, (pRelTol = 0.01,)), (32, (pSolver = "PCG",)),
              (32, (pSolver = "PCG", pRelTol = 0.01)), (32, (wallP = "fixedFluxExtrapolatedPressure",)),
              (8, (convection = "bounded Gauss linearUpwind grad(U)",)),
              (16, (convection = "bounded Gauss linearUpwind grad(U)",)),
              (32, (convection = "bounded Gauss linearUpwind grad(U)",)),
              (64, (;)), (64, (relaxU = 0.9,)), (64, (relaxU = 0.95,)), (64, (relaxU = 0.99,)), (64, (pSolver = "PCG",)),
              (64, (pRelTol = 0.2,)), (64, (pRelTol = 0.05,))]
    rows = map(trials) do (n, parameters)
        case = make_case("tuning"; n, parameters...)
        s = solve(case.dir, 1; iterations = TIGHT[n], forces = true)
        k = settled_iteration(s.cd; tol = 1e-4)
        e = relative_error(s.cd[end], s.cl[end])
        @printf("n = %3d %-60s C_D %+.4f %%, C_L %+.3f %%, settled at %4d, %.2f s\n", n, string(parameters), 100e.cd_error,
                100e.cl_error, k, s.times[k])
        Dict{String,Any}("n" => n, "changed" => Dict(string(a) => string(b) for (a, b) in pairs(parameters)),
                         "tight_cd" => s.cd[end], "tight_cl" => s.cl[end], "tight_cd_error" => e.cd_error,
                         "tight_cl_error" => e.cl_error, "settled_iteration_1e-4" => k, "wall_s_at_settled" => s.times[k])
    end
    write_results(default_result_path("cylinder2d1"; tag = "openfoam-tuning"), "openfoam-cylinder2d1-tuning", env, rows)
end

if abspath(PROGRAM_FILE) == @__FILE__
    parts = split(get(ENV, "OF_PARTS", "compare,lbm1"), ',')
    runners = Dict("compare" => compare, "lbm1" => one_thread, "lbm-retime" => lbm_retime, "fine" => fine, "history" => history, "tuning" => tuning)
    all(in(keys(runners)), parts) || throw(ArgumentError("OF_PARTS must be a subset of $(join(sort(collect(keys(runners))), ", "))"))
    foreach(p -> runners[p](), parts)
end
