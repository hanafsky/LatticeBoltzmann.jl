# LatticeBoltzmann.jl and WaterLily.jl on a cylinder in a uniform stream (issue #115): accuracy and wall time.
# Rules: benchmark/PROTOCOL.md, "WaterLily.jl, cylinder in a uniform stream".
#
#     julia --project=scripts benchmark/waterlily/run_waterlily.jl
#
# Starts one process per code (`worker.jl`) with `WL_THREADS` threads (default 4) and sends them the cases in turn, never two
# at once. `WL_PARTS`: subset of `re20,re100` (default both). `WL_QUICK=1`: a short run on small grids that only tests the
# script. `WL_OUTFLOW=absorbing`: the LBM alone, with
# `AbsorbingOutflow` and an inflow that rises over 100 U D/U (issue #220). `WL_D`: subset of the diameters, e.g. `16` (default all). `benchmark/waterlily` must be instantiated.

import TOML
include(joinpath(@__DIR__, "openfoam_reference", "run_reference.jl"))

const QUICK = get(ENV, "WL_QUICK", "") == "1"
const THREADS = parse(Int, get(ENV, "WL_THREADS", "4"))
const ROUNDS = QUICK ? 1 : 3

# Reference values: `openfoam_reference/`, each code with its own inlet condition. `cd_swing` is max - min of C_D.
const REFERENCE = Dict(
    ("LatticeBoltzmann", 20) => (cd = 2.5744,), ("WaterLily", 20) => (cd = 2.4911,),
    ("LatticeBoltzmann", 100) => (cd = 1.5576, cl = 0.3772, st = 0.18485, cd_swing = 0.0235),
    ("WaterLily", 100) => (cd = 1.5053, cl = 0.3640, st = 0.1811, cd_swing = 0.0220))

const DIAMETERS = parse.(Int, split(get(ENV, "WL_D", "16,32,64"), ','))
const ABSORBING = get(ENV, "WL_OUTFLOW", "") == "absorbing"
const SETUPS = (("Float64", "CPU"), ("Float32", "CPU"), ("Float32", "Metal"))
const GRIDS = QUICK ? [("LatticeBoltzmann", 16, 0.05), ("WaterLily", 16, nothing)] :
    [("LatticeBoltzmann", 16, 0.1), ("WaterLily", 16, nothing), ("LatticeBoltzmann", 16, 0.05), ("WaterLily", 32, nothing),
     ("LatticeBoltzmann", 32, 0.05), ("WaterLily", 64, nothing), ("LatticeBoltzmann", 64, 0.05)]

function start_worker(code)
    project, file = code == "WaterLily" ? (@__DIR__, "waterlily_case.jl") : (dirname(Base.active_project()), "lbm_case.jl")
    return open(`$(Base.julia_cmd()) --startup-file=no --project=$project -t $THREADS $(joinpath(@__DIR__, file))`, "r+")
end

function ask(worker, query)
    println(worker, JSON.json(query)); flush(worker)
    while !eof(worker)
        line = readline(worker)
        startswith(line, "@@") || continue
        answer = JSON.parse(line[3:end])
        answer isa AbstractDict && haskey(answer, "error") && error(answer["error"])
        return answer
    end
    error("the worker ended")
end

function cases(Re)
    return [begin
                case = Dict{String,Any}("D" => D, "Re" => Re, "type" => type, "device" => device)
                U === nothing || (case["U"] = U)
                ABSORBING && merge!(case, Dict("outflow" => "absorbing", "ramp" => 100U))
                (; code, case, id = join((code, D, U, type, device), "-"))
            end for (type, device) in SETUPS for (code, D, U) in GRIDS if D in DIAMETERS && !(ABSORBING && code == "WaterLily")]
end

label(c) = @sprintf("%-16s D = %2d %-9s %s %-5s", c.code, c.case["D"], haskey(c.case, "U") ? "U = $(c.case["U"])" : "", c.case["type"], c.case["device"])
row_of(c) = merge(Dict{String,Any}("code" => c.code), c.case)
middle(x) = sort(x)[(length(x) + 1) ÷ 2]
percent(x, ref) = 100 * (x / ref - 1)

function versions()
    deps = TOML.parsefile(joinpath(@__DIR__, "Manifest.toml"))["deps"]
    return Dict(p => deps[p][1]["version"] for p in ("WaterLily", "KernelAbstractions", "Metal", "StaticArrays"))
end

function output(Re)
    env = environment()
    env["waterlily_environment"] = versions()
    file = default_result_path("waterlily"; tag = (QUICK ? "quick-" : "") * "re$Re")
    settings = Dict("threads" => THREADS, "rounds" => ROUNDS, "reference" => Dict(k[1] => v for (k, v) in REFERENCE if k[2] == Re))
    return rows -> write_results(file, "waterlily-re$Re", env, rows; settings)
end

"Re = 20: wall time from the start to the steady state, the whole run repeated in every round."
function steady_part(workers)
    save, list = output(20), cases(20)
    runs = [Dict{String,Any}[] for _ in list]
    rule = Dict("cmd" => "steady", "window" => 11, "sample" => 0.25, "tolerance" => 1e-3, "t_max" => 200)
    for _ in 1:ROUNDS, (k, c) in enumerate(list)
        push!(runs[k], ask(workers[c.code], merge(rule, Dict("case" => c.case))))
        rows = map(zip(list, runs)) do (c, r)
            isempty(r) && return row_of(c)
            merge(row_of(c), r[end], Dict("runs" => r, "wall_s" => middle([x["wall_s"] for x in r]),
                                          "cd_error" => percent(r[end]["cd"], REFERENCE[(c.code, 20)].cd)))
        end
        save(rows)
        length(runs[k]) == ROUNDS && (r = rows[k]; @printf("Re 20  %s: C_D %.4f (%+.2f %%) at t = %5.1f%s, %8.2f s (%s), %.1f cores\n",
            label(c), r["cd"], r["cd_error"], r["t"], r["reached"] ? "" : " NOT STEADY", r["wall_s"],
            join((@sprintf("%.2f", x["wall_s"]) for x in runs[k]), ", "), r["cores"]))
        flush(stdout)
    end
end

"Re = 100: accuracy of the periodic state, then the wall time per D/U in that state."
function periodic_part(workers)
    save, list = output(100), cases(100)
    rows = map(row_of, list)
    for (row, c) in zip(rows, list)
        h = ask(workers[c.code], Dict("cmd" => "record", "id" => c.id, "case" => c.case, "t_end" => QUICK ? 90 : 150, "sample" => 0.05))
        s, ref = periodic_state(Float64.(h["t"]), Float64.(h["cd"]), Float64.(h["cl"])), REFERENCE[(c.code, 100)]
        swing = s["cd_max"] - s["cd_min"]
        merge!(row, s, Dict("steps" => h["steps"], "details" => h["details"], "cd_swing" => swing, "cd_error" => percent(s["cd_mean"], ref.cd),
                            "cl_error" => percent(s["cl_amplitude"], ref.cl), "st_error" => percent(s["st"], ref.st), "timings" => Any[]))
        save(rows)
        @printf("Re 100 %s: C_D %.4f (%+.2f %%), C_L %.4f (%+.2f %%), St %.4f (%+.2f %%), swing of C_D %.4f (reference %.4f)\n", label(c),
                s["cd_mean"], row["cd_error"], s["cl_amplitude"], row["cl_error"], s["st"], row["st_error"], swing, ref.cd_swing)
        flush(stdout)
    end
    for round in 1:ROUNDS, (row, c) in zip(rows, list)
        span = c.case["D"] == 64 ? 2.75 : 11        # the pressure waves do not matter here: the work per step is constant
        push!(row["timings"], ask(workers[c.code], Dict("cmd" => "timed", "id" => c.id, "span" => span)))
        s = [x["wall_s"] / x["span"] for x in row["timings"]]
        merge!(row, Dict("s_per_unit" => middle(s), "cores" => middle([x["cores"] for x in row["timings"]])))
        save(rows)
        round == ROUNDS && @printf("Re 100 %s: %.4f s per D/U (%s), %.1f cores\n", label(c), row["s_per_unit"],
                                   join((@sprintf("%.4f", x) for x in s), ", "), row["cores"])
        flush(stdout)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    parts = Dict("re20" => steady_part, "re100" => periodic_part)
    workers = Dict(code => start_worker(code) for code in ("LatticeBoltzmann", "WaterLily"))
    println("load ", Sys.loadavg())
    foreach(p -> parts[p](workers), split(get(ENV, "WL_PARTS", "re20,re100"), ','))
    foreach(close, values(workers))
end
