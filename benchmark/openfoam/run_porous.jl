# Permeability of a sintered sphere pack in a square duct: time to the same pressure drop with OpenFOAM and the LBM,
# meshing included (issue #223). Rules: `benchmark/PROTOCOL.md`, section 5, "OpenFOAM, sphere pack".
#
# Usage, from the repository root (needs OpenFOAM, see `run_cylinder.jl` for `OPENFOAM` and `OF_WORKDIR`):
#
#     julia --project=scripts -t 4 benchmark/openfoam/run_porous.jl
#
# `OF_PARTS` is a comma-separated subset of the parts (default `history,compare`):
#
# - `history`: every case run far past its steady state, with the pressure drop along the way. Gives the converged value
#   and the number of iterations or steps that the timed runs do
# - `compare`: the timed runs, OpenFOAM and the LBM alternating, in `OF_ROUNDS` (3) rounds. Needs `OF_HISTORY`, the
#   result file of `history`, if that part is not run in the same session
# - `reference`: finer grids of both codes, once
# - `central`: `history` and `compare` for `CentralInterpolation` only (added after the measurement, issue #225)
#
# `POROUS_SMOKE=1` runs two small cases of each code to check the script.

include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(@__DIR__, "porous_case.jl"))
using Printf
import Metal

const OPENFOAM = get(ENV, "OPENFOAM", "openfoam2612")
const CASE = joinpath(@__DIR__, "porous")
const WORKDIR = haskey(ENV, "OF_WORKDIR") ? mktempdir(mkpath(ENV["OF_WORKDIR"]); cleanup = false) : mktempdir()
const WIDTH = 4
const CENTERS = read_centers(joinpath(CASE, "centers.txt"))
const SMOKE = get(ENV, "POROUS_SMOKE", "") == "1"
const TOL = 1e-3

shell(dir, script) = pipeline(`$OPENFOAM -c "cd '$dir' && $script"`; stdin = devnull)

# ## OpenFOAM

"Background cells per diameter and refinement level at the spheres"
const OF_CASES = SMOKE ? ((4, 1), (4, 2)) : ((4, 2), (6, 2), (8, 2), (12, 2), (16, 2))
const RANKS = 4
of_name(n, level) = "n$(n)l$(level)"

function set_parameters(dir; parameters...)
    file = joinpath(dir, "system", "parameters")
    text = read(file, String)
    for (key, value) in parameters
        entry = Regex("^$key +[^;]*;", "m")
        occursin(entry, text) || throw(ArgumentError("no entry $key in parameters"))
        text = replace(text, entry => "$key $value;")
    end
    write(file, text)
end

"Copy the case and mesh it with 4 processes. The wall times of the three programs include their start."
function mesh_openfoam(n, level)
    dir = joinpath(WORKDIR, of_name(n, level))
    rm(dir; recursive = true, force = true)
    cp(CASE, dir)
    set_parameters(dir; width = WIDTH, xEnd = WIDTH + 1, nx = (WIDTH + 2) * n, ny = WIDTH * n, level, ranks = RANKS)
    open(joinpath(dir, "system", "spheres"), "w") do io
        for (k, c) in enumerate(CENTERS)
            println(io, "s$k { type searchableSphere; centre ($(c[1]) $(c[2]) $(c[3])); radius 0.5; }")
        end
    end
    seconds = map(("blockMesh", "decomposePar", "mpirun -np $RANKS snappyHexMesh -parallel -overwrite")) do command
        @elapsed run(shell(dir, "$command > log.$(split(command)[end >= 4 ? 4 : 1]) 2>&1"))
    end
    run(shell(dir, "mpirun -np $RANKS checkMesh -parallel > log.checkMesh 2>&1"))
    log = read(joinpath(dir, "log.checkMesh"), String)
    number(r) = parse(Float64, match(r, log)[1])
    return (; dir, cells = Int(number(r"cells: +(\d+)")), mesh_s = sum(seconds), snappy_s = seconds[3],
            fluid_volume = number(r"Total volume = ([\d.]*\d)"), mesh_ok = occursin("Mesh OK", log),
            max_nonorthogonality = number(r"non-orthogonality Max: ([\d.e+-]+)"),
            max_skewness = number(r"Max skewness = ([\d.e+-]*\d)"))
end

"""
Run `simpleFoam` for a fixed number of iterations. The wall time runs from the message "Starting time loop" to the
last line of the last iteration, by the clock of this process. Also returns the pressure drop after every iteration, in units of `ν U / D`.
"""
function solve_openfoam(dir, iterations)
    set_parameters(dir; iterations)
    for i in 0:RANKS-1
        target = mkpath(joinpath(dir, "processor$i", "0"))
        for f in ("U", "p")
            cp(joinpath(dir, "0.orig", f), joinpath(target, f); force = true)
        end
    end
    applied = parse(Float64, match(r"value uniform (\S+);", read(joinpath(dir, "0.orig", "p"), String))[1])
    t0, t1, drops = UInt64(0), UInt64(0), Float64[]
    open(shell(dir, "mpirun -np $RANKS simpleFoam -parallel 2>&1")) do io
        for line in eachline(io)
            if startswith(line, "Starting time loop")
                t0 = time_ns()
            elseif startswith(line, "ExecutionTime")
                t1 = time_ns()
            elseif (m = match(r"sum\(inlet\) of phi = (\S+)", line)) !== nothing
                push!(drops, applied * WIDTH^2 / -parse(Float64, m[1]))
            end
        end
    end
    length(drops) == iterations || error("simpleFoam stopped after $(length(drops)) of $iterations iterations")
    return (; wall_s = (t1 - t0) / 1e9, drops)
end

"The first entry from which on all values are within `TOL` of the last one"
settled(drops) = something(findlast(p -> abs(p / drops[end] - 1) > TOL, drops), 0) + 1

# ## LBM

const LBM_CASES = SMOKE ? ((8, true, 1 / 6), (8, false, 1 / 6)) :
                  (((N, true, 1 / 6) for N in (8, 12, 16, 24, 32))..., ((N, false, 1 / 6) for N in (8, 12, 16, 24, 32))...,
                   ((N, true, 0.05) for N in (12, 16, 24))...)
# Added after the measurement (issue #225), run by the part `central`: `CentralInterpolation`, and one earlier case to compare the speed
# of the machine
const CENTRAL_CASES = SMOKE ? ((8, :central, 1 / 6),) :
                      (((N, :central, 1 / 6) for N in (8, 12, 16, 24, 32))..., (12, :central, 0.05), (16, true, 1 / 6))
wall_name(interpolated) = interpolated === :central ? "central" : interpolated ? "interpolated" : "halfway"
lbm_name(N, interpolated, ν) = "N$(N)-$(wall_name(interpolated))-nu$(round(ν; digits = 3))"

"Pressure drop every `check` steps on Metal in `Float32` (checked against the CPU in `Float64` by the timed runs)"
function lbm_history(N, interpolated, ν; steps = 3000, check = 50)
    sim, drop = porous_lbm(CENTERS, WIDTH, N; T = Float32, backend = Metal.MetalBackend(), interpolated, ν)
    drops = Float64[]
    for _ in 1:steps÷check
        step!(sim, check)
        push!(drops, drop())
    end
    return (; drops, check, steps = settled(drops) * check, nodes = length(issolid(sim)),
            fluid_volume = count(!, issolid(sim)) / N^3)
end

function time_lbm(N, interpolated, ν, steps; T, backend)
    GC.gc()
    setup_s = @elapsed begin
        sim, drop = porous_lbm(CENTERS, WIDTH, N; T, backend, interpolated, ν)
        KernelAbstractions.synchronize(backend)
    end
    wall_s = @elapsed begin
        step!(sim, steps)
        KernelAbstractions.synchronize(backend)
    end
    return (; setup_s, wall_s, drop = drop())
end

# ## Parts

todict(; kw...) = Dict{String,Any}(string(k) => v for (k, v) in kw)
settings() = todict(width = WIDTH, spheres = length(CENTERS), tolerance = TOL, ranks = RANKS, threads = Threads.nthreads(:default),
                    openfoam = strip(read(shell(CASE, "echo \$WM_PROJECT_VERSION"), String)), smoke = SMOKE)

function save(kind, rows, env)
    path = SMOKE ? joinpath(WORKDIR, "$kind.json") : default_result_path("porous-$kind")
    write_results(path, "porous-$kind", env, rows; settings = settings())
    println("written: ", SMOKE ? path : basename(path))
    return rows
end

function history_openfoam(n, level; iterations = 100)
    m = mesh_openfoam(n, level)
    s = solve_openfoam(m.dir, iterations)
    abs(s.drops[end] / s.drops[end-10] - 1) < 1e-3 || error("$(of_name(n, level)) did not converge")
    row = todict(; code = "OpenFOAM", name = of_name(n, level), n, level, cells = m.cells, mesh_s = m.mesh_s, m.fluid_volume,
                 m.mesh_ok, m.max_nonorthogonality, m.max_skewness, converged = s.drops[end], iterations = settled(s.drops),
                 drift = s.drops[end] / s.drops[end-10] - 1, s.drops)
    @printf("%-28s %8d cells   converged %8.2f  drift %.0e  settled after %d iterations  volume %.3f\n", row["name"], m.cells,
            s.drops[end], row["drift"], row["iterations"], m.fluid_volume)
    flush(stdout)
    return row
end

function history_lbm(N, interpolated, ν; kwargs...)
    h = lbm_history(N, interpolated, ν; kwargs...)
    row = todict(; code = "LBM", name = lbm_name(N, interpolated, ν), N, interpolated, nu = ν, h.nodes, h.fluid_volume,
                 converged = h.drops[end], h.steps, drift = h.drops[end] / h.drops[end-4] - 1, h.drops, h.check)
    @printf("%-28s %8d nodes   converged %8.2f  drift %.0e  settled after %d steps  volume %.3f\n", row["name"], h.nodes,
            h.drops[end], row["drift"], h.steps, h.fluid_volume)
    flush(stdout)
    return row
end

function history()
    env = environment()
    return save("history", [[history_openfoam(c...) for c in OF_CASES]; [history_lbm(c...) for c in LBM_CASES]], env)
end

function reference()
    env = environment()
    lbm = [history_lbm(N, i, ν; steps = 3000) for N in (48, 64) for (i, ν) in ((true, 1 / 6), (false, 1 / 6), (true, 0.05))]
    save("reference", [lbm; history_openfoam(10, 3)], env)
end

function central()
    env = environment()
    cases = [CENTRAL_CASES...; SMOKE ? [] : [(48, :central, 1 / 6)]]
    old = save("central-history", [history_lbm(c...) for c in cases], env)
    return compare(old; of_cases = (), lbm_cases = CENTRAL_CASES, kind = "central-compare")
end

"Cases that take minutes are timed in the first round only"
is_long(name) = name in (of_name(16, 2), lbm_name(32, true, 1 / 6), lbm_name(32, false, 1 / 6), lbm_name(32, :central, 1 / 6))

function compare(old; of_cases = OF_CASES, lbm_cases = LBM_CASES, kind = "compare", rounds = SMOKE ? 1 : parse(Int, get(ENV, "OF_ROUNDS", "3")))
    env, rows = environment(), Dict{String,Any}[]
    count_of(name, key) = only(r for r in old if r["name"] == name)[key]
    backends = ((Float64, CPU()), (Float32, Metal.MetalBackend()))
    for (T, backend) in backends, interpolated in (true, false, :central)          # compile
        time_lbm(8, interpolated, 1 / 6, 100; T, backend)
    end
    for round in 1:rounds, k in 1:max(length(of_cases), length(lbm_cases))
        if k <= length(of_cases) && (round == 1 || !is_long(of_name(of_cases[k]...)))
            name = of_name(of_cases[k]...)
            m = mesh_openfoam(of_cases[k]...)
            s = solve_openfoam(m.dir, count_of(name, "iterations"))
            push!(rows, todict(; code = "OpenFOAM", name, round, m.cells, prepare_s = m.mesh_s, m.snappy_s, s.wall_s, drop = s.drops[end]))
        end
        if k <= length(lbm_cases) && (round == 1 || !is_long(lbm_name(lbm_cases[k]...)))
            name = lbm_name(lbm_cases[k]...)
            for (T, backend) in backends
                t = time_lbm(lbm_cases[k]..., count_of(name, "steps"); T, backend)
                push!(rows, todict(; code = "LBM", name, round, type = string(T), backend = string(nameof(typeof(backend))),
                                   prepare_s = t.setup_s, t.wall_s, t.drop))
            end
        end
        for r in rows
            haskey(r, "shown") && continue
            r["shown"] = true
            @printf("round %d  %-28s %-8s prepare %7.2f s  run %7.2f s  drop %8.2f\n", r["round"], r["name"],
                    get(r, "type", "4 ranks"), r["prepare_s"], r["wall_s"], r["drop"])
        end
        flush(stdout)
    end
    foreach(r -> delete!(r, "shown"), rows)
    return save(kind, rows, env)
end

if abspath(PROGRAM_FILE) == @__FILE__
    parts = split(get(ENV, "OF_PARTS", "history,compare"), ",")
    println("work directory: ", WORKDIR)
    old = "history" in parts ? history() : nothing
    "reference" in parts && reference()
    "central" in parts && central()
    if "compare" in parts
        old === nothing && (old = JSON.parsefile(ENV["OF_HISTORY"])["results"])
        compare(old)
    end
end
