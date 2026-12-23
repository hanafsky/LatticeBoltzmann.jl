# Mesh-converged reference values with OpenFOAM for a cylinder in a uniform stream (issue #115), in the
# finite box that LatticeBoltzmann.jl and WaterLily.jl compute.
#
# Problem (D = U = 1, ν = 1/Re, 2D): box 16 x 8, cylinder centre 4 behind the inlet at mid height; uniform
# velocity (1, 0) at the inlet, periodic sides, p = 0 and zero normal gradient of the velocity at the outlet.
# Re = 20 is steady (`re20/`, simpleFoam), Re = 100 sheds vortices (`re100/`, pimpleFoam); both take
# the mesh, the boundary conditions and the schemes from `common/`. C_D and C_L are the total force on the
# cylinder (pressure and viscous) over 0.5 U² D.
#
# The two codes do not have the same inlet. LatticeBoltzmann.jl gives both velocity components, (1, 0). WaterLily gives
# the normal component only and has a zero normal gradient of the tangential one (`BC!`). With the inlet 4 D from the
# cylinder this changes C_D at Re = 20 by 3 %, so each code has its own reference: the parts `re20` and `re100` for
# LatticeBoltzmann.jl, `re20-slip` and `re100-slip` (`inletU = fixedNormalSlip`) for WaterLily.
#
# Usage, from the repository root (`OPENFOAM`, `OF_WORKDIR` and `OF_INSTALLED_AS` as in
# `benchmark/openfoam/run_cylinder.jl`, whose functions run the solvers):
#
#     julia --project=scripts benchmark/waterlily/openfoam_reference/run_reference.jl
#
# `OF_PARTS` is a comma-separated subset of `re20,re100,re100-ring,re20-slip,re100-slip` (default: all). Every part writes its own result
# file, again after each run, so that an interrupted session keeps what is done. `re100-ring` was added after the
# results of `re100`, whose forces do not converge at a clean second order: a second family of meshes.

include(joinpath(@__DIR__, "..", "..", "openfoam", "run_cylinder2d2.jl"))

# ## Cases

"""
    build_case(reynolds, name; from = nothing, perturb = false, parameters...)

Assemble `common/` and `re20/` or `re100/` in a new directory, set the given entries of
`system/parameters`, and build and check the mesh. The initial velocity is uniform, or uniform plus a spot of
cross flow with `perturb`, or the last state of the case in the directory `from` (`mapFields`).
"""
function build_case(reynolds, name; from = nothing, perturb = false, parameters...)
    dir = joinpath(WORKDIR, "re$reynolds-$name")
    ispath(dir) && error("the case $name exists already")
    for layer in ("common", "re$reynolds"), (root, _, files) in walkdir(joinpath(@__DIR__, layer)), file in files
        target = joinpath(dir, relpath(root, joinpath(@__DIR__, layer)))
        cp(joinpath(root, file), joinpath(mkpath(target), file))
    end
    cp(joinpath(dir, "0.orig"), joinpath(dir, "0"))
    set_parameters(dir; parameters...)
    run(shell(dir, "blockMesh > log.blockMesh && checkMesh > log.checkMesh"))
    perturb && run(shell(dir, "setExprFields > log.setExprFields"))
    if from !== nothing
        run(shell(from, "reconstructPar -latestTime > log.reconstructPar"))
        run(shell(dir, "mapFields '$from' -consistent -sourceTime latestTime > log.mapFields"))
    end
    log = read(joinpath(dir, "log.checkMesh"), String)
    number(r) = parse(Float64, match(r, log)[1])
    return (; dir, cells = Int(number(r"cells: +(\d+)")), mesh_ok = occursin("Mesh OK", log),
            max_nonorthogonality = number(r"non-orthogonality Max: ([\d.e+-]+)"),
            max_skewness = number(r"Max skewness = ([\d.e+-]+)"),
            max_aspect_ratio = number(r"Max aspect ratio = ([\d.e+-]+)"))
end

changed(parameters) = Dict(string(k) => string(v) for (k, v) in pairs(parameters))
mesh_record(case) = string_dict(Base.structdiff(case, (dir = 0,)))

# ## Evaluation of the periodic state

const EVALUATED = 5         # shedding periods at the end of a run

"Integral over [a, b] of the samples `x(t)`, linear between them."
function integral(t, x, a, b)
    at(s) = (i = clamp(searchsortedlast(t, s), 1, length(t) - 1); x[i] + (x[i+1] - x[i]) * (s - t[i]) / (t[i+1] - t[i]))
    inner = findall(s -> a < s < b, t)
    ts, xs = [a; t[inner]; b], [at(a); x[inner]; at(b)]
    return sum((xs[i] + xs[i+1]) / 2 * (ts[i+1] - ts[i]) for i in 1:length(ts)-1)
end

"""
    shedding_periods(t, cd, cl)

One entry per shedding period, from one upward zero crossing of C_L to the next (linear interpolation; a
crossing less than 2.5 D/U after the last one is skipped): mean, largest and smallest C_D, mean C_L, largest and
smallest C_L, their half difference `cl_amplitude`, and St. Extrema are those of the parabola through three samples.
"""
function shedding_periods(t, cd, cl)
    up = Float64[]
    for i in 1:length(t)-1
        cl[i] < 0 <= cl[i+1] || continue
        s = t[i] - cl[i] * (t[i+1] - t[i]) / (cl[i+1] - cl[i])
        (isempty(up) || s - up[end] > 2.5) && push!(up, s)
    end
    peak((tm, x), a, b) = maximum(x[a .<= tm .<= b]; init = -Inf)
    peaks = map(x -> local_maxima(t, x), (cd, -cd, cl, -cl))
    return map(zip(up, up[2:end])) do (a, b)
        dmax, dmin, lmax, lmin = (1, -1, 1, -1) .* map(p -> peak(p, a, b), peaks)
        (; start = a, period = b - a, cd_mean = integral(t, cd, a, b) / (b - a), cd_max = dmax, cd_min = dmin,
         cl_mean = integral(t, cl, a, b) / (b - a), cl_max = lmax, cl_min = lmin, cl_amplitude = (lmax - lmin) / 2,
         st = 1 / (b - a))
    end
end

const QUANTITIES = (:cd_mean, :cd_max, :cd_min, :cl_amplitude, :st)

"""
Means over the last `EVALUATED` periods, their spread (largest minus smallest, relative) and the relative change
from the `EVALUATED` periods before them, which shows a slow drift.
"""
function periodic_state(t, cd, cl)
    periods = shedding_periods(t, cd, cl)
    length(periods) >= 2EVALUATED || error("only $(length(periods)) shedding periods")
    last, before = periods[end-EVALUATED+1:end], periods[end-2EVALUATED+1:end-EVALUATED]
    mean(c, q) = sum(getproperty.(c, q)) / EVALUATED
    row = Dict{String,Any}(string(q) => mean(last, q) for q in (QUANTITIES..., :cl_mean, :cl_max, :cl_min))
    row["spread"] = Dict(string(q) => (maximum(getproperty.(last, q)) - minimum(getproperty.(last, q))) / mean(last, q)
                         for q in QUANTITIES)
    row["drift"] = Dict(string(q) => mean(last, q) / mean(before, q) - 1 for q in QUANTITIES)
    row["periods"] = length(periods)
    row["history"] = Dict(string(q) => getproperty.(periods, q) for q in (:start, QUANTITIES...))
    return row
end

# ## Extrapolation

"""
    observed_order(f, r)

Order p of three values on meshes refined by the factor `r`, coarse to fine; `NaN` if they do not converge
monotonically.
"""
function observed_order(f, r)
    q = (f[1] - f[2]) / (f[2] - f[3])
    return q > 1 ? log(q) / log(r) : NaN
end

richardson(coarse, fine, r, p) = fine + (fine - coarse) / (r^p - 1)

"""
    extrapolate(values, r)

Limit of `values` (coarse to fine, each mesh finer by the factor `r`), at the second order of the schemes from the
two finest meshes. Its uncertainty is the largest distance to: the same limit without the finest mesh, and the limit
with the observed order of the last three meshes, if there is one between 1 and 3 (otherwise the finest value).
"""
function extrapolate(values, r)
    orders = [observed_order(values[i:i+2], r) for i in 1:length(values)-2]
    limits = [richardson(values[i], values[i+1], r, 2) for i in 1:length(values)-1]
    fitted = 1 <= orders[end] <= 3 ? richardson(values[end-1], values[end], r, orders[end]) : values[end]
    return Dict{String,Any}("values" => values, "orders" => orders, "limits_second_order" => limits,
                            "limit" => limits[end], "limit_observed_order" => fitted,
                            "uncertainty" => max(abs(limits[end] - limits[end-1]), abs(limits[end] - fitted)))
end

function print_extrapolation(name, e)
    @printf("%-13s %s | order %s | limits %s | %.6f +- %.6f (%.3f %%)\n", name,
            join((@sprintf("%.6f", v) for v in e["values"]), " "), join((@sprintf("%.2f", v) for v in e["orders"]), " "),
            join((@sprintf("%.6f", v) for v in e["limits_second_order"]), " "), e["limit"], e["uncertainty"],
            100e["uncertainty"] / abs(e["limit"]))
end

case_files(reynolds) = Dict(relpath(joinpath(root, f), @__DIR__) => read(joinpath(root, f), String)
                            for d in ("common", "re$reynolds") for (root, _, files) in walkdir(joinpath(@__DIR__, d)) for f in files)

settings(reynolds; kwargs...) = Dict{String,Any}(
    "case" => "cylinder in a uniform stream, box 16 D x 8 D, periodic sides", "reynolds" => reynolds,
    "units" => "D = U = 1", "case_files" => case_files(reynolds), (string(k) => v for (k, v) in kwargs)...)

# ## Re = 20

const RE20_LEVELS = (16, 32, 64, 128)

"One converged steady run. `drift` is the largest relative change of C_D in the last 200 iterations."
function re20_run(group, n; iterations = 2000, parameters...)
    case = build_case(20, "$group-n$n"; n, parameters...)
    s = solve(case.dir, 4; iterations, forces = true)
    drift = maximum(abs, s.cd[end-199:end] .- s.cd[end]) / s.cd[end]
    @printf("Re 20 %-12s n = %3d, %6d cells, mesh %s: C_D %.7f, C_L %.1e, drift %.1e, %.0f s\n", group, n, case.cells,
            case.mesh_ok ? "ok" : "NOT OK", s.cd[end], s.cl[end], drift, s.wall_s)
    flush(stdout)
    return merge(mesh_record(case), Dict{String,Any}("group" => group, "n" => n, "iterations" => iterations, "cd" => s.cd[end],
                                                     "cl" => s.cl[end], "drift" => drift, "changed" => changed(parameters)))
end

function re20()
    env, file, rows = openfoam_environment(), default_result_path("waterlily-reference"; tag = "openfoam-re20"), Dict{String,Any}[]
    summary = Dict{String,Any}()
    save() = write_results(file, "openfoam-reference-re20", env, rows; settings = settings(20; levels = RE20_LEVELS, summary))
    add(args...; kwargs...) = (push!(rows, re20_run(args...; kwargs...)); save())
    limit(group, r) = extrapolate([row["cd"] for row in rows if row["group"] == group], r)
    ## a second family of meshes: uniform cells from the cylinder to the square, so twice as wide at the wall
    families = (("levels", RE20_LEVELS, (;)), ("uniform-ring", (32, 64, 128), (gr = 1,)),
                ("wall-pressure", (32, 64, 128), (wallP = "fixedFluxExtrapolatedPressure",)))
    for (group, levels, parameters) in families
        foreach(n -> add(group, n; parameters...), levels)
        summary[group] = limit(group, 2)
        print_extrapolation(group, summary[group])
    end
    add("box24", 128; length = 24)
    add("box32", 128; length = 32)
    ## no condition on p, only on the mass flux, as in the outflow of a projection method
    add("outlet-dp0", 128; outletP = "zeroGradient")
    ## towards an unbounded stream, where the literature has C_D = 2.0 to 2.05
    foreach(margin -> add("unbounded-$margin", 16; iterations = 5000, margin, length = 3margin), (8, 16, 32))
end

# ## Re = 100

# Meshes and time steps, both finer by 1.5 from level to level
const RE100_LEVELS = ((32, 0.0135), (48, 0.009), (72, 0.006), (108, 0.004))

"""
One run over the time `t_end`, evaluated over its last periods. `from` is the directory of the run whose last
state it starts from; without it, it starts from the uniform velocity with the spot of cross flow.
"""
function re100_run(group, n, deltaT; t_end, from = nothing, perturb = from === nothing, parameters...)
    name = "$group-n$n-dt$deltaT"
    case = build_case(100, name; from, perturb, n, deltaT, parameters...)
    m = march(case.dir, 4; steps = round(Int, t_end / deltaT), forces = true)
    row = merge(mesh_record(case), periodic_state(m.t, m.cd, m.cl),
                Dict{String,Any}("group" => group, "n" => n, "deltaT" => deltaT, "t_end" => t_end, "courant_max" => m.courant_max,
                                 "start" => from !== nothing ? "mapped" : perturb ? "uniform with cross-flow spot" : "uniform",
                                 "changed" => changed(parameters)))
    @printf("Re 100 %-12s n = %3d, dt = %.5f, %6d cells, mesh %s, Co %.2f, %.0f s\n", group, n, deltaT, case.cells,
            case.mesh_ok ? "ok" : "NOT OK", m.courant_max, m.wall_s)
    for q in string.(QUANTITIES)
        @printf("    %-12s %.6f  spread %.1e  drift %+.1e\n", q, row[q], row["spread"][q], row["drift"][q])
    end
    @printf("    cl_mean %.1e, %d periods\n", row["cl_mean"], row["periods"])
    flush(stdout)
    return case.dir, row
end

const FROM_START, FROM_STATE = 220, 90         # simulated times [D/U]

function re100()
    env, file, rows = openfoam_environment(), default_result_path("waterlily-reference"; tag = "openfoam-re100"), Dict{String,Any}[]
    summary = Dict{String,Any}()
    save() = write_results(file, "openfoam-reference-re100", env, rows; settings = settings(100; levels = RE100_LEVELS, summary))
    function add(args...; kwargs...)
        dir, row = re100_run(args...; kwargs...)
        push!(rows, row)
        save()
        return dir
    end
    (a, b, c, d) = RE100_LEVELS
    coarse = add("levels", a...; t_end = FROM_START)
    middle = add("levels", b...; t_end = FROM_STATE, from = coarse)
    n, dt = b
    add("time-step", n, 2dt; t_end = FROM_STATE, from = middle)
    add("time-step", n, dt / 2; t_end = FROM_STATE, from = middle)
    add("iterations", n, dt; t_end = FROM_STATE, from = middle, nOuter = 6, pTol = 1e-8, uTol = 1e-9)
    add("wall-pressure", n, dt; t_end = FROM_STATE, from = middle, wallP = "fixedFluxExtrapolatedPressure")
    add("advective-p0", n, dt; t_end = FROM_STATE, from = middle, outletU = "advective")
    ## no condition on p; not together with `advective`, for which OpenFOAM cannot balance the mass flux
    add("outlet-dp0", n, dt; t_end = FROM_STATE, from = middle, outletP = "zeroGradient")
    add("box24", n, dt; t_end = FROM_START, length = 24)
    add("box32", n, dt; t_end = FROM_START, length = 32)
    add("from-start", n, dt; t_end = FROM_START)        # the same state without mapFields
    fine = add("levels", c...; t_end = FROM_STATE, from = middle)
    add("levels", d...; t_end = FROM_STATE, from = fine)
    ## towards an unbounded stream, where the literature has a mean C_D = 1.33 to 1.35 and St = 0.164 to 0.166
    add("unbounded-16", a...; t_end = FROM_START, margin = 16, length = 48)
    for q in string.(QUANTITIES)
        summary[q] = extrapolate([row[q] for row in rows if row["group"] == "levels"], 1.5)
        print_extrapolation(q, summary[q])
    end
    save()
end

"""
The three coarser levels of Re = 100 on a second family of meshes: `gr = 2` instead of 4, so that the cells at the
cylinder are about 1.5 times as thick and those next to the square thinner. Its limit should be the same.
"""
function re100_ring()
    env, file, rows = openfoam_environment(), default_result_path("waterlily-reference"; tag = "openfoam-re100-ring"), Dict{String,Any}[]
    summary, levels, from = Dict{String,Any}(), RE100_LEVELS[1:3], nothing
    save() = write_results(file, "openfoam-reference-re100-ring", env, rows; settings = settings(100; levels, summary))
    for (n, dt) in levels
        from, row = re100_run("ring", n, dt; t_end = from === nothing ? FROM_START : FROM_STATE, from, gr = 2)
        push!(rows, row)
        save()
    end
    for q in string.(QUANTITIES)
        summary[q] = extrapolate([row[q] for row in rows], 1.5)
        print_extrapolation(q, summary[q])
    end
    save()
end

# ## The inlet of WaterLily

const SLIP = (inletU = "fixedNormalSlip",)

"Re = 20 with the inlet of WaterLily: the mesh levels of `re20`, and the finest with another wall pressure and a longer box."
function re20_slip()
    env, file, rows = openfoam_environment(), default_result_path("waterlily-reference"; tag = "openfoam-re20-slip"), Dict{String,Any}[]
    summary = Dict{String,Any}()
    save() = write_results(file, "openfoam-reference-re20-slip", env, rows; settings = settings(20; levels = RE20_LEVELS, summary))
    add(args...; kwargs...) = (push!(rows, re20_run(args...; SLIP..., kwargs...)); save())
    foreach(n -> add("slip", n), RE20_LEVELS)
    summary["slip"] = extrapolate([row["cd"] for row in rows], 2)
    print_extrapolation("slip", summary["slip"])
    add("slip-wall-p", 128; wallP = "fixedFluxExtrapolatedPressure")
    add("slip-box32", 128; length = 32)
end

"Re = 100 with the inlet of WaterLily, on the three coarser levels of `re100`."
function re100_slip()
    env, file, rows = openfoam_environment(), default_result_path("waterlily-reference"; tag = "openfoam-re100-slip"), Dict{String,Any}[]
    summary, levels, from = Dict{String,Any}(), RE100_LEVELS[1:3], nothing
    save() = write_results(file, "openfoam-reference-re100-slip", env, rows; settings = settings(100; levels, summary))
    for (n, dt) in levels
        from, row = re100_run("slip", n, dt; t_end = from === nothing ? FROM_START : FROM_STATE, from, SLIP...)
        push!(rows, row)
        save()
    end
    for q in string.(QUANTITIES)
        summary[q] = extrapolate([row[q] for row in rows], 1.5)
        print_extrapolation(q, summary[q])
    end
    save()
end

if abspath(PROGRAM_FILE) == @__FILE__
    runners = Dict("re20" => re20, "re100" => re100, "re100-ring" => re100_ring, "re20-slip" => re20_slip, "re100-slip" => re100_slip)
    parts = split(get(ENV, "OF_PARTS", "re20,re100,re100-ring,re20-slip,re100-slip"), ',')
    all(in(keys(runners)), parts) || throw(ArgumentError("OF_PARTS must be a subset of $(join(sort!(collect(keys(runners))), ','))"))
    foreach(p -> runners[p](), parts)
end
