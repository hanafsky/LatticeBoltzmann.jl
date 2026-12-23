# The measuring loop shared by `waterlily_case.jl` and `lbm_case.jl` (issue #115). Each code runs in its own process and
# environment; `run_waterlily.jl` sends one JSON command per line and reads one JSON answer per line that starts with "@@".
# A process waits without load between commands, so the two codes can alternate while their states stay in memory.
#
# A case file defines, for its own state `c`:
#     create(case::Dict)     the state at t = 0
#     advance!(c, Δt)        time steps until at least Δt more convective times D/U have passed; returns when they are done
#     now(c), nsteps(c)      time [D/U] and number of steps so far
#     coefficients(c)        (C_D, C_L)
#     details(c)             further numbers for the record

using JSON

"CPU time of this process [s]; over the wall time it is the number of cores in use."
cpu_seconds() = ccall(:clock, Culong, ()) / 1e6

"Run to `t_end` and record C_D and C_L every `sample` D/U."
function record!(c; t_end, sample)
    t, cd, cl = Float64[], Float64[], Float64[]
    while now(c) < t_end
        advance!(c, sample)
        f = coefficients(c)
        push!(t, now(c)); push!(cd, f[1]); push!(cl, f[2])
    end
    return Dict("t" => t, "cd" => cd, "cl" => cl, "steps" => nsteps(c), "details" => details(c))
end

"""
Run from the start until the means of C_D over two consecutive windows of `window` D/U agree within `tolerance`
(relative); C_D is sampled every `sample` D/U. The wall time includes these samples and excludes the set-up.
"""
function steady!(c; window, sample, tolerance, t_max)
    cd, n = Float64[], round(Int, window / sample)
    mean(v) = sum(v) / length(v)
    wall, cpu, reached = time_ns(), cpu_seconds(), false
    while now(c) < t_max
        advance!(c, sample)
        push!(cd, coefficients(c)[1])
        length(cd) >= 2n && abs(mean(cd[end-n+1:end]) / mean(cd[end-2n+1:end-n]) - 1) < tolerance && (reached = true; break)
    end
    s = (time_ns() - wall) / 1e9
    last = cd[max(1, end - n + 1):end]
    return Dict("cd" => mean(last), "cd_min" => minimum(last), "cd_max" => maximum(last), "t" => now(c), "reached" => reached,
                "steps" => nsteps(c), "wall_s" => s, "cores" => (cpu_seconds() - cpu) / s, "details" => details(c))
end

"Wall time of `span` D/U without force evaluation, continued from the present state."
function timed!(c; span)
    advance!(c, 0.1)
    t, n, wall, cpu = now(c), nsteps(c), time_ns(), cpu_seconds()
    advance!(c, span)
    s = (time_ns() - wall) / 1e9
    return Dict("wall_s" => s, "span" => now(c) - t, "steps" => nsteps(c) - n, "cores" => (cpu_seconds() - cpu) / s)
end

function serve()
    states = Dict{String,Any}()
    for line in eachline(stdin)
        q = JSON.parse(line)
        answer = try
            if q["cmd"] == "record"
                c = states[q["id"]] = create(q["case"])
                record!(c; t_end = q["t_end"], sample = q["sample"])
            elseif q["cmd"] == "timed"
                timed!(states[q["id"]]; span = q["span"])
            elseif q["cmd"] == "steady"
                advance!(create(q["case"]), 1)      # compiles
                steady!(create(q["case"]); window = q["window"], sample = q["sample"], tolerance = q["tolerance"], t_max = q["t_max"])
            end
        catch e
            Dict("error" => sprint(showerror, e)[1:min(end, 500)])
        end
        println("@@", JSON.json(answer)); flush(stdout)
    end
end
