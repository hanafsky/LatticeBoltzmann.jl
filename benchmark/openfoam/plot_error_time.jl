# Error against wall time of OpenFOAM and LatticeBoltzmann.jl on Schäfer–Turek 2D-1 and 2D-2, drawn from
# the result files named below. Writes docs/src/assets/openfoam_error_time.svg.
#
#     julia --project=scripts benchmark/openfoam/plot_error_time.jl

using CairoMakie, JSON
CairoMakie.activate!(type = "svg")

const RESULTS = joinpath(@__DIR__, "..", "results")
results(file) = JSON.parsefile(joinpath(RESULTS, file))["results"]
median(x) = (s = sort(x); n = length(s); (s[(n+1)÷2] + s[n÷2+1]) / 2)

const FILES = (of1 = "cylinder2d1-openfoam-20261221-222515.json",
               lbm1 = ("cylinder2d1-lbm-20261221-222515.json", "cylinder2d1-lbm-B-N80-Metal-20261222-003614.json"),
               lbm1_cpu = "cylinder2d1-lbm-retime-20261223-025210.json",     # the CPU times after 0.6.0
               of2 = ("cylinder2d2-openfoam-20261222-031243.json", "cylinder2d2-openfoam-levels-20261222-063247.json"), lbm2 = "cylinder2d2-lbm-20261222-031243.json",
               lbm2_cpu = "cylinder2d2-lbm-retime-20261222-233450.json")   # the CPU times after 0.6.0

"Points (time, error in %, resolution) of one LBM series: the median time over the rounds, sorted by resolution."
function lbm_points(rows, series, T, backend, time, error)
    # in 2D-2 the N = 20 run of series A is also the first of series B
    keep = filter(r -> (r["series"] == series || series == "B" && r["N"] == 20 && haskey(r, "period_s") && r["series"] == "A") && r["T"] == T && r["backend"] == backend, rows)
    Ns = sort(unique(r["N"] for r in keep))
    return map(Ns) do N
        same = filter(r -> r["N"] == N, keep)
        (median(vcat((time(r) for r in same)...)), 100abs(same[1][error]), N)
    end
end

of1 = [(r["wall_median_s"], 100abs(r["cd_error"]), r["n"]) for r in results(FILES.of1)
       if r["processes"] == 4 && r["tol"] == (r["n"] == 128 ? 1e-5 : 1e-4)]
of2 = sort([(median(r["period_s_4p"]), 100r["error"], r["n"]) for r in reduce(vcat, results.(FILES.of2))])
rows1 = [filter(r -> r["backend"] != "CPU", reduce(vcat, results.(FILES.lbm1))); results(FILES.lbm1_cpu)]
rows2 = [filter(r -> !r["diverged"] && r["backend"] != "CPU", results(FILES.lbm2)); results(FILES.lbm2_cpu)]
panel1 = (s, T, b) -> lbm_points(rows1, s, T, b, r -> r["step_s"], "cd_error")
panel2 = (s, T, b) -> lbm_points(rows2, s, T, b, r -> r["period_s"], "error")

const INK, MUTED = colorant"#191919", colorant"#666666"
const BLUE, ORANGE, AQUA = colorant"#257de0", colorant"#f47230", colorant"#00b894"

fig = Figure(size = (820, 400), fontsize = 13, backgroundcolor = :white, textcolor = INK)
powers(v) = [x >= 0.01 && x < 1e4 ? string(x >= 1 ? round(Int, x) : x) : "10^$(round(Int, log10(x)))" for x in v]
ticks = 10.0 .^ (-3:4)
function panel(column, title, xlabel, ylabel, of, lbm)
    ax = Axis(fig[1, column]; title, xlabel, ylabel, xscale = log10, yscale = log10, titlealign = :left,
              xticks = (ticks, powers(ticks)), yticks = ([0.01, 0.1, 1, 10], ["0.01 %", "0.1 %", "1 %", "10 %"]),
              xgridcolor = (:black, 0.08), ygridcolor = (:black, 0.08), xlabelcolor = MUTED, ylabelcolor = MUTED,
              topspinevisible = false, rightspinevisible = false)
    curve(p, color, marker, linestyle) = scatterlines!(ax, first.(p), getindex.(p, 2); color, marker, linestyle, linewidth = 2,
                                                       markersize = 11, strokecolor = :white, strokewidth = 1)
    for (T, backend, color, marker) in (("Float64", "CPU", ORANGE, :rect), ("Float32", "MetalBackend", AQUA, :utriangle)),
        (series, linestyle) in (("A", :dash), ("B", :solid))
        curve(lbm(series, T, backend), color, marker, linestyle)
    end
    curve(of, BLUE, :circle, :solid)
    return ax
end
panel(1, "2D-1, steady (Re = 20)", "wall time to the steady state [s]", "error of C_D", of1, panel1)
panel(2, "2D-2, vortex shedding (Re = 100)", "wall time per shedding period [s]", "largest error of C_D, C_L, St", of2, panel2)
entry(color, marker) = [LineElement(; color, linewidth = 2), MarkerElement(; color, marker, markersize = 11)]
Legend(fig[2, 1:2], [entry(BLUE, :circle), entry(ORANGE, :rect), entry(AQUA, :utriangle),
                     LineElement(color = MUTED, linewidth = 2), LineElement(color = MUTED, linewidth = 2, linestyle = :dash)],
       ["OpenFOAM, 4 processes", "LBM, 4 CPU threads, Float64", "LBM, GPU (Metal), Float32", "LBM: speed ∝ 1/N", "LBM: fixed speed"];
       orientation = :horizontal, framevisible = false, nbanks = 2)
path = joinpath(@__DIR__, "..", "..", "docs", "src", "assets", "openfoam_error_time.svg")
save(path, fig)
haskey(ENV, "PNG") && save(ENV["PNG"], fig; px_per_unit = 2)
println("wrote ", basename(path))
