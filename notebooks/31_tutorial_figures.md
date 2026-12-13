# Figures and numbers for the docs tutorials (issue #108)

The tutorials in `docs/src/tutorials/` run only light examples while the docs are built.
The heavier runs they quote are done here, and the figures are written to
`docs/src/assets/tutorials/` as small hand-written SVG files (no plotting package).

1. The channel with a cylinder exported from build123d (`test/data/channel_cylinder`):
   a resolution study with halfway and interpolated bounce-back, the mid-plane speed,
   and the speed of the CPU and of the GPU.
2. Schäfer-Turek 2D-1 (steady, Re = 20): drag and lift coefficients against the
   resolution, the wall treatment and the inflow speed, and the speed field.
3. Schäfer-Turek 2D-2 (vortex shedding, Re = 100): the history of the coefficients,
   their maxima, the Strouhal number and a snapshot of the vorticity.
4. Drag on a simple cubic array of spheres (Stokes flow) against Zick & Homsy (1982).

The reference values and the state of their verification are listed in `docs/references.md`.
The GPU runs use Metal when it is available and fall back to the CPU otherwise.

The whole script takes about 40 minutes on an Apple M2 (4 threads + Metal).

````julia
using LatticeBoltzmann
using Metal
using Printf

# The root of the repository (the package is dev'd into the `scripts` environment)
repo() = pkgdir(LatticeBoltzmann)
figure_path(name) = joinpath(repo(), "docs", "src", "assets", "tutorials", name)
gpu_backend() = Metal.functional() ? MetalBackend() : CPU()
````

````
gpu_backend (generic function with 1 method)
````

## Writing SVG

A field is drawn cell by cell, but the values are quantized to a few dozen colours and
horizontal runs of the same colour are merged, with one `<path>` per colour. This keeps a
441 × 84 field at a few tens of kB. Every figure has an opaque white background so that it
stays readable in the dark themes of the docs.

````julia
const VIRIDIS = ((0.267, 0.005, 0.329), (0.283, 0.141, 0.458), (0.254, 0.265, 0.530),
                 (0.207, 0.372, 0.553), (0.164, 0.471, 0.558), (0.128, 0.567, 0.551),
                 (0.135, 0.659, 0.518), (0.267, 0.749, 0.441), (0.478, 0.821, 0.318),
                 (0.741, 0.873, 0.150), (0.993, 0.906, 0.144))
const BLUE_RED = ((0.020, 0.188, 0.380), (0.129, 0.400, 0.675), (0.263, 0.576, 0.765),
                  (0.573, 0.773, 0.871), (0.820, 0.898, 0.941), (0.969, 0.969, 0.969),
                  (0.992, 0.859, 0.780), (0.957, 0.647, 0.510), (0.839, 0.376, 0.302),
                  (0.698, 0.094, 0.169), (0.404, 0.000, 0.122))

function colour(stops, t)
    t = clamp(t, 0, 1) * (length(stops) - 1)
    k = min(floor(Int, t), length(stops) - 2)
    s = t - k
    a, b = stops[k+1], stops[k+2]
    rgb = ntuple(c -> round(Int, 255 * ((1 - s) * a[c] + s * b[c])), 3)
    return "#" * join(string(v; base = 16, pad = 2) for v in rgb)
end

"""
    field_svg(path, A, solid; vmin, vmax, stops, label, ticks, nlevels = 32, scale = 2)

Draw the 2D field `A[i, j]` (`j` upwards) with `solid` cells in grey, and a colour bar below.
`ticks` are the values labelled on the colour bar.
"""
function field_svg(path, A, solid; vmin, vmax, stops, label, ticks, nlevels = 32, scale = 2,
                   tickformat = v -> @sprintf("%.2g", v))
    nx, ny = size(A)
    W, H = nx * scale, ny * scale
    m = 10                                      # margin
    bar = 12                                    # height of the colour bar
    total = H + 2m + bar + 34
    level(v) = clamp(floor(Int, (v - vmin) / (vmax - vmin) * nlevels), 0, nlevels - 1)
    paths = [IOBuffer() for _ in 0:nlevels]     # the last one holds the solid cells
    for j in 1:ny
        row = ny - j                            # SVG rows go downwards
        i = 1
        while i <= nx
            k = solid[i, j] ? nlevels : level(A[i, j])
            i0 = i
            while i <= nx && (solid[i, j] ? nlevels : level(A[i, j])) == k
                i += 1
            end
            print(paths[k+1], "M", i0 - 1, " ", row, "h", i - i0, "v1h-", i - i0, "z")
        end
    end
    mid(k) = vmin + (k + 0.5) / nlevels * (vmax - vmin)
    open(path, "w") do io
        println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$(W + 2m)" height="$total" """,
                """viewBox="0 0 $(W + 2m) $total" font-family="sans-serif" font-size="12">""")
        println(io, """<rect width="100%" height="100%" fill="#fff"/>""")
        println(io, """<g transform="translate($m $m) scale($scale)" shape-rendering="crispEdges">""")
        for k in 0:nlevels
            d = String(take!(paths[k+1]))
            isempty(d) && continue
            fill = k == nlevels ? "#8a8a8a" : colour(stops, (mid(k) - vmin) / (vmax - vmin))
            println(io, """<path fill="$fill" d="$d"/>""")
        end
        println(io, "</g>")
        # colour bar
        bw = min(0.6W, 360)
        x0, y0 = m + (W - bw) / 2, H + 2m
        println(io, """<g shape-rendering="crispEdges">""")
        for k in 0:nlevels-1
            println(io, @sprintf("""<rect x="%.2f" y="%d" width="%.2f" height="%d" fill="%s"/>""",
                                 x0 + k * bw / nlevels, y0, bw / nlevels + 0.3, bar,
                                 colour(stops, (mid(k) - vmin) / (vmax - vmin))))
        end
        println(io, "</g>")
        for v in ticks
            x = x0 + (v - vmin) / (vmax - vmin) * bw
            println(io, @sprintf("""<line x1="%.1f" x2="%.1f" y1="%d" y2="%d" stroke="#000"/>""",
                                 x, x, y0 + bar, y0 + bar + 4))
            println(io, @sprintf("""<text x="%.1f" y="%d" text-anchor="middle">%s</text>""",
                                 x, y0 + bar + 16, tickformat(v)))
        end
        println(io, @sprintf("""<text x="%.1f" y="%d">%s</text>""", x0 + bw + 10, y0 + bar - 1, label))
        println(io, "</svg>")
    end
    return path
end
````

````
Main.var"##277".field_svg
````

Line plots: one or more panels stacked vertically with a shared horizontal axis.
A series is `(; x, y, colour, label)` with optional `marker = true` and `dash = true`.

````julia
function nice_ticks(lo, hi; n = 5)
    raw = (hi - lo) / n
    p = 10.0^floor(log10(raw))
    step = p * (raw / p < 1.5 ? 1 : raw / p < 3 ? 2 : raw / p < 7 ? 5 : 10)
    return collect(ceil(lo / step - 1e-9) * step:step:hi + 1e-9 * step)
end

fmt(v) = abs(v) < 1e-12 ? "0" : @sprintf("%g", round(v; sigdigits = 4))

function line_svg(path, panels; xlabel, xlim, xticks = nothing, xlog = false, width = 640,
                  panel_height = 190)
    ml, mr, mt, gap, mb = 70, 20, 14, 26, 46
    np = length(panels)
    H = mt + np * panel_height + (np - 1) * gap + mb
    tx(x) = xlog ? log10(x) : x
    X(x) = ml + (tx(x) - tx(xlim[1])) / (tx(xlim[2]) - tx(xlim[1])) * (width - ml - mr)
    xt = xticks === nothing ? [(v, fmt(v)) for v in nice_ticks(xlim...)] : xticks
    open(path, "w") do io
        println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$width" height="$H" """,
                """viewBox="0 0 $width $H" font-family="sans-serif" font-size="12">""")
        println(io, """<rect width="100%" height="100%" fill="#fff"/>""")
        for (p, panel) in enumerate(panels)
            top = mt + (p - 1) * (panel_height + gap)
            bottom = top + panel_height
            ylog = get(panel, :ylog, false)
            ty(y) = ylog ? log10(y) : y
            ylim = panel.ylim
            Y(y) = bottom - (ty(y) - ty(ylim[1])) / (ty(ylim[2]) - ty(ylim[1])) * panel_height
            yt = get(panel, :yticks, nothing)
            yt = yt === nothing ? [(v, fmt(v)) for v in nice_ticks(ylim...)] : yt
            # grid and ticks
            for (v, s) in yt
                y = Y(v)
                println(io, @sprintf("""<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" stroke="#e3e3e3"/>""",
                                     ml, width - mr, y, y))
                println(io, @sprintf("""<text x="%d" y="%.1f" text-anchor="end">%s</text>""",
                                     ml - 6, y + 4, s))
            end
            for (v, s) in xt
                x = X(v)
                println(io, @sprintf("""<line x1="%.1f" x2="%.1f" y1="%d" y2="%d" stroke="#e3e3e3"/>""",
                                     x, x, top, bottom))
                p == np && println(io, @sprintf("""<text x="%.1f" y="%d" text-anchor="middle">%s</text>""",
                                                x, bottom + 16, s))
            end
            println(io, """<rect x="$ml" y="$top" width="$(width - ml - mr)" height="$panel_height" """,
                    """fill="none" stroke="#000"/>""")
            println(io, @sprintf("""<text transform="translate(%d %.1f) rotate(-90)" text-anchor="middle">%s</text>""",
                                 16, (top + bottom) / 2, panel.ylabel))
            # reference lines: (value, label)
            for (v, s) in get(panel, :refs, ())
                y = Y(v)
                println(io, @sprintf("""<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" stroke="#555" stroke-dasharray="5 4"/>""",
                                     ml, width - mr, y, y))
                println(io, @sprintf("""<text x="%d" y="%.1f" text-anchor="end" fill="#555" stroke="#fff" stroke-width="3" paint-order="stroke">%s</text>""",
                                     width - mr - 4, y - 4, s))
            end
            # series
            for (k, s) in enumerate(panel.series)
                pts = join((@sprintf("%.1f,%.1f", X(x), Y(y)) for (x, y) in zip(s.x, s.y)), " ")
                dash = get(s, :dash, false) ? """ stroke-dasharray="6 4\"""" : ""
                println(io, """<polyline fill="none" stroke="$(s.colour)" stroke-width="1.6"$dash points="$pts"/>""")
                if get(s, :marker, false)
                    for (x, y) in zip(s.x, s.y)
                        println(io, @sprintf("""<circle cx="%.1f" cy="%.1f" r="3.5" fill="%s"/>""",
                                             X(x), Y(y), s.colour))
                    end
                end
                # legend
                ly = top + 16 + 16 * (k - 1)
                println(io, """<line x1="$(ml + 10)" x2="$(ml + 34)" y1="$ly" y2="$ly" stroke="$(s.colour)" stroke-width="2"$dash/>""")
                println(io, """<text x="$(ml + 40)" y="$(ly + 4)" stroke="#fff" stroke-width="3" paint-order="stroke">$(s.label)</text>""")
            end
        end
        println(io, @sprintf("""<text x="%.1f" y="%d" text-anchor="middle">%s</text>""",
                             (ml + width - mr) / 2, H - 8, xlabel))
        println(io, "</svg>")
    end
    return path
end
````

````
line_svg (generic function with 1 method)
````

## 1. The channel with a cylinder from build123d

Same set-up as the tutorial: Re = 20 based on the diameter of the cylinder and the inflow
speed ū = 0.04, a uniform inflow, a fixed density at the outflow, TRT. The drag coefficient
uses the diameter times the depth as the reference area. The channel is three-dimensional
with walls on all four sides, so the numbers are not comparable with the 2D benchmark.

````julia
const CAD_DIR = joinpath(repo(), "test", "data", "channel_cylinder")

function cad_channel(h; interpolated = true, flowthroughs = 4, T = Float32, backend = CPU(),
                     Re = 20, ū = 0.04, samples = 8)
    geom = read_geometry(CAD_DIR)
    grid = Grid(geom; spacing = h)
    solid = solid_mask(geom, grid)
    inlet, outlet = region_nodes(geom, grid, "inlet"), region_nodes(geom, grid, "outlet")
    D = 0.1 / h
    ν = ū * D / Re
    walls = interpolated ? (; shape = geom, grid) : (; solid)
    sim = Simulation(D3Q19(), size(grid); collision = TRT(ν = ν), T, backend, walls...,
                     velocity = (I...) -> (ū, 0, 0),
                     velocity_bc = (I...) -> inlet[I...] ? (ū, 0, 0) : nothing,
                     density_bc = (I...) -> outlet[I...] ? 1 : nothing)
    body = map(CartesianIndices(solid)) do I
        x = LatticeBoltzmann.position(grid, I)
        solid[I] && hypot(x[1] - 0.2, x[2] - 0.2) < 0.08 && 0 < x[3] < 0.2
    end
    depth = 0.2 / h
    nsteps = round(Int, flowthroughs * size(grid, 1) / ū)
    history = Float64[]
    for _ in 1:samples
        step!(sim, nsteps ÷ samples)
        push!(history, 2 * wall_force(sim, body)[1] / (ū^2 * D * depth))
    end
    change = length(history) > 1 ? abs(history[end] - history[end-1]) : NaN
    return (; sim, grid, geom, h, D, ν, cd = history[end], change, nsteps = sim.nsteps)
end

function cad_study(; backend = gpu_backend())
    println("Channel with a cylinder (CAD), Re = 20, ū = 0.04, TRT, Float32")
    results = Dict{Any,Any}()
    for h in (0.02, 0.01, 0.005), interpolated in (false, true)
        t = @elapsed r = cad_channel(h; interpolated, backend)
        results[(h, interpolated)] = r
        @printf("h = %.3f  %-12s  grid %-14s  D = %4.1f  τ = %.3f  C_D = %.4f  (last change %.1e, %d steps, %.0f s)\n",
                h, interpolated ? "interpolated" : "halfway", string(size(r.grid)), r.D, 3r.ν + 0.5,
                r.cd, r.change, r.nsteps, t)
    end
    return results
end
````

````
cad_study (generic function with 1 method)
````

Mid-plane speed of the run with h = 0.01. Nodes `k` and `k + 1` straddle z = 0.1.

````julia
function cad_midplane_figure(r)
    u = velocity(r.sim)
    solid = issolid(r.sim)
    nz = size(solid, 3)
    k = nz ÷ 2
    speed = [sqrt(sum(abs2, (u[i, j, k, :] .+ u[i, j, k+1, :]) ./ 2)) / 0.04
             for i in axes(u, 1), j in axes(u, 2)]
    mask = solid[:, :, k] .| solid[:, :, k+1]
    vmax = ceil(maximum(speed[.!mask]) / 0.4) * 0.4
    field_svg(figure_path("cad_midplane_speed.svg"), speed, mask; vmin = 0, vmax,
              stops = VIRIDIS, label = "|u| / ū", ticks = 0:0.4:vmax, scale = 3,
              tickformat = v -> @sprintf("%.1f", v))
end
````

````
cad_midplane_figure (generic function with 1 method)
````

Speed of the CPU and of the GPU for the same set-up (MLUPS, million lattice updates per second).

````julia
function mlups(h, backend; nsteps = 1000)
    r = cad_channel(h; backend, flowthroughs = 0.01, samples = 1)   # compile and warm up
    sim = r.sim
    t = @elapsed begin
        step!(sim, nsteps)
        backend isa CPU || velocity(sim)        # wait for the GPU
    end
    return prod(size(sim)) * nsteps / t / 1e6
end
````

````
mlups (generic function with 1 method)
````

## 2. Schäfer-Turek 2D-1

Channel 2.2 × 0.41, cylinder of diameter 0.1 at (0.2, 0.2), parabolic inflow with mean
speed Ū, Re = Ū D / ν = 20, coefficients C = 2F / (ρ Ū² D). The node (i, j) is centred at
(i - 1, j - 1.5) in lattice units: the inflow nodes lie on x = 0 and the walls on y = 0 and
y = H. Same function as `07_cylinder_drag.jl`.

````julia
function schaefer_turek(N; interpolated = true, T = Float64, backend = CPU(), umax = 0.06,
                        flowthroughs = 20, samples = 20)
    N % 10 == 0 || throw(ArgumentError("N must be a multiple of 10"))
    D = N
    H = 41 * (N ÷ 10)
    nx, ny = 22N + 1, H + 2
    ū = 2umax / 3
    ν = ū * D / 20
    grid = Grid((nx, ny); origin = (-0.5, -1.0))
    shape = Sphere((2.0N, 2.0N), N / 2)
    wall(i, j) = j == 1 || j == ny
    inflow(i, j) = i == 1 && !wall(i, j) ? (4umax * (j - 1.5) * (H - (j - 1.5)) / H^2, 0.0) : nothing
    outflow(i, j) = i == nx && !wall(i, j) ? 1.0 : nothing
    sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = ν), T, backend, grid, shape, interpolated,
                     solid = wall, velocity_bc = inflow, density_bc = outflow)
    body = [i in 1.4N:2.6N+2 && j in 1.4N:2.6N+2 for i in 1:nx, j in 1:ny] .& issolid(sim)
    nsteps = round(Int, flowthroughs * nx / ū)
    history = Float64[]
    for _ in 1:samples
        step!(sim, nsteps ÷ samples)
        push!(history, 2 * wall_force(sim, body)[1] / (ū^2 * D))
    end
    F = wall_force(sim, body)
    return (; cd = 2F[1] / (ū^2 * D), cl = 2F[2] / (ū^2 * D), change = abs(history[end] - history[end-1]),
            ū, ν, sim, nsteps = sim.nsteps)
end

function cylinder_steady_study()
    println("Schäfer-Turek 2D-1 (reference C_D = 5.5795, C_L = 0.0106)")
    cases = [(10, false, 0.06, Float64, CPU()), (10, true, 0.06, Float64, CPU()),
             (20, false, 0.06, Float64, CPU()), (20, true, 0.06, Float64, CPU()),
             (20, true, 0.03, Float64, CPU()), (40, true, 0.06, Float32, gpu_backend())]
    results = Dict{Any,Any}()
    for (N, interpolated, umax, T, backend) in cases
        t = @elapsed r = schaefer_turek(N; interpolated, umax, T, backend)
        results[(N, interpolated, umax)] = r
        @printf("N = %2d  %-12s  umax = %.2f  %-7s %-6s  τ = %.3f  C_D = %.4f  C_L = %.4f  (last change %.1e, %d steps, %.0f s)\n",
                N, interpolated ? "interpolated" : "halfway", umax, T, backend isa CPU ? "CPU" : "GPU",
                3r.ν + 0.5, r.cd, r.cl, r.change, r.nsteps, t)
    end
    return results
end

function cylinder_speed_figure(r)
    u = velocity(r.sim)
    speed = sqrt.(u[:, :, 1] .^ 2 .+ u[:, :, 2] .^ 2) ./ r.ū
    field_svg(figure_path("cylinder_2d1_speed.svg"), speed, issolid(r.sim); vmin = 0, vmax = 2.0,
              stops = VIRIDIS, label = "|u| / Ū", ticks = 0:0.5:2.0, scale = 1.5,
              tickformat = v -> @sprintf("%.1f", v))
end
````

````
cylinder_speed_figure (generic function with 1 method)
````

## 3. Schäfer-Turek 2D-2

The functions of `08_cylinder_vortex_shedding.jl` (without running its report).

````julia
SHEDDING_REPORT = false
include(joinpath(repo(), "scripts", "08_cylinder_vortex_shedding.jl"))

function vorticity(u, solid)
    nx, ny = size(solid)
    ω = zeros(nx, ny)
    for j in 2:ny-1, i in 2:nx-1
        solid[i, j] && continue
        ω[i, j] = (u[i+1, j, 2] - u[i-1, j, 2]) / 2 - (u[i, j+1, 1] - u[i, j-1, 1]) / 2
    end
    return ω
end

function shedding_study(; N = 20, umax = 0.06, periods = 60)
    t = @elapsed h = shedding_history(N; umax, periods)
    r = shedding_statistics(h)
    @printf("2D-2: N = %d  umax = %.2f  C_Dmax = %.4f  C_Lmax = %.4f  C_Lmin = %.4f  St = %.4f  (period spread %.1e, %d steps, %.0f s)\n",
            N, umax, r.cdmax, r.clmax, r.clmin, r.St, r.period_spread, h.sim.nsteps, t)
    return (; h, r)
end

function shedding_figures(s; shown_periods = 5)
    h, r = s.h, s.r
    # time in units of D / Ū, measured from the start of the run
    t = (1:length(h.cl)) .* h.every .* h.ū ./ h.D
    period = 1 / r.St
    keep = t .>= t[end] - shown_periods * period
    tk = t[keep]
    cdlo = floor(minimum(h.cd[keep]) * 20) / 20
    cdhi = ceil(max(maximum(h.cd[keep]), 3.2274) * 20) / 20 + 0.05
    line_svg(figure_path("cylinder_2d2_history.svg"),
             [(; series = [(; x = tk, y = h.cd[keep], colour = "#1f5fa8", label = "this run (N = 20)")],
               ylabel = "C_D", ylim = (cdlo, cdhi),
               refs = [(3.2274, "C_Dmax, FEATFLOW 2014 data")]),
              (; series = [(; x = tk, y = h.cl[keep], colour = "#c2541b", label = "this run (N = 20)")],
               ylabel = "C_L", ylim = (-1.3, 1.6),
               refs = [(0.9866, "C_Lmax, FEATFLOW 2014 data"), (-1.0213, "C_Lmin")])];
             xlabel = "time t Ū / D", xlim = (tk[1], tk[end]), panel_height = 170)
    ω = vorticity(velocity(h.sim), issolid(h.sim)) .* (h.D / h.ū)
    field_svg(figure_path("cylinder_2d2_vorticity.svg"), ω, issolid(h.sim); vmin = -10, vmax = 10,
              stops = BLUE_RED, label = "ω D / Ū", ticks = -10:5:10, scale = 1.5,
              tickformat = v -> @sprintf("%d", v))
end
````

````
shedding_figures (generic function with 1 method)
````

## 4. Spheres in a simple cubic array

Same function as `10_sphere_drag.jl`: one sphere in a periodic cube of side `L`, driven by a
body force; K = g L³ / (6π ν a U) is compared with Zick & Homsy (1982), Table 2, as quoted by
the Basilisk test suite (a secondary source, see `docs/references.md`).

````julia
const ZICK_HOMSY = ((0.027, 2.008), (0.064, 2.810), (0.125, 4.292), (0.216, 7.442))

function sphere_array(L, φ; interpolated = true, T = Float64, backend = CPU(), ν = 1 / 6,
                      offset = (0.3, 0.2, 0.4), tol = 1e-7)
    a = L * cbrt(3φ / (4π))
    g = 1e-6 * ν / a
    shape = Sphere(L / 2 .+ offset, a)
    sim = Simulation(D3Q19(), (L, L, L); collision = TRT(ν = ν), T, backend, force = (g, 0, 0),
                     shape, interpolated)
    U = 0.0
    while true
        step!(sim, 500)
        Unew = sum(view(velocity(sim), :, :, :, 1)) / L^3
        converged = abs(Unew - U) < tol * abs(Unew)
        U = Unew
        converged && break
        sim.nsteps >= 200_000 && error("not converged after $(sim.nsteps) steps")
    end
    return (; K = g * L^3 / (6π * ν * a * U), a, nsteps = sim.nsteps)
end

function sphere_study()
    println("Simple cubic array of spheres, K = F / (6π μ a U)")
    results = Dict{Any,Any}()
    for (φ, Kref) in ZICK_HOMSY
        sizes = φ == 0.125 ? (16, 24, 32, 48) : (16, 32)
        for L in sizes, interpolated in (false, true)
            r = sphere_array(L, φ; interpolated)
            results[(φ, L, interpolated)] = (; r..., Kref)
            @printf("φ = %.3f  L = %2d (a = %5.2f)  %-12s  K = %.4f  reference %.3f  error %+.2f%%  (%d steps)\n",
                    φ, L, r.a, interpolated ? "interpolated" : "halfway", r.K, Kref,
                    100 * (r.K / Kref - 1), r.nsteps)
        end
    end
    return results
end

function sphere_figure(results)
    Ls = [16, 24, 32, 48]
    err(interp) = [abs(results[(0.125, L, interp)].K / 4.292 - 1) * 100 for L in Ls]
    line_svg(figure_path("sphere_convergence.svg"),
             [(; series = [(; x = Ls, y = err(false), colour = "#c2541b", label = "halfway bounce-back", marker = true),
                           (; x = Ls, y = err(true), colour = "#1f5fa8", label = "interpolated bounce-back", marker = true),
                           (; x = Ls, y = 3 .* (16 ./ Ls) .^ 2, colour = "#777", label = "slope −2", dash = true)],
               ylabel = "|K / K_ref − 1| (%)", ylim = (0.1, 20.0), ylog = true,
               yticks = [(0.1, "0.1"), (0.2, "0.2"), (0.5, "0.5"), (1.0, "1"), (2.0, "2"), (5.0, "5"),
                         (10.0, "10")])];
             xlabel = "cells per side L (φ = 0.125, sphere diameter ≈ 0.62 L)", xlim = (14, 54), xlog = true,
             xticks = [(L, string(L)) for L in Ls], width = 520, panel_height = 240)
end
````

````
sphere_figure (generic function with 1 method)
````

## Running everything

Each part can also be run on its own.

````julia
function make_all()
    mkpath(dirname(figure_path("x")))
    cad = cad_study()
    cad_midplane_figure(cad[(0.01, true)])
    # without a GPU, `gpu_backend()` is the CPU again, and the label says so
    @printf("MLUPS for h = 0.01 (D3Q19, Float32, interpolated): CPU (%d threads) %.0f, %s %.0f\n",
            Threads.nthreads(), mlups(0.01, CPU()), gpu_backend() isa CPU ? "CPU" : "GPU",
            mlups(0.01, gpu_backend(); nsteps = 5000))
    steady = cylinder_steady_study()
    cylinder_speed_figure(steady[(20, true, 0.06)])
    shedding = shedding_study()
    shedding_figures(shedding)
    spheres = sphere_study()
    sphere_figure(spheres)
    for f in readdir(dirname(figure_path("x")); join = true)
        @printf("%-28s %6.1f kB\n", basename(f), filesize(f) / 1e3)
    end
    return (; cad, steady, shedding, spheres)
end

(@isdefined(TUTORIAL_FIGURES) && !TUTORIAL_FIGURES) || (tutorial_results = make_all())
nothing
````

````
Channel with a cylinder (CAD), Re = 20, ū = 0.04, TRT, Float32
h = 0.020  halfway       grid (112, 23, 12)   D =  5.0  τ = 0.530  C_D = 5.4770  (last change 9.7e-06, 11200 steps, 11 s)
h = 0.020  interpolated  grid (112, 23, 12)   D =  5.0  τ = 0.530  C_D = 5.7461  (last change 1.4e-05, 11200 steps, 5 s)
h = 0.010  halfway       grid (222, 43, 22)   D = 10.0  τ = 0.560  C_D = 6.7782  (last change 1.6e-06, 22200 steps, 32 s)
h = 0.010  interpolated  grid (222, 43, 22)   D = 10.0  τ = 0.560  C_D = 6.6525  (last change 2.4e-06, 22200 steps, 39 s)
h = 0.005  halfway       grid (442, 84, 42)   D = 20.0  τ = 0.620  C_D = 6.7790  (last change 1.4e-05, 44200 steps, 389 s)
h = 0.005  interpolated  grid (442, 84, 42)   D = 20.0  τ = 0.620  C_D = 6.7041  (last change 1.6e-05, 44200 steps, 448 s)
MLUPS for h = 0.01 (D3Q19, Float32, interpolated): CPU (4 threads) 41, GPU 130
Schäfer-Turek 2D-1 (reference C_D = 5.5795, C_L = 0.0106)
N = 10  halfway       umax = 0.06  Float64 CPU     τ = 0.560  C_D = 5.8777  C_L = 0.0126  (last change 1.2e-09, 110500 steps, 18 s)
N = 10  interpolated  umax = 0.06  Float64 CPU     τ = 0.560  C_D = 5.6855  C_L = 0.0118  (last change 2.7e-09, 110500 steps, 16 s)
N = 20  halfway       umax = 0.06  Float64 CPU     τ = 0.620  C_D = 5.7796  C_L = 0.0105  (last change 5.0e-09, 220500 steps, 170 s)
N = 20  interpolated  umax = 0.06  Float64 CPU     τ = 0.620  C_D = 5.6606  C_L = 0.0109  (last change 5.6e-09, 220500 steps, 218 s)
N = 20  interpolated  umax = 0.03  Float64 CPU     τ = 0.560  C_D = 5.6085  C_L = 0.0108  (last change 5.3e-12, 441000 steps, 331 s)
N = 40  interpolated  umax = 0.06  Float32 GPU     τ = 0.740  C_D = 5.6524  C_L = 0.0107  (last change 2.1e-06, 440500 steps, 69 s)
2D-2: N = 20  umax = 0.06  C_Dmax = 3.2741  C_Lmax = 0.9399  C_Lmin = -0.9719  St = 0.3015  (period spread 1.7e-04, 99994 steps, 69 s)
Simple cubic array of spheres, K = F / (6π μ a U)
φ = 0.027  L = 16 (a =  2.98)  halfway       K = 1.9829  reference 2.008  error -1.25%  (4500 steps)
φ = 0.027  L = 16 (a =  2.98)  interpolated  K = 1.9166  reference 2.008  error -4.55%  (4500 steps)
φ = 0.027  L = 32 (a =  5.96)  halfway       K = 2.0255  reference 2.008  error +0.87%  (15500 steps)
φ = 0.027  L = 32 (a =  5.96)  interpolated  K = 1.9858  reference 2.008  error -1.11%  (15500 steps)
φ = 0.064  L = 16 (a =  3.97)  halfway       K = 2.8606  reference 2.810  error +1.80%  (3000 steps)
φ = 0.064  L = 16 (a =  3.97)  interpolated  K = 2.7228  reference 2.810  error -3.10%  (3000 steps)
φ = 0.064  L = 32 (a =  7.94)  halfway       K = 2.8522  reference 2.810  error +1.50%  (9500 steps)
φ = 0.064  L = 32 (a =  7.94)  interpolated  K = 2.7880  reference 2.810  error -0.78%  (10000 steps)
φ = 0.125  L = 16 (a =  4.96)  halfway       K = 4.3665  reference 4.292  error +1.74%  (2000 steps)
φ = 0.125  L = 16 (a =  4.96)  interpolated  K = 4.1665  reference 4.292  error -2.92%  (2000 steps)
φ = 0.125  L = 24 (a =  7.44)  halfway       K = 4.3987  reference 4.292  error +2.49%  (4000 steps)
φ = 0.125  L = 24 (a =  7.44)  interpolated  K = 4.2422  reference 4.292  error -1.16%  (4000 steps)
φ = 0.125  L = 32 (a =  9.93)  halfway       K = 4.3725  reference 4.292  error +1.87%  (6000 steps)
φ = 0.125  L = 32 (a =  9.93)  interpolated  K = 4.2591  reference 4.292  error -0.77%  (6500 steps)
φ = 0.125  L = 48 (a = 14.89)  halfway       K = 4.3572  reference 4.292  error +1.52%  (12500 steps)
φ = 0.125  L = 48 (a = 14.89)  interpolated  K = 4.2777  reference 4.292  error -0.33%  (13000 steps)
φ = 0.216  L = 16 (a =  5.96)  halfway       K = 7.5593  reference 7.442  error +1.58%  (1500 steps)
φ = 0.216  L = 16 (a =  5.96)  interpolated  K = 7.1909  reference 7.442  error -3.37%  (1500 steps)
φ = 0.216  L = 32 (a = 11.91)  halfway       K = 7.6170  reference 7.442  error +2.35%  (4000 steps)
φ = 0.216  L = 32 (a = 11.91)  interpolated  K = 7.3823  reference 7.442  error -0.80%  (4000 steps)
cad_midplane_speed.svg         19.8 kB
cylinder_2d1_speed.svg         41.6 kB
cylinder_2d2_history.svg       15.5 kB
cylinder_2d2_vorticity.svg     61.3 kB
sphere_convergence.svg          3.0 kB

````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

