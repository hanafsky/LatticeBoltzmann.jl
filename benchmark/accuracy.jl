# Cost per accuracy: error against a verified reference versus run time, as described in
# `benchmark/PROTOCOL.md` (section "Cost per accuracy").
#
# 1. Schäfer–Turek 2D-1 (steady flow past a cylinder in a channel, Re = 20): drag and lift
#    coefficients.
# 2. 3D Taylor–Green vortex at Re = 1600: the kinetic-energy dissipation rate at the tabulated times.
#
# Usage (from the repository root, e.g. `julia --project=scripts -t auto`):
#
#     include("benchmark/accuracy.jl")       # runs both studies with the default resolutions
#     run_cylinder(; Ns = (10, 20))          # one study with other settings
#     run_tgv(; Ns = (64,), backend = MetalBackend(), T = Float32)
#
# Set `ACCURACY_NO_AUTORUN = true` before `include` to load the functions without running.
#
# Only `step!` is timed. Force and energy evaluations (which copy data to the host on a GPU) are
# timed separately and reported as `diagnostics_s`.

# Loaded once when both mlups.jl and accuracy.jl are included (redefining it would replace its docstrings)
@isdefined(write_results) || include(joinpath(@__DIR__, "common.jl"))

# ## Reference values (sources and verification status in docs/references.md)

# Schäfer–Turek 2D-1. FEATFLOW benchmark page, listing the spectral results of Nabh (1998).
# Status: "official data" (checked on the FEATFLOW page; Nabh's report was not seen).
const CYLINDER_CD = 5.57953523384
const CYLINDER_CL = 0.010618948146

# 3D Taylor–Green vortex, Re = 1600. HiOCFD reference data `spectral_Re1600_512.gdiag`
# (pseudo-spectral, 512^3). Status: "official data, checked on copies" (the original host no longer
# serves the file; three third-party copies agree). Dissipation rate -dE/dt in units of U^3/L, as
# tabulated in docs/references.md.
const TGV_TIMES = (4.0, 6.0, 8.0, 9.0, 10.0, 12.0, 16.0)   # values given to 4 decimal places
const TGV_EPSILON = (0.0021, 0.0055, 0.0104, 0.0129, 0.0113, 0.0084, 0.0036)
const TGV_EPSILON_MAX = 0.012858
const TGV_T_MAX = 8.97
const TGV_E10 = 0.596               # E(10) / E(0)

# ## Schäfer–Turek 2D-1

"""
    cylinder_2d1(N; umax = 0.06, collision = nothing, T = Float64, backend = CPU(),
                 interpolated = true, storage = nothing, Re = 20, kwargs...)

The 2D-1 set-up of `docs/src/tutorials/cylinder_benchmark.md`: `N` nodes across the cylinder
(a multiple of 10), channel 2.2 × 0.41 in units of `10N` cells, parabolic inflow with maximum
`umax`, fixed density at the outflow, halfway walls at the channel sides, interpolated bounce-back
on the cylinder. The default operator is `TRT` with the viscosity for `Re` (`Re = 100` is the
unsteady case 2D-2). The fluid starts with the inflow profile everywhere. `storage` is the storage
format of the distributions; it and the remaining keywords (`streaming`, `sponge`) go to `Simulation`.
"""
function cylinder_2d1(N; umax = 0.06, collision = nothing, T = Float64, backend = CPU(), interpolated = true,
                      storage = nothing, Re = 20, kwargs...)
    N % 10 == 0 || throw(ArgumentError("N must be a multiple of 10, got $N"))
    D = N
    H = 41 * (N ÷ 10)
    nx, ny = 22N + 1, H + 2
    ū = 2umax / 3
    ν = ū * D / Re
    op = collision === nothing ? TRT(ν = ν) : collision(ν)
    grid = Grid((nx, ny); origin = (-0.5, -1.0))
    wall(i, j) = j == 1 || j == ny
    profile(j) = 4umax * (j - 1.5) * (H - (j - 1.5)) / H^2
    inflow(i, j) = i == 1 && !wall(i, j) ? (profile(j), 0.0) : nothing
    outflow(i, j) = i == nx && !wall(i, j) ? 1.0 : nothing
    sim = Simulation(D2Q9(), (nx, ny); collision = op, T, backend, grid, shape = Sphere((2.0N, 2.0N), N / 2),
                     interpolated, solid = wall, velocity_bc = inflow, density_bc = outflow,
                     velocity = (i, j) -> (profile(j), 0.0), storage, kwargs...)
    body = [i in 1.4N:2.6N+2 && j in 1.4N:2.6N+2 for i in 1:nx, j in 1:ny] .& issolid(sim)
    return (; sim, body, ū, D, ν, nx, ny)
end

"""
    measure_cylinder(N; tol = 1e-4, min_flowthroughs = 3, max_flowthroughs = 40, kwargs...)

Run 2D-1 until the drag coefficient changes by less than `tol` (relative) over one flow-through
time (`nx / ū` steps), but at least `min_flowthroughs` and at most `max_flowthroughs` chunks.
Returns the coefficients, their signed relative errors against the reference, the number of steps,
the time spent in `step!` and in the force evaluations, and whether the stopping rule was met.

The kernels and the force evaluation are compiled beforehand on a small copy of the case (N = 10),
so the measured run is timed from its first step.
"""
function measure_cylinder(N; tol = 1e-4, min_flowthroughs = 3, max_flowthroughs = 40, kwargs...)
    w = cylinder_2d1(10; kwargs...)                 # warm-up: same types, small grid
    step!(w.sim, 2)
    wall_force(w.sim, w.body)
    w = nothing
    c = cylinder_2d1(N; kwargs...)
    chunk = round(Int, c.nx / c.ū)                  # steps per flow-through
    tstep, tdiag = 0.0, 0.0
    coeffs() = (F = wall_force(c.sim, c.body); (2F[1] / (c.ū^2 * c.D), 2F[2] / (c.ū^2 * c.D)))
    cd, cl = NaN, NaN
    converged, change, nft = false, NaN, 0
    for k in 1:max_flowthroughs
        t0 = time_ns()
        step!(c.sim, chunk)
        tstep += (time_ns() - t0) / 1e9
        t0 = time_ns()
        cd_new, cl = coeffs()
        tdiag += (time_ns() - t0) / 1e9
        nft = k
        isfinite(cd_new) || (cd = cd_new; break)
        change = abs(cd_new - cd) / abs(cd_new)
        cd = cd_new
        if k >= min_flowthroughs && change < tol
            converged = true
            break
        end
    end
    nodes = c.nx * c.ny
    steps = c.sim.nsteps
    return (; N, nx = c.nx, ny = c.ny, nodes, fluid_nodes = count(!, issolid(c.sim)), tau = 3c.ν + 0.5,
            collision_parameters = string(c.sim.collision),
            cd, cl, cd_error = (cd - CYLINDER_CD) / CYLINDER_CD, cl_error = (cl - CYLINDER_CL) / CYLINDER_CL,
            flowthroughs = nft, steps, converged, last_change = change, step_s = tstep, diagnostics_s = tdiag,
            mlups = nodes * steps / tstep / 1e6)
end

"""
    run_cylinder(; Ns = (10, 20, 40), umax = 0.06, T = Float64, backend = CPU(), collision = nothing,
                 tol = 1e-4, output = default_result_path("cylinder2d1"), note = "")

Run 2D-1 at each resolution, print a table and write a JSON file (`output = nothing` writes none).
The 1-minute load average before and after each run is recorded with the row.
`umax` is a number (the same inflow speed at every resolution: fixed Mach number) or a function of
`N` (for example `N -> 0.6 / N`, which keeps τ fixed and makes the compressibility error vanish with
the resolution). `collision`, if given, is a function of the viscosity returning the operator.
"""
function run_cylinder(; io = stdout, Ns = (10, 20, 40), umax = 0.06, T = Float64, backend = CPU(),
                      collision = nothing, tol = 1e-4, min_flowthroughs = 3, max_flowthroughs = 40,
                      output = default_result_path("cylinder2d1"), note = get(ENV, "LBM_BENCH_NOTE", ""))
    env = environment(; note)
    print_environment(io, env)
    @printf(io, "\nSchäfer–Turek 2D-1 (reference C_D = %.4f, C_L = %.4f), umax = %s, %s, %s\n", CYLINDER_CD,
            CYLINDER_CL, umax isa Function ? "a function of N" : string(umax), T, backend_name(backend))
    @printf(io, "%4s %10s %7s %7s %9s %9s %10s %10s %6s %8s %9s %8s %s\n", "N", "nodes", "umax", "tau", "C_D", "C_L",
            "err C_D", "err C_L", "flows", "steps", "step [s]", "MLUPS", "")
    rows = Dict{String,Any}[]
    for N in Ns
        u = umax isa Function ? umax(N) : umax
        load_start = Sys.loadavg()[1]
        r = try
            measure_cylinder(N; umax = u, T, backend, collision, tol, min_flowthroughs, max_flowthroughs)
        catch err
            ## keep the rows already measured; record the failure as a row (PROTOCOL.md, section 0.8)
            msg = sprint(showerror, err)
            println(io, @sprintf("%4d failed: %s", N, first(msg, 300)))
            push!(rows, Dict{String,Any}("N" => N, "umax" => u, "T" => string(T), "backend" => backend_name(backend),
                                         "error" => first(msg, 2000), "converged" => false,
                                         "loadavg_1min_start_end" => [load_start, Sys.loadavg()[1]]))
            GC.gc()
            continue
        end
        @printf(io, "%4d %10d %7.4f %7.4f %9.5f %9.6f %+9.3f%% %+9.2f%% %6d %8d %9.2f %8.1f %s\n", N, r.nodes, u, r.tau,
                r.cd, r.cl, 100r.cd_error, 100r.cl_error, r.flowthroughs, r.steps, r.step_s, r.mlups,
                r.converged ? "" : "(not converged)")
        row = Dict{String,Any}(string(k) => v for (k, v) in pairs(r))
        row["umax"] = u
        row["T"] = string(T)
        row["backend"] = backend_name(backend)
        row["collision"] = first(split(r.collision_parameters, '{'))
        row["loadavg_1min_start_end"] = [load_start, Sys.loadavg()[1]]
        push!(rows, row)
        GC.gc()
    end
    if output !== nothing
        settings = Dict{String,Any}("case" => "Schäfer–Turek 2D-1", "reference_cd" => CYLINDER_CD,
                                    "reference_cl" => CYLINDER_CL, "reference_status" => "official data",
                                    "tol" => tol, "min_flowthroughs" => min_flowthroughs,
                                    "max_flowthroughs" => max_flowthroughs)
        write_results(output, "cylinder2d1", env, rows; settings)
        println(io, "wrote ", output)
    end
    return rows
end

# ## 3D Taylor–Green vortex, Re = 1600

"""
    tgv_simulation(N; collision, U = 0.05, lattice = D3Q27(), T = Float64, backend = CPU(),
                   streaming = TwoGrid(), storage = nothing)

Periodic cube of `N^3` nodes, `L = N / 2π`, initial velocity `U sin x cos y cos z, -U cos x sin y cos z, 0`
and the matching pressure (as in `scripts/15_cumulant_collision.jl`). `storage` is the storage format
of the distributions (`Simulation`'s keyword).
"""
function tgv_simulation(N; collision, U = 0.05, lattice = D3Q27(), T = Float64, backend = CPU(),
                        streaming = TwoGrid(), storage = nothing)
    L = N / 2π
    x(i) = (i - 0.5) / L
    u0(i, j, k) = (U * sin(x(i)) * cos(x(j)) * cos(x(k)), -U * cos(x(i)) * sin(x(j)) * cos(x(k)), 0.0)
    ρ0(i, j, k) = 1 + 3 * U^2 / 16 * (cos(2x(i)) + cos(2x(j))) * (cos(2x(k)) + 2)
    return Simulation(lattice, (N, N, N); collision, T, backend, streaming, velocity = u0, density = ρ0, storage)
end

# Linear interpolation of the samples `(x, y)` (x increasing) at `x0`; NaN outside the range.
function _interpolate(x, y, x0)
    k = searchsortedlast(x, x0)
    (k == 0 || k == length(x) && x0 > x[end]) && return NaN
    k == length(x) && return y[end]
    return y[k] + (x0 - x[k]) / (x[k+1] - x[k]) * (y[k+1] - y[k])
end

"""
    measure_tgv(N; collision = ν -> BGK(; ν), Re = 1600, U = 0.05, tmax = 20, dt = 0.25, kwargs...)

Run the Taylor–Green vortex to `t = tmax` (in units of `L/U`), recording the kinetic energy
`E = ⟨|u|²⟩ / (2U²)` about every `dt` (the nearest whole step; the times recorded are the exact
times of the steps). The dissipation rate `ε = -dE/dt` is taken by differences between consecutive
samples, placed at their mid-times, and linearly interpolated to the reference times.

A run whose energy becomes non-finite or grows more than 1 % above its initial value has diverged.
It is returned with `completed = false` and without errors; `steps` and `step_s` then include the
chunk in which the divergence was detected.

The kernels and the energy evaluation are compiled beforehand on a small copy of the case
(N = 8), so the measured run is timed from its first step.
"""
function measure_tgv(N; collision = ν -> BGK(; ν), Re = 1600, U = 0.05, tmax = 20, dt = 0.25, kwargs...)
    energy(sim, n) = sum(abs2, Float64.(velocity(sim))) / (2 * n^3 * U^2)
    w = tgv_simulation(8; collision = collision(U * 8 / 2π / Re), U, kwargs...)   # warm-up
    step!(w, 2)                                      # two steps: both parities of EsotericPull
    energy(w, 8)
    w = nothing
    L = N / 2π
    ν = U * L / Re
    sim = tgv_simulation(N; collision = collision(ν), U, kwargs...)
    tstep, tdiag = 0.0, 0.0
    times, energies = [0.0], [energy(sim, N)]
    nchunks = round(Int, tmax / dt)
    for n in 1:nchunks
        t0 = time_ns()
        step!(sim, round(Int, n * dt * L / U) - sim.nsteps)
        tstep += (time_ns() - t0) / 1e9
        t0 = time_ns()
        e = energy(sim, N)
        tdiag += (time_ns() - t0) / 1e9
        ## the energy can only decay; growth means the run has blown up (it may stay finite)
        (isfinite(e) && e <= 1.01 * energies[1]) || break
        push!(times, sim.nsteps * U / L)
        push!(energies, e)
    end
    completed = length(times) == nchunks + 1
    steps = sim.nsteps
    ε = [-(energies[i+1] - energies[i]) / (times[i+1] - times[i]) for i in 1:length(times)-1]
    tε = [(times[i+1] + times[i]) / 2 for i in 1:length(times)-1]
    nan(x) = completed ? x : NaN
    εmarks = [nan(_interpolate(tε, ε, t)) for t in TGV_TIMES]
    errs = εmarks .- collect(TGV_EPSILON)
    εmax, imax = isempty(ε) ? (NaN, 0) : findmax(ε)
    E10 = nan(_interpolate(times, energies, 10.0) / energies[1])
    return (; N, nodes = N^3, tau = 3ν + 0.5, lattice = string(nameof(typeof(sim.lattice))),
            collision = string(nameof(typeof(sim.collision))), collision_parameters = string(sim.collision),
            streaming = string(nameof(typeof(sim.streaming))), completed, t_reached = times[end],
            epsilon_at_marks = εmarks, epsilon_error = errs,
            max_abs_error = maximum(abs, errs), max_abs_error_rel_peak = maximum(abs, errs) / TGV_EPSILON_MAX,
            epsilon_max = nan(εmax), t_epsilon_max = imax == 0 ? NaN : nan(tε[imax]),
            peak_error = nan((εmax - TGV_EPSILON_MAX) / TGV_EPSILON_MAX),
            peak_time_error = imax == 0 ? NaN : nan(tε[imax] - TGV_T_MAX), E10, E10_error = E10 - TGV_E10,
            steps, step_s = tstep, diagnostics_s = tdiag, mlups = N^3 * steps / tstep / 1e6,
            times, energies)
end

"""
    run_tgv(; Ns = (64, 128), collisions = (("BGK", ν -> BGK(; ν)), ("Cumulant", ν -> Cumulant(; ν))),
            lattice = D3Q27(), T = Float64, backend = CPU(), streaming = TwoGrid(), tmax = 20,
            output = default_result_path("tgv1600"), note = "")

Run the Taylor–Green vortex for every resolution and operator, print a table and write a JSON
file (`output = nothing` writes none). Diverged runs are kept as rows with `completed = false`.
`streaming` is a streaming pattern or a function of `N` returning one (for example to use
`EsotericPull` only where `TwoGrid` does not fit in the device memory); every row records the
pattern used. The 1-minute load average before and after each run is recorded with the row.
"""
function run_tgv(; io = stdout, Ns = (64, 128), collisions = (("BGK", ν -> BGK(; ν)), ("Cumulant", ν -> Cumulant(; ν))),
                 lattice = D3Q27(), T = Float64, backend = CPU(), streaming = TwoGrid(), U = 0.05, tmax = 20,
                 dt = 0.25,
                 output = default_result_path("tgv1600"), note = get(ENV, "LBM_BENCH_NOTE", ""))
    env = environment(; note)
    print_environment(io, env)
    @printf(io, "\n3D Taylor–Green vortex Re = 1600, %s, %s, %s, U = %g (reference peak ε = %.5f at t = %.2f)\n",
            nameof(typeof(lattice)), T, backend_name(backend), U, TGV_EPSILON_MAX, TGV_T_MAX)
    @printf(io, "%4s %-10s %8s %11s %9s %9s %8s %9s %8s %s\n", "N", "operator", "max|Δε|", "/peak ε", "peak ε",
            "at t", "E(10)", "step [s]", "MLUPS", "streaming")
    rows = Dict{String,Any}[]
    for N in Ns, (name, make) in collisions
        load_start = Sys.loadavg()[1]
        r = try
            measure_tgv(N; collision = make, U, tmax, dt, lattice, T, backend,
                        streaming = streaming isa Function ? streaming(N) : streaming)
        catch err
            ## keep the rows already measured; record the failure as a row (PROTOCOL.md, section 0.8)
            msg = sprint(showerror, err)
            println(io, @sprintf("%4d %-10s failed: %s", N, name, first(msg, 300)))
            push!(rows, Dict{String,Any}("N" => N, "operator" => name, "T" => string(T),
                                         "backend" => backend_name(backend), "error" => first(msg, 2000),
                                         "completed" => false,
                                         "loadavg_1min_start_end" => [load_start, Sys.loadavg()[1]]))
            GC.gc()
            continue
        end
        if r.completed
            @printf(io, "%4d %-10s %8.5f %10.1f%% %9.5f %9.2f %8.3f %9.1f %8.1f %s\n", N, name, r.max_abs_error,
                    100r.max_abs_error_rel_peak, r.epsilon_max, r.t_epsilon_max, r.E10, r.step_s, r.mlups,
                    r.streaming)
        else
            @printf(io, "%4d %-10s diverged after t = %.2f (%d steps, %.1f s) %s\n", N, name, r.t_reached, r.steps,
                    r.step_s, r.streaming)
        end
        row = Dict{String,Any}(string(k) => v for (k, v) in pairs(r))
        row["operator"] = name
        row["T"] = string(T)
        row["backend"] = backend_name(backend)
        row["U"] = U
        row["loadavg_1min_start_end"] = [load_start, Sys.loadavg()[1]]
        push!(rows, row)
        GC.gc()
    end
    if output !== nothing
        settings = Dict{String,Any}("case" => "3D Taylor–Green vortex, Re = 1600", "tmax" => tmax, "dt" => dt,
                                    "reference_times" => collect(TGV_TIMES),
                                    "reference_epsilon" => collect(TGV_EPSILON),
                                    "reference_epsilon_max" => TGV_EPSILON_MAX, "reference_t_max" => TGV_T_MAX,
                                    "reference_E10" => TGV_E10,
                                    "reference_status" => "official data, checked on copies")
        write_results(output, "tgv1600", env, rows; settings)
        println(io, "wrote ", output)
    end
    return rows
end

if !@isdefined(ACCURACY_NO_AUTORUN) || !ACCURACY_NO_AUTORUN
    run_cylinder()
    run_tgv()
end
