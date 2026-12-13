# # チュートリアルの例の下調べ(一時ファイル)
#
# docs のチュートリアルに載せる軽い例の所要時間と、CAD の形状を補間 bounce-back で使えるかを見る。

using LatticeBoltzmann
using Printf

repo() = dirname(@__DIR__)
dir = joinpath(repo(), "test", "data", "channel_cylinder")

function cad_trial(; h = 0.02, nsteps = 1000, Re = 20, ū = 0.04, interpolated = false)
    geom = read_geometry(dir)
    grid = Grid(geom; spacing = h)
    solid = solid_mask(geom, grid)
    inlet, outlet = region_nodes(geom, grid, "inlet"), region_nodes(geom, grid, "outlet")
    D = 0.1 / h
    ν = ū * D / Re
    shapekw = interpolated ? (; shape = geom, grid) : (; solid)
    t0 = time()
    sim = Simulation(D3Q19(), size(grid); collision = TRT(ν = ν), shapekw...,
                     velocity = (I...) -> (ū, 0, 0),
                     velocity_bc = (I...) -> inlet[I...] ? (ū, 0, 0) : nothing,
                     density_bc = (I...) -> outlet[I...] ? 1 : nothing)
    t1 = time()
    step!(sim, nsteps)
    t2 = time()
    body = map(CartesianIndices(solid)) do I
        x = LatticeBoltzmann.position(grid, I)
        solid[I] && hypot(x[1] - 0.2, x[2] - 0.2) < 0.08 && 0 < x[3] < 0.2
    end
    F = wall_force(sim, body)
    depth = 0.2 / h
    cd = 2F[1] / (ū^2 * D * depth)
    @printf("h = %.3f interp=%s size=%s build %.2fs step %.2fs (%.1f MLUPS) cd=%.3f finite=%s\n", h,
            interpolated, size(grid), t1 - t0, t2 - t1, prod(size(grid)) * nsteps / (t2 - t1) / 1e6, cd,
            all(isfinite, velocity(sim)))
    return sim
end

function st21(N; umax = 0.06, flowthroughs = 6, T = Float64, interpolated = true)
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
    sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = ν), T, grid, shape, interpolated,
                     solid = wall, velocity_bc = inflow, density_bc = outflow)
    body = [i in 1.4N:2.6N+2 && j in 1.4N:2.6N+2 for i in 1:nx, j in 1:ny] .& issolid(sim)
    nsteps = round(Int, flowthroughs * nx / ū)
    t = @elapsed step!(sim, nsteps)
    F = wall_force(sim, body)
    @printf("N=%d nsteps=%d t=%.2fs (%.0f MLUPS) cd=%.4f cl=%.4f\n", N, nsteps, t, nx*ny*nsteps/t/1e6,
            2F[1] / (ū^2 * D), 2F[2] / (ū^2 * D))
end

function sphere_trial(L, φ; interpolated = true, T = Float64, backend = CPU(), ν = 1 / 6,
                      offset = (0.3, 0.2, 0.4), tol = 1e-7, chunk = 500)
    a = L * cbrt(3φ / (4π))
    g = 1e-6 * ν / a
    shape = Sphere(L / 2 .+ offset, a)
    t = @elapsed begin
    sim = Simulation(D3Q19(), (L, L, L); collision = TRT(ν = ν), T, backend, force = (g, 0, 0),
                     shape, interpolated)
    U = 0.0
    while true
        step!(sim, chunk)
        Unew = sum(view(velocity(sim), :, :, :, 1)) / L^3
        converged = abs(Unew - U) < tol * abs(Unew)
        U = Unew
        (converged || sim.nsteps >= 200_000) && break
    end
    end
    K = g * L^3 / (6π * ν * a * U)
    @printf("L=%d φ=%.3f K=%.4f nsteps=%d t=%.2fs\n", L, φ, K, sim.nsteps, t)
end
