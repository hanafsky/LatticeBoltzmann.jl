# Openings as sets of links (`openings` of Simulation, VelocityOpening; issue #153).
# The experiments behind the tolerances are in scripts/49_inclined_openings.jl.
using LatticeBoltzmann, Test
using LatticeBoltzmann: SVector, position, sdf, velocities, weights, upstream, SOLID, FLUID

const OPENINGS_DATA = joinpath(@__DIR__, "data")

# A 2D channel 0 < y < 1 along x. The inlet is cut by the plane x = a + slope (y - 1/2) and carries a
# velocity opening with the Poiseuille profile (mean velocity U); the last column is a density boundary.
# The walls are off the halfway positions (0.2h and 0.8h from the nearest fluid nodes).
function opening_channel(N; slope = tan(π / 6), ν = 0.05, U = 0.25 / N, a = 0.6, L = 3.0, T = Float64,
                         kwargs...)
    h = 1 / N
    nx, ny = round(Int, L / h), N + 3
    grid = Grid((nx, ny); origin = (0.0, -1.3h), spacing = h)
    cut = HalfSpace((a, 0.5), (-1.0, slope))
    fluid = HalfSpace((0.0, 0.0), (0.0, -1.0)) ∩ HalfSpace((0.0, 1.0), (0.0, 1.0)) ∩ cut
    solid = solid_mask(!fluid, grid)
    uexact(y) = 6U * y * (1 - y)
    oncut(x) = abs(sdf(cut, x)) < 1e-9
    sim = Simulation(D2Q9(), (nx, ny); T, collision = TRT(ν = ν), shape = !fluid, grid,
                     openings = (oncut => VelocityOpening(x -> (uexact(x[2]), 0.0)),),
                     density_bc = (i, j) -> i == nx && !solid[i, j] ? 1.0 : nothing,
                     velocity = (i, j) -> (uexact(position(grid, (i, j))[2]), 0.0), kwargs...)
    return (; sim, grid, U, uexact, nx, ny, fluid, oncut)
end

# Relative L2 error of the velocity against the Poiseuille profile over the plain fluid nodes, and the
# relative error of the flow rate through the outlet column
function opening_channel_errors(c)
    u, ρ = velocity(c.sim), density(c.sim)
    flags = Array(c.sim.flags)
    num, den = 0.0, 0.0
    for I in CartesianIndices(flags)
        flags[I] == FLUID || continue
        ue = c.uexact(position(c.grid, I)[2])
        num += (u[I, 1] - ue)^2 + u[I, 2]^2
        den += ue^2
    end
    N = c.ny - 3
    out = sum(ρ[c.nx, j] * u[c.nx, j, 1] for j in 1:c.ny if flags[c.nx, j] != SOLID)
    return sqrt(num / den), out / (c.U * N) - 1
end

@testset "openings" begin
    @testset "an opening at rest is a wall" begin
        ## With zero velocity, the links of an opening are plain interpolated bounce-back
        c = opening_channel(8)
        ref = Simulation(D2Q9(), size(c.sim); T = Float64, collision = TRT(ν = 0.05), shape = !c.fluid,
                         grid = c.grid, density_bc = (i, j) -> i == c.nx && !issolid(c.sim)[i, j] ? 1.0 : nothing,
                         velocity = (i, j) -> (0.01, 0.0))
        sim = Simulation(D2Q9(), size(c.sim); T = Float64, collision = TRT(ν = 0.05), shape = !c.fluid,
                         grid = c.grid, density_bc = (i, j) -> i == c.nx && !issolid(c.sim)[i, j] ? 1.0 : nothing,
                         velocity = (i, j) -> (0.01, 0.0), openings = (c.oncut => VelocityOpening((0, 0)),))
        step!(ref, 20)
        step!(sim, 20)
        @test distribution(sim) == distribution(ref)
        @test occursin("openings", sprint(show, sim))
        @test !occursin("openings", sprint(show, ref))
    end

    @testset "classification of the links" begin
        ## The links of an opening do not depend on the precision (the crossings are classified before
        ## the distances are rounded)
        k64 = Array(opening_channel(8; T = Float64).sim.openings.kind)
        k32 = Array(opening_channel(8; T = Float32).sim.openings.kind)
        @test k32 == k64
        @test count(!iszero, k64) > 20
        ## A link that crosses no surface (here, into the solid across the periodic edge) is never part of
        ## an opening given by a function
        sim = Simulation(D2Q9(), (8, 8); collision = TRT(ν = 0.05), shape = HalfSpace((1.8, 0.0), (1.0, 0.0)),
                         openings = ((x -> true) => VelocityOpening((0.01, 0.0)),))
        kind = Array(sim.openings.kind)
        cols = [count(!iszero, kind[i, :, :]) for i in 1:8]
        @test cols[3] > 0
        @test sum(cols) == cols[3]
    end

    @testset "momentum term per link" begin
        ## One step from rest: the mass entering through a velocity opening is the sum of the momentum
        ## terms of its links, 6 w_q (c_q · u) (divided by 2d for d ≥ 1/2)
        c = opening_channel(8)
        u0 = (0.02, 0.01)
        sim = Simulation(D2Q9(), size(c.sim); T = Float64, collision = TRT(ν = 0.05), shape = !c.fluid,
                         grid = c.grid, openings = (c.oncut => VelocityOpening(u0),))
        lat = D2Q9()
        cq, w = velocities(lat), weights(lat, Float64)
        flags, qw = Array(sim.flags), Array(sim.qw)
        kind = Array(sim.openings.kind)
        expected, n = 0.0, 0
        for I in CartesianIndices(flags), q in 2:9
            flags[I] == FLUID && kind[I, q] != 0 || continue
            d = qw[I, q]
            b = 6 * w[q] * (cq[q][1] * u0[1] + cq[q][2] * u0[2])
            expected += d >= 0.5 ? b / 2d : b
            n += 1
        end
        @test n > 0
        @test expected > 0                      # the velocity points into the fluid: inflow
        m0 = sum(density(sim)[.!issolid(sim)])
        step!(sim)
        ## interpolated bounce-back at the walls does not conserve mass exactly, but from rest it does
        @test sum(density(sim)[.!issolid(sim)]) - m0 ≈ expected rtol = 1e-10
    end

    @testset "scaling the openings (set_openings!)" begin
        ## Scaling by 2 is the same as building with twice the velocity (the doubling is exact), also in
        ## the force on the walls; scaling back by 1 gives the original values
        c = opening_channel(8)
        mk(u) = Simulation(D2Q9(), size(c.sim); T = Float64, collision = TRT(ν = 0.05), shape = !c.fluid,
                           grid = c.grid, openings = (c.oncut => VelocityOpening(x -> u .* (c.uexact(x[2]), 0.0)),),
                           density_bc = (i, j) -> i == c.nx && !issolid(c.sim)[i, j] ? 1.0 : nothing)
        a, b, ref = mk(1.0), mk(2.0), mk(1.0)
        set_openings!(a; scale = 2)
        step!(a, 30)
        step!(b, 30)
        @test a.f == b.f
        @test wall_force(a, issolid(a)) == wall_force(b, issolid(b))
        set_openings!(a; scale = 1)
        set_openings!(b; scale = 0.5)
        step!(a, 10)
        step!(b, 10)
        @test a.f == b.f
        ## A pulsating inflow every step
        step!(ref, 40)
        for n in 1:20
            set_openings!(ref; scale = 1 + 0.5 * sin(0.3n))
            step!(ref)
        end
        @test all(isfinite, velocity(ref))
        @test ref.openings.scale == 1 + 0.5 * sin(0.3 * 20)
        @test_throws "scale must be finite" set_openings!(ref; scale = NaN)
    end

    @testset "inclined inlet: Poiseuille flow, steady state, convergence" begin
        errs = map((8, 16)) do N
            c = opening_channel(N)
            r = steady_state!(c.sim; tol = 1e-10, maxsteps = 50_000, check = 200)
            @test r.converged
            opening_channel_errors(c)
        end
        ## measured: L2 2.5e-2 and 8.1e-3, flow rate -3.3e-3 and -2.7e-3 (scripts/49)
        @test errs[1][1] < 0.04
        @test errs[2][1] < 0.012
        @test log2(errs[1][1] / errs[2][1]) > 1.3
        @test all(abs(e[2]) < 0.006 for e in errs)
        ## the same channel with the inlet normal to the flow
        c = opening_channel(16; slope = 0.0)
        @test steady_state!(c.sim; tol = 1e-10, maxsteps = 50_000, check = 200).converged
        @test opening_channel_errors(c)[1] < 0.015
    end

    @testset "part of a wall open: mass balance" begin
        ## A hole in the top wall (0.8 < x < 1.3) with a parabolic inflow; the left end is closed
        N, ν = 16, 0.05
        h, U = 1 / N, 0.25 / N
        nx, ny = 3N, N + 3
        grid = Grid((nx, ny); origin = (0.0, -1.3h), spacing = h)
        fluid = HalfSpace((0.0, 0.0), (0.0, -1.0)) ∩ HalfSpace((0.0, 1.0), (0.0, 1.0)) ∩
                HalfSpace((0.2, 0.0), (-1.0, 0.0))
        solid = solid_mask(!fluid, grid)
        hole(x) = abs(x[2] - 1) < 1e-9 && 0.8 < x[1] < 1.3
        ξ(x) = (x[1] - 0.8) / 0.5
        sim = Simulation(D2Q9(), (nx, ny); T = Float64, collision = TRT(ν = ν), shape = !fluid, grid,
                         openings = (hole => VelocityOpening(x -> (0.0, -6U * ξ(x) * (1 - ξ(x)))),),
                         density_bc = (i, j) -> i == nx && !solid[i, j] ? 1.0 : nothing)
        @test steady_state!(sim; tol = 1e-10, maxsteps = 50_000, check = 200).converged
        u, ρ = velocity(sim), density(sim)
        out = sum(ρ[nx, j] * u[nx, j, 1] for j in 1:ny if !solid[nx, j])
        ## measured: 1.8e-3
        @test out / (U * 0.5 / h) ≈ 1 atol = 0.01
    end

    @testset "CAD regions by name (3D)" begin
        ## A pipe of radius 0.5 along x whose inlet face is inclined at 30° (python/examples/inclined_openings.py)
        geom = read_geometry(joinpath(OPENINGS_DATA, "scarf_pipe"))
        @test region(geom, "inlet").plane !== nothing
        grid = Grid(geom; spacing = 0.1)
        outlet = region_nodes(geom, grid, "outlet")
        U = 0.02
        prof(x) = (2U * max(0.0, 1 - (x[2]^2 + x[3]^2) / 0.25), 0.0, 0.0)
        sim = Simulation(D3Q19(), size(grid); T = Float64, collision = TRT(ν = 0.05), shape = geom, grid,
                         openings = ("Inlet" => VelocityOpening(prof),),
                         density_bc = (I...) -> outlet[I...] ? 1.0 : nothing,
                         velocity = (I...) -> prof(position(grid, I)))
        @test count(!iszero, Array(sim.openings.kind)) > 50
        @test steady_state!(sim; tol = 1e-9, maxsteps = 20_000, check = 100).converged
        u = velocity(sim)
        flags = Array(sim.flags)
        i = findmin(i -> abs(position(grid, (i, 1, 1))[1] - 2), 1:size(flags, 1))[2]
        q = sum(u[i, j, k, 1] for j in axes(flags, 2), k in axes(flags, 3) if flags[i, j, k] == FLUID)
        ## measured: -4.0e-2 (h = 0.1), -1.6e-2 (h = 0.05)
        @test q / (U * π * 0.25 / 0.1^2) ≈ 1 atol = 0.06

        ## A square duct with an inclined side branch: two inlets (one inclined, ending at the walls)
        geom = read_geometry(joinpath(OPENINGS_DATA, "branch_duct"))
        grid = Grid(geom; spacing = 0.1)
        outlet = region_nodes(geom, grid, "outlet")
        a = (-cos(π / 4), 0.0, sin(π / 4))
        sim = Simulation(D3Q19(), size(grid); T = Float64, collision = TRT(ν = 0.05), shape = geom, grid,
                         openings = ("inlet" => VelocityOpening((U, 0.0, 0.0)), "branch" => VelocityOpening(.-U .* a)),
                         density_bc = (I...) -> outlet[I...] ? 1.0 : nothing)
        @test steady_state!(sim; tol = 1e-9, maxsteps = 20_000, check = 100).converged
        u, ρ = velocity(sim), density(sim)
        out = sum(ρ[I] * u[I, 1] for I in CartesianIndices(outlet) if outlet[I])
        ## measured: -5.5e-2 (h = 0.1), -2.7e-2 (h = 0.05)
        @test out / (U * (1 + π / 16) / 0.1^2) ≈ 1 atol = 0.08

        ## errors
        mk(; kwargs...) = Simulation(D3Q19(), size(grid); collision = TRT(ν = 0.05), shape = geom, grid, kwargs...)
        @test_throws "of kind wall" mk(openings = ("wall" => VelocityOpening((U, 0, 0)),))
        @test_throws "no region" mk(openings = ("nozzle" => VelocityOpening((U, 0, 0)),))
        @test_throws "given twice" mk(openings = ("inlet" => VelocityOpening((U, 0, 0)),
                                                  "INLET" => VelocityOpening((U, 0, 0))))
        @test_throws "tuple of length 3" mk(openings = ("inlet" => VelocityOpening((U, 0)),))
        @test_throws "interpolated" mk(interpolated = false, openings = ("inlet" => VelocityOpening((U, 0, 0)),))
        @test_throws "must not touch open-boundary nodes" mk(openings = ("outlet" => VelocityOpening((U, 0, 0)),),
                                                            density_bc = (I...) -> outlet[I...] ? 1.0 : nothing)
    end

    @testset "errors" begin
        c = opening_channel(8)
        mk(openings; kwargs...) = Simulation(D2Q9(), size(c.sim); collision = TRT(ν = 0.05), shape = !c.fluid,
                                             grid = c.grid, openings, kwargs...)
        @test_throws "needs a CAD geometry" mk(("inlet" => VelocityOpening((0.01, 0)),))
        @test_throws "no link of the lattice" mk(((x -> false) => VelocityOpening((0.01, 0)),))
        @test_throws "belongs to two openings" mk((c.oncut => VelocityOpening((0.01, 0)),
                                                   (x -> x[1] < 1) => VelocityOpening((0.01, 0))))
        @test_throws "must be pairs" mk((VelocityOpening((0.01, 0)),))
        @test_throws "not finite" mk((c.oncut => VelocityOpening((NaN, 0)),))
        @test_throws "require interpolated" Simulation(D2Q9(), (8, 8); collision = TRT(ν = 0.05),
                                                 openings = ((x -> true) => VelocityOpening((0.01, 0)),))
        ## the adjoint and shape optimization do not handle openings
        sim = mk((c.oncut => VelocityOpening((0.01, 0)),))
        step!(sim)
        @test_throws "openings" steady_adjoint(sim, KineticEnergy())
    end
end
