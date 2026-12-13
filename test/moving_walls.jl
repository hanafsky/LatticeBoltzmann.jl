# Changing the wall velocity after construction (set_wall_velocity!).

@testset "changing the wall velocity" begin
    lidof(lat, n, U) = (I...) -> I[end] == n ? (U, ntuple(_ -> 0, spacedim(lat) - 1)...) : nothing

    @testset "same as at construction $(nameof(typeof(lat))) $(nameof(typeof(streaming)))" for lat in LATTICES,
            streaming in (TwoGrid(), EsotericPull())
        n, U = 12, 0.05
        lid = lidof(lat, n, U)
        ## Built with stationary walls and set moving right away: the same as built with moving walls
        a = channel(lat, n; collision = TRT(τ = 0.8), wall_velocity = lid, T = Float64, streaming)
        b = channel(lat, n; collision = TRT(τ = 0.8), T = Float64, streaming)
        @test !b.moving_walls
        @test set_wall_velocity!(b, lid) === b
        @test b.moving_walls
        step!(a, 51); step!(b, 51)
        @test velocity(b) == velocity(a)
        @test density(b) == density(a)
        ## Built with moving walls and stopped right away: the same as built with stationary walls (the fluid
        ## stays at rest)
        c = channel(lat, n; collision = TRT(τ = 0.8), wall_velocity = lid, T = Float64, streaming)
        set_wall_velocity!(c, (I...) -> nothing)
        @test !c.moving_walls
        step!(c, 20)
        @test all(iszero, velocity(c))
    end

    @testset "start moving mid-run $(nameof(typeof(streaming)))" for streaming in (TwoGrid(), EsotericPull())
        ## Stepping with stationary walls and then moving one still gives the linear Couette steady state
        lat, n, U = D2Q9(), 18, 0.05
        sim = channel(lat, n; collision = TRT(τ = 0.8), T = Float64, streaming, force = (1e-6, 0))
        step!(sim, 101)
        set_wall_velocity!(sim, lidof(lat, n, U))
        step!(sim, 12_000)
        H = n - 2
        y = (2:n-1) .- 1.5
        ## Superposition of the force-driven Poiseuille profile (exact for Λ = 3/16) and the Couette profile
        ν = (0.8 - 0.5) / 3
        exact = U .* y ./ H .+ 1e-6 / (2ν) .* y .* (H .- y)
        @test maximum(abs, profile(sim) .- exact) / U < 1e-9
    end

    @testset "oscillating wall (Stokes' second problem, between walls)" begin
        ## The top wall oscillates as U cos(ωt). The periodic solution is u = Re[U sinh(ky)/sinh(kH) e^{iωt}],
        ## k = √(iω/ν)
        lat, n, U, period = D2Q9(), 34, 0.02, 800
        H, ν, ω = n - 2, 0.1, 2π / period
        sim = channel(lat, n; collision = TRT(ν = ν), T = Float64)
        nsteps = 10 * period + period ÷ 8
        for s in 1:nsteps
            ## The step from time s-1 to s uses the wall velocity at the midpoint time
            set_wall_velocity!(sim, lidof(lat, n, U * cos(ω * (s - 0.5))))
            step!(sim)
        end
        y = (2:n-1) .- 1.5
        k = sqrt(im * ω / ν)
        exact = real.(U .* sinh.(k .* y) ./ sinh(k * H) .* exp(im * ω * nsteps))
        err = maximum(abs, profile(sim) .- exact) / U
        @info "Oscillating wall" err
        ## Getting the wall time wrong by half a step gives an error of ω/2 ≈ 4e-3, so be stricter than that
        @test err < 1e-3
    end

    @testset "EsotericPull matches TwoGrid (switched after $(k0) steps)" for k0 in (4, 5)
        ## Whether walls are set moving or stopped after an even or odd number of steps, the result matches
        ## two-grid from the next step on
        lat, n, U = D2Q9(), 12, 0.05
        sims = map((TwoGrid(), EsotericPull())) do streaming
            channel(lat, n; collision = TRT(τ = 0.8), T = Float64, streaming, force = (1e-5, 0))
        end
        for (nsteps, wv) in ((k0, lidof(lat, n, U)), (1, lidof(lat, n, -U / 2)), (2, (I...) -> nothing),
                             (3, lidof(lat, n, U)))
            foreach(s -> step!(s, nsteps), sims)
            foreach(s -> set_wall_velocity!(s, wv), sims)
            for m in (1, 2)
                foreach(step!, sims)
                @test velocity(sims[2]) ≈ velocity(sims[1]) rtol = 1e-12
                @test density(sims[2]) ≈ density(sims[1]) rtol = 1e-13
            end
        end
        @test maximum(abs, velocity(sims[1])) > U / 100
    end

    @testset "argument checks" begin
        lat, n = D2Q9(), 12
        ## Interpolated bounce-back walls cannot be moved
        s = Simulation(lat, (16, 16); collision = BGK(ν = 0.1), shape = Sphere((8.3, 8.1), 3.2))
        @test_throws ArgumentError set_wall_velocity!(s, (I...) -> (0.01, 0))
        ## Non-finite velocity
        s = channel(lat, n; collision = BGK(ν = 0.1))
        @test_throws ArgumentError set_wall_velocity!(s, (I...) -> (NaN, 0))
        @test !s.moving_walls && all(iszero, Array(s.u))
        ## Walls touching an open boundary cannot be moved. On failure the simulation is left unchanged
        nx = 16
        s = Simulation(lat, (nx, n); collision = BGK(ν = 0.1),
                       solid = (i, j) -> j == 1 || j == n,
                       velocity_bc = (i, j) -> i == 1 ? (0.01, 0) : nothing,
                       density_bc = (i, j) -> i == nx ? 1 : nothing)
        before = Array(s.u)
        @test_throws ArgumentError set_wall_velocity!(s, (i, j) -> j == n ? (0.01, 0) : nothing)
        @test Array(s.u) == before && !s.moving_walls
        ## Walls away from the open boundaries can be moved
        ref = deepcopy(s)
        set_wall_velocity!(s, (i, j) -> j == n && 4 <= i <= nx - 3 ? (0.01, 0) : nothing)
        @test s.moving_walls
        step!(s, 10); step!(ref, 10)
        @test all(isfinite, velocity(s))
        ## The wall velocity acts on the flow (the speed just below the wall is higher than with a
        ## stationary wall)
        @test velocity(s)[8, n-1, 1] > velocity(ref)[8, n-1, 1] + 1e-4
    end
end
