# Local grid refinement (src/refinement.jl)

@testset "grid refinement" begin
    rr(ν) = RecursiveRegularized(ν = ν)

    @testset "uniform flow is preserved, $(nameof(typeof(lat))) $T" for lat in (D2Q9(), D3Q19(), D3Q27()), T in (Float32, Float64)
        D = spacedim(lat)
        U = (0.05, -0.03, 0.02)[1:D]
        boxes = (ntuple(_ -> 5:14, D), ntuple(_ -> 8:12, D))
        sim = RefinedSimulation(lat, ntuple(_ -> 18, D); collision = rr(0.02), T, refine = boxes, velocity = (I...) -> U)
        step!(sim, 5)
        @test eltype(sim) == T
        for l in 0:2
            u, I = velocity(sim, l), findall(active_nodes(sim, l))
            @test all(maximum(abs, u[I, d] .- T(U[d])) < 20eps(T) for d in 1:D)
        end
        ## Each part of the domain is active on exactly one level
        @test sum(count(active_nodes(sim, l)) / 2^(D * l) for l in 0:2) == 18^D
    end

    @testset "second order across the interfaces" begin
        ## A decaying Taylor-Green vortex carried through the corners of two nested boxes, against the exact solution. The velocity
        ## is scaled with 1/N, so that the compressibility error also decreases to second order
        function vortex_error(N)
            U, a = 1.6 / N, 0.96 / N; k = 2π / N; ν = a * N / 100; n = round(Int, N / U / 2); drift = (U, 0.3U)
            vel(x, y, t) = drift .+ exp(-2ν * k^2 * t) .* (a * sin(k * (x - U * t)) * cos(k * (y - 0.3U * t)),
                                                           -a * cos(k * (x - U * t)) * sin(k * (y - 0.3U * t)))
            rho(x, y) = 1 + 3a^2 / 4 * (cos(2k * x) + cos(2k * y))
            b(p, q) = p*N÷16+1:q*N÷16
            sim = RefinedSimulation(D2Q9(), (N, N); collision = rr(ν), T = Float64, refine = ((b(3, 13), b(3, 13)), (b(6, 11), b(6, 11))),
                                    velocity = (i, j) -> vel(i - 0.5, j - 0.5, 0), density = (i, j) -> rho(i - 0.5, j - 0.5))
            step!(sim, n)
            e = 0.0
            for l in 0:2
                x, u = node_coordinates(sim, l), velocity(sim, l)
                for I in findall(active_nodes(sim, l))
                    e += sum(abs2, (u[I, 1], u[I, 2]) .- vel(x[1][I[1]] - 0.5, x[2][I[2]] - 0.5, n)) / 4^l
                end
            end
            return sqrt(e) / N / a
        end
        e = vortex_error.((32, 64))
        @test e[2] < 2e-3
        @test log2(e[1] / e[2]) > 1.8
    end

    @testset "a box over the full length of an axis, with a body force" begin
        ## Poiseuille flow with the middle of the channel refined (walls must stay away from the interfaces)
        H, ν, a = 16, 0.05, 1e-5
        exact(j) = a / 2ν * (j - 1.5) * (H + 1.5 - j)
        sim = RefinedSimulation(D2Q9(), (12, H + 2); collision = rr(ν), T = Float64, force = (a, 0), refine = ((1:12, 6:13),),
                                solid = (i, j) -> j == 1 || j == H + 2, velocity = (i, j) -> (exact(j), 0.0))
        step!(sim, 4000)
        for l in 0:1
            x, u = node_coordinates(sim, l), velocity(sim, l)
            e = maximum(abs(u[I, 1] - exact(x[2][I[2]])) for I in findall(active_nodes(sim, l) .& .!issolid(sim, l)))
            @test e < 0.01 * exact(H / 2 + 1.5)
        end
    end

    @testset "drag on a cylinder" begin
        ## Steady flow past a row of cylinders: the refined grid must be close to the uniform fine grid and closer than the coarse one
        Dc, U = 8, 0.05; dims = (64, 32); ν = U * Dc / 20
        kw = (; T = Float64, interpolated = true)
        bc(s) = (; velocity = (i, j) -> (U, 0.0), velocity_bc = (i, j) -> i == 1 ? (U, 0.0) : nothing,
                 density_bc = (i, j) -> i == s * dims[1] ? 1.0 : nothing)
        function uniform(s)
            flow = Simulation(D2Q9(), s .* dims; collision = rr(s * ν), shape = Sphere(s .* (20.0, 16.3), s * Dc / 2), grid = Grid(s .* dims), bc(s)..., kw...)
            step!(flow, s * 4000)
            return wall_force(flow, issolid(flow)) ./ s
        end
        sim = RefinedSimulation(D2Q9(), dims; collision = rr(ν), refine = ((11:34, 7:26),), shape = Sphere((20.0, 16.3), Dc / 2),
                                grid = Grid(dims), bc(1)..., kw...)
        step!(sim, 4000)
        f, c, r = uniform(2), uniform(1), wall_force(sim, (x...) -> true)
        @test abs(r[1] / f[1] - 1) < 0.01
        @test abs(r[1] - f[1]) < abs(c[1] - f[1])
        @test occursin("2 levels", sprint(show, sim))
    end

    @testset "splitting a run does not change it" begin
        ## The values at the interfaces are reused from step to step; `step!` computes them again when it starts
        build() = RefinedSimulation(D2Q9(), (24, 24); collision = rr(0.02), T = Float64, refine = ((1:24, 5:20), (1:24, 8:17)),
                                    velocity = (i, j) -> (0.01sin(2π * j / 24), 0.01cos(2π * i / 24)))
        a, b = step!(build(), 5), step!(step!(build(), 2), 3)
        @test all(velocity(a, l) == velocity(b, l) for l in 0:2)
    end

    @testset "invalid arguments" begin
        make(; dims = (24, 24), refine = ((8:16, 8:16),), collision = rr(0.02), kw...) =
            RefinedSimulation(D2Q9(), dims; refine, collision, kw...)
        @test make() isa RefinedSimulation
        @test make(refine = (8:16, 8:16)) isa RefinedSimulation                       # a single box
        @test_throws "RecursiveRegularized" make(collision = TRT(ν = 0.02))
        @test_throws "RecursiveRegularized" make(collision = BGK(ν = 0.02))
        @test_throws "does not support the keyword sponge" make(sponge = (i, j) -> 1.0)
        @test_throws "does not support the keyword streaming" make(streaming = EsotericPull())
        @test_throws "uniform force" make(force = (i, j) -> (0.0, 0.0))
        @test_throws "refine is empty" make(refine = ())
        @test_throws "tuple of boxes" make(refine = 8:16)
        @test_throws "at least 3 nodes away" make(refine = ((2:16, 8:16),))
        @test_throws "at least 3 nodes away" make(refine = ((8:16, 8:16), (8:12, 9:14)))
        @test_throws "at least 6 nodes wide" make(refine = ((8:12, 8:16),))
        @test_throws "too close to a wall" make(solid = (i, j) -> i == 6)
        @test_throws "too close to a wall" make(solid = (i, j) -> i == 7.25)            # a ghost node of the fine level
        @test_throws "too close to a wall" make(solid = (i, j) -> i == 7.75)            # its outermost layer
        @test_throws "too close to a wall" make(shape = Sphere((6.75, 11.75), 0.2))
        @test_throws "of size (24, 24)" make(shape = Sphere((11.5, 11.5), 1.0), grid = Grid((1, 1)))
        ## Conditions that hold at no fractional coordinate inside the box
        @test_throws "but at no node of the finer level" make(refine = ((6:19, 6:19),), solid = (i, j) -> i in 11:13 && j in 11:13)
        block = make(refine = ((6:19, 6:19),), solid = (i, j) -> 10.5 < i < 13.5 && 10.5 < j < 13.5)
        @test count(issolid(block, 1)) == 36
        @test_throws "covers the whole domain" make(refine = ((1:24, 1:24),))
        @test_throws "must lie inside box 1" make(shape = Sphere((9.0, 12.0), 3.0))
        @test_throws "must be a function" make(velocity = zeros(24, 24, 2))
        sim = make()
        @test_throws "level 2 does not exist" velocity(sim, 2)
        @test_throws "must be a function" wall_force(sim, falses(24, 24))
        @test_throws "non-negative" step!(sim, -1)
        @test step!(sim, 0) === sim
    end
end
