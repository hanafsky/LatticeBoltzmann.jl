# Conduction in solids: `ScalarField(…; conducting, capacity)` and `ThermalFlow(…; solids)` (issue #192). The fuller tables
# are in scripts/87_conjugate_heat.jl.
using LatticeBoltzmann, Test
using LatticeBoltzmann: CONDUCTING, SOLID

# exp(-x²) integrated by Simpson's rule (the complementary error function)
function conjugate_erfc(x)
    x < 0 && return 2 - conjugate_erfc(-x)
    n = 200; h = min(x, 6.0) / n
    return 1 - 2 / sqrt(π) * h / 3 * sum((i in (0, n) ? 1 : isodd(i) ? 4 : 2) * exp(-(i * h)^2) for i in 0:n)
end

@testset "conduction in solids" begin
    ## A solid at 1 touches a fluid at 0. The temperature of the interface, E / (1 + E) with E = √(k C), is 0.8; without
    ## the ratio of the heat capacities it would be 2/3
    @testset "contact of two half-spaces $(nameof(typeof(lattice))) Λ = $Λ" for (lattice, Λ) in
        ((D2Q5(), 1 / 4), (D2Q5(), nothing), (D3Q7(), 1 / 4))

        α = 0.02
        errors = map((25, 50, 100)) do N
            n = 2N + 2
            left(i) = 1 < i <= N + 1
            field = ScalarField(lattice, ntuple(d -> d == 1 ? n : 1, spacedim(lattice)); T = Float64, Λ,
                                κ = (i, _...) -> left(i) ? 4α : α, capacity = (i, _...) -> left(i) ? 4 : 1,
                                solid = (i, _...) -> i <= N + 1 || i == n, conducting = (i, _...) -> left(i),
                                initial = (i, _...) -> left(i) ? 1 : 0, wall_value = (i, _...) -> i == 1 ? 1 : i == n ? 0 : nothing)
            nt = round(Int, 0.01 * N^2 / α)
            step!(field, nt)
            φ = vec(scalar(field))[2:n-1]
            N == 100 && @test (4φ[N] + φ[N+1]) / 5 ≈ 0.8 atol = 1e-4
            maximum(1:2N) do j
                y = (j - N - 0.5) / (2 * sqrt(α * nt))
                abs(φ[j] - (y < 0 ? 1 - conjugate_erfc(-y) / 5 : 0.8 * conjugate_erfc(y)))
            end
        end
        @test errors[1] / errors[2] > 3.6 && errors[2] / errors[3] > 3.6
        @test errors[3] < 5e-4
    end

    @testset "steady layers, conductivity ratio 10⁴, $T" for T in (Float64, Float32)
        N, k, C = 8, (500.0, 0.05), 10.0
        R = N / k[1] + N / k[2]
        φ(i) = i <= N + 1 ? 1 - (i - 1.5) / k[1] / R : (2N + 1.5 - i) / k[2] / R
        solid(i) = 1 < i <= N + 1
        field = ScalarField(D2Q5(), (2N + 2, 1); T, κ = (i, _) -> i <= N + 1 ? k[1] : k[2], capacity = (i, _) -> solid(i) ? C : 1,
                            solid = (i, _) -> i <= N + 1 || i == 2N + 2, conducting = (i, _) -> solid(i),
                            wall_value = (i, _) -> i == 1 ? 1 : i == 2N + 2 ? 0 : nothing, initial = (i, _) -> φ(i))
        step!(field, 100_000)
        @test maximum(i -> abs(scalar(field)[i, 1] - φ(i)), 2:2N+1) < (T == Float64 ? 1e-12 : 2e-5)
        @test -boundary_flux(field)[2N+1, 1] ≈ 1 / R rtol = (T == Float64 ? 1e-10 : 1e-3)
    end

    ## A fluid layer in motion on a solid layer, both walls at cos(κx + ωt): in each layer T = Re[exp(i(κx + ωt)) f(y)] with
    ## f'' = λ² f, λ² = κ² + i (ω + uκ)/α, f and k f' continuous at the interface. Conductivity ratio 100, capacity ratio 10
    @testset "channel with flow, unsteady" begin
        α1, α2, k2 = 0.05, 10, 100
        errors = map((16, 32)) do H
            h, U = H ÷ 2, 20α1 / H
            κ, ω = 2π / H, 20α1 / H^2
            λ1, λ2 = sqrt(κ^2 + im * (ω + U * κ) / α1), sqrt(κ^2 + im * ω / (α1 * α2))
            ## f = cosh(λ1 y) + a sinh(λ1 y) below, cosh(λ2 (H - y)) + b sinh(λ2 (H - y)) above
            c1, s1, c2, s2 = cosh(λ1 * h), sinh(λ1 * h), cosh(λ2 * h), sinh(λ2 * h)
            ## s1 a - s2 b = c2 - c1 and λ1 c1 a + k2 λ2 c2 b = -λ1 s1 - k2 λ2 s2
            det = s1 * k2 * λ2 * c2 + s2 * λ1 * c1
            a = ((c2 - c1) * k2 * λ2 * c2 - s2 * (λ1 * s1 + k2 * λ2 * s2)) / det
            b = (-s1 * (λ1 * s1 + k2 * λ2 * s2) - λ1 * c1 * (c2 - c1)) / det
            f(y) = y < h ? cosh(λ1 * y) + a * sinh(λ1 * y) : cosh(λ2 * (H - y)) + b * sinh(λ2 * (H - y))
            φ(i, j, t) = real(cis(κ * i + ω * t) * f(j - 1.5))
            fluid(j) = 1 < j <= h + 1
            field = ScalarField(D2Q5(), (H, H + 2); T = Float64, κ = (i, j) -> fluid(j) ? α1 : α1 * k2,
                                capacity = (i, j) -> fluid(j) ? 1 : k2 / α2, solid = (i, j) -> !fluid(j),
                                conducting = (i, j) -> h + 1 < j < H + 2, velocity = (U, 0), initial = (i, j) -> φ(i, j, 0),
                                wall_value = (i, j) -> j in (1, H + 2) ? cos(κ * i) : nothing)
            nt = round(Int, 2π / ω)
            for n in 1:nt
                set_wall_value!(field, (i, j) -> j in (1, H + 2) ? cos(κ * i + ω * (n - 0.5)) : nothing)
                step!(field)
            end
            exact = [φ(i, j, nt) for i in 1:H, j in 2:H+1]
            sqrt(sum(abs2, scalar(field)[:, 2:H+1] - exact) / sum(abs2, exact))
        end
        @test errors[1] / errors[2] > 3.4
        @test errors[2] < 1.2e-2
    end

    ## House, Beckermann & Smith (1990), Table 2: a conducting square of half the width in the middle of a cavity
    ## with a hot and a cold side wall, Pr = 0.71
    @testset "cavity with a conducting square Ra = $Ra k = $k" for (Ra, k, Nu, H, nsteps) in
        ((0, 0.2, 0.7069, 32, 10_000), (0, 5, 1.4138, 32, 6000), (1e5, 0.2, 4.6257, 64, 50_000), (1e5, 5, 4.3221, 64, 50_000))

        N, Pr = H + 2, 0.71
        ν = Ra == 0 ? 0.05 : 0.1 * H * sqrt(Pr / Ra)
        κ = ν / Pr
        wall(i, j) = i in (1, N) || j in (1, N)
        block(i, j) = H ÷ 4 + 1 < i <= 3H ÷ 4 + 1 && H ÷ 4 + 1 < j <= 3H ÷ 4 + 1
        sim = Simulation(D2Q9(), (N, N); T = Float64, collision = TRT(ν = ν), solid = (i, j) -> wall(i, j) || block(i, j),
                         force = zeros(N, N, 2))
        tf = ThermalFlow(sim; κ, gravity = (0, -Ra * ν * κ / H^3), T_ref = 0.5, initial = (i, j) -> 1 - (i - 1.5) / H,
                         boundaries = (((i, j) -> i == 1) => WallTemperature(1), ((i, j) -> i == N) => WallTemperature(0)),
                         solids = block => SolidMaterial(conductivity = k, heat_capacity = 1))
        step!(tf, nsteps)
        hot, cold = nusselt(tf, (i, j) -> i == 1; L = H, ΔT = 1), nusselt(tf, (i, j) -> i == N; L = H, ΔT = 1)
        @test hot ≈ Nu rtol = 0.01
        @test hot ≈ -cold rtol = 1e-3
        @test abs(heat_flux(tf, block)) < 1e-3 * abs(heat_flux(tf, (i, j) -> i == 1))
    end

    ## A channel with inlet and outlet and a heated block on the lower wall. In every step the heat of the solid and that of
    ## the fluid change by exactly what is generated and what crosses the boundaries
    heated_channel(T; C = 2, kw...) = begin
        nx, ny = 32, 14
        wall(i, j) = j == 1 || j == ny
        block(i, j) = 9 <= i <= 16 && 2 <= j <= 6
        sim = Simulation(D2Q9(), (nx, ny); T, collision = TRT(ν = 0.05), solid = (i, j) -> wall(i, j) || block(i, j),
                         velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.04, 0.0) : nothing,
                         density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing, outflow = AveragedOutflow())
        inlet, outlet = ((i, j) -> i == 1), ((i, j) -> i == nx)
        q = 1e-3
        tf = ThermalFlow(sim; κ = 0.05, initial = 20.0,
                         boundaries = (inlet => InletTemperature(20.0), outlet => OutletZeroGradient()),
                         solids = block => SolidMaterial(conductivity = 20, heat_capacity = C, heat_source = q), kw...)
        return tf, block, inlet, outlet, 40q
    end

    @testset "heat balance of solid and fluid" begin
        tf, block, inlet, outlet, Q = heated_channel(Float64)
        inside = [block(i, j) for i in 1:32, j in 1:14]
        fluid = .!issolid(tf.flow)
        heat() = (φ = temperature(tf) .- 20; (2 * sum(φ[inside]), sum(φ[fluid])))
        step!(tf, 50)
        for _ in 1:20
            q, through = heat_flux(tf, block), heat_flux(tf, inlet) + heat_flux(tf, outlet)
            before = heat()
            step!(tf)
            after = heat()
            @test after[1] - before[1] ≈ Q - q atol = 1e-11
            @test after[2] - before[2] ≈ q + through atol = 1e-11
        end
        step!(tf, 40_000)
        @test heat_flux(tf, block) ≈ Q rtol = 1e-6
        @test -heat_flux(tf, inlet) - heat_flux(tf, outlet) ≈ Q rtol = 1e-6
        ## 8 links on the top and 5 on each side
        @test nusselt(tf, block; L = 5, ΔT = 1) ≈ Q / 18 * 5 / 0.05 rtol = 1e-6
        ## the outputs include the solid, whose hottest node is the hottest of all
        hot = maximum_temperature(tf)
        @test block(Tuple(hot.index)...) && hot.value == maximum(temperature(tf)[inside]) == maximum_temperature(tf, block).value
        @test mean_temperature(tf, block) ≈ sum(temperature(tf)[inside]) / 40
        @test mean_temperature(tf) ≈ sum(temperature(tf)[fluid.|inside]) / count(fluid .| inside)
        @test all(==(20), temperature(tf)[.!(fluid .| inside)])
        @test occursin("conducting solids", sprint(show, tf)) && occursin("conducting solids", sprint(show, tf.field))
        @test issolid(tf.field) == issolid(tf.flow) .& .!inside
        ## the links between selected solids are inside the selection
        @test heat_flux(tf, issolid(tf.flow)) ≈ Q rtol = 1e-6
    end

    @testset "the steady state does not depend on the heat capacity of the solid" begin
        N = 8
        steady(C, Λ) = begin
            solid(i) = N + 1 < i <= 2N + 1
            field = ScalarField(D2Q5(), (3N + 2, 1); T = Float64, Λ, κ = (i, _) -> solid(i) ? 5.0 : 0.1,
                                solid = (i, _) -> i == 1 || i == 3N + 2 || solid(i), conducting = (i, _) -> solid(i),
                                capacity = (i, _) -> solid(i) ? C : 1.0, source = (i, _) -> solid(i) ? 1e-3 : 0.0,
                                wall_value = (i, _) -> i == 1 ? 0.0 : i == 3N + 2 ? 1.0 : nothing)
            scalar(step!(field, round(Int, 40_000 * max(C, 1))))
        end
        ## with BGK as long as C₀ stays the same
        for Λ in (1 / 4, nothing)
            @test steady(5.0, Λ) ≈ steady(1.0, Λ) rtol = 1e-11
        end
        ## a capacity below that of the fluid changes C₀; with TRT the solution stays
        @test steady(0.5, 1 / 4) ≈ steady(1.0, 1 / 4) rtol = 1e-11
        @test maximum(abs, steady(0.5, nothing) - steady(1.0, nothing)) > 1e-4
    end

    ## `C₀` below the capacity of the fluid: a wave in a flow decays with the diffusivity κ (1 - u² / (C₀ c_s²))
    @testset "diffusivity along the flow with a small C₀" begin
        n, κ, u, nt = 64, 0.05, 0.1, 2000
        ## a row of fluid (j = 1) and a row of solid (j = 3) that only sets C₀, with insulated walls between them
        wave(C₀, nt) = step!(ScalarField(D2Q5(), (n, 4); T = Float64, κ, velocity = (u, 0.0), solid = (i, j) -> j > 1,
                                         conducting = (i, j) -> j == 3, capacity = (i, j) -> j == 3 ? C₀ : 1.0,
                                         initial = (i, j) -> j == 1 ? cos(2π * i / n) : 0.0), nt)
        for C₀ in (1.0, 0.5, 0.2)
            φ = scalar(wave(C₀, nt))[:, 1]
            amplitude = abs(sum(φ[i] * cis(2π * i / n) for i in 1:n)) * 2 / n
            @test -log(amplitude) / (nt * (2π / n)^2) ≈ κ * (1 - 3u^2 / C₀) rtol = 0.01
        end
        @test_logs (:warn, r"the smallest heat capacity is 0.02 times that of the fluid") wave(0.02, 0)
    end

    ## The heat of one step is far below the last digit of C φ in single precision
    @testset "single precision with a large heat capacity" begin
        N, C, α = 8, 3000.0, 0.05
        run(T) = begin
            solid(i) = N + 1 < i <= 2N + 1
            field = ScalarField(D2Q5(), (3N + 2, 1); T, κ = (i, _) -> solid(i) ? 1e3 * α : α, capacity = (i, _) -> solid(i) ? C : 1.0,
                                solid = (i, _) -> i == 1 || i == 3N + 2 || solid(i), conducting = (i, _) -> solid(i),
                                wall_value = (i, _) -> i in (1, 3N + 2) ? 0.0 : nothing, source = (i, _) -> solid(i) ? α / N^2 : 0.0)
            scalar(step!(field, 1_000_000))
        end
        a, b = run(Float64), run(Float32)
        @test maximum(a) > 0.2
        @test maximum(abs, a - b) < 1e-5 * maximum(a)
    end

    @testset "capacity 1 everywhere equals a diffusivity per node $T Λ = $Λ" for (T, Λ) in ((Float64, 1 / 4), (Float32, nothing))
        dims = (16, 10)
        kw = (; κ = (i, j) -> 0.05 + 0.01j, Λ, T, reference = 1, velocity = (0.04, 0.0), solid = (i, j) -> j == 1 || j == 10,
              initial = (i, j) -> 1 + 0.3 * sin(2π * i / 16), source = (i, j) -> 1e-5 * i,
              wall_value = (i, j) -> j == 1 ? 1.2 : nothing, wall_flux = (i, j) -> j == 10 ? 1e-3 : nothing,
              inflow = (i, j) -> i == 1 ? 1.1 : nothing, outflow = (i, j) -> i == 16)
        for advect_deviation in (false, true)
            a = ScalarField(D2Q5(), dims; kw..., advect_deviation)
            b = ScalarField(D2Q5(), dims; kw..., advect_deviation, capacity = ones(dims))
            for f in (a, b)
                step!(f, 50); set_source!(f, 1e-4); set_scalar!(f, scalar(f) .+ T(0.1)); set_wall_value!(f, (i, j) -> j == 1 ? 1.3 : nothing)
                set_inflow!(f, 1.05); step!(f, 50)
            end
            @test maximum(abs, scalar(a) - scalar(b)) < 200eps(T)
            @test maximum(abs, boundary_flux(a) - boundary_flux(b)) < 200eps(T)
        end
        ## all capacities scaled by 3: κ, the source and the fluxes scale with them
        a = ScalarField(D2Q5(), dims; kw...)
        b = ScalarField(D2Q5(), dims; kw..., κ = (i, j) -> 3 * (0.05 + 0.01j), capacity = fill(3, dims), source = (i, j) -> 3e-5 * i,
                        wall_flux = (i, j) -> j == 10 ? 3e-3 : nothing)
        step!(a, 100); step!(b, 100)
        @test scalar(a) ≈ scalar(b) rtol = 200eps(T)
        @test 3boundary_flux(a) ≈ boundary_flux(b) rtol = 1000eps(T)
    end

    @testset "setting and reading the scalar" begin
        block(i, j) = 3 <= i <= 5 && 3 <= j <= 6
        φ₀(i, j) = 2 + 0.1i - 0.05j
        make(; kw...) = ScalarField(D2Q5(), (8, 8); T = Float64, κ = (i, j) -> block(i, j) ? 3.0 : 0.1, solid = block,
                                    conducting = block, capacity = (i, j) -> block(i, j) ? 7.0 : 1.0, source = 1e-3, initial = φ₀, kw...)
        for kw in ((;), (; reference = 2.0, advect_deviation = true), (; nonequilibrium = false))
            field = make(; kw...)
            @test scalar(field) ≈ [φ₀(i, j) for i in 1:8, j in 1:8] rtol = 1e-14
            @test diffusivity(field) == [block(i, j) ? 3.0 : 0.1 for i in 1:8, j in 1:8]
            step!(field, 10)
            C = [block(i, j) ? 7.0 : 1.0 for i in 1:8, j in 1:8]
            @test sum(C .* scalar(field)) ≈ sum(C[i, j] * φ₀(i, j) for i in 1:8, j in 1:8) + 10 * 64e-3 rtol = 1e-13
            target = scalar(field) .^ 2
            @test scalar(set_scalar!(field, target)) ≈ target rtol = 1e-14
        end
    end

    ## `ThermalFlow` with solids against the coupling written by hand, and buoyancy in the fluid only
    @testset "coupling with buoyancy" begin
        N, κ, gβ = 18, 0.06, 1e-4
        wall(i, j) = i in (1, N) || j in (1, N)
        block(i, j) = 6 <= i <= 10 && 8 <= j <= 12
        flow() = Simulation(D2Q9(), (N, N); T = Float64, collision = TRT(ν = 0.05), solid = (i, j) -> wall(i, j) || block(i, j),
                            force = zeros(N, N, 2))
        hot(i, j) = i == 1
        a = ThermalFlow(flow(); κ, gravity = (0, -gβ), T_ref = 0.5, solids = block => SolidMaterial(conductivity = 4, heat_capacity = 3),
                        boundaries = (hot => WallTemperature(1), ((i, j) -> i == N) => WallTemperature(0)))
        sim = flow()
        field = ScalarField(sim; κ = (i, j) -> block(i, j) ? 4κ : κ, conducting = block, capacity = (i, j) -> block(i, j) ? 3 : 1,
                            initial = 0.5, reference = 0.5, advect_deviation = true,
                            wall_value = (i, j) -> i == 1 ? 1 : i == N ? 0 : nothing)
        F = zeros(N, N, 2)
        for _ in 1:300
            F[:, :, 2] .= gβ .* (scalar(field) .- 0.5) .* .!issolid(sim)
            set_force!(sim, F); step!(sim); step!(field, sim)
        end
        step!(a, 300)
        @test temperature(a) ≈ scalar(field) rtol = 1e-12
        @test velocity(a.flow) ≈ velocity(sim) rtol = 1e-10
        @test maximum(abs, velocity(sim)) > 1e-4
        ## the second form takes a field with conducting solids
        b = ThermalFlow(sim, field; gravity = (0, -gβ), T_ref = 0.5)
        @test nusselt(b, hot; L = 16, ΔT = 1) ≈ nusselt(a, hot; L = 16, ΔT = 1) rtol = 1e-9
        @test step!(b, 2) === b
        uneven = ScalarField(sim; κ = (i, j) -> 0.01i, conducting = block)
        @test_throws "uniform diffusivity and the heat capacity 1 in the fluid" ThermalFlow(sim, uneven)
        @test_throws "built from another Simulation" step!(field, flow())
        @test_throws "was not built from this Simulation" ThermalFlow(flow(), field)
    end

    @testset "the solids are at rest" begin
        N = 12
        wall(i, j) = i in (1, N) || j in (1, N)
        block(i, j) = 5 <= i <= 7 && 5 <= j <= 7
        lid(i, j) = j == N ? (0.05, 0.0) : nothing
        flow(v) = Simulation(D2Q9(), (N, N); T = Float64, collision = TRT(ν = 0.05), solid = (i, j) -> wall(i, j) || block(i, j),
                             wall_velocity = v)
        kw = (; κ = 0.05, solids = block => SolidMaterial(conductivity = 5, heat_capacity = 2), initial = 0.0,
              boundaries = ((i, j) -> j == N) => WallTemperature(1))
        tf = ThermalFlow(flow(lid); kw...)
        step!(tf, 20)                                      # a moving lid elsewhere is fine
        moving(i, j) = block(i, j) ? (0.01, 0.0) : nothing
        @test_throws "conducting solids must be at rest" ThermalFlow(flow(moving); kw...)
        set_wall_velocity!(tf.flow, moving)
        T = temperature(tf)
        @test_throws "conducting solids must be at rest" step!(tf)
        @test_throws "conducting solids must be at rest" step!(tf.field, tf.flow)
        @test tf.flow.nsteps == 20 && temperature(tf) == T
        ## whatever a velocity array holds in the solid does not count
        media = (; T = Float64, κ = 0.05, solid = block, conducting = block, initial = (i, j) -> i)
        a, b = ScalarField(D2Q5(), (N, N); media...), ScalarField(D2Q5(), (N, N); media...)
        u = fill(0.03, N, N, 2)
        v = copy(u); v[5:7, 5:7, :] .= NaN
        @test scalar(step!(a, u, 5)) == scalar(step!(b, v, 5))
        @test all(isfinite, scalar(b))
    end

    @testset "streaming in place and a moving lid" begin
        N = 12
        block(i, j) = 5 <= i <= 7 && 5 <= j <= 7
        a, b = map((TwoGrid(), EsotericPull())) do streaming
            sim = Simulation(D2Q9(), (N, N); T = Float64, streaming, collision = TRT(ν = 0.05), force = zeros(N, N, 2),
                             solid = (i, j) -> i in (1, N) || j in (1, N) || block(i, j), wall_velocity = (i, j) -> j == N ? (0.05, 0.0) : nothing)
            step!(ThermalFlow(sim; κ = 0.05, gravity = (0, -1e-4), T_ref = 0.0, boundaries = ((i, j) -> j == N) => WallTemperature(1),
                              solids = block => SolidMaterial(conductivity = 5, heat_capacity = 2, heat_source = 1e-4)), 101)
        end
        @test temperature(a) ≈ temperature(b) rtol = 1e-12
        @test velocity(a.flow) ≈ velocity(b.flow) rtol = 1e-11
        @test temperature(a)[6, 6] > 1e-3
        set_wall_velocity!(b.flow, (i, j) -> block(i, j) ? (0.01, 0.0) : nothing)
        @test_throws "conducting solids must be at rest" step!(b)
    end

    @testset "turbulent Prandtl number $(nameof(Model))" for Model in (Smagorinsky, WALE)
        N = 12
        wall(i, j) = j in (1, N)
        block(i, j) = 4 <= i <= 6 && 5 <= j <= 7
        sim = Simulation(D2Q9(), (N, N); T = Float64, collision = Model(TRT(ν = 0.01); C = 0.5), solid = (i, j) -> wall(i, j) || block(i, j),
                         velocity = (i, j) -> (0.05 * sin(2π * j / N), 0.05 * sin(2π * i / N)))
        tf = ThermalFlow(sim; κ = 0.01, Pr_t = 0.85, initial = 0.0, boundaries = ((i, j) -> j == 1) => WallTemperature(1),
                         solids = block => SolidMaterial(conductivity = 30, heat_capacity = 5))
        @test all(≈(0.3), diffusivity(tf.field)[4:6, 5:7])
        step!(tf, 20)
        k = diffusivity(tf.field)
        @test all(≈(0.3), k[4:6, 5:7])
        @test maximum(k[1:3, 2:N-1]) > 0.0101
        @test nusselt(tf, (i, j) -> j == 1; L = 1, ΔT = 1) ≈ heat_flux(tf, (i, j) -> j == 1) / (0.01 * N)
    end

    @testset "materials" begin
        m = SolidMaterial(conductivity = 390, heat_capacity = 0.58)
        @test (m.conductivity, m.heat_capacity, m.heat_source, m.units) == (390.0, 0.58, 0.0, false)
        @test SolidMaterial(conductivity = 1, density = 2, specific_heat = 3).heat_capacity == 6
        @test sprint(show, m) == "SolidMaterial(conductivity = 390.0, heat_capacity = 0.58)"
        for kw in ((;), (; density = 1), (; specific_heat = 1), (; heat_capacity = 1, density = 1),
                   (; heat_capacity = 1, density = 1, specific_heat = 1))
            @test_throws "either as heat_capacity (per volume) or as density and specific_heat" SolidMaterial(; conductivity = 1, kw...)
        end
        for bad in (0, -1, NaN, Inf)
            @test_throws "must be positive and finite" SolidMaterial(conductivity = bad, heat_capacity = 1)
            @test_throws "must be positive and finite" SolidMaterial(conductivity = 1, heat_capacity = bad)
        end
        @test_throws "heat source of a solid must be finite" SolidMaterial(conductivity = 1, heat_capacity = 1, heat_source = NaN)
    end

    ## Two halves of a wall in SI units: the same as with the ratios computed by hand
    @testset "physical units" begin
        N = 8
        uc = UnitConverter(D2Q9(); L = 0.01, U = 0.005, ν = 1.5e-5, ρ = 1.2, N, τ = 1.0, c_p = 1005.0)
        plate(i, j) = 2 <= j <= 5
        flow() = Simulation(D2Q9(), (2, N + 2); T = Float64, collision = TRT(ν = viscosity(uc)), solid = (i, j) -> j == 1 || j == N + 2 || plate(i, j))
        kw = (; initial = 20.0, boundaries = ((i, j) -> j == N + 2) => WallTemperature(20.0))
        a = ThermalFlow(flow(), uc; κ = 2.1e-5, kw...,
                        solids = plate => SolidMaterial(conductivity = 0.2, density = 3.0, specific_heat = 900.0, heat_source = 1e4))
        κ = scalar_parameters(uc, 2.1e-5).κ
        c = 1.2 * 1005.0
        b = ThermalFlow(flow(); κ, kw..., solids = plate => SolidMaterial(conductivity = 0.2 / (2.1e-5 * c), heat_capacity = 2700 / c,
                                                                         heat_source = 1e4 / c * uc.Δt))
        step!(a, 400); step!(b, 400)
        @test temperature(a) ≈ temperature(b) rtol = 1e-13
        ## steady: q = 1e4 W/m³ over a plate of 5 mm leaves through 5 mm of air
        step!(a, 60_000)
        @test to_physical(uc, :heat_flow, heat_flux(a, plate)) ≈ 1e4 * 0.005 * 2 * uc.Δx rtol = 1e-6
        T0 = 20 + 1e4 * 0.005 * (0.005 / (2.1e-5 * c) + 0.005 / 2 / 0.2)       # at the insulated side of the plate
        @test maximum_temperature(a).value ≈ T0 rtol = 2e-3
        nocp = UnitConverter(D2Q9(); L = 0.01, U = 0.005, ν = 1.5e-5, ρ = 1.2, N, τ = 1.0)
        @test_throws "need the heat capacity ρ c_p of the fluid" ThermalFlow(flow(), nocp; κ = 2.1e-5, kw...,
                                                                             solids = plate => SolidMaterial(conductivity = 1, heat_capacity = 1))
    end

    @testset "inlets next to a conducting wall" begin
        nx, ny = 12, 8
        plate(i, j) = j == 1 && 1 < i < nx
        make(conducting) = ScalarField(D2Q5(), (nx, ny); κ = 0.1, T = Float64, solid = (i, j) -> j in (1, ny), conducting,
                                       velocity = (0.02, 0.0), inflow = (i, j) -> i == 1 ? 1.0 : nothing, outflow = (i, j) -> i == nx)
        @test step!(make(plate), 10) isa ScalarField
        ## conducting from the outlet back to the inlet across the periodic edge
        @test_logs (:warn, r"both end planes of axis 1") make((i, j) -> j == 1)
        @test_throws "is a plain fluid node or conducting solid" ScalarField(
            D2Q5(), (nx, ny); κ = 0.1, solid = (i, j) -> j == 1 || j == ny || i == nx, conducting = (i, j) -> i == nx && 1 < j < ny,
            inflow = (i, j) -> i == 1 ? 1.0 : nothing)
    end

    @testset "argument checks" begin
        block(i, j) = 4 <= i <= 5 && 4 <= j <= 5
        solid(i, j) = j == 1 || block(i, j)
        make(; kw...) = ScalarField(D2Q5(), (8, 8); κ = 0.1, solid, kw...)
        @test make(; conducting = block).relaxation.Λ == 1 / 4         # TRT by default where solids conduct
        @test make(; conducting = block, Λ = nothing).relaxation.Λ === nothing
        @test LatticeBoltzmann._is_bgk(make().relaxation)
        @test count(==(CONDUCTING), make(; conducting = block).flags) == 4
        @test_throws "conducting selects no solid node" make(; conducting = (i, j) -> j == 8)
        @test_throws "conducting must give true, false or nothing" make(; conducting = (i, j) -> 1)
        @test_throws "conducting must be an array of the size (8, 8)" make(; conducting = falses(8, 7))
        @test_throws "capacity must be an array of the size (8, 8)" make(; capacity = 2.0)
        for bad in (0, -1, NaN, Inf, nothing)
            @test_throws "heat capacity must be a positive number" make(; capacity = (i, j) -> i == 3 ? bad : 1)
        end
        @test make(; capacity = (i, j) -> j == 1 ? NaN : 1) isa ScalarField       # not looked at on thermal walls
        @test_throws "a conducting solid node, where the scalar is solved" make(; conducting = block, wall_value = (i, j) -> 1.0)
        field = make(; conducting = block, wall_value = 1.0, T = Float64)          # a number: all the thermal walls
        @test_throws "a conducting solid node, where the scalar is solved" set_wall_flux!(field, (i, j) -> 1.0)
        @test_throws "shape) cannot be combined with conducting solids" ScalarField(
            D2Q5(), (8, 8); κ = 0.1, shape = Sphere((4.0, 4.0), 2.0), capacity = ones(8, 8))
        ## the systems that do not know of conducting solids
        @test_throws "PoissonSolver(field) does not support a ScalarField with conducting solids" PoissonSolver(field; wall_value = 0.0)
        poisson = PoissonSolver(ScalarField(D2Q5(), (8, 8); κ = 0.1, T = Float64, solid); wall_value = 0.0)
        @test_throws "NernstPlanckPoisson does not support a ScalarField with conducting solids" NernstPlanckPoisson((field => 1,), poisson)
        @test_throws "ButlerVolmerElectrode does not support a ScalarField with conducting solids" ButlerVolmerElectrode(;
            oxidized = field, reduced = 1.0, nodes = (i, j) -> j == 1, exchange_current = 1e-3)

        sim = Simulation(D2Q9(), (8, 8); collision = TRT(ν = 0.1), solid)
        m = SolidMaterial(conductivity = 2, heat_capacity = 2)
        tf(solids; kw...) = ThermalFlow(sim; κ = 0.1, solids, kw...)
        @test tf(()).field.capacity === nothing && tf(()).field.flags === sim.flags
        @test tf([block => m]) isa ThermalFlow
        ## a later pair overrides an earlier one
        @test diffusivity(tf((block => m, ((i, j) -> i == 4 && block(i, j)) => SolidMaterial(conductivity = 7, heat_capacity = 1))).field)[4:5, 4] ≈
              [0.7, 0.2]
        @test_throws "solids must be pairs selector => SolidMaterial" tf(block => 2.0)
        @test_throws "solids must be pairs selector => SolidMaterial" tf(m)
        @test_throws "selects no solid node" tf(((i, j) -> j == 8) => m)
        @test_throws "the name of a CAD region selects only the solid nodes next to its surface" tf("fin" => m)
        @test_throws "a conducting solid node, where the scalar is solved" tf(block => m; boundaries = solid => WallTemperature(1))
        @test tf(block => m; boundaries = solid => Insulated()) isa ThermalFlow
        dsim = DistributedSimulation(D2Q9(), (8, 8); collision = TRT(ν = 0.1), solid, comm = LocalExchange(), halo = :all)
        @test_throws "conduction in solids (solids) is not supported on a DistributedSimulation" ThermalFlow(dsim; κ = 0.1, solids = block => m)
        @test_throws "conduction in solids (capacity, conducting) is not supported" ScalarField(dsim; κ = 0.1, conducting = block)
        @test ThermalFlow(dsim; κ = 0.1) isa DistributedThermalFlow
        uc = UnitConverter(D2Q9(); L = 0.01, U = 0.005, ν = 1.5e-5, ρ = 1.2, N = 6, τ = 1.0, c_p = 1005.0)
        @test_throws "conduction in solids (solids) is not supported on a DistributedSimulation" ThermalFlow(dsim, uc; κ = 2e-5, initial = 20.0, solids = block => m)
        @test_throws "shape) cannot be combined with conducting solids" tf(block => m; shape = Sphere((4.0, 4.0), 2.0))
    end
end
