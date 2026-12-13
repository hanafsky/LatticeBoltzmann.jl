# Boundary conditions (#102) and source term (#103) of ScalarField. Explorations and tables:
# scripts/32_scalar_boundaries.jl, scripts/33_scalar_source.jl, scripts/34_boussinesq_wall_value.jl.

using LatticeBoltzmann, Test

# A 1D problem on an (N + 2) × 1 lattice (periodic in y): walls at i = 1 and i = N + 2, fluid i = 2 … N + 1,
# the walls halfway at x = 0 and x = N with x = i - 1.5.
walls1d(N) = (i, j) -> i == 1 || i == N + 2
xs1d(N) = (2:N+1) .- 1.5

# Run until the largest change over `chunk` steps is below `tol`. `update!` runs before every step.
function run_steady!(field; tol = 1e-13, chunk = 500, maxsteps = 1_000_000, update! = nothing)
    φold = scalar(field)
    for _ in 1:chunk:maxsteps
        for _ in 1:chunk
            update! === nothing || update!(field)
            step!(field)
        end
        φ = scalar(field)
        maximum(abs, φ .- φold) < tol && return field
        φold = φ
    end
    error("not steady after $maxsteps steps")
end

order(e1, e2) = log2(e1 / e2)

function exponential_error(N; Pe = 4.0, κ = 0.05)
    U = Pe * κ / N
    field = ScalarField(D2Q5(), (N + 2, 1); κ, T = Float64, solid = walls1d(N), velocity = (U, 0.0),
                        wall_value = (i, j) -> i == 1 ? 1.0 : 0.0)
    run_steady!(field)
    x = xs1d(N)
    return maximum(abs, scalar(field)[2:N+1, 1] .- @.((exp(Pe * x / N) - exp(Pe)) / (1 - exp(Pe))))
end

function inflow_exponential_error(N; Pe = 4.0, κ = 0.05)
    L = N + 1
    field = ScalarField(D2Q5(), (N + 2, 1); κ, T = Float64, solid = (i, j) -> i == N + 2,
                        velocity = (Pe * κ / L, 0.0), wall_value = (i, j) -> 0.0,
                        inflow = (i, j) -> i == 1 ? 1.0 : nothing)
    run_steady!(field)
    x = (1:N+1) .- 0.5   # the inflow value is fixed half a spacing outside the inflow node i = 1
    return maximum(abs, scalar(field)[1:N+1, 1] .- @.((exp(Pe * x / L) - exp(Pe)) / (1 - exp(Pe))))
end

function cosh_error(N; mL = 4.0, κ = 0.1)
    λ = (mL / N)^2 * κ
    field = ScalarField(D2Q5(), (N + 2, 1); κ, T = Float64, solid = walls1d(N), wall_value = (i, j) -> 1.0,
                        initial = 1.0, source = zeros(N + 2, 1))
    run_steady!(field; tol = 1e-14, update! = f -> set_source!(f, -λ .* scalar(f)))
    x, m = xs1d(N), sqrt(λ / κ)
    return maximum(abs, scalar(field)[2:N+1, 1] .- @.(cosh(m * (x - N / 2)) / cosh(m * N / 2)))
end

function advected_sine_error(N; κ = 0.05, Pe = 4.0, Λ = nothing)
    k, u = 2π / N, Pe * κ / N
    λ = κ * k^2
    tend = round(Int, 0.5 / (κ * k^2))
    field = ScalarField(D2Q5(), (N, 1); κ, Λ, T = Float64, velocity = (u, 0.0),
                        initial = (i, j) -> sin(k * (i - 1)), source = (i, j) -> -λ * sin(k * (i - 1)))
    for _ in 1:tend
        set_source!(field, -λ .* scalar(field))
        step!(field)
    end
    decay = exp(-(κ * k^2 + λ) * tend)
    exact = [sin(k * (i - 1 - u * tend)) * decay for i in 1:N]
    return maximum(abs, scalar(field)[:, 1] .- exact) / decay
end

@testset "ScalarField: boundary conditions and source" begin
    @testset "boundary arrays without boundaries and a zero source give the same result" begin
        ## Through the general kernel with every link plain, and with a source of zero
        kw = (; κ = 0.07, Λ = 1 / 4, T = Float64, solid = (i, j) -> j == 1 || (i - 8)^2 + (j - 9)^2 < 6,
              velocity = (i, j) -> (0.03 * sin(2π * j / 16), 0.02), initial = (i, j) -> sin(2π * i / 16))
        plain = step!(ScalarField(D2Q5(), (16, 16); kw...), 50)
        none = step!(ScalarField(D2Q5(), (16, 16); kw..., wall_value = (i, j) -> nothing), 50)
        zero_source = step!(ScalarField(D2Q5(), (16, 16); kw..., source = 0.0), 50)
        @test none.boundary !== nothing && plain.boundary === nothing
        @test scalar(none) == scalar(plain)
        @test scalar(zero_source) == scalar(plain)
        @test occursin("+ boundaries", sprint(show, none))
        @test occursin("+ source", sprint(show, zero_source))
    end

    @testset "fixed values: linear profile between two walls $(nameof(typeof(lat))) Λ = $Λ" for
        lat in (D2Q5(), D2Q9(), D3Q7()), Λ in (nothing, 1 / 4)

        N = 12
        D = spacedim(lat)
        dims = (N + 2, ntuple(_ -> 1, D - 1)...)
        field = ScalarField(lat, dims; κ = 0.1, Λ, T = Float64, solid = (I...) -> I[1] == 1 || I[1] == N + 2,
                            wall_value = (I...) -> I[1] == 1 ? 1.0 : 0.0, reference = 0.5)
        run_steady!(field)
        φ = scalar(field)[2:N+1, ntuple(_ -> 1, D - 1)...]
        @test maximum(abs, φ .- (1 .- xs1d(N) ./ N)) < 1e-12
        ## The flux through each wall is κ ΔT / L, entering on the hot side and leaving on the cold side
        fl = boundary_flux(field)
        @test fl[2, ntuple(_ -> 1, D - 1)...] ≈ 0.1 / N rtol = 1e-10
        @test fl[N+1, ntuple(_ -> 1, D - 1)...] ≈ -0.1 / N rtol = 1e-10
    end

    @testset "fixed values with advection: second order" begin
        e32, e64 = exponential_error(32), exponential_error(64)
        @test e64 < 1e-3
        @test order(e32, e64) > 1.85
    end

    @testset "given flux: linear profile $(nameof(typeof(lat)))" for lat in (D2Q5(), D2Q9(), D3Q7())
        N, j, κ = 12, 1e-3, 0.1
        D = spacedim(lat)
        dims = (N + 2, ntuple(_ -> 1, D - 1)...)
        field = ScalarField(lat, dims; κ, T = Float64, solid = (I...) -> I[1] == 1 || I[1] == N + 2,
                            wall_value = (I...) -> I[1] == N + 2 ? 0.0 : nothing,
                            wall_flux = (I...) -> I[1] == 1 ? j : nothing)
        run_steady!(field)
        φ = scalar(field)[2:N+1, ntuple(_ -> 1, D - 1)...]
        @test maximum(abs, φ .- j .* (N .- xs1d(N)) ./ κ) < 1e-10 * j * N / κ
        fl = boundary_flux(field)
        @test fl[2, ntuple(_ -> 1, D - 1)...] ≈ j rtol = 1e-12
        @test fl[N+1, ntuple(_ -> 1, D - 1)...] ≈ -j rtol = 1e-8
    end

    @testset "uniform source between fixed walls: exact parabola at Λ = 3/16" begin
        N, κ, S = 10, 0.1, 1e-4
        field = ScalarField(D2Q5(), (N + 2, 1); κ, Λ = 3 / 16, T = Float64, solid = walls1d(N),
                            wall_value = (i, j) -> 0.0, source = S)
        run_steady!(field; tol = 1e-16)
        x = xs1d(N)
        exact = @. S * x * (N - x) / (2κ)
        @test maximum(abs, scalar(field)[2:N+1, 1] .- exact) < 1e-10 * maximum(exact)
        ## Steady: everything produced leaves through the walls
        @test sum(boundary_flux(field)) ≈ -S * N rtol = 1e-8
    end

    @testset "first-order reaction: steady cosh profile, second order" begin
        e32, e64 = cosh_error(32), cosh_error(64)
        @test e64 < 5e-4
        @test order(e32, e64) > 1.85
    end

    @testset "first-order reaction with advection: second order Λ = $Λ" for Λ in (nothing, 1 / 4)
        e32, e64 = advected_sine_error(32; Λ), advected_sine_error(64; Λ)
        @test e64 < 1e-3
        @test order(e32, e64) > 1.9
    end

    @testset "source changing in time: trapezoidal rule" begin
        S(n) = 1e-3 * sin(0.3 * n)
        field = ScalarField(D2Q5(), (4, 4); κ = 0.1, T = Float64, source = S(0), initial = 0.2)
        @test scalar(field) ≈ fill(0.2, 4, 4) atol = 1e-15
        for n in 1:40
            set_source!(field, S(n))
            step!(field)
        end
        trapezoid = 0.2 + S(0) / 2 + sum(S, 1:39) + S(40) / 2
        @test all(≈(trapezoid; atol = 1e-15), scalar(field))
    end

    @testset "scalar(field) right after construction and after set_source!" begin
        init = (i, j) -> 0.3 + 0.1 * sin(2π * i / 8)
        for source in (0.01, (i, j) -> 1e-3 * j, rand(8, 8))
            field = ScalarField(D2Q5(), (8, 8); κ = 0.1, T = Float64, initial = init, source,
                                solid = (i, j) -> j == 8)
            φ0 = scalar(field)
            @test φ0[:, 1:7] ≈ [init(i, j) for i in 1:8, j in 1:7] atol = 1e-15
            @test all(==(0), φ0[:, 8])
            set_source!(field, source isa Number ? 0.05 : fill(0.05, 8, 8))
            @test scalar(field) == φ0
            step!(field)
            set_source!(field, source isa Number ? -0.02 : (i, j) -> -0.02)
            set_source!(field, source isa Number ? 0.03 : zeros(8, 8))   # overwrite a pending source
            φ1 = scalar(field)
            step!(field, 0)
            @test scalar(field) == φ1
        end
    end

    @testset "inflow fixes the value half a spacing outside: second order" begin
        e32, e64 = inflow_exponential_error(32), inflow_exponential_error(64)
        @test e64 < 1e-3
        @test order(e32, e64) > 1.8
    end

    @testset "channel: mass balance of inflow and outflow $(coupled ? "coupled" : "own velocity")" for
        coupled in (false, true)

        nx, ny, U, κ = 40, 12, 0.05, 0.02
        H = ny - 2
        prof(j) = 6 * U * (j - 1.5) * (ny - 0.5 - j) / H^2
        wall = (i, j) -> j == 1 || j == ny
        sim = Simulation(D2Q9(), (nx, ny); T = Float64, collision = TRT(ν = 0.05), solid = wall,
                         velocity_bc = (i, j) -> i == 1 ? (prof(j), 0.0) : nothing,
                         density_bc = (i, j) -> i == nx ? 1.0 : nothing, velocity = (i, j) -> (prof(j), 0.0))
        bcs = (; inflow = (i, j) -> i == 1 ? 1.0 : nothing, outflow = (i, j) -> i == nx)
        field = coupled ? ScalarField(sim; κ, bcs...) :
                ScalarField(D2Q5(), (nx, ny); κ, T = Float64, solid = wall, velocity = (i, j) -> (prof(j), 0.0),
                            bcs...)
        fluid = .!issolid(field)
        worst = 0.0
        for _ in 1:6000
            total, fl = sum(scalar(field)[fluid]), boundary_flux(field)
            coupled ? (step!(sim); step!(field, sim)) : step!(field)
            worst = max(worst, abs(sum(scalar(field)[fluid]) - total - sum(fl)))
        end
        ## The change of the total over a step is the flux through the boundaries, to rounding (the total is
        ## about 2000, so this is a relative error of about 1e-15)
        @test worst < 1e-11
        @test all(iszero, boundary_flux(field)[2:nx-1, :])
        if !coupled
            ## A divergence-free flow: φ = 1 everywhere, and the fluxes equal the flow rate
            @test maximum(abs, scalar(field)[fluid] .- 1) < 1e-10
            fl = boundary_flux(field)
            @test sum(fl[1, :]) ≈ sum(prof, 2:ny-1) rtol = 1e-10
            @test sum(fl[nx, :]) ≈ -sum(prof, 2:ny-1) rtol = 1e-10
        end
    end

    @testset "fixed wall values match anti-bounce-back written by hand (Boussinesq cavity)" begin
        ## scripts/30_boussinesq_cavity.jl imposed the wall temperatures by editing `field.g` before every
        ## step; `wall_value` must give the same numbers
        H = 12
        N = H + 2
        wall = (i, j) -> i == 1 || i == N || j == 1 || j == N
        T0(i, j) = 1 - (i - 1.5) / H
        ν, κ, gβ = 0.05, 0.05 / 0.71, 2e-4
        lat = D2Q5()
        qpx = findfirst(c -> c == LatticeBoltzmann.SVector(1, 0), velocities(lat))
        qmx = findfirst(c -> c == LatticeBoltzmann.SVector(-1, 0), velocities(lat))
        w = weights(lat, Float64)
        results = map((true, false)) do api
            F = zeros(N, N, 2)
            sim = Simulation(D2Q9(), (N, N); T = Float64, collision = TRT(ν = ν), solid = wall, force = F)
            field = ScalarField(sim; κ, Λ = 3 / 16, initial = T0, reference = 0.5,
                                (api ? (; wall_value = (i, j) -> j == 1 || j == N ? nothing : i == 1 ? 1.0 :
                                                                 i == N ? 0.0 : nothing) : (;))...)
            Nu = 0.0
            for _ in 1:300
                F[:, :, 2] .= gβ .* (scalar(field) .- 0.5)
                set_force!(sim, F)
                step!(sim)
                if api
                    Nu = sum(boundary_flux(field)[2, :])
                else
                    g, φ0 = field.g, field.reference
                    Nu = 0.0
                    for j in 2:H+1
                        out = g[2, j, qmx]
                        Nu += 2 * (w[qmx] * (1 - φ0) - out)
                        g[2, j, qmx] = -out + 2 * w[qmx] * (1 - φ0)
                        out = g[H+1, j, qpx]
                        g[H+1, j, qpx] = -out + 2 * w[qpx] * (0 - φ0)
                    end
                end
                step!(field, sim)
            end
            (scalar(field), velocity(sim), Nu)
        end
        @test results[1][1] == results[2][1]
        @test results[1][2] == results[2][2]
        @test results[1][3] ≈ results[2][3] rtol = 1e-12   # summed in another order
    end

    @testset "changing the boundary values" begin
        N = 10
        field = ScalarField(D2Q5(), (N + 2, 1); κ = 0.1, T = Float64, solid = walls1d(N),
                            wall_value = (i, j) -> i == 1 ? 1.0 : 0.0)
        set_wall_value!(field, (i, j) -> i == 1 ? 2.0 : 0.0)
        run_steady!(field)
        @test scalar(field)[2:N+1, 1] ≈ 2 .* (1 .- xs1d(N) ./ N) atol = 1e-12
        ## A flux replaces the fixed value on the left wall; the right wall keeps its value
        set_wall_flux!(field, (i, j) -> i == 1 ? 1e-3 : nothing)
        run_steady!(field)
        @test scalar(field)[2:N+1, 1] ≈ 1e-3 .* (N .- xs1d(N)) ./ 0.1 atol = 1e-12
        @test isnan(field.boundary_spec.wall_value[1, 1]) && field.boundary_spec.wall_flux[1, 1] == 1e-3
        ## Taking the value away from the right wall leaves an insulated domain with a flux in: grows linearly
        set_wall_value!(field, (i, j) -> nothing)
        total = sum(scalar(field)[2:N+1, 1])
        step!(field, 100)
        @test sum(scalar(field)[2:N+1, 1]) - total ≈ 100 * 1e-3 rtol = 1e-10

        ## Inflow values
        inflow = ScalarField(D2Q5(), (N + 2, 1); κ = 0.1, T = Float64, solid = (i, j) -> i == N + 2,
                             wall_flux = (i, j) -> nothing, inflow = (i, j) -> i == 1 ? 1.0 : nothing)
        set_inflow!(inflow, (i, j) -> 3.0)
        run_steady!(inflow)
        @test all(≈(3.0; atol = 1e-12), scalar(inflow)[1:N+1, 1])
        @test_throws ArgumentError set_inflow!(inflow, (i, j) -> nothing)
        @test_throws ArgumentError set_inflow!(inflow, (i, j) -> NaN)

        ## A field built without boundary conditions or source cannot take them later
        bare = ScalarField(D2Q5(), (8, 8); κ = 0.1)
        @test_throws ArgumentError set_wall_value!(bare, (i, j) -> 1.0)
        @test_throws ArgumentError set_wall_flux!(bare, (i, j) -> 1.0)
        @test_throws ArgumentError set_inflow!(bare, (i, j) -> 1.0)
        @test_throws ArgumentError set_source!(bare, 1.0)
    end

    @testset "set_scalar! and operator splitting of A + B → C" begin
        field = ScalarField(D2Q5(), (8, 8); κ = 0.1, T = Float64, source = (i, j) -> 1e-3 * i,
                            velocity = (0.05, 0.0), initial = (i, j) -> sin(i), solid = (i, j) -> j == 1)
        step!(field, 3)
        target = [0.1 * i + j for i in 1:8, j in 1:8]
        set_scalar!(field, target)
        @test scalar(field)[:, 2:8] ≈ target[:, 2:8] atol = 1e-14
        @test all(==(0), scalar(field)[:, 1])
        set_scalar!(field, (i, j) -> 0.5)
        @test all(≈(0.5; atol = 1e-14), scalar(field)[:, 2:8])
        set_scalar!(field, 0.25)
        @test all(≈(0.25; atol = 1e-14), scalar(field)[:, 2:8])
        @test_throws ArgumentError set_scalar!(field, zeros(4, 4))
        @test_throws ArgumentError set_scalar!(field, NaN)

        ## Uniform A = B = 1, C = 0 with rate k: a = 1 / (1 + k t); the reaction is integrated exactly per step
        k, n = 1e-3, 500
        A, B, C = (ScalarField(D2Q5(), (8, 1); κ = 0.05, T = Float64, initial = v) for v in (1.0, 1.0, 0.0))
        for _ in 1:n
            foreach(step!, (A, B, C))
            a, b, c = scalar(A), scalar(B), scalar(C)
            anew = a ./ (1 .+ k .* a)
            set_scalar!(A, anew)
            set_scalar!(B, b .- (a .- anew))
            set_scalar!(C, c .+ (a .- anew))
        end
        @test all(≈(1 / (1 + k * n); rtol = 1e-12), scalar(A))
        @test all(≈(1 - 1 / (1 + k * n); rtol = 1e-12), scalar(C))
    end

    @testset "argument checks" begin
        N = 8
        kw = (; κ = 0.1, T = Float64)
        ## Both kinds on one node
        @test_throws ArgumentError ScalarField(D2Q5(), (N, N); kw..., solid = (i, j) -> j == 1,
                                               wall_value = (i, j) -> 1.0, wall_flux = (i, j) -> 1.0)
        @test_throws ArgumentError ScalarField(D2Q5(), (N, N); kw..., inflow = (i, j) -> i == 1 ? 1.0 : nothing,
                                               outflow = (i, j) -> i == 1 || i == N)
        ## Not a finite number
        @test_throws ArgumentError ScalarField(D2Q5(), (N, N); kw..., solid = (i, j) -> j == 1,
                                               wall_value = (i, j) -> NaN)
        @test_throws ArgumentError ScalarField(D2Q5(), (N, N); kw..., solid = (i, j) -> j == 1,
                                               wall_flux = (i, j) -> "1")
        @test_throws ArgumentError ScalarField(D2Q5(), (N, N); kw..., outflow = (i, j) -> 1)
        ## Only one end of a cut: the node outside the inflow is a plain fluid node
        @test_throws ArgumentError ScalarField(D2Q5(), (N, N); kw..., inflow = (i, j) -> i == 1 ? 1.0 : nothing)
        ## No plain neighbour (an isolated inflow node surrounded by inflow nodes on all sides)
        @test_throws ArgumentError ScalarField(D2Q5(), (N, N); kw..., inflow = (i, j) -> 1.0)
        ## Inflow on both ends is fine
        @test ScalarField(D2Q5(), (N, N); kw..., inflow = (i, j) -> i == 1 || i == N ? 0.0 : nothing) isa ScalarField
        ## D2Q9: a plain node diagonally outside an inflow node (across the periodic edge) is caught too
        @test_throws ArgumentError ScalarField(D2Q9(), (N, N); kw...,
                                               solid = (i, j) -> (i == 1 && j < 5) || (i == N && j == 5),
                                               inflow = (i, j) -> i == 1 && j >= 5 ? 0.0 : nothing,
                                               outflow = (i, j) -> i == N && j > 5)
        ## Arrays and numbers give the same conditions as functions; outflow may return nothing
        wall(i, j) = j == 1 || j == N
        fwv(i, j) = j == 1 ? 1.0 + i / N : nothing
        fin(i, j) = i == 1 && !wall(i, j) ? 0.5 : nothing
        fout(i, j) = i == N && !wall(i, j) ? true : nothing
        byfun = ScalarField(D2Q5(), (N, N); kw..., solid = wall, wall_value = fwv, wall_flux = (i, j) -> j == N ? 1e-3 : nothing,
                            inflow = fin, outflow = fout, velocity = (0.02, 0.0))
        A(f) = [f(I.I...) for I in CartesianIndices((N, N))]
        wvarr = [something(fwv(I.I...), NaN) for I in CartesianIndices((N, N))]
        byarr = ScalarField(D2Q5(), (N, N); kw..., solid = wall, wall_value = wvarr,
                            wall_flux = A((i, j) -> j == N ? 1e-3 : nothing), inflow = A(fin),
                            outflow = A((i, j) -> fout(i, j) === true), velocity = (0.02, 0.0))
        step!(byfun, 20)
        step!(byarr, 20)
        @test scalar(byfun) == scalar(byarr)
        @test byfun.boundary.kind == byarr.boundary.kind
        @test ScalarField(D2Q5(), (N, N); kw..., solid = wall, wall_value = 1.0).boundary.value[1, 1] == 1.0
        set_wall_value!(byarr, 0.25)
        @test all(==(0.25), byarr.boundary.value[:, 1]) && all(==(0.25), byarr.boundary.value[:, N])
        set_wall_flux!(byarr, A((i, j) -> j == N ? 2e-3 : nothing))
        @test byarr.boundary.value[3, N] == 2e-3 && byarr.boundary.value[3, 1] == 0.25
        set_inflow!(byarr, 0.75)
        @test byarr.boundary.value[1, 3] == 0.75
        @test_throws ArgumentError ScalarField(D2Q5(), (N, N); kw..., solid = wall, wall_value = zeros(4, 4))
        @test_throws ArgumentError set_wall_value!(byarr, zeros(4, 4))
        ## A keyword that only hits nodes of the other kind warns (forgotten solid nodes); a function returning
        ## nothing everywhere does not
        @test_logs (:warn, r"wall_value gives no solid node") ScalarField(D2Q5(), (N, N); kw...,
                                                                         wall_value = (i, j) -> j == 1 ? 1.0 : nothing)
        @test_logs ScalarField(D2Q5(), (N, N); kw..., solid = wall, wall_value = (i, j) -> nothing)
        ## set_scalar! with a function is called on non-solid nodes only
        set_scalar!(byarr, (i, j) -> wall(i, j) ? nothing : 0.3)
        @test all(≈(0.3), scalar(byarr)[:, 2:N-1])
        ## Single precision cannot hold the value
        @test_throws ArgumentError ScalarField(D2Q5(), (N, N); κ = 0.1, solid = (i, j) -> j == 1,
                                               wall_value = (i, j) -> 1e60)
        ## Sources
        @test_throws ArgumentError ScalarField(D2Q5(), (N, N); kw..., source = zeros(4, 4))
        @test_throws ArgumentError ScalarField(D2Q5(), (N, N); kw..., source = Inf)
        @test_throws ArgumentError ScalarField(D2Q5(), (N, N); kw..., source = (i, j) -> (1, 2))
        @test_throws ArgumentError ScalarField(D2Q5(), (N, N); kw..., source = (i, j) -> NaN)
        uniform = ScalarField(D2Q5(), (N, N); kw..., source = 0.1)
        @test_throws ArgumentError set_source!(uniform, zeros(N, N))
        @test_throws ArgumentError set_source!(uniform, NaN)
        pernode = ScalarField(D2Q5(), (N, N); kw..., source = zeros(N, N))
        @test_throws ArgumentError set_source!(pernode, zeros(4, 4))
        @test_throws ArgumentError set_source!(pernode, fill(NaN32, N, N))
        @test_throws ArgumentError set_source!(pernode, Inf)
        ## A failed set_source! leaves the field unchanged
        @test pernode.source_pending == false && all(iszero, pernode.source.S)
        ## Coupled with a Simulation
        sim = Simulation(D2Q9(), (N, N); collision = BGK(ν = 0.1), T = Float64, solid = (i, j) -> j == 1)
        @test ScalarField(sim; κ = 0.1, wall_value = (i, j) -> 1.0, source = 1e-3) isa ScalarField
        @test_throws ArgumentError ScalarField(sim; κ = 0.1, source = zeros(4, 4))
    end
end
