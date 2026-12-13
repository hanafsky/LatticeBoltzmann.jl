# Spatially varying body force and linear friction (forcing.jl) and reference-data tools (reference.jl). Issue #54.
using LatticeBoltzmann, Test
using LatticeBoltzmann: BodyForce

const REF_OPS = (BGK(ν = 0.05), TRT(ν = 0.05), Regularized(ν = 0.05), RecursiveRegularized(ν = 0.05),
                 CentralMoment(ν = 0.05), Cumulant(ν = 0.05), Smagorinsky(TRT(ν = 0.05); C = 0.0))

# Steady laminar Kolmogorov flow: u_x(y) = A sin(k y) / (ν k² + γ) (lattice discretisation error is O(k²))
function laminar_kolmogorov_error(op, n; γ = 0.0, A = 1e-6, T = Float64)
    k = 2π * 2 / n
    sim = Simulation(D2Q9(), (4, n); collision = op, T, friction = γ,
                     force = (i, j) -> (A * sin(k * (j - 0.5)), 0.0))
    ν = viscosity(op)
    step!(sim, round(Int, 30 / (ν * k^2 + γ)))
    u = velocity(sim)
    exact = [A * sin(k * (j - 0.5)) / (ν * k^2 + γ) for j in 1:n]
    return maximum(abs, u[2, :, 1] .- exact) / maximum(abs, exact), maximum(abs, u[:, :, 2])
end

@testset "spatially varying body force and linear friction (#54)" begin
    @testset "laminar Kolmogorov flow ($(nameof(typeof(op))))" for op in REF_OPS
        for γ in (0.0, 0.01)
            e32, v32 = laminar_kolmogorov_error(op, 32; γ)
            e64, _ = laminar_kolmogorov_error(op, 64; γ)
            @test e64 < 1e-2
            @test v32 < 1e-15
            ## the error decreases with the square of the grid spacing
            @test e32 / e64 > 3
        end
    end

    @testset "a uniform force given as an array gives the same result" begin
        F = (2e-6, -1e-6)
        common = (; collision = TRT(ν = 0.02), T = Float64, velocity = (i, j) -> (0.01 * sin(2π * j / 16), 0.005 * cos(2π * i / 16)))
        a = Simulation(D2Q9(), (16, 16); common..., force = F)
        b = Simulation(D2Q9(), (16, 16); common..., force = (i, j) -> F)
        @test b.collision isa BodyForce
        @test !(a.collision isa BodyForce)
        step!(a, 50); step!(b, 50)
        @test velocity(a) ≈ velocity(b) rtol = 1e-12
        @test density(a) ≈ density(b) rtol = 1e-12
        @test body_force(a) == zeros(16, 16, 2)
        @test body_force(b)[3, 4, :] == [F...]
    end

    @testset "initial velocity and momentum budget" begin
        ## force and velocity with non-zero means, so that the change of the total momentum is visible
        g = kolmogorov_force(16; amplitude = 1e-5) .+ reshape([3e-6, -2e-6], 1, 1, 2)
        γ = 0.05
        u0(i, j) = (0.01 + 0.01 * cos(2π * (i - 0.5) / 16), -0.004 + 0.02 * sin(2π * (j - 0.5) / 16))
        sim = Simulation(D2Q9(), (16, 16); collision = Cumulant(ν = 0.01), T = Float64, force = g, friction = γ,
                         velocity = u0)
        u = velocity(sim)
        @test maximum(abs, u[:, :, 1] .- [u0(i, j)[1] for i in 1:16, j in 1:16]) < 1e-15
        @test maximum(abs, u[:, :, 2] .- [u0(i, j)[2] for i in 1:16, j in 1:16]) < 1e-15
        ## In one step the total momentum changes by sum(g - γ ρ u). The Guo velocity is the mid-step value, so
        ## evaluating the friction with the mean of the velocities before and after is exact (the force is linear)
        ρ0, P0 = density(sim), sum(density(sim) .* velocity(sim); dims = (1, 2))
        step!(sim)
        ρ1, u1 = density(sim), velocity(sim)
        P1 = sum(ρ1 .* u1; dims = (1, 2))
        drag = -γ .* (P0 .+ P1) ./ 2
        @test vec(P1 .- P0) ≈ vec(sum(g; dims = (1, 2)) .+ drag) rtol = 1e-10
        @test sum(ρ1) ≈ sum(ρ0) rtol = 1e-14
    end

    @testset "EsotericPull agrees with TwoGrid" begin
        kw = (; collision = Smagorinsky(BGK(ν = 0.01); C = 0.1), T = Float64, force = kolmogorov_force(16; amplitude = 1e-5),
              friction = 0.02, velocity = (i, j) -> (0.02 * sin(2π * j / 16), 0.0))
        a = Simulation(D2Q9(), (16, 16); kw...)
        b = Simulation(D2Q9(), (16, 16); kw..., streaming = EsotericPull())
        step!(a, 41); step!(b, 41)
        @test velocity(a) ≈ velocity(b) rtol = 1e-12
        @test eddy_viscosity(a) ≈ eddy_viscosity(b) rtol = 1e-10
        @test maximum(eddy_viscosity(a)) > 0
    end

    @testset "combines with a sponge layer" begin
        ## a uniform sponge factor of 2 is the same as a TRT with twice the viscosity (same Λ)
        kw = (; T = Float64, friction = 0.01, force = kolmogorov_force(16; amplitude = 1e-5),
              velocity = (i, j) -> (0.02 * sin(2π * j / 16), 0.01 * cos(2π * i / 16)))
        a = Simulation(D2Q9(), (16, 16); collision = TRT(ν = 0.01), sponge = (i, j) -> 2.0, kw...)
        b = Simulation(D2Q9(), (16, 16); collision = TRT(ν = 0.02), kw...)
        step!(a, 30); step!(b, 30)
        @test velocity(a) ≈ velocity(b) rtol = 1e-10
        @test occursin("body force", sprint(show, a)) && occursin("sponge", sprint(show, a))
    end

    @testset "argument checks" begin
        g = kolmogorov_force(8; amplitude = 1e-5)
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.1), force = (1e-5,))
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.1), force = zeros(8, 8, 3))
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.1), friction = 2.0)
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.1), friction = -0.1)
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.1), force = g, brinkman = 0.1)
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8); collision = WALE(BGK(ν = 0.1)), force = g)
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.1), friction = 0.1,
                                              solid = (i, j) -> i == 8,
                                              density_bc = (i, j) -> i == 1 ? 1.0 : nothing)
        sim = Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.1), T = Float64, force = g)
        @test_throws ArgumentError adjoint_gradient(sim, KineticEnergy(), 2)
        @test_throws ArgumentError DistributedSimulation(D2Q9(), (8, 8); comm = LocalExchange(),
                                                         collision = BGK(ν = 0.1), force = g)
    end
end

@testset "reference-data tools (#54)" begin
    @testset "block average and conservation under coarse-graining" begin
        n, r = 32, 4
        ρ = [1 + 0.01 * sin(0.3i + 0.7j) for i in 1:n, j in 1:n]
        u = random_velocity_field(n; seed = 3, k0 = 2, kmax = 6, urms = 0.05)
        ρc, uc = coarse_grain(ρ, u, r)
        @test size(ρc) == (8, 8) && size(uc) == (8, 8, 2)
        ## mass and momentum are conserved in total and per block (one coarse node = r² fine nodes)
        @test sum(ρc) * r^2 ≈ sum(ρ) rtol = 1e-14
        @test vec(sum(ρc .* uc; dims = (1, 2))) .* r^2 ≈ vec(sum(ρ .* u; dims = (1, 2))) rtol = 1e-12
        @test ρc[2, 3] * r^2 ≈ sum(ρ[5:8, 9:12])
        @test ρc[2, 3] * uc[2, 3, 1] * r^2 ≈ sum(ρ[5:8, 9:12] .* u[5:8, 9:12, 1])
        @test block_average(ones(6, 6, 2), 3) == ones(2, 2, 2)
        @test_throws ArgumentError block_average(ones(6, 6), 4)
        ## three dimensions
        @test block_average(reshape(collect(1.0:64), 4, 4, 4), 2; D = 3)[1] == sum(reshape(collect(1.0:64), 4, 4, 4)[1:2, 1:2, 1:2]) / 8
    end

    @testset "force positions: block averages line up at cell centres" begin
        nf, nc, k = 64, 16, 4
        r = nf ÷ nc
        gf, gc = kolmogorov_force(nf; k, amplitude = 1.0), kolmogorov_force(nc; k, amplitude = 1.0)
        ## averaging r points multiplies sin by sin(k r Δx/2) / (r sin(k Δx/2)) (no phase shift)
        Δx = 2π / nf
        factor = sin(k * r * Δx / 2) / (r * sin(k * Δx / 2))
        @test block_average(gf, r) ≈ factor .* gc atol = 1e-13
        @test all(iszero, gf[:, :, 2])
        @test cell_center(1, 4) ≈ π / 4
    end

    @testset "spectral truncation and interpolation" begin
        ## band-limited fields map exactly in both directions
        u64 = random_velocity_field(64; seed = 7, k0 = 3, kmax = 10)
        u32 = random_velocity_field(32; seed = 7, k0 = 3, kmax = 10)
        @test maximum(abs, fourier_resample(u64, 32) .- u32) < 1e-12
        @test maximum(abs, fourier_resample(u32, 64) .- u64) < 1e-12
        ## truncation keeps the mean
        a = [sin(0.37i^2 + j) for i in 1:16, j in 1:16]
        @test sum(fourier_resample(a, 8)) / 64 ≈ sum(a) / 256 atol = 1e-13
    end

    @testset "random initial field" begin
        u = random_velocity_field(48; seed = 11, urms = 2.0)
        @test sqrt(sum(abs2, u) / 48^2) ≈ 2.0
        @test u == random_velocity_field(48; seed = 11, urms = 2.0)
        @test u != random_velocity_field(48; seed = 12, urms = 2.0)
        ## the SplitMix64 sequence is fixed (independent of the Julia version)
        @test u[1, 1, 1] ≈ random_velocity_field(48; seed = 11, urms = 2.0)[1, 1, 1]
        r = LatticeBoltzmann.SplitMix64(0x0)
        @test LatticeBoltzmann._next!(r) == 0xe220a8397b1dcdaf
        k, E = energy_spectrum(u)
        @test sum(E) ≈ sum(abs2, u) / 2 / 48^2
        @test k[argmax(E)] in 3:5
        @test_throws ArgumentError random_velocity_field(16; seed = 1)
    end

    @testset "metrics" begin
        ## vorticity of a single shear mode u = (sin y, 0)
        n = 32
        u = zeros(n, n, 2)
        for j in 1:n
            u[:, j, 1] .= sin(2π * (j - 0.5) / n)
        end
        ω = vorticity(u)
        @test ω[1, 5] ≈ -(sin(2π * 5.5 / n) - sin(2π * 3.5 / n)) / 2
        @test vorticity_correlation(ω, 2 .* ω) ≈ 1
        @test vorticity_correlation(ω, -ω) ≈ -1
        @test isnan(vorticity_correlation(ω, fill(NaN, n, n)))
        @test decorrelation_time(0:0.5:2, [1.0, 0.99, 0.94, 0.9, 0.8]) == 1.0
        @test decorrelation_time(0:0.5:1, [1.0, NaN, 0.99]) == 0.5
        @test decorrelation_time(0:1, [1.0, 0.99]) == Inf
        k, E = energy_spectrum(u)
        @test E[2] ≈ 0.25 && sum(E) ≈ 0.25
    end

    @testset "I/O" begin
        dir = mktempdir()
        data = reshape(Float32.(1:24) ./ 7, 2, 3, 4)
        bin, meta = write_fields(joinpath(dir, "sub", "a"), data; metadata = Dict("seed" => 5, "Re" => 1000.0))
        @test filesize(bin) == 4 * 24
        x, m = read_fields(joinpath(dir, "sub", "a"))
        @test x == data
        @test m["seed"] == 5 && m["Re"] == 1000.0 && m["shape"] == [2, 3, 4]
        @test m["byte_order"] == "little" && m["dtype"] == "float32"
        ## the bytes are little-endian Float32
        @test reinterpret(Float32, read(bin))[1:3] == data[1:3]
        write(bin, zeros(UInt8, 8))
        @test_throws ArgumentError read_fields(joinpath(dir, "sub", "a"))
    end

    @testset "bundled tiny example (test/data/kolmogorov_tiny)" begin
        data, meta = read_fields(joinpath(@__DIR__, "data", "kolmogorov_tiny"))
        @test size(data) == (16, 16, 3, 3)
        @test meta["fields"] == ["rho", "ux", "uy"]
        @test meta["reference"]["N"] == 1024 && meta["coarse_graining"]["factor"] == 64
        @test meta["coarse"]["N"] == 16 && meta["nsnapshots"] == 3
        ## lattice unit conversion: ν_lb = U / (Re Δx), Δx = 2π/16
        @test meta["coarse"]["nu"] ≈ meta["U"] / (meta["Re"] * 2π / 16)
        ## density close to 1, lattice velocities in the low-Mach range
        @test all(x -> 0.95 < x < 1.05, data[:, :, 1, :])
        @test maximum(abs, data[:, :, 2:3, :]) < 0.15
        ## usable as the initial state of a coarse simulation
        ρ, u = Float64.(data[:, :, 1, 1]), Float64.(data[:, :, 2:3, 1])
        sim = Simulation(D2Q9(), (16, 16); collision = BGK(ν = 0.01), T = Float64, density = ρ,
                         velocity = (i, j) -> (u[i, j, 1], u[i, j, 2]))
        @test velocity(sim) ≈ u rtol = 1e-12
        @test density(sim) ≈ ρ rtol = 1e-12
    end

    @testset "getting and setting the distribution" begin
        sim = Simulation(D2Q9(), (8, 6); collision = TRT(ν = 0.02), T = Float64,
                         velocity = (i, j) -> (0.01 * sin(i), 0.02 * cos(j)), solid = (i, j) -> j == 6)
        f = distribution(sim)
        @test size(f) == (8, 6, 9)
        @test sum(f[:, 1:5, :]) ≈ sum(density(sim)[:, 1:5]) rtol = 1e-14
        g = copy(f)
        g[2, 3, :] .= LatticeBoltzmann.weights(D2Q9(), Float64) .* 1.1
        set_distribution!(sim, g)
        @test density(sim)[2, 3] ≈ 1.1
        @test distribution(sim)[:, 1:5, :] ≈ g[:, 1:5, :]
        @test_throws ArgumentError set_distribution!(sim, zeros(8, 6, 8))
        e = Simulation(D2Q9(), (8, 6); collision = TRT(ν = 0.02), streaming = EsotericPull())
        @test_throws ArgumentError distribution(e)
        @test_throws ArgumentError set_distribution!(e, f)
    end
end
