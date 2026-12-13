# Reference-data tools (reference.jl) and distribution access. Issue #54.
using LatticeBoltzmann, Test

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
        @test_throws ArgumentError block_average(ones(6, 6), 0)
        ## a narrow integer factor does not overflow r^D
        @test block_average(ones(16, 16), Int8(16)) == ones(1, 1)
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
        ## constants are kept; a mode above the new cutoff (and the Nyquist mode) is removed
        @test fourier_resample(fill(2.5, 12, 12), 6) ≈ fill(2.5, 6, 6) atol = 1e-13
        b = [cos(2π * 3 * (i - 0.5) / 16) + cos(π * (j - 0.5)) for i in 1:16, j in 1:16]
        @test maximum(abs, fourier_resample(b, 6)) < 1e-12
        ## odd target size
        c = [sin(2π * (i - 0.5) / 16) for i in 1:16, j in 1:16]
        @test fourier_resample(c, 5) ≈ [sin(2π * (i - 0.5) / 5) for i in 1:5, j in 1:5] atol = 1e-12
    end

    @testset "random initial field" begin
        u = random_velocity_field(48; seed = 11, urms = 2.0)
        @test sqrt(sum(abs2, u) / 48^2) ≈ 2.0
        @test u == random_velocity_field(48; seed = 11, urms = 2.0)
        @test u != random_velocity_field(48; seed = 12, urms = 2.0)
        ## the SplitMix64 sequence is fixed (independent of the Julia version)
        @test u[1, 1, 1] ≈ random_velocity_field(48; seed = 11, urms = 2.0)[1, 1, 1]
        r = LatticeBoltzmann.SplitMix64(0x0)
        @test [LatticeBoltzmann._next!(r) for _ in 1:4] ==
              [0xe220a8397b1dcdaf, 0x6e789e6aa1b965f4, 0x06c45d188009454f, 0xf88bb8a8724c81ec]
        k, E = energy_spectrum(u)
        @test sum(E) ≈ sum(abs2, u) / 2 / 48^2
        @test k[argmax(E)] in 3:5
        @test_throws ArgumentError random_velocity_field(16; seed = 1)
        @test_throws ArgumentError random_velocity_field(16; seed = 1, kmax = 0)
        @test_throws ArgumentError random_velocity_field(16; seed = 1, k0 = 0, kmax = 4)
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
        ## byte order is fixed: 1.0f0 is stored as 00 00 80 3f on every host
        b1, _ = write_fields(joinpath(dir, "one"), Float32[1.0])
        @test read(b1) == UInt8[0x00, 0x00, 0x80, 0x3f]
        write(bin, zeros(UInt8, 8))
        @test_throws ArgumentError read_fields(joinpath(dir, "sub", "a"))
        write(bin, zeros(UInt8, 4 * 24 + 4))
        @test_throws ArgumentError read_fields(joinpath(dir, "sub", "a"))
        ## malformed metadata: negative or overflowing dimensions, missing layout keys
        json = joinpath(dir, "sub", "a.json")
        good = read(json, String)
        for bad in (replace(good, r"\"shape\": \[[^\]]*\]" => "\"shape\": [-2, -48]"),
                    replace(good, r"\"shape\": \[[^\]]*\]" => "\"shape\": [4611686018427387904, 4]"),
                    replace(good, r"\"dtype\": \"float32\",?" => ""))
            @test bad != good
            write(json, bad)
            @test_throws ArgumentError read_fields(joinpath(dir, "sub", "a"))
        end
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
        ## a grid large enough for the CPU storage padding; values at solid nodes are ignored, and the
        ## simulation continues from the new distribution exactly as from the original one
        kw = (; collision = TRT(ν = 0.02), T = Float64, solid = (i, j) -> j == 64,
              velocity = (i, j) -> (0.01 * sin(2π * j / 64), 0.01 * cos(2π * i / 64)))
        a, b = Simulation(D2Q9(), (64, 64); kw...), Simulation(D2Q9(), (64, 64); kw...)
        @test size(a.f, 1) > 64 || size(a.f, 2) > 64
        step!(a, 3)
        fa = distribution(a)
        fa[:, 64, :] .= NaN
        set_distribution!(b, fa)
        @test distribution(b)[:, 1:63, :] ≈ fa[:, 1:63, :] rtol = 1e-14
        step!(a, 2); step!(b, 2)
        @test velocity(b)[:, 1:63, :] ≈ velocity(a)[:, 1:63, :] rtol = 1e-12
        e = Simulation(D2Q9(), (8, 6); collision = TRT(ν = 0.02), streaming = EsotericPull())
        @test_throws ArgumentError distribution(e)
        @test_throws ArgumentError set_distribution!(e, f)
    end
end
