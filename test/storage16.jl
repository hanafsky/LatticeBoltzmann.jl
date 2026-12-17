# 16-bit storage of the distributions (`storage`, src/storage.jl, issue #120)

using LatticeBoltzmann
using LatticeBoltzmann: encode_storage, decode_storage, StoredArray, storage_floatmax, storage_eltype
using Test

# Exact value of an FP16C bit pattern, from the definition (1 sign, 4 exponent bits with bias 15, 11 mantissa
# bits; exponent 0 is subnormal), in Float64
function fp16c_value(h::UInt16)
    s = (h >> 15) == 1 ? -1.0 : 1.0
    e = Int((h >> 11) & 0x000f)
    m = Int(h & 0x07ff)
    return s * (e == 0 ? m * 2.0^-25 : 2.0^(e - 15) * (1 + m / 2^11))
end

@testset "16-bit storage" begin
    @testset "FP16C: every bit pattern" begin
        hs = UInt16.(0:typemax(UInt16))
        v = decode_storage.(FP16C, hs)
        ## Decoding gives the value of the definition, exactly
        @test all(Float64.(v) .== fp16c_value.(hs))
        ## Encoding a decoded value gives the bit pattern back (except -0, which keeps its sign bit, and +0)
        @test all(encode_storage.(FP16C, v) .== hs)
        ## Range and resolution as in Table II of Lehmann et al. (2022)
        @test maximum(v) == 2 - 2.0^-11 == storage_floatmax(FP16C)
        @test decode_storage(FP16C, 0x0800) == 2.0f0^-14                  # smallest normal number
        @test decode_storage(FP16C, 0x0001) == 2.0f0^-25                  # smallest subnormal number
        ## Monotonic over the non-negative patterns
        @test issorted(v[1:0x8000])
    end

    @testset "FP16C: rounding to nearest, ties away from zero" begin
        hs = UInt16.(0:0x7ffe)
        lo, hi = decode_storage.(FP16C, hs), decode_storage.(FP16C, hs .+ 0x0001)
        mid = (Float64.(lo) .+ Float64.(hi)) ./ 2
        ## The midpoints between neighbours are Float32 numbers (one more bit than FP16C needs)
        @test all(Float64.(Float32.(mid)) .== mid)
        @test all(encode_storage.(FP16C, Float32.(mid)) .== hs .+ 0x0001)
        @test all(encode_storage.(FP16C, prevfloat.(Float32.(mid))) .== hs)
        @test all(encode_storage.(FP16C, -Float32.(mid)) .== (hs .+ 0x0001) .| 0x8000)
        ## Random numbers: the error is at most half the spacing of the format
        x = Float32.(4 .* rand(10^5) .- 2) .* Float32.(2.0 .^ rand(-26:0, 10^5))
        x = x[abs.(x) .< 2 - 2.0^-12]
        h = encode_storage.(FP16C, x)
        y = Float64.(decode_storage.(FP16C, h))
        spacing = [max(abs(fp16c_value(min((hh & 0x7fff) + 0x0001, 0x7fff)) - fp16c_value(hh & 0x7fff)),
                       abs(fp16c_value(hh & 0x7fff) - fp16c_value(max(hh & 0x7fff, 0x0001) - 0x0001)))
                   for hh in h]
        @test all(abs.(y .- x) .<= spacing ./ 2)
    end

    @testset "FP16C: saturation" begin
        for x in (2.0f0, 3.5f0, 1.0f30, Inf32, NaN32)
            @test encode_storage(FP16C, x) == 0x7fff
            @test encode_storage(FP16C, -x) == 0xffff
        end
        @test encode_storage(FP16C, prevfloat(2.0f0)) == 0x7fff
        @test encode_storage(FP16C, 1.9995f0) == 0x7fff
        @test encode_storage(FP16C, 0.0f0) == 0x0000
        @test encode_storage(FP16C, -0.0f0) == 0x8000
        @test encode_storage(FP16C, 1.0f-30) == 0x0000
    end

    @testset "FP16S and Float16" begin
        hs = reinterpret.(Float16, UInt16.(0:typemax(UInt16)))
        finite = filter(isfinite, hs)
        @test all(encode_storage.(FP16S, decode_storage.(FP16S, finite)) .=== finite)
        @test all(decode_storage.(FP16S, finite) .== Float32.(finite) ./ 2.0f0^15)
        @test all(encode_storage.(Float16, decode_storage.(Float16, finite)) .=== finite)
        @test storage_floatmax(FP16S) == 65504 / 2^15
    end

    ## A decaying Taylor-Green vortex in a channel (walls at j = 1 and N), started from equilibrium
    U = 0.05
    function vortex(N = 32; kwargs...)
        k = 2π / N
        u0(i, j) = (U * sin(k * (i - 0.5)) * cos(k * (j - 0.5)), -U * cos(k * (i - 0.5)) * sin(k * (j - 0.5)))
        return Simulation(D2Q9(), (N, N); collision = TRT(ν = 0.02), velocity = u0,
                          solid = (i, j) -> j == 1 || j == N, kwargs...)
    end
    fluidmass(sim) = sum(Float64, density(sim)[.!issolid(sim)])

    @testset "the default storage is unchanged" begin
        sim = vortex()
        @test sim.f isa Array{Float32,3} && sim.ftmp isa Array{Float32,3}
        @test storage_format(sim) === Float32
        @test !occursin("stored as", sprint(show, sim))
        ## `storage = T` is the default
        a, b = step!(vortex(), 20), step!(vortex(; storage = Float32), 20)
        @test typeof(a) === typeof(b)
        @test isequal(a.f, b.f)
        sim64 = Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.1), T = Float64, storage = Float64)
        @test sim64.f isa Array{Float64,3} && storage_format(sim64) === Float64
    end

    @testset "invalid storage" begin
        @test_throws ArgumentError vortex(; storage = Float64)                 # not T, not 16-bit
        @test_throws ArgumentError vortex(; storage = Int16)
        @test_throws ArgumentError vortex(; storage = FP16C, T = Float64)      # 16-bit needs T = Float32
        ## The distributions must fit in the range ±2 of FP16S and FP16C; Float16 has a wider range
        @test_throws ArgumentError vortex(; storage = FP16C, density = 6)
        @test_throws ArgumentError vortex(; storage = FP16S, density = 6)
        @test vortex(; storage = Float16, density = 6) isa Simulation
    end

    @testset "storage = $S" for S in (Float16, FP16S, FP16C)
        sim, ref = vortex(; storage = S), vortex()
        @test sim.f isa StoredArray{Float32,3,S} && sim.ftmp isa StoredArray{Float32,3,S}
        @test eltype(sim.f.data) === storage_eltype(S)
        @test storage_format(sim) === S
        @test occursin("Float32 (stored as $S)", sprint(show, sim))
        ## The initial state is the stored form of the Float32 initial state
        @test Array(sim.f) == decode_storage.(S, encode_storage.(S, Array(ref.f)))
        M0 = fluidmass(ref)
        step!(sim, 300)
        step!(ref, 300)
        ## Agreement with Float32 storage at the size of the 16-bit rounding (measured: 2e-4 to 6e-4 of U)
        @test maximum(abs, velocity(sim) .- velocity(ref)) / U < 3e-3
        @test abs(fluidmass(sim) / M0 - 1) < 3e-5                            # measured: below 5e-6
        ## The stored values are read back through the format
        @test Array(sim.f) == decode_storage.(S, Array(sim.f.data))

        ## Host copies of the distribution: written in the format, read back exactly
        f = distribution(sim)
        @test eltype(f) == Float32
        set_distribution!(sim, f)
        @test maximum(abs, distribution(sim) .- f) <= 2 * eps(1.0f0)
        ## Values outside the range of the format are refused, and the state is kept
        if S !== Float16
            g = copy(f)
            g[10, 10, 2] += 3
            @test_throws ArgumentError set_distribution!(sim, g)
            @test maximum(abs, distribution(sim) .- f) <= 2 * eps(1.0f0)
        end

        ## In-place streaming stores the same values with the same rounding (measured: identical results; the
        ## tolerance allows the order of the floating-point operations of the two kernels to differ)
        eso = step!(vortex(; storage = S, streaming = EsotericPull()), 300)
        @test maximum(abs, velocity(eso) .- velocity(sim)) / U < 3e-3
    end

    @testset "with other features: $S" for S in (Float16, FP16C)
        ## Open boundaries and interpolated bounce-back on a cylinder, with the wall force
        nx, ny = 60, 22
        wall(i, j) = j == 1 || j == ny
        inflow(i, j) = i == 1 && !wall(i, j) ? (0.04 * 4 * (j - 1.5) * (ny - 1.5 - j) / (ny - 2)^2, 0.0) : nothing
        outflow(i, j) = i == nx && !wall(i, j) ? 1.0 : nothing
        cyl(storage) = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.05), solid = wall, velocity_bc = inflow,
                                  density_bc = outflow, shape = LatticeBoltzmann.Sphere((15.0, 11.3), 4.0), storage)
        a, b = step!(cyl(S), 2000), step!(cyl(nothing), 2000)
        body = [15 <= i <= 21 && 6 <= j <= 17 for i in 1:nx, j in 1:ny] .& issolid(a)
        Fa, Fb = wall_force(a, body), wall_force(b, body)
        @test abs(Fa[1] / Fb[1] - 1) < 5e-3                                  # measured: 8e-4 to 1.1e-3
        @test maximum(abs, velocity(a) .- velocity(b)) / 0.04 < 0.01         # measured: 1.5e-3 to 2.1e-3

        ## A moving lid, a sponge layer and Smagorinsky
        lid = (i, j) -> j == 24 ? (0.05, 0.0) : nothing
        box(storage; kw...) = Simulation(D2Q9(), (24, 24); collision = Smagorinsky(TRT(ν = 0.01)), storage,
                                         solid = (i, j) -> i == 1 || i == 24 || j == 1 || j == 24, wall_velocity = lid,
                                         sponge = (i, j) -> i > 18 ? 2.0 : nothing, kw...)
        a, b = step!(box(S), 1000), step!(box(nothing), 1000)
        @test a.moving_walls
        @test maximum(abs, velocity(a) .- velocity(b)) / 0.05 < 5e-3         # measured: 4e-4 to 6e-4
        @test eddy_viscosity(a) ≈ eddy_viscosity(b) rtol = 0.01

        ## A scalar field advected by the flow (it only reads the velocity of the Simulation)
        sim = vortex(; storage = S)
        field = ScalarField(sim; κ = 0.05, initial = (i, j) -> exp(-((i - 16)^2 + (j - 16)^2) / 20))
        ref = vortex()
        rfield = ScalarField(ref; κ = 0.05, initial = (i, j) -> exp(-((i - 16)^2 + (j - 16)^2) / 20))
        for _ in 1:100
            step!(sim); step!(field, sim)
            step!(ref); step!(rfield, ref)
        end
        @test maximum(abs, scalar(field) .- scalar(rfield)) < 1e-3
    end

    @testset "unsupported combinations" begin
        sim = vortex(; storage = FP16C)
        @test_throws ArgumentError AdjointWorkspace(sim)
        @test_throws ArgumentError forward_objective(sim, KineticEnergy(), 2)
        @test_throws ArgumentError steady_state!(sim; maxsteps = 10)
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 8); density = (1, 1), viscosity = (0.1, 0.1),
                                            surface_tension = 0.01, width = 3, mobility = 0.02, storage = FP16C)
        @test TwoPhase(D2Q9(), (8, 8); density = (1, 1), viscosity = (0.1, 0.1), surface_tension = 0.01, width = 3,
                       mobility = 0.02, storage = Float32) isa TwoPhase
        err = try
            DistributedSimulation(D2Q9(), (16, 8); comm = LocalExchange(), collision = TRT(ν = 0.1), storage = FP16C)
        catch e
            e
        end
        @test err isa ArgumentError && occursin("storage", sprint(showerror, err))
        ## Topology and shape optimization run the adjoint; they refuse before the first forward run
        n = 12
        porous = Simulation(D2Q9(), (n, n); collision = TRT(ν = 0.1), brinkman = 0, storage = FP16C,
                            solid = (i, j) -> j == 1 || j == n,
                            velocity_bc = (i, j) -> i == 1 && 1 < j < n ? (0.02, 0.0) : nothing,
                            density_bc = (i, j) -> i == n && 1 < j < n ? 1.0 : nothing)
        design = TopologyDesign(porous; radius = 1.5, αmax = 0.5)
        @test_throws ArgumentError topology_optimize!(fill(0.5, n, n), porous, KineticEnergy(), design;
                                                      volume = 0.5, iterations = 1)
        @test_throws ArgumentError ShapeDesign(FourierBody((6.0, 6.0), 2.0), porous)
    end
end
