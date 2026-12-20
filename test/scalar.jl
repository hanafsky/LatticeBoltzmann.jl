# Scalar advection-diffusion (ScalarField). Comparison with analytic solutions. Exploration and tables are
# in scripts/12_advection_diffusion.jl.

using LatticeBoltzmann
using LatticeBoltzmann: scalar_equilibrium, scalar_collide, inv_cs2, SVector
using Test

const SCALAR_LATTICES = (D2Q5(), D3Q7())

# Fourier coefficient with wavenumber k along the first axis.
sc_fourier(φ, k) = sum(φ[I] * cis(-k * (I[1] - 1)) for I in CartesianIndices(φ)) / length(φ)

# Effective diffusivity from the decay of the sine wave 1 + 0.1 sin(kx). The run time scales with N².
function sc_sine_decay(lattice, N; κ, Λ, u = 0.0, T = Float64)
    D = spacedim(lattice)
    k = 2π / N
    field = ScalarField(lattice, (N, ntuple(_ -> 4, D - 1)...); κ, Λ, T,
                        velocity = (u, ntuple(_ -> 0.0, D - 1)...),
                        initial = (I...) -> 1 + 0.1 * sin(k * (I[1] - 1)))
    a0 = sc_fourier(scalar(field), k)
    nsteps = round(Int, 0.05 * N^2 / κ)
    step!(field, nsteps)
    a1 = sc_fourier(scalar(field), k)
    ## The phase wraps many times, so turn the phase error relative to motion at speed u into a speed error
    return -log(abs(a1) / abs(a0)) / (k^2 * nsteps), -angle(a1 / a0 * cis(k * u * nsteps)) / (k * nsteps)
end

# Gaussian on a periodic domain (sum of images).
sc_gauss(x, x0, σ2, L) = sum(exp(-(x - x0 + m * L)^2 / (2σ2)) for m in -3:3)

# The diffusivity κ may be given per axis (a number means the same on every axis).
function sc_gauss_solution(dims, x0, σ0, u, κ, t)
    σ2 = ntuple(d -> σ0^2 + 2 * (κ isa Number ? κ : κ[d]) * t, length(dims))
    return [prod(sqrt(σ0^2 / σ2[d]) * sc_gauss(I[d], x0[d] + u[d] * t, σ2[d], dims[d]) for d in eachindex(dims))
            for I in CartesianIndices(dims)]
end

# Advance a Gaussian in a uniform flow. Returns the relative L2 error against the analytic
# solution, and the fields.
function sc_gauss_run(lattice, N; κ, Λ = nothing, u, σ0, nsteps, T = Float64)
    D = spacedim(lattice)
    dims = ntuple(_ -> N, D)
    x0 = ntuple(_ -> (N + 1) / 2, D)
    field = ScalarField(lattice, dims; κ, Λ, T, velocity = u,
                        initial = (I...) -> prod(sc_gauss(I[d], x0[d], σ0^2, N) for d in 1:D))
    step!(field, nsteps)
    φ = scalar(field)
    exact = sc_gauss_solution(dims, x0, σ0, u, κ, nsteps)
    return sc_l2(φ, exact), φ, exact
end

sc_l2(φ, exact) = sqrt(sum(abs2, φ .- exact) / sum(abs2, exact))

# Centroid and variance along axis d. Periodic wrap-around is ignored, so compare with the value computed by
# the same formula from the analytic solution.
function sc_moments(φ, d)
    m = sum(φ)
    mean = sum(φ[I] * I[d] for I in CartesianIndices(φ)) / m
    return mean, sum(φ[I] * (I[d] - mean)^2 for I in CartesianIndices(φ)) / m
end

@testset "scalar advection-diffusion" begin
    @testset "lattice $(nameof(typeof(lat)))" for lat in SCALAR_LATTICES
        D, Q = spacedim(lat), nq(lat)
        c, w = velocities(lat), weights(lat, Float64)
        @test Q == 2D + 1
        @test length(c) == length(w) == Q
        @test sum(w) ≈ 1
        @test all(iszero, c[1])
        @test all(c[opposite(q)] == -c[q] for q in 1:Q)
        @test allunique(c)
        @test all(w[q] == w[opposite(q)] for q in 1:Q)
        @test all(abs(sum(w[q] * c[q][a] for q in 1:Q)) < 1e-15 for a in 1:D)
        ## The second moment is isotropic; the squared sound speed is 1/3 on D2Q5 and 1/4 on D3Q7
        cs2 = lat isa D3Q7 ? 1 / 4 : 1 / 3
        @test inv_cs2(lat, Float64) ≈ 1 / cs2
        @test all(sum(w[q] * c[q][a] * c[q][b] for q in 1:Q) ≈ (a == b) * cs2 for a in 1:D, b in 1:D)
        @test weights(lat, Float32) isa NTuple{Q,Float32}
        @test inv_cs2(lat, Float32) isa Float32
    end

    @testset "sound speed of the flow lattices is unchanged" begin
        @test all(inv_cs2(lat, Float64) == 3 for lat in (D2Q5(), D2Q9(), D3Q19(), D3Q27()))
    end

    @testset "equilibrium and collision $(nameof(typeof(lat))) $T" for lat in (SCALAR_LATTICES..., D2Q9()),
        T in (Float32, Float64)

        D, Q = spacedim(lat), nq(lat)
        c = velocities(lat)
        φ, φ₀ = T(1.3), T(1)
        u = SVector{D,T}(ntuple(d -> T(0.03) * d, D))
        geq = scalar_equilibrium(φ - φ₀, φ, u, lat)
        @test geq isa NTuple{Q,T}
        ## The zeroth moment is φ - φ₀, the first moment is the flux φu
        @test sum(geq) ≈ φ - φ₀
        @test sum(geq[q] * c[q] for q in 1:Q) ≈ φ * u
        ## The equilibrium distribution is a fixed point of the collision
        for (ωs, ωa) in ((T(1.3), T(1.3)), (T(0.7), T(1.6)))
            out = scalar_collide(geq, φ - φ₀, φ, u, lat, ωs, ωa)
            @test out isa NTuple{Q,T}
            @test all(isapprox.(out, geq; atol = 10 * eps(T)))
        end
        ## Collision does not change φ. ωs == ωa matches BGK
        gl = ntuple(q -> geq[q] + T(0.01) * sin(T(q)), Val(Q))
        δφ = sum(gl)
        g2 = scalar_equilibrium(δφ, φ₀ + δφ, u, lat)
        ω = T(1.4)
        out = scalar_collide(gl, δφ, φ₀ + δφ, u, lat, ω, ω)
        @test all(isapprox.(out, gl .- ω .* (gl .- g2); atol = 10 * eps(T)))
        @test sum(scalar_collide(gl, δφ, φ₀ + δφ, u, lat, T(0.7), T(1.6))) ≈ δφ
    end

    @testset "total is conserved $(nameof(typeof(lat))) $T Λ = $Λ" for lat in SCALAR_LATTICES,
        T in (Float32, Float64), Λ in (nothing, 1 / 4)

        ## A domain with an obstacle and a wall, and a velocity field with nonzero divergence
        D = spacedim(lat)
        dims = ntuple(_ -> 16, D)
        solid = (I...) -> sum(abs2, I .- 8.5) < 3.2^2 || I[end] == 1
        velocity = (I...) -> ntuple(d -> 0.05 * sin(2π * I[mod1(d + 1, D)] / 16) + 0.03 * sin(2π * I[d] / 16), D)
        field = ScalarField(lat, dims; κ = 0.08, Λ, T, solid, reference = 1, velocity,
                            initial = (I...) -> 1 + 0.5 * sin(2π * I[1] / 16))
        fluid = .!issolid(field)
        @test issolid(field) == [solid(Tuple(I)...) for I in CartesianIndices(dims)]
        φ0 = scalar(field)
        total0 = sum(Float64, φ0[fluid])
        step!(field, 300)
        φ = scalar(field)
        @test φ isa Array{T,D}
        @test all(isfinite, φ)
        @test abs(sum(Float64, φ[fluid]) / total0 - 1) < (T == Float64 ? 1e-13 : 1e-6)
        ## The field does change. Solid nodes hold the reference value
        @test maximum(abs, φ[fluid] .- φ0[fluid]) > 0.1
        @test all(==(1), φ[.!fluid])

        ## Starting from a uniform field, the velocity divergence alone creates variations (conservative
        ## advection ∇·(φu)). The total is unchanged
        uniform = ScalarField(lat, dims; κ = 0.08, Λ, T, solid, velocity, initial = 1)
        step!(uniform, 30)
        φ = scalar(uniform)
        @test maximum(abs, φ[fluid] .- 1) > 0.05
        ## In single precision without a reference value, the rounding error of the sum is correspondingly larger
        @test abs(sum(Float64, φ[fluid]) / sum(fluid) - 1) < (T == Float64 ? 1e-13 : 1e-5)
    end

    @testset "periodic domain: conservation and a uniform field $(nameof(typeof(lat)))" for lat in SCALAR_LATTICES
        D = spacedim(lat)
        ## A uniform field does not change in a uniform flow
        field = ScalarField(lat, ntuple(_ -> 8, D); κ = 0.1, T = Float64, initial = 0.7,
                            velocity = ntuple(d -> 0.05 / d, D))
        step!(field, 50)
        @test all(x -> abs(x - 0.7) < 1e-14, scalar(field))
    end

    @testset "pure diffusion: decay of a sine wave $(nameof(typeof(lat))) Λ = $Λ" for lat in SCALAR_LATTICES,
        Λ in (nothing, 1 / 4, 3 / 16)

        κ = 0.1
        κ16, κ32 = first(sc_sine_decay(lat, 16; κ, Λ)), first(sc_sine_decay(lat, 32; κ, Λ))
        ## The decay rate matches κ k², and doubling the lattice cuts the error to 1/4
        @test abs(κ32 / κ - 1) < 4e-3
        @test 1.9 < log2(abs(κ16 - κ) / abs(κ32 - κ)) < 2.1
    end

    @testset "pure diffusion: small κ and large κ $(nameof(typeof(lat)))" for lat in SCALAR_LATTICES
        for κ in (0.01, 0.3)
            @test abs(first(sc_sine_decay(lat, 32; κ, Λ = nothing)) / κ - 1) < 4e-2
            @test abs(first(sc_sine_decay(lat, 32; κ, Λ = 3 / 16)) / κ - 1) < 2e-2
        end
    end

    @testset "pure diffusion: spreading of a Gaussian $(nameof(typeof(lat)))" for lat in SCALAR_LATTICES
        D = spacedim(lat)
        N, κ, σ0, nsteps = D == 2 ? (64, 0.1, 3.0, 200) : (48, 0.05, 2.5, 80)
        err, φ, exact = sc_gauss_run(lat, N; κ, u = ntuple(_ -> 0.0, D), σ0, nsteps)
        @test err < 1e-2
        for d in 1:D
            mean, var = sc_moments(φ, d)
            mean_exact, var_exact = sc_moments(exact, d)
            @test abs(mean - (N + 1) / 2) < 1e-10
            @test var_exact ≈ σ0^2 + 2κ * nsteps rtol = 1e-4
            ## The variance is σ₀² + 2κt. The initial distributions include the non-equilibrium part, so it
            ## matches from the first step
            @test abs(var / var_exact - 1) < 1e-4
        end
        ## Symmetric under swapping the axes
        @test φ ≈ permutedims(φ, D:-1:1)
    end

    @testset "initial non-equilibrium part" begin
        ## Starting from the equilibrium distribution alone, the variance is off by 2τ(1-τ)c_s²
        κ, σ0, nsteps = 0.1, 3.0, 100
        τ = 3κ + 0.5
        field = ScalarField(D2Q5(), (64, 64); κ, T = Float64, nonequilibrium = false,
                            initial = (i, j) -> sc_gauss(i, 32.5, σ0^2, 64) * sc_gauss(j, 32.5, σ0^2, 64))
        var = sc_moments(scalar(step!(field, nsteps)), 1)[2]
        @test var - (σ0^2 + 2κ * nsteps) ≈ 2τ * (1 - τ) / 3 rtol = 1e-3
    end

    @testset "variance grows by 2κ from the first step $(nameof(typeof(lat))) Λ = $Λ" for
        lat in SCALAR_LATTICES, Λ in (nothing, 1 / 4)

        ## Checks the sign and coefficient of the non-equilibrium part put in the initial distributions
        D = spacedim(lat)
        N, κ, σ0 = 48, 0.07, 3.0
        field = ScalarField(lat, ntuple(_ -> N, D); κ, Λ, T = Float64,
                            initial = (I...) -> prod(sc_gauss(I[d], (N + 1) / 2, σ0^2, N) for d in 1:D))
        vars = [sc_moments(scalar(step!(field, n)), 1)[2] for n in (0, 1, 1, 1)]
        @test all(isapprox.(diff(vars), 2κ; rtol = 1e-4))
    end

    @testset "Gaussian in a uniform flow $(nameof(typeof(lat))) Λ = $Λ" for lat in SCALAR_LATTICES,
        Λ in (nothing, 1 / 4)

        D = spacedim(lat)
        N, σ0, nsteps = D == 2 ? (96, 4.0, 200) : (48, 2.5, 80)
        κ = 0.05
        u = ntuple(d -> (0.08, 0.04, -0.06)[d], D)
        err, φ, exact = sc_gauss_run(lat, N; κ, Λ, u, σ0, nsteps)
        @test err < (Λ === nothing ? 1.5e-2 : 4e-2)
        ## The blob moves at velocity u
        for d in 1:D
            mean, var = sc_moments(φ, d)
            mean_exact, var_exact = sc_moments(exact, d)
            @test abs(mean_exact - ((N + 1) / 2 + u[d] * nsteps)) < 1e-4
            @test abs(mean - mean_exact) < 1e-3
            @test abs(var / var_exact - 1) < 2e-2
        end
        ## With the linear equilibrium distribution, the diffusivity along axis d becomes κ (1 - u_d²/c_s²).
        ## The analytic solution with this correction matches even better
        κd = ntuple(d -> κ * (1 - u[d]^2 * inv_cs2(lat, Float64)), D)
        corrected = sc_gauss_solution(size(φ), ntuple(_ -> (N + 1) / 2, D), σ0, u, κd, nsteps)
        @test sc_l2(φ, corrected) < err
        for d in 1:D
            @test abs(sc_moments(φ, d)[2] / sc_moments(corrected, d)[2] - 1) < 5e-4
        end
        ## Total
        @test sum(φ) ≈ sum(exact) rtol = 1e-10
    end

    @testset "Gaussian in a uniform flow: second-order convergence" begin
        ## Diffusive scaling: σ₀ ∝ N, u ∝ 1/N, t ∝ N²
        errs = map((1, 2)) do s
            first(sc_gauss_run(D2Q5(), 64s; κ = 0.05, u = (0.08 / s, 0.04 / s), σ0 = 4.0s, nsteps = 200 * s^2))
        end
        @test errs[1] < 6e-3
        @test 1.9 < log2(errs[1] / errs[2]) < 2.1
    end

    @testset "sine wave in a uniform flow: errors in phase speed and diffusivity" begin
        κ, u = 0.1, 0.1
        κeff, dspeed = sc_sine_decay(D2Q5(), 64; κ, Λ = nothing, u)
        @test abs(dspeed / u) < 2e-3
        ## With the linear equilibrium distribution, κ_eff = κ (1 - u²/c_s²)
        @test abs(κeff / (κ * (1 - 3u^2)) - 1) < 2e-3
    end

    @testset "diffusion between zero-flux walls $(nameof(typeof(lat))) Λ = $Λ" for lat in SCALAR_LATTICES,
        Λ in (nothing, 1 / 4)

        ## The wall is halfway between the solid and fluid nodes. cos(π y / H) decays as exp(-κ (π/H)² t)
        D = spacedim(lat)
        H, κ = 16, 0.1
        n = H + 2
        k = π / H
        wall = (I...) -> I[end] == 1 || I[end] == n
        field = ScalarField(lat, (ntuple(_ -> 4, D - 1)..., n); κ, Λ, T = Float64, solid = wall,
                            initial = (I...) -> 1 + 0.1 * cos(k * (I[end] - 1.5)))
        amplitude(φ) = sum((φ[I] - 1) * cos(k * (I[D] - 1.5)) for I in CartesianIndices(φ) if 1 < I[D] < n)
        a0 = amplitude(scalar(field))
        nsteps = round(Int, 0.05 * (2H)^2 / κ)
        step!(field, nsteps)
        φ = scalar(field)
        @test abs(-log(amplitude(φ) / a0) / (k^2 * nsteps) / κ - 1) < 4e-3
        ## The shape stays a cosine
        profile = [φ[ntuple(_ -> 1, D - 1)..., j] - 1 for j in 2:n-1]
        shape = [cos(k * (j - 1.5)) for j in 2:n-1]
        @test maximum(abs, profile ./ profile[1] .- shape ./ shape[1]) < 2e-3
    end

    @testset "coupling to the flow: Taylor dispersion Λ = $Λ" for Λ in (nothing, 1 / 4)
        ## Poiseuille flow between parallel plates. The cross-section average concentration moves with the
        ## mean velocity U and spreads with K = κ (1 + Pe²/210), Pe = UH/κ. Measured from the decay rate and
        ## phase speed of a sine wave.
        H, L, κ, U, ν = 16, 512, 0.05, 0.05, 1 / 6
        n = H + 2
        wall = (i, j) -> j == 1 || j == n
        gforce = 12ν * U / H^2
        sim = Simulation(D2Q9(), (L, n); collision = TRT(ν = ν), T = Float64, force = (gforce, 0),
                         solid = wall,
                         velocity = (i, j) -> (gforce / (2ν) * (j - 1.5) * (H - (j - 1.5)), 0.0))
        k = 2π / L
        field = ScalarField(sim; κ, Λ, initial = (i, j) -> 1 + 0.1 * sin(k * (i - 1)))
        @test field.lattice === D2Q5()
        @test field.flags === sim.flags
        @test size(field) == size(sim) && eltype(field) == Float64
        fluid = .!issolid(sim)
        @test issolid(field) == issolid(sim)
        total0 = sum(scalar(field)[fluid])
        coefficient() = (φ = scalar(field); sum(φ[i, j] * cis(-k * (i - 1)) for i in 1:L, j in 2:n-1))
        advance!(nsteps) = for _ in 1:nsteps
            step!(sim)
            step!(field, sim)
        end
        ## Wait for the cross-channel relaxation (time H²/(4π²κ) ≈ 130) before measuring
        advance!(520)
        a0 = coefficient()
        nsteps = 2000
        advance!(nsteps)
        a1 = coefficient()
        @test sim.nsteps == field.nsteps == 2520
        u = velocity(sim)
        Umean = sum(u[1, j, 1] for j in 2:n-1) / H
        @test Umean ≈ U rtol = 1e-2
        Pe = Umean * H / κ
        K = -log(abs(a1) / abs(a0)) / (k^2 * nsteps)
        speed = -angle(a1 / a0) / (k * nsteps)
        ## At this resolution (H = 16), the error is below 1% for TRT (Λ = 1/4) and about 3% for BGK
        @test abs(K / (κ * (1 + Pe^2 / 210)) - 1) < (Λ === nothing ? 4e-2 : 1e-2)
        @test K > 2κ
        @test abs(speed / Umean - 1) < 1e-3
        @test abs(sum(scalar(field)[fluid]) / total0 - 1) < 1e-12
        ## The flow is symmetric between the walls, so the scalar field is symmetric too
        φ = scalar(field)
        @test maximum(abs, φ[:, 2:n-1] .- φ[:, n-1:-1:2]) < 1e-12
    end

    @testset "coupling to the flow: same with an EsotericPull flow $(nameof(typeof(lat)))" for lat in (D2Q9(), D3Q19())
        ## The same velocity field is passed whatever the streaming scheme of the flow. Compare after both an
        ## even and an odd number of steps
        D, n = spacedim(lat), 12
        dims = (16, ntuple(_ -> 4, D - 2)..., n)
        make(streaming) = begin
            sim = Simulation(lat, dims; collision = TRT(ν = 0.1), T = Float64, streaming,
                             force = ntuple(d -> d == 1 ? 1e-4 : 0, D),
                             solid = (I...) -> I[end] == 1 || I[end] == n)
            sim, ScalarField(sim; κ = 0.05, initial = (I...) -> exp(-(I[1] - 5)^2 / 6))
        end
        a, b = make(TwoGrid()), make(EsotericPull())
        still = ScalarField(D == 2 ? D2Q5() : D3Q7(), dims; κ = 0.05, T = Float64,
                            solid = (I...) -> I[end] == 1 || I[end] == n,
                            initial = (I...) -> exp(-(I[1] - 5)^2 / 6))
        for nsteps in (200, 1)
            for (sim, field) in (a, b), _ in 1:nsteps
                step!(sim)
                step!(field, sim)
            end
            step!(still, nsteps)
            @test maximum(abs, scalar(a[2]) .- scalar(b[2])) < 1e-12
        end
        ## Carried by the flow: compared with the field in a fluid at rest, the blob shifts downstream
        ## (the phase moves in the negative direction)
        φ, φstill = scalar(a[2]), scalar(still)
        shift(φ) = angle(sum(φ[I] * cis(-2π * (I[1] - 5) / 16) for I in CartesianIndices(φ)))
        @test shift(φ) < shift(φstill) - 0.05
    end

    @testset "coupling to the flow: around a 3D obstacle" begin
        ## No analytic solution. Only check conservation and symmetry
        dims = (24, 16, 16)
        sphere = (i, j, k) -> (i - 8)^2 + (j - 8.5)^2 + (k - 8.5)^2 < 3.2^2
        sim = Simulation(D3Q19(), dims; collision = TRT(ν = 0.1), T = Float64, force = (2e-5, 0, 0),
                         solid = sphere)
        step!(sim, 200)
        field = ScalarField(sim; κ = 0.05, Λ = 1 / 4,
                            initial = (i, j, k) -> exp(-((i - 18)^2 + (j - 8.5)^2 + (k - 8.5)^2) / 8))
        @test field.lattice === D3Q7()
        fluid = .!issolid(sim)
        total0 = sum(scalar(field)[fluid])
        for _ in 1:300
            step!(sim)
            step!(field, sim)
        end
        φ = scalar(field)
        @test abs(sum(φ[fluid]) / total0 - 1) < 1e-12
        @test all(iszero, φ[.!fluid])
        ## Carried in the flow direction, and symmetric about the planes through the obstacle center
        @test maximum(abs, φ .- reverse(φ; dims = 2)) < 1e-12
        @test maximum(abs, φ .- permutedims(φ, (1, 3, 2))) < 1e-12
        @test sum(φ[1:6, :, :]) > sum(φ[13:18, :, :]) / 10
    end

    @testset "reference value `reference`" begin
        ## Small variations around a reference value. The result does not depend on the reference value, and
        ## in single precision it reduces cancellation
        run(T, reference) = scalar(step!(ScalarField(D2Q5(), (32, 4); κ = 0.1, T, reference,
                                                     velocity = (0.05, 0.0),
                                                     initial = (i, j) -> 1 + 1e-4 * sin(2π * (i - 1) / 32)), 200))
        exact = run(Float64, 0)
        @test run(Float64, 1) ≈ exact rtol = 1e-13
        err0 = maximum(abs, run(Float32, 0) .- exact)
        err1 = maximum(abs, run(Float32, 1) .- exact)
        @test err1 < 1e-7
        @test err1 < err0 / 50
    end

    @testset "advect_deviation: carrying φ - φ₀ $T" for T in (Float64, Float32)
        ## A velocity field with nonzero divergence (as the weakly compressible flow of the lattice has), an
        ## obstacle, a fixed-value wall, a source and a periodic box
        dims = (16, 16)
        solid = (i, j) -> (i - 8.5)^2 + (j - 8.5)^2 < 3.2^2 || j == 1
        velocity = (i, j) -> (0.05 * sin(2π * j / 16) + 0.03 * sin(2π * i / 16), 0.04 * cos(2π * i / 16))
        build(shift; kw...) = ScalarField(D2Q5(), dims; κ = 0.08, Λ = 1 / 4, T, solid, velocity,
                                          initial = (i, j) -> shift + 0.5 * sin(2π * i / 16),
                                          wall_value = (i, j) -> j == 1 ? shift + 1.0 : nothing, source = 1e-4, kw...)
        fluid = .!issolid(build(0))
        ## with reference 0 the deviation is φ itself: the same arithmetic as the conservative form
        a = step!(build(0; advect_deviation = true), 300)
        b = step!(build(0), 300)
        @test a.advect_deviation && !b.advect_deviation
        @test Array(a.g) == Array(b.g)
        ## set_scalar! from the host (number, array, function) also agrees with reference 0
        a2, b2 = step!(build(0; advect_deviation = true), 20), step!(build(0), 20)
        for x in (0.3, [0.01 * i * j for i in 1:16, j in 1:16], (i, j) -> 0.02 * i)
            set_scalar!(a2, x)
            set_scalar!(b2, x)
            @test Array(a2.g) == Array(b2.g)
        end
        @test Array(step!(a2, 10).g) == Array(step!(b2, 10).g)
        ## shifting φ, the reference and the boundary values together shifts the result and nothing else
        φ0 = scalar(a)[fluid]
        for shift in (20, 293.15)
            f = step!(build(shift; reference = shift, advect_deviation = true), 300)
            @test maximum(abs, scalar(f)[fluid] .- shift .- φ0) < (T == Float64 ? 1e-12 : 1e-4)
            ## the deviations themselves agree to the rounding of the shifted inputs
            @test Array(f.g) ≈ Array(a.g) rtol = (T == Float64 ? 1e-12 : 1e-5)
            ## the conservative form carries a source -φ₀ ∇·u that grows with the shift
            c = step!(build(shift; reference = shift), 300)
            @test maximum(abs, scalar(c)[fluid] .- shift .- φ0) > 0.1
        end
        ## the total over the fluid changes by the boundary flux and the source only, in either form
        f = build(1; reference = 1, advect_deviation = true)
        step!(f, 50)
        total = sum(Float64, scalar(f)[fluid])
        Q = sum(Float64, boundary_flux(f)) + 1e-4 * count(fluid)
        step!(f)
        @test sum(Float64, scalar(f)[fluid]) - total ≈ Q rtol = (T == Float64 ? 1e-10 : 1e-3)
        @test occursin("deviation advected", sprint(show, f))
        @test !occursin("deviation advected", sprint(show, b))
    end

    @testset "ways to give the velocity field" begin
        dims = (12, 10)
        v(i, j) = (0.05 * sin(2π * j / 10), 0.02)
        uarr = [v(i, j)[d] for i in 1:12, j in 1:10, d in 1:2]
        init = (i, j) -> exp(-((i - 6)^2 + (j - 5)^2) / 6)
        make(velocity) = ScalarField(D2Q5(), dims; κ = 0.1, T = Float64, velocity, initial = init)
        ref = scalar(step!(make(v), 40))
        @test scalar(step!(make(uarr), 40)) == ref
        ## The velocity given at construction is also used for the initial distributions, so the result
        ## changes if the initial field is not uniform.
        ## Passing the velocity later is compared on a field built with the same velocity
        @test scalar(step!(make(v), uarr, 40)) == ref
        @test scalar(step!(step!(make(v), 15), 25)) == ref
        ## Array initial value, uniform velocity
        a = ScalarField(D2Q5(), dims; κ = 0.1, T = Float64, velocity = (0.05, 0.02), initial = init)
        b = ScalarField(D2Q5(), dims; κ = 0.1, T = Float64, velocity = SVector(0.05, 0.02),
                        initial = [init(i, j) for i in 1:12, j in 1:10])
        @test scalar(step!(a, 10)) == scalar(step!(b, 10))
        @test step!(a, 0) === a && a.nsteps == 10
    end

    @testset "also solvable on a flow lattice" begin
        @test abs(first(sc_sine_decay(D2Q9(), 32; κ = 0.1, Λ = nothing)) / 0.1 - 1) < 4e-3
    end

    @testset "loosely typed input and display" begin
        field = ScalarField(D2Q5(), [8, 8]; κ = 1 // 10, initial = 1, velocity = (0, 0.05f0))
        @test field isa ScalarField{2,5,Float32}
        @test eltype(field) == Float32 && size(field) == (8, 8)
        @test diffusivity(field) ≈ 0.1f0
        @test scalar(field) == ones(Float32, 8, 8)
        @test occursin("ScalarField(D2Q5, 8×8, Float32", sprint(show, field))
        @test occursin("BGK", sprint(show, field))
        @test occursin("TRT", sprint(show, ScalarField(D3Q7(), (4, 4, 4); κ = 0.1, Λ = 1 / 4)))
        for lat in SCALAR_LATTICES, Λ in (nothing, 1 / 4), T in (Float32, Float64)
            f = ScalarField(lat, ntuple(_ -> 4, spacedim(lat)); κ = 0.07, Λ, T)
            @test diffusivity(f) isa T
            @test diffusivity(f) ≈ T(0.07)
        end
    end

    @testset "argument checks" begin
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0)
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = -0.1)
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = Inf)
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0.1, Λ = 0)
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8, 8); κ = 0.1)
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0.1, solid = falses(8, 4))
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0.1, velocity = (0.1, 0.0, 0.0))
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0.1, velocity = zeros(8, 8, 3))
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0.1, velocity = (NaN, 0.0))
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0.1, initial = zeros(4, 4))
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0.1, initial = NaN)
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0.1, reference = Inf)
        field = ScalarField(D2Q5(), (8, 8); κ = 0.1, T = Float64)
        @test_throws ArgumentError step!(field, -1)
        @test_throws ArgumentError step!(field, zeros(8, 8, 3))
        @test_throws ArgumentError step!(field, zeros(Float32, 8, 8, 2))
        ## Arrays of another type (which may differ in index origin or bounds-check assumptions) are rejected
        @test_throws ArgumentError step!(field, view(zeros(8, 8, 3), :, :, 1:2))
        @test step!(field, zeros(8, 8, 2), 2).nsteps == 2
        @test_throws ArgumentError ScalarField(D2Q5(), (0, 8); κ = 0.1)
        ## Relaxation rates that cannot be represented in single precision
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 1e-10)
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0.1, Λ = 1e60)
        @test ScalarField(D2Q5(), (8, 8); κ = 1e-10, T = Float64) isa ScalarField
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0.1, reference = 1e100)
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0.1, initial = 1e100)
        ## Unsigned-integer initial and reference values
        @test scalar(ScalarField(D2Q5(), (4, 4); κ = 0.1, initial = 0x00, reference = 0x01)) == zeros(Float32, 4, 4)
        ## A scalar lattice cannot be used for a flow simulation
        @test_throws ArgumentError Simulation(D2Q5(), (8, 8); collision = BGK(ν = 0.1))
        @test_throws ArgumentError Simulation(D3Q7(), (8, 8, 8); collision = BGK(ν = 0.1))
        sim = Simulation(D2Q9(), (8, 6); collision = BGK(ν = 0.1), T = Float64)
        @test_throws ArgumentError step!(field, sim)
        ## A field built from a Simulation has no velocity field of its own
        coupled = ScalarField(sim; κ = 0.1)
        @test_throws ArgumentError step!(coupled)
        @test step!(coupled, sim, 3).nsteps == 3
        ## Cannot be paired with another Simulation (it does not share the solid flags)
        other = Simulation(D2Q9(), (8, 6); collision = BGK(ν = 0.1), T = Float64, solid = (i, j) -> j == 1)
        @test_throws ArgumentError step!(coupled, other)
        ## A field with its own velocity field can be advanced with the velocity of any Simulation of the
        ## matching size
        own = ScalarField(D2Q5(), (8, 6); κ = 0.1, T = Float64)
        @test step!(own, other).nsteps == 1
        @test_throws ArgumentError ScalarField(sim; κ = 0.1, lattice = D3Q7())
    end
end
