# Turbulence models (Smagorinsky, WALE).
using LatticeBoltzmann, Test
using LatticeBoltzmann: collide, equilibrium, moments, with_precision, SVector, scale_viscosity,
                        local_collision, shear_relaxation, stress_projection, nonequilibrium_stress,
                        stress_norm, smagorinsky_time, viscosity_scale, wale_operator, velocity_gradient,
                        LocalViscosity, velocities, weights

# Build pre-collision distributions for a strain rate `S` (symmetric, tuple of rows) and an effective relaxation
# time `τ`. First order of the Chapman-Enskog expansion: Π = -(2/3) ρ τ S. With a body force, the momentum is
# ρu - F/2 and the non-equilibrium part of the second moment is Π - (uF + Fu)/2.
function strained_distribution(lat, ρ::T, u::SVector{D,T}, S, τ, F::SVector{D,T}) where {D,T}
    c, w = velocities(lat), weights(lat, T)
    Π = ntuple(a -> SVector{D,T}(ntuple(b -> T(-2 * ρ * τ * S[a][b] / 3 - (u[a] * F[b] + F[a] * u[b]) / 2), D)), D)
    return ntuple(q -> equilibrium(ρ - 1, u, lat, q) + stress_projection(Π, lat, q) -
                       w[q] * 3 * sum(c[q] .* F) / 2, nq(lat))
end

# Example of a symmetric, traceless strain rate
strain(::Val{2}, γ) = ((0.3γ, γ), (γ, -0.3γ))
strain(::Val{3}, γ) = ((0.3γ, γ, -0.4γ), (γ, 0.5γ, 0.2γ), (-0.4γ, 0.2γ, -0.8γ))
strain_magnitude(S) = sqrt(2 * sum(sum(abs2, row) for row in S))

operators_for(lat, τ) = lat isa D3Q19 ?
    (BGK(; τ), TRT(; τ), TRT(; τ, Λ = 1 / 12), Regularized(; τ), RecursiveRegularized(; τ)) :
    (BGK(; τ), TRT(; τ), TRT(; τ, Λ = 1 / 12), Regularized(; τ), RecursiveRegularized(; τ),
     CentralMoment(; τ, ωb = 1.3, ωh = 0.9), Cumulant(; τ, ωb = 1.3, ωh = 0.9))

# Rebuild an operator of the same kind with a different shear relaxation time
retime(op::BGK, τ) = BGK(; τ)
retime(op::TRT, τ) = TRT(; τ, Λ = (1 / op.ωp - 0.5) * (1 / op.ωm - 0.5))
retime(op::Regularized, τ) = Regularized(; τ)
retime(op::RecursiveRegularized, τ) = RecursiveRegularized(; τ)
retime(op::CentralMoment, τ) = CentralMoment(; τ, ωb = op.ωb, ωh = op.ωh)
retime(op::Cumulant, τ) = Cumulant(; τ, ωb = op.ωb, ωh = op.ωh)

struct NoScaleCollision <: LatticeBoltzmann.AbstractCollision end

@testset "turbulence models" begin
    @testset "argument checks" begin
        sm = Smagorinsky(BGK(ν = 0.01))
        @test sm.constant == 0.1
        @test Smagorinsky(TRT(ν = 0.01); C = 0.17).constant == 0.17
        @test WALE(BGK(ν = 0.01)).constant == 0.325
        @test viscosity(sm) ≈ 0.01
        @test viscosity(WALE(TRT(ν = 0.02))) ≈ 0.02
        @test shear_relaxation(sm) == shear_relaxation(BGK(ν = 0.01))
        for Model in (Smagorinsky, WALE)
            @test_throws ArgumentError Model(BGK(ν = 0.01); C = -0.1)
            @test_throws ArgumentError Model(BGK(ν = 0.01); C = NaN)
            @test_throws ArgumentError Model(BGK(ν = 0.01); C = Inf)
            ## Cannot be nested
            @test_throws ArgumentError Model(Smagorinsky(BGK(ν = 0.01)))
            @test_throws ArgumentError Model(WALE(BGK(ν = 0.01)))
            @test_throws ArgumentError Model(LocalViscosity(BGK(ν = 0.01), ones(4, 4)))
            ## Operators whose viscosity cannot be changed, operators with zero viscosity
            @test_throws ArgumentError Model(NoScaleCollision())
            @test_throws ArgumentError Model(BGK(2.0))   # ω = 2: τ = 1/2 (BGK(τ = 0.5) itself throws)
            ## The lattice restriction of the central-moment family is still checked when wrapped
            @test_throws ArgumentError Simulation(D3Q19(), (4, 4, 4); collision = Model(Cumulant(ν = 0.1)))
        end
        ## Converting the precision. Smagorinsky stays isbits
        sm32 = with_precision(Float32, Smagorinsky(TRT(ν = 0.01); C = 0.2))
        @test sm32 isa Smagorinsky{TRT{Float32},Float32}
        @test isbits(sm32)
        @test sm32.constant === 0.2f0
        sim = Simulation(D2Q9(), (8, 8); collision = WALE(BGK(ν = 0.01)))
        @test sim.collision isa WALE{BGK{Float32},Float32}
        ## WALE holds the simulation's own arrays
        @test sim.collision.u === sim.u
        @test sim.collision.flags === sim.flags
        @test occursin("WALE", sprint(show, sim))
        @test occursin("Smagorinsky + sponge",
                       sprint(show, Simulation(D2Q9(), (8, 8); collision = sm, sponge = (i, j) -> i > 4 ? 2 : 1)))
        ## The adjoint (adjoint.jl) does not support WALE. Smagorinsky is supported (issue #53)
        @test_throws ArgumentError LatticeBoltzmann._check_adjoint(sim)
        @test LatticeBoltzmann._check_adjoint(Simulation(D2Q9(), (8, 8); collision = sm)) === nothing
        @test LatticeBoltzmann._check_adjoint(Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.01))) === nothing
        ## Without a turbulence model the eddy viscosity is zero
        plain = Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.01))
        @test eddy_viscosity(plain) == zeros(Float32, 8, 8)
    end

    @testset "relaxation time formula $T" for T in (Float32, Float64)
        ## τ = τ₀ + τ_t is the positive root of τ² - τ₀ τ - 9 C² Q / (2ρ) = 0
        for τ0 in (0.5001, 0.51, 0.8, 1.5), C in (0.05, 0.1, 0.2), Q in (1e-9, 1e-6, 1e-3, 0.1), ρ in (0.9, 1.1)
            τt = smagorinsky_time(T(1 / τ0), T(C), T(Q), T(ρ))
            @test τt isa T
            exact = (sqrt(big(τ0)^2 + 18 * big(C)^2 * big(Q) / big(ρ)) - big(τ0)) / 2
            ## No cancellation at small Q, even in single precision
            @test τt ≈ T(exact) rtol = (T == Float32 ? 1f-5 : 1e-12)
            ## Satisfies the quadratic τ (τ - τ₀) = 9 C² Q / (2ρ)
            @test (τ0 + exact) * exact ≈ 9 * big(C)^2 * big(Q) / (2 * big(ρ)) rtol = 1e-30
        end
        @test smagorinsky_time(T(1.9), T(0), T(0.01), T(1)) === zero(T)
        @test smagorinsky_time(T(1.9), T(0.1), T(0), T(1)) === zero(T)
        ## Viscosity factor: 1 + ν_t / ν
        for ω in (0.7, 1.3, 1.99), τt in (0.0, 1e-4, 0.3)
            ν = (1 / ω - 0.5) / 3
            @test viscosity_scale(T(ω), T(τt)) ≈ 1 + τt / 3 / ν rtol = (T == Float32 ? 1f-4 : 1e-12)
        end
        @test viscosity_scale(T(1.7), zero(T)) === one(T)
    end

    @testset "stress magnitude" begin
        ## The trace is not counted
        Π = (SVector(0.3, 0.1), SVector(0.1, -0.2))
        iso = (SVector(0.7, 0.0), SVector(0.0, 0.7))
        @test stress_norm(Π) ≈ sqrt(2 * (0.25^2 * 2 + 2 * 0.1^2))
        @test stress_norm(map(+, Π, iso)) ≈ stress_norm(Π)
        @test stress_norm(iso) < 1e-7
        Π3 = (SVector(0.0, 0.2, 0.0), SVector(0.2, 0.0, 0.0), SVector(0.0, 0.0, 0.0))
        @test stress_norm(Π3) ≈ sqrt(2 * 2 * 0.2^2)
    end

    ## Effective relaxation rate per node. Compute the self-consistent relaxation time τ = τ₀ + 3 C² |S|
    ## directly from the strain rate S, set up distributions for that τ, and compare the eddy viscosity and
    ## the collision result
    @testset "node eddy viscosity and collision $(nameof(typeof(lat))) $T" for lat in (D2Q9(), D3Q19(), D3Q27()),
        T in (Float32, Float64)

        D = spacedim(lat)
        rtol = T == Float32 ? 2f-3 : 1e-9
        for τ0 in (0.503, 0.6, 1.1), C in (0.1, 0.17), γ in (1e-3, 2e-2), withforce in (false, true)
            S = strain(Val(D), γ)
            τ = τ0 + 3 * C^2 * strain_magnitude(S)
            ρ = T(1.03)
            u = SVector{D,T}(ntuple(d -> 0.02 * d - 0.03, D))
            F = withforce ? SVector{D,T}(ntuple(d -> 1e-4 * (2 - d), D)) : zero(SVector{D,T})
            fl = strained_distribution(lat, ρ, u, S, τ, F)
            δρ, v = moments(fl, lat, F)
            @test v ≈ u rtol = (T == Float32 ? 1f-4 : 1e-12)
            for op in operators_for(lat, τ0)
                sm = with_precision(T, Smagorinsky(op; C))
                @test eddy_viscosity(sm, fl, δρ, v, lat, F) ≈ C^2 * strain_magnitude(S) rtol = rtol
                ## Matches a collision with the same operator at relaxation time τ
                out = collide(sm, fl, δρ, v, lat, F)
                ref = collide(with_precision(T, retime(op, τ)), fl, δρ, v, lat, F)
                @test out isa NTuple{nq(lat),T}
                @test maximum(abs, out .- ref) < (T == Float32 ? 2f-7 : 1e-13)
                ## Differs from a collision with the molecular viscosity alone
                base = collide(with_precision(T, op), fl, δρ, v, lat, F)
                γ > 1e-2 && τ0 < 1 && @test maximum(abs, out .- base) > 100 * maximum(abs, out .- ref)
            end
        end
    end

    @testset "constant 0 equals the wrapped operator $(nameof(typeof(lat))) $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q27()), streaming in (TwoGrid(), EsotericPull())

        D = spacedim(lat)
        dims = ntuple(_ -> 8, D)
        common = (; T = Float64, streaming, solid = (I...) -> I[end] == 1,
                  force = ntuple(d -> d == 1 ? 1e-5 : 0, D),
                  velocity = (I...) -> ntuple(d -> 0.03 * sin(2π * I[mod1(d + 1, D)] / 8), D))
        for op in operators_for(lat, 0.6), Model in (Smagorinsky, WALE)
            a = step!(Simulation(lat, dims; collision = Model(op; C = 0), common...), 21)
            b = step!(Simulation(lat, dims; collision = op, common...), 21)
            @test velocity(a) == velocity(b)
            @test density(a) == density(b)
            @test all(iszero, eddy_viscosity(a))
        end
    end

    ## Smagorinsky also acts in laminar shear flow. For body-force-driven flow between parallel plates, the
    ## momentum balance (ν + C² |u'|) u' = g (H/2 - y) gives u' in closed form
    @testset "Poiseuille flow: Smagorinsky $(nameof(typeof(op))) $(nameof(typeof(streaming)))" for
        op in (TRT(ν = 0.02), BGK(ν = 0.02), Cumulant(ν = 0.02)), streaming in (TwoGrid(), EsotericPull())

        ny, ν, C, g = 66, 0.02, 0.6, 2e-6
        H = ny - 2
        sim = Simulation(D2Q9(), (4, ny); collision = Smagorinsky(op; C), T = Float64, streaming,
                         force = (g, 0), solid = (i, j) -> j == 1 || j == ny)
        step!(sim, 150_001)
        y = (2:ny-1) .- 1.5
        root(s) = sqrt(ν^2 + 4 * C^2 * g * s)
        shear(y) = (root(abs(H / 2 - y)) - ν) / (2 * C^2)
        exact(y) = (-ν * y + (root(H / 2)^3 - root(H / 2 - y)^3) / (6 * C^2 * g)) / (2 * C^2)
        uexact = [exact(min(yj, H - yj)) for yj in y]
        u = velocity(sim)[2, 2:ny-1, 1]
        @test maximum(abs, u .- uexact) / maximum(uexact) < 5e-3
        ## The eddy viscosity has an effect: differs from the parabola with the molecular viscosity alone
        @test maximum(abs, u .- g / 2ν .* y .* (H .- y)) / maximum(uexact) > 0.03
        ## The eddy viscosity matches C² |u'| from the analytical strain rate
        νt = eddy_viscosity(sim)[2, 2:ny-1]
        @test maximum(abs, νt .- C^2 .* shear.(y)) / (C^2 * shear(0.5)) < 1e-2
        @test maximum(νt) > 0.05 * ν
        @test all(iszero, eddy_viscosity(sim)[:, [1, ny]])
    end

    @testset "WALE formula $T" for T in (Float32, Float64)
        rows(M) = ntuple(a -> SVector{size(M, 1),T}(M[a, :]), size(M, 1))
        ## Computed straight from the definition (2D is embedded in 3D)
        function direct(M)
            G = zeros(3, 3)
            G[1:size(M, 1), 1:size(M, 2)] .= M
            S = (G + G') / 2
            H = G * G
            Sd = (H + H') / 2 - sum(H[i, i] for i in 1:3) / 3 * [i == j for i in 1:3, j in 1:3]
            a, b = sum(abs2, S), sum(abs2, Sd)
            return b^1.5 / (a^2.5 + b^1.25)
        end
        γ = 0.01
        ## Zero for pure shear (g² = 0)
        @test wale_operator(rows([0 γ; 0 0])) === zero(T)
        @test wale_operator(rows([0 0 0; γ 0 0; 0 0 0])) === zero(T)
        @test wale_operator(rows([0 0 γ; 0 0 0; 0 0 0])) === zero(T)
        ## For rigid rotation (S = 0), the limit of the original formula (Sᵈ:Sᵈ)^(1/4) = (2/3)^(1/4) γ.
        ## Zero without a gradient (not NaN)
        @test wale_operator(rows([0 γ; -γ 0])) ≈ (2 / 3)^0.25 * γ rtol = (T == Float32 ? 1f-5 : 1e-12)
        @test wale_operator(rows([0 γ 0; -γ 0 0; 0 0 0])) ≈ (2 / 3)^0.25 * γ rtol = (T == Float32 ? 1f-5 : 1e-12)
        ## Finite and matching the original formula when rotation dominates strain, and for extremely small or
        ## large gradients
        for ε in (1e-3, 1e-8, 1e-14)
            M = [ε * γ γ; -γ -ε * γ]
            @test wale_operator(rows(M)) ≈ direct(M) rtol = (T == Float32 ? 1f-4 : 1e-10)
        end
        for λ in (1e-12, 1e-9, 1e6)
            v = wale_operator(rows(λ .* [0.3γ γ; -0.2γ -0.3γ]))
            @test isfinite(v) && v >= 0
        end
        @test wale_operator(rows(zeros(3, 3))) === zero(T)
        ## General gradients
        rtol = T == Float32 ? 1f-4 : 1e-12
        for M in ([γ 0; 0 -γ], [0.3γ γ; -0.2γ -0.3γ], [γ 0 0; 0 -0.5γ 0; 0 0 -0.5γ],
                  [0.2γ γ -0.4γ; 0.3γ 0.5γ 0.2γ; -0.4γ 0.7γ -0.7γ])
            @test wale_operator(rows(M)) ≈ direct(M) rtol = rtol
            ## Same with the directions swapped (transposed)
            @test wale_operator(rows(M')) ≈ direct(M) rtol = rtol
            ## Proportional to the velocity gradient. Small gradients give no zero or NaN in single precision
            for λ in (1e-2, 1e-4, 1e2)
                @test wale_operator(rows(λ .* M)) ≈ λ * direct(M) rtol = rtol
            end
        end
        ## Pure strain in 2D: a = 2γ², b = 2γ⁴/3
        @test wale_operator(rows([γ 0; 0 -γ])) ≈ (2γ^4 / 3)^1.5 / ((2γ^2)^2.5 + (2γ^4 / 3)^1.25) rtol = rtol
    end

    @testset "finite-difference velocity gradient $T" for T in (Float32, Float64)
        ## For a quadratic velocity field it agrees to rounding error, including the one-sided formula next to
        ## walls. The walls are halfway between the solid nodes j = 1, j = ny and their fluid neighbours
        ## (y = 0 and y = H), and the solid nodes hold the wall velocity
        nx, ny = 6, 9
        H = ny - 2
        flags = zeros(UInt8, nx, ny)
        flags[:, 1] .= 0x01
        flags[:, ny] .= 0x01
        Uw = 0.03
        ux(y) = 0.01 + 0.002 * y * (H - y) + Uw * y / H
        u = zeros(T, nx, ny, 2)
        for i in 1:nx, j in 1:ny
            u[i, j, 1] = j == 1 ? ux(0) : j == ny ? ux(H) : ux(j - 1.5)
            u[i, j, 2] = 0.004 * i
        end
        tol = T == Float32 ? 2f-6 : 1e-14
        for j in 2:ny-1
            g = velocity_gradient(u, flags, CartesianIndex(3, j))
            y = j - 1.5
            @test g[2][1] ≈ 0.002 * (H - 2y) + Uw / H atol = tol
            @test g[1][1] ≈ 0 atol = tol
            @test g[1][2] ≈ 0.004 atol = tol
            @test g[2][2] ≈ 0 atol = tol
        end
        ## The domain edges are periodic: u_y = 0.004 i wraps around at the edge
        @test velocity_gradient(u, flags, CartesianIndex(1, 4))[1][2] ≈ 0.004 * (2 - nx) / 2 atol = tol
        ## Solid on both sides (a single fluid node)
        thin = zeros(UInt8, 4, 3)
        thin[:, [1, 3]] .= 0x01
        v = zeros(T, 4, 3, 2)
        v[:, 3, 1] .= 0.02
        @test velocity_gradient(v, thin, CartesianIndex(2, 2))[2][1] ≈ 0.02 atol = tol
    end

    ## WALE has no effect in pure shear flow
    @testset "laminar shear flow: WALE $(nameof(typeof(lat))) $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q19()), streaming in (TwoGrid(), EsotericPull())

        D = spacedim(lat)
        ny, ν, g = 18, 0.05, 1e-5
        H = ny - 2
        dims = (ntuple(_ -> 4, D - 1)..., ny)
        common = (; T = Float64, streaming, force = ntuple(d -> d == 1 ? g : 0, D),
                  solid = (I...) -> I[end] == 1 || I[end] == ny)
        sim = step!(Simulation(lat, dims; collision = WALE(TRT(; ν); C = 0.5), common...), 12_001)
        ref = step!(Simulation(lat, dims; collision = TRT(; ν), common...), 12_001)
        y = (2:ny-1) .- 1.5
        u = velocity(sim)
        uref = velocity(ref)
        @test maximum(abs, selectdim(u, D + 1, 1)[ntuple(_ -> 2, D - 1)..., 2:ny-1] .- g / 2ν .* y .* (H .- y)) /
              (g * H^2 / 8ν) < 1e-6
        @test maximum(abs, u .- uref) < 1e-12
        ## The eddy viscosity is negligible next to the molecular viscosity (conditions where Smagorinsky gives
        ## C² |u'| ≈ 2e-4)
        @test maximum(eddy_viscosity(sim)) < 1e-10
        @test maximum(eddy_viscosity(step!(Simulation(lat, dims; collision = Smagorinsky(TRT(; ν); C = 0.5),
                                                      common...), 2000))) > 1e-5
    end

    @testset "Couette flow (moving wall): WALE $(nameof(typeof(streaming)))" for
        streaming in (TwoGrid(), EsotericPull())

        ny, U = 12, 0.04
        common = (; T = Float64, streaming, solid = (i, j) -> j == 1 || j == ny,
                  wall_velocity = (i, j) -> j == ny ? (U, 0.0) : (0.0, 0.0))
        sim = step!(Simulation(D2Q9(), (4, ny); collision = WALE(TRT(ν = 0.1); C = 0.5), common...), 4001)
        @test sim.moving_walls
        @test velocity(sim)[2, 2:ny-1, 1] ≈ U .* ((2:ny-1) .- 1.5) ./ (ny - 2) rtol = 1e-8
        @test maximum(eddy_viscosity(sim)) < 1e-10
    end

    ## WALE does act in a flow with vortices. `eddy_viscosity(sim)` matches the value computed directly from
    ## the velocity field
    @testset "flow with vortices $(nameof(typeof(lat)))" for lat in (D2Q9(), D3Q19())
        D = spacedim(lat)
        N = 16
        dims = ntuple(_ -> N, D)
        k = 2π / N
        vel(I...) = (0.05 * sin(k * I[1]) * cos(k * I[2]), -0.05 * cos(k * I[1]) * sin(k * I[2]),
                     ntuple(_ -> 0.0, D - 2)...)
        make(collision; kwargs...) = Simulation(lat, dims; collision, T = Float64, velocity = vel, kwargs...)
        energy(sim) = sum(abs2, velocity(sim))
        base = step!(make(TRT(ν = 0.002)), 200)
        for Model in (Smagorinsky, WALE)
            two = step!(make(Model(TRT(ν = 0.002); C = 0.5)), 200)
            eso = step!(make(Model(TRT(ν = 0.002); C = 0.5); streaming = EsotericPull()), 200)
            νt = eddy_viscosity(two)
            @test all(isfinite, νt)
            @test maximum(νt) > 1e-4
            ## Decays faster because of the eddy viscosity
            @test energy(two) < 0.97 * energy(base)
            ## Independent of the streaming scheme
            @test velocity(two) ≈ velocity(eso) rtol = 1e-9
            @test νt ≈ eddy_viscosity(eso) rtol = 1e-7
        end
        ## Compute the WALE eddy viscosity directly from the velocity field
        sim = step!(make(WALE(TRT(ν = 0.002); C = 0.5)), 200)
        u = velocity(sim)
        flags = zeros(UInt8, dims)
        direct = [0.5^2 * wale_operator(velocity_gradient(u, flags, I)) for I in CartesianIndices(dims)]
        @test eddy_viscosity(sim) ≈ direct rtol = 1e-12
        ## The Smagorinsky eddy viscosity is close to C² |S| from finite differences of the velocity (within the
        ## finite-difference and Chapman-Enskog errors)
        sm = step!(make(Smagorinsky(TRT(ν = 0.002); C = 0.5)), 200)
        u = velocity(sm)
        function strain_rate(I)
            g = velocity_gradient(u, flags, I)
            return sqrt(2 * sum(abs2((g[a][b] + g[b][a]) / 2) for a in 1:D, b in 1:D))
        end
        fd = [0.5^2 * strain_rate(I) for I in CartesianIndices(dims)]
        ## At N = 16 the difference is 14-19%. It decreases with grid refinement (test below)
        @test maximum(abs, eddy_viscosity(sm) .- fd) / maximum(fd) < 0.25
    end

    ## The difference between the eddy viscosity from the non-equilibrium stress and C² |S| from finite
    ## differences of the velocity decreases with grid refinement (diffusive scaling: velocity proportional to
    ## the grid spacing, compared at the same physical time)
    @testset "convergence of the Smagorinsky eddy viscosity" begin
        function difference(N)
            k, U = 2π / N, 0.8 / N
            sim = Simulation(D2Q9(), (N, N); collision = Smagorinsky(TRT(ν = 0.002); C = 0.5), T = Float64,
                             velocity = (i, j) -> (U * sin(k * i) * cos(k * j), -U * cos(k * i) * sin(k * j)))
            step!(sim, 200 * (N ÷ 16)^2)
            u = velocity(sim)
            flags = zeros(UInt8, N, N)
            function strain_rate(I)
                g = velocity_gradient(u, flags, I)
                return sqrt(2 * sum(abs2((g[a][b] + g[b][a]) / 2) for a in 1:2, b in 1:2))
            end
            fd = [0.5^2 * strain_rate(I) for I in CartesianIndices((N, N))]
            return maximum(abs, eddy_viscosity(sim) .- fd) / maximum(fd)
        end
        e16, e32, e64 = difference(16), difference(32), difference(64)
        @test e16 < 0.2
        @test e32 < e16 / 2
        @test e64 < e32 / 2
        @test e64 < 0.03
    end

    ## Treatment of the force term: accelerating a uniform flow with a uniform force gives no strain, so no eddy
    ## viscosity. If the sign of the force correction (uF + Fu)/2 in the non-equilibrium stress were wrong, a
    ## stress of order |uF| would remain
    @testset "no eddy viscosity from a uniform force $(nameof(typeof(streaming)))" for
        streaming in (TwoGrid(), EsotericPull())

        sim = Simulation(D2Q9(), (8, 8); collision = Smagorinsky(BGK(ν = 0.05); C = 0.5), T = Float64, streaming,
                         force = (1e-5, 5e-6), velocity = (i, j) -> (0.05, -0.02))
        ## The initial distributions' stress lacks the force correction, so run until that transient decays
        step!(sim, 201)
        ## With the wrong sign it would be about C² · 3 Q / (2τ) with Q ≈ 2|uF|, i.e. about 1e-6 (estimate).
        ## With the right sign it is of order F² or less
        @test maximum(eddy_viscosity(sim)) < 1e-8
    end

    ## WALE recomputes the velocity array before the collision in every step. Right after n steps, `sim.u` holds
    ## the velocity at time n - 1 (the one the last step's collision used for its differences)
    @testset "WALE velocity update $name $(nameof(typeof(streaming)))" for
        streaming in (TwoGrid(), EsotericPull()),
        (name, kwargs) in (("stationary wall", (; solid = (i, j) -> j == 1)),
                           ("moving wall", (; solid = (i, j) -> j == 1, wall_velocity = (i, j) -> (0.02, 0.0))),
                           ("open boundary", (; solid = (i, j) -> j == 1 || j == 16,
                                              velocity_bc = (i, j) -> i == 1 && 1 < j < 16 ? (0.03, 0.0) : nothing,
                                              density_bc = (i, j) -> i == 16 && 1 < j < 16 ? 1.0 : nothing)),
                           ("interpolated bounce-back", (; shape = LatticeBoltzmann.Sphere((8.3, 8.6), 3.2))),
                           ("sponge layer", (; solid = (i, j) -> j == 1, sponge = (i, j) -> i > 12 ? 2 : 1)))

        name == "interpolated bounce-back" && streaming isa EsotericPull && continue
        k = 2π / 16
        make() = Simulation(D2Q9(), (16, 16); collision = WALE(TRT(ν = 0.01); C = 0.5), T = Float64, streaming,
                            velocity = (i, j) -> (0.03 + 0.02 * sin(k * i) * cos(k * j), -0.02 * cos(k * i) * sin(k * j)),
                            kwargs...)
        for n in (6, 7)
            a, b = step!(make(), n - 1), step!(make(), n)
            fluid = .!issolid(a)
            @test Array(b.u)[fluid, :] == velocity(a)[fluid, :]
            ## Reading the velocity in between (calling `macroscopic!`) does not change the result
            c = make()
            for _ in 1:n
                step!(c)
                velocity(c)
            end
            @test velocity(c) == velocity(b)
            @test maximum(eddy_viscosity(b)) > 1e-6
        end
    end

    ## The sponge-layer factor multiplies the molecular viscosity, and the eddy viscosity is added on top
    @testset "combined with a sponge layer $(Model) $(nameof(typeof(streaming)))" for Model in (Smagorinsky, WALE),
        streaming in (TwoGrid(), EsotericPull())

        N = 16
        k = 2π / N
        common = (; T = Float64, streaming, solid = (i, j) -> j == 1, force = (1e-5, 0.0),
                  velocity = (i, j) -> (0.05 * sin(k * i) * cos(k * j), -0.05 * cos(k * i) * sin(k * j)))
        a = Simulation(D2Q9(), (N, N); collision = Model(TRT(ν = 0.004); C = 0.4), sponge = 2.5, common...)
        b = Simulation(D2Q9(), (N, N); collision = Model(TRT(ν = 0.01); C = 0.4), common...)
        @test a.collision isa LocalViscosity{<:Model}
        @test Array(a.f) ≈ Array(b.f) rtol = 1e-12
        for n in (60, 61)
            step!(a, n)
            step!(b, n)
            @test velocity(a) ≈ velocity(b) rtol = 1e-10
            @test eddy_viscosity(a) ≈ eddy_viscosity(b) rtol = 1e-8
        end
        @test maximum(eddy_viscosity(a)) > 1e-4
    end

    ## Open-boundary and interpolated bounce-back code paths. Run flow around a cylinder with a sponge layer
    ## at the outlet
    @testset "open boundaries, interpolated bounce-back, sponge layer $(Model) $(nameof(typeof(op)))" for
        Model in (Smagorinsky, WALE), op in (TRT(ν = 0.002, Λ = 1 / 100), Cumulant(ν = 0.002))

        nx, ny, U = 64, 34, 0.05
        wall(i, j) = j == 1 || j == ny
        sim = Simulation(D2Q9(), (nx, ny); collision = Model(op), T = Float64, solid = wall,
                         shape = LatticeBoltzmann.Sphere((16.3, 17.2), 4.2),
                         velocity = (i, j) -> (U, 0.0),
                         velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (U, 0.0) : nothing,
                         density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing,
                         sponge = sponge_layer(nx, 12, 20))
        @test !isempty(sim.qw)
        step!(sim, 3000)
        u = velocity(sim)
        νt = eddy_viscosity(sim)
        @test all(isfinite, u)
        @test all(isfinite, νt)
        @test all(>=(0), νt)
        @test maximum(νt) > 1e-5
        @test all(iszero, νt[issolid(sim)])
        ## WALE sets the eddy viscosity to zero at open-boundary nodes
        Model === WALE && @test all(iszero, νt[[1, nx], 2:ny-1])
        ## The flow rate is conserved (inlet vs. the cross-section before the sponge layer)
        @test sum(u[40, 2:ny-1, 1]) ≈ sum(u[1, 2:ny-1, 1]) rtol = 5e-2
    end

    ## Under conditions where BGK diverges (double shear layer, Re = 30000, N = 64), adding a turbulence model
    ## lets the run finish
    @testset "double shear layer stability" begin
        N, U, Re = 64, 0.04, 30_000
        ν = U * N / Re
        function u0(i, j)
            x, y = (i - 0.5) / N, (j - 0.5) / N
            return (y <= 0.5 ? U * tanh(80 * (y - 0.25)) : U * tanh(80 * (0.75 - y)), 0.05 * U * sin(2π * (x + 0.25)))
        end
        run(collision) = velocity(step!(Simulation(D2Q9(), (N, N); collision, T = Float64, velocity = u0), round(Int, 2N / U)))
        @test !all(isfinite, run(BGK(; ν)))
        for Model in (Smagorinsky, WALE)
            u = run(Model(BGK(; ν)))
            @test all(isfinite, u)
            @test sqrt(maximum(sum(abs2, u; dims = 3))) < 2U
        end
    end

    @testset "Float32" begin
        N = 16
        k = 2π / N
        vel(i, j) = (0.05 * sin(k * i) * cos(k * j), -0.05 * cos(k * i) * sin(k * j))
        for Model in (Smagorinsky, WALE), streaming in (TwoGrid(), EsotericPull())
            make(T) = step!(Simulation(D2Q9(), (N, N); collision = Model(TRT(ν = 0.002); C = 0.3), T, streaming,
                                       velocity = vel), 100)
            a, b = make(Float32), make(Float64)
            @test eltype(velocity(a)) == Float32
            @test eltype(eddy_viscosity(a)) == Float32
            @test velocity(a) ≈ velocity(b) rtol = 1e-4
            @test eddy_viscosity(a) ≈ eddy_viscosity(b) rtol = 2e-3
        end
    end
end
