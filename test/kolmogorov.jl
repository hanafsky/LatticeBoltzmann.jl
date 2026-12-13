# Forced Kolmogorov flow: a per-node force (`force` array or function) with a uniform linear friction given
# as Brinkman porosity (`brinkman = γ`, force `-γ ρ u`), and Brinkman together with Smagorinsky. Issue #54.
using LatticeBoltzmann, Test

const KOLMOGOROV_OPS = (BGK(ν = 0.05), TRT(ν = 0.05), Regularized(ν = 0.05), RecursiveRegularized(ν = 0.05),
                        CentralMoment(ν = 0.05), Cumulant(ν = 0.05), Smagorinsky(TRT(ν = 0.05); C = 0.0))

# Steady laminar Kolmogorov flow with friction: u_x(y) = A sin(k y) / (ν k² + γ). The lattice error is O(k²).
function laminar_kolmogorov_error(op, n; γ = 0.0, A = 1e-6, T = Float64)
    k = 2π * 2 / n
    brinkman = γ == 0 ? nothing : γ
    sim = Simulation(D2Q9(), (4, n); collision = op, T, brinkman,
                     force = (i, j) -> (A * sin(k * (j - 0.5)), 0.0))
    ν = viscosity(op)
    step!(sim, round(Int, 30 / (ν * k^2 + γ)))
    u = velocity(sim)
    exact = [A * sin(k * (j - 0.5)) / (ν * k^2 + γ) for j in 1:n]
    return maximum(abs, u[2, :, 1] .- exact) / maximum(abs, exact), maximum(abs, u[:, :, 2])
end

@testset "forced Kolmogorov flow with Brinkman friction (#54)" begin
    @testset "laminar solution ($(nameof(typeof(op))))" for op in KOLMOGOROV_OPS
        for γ in (0.0, 0.01)
            e32, v32 = laminar_kolmogorov_error(op, 32; γ)
            e64, _ = laminar_kolmogorov_error(op, 64; γ)
            @test e64 < 1e-2
            @test v32 < 1e-15
            ## the error decreases with the square of the grid spacing
            @test e32 / e64 > 3
        end
    end

    @testset "velocity: per-node F/2 before the Brinkman factor ($(nameof(typeof(op))), $(nameof(typeof(s))))" for
            s in (TwoGrid(), EsotericPull()), op in (Cumulant(ν = 0.01), Smagorinsky(BGK(ν = 0.01); C = 0.1))
        ## force and velocity with non-zero means, so that the change of the total momentum is visible
        g = kolmogorov_force(16; amplitude = 1e-5) .+ reshape([3e-6, -2e-6], 1, 1, 2)
        γ = 0.05
        u0(i, j) = (0.01 + 0.01 * cos(2π * (i - 0.5) / 16), -0.004 + 0.02 * sin(2π * (j - 0.5) / 16))
        sim = Simulation(D2Q9(), (16, 16); collision = op, T = Float64, force = g, brinkman = γ,
                         velocity = u0, streaming = s)
        u = velocity(sim)
        @test maximum(abs, u[:, :, 1] .- [u0(i, j)[1] for i in 1:16, j in 1:16]) < 1e-15
        @test maximum(abs, u[:, :, 2] .- [u0(i, j)[2] for i in 1:16, j in 1:16]) < 1e-15
        ## In one step the total momentum changes by sum(g - γ ρ u). The Guo velocity is the mid-step value, so
        ## the friction evaluated with the mean of the velocities before and after is exact (the force is linear).
        ## This holds only if the velocity removes the per-node F/2 first and then divides by 1 - γ/2.
        for _ in 1:3
            ρ0, P0 = density(sim), sum(density(sim) .* velocity(sim); dims = (1, 2))
            step!(sim)
            ρ1, u1 = density(sim), velocity(sim)
            P1 = sum(ρ1 .* u1; dims = (1, 2))
            drag = -γ .* (P0 .+ P1) ./ 2
            @test vec(P1 .- P0) ≈ vec(sum(g; dims = (1, 2)) .+ drag) rtol = 1e-10
            @test sum(ρ1) ≈ sum(ρ0) rtol = 1e-14
        end
        ## a new force set between steps does not change the velocity of the current state
        before = velocity(sim)
        set_force!(sim, 2 .* g)
        @test velocity(sim) == before
    end

    @testset "Brinkman with Smagorinsky" begin
        kw = (; T = Float64, force = kolmogorov_force(16; amplitude = 1e-5),
              velocity = (i, j) -> (0.04 * sin(2π * (j - 0.5) / 16), 0.02 * cos(2π * (i - 0.5) / 16)))
        smag = Smagorinsky(BGK(ν = 0.01); C = 0.1)
        ## TwoGrid and EsotericPull agree, including the eddy viscosity
        a = Simulation(D2Q9(), (16, 16); collision = smag, brinkman = 0.02, kw...)
        b = Simulation(D2Q9(), (16, 16); collision = smag, brinkman = 0.02, streaming = EsotericPull(), kw...)
        @test occursin("brinkman", sprint(show, a))
        step!(a, 41); step!(b, 41)
        @test velocity(a) ≈ velocity(b) rtol = 1e-12
        @test eddy_viscosity(a) ≈ eddy_viscosity(b) rtol = 1e-10
        @test maximum(eddy_viscosity(a)) > 0
        ## α = 0 everywhere is the plain Smagorinsky computation
        c = Simulation(D2Q9(), (16, 16); collision = smag, brinkman = 0.0, kw...)
        d = Simulation(D2Q9(), (16, 16); collision = smag, kw...)
        step!(c, 20); step!(d, 20)
        @test velocity(c) == velocity(d)
        @test eddy_viscosity(c) == eddy_viscosity(d)
        ## friction lowers the eddy viscosity (it damps the flow)
        h = Simulation(D2Q9(), (16, 16); collision = smag, brinkman = 0.2, kw...)
        step!(h, 20)
        @test sum(eddy_viscosity(h)) < sum(eddy_viscosity(c))
        ## The eddy viscosity reported by `eddy_viscosity(sim)` is the one the collision uses: one step of
        ## Smagorinsky equals one step of the plain operator whose viscosity is scaled node by node (a sponge
        ## factor 1 + ν_t/ν), both with the same friction
        ν = 0.001
        e = Simulation(D2Q9(), (16, 16); collision = Smagorinsky(BGK(; ν); C = 0.2), brinkman = 0.2, kw...)
        step!(e, 7)
        νt = eddy_viscosity(e)
        p = Simulation(D2Q9(), (16, 16); collision = BGK(; ν), brinkman = 0.2, sponge = (i, j) -> 1 + νt[i, j] / ν, kw...)
        set_distribution!(p, distribution(e))
        step!(e); step!(p)
        @test distribution(p) ≈ distribution(e) rtol = 1e-13
        @test maximum(νt) > 0.1ν
        ## WALE reads the velocity array (before the Brinkman correction) and stays refused
        @test_throws r"WALE" Simulation(D2Q9(), (16, 16); collision = WALE(BGK(ν = 0.01)), brinkman = 0.02)
    end
end
