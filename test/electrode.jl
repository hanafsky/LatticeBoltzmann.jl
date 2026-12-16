# Electrode reactions with Butler–Volmer kinetics (issue #106). Validation in scripts/58_butler_volmer.jl.

# A 1D cell: the electrode is the wall at i = 1, a reservoir (fixed values) the wall at i = N + 2, so the
# distance between the walls is L = N.
function bv_cell(N, η; κO = 0.25, κR = 0.2, cO = 1.0, cR = 1.0, j0 = 2e-3, αa = 0.5, αc = 0.5, n = 1,
                 R_field = true, T = Float64, lat = D2Q5())
    dims = spacedim(lat) == 2 ? (N + 2, 1) : (N + 2, 1, 1)
    solid = (i, _...) -> i == 1 || i == N + 2
    O = ScalarField(lat, dims; κ = κO, Λ = 1 / 4, T, solid, initial = cO,
                    wall_value = (i, _...) -> i == N + 2 ? cO : nothing)
    R = R_field ? ScalarField(lat, dims; κ = κR, Λ = 1 / 4, T, solid, initial = cR,
                              wall_value = (i, _...) -> i == N + 2 ? cR : nothing) : cR
    el = ButlerVolmerElectrode(; nodes = (i, _...) -> i == 1, oxidized = O, reduced = R, exchange_current = j0,
                               overpotential = η, αa, αc, electrons = n, reference = (cO, cR))
    return el, O, R
end

# The exact steady rate of oxidation of the 1D cell (linear profiles, both species at their reference
# concentrations in the reservoir)
function bv_exact(N, η; κO = 0.25, κR = 0.2, j0 = 2e-3, αa = 0.5, αc = 0.5, n = 1, R_field = true)
    ka = j0 / n * exp(αa * n * η)
    kc = j0 / n * exp(-αc * n * η)
    return (ka - kc) / (1 + (R_field ? ka * N / κR : 0.0) + kc * N / κO)
end

total_current(el) = sum(electrode_current(el))

@testset "Butler–Volmer electrode" begin
    @testset "1D steady state is exact for any overpotential ($(nameof(typeof(lat))))" for lat in (D2Q5(), D3Q7())
        N = 12
        for η in (-8.0, -1.0, 0.3, 2.0), R_field in (true, false)
            el, O, R = bv_cell(N, η; R_field, lat)
            step!(el, 6000)
            @test total_current(el) ≈ bv_exact(N, η; R_field) rtol = 1e-9
        end
    end

    @testset "small overpotentials: charge-transfer resistance" begin
        ## η/i → V_T/(n (αa + αc)) (1/j₀ + 1/i_lim) with R fixed, i_lim = n F κ c_O*/L
        N, η, j0 = 12, 1e-3, 1e-5
        for (αa, αc, n) in ((0.5, 0.5, 1), (0.3, 0.7, 2))
            el, O, R = bv_cell(N, η; R_field = false, j0, αa, αc, n)
            step!(el, 6000)
            ilim = n * 0.25 / N
            @test η / total_current(el) ≈ (1 / j0 + 1 / ilim) / (n * (αa + αc)) rtol = 2e-3
        end
    end

    @testset "large overpotentials: the diffusion-limited current" begin
        N = 12
        ilim = 0.25 / N
        el, O, R = bv_cell(N, -60.0; R_field = false)
        step!(el, 6000)
        @test total_current(el) ≈ -ilim rtol = 1e-9
        ## the exponentials do not overflow in single precision (exponents up to 100 > log(floatmax(Float32)))
        for η in (-200.0, 200.0)
            el, O, R = bv_cell(N, η; T = Float32)
            step!(el, 6000)
            i = total_current(el)
            @test isfinite(i)
            @test i ≈ (η < 0 ? -ilim : 0.2 / N) rtol = 1e-3
            @test all(isfinite, scalar(O)) && all(isfinite, scalar(R))
        end
        ## a fixed concentration of zero for the dominant direction: zero, not 0/0
        el, O, R = bv_cell(N, 220.0; T = Float32)
        el0 = ButlerVolmerElectrode(; nodes = (i, j) -> i == 1, oxidized = O, reduced = 0.0, exchange_current = 2e-3,
                                    overpotential = 220.0)
        react!(el0)
        @test Array(el0.rate) == [0.0f0]
    end

    @testset "rate against the formula in higher precision" begin
        ## r = (k_a cR - k_c cO) / (1 + k_a hR + k_c hO), k_a = A e^{ga η}, k_c = C e^{-gc η}, in BigFloat
        function bv_big(η, cO, cR, hO, hR, A, C, ga, gc)
            ka, kc = big(A) * exp(big(ga) * big(η)), big(C) * exp(-big(gc) * big(η))
            return (ka * big(cR) - kc * big(cO)) / (1 + ka * big(hR) + kc * big(hO))
        end
        bvr = LatticeBoltzmann.butler_volmer_rate
        ## a fixed species of zero concentration must not set the scale (it used to give 0, not -1/3)
        @test bvr(120f0, 1f0, 0f0, 2f0, 0f0, 1f0, 1f0, 1f0, 0f0) ≈ -1f0 / 3 rtol = 1f-6
        ## a fixed reactant at a large overpotential: finite (1.2e36), beyond e^{88} = floatmax(Float32)
        r = bvr(180f0, 1f0, 1f0, 5f0, 0f0, 1f-3, 1f-3, 0.5f0, 0.5f0)
        @test isfinite(r)
        @test r ≈ Float32(bv_big(180, 1, 1, 5, 0, 1f-3, 1f-3, 0.5, 0.5)) rtol = 1f-5
        for T in (Float32, Float64), η in -300:20:300, (cO, hO) in ((0, 0), (1, 0), (0.3, 5), (0, 5)),
            (cR, hR) in ((0, 0), (1, 0), (0.7, 2), (0, 2)), (ga, gc) in ((0.5, 0.5), (0.3, 0.7), (1, 0))
            (hO == 0 && hR == 0) && continue                         # at least one species is a field
            A, C = T(1e-3), T(2e-3)
            r = bvr(T.((η, cO, cR, hO, hR, A, C, ga, gc))...)
            t = bv_big(η, cO, cR, hO, hR, A, C, ga, gc)
            if abs(t) > floatmax(T)
                @test r == sign(t) * T(Inf)                         # only a rate beyond the precision overflows
            else
                @test r ≈ T(t) rtol = 100 * eps(T) * (1 + abs(η)) atol = 100 * floatmin(T)
            end
        end
        ## the same through react!: Float32, R fixed at 1, η = 180 (j₀ = 1e-3)
        el, O, R = bv_cell(12, 180.0; T = Float32, R_field = false, j0 = 1e-3)
        react!(el)
        @test Array(el.rate)[1] ≈ Float32(bv_big(180, 1, 1, 2, 0, 1f-3, 1f-3, 0.5, 0.5)) rtol = 1f-5
    end

    @testset "transient: second order in the diffusive scaling" begin
        ## diffusion-limited current after a potential step against the Cottrell solution
        ## r = -c_b √(κ/(π t)) of a semi-infinite domain (physical length 1, κ_phys = 1, t ≤ 0.01)
        function cottrell_error(N)
            κ = 0.1
            dt = κ / N^2
            nsteps = round(Int, 0.01 / dt)
            O = ScalarField(D2Q5(), (N + 2, 1); κ, Λ = 1 / 4, T = Float64, solid = (i, j) -> i == 1 || i == N + 2,
                            initial = 1.0, wall_flux = (i, j) -> nothing)
            el = ButlerVolmerElectrode(; nodes = (i, j) -> i == 1, oxidized = O, reduced = 0.0,
                                       exchange_current = 1.0, overpotential = -60.0)
            err = 0.0
            for s in 0:nsteps-1
                react!(el)
                if s >= nsteps ÷ 4 && s % (nsteps ÷ 16) == 0
                    r = Array(el.rate)[1] * N / (dt * N^2)     # the physical flux: r Δx / Δt
                    err = max(err, abs(r + sqrt(1 / (π * s * dt))) * sqrt(π * s * dt))
                end
                step!(O)
            end
            return err
        end
        e64, e128 = cottrell_error(64), cottrell_error(128)
        @test e128 < 5e-4
        @test log2(e64 / e128) > 1.8
    end

    @testset "two species: conservation and equilibrium" begin
        N, η = 16, 0.5
        solid = (i, k) -> i == 1 || i == N + 2
        O = ScalarField(D2Q5(), (N + 2, 1); κ = 0.25, Λ = 1 / 4, T = Float64, solid, initial = 1.0,
                        wall_flux = (i, k) -> nothing)
        R = ScalarField(D2Q5(), (N + 2, 1); κ = 0.2, Λ = 1 / 4, T = Float64, solid, initial = 0.2,
                        wall_flux = (i, k) -> nothing)
        el = ButlerVolmerElectrode(; nodes = (i, k) -> i == 1, oxidized = O, reduced = R,
                                   exchange_current = 0.05, overpotential = η, αa = 0.4, αc = 0.6)
        total() = sum(scalar(O)) + sum(scalar(R))
        t0 = total()
        react!(el)
        ## the rate enters O and leaves R through the wall (one face per node in D2Q5)
        r = Array(el.rate)[1]
        @test boundary_flux(O)[2, 1] ≈ r
        @test boundary_flux(R)[2, 1] ≈ -r
        @test electrode_current(el)[1, 1] ≈ r
        step!(O); step!(R)
        step!(el, 20_000)
        @test abs(total() - t0) < 1e-11 * t0
        ## at equilibrium c_O/c_R = (c_O*/c_R*) exp((αa + αc) n η / V_T) (Nernst)
        @test scalar(O)[2, 1] / scalar(R)[2, 1] ≈ exp(η) rtol = 1e-8
    end

    @testset "electrode nodes, set_wall_value! and the overpotential" begin
        ## a solid block three nodes thick: only nodes with a fluid face are electrode nodes
        N = 10
        solid = (i, j) -> i <= 3 || i == N + 2
        O = ScalarField(D2Q5(), (N + 2, 4); κ = 0.2, T = Float64, solid, initial = 1.0,
                        wall_value = (i, j) -> i == N + 2 ? 1.0 : nothing)
        el = ButlerVolmerElectrode(; nodes = (i, j) -> i <= 3, oxidized = O, reduced = 1.0,
                                   exchange_current = 1e-2, overpotential = -1.0)
        @test length(el.host_nodes) == 4
        @test all(I -> I[1] == 3, el.host_nodes)
        @test occursin("ButlerVolmerElectrode(4 nodes", sprint(show, el))
        ## the overpotential per node; zero overpotential with the surface at the reference: no current
        set_overpotential!(el, (i, j) -> j <= 2 ? -1.0 : 0.0)
        react!(el)
        i = electrode_current(el)
        @test all(<(-1e-3), i[3, 1:2]) && all(x -> abs(x) < 1e-15, i[3, 3:4])
        @test size(i) == size(O)
        @test_throws ArgumentError set_overpotential!(el, zeros(3, 3))
        @test_throws ArgumentError set_overpotential!(el, NaN)
        ## a node given a fixed value later is left alone and no longer reacts; with two species, the other
        ## species gets no flux there either
        R = ScalarField(D2Q5(), (N + 2, 4); κ = 0.2, T = Float64, solid, initial = 1.0, wall_flux = (i, j) -> nothing)
        el2 = ButlerVolmerElectrode(; nodes = (i, j) -> i <= 3, oxidized = O, reduced = R,
                                    exchange_current = 1e-2, overpotential = -1.0)
        set_wall_value!(O, (i, j) -> i == 3 && j == 1 ? 0.5 : (i == N + 2 ? 1.0 : nothing))
        react!(el)
        @test O.boundary.value[3, 1] == 0.5 - O.reference
        @test O.boundary.value[3, 2] != 0
        @test electrode_current(el)[3, 1] == 0 && electrode_current(el)[3, 2] < 0
        react!(el2)
        @test R.boundary.value[3, 1] == 0 && R.boundary.value[3, 2] > 0
    end

    @testset "the current is the amount that enters the fluid (D2Q9)" begin
        ## an isolated solid node: four axial and four diagonal links into the fluid
        O = ScalarField(D2Q9(), (9, 9); κ = 0.1, T = Float64, solid = (i, j) -> i == 5 && j == 5, initial = 1.0,
                        wall_flux = (i, j) -> nothing)
        el = ButlerVolmerElectrode(; nodes = (i, j) -> i == 5 && j == 5, oxidized = O, reduced = 0.0,
                                   exchange_current = 1e-2)
        react!(el)
        @test el.faces ≈ [10 / 3]
        @test sum(electrode_current(el)) ≈ sum(boundary_flux(O))
        before = sum(scalar(O))
        step!(O)
        @test sum(scalar(O)) - before ≈ sum(electrode_current(el)) rtol = 1e-12
    end

    @testset "curved electrode from a shape" begin
        sim = Simulation(D2Q9(), (24, 24); T = Float64, collision = BGK(ν = 0.1), shape = Sphere((12.0, 12.0), 4.0),
                         solid = (i, j) -> i == 1 || i == 24 || j == 1 || j == 24)
        outer(i, j) = i == 1 || i == 24 || j == 1 || j == 24
        O = ScalarField(sim; κ = 0.1, initial = 1.0, wall_value = (i, j) -> outer(i, j) ? 1.0 : nothing)
        el = ButlerVolmerElectrode(; nodes = (i, j) -> issolid(sim)[i, j] && !outer(i, j), oxidized = O,
                                   reduced = 0.0, exchange_current = 1.0, overpotential = -60.0)
        step!(el, sim, 200)
        @test total_current(el) < 0
        @test all(isfinite, scalar(O))
    end

    @testset "argument checks" begin
        N = 6
        solid = (i, j) -> i == 1 || i == N + 2
        O = ScalarField(D2Q5(), (N + 2, 1); κ = 0.1, T = Float64, solid, wall_flux = (i, j) -> nothing)
        kw = (; nodes = (i, j) -> i == 1, oxidized = O, reduced = 1.0, exchange_current = 1e-3)
        @test ButlerVolmerElectrode(; kw...) isa ButlerVolmerElectrode
        @test_throws ArgumentError ButlerVolmerElectrode(; kw..., nodes = (i, j) -> i == 2)        # not solid
        @test_throws ArgumentError ButlerVolmerElectrode(; kw..., nodes = (i, j) -> false)         # none
        @test_throws ArgumentError ButlerVolmerElectrode(; kw..., oxidized = 1.0)                  # no field
        @test_throws ArgumentError ButlerVolmerElectrode(; kw..., reduced = O)                     # same field
        @test_throws ArgumentError ButlerVolmerElectrode(; kw..., exchange_current = 0)
        @test_throws ArgumentError ButlerVolmerElectrode(; kw..., αa = -0.1)
        @test_throws ArgumentError ButlerVolmerElectrode(; kw..., αa = 0, αc = 0)
        @test_throws ArgumentError ButlerVolmerElectrode(; kw..., reference = (1.0, 0.0))
        @test_throws ArgumentError ButlerVolmerElectrode(; kw..., reduced = -1.0)
        ## a field without boundary conditions, a fixed value on the electrode, another precision
        plain = ScalarField(D2Q5(), (N + 2, 1); κ = 0.1, T = Float64, solid)
        @test_throws ArgumentError ButlerVolmerElectrode(; kw..., oxidized = plain)
        fixed = ScalarField(D2Q5(), (N + 2, 1); κ = 0.1, T = Float64, solid, wall_value = 1.0)
        @test_throws ArgumentError ButlerVolmerElectrode(; kw..., oxidized = fixed)
        single = ScalarField(D2Q5(), (N + 2, 1); κ = 0.1, T = Float32, solid, wall_flux = (i, j) -> nothing)
        @test_throws ArgumentError ButlerVolmerElectrode(; kw..., reduced = single)
        other = ScalarField(D2Q9(), (N + 2, 1); κ = 0.1, T = Float64, solid, wall_flux = (i, j) -> nothing)
        @test_throws ArgumentError ButlerVolmerElectrode(; kw..., reduced = other)                 # lattice
        ## a diffusivity above 1/2: the diffusion-limited flux can empty the node in one step
        fast = ScalarField(D2Q5(), (N + 2, 1); κ = 0.6, T = Float64, solid, wall_flux = (i, j) -> nothing)
        @test_logs (:warn, r"κ ≤ 1/2") ButlerVolmerElectrode(; kw..., oxidized = fast)
        @test_logs ButlerVolmerElectrode(; kw...)
        ## parameters that do not survive the conversion to the precision of the fields
        O32 = ScalarField(D2Q5(), (N + 2, 1); κ = 0.1, T = Float32, solid, wall_flux = (i, j) -> nothing)
        kw32 = (; kw..., oxidized = O32)
        @test ButlerVolmerElectrode(; kw32...) isa ButlerVolmerElectrode
        @test_throws ArgumentError ButlerVolmerElectrode(; kw32..., reference = (1e-50, 1.0))   # rounds to 0
        @test_throws ArgumentError ButlerVolmerElectrode(; kw32..., exchange_current = 1e50)    # overflows
        @test_throws ArgumentError ButlerVolmerElectrode(; kw32..., reduced = 1e50)
        @test_throws ArgumentError ButlerVolmerElectrode(; kw32..., exchange_current = 1e-30,
                                                         reference = (1e30, 1e30))              # j₀/(nFc*) = 0
        ## an electrode next to an inflow node: that link takes the open condition, not the wall flux
        solid6 = (i, j) -> i == 1 || i == 6
        Oin = ScalarField(D2Q5(), (6, 1); κ = 0.1, T = Float64, solid = solid6, initial = 1.0,
                          inflow = (i, j) -> i == 2 ? 1.0 : nothing)
        @test_throws ArgumentError ButlerVolmerElectrode(; nodes = (i, j) -> i == 1, oxidized = Oin,
                                                         reduced = 0.0, exchange_current = 0.1)
        ## the outflow node and the electrode on the other side of the cell are not neighbours
        Oout = ScalarField(D2Q5(), (8, 1); κ = 0.1, T = Float64, solid = (i, j) -> i == 1 || i == 8,
                           initial = 1.0, outflow = (i, j) -> i == 7)
        @test ButlerVolmerElectrode(; nodes = (i, j) -> i == 1, oxidized = Oout, reduced = 0.0,
                                    exchange_current = 0.1) isa ButlerVolmerElectrode
    end

    @testset "NernstPlanckPoisson with an electrode reaction" begin
        ## O (z = 1) is reduced to R (z = 1) at the wall i = 1; the other wall is impermeable
        N = 16
        solid = (i, j) -> i == 1 || i == N + 2
        O = ScalarField(D2Q5(), (N + 2, 1); κ = 0.1, T = Float64, solid, initial = 1e-3, reference = 1e-3,
                        wall_flux = (i, j) -> nothing)
        R = ScalarField(D2Q5(), (N + 2, 1); κ = 0.1, T = Float64, solid, initial = 1e-3, reference = 1e-3,
                        wall_flux = (i, j) -> nothing)
        A = ScalarField(D2Q5(), (N + 2, 1); κ = 0.1, T = Float64, solid, initial = 2e-3, reference = 2e-3)
        poisson = PoissonSolver(O; ε = 1.0, wall_value = 0.0)
        el = ButlerVolmerElectrode(; nodes = (i, j) -> i == 1, oxidized = O, reduced = R, exchange_current = 1e-5,
                                   overpotential = -1.0, reference = (1e-3, 1e-3))
        sys = NernstPlanckPoisson((O => 1, R => 1, A => -1), poisson; reactions = (el,))
        total() = sum(scalar(O)) + sum(scalar(R))
        t0 = total()
        step!(sys, 200)
        @test el.nreactions == 200
        @test total_current(el) < 0
        @test abs(total() - t0) < 1e-12
        other = ScalarField(D2Q5(), (N + 2, 1); κ = 0.1, T = Float64, solid, wall_flux = (i, j) -> nothing)
        el2 = ButlerVolmerElectrode(; nodes = (i, j) -> i == 1, oxidized = other, reduced = 1.0, exchange_current = 1e-5)
        @test_throws ArgumentError NernstPlanckPoisson((O => 1, R => 1, A => -1), poisson; reactions = (el2,))
        @test_throws ArgumentError NernstPlanckPoisson((O => 1, R => 1, A => -1), poisson; reactions = (1,))
        ## two reactions on the same species and node; units that differ from those of the system
        el3 = ButlerVolmerElectrode(; nodes = (i, j) -> i == 1, oxidized = O, reduced = 1e-3, exchange_current = 1e-5)
        @test_throws ArgumentError NernstPlanckPoisson((O => 1, R => 1, A => -1), poisson; reactions = (el, el3))
        el4 = ButlerVolmerElectrode(; nodes = (i, j) -> i == 1, oxidized = O, reduced = R, exchange_current = 1e-5,
                                    charge = 2)
        @test_throws ArgumentError NernstPlanckPoisson((O => 1, R => 1, A => -1), poisson; reactions = (el4,))

        ## O (z = 1) reduced to a neutral R: the charge in the fluid changes by the current of the step
        O = ScalarField(D2Q5(), (N + 2, 1); κ = 0.1, T = Float64, solid, initial = 2e-3, reference = 2e-3,
                        wall_flux = (i, j) -> nothing)
        R = ScalarField(D2Q5(), (N + 2, 1); κ = 0.05, T = Float64, solid, initial = 1e-3, reference = 1e-3,
                        wall_flux = (i, j) -> nothing)
        A = ScalarField(D2Q5(), (N + 2, 1); κ = 0.1, T = Float64, solid, initial = 2e-3, reference = 2e-3)
        poisson = PoissonSolver(O; ε = 1.0, wall_value = 0.0)
        el = ButlerVolmerElectrode(; nodes = (i, j) -> i == 1, oxidized = O, reduced = R, exchange_current = 1e-5,
                                   overpotential = -2.0, reference = (2e-3, 1e-3))
        sys = NernstPlanckPoisson((O => 1, R => 0, A => -1), poisson; reactions = (el,))
        step!(sys, 50)
        Q0 = sum(charge_density(sys))
        step!(sys)
        @test total_current(el) < 0
        @test sum(charge_density(sys)) - Q0 ≈ total_current(el) rtol = 1e-9
    end
end
