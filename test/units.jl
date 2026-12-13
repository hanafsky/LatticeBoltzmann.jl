# Conversion between physical and lattice units (UnitConverter).
using LatticeBoltzmann, Test
using LatticeBoltzmann: QUANTITY_KINDS

@testset "UnitConverter" begin
    # Water past a cylinder of diameter 1 cm at 1 cm/s: Re = 100.
    water = (; L = 0.01, U = 0.01, ν = 1.0e-6, ρ = 1000.0, N = 20)

    @testset "water cylinder by hand" begin
        uc = UnitConverter(D2Q9(); water..., u_lattice = 0.05)
        @test uc isa UnitConverter{2,Float64}
        @test uc.Δx ≈ 5.0e-4
        @test uc.Δt ≈ 2.5e-3          # Δt = u_lattice Δx / U
        @test uc.ν_lattice ≈ 0.01     # ν Δt / Δx²
        @test uc.τ ≈ 0.53
        @test uc.u_lattice ≈ 0.05
        @test uc.Re ≈ 100
        @test uc.Ma ≈ 0.05 * sqrt(3)
        @test uc.scaling === :acoustic
        @test viscosity(uc) == uc.ν_lattice
        # the lattice Reynolds number is the same
        @test uc.u_lattice * uc.N / uc.ν_lattice ≈ uc.Re
        # the collision operators take the lattice viscosity directly
        @test viscosity(BGK(ν = viscosity(uc))) ≈ uc.ν_lattice
        @test viscosity(TRT(τ = uc.τ)) ≈ uc.ν_lattice

        # the diffusive scaling with the same τ gives the same scales
        ud = UnitConverter(D2Q9(); water..., τ = 0.53)
        @test ud.scaling === :diffusive
        for f in (:Δx, :Δt, :ν_lattice, :τ, :u_lattice, :Re, :Ma)
            @test getfield(ud, f) ≈ getfield(uc, f)
        end
        # and Ma = u_lattice √3 is a third way to say the same
        um = UnitConverter(D2Q9(); water..., Ma = 0.05 * sqrt(3))
        @test um.Δt ≈ uc.Δt && um.u_lattice ≈ 0.05

        # diffusive scaling: doubling N at fixed τ quarters Δt and halves u_lattice
        u2 = UnitConverter(D2Q9(); water..., N = 40, τ = 0.53)
        @test u2.Δt ≈ uc.Δt / 4
        @test u2.u_lattice ≈ uc.u_lattice / 2
        # acoustic scaling: doubling N at fixed u_lattice halves Δt and doubles ν_lattice
        u3 = UnitConverter(D2Q9(); water..., N = 40, u_lattice = 0.05)
        @test u3.Δt ≈ uc.Δt / 2
        @test u3.ν_lattice ≈ 2uc.ν_lattice
    end

    @testset "round trips $(nameof(typeof(lat)))" for lat in (D2Q9(), D3Q19(), D3Q27())
        uc = UnitConverter(lat; water..., u_lattice = 0.05)
        for kind in QUANTITY_KINDS
            x = 0.37
            @test to_lattice(uc, kind, to_physical(uc, kind, x)) ≈ x
            @test to_physical(uc, kind, to_lattice(uc, kind, x)) ≈ x
        end
        # tuples and arrays are converted elementwise
        v = to_physical(uc, :velocity, (0.05, 0.0))
        @test v isa NTuple{2,Float64} && all(v .≈ (0.01, 0.0))
        A = rand(3, 4)
        @test to_lattice(uc, :velocity, to_physical(uc, :velocity, A)) ≈ A
        @test to_physical(uc, :length, 20) ≈ 0.01
        @test to_lattice(uc, :time, 1.0) ≈ 400
        @test to_physical(uc, :frequency, 1 / 400) ≈ 1
        @test to_physical(uc, :viscosity, uc.ν_lattice) ≈ uc.ν
        @test to_physical(uc, :density, 1) ≈ 1000
        @test_throws ArgumentError to_physical(uc, :temperature, 1.0)
    end

    @testset "pressure and force scales $(nameof(typeof(lat)))" for lat in (D2Q9(), D3Q19())
        D = spacedim(lat)
        uc = UnitConverter(lat; water..., u_lattice = 0.05)
        ul, U, ρ, N, L = uc.u_lattice, uc.U, uc.ρ, uc.N, uc.L
        # dynamic pressure: a lattice density deviation of (ul²/2)/c_s² is the pressure ρU²/2
        δρ = (ul^2 / 2) * 3
        @test to_physical(uc, :pressure, δρ / 3) ≈ ρ * U^2 / 2
        # the drag coefficient is the same in lattice and physical units
        # (2D: force per unit depth over ρU²L/2; 3D: force over ρU²L²/2)
        Flat = 0.123
        CD_lattice = Flat / (ul^2 / 2 * N^(D - 1))
        CD_physical = to_physical(uc, :force, Flat) / (ρ * U^2 / 2 * L^(D - 1))
        @test CD_physical ≈ CD_lattice
        # gravity: an acceleration of 9.81 m/s² as a force density on water
        g = to_lattice(uc, :acceleration, 9.81)
        @test to_lattice(uc, :force_density, 9.81 * ρ) ≈ g
        @test g ≈ 9.81 * uc.Δt^2 / uc.Δx
        # Froude number U²/(gL) is the same in lattice units
        @test ul^2 / (g * N) ≈ U^2 / (9.81 * L)
    end

    @testset "scalar parameters" begin
        uc = UnitConverter(D2Q9(); water..., u_lattice = 0.05)
        κ = 1.0e-7                      # Sc = 10
        s = (@test_logs (:warn, r"scalar") scalar_parameters(uc, κ))   # τ = 0.503
        @test s.κ ≈ 0.001
        @test s.Sc ≈ 10
        @test s.Pe ≈ 1000
        @test s.τ ≈ 3 * 0.001 + 0.5      # D2Q5: c_s² = 1/3
        @test to_physical(uc, :diffusivity, s.κ) ≈ κ
        # the lattice Péclet number is the same
        @test uc.u_lattice * uc.N / s.κ ≈ s.Pe
        u3 = UnitConverter(D3Q19(); water..., u_lattice = 0.05)
        s3 = (@test_logs (:warn, r"scalar") scalar_parameters(u3, κ))
        @test s3.τ ≈ 4 * 0.001 + 0.5     # D3Q7: c_s² = 1/4
        @test scalar_parameters(u3, κ; lattice = D3Q19(), warn = false).τ ≈ 3 * 0.001 + 0.5
        @test diffusivity(ScalarField(D2Q5(), (8, 8); κ = s.κ, T = Float64)) ≈ s.κ
        @test_throws ArgumentError scalar_parameters(uc, κ; lattice = D3Q7())
        @test_throws ArgumentError scalar_parameters(uc, -1.0)
        # no warning for a diffusivity like the viscosity
        @test_logs scalar_parameters(uc, 1.0e-6)
    end

    @testset "stability warnings" begin
        # the water cylinder above: nothing is logged
        @test_logs UnitConverter(D2Q9(); water..., u_lattice = 0.05)
        @test_logs UnitConverter(D2Q9(); water..., u_lattice = 0.1)   # at the limit
        @test_logs UnitConverter(D2Q9(); water..., τ = 0.51)          # at the limit
        # too fast
        @test_logs (:warn, r"lattice velocity") UnitConverter(D2Q9(); water..., N = 100, u_lattice = 0.2)
        @test_logs (:warn, r"lattice velocity") UnitConverter(D2Q9(); water..., Ma = 0.3)
        # τ close to 1/2: Re = 1000 on a coarse grid
        @test_logs (:warn, r"close to 1/2") UnitConverter(D2Q9(); water..., U = 0.1, u_lattice = 0.05)
        # diffusive scaling: u_lattice = Re ν_lattice / N, so at Re / N = 50 a τ below 0.51
        # can still give a lattice velocity above 0.1
        @test_logs (:warn, r"lattice velocity") (:warn, r"close to 1/2") UnitConverter(
            D2Q9(); water..., U = 0.1, τ = 0.509)
        # warnings can be switched off
        @test_logs UnitConverter(D2Q9(); water..., U = 0.1, τ = 0.509, warn = false)
    end

    @testset "argument checks" begin
        @test_throws ArgumentError UnitConverter(D2Q9(); water...)
        @test_throws ArgumentError UnitConverter(D2Q9(); water..., u_lattice = 0.05, τ = 0.6)
        @test_throws ArgumentError UnitConverter(D2Q9(); water..., τ = 0.5)
        @test_throws ArgumentError UnitConverter(D2Q9(); water..., u_lattice = -0.05)
        @test_throws ArgumentError UnitConverter(D2Q9(); water..., ν = 0.0, u_lattice = 0.05)
        @test_throws ArgumentError UnitConverter(D2Q9(); water..., N = Inf, u_lattice = 0.05)
        @test_throws ArgumentError UnitConverter(D2Q5(); water..., u_lattice = 0.05)
        @test_throws ArgumentError UnitConverter(D2Q9(); water..., L = "1 cm", u_lattice = 0.05)
    end

    @testset "display" begin
        uc = UnitConverter(D2Q9(); water..., u_lattice = 0.05)
        s = sprint(show, MIME("text/plain"), uc)
        @test occursin("acoustic scaling", s) && occursin("Re = 100", s) && occursin("τ = 0.53", s)
        @test startswith(sprint(show, uc), "UnitConverter{2}(")
    end
end
