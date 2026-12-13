# Quantities with units in the conversion between physical and lattice units
# (ext/LatticeBoltzmannUnitfulExt.jl).
using LatticeBoltzmann, Test, Unitful
using LatticeBoltzmann: QUANTITY_KINDS

@testset "UnitConverter with Unitful" begin
    ext = Base.get_extension(LatticeBoltzmann, :LatticeBoltzmannUnitfulExt)
    # without the extension the core fallback of `_si` also throws an ArgumentError, so the
    # tests of dimension errors below would pass for the wrong reason
    @test ext isa Module

    # the water cylinder of test/units.jl and docs/src/manual/units.md
    water = (; L = 0.01, U = 0.01, ν = 1.0e-6, ρ = 1000.0, N = 20)
    wateru = (; L = 1u"cm", U = 1u"cm/s", ν = 1u"mm^2/s", ρ = 1u"g/cm^3", N = 20)

    @testset "same scales as plain numbers $(nameof(typeof(lat)))" for lat in (D2Q9(), D3Q19())
        for timestep in ((; u_lattice = 0.05), (; τ = 0.53), (; Ma = 0.05 * sqrt(3)))
            uc = UnitConverter(lat; water..., timestep...)
            uq = UnitConverter(lat; wateru..., timestep...)
            @test uq isa typeof(uc)
            @test uq.scaling === uc.scaling
            for f in fieldnames(UnitConverter)
                f === :scaling && continue
                @test getfield(uq, f) ≈ getfield(uc, f) rtol = 1e-14
            end
        end
        # units and plain numbers can be mixed; plain numbers are SI
        uc = UnitConverter(lat; water..., u_lattice = 0.05)
        um = UnitConverter(lat; water..., L = 10u"mm", ν = 1.0e-6u"m^2/s", u_lattice = 0.05)
        @test um.Δt ≈ uc.Δt && um.τ ≈ uc.τ
    end

    uc = UnitConverter(D2Q9(); wateru..., u_lattice = 0.05)

    @testset "dimension errors" begin
        @test_throws ArgumentError UnitConverter(D2Q9(); wateru..., L = 1u"s", u_lattice = 0.05)
        @test_throws ArgumentError UnitConverter(D2Q9(); wateru..., U = 1u"cm", u_lattice = 0.05)
        @test_throws ArgumentError UnitConverter(D2Q9(); wateru..., ρ = 1u"kg", u_lattice = 0.05)
        @test_throws "expected a length in units of m" UnitConverter(
            D2Q9(); wateru..., L = 1u"s", u_lattice = 0.05)
        @test_throws "expected a velocity" UnitConverter(D2Q9(); wateru..., U = 1u"m/s^2", τ = 0.6)
        # a dynamic viscosity instead of the kinematic one
        @test_throws "divide it by the density" UnitConverter(
            D2Q9(); wateru..., ν = 1.0e-3u"Pa*s", u_lattice = 0.05)
        @test_throws "divide it by the density" scalar_parameters(uc, 1.0e-3u"Pa*s")
        # the checks of the values still apply
        @test_throws "L must be a positive" UnitConverter(D2Q9(); wateru..., L = -1u"cm", u_lattice = 0.05)
        # the dimensionless inputs stay plain numbers
        @test_throws ArgumentError UnitConverter(D2Q9(); wateru..., N = 20u"cm/m", u_lattice = 0.05)
        @test_throws ArgumentError to_lattice(uc, :velocity, 1u"m")
        @test_throws "expected a time in units of s" to_lattice(uc, :time, (1u"s", 1u"m"))
        @test_throws ArgumentError to_lattice(uc, :pressure, [1u"N", 2u"N"])
        @test_throws ArgumentError to_lattice(uc, :pressure, Quantity[1u"Pa", 2u"N"])
        @test_throws ArgumentError to_lattice(uc, :temperature, 1u"K")
        @test_throws ArgumentError to_physical(uc, :velocity, 0.05, u"m")
        @test_throws ArgumentError to_physical(uc, :temperature, 1.0, u"K")
        # in two dimensions a force is per metre of depth
        @test_throws "force per metre of depth" to_physical(uc, :force, 1.0, u"N")
        @test_throws "force per metre of depth" to_lattice(uc, :force, 1u"N")
        # a plain number in an array of quantities becomes a dimensionless quantity
        @test_throws "give every element with units" to_lattice(uc, :acceleration, [0, -9.81u"m/s^2"])
        # to_physical takes lattice values, which have no units
        @test_throws "Use to_lattice" to_physical(uc, :velocity, 1u"m/s")
        @test_throws "Use to_lattice" to_physical(uc, :velocity, (1u"m/s", 0u"m/s"), u"m/s")
        @test_throws "Use to_lattice" to_physical(uc, :length, [1u"m"])
        @test_throws "Use to_lattice" to_physical(uc, :velocity, (0.0, 1u"m/s"))
    end

    @testset "conversions" begin
        @test to_lattice(uc, :length, 20u"cm") ≈ 400
        @test to_lattice(uc, :time, 1u"minute") ≈ 60 / uc.Δt
        @test to_lattice(uc, :velocity, 36u"km/hr") ≈ 10 / (uc.Δx / uc.Δt)
        @test to_lattice(uc, :viscosity, 1u"mm^2/s") ≈ uc.ν_lattice
        @test to_lattice(uc, :frequency, 1u"Hz") ≈ uc.Δt
        @test to_lattice(uc, :pressure, 1u"kPa") ≈ to_lattice(uc, :pressure, 1000.0)
        @test to_physical(uc, :velocity, 0.05, u"cm/s") ≈ 1u"cm/s"
        @test to_physical(uc, :length, 20, u"mm") ≈ 10u"mm"
        @test unit(to_physical(uc, :length, 20, u"mm")) == u"mm"
        @test to_physical(uc, :time, 400, u"s") ≈ 1u"s"
        # tuples and arrays
        v = to_physical(uc, :velocity, (0.05, 0.0), u"cm/s")
        @test v isa NTuple{2,<:Quantity} && all(v .≈ (1u"cm/s", 0u"cm/s"))
        @test to_lattice(uc, :velocity, v) isa NTuple{2,Float64}
        @test all(to_lattice(uc, :velocity, v) .≈ (0.05, 0.0))
        # a tuple with mixed units of the same dimension, and with plain numbers (SI)
        @test all(to_lattice(uc, :length, (1u"cm", 10u"mm")) .≈ (20, 20))
        g = to_lattice(uc, :acceleration, (0, -981u"cm/s^2"))
        @test g isa NTuple{2,Float64} && all(g .≈ to_lattice(uc, :acceleration, (0.0, -9.81)))
        # tuples and arrays of plain numbers keep the methods of the core
        @test to_lattice(uc, :velocity, (0.01, 0.0)) === LatticeBoltzmann._convert((0.01, 0.0), 1 / (uc.Δx / uc.Δt))
        @test to_physical(uc, :velocity, (0.05, 0.0)) === LatticeBoltzmann._convert((0.05, 0.0), uc.Δx / uc.Δt)
        A = rand(3, 4)
        Aq = to_physical(uc, :velocity, A, u"mm/s")
        @test Aq isa Matrix{<:Quantity} && unit(eltype(Aq)) == u"mm/s"
        @test to_lattice(uc, :velocity, Aq) isa Matrix{Float64}
        @test to_lattice(uc, :velocity, Aq) ≈ A
        # an array of mixed units goes element by element
        mixed = Quantity[1u"cm", 10u"mm", 0.01u"m"]
        @test to_lattice(uc, :length, mixed) ≈ [20, 20, 20]
        # the diffusivity of a passive scalar
        s = scalar_parameters(uc, 0.14u"mm^2/s"; warn = false)
        @test s == scalar_parameters(UnitConverter(D2Q9(); water..., u_lattice = 0.05), 1.4e-7; warn = false)
    end

    @testset "round trips $(nameof(typeof(lat)))" for lat in (D2Q9(), D3Q19(), D3Q27())
        D = spacedim(lat)
        u = UnitConverter(lat; wateru..., u_lattice = 0.05)
        units = Dict(:length => u"mm", :time => u"ms", :frequency => u"kHz", :velocity => u"cm/s",
                     :acceleration => u"cm/s^2", :viscosity => u"mm^2/s", :diffusivity => u"cm^2/s",
                     :density => u"g/cm^3", :pressure => u"kPa", :force_density => u"kN/m^3",
                     :force => D == 3 ? u"mN" : u"mN/m")
        @test Set(keys(units)) == Set(QUANTITY_KINDS)
        for kind in QUANTITY_KINDS
            x = 0.37
            q = to_physical(u, kind, x, units[kind])
            @test unit(q) == units[kind]
            # the same value as the conversion in SI numbers
            @test ustrip(upreferred(q)) ≈ to_physical(u, kind, x)
            @test uconvert(Unitful.NoUnits, q / (to_physical(u, kind, x) * upreferred(units[kind]))) ≈ 1
            @test to_lattice(u, kind, q) ≈ x
        end
        # 1 N on the lattice and back
        Fu = D == 3 ? u"N" : u"N/m"
        @test to_physical(u, :force, to_lattice(u, :force, 1Fu), Fu) ≈ 1Fu
    end

    @testset "type stability" begin
        kind = Ref(:velocity)   # not a constant, as in user code
        @test (@inferred to_lattice(uc, kind[], 1u"cm/s")) isa Float64
        @test (@inferred to_lattice(uc, kind[], (1u"cm/s", 2u"cm/s"))) isa NTuple{2,Float64}
        @test (@inferred to_lattice(uc, kind[], (0, 2u"cm/s"))) isa NTuple{2,Float64}
        @test (@inferred to_lattice(uc, kind[], (0.0, 1.0))) isa NTuple{2,Float64}
        @test (@inferred to_physical(uc, kind[], (0.0, 1.0))) isa NTuple{2,Float64}
        @test (@inferred to_lattice(uc, kind[], [1u"cm/s", 2u"cm/s"])) isa Vector{Float64}
        @test (@inferred to_physical(uc, kind[], 0.05, u"cm/s")) isa Quantity{Float64}
        @test (@inferred to_physical(uc, kind[], [0.05, 0.0], u"cm/s")) isa Vector{<:Quantity{Float64}}
        @test (@inferred LatticeBoltzmann._si(1u"cm", :length)) === 0.01
    end

    # Aqua in test/qa runs without Unitful, so the methods of the extension are checked here
    @testset "no ambiguities or unbound type parameters" begin
        @test isempty(Test.detect_ambiguities(LatticeBoltzmann, ext))
        @test isempty(Test.detect_unbound_args(ext))
    end
end
