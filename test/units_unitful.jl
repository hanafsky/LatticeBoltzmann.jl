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
                f in (:scaling, :c_p) && continue      # c_p is not given here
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

    @testset "heat" begin
        uh = UnitConverter(D2Q9(); wateru..., u_lattice = 0.05, c_p = 4.18u"kJ/(kg*K)")
        u3 = UnitConverter(D3Q19(); wateru..., u_lattice = 0.05, c_p = 1u"cal/(g*K)")
        @test uh.c_p ≈ 4180 && u3.c_p ≈ 4184
        @test to_lattice(uh, :heat_flux_density, 0.05u"W/cm^2") ≈ to_lattice(uh, :heat_flux_density, 500.0)
        @test to_lattice(uh, :heat_source, 1u"mW/mm^3") ≈ to_lattice(uh, :heat_source, 1.0e6)
        ## round trips of the heat: W in 3D, W/m in 2D
        @test to_physical(u3, :heat_flow, to_lattice(u3, :heat_flow, 2.5u"W"), u"mW") ≈ 2500u"mW"
        @test to_physical(uh, :heat_flow, to_lattice(uh, :heat_flow, 2.5u"W/m"), u"W/cm") ≈ 0.025u"W/cm"
        @test_throws "heat flow per metre of depth" to_physical(uh, :heat_flow, 1.0, u"W")
        @test_throws "expected a heat_flux_density" to_lattice(uh, :heat_flux_density, 1u"W")
        @test_throws "expected a specific_heat" UnitConverter(D2Q9(); wateru..., τ = 0.6, c_p = 1u"J/K")
        @test_throws "thermal conductivity: divide it" scalar_parameters(uh, 0.6u"W/(m*K)")
        @test (@inferred to_lattice(uh, :heat_flow, 1u"W/m")) isa Float64
    end

    @testset "ThermalFlow with units" begin
        N = 8
        ua = UnitConverter(D2Q9(); L = 1u"cm", U = 1u"mm/s", ν = 15u"mm^2/s", ρ = 1.2u"kg/m^3", N, τ = 1.0,
                           c_p = 1.005u"J/(g*K)")
        bottom, top = (i, j) -> j == 1, (i, j) -> j == N + 2
        newsim() = Simulation(D2Q9(), (2, N + 2); T = Float64, collision = TRT(ν = viscosity(ua)),
                              solid = (i, j) -> bottom(i, j) || top(i, j), force = zeros(2, N + 2, 2))
        ## in °C as plain numbers; every combination of units below gives the same, in kelvin
        plain = ThermalFlow(newsim(), ua; κ = 2.1e-5, gravity = (0.0, -9.81e-3), β = 1 / 300, T_ref = 20.0, source = 2e4,
                            initial = 30.0,
                            boundaries = (bottom => WallHeatFlux(50.0), top => WallTemperature(40.0)))
        step!(plain, 300)
        @test maximum(abs, density(plain.flow) .- 1) > 1e-6       # the buoyancy acts (hydrostatic: no motion)
        celsius = (; T_ref = 20u"°C", initial = 30u"°C", hot = 40u"°C", q = 50u"W/m^2")
        kelvin = (; T_ref = 293.15u"K", initial = (i, j) -> 303.15u"K", hot = 313.15u"K", q = 5u"mW/cm^2")
        mixed = (; T_ref = 68u"°F", initial = fill(303.15u"K", 2, N + 2), hot = 40.0u"°C", q = 0.05u"kW/m^2")
        for v in (celsius, kelvin, mixed)
            tf = ThermalFlow(newsim(), ua; κ = 0.21u"cm^2/s", gravity = (0u"m/s^2", -0.981u"cm/s^2"),
                             β = (1 / 300)u"K^-1", T_ref = v.T_ref, initial = v.initial, source = 20u"kW/m^3",
                             boundaries = (bottom => WallHeatFlux(v.q), top => WallTemperature(v.hot)))
            step!(tf, 300)
            fluid = .!issolid(tf.flow)
            @test temperature(tf)[fluid] ≈ temperature(plain)[fluid] .+ 273.15 rtol = 1e-12
            @test maximum(abs, density(tf.flow) .- density(plain.flow)) < 1e-12
            @test to_physical(ua, :heat_flow, heat_flux(tf, bottom), u"W/m") ≈ 50u"W/m^2" * 2 * 1u"cm" / N
        end
        ## node by node, with `nothing` and NaN for nodes without a condition
        kw = (; κ = 21u"mm^2/s", initial = 30u"°C")
        a = ThermalFlow(newsim(), ua; kw..., boundaries = (bottom => WallHeatFlux(50), top => WallTemperature(313.15u"K")))
        b = ThermalFlow(newsim(), ua; kw..., wall_flux = (i, j) -> bottom(i, j) ? 50u"W/m^2" : nothing,
                        wall_value = Any[top(i, j) ? 40u"°C" : NaN for i in 1:2, j in 1:N+2])
        foreach(tf -> step!(tf, 50), (a, b))
        @test temperature(a) == temperature(b)

        ## conditions keep their units until they are converted
        @test WallTemperature(80u"°C").value ≈ 353.15u"K"
        @test InletTemperature(300u"K").value === 300.0u"K"
        @test WallHeatFlux(0.05u"W/cm^2").value ≈ 500u"W/m^2"
        @test sprint(show, WallTemperature(300u"K")) == "WallTemperature(300.0 K)"
        @test sprint(show, WallTemperature(1)) == "WallTemperature(1.0)"
        ## ... and are refused where lattice units are expected
        for c in (WallHeatFlux(1u"W/m^2"), WallTemperature(300u"K"))
            @test_throws "takes lattice units" ThermalFlow(newsim(); κ = 0.1, boundaries = (bottom => c,))
        end
        ## °C next to a plain number: its scale is unknown
        for bad in ((; T_ref = 20.0), (; reference = 293.15), (; wall_value = (i, j) -> bottom(i, j) ? 1.0 : nothing),
                    (; boundaries = bottom => WallTemperature(20.0)))
            @test_throws "some temperatures have units" ThermalFlow(newsim(), ua; kw..., bad...)
        end
        ## materials of conducting solids
        aluminium = SolidMaterial(conductivity = 2.37u"W/(cm*K)", density = 2.7u"g/cm^3", specific_heat = 0.9u"J/(g*K)",
                                  heat_source = 1u"kW/m^3")
        @test aluminium.units && aluminium.conductivity ≈ 237 && aluminium.heat_capacity ≈ 2.43e6 && aluminium.heat_source ≈ 1000
        @test SolidMaterial(conductivity = 1, heat_capacity = 2.43u"J/(cm^3*K)").heat_capacity ≈ 2.43e6
        plate(i, j) = bottom(i, j) || j == 2
        platesim() = Simulation(D2Q9(), (2, N + 2); T = Float64, collision = TRT(ν = viscosity(ua)),
                                solid = (i, j) -> plate(i, j) || top(i, j))
        solids(m) = ((i, j) -> j == 2) => m
        c, d = map((aluminium, SolidMaterial(conductivity = 237, heat_capacity = 2.43e6, heat_source = 1000))) do m
            step!(ThermalFlow(platesim(), ua; kw..., solids = solids(m), boundaries = top => WallTemperature(30u"°C")), 50)
        end
        @test temperature(c) ≈ temperature(d) rtol = 1e-14
        @test temperature(c)[1, 2] > 303.15
        @test_throws "takes ratios to the fluid" ThermalFlow(platesim(); κ = 0.1, solids = solids(aluminium))
        @test_throws "expected a thermal_conductivity" SolidMaterial(conductivity = 1u"m^2/s", heat_capacity = 1)
        @test_throws "give it as specific_heat, together with density" SolidMaterial(conductivity = 1, heat_capacity = 900u"J/(kg*K)")
        @test_throws "expected a temperature" WallTemperature(1u"W")
        @test_throws "expected a heat_flux_density" WallHeatFlux(1u"W")
        @test_throws "must be finite" WallTemperature(Inf * u"K")
        @test_throws "expected a thermal_expansion" ThermalFlow(newsim(), ua; kw..., gravity = (0, -9.81), T_ref = 20u"°C",
                                                                β = 1u"K")
        @test_throws "expected a heat_source" ThermalFlow(newsim(), ua; kw..., source = 1u"W/m^2")
        @test (@inferred LatticeBoltzmann._si(20u"°C", :temperature)) ≈ 293.15
        @test LatticeBoltzmann._si(20.0f0u"°C", :temperature) ≈ 293.15 rtol = 1e-15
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
