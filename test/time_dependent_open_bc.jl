# Open boundaries that change in time: set_velocity_bc!, set_density_bc! (issue #152). The Womersley
# check and the time convention come from scripts/51_time_dependent_open_bc.jl.
using LatticeBoltzmann, Test

@testset "time-dependent open boundaries" begin
    nx, ny = 12, 10
    wall(i, j) = j == 1 || j == ny
    vbc(i, j) = i == 1 && !wall(i, j) ? (0.04 * (j - 1.5) * (ny - 0.5 - j) / (ny - 2)^2, 0.0) : nothing
    dbc(i, j) = i == nx && !wall(i, j) ? 1.001 : nothing
    build(; kw...) = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.1), solid = wall, velocity_bc = vbc,
                                density_bc = dbc, T = Float64, kw...)
    scaled(f, s) = (i, j) -> (v = f(i, j); v === nothing ? nothing : s .* v)

    @testset "the same values change nothing $(nameof(typeof(streaming)))" for
        streaming in (TwoGrid(), EsotericPull())

        a, b = build(; streaming), build(; streaming)
        for _ in 1:25
            set_velocity_bc!(a, vbc)
            set_density_bc!(a, dbc)
            step!(a)
            set_velocity_bc!(b; scale = 1)
            set_density_bc!(b; scale = 1)
            step!(b)
        end
        ref = build(; streaming)
        step!(ref, 25)
        @test a.f == ref.f
        @test b.f == ref.f
    end

    @testset "scale and function agree $(nameof(typeof(streaming)))" for streaming in (TwoGrid(), EsotericPull())
        a, b = build(; streaming), build(; streaming)
        for n in 1:30
            s = 1 + 0.5 * sin(0.2n)
            set_velocity_bc!(a; scale = s)
            set_density_bc!(a; scale = s)
            step!(a)
            set_velocity_bc!(b, scaled(vbc, s))
            set_density_bc!(b, (i, j) -> (ρ = dbc(i, j); ρ === nothing ? nothing : 1 + s * (ρ - 1)))
            step!(b)
        end
        @test velocity(a) ≈ velocity(b) rtol = 1e-12
        @test density(a) ≈ density(b) rtol = 1e-12
        @test a.nsteps == b.nsteps == 30
    end

    ## Every component of the velocity nonzero and different from node to node, in 3D (the strides of the
    ## components in `u` and in the base)
    @testset "all components, 3D $(nameof(typeof(streaming)))" for streaming in (TwoGrid(), EsotericPull())
        dims = (8, 6, 7)
        wall3(i, j, k) = j == 1 || j == 6 || k == 1 || k == 7
        f0(i, j, k) = i == 1 && !wall3(i, j, k) ? (0.01, 0.0, 0.0) : nothing
        f1(i, j, k) = i == 1 && !wall3(i, j, k) ? (0.02 + 1e-3 * j, 3e-3 * k, -2e-3 * j + 1e-3 * k) : nothing
        twice(i, j, k) = (v = f1(i, j, k); v === nothing ? nothing : 2 .* v)
        out(i, j, k) = i == 8 && !wall3(i, j, k) ? 1.0 + 1e-4 * j : nothing
        mk(f) = Simulation(D3Q19(), dims; collision = TRT(ν = 0.1), solid = wall3, velocity_bc = f,
                           density_bc = out, T = Float64, streaming)
        ## the values of f1 replace those of f0 at every node and component
        a = mk(f0)
        set_velocity_bc!(a, f1)
        u = velocity(a)
        @test all(u[1, j, k, :] == collect(f1(1, j, k)) for j in 2:5, k in 2:6)
        ## the same values every step change nothing
        b, ref = mk(f1), mk(f1)
        for _ in 1:4
            set_velocity_bc!(b, f1)
            step!(b)
        end
        step!(ref, 4)
        @test b.f == ref.f
        ## scale 2 and a function of twice the values give the same run (doubling is exact)
        c, d = mk(f1), mk(f1)
        set_velocity_bc!(c; scale = 2)
        set_velocity_bc!(d, twice)
        step!(c, 4)
        step!(d, 4)
        @test c.f == d.f
        @test velocity(c)[1, 2:5, 2:6, :] == 2 .* velocity(ref)[1, 2:5, 2:6, :]
    end

    @testset "values and base" begin
        sim = build()
        ## The new values show at the boundary nodes right away
        set_velocity_bc!(sim, scaled(vbc, 2))
        u = velocity(sim)
        @test [u[1, j, 1] for j in 2:ny-1] ≈ [2 * vbc(1, j)[1] for j in 2:ny-1]
        ## A function sets the base; scale multiplies the base of the last function
        set_velocity_bc!(sim; scale = 0.5)
        @test [velocity(sim)[1, j, 1] for j in 2:ny-1] ≈ [vbc(1, j)[1] for j in 2:ny-1]
        set_velocity_bc!(sim, vbc; scale = 3)
        @test [velocity(sim)[1, j, 1] for j in 2:ny-1] ≈ [3 * vbc(1, j)[1] for j in 2:ny-1]
        ## The density scale acts on the deviation from 1 (the pressure)
        set_density_bc!(sim; scale = -2)
        @test all(≈(1 - 2 * 0.001), density(sim)[nx, 2:ny-1])
        set_density_bc!(sim, (i, j) -> i == nx && !wall(i, j) ? 0.99 : nothing; scale = 0.5)
        @test all(≈(0.995), density(sim)[nx, 2:ny-1])
        @test all(isone, density(sim)[nx, [1, ny]])     # solid nodes untouched
        set_density_bc!(sim; scale = 0)
        @test all(isone, density(sim)[nx, 2:ny-1])
        ## Float32: scale = 1 gives back the values of the function exactly
        s32 = build(; T = Float32)
        ρ0 = density(s32)[nx, 2:ny-1]
        set_density_bc!(s32; scale = 0.3)
        set_density_bc!(s32; scale = 1)
        @test density(s32)[nx, 2:ny-1] == ρ0
    end

    @testset "argument checks" begin
        sim = build()
        step!(sim, 3)
        f0, u0, ρ0 = copy(sim.f), velocity(sim), density(sim)
        ## A value at a node that is not a velocity-boundary node (fluid, or a density-boundary node)
        @test_throws r"not a velocity-boundary node" set_velocity_bc!(sim, (i, j) -> wall(i, j) ? nothing :
                                                                         i <= 2 ? (0.01, 0.0) : nothing)
        @test_throws r"not a velocity-boundary node" set_velocity_bc!(sim, (i, j) -> wall(i, j) ? nothing :
                                                                         i in (1, nx) ? (0.01, 0.0) : nothing)
        ## nothing at a boundary node
        @test_throws r"returned nothing at the velocity-boundary node \(1, 4\)" set_velocity_bc!(sim,
            (i, j) -> i == 1 && !wall(i, j) && j != 4 ? (0.01, 0.0) : nothing)
        @test_throws r"tuple of length 2" set_velocity_bc!(sim, (i, j) -> i == 1 && !wall(i, j) ? (0.01,) : nothing)
        @test_throws r"not finite" set_velocity_bc!(sim, (i, j) -> i == 1 && !wall(i, j) ? (NaN, 0.0) : nothing)
        @test_throws r"positive finite" set_density_bc!(sim, (i, j) -> i == nx && !wall(i, j) ? -1.0 : nothing)
        @test_throws r"positive finite" set_density_bc!(sim, (i, j) -> i == nx && !wall(i, j) ? Inf : nothing)
        @test_throws r"not a density-boundary node" set_density_bc!(sim, (i, j) -> !wall(i, j) && i >= nx - 1 ? 1.0 : nothing)
        @test_throws r"scale must be finite" set_velocity_bc!(sim; scale = NaN)
        @test_throws r"scale must be finite" set_density_bc!(sim, dbc; scale = Inf)
        ## The density must stay positive: base 1.001 with scale -1001 gives 0, and so does a new base
        @test_throws r"must stay positive" set_density_bc!(sim; scale = -1001)
        @test_throws r"must stay positive" set_density_bc!(sim, (i, j) -> i == nx && !wall(i, j) ? 3.0 : nothing;
                                                           scale = -0.5)
        ## Nothing was changed by the failed calls: neither the values nor the base
        @test sim.f == f0
        @test velocity(sim) == u0
        @test density(sim) == ρ0
        set_velocity_bc!(sim; scale = 1)
        set_density_bc!(sim; scale = 1)
        @test velocity(sim) == u0
        @test density(sim) == ρ0
        set_density_bc!(sim; scale = -999)                       # 1 - 999 × 0.001 = 0.001 is allowed
        @test all(≈(0.001), density(sim)[nx, 2:ny-1])
        ## Values on solid nodes are not asked for: the function given at construction may cover them
        set_velocity_bc!(sim, (i, j) -> i == 1 ? (0.0, 0.0) : nothing)
        @test all(iszero, velocity(sim)[1, 2:ny-1, :])
        ## The scale is checked in the precision of the Simulation
        s32 = build(; T = Float32)
        @test_throws r"scale must be finite" set_velocity_bc!(s32; scale = 1e100)
        @test_throws r"positive finite" set_density_bc!(s32, (i, j) -> i == nx && !wall(i, j) ? 1e100 : nothing)
        ## No boundary of that kind, or no open boundary at all
        @test_throws r"no velocity-boundary node" set_velocity_bc!(
            Simulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.1), solid = (i, j) -> wall(i, j) || i == 1,
                       density_bc = dbc), vbc)
        plain = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.1), solid = wall)
        @test_throws r"no velocity-boundary node" set_velocity_bc!(plain; scale = 2)
        @test_throws r"no density-boundary node" set_density_bc!(plain, dbc)
        @test_throws r"no openings" set_openings!(plain; scale = 2)
    end

    ## Womersley flow driven by an oscillating pressure difference between two density boundaries
    ## (scripts/51_time_dependent_open_bc.jl, section 1, h = 8: 3.2e-3 with the value of time n + 1,
    ## 1.4e-3 at h = 16 with the value of time n, against 6.5e-4 with n + 1)
    @testset "Womersley flow" begin
        function womersley(η, t; G, ω, ν, h)
            k = sqrt(im * ω / ν)
            return real(G / (im * ω) * (1 - cosh(k * η) / cosh(k * h)) * exp(im * ω * t))
        end
        function pressure_womersley(h; shift, α = 4.0, ν = 0.02, skip = 4)
            ny, nx = 2h + 2, h + 1
            ω = α^2 * ν / h^2
            G = 0.01 * 8 / h * ω
            Δρ = 3G * (nx - 1)
            yc = (ny + 1) / 2
            wall(i, j) = j == 1 || j == ny
            uex(j, t) = womersley(j - yc, t; G, ω, ν, h)
            dbc(i, j) = wall(i, j) ? nothing : i == 1 ? 1 + Δρ / 2 : i == nx ? 1 - Δρ / 2 : nothing
            sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = ν), solid = wall, density_bc = dbc,
                             T = Float64, velocity = (i, j) -> (uex(j, 0), 0.0),
                             density = (i, j) -> 1 + Δρ * ((nx + 1) / 2 - i) / (nx - 1))
            P = round(Int, 2π / ω)
            num, den = 0.0, 0.0
            for n in 0:(skip+1)*P-1
                set_density_bc!(sim; scale = cos(ω * (n + shift)))
                step!(sim)
                n < skip * P && continue
                u = velocity(sim)
                for i in 2:nx-1, j in 2:ny-1
                    num += (u[i, j, 1] - uex(j, n + 1))^2
                    den += uex(j, n + 1)^2
                end
            end
            return sqrt(num / den)
        end
        e1 = pressure_womersley(8; shift = 1)
        e0 = pressure_womersley(8; shift = 0)
        @test e1 < 3.5e-3
        @test e1 < e0
    end
end
