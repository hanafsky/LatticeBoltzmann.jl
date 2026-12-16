# Contact angle of the walls of TwoPhase (issue #40). Exploration and tables are in
# scripts/57_contact_angle.jl.

using LatticeBoltzmann
using LatticeBoltzmann: WettingWalls, wetting_ghost, phase_gradient, phase_differences, _phase_walls
using Test

# A 2D droplet (φ = 1) on the bottom wall: the nodes j = 1 and j = ny are solid, so the wall face is at
# y = 1.5. The initial shape is a circle of radius R0 centred at height `yc` (a half circle, 90°, by default).
function ca_drop(R0; yc = 1.5, T = Float64, kwargs...)
    nx, ny = 6R0, 2R0
    xc = nx / 2 + 0.5
    return TwoPhase(D2Q9(), (nx, ny); density = (1, 1), viscosity = (0.1, 0.1), surface_tension = 0.01,
                    width = 4, mobility = 0.02, T, solid = (i, j) -> j == 1 || j == ny,
                    phase = (i, j) -> interface_profile(R0 - hypot(i - xc, j - yc), 4), kwargs...)
end

# The contact angle (degrees) from a circle fitted to the points φ = 1/2 more than W above the wall,
# θ = acos((y_w - y_c) / R).
function ca_measure(tp; yw = 1.5, W = 4)
    φ, solid = scalar(tp), issolid(tp)
    nx, ny = size(φ)
    pts = NTuple{2,Float64}[]
    for i in 1:nx, j in 1:ny-1
        solid[i, j] || solid[i, j+1] || ((a = φ[i, j] - 0.5) * (b = φ[i, j+1] - 0.5) < 0 &&
                                         push!(pts, (i, j + a / (a - b))))
    end
    for j in 1:ny, i in 1:nx-1
        solid[i, j] || solid[i+1, j] || ((a = φ[i, j] - 0.5) * (b = φ[i+1, j] - 0.5) < 0 &&
                                         push!(pts, (i + a / (a - b), j)))
    end
    filter!(p -> p[2] > yw + W, pts)
    A = [p[k] for p in pts, k in 1:2]
    D, E, F = hcat(A, ones(length(pts))) \ (-(A[:, 1] .^ 2 .+ A[:, 2] .^ 2))
    xc, yc = -D / 2, -E / 2
    return acosd(clamp((yw - yc) / sqrt(xc^2 + yc^2 - F), -1, 1))
end

@testset "contact angle" begin
    @testset "ghost value" begin
        logit(x) = log(x / (1 - x))
        for T in (Float32, Float64), θ in (30, 60, 120, 150), W in (3, 4, 5)
            walls = _phase_walls(T, θ, W, true)
            @test walls isa WettingWalls{T}
            ## Exact integration of dφ/dn = (4 cos θ / W) φ (1 - φ) over the distance 1 from the mirror
            for φm in T.(0.05:0.15:0.95)
                φg = wetting_ghost(φm, walls.k)
                @test logit(Float64(φg)) - logit(Float64(φm)) ≈ 4cosd(θ) / W atol = (T == Float32 ? 1e-4 : 1e-12)
            end
            ## The bulk phases and the overshoot are left as they are
            @test wetting_ghost(zero(T), walls.k) == 0
            @test wetting_ghost(one(T), walls.k) == 1
            @test wetting_ghost(T(-1e-3), walls.k) == T(-1e-3)
            @test wetting_ghost(T(1 + 1e-3), walls.k) == T(1 + 1e-3)
        end
        ## The coefficient must be representable (very thin interfaces would make k = -1 or Inf)
        @test_throws ArgumentError _phase_walls(Float32, 120, 0.1, true)
        @test_throws ArgumentError _phase_walls(Float32, 60, 0.02, true)
        ## Neutral walls (also given explicitly) and domains without walls keep the existing paths
        @test _phase_walls(Float64, 90, 4, true) === Val(true)
        @test _phase_walls(Float64, 90.0, 4, true) === Val(true)
        @test _phase_walls(Float64, 60, 4, false) === Val(false)
    end

    # A straight interface that meets the flat wall (face at the last coordinate 1.5) at angle θ, with the
    # tanh profile. The ghost values make the differences next to the wall equal to those of the profile
    # continued into the solid, in every direction of the stencil (also the diagonal ones).
    @testset "straight interface $(nameof(typeof(st))) θ = $θ" for st in (D2Q9(), D3Q19()), θ in (40, 135)
        D = spacedim(st)
        dims = D == 2 ? (12, 8) : (12, 6, 8)
        W = 4.0
        φ = [interface_profile(sind(θ) * (I[1] - 6.3) - cosd(θ) * (I[D] - 1.5), W) for I in CartesianIndices(dims)]
        flags = [I[D] == 1 ? LatticeBoltzmann.SOLID : LatticeBoltzmann.FLUID for I in CartesianIndices(dims)]
        open = fill(LatticeBoltzmann.FLUID, dims)
        walls = _phase_walls(Float64, θ, W, true)
        for i in 4:9
            I = CartesianIndex(D == 2 ? (i, 2) : (i, 3, 2))
            @test all(isapprox.(phase_differences(φ, flags, st, I, walls), phase_differences(φ, open, st, I, Val(false));
                                atol = 1e-13))
            @test phase_gradient(φ, flags, st, I, walls) ≈ phase_gradient(φ, open, st, I, Val(false)) rtol = 1e-12
            ## The neutral wall gives a different (mirrored) gradient
            @test !(phase_gradient(φ, flags, st, I, Val(true)) ≈ phase_gradient(φ, open, st, I, Val(false)))
        end
    end

    # Per direction of the stencil: only directions with exactly one component facing a solid axial
    # neighbour get the ghost value. Towards a concave edge (D3Q19, walls x = 1 and z = 1) and a convex
    # corner (a single solid node on the diagonal) the neutral value is kept.
    @testset "edges and corners" begin
        st = D3Q19()
        c = velocities(st)
        dims = (6, 5, 6)
        φ = [0.2 + 0.1 * I[1] + 0.05 * I[2] + 0.07 * I[3] for I in CartesianIndices(dims)]
        flags = [I[1] == 1 || I[3] == 1 ? LatticeBoltzmann.SOLID : LatticeBoltzmann.FLUID for I in CartesianIndices(dims)]
        walls = _phase_walls(Float64, 60, 4, true)
        I = CartesianIndex(2, 3, 2)
        dw = phase_differences(φ, flags, st, I, walls)
        dn = phase_differences(φ, flags, st, I, Val(true))
        q(v) = findfirst(==(LatticeBoltzmann.SVector(v...)), c)
        ## Axial directions into each wall: ghost value of the node itself (mirror = I)
        for v in ((-1, 0, 0), (0, 0, -1))
            @test dw[q(v)] ≈ wetting_ghost(φ[I], walls.k) - φ[I]
        end
        ## Towards the edge: both components face walls, neutral (mirror = I, difference 0)
        @test dw[q((-1, 0, -1))] == dn[q((-1, 0, -1))] == 0
        ## Diagonal facing one wall only: ghost value of the mirrored node (shifted along the wall)
        Jm = I + CartesianIndex(0, 1, 0)
        @test dw[q((-1, 1, 0))] ≈ wetting_ghost(φ[Jm], walls.k) - φ[I]
        @test dn[q((-1, 1, 0))] ≈ φ[Jm] - φ[I]
        ## Directions that do not reach a solid node are unchanged
        @test dw[q((1, 1, 0))] == dn[q((1, 1, 0))]

        ## Convex corner in 2D: only the diagonal neighbour is solid, so the mirrored position is that
        ## solid node and φ(x) is used (difference 0)
        st2 = D2Q9()
        flags2 = fill(LatticeBoltzmann.FLUID, (5, 5))
        flags2[2, 2] = LatticeBoltzmann.SOLID
        φ2 = [0.1 * i + 0.13 * j for i in 1:5, j in 1:5]
        I2 = CartesianIndex(3, 3)
        d2 = phase_differences(φ2, flags2, st2, I2, _phase_walls(Float64, 60, 4, true))
        q2 = findfirst(==(LatticeBoltzmann.SVector(-1, -1)), velocities(st2))
        @test d2[q2] == 0
        @test d2 == phase_differences(φ2, flags2, st2, I2, Val(true))
    end

    @testset "θ = 90° leaves the result unchanged" begin
        a = ca_drop(8; yc = 5.5)
        b = ca_drop(8; yc = 5.5, contact_angle = 90)
        @test b.phase.walls === a.phase.walls === Val(true)
        step!(a, 300)
        step!(b, 300)
        @test scalar(a) == scalar(b)
        @test velocity(a) == velocity(b)
        @test pressure(a) == pressure(b)
    end

    # The droplet starts as a half circle (90°) and relaxes to the set angle. Measured with
    # scripts/57_contact_angle.jl: 59.5° and 119.6° after 20000 steps (R0 = 12, W = 4).
    @testset "sessile droplet θ = $θ" for θ in (60, 120)
        tp = ca_drop(12; contact_angle = θ)
        @test tp.phase.walls isa WettingWalls{Float64}
        mass0 = sum(scalar(tp))
        @test ca_measure(tp) ≈ 90 atol = 1
        step!(tp, 20_000)
        @test abs(ca_measure(tp) - θ) < 1.5
        ## Halfway bounce-back keeps the total of φ (zero flux through the walls)
        @test sum(scalar(tp)) ≈ mass0 rtol = 1e-12
    end

    @testset "arguments" begin
        kw = (; density = (1, 1), viscosity = (0.1, 0.1), surface_tension = 0.01, width = 4, mobility = 0.02,
              solid = (i, j) -> j == 1)
        for θ in (0, 180, -10, 200, NaN, Inf, "60")
            @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., contact_angle = θ)
        end
        @test_throws ArgumentError PhaseField(D2Q9(), (8, 6); mobility = 0.02, width = 4, contact_angle = 0)
        ## Not supported with in-place streaming or with curved walls
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., contact_angle = 60, streaming = EsotericPull())
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., contact_angle = 60,
                                            shape = Sphere((4.0, 4.0), 1.5))
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., contact_angle = 60, interpolated = true)
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., contact_angle = missing, streaming = EsotericPull())
        ## Without solid nodes the angle has no effect
        @test TwoPhase(D2Q9(), (8, 6); kw..., solid = nothing, contact_angle = 60).phase.walls === Val(false)
    end
end
