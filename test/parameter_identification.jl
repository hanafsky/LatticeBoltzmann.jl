# 衝突演算子のスカラー(粘性、TRT の Λ、Smagorinsky 定数)についての、展開した随伴の勾配と、
# 観測した速度場からの再同定(issue #53)。
using LatticeBoltzmann, Test
using LatticeBoltzmann: SVector, stress_norm

const IDENT_HAS_ENZYME = try
    @eval using Enzyme
    true
catch
    false
end

# 再現できる擬似乱数([-1, 1] の一様)。
ident_pseudo(seed, dims...) =
    reshape([2 * mod(sin(seed + 12.9898 * k) * 43758.5453, 1) - 1 for k in 1:prod(dims)], dims)

function ident_taylor_green(N; collision, u0 = 0.05)
    k = 2π / N
    vel(i, j) = (-u0 * cos(k * (i - 1)) * sin(k * (j - 1)), u0 * sin(k * (i - 1)) * cos(k * (j - 1)))
    return Simulation(D2Q9(), (N, N); collision, T = Float64, velocity = vel, nonequilibrium = false)
end

function ident_shear_layer(N; collision, U = 0.04, κ = 80, δ = 0.05)
    function u0(i, j)
        x, y = (i - 0.5) / N, (j - 0.5) / N
        return (y <= 0.5 ? U * tanh(κ * (y - 0.25)) : U * tanh(κ * (0.75 - y)), δ * U * sin(2π * (x + 0.25)))
    end
    return Simulation(D2Q9(), (N, N); collision, T = Float64, velocity = u0, nonequilibrium = false)
end

# `make(x)` で作った演算子で `N` ステップ進めたときの終端の速度場(衝突後の分布から)。
function ident_final_velocity(sim, N, op)
    f = LatticeBoltzmann._state(sim)
    fnew = zero(f)
    for _ in 1:N
        LatticeBoltzmann._forward_step!(fnew, f, sim, op, sim.force)
        f, fnew = fnew, f
    end
    lat, D = sim.lattice, spacedim(sim.lattice)
    u = zeros(size(sim)..., D)
    for I in CartesianIndices(sim.flags)
        _, v = LatticeBoltzmann.moments(ntuple(q -> f[I, q], nq(lat)), lat, -sim.force)
        foreach(d -> u[I, d] = v[d], 1:D)
    end
    return u
end

# パラメータ `x` についての目的関数と勾配。
function ident_gradient(sim, obj, N, make, grad, x)
    op = make(x)
    r = adjoint_gradient(sim, obj, N; collision = op)
    return r.value, grad(op, r.relaxation)
end

ident_check(sim, obj, N, make, grad, x; steps = x .* [1e-4, 1e-5, 1e-6]) =
    gradient_check(y -> forward_objective(sim, obj, N; collision = make(y)), x,
                   ident_gradient(sim, obj, N, make, grad, x)[2]; steps)

# Adam で log x を動かす(scripts/24 と同じ設定)。
function ident_adam(sim, obj, N, make, grad, x0; iterations = 100, η = 0.1, γ = 0.97, β1 = 0.5, β2 = 0.9)
    θ, m, v = log(x0), 0.0, 0.0
    for k in 1:iterations
        x = exp(θ)
        g = x * ident_gradient(sim, obj, N, make, grad, x)[2]
        m = β1 * m + (1 - β1) * g
        v = β2 * v + (1 - β2) * g^2
        θ -= η * γ^(k - 1) * (m / (1 - β1^k)) / (sqrt(v / (1 - β2^k)) + 1e-12)
    end
    return exp(θ)
end

@testset "衝突演算子のパラメータの同定" begin
    @testset "パラメータの並びと換算" begin
        sm = Smagorinsky(BGK(τ = 0.8); C = 0.15)
        @test relaxation_rates(sm) == (1 / 0.8, 0.15)
        @test length(relaxation_rates(Smagorinsky(TRT(ν = 0.01)))) == 3
        @test relaxation_rates(Brinkman(sm, zeros(2, 2))) == relaxation_rates(sm)
        g = (0.3, -0.7)
        @test viscosity_gradient(sm, g) == viscosity_gradient(sm.op, (0.3,))
        @test smagorinsky_gradient(sm, g) == -0.7
        ## Λ についての換算: 緩和率を差分で動かしたものと比べる
        for (ν, Λ) in ((0.05, 3 / 16), (0.01, 0.25))
            op = TRT(; ν, Λ)
            g = (0.4, -1.3)
            h = 1e-6
            dω = (collect(relaxation_rates(TRT(; ν, Λ = Λ + h))) .- collect(relaxation_rates(TRT(; ν, Λ = Λ - h)))) ./ 2h
            @test magic_parameter_gradient(op, g) ≈ sum(g .* dω) rtol = 1e-8
            @test magic_parameter_gradient(Smagorinsky(op), (g..., 2.0)) == magic_parameter_gradient(op, g)
        end
        @test_throws ArgumentError magic_parameter_gradient(BGK(ν = 0.1), (1.0,))
        @test_throws ArgumentError smagorinsky_gradient(BGK(ν = 0.1), (1.0,))
        ## ひずみの大きさ: √ の前で分けても値は変わらない(ゼロを含む)
        for Π in ((SVector(0.0, 0.0), SVector(0.0, 0.0)), (SVector(1e-3, 2e-4), SVector(2e-4, -5e-4)),
                  (SVector(1e-3, 0.0), SVector(0.0, 1e-3)))
            tr = Π[1][1] + Π[2][2]
            @test stress_norm(Π) === sqrt(max(2 * (sum(abs2, Π[1]) + sum(abs2, Π[2]) - tr^2 / 2), 0.0))
        end
        @test isnan(stress_norm((SVector(NaN, 0.0), SVector(0.0, 0.0))))
    end

    @testset "VelocityMisfit" begin
        N = 8
        sim = Simulation(D2Q9(), (N, N); collision = BGK(ν = 0.05), T = Float64, force = (2e-5, -1e-5),
                         velocity = (i, j) -> (0.02 * sin(i), 0.01 * cos(i + j)), density = (i, j) -> 1 + 0.01 * sin(j))
        target = 0.01 .* ident_pseudo(1, N, N, 2)
        obj = VelocityMisfit(target)
        ## 速度は velocity(sim) と同じ定義(外力の半分を引く)
        @test objective_value(sim, obj) ≈ sum(abs2, velocity(sim) .- target) / 2 rtol = 1e-12
        @test forward_objective(sim, obj, 0) ≈ objective_value(sim, obj) rtol = 1e-14
        ## 初期状態と外力についての勾配
        r = adjoint_gradient(sim, obj, 5)
        f0 = LatticeBoltzmann._state(sim)
        c = gradient_check(f -> forward_objective(sim, obj, 5; initial = f), f0, r.initial;
                           direction = ident_pseudo(2, size(f0)...), steps = [1e-5, 1e-6, 1e-7])
        @test minimum(c.relative_error) < 1e-7
        c = gradient_check(F -> forward_objective(sim, obj, 5; force = F), [2e-5, -1e-5], collect(r.force);
                           direction = [0.6, 0.8], steps = [1e-5, 1e-6, 1e-7])
        @test minimum(c.relative_error) < 1e-7
        ## region で節点を選べる
        region = falses(N, N)
        region[2:4, 3:5] .= true
        @test objective_value(sim, VelocityMisfit(target; region)) ≈
              sum(abs2, (velocity(sim) .- target)[region, :]) / 2 rtol = 1e-12
        @test_throws ArgumentError adjoint_gradient(sim, VelocityMisfit(zeros(N, N, 3)), 2)
        @test_throws ArgumentError adjoint_gradient(sim, VelocityMisfit(target; region = trues(4, 4)), 2)
        ## with brinkman (here zero everywhere) the misfit is accepted and gives the same gradient
        rb = adjoint_gradient(sim, obj, 2; brinkman = zeros(N, N))
        r0 = adjoint_gradient(sim, obj, 2)
        @test rb.value ≈ r0.value && rb.relaxation[1] ≈ r0.relaxation[1]
    end

    @testset "展開を通した勾配: $name" for (name, make, grad, x) in (
        ("ν (BGK)", x -> BGK(ν = x), viscosity_gradient, 0.02),
        ("ν (TRT)", x -> TRT(ν = x), viscosity_gradient, 0.02),
        ("Λ (TRT)", x -> TRT(ν = 0.02, Λ = x), magic_parameter_gradient, 3 / 16))

        sim = ident_taylor_green(16; collision = BGK(ν = 0.02))
        obj = VelocityMisfit(ident_final_velocity(sim, 30, make(0.75x)))
        @test minimum(ident_check(sim, obj, 30, make, grad, x).relative_error) < 1e-7
    end

    @testset "既知の ν を再同定する(Taylor-Green 渦)" begin
        sim = ident_taylor_green(16; collision = BGK(ν = 0.02))
        make = x -> BGK(ν = x)
        obj = VelocityMisfit(ident_final_velocity(sim, 50, make(0.02)))
        for x0 in (0.04, 0.008)
            @test ident_adam(sim, obj, 50, make, viscosity_gradient, x0) ≈ 0.02 rtol = 1e-8
        end
    end

    if IDENT_HAS_ENZYME
        @testset "Smagorinsky: 展開を通した勾配" begin
            sim = ident_shear_layer(32; collision = BGK(ν = 1e-4))
            for (make, grad, x) in ((x -> Smagorinsky(BGK(ν = 1e-4); C = x), smagorinsky_gradient, 0.1),
                                    (x -> Smagorinsky(TRT(ν = 1e-4); C = x), smagorinsky_gradient, 0.1),
                                    (x -> Smagorinsky(BGK(ν = x); C = 0.1), viscosity_gradient, 1e-4))
                obj = VelocityMisfit(ident_final_velocity(sim, 30, make(0.75x)))
                @test minimum(ident_check(sim, obj, 30, make, grad, x).relative_error) < 1e-7
            end
            ## 3次元(D3Q19)
            k = 2π / 8
            sim3 = Simulation(D3Q19(), (8, 8, 8); collision = BGK(ν = 0.005), T = Float64, nonequilibrium = false,
                              velocity = (i, j, l) -> (0.05 * sin(k * i) * cos(k * j) * cos(k * l),
                                                       -0.05 * cos(k * i) * sin(k * j) * cos(k * l), 0.0))
            make = x -> Smagorinsky(BGK(ν = 0.005); C = x)
            obj = VelocityMisfit(ident_final_velocity(sim3, 10, make(0.075)))
            @test minimum(ident_check(sim3, obj, 10, make, smagorinsky_gradient, 0.1).relative_error) < 1e-6
            ## 壁(halfway)、開境界(速度流入・密度流出)、補間bounce-back(shape)のある流路でも、C の勾配が差分と合う
            wall(i, j) = j == 1 || j == 8
            make = x -> Smagorinsky(TRT(ν = 0.02); C = x)
            for kw in ((; solid = (i, j) -> wall(i, j) || (6 <= i <= 7 && 4 <= j <= 5), force = (2e-5, 0.0)),
                       (; solid = wall, velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.03, 0.0) : nothing,
                          density_bc = (i, j) -> i == 16 && !wall(i, j) ? 1.0 : nothing),
                       (; solid = wall, shape = Sphere((7.0, 4.3), 1.6), force = (2e-5, 0.0)))
                chan = Simulation(D2Q9(), (16, 8); collision = make(0.15), T = Float64, kw...)
                step!(chan, 50)
                c = gradient_check(x -> forward_objective(chan, KineticEnergy(), 20; collision = make(x)), 0.15,
                                   smagorinsky_gradient(make(0.15), adjoint_gradient(chan, KineticEnergy(), 20).relaxation);
                                   steps = [1e-4, 1e-5, 1e-6])
                @test minimum(c.relative_error) < 1e-6
            end
            ## ひずみがゼロの節点(静止状態)でも勾配は有限
            rest = Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.01), T = Float64)
            r = adjoint_gradient(rest, VelocityMisfit(0.01 .* ident_pseudo(3, 8, 8, 2)), 5;
                                 collision = Smagorinsky(BGK(ν = 0.01); C = 0.1))
            @test all(isfinite, r.initial) && all(isfinite, r.relaxation)
            ## With Brinkman porosity (#54): the gradients in C and in the inverse permeability match differences
            make = x -> Smagorinsky(TRT(ν = 0.02); C = x)
            α = [0.02 + 0.01 * sin(i + 2j) for i in 1:16, j in 1:8]
            porous = Simulation(D2Q9(), (16, 8); collision = make(0.15), T = Float64, solid = wall,
                                force = (2e-5, 0.0), brinkman = α)
            @test occursin("brinkman", sprint(show, porous))
            step!(porous, 50)
            r = adjoint_gradient(porous, KineticEnergy(), 20)
            c = gradient_check(x -> forward_objective(porous, KineticEnergy(), 20; collision = make(x)), 0.15,
                               smagorinsky_gradient(porous.collision, r.relaxation); steps = [1e-4, 1e-5, 1e-6])
            @test minimum(c.relative_error) < 1e-6
            d = ident_pseudo(5, 16, 8) .* .!issolid(porous)
            c = gradient_check(x -> forward_objective(porous, KineticEnergy(), 20; brinkman = x), α, r.brinkman_field;
                               direction = d ./ sqrt(sum(abs2, d)), steps = [1e-4, 1e-5, 1e-6])
            @test minimum(c.relative_error) < 1e-6
            ## WALE stays refused, also when combined with brinkman by substitution
            @test_throws r"WALE" forward_objective(porous, KineticEnergy(), 1; collision = WALE(TRT(ν = 0.02)))
            @test_throws r"WALE" adjoint_gradient(rest, KineticEnergy(), 1; collision = WALE(BGK(ν = 0.01)),
                                                  brinkman = 0.1)
            ## Smagorinsky は既定で Enzyme の VJP を使う。手書きの VJP は無い
            @test_throws ArgumentError adjoint_gradient(rest, FlowRate(1), 2;
                                                        collision = Smagorinsky(BGK(ν = 0.01)), vjp = AnalyticVJP())
        end

        @testset "既知の Smagorinsky 定数を再同定する(double shear layer)" begin
            sim = ident_shear_layer(32; collision = BGK(ν = 1e-4))
            make = x -> Smagorinsky(BGK(ν = 1e-4); C = x)
            obj = VelocityMisfit(ident_final_velocity(sim, 50, make(0.1)))
            @test ident_adam(sim, obj, 50, make, smagorinsky_gradient, 0.2) ≈ 0.1 rtol = 1e-6
        end
    elseif get(ENV, "CI", "false") == "true"
        @test IDENT_HAS_ENZYME
    else
        @info "Enzyme を読み込めないので、Smagorinsky の随伴のテストを飛ばします"
    end

    @testset "WALE は扱わない" begin
        sim = Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.01), T = Float64)
        @test_throws ArgumentError adjoint_gradient(sim, FlowRate(1), 2; collision = WALE(BGK(ν = 0.01)))
        @test_throws ArgumentError adjoint_gradient(Simulation(D2Q9(), (8, 8); collision = WALE(BGK(ν = 0.01))),
                                                    FlowRate(1), 2)
    end
end
