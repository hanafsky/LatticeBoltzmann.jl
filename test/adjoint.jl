# 離散随伴の基盤(issue #48): 勾配チェック、衝突の局所VJP、streamingの転置、随伴sweep。
using LatticeBoltzmann, Test
using LatticeBoltzmann: SVector, node_collide, equilibrium, pull, adjoint_stream!, default_vjp

# Enzyme は弱い依存。読み込めればパッケージ拡張(EnzymeVJP)も調べる。
# `Pkg.test` では `[extras]` から入る。CI では読み込めなければ失敗にする。
const HAS_ENZYME = try
    @eval using Enzyme
    true
catch
    false
end

# 再現できる擬似乱数([-1, 1] の一様)。テストの依存に Random を足さないため。
pseudo(seed, dims...) =
    reshape([2 * mod(sin(seed + 12.9898 * k) * 43758.5453, 1) - 1 for k in 1:prod(dims)], dims)

# VJP のアロケーション。戻り値のタプルを呼び出し側に返すと、Julia 1.10 では計測の側で箱詰めされて
# 数えられてしまうので、型の確定した関数の中で繰り返してスカラーにまとめる。
function vjp_loop(vjp, op, fl, lat, F, λ, n)
    s = zero(eltype(fl))
    for _ in 1:n
        λin, gω, gF = collision_vjp(vjp, op, fl, lat, F, λ)
        s += λin[1] + gω[1] + gF[1]
    end
    return s
end
function vjp_allocated(vjp::V, op::O, fl::A, lat::L, F::S, λ::A) where {V,O,A,L,S}
    vjp_loop(vjp, op, fl, lat, F, λ, 1)
    return @allocated vjp_loop(vjp, op, fl, lat, F, λ, 100)
end

# 緩和率を差し替えた演算子。
with_rates(op, rates) = typeof(op)(rates...)

# Λ を固定して粘性を変えた演算子。
function with_viscosity(op::TRT, ν)
    Λ = (1 / op.ωp - 0.5) * (1 / op.ωm - 0.5)
    return TRT(; ν, Λ)
end
with_viscosity(op::Union{CentralMoment,Cumulant}, ν) = typeof(op).name.wrapper(; ν, ωb = op.ωb, ωh = op.ωh)
with_viscosity(op, ν) = typeof(op).name.wrapper(; ν)

# 流路(上下が壁、流れ方向は周期)に四角い障害物を置く。
function obstacle_channel(; nx = 16, ny = 12, collision, force = (2e-5, 0.0), kwargs...)
    block = (i, j) -> 6 <= i <= 8 && 5 <= j <= 7
    solid = (i, j) -> j == 1 || j == ny || block(i, j)
    sim = Simulation(D2Q9(), (nx, ny); collision, T = Float64, force, solid, kwargs...)
    return sim, block
end

# 定常状態まで進める。1ステップでの変化で判定する(2ステップ周期の成分を見落とさない)。
function to_steady!(sim; tol = 1e-15, chunk = 499, maxsteps = 200_000)
    previous = copy(sim.f)
    for _ in 1:maxsteps÷(chunk+1)
        step!(sim, chunk)
        copyto!(previous, sim.f)
        step!(sim)
        maximum(abs, sim.f .- previous) <= tol && return sim
    end
    error("定常状態に収束しませんでした")
end

@testset "随伴" begin
    @testset "gradient_check" begin
        J(θ) = sin(θ[1]) * θ[2]^2 + exp(θ[3])
        θ = [0.3, -1.2, 0.5]
        g = [cos(θ[1]) * θ[2]^2, 2 * sin(θ[1]) * θ[2], exp(θ[3])]
        check = gradient_check(J, θ, g; direction = [0.5, -0.3, 0.8])
        @test check isa GradientCheck
        @test length(check.steps) == length(check.finite_difference) == length(check.relative_error) == 7
        @test check.adjoint ≈ sum(g .* [0.5, -0.3, 0.8])
        @test minimum(check.relative_error) < 1e-9
        ## 打ち切り誤差は h² で減る
        @test 50 < check.relative_error[1] / check.relative_error[2] < 200
        ## 間違った勾配は見つかる
        @test minimum(gradient_check(J, θ, 1.01 .* g; direction = [0.5, -0.3, 0.8]).relative_error) > 5e-3
        ## 方向を省略すると乱数の単位ベクトル
        @test minimum(gradient_check(J, θ, g).relative_error) < 1e-8
        ## スカラー
        @test minimum(gradient_check(x -> x^3, 2.0, 12.0).relative_error) < 1e-9
        @test_throws ArgumentError gradient_check(J, θ, g[1:2])
        @test occursin("最小の相対誤差", sprint(show, MIME"text/plain"(), check))
    end

    # 節点1つの衝突のVJPを、有限差分のヤコビアンと比べる。
    function local_state(lat, seed)
        D, Q = spacedim(lat), nq(lat)
        u = SVector{D}(0.05 .* pseudo(seed, D))
        fl = equilibrium(0.03, u, lat) .+ Tuple(0.01 .* pseudo(seed + 1, Q))
        F = SVector{D}(0.01 .* pseudo(seed + 2, D))
        λ = Tuple(pseudo(seed + 3, Q))
        return fl, F, λ
    end

    # λ·h′ の中心差分による (∂/∂hl, ∂/∂ω, ∂/∂F)。
    function fd_vjp(op, fl::NTuple{Q}, lat, F::SVector{D}, λ; h = 1e-6) where {Q,D}
        value(op, fl, F) = sum(λ .* node_collide(op, fl, lat, F))
        bump(x, k, s) = Base.setindex(x, x[k] + s, k)
        dfl = ntuple(k -> (value(op, bump(fl, k, h), F) - value(op, bump(fl, k, -h), F)) / 2h, Q)
        rates = relaxation_rates(op)
        dω = ntuple(k -> (value(with_rates(op, bump(rates, k, h)), fl, F) -
                          value(with_rates(op, bump(rates, k, -h)), fl, F)) / 2h, length(rates))
        dF = SVector{D}(ntuple(k -> (value(op, fl, SVector{D}(bump(Tuple(F), k, h))) -
                                     value(op, fl, SVector{D}(bump(Tuple(F), k, -h)))) / 2h, D))
        return dfl, dω, dF
    end

    close(a, b; rtol) = maximum(abs.(collect(a) .- collect(b))) <= rtol * max(maximum(abs.(collect(b))), 1e-3)

    @testset "局所VJP(手書き) $(nameof(typeof(lat))) $(nameof(typeof(op)))" for
        lat in (D2Q9(), D3Q19(), D3Q27()), op in (BGK(τ = 0.8), TRT(τ = 0.8, Λ = 0.1))

        @test default_vjp(op) === AnalyticVJP()
        for seed in 1:3
            fl, F, λ = local_state(lat, seed)
            λin, gω, gF = collision_vjp(AnalyticVJP(), op, fl, lat, F, λ)
            dfl, dω, dF = fd_vjp(op, fl, lat, F, λ)
            @test close(λin, dfl; rtol = 1e-8)
            @test close(gω, dω; rtol = 1e-8)
            @test close(gF, dF; rtol = 1e-8)
        end
        ## 型が保たれ、アロケーションが無い
        fl, F, λ = local_state(lat, 1)
        vjp_allocated(AnalyticVJP(), op, fl, lat, F, λ)
        @test vjp_allocated(AnalyticVJP(), op, fl, lat, F, λ) == 0
        op32 = LatticeBoltzmann.with_precision(Float32, op)
        r32 = collision_vjp(AnalyticVJP(), op32, Float32.(fl), lat, Float32.(F), Float32.(λ))
        @test r32 isa Tuple{NTuple{nq(lat),Float32},Tuple{Vararg{Float32}},SVector{spacedim(lat),Float32}}
    end

    @testset "緩和率と粘性" begin
        @test relaxation_rates(BGK(τ = 0.8)) == (1 / 0.8,)
        @test length(relaxation_rates(TRT(τ = 0.8))) == 2
        @test relaxation_rates(Regularized(τ = 0.8)) == relaxation_rates(RecursiveRegularized(τ = 0.8))
        ## dJ/dν = Σ (∂J/∂ω) (dω/dν) を、粘性を動かした演算子の緩和率の差分と比べる
        for op in (BGK(ν = 0.07), TRT(ν = 0.07, Λ = 0.21), Regularized(ν = 0.07), Cumulant(ν = 0.07, ωb = 1.2))
            g = Tuple(pseudo(7, length(relaxation_rates(op))))
            h = 1e-6
            dω = (collect(relaxation_rates(with_viscosity(op, 0.07 + h))) .-
                  collect(relaxation_rates(with_viscosity(op, 0.07 - h)))) ./ 2h
            @test viscosity_gradient(op, g) ≈ sum(g .* dω) rtol = 1e-8
        end
    end

    @testset "streamingの転置 $(nameof(typeof(lat)))" for lat in (D2Q9(), D3Q19())
        ## ⟨P a, b⟩ = ⟨a, Pᵀ b⟩。固体節点の成分も含めて、任意の a、b で成り立つ
        D, Q = spacedim(lat), nq(lat)
        dims = ntuple(d -> 4 + d, D)
        for walls in (false, true)
            flags = zeros(UInt8, dims)
            if walls
                ## 壁、孤立した固体節点、角
                flags[ntuple(_ -> :, D - 1)..., 1] .= 0x01
                flags[2, ntuple(_ -> 3, D - 1)...] = 0x01
                flags[1, ntuple(_ -> :, D - 1)...] .= 0x01
            end
            a, b = pseudo(1, dims..., Q), pseudo(2, dims..., Q)
            Pa, Ptb = similar(a), similar(b)
            for I in CartesianIndices(flags)
                Pa[I, :] .= pull(a, flags, lat, I)
                adjoint_stream!(Ptb, b, flags, lat, I)
            end
            @test sum(Pa .* b) ≈ sum(a .* Ptb) rtol = 1e-13
            ## 周期だけなら置換なので、転置は逆写像
            walls || @test begin
                back = similar(a)
                for I in CartesianIndices(flags)
                    adjoint_stream!(back, Pa, flags, lat, I)
                end
                back == a
            end
        end
    end

    # 非定常の勾配(初期状態、外力、緩和率、粘性)を中心差分と比べる。
    function check_unsteady(sim, obj, nsteps; time, vjp = default_vjp(sim.collision))
        op, F = sim.collision, sim.force
        f0 = LatticeBoltzmann._state(sim)
        r = adjoint_gradient(sim, obj, nsteps; time, vjp)
        @test r.value ≈ forward_objective(sim, obj, nsteps; time) rtol = 1e-13
        errors = Float64[]
        ## 初期状態
        d = pseudo(11, size(f0)...)
        d ./= sqrt(sum(abs2, d))
        c = gradient_check(x -> forward_objective(sim, obj, nsteps; time, initial = x), f0, r.initial;
                           direction = d, steps = 10.0 .^ (-2:-1:-6))
        push!(errors, minimum(c.relative_error))
        ## 外力
        c = gradient_check(x -> forward_objective(sim, obj, nsteps; time, force = x), collect(F),
                           collect(r.force); direction = [0.8, -0.6], steps = 10.0 .^ (-3:-1:-7))
        push!(errors, minimum(c.relative_error))
        ## 緩和率
        rates = collect(relaxation_rates(op))
        dω = collect(pseudo(5, length(rates)))
        c = gradient_check(x -> forward_objective(sim, obj, nsteps; time, collision = with_rates(op, x)),
                           rates, collect(r.relaxation); direction = dω ./ sqrt(sum(abs2, dω)),
                           steps = 10.0 .^ (-2:-1:-6))
        push!(errors, minimum(c.relative_error))
        ## 粘性
        ν = viscosity(op)
        c = gradient_check(x -> forward_objective(sim, obj, nsteps; time, collision = with_viscosity(op, x)),
                           ν, r.viscosity; steps = 10.0 .^ (-3:-1:-7))
        push!(errors, minimum(c.relative_error))
        return r, errors
    end

    function unsteady_case(collision)
        ## 一様でない初期速度と密度から始めて、過渡の途中を見る
        velocity = (i, j) -> (0.03 * sin(2π * j / 12) + 0.01, 0.02 * cos(2π * i / 16))
        density = (i, j) -> 1 + 0.01 * sin(2π * i / 16)
        sim, block = obstacle_channel(; collision, force = (3e-4, -1e-4), velocity, density)
        step!(sim, 5)
        return sim, block
    end

    @testset "非定常の勾配 $(nameof(typeof(op))) $name" for op in (BGK(ν = 0.05), TRT(ν = 0.05)),
        (name, time) in (("運動エネルギー", :final), ("流量", :mean), ("抗力", :final), ("揚力", :mean))

        sim, block = unsteady_case(op)
        obj = name == "運動エネルギー" ? KineticEnergy(region = (i, j) -> i > 8) :
              name == "流量" ? FlowRate(1) :
              name == "抗力" ? wall_force_objective(sim, block, 1) : wall_force_objective(sim, block, 2)
        f_before, n_before = copy(sim.f), sim.nsteps
        r, errors = check_unsteady(sim, obj, 40; time)
        @test all(<(1e-6), errors)
        ## sim は書き換えない
        @test sim.f == f_before && sim.nsteps == n_before
        ## 固体節点の成分は結果に影響しない
        @test all(iszero, r.initial[issolid(sim), :])
        ## 節点ごとの感度の和が、一様なパラメータの感度
        @test sum(r.relaxation_field) ≈ sum(r.relaxation) rtol = 1e-12
        @test size(r.force_field) == (size(sim)..., 2) && size(r.initial) == (size(sim)..., 9)
    end

    @testset "目的関数" begin
        sim, block = unsteady_case(TRT(ν = 0.05))
        step!(sim, 20)
        ## 壁にかかる力は wall_force と一致する
        Fw = wall_force(sim, block)
        @test objective_value(sim, wall_force_objective(sim, block, 1)) ≈ Fw[1] rtol = 1e-12
        @test objective_value(sim, wall_force_objective(sim, block, 2)) ≈ Fw[2] rtol = 1e-12
        ## 流量と運動エネルギーは巨視量から求めたものと一致する
        ρ, u, fluid = density(sim), velocity(sim), .!issolid(sim)
        @test objective_value(sim, FlowRate(1)) ≈ sum((ρ.*u[:, :, 1])[fluid]) rtol = 1e-12
        @test objective_value(sim, FlowRate(2; region = (i, j) -> i == 3)) ≈
              sum(ρ[3, j] * u[3, j, 2] for j in 2:11) rtol = 1e-12
        mask = [i <= 4 for i in 1:16, j in 1:12]
        @test objective_value(sim, KineticEnergy(region = mask)) ≈
              sum(ρ[I] * (u[I, 1]^2 + u[I, 2]^2) / 2 for I in CartesianIndices(ρ) if mask[I] && fluid[I]) rtol = 1e-12
        ## 0ステップなら勾配は ∂j/∂f そのもの
        r = adjoint_gradient(sim, KineticEnergy(), 0)
        @test r.value ≈ objective_value(sim, KineticEnergy())
        f0 = LatticeBoltzmann._state(sim)
        c = gradient_check(x -> forward_objective(sim, KineticEnergy(), 0; initial = x), f0, r.initial;
                           steps = 10.0 .^ (-2:-1:-5))
        @test minimum(c.relative_error) < 1e-8
    end

    @testset "定常随伴: Poiseuille の流量" begin
        ## TRT(Λ 固定)の平行平板間の流れは u ∝ F/ν なので、流量 Q の感度は
        ## dQ/dν = -Q/ν(Q ∝ 1/ν、感度 ∝ 1/ν²)、dQ/dF = Q/F
        for ν in (0.1, 0.05)
            F = 1e-5
            sim = Simulation(D2Q9(), (4, 10); collision = TRT(; ν), T = Float64, force = (F, 0.0),
                             solid = (i, j) -> j == 1 || j == 10)
            to_steady!(sim)
            f_before = copy(sim.f)
            r = steady_adjoint(sim, FlowRate(1); tol = 1e-13)
            @test r.converged && r.forward_residual < 1e-14
            @test sim.f == f_before
            ## 解析解: 壁は j = 1.5 と 9.5、Q = 4 Σ_j F/(2ν) y (H - y)
            Q = 4 * sum(F / 2ν * (j - 1.5) * (9.5 - j) for j in 2:9)
            @test r.value ≈ Q rtol = 1e-9
            @test r.viscosity ≈ -Q / ν rtol = 1e-7
            @test r.force[1] ≈ Q / F rtol = 1e-7
            @test abs(r.force[2]) < 1e-7 * Q / F
        end
    end

    @testset "定常随伴: 障害物まわりの流れ $(nameof(typeof(op)))" for op in (BGK(ν = 0.1), TRT(ν = 0.1))
        F = (5e-4, 0.0)
        steady(collision, force) = to_steady!(obstacle_channel(; collision, force)[1])
        sim, block = obstacle_channel(; collision = op, force = F)
        to_steady!(sim)
        for obj in (wall_force_objective(sim, block, 1), FlowRate(1), KineticEnergy())
            r = steady_adjoint(sim, obj; tol = 1e-12)
            @test r.converged
            @test r.value ≈ objective_value(sim, obj)
            ## 外力(流れ方向と横方向)
            c = gradient_check(x -> objective_value(steady(op, x), obj), collect(F), collect(r.force);
                               direction = [0.8, 0.6], steps = [1e-5, 1e-6])
            @test minimum(c.relative_error) < 1e-6
            ## 粘性
            c = gradient_check(x -> objective_value(steady(with_viscosity(op, x), F), obj), 0.1, r.viscosity;
                               steps = [1e-5, 1e-6])
            @test minimum(c.relative_error) < 1e-6
        end
    end

    @testset "対応していない計算" begin
        solid = (i, j) -> j == 1 || j == 8
        kwargs = (; collision = TRT(ν = 0.1), T = Float64, solid)
        obj = FlowRate(1)
        @test_throws ArgumentError adjoint_gradient(
            Simulation(D2Q9(), (8, 8); streaming = EsotericPull(), kwargs...), obj, 2)
        @test_throws ArgumentError adjoint_gradient(
            Simulation(D2Q9(), (8, 8); wall_velocity = (i, j) -> (0.01, 0.0), kwargs...), obj, 2)
        @test_throws ArgumentError steady_adjoint(
            Simulation(D2Q9(), (8, 8); collision = TRT(ν = 0.1), T = Float64,
                       solid = (i, j) -> j == 1 || j == 8 || i == 1,
                       velocity_bc = (i, j) -> i == 2 ? (0.01, 0.0) : nothing,
                       density_bc = (i, j) -> i == 8 ? 1.0 : nothing), obj)
        @test_throws ArgumentError adjoint_gradient(
            Simulation(D2Q9(), (8, 8); collision = TRT(ν = 0.1), T = Float64,
                       shape = HalfSpace((0.0, 1.3), (0.0, 1.0))), obj, 2)
        @test_throws ArgumentError adjoint_gradient(
            Simulation(D2Q9(), (8, 8); sponge = (i, j) -> i > 6 ? 2.0 : 1.0, kwargs...), obj, 2)
        sim = Simulation(D2Q9(), (8, 8); kwargs...)
        @test_throws ArgumentError adjoint_gradient(sim, obj, -1)
        @test_throws ArgumentError adjoint_gradient(sim, obj, 0; time = :mean)
        @test_throws ArgumentError adjoint_gradient(sim, obj, 2; time = :sum)
        @test_throws ArgumentError adjoint_gradient(sim, FlowRate(3), 2)
        @test_throws ArgumentError adjoint_gradient(sim, LinearObjective(zeros(8, 8, 5)), 2)
        @test_throws ArgumentError adjoint_gradient(sim, obj, 2; initial = zeros(8, 8, 5))
        @test_throws ArgumentError wall_force_objective(sim, trues(4, 4), 1)
        ## 手書きのVJPは BGK と TRT だけ
        reg = Simulation(D2Q9(), (8, 8); collision = Regularized(ν = 0.1), T = Float64, solid)
        @test_throws ArgumentError adjoint_gradient(reg, obj, 2; vjp = AnalyticVJP())
        @test default_vjp(reg.collision) === EnzymeVJP()
        HAS_ENZYME || @test_throws ArgumentError adjoint_gradient(reg, obj, 2)
    end

    @testset "Float32" begin
        sim, block = obstacle_channel(; collision = TRT(ν = 0.05), force = (3e-4, 0.0))
        sim32 = Simulation(D2Q9(), (16, 12); collision = TRT(ν = 0.05), T = Float32, force = (3e-4, 0.0),
                           solid = issolid(sim))
        r, r32 = adjoint_gradient(sim, FlowRate(1), 20), adjoint_gradient(sim32, FlowRate(1), 20)
        @test eltype(r32.initial) == Float32
        @test r32.value ≈ r.value rtol = 1e-4
        @test r32.viscosity ≈ r.viscosity rtol = 1e-3
        @test r32.force ≈ r.force rtol = 1e-4
    end

    if HAS_ENZYME
        @testset "局所VJP(Enzyme) $(nameof(typeof(lat))) $(nameof(typeof(op)))" for
            lat in (D2Q9(), D3Q19(), D3Q27()),
            op in (BGK(τ = 0.8), TRT(τ = 0.8, Λ = 0.1), Regularized(τ = 0.8), RecursiveRegularized(τ = 0.8))

            for seed in 1:2
                fl, F, λ = local_state(lat, seed)
                λin, gω, gF = collision_vjp(EnzymeVJP(), op, fl, lat, F, λ)
                dfl, dω, dF = fd_vjp(op, fl, lat, F, λ)
                @test close(λin, dfl; rtol = 1e-8)
                @test close(gω, dω; rtol = 1e-8)
                @test close(gF, dF; rtol = 1e-8)
                ## 手書きとは丸め誤差の範囲で一致する
                if op isa Union{BGK,TRT}
                    a = collision_vjp(AnalyticVJP(), op, fl, lat, F, λ)
                    @test close(λin, a[1]; rtol = 1e-13)
                    @test close(gω, a[2]; rtol = 1e-12)
                    @test close(gF, a[3]; rtol = 1e-13)
                end
            end
            ## 型が確定していて、アロケーションが無い
            fl, F, λ = local_state(lat, 1)
            @test (@inferred collision_vjp(EnzymeVJP(), op, fl, lat, F, λ)) isa Tuple
            vjp_allocated(EnzymeVJP(), op, fl, lat, F, λ)
            @test vjp_allocated(EnzymeVJP(), op, fl, lat, F, λ) == 0
        end

        ## 直積の格子でだけ使える演算子(緩和率は3つ)
        @testset "局所VJP(Enzyme) $(nameof(typeof(lat))) $(nameof(typeof(op)))" for
            lat in (D2Q9(), D3Q27()), op in (CentralMoment(τ = 0.8, ωb = 1.1, ωh = 0.9),
                                              Cumulant(τ = 0.8, ωb = 1.1, ωh = 0.9))

            @test length(relaxation_rates(op)) == 3
            fl, F, λ = local_state(lat, 1)
            λin, gω, gF = @inferred collision_vjp(EnzymeVJP(), op, fl, lat, F, λ)
            dfl, dω, dF = fd_vjp(op, fl, lat, F, λ)
            @test close(λin, dfl; rtol = 1e-8)
            @test close(gω, dω; rtol = 1e-8)
            @test close(gF, dF; rtol = 1e-8)
        end

        @testset "Enzyme の随伴sweep $(nameof(typeof(op)))" for
            op in (TRT(ν = 0.05), Regularized(ν = 0.05), RecursiveRegularized(ν = 0.05),
                   CentralMoment(ν = 0.05), Cumulant(ν = 0.05, ωb = 1.2, ωh = 0.9))

            sim, block = unsteady_case(op)
            r, errors = check_unsteady(sim, wall_force_objective(sim, block, 1), 30; time = :mean,
                                       vjp = EnzymeVJP())
            @test all(<(1e-6), errors)
            if op isa TRT
                a = adjoint_gradient(sim, wall_force_objective(sim, block, 1), 30; time = :mean)
                @test r.initial ≈ a.initial rtol = 1e-11
                @test collect(r.relaxation) ≈ collect(a.relaxation) rtol = 1e-10
                @test r.force ≈ a.force rtol = 1e-11
            end
        end

        @testset "Enzyme の定常随伴(Regularized)" begin
            op, F = Regularized(ν = 0.1), (5e-4, 0.0)
            steady(collision, force) = to_steady!(obstacle_channel(; collision, force)[1])
            sim, block = obstacle_channel(; collision = op, force = F)
            to_steady!(sim)
            obj = wall_force_objective(sim, block, 1)
            r = steady_adjoint(sim, obj; tol = 1e-12)
            @test r.converged
            c = gradient_check(x -> objective_value(steady(op, x), obj), collect(F), collect(r.force);
                               direction = [0.8, 0.6], steps = [1e-5, 1e-6])
            @test minimum(c.relative_error) < 1e-6
            c = gradient_check(x -> objective_value(steady(with_viscosity(op, x), F), obj), 0.1, r.viscosity;
                               steps = [1e-5, 1e-6])
            @test minimum(c.relative_error) < 1e-6
        end
    elseif get(ENV, "CI", "false") == "true"
        @test HAS_ENZYME
    else
        @info "Enzyme を読み込めないので、EnzymeVJP のテストを飛ばします"
    end
end
