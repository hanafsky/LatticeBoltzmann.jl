# トポロジー最適化の部品(issue #49、#50): 密度フィルタ、射影、補間、MMA、最適化のループ。
using LatticeBoltzmann, Test

# 再現できる擬似乱数([-1, 1] の一様)。
trand(seed, dims...) =
    reshape([2 * mod(sin(seed + 12.9898 * k) * 43758.5453, 1) - 1 for k in 1:prod(dims)], dims)

# 設計領域 n×n の箱。左の壁から放物型の速度で入り、下の壁から出る(pipe bend の小さい版)。
function small_bend(n; ν = 0.1, U = 0.02, αmax = 0.5, q = 0.1, radius = 1.6, β = 2.0)
    lo, hi = 3 + round(Int, 0.6n), 2 + round(Int, 0.9n)
    inlet(i, j) = i == 2 && lo <= j <= hi
    outlet(i, j) = j == 2 && lo <= i <= hi
    interior(i, j) = 3 <= i <= n + 2 && 3 <= j <= n + 2
    profile(j) = (t = (j - lo + 0.5) / (hi - lo + 1); 4 * U * t * (1 - t))
    sim = Simulation(D2Q9(), (n + 3, n + 3); collision = TRT(; ν), T = Float64, brinkman = 0,
                     solid = (i, j) -> !(interior(i, j) || inlet(i, j) || outlet(i, j)),
                     velocity_bc = (i, j) -> inlet(i, j) ? (profile(j), 0.0) : nothing,
                     density_bc = (i, j) -> outlet(i, j) ? 1.0 : nothing)
    design = TopologyDesign(sim; radius, αmax, q, β, fluid = (i, j) -> i == 3 && lo <= j <= hi)
    objective = pressure_objective(sim, (i, j) -> i == 3 && lo <= j <= hi)
    return sim, design, objective
end

@testset "トポロジー最適化" begin
    @testset "射影と補間" begin
        for β in (0.5, 2.0, 16.0), η in (0.3, 0.5, 0.7)
            @test heaviside_projection(0.0, β, η) ≈ 0 atol = 1e-14
            @test heaviside_projection(1.0, β, η) ≈ 1
            xs = 0:0.05:1
            @test issorted(heaviside_projection.(xs, β, η))
            for x in (0.1, 0.45, 0.8)
                c = gradient_check(v -> heaviside_projection(v, β, η), x, heaviside_projection_derivative(x, β, η))
                ## β が大きいと、しきい値から離れた点の導関数は小さく、差分の丸め誤差が目立つ
                @test minimum(c.relative_error) < (β > 10 ? 1e-5 : 1e-8)
            end
        end
        ## β が大きいと階段に近づき、β → 0 では恒等写像
        @test heaviside_projection(0.4, 200.0, 0.5) < 1e-8 && heaviside_projection(0.6, 200.0, 0.5) > 1 - 1e-8
        @test heaviside_projection(0.37, 1e-4) ≈ 0.37 rtol = 1e-6
        @test heaviside_projection(0.37, 0.0) == 0.37 && heaviside_projection_derivative(0.37, 0.0) == 1
        ## 補間: γ = 1 で 0、γ = 0 で αmax、単調に減り、下に凸
        for q in (0.01, 0.1, 1.0)
            @test brinkman_interpolation(1.0, 1.5, q) == 0 && brinkman_interpolation(0.0, 1.5, q) ≈ 1.5
            α = brinkman_interpolation.(0:0.1:1, 1.5, q)
            @test issorted(α; rev = true) && all(>(0), diff(diff(α)))
            c = gradient_check(v -> brinkman_interpolation(v, 1.5, q), 0.3, brinkman_interpolation_derivative(0.3, 1.5, q))
            @test minimum(c.relative_error) < 1e-8
        end
        @test brinkman_interpolation(0.5, 1.0, 0.01) < brinkman_interpolation(0.5, 1.0, 0.1) < 0.5
    end

    @testset "密度フィルタ $(length(dims))次元 periodic = $periodic" for dims in ((14, 11), (7, 6, 5)),
        periodic in (false, true)

        active = trues(dims)
        active[1, ntuple(_ -> :, length(dims) - 1)...] .= false
        active[ntuple(_ -> 4, length(dims))...] = false
        for R in (1.5, 2.7)
            filter = DensityFilter(active, R; periodic)
            x, y = trand(1, dims...), trand(2, dims...)
            Ax, Aty = filter_density(filter, x), filter_density_transpose(filter, y)
            ## 転置の内積テスト(設計領域の外の節点も含めて成り立つ)
            @test sum(Ax .* y) ≈ sum(x .* Aty) rtol = 1e-12
            ## 設計領域の外はそのまま
            @test Ax[.!active] == x[.!active] && Aty[.!active] == y[.!active]
            ## 加重平均なので、一定値を保ち、値の範囲を広げない
            @test filter_density(filter, fill(0.3, dims)) ≈ fill(0.3, dims)
            @test all(minimum(x) - 1e-12 .<= Ax[active] .<= maximum(x) + 1e-12)
            ## 1点だけの入力は、円錐の重みで広がる
            I0 = CartesianIndex(ntuple(_ -> 3, length(dims)))
            e = zeros(dims)
            e[I0] = 1
            Ae = filter_density(filter, e)
            I1 = I0 + CartesianIndex(ntuple(d -> d == 2 ? 1 : 0, length(dims)))
            @test Ae[I1] ≈ (R - 1) / filter.normalization[I1]
            @test Ae[I0 + CartesianIndex(ntuple(d -> d == 2 ? 3 : 0, length(dims)))] == 0
        end
        ## 半径が1以下なら、自分自身だけの平均(恒等写像)
        x = trand(3, dims...)
        @test filter_density(DensityFilter(active, 1.0; periodic), x) ≈ x
        @test_throws ArgumentError DensityFilter(active, 0.0)
        @test_throws ArgumentError filter_density(DensityFilter(active, 1.5), zeros(ntuple(_ -> 3, length(dims))))
        @test_throws ArgumentError filter_density_transpose(DensityFilter(active, 1.5), zeros(ntuple(_ -> 3, length(dims))))
    end

    @testset "密度フィルタ: 周期の折り返し" begin
        e = zeros(8, 6)
        e[1, 3] = 1
        @test filter_density(DensityFilter(trues(8, 6), 1.5), e)[8, 3] == 0
        @test filter_density(DensityFilter(trues(8, 6), 1.5; periodic = true), e)[8, 3] > 0
        @test filter_density(DensityFilter(trues(8, 6), 1.5; periodic = (false, true)), e)[8, 3] == 0
    end

    @testset "設計変数から逆透過率まで" begin
        dims = (16, 12)
        active = trues(dims)
        active[:, 1] .= false
        fluid, solid = (i, j) -> i <= 2, (i, j) -> i == 9 && j > 6
        design = TopologyDesign(active; radius = 2.2, αmax = 1.2, q = 0.1, β = 3.0, η = 0.45, fluid, solid)
        @test size(design) == dims && occursin("TopologyDesign", sprint(show, design))
        γ = 0.5 .+ 0.45 .* trand(5, dims...)
        x, α = physical_density(design, γ), inverse_permeability(design, γ)
        @test all(0 .<= x[active] .<= 1) && all(0 .<= α .<= 1.2)
        ## 固定した節点と設計領域の外
        @test all(==(1), x[1:2, 2:end]) && all(iszero, α[1:2, 2:end])
        @test all(iszero, x[9, 7:end]) && all(≈(1.2), α[9, 7:end])
        @test all(iszero, α[:, 1]) && x[:, 1] == γ[:, 1]
        ## 固定した節点は、まわりの節点のフィルタ後の値に効く
        @test filtered_density(design, zeros(dims))[3, 5] > 0
        @test filtered_density(TopologyDesign(active; radius = 2.2, αmax = 1.2), zeros(dims))[3, 5] == 0
        ## 感度の連鎖: L(γ) = Σ c α(γ)
        c = trand(6, dims...)
        g = design_gradient(design, γ, c)
        check = gradient_check(v -> sum(c .* inverse_permeability(design, v)), γ, g; steps = 10.0 .^ (-2:-1:-6))
        @test minimum(check.relative_error) < 1e-8
        free = active .& .![fluid(i, j) || solid(i, j) for i in 1:16, j in 1:12]
        @test all(iszero, g[.!free]) && all(!iszero, g[free])
        ## 体積率
        @test volume_fraction(design, γ) ≈ sum(x[active]) / count(active)
        @test 0 < volume_fraction(design, zeros(dims)) < volume_fraction(design, ones(dims)) < 1
        gV = volume_gradient(design, γ)
        check = gradient_check(v -> volume_fraction(design, v), γ, gV; steps = 10.0 .^ (-2:-1:-6))
        @test minimum(check.relative_error) < 1e-8
        @test all(iszero, gV[.!free]) && all(>(0), gV[free])
        ## 射影を鋭くすると、中間の値が減る
        gray(v) = sum(t -> t * (1 - t), v)
        before = gray(physical_density(design, γ)[free])
        design.β = 12.0
        @test gray(physical_density(design, γ)[free]) < before
        check = gradient_check(v -> sum(c .* inverse_permeability(design, v)), γ, design_gradient(design, γ, c);
                               steps = 10.0 .^ (-2:-1:-7))
        @test minimum(check.relative_error) < 1e-7
        ## 検査
        @test_throws ArgumentError TopologyDesign(active; radius = 2.0, αmax = 2.0)
        @test_throws ArgumentError TopologyDesign(active; radius = 2.0, αmax = 1.0, q = 0.0)
        @test_throws ArgumentError TopologyDesign(active; radius = 2.0, αmax = 1.0, q = Inf)
        @test_throws ArgumentError TopologyDesign(active; radius = 2.0, αmax = 1.0, β = Inf)
        @test_throws ArgumentError TopologyDesign(falses(4, 4); radius = 2.0, αmax = 1.0)
        @test_throws ArgumentError TopologyDesign(active; radius = 2.0, αmax = 1.0, η = 1.0)
        @test_throws ArgumentError TopologyDesign(active; radius = 2.0, αmax = 1.0, fluid = fluid, solid = (i, j) -> i == 2)
        @test_throws ArgumentError TopologyDesign(active; radius = 2.0, αmax = 1.0, fluid = trues(3, 3))
        @test_throws ArgumentError design_gradient(design, γ, zeros(3, 3))
        @test_throws ArgumentError physical_density(design, zeros(3, 3))
    end

    @testset "MMA" begin
        ## min Σ (x - t)² 、制約 mean(x) ≤ v、0 ≤ x ≤ 1。解は x = clamp(t - μ, 0, 1)
        n = 30
        t = 0.5 .+ 0.6 .* vec(trand(8, n))
        solution(μ) = clamp.(t .- μ, 0, 1)
        function exact(v)
            sum(solution(0.0)) / n <= v && return solution(0.0)
            lo, hi = 0.0, 2.0
            for _ in 1:100
                mid = (lo + hi) / 2
                sum(solution(mid)) / n > v ? (lo = mid) : (hi = mid)
            end
            return solution(hi)
        end
        for v in (0.3, 0.9)
            x = fill(0.5, n)
            opt = MMA(n)
            λ = 0.0
            for _ in 1:80
                λ = mma_update!(opt, x, 2 .* (x .- t), sum(x) / n - v, fill(1 / n, n))
                @test all(0 .<= x .<= 1)
            end
            ## 制約が効かない内点の最小値には、漸近線の最小幅(範囲の 1%)の精度でしか近づかない
            ## (近似が単調なので、変数は毎回、動ける範囲の端まで動く)
            @test maximum(abs, x .- exact(v)) < (v == 0.3 ? 1e-8 : 1.5e-2)
            @test sum(x) / n <= v + 1e-6
            ## 制約が効いていなければ双対変数は 0
            @test (λ > 0) == (v == 0.3)
            @test opt.iteration == 80
        end
        ## 1回の更新で動くのは move まで。勾配がゼロの変数は動かない
        x = fill(0.5, 4)
        mma_update!(MMA(4; move = 0.1), x, [1.0, -1.0, 0.0, 5.0], -1.0, zeros(4))
        @test x ≈ [0.4, 0.6, 0.5, 0.4]
        ## 配列の形はそのまま使える
        X = fill(0.5, 3, 2)
        mma_update!(MMA(6), X, ones(3, 2), -1.0, zeros(3, 2))
        @test size(X) == (3, 2) && all(<(0.5), X)
        ## 制約を満たしていない点からは、制約の勾配に沿って戻る
        x = fill(0.8, 5)
        mma_update!(MMA(5), x, zeros(5), 0.3, fill(0.2, 5))
        @test all(<(0.8), x)
        ## 制約の勾配がゼロなら、制約を破っていても目的関数だけで動く(Inf や NaN を出さない)
        x = [0.5]
        @test mma_update!(MMA(1), x, [1.0], 1.0, [0.0]) == 0 && x[1] ≈ 0.3
        ## 動ける範囲で制約を満たせないときは、制約の近似がいちばん小さくなる点へ動く
        x = fill(0.9, 4)
        λ = mma_update!(MMA(4; move = 0.1), x, fill(-1.0, 4), 0.5, fill(0.25, 4))
        @test isfinite(λ)
        @test x ≈ fill(0.8, 4) rtol = 1e-6
        ## 制約の勾配が負の変数は、制約を破っていれば増える向きに動く
        x = fill(0.5, 3)
        mma_update!(MMA(3), x, zeros(3), 0.1, [-1.0, 1.0, 0.0])
        @test x[1] > 0.5 > x[2] && x[3] == 0.5
        @test_throws ArgumentError mma_update!(MMA(2), zeros(2), [NaN, 0.0], 0.0, zeros(2))
        @test_throws ArgumentError mma_update!(MMA(2), zeros(2), zeros(2), Inf, zeros(2))
        @test_throws ArgumentError MMA(0)
        @test_throws ArgumentError MMA(3; move = 0.0)
        @test_throws ArgumentError mma_update!(MMA(3), zeros(4), zeros(4), 0.0, zeros(4))
        @test_throws ArgumentError mma_update!(MMA(3), zeros(3), zeros(3), 0.0, zeros(3); lower = 1, upper = 0)
    end

    @testset "steady_state!" begin
        ν, F = 0.1, 1e-5
        sim = Simulation(D2Q9(), (4, 10); collision = TRT(; ν), T = Float64, force = (F, 0.0),
                         solid = (i, j) -> j == 1 || j == 10)
        short = steady_state!(sim; tol = 1e-12, maxsteps = 130, check = 50)
        @test !short.converged && short.steps == 130 && sim.nsteps == 130
        s = steady_state!(sim; tol = 1e-12)
        @test s.converged && s.residual <= 1e-12 && s.steps % 100 == 0
        @test velocity(sim)[2, 5, 1] ≈ F / 2ν * 3.5 * 4.5 rtol = 1e-8
        @test_throws ArgumentError steady_state!(Simulation(D2Q9(), (4, 4); collision = BGK(ν = 0.1),
                                                            streaming = EsotericPull()))
        @test_throws ArgumentError steady_state!(sim; check = 0)
    end

    @testset "設計変数から目的関数までの勾配" begin
        n = 14
        sim, design, obj = small_bend(n)
        γ = [0.5 + 0.3 * sin(0.5 * i) * cos(0.4 * j) for i in 1:n+3, j in 1:n+3]
        d = trand(9, size(γ)...)
        d ./= sqrt(sum(abs2, d))
        ## 非定常: 流れが発達する途中の 60 ステップ
        set_inverse_permeability!(sim, inverse_permeability(design, γ))
        step!(sim, 40)
        r = adjoint_gradient(sim, obj, 60)
        g = design_gradient(design, γ, r.brinkman_field)
        c = gradient_check(x -> forward_objective(sim, obj, 60; brinkman = inverse_permeability(design, x)), γ, g;
                           direction = d, steps = 10.0 .^ (-1:-1:-5))
        @test minimum(c.relative_error) < 1e-6
        @test any(!iszero, g)
        ## 定常: 圧力損失
        function steady_value(x)
            s, des, o = small_bend(n)
            set_inverse_permeability!(s, inverse_permeability(des, x))
            @test steady_state!(s; tol = 1e-14, check = 50).converged
            return objective_value(s, o)
        end
        @test steady_state!(sim; tol = 1e-14, check = 50).converged
        r = steady_adjoint(sim, obj; tol = 1e-12)
        @test r.converged
        g = design_gradient(design, γ, r.brinkman_field)
        c = gradient_check(steady_value, γ, g; direction = d, steps = [1e-1, 1e-2, 1e-3])
        @test minimum(c.relative_error) < 1e-6
        ## 流体を増やすと圧力損失は減る
        @test sum(g) < 0
    end

    @testset "最適化のループ" begin
        n = 16
        sim, design, obj = small_bend(n)
        γ = fill(0.4, n + 3, n + 3)
        calls = Int[]
        history = topology_optimize!(γ, sim, obj, design; volume = 0.4, iterations = 25,
                                     steady = (; tol = 1e-8, maxsteps = 3000),
                                     adjoint = (; tol = 1e-6, maxiter = 3000),
                                     callback = (k, s) -> (push!(calls, k); s.value > 0 && s.change >= 0 ? nothing : true))
        @test calls == 1:25
        @test length(history.value) == length(history.volume) == length(history.change) == 25
        @test length(history.converged) == 25 && history.converged[end]
        ## 終わったとき、sim の逆透過率は最後の設計のもの
        @test inverse_permeability(sim) == inverse_permeability(design, γ)
        @test all(0 .<= γ .<= 1)
        ## 圧力損失が減り、体積率の制約を満たす
        @test history.value[end] < 0.6 * history.value[1]
        @test volume_fraction(design, γ) <= 0.4 + 1e-3
        ## 流入と流出の近くに流体が集まり、反対側の角は固体になる
        x = physical_density(design, γ)
        @test x[4, n - 1] > 0.9 && x[n - 2, 4] > 0.9 && x[n + 1, n + 1] < 0.1
        ## callback が true を返すと打ち切る
        stopped = topology_optimize!(fill(0.4, n + 3, n + 3), sim, obj, design; volume = 0.4, iterations = 10,
                                     callback = (k, s) -> k == 3)
        @test length(stopped.value) == 3
        ## 反復の上限に届いて収束しなかった反復は、履歴に残る
        loose = topology_optimize!(fill(0.4, n + 3, n + 3), small_bend(n)[1], obj, design; volume = 0.4, iterations = 2,
                                   steady = (; tol = 1e-12, maxsteps = 100), adjoint = (; tol = 1e-12, maxiter = 100))
        @test loose.converged == [false, false]
        @test_throws ArgumentError topology_optimize!(zeros(3, 3), sim, obj, design; volume = 0.4)
    end
end
