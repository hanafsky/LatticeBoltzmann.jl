# スポンジ層(節点ごとの粘性)と、緩和時間が 1/2 に近い開境界の流路。
using LatticeBoltzmann, Test
using LatticeBoltzmann: scale_viscosity, local_collision, with_precision, LocalViscosity,
                        open_boundary_limits, AbstractCollision

const Warn = Base.CoreLogging.Warn

# 限界も `viscosity` も定義していない衝突演算子
struct NoViscosityCollision <: AbstractCollision end

# `scale_viscosity` を持たない衝突演算子
struct NoSpongeCollision <: AbstractCollision end
LatticeBoltzmann.with_precision(::Type, op::NoSpongeCollision) = op
LatticeBoltzmann.viscosity(::NoSpongeCollision) = 0.1

@testset "スポンジ層" begin
    operators(ν) = (BGK(; ν), TRT(; ν), TRT(; ν, Λ = 1 / 12), Regularized(; ν), RecursiveRegularized(; ν))

    @testset "scale_viscosity $(nameof(typeof(op))) $T" for op in operators(0.02), T in (Float32, Float64)
        opT = with_precision(T, op)
        ## 倍率1では元の演算子そのもの
        @test scale_viscosity(opT, one(T)) === opT
        for s in (T(0.5), T(3), T(40))
            scaled = scale_viscosity(opT, s)
            @test typeof(scaled) === typeof(opT)
            @test isbits(scaled)
            @test viscosity(scaled) ≈ s * viscosity(opT) rtol = (T == Float32 ? 2f-5 : 1e-12)
        end
    end

    @testset "TRT は magic parameter を保つ" begin
        Λ(op) = (1 / op.ωp - 1 / 2) * (1 / op.ωm - 1 / 2)
        for Λ0 in (3 / 16, 1 / 12), s in (0.5, 4.0, 30.0)
            op = TRT(ν = 0.01, Λ = Λ0)
            @test Λ(scale_viscosity(op, s)) ≈ Λ0 rtol = 1e-12
        end
    end

    @testset "sponge_layer" begin
        sp = sponge_layer(100, 20, 5)
        @test sp(1, 7) == 1
        @test sp(80, 7) == 1
        @test sp(100, 7) == 5
        @test sp(90, 7) ≈ 1 + 4 * 0.25
        @test issorted([sp(i, 1) for i in 1:100])
        ## 軸と曲線の次数
        @test sponge_layer(50, 10, 3; axis = 2, power = 1)(4, 45) ≈ 2
        @test_throws ArgumentError sponge_layer(50, 0, 3)
        @test_throws ArgumentError sponge_layer(50, 10, 0)
        @test_throws ArgumentError sponge_layer(50, 10, 3; power = 0)
    end

    @testset "指定の検査" begin
        make(; kwargs...) = Simulation(D2Q9(), (8, 6); collision = BGK(ν = 0.1), kwargs...)
        ## 倍率がすべて1なら、ふつうの計算と同じ型になる
        @test make().collision isa BGK{Float32}
        @test make(sponge = (i, j) -> 1).collision isa BGK{Float32}
        @test make(sponge = (i, j) -> nothing).collision isa BGK{Float32}
        @test make(sponge = ones(8, 6)).collision isa BGK{Float32}
        sim = make(sponge = (i, j) -> i > 6 ? 2 : nothing)
        @test sim.collision isa LocalViscosity{BGK{Float32},Matrix{Float32}}
        @test viscosity(sim.collision) ≈ 0.1f0
        @test local_collision(sim.collision, CartesianIndex(1, 1)) === BGK{Float32}(sim.collision.op.ω)
        @test viscosity(local_collision(sim.collision, CartesianIndex(7, 1))) ≈ 0.2f0
        @test occursin("BGK + sponge", sprint(show, sim))
        @test_throws ArgumentError make(sponge = ones(8, 5))
        @test_throws ArgumentError make(sponge = (i, j) -> i == 3 ? 0 : 1)
        @test_throws ArgumentError make(sponge = (i, j) -> i == 3 ? -2 : 1)
        @test_throws ArgumentError make(sponge = (i, j) -> i == 3 ? Inf : 1)
        ## `scale_viscosity` を持たない演算子では使えない
        @test_throws ArgumentError Simulation(D2Q9(), (8, 6); collision = NoSpongeCollision(), sponge = 2)
    end

    @testset "一様な倍率は粘性を変えたのと同じ $(nameof(typeof(lat))) $(nameof(typeof(op))) $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q19()), op in operators(0.03), streaming in (TwoGrid(), EsotericPull())

        D = spacedim(lat)
        dims = (ntuple(_ -> 4, D - 1)..., 12)
        common = (; T = Float64, streaming, solid = (I...) -> I[end] == 1 || I[end] == 12,
                  force = ntuple(d -> d == 1 ? 1e-5 : 0, D),
                  velocity = (I...) -> ntuple(d -> d == 1 ? 1e-3 * I[end] : 0.0, D))
        scaled(ν) = op isa TRT ? TRT(; ν, Λ = (1 / op.ωp - 0.5) * (1 / op.ωm - 0.5)) : typeof(op).name.wrapper(; ν)
        a = Simulation(lat, dims; collision = op, sponge = 2.5, common...)
        b = Simulation(lat, dims; collision = scaled(2.5 * 0.03), common...)
        @test a.collision isa LocalViscosity
        ## 初期の分布(非平衡部分)も同じ
        @test Array(a.f) ≈ Array(b.f) rtol = 1e-12
        for n in (40, 41)
            step!(a, n)
            step!(b, n)
            @test velocity(a) ≈ velocity(b) rtol = 1e-10
            @test density(a) ≈ density(b) rtol = 1e-12
        end
    end

    ## CentralMoment と Cumulant(D2Q9 と D3Q27 だけで使える)。せん断の緩和率だけが変わる
    @testset "CentralMoment / Cumulant $(Op) $T" for Op in (CentralMoment, Cumulant), T in (Float32, Float64)
        opT = with_precision(T, Op(ν = 0.02, ωb = 0.9, ωh = 1.2))
        @test scale_viscosity(opT, one(T)) === opT
        for s in (T(0.5), T(3), T(40))
            scaled = scale_viscosity(opT, s)
            @test typeof(scaled) === typeof(opT)
            @test isbits(scaled)
            @test viscosity(scaled) ≈ s * viscosity(opT) rtol = (T == Float32 ? 2f-5 : 1e-12)
            @test scaled.ωb === opT.ωb
            @test scaled.ωh === opT.ωh
        end
        ## 安定限界は測っていないので、警告は出さない
        @test open_boundary_limits(opT) == (inflow = Inf, outflow = Inf)
    end

    @testset "CentralMoment / Cumulant: 一様な倍率 $(nameof(typeof(lat))) $(Op) $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q27()), Op in (CentralMoment, Cumulant), streaming in (TwoGrid(), EsotericPull())

        D = spacedim(lat)
        dims = (ntuple(_ -> 4, D - 1)..., 12)
        common = (; T = Float64, streaming, solid = (I...) -> I[end] == 1 || I[end] == 12,
                  force = ntuple(d -> d == 1 ? 1e-5 : 0, D),
                  velocity = (I...) -> ntuple(d -> d == 1 ? 1e-3 * I[end] : 0.0, D))
        make(ν; kwargs...) = Simulation(lat, dims; collision = Op(; ν, ωb = 0.9, ωh = 1.2), common..., kwargs...)
        a, b = make(0.03; sponge = 2.5), make(2.5 * 0.03)
        @test a.collision isa LocalViscosity
        @test Array(a.f) ≈ Array(b.f) rtol = 1e-12
        ## 倍率1なら、スポンジを指定しない計算と同じ演算子で、結果も1ビットも変わらない
        c, d = make(0.03; sponge = (I...) -> 1), make(0.03)
        @test c.collision === d.collision
        for n in (40, 41)
            foreach(sim -> step!(sim, n), (a, b, c, d))
            @test velocity(a) ≈ velocity(b) rtol = 1e-10
            @test density(a) ≈ density(b) rtol = 1e-12
            @test velocity(c) == velocity(d)
            @test density(c) == density(d)
        end
    end

    ## 壁の扱いごとにカーネルが違うので、動く壁と補間bounce-backの経路も通す
    @testset "一様な倍率: 動く壁 $(nameof(typeof(streaming)))" for streaming in (TwoGrid(), EsotericPull())
        common = (; T = Float64, streaming, solid = (i, j) -> j == 1 || j == 12,
                  wall_velocity = (i, j) -> j == 12 ? (0.03, 0.0) : (0.0, 0.0))
        a = step!(Simulation(D2Q9(), (4, 12); collision = TRT(ν = 0.02), sponge = 3, common...), 201)
        b = step!(Simulation(D2Q9(), (4, 12); collision = TRT(ν = 0.06), common...), 201)
        @test a.moving_walls
        @test velocity(a) ≈ velocity(b) rtol = 1e-10
    end

    @testset "一様な倍率: 補間bounce-back" begin
        common = (; T = Float64, shape = LatticeBoltzmann.Sphere((8.3, 8.6), 3.2), force = (1e-5, 0.0))
        a = step!(Simulation(D2Q9(), (16, 16); collision = BGK(ν = 0.02), sponge = 3, common...), 201)
        b = step!(Simulation(D2Q9(), (16, 16); collision = BGK(ν = 0.06), common...), 201)
        @test !isempty(a.qw)
        @test velocity(a) ≈ velocity(b) rtol = 1e-10
        @test collect(wall_force(a, issolid(a))) ≈ collect(wall_force(b, issolid(b))) rtol = 1e-10
    end

    ## 粘性が流路の半分で変わるPoiseuille流れ。応力と速度が境目で連続な解析解と比べる
    @testset "粘性の違う2層のPoiseuille流れ $(nameof(typeof(op))) $(nameof(typeof(streaming)))" for
        op in (BGK(ν = 0.05), TRT(ν = 0.05), Regularized(ν = 0.05)), streaming in (TwoGrid(), EsotericPull())

        ny, g, ν1, ratio = 34, 1e-6, 0.05, 3
        H, h, ν2 = ny - 2, (ny - 2) / 2, ratio * ν1
        sim = Simulation(D2Q9(), (4, ny); collision = op, T = Float64, streaming, force = (g, 0),
                         solid = (i, j) -> j == 1 || j == ny, sponge = (i, j) -> j > ny ÷ 2 ? ratio : 1)
        step!(sim, 40_000)
        a = h * (1 / ν1 + 3 / ν2) / (1 / ν1 + 1 / ν2)
        exact(y) = y < h ? g / 2ν1 * (-y^2 + a * y) : g / 2ν2 * (-(y^2 - H^2) + a * (y - H))
        u = velocity(sim)[2, 2:ny-1, 1]
        ref = exact.((2:ny-1) .- 1.5)
        @test maximum(abs, u .- ref) / maximum(ref) < 1e-2
        ## 一様な粘性の放物線とは明らかに違う(粘性の差が効いている)
        @test maximum(abs, u .- g / 2ν1 .* ((2:ny-1) .- 1.5) .* (H .- ((2:ny-1) .- 1.5))) / maximum(ref) > 0.3
    end

    ## 緩和時間が 1/2 に近い開境界の流路(issue #63)。速度流入と密度流出、τ ≈ 0.512、|u|/ν = 15。
    ## スポンジ層が無いと、BGK・Regularized系は流出側、TRT(Λ = 3/16)は流入側のモードが成長して発散する。
    function channel(; collision, sponge = nothing, nx = 81, H = 41, umax = 0.06, kwargs...)
        ny = H + 2
        ν = viscosity(collision)
        wall(i, j) = j == 1 || j == ny
        profile(i, j) = (4umax * (j - 1.5) * (H - (j - 1.5)) / H^2, 0.0)
        density(i, j) = 1 + 3 * 8ν * umax / H^2 * (nx - i)
        sim = Simulation(D2Q9(), (nx, ny); collision, T = Float64, solid = wall, sponge,
                         velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? profile(i, j) : nothing,
                         density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing,
                         velocity = profile, density, kwargs...)
        exact = [wall(i, j) ? 0.0 : profile(i, j)[1] for i in 1:nx, j in 1:ny]
        return sim, exact
    end
    ν = 0.004
    outlet = sponge_layer(81, 16, 5)
    ## 流入側にも短い層を置く(TRT の Λ = 3/16 用)
    both_ends(i, j) = max(outlet(i, j), 1 + 2 * clamp((9 - i) / 8, 0, 1)^2)

    @testset "低 τ の開境界流路 $name $(nameof(typeof(streaming)))" for
        (name, collision, sponge) in (("BGK", BGK(; ν), outlet), ("Regularized", Regularized(; ν), outlet),
                                      ("RecursiveRegularized", RecursiveRegularized(; ν), outlet),
                                      ("TRT Λ = 1/100", TRT(; ν, Λ = 1 / 100), outlet),
                                      ("CentralMoment", CentralMoment(; ν), outlet),
                                      ("Cumulant", Cumulant(; ν), outlet),
                                      ("TRT Λ = 3/16", TRT(; ν), both_ends)),
        streaming in (TwoGrid(), EsotericPull())

        ## 警告は出ない
        sim, exact = @test_logs min_level = Warn channel(; collision, sponge, streaming)
        step!(sim, 12_000)
        u = velocity(sim)
        @test all(isfinite, u)
        ## 層の外では放物線のまま
        @test maximum(abs, u[10:60, :, 1] .- exact[10:60, :]) / 0.06 < 2e-2
        @test maximum(abs, u[10:60, :, 2]) / 0.06 < 2e-2
    end

    @testset "層が無いと境界のモードが育つ(警告が出る)" begin
        ## 発散する時刻は丸め誤差に左右されるので、放物線からのずれが層のある計算(2% 未満)より
        ## ずっと大きい(か、非有限になっている)ことだけを見る
        grown(sim, exact) = !(maximum(abs, velocity(sim)[:, :, 1] .- exact) / 0.06 < 0.2)
        sim, exact = @test_logs (:warn, r"density_bc") channel(; collision = Regularized(; ν))
        @test grown(step!(sim, 3000), exact)
        sim, exact = @test_logs (:warn, r"velocity_bc") channel(; collision = TRT(; ν), sponge = outlet)
        @test grown(step!(sim, 6000), exact)
        ## 格子Reynolds数が小さければ警告は出ない
        @test_logs min_level = Warn channel(; collision = BGK(ν = 0.02))
        @test_logs min_level = Warn channel(; collision = TRT(ν = 0.008))
    end

    @testset "安定限界の目安" begin
        @test open_boundary_limits(BGK(ν = 0.01)) == (inflow = Inf, outflow = 7.0)
        @test open_boundary_limits(Regularized(ν = 0.01)).outflow == 5.0
        @test open_boundary_limits(RecursiveRegularized(ν = 0.01)).outflow == 6.0
        ## TRT: 測定で成長しなかった U/ν より上、成長が始まった U/ν より下(scripts/14)
        trt = open_boundary_limits(TRT(ν = 0.01))
        @test 8 < trt.inflow < 10
        @test trt.outflow == 18.0
        @test 10 < open_boundary_limits(TRT(ν = 0.01, Λ = 1 / 12)).inflow < 14
        @test 10 < open_boundary_limits(TRT(ν = 0.01, Λ = 1 / 24)).inflow <= 14
        @test open_boundary_limits(TRT(ν = 0.01, Λ = 1 / 12)).outflow == 7.0
        ## 限界を設けていない演算子は調べない(`viscosity` が無くても構築できる)
        @test open_boundary_limits(NoViscosityCollision()) == (inflow = Inf, outflow = Inf)
    end

    @testset "警告の条件" begin
        strip(; kwargs...) = Simulation(D2Q9(), (16, 4); T = Float64, velocity = (i, j) -> (0.06, 0.0),
                                        velocity_bc = (i, j) -> i == 1 || i == 16 ? (0.06, 0.0) : nothing,
                                        kwargs...)
        ## 速度境界から流れが出ていく側は数えない: 流入側だけ粘性を上げれば警告は出ない
        @test_logs min_level = Warn strip(collision = TRT(ν = 0.004), sponge = (i, j) -> i == 1 ? 3 : 1)
        @test_logs (:warn, r"velocity_bc") strip(collision = TRT(ν = 0.004), sponge = (i, j) -> i == 16 ? 3 : 1)
        @test_logs (:warn, r"velocity_bc") strip(collision = TRT(ν = 0.004))
        @test_logs min_level = Warn strip(collision = BGK(ν = 0.004))
    end
end
