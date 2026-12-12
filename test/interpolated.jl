# 補間bounce-back(線形Bouzidi)と、物体にかかる力(momentum exchange法)。
using LatticeBoltzmann, Test
using LatticeBoltzmann: pull_interpolated, SVector

@testset "補間bounce-backと力" begin
    ## 壁面が y = a と y = b にある流路。壁は格子の節点の中間にない
    function offset_channel(n; a, b, interpolated, ν = 0.1, umax = 0.02, kwargs...)
        H = b - a
        g = 8ν * umax / H^2
        shape = HalfSpace((0.0, a), (0.0, 1.0)) ∪ HalfSpace((0.0, b), (0.0, -1.0))
        sim = Simulation(D2Q9(), (4, n); collision = TRT(ν = ν), T = Float64, force = (g, 0.0),
                         shape, interpolated, kwargs...)
        step!(sim, round(Int, 6 * H^2 / ν))
        u = velocity(sim)
        fluid = .!issolid(sim)
        exact = [g / 2ν * (j - 0.5 - a) * (b - (j - 0.5)) for j in 1:n]
        return maximum(abs(u[2, j, 1] - exact[j]) for j in 1:n if fluid[2, j]) / umax
    end

    @testset "格子に沿わない位置の壁" begin
        ## 壁面と節点の位置関係を変えずに、流路の幅だけを2倍にする
        e_half = offset_channel(11; a = 1.3, b = 9.3, interpolated = false)
        e8 = offset_channel(11; a = 1.3, b = 9.3, interpolated = true)
        e16 = offset_channel(19; a = 1.3, b = 17.3, interpolated = true)
        ## halfwayは壁の位置を最大で半格子まちがえる。補間はそれよりずっと正確で、2次で収束する
        @test e_half > 2e-2
        @test e8 < e_half / 5
        @test 3 < e8 / e16 < 5.5
    end

    @testset "補間の式" begin
        ## 節点1つ分の関数を直接調べる。x方向に並んだ 固体(1) - 流体(2) - 流体(3) - 固体(4)
        lat = D2Q9()
        c = velocities(lat)
        q = findfirst(==(SVector(1, 0)), c)      # 入ってくる方向(+x)。上流は左の固体
        o = opposite(q)
        flags = zeros(UInt8, 4, 3)
        flags[1, :] .= 0x01
        flags[4, :] .= 0x01
        f = rand(4, 3, 9)
        qw = fill(0.5, 4, 3, 9)
        I = CartesianIndex(2, 2)
        at(d) = (qw[I, q] = d; pull_interpolated(f, flags, qw, lat, I)[q])
        @test at(0.5) ≈ f[2, 2, o]
        @test at(0.25) ≈ 0.5 * f[2, 2, o] + 0.5 * f[3, 2, o]
        @test at(0.75) ≈ (f[2, 2, o] + 0.5 * f[2, 2, q]) / 1.5
        @test at(1.0) ≈ (f[2, 2, o] + f[2, 2, q]) / 2
        ## 遠い側の隣も固体なら、近い壁でもhalfwayにする
        flags[3, :] .= 0x01
        @test at(0.25) ≈ f[2, 2, o]
        ## 上流が流体の方向は、ただのpull
        flags[3, :] .= 0x00
        @test pull_interpolated(f, flags, qw, lat, CartesianIndex(3, 2))[q] == f[2, 2, q]
    end

    @testset "壁が節点の中間にあればhalfwayと同じ" begin
        ## 箱の面をセルの面に合わせる: 壁までの距離はどのリンクでも 1/2
        shape = Box((3.0, 3.0), (6.0, 7.0))
        make(interpolated) = step!(Simulation(D2Q9(), (10, 10); collision = BGK(ν = 0.1), T = Float64,
                                              force = (1e-5, 0.0), shape, interpolated), 200)
        a, b = make(false), make(true)
        @test !isempty(b.qw) && isempty(a.qw)
        @test all(≈(0.5; atol = 1e-12), b.qw)
        @test velocity(b) ≈ velocity(a) rtol = 1e-9
        @test wall_force(b, issolid(b)) ≈ wall_force(a, issolid(a)) rtol = 1e-9
    end

    @testset "力は外力とつり合う $(nameof(typeof(lat)))" for lat in (D2Q9(), D3Q19())
        ## 周期領域に置いた円柱・球。定常では、物体にかかる力が流体全体にかかる外力に等しい
        D = spacedim(lat)
        L, R, ν = D == 2 ? 24 : 12, D == 2 ? 3.4 : 2.6, 0.1
        g = 1e-6
        dims = ntuple(_ -> L, D)
        shape = Sphere(ntuple(d -> L / 2 + 0.1d, D), R)
        for interpolated in (false, true)
            sim = Simulation(lat, dims; collision = TRT(ν = ν), T = Float64,
                             force = ntuple(d -> d == 1 ? g : 0.0, D), shape, interpolated)
            step!(sim, round(Int, 3 * L^2 / ν))
            F = wall_force(sim, issolid(sim))
            total = g * count(!, issolid(sim))
            ## halfwayは質量を厳密に保つのでつり合いも厳密。補間はわずかにずれる
            @test F[1] ≈ total rtol = interpolated ? 1e-3 : 1e-6
            @test all(abs(F[d]) < 1e-2 * total for d in 2:D)
            ## 物体を選ぶ関数でも同じ
            @test wall_force(sim, (I...) -> true) ≈ F
            @test iszero(wall_force(sim, (I...) -> false))
            @test_throws ArgumentError wall_force(sim, trues(2, 2))
        end
    end

    @testset "物体ごとの力" begin
        ## 大きさの違う2つの円柱。それぞれの力の和が全体の力で、大きい方が大きな力を受ける
        a, b = Sphere((8.2, 12.3), 3.0), Sphere((24.4, 20.1), 1.6)
        sim = Simulation(D2Q9(), (32, 32); collision = TRT(ν = 0.1), T = Float64,
                         force = (1e-6, 0.0), shape = a ∪ b)
        step!(sim, 20_000)
        g = Grid((32, 32))
        Fa, Fb = wall_force(sim, solid_mask(a, g)), wall_force(sim, solid_mask(b, g))
        @test Fa + Fb ≈ wall_force(sim, issolid(sim))
        @test Fa[1] > 1.5 * Fb[1] > 0
        @test (Fa + Fb)[1] ≈ 1e-6 * count(!, issolid(sim)) rtol = 1e-3
    end

    @testset "形状と solid の重なり" begin
        ## 球が壁に食い込む配置。壁に入るリンクは、球の表面が遠くても節点の中間で反射する
        wall(i, j) = j == 1
        sim = Simulation(D2Q9(), (12, 12); collision = BGK(ν = 0.1), T = Float64, solid = wall,
                         shape = Sphere((6.0, 1.0), 2.0))
        s = issolid(sim)
        @test all(s[:, 1])
        @test all(d -> 0 < d <= 1, sim.qw)
        c = velocities(D2Q9())
        for I in CartesianIndices(s), q in 2:9
            J = CartesianIndex(mod1.(Tuple(I) .- Tuple(c[q]), 12))
            !s[I] && s[J] && J[2] == 1 && @test sim.qw[I, q] <= 0.5
        end
    end

    @testset "指定の検査" begin
        shape = Sphere((4.0, 4.0), 2.0)
        kw = (collision = BGK(ν = 0.1), shape)
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8); streaming = EsotericPull(), kw...)
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8); grid = Grid((9, 8)), kw...)
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.1),
                                              interpolated = true)
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.1),
                                              grid = Grid((8, 8)))
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8); kw...,
            wall_velocity = (i, j) -> (0.01, 0.0))
        ## 次元の違う形状、大きさの違う solid、不正な格子幅
        @test_throws ArgumentError Simulation(D3Q19(), (8, 8, 8); kw...)
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.1),
                                              solid = falses(8, 9))
        @test_throws ArgumentError Grid((8, 8); spacing = 0.0)
        ## 補間なしなら、形状はesoteric pullや動く壁と一緒に使える
        sim = Simulation(D2Q9(), (8, 8); streaming = EsotericPull(), interpolated = false, kw...)
        @test count(issolid(sim)) == count(solid_mask(shape, Grid((8, 8))))
        @test_throws ArgumentError wall_force(sim, issolid(sim))
        ## 単精度
        s32 = step!(Simulation(D2Q9(), (8, 8); kw...), 3)
        @test eltype(s32.qw) == Float32
        @test wall_force(s32, issolid(s32)) isa AbstractVector{Float64}
    end
end
