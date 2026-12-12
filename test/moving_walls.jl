# 構築後に壁の速度を変える(set_wall_velocity!)。

@testset "壁の速度の変更" begin
    lidof(lat, n, U) = (I...) -> I[end] == n ? (U, ntuple(_ -> 0, spacedim(lat) - 1)...) : nothing

    @testset "構築時の指定と一致 $(nameof(typeof(lat))) $(nameof(typeof(streaming)))" for lat in LATTICES,
            streaming in (TwoGrid(), EsotericPull())
        n, U = 12, 0.05
        lid = lidof(lat, n, U)
        ## 静止壁で作ってすぐ動かせば、動く壁で作ったのと同じ
        a = channel(lat, n; collision = TRT(τ = 0.8), wall_velocity = lid, T = Float64, streaming)
        b = channel(lat, n; collision = TRT(τ = 0.8), T = Float64, streaming)
        @test !b.moving_walls
        @test set_wall_velocity!(b, lid) === b
        @test b.moving_walls
        step!(a, 51); step!(b, 51)
        @test velocity(b) == velocity(a)
        @test density(b) == density(a)
        ## 動く壁で作ってすぐ止めれば、静止壁で作ったのと同じ(流体は静止したまま)
        c = channel(lat, n; collision = TRT(τ = 0.8), wall_velocity = lid, T = Float64, streaming)
        set_wall_velocity!(c, (I...) -> nothing)
        @test !c.moving_walls
        step!(c, 20)
        @test all(iszero, velocity(c))
    end

    @testset "途中で動かす $(nameof(typeof(streaming)))" for streaming in (TwoGrid(), EsotericPull())
        ## 静止壁で進めてから動かしても、定常解は Couette の直線分布になる
        lat, n, U = D2Q9(), 18, 0.05
        sim = channel(lat, n; collision = TRT(τ = 0.8), T = Float64, streaming, force = (1e-6, 0))
        step!(sim, 101)
        set_wall_velocity!(sim, lidof(lat, n, U))
        step!(sim, 12_000)
        H = n - 2
        y = (2:n-1) .- 1.5
        ## 外力による Poiseuille 分布(Λ = 3/16 で厳密)と Couette 分布の重ね合わせ
        ν = (0.8 - 0.5) / 3
        exact = U .* y ./ H .+ 1e-6 / (2ν) .* y .* (H .- y)
        @test maximum(abs, profile(sim) .- exact) / U < 1e-9
    end

    @testset "振動する壁(Stokes の第2問題、壁の間)" begin
        ## 上の壁が U cos(ωt) で振動する。周期解は u = Re[U sinh(ky)/sinh(kH) e^{iωt}]、k = √(iω/ν)
        lat, n, U, period = D2Q9(), 34, 0.02, 800
        H, ν, ω = n - 2, 0.1, 2π / period
        sim = channel(lat, n; collision = TRT(ν = ν), T = Float64)
        nsteps = 10 * period + period ÷ 8
        for s in 1:nsteps
            ## 時刻 s-1 から s へ進むステップでは、中間の時刻の壁の速度を使う
            set_wall_velocity!(sim, lidof(lat, n, U * cos(ω * (s - 0.5))))
            step!(sim)
        end
        y = (2:n-1) .- 1.5
        k = sqrt(im * ω / ν)
        exact = real.(U .* sinh.(k .* y) ./ sinh(k * H) .* exp(im * ω * nsteps))
        err = maximum(abs, profile(sim) .- exact) / U
        @info "振動する壁" err
        ## 壁の時刻を半ステップ取り違えると ω/2 ≈ 4e-3 ずれるので、それより厳しくする
        @test err < 1e-3
    end

    @testset "EsotericPull は TwoGrid と一致($(k0) ステップ後に切り替え)" for k0 in (4, 5)
        ## 偶数・奇数どちらのステップ数の後に動かしても止めても、直後から二格子と同じ
        lat, n, U = D2Q9(), 12, 0.05
        sims = map((TwoGrid(), EsotericPull())) do streaming
            channel(lat, n; collision = TRT(τ = 0.8), T = Float64, streaming, force = (1e-5, 0))
        end
        for (nsteps, wv) in ((k0, lidof(lat, n, U)), (1, lidof(lat, n, -U / 2)), (2, (I...) -> nothing),
                             (3, lidof(lat, n, U)))
            foreach(s -> step!(s, nsteps), sims)
            foreach(s -> set_wall_velocity!(s, wv), sims)
            for m in (1, 2)
                foreach(step!, sims)
                @test velocity(sims[2]) ≈ velocity(sims[1]) rtol = 1e-12
                @test density(sims[2]) ≈ density(sims[1]) rtol = 1e-13
            end
        end
        @test maximum(abs, velocity(sims[1])) > U / 100
    end

    @testset "指定の検査" begin
        lat, n = D2Q9(), 12
        ## 補間bounce-backの壁は動かせない
        s = Simulation(lat, (16, 16); collision = BGK(ν = 0.1), shape = Sphere((8.3, 8.1), 3.2))
        @test_throws ArgumentError set_wall_velocity!(s, (I...) -> (0.01, 0))
        ## 有限でない速度
        s = channel(lat, n; collision = BGK(ν = 0.1))
        @test_throws ArgumentError set_wall_velocity!(s, (I...) -> (NaN, 0))
        @test !s.moving_walls && all(iszero, Array(s.u))
        ## 開境界に接する壁は動かせない。失敗したら元のまま
        nx = 16
        s = Simulation(lat, (nx, n); collision = BGK(ν = 0.1),
                       solid = (i, j) -> j == 1 || j == n,
                       velocity_bc = (i, j) -> i == 1 ? (0.01, 0) : nothing,
                       density_bc = (i, j) -> i == nx ? 1 : nothing)
        before = Array(s.u)
        @test_throws ArgumentError set_wall_velocity!(s, (i, j) -> j == n ? (0.01, 0) : nothing)
        @test Array(s.u) == before && !s.moving_walls
        ## 開境界から離れた壁なら動かせる
        ref = deepcopy(s)
        set_wall_velocity!(s, (i, j) -> j == n && 4 <= i <= nx - 3 ? (0.01, 0) : nothing)
        @test s.moving_walls
        step!(s, 10); step!(ref, 10)
        @test all(isfinite, velocity(s))
        ## 壁の速度が流れに効いている(壁のすぐ下の流速が、静止壁のときより増える)
        @test velocity(s)[8, n-1, 1] > velocity(ref)[8, n-1, 1] + 1e-4
    end
end
