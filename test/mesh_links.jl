# メッシュからの壁までの距離(補間bounce-back)。geometry_stl.jl のメッシュ生成を使う。
using LatticeBoltzmann: MeshLinks, segment_triangle

@testset "メッシュからの壁距離" begin
    v(x...) = SVector{3,Float64}(x...)

    @testset "線分と三角形" begin
        a, b, c = v(0, 0, 0), v(1, 0, 0), v(0, 1, 0)
        @test segment_triangle(v(0.2, 0.2, -1), v(0, 0, 4), a, b, c) ≈ 0.25
        @test segment_triangle(v(0.2, 0.2, 1), v(0, 0, -4), a, b, c) ≈ 0.25      # 裏からでも交わる
        @test segment_triangle(v(0.2, 0.2, -1), v(0, 0, 0.5), a, b, c) == Inf     # 届かない
        @test segment_triangle(v(0.8, 0.8, -1), v(0, 0, 4), a, b, c) == Inf       # 三角形の外
        @test segment_triangle(v(0.2, 0.2, 1), v(1, 0, 0), a, b, c) == Inf        # 平行
        @test segment_triangle(v(0.5, 0.0, -1), v(0, 0, 2), a, b, c) ≈ 0.5        # 辺の上
        @test segment_triangle(v(0.0, 0.0, -1), v(0, 0, 2), a, b, c) ≈ 0.5        # 頂点の上
        @test segment_triangle(v(0.2, 0.2, 0), v(0, 0, 1), a, b, c) == 0.0        # 始点が面の上
    end

    dims = (20, 18, 16)
    kw = (collision = TRT(ν = 0.1), T = Float64)
    qw_of(shape; lat = D3Q27()) = Simulation(lat, dims; shape, kw...).qw

    @testset "箱: SDFと一致" begin
        lo, hi = (6.3, 5.2, 4.6), (13.1, 12.7, 11.4)
        mesh = stl_voxels([(0, 0, 0)]; origin = lo, size = hi .- lo)
        a, b = qw_of(mesh), qw_of(Box(lo, hi))
        @test count(!=(0.5), b) > 1000
        @test maximum(abs, a .- b) < 1e-9
    end

    @testset "八面体(斜めの面): SDFと一致" begin
        center, r = (10.2, 9.1, 8.3), (6.4, 5.3, 4.7)
        mesh = stl_octahedron(center, r)
        ## 同じ形を8枚の半空間の共通部分で作る
        ## HalfSpace は外向きの法線の逆側が内部。8枚とも内部になる点が八面体の内側
        planes = [HalfSpace(center .+ (sx * r[1], 0, 0), (sx / r[1], sy / r[2], sz / r[3]))
                  for sx in (-1, 1), sy in (-1, 1), sz in (-1, 1)]
        shape = reduce(∩, planes)
        simm = Simulation(D3Q27(), dims; shape = mesh, kw...)
        sims = Simulation(D3Q27(), dims; shape, kw...)
        @test issolid(simm) == issolid(sims)
        @test count(issolid(sims)) > 100
        @test maximum(abs, simm.qw .- sims.qw) < 1e-9
    end

    @testset "球: 面の細かさの範囲でSDFと一致" begin
        center, R = (10.3, 9.2, 8.4), 5.6
        errs = map((2, 3, 4)) do nsub
            mesh = stl_sphere(center, R, nsub)
            simm = Simulation(D3Q19(), dims; shape = mesh, kw...)
            sims = Simulation(D3Q19(), dims; shape = Sphere(center, R), kw...)
            ## 多面体は球に内接するので、表面近くでは固体の節点が少し違う。両方で壁のリンクに
            ## なっているところだけ比べる
            both = (simm.qw .!= 0.5) .& (sims.qw .!= 0.5)
            @test count(both) > 0.8 * count(sims.qw .!= 0.5)
            maximum(abs, (simm.qw .- sims.qw)[both])
        end
        @info "球のメッシュの壁距離の誤差(細分 2, 3, 4)" errs
        ## 細分するごとに面と球のずれは約4分の1になる。最大の誤差は面をかすめるリンクで出て、
        ## 面のずれ(細分4で約0.003格子)より1桁大きい
        @test errs[3] < errs[2] / 3 < errs[1] / 6
        @test errs[3] < 0.1
    end

    @testset "交点を取りこぼさない" begin
        ## 水密なメッシュなら、流体と固体を結ぶリンクには必ず交点がある
        mesh = stl_sphere((10.3, 9.2, 8.4), 5.6, 3)
        grid = Grid(dims)
        solid = solid_mask(mesh, grid)
        links = MeshLinks(mesh, grid, solid)
        c = LatticeBoltzmann.velocities(D3Q27())
        nlinks = missed = 0
        for I in CartesianIndices(solid), q in 2:27
            J = I + CartesianIndex(Tuple(c[q]))
            checkbounds(Bool, solid, J) && !solid[I] && solid[J] || continue
            nlinks += 1
            missed += links(I, c[q]) > 1
        end
        @test nlinks > 1000
        @test missed == 0
        ## 振り分けは壁に面したセルだけ
        @test length(links.bins) < length(solid) ÷ 4
    end

    @testset "周期で折り返すリンク" begin
        ## 領域 [0, 8]³ の端に寄せた箱。x = 7.5 の節点から +x へのリンクは、周期の先にある
        ## 箱の面(x = 0.25 の像 8.25)と t = 0.75 で交わる
        grid = Grid((8, 8, 8))
        mesh = stl_voxels([(0, 0, 0)]; origin = (0.25, 2.3, 2.3), size = (1.75, 3.4, 3.4))
        solid = solid_mask(mesh, grid)
        @test solid[1, 4, 4] && !solid[8, 4, 4]
        links = MeshLinks(mesh, grid, solid)
        @test links(CartesianIndex(8, 4, 4), SVector(1, 0, 0)) ≈ 0.75
        @test links(CartesianIndex(8, 4, 4), SVector(-1, 0, 0)) == 2.0
        ## Simulation に入る値も同じ(方向 q の上流が固体のリンク)
        sim = Simulation(D3Q19(), (8, 8, 8); shape = mesh, kw...)
        c = LatticeBoltzmann.velocities(D3Q19())
        q = findfirst(==(SVector(-1, 0, 0)), collect(c))
        @test sim.qw[8, 4, 4, q] ≈ 0.75
    end

    @testset "単精度の格子とメッシュ、面の上の節点" begin
        ## 箱の上面 x = 0.15f0 が、単精度の格子の節点 (2, ·, ·) の位置にちょうど重なる
        grid = Grid((8, 8, 8); origin = (0.0f0, 0.0f0, 0.0f0), spacing = 0.1f0)
        lo, hi = (-0.2f0, 0.22f0, 0.22f0), (0.15f0, 0.58f0, 0.58f0)
        box = stl_voxels([(0, 0, 0)]; origin = Float64.(lo), size = Float64.(hi) .- Float64.(lo))
        mesh = TriangleMesh([map(x -> SVector{3,Float32}(x), t) for t in stl_triangles(box)])
        solid = solid_mask(mesh, grid; allow_open = true)
        links = MeshLinks(mesh, grid, solid)
        ## 面の上か、丸めでごくわずかにずれた節点から -x へ: 交点は始点(t ≈ 0)にある
        I = CartesianIndex(2, 4, 4)
        if !solid[I] && solid[1, 4, 4]
            @test links(I, SVector(-1, 0, 0)) < 1e-5
        end
        ## x = 0.25 の節点から -x へ: 面までちょうど1リンク(t = 1)
        @test !solid[3, 4, 4]
        @test links(CartesianIndex(3, 4, 4), SVector(-1, 0, 0)) ≈ 1 atol = 1e-5
    end

    @testset "交点が複数あれば最初のもの" begin
        ## 1リンクより薄い板を2枚貫く線分
        grid = Grid((8, 8, 8))
        slab(x0) = stl_voxels([(0, 0, 0)]; origin = (x0, 1.2, 1.2), size = (0.1, 5.0, 5.0))
        mesh = TriangleMesh(vcat(stl_triangles(slab(4.7)), stl_triangles(slab(5.1))))
        links = MeshLinks(mesh, grid, trues(8, 8, 8) .& [i == 5 for i in 1:8, j in 1:8, k in 1:8])
        @test links(CartesianIndex(5, 4, 4), SVector(1, 0, 0)) ≈ 0.2     # x = 4.5 → 4.7
        @test links(CartesianIndex(6, 4, 4), SVector(-1, 0, 0)) ≈ 0.3    # x = 5.5 → 5.2
    end

    @testset "流れ: メッシュの球とSDFの球" begin
        ## 周期領域の球を過ぎる遅い流れ。平均流速と力がSDFの球と合う
        L, R = 16, 4.96
        center = (8.3, 8.2, 8.4)
        run(shape) = step!(Simulation(D3Q19(), (L, L, L); shape, force = (1e-6, 0, 0), kw...), 2500)
        a, b = run(stl_sphere(center, R, 4)), run(Sphere(center, R))
        ua, ub = sum(velocity(a)[:, :, :, 1]), sum(velocity(b)[:, :, :, 1])
        @test ua ≈ ub rtol = 5e-3
        Fa, Fb = wall_force(a, issolid(a)), wall_force(b, issolid(b))
        @test Fa[1] ≈ Fb[1] rtol = 5e-3
    end

    @testset "CADの形状" begin
        geom = read_geometry(joinpath(@__DIR__, "data", "channel_cylinder"))
        h = 0.01
        grid = Grid(geom; spacing = h)
        t = @elapsed sim = Simulation(D3Q19(), size(grid); shape = geom, grid, collision = TRT(ν = 0.05))
        @info "CADの形状からの構築(222×43×22)" t
        @test issolid(sim) == solid_mask(geom, grid)
        qw = Array(sim.qw)
        @test all(x -> 0 <= x <= 1, qw)
        ## 平らな壁は節点の中間にある(STLは単精度なので、その範囲で)
        @test maximum(abs, qw[100:150, :, :, :] .- 0.5f0) < 1e-4
        ## 円柱のまわりには、中間でないリンクがある
        @test count(x -> abs(x - 0.5f0) > 0.05, qw[10:32, 10:32, :, :]) > 500
        step!(sim, 20)
        @test all(isfinite, velocity(sim))
        ## 補間なしも選べる
        plain = Simulation(D3Q19(), size(grid); shape = geom, grid, collision = TRT(ν = 0.05),
                           interpolated = false)
        @test isempty(plain.qw)
    end

    @testset "指定の検査" begin
        mesh = stl_sphere((4.0, 4.0, 4.0), 2.0, 1)
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8); shape = mesh, collision = BGK(ν = 0.1))
        @test_throws ArgumentError MeshLinks(mesh, Grid((8, 8, 8)), falses(8, 8, 9))
    end
end
