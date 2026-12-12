# build123dのエクスポート(python/lbm_export.py)が書いた領域別STLを読めること。
# フィクスチャは python/examples/channel_cylinder.py の出力(チャネルから円柱をくり抜いた流体領域)。
using LatticeBoltzmann, Test
using LatticeBoltzmann: SVector

@testset "build123dのフィクスチャ" begin
    dir = joinpath(@__DIR__, "data", "channel_cylinder")
    parts = [read_stl(joinpath(dir, name * ".stl")) for name in ("inlet", "outlet", "wall")]
    triangles(m) = [ntuple(k -> m.vertices[f[k]], 3) for f in m.faces]
    ## 領域は単独では閉じておらず、全部を合わせると水密になる
    @test !any(iswatertight, parts)
    whole = TriangleMesh(reduce(vcat, triangles.(parts)))
    @test iswatertight(whole)
    @test length(whole.faces) == 268
    ## 体積: 直方体から、63角形で近似された円柱を引いたもの(geom.json の mesh の値)
    @test volume(whole) ≈ 0.17883181149042002 rtol = 1e-6
    lo, hi = bounding_box(whole)
    @test lo ≈ [0, 0, 0] atol = 1e-7
    @test hi ≈ [2.2, 0.41, 0.2] rtol = 1e-6
    ## ボクセル化: メッシュの内側が流体。体積が合い、円柱の中心は外、流路の中は内
    h = 0.01
    grid = Grid((220, 41, 20); spacing = h)
    fluid = solid_mask(whole, grid)
    @test count(fluid) * h^3 ≈ volume(whole) rtol = 2e-3
    @test !fluid[20, 20, 10]
    @test fluid[100, 20, 10]

    @testset "geom.json" begin
        geom = read_geometry(dir)
        @test geom.name == "channel_cylinder"
        @test geom.unit == "m" && geom.unit_to_m == 1.0
        @test geom.interior === :fluid
        @test [(r.name, r.kind) for r in geom.regions] ==
              [("inlet", :inlet), ("outlet", :outlet), ("wall", :wall)]
        @test iswatertight(geom.mesh) && length(geom.mesh.faces) == 268
        @test region(geom, "Inlet").plane[2] ≈ [-1, 0, 0]
        @test region(geom, "wall").plane === nothing
        @test_throws ArgumentError region(geom, "nozzle")
        @test occursin("inlet::inlet", sprint(show, geom))

        ## 格子: バウンディングボックスの外側に1節点の余白
        g = Grid(geom; spacing = 0.01)
        @test size(g) == (222, 43, 22)
        @test g.origin ≈ [-0.01, -0.01, -0.01]
        solid = solid_mask(geom, g)
        @test all(solid[1, :, :]) && all(solid[:, 1, :]) && all(solid[:, :, end])
        @test count(!, solid) * 0.01^3 ≈ volume(geom.mesh) rtol = 2e-3
        ## 流入・流出は、平面のすぐ内側の1層
        inlet, outlet = region_nodes(geom, g, "inlet"), region_nodes(geom, g, "outlet")
        @test count(inlet) == count(outlet) == 41 * 20
        @test all(inlet[2, 2:42, 2:21]) && all(outlet[221, 2:42, 2:21])
        @test !any(inlet .& solid)
        @test_throws ArgumentError region_nodes(geom, g, "wall")

        ## 流れ計算まで通す: 流入に一様な速度、流出に密度
        h = 0.02
        g = Grid(geom; spacing = h)
        solid = solid_mask(geom, g)
        inlet, outlet = region_nodes(geom, g, "inlet"), region_nodes(geom, g, "outlet")
        sim = Simulation(D3Q19(), size(g); collision = TRT(ν = 0.05), solid,
                         velocity_bc = (I...) -> inlet[I...] ? (0.02, 0.0, 0.0) : nothing,
                         density_bc = (I...) -> outlet[I...] ? 1.0 : nothing)
        step!(sim, 300)
        u = velocity(sim)
        @test all(isfinite, u)
        @test issolid(sim) == solid
        ## 流れは下流へ向かい、円柱の後ろでは遅い
        mid = size(g, 3) ÷ 2
        @test u[60, 12, mid, 1] > 0.01
        @test abs(u[15, 11, mid, 1]) < u[60, 12, mid, 1] / 2
    end

    @testset "壊れた入力" begin
        mktempdir() do tmp
            @test_throws ArgumentError read_geometry(tmp)
            for f in readdir(dir)
                cp(joinpath(dir, f), joinpath(tmp, f))
            end
            text = read(joinpath(tmp, "geom.json"), String)
            write(joinpath(tmp, "geom.json"), replace(text, "\"format_version\": 1" => "\"format_version\": 2"))
            @test_throws ArgumentError read_geometry(tmp)
            write(joinpath(tmp, "geom.json"), replace(text, "\"kind\": \"outlet\"" => "\"kind\": \"symmetry\""))
            @test_throws ArgumentError read_geometry(tmp)
            ## 領域を1つ落とすと水密でなくなる
            write(joinpath(tmp, "geom.json"), text)
            cp(joinpath(tmp, "inlet.stl"), joinpath(tmp, "outlet.stl"); force = true)
            @test_throws ArgumentError read_geometry(tmp)
        end
    end
end
