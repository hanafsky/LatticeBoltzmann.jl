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
end
