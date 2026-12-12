using LatticeBoltzmann
using LatticeBoltzmann: SVector, sdot
using Test

# アロケーションは関数の中で測る(グローバル変数を経由すると測定そのものが確保する)。
sdf_allocs(shape, x) = (sdf(shape, x); @allocated sdf(shape, x))
wall_allocs(shape, x, c, h) = (wall_distance(shape, x, c, h); @allocated wall_distance(shape, x, c, h))

# 球(円)と線分 x + t c h (0 ≤ t ≤ 1) の最初の交点の t。外から入る側の根。
function sphere_hit(center, R, x, c, h)
    p, d = x - center, c * h
    a, b, cc = sdot(d, d), sdot(p, d), sdot(p, p) - R^2
    return (-b - sqrt(b^2 - a * cc)) / a
end

# 固体の体積(節点数 × セルの体積)
solid_volume(shape, grid) = count(solid_mask(shape, grid)) * grid.spacing^length(grid.dims)

# 流体節点から固体節点へ向かうリンクすべてで wall_distance を解析解と比べ、
# (リンク数, 最大誤差, 固体へ向かわないリンクがすべて番兵 2 を返したか) を返す。
function check_sphere_links(lattice, center, R, n)
    D = spacedim(lattice)
    shape = Sphere(center, R)
    grid = Grid(ntuple(_ -> n, D); spacing = 1 / n)
    mask = solid_mask(shape, grid)
    nlinks, maxerr, sentinel_ok = 0, 0.0, true
    for I in CartesianIndices(mask), c in velocities(lattice)
        J = I + CartesianIndex(Tuple(c))
        (mask[I] || !checkbounds(Bool, mask, J)) && continue
        x = LatticeBoltzmann.position(grid, I)
        q = wall_distance(shape, x, c, grid.spacing)
        if mask[J]
            nlinks += 1
            maxerr = max(maxerr, abs(q - sphere_hit(SVector(center), R, x, c, grid.spacing)))
            sentinel_ok &= 0 < q <= 1
        else
            sentinel_ok &= q == 2
        end
    end
    return nlinks, maxerr, sentinel_ok
end

@testset "SDFによる形状" begin
    @testset "プリミティブの距離" begin
        ## 円と球
        circle = Sphere((1.0, 2.0), 0.5)
        @test sdf(circle, SVector(1.0, 2.0)) == -0.5
        @test sdf(circle, SVector(4.0, 6.0)) ≈ 4.5
        @test sdf(circle, SVector(1.5, 2.0)) ≈ 0 atol = 1e-15
        ball = Sphere((0, 0, 0), 2)
        @test ball isa Sphere{3,Float64}
        @test sdf(ball, SVector(1.0, 2.0, 2.0)) ≈ 1.0
        @test sdf(ball, SVector(0.0, 0.0, 1.0)) ≈ -1.0

        ## 箱: 面の外、角の外、内部
        box = Box((0.0, 0.0), (2.0, 1.0))
        @test sdf(box, SVector(3.0, 0.5)) ≈ 1.0
        @test sdf(box, SVector(5.0, 5.0)) ≈ 5.0   # 角 (2, 1) から (3, 4)
        @test sdf(box, SVector(-3.0, -4.0)) ≈ 5.0
        @test sdf(box, SVector(1.0, 0.5)) ≈ -0.5
        @test sdf(box, SVector(0.25, 0.5)) ≈ -0.25
        @test sdf(box, SVector(2.0, 0.5)) ≈ 0 atol = 1e-15
        box3 = Box((-1, -1, -1), (1, 1, 1))
        @test sdf(box3, SVector(2.0, 2.0, 2.0)) ≈ sqrt(3)
        @test sdf(box3, SVector(0.0, 0.0, 0.5)) ≈ -0.5
        @test sdf(box3, SVector(0.0, 3.0, 0.0)) ≈ 2.0

        ## 半空間: 法線は正規化される
        half = HalfSpace((0.0, 1.0), (0.0, 2.0))
        @test sdf(half, SVector(7.0, 3.0)) ≈ 2.0
        @test sdf(half, SVector(-7.0, 0.0)) ≈ -1.0
        slanted = HalfSpace((0, 0, 0), (1, 1, 1))
        @test sdf(slanted, SVector(1.0, 1.0, 1.0)) ≈ sqrt(3)
        @test sdf(slanted, SVector(1.0, -1.0, 0.0)) ≈ 0 atol = 1e-15

        ## 円柱: 軸方向の座標によらない
        for axis in 1:3
            cyl = Cylinder((1.0, 1.0, 1.0), 0.5; axis)
            along = SVector(ntuple(d -> d == axis ? 100.0 : 1.0, 3))
            @test sdf(cyl, along) ≈ -0.5
            other = mod1(axis + 1, 3)
            off = SVector(ntuple(d -> d == axis ? -7.0 : d == other ? 3.0 : 1.0, 3))
            @test sdf(cyl, off) ≈ 1.5
        end

        ## 不正な引数
        @test_throws ArgumentError Sphere((0.0, 0.0), 0.0)
        @test_throws ArgumentError Box((0.0, 0.0), (1.0, 0.0))
        @test_throws ArgumentError HalfSpace((0.0, 0.0), (0.0, 0.0))
        @test_throws ArgumentError Cylinder((0.0, 0.0, 0.0), 1.0; axis = 4)
    end

    @testset "合成" begin
        a = Sphere((0.0, 0.0), 1.0)
        b = Sphere((1.0, 0.0), 1.0)
        pts = (SVector(-0.5, 0.0), SVector(0.5, 0.0), SVector(1.5, 0.0), SVector(3.0, 0.0),
               SVector(0.3, 0.7), SVector(0.5, 2.0))
        for x in pts
            da, db = sdf(a, x), sdf(b, x)
            @test sdf(a ∪ b, x) == min(da, db)
            @test sdf(a ∩ b, x) == max(da, db)
            @test sdf(a \ b, x) == max(da, -db)
            @test sdf(setdiff(a, b), x) == sdf(a \ b, x)
            @test sdf(!a, x) == -da
            ## 集合としての意味(符号)
            @test (sdf(a ∪ b, x) < 0) == (da < 0 || db < 0)
            @test (sdf(a ∩ b, x) < 0) == (da < 0 && db < 0)
            @test (sdf(a \ b, x) < 0) == (da < 0 && !(db < 0))
        end
        @test union(a, b) === a ∪ b
        @test intersect(a, b) === a ∩ b
        @test !!a === a
        c = Box((-2.0, -2.0), (2.0, 2.0))
        @test union(a, b, c) === (a ∪ b) ∪ c
        @test intersect(a, b, c) === (a ∩ b) ∩ c
        @test isbits((c \ (a ∪ b)) ∩ !HalfSpace((0.0, 0.0), (1.0, 0.0)))
        ## 次元の違う形状は合成できない
        @test_throws MethodError a ∪ Sphere((0.0, 0.0, 0.0), 1.0)

        ## 3次元: 円柱を半空間で切って有限の長さにする
        rod = Cylinder((0.0, 0.0, 0.0), 1.0) ∩ HalfSpace((0.0, 0.0, 1.0), (0, 0, 1)) ∩
              HalfSpace((0.0, 0.0, -1.0), (0, 0, -1))
        @test sdf(rod, SVector(0.0, 0.0, 0.0)) ≈ -1.0
        @test sdf(rod, SVector(0.0, 0.0, 3.0)) ≈ 2.0
        @test sdf(rod, SVector(3.0, 0.0, 0.0)) ≈ 2.0
    end

    @testset "型安定性とアロケーション" begin
        x2, x3 = SVector(0.3, 0.4), SVector(0.3, 0.4, 0.5)
        s2 = Sphere((0.0, 0.0), 1.0)
        s3 = Sphere((0.0, 0.0, 0.0), 1.0)
        shapes2 = (s2, Box((0.0, 0.0), (1.0, 1.0)), HalfSpace((0.0, 0.0), (1.0, 1.0)),
                   (Box((-2.0, -2.0), (2.0, 2.0)) \ s2) ∪ !HalfSpace((0.0, 0.0), (1.0, 0.0)) ∩ s2)
        shapes3 = (s3, Box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), HalfSpace((0.0, 0.0, 0.0), (1.0, 1.0, 0.0)),
                   Cylinder((0.0, 0.0, 0.0), 1.0; axis = 2),
                   (Cylinder((0.0, 0.0, 0.0), 1.0) ∩ Box((-2.0, -2.0, -2.0), (2.0, 2.0, 2.0))) \ s3)
        for (shapes, x, c) in ((shapes2, x2, SVector(1, -1)), (shapes3, x3, SVector(1, -1, 1)))
            for s in shapes
                @test isbits(s)
                @test (@inferred sdf(s, x)) isa Float64
                @test sdf_allocs(s, x) == 0
                @test (@inferred wall_distance(s, x, c, 0.1)) isa Float64
                @test wall_allocs(s, x, c, 0.1) == 0
            end
        end

        ## Float32 の形状と点では Float32 のまま
        f2 = Sphere((0.0f0, 0.0f0), 1.0f0) ∪ Box((0.0f0, 0.0f0), (2.0f0, 2.0f0))
        @test (@inferred sdf(f2, SVector(3.0f0, 1.0f0))) === 1.0f0
        @test (@inferred wall_distance(f2, SVector(2.5f0, 1.0f0), SVector(-1, 0), 1.0f0)) isa Float32
        @test wall_distance(f2, SVector(2.5f0, 1.0f0), SVector(-1, 0), 1.0f0) ≈ 0.5f0
        @test wall_distance(f2, SVector(2.5f0, 1.0f0), SVector(1, 0), 1.0f0) === 2.0f0
        f3 = Cylinder((0.0f0, 0.0f0, 0.0f0), 1.0f0) \ Sphere((0.0f0, 0.0f0, 0.0f0), 0.5f0)
        @test (@inferred sdf(f3, SVector(0.0f0, 0.0f0, 0.0f0))) === 0.5f0
    end

    @testset "solid_mask" begin
        ## 節点はセルの中心にある
        grid = Grid((4, 3); origin = (1.0, 0.0), spacing = 0.5)
        mask = @inferred solid_mask(HalfSpace((2.0, 0.0), (1.0, 0.0)), grid)
        @test mask isa Array{Bool,2}
        @test size(mask) == (4, 3)
        @test mask == [i <= 2 for i in 1:4, j in 1:3]   # x = 1.25, 1.75 | 2.25, 2.75
        box = solid_mask(Box((1.5, 0.5), (2.5, 1.0)), grid)
        @test box == [i in 2:3 && j == 2 for i in 1:4, j in 1:3]

        grid3 = Grid((4, 4, 4); spacing = 0.25)
        mask3 = @inferred solid_mask(Sphere((0.5, 0.5, 0.5), 0.3), grid3)
        @test mask3 isa Array{Bool,3}
        @test mask3 == [all(k -> k in 2:3, I) for I in Iterators.product(1:4, 1:4, 1:4)]

        ## Simulation にそのまま渡せる
        mask2 = solid_mask(Sphere((4.0, 4.0), 2.0), Grid((8, 8)))
        sim = Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.1), solid = mask2)
        @test issolid(sim) == mask2
        sim3 = Simulation(D3Q19(), (4, 4, 4); collision = BGK(ν = 0.1), solid = mask3)
        @test issolid(sim3) == mask3
    end

    @testset "体積の格子幅収束" begin
        ## 中心は格子に対して対称にならない位置に置く
        circle = Sphere((0.5 + 0.1 / π, 0.5 - 0.1 / sqrt(2)), 0.3)
        exact2 = π * 0.3^2
        err2 = [abs(solid_volume(circle, Grid((n, n); spacing = 1 / n)) / exact2 - 1) for n in (16, 32, 64, 128, 256)]
        @info "円の面積の相対誤差 (n = 16, 32, 64, 128, 256)" err2
        ## 階段近似の誤差は高々 O(h)。境界のセルの数から見積もった上界 h × 周長 / 面積 を下回る。
        for (n, e) in zip((16, 32, 64, 128, 256), err2)
            @test e < (2π * 0.3 / exact2) / n
        end
        @test err2[end] < 1e-3
        @test err2[end] < err2[1] / 16

        ball = Sphere((0.5 + 0.1 / π, 0.5 - 0.1 / sqrt(2), 0.5 + 0.1 / sqrt(3)), 0.3)
        exact3 = 4π / 3 * 0.3^3
        err3 = [abs(solid_volume(ball, Grid((n, n, n); spacing = 1 / n)) / exact3 - 1) for n in (16, 32, 64, 128)]
        @info "球の体積の相対誤差 (n = 16, 32, 64, 128)" err3
        for (n, e) in zip((16, 32, 64, 128), err3)
            @test e < (4π * 0.3^2 / exact3) / n
        end
        @test err3[end] < 1e-3
        @test err3[end] < err3[1] / 8
    end

    @testset "wall_distance" begin
        ## 軸に沿った手計算の例
        circle = Sphere((0.0, 0.0), 1.0)
        @test wall_distance(circle, SVector(1.25, 0.0), SVector(-1, 0), 0.5) ≈ 0.5
        @test wall_distance(circle, SVector(1.25, 0.0), SVector(1, 0), 0.5) == 2    # 遠ざかる
        @test wall_distance(circle, SVector(1.25, 0.0), SVector(0, 0), 0.5) == 2    # 静止方向
        @test wall_distance(circle, SVector(1.25, 0.0), SVector(-1, 0), 0.125) == 2 # 届かない
        @test wall_distance(circle, SVector(0.5, 0.0), SVector(-1, 0), 0.5) == 2    # 始点が固体の中
        ## 対角方向: リンクの長さは √2 h
        wall = HalfSpace((1.0, 0.0), (-1.0, 0.0))   # x > 1 が固体
        @test wall_distance(wall, SVector(0.75, 0.3), SVector(1, 1), 1.0) ≈ 0.25
        @test wall_distance(wall, SVector(0.75, 0.3), SVector(1, -1), 0.5) ≈ 0.5
        ## 始点が表面上なら q は正でごく小さい
        @test 0 < wall_distance(wall, SVector(1.0, 0.0), SVector(1, 0), 1.0) < 1e-12
        ## 合成した形状(厳密な距離でない)でも交点は正しい
        ring = Sphere((0.0, 0.0), 2.0) \ Sphere((0.0, 0.0), 1.0)
        @test wall_distance(ring, SVector(0.25, 0.0), SVector(1, 0), 1.0) ≈ 0.75
        @test wall_distance(ring, SVector(2.5, 0.0), SVector(-1, 0), 1.0) ≈ 0.5

        ## 円: 流体から固体へ向かう全リンクで解析解と一致
        n2, e2, ok2 = check_sphere_links(D2Q9(), (0.5 + 0.1 / π, 0.5 - 0.1 / sqrt(2)), 0.3, 40)
        @info "wall_distance(円, D2Q9, n = 40)" リンク数 = n2 最大誤差 = e2
        @test n2 > 100
        @test e2 < 1e-12
        @test ok2

        ## 球: D3Q19 と D3Q27
        for lattice in (D3Q19(), D3Q27())
            n3, e3, ok3 = check_sphere_links(lattice, (0.5 + 0.1 / π, 0.5 - 0.1 / sqrt(2), 0.5 + 0.1 / sqrt(3)), 0.3, 20)
            @info "wall_distance(球, $(typeof(lattice)), n = 20)" リンク数 = n3 最大誤差 = e3
            @test n3 > 500
            @test e3 < 1e-12
            @test ok3
        end
    end
end
