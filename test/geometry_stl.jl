# Tests for reading and writing STL meshes and for voxelization. Also works when `include`d on its own.
# All test meshes are generated here.

using LatticeBoltzmann
using LatticeBoltzmann: SVector
using Test

# ---------------------------------------------------------------------------------------
# Test meshes
# ---------------------------------------------------------------------------------------

stl_vec(x) = SVector{3,Float64}(x[1], x[2], x[3])
stl_norm(x) = sqrt(sum(abs2, x))
stl_cross(a, b) = SVector(a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])

stl_triangles(mesh) = [map(i -> mesh.vertices[i], f) for f in mesh.faces]

# The surface of a set of unit cube cells. Cell (i, j, k) extends by size from origin + (i, j, k) .* size.
# Only faces with no neighbouring cell are emitted, each as two outward-facing triangles.
function stl_voxels(cells; origin = (0, 0, 0), size = (1, 1, 1))
    o, s = stl_vec(origin), stl_vec(size)
    occupied = Set(Tuple(c) for c in cells)
    tris = NTuple{3,SVector{3,Float64}}[]
    for c in occupied, d in 1:3, side in (0, 1)
        nb = ntuple(a -> c[a] + (a == d) * (2side - 1), 3)
        nb in occupied && continue
        ## Pick the in-plane axes in the order that makes e1 × e2 = d
        e1 = mod1(d + 1, 3)
        e2 = mod1(d + 2, 3)
        corner(p, q) = o + SVector{3,Float64}(ntuple(a -> c[a] + (a == d) * side + (a == e1) * p + (a == e2) * q, 3)) .* s
        quad = (corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1))
        side == 0 && (quad = reverse(quad))
        push!(tris, (quad[1], quad[2], quad[3]), (quad[1], quad[3], quad[4]))
    end
    return TriangleMesh(tris)
end

stl_box(lo, hi) = stl_voxels([(0, 0, 0)]; origin = lo, size = stl_vec(hi) - stl_vec(lo))

# L shape (3 cells)
stl_lshape(; kwargs...) = stl_voxels([(0, 0, 0), (1, 0, 0), (0, 1, 0)]; kwargs...)

# The octahedron |x|/a + |y|/b + |z|/c ≤ 1
function stl_octahedron(center, radii)
    c = stl_vec(center)
    a, b, r = radii
    px, mx = c + SVector(a, 0, 0), c - SVector(a, 0, 0)
    py, my = c + SVector(0, b, 0), c - SVector(0, b, 0)
    pz, mz = c + SVector(0, 0, r), c - SVector(0, 0, r)
    return TriangleMesh([(px, py, pz), (py, mx, pz), (mx, my, pz), (my, px, pz),
                         (py, px, mz), (mx, py, mz), (my, mx, mz), (px, my, mz)])
end

# A sphere made by subdividing a regular icosahedron nsub times. 20 * 4^nsub faces
function stl_sphere(center, radius, nsub)
    φ = (1 + sqrt(5)) / 2
    v = [SVector(-1, φ, 0), SVector(1, φ, 0), SVector(-1, -φ, 0), SVector(1, -φ, 0),
         SVector(0, -1, φ), SVector(0, 1, φ), SVector(0, -1, -φ), SVector(0, 1, -φ),
         SVector(φ, 0, -1), SVector(φ, 0, 1), SVector(-φ, 0, -1), SVector(-φ, 0, 1)]
    v = [x / stl_norm(x) for x in v]
    faces = [(1, 12, 6), (1, 6, 2), (1, 2, 8), (1, 8, 11), (1, 11, 12), (2, 6, 10), (6, 12, 5),
             (12, 11, 3), (11, 8, 7), (8, 2, 9), (4, 10, 5), (4, 5, 3), (4, 3, 7), (4, 7, 9),
             (4, 9, 10), (5, 10, 6), (3, 5, 12), (7, 3, 11), (9, 7, 8), (10, 9, 2)]
    tris = [(v[a], v[b], v[c]) for (a, b, c) in faces]
    for _ in 1:nsub
        next = empty(tris)
        for (a, b, c) in tris
            ## Make the midpoint the same value whatever the order of the end points
            mid(p, q) = (m = (p + q) / 2; m / stl_norm(m))
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            push!(next, (a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca))
        end
        tris = next
    end
    c = stl_vec(center)
    return TriangleMesh([map(x -> c + radius * x, t) for t in tris])
end

# A torus around the z axis. Major radius R, minor radius r
function stl_torus(center, R, r, nu, nv)
    c = stl_vec(center)
    vertices = SVector{3,Float64}[]
    for i in 0:nu-1, j in 0:nv-1
        θ, ϕ = 2π * i / nu, 2π * j / nv
        push!(vertices, c + SVector((R + r * cos(ϕ)) * cos(θ), (R + r * cos(ϕ)) * sin(θ), r * sin(ϕ)))
    end
    id(i, j) = mod(i, nu) * nv + mod(j, nv) + 1
    faces = NTuple{3,Int}[]
    for i in 0:nu-1, j in 0:nv-1
        push!(faces, (id(i, j), id(i + 1, j), id(i + 1, j + 1)), (id(i, j), id(i + 1, j + 1), id(i, j + 1)))
    end
    return TriangleMesh(vertices, faces)
end

# Rotate by the angle θ around `axis` (Rodrigues' formula)
function stl_rotate(mesh, axis, θ; center = (0, 0, 0))
    k = stl_vec(axis) / stl_norm(stl_vec(axis))
    c = stl_vec(center)
    rot(x) = (d = x - c; c + d * cos(θ) + stl_cross(k, d) * sin(θ) + k * sum(k .* d) * (1 - cos(θ)))
    return TriangleMesh(map(rot, mesh.vertices), mesh.faces)
end

stl_flip(mesh) = TriangleMesh(mesh.vertices, [(a, c, b) for (a, b, c) in mesh.faces])

# ---------------------------------------------------------------------------------------
# Brute-force inside/outside test (winding number). A node is inside if the solid angles that the faces
# subtend at it sum to ±4π.
# ---------------------------------------------------------------------------------------

function stl_winding(mesh, p)
    total = 0.0
    for f in mesh.faces
        a, b, c = (mesh.vertices[i] - p for i in f)
        la, lb, lc = stl_norm(a), stl_norm(b), stl_norm(c)
        num = sum(a .* stl_cross(b, c))
        den = la * lb * lc + sum(a .* b) * lc + sum(b .* c) * la + sum(c .* a) * lb
        total += 2 * atan(num, den)
    end
    return total / 4π
end

stl_brute_mask(mesh, grid) =
    [abs(stl_winding(mesh, LatticeBoltzmann.position(grid, I))) > 0.5 for I in CartesianIndices(size(grid))]

# The voxelization along each of the three axes
stl_masks(mesh, grid) = [solid_mask(mesh, grid; axis) for axis in 1:3]

# The relative error of the voxelized volume against the mesh volume
function stl_voxel_volume_error(mesh, n; origin = (0, 0, 0), len = 1.0)
    grid = Grid((n, n, n); origin, spacing = len / n)
    return abs(count(solid_mask(mesh, grid)) * grid.spacing^3 - volume(mesh)) / volume(mesh)
end

# ---------------------------------------------------------------------------------------

@testset "STL meshes" begin
    cube = stl_box((0, 0, 0), (1, 2, 3))
    sphere = stl_sphere((0.1, -0.2, 0.3), 1.5, 3)
    torus = stl_torus((0, 0, 0), 2.0, 0.5, 48, 24)
    lshape = stl_lshape()

    @testset "mesh construction" begin
        @test length(cube.vertices) == 8
        @test length(cube.faces) == 12
        @test length(sphere.faces) == 20 * 4^3
        ## On a closed sphere the Euler characteristic V - E + F = 2, and E = 3F/2
        @test length(sphere.vertices) - length(sphere.faces) ÷ 2 == 2
        @test length(lshape.vertices) == 16
        ## -0.0 and 0.0 are the same vertex
        m = TriangleMesh([(SVector(0.0, 0, 0), SVector(1.0, 0, 0), SVector(0.0, 1, 0)),
                          (SVector(-0.0, 0, 0), SVector(0.0, 1, 0), SVector(0.0, 0, 1))])
        @test length(m.vertices) == 4
        @test_throws ArgumentError TriangleMesh([SVector(0.0, 0, 0)], [(1, 1, 2)])
        @test_throws ArgumentError TriangleMesh([SVector(NaN, 0, 0)], NTuple{3,Int}[])
        @test occursin("12 faces", sprint(show, cube))
    end

    @testset "volume and bounding box" begin
        @test volume(cube) ≈ 6
        @test volume(stl_flip(cube)) ≈ -6
        @test volume(lshape) ≈ 3
        @test volume(stl_octahedron((1, 2, 3), (2, 3, 4))) ≈ 4 / 3 * 2 * 3 * 4
        ## Invariant under translation
        @test volume(stl_box((1e6, 1e6, 1e6), (1e6 + 1, 1e6 + 2, 1e6 + 3))) ≈ 6
        ## Subdividing approaches the analytic value
        errs = [abs(volume(stl_sphere((0, 0, 0), 1.5, n)) - 4π / 3 * 1.5^3) for n in 2:5]
        @test issorted(errs; rev = true)
        @test errs[end] / (4π / 3 * 1.5^3) < 1e-3
        @test volume(stl_torus((0, 0, 0), 2.0, 0.5, 256, 128)) ≈ 2π^2 * 2.0 * 0.5^2 rtol = 1e-3
        lo, hi = bounding_box(cube)
        @test lo == SVector(0, 0, 0) && hi == SVector(1, 2, 3)
        lo, hi = bounding_box(sphere)
        @test lo ≈ SVector(0.1, -0.2, 0.3) .- 1.5 atol = 0.05
        @test hi ≈ SVector(0.1, -0.2, 0.3) .+ 1.5 atol = 0.05
        @test_throws ArgumentError bounding_box(TriangleMesh(SVector{3,Float64}[], NTuple{3,Int}[]))
    end

    @testset "watertightness" begin
        for mesh in (cube, sphere, torus, lshape, stl_octahedron((0, 0, 0), (1, 1, 1)))
            @test iswatertight(mesh)
            ## Still closed with every face flipped
            @test iswatertight(stl_flip(mesh))
            ## Removing one face opens a hole
            @test !iswatertight(TriangleMesh(mesh.vertices, mesh.faces[2:end]))
            ## Flipping only one face makes the orientations inconsistent
            (a, b, c) = mesh.faces[1]
            @test !iswatertight(TriangleMesh(mesh.vertices, [(a, c, b); mesh.faces[2:end]]))
            ## The same face twice
            @test !iswatertight(TriangleMesh(mesh.vertices, [mesh.faces; mesh.faces[1]]))
        end
        ## A mesh whose vertices are not merged shares no edges
        loose = TriangleMesh(reduce(vcat, [collect(t) for t in stl_triangles(cube)]),
                             [(3i - 2, 3i - 1, 3i) for i in 1:12])
        @test !iswatertight(loose)
        @test iswatertight(TriangleMesh(stl_triangles(loose)))
        ## Degenerate faces are ignored
        @test iswatertight(TriangleMesh(cube.vertices, [cube.faces; (1, 1, 2)]))
        @test !iswatertight(TriangleMesh(SVector{3,Float64}[], NTuple{3,Int}[]))
    end

    @testset "STL read and write" begin
        dir = mktempdir()
        @testset "round trip $name" for (name, mesh) in (("cube", cube), ("sphere", sphere), ("torus", torus),
                                                         ("L shape", lshape))
            ## Binary is Float32, so compare with the mesh rounded to Float32
            mesh32 = TriangleMesh{Float32}(mesh.vertices, mesh.faces)
            path = joinpath(dir, "binary.stl")
            @test write_stl(path, mesh) == path
            @test filesize(path) == 84 + 50 * length(mesh.faces)
            back = read_stl(path; T = Float32)
            @test back isa TriangleMesh{Float32}
            @test stl_triangles(back) == stl_triangles(mesh32)
            @test length(back.vertices) == length(mesh.vertices)
            @test iswatertight(back)
            @test read_stl(path) isa TriangleMesh{Float64}
            @test volume(read_stl(path)) ≈ volume(mesh) rtol = 1e-5

            ## ASCII round-trips at the original precision
            path = joinpath(dir, "ascii.stl")
            write_stl(path, mesh; ascii = true)
            @test startswith(read(path, String), "solid ")
            back = read_stl(path)
            @test stl_triangles(back) == stl_triangles(mesh)
            @test iswatertight(back)
        end

        @testset "format detection" begin
            ## Binary whose header starts with solid
            path = joinpath(dir, "solid_header.stl")
            write_stl(path, cube; header = "solid cube made by some CAD")
            @test startswith(String(read(path)[1:5]), "solid")
            @test stl_triangles(read_stl(path)) == stl_triangles(cube)
            ## Binary with no triangles
            path = joinpath(dir, "empty_binary.stl")
            write_stl(path, TriangleMesh(SVector{3,Float64}[], NTuple{3,Int}[]))
            @test isempty(read_stl(path).faces)
            ## Messy ASCII: upper case, CRLF, tabs, exponent notation, a solid line whose name contains facet,
            ## several solids
            path = joinpath(dir, "messy.stl")
            write(path, "\r\n  SOLID my facet vertex model\r\n" *
                        "FACET NORMAL 0 0 1\r\n\tOUTER LOOP\r\n" *
                        "\t\tVERTEX 0 0 0\r\n\t\tVERTEX 1.0E+0 0 0\r\n\t\tVERTEX 0 1e0 0\r\n" *
                        "\tENDLOOP\r\nENDFACET\r\nENDSOLID my facet vertex model\r\n" *
                        "solid second\nfacet normal nan nan nan\nouter loop\n" *
                        "vertex 0 0 0 vertex 0 1 0\nvertex\n1 0\n0\nendloop endfacet\nendsolid\n")
            m = read_stl(path)
            @test m.faces == [(1, 2, 3), (1, 3, 2)]
            @test m.vertices == [SVector(0, 0, 0), SVector(1, 0, 0), SVector(0, 1, 0)]
        end

        @testset "broken files" begin
            good = joinpath(dir, "good.stl")
            write_stl(good, cube)
            bytes = read(good)
            bad = joinpath(dir, "bad.stl")
            message(f) = try
                f()
                ""
            catch e
                e isa ArgumentError ? e.msg : rethrow()
            end

            @test_throws ArgumentError read_stl(joinpath(dir, "nonexistent.stl"))
            ## Empty file, file too short
            write(bad, UInt8[])
            @test_throws ArgumentError read_stl(bad)
            write(bad, bytes[1:50])
            @test_throws ArgumentError read_stl(bad)
            ## Truncated binary. The error says that the size does not match
            write(bad, bytes[1:end-7])
            @test occursin(r"implies \d+ bytes but the file has \d+ bytes", message(() -> read_stl(bad)))
            ## Truncated binary whose header starts with solid
            write_stl(good, cube; header = "solid cube")
            write(bad, read(good)[1:end-7])
            @test occursin(r"implies \d+ bytes but the file has \d+ bytes", message(() -> read_stl(bad)))
            ## Binary with a NaN coordinate
            nanbytes = copy(bytes)
            nanbytes[84+12+1:84+12+4] .= reinterpret(UInt8, [htol(NaN32)])
            write(bad, nanbytes)
            @test occursin("NaN", message(() -> read_stl(bad)))

            ascii = joinpath(dir, "good_ascii.stl")
            write_stl(ascii, cube; ascii = true)
            lines = readlines(ascii)
            ## Truncated ASCII
            write(bad, join(lines[1:10], "\n"))
            @test_throws ArgumentError read_stl(bad)
            write(bad, join(lines[1:end-1], "\n"))
            @test occursin("endsolid", message(() -> read_stl(bad)))
            ## A facet with only two vertices. The error gives the line number
            write(bad, join(lines[[1:4; 6:end]], "\n"))
            @test occursin("line 7: facet has 2 vertices", message(() -> read_stl(bad)))
            ## Non-numeric coordinate
            write(bad, replace(join(lines, "\n"), "vertex 0.0" => "vertex abc"; count = 1))
            @test occursin("abc", message(() -> read_stl(bad)))
            ## ASCII with no facets
            write(bad, "solid empty\nendsolid empty\n")
            @test_throws ArgumentError read_stl(bad)
            ## Text that is not STL
            write(bad, "hello world\n")
            @test_throws ArgumentError read_stl(bad)
        end
    end
end

@testset "voxelization" begin
    @testset "argument checks" begin
        cube = stl_box((2, 2, 2), (6, 6, 6))
        grid = Grid((8, 8, 8))
        mask = solid_mask(cube, grid)
        @test mask isa Array{Bool,3}
        @test size(mask) == size(grid)
        @test_throws ArgumentError solid_mask(cube, grid; axis = 4)
        open = TriangleMesh(cube.vertices, cube.faces[2:end])
        @test_throws ArgumentError solid_mask(open, grid)
        @test solid_mask(open, grid; allow_open = true) isa Array{Bool,3}
        ## Seen along an axis that misses the hole, an open mesh gives the same result
        @test any(solid_mask(open, grid; allow_open = true, axis) == mask for axis in 1:3)
    end

    # A grid whose node coordinates are half-integers. With mesh coordinates on integers or half-integers, node
    # columns pass through edges and vertices, and nodes lie on faces. The result must match that for nodes
    # shifted by (ε, ε², ε³).
    @testset "degenerate configurations" begin
        grid = Grid((10, 11, 12))
        pos(I) = LatticeBoltzmann.position(grid, I)
        nodes = CartesianIndices(size(grid))
        ε = (2.0^-10, 2.0^-20, 2.0^-30)

        @testset "cube with faces on grid cell faces" begin
            ## The diagonal edges of the faces overlap node columns
            lo, hi = (2, 3, 1), (6, 7, 5)
            expected = [all(lo .< Tuple(pos(I)) .< hi) for I in nodes]
            @test count(expected) == 4^3
            for (axis, mask) in enumerate(stl_masks(stl_box(lo, hi), grid))
                @test mask == expected
            end
        end

        @testset "cube with corners on nodes" begin
            ## Faces, edges and vertices all pass through nodes. Nodes with lo ≤ x < hi on every axis are
            ## inside
            lo, hi = (1.5, 2.5, 0.5), (5.5, 5.5, 4.5)
            expected = [all(lo .<= Tuple(pos(I)) .< hi) for I in nodes]
            @test count(expected) == 4 * 3 * 4
            for mask in stl_masks(stl_box(lo, hi), grid)
                @test mask == expected
            end
            ## Same when flipped
            @test solid_mask(stl_flip(stl_box(lo, hi)), grid) == expected
        end

        @testset "L shape origin = $origin" for origin in ((2, 2, 2), (1.5, 2.5, 3.5), (0.5, 0.5, 0.5))
            mesh = stl_lshape(; origin, size = (2, 3, 2))
            cell(x) = Tuple(floor.(Int, (x .- stl_vec(origin)) ./ SVector(2, 3, 2)))
            expected = [cell(pos(I)) in ((0, 0, 0), (1, 0, 0), (0, 1, 0)) for I in nodes]
            @test count(expected) > 0
            for mask in stl_masks(mesh, grid)
                @test mask == expected
            end
        end

        @testset "octahedron with vertices on nodes radii = $radii" for radii in ((3, 3, 3), (2, 3, 4), (4, 2, 3),
                                                                                  (1, 5, 2))
            center = (4.5, 5.5, 5.5)
            a, b, c = radii
            function inside(I)
                x = Tuple(pos(I)) .- center .+ ε
                return b * c * abs(x[1]) + a * c * abs(x[2]) + a * b * abs(x[3]) < a * b * c
            end
            expected = [inside(I) for I in nodes]
            ## Some nodes really lie on the surface
            onsurface = count(nodes) do I
                x = Tuple(pos(I)) .- center
                b * c * abs(x[1]) + a * c * abs(x[2]) + a * b * abs(x[3]) == a * b * c
            end
            @test onsurface >= 6
            for mask in stl_masks(stl_octahedron(center, radii), grid)
                @test mask == expected
            end
        end

        @testset "Float32 grid and mesh" begin
            grid32 = Grid((10, 11, 12); origin = (0.0f0, 0.0f0, 0.0f0), spacing = 1.0f0)
            lo, hi = (1.5, 2.5, 0.5), (5.5, 5.5, 4.5)
            box = stl_box(lo, hi)
            box32 = TriangleMesh{Float32}(box.vertices, box.faces)
            expected = [all(lo .<= Tuple(pos(I)) .< hi) for I in nodes]
            @test all(==(expected), stl_masks(box32, grid32))
            @test all(==(expected), stl_masks(box, grid32))
            @test all(==(expected), stl_masks(box32, grid))
        end
    end

    @testset "mesh extending beyond the grid" begin
        grid = Grid((6, 7, 8); origin = (1.0, -2.0, 0.5), spacing = 0.5)
        nodes = CartesianIndices(size(grid))
        ## Covers the whole grid
        @test all(all, stl_masks(stl_box((-10, -10, -10), (10, 10, 10)), grid))
        ## Outside the grid
        @test !any(any, stl_masks(stl_box((10, 10, 10), (11, 11, 11)), grid))
        @test !any(any, stl_masks(stl_box((-11, -11, -11), (-10, -10, -10)), grid))
        ## Partial overlap
        lo, hi = (-5.0, -1.2, 1.3), (2.6, 9.0, 2.9)
        expected = [all(lo .<= Tuple(LatticeBoltzmann.position(grid, I)) .< hi) for I in nodes]
        @test 0 < count(expected) < length(expected)
        @test all(==(expected), stl_masks(stl_box(lo, hi), grid))
    end

    @testset "matches brute force $name" for (name, mesh) in (
            ("sphere", stl_sphere((0.03, -0.02, 0.05), 0.8, 2)),
            ("torus", stl_rotate(stl_torus((0.01, 0.02, -0.03), 0.6, 0.25, 24, 12), (1, 2, 3), 0.7)),
            ("rotated L shape", stl_rotate(stl_lshape(; origin = (-0.5, -0.6, -0.3), size = (0.5, 0.6, 0.7)), (3, -1, 2), 1.1)),
            ("rotated cube", stl_rotate(stl_box((-0.5, -0.4, -0.6), (0.6, 0.5, 0.3)), (1, 1, 1), 0.4)),
            ("elongated octahedron", stl_rotate(stl_octahedron((0.1, 0, 0), (0.9, 0.15, 0.1)), (1, -2, 1), 2.0)))
        grid = Grid((22, 20, 24); origin = (-1.0, -1.0, -1.0), spacing = 0.09)
        expected = stl_brute_mask(mesh, grid)
        @test 0 < count(expected) < length(expected)
        masks = stl_masks(mesh, grid)
        @test masks[1] == expected
        @test masks[2] == expected
        @test masks[3] == expected
        @test solid_mask(stl_flip(mesh), grid) == expected
    end

    @testset "independent of axis" begin
        ## Shapes whose vertical faces are not aligned with the axes (a cuboid and an L shape rotated around z)
        grid = Grid((40, 40, 40); origin = (-2.0, -2.0, -2.0), spacing = 0.1)
        for θ in (0.3, π / 6, π / 4, 1.0), mesh in (stl_box((-1, -0.7, -0.5), (0.9, 0.8, 0.6)),
                                                   stl_lshape(; origin = (-1, -1, -0.4), size = (0.7, 0.8, 0.9)))
            masks = stl_masks(stl_rotate(mesh, (0, 0, 1), θ), grid)
            @test masks[1] == masks[2] == masks[3]
            @test count(masks[1]) * grid.spacing^3 ≈ volume(mesh) rtol = 0.05
        end
    end

    @testset "volume convergence with grid spacing" begin
        sphere = stl_sphere((0.507, 0.493, 0.511), 0.4, 5)
        torus = stl_rotate(stl_torus((0.5, 0.5, 0.5), 0.3, 0.12, 128, 64), (1, 2, 3), 0.7; center = (0.5, 0.5, 0.5))
        lshape = stl_rotate(stl_lshape(; origin = (0.3, 0.3, 0.4), size = (0.2, 0.2, 0.2)), (1, 1, 0), 0.5; center = (0.5, 0.5, 0.5))
        for mesh in (sphere, torus, lshape)
            errs = [stl_voxel_volume_error(mesh, n) for n in (16, 32, 64, 128)]
            ## The error is well below surface area × grid spacing and decreases as the grid is refined
            @test all(errs .< 2 .* (1 / 16, 1 / 32, 1 / 64, 1 / 128))
            @test errs[end] < errs[1] / 4
            @test errs[end] < 2e-3
        end
    end

    @testset "large mesh and grid" begin
        mesh = stl_sphere((0.501, 0.497, 0.503), 0.4, 6)
        @test length(mesh.faces) == 81920
        grid = Grid((200, 200, 200); spacing = 1 / 200)
        mask = solid_mask(mesh, grid)
        @test count(mask) * grid.spacing^3 ≈ volume(mesh) rtol = 1e-3
        @test solid_mask(mesh, grid; axis = 1) == mask
        @test solid_mask(mesh, grid; axis = 2) == mask
    end
end
