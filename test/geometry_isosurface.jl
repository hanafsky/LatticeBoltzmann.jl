# Tests for `isosurface`: closed meshes of the level sets of node fields (issue #52). Also works when
# `include`d on its own.

using LatticeBoltzmann
using LatticeBoltzmann: SVector
using Test

# A reproducible pseudo-random field in [-1, 1].
iso_pseudo(seed, dims...) =
    reshape([2 * mod(sin(seed + 12.9898 * k) * 43758.5453, 1) - 1 for k in 1:prod(dims)], dims)

iso_box(grid) = (grid.origin, grid.origin .+ grid.dims .* grid.spacing)

function iso_stl_roundtrip(mesh)
    path = joinpath(mktempdir(), "iso.stl")
    write_stl(path, mesh)
    return read_stl(path)
end

@testset "isosurface" begin
    @testset "sphere SDF: closed, outward, second-order volume, nodes" begin
        c, r = (0.3, -0.2, 0.1), 1.0
        errors = Float64[]
        for h in (0.2, 0.1)
            n = ceil(Int, 2.6r / h)
            grid = Grid((n, n, n); origin = c .- n * h / 2, spacing = h)
            mesh = isosurface(Sphere(c, r), grid)
            @test iswatertight(mesh)
            @test volume(mesh) > 0
            push!(errors, abs(volume(mesh) / (4π * r^3 / 3) - 1))
            @test solid_mask(mesh, grid) == solid_mask(Sphere(c, r), grid)
            lo, hi = bounding_box(mesh)
            @test all(abs.(lo .- (c .- r)) .< h) && all(abs.(hi .- (c .+ r)) .< h)
            back = iso_stl_roundtrip(mesh)
            @test iswatertight(back)
            @test length(back.vertices) == length(mesh.vertices)
        end
        @test errors[1] < 0.03
        @test errors[2] < errors[1] / 3      # second order in h
    end

    @testset "rough field: closed, nodes exact, clipped by the box ($inside, $dims)" for
            (dims, inside) in (((9, 7, 6), :above), ((9, 7, 6), :below), ((1, 6, 5), :above))
        grid = Grid(dims; origin = (1.0, 2.0, -3.0), spacing = 0.5)
        f = iso_pseudo(3, dims...)
        level = 0.2
        mesh = isosurface(f, grid; level, inside)
        expect = inside === :above ? f .> level : f .< level
        @test iswatertight(mesh)
        @test volume(mesh) > 0
        @test all(axis -> solid_mask(mesh, grid; axis) == expect, 1:3)
        lo, hi = bounding_box(mesh)
        blo, bhi = iso_box(grid)
        @test all(lo .>= blo) && all(hi .<= bhi)
        @test iswatertight(iso_stl_roundtrip(mesh))
    end

    @testset "the whole domain, nothing, and ties at the level" begin
        grid = Grid((4, 3, 2); origin = (-1.0, 0.0, 2.0), spacing = 0.25)
        full = isosurface(ones(4, 3, 2), grid)
        @test iswatertight(full)
        @test volume(full) ≈ prod(grid.dims) * grid.spacing^3
        @test bounding_box(full) == map(SVector{3,Float64}, iso_box(grid))
        @test isempty(isosurface(zeros(4, 3, 2), grid).faces)
        ## nodes exactly at the level count as outside; vertices never coincide, even after Float32
        f = Float64[mod(i + 2j + 3k, 3) for i in 1:6, j in 1:5, k in 1:4]
        g = Grid(size(f); spacing = 1.0)
        for (level, inside) in ((0.0, :above), (1.0, :above), (1.0, :below), (2.0, :below))
            mesh = isosurface(f, g; level, inside)
            @test iswatertight(mesh)
            @test solid_mask(mesh, g) == (inside === :above ? f .> level : f .< level)
            back = iso_stl_roundtrip(mesh)
            @test iswatertight(back) && length(back.vertices) == length(mesh.vertices)
        end
        ## the side of the level is decided in the type of the field
        @test volume(isosurface(fill(2^53 + 1, 2, 2, 2), Grid((2, 2, 2)); level = 2^53)) ≈ 8
        ## far from the origin, Float32 cannot hold the 1% margin: warn instead of writing a broken STL
        f = zeros(3, 3, 3)
        f[2, 2, 2] = 0.501
        @test_logs (:warn, r"Float32") isosurface(f, Grid((3, 3, 3); origin = (1e6, 1e6, 1e6), spacing = 1.0))
        @test_logs isosurface(f, Grid((3, 3, 3); origin = (1e2, 1e2, 1e2), spacing = 1.0))
    end

    @testset "vertices lie where the linear interpolation crosses the level" begin
        ## a field that depends on y only: 0 at j = 1, rising by 0.3 per node; level 0.5 at j = 1 + 5/3
        grid = Grid((3, 6, 2); origin = (0.0, 10.0, 0.0), spacing = 2.0)
        f = [0.3 * (j - 1) for i in 1:3, j in 1:6, k in 1:2]
        mesh = isosurface(f, grid; level = 0.5)
        ystar = 10.0 + (1 + 5 / 3 - 0.5) * 2.0
        lo, hi = bounding_box(mesh)
        @test lo[2] ≈ ystar
        @test hi[2] ≈ 10.0 + 6 * 2.0
        @test volume(mesh) ≈ (hi[2] - ystar) * 6.0 * 4.0
    end

    @testset "2D fields are extruded" begin
        n = (30, 20)
        grid = Grid(n; origin = (0.5, -1.0), spacing = 0.1)
        f = [sin(0.31i) * cos(0.23j) + 0.3 * sin(0.9i + 0.4j) for i in 1:n[1], j in 1:n[2]]
        mesh = isosurface(f, grid; level = 0.1, extrude = (-0.5, 2.0))
        @test iswatertight(mesh)
        lo, hi = bounding_box(mesh)
        @test lo[3] == -0.5 && hi[3] == 2.0
        g3 = Grid((n..., 6); origin = (0.5, -1.0, -0.5), spacing = 0.1)
        mask = solid_mask(mesh, g3)
        @test all(k -> mask[:, :, k] == (f .> 0.1), 1:6)
        ## the volume is the area of the cross-section times the thickness
        thin = isosurface(f, grid; level = 0.1, extrude = (0.0, 0.5))
        @test volume(mesh) / 2.5 ≈ volume(thin) / 0.5
    end

    @testset "shape from a shape optimization" begin
        shape = FourierShape((0.0, 0.0), 6.0, (0.4145, 0.0062, 0.1274, -0.0028))
        grid = Grid((48, 48); origin = (-12.0, -12.0), spacing = 0.5)
        mesh = isosurface(shape, grid; extrude = (0.0, 1.0))
        @test iswatertight(mesh)
        @test abs(volume(mesh) / (π * 6.0^2) - 1) < 2e-3    # the parametrization keeps the area π R²
        g3 = Grid((48, 48, 1); origin = (-12.0, -12.0, 0.0), spacing = 0.5)
        @test solid_mask(mesh, g3)[:, :, 1] == solid_mask(shape, grid)
    end

    @testset "topology design on the lattice of a simulation" begin
        ## a channel between walls (rows 1 and n2) with a solid column 1, inlet in column 2 (rows 3 to 8),
        ## outlet in the last column
        n1, n2 = 16, 10
        inlet(i, j) = i == 2 && 3 <= j <= 8
        outlet(i, j) = i == n1 && 2 <= j <= n2 - 1
        sim = Simulation(D2Q9(), (n1, n2); collision = TRT(ν = 0.1), T = Float64, brinkman = 0,
                         solid = (i, j) -> j == 1 || j == n2 || (i <= 2 && !inlet(i, j)),
                         velocity_bc = (i, j) -> inlet(i, j) ? (0.01, 0.0) : nothing,
                         density_bc = (i, j) -> outlet(i, j) ? 1.0 : nothing)
        design = TopologyDesign(sim; radius = 1.5, αmax = 0.5, fluid = (i, j) -> i == 3 && 3 <= j <= 8)
        ## a straight pipe in the rows 4 to 7, solid elsewhere
        γ = [4 <= j <= 7 ? 1.0 : 0.0 for i in 1:n1, j in 1:n2]
        h = 0.5
        grid = Grid((n1, n2); origin = (1.0, 2.0), spacing = h)
        fluid = isosurface(design, γ, sim; grid, extrude = (-2h, 3h))
        solid = isosurface(design, γ, sim; grid, phase = :solid, extrude = (-2h, 3h))
        @test iswatertight(fluid) && iswatertight(solid)
        ## the two phases fill the slab
        @test volume(fluid) + volume(solid) ≈ n1 * n2 * h^2 * 5h
        g3 = Grid((n1, n2, 1); origin = (1.0, 2.0, 0.0), spacing = h)
        inside = solid_mask(fluid, g3)[:, :, 1]     # the nodes inside the mesh of the fluid
        x = physical_density(design, γ)
        act = design.filter.active
        expect = [act[I] ? (design.fluid[I] || x[I] > 0.5) : !issolid(sim)[I] for I in CartesianIndices(x)]
        @test inside == expect
        @test solid_mask(solid, g3)[:, :, 1] == .!expect
        @test all(inside[2, j] == inlet(2, j) for j in 1:n2)       # open-boundary nodes count as fluid
        ## contouring the physical density gives the same nodes
        raw = isosurface(design, γ, sim; grid, filtered = false, extrude = (-2h, 3h))
        @test iswatertight(raw) && solid_mask(raw, g3)[:, :, 1] == expect
        ## nodes exactly at the threshold are solid in both meshes, which stay complementary
        flat = fill(0.5, n1, n2)
        tie_fluid = isosurface(design, flat, sim; grid, extrude = (-2h, 3h))
        tie_solid = isosurface(design, flat, sim; grid, phase = :solid, extrude = (-2h, 3h))
        @test solid_mask(tie_fluid, g3) == .!solid_mask(tie_solid, g3)
        @test volume(tie_fluid) + volume(tie_solid) ≈ n1 * n2 * h^2 * 5h
        ## the default grid is in lattice units
        @test bounding_box(isosurface(design, γ, sim; extrude = (0, 1)))[2][1] == n1
    end

    @testset "argument errors" begin
        grid2 = Grid((4, 4))
        grid3 = Grid((4, 4, 4))
        @test_throws ArgumentError isosurface(rand(4, 4), grid2)                       # no extrude
        @test_throws ArgumentError isosurface(rand(4, 4), grid2; extrude = (1.0, 1.0))
        @test_throws ArgumentError isosurface(rand(4, 4, 4), grid3; extrude = (0, 1))
        @test_throws ArgumentError isosurface(rand(4, 4, 3), grid3)                    # size
        @test_throws ArgumentError isosurface(fill(NaN, 4, 4, 4), grid3)
        @test_throws ArgumentError isosurface(rand(4, 4, 4), grid3; inside = :inside)
        @test_throws ArgumentError isosurface(rand(4, 4, 4), grid3; level = Inf)
    end
end
