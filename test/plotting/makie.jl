# The Makie extension (ext/LatticeBoltzmannMakieExt.jl). Only Makie is loaded, without a backend: the
# plots are built and their inputs computed, but nothing is rendered (the docs build renders the
# examples of docs/src/manual/visualization.md with CairoMakie). In a module, with `import Makie`:
# Makie exports `density`, `volume`, `Sphere` and `Box` too, and the later test files use these
# names from LatticeBoltzmann.
module MakieExtensionTest

using LatticeBoltzmann, Test
using LatticeBoltzmann: Sphere, _field3d
import Makie

const EXT = Base.get_extension(LatticeBoltzmann, :LatticeBoltzmannMakieExt)

# NaN-aware equality of the values drawn and the field
same(a, b) = size(a) == size(b) && all(x -> isequal(x[1], x[2]) || x[1] ≈ x[2], zip(a, b))
# The values and the x coordinates of the heatmap of a fieldplot
drawn(p) = p.plots[1][3][]
xcoords(p) = collect(p.plots[1][1][])

@testset "Makie extension" begin
    @test EXT isa Module

    grid = Grid((40, 20); origin = (-1.0, 0.0), spacing = 0.1)
    cyl = Sphere((0.5, 1.0), 0.3)
    sim = Simulation(D2Q9(), size(grid); collision = BGK(ν = 0.05), shape = cyl, grid,
                     solid = (i, j) -> j == 1 || j == 20, force = (1e-5, 0))
    step!(sim, 20)

    @testset "conversions for Makie's plots, 2D" begin
        d = field2d(sim, :vorticity)
        xs, ys, A = Makie.convert_arguments(Makie.Heatmap, sim, :vorticity)
        @test same(A, d.values)
        ## node indices, as in field2d; Makie turns the centres into the edges of the cells
        @test xs ≈ 0.5:1:40.5 && ys ≈ 0.5:1:20.5
        @test same(Makie.convert_arguments(Makie.Heatmap, sim)[3], field2d(sim).values)
        for P in (Makie.Contour, Makie.Contourf, Makie.Surface)
            @test same(Makie.convert_arguments(P, sim, :pressure)[3], field2d(sim, :pressure).values)
        end
        ## an image spans the edges of the domain
        xi, yi, _ = Makie.convert_arguments(Makie.Image, sim, :speed)
        @test (xi, yi) == (Makie.EndPoints(0.5, 40.5), Makie.EndPoints(0.5, 20.5))
        fig = Makie.Figure()
        @test Makie.heatmap!(Makie.Axis(fig[1, 1]), sim, :speed) isa Makie.Heatmap
        @test_throws ArgumentError Makie.convert_arguments(Makie.Volume, sim, :speed)
        @test_throws ArgumentError Makie.convert_arguments(Makie.Heatmap, sim, :foo)
    end

    @testset "fieldplot, 2D" begin
        fig = Makie.Figure()
        ax = Makie.Axis(fig[1, 1])
        p = fieldplot!(ax, sim, :vorticity; coordinates = grid, outline = cyl)
        d = field2d(sim, :vorticity; coordinates = grid, outline = cyl)
        @test p.plots[1] isa Makie.Heatmap
        @test same(drawn(p), d.values)
        @test xcoords(p) ≈ range(d.xlims...; length = 41)   # cell edges, physical coordinates
        @test p.level_x[] == d.outline.x && p.level_values[] == d.outline.level
        @test isempty(p.segments[])
        ## the vorticity: a diverging colour map centred on zero
        m = maximum(v -> isnan(v) ? 0.0 : abs(v), d.values)
        @test p.heatmap_colormap[] === :balance && p.heatmap_colorrange[] == (-m, m)
        ## the colour bar follows the heatmap
        @test Makie.Colorbar(fig[1, 2], p) isa Makie.Colorbar
        ## the default field and outline (the solid nodes), without coordinates
        f2, ax2, p2 = fieldplot(sim)
        @test same(drawn(p2), field2d(sim).values)
        @test p2.level_values[] == field2d(sim).outline.level
        @test p2.heatmap_colormap[] === :viridis
        _, _, p3 = fieldplot(sim, :speed; outline = false, colormap = :magma, colorrange = (0, 1e-3))
        @test isempty(p3.level_values[]) && p3.heatmap_colormap[] === :magma
        @test p3.heatmap_colorrange[] == (0, 1e-3)
        @test_throws r"unknown field :foo" fieldplot(sim, :foo)
        @test_throws ArgumentError fieldplot(sim, :uz)
    end

    @testset "redraw through an Observable" begin
        obs = Makie.Observable(sim)
        _, _, p = fieldplot(obs, :speed)
        before = copy(drawn(p))
        step!(sim, 10)
        Makie.notify(obs)
        @test !same(before, drawn(p))
        @test same(drawn(p), field2d(sim).values)

        ## a flow starting from rest: the colour range of the vorticity keeps its type (a tuple)
        rest = Simulation(D2Q9(), (16, 8); collision = BGK(ν = 0.1), solid = (i, j) -> j == 1 || j == 8)
        obs2 = Makie.Observable(rest)
        _, _, p = fieldplot(obs2, :vorticity)
        @test p.heatmap_colorrange[] == (-1.0, 1.0)
        moving = Simulation(D2Q9(), (16, 8); collision = BGK(ν = 0.1), force = (1e-5, 0),
                            solid = (i, j) -> j == 1 || j == 8)
        step!(moving, 50)
        obs2[] = moving
        m = maximum(v -> isnan(v) ? 0.0 : abs(v), field2d(moving, :vorticity).values)
        @test m > 0 && p.heatmap_colorrange[] == (-m, m)
    end

    @testset "cell edges from field2d" begin
        ## one node across: the edges come from the domain of field2d, not from the centres
        thin = Simulation(D2Q9(), (1, 8); collision = BGK(ν = 0.1))
        _, _, p = fieldplot(thin; coordinates = Grid((1, 8); origin = (2.0, 0.0), spacing = 0.1))
        @test xcoords(p) ≈ [2.0, 2.1]
    end

    @testset "scalar field and phase field" begin
        field = ScalarField(sim; κ = 0.05, initial = (i, j) -> i < 10 ? 1.0 : 0.0)
        _, _, p = fieldplot(field)
        @test same(drawn(p), field2d(field).values)
        phase = PhaseField(sim; mobility = 0.05, width = 4, initial = (i, j) -> i < 20 ? 1.0 : 0.0)
        _, _, p = fieldplot(phase; outline = cyl, coordinates = grid)
        @test same(drawn(p), field2d(phase).values)
    end

    @testset "3D: slices, isosurfaces, meshes" begin
        sph = Sphere((6.0, 5.0, 4.0), 2.5)
        sim3 = Simulation(D3Q19(), (12, 10, 8); collision = BGK(ν = 0.05), shape = sph, grid = Grid((12, 10, 8)),
                          force = (1e-5, 0, 0))
        step!(sim3, 5)
        _, _, p = fieldplot(sim3, :speed; outline = sph)
        @test same(drawn(p), field2d(sim3).values)          # the middle plane normal to z
        _, _, p = fieldplot(sim3, :speed; slice = 1 => 3)
        @test same(drawn(p), field2d(sim3; slice = 1 => 3).values)
        @test xcoords(p) ≈ 0.5:1:10.5                         # cell edges along y
        ## errors inside the plot are wrapped by Makie's compute graph; check the message
        @test_throws r"axis of slice must be 1, 2 or 3" fieldplot(sim3, :speed; slice = 4 => 1)
        @test_throws r"index of slice must lie in 1:8" fieldplot(sim3, :speed; slice = 3 => 9)
        ## heatmap of a 3D source: the plane of field2d
        @test same(Makie.convert_arguments(Makie.Heatmap, sim3, :speed)[3], field2d(sim3).values)

        ## isosurfaces and volumes: the cells lie between the edges of the domain, so node i is at i
        x, y, z, V = Makie.convert_arguments(Makie.Contour, sim3, :q_criterion)
        @test V == Float32.(_field3d(sim3, :q_criterion))
        @test (x, y, z) == (Makie.EndPoints(0.5, 12.5), Makie.EndPoints(0.5, 10.5), Makie.EndPoints(0.5, 8.5))
        fig = Makie.Figure()
        ax = Makie.Axis3(fig[1, 1])
        @test Makie.contour!(ax, sim3, :q_criterion; levels = [1e-9]) isa Makie.Contour
        @test Makie.volume!(ax, sim3, :vorticity) isa Makie.Volume

        ## a CAD geometry: its triangles as a mesh, and the cut of the triangles by the slice
        geom = read_geometry(joinpath(@__DIR__, "..", "data", "branching_pipe"))
        m = only(Makie.convert_arguments(Makie.Mesh, geom))
        @test length(Makie.GeometryBasics.faces(m)) == length(geom.mesh.faces)
        @test length(Makie.GeometryBasics.coordinates(m)) == 3 * length(geom.mesh.faces)
        @test Makie.mesh!(ax, geom) isa Makie.Mesh
        @test Makie.mesh!(ax, geom.regions[1]) isa Makie.Mesh
        @test Makie.wireframe!(ax, geom.mesh) isa Makie.Wireframe
        g = Grid(geom; spacing = 2.0)
        simc = Simulation(D3Q19(), size(g); collision = BGK(ν = 0.05), shape = geom, grid = g)
        _, _, p = fieldplot(simc, :speed; coordinates = g, outline = geom)
        segments = p.segments[]
        @test !isempty(segments) && iseven(length(segments))
        @test isempty(p.level_values[])
        ## the cut lies inside the bounding box in x, y (physical coordinates)
        lo, hi = bounding_box(geom.mesh)
        @test all(s -> lo[1] - 1e-4 <= s[1] <= hi[1] + 1e-4 && lo[2] - 1e-4 <= s[2] <= hi[2] + 1e-4, segments)
        ## without coordinates, in node units: shifted by half a node from Grid(dims)
        _, _, p = fieldplot(simc, :speed; outline = geom.mesh)
        @test !isempty(p.segments[])
        @test_throws r"triangle mesh can only outline a slice of a 3D source" fieldplot(sim, :speed; outline = geom)
    end

    @testset "animate! into a file" begin
        ## writing a video needs a backend (FFMPEG through it); here only the argument checks
        @test_throws ArgumentError animate!(sim, :speed; frames = 0, path = "never.mp4")
        @test_throws ArgumentError animate!(sim; every = 0, path = "never.mp4")
        @test_throws ArgumentError animate!(sim, :speed, "never.gif"; frames = 0)
        @test_throws r"unknown field :foo" animate!(sim, :foo; path = "never.mp4")
    end
end

end # module
