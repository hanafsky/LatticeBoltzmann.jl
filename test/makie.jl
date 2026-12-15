# The Makie extension (ext/LatticeBoltzmannMakieExt.jl). Only Makie is loaded, without a backend:
# the plots are built and their inputs computed, but nothing is rendered (the docs build renders the
# examples of docs/src/manual/visualization.md with CairoMakie). In a module, with `import Makie`:
# Makie exports `density`, `volume`, `Sphere` and `Box` too, and the later test files use these
# names from LatticeBoltzmann.
module MakieExtensionTest

using LatticeBoltzmann, Test
using LatticeBoltzmann: Sphere, node_coordinates
import Makie

const EXT = Base.get_extension(LatticeBoltzmann, :LatticeBoltzmannMakieExt)

# NaN-aware equality of the values drawn and the field
same(a, b) = size(a) == size(b) && all(x -> isequal(x[1], x[2]) || x[1] ≈ x[2], zip(a, b))

@testset "Makie extension" begin
    @test EXT isa Module

    grid = Grid((40, 20); origin = (-1.0, 0.0), spacing = 0.1)
    cyl = Sphere((0.5, 1.0), 0.3)
    sim = Simulation(D2Q9(), size(grid); collision = BGK(ν = 0.05), shape = cyl, grid,
                     solid = (i, j) -> j == 1 || j == 20, force = (1e-5, 0))
    step!(sim, 20)

    @testset "conversions for Makie's plots, 2D" begin
        xs, ys, A = Makie.convert_arguments(Makie.Heatmap, sim, :vorticity)
        @test same(A, field_values(sim, :vorticity))
        @test first(xs) == 0 && last(xs) == 40       # cell edges of Grid(dims)
        _, _, B = Makie.convert_arguments(Makie.Heatmap, sim)
        @test same(B, field_values(sim, :speed))
        for P in (Makie.Contour, Makie.Contourf, Makie.Surface)
            @test same(Makie.convert_arguments(P, sim, :pressure)[3], field_values(sim, :pressure))
        end
        fig = Makie.Figure()
        @test Makie.heatmap!(Makie.Axis(fig[1, 1]), sim, :speed) isa Makie.Heatmap
        @test_throws ArgumentError Makie.convert_arguments(Makie.Volume, sim, :speed)
        @test_throws ArgumentError Makie.convert_arguments(Makie.Heatmap, sim, :foo)
    end

    @testset "fieldplot, 2D" begin
        fig = Makie.Figure()
        ax = Makie.Axis(fig[1, 1])
        p = fieldplot!(ax, sim, :vorticity; grid, shape = cyl, colormap = :balance)
        hm = p.plots[1]
        @test hm isa Makie.Heatmap
        @test same(hm[3][], field_values(sim, :vorticity))
        @test collect(hm[1][]) ≈ collect(range(-1.0, 3.0; length = 41))   # physical coordinates
        ## the zero level of the SDF is sampled 4 times per node along each axis
        @test size(p.level_values[]) == (160, 80)
        @test count(<(0), p.level_values[]) > 0 && isempty(p.segments[])
        ## the colour bar follows the heatmap
        @test Makie.Colorbar(fig[1, 2], p) isa Makie.Colorbar
        ## default field, and the plain call without grid
        f2, ax2, p2 = fieldplot(sim)
        @test same(p2.plots[1][3][], field_values(sim, :speed))
        @test_throws ArgumentError fieldplot(sim, :foo)
        @test_throws ArgumentError fieldplot(sim, :uz)
    end

    @testset "redraw through an Observable" begin
        obs = Makie.Observable(sim)
        _, _, p = fieldplot(obs, :speed)
        before = copy(p.plots[1][3][])
        step!(sim, 10)
        Makie.notify(obs)
        after = p.plots[1][3][]
        @test !same(before, after)
        @test same(after, field_values(sim, :speed))
    end

    @testset "scalar field and phase field" begin
        field = ScalarField(sim; κ = 0.05, initial = (i, j) -> i < 10 ? 1.0 : 0.0)
        _, _, p = fieldplot(field)
        @test same(p.plots[1][3][], field_values(field))
        phase = PhaseField(sim; mobility = 0.05, width = 4, initial = (i, j) -> i < 20 ? 1.0 : 0.0)
        _, _, p = fieldplot(phase; shape = cyl, grid)
        @test same(p.plots[1][3][], field_values(phase))
    end

    @testset "3D: slices, isosurfaces, meshes" begin
        sph = Sphere((6.0, 5.0, 4.0), 2.5)
        sim3 = Simulation(D3Q19(), (12, 10, 8); collision = BGK(ν = 0.05), shape = sph, force = (1e-5, 0, 0))
        step!(sim3, 5)
        A = field_values(sim3, :speed)
        _, _, p = fieldplot(sim3, :speed; shape = sph)
        @test same(p.plots[1][3][], A[:, :, 4])                  # middle of the last axis
        @test size(p.level_values[]) == (48, 40)
        _, _, p = fieldplot(sim3, :speed; slice = (:x, 3))
        @test same(p.plots[1][3][], A[3, :, :])
        @test collect(p.plots[1][1][]) ≈ 0:10                     # the edges along y
        ## errors inside the plot are wrapped by Makie's compute graph; check the message
        @test_throws r"slice axis must be 1, 2 or 3" fieldplot(sim3, :speed; slice = (4, 1))
        @test_throws r"slice index 9 is outside 1:8" fieldplot(sim3, :speed; slice = (3, 9))

        ## isosurfaces and volumes: the cells lie between the edges of the domain
        x, y, z, V = Makie.convert_arguments(Makie.Contour, sim3, :q_criterion)
        @test V == field_values(sim3, :q_criterion; solid = 0)
        @test (x, y, z) == (Makie.EndPoints(0.0, 12.0), Makie.EndPoints(0.0, 10.0), Makie.EndPoints(0.0, 8.0))
        fig = Makie.Figure()
        ax = Makie.Axis3(fig[1, 1])
        @test Makie.contour!(ax, sim3, :q_criterion; levels = [1e-9]) isa Makie.Contour
        @test Makie.volume!(ax, sim3, :speed) isa Makie.Volume
        @test_throws ArgumentError Makie.convert_arguments(Makie.Heatmap, sim3, :speed)

        ## a CAD geometry: its triangles as a mesh, and the cut of the triangles by the slice
        geom = read_geometry(joinpath(@__DIR__, "data", "branching_pipe"))
        m = only(Makie.convert_arguments(Makie.Mesh, geom))
        @test length(Makie.GeometryBasics.faces(m)) == length(geom.mesh.faces)
        @test length(Makie.GeometryBasics.coordinates(m)) == 3 * length(geom.mesh.faces)
        @test Makie.mesh!(ax, geom) isa Makie.Mesh
        @test Makie.mesh!(ax, geom.regions[1]) isa Makie.Mesh
        @test Makie.wireframe!(ax, geom.mesh) isa Makie.Wireframe
        g = Grid(geom; spacing = 2.0)
        simc = Simulation(D3Q19(), size(g); collision = BGK(ν = 0.05), shape = geom, grid = g)
        _, _, p = fieldplot(simc, :speed; grid = g, shape = geom)
        segments = p.segments[]
        @test !isempty(segments) && iseven(length(segments))
        @test isempty(p.level_values[])
        ## the cut lies in the plane drawn (z of the middle node), inside the bounding box in x, y
        lo, hi = bounding_box(geom.mesh)
        @test all(s -> lo[1] - 1e-4 <= s[1] <= hi[1] + 1e-4 && lo[2] - 1e-4 <= s[2] <= hi[2] + 1e-4, segments)
        @test_throws r"triangle mesh can only outline a 3D object" fieldplot(sim, :speed; shape = geom)
    end
end

end # module
