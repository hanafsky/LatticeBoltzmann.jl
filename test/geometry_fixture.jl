# The per-region STL files written by the build123d export (python/lbm_export.py) can be read.
# The fixture is the output of python/examples/channel_cylinder.py (the fluid region of a channel with a
# cylinder cut out).
using LatticeBoltzmann, Test
using LatticeBoltzmann: SVector

@testset "build123d fixture" begin
    dir = joinpath(@__DIR__, "data", "channel_cylinder")
    parts = [read_stl(joinpath(dir, name * ".stl")) for name in ("inlet", "outlet", "cylinder", "wall")]
    triangles(m) = [ntuple(k -> m.vertices[f[k]], 3) for f in m.faces]
    ## No region is closed on its own; all of them together are watertight
    @test !any(iswatertight, parts)
    whole = TriangleMesh(reduce(vcat, triangles.(parts)))
    @test iswatertight(whole)
    @test length(whole.faces) == 268
    ## Volume: the cuboid minus the cylinder approximated by a 63-gon (the mesh value in geom.json)
    @test volume(whole) ≈ 0.17883181149042002 rtol = 1e-6
    lo, hi = bounding_box(whole)
    @test lo ≈ [0, 0, 0] atol = 1e-7
    @test hi ≈ [2.2, 0.41, 0.2] rtol = 1e-6
    ## Voxelize: the inside of the mesh is fluid. The volume matches, the cylinder center is outside and the
    ## channel is inside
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
              [("inlet", :inlet), ("outlet", :outlet), ("cylinder", :wall), ("wall", :wall)]
        ## The curved surface of the cylinder is a wall region of its own
        cyl = region(geom, "cylinder")
        @test length(cyl.mesh.faces) == 126 && cyl.plane === nothing
        @test all(x -> abs(hypot(x[1] - 0.2, x[2] - 0.2) - 0.05) < 1e-6, cyl.mesh.vertices)
        @test iswatertight(geom.mesh) && length(geom.mesh.faces) == 268
        @test region(geom, "Inlet").plane[2] ≈ [-1, 0, 0]
        @test region(geom, "wall").plane === nothing
        @test_throws ArgumentError region(geom, "nozzle")
        @test occursin("inlet::inlet", sprint(show, geom))

        ## Grid: a margin of one node outside the bounding box
        g = Grid(geom; spacing = 0.01)
        @test size(g) == (222, 43, 22)
        @test g.origin ≈ [-0.01, -0.01, -0.01]
        solid = solid_mask(geom, g)
        @test all(solid[1, :, :]) && all(solid[:, 1, :]) && all(solid[:, :, end])
        @test count(!, solid) * 0.01^3 ≈ volume(geom.mesh) rtol = 2e-3
        ## Inlet and outlet are the single layer just inside their plane
        inlet, outlet = region_nodes(geom, g, "inlet"), region_nodes(geom, g, "outlet")
        @test count(inlet) == count(outlet) == 41 * 20
        @test all(inlet[2, 2:42, 2:21]) && all(outlet[221, 2:42, 2:21])
        @test !any(inlet .& solid)
        @test_throws ArgumentError region_nodes(geom, g, "wall")
        @test_throws ArgumentError region_nodes(geom, g, "cylinder")

        ## Run a flow simulation through it: uniform velocity at the inlet, density at the outlet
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
        ## The flow goes downstream and is slow behind the cylinder
        mid = size(g, 3) ÷ 2
        @test u[60, 12, mid, 1] > 0.01
        @test abs(u[15, 11, mid, 1]) < u[60, 12, mid, 1] / 2
    end

    @testset "broken input" begin
        mktempdir() do tmp
            ## The message points to lbm_export.py (export / import)
            @test_throws r"geom.json not found.*`import` for STL files of another tool" read_geometry(tmp)
            for f in readdir(dir)
                cp(joinpath(dir, f), joinpath(tmp, f))
            end
            text = read(joinpath(tmp, "geom.json"), String)
            write(joinpath(tmp, "geom.json"), replace(text, "\"format_version\": 1" => "\"format_version\": 2"))
            @test_throws ArgumentError read_geometry(tmp)
            write(joinpath(tmp, "geom.json"), replace(text, "\"kind\": \"outlet\"" => "\"kind\": \"symmetry\""))
            @test_throws ArgumentError read_geometry(tmp)
            ## Dropping one region breaks watertightness
            write(joinpath(tmp, "geom.json"), text)
            cp(joinpath(tmp, "inlet.stl"), joinpath(tmp, "outlet.stl"); force = true)
            @test_throws ArgumentError read_geometry(tmp)
            @test_throws r"not watertight.*lbm_export.py check.*lbm_export.py import" read_geometry(tmp)
        end
    end
end
