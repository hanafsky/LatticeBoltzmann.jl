# The force on a named region of a CAD geometry (wall_links, wall_force(sim, geometry, grid, name)).
# Uses stl_sphere from geometry_stl.jl (same test group).
using LatticeBoltzmann, Test
using LatticeBoltzmann: SVector, velocities, upstream, position, SOLID, FLUID, _point_triangle_distance2

# Write the regions (name => mesh) as a geometry directory in `dir` and read it back. geom.json holds only
# the keys that read_geometry needs.
function write_geometry(dir, regions; interior = "solid")
    entries = map(regions) do (name, mesh)
        write_stl(joinpath(dir, name * ".stl"), mesh)
        """{"name": "$name", "kind": "wall", "file": "$name.stl"}"""
    end
    write(joinpath(dir, "geom.json"), """
        {"format": "lbm-geom", "format_version": 1, "unit": "m", "unit_to_m": 1.0,
         "interior": "$interior", "regions": [$(join(entries, ", "))]}
        """)
    return read_geometry(dir)
end

# The links (fluid node, direction q) from fluid nodes into the solid nodes selected by `body`, and the
# links held by `w`
function links_into(sim, body)
    c = velocities(sim.lattice)
    flags = Array(sim.flags)
    S = Set{Tuple{CartesianIndex{3},Int}}()
    for I in CartesianIndices(flags), q in 2:length(c)
        flags[I] == FLUID || continue
        J = upstream(I, c[q], size(flags))
        flags[J] == SOLID && body[J] && push!(S, (I, q))
    end
    return S
end
function links_of(w::WallLinks)
    S = Set{Tuple{CartesianIndex{3},Int}}()
    for (I, bits) in zip(w.nodes, w.dirs), q in 1:32
        (bits >> (q - 1)) & 1 == 1 && push!(S, (I, q))
    end
    return S
end

@testset "wall_force by region name" begin
    @testset "two closed bodies, interpolated = $interpolated, $(nameof(typeof(wall_interpolation)))" for (interpolated, wall_interpolation) in
            ((true, BouzidiInterpolation()), (false, BouzidiInterpolation()), (true, CentralInterpolation()))
        mktempdir() do dir
            ## Two spheres away from the lattice nodes, separated by fluid, in a periodic box
            geom = write_geometry(dir, ["ball" => stl_sphere((10.3, 12.2, 12.4), 4.6, 3),
                                        "pebble" => stl_sphere((26.8, 11.7, 12.6), 3.4, 3)])
            grid = Grid((40, 24, 24))
            sim = Simulation(D3Q19(), size(grid); T = Float64, collision = TRT(ν = 0.05), shape = geom, grid,
                             interpolated, wall_interpolation, force = (1e-5, 0, 0))
            step!(sim, 200)
            ## The solid nodes of each body, from its own mesh
            ball = solid_mask(region(geom, "ball").mesh, grid)
            pebble = solid_mask(region(geom, "pebble").mesh, grid)
            @test issolid(sim) == ball .| pebble
            wb, wp = wall_links(sim, geom, grid, "ball"), wall_links(sim, geom, grid, "Pebble")
            @test wb.name == "ball" && wp.name == "pebble"
            @test links_of(wb) == links_into(sim, ball)
            @test links_of(wp) == links_into(sim, pebble)
            @test occursin("WallLinks(\"ball\"", sprint(show, wb))
            ## Same links in the same order: the forces agree with the masks to the last bit
            Fb, Fp = wall_force(sim, wb), wall_force(sim, wp)
            @test isequal(Fb, wall_force(sim, ball))
            @test isequal(Fp, wall_force(sim, pebble))
            @test isequal(wall_force(sim, geom, grid, "ball"), Fb)
            @test Fb[1] > 0 && Fp[1] > 0 && Fb[1] > Fp[1]
            ## The regions add up to the force on all solid nodes
            Fall = wall_force(sim, issolid(sim))
            @test Fb + Fp ≈ Fall rtol = 1e-12
        end
    end

    @testset "channel with a cylinder (build123d fixture)" begin
        geom = read_geometry(joinpath(@__DIR__, "data", "channel_cylinder"))
        h = 0.02
        grid = Grid(geom; spacing = h)
        solid = solid_mask(geom, grid)
        inlet, outlet = region_nodes(geom, grid, "inlet"), region_nodes(geom, grid, "outlet")
        ## The selection by coordinates of the tutorial: solid nodes near the axis, between the side walls
        body = map(CartesianIndices(solid)) do I
            x = position(grid, I)
            solid[I] && hypot(x[1] - 0.2, x[2] - 0.2) < 0.08 && 0 < x[3] < 0.2
        end
        for interpolated in (true, false)
            sim = Simulation(D3Q19(), size(grid); T = Float64, collision = TRT(ν = 0.01), shape = geom, grid,
                             interpolated, velocity = (I...) -> (0.04, 0, 0),
                             velocity_bc = (I...) -> inlet[I...] ? (0.04, 0, 0) : nothing,
                             density_bc = (I...) -> outlet[I...] ? 1 : nothing)
            step!(sim, 300)
            wc, ww = wall_links(sim, geom, grid, "cylinder"), wall_links(sim, geom, grid, "wall")
            Fc, Fw, Fm = wall_force(sim, wc), wall_force(sim, ww), wall_force(sim, body)
            ## Every link counted by the mask is a cylinder link. The cylinder has a few more: diagonal
            ## links from the first fluid layer at a side wall into the solid layer behind it, which cross
            ## the cylinder before the side wall (where the cylinder meets the side walls)
            A, B = links_of(wc), links_into(sim, body)
            @test B ⊆ A
            extra = setdiff(A, B)
            @test !isempty(extra) && length(extra) < length(A) ÷ 20
            c = velocities(D3Q19())
            @test all(extra) do (I, q)
                z = position(grid, upstream(I, c[q], size(grid)))[3]
                z < 0 || z > 0.2
            end
            @test Fc[1] ≈ Fm[1] rtol = 0.03
            ## No link crosses the inlet or the outlet, so cylinder and wall add up to all solid nodes
            @test Fc + Fw ≈ wall_force(sim, issolid(sim)) rtol = 1e-12
            @test isempty(links_of(wc) ∩ links_of(ww))
        end
    end

    @testset "distance from a point to a triangle" begin
        ## Against the minimum over a fine sampling of the triangle, for points facing the face, the edges
        ## and the vertices, on both sides
        a, b, c = SVector(0.1, -0.2, 0.3), SVector(1.3, 0.1, -0.1), SVector(0.4, 1.1, 0.5)
        samples = [a + u * (b - a) + v * (c - a) for u in 0:0.002:1 for v in 0:0.002:(1 - u)]
        n = LatticeBoltzmann._cross(b - a, c - a)
        for p in (SVector(0.5, 0.4, 0.3) + 0.7n, SVector(0.5, 0.4, 0.3) - 0.2n, SVector(-1.0, -1.0, 0.0),
                  SVector(2.0, 0.0, 0.0), SVector(0.3, 2.0, 1.0), SVector(0.7, -1.0, 0.1),
                  SVector(1.5, 1.5, 0.2), SVector(-0.5, 0.5, 0.4), (a + b) / 2)
            d2 = _point_triangle_distance2(p, a, b, c)
            @test sqrt(d2) ≈ minimum(x -> sqrt(sum(abs2, p - x)), samples) atol = 3e-3
        end
        @test _point_triangle_distance2((a + b + c) / 3, a, b, c) ≈ 0 atol = 1e-24
    end

    @testset "errors" begin
        geom = read_geometry(joinpath(@__DIR__, "data", "channel_cylinder"))
        grid = Grid(geom; spacing = 0.04)
        sim = Simulation(D3Q19(), size(grid); collision = TRT(ν = 0.05), shape = geom, grid)
        @test_throws r"no region \"nozzle\"; available regions: inlet, outlet, cylinder, wall" wall_links(sim, geom, grid, "nozzle")
        @test_throws r"region \"inlet\" is of kind inlet, not wall" wall_force(sim, geom, grid, "inlet")
        @test_throws r"of kind outlet.*wall regions: cylinder, wall" wall_links(sim, geom, grid, "outlet")
        @test_throws r"the size of grid .* does not match" wall_links(sim, geom, Grid(geom; spacing = 0.02), "wall")
        @test_throws r"3D simulation" wall_links(Simulation(D2Q9(), (8, 8); collision = TRT(ν = 0.1)),
                                                  geom, grid, "wall")
        ## Links built for one simulation cannot be used with another lattice
        w = wall_links(sim, geom, grid, "cylinder")
        other = Simulation(D3Q19(), size(grid) .+ 1; collision = TRT(ν = 0.05))
        @test_throws r"built for another lattice" wall_force(other, w)
        @test_throws r"built for another lattice" wall_force(Simulation(D3Q27(), size(grid); collision = TRT(ν = 0.05)), w)
        ## Same size, other solid nodes
        @test_throws r"do not match the solid nodes" wall_force(Simulation(D3Q19(), size(grid); collision = TRT(ν = 0.05)), w)
        mktempdir() do dir
            ## A sphere that contains no node has no links
            g = write_geometry(dir, ["ball" => stl_sphere((5.3, 6.2, 6.4), 2.6, 2),
                                     "speck" => stl_sphere((12.0, 6.0, 6.0), 0.3, 1)])
            sgrid = Grid((16, 12, 12))
            s = Simulation(D3Q19(), size(sgrid); collision = TRT(ν = 0.05), shape = g, grid = sgrid)
            @test !isempty(wall_links(s, g, sgrid, "ball").nodes)
            @test_throws r"no wall link of the simulation belongs to region \"speck\"" wall_links(s, g, sgrid, "speck")
            ## The streaming and moving-wall conditions of wall_force(sim, body) apply
            es = Simulation(D3Q19(), size(sgrid); collision = TRT(ν = 0.05), shape = g, grid = sgrid,
                            interpolated = false, streaming = EsotericPull())
            @test_throws r"streaming = TwoGrid\(\)" wall_force(es, g, sgrid, "ball")
            ## Not available for a DistributedSimulation
            dsim = DistributedSimulation(D3Q19(), size(sgrid); comm = LocalExchange(), halo = :all,
                                         collision = TRT(ν = 0.05), solid = solid_mask(g, sgrid))
            @test_throws r"not available for a DistributedSimulation" wall_links(dsim, g, sgrid, "ball")
            @test_throws r"not available for a DistributedSimulation" wall_force(dsim, g, sgrid, "ball")
            @test_throws r"not available for a DistributedSimulation" wall_force(dsim, wall_links(s, g, sgrid, "ball"))
        end
    end
end
