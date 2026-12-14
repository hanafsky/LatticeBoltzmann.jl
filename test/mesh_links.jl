# Wall distances from a mesh (interpolated bounce-back). Uses the mesh generators in geometry_stl.jl.
using LatticeBoltzmann: MeshLinks, segment_triangle

@testset "wall distances from a mesh" begin
    v(x...) = SVector{3,Float64}(x...)

    @testset "segment and triangle" begin
        a, b, c = v(0, 0, 0), v(1, 0, 0), v(0, 1, 0)
        @test segment_triangle(v(0.2, 0.2, -1), v(0, 0, 4), a, b, c) ≈ 0.25
        @test segment_triangle(v(0.2, 0.2, 1), v(0, 0, -4), a, b, c) ≈ 0.25      # crosses from the back too
        @test segment_triangle(v(0.2, 0.2, -1), v(0, 0, 0.5), a, b, c) == Inf     # does not reach
        @test segment_triangle(v(0.8, 0.8, -1), v(0, 0, 4), a, b, c) == Inf       # outside the triangle
        @test segment_triangle(v(0.2, 0.2, 1), v(1, 0, 0), a, b, c) == Inf        # parallel
        @test segment_triangle(v(0.5, 0.0, -1), v(0, 0, 2), a, b, c) ≈ 0.5        # on an edge
        @test segment_triangle(v(0.0, 0.0, -1), v(0, 0, 2), a, b, c) ≈ 0.5        # on a vertex
        @test segment_triangle(v(0.2, 0.2, 0), v(0, 0, 1), a, b, c) == 0.0        # start on the face
    end

    dims = (20, 18, 16)
    kw = (collision = TRT(ν = 0.1), T = Float64)
    qw_of(shape; lat = D3Q27()) = Simulation(lat, dims; shape, kw...).qw

    @testset "box: matches the SDF" begin
        lo, hi = (6.3, 5.2, 4.6), (13.1, 12.7, 11.4)
        mesh = stl_voxels([(0, 0, 0)]; origin = lo, size = hi .- lo)
        a, b = qw_of(mesh), qw_of(Box(lo, hi))
        @test count(!=(0.5), b) > 1000
        @test maximum(abs, a .- b) < 1e-9
    end

    @testset "octahedron (slanted faces): matches the SDF" begin
        center, r = (10.2, 9.1, 8.3), (6.4, 5.3, 4.7)
        mesh = stl_octahedron(center, r)
        ## Build the same shape as the intersection of 8 half-spaces
        ## A HalfSpace's interior is opposite its outward normal. Points inside all 8 are inside the octahedron
        planes = [HalfSpace(center .+ (sx * r[1], 0, 0), (sx / r[1], sy / r[2], sz / r[3]))
                  for sx in (-1, 1), sy in (-1, 1), sz in (-1, 1)]
        shape = reduce(∩, planes)
        simm = Simulation(D3Q27(), dims; shape = mesh, kw...)
        sims = Simulation(D3Q27(), dims; shape, kw...)
        @test issolid(simm) == issolid(sims)
        @test count(issolid(sims)) > 100
        @test maximum(abs, simm.qw .- sims.qw) < 1e-9
    end

    @testset "sphere: matches the SDF to within the facet resolution" begin
        center, R = (10.3, 9.2, 8.4), 5.6
        errs = map((2, 3, 4)) do nsub
            mesh = stl_sphere(center, R, nsub)
            simm = Simulation(D3Q19(), dims; shape = mesh, kw...)
            sims = Simulation(D3Q19(), dims; shape = Sphere(center, R), kw...)
            ## The polyhedron is inscribed in the sphere, so the solid nodes differ slightly near the surface.
            ## Compare only links that are wall links in both
            both = (simm.qw .!= 0.5) .& (sims.qw .!= 0.5)
            @test count(both) > 0.8 * count(sims.qw .!= 0.5)
            maximum(abs, (simm.qw .- sims.qw)[both])
        end
        @info "Wall distance error of the sphere mesh (subdivisions 2, 3, 4)" errs
        ## Each subdivision cuts the gap between facets and sphere to about a quarter. The largest error is on
        ## links that graze a facet, an order of magnitude larger than the gap (about 0.003 lattice units at
        ## subdivision 4)
        @test errs[3] < errs[2] / 3 < errs[1] / 6
        @test errs[3] < 0.1
    end

    @testset "no missed crossings" begin
        ## For a watertight mesh, every link joining fluid and solid has a crossing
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
        ## Only cells facing the wall are binned
        @test length(links.bins) < length(solid) ÷ 4
    end

    @testset "links that wrap around the periodic boundary" begin
        ## A box at the edge of the domain [0, 8]³. The +x link from the node at x = 7.5 crosses the box face
        ## beyond the periodic boundary (8.25, the image of x = 0.25) at t = 0.75
        grid = Grid((8, 8, 8))
        mesh = stl_voxels([(0, 0, 0)]; origin = (0.25, 2.3, 2.3), size = (1.75, 3.4, 3.4))
        solid = solid_mask(mesh, grid)
        @test solid[1, 4, 4] && !solid[8, 4, 4]
        links = MeshLinks(mesh, grid, solid)
        @test links(CartesianIndex(8, 4, 4), SVector(1, 0, 0)) ≈ 0.75
        @test links(CartesianIndex(8, 4, 4), SVector(-1, 0, 0)) == 2.0
        ## Simulation stores the same value (on the link whose upstream node in direction q is solid)
        sim = Simulation(D3Q19(), (8, 8, 8); shape = mesh, kw...)
        c = LatticeBoltzmann.velocities(D3Q19())
        q = findfirst(==(SVector(-1, 0, 0)), collect(c))
        @test sim.qw[8, 4, 4, q] ≈ 0.75
    end

    @testset "single-precision grid and mesh, nodes on a face" begin
        ## The upper face x = 0.15f0 of the box coincides exactly with the nodes (2, ·, ·) of the
        ## single-precision grid
        grid = Grid((8, 8, 8); origin = (0.0f0, 0.0f0, 0.0f0), spacing = 0.1f0)
        lo, hi = (-0.2f0, 0.22f0, 0.22f0), (0.15f0, 0.58f0, 0.58f0)
        box = stl_voxels([(0, 0, 0)]; origin = Float64.(lo), size = Float64.(hi) .- Float64.(lo))
        mesh = TriangleMesh([map(x -> SVector{3,Float32}(x), t) for t in stl_triangles(box)])
        solid = solid_mask(mesh, grid; allow_open = true)
        links = MeshLinks(mesh, grid, solid)
        ## From a node on the face, or off it only by rounding, towards -x: the crossing is at the start (t ≈ 0)
        I = CartesianIndex(2, 4, 4)
        if !solid[I] && solid[1, 4, 4]
            @test links(I, SVector(-1, 0, 0)) < 1e-5
        end
        ## From the node at x = 0.25 towards -x: exactly one link to the face (t = 1)
        @test !solid[3, 4, 4]
        @test links(CartesianIndex(3, 4, 4), SVector(-1, 0, 0)) ≈ 1 atol = 1e-5
    end

    @testset "first of several crossings" begin
        ## A segment through two plates thinner than one link
        grid = Grid((8, 8, 8))
        slab(x0) = stl_voxels([(0, 0, 0)]; origin = (x0, 1.2, 1.2), size = (0.1, 5.0, 5.0))
        mesh = TriangleMesh(vcat(stl_triangles(slab(4.7)), stl_triangles(slab(5.1))))
        links = MeshLinks(mesh, grid, trues(8, 8, 8) .& [i == 5 for i in 1:8, j in 1:8, k in 1:8])
        @test links(CartesianIndex(5, 4, 4), SVector(1, 0, 0)) ≈ 0.2     # x = 4.5 → 4.7
        @test links(CartesianIndex(6, 4, 4), SVector(-1, 0, 0)) ≈ 0.3    # x = 5.5 → 5.2
    end

    @testset "flow: mesh sphere vs SDF sphere" begin
        ## Slow flow past a sphere in a periodic domain. Mean velocity and force match the SDF sphere
        L, R = 16, 4.96
        center = (8.3, 8.2, 8.4)
        run(shape) = step!(Simulation(D3Q19(), (L, L, L); shape, force = (1e-6, 0, 0), kw...), 2500)
        a, b = run(stl_sphere(center, R, 4)), run(Sphere(center, R))
        ua, ub = sum(velocity(a)[:, :, :, 1]), sum(velocity(b)[:, :, :, 1])
        @test ua ≈ ub rtol = 5e-3
        Fa, Fb = wall_force(a, issolid(a)), wall_force(b, issolid(b))
        @test Fa[1] ≈ Fb[1] rtol = 5e-3
    end

    @testset "CAD geometry" begin
        geom = read_geometry(joinpath(@__DIR__, "data", "channel_cylinder"))
        h = 0.01
        grid = Grid(geom; spacing = h)
        t = @elapsed sim = Simulation(D3Q19(), size(grid); shape = geom, grid, collision = TRT(ν = 0.05))
        @info "Construction from CAD geometry (222×43×22)" t
        @test issolid(sim) == solid_mask(geom, grid)
        qw = Array(sim.qw)
        @test all(x -> 0 <= x <= 1, qw)
        ## Flat walls are halfway between nodes (to single precision, since STL is single precision)
        @test maximum(abs, qw[100:150, :, :, :] .- 0.5f0) < 1e-4
        ## Around the cylinder there are links that are not halfway
        @test count(x -> abs(x - 0.5f0) > 0.05, qw[10:32, 10:32, :, :]) > 500
        step!(sim, 20)
        @test all(isfinite, velocity(sim))
        ## Interpolation can be turned off
        plain = Simulation(D3Q19(), size(grid); shape = geom, grid, collision = TRT(ν = 0.05),
                           interpolated = false)
        @test isempty(plain.qw)
    end

    @testset "argument checks" begin
        mesh = stl_sphere((4.0, 4.0, 4.0), 2.0, 1)
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8); shape = mesh, collision = BGK(ν = 0.1))
        @test_throws ArgumentError MeshLinks(mesh, Grid((8, 8, 8)), falses(8, 8, 9))
    end
end
