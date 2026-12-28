# Closed bodies (shapes, meshes, CAD geometries) as selectors in `ThermalFlow`: `solids`, `boundaries` and the outputs (issue #192).
# `Box` and `volume` are qualified: the plotting tests load Makie, which exports the same names.
using LatticeBoltzmann, Test
using LatticeBoltzmann: SVector

# The closed mesh of a box, faces oriented outward
function box_mesh(lo, hi)
    v(i, j, k) = SVector{3,Float64}(i == 0 ? lo[1] : hi[1], j == 0 ? lo[2] : hi[2], k == 0 ? lo[3] : hi[3])
    quads = (((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)),
             ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)), ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)),
             ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)))
    return TriangleMesh(reduce(vcat, [[(v(a...), v(b...), v(c...)), (v(a...), v(c...), v(d...))] for (a, b, c, d) in quads]))
end

@testset "closed bodies as selectors" begin
    material(; q = 1e-4) = SolidMaterial(conductivity = 20, heat_capacity = 2, heat_source = q)
    dir = joinpath(@__DIR__, "data", "heat_sink")
    fluid, sink, chip = (read_geometry(joinpath(dir, part)) for part in ("fluid", "sink", "chip"))
    grid = Grid(fluid; spacing = 1.0)
    solid = solid_mask(fluid, grid)

    @testset "the export of the heat sink" begin
        @test fluid.interior === :fluid && sink.interior === chip.interior === :solid
        s, c = solid_mask(sink, grid), solid_mask(chip, grid)
        @test (count(s), count(c), count(!, solid)) == (2400, 200, 29400)
        @test !any(s .& c) && all(solid[s.|c])
        for h in (1 / 2, 1 / 3)
            g = Grid(fluid; spacing = h)
            @test count(solid_mask(sink, g)) * h^3 ≈ 2400 && count(solid_mask(chip, g)) * h^3 ≈ 200
        end
    end

    flow(solid; kw...) = Simulation(spacedim_lattice(solid), size(solid); T = Float64, collision = TRT(ν = 0.05), solid, kw...)
    spacedim_lattice(a) = ndims(a) == 2 ? D2Q9() : D3Q19()

    @testset "the same as with a Bool array" begin
        inlet, outlet = region_nodes(fluid, grid, "inlet"), region_nodes(fluid, grid, "outlet")
        make(a, b; kw...) = begin
            sim = flow(solid; velocity_bc = (I...) -> inlet[I...] ? (0.03, 0, 0) : nothing,
                       density_bc = (I...) -> outlet[I...] ? 1 : nothing)
            step!(ThermalFlow(sim; κ = 0.05, initial = 20.0, solids = (a => material(; q = 0), b => material()),
                              boundaries = (inlet => InletTemperature(20.0), outlet => OutletZeroGradient()), kw...), 40)
        end
        s, c = solid_mask(sink, grid), solid_mask(chip, grid)
        masks = make(s, c)
        ## the CAD geometry, its mesh, a shape; with and without the geometry of the flow. The parts fit, so nothing is said
        for (a, b, kw) in ((sink, chip, (; grid, geometry = fluid)), (sink.mesh, chip.mesh, (; grid)),
                           (sink, LatticeBoltzmann.Box((17, 11, 0), (27, 21, 2)), (; grid)))
            tf = @test_logs min_level = Base.CoreLogging.Warn make(a, b; kw...)
            @test temperature(tf) == temperature(masks)
            @test heat_flux(tf, a) == heat_flux(masks, s) != 0
            @test heat_flux(tf, b) == heat_flux(masks, c) != 0
            @test nusselt(tf, a; L = 20, ΔT = 1) == nusselt(masks, s; L = 20, ΔT = 1)
            @test mean_temperature(tf, b) == mean_temperature(masks, c)
            hot = maximum_temperature(tf, b)
            @test hot.value == maximum(temperature(tf)[c]) && c[hot.index]
            @test hot.position == LatticeBoltzmann.position(grid, hot.index)
            @test minimum_temperature(tf, a).value == minimum(temperature(tf)[s])
        end
    end

    ## A channel in 2D with a block on the floor, in coordinates where the channel is 0 ≤ x ≤ 12, 0 ≤ y ≤ 8 and h = 1/2
    g2 = Grid((24, 18); origin = (0.0, -0.5), spacing = 0.5)
    rect(x0, y0, x1, y1) = LatticeBoltzmann.Box((x0, y0), (x1, y1))
    channel2(bodies...) = [j == 1 || j == 18 for i in 1:24, j in 1:18] .| reduce(.|, solid_mask.(bodies, Ref(g2)))
    tf2(solid, solids; kw...) = ThermalFlow(flow(solid); κ = 0.05, solids, grid = g2, kw...)
    block, m = rect(4, 0, 7, 3), material()

    @testset "shapes in 2D and as boundaries" begin
        s = channel2(block)
        a, b = tf2(s, block => m), tf2(s, solid_mask(block, g2) => m)
        @test temperature(step!(a, 50)) == temperature(step!(b, 50))
        ## a shape selects walls in boundaries, and fluid nodes for the temperature of a region
        c = tf2(s, (); boundaries = block => WallTemperature(1.0))
        d = tf2(s, (); boundaries = solid_mask(block, g2) => WallTemperature(1.0))
        @test temperature(step!(c, 50)) == temperature(step!(d, 50))
        @test heat_flux(c, block) == heat_flux(d, solid_mask(block, g2)) > 0
        probe = rect(7, 0, 8, 3)
        @test 0 < mean_temperature(c, probe) == mean_temperature(c, solid_mask(probe, g2)) < 1
        ## a field built before
        field = ScalarField(a.flow; κ = 0.05)
        @test mean_temperature(ThermalFlow(a.flow, field; grid = g2), probe) == 0
    end

    @testset "no warning where the bodies fit" begin
        quiet(s, solids; kw...) = @test_logs min_level = Base.CoreLogging.Warn tf2(s, solids; kw...) isa ThermalFlow
        quiet(channel2(block), block => m)                                        # on the floor
        floor2 = rect(-1, 0, 13, 2)
        quiet(channel2(floor2), rect(4, 1, 7, 2) => m)                            # embedded flush in a floor
        quiet(channel2(floor2, rect(4, 2, 7, 3)), rect(4, 1, 7, 3) => m)          # and sticking out of it
        quiet(channel2(block), (rect(4, 0, 7, 1) => m, rect(4, 1, 7, 3) => m))    # one on the other
        quiet(channel2(block), (block => m, rect(4, 0, 7, 1) => m))               # the later one inside the earlier one
        quiet(channel2(block), (((i, j) -> 9 <= i <= 14 && 2 <= j <= 3) => m, rect(4, 1, 7, 3) => m))      # next to a function
        quiet(channel2(block), ((i, j) -> 10 <= i <= 13 && 2 <= j <= 6) => m)     # functions are not checked
    end

    @testset "a body and a flow that do not fit" begin
        s = channel2(block)
        ## the body is one layer larger than the solid nodes of the flow (6 nodes on the top, 6 on each side, 2 corners)
        big = rect(3.5, 0, 7.5, 3.5)
        tf = @test_logs (:warn, r"^20 of the 56 nodes inside Box.*are fluid in the flow, in a layer one node thick") tf2(s, big => m)
        @test temperature(step!(tf, 20)) == temperature(step!(tf2(s, block => m), 20))
        ## more than that, or a fin that the flow does not know of
        @test_throws r"nodes inside Box.*are fluid in the flow, some of them away from its solid nodes" tf2(s, rect(3, 0, 8, 4) => m)
        @test_throws r"are fluid in the flow, some of them away from its solid nodes" tf2(s, (block ∪ rect(5, 3, 5.5, 6)) => m)
        @test tf2(s, solid_mask(rect(3, 0, 8, 4), g2) => m) isa ThermalFlow       # not checked
        ## nowhere solid, no nodes at all
        @test_throws r"no solid node of the flow lies inside .*: the flow has fluid there" tf2(s, rect(1, 2, 3, 4) => m)
        @test_throws r"no solid node of the flow lies inside .*: it holds no node at all" tf2(s, rect(4.3, 0, 4.7, 3) => m)
        ## the body is one layer smaller: solid nodes of no body on the top (4) and the sides (5 each) insulate it
        @test_logs (:warn, r"^14 solid nodes of the flow .* separate a body from the fluid or from another solid by one node") tf2(
            s, rect(4.5, 0, 6.5, 2.5) => m)
        ## a gap between two bodies, also when one of them is given by a function
        top, bottom = rect(4, 1.5, 7, 3), rect(4, 0, 7, 1)
        @test_logs (:warn, r"^6 solid nodes of the flow .* separate") tf2(s, (bottom => m, top => m))
        @test_logs (:warn, r"^6 solid nodes of the flow .* separate") tf2(s, (((i, j) -> 9 <= i <= 14 && 2 <= j <= 3) => m, top => m))
        ## farther inside, where nothing touches it, and two that touch only each other
        thick, inner, other = channel2(rect(2, 0, 9, 4)), rect(4, 1, 5, 2), rect(5, 1, 7, 2)
        @test_logs (:warn, r"touches the fluid neither itself nor through other solids") tf2(thick, inner => m)
        @test_logs (:warn, r"5.0, 2.0.*touches the fluid neither") (:warn, r"7.0, 2.0.*touches the fluid neither") tf2(thick, (inner => m, other => m))
        ## reached through the other one
        @test_logs min_level = Base.CoreLogging.Warn tf2(thick, (inner => m, rect(5, 1, 7, 4) => m))
        ## across the periodic edge of the lattice: a body at the left end, the fluid at the right end
        left = [j in (1, 18) || i <= 8 for i in 1:24, j in 1:18]
        @test_logs min_level = Base.CoreLogging.Warn tf2(left, rect(0, 2, 1, 4) => m)
        ## nodes on a face shared by two shapes belong to neither of them (`sdf < 0`)
        g = Grid((24, 18); origin = (0.25, -0.25), spacing = 0.5)
        s1 = [j == 1 || j == 18 for i in 1:24, j in 1:18] .| solid_mask(rect(3.75, 0.25, 7.25, 3.25), g)
        @test_logs (:warn, r"separate a body") ThermalFlow(flow(s1); κ = 0.05, grid = g, solids = (rect(3.75, 0.25, 7.25, 1.5) => m,
                                                                                                   rect(3.75, 1.5, 7.25, 3.25) => m))
    end

    @testset "meshes: shared faces and a body outside the lattice" begin
        g = Grid((10, 10, 10); origin = (0.0, 0.0, 0.0), spacing = 1.0)
        lower, upper = box_mesh((3, 3, 1), (7, 7, 3.5)), box_mesh((3, 3, 3.5), (7, 7, 6))     # nodes lie on the shared face
        s = [k == 1 for i in 1:10, j in 1:10, k in 1:10] .| solid_mask(box_mesh((3, 3, 1), (7, 7, 6)), g)
        tf(solids) = ThermalFlow(flow(s); κ = 0.05, grid = g, solids)
        @test_logs min_level = Base.CoreLogging.Warn tf((lower => m, upper => m))
        @test_logs (:warn, r"extends beyond the lattice.*What lies outside is cut off") tf(box_mesh((3, 3, -2), (7, 7, 6)) => m)
    end

    @testset "argument errors" begin
        s = channel2(block)
        sim = flow(s)
        @test_throws r"needs the grid the Simulation was built on" ThermalFlow(sim; κ = 0.05, solids = block => m)
        @test_throws r"needs the grid the Simulation was built on" heat_flux(ThermalFlow(sim; κ = 0.05), block)
        @test_throws r"grid must be a Grid of the size" ThermalFlow(sim; κ = 0.05, solids = block => m, grid = Grid((24, 17)))
        @test_throws r"does not match the lattice dimension 2" tf2(s, Sphere((5.0, 1.0, 1.0), 1.0) => m)
        @test_throws r"needs a 3D lattice" tf2(s, chip => m)
        sim3 = flow(solid)
        tf3(solids; kw...) = ThermalFlow(sim3; κ = 0.05, grid, solids, kw...)
        @test_throws r"the inside of the CAD geometry \"heat_sink_fluid\" is fluid.*interior=\"solid\"" tf3(fluid => m)
        @test_throws "the name of a CAD region selects only the solid nodes next to its surface" tf3("wall" => m; geometry = fluid)
        ## the same part exported in metres
        inmetres = CADGeometry{Float64}("chip", "m", 1.0, :solid, chip.regions, chip.mesh, chip.lo, chip.hi)
        @test_throws r"have different units \(mm and m\)" tf3((sink => m, inmetres => m))
        @test_throws r"have different units \(mm and m\)" tf3(inmetres => m; geometry = fluid)
        @test_throws r"have different units \(mm and m\)" heat_flux(tf3(chip => m; geometry = fluid), inmetres)
    end

    ## Bodies would be read in the indices of the window, and the checks take the whole lattice. The mask is the way
    @testset "a DistributedSimulation refuses bodies" begin
        s = channel2(block)
        kw = (; T = Float64, collision = TRT(ν = 0.05), comm = LocalExchange(), halo = :all)
        dsim, dsim3 = DistributedSimulation(D2Q9(), size(s); solid = s, kw...), DistributedSimulation(D3Q19(), size(solid); solid, kw...)
        refused = r"shapes, meshes and CAD geometries are not available as selectors on a DistributedSimulation: got .*global indices or a Bool array"
        for (d, g, body) in ((dsim, g2, block), (dsim3, grid, chip.mesh), (dsim3, grid, chip)), given in ((;), (; grid = g))
            @test_throws refused ThermalFlow(d; κ = 0.05, given..., solids = body => m)
            @test_throws refused ThermalFlow(d; κ = 0.05, given..., boundaries = body => WallTemperature(1))
        end
        tf = ThermalFlow(dsim; κ = 0.05, solids = solid_mask(block, g2) => m)
        for f in (heat_flux, mean_temperature, maximum_temperature, minimum_temperature, (t, sel) -> nusselt(t, sel; L = 1, ΔT = 1))
            @test_throws refused f(tf, block)
        end
        single = tf2(s, block => m)
        step!(tf, 20); step!(single, 20)
        @test gather(temperature, tf) == temperature(single)
        @test maximum_temperature(tf, solid_mask(block, g2)).value == maximum_temperature(single, block).value
    end

    @testset "physical units" begin
        uc = UnitConverter(D3Q19(); L = 0.02, U = 0.1, ν = 1.5e-5, ρ = 1.2, N = 20, u_lattice = 0.05, c_p = 1005.0)
        P = 0.5
        part(q) = SolidMaterial(conductivity = 150.0, heat_capacity = 1206.0, heat_source = q)
        ## the power over the volume of the CAD part comes back as the sum over its nodes, since they have the same volume
        P = 0.5
        tf = ThermalFlow(flow(solid), uc; κ = 2.1e-5, initial = 20.0, grid,
                         solids = (sink => part(0), chip => part(P / (LatticeBoltzmann.volume(chip.mesh) * chip.unit_to_m^3))))
        before = temperature(tf)
        step!(tf, 20)
        @test to_physical(uc, :heat_flow, sum(temperature(tf) - before) / 20) ≈ P rtol = 1e-9
    end
end
