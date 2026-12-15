# 2D fields for plotting (`field2d`, src/fields2d.jl) and the Plots.jl recipes and GIFs
# (ext/LatticeBoltzmannPlotsExt.jl).

@testset "field2d" begin
    ## a non-square domain, so that a missed transpose shows up
    nx, ny = 12, 8
    wall = (i, j) -> j == 1 || j == ny
    u0 = (i, j) -> (0.01 * sin(2π * j / ny), 0.02 * cos(2π * i / nx))
    sim = Simulation(D2Q9(), (nx, ny); collision = BGK(ν = 0.1), T = Float64, solid = wall,
                     density = (i, j) -> 1 + 0.01 * i, velocity = u0)
    solid = issolid(sim)
    u, ρ = velocity(sim), density(sim)

    d = field2d(sim)
    @test d.label == "speed |u|"
    @test d.x == 1:nx && d.y == 1:ny
    @test d.xlims == (0.5, nx + 0.5) && d.ylims == (0.5, ny + 0.5)
    @test (d.xlabel, d.ylabel) == ("i", "j")
    @test size(d.values) == (nx, ny) && d.values isa Matrix{Float64}
    @test d.solid == solid
    @test all(isnan, d.values[solid])
    @test d.values[.!solid] ≈ hypot.(u[:, :, 1], u[:, :, 2])[.!solid]

    @test field2d(sim, :ux).values[.!solid] ≈ u[:, :, 1][.!solid]
    @test field2d(sim, :uy).values[.!solid] ≈ u[:, :, 2][.!solid]
    @test field2d(sim, :density).values[.!solid] ≈ ρ[.!solid]
    @test field2d(sim, :pressure).values[.!solid] ≈ ((ρ .- 1) ./ 3)[.!solid]
    @test field2d(sim, :vorticity).values[.!solid] ≈ vorticity(u)[.!solid]

    ## the outline of the solid nodes lies halfway between solid and fluid nodes
    o = d.outline
    @test o.x == d.x && o.y == d.y
    @test all(o.level[solid] .< 0) && all(o.level[.!solid] .> 0)
    @test field2d(sim; outline = false).outline === nothing
    @test field2d(Simulation(D2Q9(), (6, 4); collision = BGK(ν = 0.1))).outline === nothing

    ## physical coordinates from a Grid, and the outline of a shape on a finer grid
    grid = Grid((nx, ny); origin = (1.0, -2.0), spacing = 0.5)
    disk = Sphere((4.0, 0.0), 1.2)
    dg = field2d(sim, :speed; coordinates = grid, outline = disk)
    @test dg.x ≈ 1.0 .+ ((1:nx) .- 0.5) .* 0.5
    @test dg.y ≈ -2.0 .+ ((1:ny) .- 0.5) .* 0.5
    @test all(dg.xlims .≈ (1.0, 1.0 + nx * 0.5)) && all(dg.ylims .≈ (-2.0, -2.0 + ny * 0.5))
    @test (dg.xlabel, dg.ylabel) == ("x", "y")
    og = dg.outline
    @test first(og.x) ≈ 1.0 && last(og.x) ≈ 1.0 + nx * 0.5
    @test first(og.y) ≈ -2.0 && last(og.y) ≈ -2.0 + ny * 0.5
    @test size(og.level) == (length(og.x), length(og.y))
    @test all(og.level[i, j] ≈ sdf(disk, LatticeBoltzmann.SVector(og.x[i], og.y[j]))
              for i in axes(og.level, 1), j in axes(og.level, 2))
    ## without coordinates the shape is placed with Grid(dims) and drawn in node units; the samples are
    ## four per node spacing from the edge of the domain (s = 1/2), so every fourth from the third is a node
    on = field2d(sim; outline = Sphere((5.5, 3.5), 1.0)).outline
    @test on.x[3:4:end] == 1:nx && on.y[3:4:end] == 1:ny
    @test on.level[3:4:end, 3:4:end] ≈
          [sdf(Sphere((5.5, 3.5), 1.0), LatticeBoltzmann.SVector(i - 0.5, j - 0.5)) for i in 1:nx, j in 1:ny]

    ## open boundaries at both ends of the first axis cut the periodic connection: one-sided differences
    ## there instead of differences that wrap around
    vy = (i, j) -> 0.01 * (i / nx)^2
    open = Simulation(D2Q9(), (nx, ny); collision = BGK(ν = 0.1), T = Float64, solid = wall,
                      velocity_bc = (i, j) -> i == 1 && 1 < j < ny ? (0.0, vy(i, j)) : nothing,
                      density_bc = (i, j) -> i == nx && 1 < j < ny ? 1.0 : nothing,
                      velocity = (i, j) -> (0.0, vy(i, j)))
    uo = velocity(open)
    ωo = field2d(open, :vorticity).values
    @test ωo[1, 2:ny-1] ≈ uo[2, 2:ny-1, 2] .- uo[1, 2:ny-1, 2]
    @test ωo[nx, 2:ny-1] ≈ uo[nx, 2:ny-1, 2] .- uo[nx-1, 2:ny-1, 2]
    @test ωo[2:nx-1, 2:ny-1] ≈ vorticity(uo)[2:nx-1, 2:ny-1]

    ## scalar fields: the scalar is the default
    field = ScalarField(sim; κ = 0.05, initial = (i, j) -> i / nx)
    df = field2d(field)
    @test df.label == "scalar φ"
    @test df.values[.!solid] ≈ scalar(field)[.!solid]

    ## a slice of a 3D field; w = sin(2π i / n) gives the vorticity ω_y = -∂w/∂x
    n = (10, 6, 8)
    sim3 = Simulation(D3Q19(), n; collision = BGK(ν = 0.1), T = Float64,
                      velocity = (i, j, k) -> (0.0, 0.0, 0.01 * sin(2π * i / n[1])))
    w = velocity(sim3)[:, :, :, 3]
    s = field2d(sim3, :vorticity; slice = 2 => 3)
    @test size(s.values) == (n[1], n[3]) && (s.xlabel, s.ylabel) == ("i", "k")
    @test s.label == "vorticity, y component"
    @test s.values ≈ [-(w[mod1(i + 1, n[1]), 3, k] - w[mod1(i - 1, n[1]), 3, k]) / 2 for i in 1:n[1], k in 1:n[3]]
    @test size(field2d(sim3).values) == (n[1], n[2])       # the middle plane normal to the third axis
    ## v = sin(2π i / n) gives ω_z = ∂v/∂x, and w = sin(2π j / n) gives ω_x = ∂w/∂y
    c(f, k, m) = (f(mod1(k + 1, m)) - f(mod1(k - 1, m))) / 2
    sim3z = Simulation(D3Q19(), n; collision = BGK(ν = 0.1), T = Float64,
                       velocity = (i, j, k) -> (0.0, 0.01 * sin(2π * i / n[1]), 0.01 * sin(2π * j / n[2])))
    u3 = velocity(sim3z)
    sz = field2d(sim3z, :vorticity; slice = 3 => 2)
    @test sz.label == "vorticity, z component"
    @test sz.values ≈ [c(i2 -> u3[i2, j, 2, 2], i, n[1]) for i in 1:n[1], j in 1:n[2]]
    sx = field2d(sim3z, :vorticity; slice = 1 => 5)
    @test sx.values ≈ [c(j2 -> u3[5, j2, k, 3], j, n[2]) - c(k2 -> u3[5, j, k2, 2], k, n[3]) for j in 1:n[2], k in 1:n[3]]
    @test field2d(sim3, :uz; slice = 1 => 4).values ≈ w[4, :, :]

    ## two-phase flow: the phase field by default, and the flow quantities
    kw = (; density = (10, 1), viscosity = (0.1, 0.1), surface_tension = 1e-3, width = 4, mobility = 0.02)
    tp = TwoPhase(D2Q9(), (nx, ny); kw..., solid = wall, phase = (i, j) -> i < nx / 2 ? 1.0 : 0.0)
    fluid = .!issolid(tp)
    @test field2d(tp).values[fluid] ≈ scalar(tp)[fluid]
    @test field2d(tp, :pressure).values[fluid] ≈ pressure(tp)[fluid]
    @test field2d(tp, :density).values[fluid] ≈ density(tp)[fluid]
    @test size(field2d(tp, :vorticity).values) == (nx, ny)
    pf = PhaseField(D2Q9(), (nx, ny); mobility = 0.05, width = 4, solid = wall)
    @test field2d(pf).values[fluid] ≈ scalar(pf)[fluid]
    @test_throws ArgumentError field2d(pf, :speed)

    @test_throws ArgumentError field2d(sim, :temperature)
    @test_throws ArgumentError field2d(sim, :uz)
    @test_throws ArgumentError field2d(field, :speed)
    @test_throws ArgumentError field2d(sim; slice = 3 => 1)
    @test_throws ArgumentError field2d(sim3; slice = 4 => 1)
    @test_throws ArgumentError field2d(sim3; slice = 1 => 11)
    @test_throws ArgumentError field2d(sim3; slice = (1, 2))
    @test_throws ArgumentError field2d(sim; coordinates = Grid((nx, ny + 1)))
    @test_throws ArgumentError field2d(sim; outline = Sphere((1.0, 1.0, 1.0), 1.0))
    @test_throws ArgumentError field2d(sim; outline = :yes)
    @test_throws ArgumentError field2d(velocity(sim))
end

# Plots is a test dependency (`[extras]`). `import`, not `using`: Plots exports `density` too, which would
# make `density` ambiguous in the test files that run after this one.
const HAS_PLOTS = try
    ENV["GKSwstype"] = "100"   # GR without a display
    @eval import Plots
    true
catch
    false
end

if HAS_PLOTS
    @testset "Plots extension" begin
        @test Base.get_extension(LatticeBoltzmann, :LatticeBoltzmannPlotsExt) !== nothing
        nx, ny = 12, 8
        grid = Grid((nx, ny); spacing = 0.5)
        disk = Sphere((3.0, 2.0), 0.8)
        sim = Simulation(D2Q9(), (nx, ny); collision = BGK(ν = 0.1), shape = disk, grid,
                         solid = (i, j) -> j == 1 || j == ny, force = (1e-5, 0.0))
        step!(sim, 5)

        ## a heatmap of the field (transposed for Plots) and the outline of the shape on top
        p = Plots.heatmap(sim, :vorticity; coordinates = grid, outline = disk)
        sp = p[1]
        @test length(sp.series_list) == 2
        @test sp.series_list[1][:seriestype] === :heatmap
        @test size(sp.series_list[1][:z]) == (ny, nx)
        @test sp.series_list[2][:seriestype] === :contour
        @test sp[:xaxis][:lims] == (0.0, nx * 0.5) && sp[:yaxis][:lims] == (0.0, ny * 0.5)
        @test sp[:title] == "vorticity ω"
        ## the vorticity is centred on zero
        @test sp[:clims][1] == -sp[:clims][2] < 0

        ## the default field, other series types, a scalar field, a slice of a 3D field; drawn by GR
        file = joinpath(mktempdir(), "plot.png")
        for q in (Plots.plot(sim), Plots.contourf(sim, :pressure; outline = false),
                  Plots.heatmap(ScalarField(sim; κ = 0.05, initial = (i, j) -> i)),
                  Plots.heatmap(Simulation(D3Q19(), (6, 5, 4); collision = BGK(ν = 0.1)), :speed; slice = 1 => 2))
            Plots.savefig(q, file)
            @test filesize(file) > 0
        end
        @test length(Plots.plot(sim; outline = false)[1].series_list) == 1
        @test isempty(Test.detect_ambiguities(Base.get_extension(LatticeBoltzmann, :LatticeBoltzmannPlotsExt)))

        ## a GIF while the simulation runs: the first frame is the current state
        path = joinpath(mktempdir(), "run.gif")
        g = Plots.gif(sim, :speed, path; frames = 3, every = 2, coordinates = grid)
        @test g isa Plots.AnimatedGif && filesize(path) > 0
        @test sim.nsteps == 5 + 2 * 2
        calls = Ref(0)
        Plots.gif(sim, :ux, path; frames = 2) do s
            calls[] += 1
            step!(s, 1)
        end
        @test calls[] == 1 && sim.nsteps == 10
        @test_throws ArgumentError Plots.gif(sim, :speed, path; frames = 0)
        @test_throws ArgumentError Plots.gif(sim, :speed, path; every = 0)
    end
elseif get(ENV, "CI", "false") == "true"
    @test HAS_PLOTS
end
