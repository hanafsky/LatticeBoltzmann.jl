# The Plots extension (ext/LatticeBoltzmannPlotsExt.jl). `import`, not `using`: Plots exports `density`
# too. In a module of its own, like the Makie tests.
module PlotsExtensionTest

using LatticeBoltzmann, Test
using LatticeBoltzmann: Sphere
ENV["GKSwstype"] = "100"   # GR without a display
import Plots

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
end # module
