# VTK output. Read the written files back with our own reader and check their contents.
using LatticeBoltzmann, Test

@testset "VTK output" begin
    ## Read a .vti back: the XML header and the raw bytes after it
    function read_vti(path)
        data = read(path)
        text = String(copy(data))
        mark = findfirst("<AppendedData encoding=\"raw\">", text)
        start = findnext(==(UInt8('_')), data, last(mark)) + 1
        arrays = Dict{String,Any}()
        for m in eachmatch(r"<DataArray type=\"(\w+)\" Name=\"(\w+)\" NumberOfComponents=\"(\d)\" format=\"appended\" offset=\"(\d+)\"/>", text)
            T = Dict("Float32" => Float32, "Float64" => Float64, "UInt8" => UInt8)[m[1]]
            at = start + parse(Int, m[4])
            nbytes = Int(reinterpret(UInt64, data[at:at+7])[1])
            arrays[m[2]] = (parse(Int, m[3]), collect(reinterpret(T, data[at+8:at+7+nbytes])))
        end
        extent = parse.(Int, split(match(r"WholeExtent=\"([^\"]+)\"", text)[1]))
        origin = parse.(Float64, split(match(r"Origin=\"([^\"]+)\"", text)[1]))
        spacing = parse.(Float64, split(match(r"Spacing=\"([^\"]+)\"", text)[1]))
        return (; arrays, extent, origin, spacing, text)
    end

    mktempdir() do dir
        @testset "$(nameof(typeof(lat)))" for lat in (D2Q9(), D3Q19())
            D = spacedim(lat)
            dims = ntuple(d -> 4 + d, D)
            sim = Simulation(lat, dims; collision = BGK(ν = 0.1), T = Float64,
                             solid = (I...) -> I[D] == 1,
                             density = (I...) -> 1 + 0.01 * I[1],
                             velocity = (I...) -> ntuple(d -> 0.001 * (d + I[1]), D))
            grid = Grid(dims; origin = ntuple(d -> 0.5d, D), spacing = 0.25)
            path = write_vti(joinpath(dir, "out$D"), sim; grid)
            @test path == joinpath(dir, "out$D.vti") && isfile(path)
            r = read_vti(path)
            @test r.extent == [0, dims[1], 0, dims[2], 0, D == 3 ? dims[3] : 0]
            @test r.origin[1:D] == [0.5d for d in 1:D] && r.spacing == [0.25, 0.25, 0.25]
            n = prod(dims)
            solid = issolid(sim)
            ncomp, ρ = r.arrays["density"]
            @test ncomp == 1 && eltype(ρ) == Float32 && length(ρ) == n
            @test ρ ≈ vec(ifelse.(solid, 0, density(sim)))
            ncomp, u = r.arrays["velocity"]
            @test ncomp == 3 && length(u) == 3n
            u = reshape(u, 3, dims...)
            for d in 1:D
                @test u[d, ntuple(_ -> :, D)...] ≈ ifelse.(solid, 0, selectdim(velocity(sim), D + 1, d))
            end
            D == 2 && @test all(iszero, u[3, :, :])
            @test r.arrays["solid"] == (1, UInt8.(vec(solid)))
            ## Double precision can be written too
            r64 = read_vti(write_vti(joinpath(dir, "out64_$D.vti"), sim; T = Float64))
            @test r64.arrays["density"][2] == vec(ifelse.(solid, 0, density(sim)))
            @test_throws ArgumentError write_vti(joinpath(dir, "bad"), sim; grid = Grid(dims .+ 1))
        end

        @testset "time series" begin
            sim = Simulation(D2Q9(), (6, 6); collision = BGK(ν = 0.1), force = (1e-5, 0))
            files = String[]
            for k in 0:2
                push!(files, write_vti(joinpath(dir, "series", "t$k"), sim))
                step!(sim, 5)
            end
            pvd = write_pvd(joinpath(dir, "series"), files, (0, 5, 10))
            text = read(pvd, String)
            @test pvd == joinpath(dir, "series.pvd")
            @test occursin("""<DataSet timestep="5.0" part="0" file="series/t1.vti"/>""", text)
            @test count("<DataSet", text) == 3
            @test_throws ArgumentError write_pvd(joinpath(dir, "x"), files, (0, 1))
        end
    end
end
