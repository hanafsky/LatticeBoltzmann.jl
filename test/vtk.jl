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

        @testset "extra fields" begin
            dims = (6, 5)
            sim = Simulation(D2Q9(), dims; collision = BGK(ν = 0.1), T = Float64,
                             solid = (i, j) -> j == 1, velocity = (i, j) -> (0.01 * i, -0.002 * j))
            field = ScalarField(sim; κ = 0.05, reference = 2.0, initial = (i, j) -> 1 + 0.1 * i + 0.01 * j)
            s = [0.5 * i - j for i in 1:dims[1], j in 1:dims[2]]
            v = cat(fill(0.25, dims...), fill(-0.5, dims...); dims = 3)
            path = write_vti(joinpath(dir, "fields"), sim;
                             fields = ("concentration" => field, :s => s, "vec" => v, "mask" => issolid(sim)))
            r = read_vti(path)
            ## The extra arrays follow the three of the Simulation, in the order given
            @test [m[1] for m in eachmatch(r"Name=\"(\w+)\"", r.text)] ==
                  ["density", "velocity", "solid", "concentration", "s", "vec", "mask"]
            @test occursin("""<CellData Scalars="density" Vectors="velocity">""", r.text)
            ncomp, c = r.arrays["concentration"]
            ## Written as given, also at solid nodes (where the field holds its reference value)
            @test ncomp == 1 && eltype(c) == Float32 && c == Float32.(vec(scalar(field)))
            @test all(c[vec(issolid(sim))] .== 2)
            @test r.arrays["s"] == (1, Float32.(vec(s)))
            ncomp, w = r.arrays["vec"]
            @test ncomp == 3 && reshape(w, 3, :) == repeat(Float32[0.25, -0.5, 0], 1, prod(dims))
            @test r.arrays["mask"] == (1, Float32.(vec(issolid(sim))))
            ## The arrays of the Simulation are unchanged by the extra ones
            r0 = read_vti(write_vti(joinpath(dir, "nofields"), sim))
            for name in ("density", "velocity", "solid")
                @test r.arrays[name] == r0.arrays[name]
            end
            ## Double precision, a single pair, a NamedTuple and a Dict
            r64 = read_vti(write_vti(joinpath(dir, "fields64"), sim; T = Float64, fields = "s" => s))
            @test r64.arrays["s"] == (1, vec(s))
            @test read_vti(write_vti(joinpath(dir, "nt"), sim; fields = (c = field,))).arrays["c"][2] == c
            @test read_vti(write_vti(joinpath(dir, "dict"), sim; fields = Dict("c" => field))).arrays["c"][2] == c
            ## Empty fields give the same bytes as no fields
            @test read(write_vti(joinpath(dir, "empty"), sim; fields = ())) == read(joinpath(dir, "nofields.vti"))
            ## Rejected: reserved or repeated names, unsafe names, wrong sizes and values that are not arrays
            bad(fields) = write_vti(joinpath(dir, "bad"), sim; fields)
            @test_throws ArgumentError bad(("density" => s,))
            @test_throws ArgumentError bad(("s" => s, :s => s))
            @test_throws ArgumentError bad(("a<b" => s,))
            @test_throws ArgumentError bad(("" => s,))
            @test_throws ArgumentError bad(("a\uffff" => s,))
            @test_throws ArgumentError bad(("a\nb" => s,))
            @test_throws ArgumentError bad((String([0x61, 0xff]) => s,))
            @test_throws ArgumentError bad(("s" => fill("x", dims),))
            @test_throws ArgumentError bad(("s" => zeros(5, 6),))
            @test_throws ArgumentError bad(("s" => zeros(6, 5, 3),))
            @test_throws ArgumentError bad(("s" => 1.0,))
            @test_throws ArgumentError bad((s,))
            @test_throws ArgumentError bad(("s" => ScalarField(D2Q5(), (4, 4); κ = 0.1),))
            @test !isfile(joinpath(dir, "bad.vti"))
            ## 3D: a vector field per node
            sim3 = Simulation(D3Q19(), (3, 4, 5); collision = BGK(ν = 0.1))
            v3 = reshape(collect(1.0:180.0), 3, 4, 5, 3)
            r3 = read_vti(write_vti(joinpath(dir, "fields3"), sim3; fields = ("v" => v3,)))
            @test r3.arrays["v"] == (3, vec(permutedims(Float32.(v3), (4, 1, 2, 3))))
        end

        @testset "ThermalFlow" begin
            dims = (8, 6)
            sim = Simulation(D2Q9(), dims; collision = TRT(ν = 0.05), T = Float64,
                             solid = (i, j) -> j == 1 || j == dims[2], force = zeros(dims..., 2))
            tf = ThermalFlow(sim; κ = 0.05, gravity = (0, -1e-5), T_ref = 300.0,
                             initial = (i, j) -> 300 + 0.5 * i,
                             boundaries = (((i, j) -> j == 1) => WallTemperature(305.0),
                                           ((i, j) -> j == dims[2]) => WallTemperature(300.0)))
            step!(tf, 3)
            grid = Grid(dims; origin = (1.0, 2.0), spacing = 0.5)
            r = read_vti(write_vti(joinpath(dir, "thermal"), tf; grid, T = Float64))
            @test [m[1] for m in eachmatch(r"Name=\"(\w+)\"", r.text)] ==
                  ["density", "velocity", "solid", "temperature"]
            @test r.arrays["temperature"] == (1, vec(temperature(tf)))
            @test r.origin[1:2] == [1.0, 2.0] && r.spacing == [0.5, 0.5, 0.5]
            ## The same as writing the Simulation with the temperature as an extra field
            rs = read_vti(write_vti(joinpath(dir, "thermal_sim"), sim; grid, T = Float64,
                                    fields = ("temperature" => tf.field,)))
            @test r.arrays == rs.arrays
            ## More fields after the temperature; the name temperature is taken
            r2 = read_vti(write_vti(joinpath(dir, "thermal2"), tf; fields = ("rise" => temperature(tf) .- 300,)))
            @test r2.arrays["rise"][2] ≈ Float32.(vec(temperature(tf) .- 300))
            @test r2.origin[1:2] == [0.0, 0.0]
            @test_throws ArgumentError write_vti(joinpath(dir, "bad"), tf; fields = ("temperature" => tf.field,))
            @test_throws ArgumentError write_vti(joinpath(dir, "bad"), tf; grid = Grid(dims .+ 1))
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
