# Output that ParaView can open. Of the VTK XML formats, the uniform grid (ImageData, extension .vti) and
# the index that collects a time series (.pvd) are written by hand, without extra dependencies.

"""
    write_vti(path, sim; grid = Grid(size(sim)), T = Float32)

Write the current density, velocity and solid mask to a VTK ImageData file (`.vti`). The extension
`.vti` is appended to `path` if missing. Returns the path of the file written.

Nodes sit at cell centers, so the values are written as cell data. The arrays are named `density`,
`velocity` (3 components even in 2D, the third being zero) and `solid` (1 for solid). Density and
velocity are zero at solid nodes. The coordinates are set by the origin and spacing of `grid`. For a
simulation on a GPU, the results are copied to the host before writing.
"""
function write_vti(path::AbstractString, sim::Simulation{D}; grid::Grid{D} = Grid(size(sim)),
                   T::Type{<:Union{Float32,Float64}} = Float32) where {D}
    size(grid) == size(sim) ||
        throw(ArgumentError("the size of grid $(size(grid)) does not match the size of the simulation $(size(sim))"))
    endswith(path, ".vti") || (path *= ".vti")
    mkpath(dirname(abspath(path)))
    solid = issolid(sim)
    ρ, u = density(sim), velocity(sim)
    n = length(solid)
    ρout = T[solid[k] ? zero(T) : T(ρ[k]) for k in 1:n]
    uout = zeros(T, 3, n)
    for d in 1:D, (k, I) in enumerate(CartesianIndices(solid))
        solid[I] || (uout[d, k] = T(u[I, d]))
    end
    arrays = (("density", 1, ρout), ("velocity", 3, uout), ("solid", 1, UInt8.(vec(solid))))

    ext = ntuple(d -> d <= D ? size(sim)[d] : 0, 3)
    origin = ntuple(d -> d <= D ? Float64(grid.origin[d]) : 0.0, 3)
    h = Float64(grid.spacing)
    extent = join(("0 $(e)" for e in ext), " ")
    open(path, "w") do io
        println(io, """<?xml version="1.0"?>""")
        println(io, """<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian" header_type="UInt64">""")
        println(io, """  <ImageData WholeExtent="$extent" Origin="$(join(origin, " "))" Spacing="$h $h $h">""")
        println(io, """    <Piece Extent="$extent">""")
        println(io, """      <CellData Scalars="density" Vectors="velocity">""")
        offset = 0
        for (name, ncomp, data) in arrays
            println(io, """        <DataArray type="$(_vtk_type(eltype(data)))" Name="$name" """,
                    """NumberOfComponents="$ncomp" format="appended" offset="$offset"/>""")
            offset += sizeof(UInt64) + sizeof(data)
        end
        println(io, "      </CellData>")
        println(io, "    </Piece>")
        println(io, "  </ImageData>")
        ## Raw bytes. Each array is preceded by its byte count as a UInt64
        print(io, """  <AppendedData encoding="raw">\n   _""")
        for (_, _, data) in arrays
            write(io, htol(UInt64(sizeof(data))))
            write(io, htol.(data))
        end
        println(io, "\n  </AppendedData>")
        println(io, "</VTKFile>")
    end
    return path
end

_vtk_type(::Type{Float32}) = "Float32"
_vtk_type(::Type{Float64}) = "Float64"
_vtk_type(::Type{UInt8}) = "UInt8"

"""
    write_pvd(path, files, times)

Write the index of a time series (`.pvd`). `files` are files written by `write_vti` and `times` their
times. Opening this one file in ParaView loads all steps with their times. The files are recorded as
paths relative to `path`.
"""
function write_pvd(path::AbstractString, files, times)
    length(files) == length(times) ||
        throw(ArgumentError("files and times have different lengths"))
    endswith(path, ".pvd") || (path *= ".pvd")
    base = dirname(abspath(path))
    open(path, "w") do io
        println(io, """<?xml version="1.0"?>""")
        println(io, """<VTKFile type="Collection" version="1.0" byte_order="LittleEndian">""")
        println(io, "  <Collection>")
        for (file, t) in zip(files, times)
            rel = replace(relpath(abspath(file), base), '\\' => '/')
            println(io, """    <DataSet timestep="$(Float64(t))" part="0" file="$rel"/>""")
        end
        println(io, "  </Collection>")
        println(io, "</VTKFile>")
    end
    return path
end

export write_vti, write_pvd
