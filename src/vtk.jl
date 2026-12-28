# Output that ParaView can open. Of the VTK XML formats, the uniform grid (ImageData, extension .vti) and
# the index that collects a time series (.pvd) are written by hand, without extra dependencies.

"""
    write_vti(path, sim; grid = Grid(size(sim)), T = Float32, fields = ())
    write_vti(path, tf::ThermalFlow; grid, T = Float32, fields = ())

Write the current density, velocity and solid mask to a VTK ImageData file (`.vti`). The extension
`.vti` is appended to `path` if missing. Returns the path of the file written.

Nodes sit at cell centers, so the values are written as cell data. The arrays are named `density`,
`velocity` (3 components even in 2D, the third being zero) and `solid` (1 for solid). Density and
velocity are zero at solid nodes. The coordinates are set by the origin and spacing of `grid`. For a
simulation on a GPU, the results are copied to the host before writing.

`fields` adds more arrays to the same file, as `name => value` pairs (a `Tuple`, `Vector` or `Dict` of
pairs, or a `NamedTuple`). A value is one of

- a [`ScalarField`](@ref): its scalar ([`scalar`](@ref)), for example a concentration;
- an array of the size of the simulation: a scalar per node;
- an array of size `(size(sim)..., D)`: a vector per node, written with 3 components like `velocity`.

These are written as given, also at solid nodes (a `ScalarField` holds its reference value there, except in
conducting solids; use the `solid` array to mask them). Arrays on a GPU are copied to the host. The names must be unique, must
not be `density`, `velocity` or `solid`, and must not contain the characters `<>&"'`.

The method for a [`ThermalFlow`](@ref) writes the arrays of its `Simulation` and the temperature
([`temperature`](@ref)) as `temperature`, followed by `fields`. Its `grid` defaults to the `Grid` given
to the `ThermalFlow` (for a CAD geometry), otherwise to `Grid(size(tf))`.

```julia
field = ScalarField(sim; κ = 0.05, initial = (i, j) -> i < 8 ? 1 : 0)
write_vti("out.vti", sim; fields = ("concentration" => field, "vorticity" => vorticity(velocity(sim))))

tf = ThermalFlow(sim; κ = 0.02, initial = 300)
write_vti("thermal.vti", tf)    # density, velocity, solid and temperature
```
"""
function write_vti(path::AbstractString, sim::Simulation{D}; grid::Grid{D} = Grid(size(sim)),
                   T::Type{<:Union{Float32,Float64}} = Float32, fields = ()) where {D}
    size(grid) == size(sim) ||
        throw(ArgumentError("the size of grid $(size(grid)) does not match the size of the simulation $(size(sim))"))
    extra = _vtk_fields(fields, size(sim), T)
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
    arrays = (("density", 1, ρout), ("velocity", 3, uout), ("solid", 1, UInt8.(vec(solid))), extra...)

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

function write_vti(path::AbstractString, tf::ThermalFlow{D}; grid::Grid{D} = _vtk_grid(tf),
                   T::Type{<:Union{Float32,Float64}} = Float32, fields = ()) where {D}
    return write_vti(path, tf.flow; grid, T, fields = ("temperature" => temperature(tf), _vtk_pairs(fields)...))
end

_vtk_grid(tf::ThermalFlow) = tf.grid isa Grid ? tf.grid : Grid(size(tf))

_vtk_pairs(p::Pair) = (p,)
_vtk_pairs(fields::AbstractDict) = collect(fields)
_vtk_pairs(fields::NamedTuple) = collect(pairs(fields))
_vtk_pairs(fields) = fields

# The extra arrays of `write_vti` as `(name, components, host array)`, checked and converted to `T`.
function _vtk_fields(fields, dims::NTuple{D,Int}, ::Type{T}) where {D,T}
    out = Tuple{String,Int,Array{T}}[]
    names = Set(("density", "velocity", "solid"))
    for p in _vtk_pairs(fields)
        p isa Pair || throw(ArgumentError("fields must be name => value pairs, got $(repr(p))"))
        name = string(first(p))
        isempty(name) && throw(ArgumentError("the name of a field cannot be empty"))
        isvalid(name) && !any(c -> c in "<>&\"'\ufffe\uffff" || iscntrl(c), name) || throw(ArgumentError(
            "the name of a field must be valid UTF-8 without the characters <>&\"' or control characters: $(repr(name))"))
        name in names && throw(ArgumentError("the name $(repr(name)) is used twice or is reserved " *
            "(density, velocity and solid are always written, temperature for a ThermalFlow)"))
        push!(names, name)
        push!(out, _vtk_field(name, last(p), dims, T))
    end
    return out
end

_vtk_field(name, field::ScalarField, dims, ::Type{T}) where {T} = _vtk_field(name, scalar(field), dims, T)
function _vtk_field(name, value::AbstractArray, dims::NTuple{D,Int}, ::Type{T}) where {D,T}
    eltype(value) <: Real || throw(ArgumentError("the values of the field $name must be real numbers, got $(eltype(value))"))
    size(value) in (dims, (dims..., D)) || throw(ArgumentError(
        "the size $(size(value)) of the field $name does not match the simulation: give an array of size " *
        "$dims (a scalar per node) or $((dims..., D)) (a vector per node)"))
    a = value isa Array ? value : Array(value)   # copy from a GPU before indexing
    if size(a) == dims
        return (name, 1, T.(vec(a)))
    else
        v = zeros(T, 3, prod(dims))
        for d in 1:D, (k, I) in enumerate(CartesianIndices(dims))
            v[d, k] = T(a[I, d])
        end
        return (name, 3, v)
    end
end
_vtk_field(name, value, dims, ::Type{T}) where {T} = throw(ArgumentError(
    "the field $name must be an array or a ScalarField, got $(typeof(value))"))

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
