# ParaViewで開ける出力。VTKのXML形式のうち、一様な格子(ImageData、拡張子 .vti)と、
# 時系列をまとめる索引(.pvd)を自前で書く。依存パッケージは使わない。

"""
    write_vti(path, sim; grid = Grid(size(sim)), T = Float32)

現在の密度・速度・固体の印を、VTKのImageData(`.vti`)に書く。`path` の拡張子が `.vti` で
なければ付ける。書いたファイルのパスを返す。

節点はセルの中心にあるので、値はセルのデータとして書く。配列の名前は `density`、`velocity`
(2Dでも3成分で、第3成分はゼロ)、`solid`(固体なら1)。固体節点の密度と速度はゼロにする。
座標は `grid` の原点と格子幅で決まる。GPUの計算では、結果をホストに写してから書く。
"""
function write_vti(path::AbstractString, sim::Simulation{D}; grid::Grid{D} = Grid(size(sim)),
                   T::Type{<:Union{Float32,Float64}} = Float32) where {D}
    size(grid) == size(sim) ||
        throw(ArgumentError("grid の節点数 $(size(grid)) が計算領域 $(size(sim)) と一致しません"))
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
        ## 生のバイト列。各配列の前に、そのバイト数を UInt64 で置く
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

時系列の索引(`.pvd`)を書く。`files` は `write_vti` が書いたファイル、`times` はそれぞれの時刻。
ParaViewでこの1つを開けば、全ステップを時間つきで読める。ファイルは `path` からの相対パスで
記録する。
"""
function write_pvd(path::AbstractString, files, times)
    length(files) == length(times) ||
        throw(ArgumentError("files と times の長さが違います"))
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
