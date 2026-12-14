# 52. 他のツールの STL から geom.json を作る(issue #154)

`read_geometry` が読むのは、`geom.json` と領域ごとの STL で、全領域を合わせた面が「頂点の座標が
ビット単位で一致する」閉じた面になっているものだけである。build123d から `lbm_export.py export` で
書き出せばそうなるが、Gmsh や snappyHexMesh 向けの STL(1つのファイルに solid が領域ごとに並ぶ
multi-solid ASCII STL)、面(パッチ)ごとに別々のファイルにした STL はどうか。

ここでは、

1. いまの `read_geometry` にそうした STL を通すとどうなるかを確かめ、
2. 新しく足した `uv run python/lbm_export.py import`(頂点の溶接、T 字の継ぎ目の分割、閉じているかの
   検査、穴の位置と大きさの報告)で `geom.json` を作り、
3. build123d から作った既存の形(`test/data/channel_cylinder`)と同じ設定で流れを計算して比べる。

**結論を先に書く**:

- 他のツールの STL がそのまま読めない一番の理由は、`geom.json` が無く、multi-solid STL の solid 名
  (領域名)を `read_geometry` が使えないことだった。Gmsh(4.11、OpenCASCADE の形)の multi-solid STL
  は、それ自体は閉じていて(頂点は 16 桁で書かれ、パッチの境目で一致)、向きも外向きだった。
  build123d(OCCT)で面を1枚ずつ別々に三角形化しても、境目の頂点は一致した(別に確かめた。この
  ノートには含めない)。
- 面ごとに桁数の違う書き方をすると(ある領域だけ `%e` の 7 桁など)、境目の頂点がずれて
  `read_geometry` は「閉じていない」とだけ言って止まる。パッチごとに別々に三角形化して境目の分割が
  違う(T 字の継ぎ目)場合も同じ。
- `import` は、既定の公差(形の大きさの 1e-6 倍)で 7 桁のずれを溶接し、直線の境目の T 字は三角形を
  分割して閉じる。曲線の境目で分割の数が違う場合(粗い円柱と細かい壁)は、2 つの多角形の間に幅のある
  すき間が残るので閉じず、穴の位置・大きさ・幅を報告する。境目に沿った辺が幅より十分長ければ、幅より
  少し大きい `--weld-tol` で閉じる(頂点がその距離まで動く)。辺が幅より短いと溶接では閉じないので、
  その旨を報告する(境目を同じ分割でメッシュし直すしかない)。
- 向きの逆な領域は名前を挙げて `--flip` を勧め、欠けたパッチは幅の大きな穴として報告する。
- `import` で作った形は、build123d の形と同じ手順(`read_geometry` → `Grid` → `Simulation`)で流れが
  計算できた。同じ三角形から作った場合は固体節点も抗力係数も一致した。Gmsh で作り直した形
  (円周 64 分割、三角形 10336 個)では、固体節点は一致し、抗力係数は 0.07 % 違った(下の表)。

````julia
using LatticeBoltzmann
using Printf

const REPO = dirname(@__DIR__)
const PY = joinpath(REPO, "python", "lbm_export.py")
const FIXTURE = joinpath(REPO, "test", "data", "channel_cylinder")
const WORK = mktempdir()

# 一時ディレクトリの場所は出力に出さない
hide(s) = replace(s, WORK => "<work>", realpath(WORK) => "<work>")
showerr(f) = try
    f()
    println("(読めた)")
catch e
    println(hide(sprint(showerror, e)))
end

# lbm_export.py を uv で呼び、出力(標準出力とエラー)と終了の状態を表示する
function lbm(args...)
    out, err = IOBuffer(), IOBuffer()
    p = run(pipeline(ignorestatus(`uv run -q $PY $args`); stdout = out, stderr = err))
    print(hide(String(take!(out)) * String(take!(err))))
    println(success(p) ? "(成功)" : "(失敗: 何も書かない)")
    return nothing
end
````

## 1. 他のツールの出力をまねる

既存のフィクスチャ(build123d で作った円柱入りのチャネル、領域は inlet、outlet、cylinder、wall)の
三角形を、snappyHexMesh 向けの multi-solid ASCII STL として書き直す。数の書き方は solid ごとに選べる
ようにして、「ある領域だけ桁数が少ない」ツールをまねる。

````julia
fixture = read_geometry(FIXTURE)
println(fixture)

triangles(r) = [ntuple(k -> r.mesh.vertices[f[k]], 3) for f in r.mesh.faces]
solids = [r.name => triangles(r) for r in fixture.regions]

# Float64 の最短表記(Float32 の値を正確に表す)
exact(x) = string(x)
# %e(有効数字 7 桁)。多くの STL の書き手が使う
e7(x) = @sprintf("%.6e", x)

function write_solids(path, solids; format = Dict{String,Function}())
    open(path, "w") do io
        for (name, tris) in solids
            fmt = get(format, name, exact)
            println(io, "solid ", name)
            for t in tris
                println(io, "  facet normal 0 0 0\n    outer loop")
                foreach(p -> println(io, "      vertex ", join(fmt.(p), " ")), t)
                println(io, "    endloop\n  endfacet")
            end
            println(io, "endsolid ", name)
        end
    end
    return path
end

# 手で書く最小の geom.json(read_geometry が読むキーだけ)
function minimal_geom(dir, regions)
    entries = join((@sprintf("""    {"name": "%s", "kind": "%s", "file": "%s"}""", r...) for r in regions), ",\n")
    write(joinpath(dir, "geom.json"), """
        {"format": "lbm-geom", "format_version": 1, "unit": "m", "unit_to_m": 1.0,
         "interior": "fluid",
         "regions": [
        $entries
         ]}
        """)
    return dir
end

kindof(name) = name in ("inlet", "outlet") ? name : "wall"
````

````
CADGeometry("channel_cylinder", 268 triangles, interior = fluid, regions = [inlet::inlet, outlet::outlet, cylinder::wall, wall::wall])

````

## 2. いまの read_geometry に通す

### (a) 領域ごとの ASCII STL と手書きの geom.json(頂点はそろっている)

1 領域 1 ファイルで、どのファイルも同じ書き方(正確な値)なら、`read_geometry` は ASCII STL も
読めるし、`geom.json` も最小限のキーで足りる。

````julia
dir_a = mkpath(joinpath(WORK, "a"))
for (name, tris) in solids
    write_solids(joinpath(dir_a, name * ".stl"), [name => tris])
end
minimal_geom(dir_a, [(name, kindof(name), name * ".stl") for (name, _) in solids])
showerr(() -> read_geometry(dir_a))
````

````
(読めた)

````

### (b) inlet と cylinder だけ 7 桁で書いたもの

境目の頂点が 1e-7 程度ずれる。`read_geometry` は止まるが、どこが閉じていないのかは分からない。

````julia
dir_b = mkpath(joinpath(WORK, "b"))
for (name, tris) in solids
    write_solids(joinpath(dir_b, name * ".stl"), [name => tris];
                 format = Dict("inlet" => e7, "cylinder" => e7))
end
minimal_geom(dir_b, [(name, kindof(name), name * ".stl") for (name, _) in solids])
showerr(() -> read_geometry(dir_b))
````

````
ArgumentError: the mesh of all regions together is not watertight: <work>/b. `uv run python/lbm_export.py check DIR` lists the holes with their position and size; for STL files of another tool, make the directory with `uv run python/lbm_export.py import`, which welds nearly coincident vertices

````

### (c) multi-solid STL を 1 つの領域として

頂点がそろっていれば 1 つの領域としては読めるが、solid 名は捨てられるので、inlet を名前で
選べない。

````julia
dir_c = mkpath(joinpath(WORK, "c"))
write_solids(joinpath(dir_c, "channel.stl"), solids)
minimal_geom(dir_c, [("wall", "wall", "channel.stl")])
g_c = read_geometry(dir_c)
println(g_c)
showerr(() -> region_nodes(g_c, Grid(g_c; spacing = 0.01), "inlet"))
````

````
CADGeometry("", 268 triangles, interior = fluid, regions = [wall::wall])
ArgumentError: no region "inlet"; available regions: wall

````

### (d) geom.json が無い

案内を足した(`import` を使う)。

````julia
showerr(() -> read_geometry(mkpath(joinpath(WORK, "d"))))
````

````
ArgumentError: geom.json not found: <work>/d/geom.json. Write it with python/lbm_export.py: `export` for a build123d / STEP shape, `import` for STL files of another tool (one file per patch, or a multi-solid ASCII STL whose solid names are the region names)

````

## 3. import で geom.json を作る

### (a) 桁数の違う multi-solid STL

既定の溶接の公差は、形の大きさ(座標の絶対値の最大と対角線の長さの大きい方、ここでは 2.25 m)の
1e-6 倍。7 桁で書いたときのずれ(座標の 5e-7 倍以下)はこれで溶接される。

````julia
jitter = write_solids(joinpath(WORK, "channel_jitter.stl"), solids;
                      format = Dict("inlet" => e7, "cylinder" => e7))
imported = joinpath(WORK, "imported")
lbm("import", jitter, "-o", imported, "--unit", "m", "--kind", "inlet=inlet", "--kind", "outlet=outlet")
g_imp = read_geometry(imported)
println(g_imp)
````

````
<work>/imported/geom.json: 268 triangles, unit m
  inlet        inlet      1 faces,       2 triangles, area 0.082
  outlet       outlet     1 faces,       2 triangles, area 0.082
  cylinder     wall       1 faces,     126 triangles, area 0.0628058
  wall         wall       1 faces,     138 triangles, area 2.66832
  welded 129 vertices (tolerance 2.25e-06, largest move 6.32e-08), split 0 triangles at T-junctions
(成功)
CADGeometry("channel_jitter", 268 triangles, interior = fluid, regions = [inlet::inlet, outlet::outlet, cylinder::wall, wall::wall])

````

溶接の公差を極端に小さくすると、境目が「穴」として報告される(幅はずれの大きさ)。

````julia
lbm("import", jitter, "-o", joinpath(WORK, "bad"), "--unit", "m", "--weld-tol", "1e-12")
````

````
error: the mesh is not watertight: unmatched directed edges: 252, repeated directed edges: 0 (268 triangles).
4 hole(s) (loops of edges that belong to only one triangle), largest first:
  - around (0.189593, 0.190344, 0): 96 edges, extent (0.0999378, 0.099969, 0), perimeter 0.47852, width 6.32e-08; next to regions cylinder, wall
  - around (0.189593, 0.190344, 0.2): 96 edges, extent (0.0999378, 0.099969, 0), perimeter 0.47852, width 6.32e-08; next to regions cylinder, wall
  - around (0.233301, 0.230899, 0.2): 30 edges, extent (0.0462635, 0.0498602, 0), perimeter 0.149538, width 5.3e-08; next to regions cylinder, wall
  - around (0.233301, 0.230899, 0): 30 edges, extent (0.0462635, 0.0498602, 0), perimeter 0.149538, width 5.3e-08; next to regions cylinder, wall
  A narrow hole (small width) is usually a seam where the vertices of neighbouring patches do not coincide; a wide one is a missing face.
The widest narrow hole listed is 6.32e-08 across (the weld tolerance is 1e-12). If the patches are meant to meet there, a --weld-tol a little larger than that may close it, e.g. --weld-tol 9.5e-08 (vertices then move by up to that distance).
(失敗: 何も書かない)

````

### (b) Gmsh の STL

同じ形を Gmsh で作り直す(`python/examples/channel_cylinder.geo`。物理面の名前が solid 名になる)。
円柱の側面は曲率で細かくし、円周をおよそ 64 分割にする。Gmsh が無ければこの節は飛ばす。

````julia
have_gmsh = Sys.which("gmsh") !== nothing
geo = joinpath(REPO, "python", "examples", "channel_cylinder.geo")
function gmsh_stl(geo, stl)
    run(pipeline(`gmsh $geo -2 -format stl -o $stl`; stdout = devnull))
    return stl
end
if have_gmsh
    gmsh_file = gmsh_stl(geo, joinpath(WORK, "channel_gmsh.stl"))
    println("solid 名: ", join((m[1] for m in eachmatch(r"^solid (.*)$"m, read(gmsh_file, String))), ", "))
    lbm("import", gmsh_file, "-o", joinpath(WORK, "gmsh"), "--unit", "m",
        "--kind", "inlet=inlet", "--kind", "outlet=outlet")
    g_gmsh = read_geometry(joinpath(WORK, "gmsh"))
    println(g_gmsh)
else
    println("gmsh が見つからないので飛ばす")
end
````

````
solid 名: inlet, outlet, cylinder, wall
<work>/gmsh/geom.json: 10336 triangles, unit m
  inlet        inlet      1 faces,      96 triangles, area 0.082
  outlet       outlet     1 faces,      94 triangles, area 0.082
  cylinder     wall       1 faces,    6098 triangles, area 0.062813
  wall         wall       1 faces,    4048 triangles, area 2.66832
  welded 0 vertices (tolerance 2.25e-06, largest move 1.19e-07), split 0 triangles at T-junctions
(成功)
CADGeometry("channel_gmsh", 10336 triangles, interior = fluid, regions = [inlet::inlet, outlet::outlet, cylinder::wall, wall::wall])

````

### (c) パッチごとに分割が違う(T 字の継ぎ目と、曲線の境目)

円柱と inlet を粗いメッシュ(曲率による細分なし。円周は 7 分割)から、outlet と wall を別のメッシュから
取って 1 つの STL にする。inlet の直線の境目では、細かい側の頂点が粗い側の辺の上に乗る(T 字)。
円柱の上下の円では、2 つの側が別の多角形になり、間に幅のあるすき間ができる。

まず、wall を曲率で細かくしたメッシュ(円周 64 分割)から取る。

````julia
function solid_blocks(path)
    text = read(path, String)
    return Dict(m[1] => m.match for m in eachmatch(r"^solid (\S+)\n.*?^endsolid \1\n"ms, text))
end
# geo の設定を書き換えて Gmsh を走らせ、solid ごとの文字列を返す
function gmsh_variant(label, replacements...)
    path = joinpath(WORK, label * ".geo")
    write(path, replace(read(geo, String), replacements...))
    return solid_blocks(gmsh_stl(path, joinpath(WORK, label * ".stl")))
end
if have_gmsh
    coarse = gmsh_variant("coarse", "Mesh.MeshSizeFromCurvature = 64;" => "")
    fine = solid_blocks(gmsh_file)
    mixed = joinpath(WORK, "channel_mixed.stl")
    write(mixed, coarse["inlet"] * coarse["cylinder"] * fine["outlet"] * fine["wall"])
    lbm("import", mixed, "-o", joinpath(WORK, "mixed"), "--unit", "m")
end
````

````
error: the mesh is not watertight: unmatched directed edges: 142, repeated directed edges: 0 (4316 triangles).
4 hole(s) (loops of edges that belong to only one triangle), largest first:
  - around (0.2, 0.2, 0): 64 edges, extent (0.1, 0.1, 0), perimeter 0.314033, width 0.00495; next to regions wall
  - around (0.2, 0.2, 0.2): 64 edges, extent (0.1, 0.1, 0), perimeter 0.314033, width 0.00495; next to regions wall
  - around (0.2, 0.2, 0): 7 edges, extent (0.0950484, 0.0974928, 0), perimeter 0.303719, width 5.9e-05; next to regions cylinder
  - around (0.2, 0.2, 0.2): 7 edges, extent (0.0950484, 0.0974928, 0), perimeter 0.303719, width 5.9e-05; next to regions cylinder
  A narrow hole (small width) is usually a seam where the vertices of neighbouring patches do not coincide; a wide one is a missing face.
Welding is unlikely to close the narrow hole around (0.2, 0.2, 0): it is 0.00495 across, but the edges along it are as short as 0.00491, so a tolerance above its width would also merge neighbouring vertices of the same side. The patches on its two sides probably divide their common border differently (e.g. a curve approximated by different polygons); mesh them with the same divisions along the border, for example by meshing the whole surface at once.
(失敗: 何も書かない)

````

直線の境目の T 字は分割で閉じたが、円の境目は 4 つの穴(上下の円それぞれで、円柱側と壁側)として
残る。幅は 2 つの多角形の間の距離(約 5 mm)。壁側の円周の辺(約 4.9 mm)が幅より短いので、溶接では
閉じない(公差を幅より大きくすると、壁側の頂点どうしが鎖のようにつながって一つになってしまう)。
その旨を報告する。

次に、wall を曲率なしの要素の大きさ 0.03 で作る(円周 11 分割、辺は約 28 mm)。こちらは幅より辺が
長いので、勧められた `--weld-tol` で閉じる(頂点が最大でその距離だけ動く)。

````julia
if have_gmsh
    medium = gmsh_variant("medium", "Mesh.MeshSizeFromCurvature = 64;" => "",
                          "Mesh.MeshSizeMax = 0.05;" => "Mesh.MeshSizeMax = 0.03;")
    write(mixed, coarse["inlet"] * coarse["cylinder"] * medium["outlet"] * medium["wall"])
    lbm("import", mixed, "-o", joinpath(WORK, "mixed"), "--unit", "m")
    lbm("import", mixed, "-o", joinpath(WORK, "mixed"), "--unit", "m", "--weld-tol", "0.0074",
        "--kind", "inlet=inlet", "--kind", "outlet=outlet")
    println(read_geometry(joinpath(WORK, "mixed")))
end
````

````
error: the mesh is not watertight: unmatched directed edges: 36, repeated directed edges: 0 (7762 triangles).
4 hole(s) (loops of edges that belong to only one triangle), largest first:
  - around (0.2, 0.2, 0): 11 edges, extent (0.0979746, 0.0989821, 0), perimeter 0.309906, width 0.00491; next to regions wall
  - around (0.2, 0.2, 0.2): 11 edges, extent (0.0979746, 0.0989821, 0), perimeter 0.309906, width 0.00491; next to regions wall
  - around (0.2, 0.2, 0): 7 edges, extent (0.0950484, 0.0974928, 0), perimeter 0.303719, width 0.00198; next to regions cylinder
  - around (0.2, 0.2, 0.2): 7 edges, extent (0.0950484, 0.0974928, 0), perimeter 0.303719, width 0.00198; next to regions cylinder
  A narrow hole (small width) is usually a seam where the vertices of neighbouring patches do not coincide; a wide one is a missing face.
The widest narrow hole listed is 0.00491 across (the weld tolerance is 2.25e-06). If the patches are meant to meet there, a --weld-tol a little larger than that may close it, e.g. --weld-tol 0.0074 (vertices then move by up to that distance).
(失敗: 何も書かない)
<work>/mixed/geom.json: 7762 triangles, unit m
  inlet        inlet      1 faces,     122 triangles, area 0.082
  cylinder     wall       1 faces,      94 triangles, area 0.0614794
  outlet       outlet     1 faces,     232 triangles, area 0.082
  wall         wall       1 faces,    7314 triangles, area 2.66895
  welded 16 vertices (tolerance 0.0074, largest move 0.00714), split 58 triangles at T-junctions
(成功)
CADGeometry("channel_mixed", 7762 triangles, interior = fluid, regions = [inlet::inlet, cylinder::wall, outlet::outlet, wall::wall])

````

### (d) 向きの逆な領域と、欠けたパッチ

inlet の三角形だけ向きを逆にしたもの、outlet を抜いたもの。

````julia
flipped = write_solids(joinpath(WORK, "channel_flipped.stl"),
                       [name => (name == "inlet" ? [reverse(t) for t in tris] : tris) for (name, tris) in solids])
lbm("import", flipped, "-o", joinpath(WORK, "flipped"), "--unit", "m")
missing_outlet = write_solids(joinpath(WORK, "channel_missing.stl"), filter(s -> s.first != "outlet", solids))
lbm("import", missing_outlet, "-o", joinpath(WORK, "missing"), "--unit", "m")
````

````
error: the mesh is not watertight: unmatched directed edges: 8, repeated directed edges: 4 (268 triangles).
region(s) 'inlet' look reversed: along their border, the triangles run the same way as those of the neighbouring regions.
Reverse the region(s) with --flip inlet (or fix the normals in the tool that made them).
(失敗: 何も書かない)
error: the mesh is not watertight: unmatched directed edges: 4, repeated directed edges: 0 (266 triangles).
1 hole(s) (loops of edges that belong to only one triangle), largest first:
  - around (2.2, 0.205, 0.1): 4 edges, extent (0, 0.41, 0.2), perimeter 1.22, width 0.2; next to regions wall
  A narrow hole (small width) is usually a seam where the vertices of neighbouring patches do not coincide; a wide one is a missing face.
A wide hole is a missing patch or an opening: add the patch to the inputs, or close the surface in the tool that made it.
(失敗: 何も書かない)

````

`--flip inlet` で直る。

````julia
lbm("import", flipped, "-o", joinpath(WORK, "flipped"), "--unit", "m", "--flip", "inlet",
    "--kind", "inlet=inlet", "--kind", "outlet=outlet")
````

````
<work>/flipped/geom.json: 268 triangles, unit m
  inlet        inlet      1 faces,       2 triangles, area 0.082
  outlet       outlet     1 faces,       2 triangles, area 0.082
  cylinder     wall       1 faces,     126 triangles, area 0.0628058
  wall         wall       1 faces,     138 triangles, area 2.66832
  welded 0 vertices (tolerance 2.25e-06, largest move 0), split 0 triangles at T-junctions
(成功)

````

## 4. 流れを比べる

チュートリアル(cad_to_flow)と同じ設定: 格子幅 h = 0.01 m、Re = 20(円柱の直径と流入速度で)、
補間つきの bounce-back。円柱にかかる力は領域名 "cylinder" で求める。

````julia
function run_flow(geom; h = 0.01, nsteps = 4000)
    grid = Grid(geom; spacing = h)
    solid = solid_mask(geom, grid)
    inlet, outlet = region_nodes(geom, grid, "inlet"), region_nodes(geom, grid, "outlet")
    ū, D = 0.04, 0.1 / h
    sim = Simulation(D3Q19(), size(grid); collision = TRT(ν = ū * D / 20), shape = geom, grid,
                     velocity = (I...) -> (ū, 0, 0),
                     velocity_bc = (I...) -> inlet[I...] ? (ū, 0, 0) : nothing,
                     density_bc = (I...) -> outlet[I...] ? 1 : nothing)
    step!(sim, nsteps)
    F = wall_force(sim, geom, grid, "cylinder")
    return (; grid, solid, inlet, outlet, cd = 2F[1] / (ū^2 * D * (0.2 / h)))
end

cases = ["build123d(フィクスチャ)" => fixture, "import: 7 桁の multi-solid" => g_imp]
have_gmsh && push!(cases, "import: Gmsh" => g_gmsh)
results = [label => run_flow(g) for (label, g) in cases]
ref = results[1].second
@printf("%-28s %-14s %10s %10s %10s %8s\n", "形", "格子", "固体節点", "差(節点)", "流入節点", "C_D")
for (label, r) in results
    @printf("%-28s %-14s %10d %10d %10d %8.4f\n", label, string(size(r.grid)), count(r.solid),
            count(r.solid .!= ref.solid), count(r.inlet), r.cd)
end
````

````
形                           格子             固体節点   差(節点)   流入節点      C_D
build123d(フィクスチャ)      (222, 43, 22)       31212          0        820   6.7307
import: 7 桁の multi-solid   (222, 43, 22)       31212          0        820   6.7307
import: Gmsh                 (222, 43, 22)       31212          0        820   6.7352

````

7 桁の multi-solid から import した形は、溶接で頂点がフィクスチャの値(Float32)に戻るので、
固体節点と抗力係数がフィクスチャと一致する。Gmsh の形は円柱の多角形(円周の分割と、側面の三角形の
並び)が違う。この格子(h = 0.01 m、円柱の直径が 10 格子)では固体節点は一致したが、補間つき
bounce-back の壁までの距離が変わるので、抗力係数が 0.07 % 違う。ここでは 4000 ステップで止めた
(定常に達する前)ので、値そのものはベンチマークの値と比べない。

## まとめ

- 他のツールの STL は、`import` で `geom.json` と領域ごとの STL にすれば、build123d から作ったものと
  同じように扱える。multi-solid ASCII STL の solid 名、または1パッチ1ファイルのファイル名が領域名に
  なり、`--kind` で inlet / outlet を指定し、`--rename` で名前を変えたりパッチをまとめたりする。
- 溶接の公差の既定は形の大きさの 1e-6 倍。7 桁の ASCII のずれはこれで閉じる。T 字の継ぎ目は分割で
  閉じる。それでも閉じないときは、穴の位置・大きさ・幅と隣の領域が出るので、公差を上げるか、元の
  ツールでメッシュし直すかを判断できる。
- FreeCAD の CfdOF の出力は手元に無く、試していない(Gmsh の出力と、build123d で作った面ごとの
  出力で代えた)。

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

