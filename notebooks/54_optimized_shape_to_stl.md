# 54. 最適化の結果を STL にして build123d へ戻す (issue #52)

トポロジー最適化(`topology_optimize!`)の結果は格子上の密度の場、形状最適化の結果は SDF の
パラメータ。どちらも節点の場の等値面を閉じた三角形メッシュにすれば、`write_stl` で STL にして
CAD(build123d)へ戻せる。

経路は Julia 側で完結させた(`src/geometry/isosurface.jl` の `isosurface`)。

- 既存の `TriangleMesh`、`write_stl`、`iswatertight`、`solid_mask(mesh, grid)` をそのまま使えるので、
  新しい依存がいらない。CI でも Julia だけで試験できる
- 等値面は marching tetrahedra(各立方体を主対角線で6つの四面体に分ける Kuhn 分割)。四面体の中では
  線形補間なので曖昧な場合分けがなく、交点を「どの格子の辺の上にあるか」で同定するので、隣り合う
  四面体の三角形は頂点を共有し、メッシュは構成上閉じる
- 領域が計算領域の端に届くところは、領域の箱の面で切って蓋(cap)をする。2次元の場は z 方向に
  2層並べて同じ処理をすると、厚みをつけた押し出しになる

以下の順に確かめる。

1. 閉じていること、座標が合っていること(球の SDF、乱数的な場、2次元の押し出し)
2. double pipe の最適化結果 → STL → `lbm_export.py import` → `read_geometry` → 補間 bounce-back
   で流し直し、多孔度のままの評価値(圧力損失)と比べる(往復の検証)
3. build123d での読み込みは `python/examples/optimized_to_cad.py`(このノートの末尾に結果)

## 結論

計測は Apple M2、Julia 1.12.5、倍精度。数字は末尾の「実行」の出力。

1. **閉じていること**: 球、擬似乱数の場、2次元の押し出し、値がちょうど `level` の節点を含む場、
   計算領域の端に届く場のどれでも `iswatertight` が成り立ち、単精度の STL に書いて読み直しても閉じている。
   メッシュの中の節点(`solid_mask(mesh, grid)`)は、場の値が `level` を超える節点と、3つの軸の
   どれで数えても完全に一致する。
2. **精度**: 球の体積の誤差は半径あたり 5、10、20 格子幅で 2.0e-2、5.0e-3、1.3e-3(2次)。
   形状最適化の最適形(`FourierShape`、面積が `π R²` になるパラメータ化)の断面積の誤差は、
   格子幅 1、0.5、0.25、0.125 で 3.0e-3、6.8e-4、1.7e-4、4.0e-5。
3. **double pipe の往復**(90×60、体積率 1/3): 10996 三角形の STL を流入・流出・壁に分けて
   `lbm_export.py import` に通すと、溶接 0 で `read_geometry` が読める。固体節点は設計領域で
   「物理密度 ≤ 0.5」と一致し、流入の節点は geom.json の inlet の領域から選んだものと一致する。
   圧力損失は、多孔度のまま 5.74e-3、補間 bounce-back の鋭い壁で 9.71e-3(+69%)、階段状の壁で
   1.03e-2(+80%)。差の大部分は多孔度のモデルの側にあり(2値にするだけで +21%、ほぼ不透過の
   `α = 1.9` で +51%)、**最適化に使った多孔度の評価値は製造する形の圧力損失を小さく見積もる**。
   D3Q19 の厚さ1節点の計算と D2Q9 の計算は 3e-5 で一致する。
4. **build123d**: `Mesher().read` で縫ってソリッドにし、`clean()` で同じ平面の面をまとめると、
   10996 三角形が 566 面になる(1.6 秒)。開口を 10 mm 延ばした直管とつなぎ、肉厚 3 mm のブロックから
   引くブーリアンは 0.5 秒で、どちらも OCCT の検査を通る1つのソリッド。build123d から
   `export_geometry` で書き直した geom.json で計算し直した圧力損失は、import 経路と 3e-16 で一致する。

## 限界と未確認の点

- **大きさ**: 三角形ごとに B-rep の面を作って縫うので、3次元の設計は重い。球の等値面で 18552 三角形
  が 3.2 秒、73992 三角形が 32 秒(1.8 GB)。曲面は `clean()` でほとんど減らない。128³ の格子の球は
  約 30 万三角形(`isosurface` は 0.1〜0.2 秒)。縫う前に場を粗くするか、メッシュを間引く必要がある(間引きは
  実装していない)
- **面の質**: 曲がった壁は格子幅の大きさの平面の集まりのまま。ブーリアン、3D プリント、切削には使えるが、
  滑らかな面として編集はできない。2次元の設計なら、等値線を CAD でスプラインにして押し出すほうが
  きれいな B-rep になる(この経路は作っていない)
- **角**: 線形補間なので、節点の間の直角の角は半格子幅の面取りになる(流入の角など)
- **3次元の最適化の結果**は試していない(このパッケージのトポロジー最適化の例は2次元だけ)。
  3次元の場の等値面と、その STL の往復(閉じていること、節点の一致)は球と擬似乱数の場で確かめた
- 多孔度と鋭い壁の差が設計の順位を変えるかどうか(多孔度で最適な形が鋭い壁でも良い形か)は調べていない

````julia
using LatticeBoltzmann
using LatticeBoltzmann: SVector
using Printf
````

double pipe の問題の設定と最適化のループは scripts/20 のものを使う。Literate で実行するときも
見つかるように、場所はパッケージのディレクトリから決める。

````julia
const ROOT54 = pkgdir(LatticeBoltzmann)
const TOPOLOGY_NO_AUTORUN = true
include(joinpath(ROOT54, "scripts", "20_topology_optimization.jl"))
````

## 1. 閉じていることと座標

### 球の SDF

半径 `r` の球を、格子幅 `h` の格子で標本化して等値面にする。体積は `h²` で `4πr³/3` に近づくはず。
格子は原点をずらして(物理座標が格子の添字と違うことを確かめるため)置く。

````julia
function sphere_check(h; r = 1.0, c = (0.3, -0.2, 0.1))
    n = ceil(Int, 2.6r / h)
    grid = Grid((n, n, n); origin = c .- n * h / 2, spacing = h)
    mesh = isosurface(Sphere(c, r), grid)
    lo, hi = bounding_box(mesh)
    exact = 4π * r^3 / 3
    nodes = solid_mask(mesh, grid) == solid_mask(Sphere(c, r), grid)
    return (; h, faces = length(mesh.faces), watertight = iswatertight(mesh),
            volume_error = volume(mesh) / exact - 1, nodes, lo, hi)
end

function sphere_table(io = stdout)
    println(io, "  h      三角形   閉じている  体積の相対誤差  節点の内外が SDF と一致")
    for h in (0.2, 0.1, 0.05)
        s = sphere_check(h)
        @printf(io, "%5.2f  %8d   %-5s       %+.3e      %s\n", h, s.faces, s.watertight, s.volume_error, s.nodes)
    end
end
````

````
sphere_table (generic function with 2 methods)
````

### 乱数的な場と領域の端

滑らかでない場(擬似乱数)でも閉じること、節点の内外が場の値と完全に一致すること、領域の端に届く
部分が箱の面で切られていることを確かめる。

````julia
# 擬似乱数 `pseudo` は scripts/20 のもの
function random_check(dims; seed = 1, level = 0.2, inside = :above)
    grid = Grid(dims; origin = (1.0, 2.0, -3.0), spacing = 0.5)
    f = pseudo(seed, dims...)
    mesh = isosurface(f, grid; level, inside)
    expect = inside === :above ? f .> level : f .< level
    lo, hi = bounding_box(mesh)
    box = (grid.origin, grid.origin .+ grid.dims .* grid.spacing)
    inbox = all(lo .>= box[1]) && all(hi .<= box[2])
    # STL(単精度)に書いて読み直しても閉じている
    path = joinpath(mktempdir(), "random.stl")
    write_stl(path, mesh)
    back = read_stl(path)
    return (; faces = length(mesh.faces), watertight = iswatertight(mesh), positive = volume(mesh) > 0,
            nodes = all(axis -> solid_mask(mesh, grid; axis) == expect, 1:3), inbox,
            stl = iswatertight(back) && length(back.vertices) == length(mesh.vertices))
end
````

````
random_check (generic function with 1 method)
````

### 2次元の押し出し

2次元の場を `extrude = (zmin, zmax)` で押し出す。z 方向の各層の節点の内外が2次元の場と一致し、
体積が「断面積 × 厚み」になることを見る。断面積は、同じ場を z 方向に細かく分けても変わらない。

````julia
function extrude_check(; n = (40, 30), extrude = (-0.5, 2.0))
    grid = Grid(n; origin = (0.0, 0.0), spacing = 0.1)
    f = [sin(0.31i) * cos(0.23j) + 0.3 * sin(0.9i + 0.4j) for i in 1:n[1], j in 1:n[2]]
    mesh = isosurface(f, grid; level = 0.1, extrude)
    nz = 8
    g3 = Grid((n..., nz); origin = (0.0, 0.0, extrude[1]), spacing = 0.1)
    # z の範囲 [zmin, zmin + nz h] は押し出しの範囲の中
    mask = solid_mask(mesh, g3)
    layers = all(k -> mask[:, :, k] == (f .> 0.1), 1:nz)
    lo, hi = bounding_box(mesh)
    return (; faces = length(mesh.faces), watertight = iswatertight(mesh), layers, lo, hi,
            area = volume(mesh) / (extrude[2] - extrude[1]))
end

function geometry_table(io = stdout)
    sphere_table(io)
    println(io)
    for (dims, inside) in (((12, 10, 8), :above), ((12, 10, 8), :below), ((1, 7, 5), :above))
        r = random_check(dims; inside)
        @printf(io, "乱数的な場 %-11s %-6s 三角形 %5d  閉じている %s  外向き %s  内外が一致 %s  箱の中 %s  STL で読み直しても閉じている %s\n",
                string(dims), inside, r.faces, r.watertight, r.positive, r.nodes, r.inbox, r.stl)
    end
    e = extrude_check()
    @printf(io, "押し出し: 三角形 %d  閉じている %s  各層の内外が一致 %s  z の範囲 [%.2f, %.2f]  断面積 %.4f\n",
            e.faces, e.watertight, e.layers, e.lo[3], e.hi[3], e.area)
end
````

````
geometry_table (generic function with 2 methods)
````

### 時間と三角形の数

3次元の設計がどのくらいの大きさになるかの目安。球(格子 n³、直径 0.8 n)の等値面を作る時間と三角形の数。

````julia
function timing_table(io = stdout)
    println(io, "  n     三角形      時間 [s]  STL [MB]")
    for n in (64, 128)
        grid = Grid((n, n, n); spacing = 1.0)
        shape = Sphere((n / 2, n / 2, n / 2), 0.4n)
        isosurface(shape, Grid((8, 8, 8)))
        t = @elapsed mesh = isosurface(shape, grid)
        @printf(io, "%4d  %9d   %8.2f   %7.1f\n", n, length(mesh.faces), t, (84 + 50 * length(mesh.faces)) / 1e6)
    end
end
````

````
timing_table (generic function with 2 methods)
````

## 2. double pipe の往復

scripts/20 の double pipe(横長の 90×60、体積率 1/3、`q = 0.01 → 0.1`、`β` を 1 から 8 まで)を
最適化し、次の4つの圧力損失を比べる。

- **多孔度のまま**: 最適化に使った Brinkman の計算(D2Q9、最後の設計を定常まで計算し直した値)
- **2次元の階段状の壁**: 同じ節点を固体にした halfway bounce-back(D2Q9)
- **3次元の階段状の壁**: STL から読み直した形の固体節点、halfway bounce-back(D3Q19、z 方向は1節点の周期)
- **3次元の鋭い壁**: 同じ形で補間 bounce-back(壁の位置は STL の面、D3Q19)

経路は「最適化の結果 → `isosurface`(流体の側、z 方向に押し出す)→ 面を流入・流出・壁に分けて
3つの STL → `lbm_export.py import` → `read_geometry`」。流入と流出の節点は元の問題と同じ節点に置く
(`velocity_bc`、`density_bc`)。

````julia
const H54 = 0.5       # 書き出す格子幅 [mm](格子の単位と物理座標が違うことを確かめるため)
const NZ54 = 1        # 3次元の計算の z 方向の節点数(周期)

function run_double_pipe(; n1 = 90, n2 = 60, volume = 1 / 3)
    p = double_pipe(n1, n2; q = 0.01)
    r = optimize(p; volume)
    return (; p, r, n1, n2)
end
````

````
run_double_pipe (generic function with 1 method)
````

元の問題と同じ流入・流出(scripts/20 の `flow_problem` と同じ式)。

````julia
function double_pipe_boundaries(n1, n2; U = 0.02)
    ins = [edge_nodes(e..., n1, n2) for e in ((:left, 1 / 6, 1 / 3), (:left, 2 / 3, 5 / 6))]
    outs = [edge_nodes(e..., n1, n2) for e in ((:right, 1 / 6, 1 / 3), (:right, 2 / 3, 5 / 6))]
    vbc(i, j) = (k = findfirst(e -> on_edge(e, i, j), ins);
                 k === nothing ? nothing : inflow_velocity(ins[k], i, j, U))
    dbc(i, j) = any(e -> on_edge(e, i, j), outs) ? 1.0 : nothing
    near(i, j) = any(e -> near_edge(e, i, j, 1), ins)
    inlet = [vbc(i, j) !== nothing for i in 1:n1+3, j in 1:n2+3]
    return (; vbc, dbc, near, inlet)
end
````

````
double_pipe_boundaries (generic function with 1 method)
````

流体の側の閉じたメッシュを、流入の面(x = h の平面)、流出の面(x = 領域の右端の平面)、残りの壁に分ける。

````julia
function split_patches(mesh, xin, xout; tol = 1e-6)
    tris = [ntuple(v -> mesh.vertices[f[v]], 3) for f in mesh.faces]
    onplane(t, x) = all(p -> abs(p[1] - x) < tol, t)
    inlet = filter(t -> onplane(t, xin), tris)
    outlet = filter(t -> onplane(t, xout), tris)
    wall = filter(t -> !onplane(t, xin) && !onplane(t, xout), tris)
    return map(TriangleMesh, (; wall, inlet, outlet))
end
````

````
split_patches (generic function with 1 method)
````

書き出しと `lbm_export.py import`。`dir` に geom.json と STL ができる。

````julia
function export_double_pipe(dp, dir; nz = NZ54, h = H54)
    n1, n2 = dp.n1, dp.n2
    grid2 = Grid((n1 + 3, n2 + 3); spacing = h)
    # z の範囲は3次元の格子 [0, nz h] より 2h ずつ広くする(±z の格子のリンクが蓋に当たらないように)
    mesh = isosurface(dp.p.design, dp.r.γ, dp.p.sim; grid = grid2, extrude = (-2h, (nz + 2) * h))
    patches = split_patches(mesh, h, (n1 + 3) * h)
    src = mkpath(joinpath(dir, "stl"))
    files = [write_stl(joinpath(src, "$name.stl"), getfield(patches, name)) for name in (:wall, :inlet, :outlet)]
    root = ROOT54
    out = joinpath(dir, "geom")
    cmd = `uv run --quiet $(joinpath(root, "python", "lbm_export.py")) import $files -o $out --unit mm
           --name double_pipe --kind inlet=inlet --kind outlet=outlet`
    log = replace(read(cmd, String), dir => "<tmp>")
    return (; mesh, patches, out, log)
end

function steady_pressure(sim, near; tol = 1e-10)
    s = steady_state!(sim; tol, maxsteps = 400_000, check = 200)
    s.converged || @warn "定常状態に収束していません" s
    return objective_value(sim, pressure_objective(sim, near)), s.steps
end

function roundtrip(dp, dir; nz = NZ54, h = H54, ν = 0.1)
    n1, n2 = dp.n1, dp.n2
    e = export_double_pipe(dp, dir; nz, h)
    geom = read_geometry(e.out)
    grid3 = Grid((n1 + 3, n2 + 3, nz); spacing = h)
    solid3 = solid_mask(geom, grid3)
    b = double_pipe_boundaries(n1, n2)
    # 座標の確かめ: 固体節点は z のどの層でも同じ、流入の節点は geom.json の inlet の領域から選んだものと一致
    layers = all(k -> solid3[:, :, k] == solid3[:, :, 1], 1:nz)
    inlet_nodes = region_nodes(geom, grid3, "inlet")[:, :, 1] == b.inlet
    x = physical_density(dp.p.design, dp.r.γ)
    active = dp.p.design.filter.active
    same_as_threshold = all(I -> !active[I] || solid3[I, 1] == !(x[I] > 0.5), CartesianIndices(active))

    porous = dp.r.final
    # 差の内訳を見るため、多孔度のまま2値にした設計(物理密度 ≤ 0.5 の節点に一様な α)も計算する
    binary = map((dp.p.design.αmax, 1.9)) do α
        set_inverse_permeability!(dp.p.sim, [active[I] && !(x[I] > 0.5) ? α : 0.0 for I in CartesianIndices(x)])
        first(steady_pressure(dp.p.sim, b.near))
    end
    set_inverse_permeability!(dp.p.sim, inverse_permeability(dp.p.design, dp.r.γ))
    sim2 = Simulation(D2Q9(), (n1 + 3, n2 + 3); collision = TRT(; ν), T = Float64, solid = solid3[:, :, 1],
                      velocity_bc = b.vbc, density_bc = b.dbc)
    stair2, steps2 = steady_pressure(sim2, b.near)
    sims3 = map((false, true)) do interpolated
        Simulation(D3Q19(), (n1 + 3, n2 + 3, nz); collision = TRT(; ν), T = Float64, shape = geom, grid = grid3,
                   interpolated, velocity_bc = (i, j, k) -> (v = b.vbc(i, j); v === nothing ? nothing : (v..., 0.0)),
                   density_bc = (i, j, k) -> b.dbc(i, j))
    end
    near3 = (i, j, k) -> b.near(i, j)
    stair3, steps3 = steady_pressure(sims3[1], near3)
    sharp3, steps4 = steady_pressure(sims3[2], near3)
    return (; e, geom, layers, inlet_nodes, same_as_threshold, porous, binary, stair2, stair3, sharp3,
            steps = (steps2, steps3, steps4), solid = count(solid3[:, :, 1]))
end

function roundtrip_report(io, dp, rt)
    m = rt.e.mesh
    @printf(io, "設計領域 %d×%d、体積率 %.4f、反復 %d 回 %.0f 秒\n", dp.n1, dp.n2, dp.r.volume,
            length(dp.r.history.value), dp.r.time)
    @printf(io, "メッシュ: %d 三角形(流入 %d、流出 %d、壁 %d)、閉じている %s、体積 %.4f mm³\n", length(m.faces),
            length(rt.e.patches.inlet.faces), length(rt.e.patches.outlet.faces), length(rt.e.patches.wall.faces),
            iswatertight(m), volume(m))
    lo, hi = bounding_box(m)
    @printf(io, "範囲: x %.3f〜%.3f、y %.3f〜%.3f、z %.3f〜%.3f mm\n", lo[1], hi[1], lo[2], hi[2], lo[3], hi[3])
    println(io, "lbm_export.py import の出力:")
    for line in split(strip(rt.e.log), '\n')
        println(io, "    ", line)
    end
    println(io, "read_geometry: ", rt.geom)
    @printf(io, "固体節点がどの層でも同じ %s、設計領域の固体節点が「物理密度 ≤ 0.5」と一致 %s、流入の節点が inlet の領域と一致 %s\n",
            rt.layers, rt.same_as_threshold, rt.inlet_nodes)
    println(io)
    println(io, "圧力損失(流入のすぐ内側の平均圧力、流出の圧力が基準)")
    for (name, v, steps) in (("多孔度のまま(D2Q9、Brinkman)", rt.porous, missing),
                             (@sprintf("多孔度、2値にした設計(α = %.2f)", dp.p.design.αmax), rt.binary[1], missing),
                             ("多孔度、2値にした設計(α = 1.9)", rt.binary[2], missing),
                             ("2次元の階段状の壁(D2Q9、halfway)", rt.stair2, rt.steps[1]),
                             ("3次元の階段状の壁(D3Q19、halfway、STL)", rt.stair3, rt.steps[2]),
                             ("3次元の鋭い壁(D3Q19、補間 bounce-back、STL)", rt.sharp3, rt.steps[3]))
        @printf(io, "  %-44s %.5e  多孔度との差 %+6.1f%%  %s\n", name, v, 100 * (v / rt.porous - 1),
                steps === missing ? "" : "($steps ステップ)")
    end
end
````

````
roundtrip_report (generic function with 1 method)
````

## 3. build123d へ: ソリッドにして組み合わせる

CAD 用には流体の側を厚み 10 mm で押し出した STL を書き、`python/examples/optimized_to_cad.py` で
build123d に読む。中では

1. `Mesher().read`(三角形ごとに平面の面を作って `BRepBuilderAPI_Sewing` で縫う)でソリッドにし、
   `clean()`(`ShapeUpgrade_UnifySameDomain`)で同じ平面の隣り合う面をまとめる
2. 境界箱の x の両端にある平面の面(流入と流出の開口)を見つけ、外向きに 10 mm 押し出した直管をつなぐ
3. 流路のまわりに 3 mm の肉を付けたブロックから、流体の領域を引く(ブーリアン)
4. `fluid.step`、`part.step` を書き、`--geom` で直管の無い流路を `lbm_export.export_geometry` で
   geom.json に書く(x の低い端の開口を `inlet`、高い端を `outlet`)

最後の geom.json を `read_geometry` で読み、2. と同じ補間 bounce-back の計算をする(z 方向は1節点、
厚みの中央 z = 5 mm に置く)。2. と 3. は `uv`(build123d の環境)が要る。build123d を通っても同じ形・同じ値になることを確かめる。

````julia
function cad_roundtrip(dp, dir; h = H54, thickness = 10.0, ν = 0.1)
    n1, n2 = dp.n1, dp.n2
    mesh = isosurface(dp.p.design, dp.r.γ, dp.p.sim; grid = Grid((n1 + 3, n2 + 3); spacing = h),
                      extrude = (0.0, thickness))
    stl = write_stl(joinpath(dir, "channel.stl"), mesh)
    example = joinpath(ROOT54, "python", "examples", "optimized_to_cad.py")
    cad = joinpath(dir, "cad")
    t = @elapsed log = read(`uv run --quiet $example $stl $cad --geom $(joinpath(cad, "geom"))`, String)
    geom = read_geometry(joinpath(cad, "geom"))
    # 1層の節点を厚みの中央 z = thickness/2 に置く(節点はセルの中心なので origin は半セル下)
    grid3 = Grid((n1 + 3, n2 + 3, 1); origin = (0.0, 0.0, (thickness - h) / 2), spacing = h)
    b = double_pipe_boundaries(n1, n2)
    sim = Simulation(D3Q19(), (n1 + 3, n2 + 3, 1); collision = TRT(; ν), T = Float64, shape = geom, grid = grid3,
                     velocity_bc = (i, j, k) -> (v = b.vbc(i, j); v === nothing ? nothing : (v..., 0.0)),
                     density_bc = (i, j, k) -> b.dbc(i, j))
    J, steps = steady_pressure(sim, (i, j, k) -> b.near(i, j))
    return (; mesh, log = replace(log, dir => "<tmp>"), time = t, geom, J, steps,
            solid = solid_mask(geom, grid3)[:, :, 1], inlet_nodes = region_nodes(geom, grid3, "inlet")[:, :, 1] == b.inlet)
end

function cad_report(io, rt, cr)
    @printf(io, "STL: %d 三角形、閉じている %s、体積 %.4f mm³\n", length(cr.mesh.faces), iswatertight(cr.mesh),
            volume(cr.mesh))
    @printf(io, "optimized_to_cad.py(uv run、%.1f 秒)の出力:\n", cr.time)
    for line in split(strip(cr.log), '\n')
        println(io, "    ", line)
    end
    println(io, "read_geometry: ", cr.geom)
    @printf(io, "固体節点が import 経路と一致 %s、流入の節点が inlet の領域と一致 %s\n",
            cr.solid == solid_mask(rt.geom, Grid((size(cr.solid)..., 1); spacing = H54))[:, :, 1], cr.inlet_nodes)
    @printf(io, "圧力損失(鋭い壁、build123d 経由)%.5e、import 経路との相対差 %.1e(%d ステップ)\n", cr.J,
            cr.J / rt.sharp3 - 1, cr.steps)
end
````

````
cad_report (generic function with 1 method)
````

## 4. 形状最適化の結果(SDF)

形状最適化の結果は SDF のパラメータなので、`isosurface(shape, grid; extrude)` で SDF を節点で
標本化して等値面にする。流れの格子と関係なく細かい格子で標本化できる。例は scripts/22 の経路 A の
最適形(`FourierShape`、半径 6、係数 `a = (0.4145, 0.0062, 0.1274, -0.0028)`。面積を保つ
パラメータ化なので、断面積は `π R²` のはず)。

````julia
const SHAPE54 = FourierShape((0.0, 0.0), 6.0, (0.4145, 0.0062, 0.1274, -0.0028))

function shape_table(io = stdout; thickness = 2.0)
    exact = π * 6.0^2
    println(io, "  h      三角形   閉じている  断面積の相対誤差  節点の内外が SDF と一致")
    for h in (1.0, 0.5, 0.25, 0.125)
        n = ceil(Int, 24 / h)
        grid = Grid((n, n); origin = (-12.0, -12.0), spacing = h)
        mesh = isosurface(SHAPE54, grid; extrude = (0.0, thickness))
        g3 = Grid((n, n, 1); origin = (-12.0, -12.0, 0.0), spacing = h)
        nodes = solid_mask(mesh, g3)[:, :, 1] == solid_mask(SHAPE54, grid)
        @printf(io, "%5.3f  %8d   %-5s       %+.3e         %s\n", h, length(mesh.faces), iswatertight(mesh),
                volume(mesh) / thickness / exact - 1, nodes)
    end
end
````

````
shape_table (generic function with 2 methods)
````

## 実行

### 1. 閉じていることと座標

````julia
if !@isdefined(STL54_NO_AUTORUN)
    geometry_table()
    println()
    timing_table()
end
````

````
  h      三角形   閉じている  体積の相対誤差  節点の内外が SDF と一致
 0.20      2612   true        -2.040e-02      true
 0.10     11304   true        -5.015e-03      true
 0.05     45216   true        -1.253e-03      true

乱数的な場 (12, 10, 8) above  三角形  9156  閉じている true  外向き true  内外が一致 true  箱の中 true  STL で読み直しても閉じている true
乱数的な場 (12, 10, 8) below  三角形  9624  閉じている true  外向き true  内外が一致 true  箱の中 true  STL で読み直しても閉じている true
乱数的な場 (1, 7, 5)   above  三角形   510  閉じている true  外向き true  内外が一致 true  箱の中 true  STL で読み直しても閉じている true
押し出し: 三角形 5138  閉じている true  各層の内外が一致 true  z の範囲 [-0.50, 2.00]  断面積 5.0769

  n     三角形      時間 [s]  STL [MB]
  64      73992       0.02       3.7
 128     295704       0.19      14.8

````

### 2. double pipe の往復

````julia
if !@isdefined(STL54_NO_AUTORUN) && Sys.which("uv") !== nothing
    DP = run_double_pipe()
    ascii_map(stdout, physical_density(DP.p.design, DP.r.γ)[DP.p.interior...])
    RT = roundtrip(DP, mktempdir())
    roundtrip_report(stdout, DP, RT)
end
````

````
    |                                             |
    |                                             |
    |+-:                                       .:+|
    |@@@%*-.                                :+%@@@|
    |@@@@@@%+:.                          :+%@@@@@@|
    |.=#@@@@@@%#**++++++++++++++++*++**#%@@@@@@%+.|
    |   -*%@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@#-   |
    |     -#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@%=.    |
    |   -*%@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@#-   |
    |.=#@@@@@@%#**++++++++++++++++*++**#%@@@@@@%+.|
    |@@@@@@%+:.                          :+%@@@@@@|
    |@@@%*-.                                :+%@@@|
    |+-:                                       .:+|
    |                                             |
    |                                             |
設計領域 90×60、体積率 0.3333、反復 80 回 29 秒
メッシュ: 10996 三角形(流入 152、流出 48、壁 10796)、閉じている true、体積 1149.1109 mm³
範囲: x 0.500〜46.500、y 5.854〜26.150、z -1.000〜1.500 mm
lbm_export.py import の出力:
    <tmp>/geom/geom.json: 10996 triangles, unit mm
      wall         wall       1 faces,   10796 triangles, area 1251.8
      inlet        inlet      1 faces,     152 triangles, area 23.75
      outlet       outlet     1 faces,      48 triangles, area 25
      welded 0 vertices (tolerance 5.03e-05, largest move 0), split 0 triangles at T-junctions
read_geometry: CADGeometry("double_pipe", 10996 triangles, interior = fluid, regions = [wall::wall, inlet::inlet, outlet::outlet])
固体節点がどの層でも同じ true、設計領域の固体節点が「物理密度 ≤ 0.5」と一致 true、流入の節点が inlet の領域と一致 true

圧力損失(流入のすぐ内側の平均圧力、流出の圧力が基準)
  多孔度のまま(D2Q9、Brinkman)                 5.74231e-03  多孔度との差   +0.0%  
  多孔度、2値にした設計(α = 0.25)              6.96952e-03  多孔度との差  +21.4%  
  多孔度、2値にした設計(α = 1.9)               8.69559e-03  多孔度との差  +51.4%  
  2次元の階段状の壁(D2Q9、halfway)             1.03361e-02  多孔度との差  +80.0%  (6000 ステップ)
  3次元の階段状の壁(D3Q19、halfway、STL)       1.03358e-02  多孔度との差  +80.0%  (6000 ステップ)
  3次元の鋭い壁(D3Q19、補間 bounce-back、STL)  9.70944e-03  多孔度との差  +69.1%  (6200 ステップ)

````

### 3. build123d 経由

````julia
if !@isdefined(STL54_NO_AUTORUN) && Sys.which("uv") !== nothing
    CR = cad_roundtrip(DP, mktempdir())
    cad_report(stdout, RT, CR)
end
````

````
STL: 10996 三角形、閉じている true、体積 4596.4434 mm³
optimized_to_cad.py(uv run、6.0 秒)の出力:
    channel: 566 faces after merging, valid True, volume 4596.44, read in 1.6 s
    openings: 2 on the low end, 2 on the high end; areas [47.5, 47.5] and [50.0, 50.0]
    fluid: Solid, 1 solid(s), 568 faces, valid True, volume 6546.44
    part: Part, 1 solid(s), 568 faces, valid True, volume 14757.5
    block volume - fluid volume inside the block = 14757.5 (booleans in 0.5 s)
    wrote <tmp>/cad/fluid.step and <tmp>/cad/part.step
    <tmp>/cad/geom: 2248 triangles, volume 4596.44
      inlet    inlet       4 triangles, area 95
      outlet   outlet      4 triangles, area 100
      wall     wall     2240 triangles, area 2249.33
read_geometry: CADGeometry("channel", 2248 triangles, interior = fluid, regions = [inlet::inlet, outlet::outlet, wall::wall])
固体節点が import 経路と一致 true、流入の節点が inlet の領域と一致 true
圧力損失(鋭い壁、build123d 経由)9.70944e-03、import 経路との相対差 -3.3e-16(6200 ステップ)

````

### 4. 形状最適化の結果

````julia
if !@isdefined(STL54_NO_AUTORUN)
    shape_table()
end
````

````
  h      三角形   閉じている  断面積の相対誤差  節点の内外が SDF と一致
1.000       984   true        -3.019e-03         true
0.500      2908   true        -6.830e-04         true
0.250      9372   true        -1.685e-04         true
0.125     33364   true        -3.983e-05         true

````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

