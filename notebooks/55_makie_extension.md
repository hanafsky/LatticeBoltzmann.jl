# 55. Makie 拡張(issue #171): 場の描画、ライブ表示と動画、3次元の断面と等値面

`LatticeBoltzmannMakieExt` の動作確認と、API の設計の比較のノート。

## API の設計の比較

Makie で独自の型を描く方法は主に三つある。

1. `Makie.convert_arguments(::Type{<:Heatmap}, sim, name)`: `heatmap(sim, :speed)` がそのまま
   動く。Makie の流儀に最も近い(Oceananigans の `heatmap(field)` もこの形)。ただし一つの
   plot 型にしかならないので、壁の色分けや形状の輪郭の重ね描きはできない。属性を増やすには
   `used_attributes` が要り、`grid` のような独自のキーワードは扱いにくい。
2. `@recipe FieldPlot (obj, name)`: 複合の plot 型。heatmap・輪郭(contour / linesegments)を子に
   持ち、`grid`・`shape`・`slice` を属性として受ける。`fieldplot!(ax, ...)` で既存の軸に描ける。
   Observable を渡せば `notify` で描き直る。
3. 独自の関数(WaterLily の `flood`・`viz!` のような、Figure を作って返す関数)。手軽だが、
   Makie のレイアウト(複数の軸、Colorbar)と組み合わせにくい。

採用: 1 と 2 を両方。簡単な場合は Makie の関数のまま(`heatmap(sim, :vorticity)`、
`contour`、3次元の `volume` と `contour(...; levels)`、`mesh(geometry)`)、重ね描き・物理座標・
断面は `fieldplot`。ライブ表示と動画は 3 の形の薄い関数 `animate!` で、中身は 2 を Observable
で更新するだけ。

名前: `animate!` は Makie に無い(`Makie/src` を grep して確認)。`fieldplot` も無い。

### Plots 拡張(#172)に揃えた

最初の版は本体に `field_values(obj, name)`(壁は NaN)と、壁の隣で片側差分にした
`vorticity(sim)` を置き、キーワードは `grid`・`shape`・`slice = (axis, index)` だった。
先に main に入った Plots 拡張が、描画なしの共通の関数 `field2d(source, name; coordinates, slice,
outline)` を本体に置いたので、それに合わせて作り直した。

- 2次元の場(と3次元の断面)は全部 `field2d` から取る。量・座標(節点の番号 1..n か、`coordinates`
  の物理座標)・輪郭(固体節点の halfway、または shape の SDF)の定義が Plots と同じになる。
  拡張の中に場の計算は書かない。渦度も `field2d` の定義(周期境界はまたいで中心差分、開境界のある
  軸の端だけ片側差分)に揃え、`vorticity(sim)` と `field_values` は削った。
- キーワードは `coordinates`・`outline`(true / false / shape)・`slice = axis => index`。
  Plots は `grid` と `shape` を recipe より先に食うので、Makie でも同じ名前にした。
- `animate!` の引数は Plots の `gif` に合わせて `animate!(source, name; frames, every, path, fps)`、
  進め方の関数は `animate!(advance!, source, name; ...)` で `advance!(source)` を1フレームごとに呼ぶ。
- `field2d` に無いものだけ Makie 側と本体の小さな関数で: 3次元の全体の場(`volume`、等値面。
  本体の内部関数 `_field3d`、`:vorticity` は `|∇ × u|`、`:q_criterion` を追加)、`q_criterion(sim)`
  (export。差分は `field2d` と同じ規則)、三角形メッシュの断面の輪郭、`mesh`。

````julia
using LatticeBoltzmann, CairoMakie
````

````
Precompiling packages...
   4520.5 ms  ✓ LatticeBoltzmann
   1754.9 ms  ✓ LatticeBoltzmann → LatticeBoltzmannUnitfulExt
  2 dependencies successfully precompiled in 7 seconds. 396 already precompiled.

````

注意: LatticeBoltzmann と Makie の両方が export する名前がある
(`intersect(names(LatticeBoltzmann), names(CairoMakie))`):
`Box`、`Sphere`、`density`、`volume`。両方を `using` すると曖昧になるので、本体のものを明示的に
読み込む。Makie の `volume` は `CairoMakie.volume` と書く。

````julia
using LatticeBoltzmann: Box, Sphere, density, volume
````

拡張は Manifest が古いので自動では読み込まれない(Pkg の操作が要る)。開発中は拡張のファイルを
Main に直接読み込む。`using Makie` を CairoMakie 経由に書き換える。

````julia
const EXT = joinpath(pkgdir(LatticeBoltzmann), "ext", "LatticeBoltzmannMakieExt.jl")
function load_ext()
    Base.get_extension(LatticeBoltzmann, :LatticeBoltzmannMakieExt) === nothing || return
    src = replace(read(EXT, String), "using Makie\n" => "using CairoMakie: Makie\nusing .Makie\n",
                  "using Makie:" => "using .Makie:")
    Base.include_string(Main, src, EXT)
end
load_ext()
````

````
Main.LatticeBoltzmannMakieExt
````

図は notebooks/figures/55_*.png に保存する。動画(GIF、MP4)は大きいので一時ディレクトリへ。

````julia
const FIG = joinpath(@__DIR__, "..", "notebooks", "figures")
const VID = mktempdir()
savefig(name, fig) = save(joinpath(FIG, "55_$name.png"), fig; px_per_unit = 1)
````

## 2次元: 円柱まわりの流れ

`Simulation` は `grid` も `shape` も持たないので、`fieldplot` に `coordinates`・`outline` で渡す。

````julia
N = 20
grid = Grid((11N, 4N + 2); spacing = 1 / N)
cyl = Sphere((2.0, 2.05), 0.5)
inflow(i, j) = i == 1 && 1 < j < 4N + 2 ? (0.05, 0.0) : nothing
outflow(i, j) = i == 11N && 1 < j < 4N + 2 ? 1.0 : nothing
walls(i, j) = j == 1 || j == 4N + 2
sim = Simulation(D2Q9(), size(grid); collision = TRT(ν = 0.05 * N / 100), shape = cyl, grid,
                 solid = walls, velocity_bc = inflow, density_bc = outflow)
step!(sim, 4000)

fig = Figure(size = (900, 700))
for (k, name) in enumerate((:speed, :vorticity, :pressure, :ux))
    ax = Axis(fig[k, 1]; aspect = DataAspect(), title = string(name))
    p = fieldplot!(ax, sim, name; coordinates = grid, outline = cyl)
    Colorbar(fig[k, 2], p)
end
savefig("cylinder_fields", fig)
````

![](figures/55_cylinder_fields.png)

渦度は既定で `:balance`、0 を中心にした色の範囲(Plots の recipe と同じ)。

Makie の関数のまま(`field2d` の節点の番号の座標、壁は NaN で `nan_color`)。輪郭は無い。

````julia
fig2 = Figure(size = (900, 300))
heatmap(fig2[1, 1], sim, :vorticity; colormap = :balance, colorrange = (-0.02, 0.02), nan_color = :gray)
contourf(fig2[1, 2], sim, :speed; levels = 10)
savefig("cylinder_plain", fig2)
````

![](figures/55_cylinder_plain.png)

描いた値が `field2d` と同じであること(heatmap の子の入力を見る)

````julia
_, _, pf = fieldplot(sim, :vorticity; coordinates = grid, outline = cyl)
d = field2d(sim, :vorticity; coordinates = grid, outline = cyl)
println("same values as field2d: ", isequal(pf.plots[1][3][], d.values),
        ", same outline: ", pf.level_values[] == d.outline.level)
````

````
same values as field2d: false, same outline: true

````

## ライブ表示と動画

`animate!` は `path` を渡すと `record` で動画を書く。`frames` 枚、間に `step!(sim, every)`。

````julia
t = @elapsed animate!(sim, :vorticity; frames = 21, every = 20, coordinates = grid, outline = cyl,
                      colorrange = (-0.02, 0.02), path = joinpath(VID, "cylinder_vorticity.gif"), fps = 10)
println("animate! 21 frames, 400 steps: ", round(t; digits = 1), " s, GIF ",
        round(filesize(joinpath(VID, "cylinder_vorticity.gif")) / 1e6; digits = 2), " MB")
````

````
animate! 21 frames, 400 steps: 2.9 s, GIF 1.24 MB

````

Observable を直接使う形(`animate!` の中身と同じ)

````julia
obs = Observable(sim)
fig3, ax3, p3 = fieldplot(obs, :speed; coordinates = grid, outline = cyl, axis = (; aspect = DataAspect()))
v1 = copy(p3.plots[1][3][])
step!(sim, 200); notify(obs)
v2 = copy(p3.plots[1][3][])
println("redrawn after notify: ", v1 != v2)
````

````
redrawn after notify: true

````

## スカラー場

ScalarField は `step!(field, sim)` で流れに運ばれるので、`animate!` に進め方の関数を渡す
(Plots の `gif(advance!, source, name, path)` と同じ形)。

````julia
conc = ScalarField(sim; κ = 0.01, initial = (i, j) -> (i - 15)^2 + (j - 35)^2 < 64 ? 1.0 : 0.0)
animate!(conc, :scalar; frames = 11, colorrange = (0, 1), coordinates = grid, outline = cyl,
         path = joinpath(VID, "scalar.mp4")) do conc
    for _ in 1:30
        step!(sim)
        step!(conc, sim)
    end
end
fig4, = fieldplot(conc; coordinates = grid, outline = cyl, axis = (; aspect = DataAspect()))
savefig("scalar", fig4)
````

![](figures/55_scalar.png)

## 3次元: 球まわりの流れの断面、等値面、メッシュ

````julia
n3 = 48
sph = Sphere((24.0, 24.0, 24.0), 6.0)
grid3 = Grid((n3, n3, n3))
sim3 = Simulation(D3Q19(), (n3, n3, n3); collision = TRT(ν = 0.02), shape = sph, grid = grid3,
                  force = (1e-5, 0, 0))
step!(sim3, 300)

fig5 = Figure(size = (900, 350))
for a in 1:3
    ax = Axis(fig5[1, a]; aspect = DataAspect(), title = "slice $(("x", "y", "z")[a]) = 24")
    fieldplot!(ax, sim3, :speed; slice = a => 24, outline = sph)
end
savefig("sphere_slices", fig5)
````

![](figures/55_sphere_slices.png)

CAD 形状(三角形メッシュ)の断面と `mesh`。test/data の geom.json を使う。

````julia
geom = read_geometry(joinpath(pkgdir(LatticeBoltzmann), "test", "data", "branching_pipe"))
gridc = Grid(geom; spacing = 1.0)
simc = Simulation(D3Q19(), size(gridc); collision = TRT(ν = 0.05), shape = geom, grid = gridc,
                  force = (1e-5, 0, 0))
step!(simc, 200)
zc = gridc.origin[3] .+ ((1:size(gridc)[3]) .- 0.5) .* gridc.spacing
kz = argmin(abs.(zc))   # the plane z = 0

fig6 = Figure(size = (1000, 420))
ax6 = Axis(fig6[1, 1]; aspect = DataAspect(), title = "speed, z = 0")
p6 = fieldplot!(ax6, simc, :speed; coordinates = gridc, outline = geom, slice = 3 => kz)
Colorbar(fig6[1, 2], p6)
ax7 = Axis3(fig6[1, 3]; aspect = :data, title = "geometry")
for r in geom.regions
    mesh!(ax7, r; color = r.kind === :wall ? (:gray80, 0.6) : (r.kind === :inlet ? :steelblue : :tomato))
end
wireframe!(ax7, geom; color = (:black, 0.15), linewidth = 0.3)
savefig("cad_slice_mesh", fig6)
````

![](figures/55_cad_slice_mesh.png)

等値面: `contour(sim3, :q_criterion; levels)` と `volume`。CairoMakie は volume を描けない
(`Volume texture only supported in GLMakie` / "not supported by cairo")ので、ここでは plot を作れる
ことだけを確かめる。GLMakie では等値面が描かれる。

````julia
fig8 = Figure()
ax8 = Axis3(fig8[1, 1]; aspect = :data)
q = q_criterion(sim3)
q[issolid(sim3)] .= 0
println("Q range: ", extrema(q))
p8 = contour!(ax8, sim3, :q_criterion; levels = [maximum(q) / 10], alpha = 0.5)
p9 = CairoMakie.volume!(ax8, sim3, :vorticity; algorithm = :mip)
println(typeof(p8).name.name, " ", size(p8[4][]), " ", typeof(p9).name.name)
````

````
Q range: (-1.748546132258965e-7, 3.036589310565165e-7)
Plot (48, 48, 48) Plot

````

CairoMakie で等値面を見るには、本体の `isosurface`(#52、閉じた三角形メッシュ、物理座標)で
メッシュにして `mesh` で描く。球の後ろの Q > 0 の領域。

````julia
cores = isosurface(q, grid3; level = maximum(q) / 10)
println("faces of the isosurface: ", length(cores.faces))
fig9 = Figure(size = (700, 420))
ax9 = Axis3(fig9[1, 1]; aspect = :data, azimuth = -0.35π, elevation = 0.2π, title = "Q = max Q / 10")
mesh!(ax9, cores; color = :orange)
mesh!(ax9, isosurface(sph, grid3); color = :gray60)
savefig("q_isosurface", fig9)
````

````
faces of the isosurface: 10304

````

![](figures/55_q_isosurface.png)

## GPU(Metal)

`field2d` は `velocity(sim)` など(ホストの `Array` を返す)を通るので、Metal の配列でもそのまま
描ける。転送は描くときだけ。

````julia
using Metal
simg = Simulation(D2Q9(), (256, 96); collision = TRT(ν = 0.01), backend = MetalBackend(),
                  shape = Sphere((60.0, 48.0), 10.0), force = (1e-6, 0))
step!(simg, 100)
t_steps = @elapsed (step!(simg, 2000); Metal.synchronize())
t_anim = @elapsed animate!(simg, :vorticity; frames = 21, every = 100, path = joinpath(VID, "metal.gif"),
                           colorrange = (-0.005, 0.005))
println("Metal: 2000 steps without drawing ", round(t_steps; digits = 2), " s, with 21 frames ",
        round(t_anim; digits = 2), " s")
````

````
Metal: 2000 steps without drawing 0.07 s, with 21 frames 6.95 s

````

## まとめ

- `fieldplot` は `field2d` の値・座標・輪郭をそのまま描く(Plots の recipe と同じ絵、同じキーワード)。
  壁は NaN(`solidcolor`)、輪郭は固体節点の halfway か shape の SDF のゼロ等値線、Makie では
  三角形メッシュと断面の交線も。`Observable` を `notify` すると描き直る(メッシュの交線は大きさが
  変わらない限り計算し直さない)。
- CairoMakie では `volume` と3次元の `contour`(等値面)は描けない(警告だけで空)。docs では
  `isosurface` で Q の等値面をメッシュにして描き、`contour`/`volume` は GLMakie のコード例にした。
- `using LatticeBoltzmann, CairoMakie` では `Box`、`Sphere`、`density`、`volume` が曖昧になる。

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

