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

本体側の関数(描画なし): `field_values(obj, name)`(名前で選んだ場、壁は NaN)、
`vorticity(sim)`(2次元はスカラー、3次元は3成分)、`q_criterion(sim)`。
Plots 拡張(#172)からも使える。

名前: `animate!` は Makie に無い(`Makie/src` を grep して確認)。`fieldplot` も無い。

````julia
using LatticeBoltzmann, CairoMakie
using LatticeBoltzmann: node_coordinates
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

`Simulation` は `grid` も `shape` も持たないので、`fieldplot` にキーワードで渡す。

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
for (k, name) in enumerate((:speed, :vorticity, :pressure, :q_criterion))
    ax = Axis(fig[k, 1]; aspect = DataAspect(), title = string(name))
    p = fieldplot!(ax, sim, name; grid, shape = cyl,
                   colormap = name in (:vorticity, :pressure) ? :balance : :viridis)
    Colorbar(fig[k, 2], p)
end
savefig("cylinder_fields", fig)
````

![](figures/55_cylinder_fields.png)

Makie の関数のまま(格子単位の座標、壁は NaN で `nan_color`)

````julia
fig2 = Figure(size = (900, 300))
heatmap(fig2[1, 1], sim, :vorticity; colormap = :balance, colorrange = (-0.02, 0.02), nan_color = :gray)
contourf(fig2[1, 2], sim, :speed; levels = 10)
savefig("cylinder_plain", fig2)
````

![](figures/55_cylinder_plain.png)

渦度の値の確認: 本体の `vorticity(sim)` と、周期境界の旧関数 `vorticity(u)` が内部で一致すること

````julia
ω = vorticity(sim)
ωp = vorticity(velocity(sim))
solid = issolid(sim)
inner = (3:size(solid, 1)-2, 3:size(solid, 2)-2)
near = [any(solid[max(i - 1, 1):min(i + 1, end), max(j - 1, 1):min(j + 1, end)]) for i in axes(solid, 1), j in axes(solid, 2)]
mask = falses(size(solid)); mask[inner...] .= true; mask .&= .!near
println("max |ω - ω_periodic| away from walls and edges: ", maximum(abs, (ω.-ωp)[mask]))
````

````
max |ω - ω_periodic| away from walls and edges: 0.0

````

## ライブ表示と動画

`animate!` は `path` を渡すと `record` で動画を書く。描くのは `every` ステップごと。

````julia
t = @elapsed animate!(sim, 400; every = 20, field = :vorticity, grid, shape = cyl,
                      colormap = :balance, colorrange = (-0.02, 0.02),
                      path = joinpath(VID, "cylinder_vorticity.gif"), framerate = 10)
println("animate! 400 steps, 21 frames: ", round(t; digits = 1), " s, GIF ",
        round(filesize(joinpath(VID, "cylinder_vorticity.gif")) / 1e6; digits = 2), " MB")
````

````
animate! 400 steps, 21 frames: 3.2 s, GIF 1.34 MB

````

Observable を直接使う形(`animate!` の中身と同じ)

````julia
obs = Observable(sim)
fig3, ax3, p3 = fieldplot(obs, :speed; grid, shape = cyl, axis = (; aspect = DataAspect()))
v1 = copy(p3.plots[1][3][])
step!(sim, 200); notify(obs)
v2 = copy(p3.plots[1][3][])
println("redrawn after notify: ", v1 != v2)
````

````
redrawn after notify: true

````

## スカラー場

ScalarField は `step!(field, sim)` で流れに運ばれるので、`animate!` に進め方の関数を渡す。

````julia
conc = ScalarField(sim; κ = 0.01, initial = (i, j) -> (i - 15)^2 + (j - 35)^2 < 64 ? 1.0 : 0.0)
animate!(conc, 300; every = 30, colorrange = (0, 1), grid, shape = cyl,
         path = joinpath(VID, "scalar.mp4")) do n
    for _ in 1:n
        step!(sim)
        step!(conc, sim)
    end
end
fig4, = fieldplot(conc; grid, shape = cyl, axis = (; aspect = DataAspect()))
savefig("scalar", fig4)
````

![](figures/55_scalar.png)

## 3次元: 球まわりの流れの断面、等値面、メッシュ

````julia
n3 = 48
sph = Sphere((24.0, 24.0, 24.0), 6.0)
sim3 = Simulation(D3Q19(), (n3, n3, n3); collision = TRT(ν = 0.02), shape = sph, force = (1e-5, 0, 0))
step!(sim3, 300)

fig5 = Figure(size = (900, 350))
for (k, a) in enumerate((:x, :y, :z))
    ax = Axis(fig5[1, k]; aspect = DataAspect(), title = "slice $a = 24")
    fieldplot!(ax, sim3, :speed; slice = (a, 24), shape = sph)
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
kz = findmin(abs.(LatticeBoltzmann.node_coordinates(gridc)[3]))[2]   # the plane z = 0

fig6 = Figure(size = (1000, 420))
ax6 = Axis(fig6[1, 1]; aspect = DataAspect(), title = "speed, z = 0")
p6 = fieldplot!(ax6, simc, :speed; grid = gridc, shape = geom, slice = (3, kz))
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
println("Q range: ", extrema(q))
p8 = contour!(ax8, sim3, :q_criterion; levels = [maximum(q) / 10], alpha = 0.5)
p9 = CairoMakie.volume!(ax8, sim3, :speed; algorithm = :mip)
println(typeof(p8).name.name, " ", size(p8[4][]), " ", typeof(p9).name.name)
````

````
Q range: (-1.7485462f-7, 3.1582803f-7)
Plot (48, 48, 48) Plot

````

## GPU(Metal)

`field_values` は `velocity(sim)` など(ホストの `Array` を返す)を通るので、Metal の配列でもそのまま描ける。
転送は描くときだけ。

````julia
using Metal
simg = Simulation(D2Q9(), (256, 96); collision = TRT(ν = 0.01), backend = MetalBackend(),
                  shape = Sphere((60.0, 48.0), 10.0), force = (1e-6, 0))
step!(simg, 100)
t_steps = @elapsed (step!(simg, 2000); Metal.synchronize())
t_anim = @elapsed animate!(simg, 2000; every = 100, field = :vorticity, path = joinpath(VID, "metal.gif"),
                           colorrange = (-0.005, 0.005), colormap = :balance)
println("Metal: 2000 steps without drawing ", round(t_steps; digits = 2), " s, with 21 frames ",
        round(t_anim; digits = 2), " s")
````

````
Metal: 2000 steps without drawing 0.06 s, with 21 frames 7.33 s

````

## まとめ

- `fieldplot` は 2次元・3次元の断面・ScalarField・PhaseField を描け、壁は NaN(`solidcolor`)、形状の
  輪郭は SDF のゼロ等値線か三角形と断面の交線。`Observable` を `notify` すると描き直る(輪郭は
  大きさが変わらない限り計算し直さない)。
- 本体の `vorticity(sim)` は、壁とドメインの端で片側差分にした以外は、周期境界の `vorticity(u)` と
  内部で一致する。
- CairoMakie では `volume` と3次元の `contour`(等値面)は描けない(警告だけで空)。docs では断面と
  メッシュを描き、等値面は GLMakie のコード例だけにした。
- `using LatticeBoltzmann, CairoMakie` では `Box`、`Sphere`、`density`、`volume` が曖昧になる。

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

