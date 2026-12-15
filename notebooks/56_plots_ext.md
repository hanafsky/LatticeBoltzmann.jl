# 56. Plots.jl 拡張: 2次元の場の heatmap と GIF(issue #172)

`LatticeBoltzmannPlotsExt`(Plots を weakdep にした拡張)の動作確認と図。

- 描画なしの本体の関数 `field2d(source, name; coordinates, slice, outline)` が、場を
  `(x, y, values, solid, outline, label, xlabel, ylabel)` の配列にする。拡張はそれを描くだけ。
- `heatmap(sim, :vorticity; coordinates = grid, outline = shape)`: 物理座標の軸、形状の輪郭。
- `gif(sim, :vorticity, path; frames, every)`: `@animate` で計算しながら GIF。

Plots は `grid`(目盛りの線)と `shape`(`markershape` の別名)を recipe の前に取ってしまうので、
recipe のキーワードは `coordinates` と `outline` にした(下で確かめる)。

## 結果

- 200 × 50 の円柱まわりの流れで、渦度(物理座標の軸、円柱の SDF の輪郭)、速さ(固体節点の輪郭)、
  圧力の `contourf`、3次元の断面(面に垂直な渦度の成分)が描けた。図は下。
- GIF 40 コマ(900 × 300、コマの間に 50 ステップ)は約 1.5 s、1.2 MB(Apple M2、2回目以降の実行)。
- `grid = grid` を渡すと Plots は「Skipped grid arg」と警告し、軸は節点番号のまま。recipe の
  キーワードを `coordinates` にした理由。
- Plots も `density` を export しているので、`using LatticeBoltzmann, Plots` の後は
  `LatticeBoltzmann.density(sim)` と書く(docs の節に書いた)。

````julia
ENV["GKSwstype"] = "100"   # GR をヘッドレスで
using LatticeBoltzmann
using Plots
using Logging
````

開発中の scripts 環境では Manifest の LatticeBoltzmann の項に拡張が載っていないので、
拡張が読み込まれていなければ ext のファイルを直接読む(Pkg で解決し直した環境では不要)。

````julia
if Base.get_extension(LatticeBoltzmann, :LatticeBoltzmannPlotsExt) === nothing
    include(joinpath(pkgdir(LatticeBoltzmann), "ext", "LatticeBoltzmannPlotsExt.jl"))
end

figure_path(name) = basename(pwd()) == "notebooks" ? joinpath(mkpath("figures"), name) :
                    joinpath(mktempdir(), name)
````

````
figure_path (generic function with 1 method)
````

## 円柱まわりの流れ(2次元)

物理座標: 長さ 0.2 m × 0.05 m の流路、直径 1 cm の円柱。節点間隔 1 mm で 200 × 50。
上下は壁(solid)、左は速度境界、右は密度境界。Re = U D / ν = 0.05 × 10 / 0.0075 ≈ 67(入口の U/ν = 6.7 は TRT の目安 9 未満)。

````julia
h = 1e-3
nx, ny = 200, 50
grid = Grid((nx, ny); spacing = h)
cyl = Sphere((0.05, 0.026), 0.005)
U = 0.05
sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.0075), shape = cyl, grid,
                 solid = (i, j) -> j == 1 || j == ny,
                 velocity_bc = (i, j) -> i == 1 && 1 < j < ny ? (U, 0.0) : nothing,
                 density_bc = (i, j) -> i == nx && 1 < j < ny ? 1.0 : nothing,
                 velocity = (i, j) -> (U, 0.0), T = Float64)
step!(sim, 6000)
````

````
Simulation(D2Q9, 200×50, Float64, TRT, POCLBackend, 6000 steps)
````

描画なしの関数の中身。`values` は `(length(x), length(y))`、固体は `NaN`。

````julia
d = field2d(sim, :vorticity; coordinates = grid, outline = cyl)
(size(d.values), extrema(d.x), extrema(d.y), count(d.solid), d.label, size(d.outline.level))
````

````
((200, 50), (0.0005, 0.1995), (0.0005, 0.0495), 480, "vorticity ω", (801, 201))
````

渦度の heatmap。円柱の輪郭は SDF の 0 の等高線(節点より4倍細かく標本化)。`outline = cyl` のときは
円柱だけを描き、上下の壁(固体節点)は空白の行として見える。左右は開境界なので、渦度の差分は端で片側。
色は渦度だけ発散型(`:balance`)で 0 を中央に。

````julia
p1 = heatmap(sim, :vorticity; coordinates = grid, outline = cyl, size = (900, 300))
savefig(p1, figure_path("56_vorticity.png"));
````

![渦度](figures/56_vorticity.png)

既定(`outline = true`)は固体節点の輪郭: halfway bounce-back の壁の位置(固体と流体の中間)。
軸は節点の番号 i, j。

````julia
p2 = heatmap(sim, :speed; size = (900, 300))
savefig(p2, figure_path("56_speed.png"));
````

![速さ](figures/56_speed.png)

圧力、`contourf` もそのまま使える。

````julia
p3 = contourf(sim, :pressure; coordinates = grid, outline = cyl, size = (900, 300));
````

`grid` と `shape` を recipe のキーワードにできない理由の確認: `grid = grid` を渡すと Plots が
目盛りの線の指定として先に取り、recipe には届かない。

````julia
logbuf = IOBuffer()
p_bad = with_logger(SimpleLogger(logbuf)) do
    heatmap(sim, :speed; grid)
end
(first(split(String(take!(logbuf)), '\n')), p_bad[1][:xaxis][:extrema], p1[1][:xaxis][:extrema])
````

````
("┌ Warning: Skipped grid arg Grid{2, Float64}((200, 50), [0.0, 0.0], 0.001).", Plots.Extrema(0.5, 200.5), Plots.Extrema(0.0, 0.2))
````

## GIF

1コマ目は今の状態、コマの間に `step!(sim, every)`。色の範囲は `clims` で固定する(コマごとに
自動にすると色がちらつく)。

````julia
gif_path = joinpath(mktempdir(), "56_vorticity.gif")
t = @elapsed g = gif(sim, :vorticity, gif_path; frames = 40, every = 50, fps = 15,
                     coordinates = grid, outline = cyl, clims = (-0.02, 0.02), size = (900, 300))
(t, filesize(gif_path))
````

````
(1.529638792, 1162014)
````

連成した場(流れ + スカラー)は `advance!` を渡す形で。

````julia
field = ScalarField(sim; κ = 0.01, initial = (i, j) -> 20 < i < 30 && 20 < j < 32 ? 1.0 : 0.0)
gif2 = joinpath(mktempdir(), "56_scalar.gif")
gif(field, :scalar, gif2; frames = 10, outline = cyl, coordinates = grid, size = (900, 300)) do f
    for _ in 1:50
        step!(sim)
        step!(f, sim)
    end
end
filesize(gif2)
````

````
70081
````

## 3次元の断面

`slice = axis => index` で、その軸に垂直な面。渦度は面に垂直な成分。

````julia
sim3 = Simulation(D3Q19(), (24, 16, 12); collision = BGK(ν = 0.05), shape = Sphere((12.0, 8.0, 6.0), 3.0),
                  velocity = (i, j, k) -> (0.02 * sin(2π * j / 16), 0.0, 0.01))
step!(sim3, 50)
p4 = plot(heatmap(sim3, :vorticity; outline = Sphere((12.0, 8.0, 6.0), 3.0), slice = 3 => 6),
          heatmap(sim3, :speed; slice = 2 => 8), size = (900, 300))
savefig(p4, figure_path("56_slice3d.png"));
````

![3次元の断面](figures/56_slice3d.png)

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

