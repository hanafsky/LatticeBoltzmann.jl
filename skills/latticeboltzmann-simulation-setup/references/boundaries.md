# 壁、形状、開境界、力の評価

## 壁(固体節点)

- `solid` に `Bool` 配列か、添字を受けて `Bool` を返す関数を渡す。
- 壁は固体節点と流体節点の**中間**(halfway bounce-back)。`j == 1` と `j == ny` を固体にすると、
  流路幅は `ny - 2`、壁からの距離は `j - 3/2`。
- 領域の端は周期でつながる。閉じた箱にするには端の節点を固体にする。

## 動く壁

- 構築時: `wall_velocity = (i, j) -> j == ny ? (U, 0) : nothing`(固体節点ごとに呼ばれる)。
- 途中で変える: ステップの合間に `set_wall_velocity!(sim, f)`。時刻 `n-1 → n` のステップには
  中間の時刻の速度を与える。`sim.u` を直接書き換えるとカーネルの選び直しと検査が行われない。

```julia
nx, ny, U, ω = 32, 32, 0.05, 2π / 1000
sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.1),
                 solid = (i, j) -> j == 1 || j == ny)
for n in 1:1000
    set_wall_velocity!(sim, (i, j) -> j == ny ? (U * sin(ω * (n - 0.5)), 0) : nothing)
    step!(sim)
end
```

- GPU では `set_wall_velocity!` のたびにホストから転送が入る。CPU では動く壁のある計算は
  分岐が入って静止壁より遅い(benchmark/README.md)。
- 動く壁の補正 `6 w_q ρ_w (c_q·u_w)` の壁の密度は基準の密度 `ρ_w = 1` に固定(節点の密度は使わない)。
  節点の密度を使っていた版は、lid-driven cavity が数万〜数十万ステップで発散し、lid の速度が一様で
  ないと質量が増減した(issue #83、notebooks/25)。そのため流体の密度は 1 の近くで使う: 密度を一様に
  ρ0 にした Couette では、壁が流体に与える速度が `U/ρ0` になる(ρ0 = 1.05 で 5% 小さい)。
- 格子に沿った平らな壁が接線方向に動くとき、質量は保たれる(lid の速度が場所によって違っても、
  動く区間の両端で速度がそろっていれば全体で保たれる)。階段状の曲がった壁を動かす場合は確かめていない。

## 曲がった壁: `shape` と補間 bounce-back

`shape` を渡すと、固体節点を形状から決め、壁までの距離を使う補間 bounce-back(線形 Bouzidi)に
なる(`interpolated` の既定が `true`)。円柱の抗力は halfway より参照値に近い(notebooks/07)。

- 座標は `grid = Grid(dims; origin, spacing)`。節点 `I` はセルの中心
  `origin + (I - 1/2) * spacing` にある。`grid` を省略すると `Grid(dims)`。
- SDF の形状: `Sphere(center, radius)`(2次元では円)、`Box(lo, hi)`、`HalfSpace(point, normal)`、
  `Cylinder(center, radius; axis = 3)`(3次元、無限に長い)。`∪`、`∩`、`\`、`!` で合成する。
- `solid` と `shape` の両方を渡すと和を取る。`solid` で与えた壁は halfway のまま。
- 制約: 補間 bounce-back は動く壁・`EsotericPull()` と併用できない(随伴は使える)。`shape` に `interpolated = false` を
  付ければ halfway の壁になり、これらの制約はかからない。`shape` なしの `interpolated = true` や `grid` は不可。

```julia
nx, ny = 200, 82
grid = Grid((nx, ny); origin = (-0.5, -1.0))     # 節点 (i, j) の中心が (i - 1, j - 1.5)
shape = Sphere((40.0, 40.0), 10.0) ∪ Box((100.0, 30.0), (110.0, 50.0))
sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.04), grid, shape,
                 solid = (i, j) -> j == 1 || j == ny, force = (1e-6, 0))
```

## STL とCAD(build123d)の形状

- STL: `mesh = read_stl(path)`(`TriangleMesh`)。`iswatertight(mesh)`、`bounding_box(mesh)`、
  `solid_mask(mesh, grid)` でボクセル化。`shape = mesh` で補間 bounce-back にもできる。メッシュは3次元だけ。
- build123d: `python/lbm_export.py` で領域別の STL と `geom.json`(形式は docs/geom_json.md)を書き出し、
  Julia で `geom = read_geometry(dir)` と読む。`grid = Grid(geom; spacing = h)` で形状を覆う格子、
  `solid_mask(geom, grid)` で固体節点、`region_nodes(geom, grid, "inlet")` で開境界にする節点
  (平面で法線が座標軸に沿った領域だけ)。一連の手順は scripts/09_build123d_to_flow.jl。

```julia
geom = read_geometry("channel_cylinder")       # geom.json と領域別の STL があるディレクトリ
grid = Grid(geom; spacing = 0.01)
solid = solid_mask(geom, grid)
inlet, outlet = region_nodes(geom, grid, "inlet"), region_nodes(geom, grid, "outlet")
ū = 0.04
sim = Simulation(D3Q19(), size(grid); collision = TRT(ν = 0.04), solid,
                 velocity = (I...) -> (ū, 0, 0),
                 velocity_bc = (I...) -> inlet[I...] ? (ū, 0, 0) : nothing,
                 density_bc = (I...) -> outlet[I...] ? 1 : nothing)
```

## 開境界

`velocity_bc`(速度を与える)と `density_bc`(密度を与える。圧力は `p = (ρ - 1)/3`)。どちらも添字を
受けて、境界の節点なら値、そうでなければ `nothing` を返す関数。境界の節点は毎ステップ作り直される
(regularized 境界条件)。

配置の規則(破ると `ArgumentError`):

- 境界の節点は平らな面に並べる。軸方向の隣に、ただの流体節点がちょうど1つ(それが内向き)。
- 面の外側が流体であってはならない。流入と流出を両端に置けば、端の周期は断ち切られる。
- 外力 `force` と併用できない(a per-node force is rejected even if it is zero)。境界に接する壁は静止させる。
- 1つの節点に両方を指定しない。壁の節点(`solid`)を境界から除く: `i == 1 && !wall(i, j)`。

### 安定限界(格子 Reynolds 数 `U/ν`)

境界での流速 `U` と `ν` の比が大きいと、境界に張り付いた市松模様のモードが育って発散する。
緩和時間にはほとんどよらない。2次元の流路で測った値(notebooks/14):

| 演算子 | 密度流出 | 速度流入 |
|---|---|---|
| BGK | 7〜8 | 30 まで成長せず |
| Regularized | 5〜6 | 30 まで成長せず |
| RecursiveRegularized | 6〜7 | 30 まで成長せず |
| TRT(Λ = 3/16) | 18〜22 | 10〜14 |
| TRT(Λ = 1/24) | 8〜10 | 14〜18 |

構築時に分かる範囲で超えていれば `@warn` が出る。`CentralMoment`・`Cumulant`・乱流モデルの
限界は測っておらず、警告も出ない。3次元の限界も測っていない。

### スポンジ層

限界を超えるときは、境界の手前で粘性を上げる。`sponge_layer(n, width, factor; axis = 1, power = 2)` は
軸 `axis` の上端(添字 `n`)の手前 `width` 節点で粘性の倍率を 1 から `factor` に上げる関数を返す。

```julia
nx, ny, ν = 200, 42, 0.004
wall(i, j) = j == 1 || j == ny
U = 0.05                                   # U/ν = 12.5 は BGK の流出の限界を超える
inflow(i, j) = i == 1 && !wall(i, j) ? (U, 0.0) : nothing
outflow(i, j) = i == nx && !wall(i, j) ? 1.0 : nothing
sim = Simulation(D2Q9(), (nx, ny); collision = BGK(ν = ν), solid = wall,
                 velocity = (i, j) -> (U, 0.0), velocity_bc = inflow, density_bc = outflow,
                 sponge = sponge_layer(nx, 20, 5))   # 流出の手前20節点で粘性を最大5倍
```

- この例は層なしでは構築時に警告が出る(BGK の流出の限界 7 に対して `U/ν = 12.5`)。
- 倍率は、境界での `U/(ν × 倍率)` が限界より十分小さくなるように取る(notebooks/14 は境界での `U/(ν × 倍率)` が 3 になる倍率を取った)。
- TRT(Λ = 3/16)で流入側の限界も超えるときは、流入側にも層を置く。`sponge` には倍率の配列や
  自前の関数(添字を受けて倍率を返す)も渡せる。
- 層の中は粘性が違うので、測りたい物体や断面は層の外に置く。層は 5〜10% 遅くなる(notebooks/14)。

## 力の評価: `wall_force`

`wall_force(sim, body)` は momentum exchange 法による、流体が物体に及ぼす力(格子単位、
1ステップあたりの運動量)。抗力係数は `C_D = 2 F_x / (ρ U² L)`(2次元では `L` は直径)。

- `body` は物体の固体節点だけを選ぶ: `issolid(sim) .& (物体のまわりの箱)`。壁を含めない。
- 物体は開境界から離す(開境界の節点から出るリンクは数えない)。
- `streaming = TwoGrid()` と静止壁でだけ使える。分布をホストに写すので、毎ステップ呼ぶと遅い。
- 例: scripts/cylinder_open_boundary.jl。
