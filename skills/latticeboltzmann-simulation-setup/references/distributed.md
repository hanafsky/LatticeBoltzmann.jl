# 分割実行(MPI、`DistributedSimulation`)

全体の格子を直交するブロックに分け、複数のプロセス(MPI のランク)で進める。各ランクは自分の
ブロックに1層の halo を足した `Simulation` を持ち、各ステップの前に、面を横切る分布だけを隣の
ランクと交換する。全体を1つの `Simulation` で進めた計算と**ビット単位で一致する**(`TwoGrid()` と
`EsotericPull()` の両方。2、3、4、8 ランクで確かめた記録が notebooks/21 にある)。

## 有効にする

MPI.jl は LatticeBoltzmann の依存ではない(弱い依存)。利用者の環境に MPI.jl を入れてもらい、
`using MPI` するとパッケージ拡張 LatticeBoltzmannMPIExt が有効になる。読み込まれたかは
`Base.get_extension(LatticeBoltzmann, :LatticeBoltzmannMPIExt) !== nothing` で確かめる。

## 作り方

引数は `Simulation` とほぼ同じ。`solid`・`velocity`・`density`・`wall_velocity`・`sponge`・`velocity_bc`・
`density_bc`・`brinkman` の関数は**全体の添字**で呼ばれる。配列で与えるなら全体の寸法の配列を各ランクに
渡す。`shape` と `grid` も全体のもの(`grid` は節点数 `dims` の `Grid`、省略すると `Grid(dims)`)を
そのまま渡す。窓の節点の座標は、全体の格子での座標から求める(原点と間隔によらず単一領域と同じ値)。

```julia
# channel_mpi.jl
using MPI, LatticeBoltzmann
MPI.Init()

nx, ny = 256, 64
wall(i, j) = j == 1 || j == ny
dsim = DistributedSimulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.05), force = (1e-6, 0),
                             solid = wall, T = Float32)
step!(dsim, 1000)                 # すべてのランクで同じ回数呼ぶ
u = gather(velocity, dsim)        # ランク 0 では全体の配列、他のランクでは nothing
```

起動は MPI.jl が同梱する `mpiexec` で行う。Julia の中で `MPI.mpiexec()` が返すコマンドを使う
(ライブラリの検索パスなどの環境変数もそのコマンドに入っている)。1ランク1スレッドにする:

```julia
using MPI
run(`$(MPI.mpiexec()) -n 4 $(Base.julia_cmd()) -t 1 --project channel_mpi.jl`)
```

主なキーワード引数:

| 引数 | 意味 |
|---|---|
| `comm` | 既定は `MPI.COMM_WORLD`(`using MPI` したとき)。`LocalExchange()` は1プロセスの中での交換 |
| `procs` | 各軸の分割数のタプル。既定は `MPI.Dims_create`。積がランク数と一致すること |
| `halo` | `:split`(既定。分割する軸だけ)か `:all`(すべての軸。分割数 1 の軸は自分自身と交換) |

`T`、`backend`、`streaming`、`force`、`nonequilibrium`、`interpolated` は `Simulation` と同じ。

開境界と形状のある例(scripts/07 の Schäfer-Turek 2D-1 を分割したもの。全体は notebooks/23):

```julia
using MPI, LatticeBoltzmann
MPI.Init()
N = 10; H = 41; nx, ny = 22N + 1, H + 2; umax = 0.06
wall(i, j) = j == 1 || j == ny
prof(j) = 4umax * (j - 1.5) * (H - (j - 1.5)) / H^2
dsim = DistributedSimulation(D2Q9(), (nx, ny); collision = TRT(ν = 2umax / 3 * N / 20), T = Float64,
                             grid = Grid((nx, ny); origin = (-0.5, -1.0)), shape = Sphere((2.0N, 2.0N), N / 2),
                             solid = wall, velocity = (i, j) -> (wall(i, j) ? 0.0 : prof(j), 0.0),
                             velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (prof(j), 0.0) : nothing,
                             density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing)
step!(dsim, 10_000)
F = wall_force(dsim, (i, j) -> 14 <= i <= 28 && !wall(i, j))   # すべてのランクで呼ぶ。どのランクも同じ値
```

## 結果の取り出し

- `gather(velocity, dsim)`、`gather(density, dsim)`、`gather(issolid, dsim)`: ランク 0(`root`)に
  全体の配列を集める。すべてのランクで呼ぶ。全体の要素数が MPI の上限(`typemax(Cint)`、約 21 億)を
  超えると `ArgumentError`。
- `local_field(velocity, dsim)`: このランクの内部(halo を除く)だけ。全体の添字での範囲は
  `dsim.decomposition` の `lo` と `n`。大きな計算ではこちらでランクごとに書き出す。
- `set_wall_velocity!(dsim, f)`: 壁の速度の入れ直し(`f` は全体の添字で呼ばれる)。すべてのランクで呼ぶ。
- `set_force!(dsim, F)`: replace the body force. A per-node force (at construction or here) is a function of
  the global indices or an array of the global shape `(dims..., D)`. Call it on every rank.
- `set_inverse_permeability!(dsim, α)`: 逆透過率の入れ直し(数、全体の添字の関数、全体の寸法の配列)。
  すべてのランクで呼ぶ。範囲外の値があれば、どのランクも書き換えずに例外になる。
- `wall_force(dsim, body)`: 物体にかかる力。`body` は全体の寸法の `Bool` 配列か全体の添字の関数。
  すべてのランクで呼び、どのランクも同じ値を受け取る(各ランクの内部の流体節点の和を MPI の Allreduce で足す)。
  和の順が変わるので単一領域の値とは丸め誤差だけ違う(倍精度の相対差で 1e-15 程度。notebooks/23)。
  先に halo を交換するので、呼んでも次の `step!` の結果は変わらない。単一領域と同じく `TwoGrid()` で
  壁が静止している計算だけ。

## MPI なしで確かめる

`comm = LocalExchange()` と `halo = :all` にすると、全体を1ブロックのまま、周期の折り返しを halo の
交換(自分自身との交換)で置き換えた計算になる。MPI が無くても走り、`gather` は全体の配列を返す。
新しい設定で分割が効くかを、まずこれで単一領域と比べる(scripts/distributed_local_exchange.jl)。

## 使えるもの、使えないもの

使える: `TwoGrid()` と `EsotericPull()`、静止壁と動く壁(halfway bounce-back)、一様な `force` と per-node `force`(global indices)、
`sponge`、開境界(`velocity_bc` / `density_bc`)、`brinkman`、SDF の形状(`Sphere`、`Box`、`Cylinder`
などとその合成)と補間 bounce-back、`wall_force`、`BGK`・`TRT`・`Regularized`・`RecursiveRegularized`・
`CentralMoment`・`Cumulant`、`Smagorinsky`、CPU。場はどれも単一領域とビット一致する(2D と 3D、
分割する軸が開境界に垂直でも平行でも。2〜4 ランクで確かめた記録が notebooks/23)。

開境界の置き方の制約(法線が決まること、外側が流体でないこと、外力と併用しないこと)は単一領域と
同じ。違反は、その節点を内部に持つランクで `ArgumentError` になり、すべてのランクで例外になる。
メッセージの節点の添字はそのランクの窓の添字(halo を含む)。開境界の安定限界の警告は、各ランクが
自分の内部の節点だけで判定する(単一領域より出にくいことがある)。

`ArgumentError` になる:

- `WALE`(隣の節点の速度の交換が要る)
- メッシュと CAD の形状(`TriangleMesh`、`read_geometry`。ボクセル化を窓ごとに組めない)
- ほかの上に挙げていない引数
- MPI での実行で CPU 以外のバックエンド(GPU は未対応)

## 速さの目安

Apple M2、1ランク1スレッド、Float32、TRT、全体の格子を固定してランク数を変えた記録(notebooks/21)。
同じマシンで他の計算が走っている負荷のある状態(ロードアベレージ 7〜8)での目安で、2回の計測の範囲:

| 格子 | 1 ランク | 2 ランク | 4 ランク |
|---|---|---|---|
| D2Q9 1024² | 58〜70 MLUPS | 112〜154 | 169〜178 |
| D3Q19 128³ | 25〜26 MLUPS | 19 | 34 |

halo の交換が1ステップに占める割合は 2 ランクで 2〜11%、4 ランクで 15〜26%。D3Q19 の 2 ランクは
1ランクより遅かった(原因は切り分けていない)。halo の層も計算するので、1ランクあたりの節点が
少ない(細い)分割ほど無駄が増える。
