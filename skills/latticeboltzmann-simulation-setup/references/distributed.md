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

引数は `Simulation` とほぼ同じ。`solid`・`velocity`・`density`・`wall_velocity`・`sponge` の関数は
**全体の添字**で呼ばれる。配列で与えるなら全体の寸法の配列を各ランクに渡す。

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

`T`、`backend`、`streaming`、`force`、`nonequilibrium` は `Simulation` と同じ。

## 結果の取り出し

- `gather(velocity, dsim)`、`gather(density, dsim)`、`gather(issolid, dsim)`: ランク 0(`root`)に
  全体の配列を集める。すべてのランクで呼ぶ。全体の要素数が MPI の上限(`typemax(Cint)`、約 21 億)を
  超えると `ArgumentError`。
- `local_field(velocity, dsim)`: このランクの内部(halo を除く)だけ。全体の添字での範囲は
  `dsim.decomposition` の `lo` と `n`。大きな計算ではこちらでランクごとに書き出す。
- `set_wall_velocity!(dsim, f)`: 壁の速度の入れ直し(`f` は全体の添字で呼ばれる)。すべてのランクで呼ぶ。
- `wall_force` は分割した計算には無い。

## MPI なしで確かめる

`comm = LocalExchange()` と `halo = :all` にすると、全体を1ブロックのまま、周期の折り返しを halo の
交換(自分自身との交換)で置き換えた計算になる。MPI が無くても走り、`gather` は全体の配列を返す。
新しい設定で分割が効くかを、まずこれで単一領域と比べる(scripts/distributed_local_exchange.jl)。

## 使えるもの、使えないもの

使える: `TwoGrid()` と `EsotericPull()`、静止壁と動く壁(halfway bounce-back)、一様な `force`、
`sponge`、`BGK`・`TRT`・`Regularized`・`RecursiveRegularized`・`CentralMoment`・`Cumulant`、
`Smagorinsky`、CPU。

`ArgumentError` になる:

- 開境界(`velocity_bc` / `density_bc`)
- `shape` / `grid` / `interpolated`(補間 bounce-back)
- `WALE`(隣の節点の速度の交換が要る)
- `brinkman`、ほかの上に挙げていない引数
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
