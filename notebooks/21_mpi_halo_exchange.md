# MPI: 領域分割と halo の交換

全体の格子を直交するブロックに分けて、複数のプロセス(MPI のランク)で進める仕組み(issue #44)と、
その検証(issue #46)。

1. 領域分割: 割り切れない寸法の分け方と、全体の添字への対応
2. 面を横切る分布: 送る方向の数
3. 1プロセスでの確認: 周期の折り返しを halo の交換で置き換えて、ふつうの `Simulation` とビット一致するか
4. 複数ランクでの一致: 2、3、4、8 ランクの結果(`test/mpi/compare.jl` の出力)
5. 計測: 1、2、4 ランクの MLUPS と、halo の交換が1ステップに占める時間の割合

このスクリプトは1プロセスで `include` すると 1〜3 を実行する。5 の計測は `mpiexec` で起動したときだけ
走る:

```
mpiexec -n 4 julia -t 1 --project=scripts scripts/21_mpi_halo_exchange.jl
```

`mpiexec` は MPI.jl が同梱するもの(`MPI.mpiexec()` が返すコマンド)を使う。

## 設計

各ランクは、自分のブロックに1層の halo を足した窓を、ふつうの `Simulation` として持つ。カーネルには
手を入れていない。

- カーネルは「領域の端は周期」で書かれている。halo を含む窓全体をそのまま進めると、halo の節点は
  窓の反対側を読んで意味のない値を計算するが、内部の節点が読むのは隣までなので、窓の端で折り返す
  ことはない。
- 内部の節点が halo から読むのは、halo の節点から内部へ向かう分布(面を横切る分布)だけ。それを各
  ステップの前に、その節点を内部に持つランクから受け取って上書きする。
- 固体のフラグと壁の速度は、全体の添字で与えた関数から halo の節点でも求まるので交換しない。
- 分割しない軸には halo を付けない。その軸ではカーネルの周期の折り返しが、全体の周期そのもの。
- 辺と角は、軸ごとの順次交換で運ぶ。後の軸の面は先の軸の halo の層まで含めて送るので、斜めの分布は
  1つ目の軸で隣の halo に入り、2つ目の軸で対角のランクに届く。メッセージは 2D で 4 つ、3D で 6 つ。

`EsotericPull` では、分布の置き場所が直前のステップの偶奇で変わる。奇数の方向 `o` は出した節点 `y`
の `f[y, P ? o : o-1]`、偶数の方向 `e` は受け手の節点 `x = y + c_e` の `f[x, P ? e : e+1]`
(`P` は直前のステップが奇数か)。送る組(面を横切る分布)は二格子pullと同じで、置き場所だけが違う。
出した節点が固体なら、その置き場所には受け手の流体節点が自分で書いた bounce-back の値が入っている
ので、上書きしない。

````julia
using LatticeBoltzmann
using LatticeBoltzmann: Decomposition, block_range, global_index, window_size, interior,
                        crossing_directions, exchange_halos!
using MPI
using Printf
````

## 領域分割

13 節点を 4 つに分けると、前のブロックから順に1節点ずつ多く持つ。

````julia
for c in 0:3
    println("ブロック $c: ", block_range(13, 4, c))
end
````

````
ブロック 0: 1:4
ブロック 1: 5:7
ブロック 2: 8:10
ブロック 3: 11:13

````

2次元の 13×10 を 4×1 に分けたときの、最後のブロック(位置 3、全体の 11〜13)の窓。halo は分割する軸(1つ目)だけに
付く。窓の端の halo は、全体の端をまたぐと周期で折り返した全体の添字になる。

````julia
dec = Decomposition((13, 10), (4, 1), (3, 0))
println("節点 ", dec.n, "、窓 ", window_size(dec), "、内部 ", interior(dec))
println("窓の (1, 1) → 全体 ", global_index(dec, (1, 1)), "、窓の (", window_size(dec)[1], ", 1) → 全体 ",
        global_index(dec, (window_size(dec)[1], 1)))
````

````
節点 (3, 10)、窓 (5, 10)、内部 CartesianIndices((2:4, 1:10))
窓の (1, 1) → 全体 (10, 1)、窓の (5, 1) → 全体 (1, 1)

````

## 面を横切る分布

面あたりに送る方向の数。D3Q19 では 19 本中 5 本。

````julia
for lat in (D2Q9(), D3Q19(), D3Q27())
    println(rpad(nameof(typeof(lat)), 6), length(crossing_directions(lat, 1, 1)), " / ", nq(lat))
end
````

````
D2Q9  3 / 9
D3Q19 5 / 19
D3Q27 9 / 27

````

## 1プロセスでの確認

`LocalExchange()` と `halo = :all` にすると、全体を1ブロックのまま、すべての軸の周期の折り返しを
halo の交換(自分自身との交換)で置き換えた計算になる。辺・角、固体、偶奇の扱いがすべて通る。
外力で流す障害物まわりの流れで、二格子pullと Esoteric pull を比べる。

````julia
function self_exchange(lat, streaming; T = Float64, steps = 50)
    D = spacedim(lat)
    dims = D == 2 ? (24, 17) : (12, 9, 7)
    n = dims[end]
    solid = (I...) -> sum(abs2, (I[1] - 6, I[2] - 6)) <= 6 || I[end] == 1 || I[end] == n
    kw = (; collision = TRT(ν = 0.03), streaming, T, solid, force = ntuple(d -> d == 1 ? 1e-5 : 0.0, D))
    ref = Simulation(lat, dims; kw...)
    dsim = DistributedSimulation(lat, dims; comm = LocalExchange(), halo = :all, kw...)
    step!(ref, steps)
    step!(dsim, steps)
    return gather(velocity, dsim) == velocity(ref) && gather(density, dsim) == density(ref)
end

for lat in (D2Q9(), D3Q19(), D3Q27()), streaming in (TwoGrid(), EsotericPull())
    println(rpad(nameof(typeof(lat)), 6), rpad(nameof(typeof(streaming)), 13), "ビット一致: ",
            self_exchange(lat, streaming))
end
````

````
D2Q9  TwoGrid      ビット一致: true
D2Q9  EsotericPull ビット一致: true
D3Q19 TwoGrid      ビット一致: true
D3Q19 EsotericPull ビット一致: true
D3Q27 TwoGrid      ビット一致: true
D3Q27 EsotericPull ビット一致: true

````

## 複数ランクでの一致

`test/mpi/compare.jl` を 2、3、4、8 ランクで実行した結果(`LBM_MPI_FULL=1`、すべての組)。題材は
外力で流す障害物まわりの流れ、分割の境界と全体の継ぎ目に載る障害物、Taylor-Green 渦、動く壁、
スポンジ層。D2Q9(13×10)、D3Q19・D3Q27(7×6×5)、二格子pullと Esoteric pull、BGK・TRT・
Smagorinsky・Cumulant、Float64 と Float32。分割数は `MPI.Dims_create` の既定と、1つの軸だけを分ける形
(8 ランクで 13 節点を分けると1ランクあたり1〜2節点)。7 ステップ進めて、速度・密度・固体のフラグを
2 ステップ後と 7 ステップ後(偶数・奇数のステップの後)に、速度・密度・固体のフラグと、流体節点の衝突後の
分布を、ランク 0 で全体の `Simulation` と `isequal` で比べる(`==` と違い 0.0 と -0.0 も区別する)。

```
ランク数 2: 244 組のうち 244 組がビット一致
ランク数 3: 244 組のうち 244 組がビット一致
ランク数 4: 336 組のうち 336 組がビット一致
ランク数 8: 156 組のうち 156 組がビット一致
```

8 ランクでは、1つの軸だけを 8 に分ける形が寸法を超えるものを除くので組が少ない。3次元の既定の分割は
2×2×2 で、D3Q27 の体対角の分布が3つの軸の交換を順に通って届く。

二格子pullも Esoteric pull も、全体で組んだ計算とビット単位で一致した。同じ節点では同じ値から同じ順に
計算し(衝突は節点の中で閉じている)、CPU の配列の余白は計算の結果に影響しないため。スポンジ層は、
倍率 1 でも `scale_viscosity` を通すと緩和率が丸めで変わることがあるので、全体のどこかにスポンジ層が
あれば、すべてのランクで節点ごとの倍率の配列を持たせて揃えている。

## 計測

1ランク1スレッド(`-t 1`。KernelAbstractions の CPU バックエンドは Julia のスレッド数を計算ユニットの
数に使う)、Float32、TRT、静止壁。全体の格子を固定して分割数を変える(強スケーリング)。halo の交換は
`exchange_halos!`(pack、送受信、unpack)の時間で、各ランクの割合の最大を出す。

````julia
function bench(lat, dims; steps = 200, T = Float32)
    comm = MPI.COMM_WORLD
    D = spacedim(lat)
    dsim = DistributedSimulation(lat, dims; collision = TRT(ν = 0.02), T, solid = (I...) -> I[end] == 1,
                                 force = ntuple(d -> d == 1 ? 1e-6 : 0.0, D))
    step!(dsim, 10)
    texchange = 0.0
    MPI.Barrier(comm)
    t0 = time_ns()
    for _ in 1:steps
        t1 = time_ns()
        exchange_halos!(dsim)
        texchange += (time_ns() - t1) / 1e9
        step!(dsim.sim, 1)
    end
    MPI.Barrier(comm)
    elapsed = (time_ns() - t0) / 1e9
    mlups = prod(dims) * steps / elapsed / 1e6
    fraction = MPI.Allreduce(texchange / elapsed, max, comm)
    return mlups, fraction, dsim.decomposition.procs
end
````

````
bench (generic function with 1 method)
````

スクリプトとして起動したとき(`mpiexec -n 1` も含む)だけ計測する

````julia
if abspath(PROGRAM_FILE) == @__FILE__
    MPI.Init()
    for (lat, dims) in ((D2Q9(), (1024, 1024)), (D3Q19(), (128, 128, 128)))
        mlups, fraction, procs = bench(lat, dims)
        if MPI.Comm_rank(MPI.COMM_WORLD) == 0
            @printf("%-6s %-12s ランク %d (%s): %7.1f MLUPS、halo の交換 %4.1f%%\n", nameof(typeof(lat)),
                    join(dims, "×"), MPI.Comm_size(MPI.COMM_WORLD), join(procs, "×"), mlups, 100 * fraction)
        end
    end
end
````

結果(Apple M2、2回の計測。同じマシンで他の計算も走っていて、ロードアベレージは 7〜8 だった。
M2 は性能コア 4 と高効率コア 4 なので、どのコアに載るかでも値が変わる。目安として読む):

```
D2Q9   1024×1024    ランク 1 (1×1):    57.6 MLUPS、halo の交換  0.0%
D3Q19  128×128×128  ランク 1 (1×1×1):    24.9 MLUPS、halo の交換  0.0%
D2Q9   1024×1024    ランク 2 (2×1):   154.4 MLUPS、halo の交換  1.7%
D3Q19  128×128×128  ランク 2 (2×1×1):    19.3 MLUPS、halo の交換  5.9%
D2Q9   1024×1024    ランク 4 (2×2):   178.2 MLUPS、halo の交換 24.5%
D3Q19  128×128×128  ランク 4 (2×2×1):    34.3 MLUPS、halo の交換 15.2%

D2Q9   1024×1024    ランク 1 (1×1):    69.7 MLUPS、halo の交換  0.0%
D3Q19  128×128×128  ランク 1 (1×1×1):    26.4 MLUPS、halo の交換  0.0%
D2Q9   1024×1024    ランク 2 (2×1):   111.8 MLUPS、halo の交換 11.1%
D3Q19  128×128×128  ランク 2 (2×1×1):    19.1 MLUPS、halo の交換  5.9%
D2Q9   1024×1024    ランク 4 (2×2):   168.9 MLUPS、halo の交換 26.4%
D3Q19  128×128×128  ランク 4 (2×2×1):    33.5 MLUPS、halo の交換 15.4%
```

4 ランクでは1ランクの 2.5〜3 倍。halo の交換の割合は、2 ランクで 2〜11%、4 ランクで 15〜26%。
D3Q19 の 2 ランクが1ランクより遅いのは、負荷の高い状態での計測のばらつきか、窓の形(66×128×128)の
影響かを切り分けていない。halo の交換の時間には、他のランクを待つ時間(負荷の偏り)も含まれる。
1ランクあたりの halo の層の計算(窓の端の2層ぶん)も、交換とは別に余分にかかっている。

## 対応している機能と、まだのもの

対応: 二格子pull と Esoteric pull、静止壁と動く壁(halfway bounce-back、`set_wall_velocity!`)、一様な
外力、スポンジ層、節点の中で閉じる衝突演算子(BGK、TRT、Regularized、RecursiveRegularized、
CentralMoment、Cumulant)、Smagorinsky、CPU。

まだ(`ArgumentError`): 開境界(法線を決める検査が窓の端で周期に折り返してしまう)、形状と補間
bounce-back(形状の座標を窓にずらす `Grid` が要る)、WALE(隣の節点の速度の halo が要る)、多孔度
`brinkman`(逆透過率の関数を全体の添字で呼ぶ仕組みと、全体で揃える判定が要る)、GPU と
MPI の組み合わせ(issue #45)。`wall_force` も分割した計算には無い(ランクごとの和の集約が要る)。

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

