# 分割実行: 開境界・補間 bounce-back・wall_force(チャネル内円柱)

issue #78。`DistributedSimulation` が開境界(`velocity_bc` / `density_bc`)、SDF の形状と補間
bounce-back(`shape`、`grid`、`interpolated`)、`wall_force` に対応したので、scripts/07 の
Schäfer-Turek 2D-1(チャネル内の円柱、Re = 20)と、その3次元版(正方形断面の流路を貫く円柱)を
分割して走らせ、全体を1つの `Simulation` で進めた計算と比べる。

- 速度と密度の場は、全体の計算とビット単位で一致するはず(各節点で同じ値から同じ順に計算する)。
- 力(`wall_force`)はランクごとの和を足し合わせるので、加算の順が変わり、丸め誤差の範囲で違う。

1プロセスで `include` すると、`LocalExchange()`(自分自身との交換、分割数 1)で短く確かめる。
分割数 2、3、4 の比較は、スクリプトとして起動したとき(ふつうは `mpiexec` で。環境変数
`LBM_RUN_MPI=1` で `include` したときも)だけ走る:

```
mpiexec -n 4 julia -t 1 --project=scripts scripts/23_distributed_cylinder.jl
```

分割数は `MPI.Dims_create` の既定と、1つの軸だけを分ける形(流れの向きの軸 = 開境界の面に垂直な軸、
それに垂直な軸)のすべてを試す。

## 仕組み

- 開境界の節点の更新(regularized 境界条件)は節点の中で閉じていて、隣の節点については「固体か
  どうか」しか読まない。法線(軸方向の隣のうち、ただの流体節点の向き)と配置の検査は、内部の節点では
  隣が窓の中にあるので全体と同じになる。halo の節点では隣が窓の反対側に折り返して検査が誤って
  失敗するので、そこでは例外にしない(その節点を内部に持つランクが検査する)。
- 開境界の節点を1つも持たないランクも、カーネルの形を全体と揃える。
- 形状の座標は、窓の添字を全体の添字に直してから全体の `Grid` で求める(`WindowGrid`)。原点を
  ずらした `Grid` では、原点と間隔が2進で割り切れないとき座標の丸めが変わり、全体の端をまたぐ
  halo の節点も領域の外の座標になってしまう。
- `wall_force` は、壁から戻る分布に halo の分布を使うので先に halo を交換し、内部の流体節点について
  ランクごとに和を取って `Allreduce` で足す。

````julia
using LatticeBoltzmann
using LatticeBoltzmann: SVector
using MPI
using Printf
````

## 題材

2D-1: チャネル 2.2 × 0.41、円柱の直径 0.1、中心 (0.2, 0.2)。scripts/07 と同じ組み方(流入の節点が
x = 0、壁面が y = 0 と y = H)。Re = Ū D / ν = 20。

````julia
function cylinder_2d(N; T = Float64, umax = 0.06)
    N % 10 == 0 || throw(ArgumentError("N は10の倍数にしてください"))
    H = 41 * (N ÷ 10)
    nx, ny = 22N + 1, H + 2
    ū = 2umax / 3
    grid = Grid((nx, ny); origin = (-0.5, -1.0))
    shape = Sphere((2.0N, 2.0N), N / 2)
    wall(i, j) = j == 1 || j == ny
    prof(j) = 4umax * (j - 1.5) * (H - (j - 1.5)) / H^2
    inflow(i, j) = i == 1 && !wall(i, j) ? (prof(j), 0.0) : nothing
    outflow(i, j) = i == nx && !wall(i, j) ? 1.0 : nothing
    # 初期場は流入と同じ流れ(起動時の圧力波を弱くする)
    init(i, j) = (wall(i, j) ? 0.0 : prof(j), 0.0)
    body(i, j) = 1.4N <= i <= 2.6N + 2 && 1.4N <= j <= 2.6N + 2 && !wall(i, j)
    kw = (; collision = TRT(ν = ū * N / 20), T, grid, shape, solid = wall, velocity_bc = inflow,
          density_bc = outflow, velocity = init)
    return (; dims = (nx, ny), kw, body, scale = ū^2 * N / 2, ū)
end
````

````
cylinder_2d (generic function with 1 method)
````

3次元版: 正方形断面(一辺 H = 4.1 D)の流路を z 方向に貫く円柱。長さ 2.5 / 0.41 × H、円柱の中心は
流入から 5 D、下の壁から 2 D(Schäfer-Turek の 3D-1Z に倣った配置。参照値とは比べない)。

````julia
function cylinder_3d(N; T = Float32, umax = 0.06)
    N % 10 == 0 || throw(ArgumentError("N は10の倍数にしてください"))
    H = 41 * (N ÷ 10)
    nx, ny, nz = 25N + 1, H + 2, H + 2
    ū = 4umax / 9                              # 断面の平均流速(放物線の積)
    grid = Grid((nx, ny, nz); origin = (-0.5, -1.0, -1.0))
    shape = Cylinder((5.0N, 2.0N, 0.0), N / 2; axis = 3)
    wall(i, j, k) = j == 1 || j == ny || k == 1 || k == nz
    prof(j, k) = 16umax * (j - 1.5) * (H - (j - 1.5)) * (k - 1.5) * (H - (k - 1.5)) / H^4
    inflow(i, j, k) = i == 1 && !wall(i, j, k) ? (prof(j, k), 0.0, 0.0) : nothing
    outflow(i, j, k) = i == nx && !wall(i, j, k) ? 1.0 : nothing
    init(i, j, k) = (wall(i, j, k) ? 0.0 : prof(j, k), 0.0, 0.0)
    body(i, j, k) = 4.4N <= i <= 5.6N + 2 && 1.4N <= j <= 2.6N + 2 && !wall(i, j, k)
    kw = (; collision = TRT(ν = ū * N / 20), T, grid, shape, solid = wall, velocity_bc = inflow,
          density_bc = outflow, velocity = init)
    return (; dims = (nx, ny, nz), kw, body, scale = ū^2 * N * H / 2, ū)
end
````

````
cylinder_3d (generic function with 1 method)
````

## 1プロセスでの確認(`LocalExchange`)

分割数 1 で、全体の端(周期の継ぎ目)を halo の交換で置き換える。流入と流出の節点が halo にも現れる
(`halo = :all`)ので、halo での法線の扱いも通る。

````julia
function local_check(case, nsteps)
    ref = Simulation(D2Q9(), case.dims; case.kw...)
    dsim = DistributedSimulation(D2Q9(), case.dims; comm = LocalExchange(), halo = :all, case.kw...)
    step!(ref, nsteps)
    step!(dsim, nsteps)
    same = isequal(gather(velocity, dsim), velocity(ref)) && isequal(gather(density, dsim), density(ref))
    F, Fref = wall_force(dsim, case.body), wall_force(ref, case.body)
    return (; same, cd = F[1] / case.scale, force_equal = isequal(F, Fref))
end

const RUN_MPI = abspath(PROGRAM_FILE) == (@__FILE__) || get(ENV, "LBM_RUN_MPI", "0") == "1"
if !RUN_MPI
    r = local_check(cylinder_2d(10), 200)
    @printf("LocalExchange: 場のビット一致 %s、力のビット一致 %s、200 ステップ後の C_D = %.4f\n",
            r.same, r.force_equal, r.cd)
end
````

````
LocalExchange: 場のビット一致 true、力のビット一致 true、200 ステップ後の C_D = 8.8719

````

## 複数ランクでの比較

ランク 0 で全体の計算を1回だけ進め、分割数を変えた分割実行と比べる。力は途中でも数回比べる
(力の評価の halo 交換が、その後のステップの結果を変えないことも同時に確かめる)。

````julia
function procs_choices(D, nranks, dims)
    choices = [Tuple(MPI.Dims_create(nranks, zeros(Int, D)))]
    for d in 1:D
        push!(choices, ntuple(e -> e == d ? nranks : 1, D))
    end
    return unique(filter(p -> all(p .<= dims), choices))
end

function compare_ranks(lat, case, nsteps; nchecks = 4)
    comm = MPI.COMM_WORLD
    rank = MPI.Comm_rank(comm)
    D = length(case.dims)
    # 全体の計算(ランク 0)。途中の力と最後の場を残す
    ref = nothing
    refF = SVector{D,Float64}[]
    t_ref = 0.0
    if rank == 0
        t_ref = @elapsed begin
            ref = Simulation(lat, case.dims; case.kw...)
            for _ in 1:nchecks
                step!(ref, nsteps ÷ nchecks)
                push!(refF, wall_force(ref, case.body))
            end
        end
    end
    results = []
    for procs in procs_choices(D, MPI.Comm_size(comm), case.dims)
        t = @elapsed begin
            dsim = DistributedSimulation(lat, case.dims; procs, case.kw...)
            F = SVector{D,Float64}[]
            for _ in 1:nchecks
                step!(dsim, nsteps ÷ nchecks)
                push!(F, wall_force(dsim, case.body))
            end
        end
        u, ρ = gather(velocity, dsim), gather(density, dsim)
        if rank == 0
            same = isequal(u, velocity(ref)) && isequal(ρ, density(ref))
            rel = maximum(maximum(abs, F[k] - refF[k]) / max(maximum(abs, refF[k]), floatmin(Float64))
                          for k in 1:nchecks)
            push!(results, (; procs, same, rel, cd = F[end][1] / case.scale, cl = F[end][2] / case.scale, t))
        end
    end
    return (; results, t_ref)
end

function report_ranks()
    rank = MPI.Comm_rank(MPI.COMM_WORLD)
    n = MPI.Comm_size(MPI.COMM_WORLD)
    c2 = cylinder_2d(10)
    c3 = cylinder_3d(10)
    for (name, lat, case, nsteps) in (("2D-1 N = 10, Float64", D2Q9(), c2, 4 * (round(Int, 3 * c2.dims[1] / c2.ū) ÷ 4)),
                                      ("3D N = 10, Float32", D3Q19(), c3, 1200))
        r = compare_ranks(lat, case, nsteps)
        rank == 0 || continue
        @printf("%s、%d ステップ、ランク数 %d(全体の計算 %.1f 秒)\n", name, nsteps, n, r.t_ref)
        for x in r.results
            @printf("  procs = %-10s 場のビット一致 %-5s 力の相対差の最大 %.1e  C_D = %.4f  C_L = %.4f  (%.1f 秒)\n",
                    string(x.procs), x.same, x.rel, x.cd, x.cl, x.t)
        end
    end
end
````

````
report_ranks (generic function with 1 method)
````

スクリプトとして起動したとき(または LBM_RUN_MPI=1)だけ走る(ふつうの `include` では走らない)

````julia
if RUN_MPI
    MPI.Init()
    report_ranks()
end
````

## 記録(複数ランク)

Apple M2、1ランク1スレッドで `mpiexec -n 2`、`3`、`4` を走らせた出力(2026-12-13)。2D-1 は流入から
流出まで約3回通過するぶん(16572 ステップ)、3次元版は 1200 ステップ(定常には達していない)。

| 題材 | ランク数 | 分割数 | 場のビット一致 | 力の相対差の最大 |
|---|---|---|---|---|
| 2D-1 N = 10、Float64 | 2 | (2, 1)、(1, 2) | すべて一致 | 0、4.6e-16 |
| 2D-1 N = 10、Float64 | 3 | (3, 1)、(1, 3) | すべて一致 | 0、0 |
| 2D-1 N = 10、Float64 | 4 | (2, 2)、(4, 1)、(1, 4) | すべて一致 | 4.6e-16、0、4.6e-16 |
| 3D N = 10、Float32 | 2 | (2, 1, 1)、(1, 2, 1)、(1, 1, 2) | すべて一致 | 0 |
| 3D N = 10、Float32 | 3 | (3, 1, 1)、(1, 3, 1)、(1, 1, 3) | すべて一致 | 0 |
| 3D N = 10、Float32 | 4 | (2, 2, 1)、(4, 1, 1)、(1, 4, 1)、(1, 1, 4) | すべて一致 | 0 |

- 速度と密度の場は、どの分割でも全体の計算とビット単位で一致した。分割する軸が流れの向き(開境界の
  面に垂直、3 分割と 4 分割では流入も流出も持たないランクがある)でも、それに垂直な向きでも同じ。
- 力の相対差は 0 か 4.6e-16(倍精度の丸め1つ分程度)。ランクごとの和を足す順が変わるため。
  test/mpi/compare.jl では上限を 1e-12 にしてある(小さな題材で測った最大は 2.8e-15)。
- 係数は全体の計算と同じ値: 2D-1 で C_D = 5.6868、C_L = 0.0118(3回通過の時点。scripts/07 の
  定常値 5.6855 にまだ近づいている途中)。3次元版は 1200 ステップ時点で C_D = 4.8927、C_L = 0.0916
  (途中の値で、参照値とは比べていない)。
- 時間は同じマシンで他の計算も走っている状態のもので、速さの比較には使えない。

## 対応していないもの(issue #78 に残す)

- メッシュと CAD の形状(`TriangleMesh`、`read_geometry`): ボクセル化が列に沿って交点を数える方式で、
  壁までの距離の探索も全体の格子の箱に依存するので、窓ごとに組めない。
- `WALE`(速度の halo の交換が要る)、D3Q19 で 2 ランクが遅い件、アロケーション、通信と計算の重ね合わせ。
- 開境界の安定限界の警告は、各ランクが自分の内部の節点だけで判定する(密度境界の判定に使う流速の
  最大値が、全体ではなくランクの中の最大になる)。

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

