# 随伴の checkpointing (issue #85)

非定常の随伴(`adjoint_gradient`)は、逆向きに進むとき順方向の状態 `f^0 … f^N` を逆の順に使う。これまでは
全部を保存していたので、メモリが `(N + 1) × 格子点数 × Q × 8` バイト(倍精度)要った(notebooks/24)。
3D 128³ を 1000 ステップ展開すると約 300 GB で、3D の学習や非定常のトポロジー最適化には使えなかった。

`adjoint_gradient(sim, obj, N; checkpoints = ...)` で、状態の持ち方を選べるようにした。

| `checkpoints` | 同時に持つ状態の数 | 順方向のステップ数 |
|---|---|---|
| `:all`(既定、これまでどおり) | `N + 1` | `N` |
| 整数 `k`(一様) | `⌈N/k⌉ + k` 程度 | `2N - ⌈N/k⌉` |
| `:auto` | `k = round(√N)` で約 `2√N` | 約 `2N` |
| `BinomialCheckpoints(s)`(Revolve 型) | `s + 2` 以下 | `β(s, t) ≥ N` となる最小の `t` について約 `t N` |

- **一様**: `k` ステップごとに状態を保存し、逆向きには区間 `[s, s + k)` ごとにチェックポイント `f^s` から
  順方向を計算し直して、区間の状態をその区間の間だけ持つ。
- **binomial**: 同時に持つ状態を `s` 個(初期状態を含む)に抑え、その条件で計算し直しが最も少なくなるように
  再帰的にチェックポイントを置く(Griewank 1992 の binomial checkpointing。式は記憶による、未照合。最小に
  なることは、動的計画法で求めた最小のステップ数とテストで比べて確かめた)。

保存と再生は `src/checkpointing.jl` の `_reverse_sweep!` に閉じ込めた。随伴の側(`_adjoint_gradient`)は
「1ステップ進める」「状態が初めてできた」「逆向きに処理する」の3つの関数を渡すだけで、目的関数の値は
最初の順方向でだけ足す。非定常の随伴を回すのは `adjoint_gradient` だけで、`design_gradient`(トポロジー・
形状)、`wall_distance_gradient`、`viscosity_gradient` などは `adjoint_gradient` が返した感度を換算する
関数なので、`checkpoints` は `adjoint_gradient` にだけ足した。`steady_adjoint` は順方向の履歴を使わない。

あわせて `VelocityMisfit(targets, times)` で複数の時刻の観測を扱えるようにした(issue の最後の項目)。

倍精度、Apple M2(8 コア、メモリ 24 GB)、Julia 1.12.5(4 スレッド)。同じマシンでほかの計算も走って
いたので、時間は目安。

## 結論

1. **勾配はビット単位で一致する**。順方向のカーネルは節点ごとに書くだけで和を取らないので、計算し直した
   状態は保存した状態とビット単位で同じになり、随伴の結果(`value`、`initial`、`relaxation_field`、
   `force_field`、`brinkman_field`、`wall_distance_field` など)も `==` で一致した。テスト(test/checkpointing.jl)
   では、周期 + 外力 + 壁、開境界、Brinkman、補間 bounce-back、`time = :mean`、Smagorinsky(Enzyme の VJP)で、
   `k` = 1, 2, 4, 5, 13(= N)、20(> N)、`:auto`、`BinomialCheckpoints(1)`、`(3)` と、N = 0, 1 の端を調べた。
   下の計測でも 2D 256² × 1000 ステップと 3D 64³ × 100 ステップで `==` だった。スレッドの数による加算順の
   違いは起きない(衝突の転置もスレッドごとに別の節点に書く)ので、閾値は要らなかった。
2. **メモリは式どおり減る**。持った状態の配列の `Base.summarysize` は、状態1つの大きさ × 数にバイト単位で
   一致した(下の「計測」の表)。2D 256² × 1000 ステップで、全保存の 4.72 GB(1001 個)が `:auto` で 0.293 GB
   (62 個)、`BinomialCheckpoints(10)` で 0.057 GB(12 個)。3D 64³ × 100 ステップで、4.02 GB(101 個)が
   `:auto` で 0.757 GB(19 個)、`BinomialCheckpoints(6)` で 0.319 GB(8 個)。2D 256² × 4000 ステップ
   (全保存なら 18.9 GB)も `:auto` の 0.59 GB で走った。プロセスの最大常駐量(`Sys.maxrss` の増分、ケースごとに
   新しいセッション)は、checkpointing ありで式の 79〜99%、全保存の 4〜5 GB のケースで 73〜76%(下の「最大常駐量」)。
   `summarysize` はテープが確保した配列を数えたものなので、式と合うのは作りのとおり。それとは別に測った
   `@allocated`(作業配列と結果を含む。2D 256² × 1000 の全保存で 4.740 GB、`:auto` で 0.308 GB)と最大常駐量が、
   確保の量が式どおりであることの裏づけ。
3. **時間はほとんど増えなかった**。`:auto` は順方向をほぼ2回やる(N = 1000 で 1968 ステップ)が、随伴1回の大半は
   逆向き(衝突の転置)なので追加は小さい。この計測では、むしろ全保存より速かった(2D 256² × 1000 で 0.72 倍、
   3D 64³ × 100 で 0.74 倍)。全保存は 4〜5 GB の新しいメモリに書き込むので、ページの確保やメモリの圧迫の
   費用がかかったためと考えている(未確認。どれも1回の計測)。`BinomialCheckpoints(10)` は順方向が N = 1000 で
   3637 ステップ(3.6 N)、N = 4000 で 19633 ステップ(4.9 N)になり、時間は全保存の 1.09 倍(N = 1000)、
   `:auto` の 1.6 倍(N = 4000)。スナップショットを `:auto` と同じ数にした binomial(`BinomialCheckpoints(2√N)`)は、
   順方向が `:auto` より 0.8〜1.7% 少なく、時間は同程度だった。
4. **複数の時刻の観測**: `VelocityMisfit(targets, times)`(64²、観測は時刻 50、120、200)の `ν` についての
   勾配が中心差分と相対誤差 5.9e-12 で合い、`:auto`、`k = 7`、`BinomialCheckpoints(4)` で全保存とビット単位で一致した。

数字はどれも末尾の「計測」の出力から(表の一部は「最大常駐量」の節の別の実行から)。

## 限界

- **動く壁・`sponge`・`EsotericPull`・`WALE`・GPU** は随伴そのものが対応していない(`ArgumentError`)ので、
  checkpointing もそこでは確かめていない(時間変化する壁速度の場合も同じ)。
- **全保存の計測は小さい方だけ**。2D 256² × 2000・4000 ステップ(9.4、19 GB)と 3D 64³ × 300 ステップ
  (12 GB)の全保存はこのマシンでは無理なので、式の値だけを載せた。
- `k ≥ N` の一様は全保存と同じメモリで計算し直しが増えるだけ。`:auto` か `BinomialCheckpoints` を使う。
- 状態は主記憶に持つ。ディスクへの退避(多段の checkpointing)は入れていない。

````julia
using LatticeBoltzmann
using Printf
````

## 問題

Taylor-Green 渦(周期、BGK、手書きの VJP)。目的関数は終端の速度場と観測(ここではゼロ)の2乗誤差
`VelocityMisfit`。費用は目的関数の種類にほとんどよらない。

````julia
function taylor_green_2d(n; ν = 0.01, U = 0.04)
    k = 2π / n
    return Simulation(D2Q9(), (n, n); collision = BGK(; ν), T = Float64, nonequilibrium = false,
                      velocity = (i, j) -> (-U * cos(k * (i - 0.5)) * sin(k * (j - 0.5)),
                                            U * sin(k * (i - 0.5)) * cos(k * (j - 0.5))))
end

function taylor_green_3d(n; ν = 0.01, U = 0.04)
    k = 2π / n
    return Simulation(D3Q19(), (n, n, n); collision = BGK(; ν), T = Float64, nonequilibrium = false,
                      velocity = (i, j, l) -> (U * sin(k * i) * cos(k * j) * cos(k * l),
                                               -U * cos(k * i) * sin(k * j) * cos(k * l), 0.0))
end

misfit(sim) = VelocityMisfit(zeros(size(sim)..., length(size(sim))))
````

````
misfit (generic function with 1 method)
````

状態の配列1つのバイト数と、全保存の式 `(N + 1) × 格子点数 × Q × 8`。

````julia
state_bytes(sim) = length(sim.flags) * nq(sim.lattice) * 8
full_bytes(sim, N) = (N + 1) * state_bytes(sim)
````

````
full_bytes (generic function with 1 method)
````

## 1ケースの計測

時間は1回(大きいケースは繰り返すと時間がかかるので)。`stored` は結果の `checkpointing.stored_bytes`
(持った状態の配列の `Base.summarysize` の和。テープが確保した配列はすべて最後に置き場へ戻るので、
それを数える)、`allocated` は `@allocated`(作業配列と結果も含む)。

````julia
function measure(sim, N, checkpoints)
    obj = misfit(sim)
    GC.gc()
    stats = @timed adjoint_gradient(sim, obj, N; checkpoints)
    r = stats.value
    c = r.checkpointing
    return (; r, time = stats.time, allocated = stats.bytes, stored = c.stored_bytes, states = c.stored_states,
            steps = c.forward_steps)
end

function print_row(name, N, sim, m, t_all)
    @printf("  %-26s %5d  %6d 個  %9.3f GB  %9.3f GB  %9.3f GB  %6d  %7.1f s  %s\n", name, N, m.states,
            m.states * state_bytes(sim) / 1e9, m.stored / 1e9, m.allocated / 1e9, m.steps, m.time,
            t_all === nothing ? "" : @sprintf("%.2f 倍", m.time / t_all))
end

const HEADER = "  持ち方                      N     状態の数   数 × 1つ     summarysize   @allocated   順方向   時間     全保存比"
````

````
"  持ち方                      N     状態の数   数 × 1つ     summarysize   @allocated   順方向   時間     全保存比"
````

勾配の各フィールドがビット単位で同じか。

````julia
const FIELDS = (:value, :initial, :force, :force_field, :relaxation, :relaxation_field, :viscosity)
identical(a, b) = all(getfield(a, k) == getfield(b, k) for k in FIELDS)

function run_cases(sim, Ns, schemes; full_upto)
    for N in Ns
        println("  -- N = $N(全保存の式 $(round(full_bytes(sim, N) / 1e9; digits = 2)) GB)")
        reference = nothing
        t_all = nothing
        if N <= full_upto
            m = measure(sim, N, :all)
            print_row(":all", N, sim, m, nothing)
            reference, t_all = m.r, m.time
        end
        for (name, c) in schemes(N)
            m = measure(sim, N, c)
            print_row(name, N, sim, m, t_all)
            reference === nothing || println("      全保存とビット一致: ", identical(m.r, reference))
            m = nothing
        end
        reference = nothing
        GC.gc()
    end
end

schemes(N) = [(":auto(k = $(round(Int, sqrt(N))))", :auto), ("k = 100", 100),
              ("BinomialCheckpoints(10)", BinomialCheckpoints(10)),
              ("BinomialCheckpoints($(2 * round(Int, sqrt(N))))", BinomialCheckpoints(2 * round(Int, sqrt(N))))]
````

````
schemes (generic function with 1 method)
````

## 複数の時刻の観測

64² の Taylor-Green 渦で、`ν = 0.012` で作った速度場を時刻 50、120、200 で観測し、`ν = 0.01` での勾配を
中心差分と比べる。初期分布は平衡分布(`nonequilibrium = false`)なので、`ν` によらない。

````julia
function observed_velocity(n, ν, steps)
    s = taylor_green_2d(n; ν)
    step!(s, steps)
    return velocity(s)
end

function multi_time_check()
    sim = taylor_green_2d(64; ν = 0.01)
    times = [120, 50, 200]
    targets = [observed_velocity(64, 0.012, t) for t in times]
    obj = VelocityMisfit(targets, times)
    N = 200
    J(ν) = forward_objective(sim, obj, N; collision = BGK(; ν))
    full = adjoint_gradient(sim, obj, N)
    check = gradient_check(J, 0.01, full.viscosity)
    @printf("  J = %.6e、dJ/dν = %.6e、中心差分との相対誤差の最小 = %.1e\n", full.value, full.viscosity,
            minimum(check.relative_error))
    for c in (:auto, 7, BinomialCheckpoints(4))
        r = adjoint_gradient(sim, obj, N; checkpoints = c)
        println("  checkpoints = $c: 全保存とビット一致 ", identical(r, full), "、状態 $(r.checkpointing.stored_states) 個")
    end
end
````

````
multi_time_check (generic function with 1 method)
````

## 最大常駐量

`Sys.maxrss()` はプロセスの最大常駐量の最高記録で、下がらない。ケースごとに新しいセッションを起動し、
小さい問題で一度走らせて(コンパイル)から、計測するケースの前後の差を取る。実行は

```julia
CKPT26_RSS_CASE = ("2D", 1000, :auto)   # 次元、ステップ数、checkpoints
include("26_adjoint_checkpointing.jl")
```

新しいセッションでケースごとに実行した結果(GB は 10⁹ バイト。式は持つ状態の配列の大きさ):

| ケース | 式 | maxrss の増分 |
|---|---|---|
| 2D 256² × 300、`:all`(301 個) | 1.420 GB | 1.334 GB |
| 2D 256² × 1000、`:all`(1001 個) | 4.723 GB | 3.573 GB |
| 2D 256² × 1000、`:auto`(62 個) | 0.293 GB | 0.286 GB |
| 2D 256² × 1000、`BinomialCheckpoints(10)`(12 個) | 0.057 GB | 0.050 GB |
| 2D 256² × 4000、`:auto`(125 個) | 0.590 GB | 0.585 GB |
| 3D 64³ × 100、`:all`(101 個) | 4.024 GB | 2.941 GB |
| 3D 64³ × 100、`:auto`(19 個) | 0.757 GB | 0.693 GB |
| 3D 64³ × 100、`BinomialCheckpoints(6)`(8 個) | 0.319 GB | 0.252 GB |

checkpointing ありでは、最大常駐量の増分は式(と `summarysize`)の 79〜99%(状態の少ないケースほど比が小さい。最後の区間の配列の一部は、最大常駐量を測る前の準備の実行で確保済みのページに載るためと考えている。未確認)。全保存の大きいケース
(4〜5 GB)では 73〜76% にとどまった。1.4 GB の全保存では 94% なので、大きいときだけ常駐量が式より小さい。
macOS がメモリの圧迫で古いページを圧縮(またはスワップ)し、常駐量から外れたためと考えているが、確かめては
いない(`vm_stat` などは見ていない)。いずれにしても、確保した量は `summarysize` のとおり式に一致する。

````julia
function rss_case(dim, N, checkpoints)
    sim = dim == "2D" ? taylor_green_2d(256) : taylor_green_3d(64)
    adjoint_gradient(taylor_green_2d(16), misfit(taylor_green_2d(16)), 3; checkpoints)
    adjoint_gradient(sim, misfit(sim), 2; checkpoints)
    GC.gc()
    before = Sys.maxrss()
    m = measure(sim, N, checkpoints)
    after = Sys.maxrss()
    @printf("RSS %s N = %d checkpoints = %s: 状態 %d 個、式 %.3f GB、summarysize %.3f GB、maxrss の増分 %.3f GB(前 %.3f GB)、%.1f s\n",
            dim, N, checkpoints, m.states, m.states * state_bytes(sim) / 1e9, m.stored / 1e9,
            (after - before) / 1e9, before / 1e9, m.time)
end
````

````
rss_case (generic function with 1 method)
````

## 計測

````julia
if @isdefined(CKPT26_RSS_CASE)
    rss_case(CKPT26_RSS_CASE...)
elseif !@isdefined(CKPT26_NO_AUTORUN)
    println("Julia $(VERSION)、スレッド $(Threads.nthreads())")
    let s = taylor_green_2d(16)
        adjoint_gradient(s, misfit(s), 5)            # コンパイル
        adjoint_gradient(s, misfit(s), 5; checkpoints = :auto)
        adjoint_gradient(s, misfit(s), 5; checkpoints = BinomialCheckpoints(2))
    end

    println("\n# 1. 2D 256²(D2Q9、状態1つ $(round(state_bytes(taylor_green_2d(4)) * 256^2 / 16 / 1e6; digits = 2)) MB)")
    println(HEADER)
    run_cases(taylor_green_2d(256), (1000, 2000, 4000), schemes; full_upto = 1000)

    println("\n# 2. 3D 64³(D3Q19、状態1つ $(round(64^3 * 19 * 8 / 1e6; digits = 1)) MB)")
    println(HEADER)
    run_cases(taylor_green_3d(64), (100, 300),
              N -> [(":auto(k = $(round(Int, sqrt(N))))", :auto), ("BinomialCheckpoints(6)", BinomialCheckpoints(6))];
              full_upto = 100)

    println("\n# 3. 複数の時刻の観測(64²、時刻 50、120、200)")
    multi_time_check()

    println("\n# 4. 全保存の式((N + 1) × 格子点数 × Q × 8 バイト)と :auto の見積もり")
    for (name, n, Q, N) in (("2D 256²", 256^2, 9, 4000), ("3D 64³", 64^3, 19, 300), ("3D 128³", 128^3, 19, 100),
                            ("3D 128³", 128^3, 19, 1000))
        k = round(Int, sqrt(N))
        @printf("  %-8s × %4d ステップ: 全保存 %7.1f GB、:auto %5.2f GB(%d 個)\n", name, N,
                (N + 1) * n * Q * 8 / 1e9, (cld(N, k) + k) * n * Q * 8 / 1e9, cld(N, k) + k)
    end
end
````

````
Julia 1.12.5、スレッド 4

# 1. 2D 256²(D2Q9、状態1つ 4.72 MB)
  持ち方                      N     状態の数   数 × 1つ     summarysize   @allocated   順方向   時間     全保存比
  -- N = 1000(全保存の式 4.72 GB)
  :all                        1000    1001 個      4.723 GB      4.723 GB      4.740 GB    1000      4.1 s  
  :auto(k = 32)               1000      62 個      0.293 GB      0.293 GB      0.308 GB    1968      3.0 s  0.72 倍
      全保存とビット一致: true
  k = 100                     1000     109 個      0.514 GB      0.514 GB      0.530 GB    1990      3.6 s  0.87 倍
      全保存とビット一致: true
  BinomialCheckpoints(10)     1000      12 個      0.057 GB      0.057 GB      0.072 GB    3637      4.5 s  1.09 倍
      全保存とビット一致: true
  BinomialCheckpoints(64)     1000      66 個      0.311 GB      0.311 GB      0.327 GB    1935      3.4 s  0.83 倍
      全保存とビット一致: true
  -- N = 2000(全保存の式 9.44 GB)
  :auto(k = 45)               2000      88 個      0.415 GB      0.415 GB      0.431 GB    3955      6.8 s  
  k = 100                     2000     119 個      0.562 GB      0.562 GB      0.577 GB    3980      7.0 s  
  BinomialCheckpoints(10)     2000      12 個      0.057 GB      0.057 GB      0.072 GB    8636     10.2 s  
  BinomialCheckpoints(90)     2000      92 個      0.434 GB      0.434 GB      0.450 GB    3909      7.0 s  
  -- N = 4000(全保存の式 18.88 GB)
  :auto(k = 63)               4000     125 個      0.590 GB      0.590 GB      0.606 GB    7936     13.7 s  
  k = 100                     4000     139 個      0.656 GB      0.656 GB      0.672 GB    7960     13.3 s  
  BinomialCheckpoints(10)     4000      12 個      0.057 GB      0.057 GB      0.072 GB   19633     22.1 s  
  BinomialCheckpoints(126)    4000     128 個      0.604 GB      0.604 GB      0.620 GB    7873     13.0 s  

# 2. 3D 64³(D3Q19、状態1つ 39.8 MB)
  持ち方                      N     状態の数   数 × 1つ     summarysize   @allocated   順方向   時間     全保存比
  -- N = 100(全保存の式 4.02 GB)
  :all                         100     101 個      4.024 GB      4.024 GB      4.611 GB     100      7.9 s  
  :auto(k = 10)                100      19 個      0.757 GB      0.757 GB      0.885 GB     190      5.8 s  0.74 倍
      全保存とビット一致: true
  BinomialCheckpoints(6)       100       8 個      0.319 GB      0.319 GB      0.447 GB     281      6.4 s  0.81 倍
      全保存とビット一致: true
  -- N = 300(全保存の式 11.99 GB)
  :auto(k = 17)                300      33 個      1.315 GB      1.315 GB      1.443 GB     582     16.8 s  
  BinomialCheckpoints(6)       300       8 個      0.319 GB      0.319 GB      0.447 GB    1171     22.8 s  

# 3. 複数の時刻の観測(64²、時刻 50、120、200)
  J = 1.277921e-04、dJ/dν = -1.282141e-01、中心差分との相対誤差の最小 = 5.9e-12
  checkpoints = auto: 全保存とビット一致 true、状態 27 個
  checkpoints = 7: 全保存とビット一致 true、状態 34 個
  checkpoints = LatticeBoltzmann.BinomialCheckpoints(4): 全保存とビット一致 true、状態 6 個

# 4. 全保存の式((N + 1) × 格子点数 × Q × 8 バイト)と :auto の見積もり
  2D 256²  × 4000 ステップ: 全保存    18.9 GB、:auto  0.60 GB(127 個)
  3D 64³   ×  300 ステップ: 全保存    12.0 GB、:auto  1.39 GB(35 個)
  3D 128³  ×  100 ステップ: 全保存    32.2 GB、:auto  6.38 GB(20 個)
  3D 128³  × 1000 ステップ: 全保存   319.1 GB、:auto 20.40 GB(64 個)

````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

