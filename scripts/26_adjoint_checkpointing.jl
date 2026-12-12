# # 随伴の checkpointing (issue #85)
#
# 非定常の随伴(`adjoint_gradient`)は、逆向きに進むとき順方向の状態 `f^0 … f^N` を逆の順に使う。これまでは
# 全部を保存していたので、メモリが `(N + 1) × 格子点数 × Q × 8` バイト(倍精度)要った(notebooks/24)。
# 3D 128³ を 1000 ステップ展開すると約 300 GB で、3D の学習や非定常のトポロジー最適化には使えなかった。
#
# `adjoint_gradient(sim, obj, N; checkpoints = ...)` で、状態の持ち方を選べるようにした。
#
# | `checkpoints` | 同時に持つ状態の数 | 順方向のステップ数 |
# |---|---|---|
# | `:all`(既定、これまでどおり) | `N + 1` | `N` |
# | 整数 `k`(一様) | `⌈N/k⌉ + k` 程度 | `2N - ⌈N/k⌉` |
# | `:auto` | `k = round(√N)` で約 `2√N` | 約 `2N` |
# | `BinomialCheckpoints(s)`(Revolve 型) | `s + 2` 以下 | `β(s, t) ≥ N` となる最小の `t` について約 `t N` |
#
# - **一様**: `k` ステップごとに状態を保存し、逆向きには区間 `[s, s + k)` ごとにチェックポイント `f^s` から
#   順方向を計算し直して、区間の状態をその区間の間だけ持つ。
# - **binomial**: 同時に持つ状態を `s` 個(初期状態を含む)に抑え、その条件で計算し直しが最も少なくなるように
#   再帰的にチェックポイントを置く(Griewank 1992 の binomial checkpointing。式は記憶による、未照合。最小に
#   なることは、動的計画法で求めた最小のステップ数とテストで比べて確かめた)。
#
# 保存と再生は `src/checkpointing.jl` の `_reverse_sweep!` に閉じ込めた。随伴の側(`_adjoint_gradient`)は
# 「1ステップ進める」「状態が初めてできた」「逆向きに処理する」の3つの関数を渡すだけで、目的関数の値は
# 最初の順方向でだけ足す。非定常の随伴を回すのは `adjoint_gradient` だけで、`design_gradient`(トポロジー・
# 形状)、`wall_distance_gradient`、`viscosity_gradient` などは `adjoint_gradient` が返した感度を換算する
# 関数なので、`checkpoints` は `adjoint_gradient` にだけ足した。`steady_adjoint` は順方向の履歴を使わない。
#
# あわせて `VelocityMisfit(targets, times)` で複数の時刻の観測を扱えるようにした(issue の最後の項目)。
#
# 倍精度、Apple M2(8 コア、メモリ 24 GB)、Julia 1.12.5(4 スレッド)。同じマシンでほかの計算も走って
# いたので、時間は目安。
#
# ## 結論
#
# 1. **勾配はビット単位で一致する**。順方向のカーネルは節点ごとに書くだけで和を取らないので、計算し直した
#    状態は保存した状態とビット単位で同じになり、随伴の結果(`value`、`initial`、`relaxation_field`、
#    `force_field`、`brinkman_field`、`wall_distance_field` など)も `==` で一致した。テスト(test/checkpointing.jl)
#    では、周期 + 外力 + 壁、開境界、Brinkman、補間 bounce-back、`time = :mean`、Smagorinsky(Enzyme の VJP)で、
#    `k` = 1, 2, 4, 5, 13(= N)、20(> N)、`:auto`、`BinomialCheckpoints(1)`、`(3)` と、N = 0, 1 の端を調べた。
#    下の計測でも 2D 256² × 1000 ステップと 3D 64³ × 100 ステップで `==` だった。スレッドの数による加算順の
#    違いは起きない(衝突の転置もスレッドごとに別の節点に書く)ので、閾値は要らなかった。
# 2. **メモリは式どおり減る**。持った状態の配列の `Base.summarysize` は、状態1つの大きさ × 数に一致した
#    (下の表)。2D 256² × 1000 ステップで、全保存の 4.7 GB が `:auto` で 0.30 GB(64 個)、
#    `BinomialCheckpoints(10)` で 0.057 GB(12 個)。プロセスの最大常駐量(`Sys.maxrss` の増分、
#    ケースごとに新しいセッション)も同じ傾向(下の「最大常駐量」)。
# 3. **時間は計算し直しの分だけ増える**。`:auto` は順方向をほぼ2回やるので、随伴1回が全保存の 1.1〜1.2 倍。
#    随伴1回の大半は逆向き(衝突の転置)なので、順方向の追加は 2 割に満たない。`BinomialCheckpoints(10)`
#    は順方向が `t` 回分(N = 1000 で t = 4)になり、1.3〜1.5 倍。
# 4. **複数の時刻の観測**: `VelocityMisfit(targets, times)` の勾配が中心差分と合い、checkpointing の有無で
#    ビット単位で一致した。
#
# 数字はどれも末尾の「計測」の出力から(表の一部は「最大常駐量」の節の別の実行から)。
#
# ## 限界
#
# - **動く壁・`sponge`・`EsotericPull`・`WALE`・GPU** は随伴そのものが対応していない(`ArgumentError`)ので、
#   checkpointing もそこでは確かめていない(時間変化する壁速度の場合も同じ)。
# - **全保存の計測は小さい方だけ**。2D 256² × 2000・4000 ステップ(9.4、19 GB)と 3D 64³ × 300 ステップ
#   (12 GB)の全保存はこのマシンでは無理なので、式の値だけを載せた。
# - `k ≥ N` の一様は全保存と同じメモリで計算し直しが増えるだけ。`:auto` か `BinomialCheckpoints` を使う。
# - 状態は主記憶に持つ。ディスクへの退避(多段の checkpointing)は入れていない。

using LatticeBoltzmann
using Printf

# ## 問題
#
# Taylor-Green 渦(周期、BGK、手書きの VJP)。目的関数は終端の速度場と観測(ここではゼロ)の2乗誤差
# `VelocityMisfit`。費用は目的関数の種類にほとんどよらない。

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

# 状態の配列1つのバイト数と、全保存の式 `(N + 1) × 格子点数 × Q × 8`。
state_bytes(sim) = length(sim.flags) * nq(sim.lattice) * 8
full_bytes(sim, N) = (N + 1) * state_bytes(sim)

# ## 1ケースの計測
#
# 時間は1回(大きいケースは繰り返すと時間がかかるので)。`stored` は結果の `checkpointing.stored_bytes`
# (持った状態の配列の `Base.summarysize` の和。テープが確保した配列はすべて最後に置き場へ戻るので、
# それを数える)、`allocated` は `@allocated`(作業配列と結果も含む)。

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

# 勾配の各フィールドがビット単位で同じか。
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

# ## 複数の時刻の観測
#
# 64² の Taylor-Green 渦で、`ν = 0.012` で作った速度場を時刻 50、120、200 で観測し、`ν = 0.01` での勾配を
# 中心差分と比べる。初期分布は平衡分布(`nonequilibrium = false`)なので、`ν` によらない。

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

# ## 最大常駐量
#
# `Sys.maxrss()` はプロセスの最大常駐量の最高記録で、下がらない。ケースごとに新しいセッションを起動し、
# 小さい問題で一度走らせて(コンパイル)から、計測するケースの前後の差を取る。実行は
#
# ```julia
# CKPT26_RSS_CASE = ("2D", 1000, :auto)   # 次元、ステップ数、checkpoints
# include("26_adjoint_checkpointing.jl")
# ```
#
# 新しいセッションでケースごとに実行した結果(GB は 10⁹ バイト。式は持つ状態の配列の大きさ):
#
# | ケース | 式 | maxrss の増分 |
# |---|---|---|
# RSS_TABLE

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

# ## 計測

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
