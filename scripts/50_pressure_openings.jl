# # 50. 圧力の開口: リンクごとの圧力境界の比較(issue #153 の第2段階)
#
# 第1段階(scripts/49_inclined_openings.jl)では、開口を「開口の三角形と交わる流体 → solid のリンクの
# 集合」として扱い、速度の開口(`VelocityOpening`)を動く壁の補間 bounce-back で実装した。圧力の開口は
# 補間つきの anti-bounce-back(ABB)を試したが、圧力で駆動する Poiseuille 流れで誤差が格子を細かくしても
# 減らなかった(斜めで約 9 %、θ = 0・d = 1/2 でも約 5 %)。ここでは原因を調べ、リンクごとに使える圧力の
# 境界の候補を比べる。
#
# **結論を先に書くと、斜めの開口で1次以上で収束する方式は見つからなかった。** 斜め(30°)で安定で誤差が
# 減るのは、補正を d ≥ 1/2 のリンクだけに入れる方式 4(0.5 次程度)と、mixed の方式 7(圧力 + 接線方向の
# 速度 0、0.5〜0.7 次程度で、減り方も単調でない)だけだった(入口が速度の開口なら、方式 7 で運動量の L2
# 誤差は1次で減る)。圧力の開口は今回も公開しない
# (`LatticeBoltzmann.PressureOpening` は非 export の実験的な型のまま)。
#
# **このスクリプトの実行について**: 比べる方式は、一時的な切り替え `LatticeBoltzmann._PRESSURE_SCHEME[]`
# (シミュレーションを作るときに読む)で選ぶ。この切り替えは調査用のコミット
# dae9649ba711db87554d0c0efa943786d1bd5fda(PR #163 の最初のコミット)の src にだけあり、そのあとの
# コミットで取り除いた。実行するには、src をそのコミットの状態にする
# (`git fetch origin pull/163/head` のあと `git checkout dae9649ba711db87554d0c0efa943786d1bd5fda -- src`。終わったら
# `git checkout HEAD -- src` で戻す)。下の出力はその状態で、新しい Julia のセッションで実行したもの
# (src の kernel を書き換えたあとは、Revise が反映しても CPU(POCL)の kernel のキャッシュが古いまま
# 残ることがあったので、セッションを起動し直してから実行した)。
#
# ## 文献(照合の状態)
#
# - **照合済み(原典)**: Ginzburg, Verhaeghe & d'Humières, Commun. Comput. Phys. 3, 427 (2008)
#   (以下 GVD-a)の式 (6.2)、表 9・10。リンクごとの圧力境界 PAB(ABB、d = 1/2)、PLI(線形補間)、
#   PMR(k)(5つの分布の multi-reflection)と、衝突後の補正(post-collision correction)
#   `f^{p.c.} = -β^{(u)} p_q`(`p_q = λ_e n⁺_q`、`n⁺` は衝突前の分布の偶部分の非平衡部分)。PAB では
#   これは下の記号で `(2 - ω⁺) n⁺_q`。補正のあとに残る誤差は `-γ^{(u)} ∂²_q j*_q`(式 (6.3))で、
#   それを消す補正が式 (6.9)(GVD-b の式 (2.36))。導入部では、リンクごとの ABB を1次としている。
# - **照合済み(原典)**: 同じ著者の Commun. Comput. Phys. 3, 519 (2008)(GVD-b)§2.6: 「Dirichlet の
#   圧力条件だけでは Navier–Stokes 方程式の解は一意に定まらない」。圧力(法線方向の条件)と接線方向の
#   速度を同時に与える mixed の方式(式 (2.37)–(2.41))を使い、その接線方向の部分には修正 bounce-back
#   (MBB、式 (3.4))を使う。§3.1.3 では、角(開口と壁の交わる所)で (2.36) を省くと「角の圧力の
#   ピークが格子を細かくしても減らない」。
# - **照合済み(原典)**: Dubois, Lallemand & Tekitek (arXiv:1812.04305) の式 (26) が、今の補間つき ABB と
#   同じ形。§6 で、ABB は隠れた境界条件 `∂_x J_y + ∂_y J_x = 0`(式 (36)、せん断応力が 0)を課し、
#   Poiseuille 流れでは最初のセルの圧力の誤差 18 % と接線方向の速度 17 % が格子を細かくしても減らない。
#   対策の式 (38) は、斜めのリンクを運動量つきの bounce-back、法線のリンクだけ ABB にする(軸に平行な
#   平らな境界だけ)。
# - **照合済み(原典)**: Li et al. (arXiv:2506.00907) の式 (44) は今の d ≥ 1/2 の形と同じ(補正なし)。
#   収束の次数は書かれていない。
# - **照合できなかった**: Junk & Yang(2008、2009)は有料で、抄録だけ読めた(2009 の抄録は、平均の圧力差の
#   条件で速度2次・圧力1次、曲がった境界は扱わない)。Talon et al. (2012) も読めなかった。
#   Guo, Zheng & Shi (2002) の非平衡部分の外挿は**記憶による、未照合**(下の方式 8 はその形をリンク
#   ごとにしたもの)。
#
# 文献の調査は別のエージェントに任せ、上の「照合済み」は原典の PDF の式番号まで確かめたもの。

using LatticeBoltzmann
using LatticeBoltzmann: SVector, position, sdf, FLUID, SOLID
using Printf

isdefined(LatticeBoltzmann, :_PRESSURE_SCHEME) || error(
    "this script needs the exploration switch LatticeBoltzmann._PRESSURE_SCHEME, which exists only in src " *
    "of commit dae9649ba711db87554d0c0efa943786d1bd5fda; see the top of the script")

# ## 試験の問題: 斜めに置いた流路の Poiseuille 流れ
#
# 第1段階と同じ問題。幅 W = 1、長さ L = 3 の流路を角度 θ に置き、格子は流路の向きにそろえない
# (`shift` で格子をずらす。`shift = 0`・θ = 0 で両端が節点の中間 d = 1/2)。両端は流路の軸に垂直な面で、
# 両端とも圧力の開口(`inlet = :velocity` で入口を速度の開口にもできる)。拡散スケーリング
# (Re = U W / ν と ν を一定にして U ∝ 1/N)で格子を細かくする。密度の差は Poiseuille の圧力勾配
# G = 12 ρ ν U / W²(格子単位)から決める。
#
# 誤差は、速度ではなく運動量 j = ρ u で測る(定常では j が保存され、圧力の差による密度の変化 Δρ ∝ 1/N² の
# ぶんの圧縮性の誤差を混ぜないため)。
#
# - L2: 普通の流体節点での j の相対 L2 誤差
# - max: 最大誤差(平均流速 U で割る)
# - flow: 流量の誤差。流路全体で平均した j · t と、厳密解の平均流速 U の比 - 1
# - jn: 開口から 1.5h 以内の節点での、幅方向の運動量 |j · n| の最大値(U で割る)。厳密解では 0

sdot(a, b) = sum(a .* b)

function inclined_channel(N; θ = π / 6, Re = 5.0, ν = 0.05, Λ = 3 / 16, T = Float64, L = 3.0,
                          inlet = :pressure, outlet = :pressure, shift = 0.123, scheme = 0,
                          exact_normal = false)
    h = 1 / N
    U = Re * ν / N
    t = SVector(cos(θ), sin(θ))             # 流路の向き
    n = SVector(-sin(θ), cos(θ))            # 幅の向き
    c0 = SVector(0.0, 0.0)                  # 流路の中心
    fluid = HalfSpace(Tuple(c0 - n / 2), Tuple(-n)) ∩ HalfSpace(Tuple(c0 + n / 2), Tuple(n)) ∩
            HalfSpace(Tuple(c0 - t * L / 2), Tuple(-t)) ∩ HalfSpace(Tuple(c0 + t * L / 2), Tuple(t))
    ext = abs.(t) * L / 2 + abs.(n) / 2 .+ 3h
    nx, ny = ceil.(Int, 2ext / h)
    grid = Grid((nx, ny); origin = Tuple(c0 - ext .+ shift * h), spacing = h)
    η(x) = sdot(x - c0, n) + 0.5            # 壁からの距離(0..1)
    s(x) = sdot(x - c0, t)
    prof(x) = 6U * η(x) * (1 - η(x)) * t
    ends(sign) = x -> abs(s(x) - sign * L / 2) < 1e-9
    G = 12 * ν * U / N^2                    # 格子1つあたりの圧力の差
    ρexact(x) = 1 - 3G * s(x) / h
    opening(kind, sign) = kind === :velocity ? VelocityOpening(x -> Tuple(prof(x))) :
                          LatticeBoltzmann.PressureOpening(ρexact(t * sign * L / 2))
    LatticeBoltzmann._PRESSURE_SCHEME[] = scheme
    sim = Simulation(D2Q9(), (nx, ny); T, collision = TRT(ν = ν, Λ = Λ), shape = !fluid, grid,
                     openings = (ends(-1) => opening(inlet, -1), ends(1) => opening(outlet, 1)),
                     velocity = (i, j) -> Tuple(prof(SVector(position(grid, (i, j))...))),
                     density = (i, j) -> ρexact(SVector(position(grid, (i, j))...)))
    LatticeBoltzmann._PRESSURE_SCHEME[] = 0
    if exact_normal                         # 節点の法線を開口の厳密な法線(流体の向き)に置き換える(6 節)
        nrm = sim.openings.normal
        for I in CartesianIndices(sim.flags)
            any(!iszero, @view nrm[I, :]) || continue
            ne = s(SVector(position(grid, Tuple(I))...)) < 0 ? t : -t
            nrm[I, :] .= ne
        end
    end
    return (; sim, grid, U, prof, ρexact, h, t, n, N, s, L)
end

function channel_errors(c)
    u, ρ = velocity(c.sim), density(c.sim)
    flags = Array(c.sim.flags)
    num, den, emax, flux, nf, jn = 0.0, 0.0, 0.0, 0.0, 0, 0.0
    for I in CartesianIndices(flags)
        flags[I] == FLUID || continue
        x = SVector(position(c.grid, I)...)
        j = ρ[I] * SVector(u[I, 1], u[I, 2])
        e = j - c.prof(x)
        num += sdot(e, e)
        den += sdot(c.prof(x), c.prof(x))
        emax = max(emax, sqrt(sdot(e, e)) / c.U)
        flux += sdot(j, c.t)
        nf += 1
        abs(c.s(x)) > c.L / 2 - 1.5c.h && (jn = max(jn, abs(sdot(j, c.n)) / c.U))
    end
    return (L2 = sqrt(num / den), max = emax, flow = flux / nf / c.U - 1, jn)
end

function run_channel(N; tol = 1e-11, maxsteps = 400_000, kwargs...)
    c = inclined_channel(N; kwargs...)
    r = try
        steady_state!(c.sim; tol, maxsteps, check = 200)
    catch e
        e isa ErrorException && occursin("diverged", e.msg) || rethrow()
        return nothing
    end
    return (; channel_errors(c)..., steps = r.steps, converged = r.converged)
end

function convergence(; Ns = (8, 16, 32), label = "", kwargs...)
    isempty(label) || println(label)
    errs = []
    for N in Ns
        e = run_channel(N; kwargs...)
        if e === nothing
            @printf("  N = %3d  diverged\n", N)
            return errs
        end
        @printf("  N = %3d  steps = %6d  L2 = %.3e  max = %.3e  flow = % .3e  jn = %.3f\n", N, e.steps,
                e.L2, e.max, e.flow, e.jn)
        push!(errs, e)
    end
    for k in 2:length(Ns)
        r = log(Ns[k] / Ns[k-1])
        @printf("  order (N = %d → %d): L2 %.2f  max %.2f  flow %.2f\n", Ns[k-1], Ns[k],
                log(errs[k-1].L2 / errs[k].L2) / r, log(errs[k-1].max / errs[k].max) / r,
                log(abs(errs[k-1].flow / errs[k].flow)) / r)
    end
    return errs
end

# ## 1. 誤差は TRT の Λ と ν にどう依存するか(今の ABB)
#
# θ = 0、両端が節点の中間(d = 1/2)、両端とも圧力の開口、N = 16。

for ν in (0.02, 0.05, 0.1), Λ in (1 / 12, 3 / 16, 1 / 4)
    e = run_channel(16; θ = 0.0, shift = 0.0, ν, Λ)
    @printf("ν = %.2f  Λ = %.4f  L2 = %.3e  flow = % .3e\n", ν, Λ, e.L2, e.flow)
end

# 流量の誤差は Λ とともに増え(Λ = 1/12 で 3 %、1/4 で 4.5 %)、ν にはほとんどよらない。どの Λ でも 0 に
# ならない。拡散スケーリングでは、駆動の圧力差も境界の誤差も ν U / N に比例するので、比が ν にも N にも
# よらないことと合う。
#
# ## 2. 原因: ABB の閉包の誤差
#
# リンクの向きに沿った微分を ∂、TRT の偶部分の緩和を ω⁺ = 1/τ、Λ⁺ = τ - 1/2 = 3ν、平衡分布の偶部分・奇部分を
# e⁺、e⁻ とする。定常な Chapman–Enskog 解(n⁺ = -τ ∂e⁻ + O(ε⁴))を d = 1/2 の ABB に入れると、
#
# `f_q(x_b) + f*_o(x_b) = 2 e⁺_q(x_w) - 2 Λ⁺ ∂e⁻_q + O(ε³)`
#
# となる。右辺の第2項(せん断応力)は、拡散スケーリングで駆動の圧力差と同じ大きさなので、誤差が N に
# よらない。補正は `(2 - ω⁺) n⁺_q` を足すことで、これは GVD-a の PAB の衝突後の補正と一致する
# (照合済み)。Bouzidi の補間の2つの枝では、同じ計算で
#
# - d < 1/2: `2(1 - d ω⁺) n⁺_q` を足す
# - d ≥ 1/2: `2(1 - (1 - d) ω⁺) n⁺_q` を 2d で割る前に足す
#
# (d = 1/2 で一致。この2つの式は自分で導いたもので、文献の式ではない。別のエージェントが GVD-a の
# 一般式 (4.8)–(4.9) から計算しても同じになった)。さらに、補正のあとに残る O(ε³) の誤差
# `d(2d-1)∂²e⁻`(d < 1/2)などを3点から評価して消すこともできる(方式 5)。
#
# 比べる方式(`scheme`):
#
# | 方式 | 内容 |
# |---|---|
# | 0 | 今の ABB(Dubois–Lallemand–Tekitek の式 (26)) |
# | 1 | ABB + 上の補正、n⁺ は I の衝突後の応力を (1 - ω⁺) で割る(ω⁺ = 1 で使えない) |
# | 2 | ABB + 上の補正、n⁺ = -τ ∂e⁻ で ∂e⁻ を I と I + c_q の差で評価(割り算なし) |
# | 3 / 4 | 2 を d < 1/2 / d ≥ 1/2 のリンクだけに使う |
# | 5 | ABB + 2次の微分まで消す補正(I、I + c_q、I + 2c_q の3点) |
# | 6 | mixed: 圧力(方式 0)+ 接線方向は静止壁の bounce-back(GVD-b §2.6 の形を斜めの面に一般化、6 節) |
# | 7 | mixed: 6 の壁を法線方向の速度 (u_I · n) n で動かす |
# | 8 | 非平衡部分の外挿をリンクごとに: `e(ρ_w, u_I) + f*(I) - e(ρ_I, u_I)` |
# | 9 | mixed: 7 の圧力の部分を方式 2 にする |
# | 10 | mixed: 7 の圧力の部分を方式 1 にする |
# | 11 | mixed: 10 の接線方向の部分を修正 bounce-back(MBB、GVD-b の式 (3.4)、`+ω⁺ n⁺_q` を足す)にする |
#
# ## 3. θ = 0、d = 1/2

for s in (0, 1, 2, 5)
    convergence(; θ = 0.0, shift = 0.0, scheme = s, label = "方式 $s")
end

# - 方式 1(GVD-a の衝突後の補正そのもの)は、流量の誤差は小さくなる(ただし単調でなく、N = 32 で符号が
#   変わって増える)が、L2 と最大誤差(開口の隣の節点で約 17 %)が減らない。開口の列に幅方向の運動量 jn が残る。圧力だけでは接線方向の条件が決まらない
#   という GVD-b の指摘と合う。
# - 方式 2 は L2 と流量が1次で収束する(最大誤差は減り方が遅い)。方式 1 との違いは、(1) n⁺ を差分
#   e⁻(I + c_q) - e⁻(I)(I から半セル内側の微分)で評価するので2次の微分の項が余分に入ること、(2) I + c_q が
#   solid のリンク(開口と壁の角の斜めのリンク)では補正を入れず方式 0 に戻ること、の2つで、どちらが効いて
#   いるかは切り分けていない。(方式 1 の n⁺ は非平衡部分の2次の Hermite の射影で、非平衡部分そのものでは
#   ない点も違う。)
# - 方式 5(閉包を2次の微分まで滑らかな解と合わせたもの)は悪化する。理由は確かめていない。
#
# ## 4. θ = 0、d ≠ 1/2

for s in (0, 2)
    convergence(; θ = 0.0, shift = 0.123, scheme = s, label = "方式 $s")
end

# 方式 2 は d ≠ 1/2 でも1次で収束する。
#
# ## 5. 斜めの流路(30°)

for s in (0, 2, 3, 4)
    convergence(; θ = π / 6, scheme = s, label = "方式 $s")
end

# 発散の場所: 発散する直前まで進め、100 ステップで分布が最も大きく変わる節点を調べる。その節点の
# 壁・開口のリンク(c_q、種類 2 = 圧力 / 0 = 壁、距離 d)と、その先の節点 I + c_q、I + 2c_q が
# 境界の節点(solid の隣)かどうかを書く。

function growth_hotspot(N; kwargs...)
    c = inclined_channel(N; kwargs...)
    n = 0
    while all(isfinite, distribution(c.sim)) && maximum(abs, velocity(c.sim)) < 10c.U
        step!(c.sim, 50)
        n += 50
        n > 20_000 && return nothing
    end
    c = inclined_channel(N; kwargs...)
    step!(c.sim, max(n - 150, 0))
    f0 = copy(distribution(c.sim))
    step!(c.sim, 100)
    f1 = distribution(c.sim)
    flags = Array(c.sim.flags)
    δ = [flags[I] == FLUID ? maximum(abs, f1[I, :] - f0[I, :]) : 0.0 for I in CartesianIndices(flags)]
    return (; c, n, I = argmax(δ))
end

function describe_node(c, I)
    flags = Array(c.sim.flags)
    kind = Array(c.sim.openings.kind)
    qw = Array(c.sim.qw)
    cv = LatticeBoltzmann.velocities(D2Q9())
    sz = size(flags)
    up(K, q) = LatticeBoltzmann.upstream(K, cv[q], sz)
    nk(K) = flags[K] == SOLID ? "solid" : any(flags[up(K, r)] == SOLID for r in 2:9) ? "boundary" : "fluid"
    x = SVector(position(c.grid, I)...)
    @printf("  node %s  s = %.3f  η = %.3f\n", Tuple(I), sdot(x, c.t), sdot(x, c.n) + 0.5)
    for q in 2:9
        flags[up(I, q)] == SOLID || continue
        N1 = LatticeBoltzmann.upstream(I, -cv[q], sz)
        N2 = LatticeBoltzmann.upstream(N1, -cv[q], sz)
        @printf("    c = %-8s kind = %d  d = %.3f  I + c: %-8s  I + 2c: %s\n", string(Tuple(cv[q])), kind[I, q],
                qw[I, q], nk(N1), nk(N2))
    end
end

for ν in (0.05, 0.1, 1 / 6)
    r = growth_hotspot(8; θ = π / 6, scheme = 2, ν)
    println("方式 2、N = 8、ν = $(round(ν, digits = 3)): 発散の手前 $(r.n) ステップ")
    ν == 0.05 && describe_node(r.c, r.I)
end

# - 今の ABB(方式 0)は 30° でも誤差が減らない(流量 +7.6 %)。
# - 方式 2 は 30° で数百ステップで発散する。ν を大きくしても発散するので、τ が 1/2 に近いことによる
#   不安定ではない(ν = 0.1、1/6 で確かめたのは、速度が 10U を超えるか有限でなくなること)。発散の手前の
#   100 ステップで分布が最も大きく変わる節点は、開口と交わるリンクを3本(d < 1/2 のものを含む)持つ。
# - 補正を d < 1/2 のリンクだけにする(方式 3)と N = 16 で発散する。d ≥ 1/2 のリンクだけにする(方式 4)と
#   安定だが、誤差の次数は 0.5 程度にとどまる。
#
# ## 6. mixed の方式(圧力 + 接線方向の速度)
#
# GVD-b は圧力の境界を接線方向の速度の条件と組み合わせる(mixed)。斜めの開口に一般化するため、節点ごとに
# 開口の法線 n(リンクが交わる面の法線の平均。SDF の勾配、またはメッシュの三角形から)を求め、開口の
# リンクの分布を `f_q = M^p_q + (P c_q) · λ`(`P = I - n nᵀ`)とし、λ は接線方向の運動量の条件
# `Σ f_q P c_q = Σ M^u_q P c_q` から決める(和は節点の開口のリンク。M^p は圧力の方式、M^u は壁の
# bounce-back。軸に平行な D2Q9 の普通の節点では GVD-b の式 (2.39) と一致する)。接線方向の速度は 0 とする
# (`density_bc` と同じ)。

println("θ = 0、d = 1/2")
for s in (6, 7, 10, 11)
    convergence(; θ = 0.0, shift = 0.0, scheme = s, label = "方式 $s")
end
println("θ = 0、d ≠ 1/2")
for s in (6, 7)
    convergence(; θ = 0.0, shift = 0.123, scheme = s, label = "方式 $s")
end
println("θ = 0、d = 1/2、厳密な法線")
for s in (6, 7, 11)
    convergence(; θ = 0.0, shift = 0.0, scheme = s, exact_normal = true, label = "方式 $s")
end
println("30°")
for s in (6, 7, 9, 10, 11)
    convergence(; θ = π / 6, scheme = s, label = "方式 $s")
end
println("30°、厳密な法線")
for s in (7, 10, 11)
    convergence(; θ = π / 6, scheme = s, exact_normal = true, label = "方式 $s")
end
e64 = run_channel(64; θ = π / 6, scheme = 7)
@printf("方式 7、30°、N = 64: L2 = %.3e  max = %.3e  flow = % .3e  jn = %.3f\n", e64.L2, e64.max, e64.flow, e64.jn)

# - mixed にすると、開口の列の幅方向の運動量 jn が格子とともに減る(接線方向の条件が効く)。
# - θ = 0 では、方式 6、7 は 0.8 次程度、圧力の部分に補正を入れた方式 10 は L2 が1次、流量が2次で
#   収束し、MBB の方式 11 は最大誤差と jn も1次で収束する。
# - 開口と壁の角では、SDF の勾配が開口と壁の法線の中間を向くので、θ = 0 でも角の節点の法線が少し傾く。
#   法線を開口の厳密な法線に置き換えると、θ = 0 では方式 6 と 7 は一致し(法線方向の速度の寄与が接線方向の
#   和で消える)、方式 11 の jn は 2 次で減る。30° の結果は法線を置き換えてもほとんど変わらない。
# - 30° では、静止壁の方式 6 は悪化する(理由は確かめていない)。法線方向の速度で動かす方式 7 は安定だが、
#   誤差の減り方は遅く単調でもない(N = 8 → 64 で L2 6.3 → 1.5 %、流量 5.0 → 1.4 %。両端の値からの
#   実効的な次数は L2 0.68、最大誤差 0.55、流量 0.63)。
# - 圧力の部分に補正を入れた方式 9、10、11 は、30° ではどれも N = 16 で発散する。試した範囲(方式 2、3、9、
#   10、11)では、d < 1/2 のリンクに補正を入れると、mixed でも 30° で発散した。
#
# ## 7. 入口が速度の開口、出口が圧力の開口(30°)
#
# 実用の組み合わせ。入口は Poiseuille の分布の速度の開口。

for s in (0, 7)
    convergence(; θ = π / 6, inlet = :velocity, scheme = s, label = "方式 $s")
end

# 平均密度: 流体節点で平均した ρ と ρexact の差。両端とも速度の開口にした場合と比べる。

function mean_density(N; steps = 20_000, kwargs...)
    c = inclined_channel(N; θ = π / 6, inlet = :velocity, kwargs...)
    step!(c.sim, steps)
    ρ = density(c.sim)
    flags = Array(c.sim.flags)
    idx = [I for I in CartesianIndices(flags) if flags[I] == FLUID]
    ρm = sum(ρ[I] for I in idx) / length(idx)
    ρe = sum(c.ρexact(SVector(position(c.grid, Tuple(I))...)) for I in idx) / length(idx)
    return ρm - ρe
end

for (label, kw) in (("出口が圧力の開口(方式 7)", (; outlet = :pressure, scheme = 7)),
                    ("出口が速度の開口", (; outlet = :velocity)))
    @printf("%-28s N = 16: 平均の ρ - ρexact = % .2e(20000 ステップ)、% .2e(40000 ステップ)\n", label,
            mean_density(16; kw...), mean_density(16; steps = 40_000, kw...))
end

# 両端とも速度の開口にすると平均密度はステップ数に比例してずれ続ける(開口のリンクの質量の出入りが
# 釣り合わない)。出口を圧力の開口にすると平均密度は一定で、ρexact との差は流路の両端の密度の差
# (N = 16 で約 5 × 10⁻³)の 1 % より小さい。
#
# 上の収束の試験では、どちらの方式も `steady_state!` で定常に収束した。流量は速度の入口で決まるので、ここでの流量の誤差は圧力の開口の試験にはならない。運動量の誤差は、
# 方式 0 では減らない(最大 23〜28 %)が、方式 7 では運動量の L2 誤差が1次で減る(最大誤差は 0.6 次程度)。
#
# 片側だけ斜めの開口(入口が斜め、出口が軸に垂直)は、この流路の作り方(両端とも流路の軸に垂直な面)では
# 作れないので試していない。
#
# ## 8. 非平衡部分の外挿(リンクごと)

convergence(; θ = 0.0, shift = 0.0, scheme = 8, label = "方式 8, θ = 0")
convergence(; θ = π / 6, scheme = 8, label = "方式 8, 30°")
nothing #hide

# θ = 0 で発散し、30° では誤差が増える。
#
# ## まとめ
#
# - 今の ABB の誤差は、ABB の閉包がせん断応力を 0 にすることによる。TRT の Λ を選んでも消えない
#   (Λ = 1/12 で少し小さい)。
# - 文献の衝突後の補正(GVD-a)を足すと閉包は滑らかな解と矛盾しなくなるが、圧力だけでは接線方向の条件が
#   決まらず(GVD-b §2.6)、開口の隣で O(U) の誤差が残る。補正を差分で評価する方式 2 は θ = 0 で1次で
#   収束したが、30° で発散した。
# - 接線方向の速度を 0 とする条件を加える mixed の方式は、θ = 0 では補正と MBB を組み合わせて1次で収束する
#   (方式 11)。しかし 30° では、補正を入れると発散し、補正なし(方式 7)では両端が圧力の開口のとき
#   0.5〜0.7 次程度にとどまる。入口が速度の開口なら、方式 7 の出口で運動量の L2 誤差は1次で減る。
# - 非平衡部分の外挿は使えなかった。
#
# したがって `PressureOpening` は公開しない。出口は、軸に平行な面にして `density_bc`(regularized の開境界)
# を使う。続きの候補: (1) 方式 7 + MBB で、補正を d ≥ 1/2 のリンクだけにする、(2) GVD の PMR(k)
# (5つの分布)を mixed の圧力の部分に使う。どちらも、斜めの節点で補正がなぜ不安定になるかを先に調べる
# 必要がある。
