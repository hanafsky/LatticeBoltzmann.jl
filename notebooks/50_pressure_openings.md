```@meta
EditURL = "../scripts/50_pressure_openings.jl"
```

# 50. 圧力の開口: リンクごとの圧力境界の比較(issue #153 の第2段階)

第1段階(scripts/49_inclined_openings.jl)では、開口を「開口の三角形と交わる流体 → solid のリンクの
集合」として扱い、速度の開口(`VelocityOpening`)を動く壁の補間 bounce-back で実装した。圧力の開口は
補間つきの anti-bounce-back(ABB)を試したが、圧力で駆動する Poiseuille 流れで誤差が格子を細かくしても
減らなかった(斜めで約 9 %、θ = 0・d = 1/2 でも約 5 %)。ここでは原因を調べ、リンクごとに使える圧力の
境界の候補を比べる。

**結論を先に書くと、斜めの開口で1次以上で収束する方式は見つからなかった。** 斜め(30°)で安定で誤差が
減るのは、補正を d ≥ 1/2 のリンクだけに入れる方式 4(0.5 次程度)と、mixed の方式 7(圧力 + 接線方向の
速度 0、0.5〜0.7 次程度で、減り方も単調でない)だけだった(入口が速度の開口なら、方式 7 で運動量の L2
誤差は1次で減る)。圧力の開口は今回も公開しない
(`LatticeBoltzmann.PressureOpening` は非 export の実験的な型のまま)。

**このスクリプトの実行について**: 比べる方式は、一時的な切り替え `LatticeBoltzmann._PRESSURE_SCHEME[]`
(シミュレーションを作るときに読む)で選ぶ。この切り替えは調査用のコミット
dae9649ba711db87554d0c0efa943786d1bd5fda(PR #163 の最初のコミット)の src にだけあり、そのあとの
コミットで取り除いた。実行するには、src をそのコミットの状態にする
(`git fetch origin pull/163/head` のあと `git checkout dae9649ba711db87554d0c0efa943786d1bd5fda -- src`。終わったら
`git checkout HEAD -- src` で戻す)。下の出力はその状態で、新しい Julia のセッションで実行したもの
(src の kernel を書き換えたあとは、Revise が反映しても CPU(POCL)の kernel のキャッシュが古いまま
残ることがあったので、セッションを起動し直してから実行した)。

## 文献(照合の状態)

- **照合済み(原典)**: Ginzburg, Verhaeghe & d'Humières, Commun. Comput. Phys. 3, 427 (2008)
  (以下 GVD-a)の式 (6.2)、表 9・10。リンクごとの圧力境界 PAB(ABB、d = 1/2)、PLI(線形補間)、
  PMR(k)(5つの分布の multi-reflection)と、衝突後の補正(post-collision correction)
  `f^{p.c.} = -β^{(u)} p_q`(`p_q = λ_e n⁺_q`、`n⁺` は衝突前の分布の偶部分の非平衡部分)。PAB では
  これは下の記号で `(2 - ω⁺) n⁺_q`。補正のあとに残る誤差は `-γ^{(u)} ∂²_q j*_q`(式 (6.3))で、
  それを消す補正が式 (6.9)(GVD-b の式 (2.36))。導入部では、リンクごとの ABB を1次としている。
- **照合済み(原典)**: 同じ著者の Commun. Comput. Phys. 3, 519 (2008)(GVD-b)§2.6: 「Dirichlet の
  圧力条件だけでは Navier–Stokes 方程式の解は一意に定まらない」。圧力(法線方向の条件)と接線方向の
  速度を同時に与える mixed の方式(式 (2.37)–(2.41))を使い、その接線方向の部分には修正 bounce-back
  (MBB、式 (3.4))を使う。§3.1.3 では、角(開口と壁の交わる所)で (2.36) を省くと「角の圧力の
  ピークが格子を細かくしても減らない」。
- **照合済み(原典)**: Dubois, Lallemand & Tekitek (arXiv:1812.04305) の式 (26) が、今の補間つき ABB と
  同じ形。§6 で、ABB は隠れた境界条件 `∂_x J_y + ∂_y J_x = 0`(式 (36)、せん断応力が 0)を課し、
  Poiseuille 流れでは最初のセルの圧力の誤差 18 % と接線方向の速度 17 % が格子を細かくしても減らない。
  対策の式 (38) は、斜めのリンクを運動量つきの bounce-back、法線のリンクだけ ABB にする(軸に平行な
  平らな境界だけ)。
- **照合済み(原典)**: Li et al. (arXiv:2506.00907) の式 (44) は今の d ≥ 1/2 の形と同じ(補正なし)。
  収束の次数は書かれていない。
- **照合できなかった**: Junk & Yang(2008、2009)は有料で、抄録だけ読めた(2009 の抄録は、平均の圧力差の
  条件で速度2次・圧力1次、曲がった境界は扱わない)。Talon et al. (2012) も読めなかった。
  Guo, Zheng & Shi (2002) の非平衡部分の外挿は**記憶による、未照合**(下の方式 8 はその形をリンク
  ごとにしたもの)。

文献の調査は別のエージェントに任せ、上の「照合済み」は原典の PDF の式番号まで確かめたもの。

````julia
using LatticeBoltzmann
using LatticeBoltzmann: SVector, position, sdf, FLUID, SOLID
using Printf

isdefined(LatticeBoltzmann, :_PRESSURE_SCHEME) || error(
    "this script needs the exploration switch LatticeBoltzmann._PRESSURE_SCHEME, which exists only in src " *
    "of commit dae9649ba711db87554d0c0efa943786d1bd5fda; see the top of the script")
````

````
true
````

## 試験の問題: 斜めに置いた流路の Poiseuille 流れ

第1段階と同じ問題。幅 W = 1、長さ L = 3 の流路を角度 θ に置き、格子は流路の向きにそろえない
(`shift` で格子をずらす。`shift = 0`・θ = 0 で両端が節点の中間 d = 1/2)。両端は流路の軸に垂直な面で、
両端とも圧力の開口(`inlet = :velocity` で入口を速度の開口にもできる)。拡散スケーリング
(Re = U W / ν と ν を一定にして U ∝ 1/N)で格子を細かくする。密度の差は Poiseuille の圧力勾配
G = 12 ρ ν U / W²(格子単位)から決める。

誤差は、速度ではなく運動量 j = ρ u で測る(定常では j が保存され、圧力の差による密度の変化 Δρ ∝ 1/N² の
ぶんの圧縮性の誤差を混ぜないため)。

- L2: 普通の流体節点での j の相対 L2 誤差
- max: 最大誤差(平均流速 U で割る)
- flow: 流量の誤差。流路全体で平均した j · t と、厳密解の平均流速 U の比 - 1
- jn: 開口から 1.5h 以内の節点での、幅方向の運動量 |j · n| の最大値(U で割る)。厳密解では 0

````julia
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
````

````
convergence (generic function with 1 method)
````

## 1. 誤差は TRT の Λ と ν にどう依存するか(今の ABB)

θ = 0、両端が節点の中間(d = 1/2)、両端とも圧力の開口、N = 16。

````julia
for ν in (0.02, 0.05, 0.1), Λ in (1 / 12, 3 / 16, 1 / 4)
    e = run_channel(16; θ = 0.0, shift = 0.0, ν, Λ)
    @printf("ν = %.2f  Λ = %.4f  L2 = %.3e  flow = % .3e\n", ν, Λ, e.L2, e.flow)
end
````

````
ν = 0.02  Λ = 0.0833  L2 = 4.929e-02  flow =  3.450e-02
ν = 0.02  Λ = 0.1875  L2 = 5.419e-02  flow =  4.134e-02
ν = 0.02  Λ = 0.2500  L2 = 5.697e-02  flow =  4.513e-02
ν = 0.05  Λ = 0.0833  L2 = 4.842e-02  flow =  3.333e-02
ν = 0.05  Λ = 0.1875  L2 = 5.326e-02  flow =  4.016e-02
ν = 0.05  Λ = 0.2500  L2 = 5.601e-02  flow =  4.395e-02
ν = 0.10  Λ = 0.0833  L2 = 4.548e-02  flow =  2.923e-02
ν = 0.10  Λ = 0.1875  L2 = 5.007e-02  flow =  3.601e-02
ν = 0.10  Λ = 0.2500  L2 = 5.270e-02  flow =  3.978e-02

````

流量の誤差は Λ とともに増え(Λ = 1/12 で 3 %、1/4 で 4.5 %)、ν にはほとんどよらない。どの Λ でも 0 に
ならない。拡散スケーリングでは、駆動の圧力差も境界の誤差も ν U / N に比例するので、比が ν にも N にも
よらないことと合う。

## 2. 原因: ABB の閉包の誤差

リンクの向きに沿った微分を ∂、TRT の偶部分の緩和を ω⁺ = 1/τ、Λ⁺ = τ - 1/2 = 3ν、平衡分布の偶部分・奇部分を
e⁺、e⁻ とする。定常な Chapman–Enskog 解(n⁺ = -τ ∂e⁻ + O(ε⁴))を d = 1/2 の ABB に入れると、

`f_q(x_b) + f*_o(x_b) = 2 e⁺_q(x_w) - 2 Λ⁺ ∂e⁻_q + O(ε³)`

となる。右辺の第2項(せん断応力)は、拡散スケーリングで駆動の圧力差と同じ大きさなので、誤差が N に
よらない。補正は `(2 - ω⁺) n⁺_q` を足すことで、これは GVD-a の PAB の衝突後の補正と一致する
(照合済み)。Bouzidi の補間の2つの枝では、同じ計算で

- d < 1/2: `2(1 - d ω⁺) n⁺_q` を足す
- d ≥ 1/2: `2(1 - (1 - d) ω⁺) n⁺_q` を 2d で割る前に足す

(d = 1/2 で一致。この2つの式は自分で導いたもので、文献の式ではない。別のエージェントが GVD-a の
一般式 (4.8)–(4.9) から計算しても同じになった)。さらに、補正のあとに残る O(ε³) の誤差
`d(2d-1)∂²e⁻`(d < 1/2)などを3点から評価して消すこともできる(方式 5)。

比べる方式(`scheme`):

| 方式 | 内容 |
|---|---|
| 0 | 今の ABB(Dubois–Lallemand–Tekitek の式 (26)) |
| 1 | ABB + 上の補正、n⁺ は I の衝突後の応力を (1 - ω⁺) で割る(ω⁺ = 1 で使えない) |
| 2 | ABB + 上の補正、n⁺ = -τ ∂e⁻ で ∂e⁻ を I と I + c_q の差で評価(割り算なし) |
| 3 / 4 | 2 を d < 1/2 / d ≥ 1/2 のリンクだけに使う |
| 5 | ABB + 2次の微分まで消す補正(I、I + c_q、I + 2c_q の3点) |
| 6 | mixed: 圧力(方式 0)+ 接線方向は静止壁の bounce-back(GVD-b §2.6 の形を斜めの面に一般化、6 節) |
| 7 | mixed: 6 の壁を法線方向の速度 (u_I · n) n で動かす |
| 8 | 非平衡部分の外挿をリンクごとに: `e(ρ_w, u_I) + f*(I) - e(ρ_I, u_I)` |
| 9 | mixed: 7 の圧力の部分を方式 2 にする |
| 10 | mixed: 7 の圧力の部分を方式 1 にする |
| 11 | mixed: 10 の接線方向の部分を修正 bounce-back(MBB、GVD-b の式 (3.4)、`+ω⁺ n⁺_q` を足す)にする |

## 3. θ = 0、d = 1/2

````julia
for s in (0, 1, 2, 5)
    convergence(; θ = 0.0, shift = 0.0, scheme = s, label = "方式 $s")
end
````

````
方式 0
  N =   8  steps =   2600  L2 = 6.604e-02  max = 2.401e-01  flow =  6.053e-02  jn = 0.229
  N =  16  steps =   8600  L2 = 5.326e-02  max = 2.704e-01  flow =  4.016e-02  jn = 0.262
  N =  32  steps =  30200  L2 = 4.719e-02  max = 2.962e-01  flow =  3.193e-02  jn = 0.286
  order (N = 8 → 16): L2 0.31  max -0.17  flow 0.59
  order (N = 16 → 32): L2 0.17  max -0.13  flow 0.33
方式 1
  N =   8  steps =   2600  L2 = 3.952e-02  max = 1.691e-01  flow =  2.521e-02  jn = 0.159
  N =  16  steps =   7200  L2 = 2.869e-02  max = 1.680e-01  flow =  1.930e-03  jn = 0.167
  N =  32  steps =  27000  L2 = 2.681e-02  max = 1.688e-01  flow = -8.616e-03  jn = 0.167
  order (N = 8 → 16): L2 0.46  max 0.01  flow 3.71
  order (N = 16 → 32): L2 0.10  max -0.01  flow -2.16
方式 2
  N =   8  steps =   2800  L2 = 6.911e-02  max = 1.553e-01  flow =  7.255e-02  jn = 0.083
  N =  16  steps =   8200  L2 = 3.194e-02  max = 9.762e-02  flow =  3.034e-02  jn = 0.071
  N =  32  steps =  25800  L2 = 1.565e-02  max = 8.655e-02  flow =  9.330e-03  jn = 0.071
  order (N = 8 → 16): L2 1.11  max 0.67  flow 1.26
  order (N = 16 → 32): L2 1.03  max 0.17  flow 1.70
方式 5
  N =   8  steps =   2600  L2 = 8.749e-02  max = 3.401e-01  flow = -3.314e-02  jn = 0.320
  N =  16  steps =  13600  L2 = 4.737e-01  max = 4.789e+00  flow = -1.923e-01  jn = 4.773
  N =  32  steps =  35800  L2 = 6.497e-01  max = 9.143e+00  flow = -3.403e-01  jn = 9.129
  order (N = 8 → 16): L2 -2.44  max -3.82  flow -2.54
  order (N = 16 → 32): L2 -0.46  max -0.93  flow -0.82

````

- 方式 1(GVD-a の衝突後の補正そのもの)は、流量の誤差は小さくなる(ただし単調でなく、N = 32 で符号が
  変わって増える)が、L2 と最大誤差(開口の隣の節点で約 17 %)が減らない。開口の列に幅方向の運動量 jn が残る。圧力だけでは接線方向の条件が決まらない
  という GVD-b の指摘と合う。
- 方式 2 は L2 と流量が1次で収束する(最大誤差は減り方が遅い)。方式 1 との違いは、(1) n⁺ を差分
  e⁻(I + c_q) - e⁻(I)(I から半セル内側の微分)で評価するので2次の微分の項が余分に入ること、(2) I + c_q が
  solid のリンク(開口と壁の角の斜めのリンク)では補正を入れず方式 0 に戻ること、の2つで、どちらが効いて
  いるかは切り分けていない。(方式 1 の n⁺ は非平衡部分の2次の Hermite の射影で、非平衡部分そのものでは
  ない点も違う。)
- 方式 5(閉包を2次の微分まで滑らかな解と合わせたもの)は悪化する。理由は確かめていない。

## 4. θ = 0、d ≠ 1/2

````julia
for s in (0, 2)
    convergence(; θ = 0.0, shift = 0.123, scheme = s, label = "方式 $s")
end
````

````
方式 0
  N =   8  steps =   2800  L2 = 1.083e-01  max = 2.632e-01  flow =  1.018e-01  jn = 0.247
  N =  16  steps =   9600  L2 = 1.001e-01  max = 2.851e-01  flow =  8.826e-02  jn = 0.271
  N =  32  steps =  34600  L2 = 9.719e-02  max = 2.989e-01  flow =  8.431e-02  jn = 0.290
  order (N = 8 → 16): L2 0.11  max -0.12  flow 0.21
  order (N = 16 → 32): L2 0.04  max -0.07  flow 0.07
方式 2
  N =   8  steps =   3000  L2 = 1.308e-01  max = 2.555e-01  flow =  1.305e-01  jn = 0.081
  N =  16  steps =   8800  L2 = 5.504e-02  max = 1.245e-01  flow =  5.499e-02  jn = 0.059
  N =  32  steps =  28600  L2 = 2.333e-02  max = 8.924e-02  flow =  2.175e-02  jn = 0.062
  order (N = 8 → 16): L2 1.25  max 1.04  flow 1.25
  order (N = 16 → 32): L2 1.24  max 0.48  flow 1.34

````

方式 2 は d ≠ 1/2 でも1次で収束する。

## 5. 斜めの流路(30°)

````julia
for s in (0, 2, 3, 4)
    convergence(; θ = π / 6, scheme = s, label = "方式 $s")
end
````

````
方式 0
  N =   8  steps =   2800  L2 = 9.052e-02  max = 3.125e-01  flow =  6.707e-02  jn = 0.292
  N =  16  steps =   9400  L2 = 9.395e-02  max = 4.030e-01  flow =  7.673e-02  jn = 0.393
  N =  32  steps =  34000  L2 = 9.070e-02  max = 3.699e-01  flow =  7.587e-02  jn = 0.364
  order (N = 8 → 16): L2 -0.05  max -0.37  flow -0.19
  order (N = 16 → 32): L2 0.05  max 0.12  flow 0.02
方式 2
  N =   8  diverged
方式 3
  N =   8  steps =   2800  L2 = 6.985e-02  max = 5.250e-01  flow =  9.929e-03  jn = 0.477
  N =  16  diverged
方式 4
  N =   8  steps =   3200  L2 = 1.231e-01  max = 5.267e-01  flow =  9.447e-02  jn = 0.514
  N =  16  steps =   9200  L2 = 8.296e-02  max = 3.703e-01  flow =  7.076e-02  jn = 0.343
  N =  32  steps =  31400  L2 = 5.905e-02  max = 3.400e-01  flow =  4.731e-02  jn = 0.320
  order (N = 8 → 16): L2 0.57  max 0.51  flow 0.42
  order (N = 16 → 32): L2 0.49  max 0.12  flow 0.58

````

発散の場所: 発散する直前まで進め、100 ステップで分布が最も大きく変わる節点を調べる。その節点の
壁・開口のリンク(c_q、種類 2 = 圧力 / 0 = 壁、距離 d)と、その先の節点 I + c_q、I + 2c_q が
境界の節点(solid の隣)かどうかを書く。

````julia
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
````

````
方式 2、N = 8、ν = 0.05: 発散の手前 250 ステップ
  node (7, 5)  s = -1.439  η = 0.199
    c = (1, 0)   kind = 2  d = 0.560  I + c: boundary  I + 2c: boundary
    c = (0, 1)   kind = 2  d = 0.970  I + c: boundary  I + 2c: fluid
    c = (1, 1)   kind = 2  d = 0.355  I + c: fluid     I + 2c: fluid
方式 2、N = 8、ν = 0.1: 発散の手前 250 ステップ
方式 2、N = 8、ν = 0.167: 発散の手前 150 ステップ

````

- 今の ABB(方式 0)は 30° でも誤差が減らない(流量 +7.6 %)。
- 方式 2 は 30° で数百ステップで発散する。ν を大きくしても発散するので、τ が 1/2 に近いことによる
  不安定ではない(ν = 0.1、1/6 で確かめたのは、速度が 10U を超えるか有限でなくなること)。発散の手前の
  100 ステップで分布が最も大きく変わる節点は、開口と交わるリンクを3本(d < 1/2 のものを含む)持つ。
- 補正を d < 1/2 のリンクだけにする(方式 3)と N = 16 で発散する。d ≥ 1/2 のリンクだけにする(方式 4)と
  安定だが、誤差の次数は 0.5 程度にとどまる。

## 6. mixed の方式(圧力 + 接線方向の速度)

GVD-b は圧力の境界を接線方向の速度の条件と組み合わせる(mixed)。斜めの開口に一般化するため、節点ごとに
開口の法線 n(リンクが交わる面の法線の平均。SDF の勾配、またはメッシュの三角形から)を求め、開口の
リンクの分布を `f_q = M^p_q + (P c_q) · λ`(`P = I - n nᵀ`)とし、λ は接線方向の運動量の条件
`Σ f_q P c_q = Σ M^u_q P c_q` から決める(和は節点の開口のリンク。M^p は圧力の方式、M^u は壁の
bounce-back。軸に平行な D2Q9 の普通の節点では GVD-b の式 (2.39) と一致する)。接線方向の速度は 0 とする
(`density_bc` と同じ)。

````julia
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
````

````
θ = 0、d = 1/2
方式 6
  N =   8  steps =   2600  L2 = 5.373e-02  max = 1.793e-01  flow =  5.146e-02  jn = 0.169
  N =  16  steps =   8400  L2 = 3.115e-02  max = 1.033e-01  flow =  2.922e-02  jn = 0.097
  N =  32  steps =  28600  L2 = 1.729e-02  max = 6.415e-02  flow =  1.611e-02  jn = 0.059
  order (N = 8 → 16): L2 0.79  max 0.80  flow 0.82
  order (N = 16 → 32): L2 0.85  max 0.69  flow 0.86
方式 7
  N =   8  steps =   2600  L2 = 5.518e-02  max = 1.509e-01  flow =  5.617e-02  jn = 0.140
  N =  16  steps =   8400  L2 = 3.183e-02  max = 1.019e-01  flow =  3.044e-02  jn = 0.095
  N =  32  steps =  28600  L2 = 1.753e-02  max = 6.406e-02  flow =  1.644e-02  jn = 0.059
  order (N = 8 → 16): L2 0.79  max 0.57  flow 0.88
  order (N = 16 → 32): L2 0.86  max 0.67  flow 0.89
方式 10
  N =   8  steps =   2600  L2 = 3.641e-02  max = 2.038e-01  flow =  2.048e-02  jn = 0.154
  N =  16  steps =   7200  L2 = 1.739e-02  max = 1.220e-01  flow =  6.040e-03  jn = 0.104
  N =  32  steps =  21000  L2 = 8.313e-03  max = 7.085e-02  flow =  1.458e-03  jn = 0.062
  order (N = 8 → 16): L2 1.07  max 0.74  flow 1.76
  order (N = 16 → 32): L2 1.06  max 0.78  flow 2.05
方式 11
  N =   8  steps =   2600  L2 = 3.088e-02  max = 7.611e-02  flow =  3.753e-02  jn = 0.059
  N =  16  steps =   8000  L2 = 1.787e-02  max = 3.225e-02  flow =  1.967e-02  jn = 0.025
  N =  32  steps =  27600  L2 = 9.655e-03  max = 1.605e-02  flow =  1.011e-02  jn = 0.012
  order (N = 8 → 16): L2 0.79  max 1.24  flow 0.93
  order (N = 16 → 32): L2 0.89  max 1.01  flow 0.96
θ = 0、d ≠ 1/2
方式 6
  N =   8  steps =   2600  L2 = 8.502e-02  max = 2.176e-01  flow =  8.130e-02  jn = 0.176
  N =  16  steps =   9000  L2 = 5.176e-02  max = 1.178e-01  flow =  4.903e-02  jn = 0.106
  N =  32  steps =  30400  L2 = 2.946e-02  max = 7.157e-02  flow =  2.813e-02  jn = 0.067
  order (N = 8 → 16): L2 0.72  max 0.89  flow 0.73
  order (N = 16 → 32): L2 0.81  max 0.72  flow 0.80
方式 7
  N =   8  steps =   2800  L2 = 8.644e-02  max = 2.060e-01  flow =  8.554e-02  jn = 0.152
  N =  16  steps =   9000  L2 = 5.231e-02  max = 1.154e-01  flow =  5.020e-02  jn = 0.106
  N =  32  steps =  30400  L2 = 2.967e-02  max = 7.173e-02  flow =  2.847e-02  jn = 0.067
  order (N = 8 → 16): L2 0.72  max 0.84  flow 0.77
  order (N = 16 → 32): L2 0.82  max 0.69  flow 0.82
θ = 0、d = 1/2、厳密な法線
方式 6
  N =   8  steps =   2600  L2 = 5.445e-02  max = 1.419e-01  flow =  5.697e-02  jn = 0.132
  N =  16  steps =   8400  L2 = 3.154e-02  max = 1.003e-01  flow =  3.040e-02  jn = 0.094
  N =  32  steps =  28600  L2 = 1.746e-02  max = 6.357e-02  flow =  1.639e-02  jn = 0.059
  order (N = 8 → 16): L2 0.79  max 0.50  flow 0.91
  order (N = 16 → 32): L2 0.85  max 0.66  flow 0.89
方式 7
  N =   8  steps =   2600  L2 = 5.445e-02  max = 1.419e-01  flow =  5.697e-02  jn = 0.132
  N =  16  steps =   8400  L2 = 3.154e-02  max = 1.003e-01  flow =  3.040e-02  jn = 0.094
  N =  32  steps =  28600  L2 = 1.746e-02  max = 6.357e-02  flow =  1.639e-02  jn = 0.059
  order (N = 8 → 16): L2 0.79  max 0.50  flow 0.91
  order (N = 16 → 32): L2 0.85  max 0.66  flow 0.89
方式 11
  N =   8  steps =   2600  L2 = 3.441e-02  max = 6.533e-02  flow =  4.204e-02  jn = 0.028
  N =  16  steps =   8200  L2 = 1.875e-02  max = 3.204e-02  flow =  2.074e-02  jn = 0.008
  N =  32  steps =  27600  L2 = 9.887e-03  max = 1.583e-02  flow =  1.039e-02  jn = 0.002
  order (N = 8 → 16): L2 0.88  max 1.03  flow 1.02
  order (N = 16 → 32): L2 0.92  max 1.02  flow 1.00
30°
方式 6
  N =   8  steps =   2200  L2 = 2.048e-01  max = 5.348e-01  flow = -1.935e-01  jn = 0.158
  N =  16  steps =   6600  L2 = 3.536e-01  max = 8.204e-01  flow = -3.470e-01  jn = 0.140
  N =  32  steps =  19200  L2 = 5.157e-01  max = 1.009e+00  flow = -5.116e-01  jn = 0.105
  order (N = 8 → 16): L2 -0.79  max -0.62  flow -0.84
  order (N = 16 → 32): L2 -0.54  max -0.30  flow -0.56
方式 7
  N =   8  steps =   2800  L2 = 6.284e-02  max = 2.189e-01  flow =  4.961e-02  jn = 0.109
  N =  16  steps =   7800  L2 = 2.384e-02  max = 1.525e-01  flow =  1.303e-02  jn = 0.095
  N =  32  steps =  29000  L2 = 2.178e-02  max = 1.200e-01  flow =  1.808e-02  jn = 0.059
  order (N = 8 → 16): L2 1.40  max 0.52  flow 1.93
  order (N = 16 → 32): L2 0.13  max 0.35  flow -0.47
方式 9
  N =   8  steps =   3000  L2 = 7.311e-02  max = 3.997e-01  flow =  4.933e-02  jn = 0.165
  N =  16  diverged
方式 10
  N =   8  steps =   2800  L2 = 5.253e-02  max = 4.253e-01  flow =  1.301e-03  jn = 0.247
  N =  16  diverged
方式 11
  N =   8  steps =   2800  L2 = 3.445e-02  max = 2.483e-01  flow =  4.536e-03  jn = 0.143
  N =  16  diverged
30°、厳密な法線
方式 7
  N =   8  steps =   2800  L2 = 6.086e-02  max = 2.071e-01  flow =  4.952e-02  jn = 0.107
  N =  16  steps =   7800  L2 = 2.364e-02  max = 1.507e-01  flow =  1.306e-02  jn = 0.095
  N =  32  steps =  29000  L2 = 2.166e-02  max = 1.196e-01  flow =  1.806e-02  jn = 0.059
  order (N = 8 → 16): L2 1.36  max 0.46  flow 1.92
  order (N = 16 → 32): L2 0.13  max 0.33  flow -0.47
方式 10
  N =   8  steps =   2800  L2 = 5.729e-02  max = 4.258e-01  flow =  1.558e-03  jn = 0.247
  N =  16  diverged
方式 11
  N =   8  steps =   2800  L2 = 3.474e-02  max = 2.480e-01  flow =  3.054e-03  jn = 0.143
  N =  16  diverged
方式 7、30°、N = 64: L2 = 1.514e-02  max = 6.935e-02  flow =  1.352e-02  jn = 0.034

````

- mixed にすると、開口の列の幅方向の運動量 jn が格子とともに減る(接線方向の条件が効く)。
- θ = 0 では、方式 6、7 は 0.8 次程度、圧力の部分に補正を入れた方式 10 は L2 が1次、流量が2次で
  収束し、MBB の方式 11 は最大誤差と jn も1次で収束する。
- 開口と壁の角では、SDF の勾配が開口と壁の法線の中間を向くので、θ = 0 でも角の節点の法線が少し傾く。
  法線を開口の厳密な法線に置き換えると、θ = 0 では方式 6 と 7 は一致し(法線方向の速度の寄与が接線方向の
  和で消える)、方式 11 の jn は 2 次で減る。30° の結果は法線を置き換えてもほとんど変わらない。
- 30° では、静止壁の方式 6 は悪化する(理由は確かめていない)。法線方向の速度で動かす方式 7 は安定だが、
  誤差の減り方は遅く単調でもない(N = 8 → 64 で L2 6.3 → 1.5 %、流量 5.0 → 1.4 %。両端の値からの
  実効的な次数は L2 0.68、最大誤差 0.55、流量 0.63)。
- 圧力の部分に補正を入れた方式 9、10、11 は、30° ではどれも N = 16 で発散する。試した範囲(方式 2、3、9、
  10、11)では、d < 1/2 のリンクに補正を入れると、mixed でも 30° で発散した。

## 7. 入口が速度の開口、出口が圧力の開口(30°)

実用の組み合わせ。入口は Poiseuille の分布の速度の開口。

````julia
for s in (0, 7)
    convergence(; θ = π / 6, inlet = :velocity, scheme = s, label = "方式 $s")
end
````

````
方式 0
  N =   8  steps =   2800  L2 = 3.073e-02  max = 2.662e-01  flow = -1.167e-02  jn = 0.266
  N =  16  steps =   8600  L2 = 2.401e-02  max = 2.785e-01  flow = -2.434e-03  jn = 0.278
  N =  32  steps =  23200  L2 = 1.970e-02  max = 2.312e-01  flow = -9.622e-04  jn = 0.231
  order (N = 8 → 16): L2 0.36  max -0.07  flow 2.26
  order (N = 16 → 32): L2 0.29  max 0.27  flow 1.34
方式 7
  N =   8  steps =   2800  L2 = 2.570e-02  max = 1.705e-01  flow = -1.163e-02  jn = 0.089
  N =  16  steps =   7800  L2 = 1.261e-02  max = 1.125e-01  flow = -2.510e-03  jn = 0.094
  N =  32  steps =  21000  L2 = 5.557e-03  max = 7.533e-02  flow = -9.654e-04  jn = 0.047
  order (N = 8 → 16): L2 1.03  max 0.60  flow 2.21
  order (N = 16 → 32): L2 1.18  max 0.58  flow 1.38

````

平均密度: 流体節点で平均した ρ と ρexact の差。両端とも速度の開口にした場合と比べる。

````julia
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
````

````
出口が圧力の開口(方式 7)     N = 16: 平均の ρ - ρexact = -2.79e-05(20000 ステップ)、-2.79e-05(40000 ステップ)
出口が速度の開口             N = 16: 平均の ρ - ρexact =  1.50e-02(20000 ステップ)、 3.01e-02(40000 ステップ)

````

両端とも速度の開口にすると平均密度はステップ数に比例してずれ続ける(開口のリンクの質量の出入りが
釣り合わない)。出口を圧力の開口にすると平均密度は一定で、ρexact との差は流路の両端の密度の差
(N = 16 で約 5 × 10⁻³)の 1 % より小さい。

上の収束の試験では、どちらの方式も `steady_state!` で定常に収束した。流量は速度の入口で決まるので、ここでの流量の誤差は圧力の開口の試験にはならない。運動量の誤差は、
方式 0 では減らない(最大 23〜28 %)が、方式 7 では運動量の L2 誤差が1次で減る(最大誤差は 0.6 次程度)。

片側だけ斜めの開口(入口が斜め、出口が軸に垂直)は、この流路の作り方(両端とも流路の軸に垂直な面)では
作れないので試していない。

## 8. 非平衡部分の外挿(リンクごと)

````julia
convergence(; θ = 0.0, shift = 0.0, scheme = 8, label = "方式 8, θ = 0")
convergence(; θ = π / 6, scheme = 8, label = "方式 8, 30°")
````

````
方式 8, θ = 0
  N =   8  steps =   4200  L2 = 2.974e-01  max = 9.502e-01  flow =  2.603e-01  jn = 0.217
  N =  16  diverged
方式 8, 30°
  N =   8  steps =   3000  L2 = 1.259e-01  max = 4.471e-01  flow =  8.845e-02  jn = 0.320
  N =  16  steps =  10600  L2 = 1.442e-01  max = 4.627e-01  flow =  1.191e-01  jn = 0.405
  N =  32  steps =  40000  L2 = 1.637e-01  max = 5.001e-01  flow =  1.410e-01  jn = 0.388
  order (N = 8 → 16): L2 -0.20  max -0.05  flow -0.43
  order (N = 16 → 32): L2 -0.18  max -0.11  flow -0.24

````

θ = 0 で発散し、30° では誤差が増える。

## まとめ

- 今の ABB の誤差は、ABB の閉包がせん断応力を 0 にすることによる。TRT の Λ を選んでも消えない
  (Λ = 1/12 で少し小さい)。
- 文献の衝突後の補正(GVD-a)を足すと閉包は滑らかな解と矛盾しなくなるが、圧力だけでは接線方向の条件が
  決まらず(GVD-b §2.6)、開口の隣で O(U) の誤差が残る。補正を差分で評価する方式 2 は θ = 0 で1次で
  収束したが、30° で発散した。
- 接線方向の速度を 0 とする条件を加える mixed の方式は、θ = 0 では補正と MBB を組み合わせて1次で収束する
  (方式 11)。しかし 30° では、補正を入れると発散し、補正なし(方式 7)では両端が圧力の開口のとき
  0.5〜0.7 次程度にとどまる。入口が速度の開口なら、方式 7 の出口で運動量の L2 誤差は1次で減る。
- 非平衡部分の外挿は使えなかった。

したがって `PressureOpening` は公開しない。出口は、軸に平行な面にして `density_bc`(regularized の開境界)
を使う。続きの候補: (1) 方式 7 + MBB で、補正を d ≥ 1/2 のリンクだけにする、(2) GVD の PMR(k)
(5つの分布)を mixed の圧力の部分に使う。どちらも、斜めの節点で補正がなぜ不安定になるかを先に調べる
必要がある。

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

