```@meta
EditURL = "../scripts/49_inclined_openings.jl"
```

# 49. 斜めの開口と、側面の一部だけの開口(issue #153)

開境界(`velocity_bc`、`density_bc`)は節点ごとの regularized 境界で、節点は平らな層をなし、座標軸方向に
ちょうど1つの普通の流体の隣を持つ必要がある。このため、CAD の開口は軸に平行な平面に限られていた
(`region_nodes`)。ここでは、開口を「節点の層」ではなく「リンクの集合」として扱う方式を調べ、実装した
`VelocityOpening` を検証する。

## 方式

流体領域を書き出した CAD では、開口の面の外側は solid なので、開口の三角形と交わるリンクは壁のリンクと
同じく「流体節点 → solid 節点」になる。各リンクは最初に交わる三角形の領域に属する(`wall_links` と同じ
規則)。SDF の形では、リンクが表面と交わる点の関数で開口を選ぶ。そのリンクごとに:

- 速度の開口: 動く壁の bounce-back を補間 bounce-back(Bouzidi の線形補間)と組み合わせる。
  入ってくる向きを q(流体へ向かう)、逆向きを o、壁までの距離を d、K = I + c_q とすると
  - d < 1/2: `f_q(I) = 2d f*_o(I) + (1 - 2d) f*_o(K) + 6 w_q (c_q · u)`
  - d ≥ 1/2: `f_q(I) = (f*_o(I) + (2d - 1) f*_q(I) + 6 w_q (c_q · u)) / 2d`

  u は交点で与えた速度、密度は基準の 1(動く壁と同じ、issue #83)。
  - **照合済み(二次資料)**: 運動量の項は d < 1/2 でそのまま、d ≥ 1/2 で 2d で割る。符号は流体へ向かう
    向き c_q で `+2 w ρ (c_q · u) / c_s²`。Ginzburg, Verhaeghe & d'Humières, Commun. Comput. Phys. 3, 427
    (2008) の式 (5.2) と表 3(ULI/DLI が BFL)、Dubois, Lallemand & Tekitek (arXiv:1812.04305) の式 (25)、
    Marson et al. (arXiv:2009.04604) の式 (13)、Peng et al. (arXiv:1906.05445) の式 (10)。
    原典の Bouzidi, Firdaouss & Lallemand (2001) と Lallemand & Luo (2003) は読めていない(有料)。
  - **照合済み**: Li et al. (arXiv:2506.00907) §4.1 によると、この流入で実際に入る流量は、入口を
    離散化した節点の数に従う(真の面積ではない)。下の 1 節で流量の誤差を測った。
- 圧力の開口(試行): anti-bounce-back(ABB)。
  `f_q(I) = -f*_o(I) + 2 w_q ρ_w [1 + 9/2 (c_q · u)² - 3/2 u²]` を同じ Bouzidi の補間で一般化したもの。
  - **照合済み**: 補間つきの形は Dubois, Lallemand & Tekitek の式 (26) と同じ(Ginzburg 2008 の PLI、
    Li et al. の式 (44) も同系統)。
  - **照合済み**: Ginzburg (2008) p. 429 は素の ABB を1次と書き、Dubois–Lallemand–Tekitek は ABB が
    「隠れた微分境界条件」を持ち、Poiseuille 流れの出入口の近くで大きな食い違いを生むと書いている。
  - Krüger et al. (2017) の §5.3.4 の式番号は**記憶による、未照合**。

## 候補の比較と選んだ理由

| 方式 | 斜めの面 | 面の一部 | 精度 | 実装 |
|---|---|---|---|---|
| regularized の節点の層(既存) | 不可 | 縁の節点が問題 | 2次 | 既存 |
| 法線方向の外挿(Guo, Zheng & Shi 2002) | 可 | 可 | 2次 | 2節点の stencil、外挿先の選択が要る |
| 動く壁の補間 bounce-back(採用) | 可 | 可(壁と同じ扱い) | 速度 2次(L2) | 壁の補間 bounce-back に項を足すだけ |
| ABB(圧力、試行) | 可 | 可 | 下で見るとおり収束しない | 同上 |
| Ginzburg の PMR / MR1 | 可 | 可 | 3次 | 5つの分布、角の特別扱い |

動く壁の補間 bounce-back は、壁の処理(`qw`)とまったく同じリンクの上で働くので、斜めの開口、面の一部の
開口、縁が壁と接する開口を区別しなくてよい。リンクの分類は `wall_links` の規則を使い回せる。

このスクリプトでは、

1. 斜めに切った入口(scarf cut)をもつ2次元の流路の Poiseuille 流れで、解析解との誤差と収束の次数を見る
   (出口は軸に平行な面の regularized の密度境界)
2. 流路全体を斜めに置き、両端を速度の開口にしたとき、質量がどれだけずれていくか
3. 斜めの流路の Poiseuille 流れを、圧力の開口(ABB)で解く
4. 側面の一部だけが開いた流路(上の壁の一部から流入)と、斜めの枝の分岐で、流入と流出の質量の釣り合い
5. CAD の領域名で開口を与える3次元の例

を確かめる。

````julia
using LatticeBoltzmann
using LatticeBoltzmann: SVector, position, sdf, FLUID
using Printf
````

## 1. 斜めに切った入口の Poiseuille 流れ

流路は 0 < y < 1(幅 W = 1)、x 方向に流れる。入口は x = a + s (y - 1/2) の斜めの面で切る
(s = tan 30°)。壁は節点の中間にない位置に置く(下の壁から最初の流体節点まで 0.2h、上は 0.8h)ので、
補間 bounce-back の d < 1/2 と d ≥ 1/2 の両方の場合が入る。出口(右端の列)は regularized の密度境界、
その外側(周期で左端の列)は solid。十分発達した Poiseuille 流れは入口の切り方によらず厳密解なので、
入口で解析解の速度を与えれば、流路全体で解析解に一致するはずである。

拡散スケーリング(Re = U W / ν を一定、ν を一定にして U ∝ 1/N)で格子を細かくする。

````julia
function scarf_channel(N; slope = tan(π / 6), Re = 5.0, ν = 0.05, T = Float64, L = 3.0, a = 0.6)
    h = 1 / N
    U = Re * ν / N                         # 平均流速(格子単位)
    nx, ny = round(Int, L / h), N + 3
    grid = Grid((nx, ny); origin = (0.0, -1.3h), spacing = h)
    cut = HalfSpace((a, 0.5), (-1.0, slope))
    fluid = HalfSpace((0.0, 0.0), (0.0, -1.0)) ∩ HalfSpace((0.0, 1.0), (0.0, 1.0)) ∩ cut
    shape = !fluid
    solid = solid_mask(shape, grid)
    uexact(y) = 6U * y * (1 - y)
    oncut(x) = abs(sdf(cut, x)) < 1e-9
    inflow = VelocityOpening(x -> (uexact(x[2]), 0.0))
    outlet(i, j) = i == nx && !solid[i, j] ? 1.0 : nothing
    sim = Simulation(D2Q9(), (nx, ny); T, collision = TRT(ν = ν), shape, grid,
                     openings = (oncut => inflow,), density_bc = outlet,
                     velocity = (i, j) -> (uexact(position(grid, (i, j))[2]), 0.0))
    return (; sim, grid, U, uexact, nx, ny, h, solid)
end
````

````
scarf_channel (generic function with 1 method)
````

誤差: 普通の流体節点での速度の相対 L2 誤差と最大誤差(平均流速で割る)。

````julia
function poiseuille_error(c)
    u = velocity(c.sim)
    flags = Array(c.sim.flags)
    num, den, emax = 0.0, 0.0, 0.0
    for I in CartesianIndices(flags)
        flags[I] == FLUID || continue
        y = position(c.grid, I)[2]
        ex, ey = u[I, 1] - c.uexact(y), u[I, 2]
        num += ex^2 + ey^2
        den += c.uexact(y)^2
        emax = max(emax, hypot(ex, ey) / c.U)
    end
    return sqrt(num / den), emax
end

function convergence(; Ns = (8, 16, 32), kwargs...)
    errs = map(Ns) do N
        c = scarf_channel(N; kwargs...)
        r = steady_state!(c.sim; tol = 1e-11, maxsteps = 400_000, check = 200)
        e2, emax = poiseuille_error(c)
        @printf("  N = %3d  steps = %6d  converged = %-5s  L2 = %.3e  max = %.3e\n", N, r.steps,
                r.converged, e2, emax)
        (e2, emax)
    end
    for k in 2:length(Ns)
        @printf("  order (N = %d → %d): L2 %.2f  max %.2f\n", Ns[k-1], Ns[k],
                log(errs[k-1][1] / errs[k][1]) / log(Ns[k] / Ns[k-1]),
                log(errs[k-1][2] / errs[k][2]) / log(Ns[k] / Ns[k-1]))
    end
    return errs
end

println("斜めの入口 (30°):")
scarf = convergence()
````

````
斜めの入口 (30°):
  N =   8  steps =   2800  converged = true   L2 = 2.467e-02  max = 5.270e-02
  N =  16  steps =   8600  converged = true   L2 = 8.060e-03  max = 2.867e-02
  N =  32  steps =  24200  converged = true   L2 = 2.079e-03  max = 1.327e-02
  order (N = 8 → 16): L2 1.61  max 0.88
  order (N = 16 → 32): L2 1.95  max 1.11

````

流量: 出口の列で Σ ρ u_x を求め、与えた流量 U N(格子単位)と比べる。

````julia
function flow_rate_error(N; kwargs...)
    c = scarf_channel(N; kwargs...)
    steady_state!(c.sim; tol = 1e-11, maxsteps = 400_000, check = 200)
    u, ρ = velocity(c.sim), density(c.sim)
    flags = Array(c.sim.flags)
    out = sum(ρ[c.nx, j] * u[c.nx, j, 1] for j in 1:c.ny if flags[c.nx, j] != LatticeBoltzmann.SOLID)
    mid = sum(ρ[c.nx ÷ 2, j] * u[c.nx ÷ 2, j, 1] for j in 1:c.ny if flags[c.nx ÷ 2, j] == FLUID)
    return out / (c.U * N) - 1, mid / (c.U * N) - 1
end
for N in (8, 16, 32)
    eo, em = flow_rate_error(N)
    @printf("  N = %3d  flow rate error: outlet % .3e  middle % .3e\n", N, eo, em)
end
println("軸に平行な入口 (0°):")
straight = convergence(slope = 0.0)
````

````
  N =   8  flow rate error: outlet -3.339e-03  middle -9.218e-03
  N =  16  flow rate error: outlet -2.700e-03  middle -4.259e-03
  N =  32  flow rate error: outlet -6.982e-04  middle -1.098e-03
軸に平行な入口 (0°):
  N =   8  steps =   2800  converged = true   L2 = 2.963e-02  max = 5.127e-02
  N =  16  steps =   8400  converged = true   L2 = 9.822e-03  max = 2.245e-02
  N =  32  steps =  24400  converged = true   L2 = 1.585e-03  max = 1.034e-02
  order (N = 8 → 16): L2 1.59  max 1.19
  order (N = 16 → 32): L2 2.63  max 1.12

````

速度の誤差は L2 で2次(N = 16 → 32 で 1.95)、最大誤差は1次で収束する。最大誤差の場所は、斜めの入口が
下の壁と交わる鋭角の角と、regularized の出口が壁と接する角である。軸に平行な入口(0°)でも最大誤差は
同じく1次で、斜めの開口に特有のものではない。流量の誤差は N = 8 で 0.3〜0.9 %、N = 32 で 0.1 % 以下。

## 2. 流路全体を斜めに置く

流路を θ = 30° 傾ける。まず両端を速度の開口にする。圧力の基準がないので、Bouzidi の補間が質量を厳密には
保存しないぶん、平均密度がずれていく可能性がある。入口と出口に同じ Poiseuille の分布を与えて、流体の
総質量の時間変化を見る。

````julia
sdot(a, b) = sum(a .* b)

function inclined_channel(N; θ = π / 6, Re = 5.0, ν = 0.05, T = Float64, L = 3.0, outlet = :velocity,
                          inlet = :velocity, shift = 0.123)
    h = 1 / N
    U = Re * ν / N
    t = SVector(cos(θ), sin(θ))             # 流路の向き
    n = SVector(-sin(θ), cos(θ))            # 幅の向き
    c0 = SVector(0.0, 0.0)                  # 流路の中心
    fluid = HalfSpace(Tuple(c0 - n / 2), Tuple(-n)) ∩ HalfSpace(Tuple(c0 + n / 2), Tuple(n)) ∩
            HalfSpace(Tuple(c0 - t * L / 2), Tuple(-t)) ∩ HalfSpace(Tuple(c0 + t * L / 2), Tuple(t))
    # 流路を囲む箱(周りに solid の余白)。格子は流路の向きにそろえない
    ext = abs.(t) * L / 2 + abs.(n) / 2 .+ 3h
    nx, ny = ceil.(Int, 2ext / h)
    grid = Grid((nx, ny); origin = Tuple(c0 - ext .+ shift * h), spacing = h)
    η(x) = sdot(x - c0, n) + 0.5            # 壁からの距離(0..1)
    s(x) = sdot(x - c0, t)
    prof(x) = 6U * η(x) * (1 - η(x)) * t
    ends(sign) = x -> abs(s(x) - sign * L / 2) < 1e-9
    # 圧力で駆動するときの密度: Poiseuille の圧力勾配 G = 12 ρ ν U / W² (W = 1、格子単位では W = N)
    G = 12 * ν * U / N^2                    # 格子1つあたりの圧力の差
    ρin = 1 + 3G * L * N / 2
    ρout = 1 - 3G * L * N / 2
    opening(kind, sign) = kind === :velocity ? VelocityOpening(x -> Tuple(prof(x))) :
                          LatticeBoltzmann.PressureOpening(sign < 0 ? ρin : ρout)
    ρexact(x) = 1 - 3G * s(x) / h
    sim = Simulation(D2Q9(), (nx, ny); T, collision = TRT(ν = ν), shape = !fluid, grid,
                     openings = (ends(-1) => opening(inlet, -1), ends(1) => opening(outlet, 1)),
                     velocity = (i, j) -> Tuple(prof(SVector(position(grid, (i, j))...))),
                     density = (i, j) -> inlet === :velocity && outlet === :velocity ? 1.0 :
                                         ρexact(SVector(position(grid, (i, j))...)))
    uexact(x) = prof(x)
    return (; sim, grid, U, uexact, ρexact, h, t)
end

function mass_drift(N; steps = 20_000, every = 4000, kwargs...)
    c = inclined_channel(N; kwargs...)
    fluid = .!issolid(c.sim)
    m0 = sum(density(c.sim)[fluid])
    nf = count(fluid)
    println("  N = $N, fluid nodes = $nf")
    for k in every:every:steps
        step!(c.sim, every)
        m = sum(density(c.sim)[fluid])
        @printf("    step %6d  mean density - 1 = % .3e\n", k, (m - m0) / nf)
    end
    return c
end

println("両端が速度の開口の斜めの流路 (30°):")
drift16 = mass_drift(16)
````

````
両端が速度の開口の斜めの流路 (30°):
  N = 16, fluid nodes = 768
    step   4000  mean density - 1 =  3.005e-03
    step   8000  mean density - 1 =  6.013e-03
    step  12000  mean density - 1 =  9.022e-03
    step  16000  mean density - 1 =  1.203e-02
    step  20000  mean density - 1 =  1.504e-02

````

平均密度は一定の割合でずれ続ける(定常にならない)。速度の開口だけでは圧力の基準がない。
出口を圧力の開口にすると:

````julia
println("入口が速度の開口、出口が圧力の開口:")
drift16p = mass_drift(16; outlet = :pressure)
````

````
入口が速度の開口、出口が圧力の開口:
  N = 16, fluid nodes = 768
    step   4000  mean density - 1 = -1.520e-04
    step   8000  mean density - 1 = -1.520e-04
    step  12000  mean density - 1 = -1.520e-04
    step  16000  mean density - 1 = -1.520e-04
    step  20000  mean density - 1 = -1.520e-04

````

両端が速度の開口だと、平均密度は一定の割合(N = 16 で 1 ステップあたり約 7.5e-7)でずれ続け、定常に
ならない。出口を圧力の開口にすると止まる。したがって速度の開口は、圧力をどこかで与える境界
(`density_bc` など)と組み合わせて使う。

## 3. 斜めの流路の Poiseuille 流れ: 収束の次数

誤差は、開口の節点を含むすべての普通の流体節点での速度の相対 L2 誤差と最大誤差。
(a) 入口が速度の開口、出口が圧力の開口。(b) 両端が圧力の開口(圧力差で駆動)。
(b) では流量は圧力の開口の位置の精度で決まるので、圧力の開口の精度がそのまま見える。

````julia
function inclined_error(c)
    u = velocity(c.sim)
    flags = Array(c.sim.flags)
    num, den, emax = 0.0, 0.0, 0.0
    for I in CartesianIndices(flags)
        flags[I] == FLUID || continue
        x = SVector(position(c.grid, I)...)
        e = SVector(u[I, 1], u[I, 2]) - c.uexact(x)
        num += sdot(e, e)
        den += sdot(c.uexact(x), c.uexact(x))
        emax = max(emax, sqrt(sdot(e, e)) / c.U)
    end
    return sqrt(num / den), emax
end

function inclined_convergence(; Ns = (8, 16, 32), kwargs...)
    errs = map(Ns) do N
        c = inclined_channel(N; kwargs...)
        r = steady_state!(c.sim; tol = 1e-11, maxsteps = 400_000, check = 200)
        e2, emax = inclined_error(c)
        @printf("  N = %3d  steps = %6d  converged = %-5s  L2 = %.3e  max = %.3e\n", N, r.steps,
                r.converged, e2, emax)
        (e2, emax)
    end
    for k in 2:length(Ns)
        @printf("  order (N = %d → %d): L2 %.2f  max %.2f\n", Ns[k-1], Ns[k],
                log(errs[k-1][1] / errs[k][1]) / log(Ns[k] / Ns[k-1]),
                log(errs[k-1][2] / errs[k][2]) / log(Ns[k] / Ns[k-1]))
    end
    return errs
end

println("斜めの流路 (30°)、速度の入口 + 圧力の出口:")
incl_vp = inclined_convergence(outlet = :pressure)
println("斜めの流路 (30°)、圧力の入口 + 圧力の出口:")
incl_pp = inclined_convergence(inlet = :pressure, outlet = :pressure)
````

````
斜めの流路 (30°)、速度の入口 + 圧力の出口:
  N =   8  steps =   2800  converged = true   L2 = 3.172e-02  max = 2.700e-01
  N =  16  steps =   8600  converged = true   L2 = 2.422e-02  max = 2.792e-01
  N =  32  steps =  23200  converged = true   L2 = 1.976e-02  max = 2.314e-01
  order (N = 8 → 16): L2 0.39  max -0.05
  order (N = 16 → 32): L2 0.29  max 0.27
斜めの流路 (30°)、圧力の入口 + 圧力の出口:
  N =   8  steps =   2800  converged = true   L2 = 9.019e-02  max = 3.098e-01
  N =  16  steps =   9400  converged = true   L2 = 9.386e-02  max = 4.014e-01
  N =  32  steps =  34000  converged = true   L2 = 9.067e-02  max = 3.695e-01
  order (N = 8 → 16): L2 -0.06  max -0.37
  order (N = 16 → 32): L2 0.05  max 0.12

````

圧力の開口(ABB)を使うと、誤差は格子を細かくしても減らない(速度の入口 + 圧力の出口で L2 2〜3 %、
最大 25 % ほどが出口の近くに残る。両端が圧力だと流量が約 9 % 多い)。補間のせいかを切り分けるため、
流路を格子にそろえ(θ = 0)、開口を節点の中間(d = 1/2、補間なしの ABB)に置いても:

````julia
println("θ = 0、開口が節点の中間 (d = 1/2)、圧力の入口 + 圧力の出口:")
halfway_pp = inclined_convergence(; θ = 0.0, shift = 0.0, inlet = :pressure, outlet = :pressure)
````

````
θ = 0、開口が節点の中間 (d = 1/2)、圧力の入口 + 圧力の出口:
  N =   8  steps =   2600  converged = true   L2 = 6.640e-02  max = 2.350e-01
  N =  16  steps =   8600  converged = true   L2 = 5.328e-02  max = 2.691e-01
  N =  32  steps =  30200  converged = true   L2 = 4.720e-02  max = 2.959e-01
  order (N = 8 → 16): L2 0.32  max -0.20
  order (N = 16 → 32): L2 0.18  max -0.14

````

誤差は 5 % ほどで、やはり減らない。原因は補間ではなく、素の ABB の性質(斜めのリンクで偶数次の非平衡部分、
つまりせん断応力を逆向きにしてしまう)で、文献の指摘(Ginzburg 2008、Dubois–Lallemand–Tekitek)と
一致する。拡散スケーリングでは、この応力の誤差と駆動の圧力差の比が N によらない。文献の対策は、
Ginzburg (2008) §6 の PLI / PMR と衝突後の補正、Dubois–Lallemand–Tekitek の「斜めのリンクは
bounce-back、法線のリンクだけ ABB」(斜めの面には素直に一般化できない)。また、法線方向の外挿の変形
(`f_q(I) = f*_q(I) + (w_q/d)(ρ_w - ρ_I)(1 + …)`)も試したが、θ = 0 で誤差が N とともに増え、30° では
発散した。圧力の開口は今回は公開せず(`LatticeBoltzmann.PressureOpening` として実験的に残す)、
続きの課題とする。完全に斜めの管(両端とも斜め)は、圧力の開口ができるまで定常の検証ができない。

## 4. 側面の一部だけが開いた流路と、斜めの枝の分岐: 質量の釣り合い

(a) 流路(0 < y < 1、左端は壁)の上の壁の一部 0.8 < x < 1.3 から、放物線の分布で流入する。開口の縁は
壁と接する。出口(右端)は regularized の密度境界。
(b) 流路に、45° に傾いた幅 0.5 の枝をつなぎ、枝の端(斜めの面)から流入する。主流路の左端も速度の開口。

定常に収束したあと、出口の流量 Σ ρ u_x と、与えた流入量(速度の分布の積分)を比べる。

````julia
function side_hole(N; Re = 5.0, ν = 0.05, T = Float64, L = 3.0)
    h = 1 / N
    U = Re * ν / N                          # 開口の平均流速
    nx, ny = round(Int, L / h), N + 3
    grid = Grid((nx, ny); origin = (0.0, -1.3h), spacing = h)
    fluid = HalfSpace((0.0, 0.0), (0.0, -1.0)) ∩ HalfSpace((0.0, 1.0), (0.0, 1.0)) ∩
            HalfSpace((0.2, 0.0), (-1.0, 0.0))
    a, b = 0.8, 1.3
    hole(x) = abs(x[2] - 1) < 1e-9 && a < x[1] < b
    ξ(x) = (x[1] - a) / (b - a)
    inflow = VelocityOpening(x -> (0.0, -6U * ξ(x) * (1 - ξ(x))))
    solid = solid_mask(!fluid, grid)
    sim = Simulation(D2Q9(), (nx, ny); T, collision = TRT(ν = ν), shape = !fluid, grid,
                     openings = (hole => inflow,),
                     density_bc = (i, j) -> i == nx && !solid[i, j] ? 1.0 : nothing)
    return (; sim, nx, ny, inflow = U * (b - a) / h)
end

function branch(N; Re = 5.0, ν = 0.05, T = Float64, L = 3.0, θ = π / 4)
    h = 1 / N
    U = Re * ν / N
    t = SVector(-cos(θ), sin(θ))            # 枝の向き(合流点から外へ)
    n = SVector(sin(θ), cos(θ))
    p0 = SVector(1.5, 0.5)                  # 枝の軸が主流路の中心線と交わる点
    Lb, Wb = 1.0, 0.5
    main = HalfSpace((0.0, 0.0), (0.0, -1.0)) ∩ HalfSpace((0.0, 1.0), (0.0, 1.0)) ∩
           HalfSpace((0.3, 0.0), (-1.0, 0.0))
    arm = HalfSpace(Tuple(p0 - n * Wb / 2), Tuple(-n)) ∩ HalfSpace(Tuple(p0 + n * Wb / 2), Tuple(n)) ∩
          HalfSpace(Tuple(p0 + t * Lb), Tuple(t)) ∩ HalfSpace(Tuple(p0), Tuple(-t))
    fluid = main ∪ arm
    top = maximum(Tuple(p0 + t * Lb + abs.(n) * Wb / 2))
    nx, ny = round(Int, L / h), ceil(Int, (top + 0.3) / h) + 2
    grid = Grid((nx, ny); origin = (0.0, -1.3h), spacing = h)
    η(x) = sdot(x - p0, n) / Wb + 0.5
    armend(x) = abs(sdot(x - p0, t) - Lb) < 1e-9
    mainend(x) = abs(x[1] - 0.3) < 1e-9
    solid = solid_mask(!fluid, grid)
    sim = Simulation(D2Q9(), (nx, ny); T, collision = TRT(ν = ν), shape = !fluid, grid,
                     openings = (armend => VelocityOpening(x -> Tuple(-6U * η(x) * (1 - η(x)) * t)),
                                 mainend => VelocityOpening(x -> (6U * x[2] * (1 - x[2]), 0.0))),
                     density_bc = (i, j) -> i == nx && !solid[i, j] ? 1.0 : nothing)
    return (; sim, nx, ny, inflow = U * Wb / h + U / h)
end

function mass_balance(make, N)
    c = make(N)
    r = steady_state!(c.sim; tol = 1e-11, maxsteps = 400_000, check = 200)
    u, ρ = velocity(c.sim), density(c.sim)
    flags = Array(c.sim.flags)
    out = sum(ρ[c.nx, j] * u[c.nx, j, 1] for j in 1:c.ny if flags[c.nx, j] != LatticeBoltzmann.SOLID)
    @printf("  N = %3d  steps = %6d  converged = %-5s  outflow / inflow - 1 = % .3e\n", N, r.steps, r.converged,
            out / c.inflow - 1)
    return out / c.inflow - 1
end

println("側面の一部の開口:")
hole_balance = [mass_balance(side_hole, N) for N in (8, 16, 32)]
println("斜めの枝の分岐:")
branch_balance = [mass_balance(branch, N) for N in (8, 16, 32)]
````

````
側面の一部の開口:
  N =   8  steps =   3600  converged = true   outflow / inflow - 1 = -2.420e-02
  N =  16  steps =  10800  converged = true   outflow / inflow - 1 =  1.843e-03
  N =  32  steps =  32000  converged = true   outflow / inflow - 1 = -1.597e-03
斜めの枝の分岐:
  N =   8  steps =   3000  converged = true   outflow / inflow - 1 =  3.770e-03
  N =  16  steps =   9200  converged = true   outflow / inflow - 1 = -7.104e-03
  N =  32  steps =  29200  converged = true   outflow / inflow - 1 = -9.874e-04

````

流出と流入の差は N = 32 で 0.1〜0.2 %。どちらも `steady_state!` で定常に収束する。開口の縁が壁と接する
ことは問題にならない。

## 5. CAD の領域名で開口を与える(3次元)

`python/examples/inclined_openings.py` で書き出した2つの形を読む。

- `scarf_pipe`: x 方向の円管(半径 0.5)。入口は断面に対して 30° 傾いた平面、出口は x = 4 の面。
  入口の名前 "inlet" に Poiseuille の分布の速度の開口を与え、出口は `region_nodes` の密度境界。
- `branch_duct`: 正方形のダクトの上面に、45° に傾いた円管の枝(半径 0.25)がつながる。ダクトの入口
  "inlet" と枝の端 "branch"(斜めの円)の両方から一様な速度で流入し、出口は密度境界。

````julia
datadir(name) = joinpath(@__DIR__, "..", "test", "data", name)

function scarf_pipe(h; U = 0.02, ν = 0.05, T = Float64)
    geom = read_geometry(datadir("scarf_pipe"))
    grid = Grid(geom; spacing = h)
    R = 0.5
    outlet = region_nodes(geom, grid, "outlet")
    prof(x) = (2U * max(0.0, 1 - (x[2]^2 + x[3]^2) / R^2), 0.0, 0.0)
    sim = Simulation(D3Q19(), size(grid); T, collision = TRT(ν = ν), shape = geom, grid,
                     openings = ("inlet" => VelocityOpening(prof),),
                     density_bc = (I...) -> outlet[I...] ? 1.0 : nothing,
                     velocity = (I...) -> prof(position(grid, I)))
    return (; sim, grid, geom, U, R, prof, h)
end

function pipe_check(h)
    c = scarf_pipe(h)
    r = steady_state!(c.sim; tol = 1e-9, maxsteps = 100_000, check = 100)
    u = velocity(c.sim)
    flags = Array(c.sim.flags)
    # 中央の断面 (x ≈ 2) の流量と、断面の中の速度の誤差
    i = findmin(i -> abs(position(c.grid, (i, 1, 1))[1] - 2), 1:size(flags, 1))[2]
    q, num, den = 0.0, 0.0, 0.0
    for j in axes(flags, 2), k in axes(flags, 3)
        flags[i, j, k] == FLUID || continue
        x = position(c.grid, (i, j, k))
        q += u[i, j, k, 1]
        e = u[i, j, k, 1] - c.prof(x)[1]
        num += e^2
        den += c.prof(x)[1]^2
    end
    qexact = c.U * π * c.R^2 / h^2
    @printf("  h = %.4f  steps = %6d  converged = %-5s  flow rate error % .3e  L2 (x = 2) %.3e\n", h, r.steps,
            r.converged, q / qexact - 1, sqrt(num / den))
end

println("斜めに切った入口の円管 (3D):")
for h in (0.1, 0.05)
    pipe_check(h)
end

function branch_duct(h; U = 0.02, ν = 0.05, T = Float64)
    geom = read_geometry(datadir("branch_duct"))
    grid = Grid(geom; spacing = h)
    outlet = region_nodes(geom, grid, "outlet")
    a = (-cos(π / 4), 0.0, sin(π / 4))       # 枝の向き(外へ)
    sim = Simulation(D3Q19(), size(grid); T, collision = TRT(ν = ν), shape = geom, grid,
                     openings = ("inlet" => VelocityOpening((U, 0.0, 0.0)),
                                 "branch" => VelocityOpening(.-U .* a)),
                     density_bc = (I...) -> outlet[I...] ? 1.0 : nothing)
    inflow = U * (1.0 + π * 0.25^2) / h^2
    return (; sim, outlet, inflow)
end

function branch_check(h)
    c = branch_duct(h)
    r = steady_state!(c.sim; tol = 1e-9, maxsteps = 100_000, check = 100)
    u, ρ = velocity(c.sim), density(c.sim)
    out = sum(ρ[I] * u[I, 1] for I in CartesianIndices(c.outlet) if c.outlet[I])
    @printf("  h = %.4f  steps = %6d  converged = %-5s  outflow / inflow - 1 = % .3e\n", h, r.steps,
            r.converged, out / c.inflow - 1)
end

println("斜めの枝をもつダクト (3D):")
for h in (0.1, 0.05)
    branch_check(h)
end
````

````
斜めに切った入口の円管 (3D):
  h = 0.1000  steps =   2300  converged = true   flow rate error -3.997e-02  L2 (x = 2) 4.003e-02
  h = 0.0500  steps =   6500  converged = true   flow rate error -1.558e-02  L2 (x = 2) 1.463e-02
斜めの枝をもつダクト (3D):
  h = 0.1000  steps =   2600  converged = true   outflow / inflow - 1 = -5.485e-02
  h = 0.0500  steps =   7200  converged = true   outflow / inflow - 1 = -2.720e-02

````

3次元でも流量の誤差は格子とともに減る(h = 0.1 → 0.05 で円管 -4.0 % → -1.6 %、ダクト -5.5 % → -2.7 %)。
h = 0.1 では枝の半径が 2.5 節点しかなく、円管の側面のメッシュも粗い(体積が CAD より 0.25 % 小さい)。

## まとめ

- 速度の開口はリンクの集合として、斜めの面、面の一部、縁が壁に接する開口を同じ扱いで処理できる。
  Poiseuille 流れで速度は L2 で2次、最大値で1次(角)。流量は数節点の幅で 1 % 以内。
- 速度の開口だけでは圧力の基準がなく、平均密度がずれる。出口には `density_bc` を使う。
- 圧力の開口(ABB)は精度が足りず、公開しない。続きの課題: Ginzburg の PLI / PMR、または別の方式。

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

