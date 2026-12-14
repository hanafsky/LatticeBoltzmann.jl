```@meta
EditURL = "../scripts/51_time_dependent_open_bc.jl"
```

# 51. 時間で変わる開境界: Womersley 流れでの検証(issue #152)

開境界(`velocity_bc`、`density_bc`)の値を、構築したあとステップの合間に差し替える関数を入れた。

- `set_velocity_bc!(sim, f; scale = 1)`、`set_density_bc!(sim, f; scale = 1)`: `f` は構築時と同じ
  「節点の番号を受け取り、境界の節点では値、それ以外では `nothing` を返す関数」。その値が「基準の値」
  になり、境界には `scale` 倍が入る(密度は 1 からのずれ、つまり圧力を `scale` 倍する)。
- `set_velocity_bc!(sim; scale)`、`set_density_bc!(sim; scale)`: 基準の値の `scale` 倍にするだけ。
  関数を呼ばず、ホストからの転送もない(GPU では境界の節点だけを書く小さな kernel が1回)。脈動流入
  (分布 × sin(ωt))や立ち上げのランプを毎ステップ与える用途。
- `set_openings!(sim; scale)`: 速度の開口(`VelocityOpening`)の速度を一様に `scale` 倍する。倍率は
  kernel に値で渡すので、デバイスの上の仕事も転送もない。

境界の節点の集合は構築時に決まり、変えられない。関数が境界でない節点で値を返したり、境界の節点で
`nothing` を返したりすると `ArgumentError`(何も書き換えない)。

**結果の要約**:

- 圧力で駆動する Womersley 流れ(`set_density_bc!(sim; scale = cos(ωt))`、α = 4)は解析解と2次で
  一致した(半幅 8、16、32、64 節点で相対 L2 誤差 3.2e-3、6.5e-4、1.5e-4、3.7e-5)。
- 時刻 `n → n + 1` のステップの前に与える値は、時刻 `n + 1` の値が正しい(`n + 1/2`、`n` の値では
  誤差が 9.1e-4、1.4e-3 に増える。半幅 16 節点)。
- 入口に Womersley の速度分布を毎ステップの関数で与えると、流路の中の圧力勾配が解析解と 1.2e-4
  (半幅 32 節点)で一致した。
- GPU(Apple M2、D3Q19 の 192×48×48)では、毎ステップの `scale` は1ステップ 1.6 ms に約 0.02 ms を
  足すだけ。

## 案 (a) と案 (b) の比較

| | (a) ステップの合間に値を差し替える(今回) | (b) 時刻つきの関数 `(I..., t)` を kernel で評価 |
|---|---|---|
| 実装 | 境界の値は既に `sim.u`・`sim.ρ` の境界の節点に入っていて、kernel はそこを読む。書き込むだけで、ステップの kernel は変えない | 関数を kernel の型引数にする。境界の種類ごと・関数ごとに kernel を作り直す(コンパイル)。GPU で動く関数(isbits のクロージャ)に限られる |
| GPU の負担 | `scale` の経路は境界の節点だけの小さな kernel(転送なし)。関数の経路はホストで評価して境界の値だけを1回 copy | 毎ステップ境界の節点で関数を評価(転送なし) |
| 表せるもの | 任意の関数(ホストで評価)。分布の形が変わらないものは `scale` で安く | GPU で評価できる関数だけ |
| 他の機能との関係 | 随伴や分散でも「その時の値」として素直に扱える | 随伴では時刻つきの関数の微分が要る |

WaterLily の `uBC(i, x, t)` は (b)、OpenLB の `SinusStartScale` は (a) の `scale` に近い(どちらも
記憶による、未照合)。(a) で、分布の形が時間で変わる場合(下の Womersley の速度入口のように)も
毎ステップの関数で書ける。GPU で毎ステップ関数を呼ぶと、ホストでの評価(構築時と同じく全節点)と
境界の値の copy が毎ステップ入る。それが重くなる大きな3次元の問題で、分布の形が時間で変わるものが
要るときに (b) を考える。

## 時刻の約束

開境界の節点は、ステップの中で引き込んだ分布から、与えた値を使って新しい時刻の状態として作り直される
(regularized の境界)。したがって時刻 `n` から `n + 1` へのステップの前には、**時刻 `n + 1` の値**を
与えるのが筋のはず。動く壁(`set_wall_velocity!`)は流れ(streaming)の途中の bounce-back で働くので
中点 `n + 1/2` を与える約束で、これとは違う。下で `n + 1`、`n + 1/2`、`n` を比べて確かめる。

## 検証の問題の選び方

外力で駆動する周期境界の Womersley 流れは `set_force!` でも作れるので、ここでは開境界の時間変化だけで
駆動する。

1. **圧力で駆動(主)**: 流路の両端を密度境界にして、圧力差を `cos(ωt)` で振る
   (`set_density_bc!(sim; scale = cos(ω t))`)。解析解は、振動する圧力勾配に対する流路の Womersley
   の解そのもので、答えをどこにも与えていない。
2. **速度の入口(副)**: 入口に Womersley の速度分布を毎ステップの関数で与え
   (`set_velocity_bc!(sim, f)`、分布の形が時刻で変わるので `scale` では書けない)、出口は一定の密度。
   速度は入口で答えを与えているので、ここでは流路の中の**圧力勾配**が解析解の `G cos(ωt)` に
   なるかを見る。

流路(2次元、幅 `H = 2h`、`y` の中心からの距離 `η`)で、`-∂p/∂x / ρ = G cos(ωt)` のとき

```math
u(η, t) = \mathrm{Re}\left[\frac{G}{iω}\left(1 - \frac{\cosh(kη)}{\cosh(kh)}\right) e^{iωt}\right],
\qquad k = \sqrt{iω/ν}
```

(非圧縮の Navier–Stokes 方程式 `∂u/∂t = G cos(ωt) + ν ∂²u/∂y²` を、壁で `u = 0` として解いたもの。
自分で導いた式で、文献の式とは照合していない。`ω → 0` で Poiseuille 流れ `G (h² - η²) / (2ν)` に
なることは下で確かめる)。Womersley 数は `α = h √(ω/ν)`。

````julia
using LatticeBoltzmann
using Printf

function womersley(η, t; G, ω, ν, h)
    k = sqrt(im * ω / ν)
    return real(G / (im * ω) * (1 - cosh(k * η) / cosh(k * h)) * exp(im * ω * t))
end

# ω → 0 で Poiseuille 流れになること(t = 0、cos(ωt) ≈ 1)
let G = 1e-6, ν = 0.1, h = 10.0, ω = 1e-7
    @printf "Poiseuille との相対差: %.2e\n" abs(womersley(3.0, 0.0; G, ω, ν, h) / (G * (h^2 - 9) / (2ν)) - 1)
end
````

````
Poiseuille との相対差: 1.66e-09

````

## 1. 圧力で駆動する Womersley 流れ

流路の両端の列(`i = 1`、`i = nx`)を密度境界にする。壁は `j = 1`、`j = ny` の solid で、壁の位置は
節点の中間(`y = 3/2`、`ny - 1/2`)、`h = (ny - 2)/2`。密度境界は節点の上にあるので、圧力勾配は
`Δp / (nx - 1)`、`Δp = Δρ / 3`。基準の密度を入口 `1 + Δρ/2`、出口 `1 - Δρ/2` にして、
`scale = cos(ωt)` で振る。

拡散スケーリングで細かくする: `ν` と `α` を一定にし、`ω = α² ν / h²`、速度の大きさ `U ∝ 1/h`、
流路の長さ `L = nx - 1 = h`。圧縮性の誤差の目安 `ωL/c_s` は `1/h` で、Mach 数も `1/h` で小さくなる。
`ν = 0.02`、`α = 4` で、`h = 8` のとき `ωL/c_s ≈ 0.07`、1周期は約 1260 ステップ。

初期値は解析解(t = 0)にし、最初の数周期を捨ててから、1周期の間の毎ステップの誤差を測る。
誤差は、両端を除く全部の流体節点での相対 L2 誤差
`√(Σ (u - u_ex)² / Σ u_ex²)`(1周期の全ステップで和をとる)。

````julia
function pressure_womersley(h; α = 4.0, ν = 0.02, U0 = 0.01, shift = 1.0, skip = 5, T = Float64,
                            streaming = TwoGrid())
    ny, nx = 2h + 2, h + 1
    ω = α^2 * ν / h^2
    U = U0 * 8 / h                     # 速度の目安(プラグ流の振幅 G/ω)
    G = U * ω
    Δρ = 3G * (nx - 1)
    yc = (ny + 1) / 2
    wall(i, j) = j == 1 || j == ny
    uex(j, t) = womersley(j - yc, t; G, ω, ν, h)
    ρex(i, t) = 1 + Δρ * ((nx + 1) / 2 - i) / (nx - 1) * cos(ω * t)
    dbc(i, j) = wall(i, j) ? nothing : i == 1 ? 1 + Δρ / 2 : i == nx ? 1 - Δρ / 2 : nothing
    sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = ν), solid = wall, density_bc = dbc, T,
                     streaming, velocity = (i, j) -> (uex(j, 0), 0.0), density = (i, j) -> ρex(i, 0))
    P = round(Int, 2π / ω)
    for n in 0:skip*P-1
        set_density_bc!(sim; scale = cos(ω * (n + shift)))
        step!(sim)
    end
    num, den, umax = 0.0, 0.0, 0.0
    for n in skip*P:(skip+1)*P-1
        set_density_bc!(sim; scale = cos(ω * (n + shift)))
        step!(sim)
        u = velocity(sim)
        for i in 2:nx-1, j in 2:ny-1
            e = uex(j, n + 1)
            num += (u[i, j, 1] - e)^2
            den += e^2
            umax = max(umax, abs(e))
        end
    end
    return (; h, ω, P, err = sqrt(num / den), umax, kL = ω * (nx - 1) * sqrt(3))
end
````

````
pressure_womersley (generic function with 1 method)
````

### 時刻の約束: `n + 1`、`n + 1/2`、`n`

````julia
for shift in (1.0, 0.5, 0.0)
    r = pressure_womersley(16; shift)
    @printf "h = 16, scale = cos(ω (n + %.1f)): 相対 L2 誤差 %.3e\n" shift r.err
end
````

````
h = 16, scale = cos(ω (n + 1.0)): 相対 L2 誤差 6.511e-04
h = 16, scale = cos(ω (n + 0.5)): 相対 L2 誤差 9.142e-04
h = 16, scale = cos(ω (n + 0.0)): 相対 L2 誤差 1.424e-03

````

### 収束

````julia
results = map(h -> pressure_womersley(h), (8, 16, 32, 64))
for (k, r) in enumerate(results)
    order = k == 1 ? NaN : log2(results[k-1].err / r.err)
    @printf "h = %2d  1周期 %6d ステップ  ωL/c_s = %.3f  max|u| = %.2e  相対 L2 誤差 %.3e  次数 %.2f\n" r.h r.P r.kL r.umax r.err order
end
````

````
h =  8  1周期   1257 ステップ  ωL/c_s = 0.069  max|u| = 1.11e-02  相対 L2 誤差 3.199e-03  次数 NaN
h = 16  1周期   5027 ステップ  ωL/c_s = 0.035  max|u| = 5.56e-03  相対 L2 誤差 6.511e-04  次数 2.30
h = 32  1周期  20106 ステップ  ωL/c_s = 0.017  max|u| = 2.78e-03  相対 L2 誤差 1.513e-04  次数 2.11
h = 64  1周期  80425 ステップ  ωL/c_s = 0.009  max|u| = 1.39e-03  相対 L2 誤差 3.713e-05  次数 2.03

````

## 2. 速度の入口(分布の形が時刻で変わる)と圧力勾配

入口(`i = 1`)に Womersley の速度分布を、時刻 `n + shift` の値で毎ステップの関数として与える。
出口(`i = nx`)は密度 1。流路の中の圧力勾配を、内部の節点の中心差分 `(ρ[i+1] - ρ[i-1]) / 6` の平均
から求め、解析解の `-∂p/∂x = G cos(ωt)` と比べる(1周期の相対 L2 誤差)。速度の誤差も同じように測る。

````julia
function velocity_womersley(h; α = 4.0, ν = 0.02, U0 = 0.01, shift = 1.0, skip = 5, T = Float64)
    ny, nx = 2h + 2, h + 1
    ω = α^2 * ν / h^2
    U = U0 * 8 / h
    G = U * ω
    yc = (ny + 1) / 2
    wall(i, j) = j == 1 || j == ny
    uex(j, t) = womersley(j - yc, t; G, ω, ν, h)
    inflow(t) = (i, j) -> i == 1 && !wall(i, j) ? (uex(j, t), 0.0) : nothing
    sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = ν), solid = wall, T,
                     velocity_bc = inflow(0), density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing,
                     velocity = (i, j) -> (uex(j, 0), 0.0), density = (i, j) -> 1 + 3G * (nx - i))
    P = round(Int, 2π / ω)
    for n in 0:skip*P-1
        set_velocity_bc!(sim, inflow(n + shift))
        step!(sim)
    end
    nu, du, ng, dg = 0.0, 0.0, 0.0, 0.0
    for n in skip*P:(skip+1)*P-1
        set_velocity_bc!(sim, inflow(n + shift))
        step!(sim)
        u, ρ = velocity(sim), density(sim)
        for i in 2:nx-1, j in 2:ny-1
            e = uex(j, n + 1)
            nu += (u[i, j, 1] - e)^2
            du += e^2
        end
        g = sum(-(ρ[i+1, j] - ρ[i-1, j]) / 6 for i in 3:nx-2, j in 2:ny-1) / ((nx - 4) * (ny - 2))
        ge = G * cos(ω * (n + 1))
        ng += (g - ge)^2
        dg += ge^2
    end
    return (; h, P, uerr = sqrt(nu / du), gerr = sqrt(ng / dg))
end

for shift in (1.0, 0.5)
    r = velocity_womersley(16; shift)
    @printf "h = 16, 入口の速度を時刻 n + %.1f で与える: 速度 %.3e  圧力勾配 %.3e\n" shift r.uerr r.gerr
end

vresults = map(h -> velocity_womersley(h), (8, 16, 32))
for (k, r) in enumerate(vresults)
    ou = k == 1 ? NaN : log2(vresults[k-1].uerr / r.uerr)
    og = k == 1 ? NaN : log2(vresults[k-1].gerr / r.gerr)
    @printf "h = %2d  速度 %.3e (次数 %.2f)  圧力勾配 %.3e (次数 %.2f)\n" r.h r.uerr ou r.gerr og
end
````

````
h = 16, 入口の速度を時刻 n + 1.0 で与える: 速度 5.980e-04  圧力勾配 4.236e-04
h = 16, 入口の速度を時刻 n + 0.5 で与える: 速度 8.686e-04  圧力勾配 7.743e-04
h =  8  速度 2.867e-03 (次数 NaN)  圧力勾配 1.574e-03 (次数 NaN)
h = 16  速度 5.980e-04 (次数 2.26)  圧力勾配 4.236e-04 (次数 1.89)
h = 32  速度 1.395e-04 (次数 2.10)  圧力勾配 1.193e-04 (次数 1.83)

````

## 3. 立ち上げのランプ

静止した流体に速度の入口をいきなり与えると、入口に圧力の波(水撃、`δρ ≈ U / c_s` の程度)が立ち、
流路を往復する。`scale` を `(1 - cos(π t / T_r)) / 2` で 0 から 1 へ滑らかに上げると、波は小さくなる。
ただし流路の流体全体を加速するための圧力(非圧縮でも要る)は残る。その目安は、入口の速度の時間微分の
最大 `π U / (2 T_r)` から `δρ ≈ 3 L π U / (2 T_r)`(流路の長さ `L`、粘性のぶんは入れていない)。
入口の列の平均の密度の、1からのずれの最大値で比べる。片道の音波の時間は `nx / c_s` ≈ 350 ステップで、
これより十分長い `T_r` で波が消える。

静止から始めるには、構築時の入口の速度を 0 にしておく(時刻 0 の分布は構築時の値で作られ、
`set_velocity_bc!` は与える値を変えるだけで、今の時刻の分布は変えない)。そのあと分布の形を
`set_velocity_bc!(sim, inflow; scale = 0)` で基準にする。比較のため、構築時に `inflow` を与えたまま
`scale` を 0 から上げた場合(時刻 0 の入口の分布だけが定格の流速のもの)も載せる。

````julia
function ramp_channel(Tr; from_rest = true, nx = 200, ny = 42, U = 0.05, ν = 0.02, nsteps = 6000)
    wall(i, j) = j == 1 || j == ny
    inflow(i, j) = i == 1 && !wall(i, j) ? (6U * (j - 1.5) * (ny - 0.5 - j) / (ny - 2)^2, 0.0) : nothing
    rest(i, j) = inflow(i, j) === nothing ? nothing : (0.0, 0.0)
    sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = ν), solid = wall,
                     velocity_bc = from_rest && Tr > 0 ? rest : inflow,
                     density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing, T = Float64,
                     sponge = sponge_layer(nx, 30, 4))
    set_velocity_bc!(sim, inflow; scale = 0)
    peak, ρin = 0.0, 1.0
    for n in 0:nsteps-1
        t = n + 1
        set_velocity_bc!(sim; scale = Tr == 0 || t >= Tr ? 1.0 : (1 - cos(π * t / Tr)) / 2)
        step!(sim)
        ρin = sum(density(sim)[1, 2:ny-1]) / (ny - 2)
        peak = max(peak, abs(ρin - 1))
    end
    return peak, ρin - 1
end

for Tr in (0, 500, 2000, 4000)
    peak, last = ramp_channel(Tr)
    @printf "T_r = %4d: 入口の |ρ - 1| の最大 %.2e(加速の目安 %.1e)、6000 ステップ後 %.2e\n" Tr peak (Tr == 0 ? Inf : 3 * 199 * π * 0.05 / (2Tr)) last
end
for Tr in (2000, 4000)
    peak, _ = ramp_channel(Tr; from_rest = false)
    @printf "T_r = %4d、構築時に inflow を与えたまま: 入口の |ρ - 1| の最大 %.2e\n" Tr peak
end
````

````
T_r =    0: 入口の |ρ - 1| の最大 1.01e-01(加速の目安 Inf)、6000 ステップ後 1.99e-02
T_r =  500: 入口の |ρ - 1| の最大 9.81e-02(加速の目安 9.4e-02)、6000 ステップ後 -1.36e-03
T_r = 2000: 入口の |ρ - 1| の最大 4.08e-02(加速の目安 2.3e-02)、6000 ステップ後 7.27e-03
T_r = 4000: 入口の |ρ - 1| の最大 1.81e-02(加速の目安 1.2e-02)、6000 ステップ後 4.06e-03
T_r = 2000、構築時に inflow を与えたまま: 入口の |ρ - 1| の最大 4.08e-02
T_r = 4000、構築時に inflow を与えたまま: 入口の |ρ - 1| の最大 3.13e-02

````

ランプを長くするほど入口の圧力の最大は加速の目安に近づく(`T_r = 4000` で 1.8e-2、目安 1.2e-2 に粘性の
ぶんが加わる)。`T_r = 500` は片道の音波の時間(約 350 ステップ)と同じ程度で、急な立ち上げとほぼ
変わらない。静止から始める構築(入口の速度 0)が効くのは、ランプが長く、加速の圧力が小さい場合:
`T_r = 4000` では、構築時に `inflow` を与えたままだと時刻 0 の入口の分布が流れ込み、最大が 3.1e-2 に
なる(`T_r = 2000` では加速の圧力のほうが大きく、どちらも 4.1e-2)。

## 4. GPU(Metal)での1ステップあたりの手間

`scale` の経路が毎ステップ呼んでも遅くならないことを確かめる。3次元の流路(D3Q19、Float32、Apple M2
の GPU)で、次の4つの1ステップあたりの時間を測る。

- `step!(sim, n)` でまとめて進める(ステップの間にホストとの同期がない)
- `step!(sim)` を1ステップずつ呼ぶ(毎ステップ同期する。値を差し替える使い方の基準)
- 毎ステップ `set_velocity_bc!(sim; scale)` のあと `step!(sim)`
- 毎ステップ関数で `set_velocity_bc!(sim, f)` のあと `step!(sim)`(参考。ホストで全節点を評価する)

`scale` の経路は kernel を1つ足すだけで、その完了を待たない(次の kernel は同じキューで後に走る)。
最初に書いた版は `scale` のあとにも同期していて、1ステップあたり約 0.2 ms 増えていた。

````julia
using Metal

function gpu_timing(; n = 96, nsteps = 200, reps = 5)
    dims = (2n, n ÷ 2, n ÷ 2)
    wall(i, j, k) = j == 1 || j == dims[2] || k == 1 || k == dims[3]
    U = 0.02
    inflow(i, j, k) = i == 1 && !wall(i, j, k) ? (U, 0.0, 0.0) : nothing
    outflow(i, j, k) = i == dims[1] && !wall(i, j, k) ? 1.0 : nothing
    sim = Simulation(D3Q19(), dims; collision = TRT(ν = 0.02), solid = wall, velocity_bc = inflow,
                     density_bc = outflow, backend = MetalBackend())
    step!(sim, 2)
    set_velocity_bc!(sim; scale = 1.0)
    set_velocity_bc!(sim, inflow)
    t = Dict(k => Float64[] for k in (:batched, :single, :scale, :function))
    nf = 10
    for _ in 1:reps
        push!(t[:batched], @elapsed(step!(sim, nsteps)) / nsteps)
        push!(t[:single], @elapsed(for m in 1:nsteps
            step!(sim)
        end) / nsteps)
        push!(t[:scale], @elapsed(for m in 1:nsteps
            set_velocity_bc!(sim; scale = 1 + 0.1 * sin(0.01m))
            step!(sim)
        end) / nsteps)
        push!(t[:function], @elapsed(for m in 1:nf
            set_velocity_bc!(sim, inflow)
            step!(sim)
        end) / nf)
    end
    med(v) = sort(v)[(length(v)+1)÷2]
    @printf "%s、%d 節点\n" join(dims, "×") prod(dims)
    for (k, label) in ((:batched, "step!(sim, n) でまとめて"), (:single, "step!(sim) を1ステップずつ"),
                       (:scale, "scale + step!(sim)"), (:function, "関数 + step!(sim)(参考)"))
        @printf "%-28s 中央値 %.3f ms/step  最良 %.3f ms/step\n" label 1e3 * med(t[k]) 1e3 * minimum(t[k])
    end
end

Metal.functional() && gpu_timing()
````

````
192×48×48、442368 節点
step!(sim, n) でまとめて     中央値 1.387 ms/step  最良 1.378 ms/step
step!(sim) を1ステップずつ   中央値 1.619 ms/step  最良 1.615 ms/step
scale + step!(sim)           中央値 1.637 ms/step  最良 1.631 ms/step
関数 + step!(sim)(参考)      中央値 2.523 ms/step  最良 2.522 ms/step

````

他の計算と同じ機械で測っているので、時間の数値はノイズが大きい(中央値と最良の両方を書いた)。

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

