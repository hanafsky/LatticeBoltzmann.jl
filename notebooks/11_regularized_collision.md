# Regularized 系の衝突: 精度と安定性

`Regularized`(Latt & Chopard 2006)と `RecursiveRegularized`(Malaspinas 2015)を、
`BGK`・`TRT` と比べる。

1. 精度: Poiseuille流れの壁の位置と、Taylor-Green減衰渦の誤差
2. 安定性: 粗い格子での円柱の渦放出(`08_cylinder_vortex_shedding.jl` の N = 10)と、
   同じ円柱を開境界なしで計算したもの
3. 安定性: double shear layer(Minion & Brown, J. Comput. Phys. 138, 734 (1997) の初期条件。Re は変えてある)
4. 計算コスト

描画パッケージは入れていないので、結果は表で出す。

````julia
using LatticeBoltzmann
using Printf

const OPERATORS = (("BGK", ν -> BGK(ν = ν)), ("TRT", ν -> TRT(ν = ν)),
                   ("Regularized", ν -> Regularized(ν = ν)),
                   ("RecursiveRegularized", ν -> RecursiveRegularized(ν = ν)))
````

## 精度: Poiseuille流れ

平行平板間を体積力で流す。壁はhalfway bounce-backで、固体節点と流体節点の中間にあるはず。
実際の壁の位置は衝突演算子と緩和時間による。TRT(Λ = 3/16)では緩和時間によらず放物線が
丸め誤差まで再現される。BGKでは `τ = 1/2 + √(3/16)` のときだけそうなる。
Regularized は高次の非平衡成分を緩和率1で捨てるので、TRTで反対称成分の緩和時間を1にしたのと
同じになるはずで、その場合の条件は `(τ - 1/2)(1 - 1/2) = 3/16`、つまり `τ = 7/8`。

````julia
function poiseuille_error(collision; n = 18, umax = 0.05, lattice = D2Q9())
    D = spacedim(lattice)
    H = n - 2
    ν = viscosity(collision)
    g = 8ν * umax / H^2
    dims = (ntuple(_ -> 4, D - 1)..., n)
    sim = Simulation(lattice, dims; collision, T = Float64, force = (g, ntuple(_ -> 0, D - 1)...),
                     solid = (I...) -> I[end] == 1 || I[end] == n)
    step!(sim, round(Int, 12 * H^2 / ν))
    u = velocity(sim)
    y = (2:n-1) .- 1.5
    exact = @. g / (2ν) * y * (H - y)
    return maximum(abs, [u[ntuple(_ -> 1, D - 1)..., j, 1] for j in 2:n-1] .- exact) / umax
end

function poiseuille_report(; τs = (0.55, 0.8, 0.875, 1.2), sizes = (10, 18, 34))
    println("Poiseuille流れ: 放物線からの最大の差 / umax(D2Q9)")
    results = []
    for (name, make) in OPERATORS, τ in τs
        errs = [poiseuille_error(make((τ - 0.5) / 3); n) for n in sizes]
        @printf("%-21s τ = %.3f  %s\n", name, τ, join((@sprintf("n = %d: %.2e", n, e) for (n, e) in zip(sizes, errs)), "  "))
        push!(results, (; name, τ, errs))
    end
    return results
end
````

````
poiseuille_report (generic function with 1 method)
````

## 精度: Taylor-Green減衰渦

周期領域の厳密解 `u = -u0 cos kx sin ky exp(-2νk²t)`、`v = u0 sin kx cos ky exp(-2νk²t)` と比べる。
拡散スケーリング(ν 固定、u0 ∝ 1/N、ステップ数 ∝ N²)で、誤差が格子幅の2乗で減るかを見る。
運動エネルギーの減衰から実効的な粘性も求める。

````julia
function taylor_green_run(N; collision, u0 = 0.16 / N, nsteps = N^2 ÷ 4)
    ν = viscosity(collision)
    k = 2π / N
    exact(i, j, t) = (-u0 * cos(k * (i - 1)) * sin(k * (j - 1)) * exp(-2ν * k^2 * t),
                      u0 * sin(k * (i - 1)) * cos(k * (j - 1)) * exp(-2ν * k^2 * t))
    sim = Simulation(D2Q9(), (N, N); collision, T = Float64, velocity = (i, j) -> exact(i, j, 0),
                     density = (i, j) -> 1 - 3 * u0^2 / 4 * (cos(2k * (i - 1)) + cos(2k * (j - 1))))
    e0 = sum(abs2, velocity(sim))
    step!(sim, nsteps)
    u = velocity(sim)
    num = sum((u[i, j, 1] - exact(i, j, nsteps)[1])^2 + (u[i, j, 2] - exact(i, j, nsteps)[2])^2
              for i in 1:N, j in 1:N)
    den = sum(sum(abs2, exact(i, j, nsteps)) for i in 1:N, j in 1:N)
    # エネルギーは exp(-4νk²t) で減衰する
    νeff = -log(sum(abs2, u) / e0) / (4 * k^2 * nsteps)
    return (; err = sqrt(num / den), νratio = νeff / ν)
end

function taylor_green_report(; ν = 0.05, sizes = (32, 64, 128))
    println("Taylor-Green減衰渦: 速度の相対L2誤差と、実効的な粘性 / 指定した粘性(ν = $(ν))")
    results = []
    for (name, make) in OPERATORS
        rs = [taylor_green_run(N; collision = make(ν)) for N in sizes]
        @printf("%-21s %s\n", name,
                join((@sprintf("N = %d: %.2e (ν比 %.5f)", N, r.err, r.νratio) for (N, r) in zip(sizes, rs)), "  "))
        push!(results, (; name, rs))
    end
    return results
end
````

````
taylor_green_report (generic function with 1 method)
````

## 安定性: 粗い格子での円柱の渦放出

`08_cylinder_vortex_shedding.jl` の Schäfer-Turek 2D-2(Re = 100)を、円柱の直径が10格子の
粗い格子(N = 10)で計算する。緩和時間は τ ≈ 0.512 で、BGKとTRTは数千ステップで発散する。
発散までのステップ数(速度に非有限の値が出るまで)を数え、最後まで走ったものは係数を出す。
08 の関数だけを使う(08 の集計は走らせない)。

````julia
SHEDDING_REPORT = false
include(joinpath(pkgdir(LatticeBoltzmann), "scripts", "08_cylinder_vortex_shedding.jl"))
````

`every` ステップごとに速度を調べ、非有限の値が出たら、そのステップ数と、直前の記録での速度の
最大値とその位置(発散の起点の目安)を返す。最後まで走れば `nothing`。

````julia
function survival(sim, nsteps; every = 100)
    last = (; maxspeed = NaN, at = ())
    while sim.nsteps < nsteps
        step!(sim, min(every, nsteps - sim.nsteps))
        u = velocity(sim)
        all(isfinite, u) || return (; died = sim.nsteps, last...)
        speed = dropdims(sqrt.(sum(abs2, u; dims = ndims(u))); dims = ndims(u))
        v, I = findmax(speed)
        last = (; maxspeed = v, at = Tuple(I))
    end
    return nothing
end

function cylinder_report(; N = 10, periods = 60, umaxs = (0.06, 0.03))
    println("円柱の渦放出 Re = 100、N = $(N)(FEATFLOW の計算例: C_Dmax 3.2200、C_Lmax 0.9859、St 0.30188)")
    results = []
    for umax in umaxs, (name, make) in OPERATORS
        s = shedding_setup(N; umax, collision = make)
        nsteps = round(Int, periods * s.D / (0.3 * s.ū))
        τ = 3 * s.ν + 0.5
        r = survival(s.sim, nsteps)
        if r === nothing
            st = shedding_statistics(shedding_history(N; umax, periods, collision = make))
            @printf("umax = %.2f  τ = %.4f  %-21s %d ステップ発散せず  C_Dmax = %.4f  C_Lmax = %.4f  St = %.4f\n",
                    umax, τ, name, nsteps, st.cdmax, st.clmax, st.St)
        else
            @printf("umax = %.2f  τ = %.4f  %-21s %5d ステップまでに発散(予定 %d、直前の最大速度は節点 %s、領域は %s)\n",
                    umax, τ, name, r.died, nsteps, r.at, size(s.sim))
        end
        push!(results, (; name, umax, τ, nsteps, r))
    end
    return results
end
````

````
cylinder_report (generic function with 1 method)
````

## 安定性: 開境界のない円柱

上の円柱の計算は、流入と流出に開境界を使っている。衝突演算子だけの効果を見るために、同じ流路と
円柱を流れ方向に周期的にして、体積力で流す。体積力は、円柱が無いときに放物線(最大 umax)を
保つ分に、円柱の抗力(C_D ≈ 3.2 と見積もる)とつり合う分を足す。流量は成り行きなので、
Reynolds数は 100 の前後で、厳密には決まらない。初期場は放物線。

````julia
function periodic_cylinder_setup(N; Re = 100, umax = 0.06, collision, T = Float64, backend = CPU())
    D = N
    H = 41 * (N ÷ 10)
    nx, ny = 22N, H + 2
    ū = 2umax / 3
    ν = ū * D / Re
    grid = Grid((nx, ny); origin = (-0.5, -1.0))
    shape = Sphere((2.0N, 2.0N), N / 2)
    wall(i, j) = j == 1 || j == ny
    profile(i, j) = (4umax * (j - 1.5) * (H - (j - 1.5)) / H^2, 0.0)
    g = 8ν * umax / H^2 + 3.2 * ū^2 * D / 2 / (nx * H)
    sim = Simulation(D2Q9(), (nx, ny); collision = collision(ν), T, backend, grid, shape,
                     solid = wall, velocity = profile, force = (g, 0.0))
    return (; sim, ū, D, ν)
end

function periodic_cylinder_report(; N = 10, periods = 60, umaxs = (0.06, 0.03))
    println("周期的な流路の円柱(開境界なし)、N = $(N)")
    results = []
    for umax in umaxs, (name, make) in OPERATORS
        s = periodic_cylinder_setup(N; umax, collision = make)
        nsteps = round(Int, periods * s.D / (0.3 * s.ū))
        r = survival(s.sim, nsteps)
        if r === nothing
            u = velocity(s.sim)
            # 流量から求めた平均流速(流路の断面で平均)と、それによるReynolds数
            ūnow = sum(u[:, :, 1]) / (size(u, 1) * (size(u, 2) - 2))
            @printf("umax = %.2f  τ = %.4f  %-21s %d ステップ発散せず  Re = %.1f  max|u| = %.3f\n", umax,
                    3 * s.ν + 0.5, name, nsteps, ūnow * s.D / s.ν, sqrt(maximum(sum(abs2, u; dims = 3))))
        else
            @printf("umax = %.2f  τ = %.4f  %-21s %d ステップまでに発散(予定 %d ステップ)\n", umax,
                    3 * s.ν + 0.5, name, r.died, nsteps)
        end
        push!(results, (; name, umax, nsteps, r))
    end
    return results
end
````

````
periodic_cylinder_report (generic function with 1 method)
````

## 安定性: 円柱のない開境界の流路

円柱を取り除き、流入・流出の開境界と壁だけを残す。Poiseuille流れがそのまま定常解になる。
初期の密度を一様にした場合(上の円柱の計算と同じ。流入と流出の間に圧力差が無いところから始まる)と、
定常解の圧力勾配を初めから与えた場合を比べる。

````julia
function empty_channel_setup(N; Re = 100, umax = 0.06, collision, pressure_gradient = false)
    H = 41 * (N ÷ 10)
    nx, ny = 22N + 1, H + 2
    ū = 2umax / 3
    ν = ū * N / Re
    wall(i, j) = j == 1 || j == ny
    profile(i, j) = (4umax * (j - 1.5) * (H - (j - 1.5)) / H^2, 0.0)
    inflow(i, j) = i == 1 && !wall(i, j) ? profile(i, j) : nothing
    outflow(i, j) = i == nx && !wall(i, j) ? 1.0 : nothing
    # 定常解の圧力勾配は dp/dx = -8 ν umax / H²、ρ = 1 + 3p
    density(i, j) = pressure_gradient ? 1 + 3 * 8ν * umax / H^2 * (nx - i) : 1.0
    sim = Simulation(D2Q9(), (nx, ny); collision = collision(ν), T = Float64, solid = wall,
                     velocity_bc = inflow, density_bc = outflow, velocity = profile, density)
    return (; sim, ū, ν, umax, H)
end

function empty_channel_report(; N = 10, umax = 0.06, nsteps = 50_000)
    println("円柱のない開境界の流路、N = $(N)、umax = $(umax)")
    results = []
    for pressure_gradient in (false, true), (name, make) in OPERATORS
        s = empty_channel_setup(N; umax, collision = make, pressure_gradient)
        r = survival(s.sim, nsteps)
        label = pressure_gradient ? "圧力勾配あり" : "密度一様    "
        if r === nothing
            u = velocity(s.sim)
            j = 2:size(u, 2)-1
            exact = [4umax * (y - 1.5) * (s.H - (y - 1.5)) / s.H^2 for y in j]
            err = maximum(abs, u[size(u, 1)÷2, j, 1] .- exact) / umax
            @printf("初期場: %s  τ = %.4f  %-21s %d ステップ発散せず  中央断面の誤差/umax = %.1e\n", label,
                    3 * s.ν + 0.5, name, nsteps, err)
        else
            @printf("初期場: %s  τ = %.4f  %-21s %5d ステップまでに発散(直前の最大速度は節点 %s、領域は %s)\n",
                    label, 3 * s.ν + 0.5, name, r.died, r.at, size(s.sim))
        end
        push!(results, (; name, pressure_gradient, r))
    end
    return results
end
````

````
empty_channel_report (generic function with 1 method)
````

## 安定性: double shear layer

周期 N の正方領域に、向きの逆な2本のせん断層を置き、弱い横向きの擾乱を与える
(Minion & Brown 1997 の thin shear layer):

```math
u = \begin{cases} U \tanh(\kappa (y - 1/4)) & y \le 1/2 \\ U \tanh(\kappa (3/4 - y)) & y > 1/2 \end{cases},
\qquad v = \delta U \sin(2\pi (x + 1/4))
```

`κ = 80`、`δ = 0.05`、`Re = U N / ν = 30000`。初期条件の式と `κ`、`δ` は Minion & Brown の thin shear layer と
同じだが、Minion & Brown の Re は 10000(`Re = 1/ν`、領域と速度が単位)で、ここでは 30000 に上げている
(二次資料で確認。`docs/references.md`)。せん断層は巻き上がって渦になる。粗い格子では
せん断層を解像できず、衝突演算子の安定性の差が出る。時刻 `t = 2 N / U`(対流時間の2倍)まで走らせ、
発散したステップ数、または最後の運動エネルギーの比と速度の最大値を出す。

````julia
function shear_layer(N; collision, U = 0.04, κ = 80, δ = 0.05, T = Float64, backend = CPU())
    function u0(i, j)
        x, y = (i - 0.5) / N, (j - 0.5) / N
        return (y <= 0.5 ? U * tanh(κ * (y - 0.25)) : U * tanh(κ * (0.75 - y)),
                δ * U * sin(2π * (x + 0.25)))
    end
    return Simulation(D2Q9(), (N, N); collision, T, backend, velocity = u0)
end

function shear_layer_report(; sizes = (64, 128, 256), Re = 30_000, Us = (0.04, 0.1), turnovers = 2)
    println("double shear layer: Re = $(Re)、t = $(turnovers) N/U まで")
    results = []
    for U in Us, N in sizes, (name, make) in OPERATORS
        ν = U * N / Re
        sim = shear_layer(N; collision = make(ν), U)
        e0 = sum(abs2, velocity(sim))
        nsteps = round(Int, turnovers * N / U)
        r = survival(sim, nsteps)
        if r === nothing
            u = velocity(sim)
            @printf("U = %.2f  N = %3d  τ = %.5f  %-21s 発散せず  E/E0 = %.4f  max|u|/U = %.3f\n", U, N,
                    3ν + 0.5, name, sum(abs2, u) / e0, sqrt(maximum(sum(abs2, u; dims = 3))) / U)
        else
            @printf("U = %.2f  N = %3d  τ = %.5f  %-21s %5d ステップまでに発散(予定 %d)\n", U, N, 3ν + 0.5,
                    name, r.died, nsteps)
        end
        push!(results, (; U, N, name, nsteps, r))
    end
    return results
end
````

````
shear_layer_report (generic function with 1 method)
````

## 計算コスト

周期領域での MLUPS(100万節点更新/秒)。ウォームアップのあと `steps` ステップを `reps` 回計って
最良値を採る。CPU の値はスレッド数に強く依存する。

````julia
function mlups(lattice, dims; collision, T = Float32, backend = CPU(), steps = 50, reps = 5)
    sim = Simulation(lattice, dims; collision, T, backend)
    step!(sim, 10)
    best = minimum(@elapsed(step!(sim, steps)) for _ in 1:reps)
    return prod(dims) * steps / best / 1e6
end

function cost_report(; backend = CPU(), T = Float32,
                     cases = ((D2Q9(), (512, 512)), (D3Q19(), (96, 96, 96)), (D3Q27(), (96, 96, 96))))
    println("MLUPS($(nameof(typeof(backend)))、$(T)、Juliaのスレッド数 $(Threads.nthreads()))")
    results = []
    for (lattice, dims) in cases
        values = [mlups(lattice, dims; collision = make(0.05), T, backend) for (_, make) in OPERATORS]
        @printf("%-6s %-12s %s\n", nameof(typeof(lattice)), join(dims, "×"),
                join((@sprintf("%s %.0f", name, v) for ((name, _), v) in zip(OPERATORS, values)), "  "))
        push!(results, (; lattice, dims, values))
    end
    return results
end
````

````
cost_report (generic function with 1 method)
````

## 結果の読み方

下の出力(CPU、倍精度。コストだけ単精度)から読み取れること。

精度

- Poiseuille流れ: `Regularized` と `RecursiveRegularized` は、予想どおり `τ = 7/8` で放物線を
  丸め誤差(1e-13 程度)まで再現する。それ以外の `τ` では壁の位置がずれるが、誤差は格子幅の2乗で
  減る(n = 10 → 18 → 34 で 4.0 倍ずつ)。誤差の大きさは BGK と同程度かやや小さい。
  緩和時間によらず壁が動かないのは TRT だけ。
- この流れでは2つの演算子の誤差は表示の桁まで同じになる。高次の項はゼロではない
  (`a_xxy = 2 u_x Π_xy`)が、流れ方向に一様なこの流れの速度分布には差が出ない。
- Taylor-Green減衰渦: 誤差は BGK と同程度で、N = 64 → 128 で約 4.0 倍減る(N = 32 → 64 は
  約 3.5 倍)。実効的な粘性は指定した値と N = 64 で 0.01% まで合う。

安定性

- **開境界のある円柱(08 の N = 10)は改善しなかった。** `Regularized` は 700 ステップ、
  `RecursiveRegularized` は 600 ステップまでに発散し、BGK(2900)や TRT(1600)より早い。
  流入速度を半分にしても発散する(1000 ステップ)。発散の直前の記録(100 ステップごと)で速度が
  最大になる節点は、BGK と regularized 系では流出の境界(i = 220, 221)。
- 同じ流路と円柱を開境界なしで(流れ方向に周期的にして体積力で)流すと、4つの演算子すべてが
  60周期ぶん(50000、100000 ステップ)発散せずに走る。緩和時間は同じ τ ≈ 0.512、0.506。
  ただし駆動の方法が違い、Reynolds数も成り行きで 86〜93 と少し低い。
- 円柱を取り除いた開境界だけの流路も、4つの演算子すべてで発散する。定常解(放物線と圧力勾配)を
  初期場に与えても発散し、発散までのステップ数もほとんど変わらない(BGK だけ 2700 → 3800)。
- 以上から、08 の N = 10 の発散には円柱も初期の過渡も要らず、この緩和時間では開境界のある流路
  そのものが不安定だと言える。衝突演算子を替えても直らなかった。原因の切り分けと対策
  (開境界の近くで粘性を上げるスポンジ層)は `14_open_boundary_stability.jl` にある。
- double shear layer(周期領域、Re = 30000)では改善が見える。U = 0.04 で、BGK は N = 64、128、
  TRT(Λ = 3/16)は N = 64、128、256 のすべてで発散するが、regularized 系はどれも最後まで走る。
  最後の運動エネルギーは初期の 97〜98% で、BGK が走り切った N = 256 と同じ値(0.9789)になる。
- 流速を上げた U = 0.1(Mach数 0.17)では、`Regularized` は N = 64 では走り切るが、N = 128 と
  256 で発散する。N = 256 は BGK が走り切る条件なので、`Regularized` が BGK より常に安定とは
  言えない。`RecursiveRegularized` は調べた6条件すべてで走り切った。
- 走り切った計算の速度の最大値は U の 1.5〜1.6 倍で、BGK が走り切った N = 256 と同程度。
  U = 0.1、N = 64 の `Regularized` だけ 2.2 倍と大きく、エネルギーの比(0.990)も他とずれている。
  発散しないことと解が正しいことは別で、渦の形や渦度は調べていない。

計算コスト

- CPU(単精度、下の表)では、`Regularized` は BGK の8〜9割、`RecursiveRegularized` は約7割。
  CPU の値は実行ごとに揺れ、他の処理が同時に走っていると順位も入れ替わる。
- Metal(`cost_report(; backend = MetalBackend())`、この出力には含めていない)で2回測った値は、
  D2Q9 と D3Q19 では4つの演算子の差が数%以内。D3Q27 の `RecursiveRegularized` だけ遅く、
  BGK 約 400、`Regularized` 約 390 に対して約 167 MLUPS。理由は突き止めていない。

## 実行

````julia
poiseuille_results = poiseuille_report()
taylor_green_results = taylor_green_report()
cylinder_results = cylinder_report()
periodic_cylinder_results = periodic_cylinder_report()
empty_channel_results = empty_channel_report()
shear_layer_results = shear_layer_report()
cost_results = cost_report()
nothing   # 表示は上の出力だけにする
````

````
Poiseuille流れ: 放物線からの最大の差 / umax(D2Q9)
BGK                   τ = 0.550  n = 10: 1.54e-02  n = 18: 3.85e-03  n = 34: 9.64e-04
BGK                   τ = 0.800  n = 10: 8.13e-03  n = 18: 2.03e-03  n = 34: 5.08e-04
BGK                   τ = 0.875  n = 10: 3.91e-03  n = 18: 9.77e-04  n = 34: 2.44e-04
BGK                   τ = 1.200  n = 10: 2.52e-02  n = 18: 6.30e-03  n = 34: 1.58e-03
TRT                   τ = 0.550  n = 10: 3.12e-14  n = 18: 3.83e-14  n = 34: 3.01e-14
TRT                   τ = 0.800  n = 10: 8.19e-15  n = 18: 5.40e-14  n = 34: 3.61e-15
TRT                   τ = 0.875  n = 10: 1.12e-14  n = 18: 2.71e-14  n = 34: 1.15e-13
TRT                   τ = 1.200  n = 10: 1.11e-15  n = 18: 1.10e-14  n = 34: 2.21e-14
Regularized           τ = 0.550  n = 10: 1.35e-02  n = 18: 3.39e-03  n = 34: 8.46e-04
Regularized           τ = 0.800  n = 10: 3.13e-03  n = 18: 7.81e-04  n = 34: 1.95e-04
Regularized           τ = 0.875  n = 10: 1.43e-14  n = 18: 2.57e-14  n = 34: 2.31e-13
Regularized           τ = 1.200  n = 10: 1.35e-02  n = 18: 3.39e-03  n = 34: 8.46e-04
RecursiveRegularized  τ = 0.550  n = 10: 1.35e-02  n = 18: 3.39e-03  n = 34: 8.46e-04
RecursiveRegularized  τ = 0.800  n = 10: 3.13e-03  n = 18: 7.81e-04  n = 34: 1.95e-04
RecursiveRegularized  τ = 0.875  n = 10: 1.25e-14  n = 18: 1.89e-14  n = 34: 2.08e-13
RecursiveRegularized  τ = 1.200  n = 10: 1.35e-02  n = 18: 3.39e-03  n = 34: 8.46e-04
Taylor-Green減衰渦: 速度の相対L2誤差と、実効的な粘性 / 指定した粘性(ν = 0.05)
BGK                   N = 32: 3.30e-04 (ν比 1.00033)  N = 64: 7.50e-05 (ν比 1.00007)  N = 128: 1.75e-05 (ν比 1.00002)
TRT                   N = 32: 1.76e-03 (ν比 0.99822)  N = 64: 4.51e-04 (ν比 0.99954)  N = 128: 1.13e-04 (ν比 0.99989)
Regularized           N = 32: 3.38e-04 (ν比 0.99966)  N = 64: 9.58e-05 (ν比 0.99990)  N = 128: 2.41e-05 (ν比 0.99998)
RecursiveRegularized  N = 32: 3.39e-04 (ν比 0.99966)  N = 64: 9.61e-05 (ν比 0.99990)  N = 128: 2.41e-05 (ν比 0.99998)
円柱の渦放出 Re = 100、N = 10(FEATFLOW の計算例: C_Dmax 3.2200、C_Lmax 0.9859、St 0.30188)
umax = 0.06  τ = 0.5120  BGK                    2900 ステップまでに発散(予定 50000、直前の最大速度は節点 (221, 26)、領域は (221, 43))
umax = 0.06  τ = 0.5120  TRT                    1600 ステップまでに発散(予定 50000、直前の最大速度は節点 (63, 38)、領域は (221, 43))
umax = 0.06  τ = 0.5120  Regularized             700 ステップまでに発散(予定 50000、直前の最大速度は節点 (221, 33)、領域は (221, 43))
umax = 0.06  τ = 0.5120  RecursiveRegularized    600 ステップまでに発散(予定 50000、直前の最大速度は節点 (221, 31)、領域は (221, 43))
umax = 0.03  τ = 0.5060  BGK                   19600 ステップまでに発散(予定 100000、直前の最大速度は節点 (221, 21)、領域は (221, 43))
umax = 0.03  τ = 0.5060  TRT                    2600 ステップまでに発散(予定 100000、直前の最大速度は節点 (108, 42)、領域は (221, 43))
umax = 0.03  τ = 0.5060  Regularized            1000 ステップまでに発散(予定 100000、直前の最大速度は節点 (221, 8)、領域は (221, 43))
umax = 0.03  τ = 0.5060  RecursiveRegularized   1000 ステップまでに発散(予定 100000、直前の最大速度は節点 (220, 12)、領域は (221, 43))
周期的な流路の円柱(開境界なし)、N = 10
umax = 0.06  τ = 0.5120  BGK                   50000 ステップ発散せず  Re = 87.4  max|u| = 0.088
umax = 0.06  τ = 0.5120  TRT                   50000 ステップ発散せず  Re = 92.8  max|u| = 0.086
umax = 0.06  τ = 0.5120  Regularized           50000 ステップ発散せず  Re = 85.9  max|u| = 0.084
umax = 0.06  τ = 0.5120  RecursiveRegularized  50000 ステップ発散せず  Re = 86.2  max|u| = 0.077
umax = 0.03  τ = 0.5060  BGK                   100000 ステップ発散せず  Re = 87.3  max|u| = 0.044
umax = 0.03  τ = 0.5060  TRT                   100000 ステップ発散せず  Re = 93.0  max|u| = 0.043
umax = 0.03  τ = 0.5060  Regularized           100000 ステップ発散せず  Re = 86.0  max|u| = 0.039
umax = 0.03  τ = 0.5060  RecursiveRegularized  100000 ステップ発散せず  Re = 86.4  max|u| = 0.041
円柱のない開境界の流路、N = 10、umax = 0.06
初期場: 密度一様      τ = 0.5120  BGK                    2700 ステップまでに発散(直前の最大速度は節点 (221, 16)、領域は (221, 43))
初期場: 密度一様      τ = 0.5120  TRT                    1600 ステップまでに発散(直前の最大速度は節点 (12, 28)、領域は (221, 43))
初期場: 密度一様      τ = 0.5120  Regularized             600 ステップまでに発散(直前の最大速度は節点 (221, 23)、領域は (221, 43))
初期場: 密度一様      τ = 0.5120  RecursiveRegularized    600 ステップまでに発散(直前の最大速度は節点 (221, 13)、領域は (221, 43))
初期場: 圧力勾配あり  τ = 0.5120  BGK                    3800 ステップまでに発散(直前の最大速度は節点 (221, 23)、領域は (221, 43))
初期場: 圧力勾配あり  τ = 0.5120  TRT                    1600 ステップまでに発散(直前の最大速度は節点 (80, 32)、領域は (221, 43))
初期場: 圧力勾配あり  τ = 0.5120  Regularized             600 ステップまでに発散(直前の最大速度は節点 (221, 21)、領域は (221, 43))
初期場: 圧力勾配あり  τ = 0.5120  RecursiveRegularized    600 ステップまでに発散(直前の最大速度は節点 (221, 13)、領域は (221, 43))
double shear layer: Re = 30000、t = 2 N/U まで
U = 0.04  N =  64  τ = 0.50026  BGK                    1500 ステップまでに発散(予定 3200)
U = 0.04  N =  64  τ = 0.50026  TRT                    1700 ステップまでに発散(予定 3200)
U = 0.04  N =  64  τ = 0.50026  Regularized           発散せず  E/E0 = 0.9706  max|u|/U = 1.583
U = 0.04  N =  64  τ = 0.50026  RecursiveRegularized  発散せず  E/E0 = 0.9708  max|u|/U = 1.586
U = 0.04  N = 128  τ = 0.50051  BGK                    2600 ステップまでに発散(予定 6400)
U = 0.04  N = 128  τ = 0.50051  TRT                    2600 ステップまでに発散(予定 6400)
U = 0.04  N = 128  τ = 0.50051  Regularized           発散せず  E/E0 = 0.9776  max|u|/U = 1.549
U = 0.04  N = 128  τ = 0.50051  RecursiveRegularized  発散せず  E/E0 = 0.9776  max|u|/U = 1.535
U = 0.04  N = 256  τ = 0.50102  BGK                   発散せず  E/E0 = 0.9789  max|u|/U = 1.527
U = 0.04  N = 256  τ = 0.50102  TRT                    5800 ステップまでに発散(予定 12800)
U = 0.04  N = 256  τ = 0.50102  Regularized           発散せず  E/E0 = 0.9789  max|u|/U = 1.547
U = 0.04  N = 256  τ = 0.50102  RecursiveRegularized  発散せず  E/E0 = 0.9789  max|u|/U = 1.546
U = 0.10  N =  64  τ = 0.50064  BGK                     900 ステップまでに発散(予定 1280)
U = 0.10  N =  64  τ = 0.50064  TRT                    1000 ステップまでに発散(予定 1280)
U = 0.10  N =  64  τ = 0.50064  Regularized           発散せず  E/E0 = 0.9904  max|u|/U = 2.176
U = 0.10  N =  64  τ = 0.50064  RecursiveRegularized  発散せず  E/E0 = 0.9696  max|u|/U = 1.590
U = 0.10  N = 128  τ = 0.50128  BGK                    1300 ステップまでに発散(予定 2560)
U = 0.10  N = 128  τ = 0.50128  TRT                    1400 ステップまでに発散(予定 2560)
U = 0.10  N = 128  τ = 0.50128  Regularized            2400 ステップまでに発散(予定 2560)
U = 0.10  N = 128  τ = 0.50128  RecursiveRegularized  発散せず  E/E0 = 0.9731  max|u|/U = 1.521
U = 0.10  N = 256  τ = 0.50256  BGK                   発散せず  E/E0 = 0.9736  max|u|/U = 1.562
U = 0.10  N = 256  τ = 0.50256  TRT                    2700 ステップまでに発散(予定 5120)
U = 0.10  N = 256  τ = 0.50256  Regularized            3000 ステップまでに発散(予定 5120)
U = 0.10  N = 256  τ = 0.50256  RecursiveRegularized  発散せず  E/E0 = 0.9737  max|u|/U = 1.583
MLUPS(POCLBackend、Float32、Juliaのスレッド数 4)
D2Q9   512×512      BGK 369  TRT 322  Regularized 310  RecursiveRegularized 270
D3Q19  96×96×96     BGK 118  TRT 110  Regularized 99  RecursiveRegularized 83
D3Q27  96×96×96     BGK 69  TRT 65  Regularized 63  RecursiveRegularized 46

````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

