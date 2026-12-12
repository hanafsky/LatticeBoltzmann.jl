# central-moment 衝突と cumulant 衝突: 精度、Galilei 不変性、安定性、コスト

`CentralMoment`(cascaded。Geier et al. 2006、De Rosis 2016, 2017)と `Cumulant`(Geier et al. 2015)を、
`BGK`・`TRT`・`Regularized`・`RecursiveRegularized` と比べる。

1. 精度: Poiseuille流れの壁の位置、Taylor-Green減衰渦の誤差と実効的な粘性
2. Galilei 不変性: 一様な流れを重ねた Taylor-Green 減衰渦の減衰率
3. 安定性(2次元): double shear layer(`11_regularized_collision.jl` と同じ設定)
4. 安定性(3次元): Taylor-Green 渦 Re = 1600 を粗い格子で
5. 計算コスト

描画パッケージは入れていないので、結果は表で出す。

````julia
using LatticeBoltzmann
using Printf

const OPERATORS = (("BGK", ν -> BGK(ν = ν)), ("TRT", ν -> TRT(ν = ν)),
                   ("Regularized", ν -> Regularized(ν = ν)),
                   ("RecursiveRegularized", ν -> RecursiveRegularized(ν = ν)),
                   ("CentralMoment", ν -> CentralMoment(ν = ν)),
                   ("Cumulant", ν -> Cumulant(ν = ν)))
````

## 精度: Poiseuille流れ

平行平板間を体積力で流す。halfway bounce-back の壁の実際の位置は、衝突演算子と緩和時間による。
regularized 系は、TRTで反対称成分の緩和時間を1にしたのと同じになり、`τ = 7/8` で放物線が
丸め誤差まで再現される(`11_regularized_collision.jl`)。3次以上を緩和率1で平衡に戻す点は
central-moment と cumulant も同じなので、こちらがどうなるかを見る。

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

## 精度と Galilei 不変性: Taylor-Green減衰渦

周期領域の厳密解 `u = -u0 cos kx sin ky exp(-2νk²t)`、`v = u0 sin kx cos ky exp(-2νk²t)` に、
一様な流れ `U` を重ねる。Navier-Stokes方程式では、渦は形を変えずに `U` で流され、減衰率は `U` に
よらない。速度から平均を引いた変動のエネルギーの減衰 `exp(-4νk²t)` から実効的な粘性を求め、
指定した粘性との比を見る。`U = 0` なら精度の検証で、厳密解との誤差も出す。

格子ボルツマン法では、格子速度が3値であること(`c³ = c`)から、法線応力の粘性に `U²` に比例する
誤差が出る。`Cumulant` はこれを打ち消す補正を持つ。

````julia
function taylor_green_run(N; collision, u0 = 0.16 / N, nsteps = N^2 ÷ 4, U = (0.0, 0.0), lattice = D2Q9())
    D = spacedim(lattice)
    ν = viscosity(collision)
    k = 2π / N
    exact(i, j, t) = (-u0 * cos(k * (i - 1 - U[1] * t)) * sin(k * (j - 1 - U[2] * t)) * exp(-2ν * k^2 * t),
                      u0 * sin(k * (i - 1 - U[1] * t)) * cos(k * (j - 1 - U[2] * t)) * exp(-2ν * k^2 * t))
    pad(v) = (v..., ntuple(_ -> 0.0, D - 2)...)
    dims = (N, N, ntuple(_ -> 4, D - 2)...)
    sim = Simulation(lattice, dims; collision, T = Float64,
                     velocity = (I...) -> pad(exact(I[1], I[2], 0) .+ U),
                     density = (I...) -> 1 - 3 * u0^2 / 4 * (cos(2k * (I[1] - 1)) + cos(2k * (I[2] - 1))))
    # 変動(平均を引いた速度)の、最初の2成分のエネルギー
    function fluctuation(sim)
        u = velocity(sim)
        ux, uy = selectdim(u, D + 1, 1), selectdim(u, D + 1, 2)
        return ux .- sum(ux) / length(ux), uy .- sum(uy) / length(uy)
    end
    energy(f) = sum(abs2, f[1]) + sum(abs2, f[2])
    e0 = energy(fluctuation(sim))
    step!(sim, nsteps)
    f = fluctuation(sim)
    all(isfinite, f[1]) || return (; err = NaN, νratio = NaN)
    num = sum((f[1][I] - exact(I[1], I[2], nsteps)[1])^2 + (f[2][I] - exact(I[1], I[2], nsteps)[2])^2
              for I in CartesianIndices(f[1]))
    den = sum(sum(abs2, exact(I[1], I[2], nsteps)) for I in CartesianIndices(f[1]))
    νeff = -log(energy(f) / e0) / (4 * k^2 * nsteps)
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

一様な流れの向きと大きさを変える。`u0` は小さく取り、渦自身の非線形の効果を除く。

````julia
function galilean_report(; N = 32, ν = 0.01, u0 = 1e-3, lattice = D2Q9(),
                         flows = ((0.0, 0.0), (0.05, 0.0), (0.1, 0.0), (0.2, 0.0), (0.1, 0.1), (0.2, 0.1)))
    println("一様な流れを重ねた Taylor-Green 減衰渦: 実効的な粘性 / 指定した粘性",
            "($(nameof(typeof(lattice)))、N = $(N)、ν = $(ν))")
    @printf("%-21s %s\n", "U =", join((@sprintf("(%.2f, %.2f)", U...) for U in flows), "  "))
    results = []
    for (name, make) in OPERATORS
        rs = [taylor_green_run(N; collision = make(ν), u0, U, lattice, nsteps = round(Int, 0.5 / (ν * (2π / N)^2)))
              for U in flows]
        @printf("%-21s %s\n", name, join((@sprintf("%12.5f", r.νratio) for r in rs), "  "))
        push!(results, (; name, flows, rs))
    end
    return results
end
````

````
galilean_report (generic function with 1 method)
````

## 安定性: double shear layer

`11_regularized_collision.jl` と同じ設定(Minion & Brown 1997 の thin shear layer の初期条件、
`κ = 80`、`δ = 0.05`。Re は Minion & Brown の 10000 ではなく `Re = U N / ν = 30000`)。
時刻 `t = 2 N / U` まで走らせ、発散したステップ数、
または最後の運動エネルギーの比と速度の最大値を出す。

`every` ステップごとに速度を調べ、非有限の値が出たら、そのステップ数を返す。最後まで走れば `nothing`。

````julia
function survival(sim, nsteps; every = 100)
    while sim.nsteps < nsteps
        step!(sim, min(every, nsteps - sim.nsteps))
        all(isfinite, velocity(sim)) || return sim.nsteps
    end
    return nothing
end

function shear_layer(N; collision, U = 0.04, κ = 80, δ = 0.05, T = Float64, backend = CPU())
    function u0(i, j)
        x, y = (i - 0.5) / N, (j - 0.5) / N
        return (y <= 0.5 ? U * tanh(κ * (y - 0.25)) : U * tanh(κ * (0.75 - y)),
                δ * U * sin(2π * (x + 0.25)))
    end
    return Simulation(D2Q9(), (N, N); collision, T, backend, velocity = u0)
end
````

````
shear_layer (generic function with 1 method)
````

渦度の最大値(中心差分、周期)。`U / N` で割って無次元にする

````julia
function max_vorticity(u, N, U)
    ω = [(u[mod1(i + 1, N), j, 2] - u[mod1(i - 1, N), j, 2]) / 2 -
         (u[i, mod1(j + 1, N), 1] - u[i, mod1(j - 1, N), 1]) / 2 for i in 1:N, j in 1:N]
    return maximum(abs, ω) * N / U
end

function shear_layer_report(; sizes = (64, 128, 256), Re = 30_000, Us = (0.04, 0.1), turnovers = 2)
    println("double shear layer: Re = $(Re)、t = $(turnovers) N/U まで")
    results = []
    for U in Us, N in sizes, (name, make) in OPERATORS
        ν = U * N / Re
        sim = shear_layer(N; collision = make(ν), U)
        e0 = sum(abs2, velocity(sim))
        nsteps = round(Int, turnovers * N / U)
        died = survival(sim, nsteps)
        if died === nothing
            u = velocity(sim)
            @printf("U = %.2f  N = %3d  τ = %.5f  %-21s 発散せず  E/E0 = %.4f  max|u|/U = %.3f  max|ω|N/U = %.1f\n",
                    U, N, 3ν + 0.5, name, sum(abs2, u) / e0, sqrt(maximum(sum(abs2, u; dims = 3))) / U,
                    max_vorticity(u, N, U))
        else
            @printf("U = %.2f  N = %3d  τ = %.5f  %-21s %5d ステップまでに発散(予定 %d)\n", U, N, 3ν + 0.5,
                    name, died, nsteps)
        end
        push!(results, (; U, N, name, nsteps, died))
    end
    return results
end
````

````
shear_layer_report (generic function with 1 method)
````

## 安定性(3次元): Taylor-Green 渦 Re = 1600

周期 `N` の立方領域(一辺 `2π L`、`L = N / 2π`)に

```math
u = U \sin(x/L) \cos(y/L) \cos(z/L), \quad v = -U \cos(x/L) \sin(y/L) \cos(z/L), \quad w = 0
```

を置く。`Re = U L / ν = 1600` では渦が引き伸ばされて乱流に遷移し、散逸率 `-dE/dt` は `t ≈ 9 L/U` で
最大になる。高次精度 CFD ワークショップ(HiOCFD)の参照データ(擬スペクトル法 512³、
`spectral_Re1600_512.gdiag`)での最大値は `0.0129 U³/L`(`t = 8.97 L/U`。`docs/references.md`)。
ここでは `N = 32`、`64` の粗い格子で、最後(`t = 20 L/U`)まで
走るか、運動エネルギーがどう減るかを見る。格子が粗いので、解像した計算とは合わない。

````julia
function tgv3d(N; collision, U = 0.05, T = Float64, backend = CPU(), lattice = D3Q27())
    L = N / 2π
    x(i) = (i - 0.5) / L
    u0(i, j, k) = (U * sin(x(i)) * cos(x(j)) * cos(x(k)), -U * cos(x(i)) * sin(x(j)) * cos(x(k)), 0.0)
    # 初期の圧力 p = (U²/16)(cos 2x + cos 2y)(cos 2z + 2)、ρ = 1 + 3p
    ρ0(i, j, k) = 1 + 3 * U^2 / 16 * (cos(2x(i)) + cos(2x(j))) * (cos(2x(k)) + 2)
    return Simulation(lattice, (N, N, N); collision, T, backend, velocity = u0, density = ρ0)
end

kinetic_energy(sim) = sum(abs2, velocity(sim)) / (2 * length(density(sim)))
````

````
kinetic_energy (generic function with 1 method)
````

無次元時刻 `t U / L` の刻み `dt` ごとの運動エネルギー `E / U²`。発散したらそこで打ち切る。

````julia
function tgv3d_history(N; collision, U = 0.05, tmax = 20, dt = 0.5, kwargs...)
    sim = tgv3d(N; collision, U, kwargs...)
    L = N / 2π
    times, energies = [0.0], [kinetic_energy(sim) / U^2]
    completed = true
    for n in 1:round(Int, tmax / dt)
        step!(sim, round(Int, n * dt * L / U) - sim.nsteps)
        e = kinetic_energy(sim) / U^2
        isfinite(e) || (completed = false; break)
        push!(times, n * dt)
        push!(energies, e)
    end
    return (; times, energies, completed, nsteps = sim.nsteps)
end

function tgv3d_report(; sizes = (32, 64), Re = 1600, U = 0.05, lattice = D3Q27(), tmax = 20, dt = 0.5,
                      operators = OPERATORS)
    println("3次元 Taylor-Green 渦: Re = $(Re)、U = $(U)、$(nameof(typeof(lattice)))、t = $(tmax) L/U まで")
    results = []
    for N in sizes, (name, make) in operators
        ν = U * N / 2π / Re
        h = tgv3d_history(N; collision = make(ν), U, lattice, tmax, dt)
        e = h.energies
        if h.completed
            # 散逸率 -dE/dt(中心差分)の最大値と、その時刻
            ε = [-(e[i+1] - e[i-1]) / (2dt) for i in 2:length(e)-1]
            εmax, imax = findmax(ε)
            # 記録した時刻のうち、tmax の 1/4、1/2、3/4、1 にいちばん近いもの
            marks = [argmin(abs.(h.times .- s * tmax)) for s in (0.25, 0.5, 0.75, 1.0)]
            @printf("N = %2d  τ = %.5f  %-21s 発散せず  E/E0: %s  最大散逸率 %.4f (t = %.1f)\n",
                    N, 3ν + 0.5, name, join((@sprintf("t=%g %.3f", h.times[i], e[i] / e[1]) for i in marks), "  "),
                    εmax, h.times[imax+1])
        else
            @printf("N = %2d  τ = %.5f  %-21s t = %.1f の後に発散(%d ステップまで)\n", N, 3ν + 0.5, name,
                    h.times[end], h.nsteps)
        end
        push!(results, (; N, name, h...))
    end
    return results
end
````

````
tgv3d_report (generic function with 1 method)
````

## 計算コスト

周期領域での MLUPS(100万節点更新/秒)。ウォームアップのあと `steps` ステップを `reps` 回計って
最良値を採る。CPU の値はスレッド数に強く依存し、ほかの処理が走っていると2〜3割ぶれる。

````julia
function mlups(lattice, dims; collision, T = Float32, backend = CPU(), steps = 50, reps = 5)
    sim = Simulation(lattice, dims; collision, T, backend)
    step!(sim, 10)
    best = minimum(@elapsed(step!(sim, steps)) for _ in 1:reps)
    return prod(dims) * steps / best / 1e6
end

function cost_report(; backend = CPU(), T = Float32,
                     cases = ((D2Q9(), (512, 512)), (D3Q27(), (96, 96, 96))), kwargs...)
    println("MLUPS($(nameof(typeof(backend)))、$(T)、Juliaのスレッド数 $(Threads.nthreads()))")
    results = []
    for (lattice, dims) in cases
        values = [mlups(lattice, dims; collision = make(0.05), T, backend, kwargs...) for (_, make) in OPERATORS]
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

- Poiseuille流れ: `CentralMoment` と `Cumulant` の誤差は regularized 系とほぼ同じで、格子幅の2乗で
  減る(n = 10 → 18 → 34 で 4.0 倍ずつ)。ただし `τ = 7/8` で丸め誤差まで合うことはなく、
  n = 18 で 2e-6 程度の差が残る(これも格子幅の2乗で減る)。流速のまわりのモーメントを緩和するので、
  速度に依存する項が入るためと考えられるが、式では確かめていない。
- Taylor-Green減衰渦: 誤差は regularized 系と同程度で、N = 64 → 128 で約 3.9 倍減る。
  実効的な粘性は指定した値と N = 64 で 0.01% まで合う。

Galilei 不変性

- 一様な流れ `U = (0.1, 0)` を重ねると、BGK では実効的な粘性が 1.5% 下がる。`Cumulant` では 0.07%。
  `U = (0.2, 0.1)` でも BGK の 7.8% に対して 1.4%。これは2次の対角成分に入れた補正の効果で、
  D2Q9 でも D3Q27 でも同じ。
- **`CentralMoment` はこの検証では良くならない。** `U = (0.1, 0)` で 2.2% 下がり、BGK より大きい
  (`RecursiveRegularized` とほぼ同じ値)。この誤差は格子速度が3値であること(3次のモーメント
  `Σ c_x³ f` が独立でない)から来ていて、モーメントを流速のまわりで取るだけでは消えない。
  誤差の大きさは `4.5 U_x²` の半分(Taylor-Green 渦の散逸の半分が x 方向の法線応力による)と
  見積もれて、`U_x = 0.1` で 2.25%。測った値と合う。

安定性

- double shear layer(Re = 30000): `CentralMoment` と `Cumulant` は、調べた6条件(U = 0.04、0.1、
  N = 64、128、256)すべてで最後まで走る。BGK は N = 64、128 で、TRT は6条件すべてで発散する。
  `Regularized` が発散する U = 0.1 の N = 128、256 でも走り切る。`RecursiveRegularized` も6条件すべてで
  走り切るので、この問題では3つの差は見えない。最後の運動エネルギーと渦度の最大値も3つでほぼ同じ
  (N = 256 では BGK とも合う)。
- 3次元 Taylor-Green 渦(Re = 1600、D3Q27、τ ≈ 0.5005〜0.501): BGK と TRT は N = 32 でも 64 でも
  途中で発散する。`Regularized`、`RecursiveRegularized`、`CentralMoment`、`Cumulant` は最後まで走る。
- 走り切った4つのうち、`CentralMoment` だけ散逸が大きい。N = 64 の `t = 10 L/U` での運動エネルギーは
  初期の 45% で、ほかの3つ(54〜55%)より低い。`Cumulant` は regularized 系とほぼ同じ値になる。
  `CentralMoment` は4次の central moment を平衡の値に戻すので、衝突後の4次の central Hermite
  モーメントに2次の非平衡成分が1次で混ざる(`Cumulant` では2次の積でしか混ざらない)。
  これが効いていると考えられるが、切り分けはしていない。
- 散逸率の最大値は、N = 64 では 0.012〜0.013 `U³/L`(`t ≈ 8.5`)。解像した計算の値(約 0.013、
  `t ≈ 9`)に近いが、格子が粗く数値的な散逸が混ざっているので、合っているとは言えない。
  N = 32 では最大値が大きく(0.014〜0.016)、時刻も早い(`t ≈ 7`)。
- 発散しないことと解が正しいことは別。エネルギーのスペクトルや渦の構造は調べていない。

計算コスト

- CPU(単精度、下の表): `CentralMoment` と `Cumulant` は BGK の8割から同程度で、`RecursiveRegularized` より
  速い。CPU の値は実行ごとに2〜3割ぶれる(ほかの処理が同時に走っている)ので、順位は確かでない。
- Metal(`cost_report(; backend = MetalBackend(), cases = ((D2Q9(), (1024, 1024)), (D3Q27(), (128, 128, 128))))`、
  この出力には含めていない)で2回測った値は、D2Q9 1024² で6つの演算子すべてが 1130〜1170 MLUPS。
  D3Q27 128³ で BGK 280、TRT 315、`Regularized` 330、`RecursiveRegularized` 298、`CentralMoment` 267、
  `Cumulant` 300 MLUPS。D3Q27 の cumulant のカーネルも問題なくコンパイルでき、速度は BGK と同程度。

## 実行

`CUMULANT_REPORT = false` としてから読み込むと、関数の定義だけを取り込める。

````julia
if !@isdefined(CUMULANT_REPORT) || CUMULANT_REPORT
    poiseuille_results = poiseuille_report()
    taylor_green_results = taylor_green_report()
    galilean_results = galilean_report()
    galilean_results_3d = galilean_report(; lattice = D3Q27())
    shear_layer_results = shear_layer_report()
    tgv3d_results = tgv3d_report()
    cost_results = cost_report()
end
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
CentralMoment         τ = 0.550  n = 10: 1.35e-02  n = 18: 3.39e-03  n = 34: 8.47e-04
CentralMoment         τ = 0.800  n = 10: 3.14e-03  n = 18: 7.84e-04  n = 34: 1.96e-04
CentralMoment         τ = 0.875  n = 10: 9.69e-06  n = 18: 2.44e-06  n = 34: 6.10e-07
CentralMoment         τ = 1.200  n = 10: 1.36e-02  n = 18: 3.39e-03  n = 34: 8.48e-04
Cumulant              τ = 0.550  n = 10: 1.35e-02  n = 18: 3.39e-03  n = 34: 8.47e-04
Cumulant              τ = 0.800  n = 10: 3.14e-03  n = 18: 7.84e-04  n = 34: 1.96e-04
Cumulant              τ = 0.875  n = 10: 9.71e-06  n = 18: 2.44e-06  n = 34: 6.12e-07
Cumulant              τ = 1.200  n = 10: 1.36e-02  n = 18: 3.39e-03  n = 34: 8.48e-04
Taylor-Green減衰渦: 速度の相対L2誤差と、実効的な粘性 / 指定した粘性(ν = 0.05)
BGK                   N = 32: 3.30e-04 (ν比 1.00033)  N = 64: 7.50e-05 (ν比 1.00007)  N = 128: 1.75e-05 (ν比 1.00002)
TRT                   N = 32: 1.76e-03 (ν比 0.99822)  N = 64: 4.51e-04 (ν比 0.99954)  N = 128: 1.13e-04 (ν比 0.99989)
Regularized           N = 32: 3.38e-04 (ν比 0.99966)  N = 64: 9.58e-05 (ν比 0.99990)  N = 128: 2.41e-05 (ν比 0.99998)
RecursiveRegularized  N = 32: 3.39e-04 (ν比 0.99966)  N = 64: 9.61e-05 (ν比 0.99990)  N = 128: 2.41e-05 (ν比 0.99998)
CentralMoment         N = 32: 3.40e-04 (ν比 0.99966)  N = 64: 9.48e-05 (ν比 0.99990)  N = 128: 2.42e-05 (ν比 0.99998)
Cumulant              N = 32: 3.31e-04 (ν比 0.99967)  N = 64: 9.25e-05 (ν比 0.99991)  N = 128: 2.37e-05 (ν比 0.99998)
一様な流れを重ねた Taylor-Green 減衰渦: 実効的な粘性 / 指定した粘性(D2Q9、N = 32、ν = 0.01)
U =                   (0.00, 0.00)  (0.05, 0.00)  (0.10, 0.00)  (0.20, 0.00)  (0.10, 0.10)  (0.20, 0.10)
BGK                        1.00007       0.99636       0.98525       0.94076       0.96952       0.92224
TRT                        0.99767       0.99584       0.99025       0.96668       0.98039       0.94960
Regularized                0.99989       0.99620       0.98513       0.94081       0.96926       0.92161
RecursiveRegularized       0.99989       0.99431       0.97755       0.91009       0.95522       0.88775
CentralMoment              0.99989       0.99430       0.97750       0.90937       0.95519       0.88732
Cumulant                   0.99989       0.99988       0.99929       0.98778       0.99827       0.98556
一様な流れを重ねた Taylor-Green 減衰渦: 実効的な粘性 / 指定した粘性(D3Q27、N = 32、ν = 0.01)
U =                   (0.00, 0.00)  (0.05, 0.00)  (0.10, 0.00)  (0.20, 0.00)  (0.10, 0.10)  (0.20, 0.10)
BGK                        1.00007       0.99636       0.98525       0.94076       0.96952       0.92224
TRT                        0.99767       0.99584       0.99025       0.96668       0.98039       0.94960
Regularized                0.99989       0.99620       0.98513       0.94081       0.96926       0.92161
RecursiveRegularized       0.99989       0.99431       0.97755       0.91009       0.95522       0.88775
CentralMoment              0.99989       0.99431       0.97751       0.90960       0.95520       0.88746
Cumulant                   0.99989       0.99988       0.99923       0.98674       0.99828       0.98501
double shear layer: Re = 30000、t = 2 N/U まで
U = 0.04  N =  64  τ = 0.50026  BGK                    1500 ステップまでに発散(予定 3200)
U = 0.04  N =  64  τ = 0.50026  TRT                    1700 ステップまでに発散(予定 3200)
U = 0.04  N =  64  τ = 0.50026  Regularized           発散せず  E/E0 = 0.9706  max|u|/U = 1.583  max|ω|N/U = 57.4
U = 0.04  N =  64  τ = 0.50026  RecursiveRegularized  発散せず  E/E0 = 0.9708  max|u|/U = 1.586  max|ω|N/U = 52.2
U = 0.04  N =  64  τ = 0.50026  CentralMoment         発散せず  E/E0 = 0.9700  max|u|/U = 1.559  max|ω|N/U = 51.6
U = 0.04  N =  64  τ = 0.50026  Cumulant              発散せず  E/E0 = 0.9699  max|u|/U = 1.549  max|ω|N/U = 52.8
U = 0.04  N = 128  τ = 0.50051  BGK                    2600 ステップまでに発散(予定 6400)
U = 0.04  N = 128  τ = 0.50051  TRT                    2600 ステップまでに発散(予定 6400)
U = 0.04  N = 128  τ = 0.50051  Regularized           発散せず  E/E0 = 0.9776  max|u|/U = 1.549  max|ω|N/U = 69.3
U = 0.04  N = 128  τ = 0.50051  RecursiveRegularized  発散せず  E/E0 = 0.9776  max|u|/U = 1.535  max|ω|N/U = 64.7
U = 0.04  N = 128  τ = 0.50051  CentralMoment         発散せず  E/E0 = 0.9774  max|u|/U = 1.542  max|ω|N/U = 64.3
U = 0.04  N = 128  τ = 0.50051  Cumulant              発散せず  E/E0 = 0.9773  max|u|/U = 1.533  max|ω|N/U = 65.1
U = 0.04  N = 256  τ = 0.50102  BGK                   発散せず  E/E0 = 0.9789  max|u|/U = 1.527  max|ω|N/U = 68.2
U = 0.04  N = 256  τ = 0.50102  TRT                    5800 ステップまでに発散(予定 12800)
U = 0.04  N = 256  τ = 0.50102  Regularized           発散せず  E/E0 = 0.9789  max|u|/U = 1.547  max|ω|N/U = 69.3
U = 0.04  N = 256  τ = 0.50102  RecursiveRegularized  発散せず  E/E0 = 0.9789  max|u|/U = 1.546  max|ω|N/U = 68.2
U = 0.04  N = 256  τ = 0.50102  CentralMoment         発散せず  E/E0 = 0.9788  max|u|/U = 1.547  max|ω|N/U = 68.2
U = 0.04  N = 256  τ = 0.50102  Cumulant              発散せず  E/E0 = 0.9788  max|u|/U = 1.547  max|ω|N/U = 68.4
U = 0.10  N =  64  τ = 0.50064  BGK                     900 ステップまでに発散(予定 1280)
U = 0.10  N =  64  τ = 0.50064  TRT                    1000 ステップまでに発散(予定 1280)
U = 0.10  N =  64  τ = 0.50064  Regularized           発散せず  E/E0 = 0.9904  max|u|/U = 2.176  max|ω|N/U = 98.6
U = 0.10  N =  64  τ = 0.50064  RecursiveRegularized  発散せず  E/E0 = 0.9696  max|u|/U = 1.590  max|ω|N/U = 49.4
U = 0.10  N =  64  τ = 0.50064  CentralMoment         発散せず  E/E0 = 0.9681  max|u|/U = 1.597  max|ω|N/U = 48.6
U = 0.10  N =  64  τ = 0.50064  Cumulant              発散せず  E/E0 = 0.9674  max|u|/U = 1.559  max|ω|N/U = 50.6
U = 0.10  N = 128  τ = 0.50128  BGK                    1300 ステップまでに発散(予定 2560)
U = 0.10  N = 128  τ = 0.50128  TRT                    1400 ステップまでに発散(予定 2560)
U = 0.10  N = 128  τ = 0.50128  Regularized            2400 ステップまでに発散(予定 2560)
U = 0.10  N = 128  τ = 0.50128  RecursiveRegularized  発散せず  E/E0 = 0.9731  max|u|/U = 1.521  max|ω|N/U = 60.6
U = 0.10  N = 128  τ = 0.50128  CentralMoment         発散せず  E/E0 = 0.9734  max|u|/U = 1.523  max|ω|N/U = 60.3
U = 0.10  N = 128  τ = 0.50128  Cumulant              発散せず  E/E0 = 0.9731  max|u|/U = 1.513  max|ω|N/U = 61.3
U = 0.10  N = 256  τ = 0.50256  BGK                   発散せず  E/E0 = 0.9736  max|u|/U = 1.562  max|ω|N/U = 62.7
U = 0.10  N = 256  τ = 0.50256  TRT                    2700 ステップまでに発散(予定 5120)
U = 0.10  N = 256  τ = 0.50256  Regularized            3000 ステップまでに発散(予定 5120)
U = 0.10  N = 256  τ = 0.50256  RecursiveRegularized  発散せず  E/E0 = 0.9737  max|u|/U = 1.583  max|ω|N/U = 62.4
U = 0.10  N = 256  τ = 0.50256  CentralMoment         発散せず  E/E0 = 0.9740  max|u|/U = 1.584  max|ω|N/U = 62.4
U = 0.10  N = 256  τ = 0.50256  Cumulant              発散せず  E/E0 = 0.9738  max|u|/U = 1.582  max|ω|N/U = 62.6
3次元 Taylor-Green 渦: Re = 1600、U = 0.05、D3Q27、t = 20 L/U まで
N = 32  τ = 0.50048  BGK                   t = 14.0 の後に発散(1477 ステップまで)
N = 32  τ = 0.50048  TRT                   t = 9.0 の後に発散(968 ステップまで)
N = 32  τ = 0.50048  Regularized           発散せず  E/E0: t=5 0.887  t=10 0.421  t=15 0.251  t=20 0.200  最大散逸率 0.0140 (t = 7.0)
N = 32  τ = 0.50048  RecursiveRegularized  発散せず  E/E0: t=5 0.887  t=10 0.423  t=15 0.251  t=20 0.203  最大散逸率 0.0139 (t = 7.0)
N = 32  τ = 0.50048  CentralMoment         発散せず  E/E0: t=5 0.841  t=10 0.335  t=15 0.179  t=20 0.121  最大散逸率 0.0155 (t = 6.5)
N = 32  τ = 0.50048  Cumulant              発散せず  E/E0: t=5 0.885  t=10 0.419  t=15 0.247  t=20 0.199  最大散逸率 0.0140 (t = 7.0)
N = 64  τ = 0.50095  BGK                   t = 16.5 の後に発散(3463 ステップまで)
N = 64  τ = 0.50095  TRT                   t = 7.0 の後に発散(1528 ステップまで)
N = 64  τ = 0.50095  Regularized           発散せず  E/E0: t=5 0.931  t=10 0.546  t=15 0.278  t=20 0.156  最大散逸率 0.0120 (t = 8.5)
N = 64  τ = 0.50095  RecursiveRegularized  発散せず  E/E0: t=5 0.931  t=10 0.547  t=15 0.279  t=20 0.160  最大散逸率 0.0119 (t = 8.5)
N = 64  τ = 0.50095  CentralMoment         発散せず  E/E0: t=5 0.913  t=10 0.454  t=15 0.219  t=20 0.115  最大散逸率 0.0126 (t = 8.5)
N = 64  τ = 0.50095  Cumulant              発散せず  E/E0: t=5 0.930  t=10 0.544  t=15 0.278  t=20 0.160  最大散逸率 0.0119 (t = 8.5)
MLUPS(POCLBackend、Float32、Juliaのスレッド数 4)
D2Q9   512×512      BGK 232  TRT 196  Regularized 196  RecursiveRegularized 166  CentralMoment 243  Cumulant 188
D3Q27  96×96×96     BGK 54  TRT 49  Regularized 47  RecursiveRegularized 36  CentralMoment 57  Cumulant 48

````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

