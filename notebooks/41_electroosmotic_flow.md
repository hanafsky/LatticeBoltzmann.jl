```@meta
EditURL = "../scripts/41_electroosmotic_flow.jl"
```

# 平行平板の電気浸透流(issue #105)

壁の電位 `ζ` の平行平板の間に 1:1 電解質があり、壁に沿って一様な電場 `E₀` をかける。電気二重層の
電荷 `ρ_e` が `ρ_e E₀` の力を受けて流れが起きる。`NernstPlanckPoisson` の 1 番目の形(流れあり)で、
イオン、電位、流れを全部連成して解く。格子単位、`V_T = e = 1`。

## 解析解(自分で導出したもの)

流れが発達した定常状態では、x 方向の運動量の釣り合いは `μ u'' + ρ_e E₀ = 0`。Poisson
`ε ψ'' = -ρ_e` を使うと `μ u'' = ε E₀ ψ''`。壁 (`y = 0, H`) で `u = 0`、`ψ = ζ` なので

    u(y) = -(ε E₀ / μ) (ζ - ψ(y))

これは ρ_e の分布によらず(Poisson–Boltzmann でも Debye–Hückel でも)成り立つ。電気二重層が
薄い(`λ_D ≪ H`)と中央では `ψ → 0` なので、Helmholtz–Smoluchowski の速度
`u_HS = -ε ζ E₀ / μ` になる。Debye–Hückel 近似(小さい ζ)では
`ψ = ζ cosh((y - H/2)/λ) / cosh(H/(2λ))`、よって `u = u_HS (1 - cosh((y - H/2)/λ)/cosh(H/(2λ)))`。

y 方向の力 `ρ_e E_y`(電気二重層の中の電場)は圧力(浸透圧)と釣り合い、流れは起きない。

イオンは壁を通さないので総量が保存する。平衡の分布は `c_± = A_± exp(∓ψ)` で、`A_±` は総量で
決まる。初期値を溜めと平衡な分布 `c₀ exp(∓ψ_ref)`(`ψ_ref` は対称な Poisson–Boltzmann の解)に
すると `A_± ≈ c₀` になり、`ψ_ref` と直接比べられる。

````julia
using LatticeBoltzmann
using Printf
````

参照解: `ψ'' = sinh(ψ)/λ²` の 2 点境界値問題を細かい差分の Newton 法と Richardson 外挿で解く
(scripts/40_electric_double_layer.jl と同じもの)。

````julia
function thomas!(x, a, b, c, d)   ## a: 下、b: 対角、c: 上
    n = length(b)
    cp, dp = similar(b), similar(b)
    cp[1], dp[1] = c[1] / b[1], d[1] / b[1]
    for i in 2:n
        m = b[i] - a[i] * cp[i-1]
        cp[i] = c[i] / m
        dp[i] = (d[i] - a[i] * dp[i-1]) / m
    end
    x[n] = dp[n]
    for i in n-1:-1:1
        x[i] = dp[i] - cp[i] * x[i+1]
    end
    return x
end

function pb_fd(L, λ, a, b, m)
    N = round(Int, L * m)            ## 区間の数
    h = L / N
    x = range(0, L; length = N + 1)
    ψ = collect(@. a + (b - a) * x / L)
    inner = 2:N
    δ = zeros(N - 1)
    for _ in 1:100
        R = [(ψ[i-1] - 2ψ[i] + ψ[i+1]) / h^2 - sinh(ψ[i]) / λ^2 for i in inner]
        lo = fill(1 / h^2, N - 1)
        di = [-2 / h^2 - cosh(ψ[i]) / λ^2 for i in inner]
        thomas!(δ, lo, di, lo, -R)
        ψ[inner] .+= δ
        maximum(abs, δ) < 1e-14 * max(1, maximum(abs, ψ)) && break
    end
    return x, ψ
end
````

````
pb_fd (generic function with 1 method)
````

格子の節点 `x_j = j - 3/2` での参照解(`m` は偶数にして節点を格子点に載せる)

````julia
function pb_reference(L, λ, a, b; m = 64)
    _, ψ1 = pb_fd(L, λ, a, b, m)
    _, ψ2 = pb_fd(L, λ, a, b, 2m)
    ψ = (4 .* ψ2[1:2:end] .- ψ1) ./ 3
    xs = 0.5:1:L-0.5
    return [ψ[round(Int, x * m)+1] for x in xs]
end


function eo_flow(λ; Hλ = 12, ζ = 1.0, E₀ = 0.05, κ = 0.05, ν = 1 / 6, c₀ = 1e-4, T = Float64, chunk = 5000,
             maxsteps = 1_000_000, quiet = true, tol = nothing, Λ = nothing)
    H = round(Int, Hλ * λ)
    n = H + 2
    ε = 2λ^2 * c₀
    wall(i, j) = j == 1 || j == n
    ref = pb_reference(H, λ, ζ, ζ)
    sim = Simulation(D2Q9(), (1, n); T, collision = TRT(ν = ν), solid = wall, force = zeros(T, 1, n, 2))
    init(s) = (i, j) -> wall(i, j) ? c₀ : c₀ * exp(-s * ref[j-1])
    cation = ScalarField(sim; κ, Λ, reference = c₀, initial = init(1))
    anion = ScalarField(sim; κ, Λ, reference = c₀, initial = init(-1))
    poisson = PoissonSolver(sim; ε, wall_value = ζ)
    sys = NernstPlanckPoisson(sim, (cation => 1, anion => -1), poisson; applied_field = (E₀, 0.0), tol)
    uold = velocity(sim)[1, 2:n-1, 1]
    steps = 0
    while steps < maxsteps
        step!(sys, chunk)
        steps += chunk
        u = velocity(sim)[1, 2:n-1, 1]
        change = maximum(abs, u .- uold) / maximum(abs, u)
        uold = u
        quiet || @printf("  %8d steps  change %.2e\n", steps, change)
        isfinite(change) || error("diverged after $steps steps")
        change < 1e-9 && break
    end
    μ = ν    ## ρ ≈ 1
    ψ = potential(sys)[1, 2:n-1]
    uy = velocity(sim)[1, 2:n-1, 2]
    return (; H, n, ε, μ, ζ, E₀, ψ, ref, u = uold, uy, steps, sys, sim,
            cp = scalar(cation)[1, 2:n-1], cm = scalar(anion)[1, 2:n-1])
end

uref(r, ψ) = @. -(r.ε * r.E₀ / r.μ) * (r.ζ - ψ)
````

````
uref (generic function with 1 method)
````

## 1. 一つの例(λ = 4、H = 12λ = 48、ζ = 1)

````julia
r = eo_flow(4.0)
uHS = -r.ε * r.ζ * r.E₀ / r.μ
@printf("steps = %d、u_HS = %.4e、中央の速度 = %.4e(u/u_HS = %.4f)\n", r.steps, uHS,
        r.u[r.H÷2], r.u[r.H÷2] / uHS)
@printf("u と -(εE₀/μ)(ζ - ψ_sim) の差(|u_HS| で割る): %.2e\n", maximum(abs, r.u .- uref(r, r.ψ)) / abs(uHS))
@printf("u と解析解 -(εE₀/μ)(ζ - ψ_ref) の差: %.2e\n", maximum(abs, r.u .- uref(r, r.ref)) / abs(uHS))
@printf("ψ と参照解の差(ζ で割る): %.2e\n", maximum(abs, r.ψ .- r.ref) / r.ζ)
@printf("max |u_y| / |u_HS| = %.2e\n", maximum(abs, r.uy) / abs(uHS))
@printf("max |u + u_m| = %.4f\n", r.sys.max_speed)
````

````
steps = 35000、u_HS = -9.6000e-04、中央の速度 = -9.5167e-04(u/u_HS = 0.9913)
u と -(εE₀/μ)(ζ - ψ_sim) の差(|u_HS| で割る): 7.87e-03
u と解析解 -(εE₀/μ)(ζ - ψ_ref) の差: 3.78e-03
ψ と参照解の差(ζ で割る): 8.17e-03
max |u_y| / |u_HS| = 6.14e-04
max |u + u_m| = 0.0113

````

## 2. 収束(λ = 2, 4, 8, H = 12λ)

````julia
function convergence(; λs = (2.0, 4.0, 8.0), kwargs...)
    prev = (NaN, NaN)
    for λ in λs
        t = @elapsed r = eo_flow(λ; kwargs...)
        uHS = -r.ε * r.ζ * r.E₀ / r.μ
        e1 = maximum(abs, r.u .- uref(r, r.ref)) / abs(uHS)
        e2 = maximum(abs, r.ψ .- r.ref) / r.ζ
        @printf("  λ = %4.1f  u の誤差 %.3e (次数 %.2f)  ψ の誤差 %.3e (次数 %.2f)  steps %d  %.0f s\n",
                λ, e1, log2(prev[1] / e1), e2, log2(prev[2] / e2), r.steps, t)
        prev = (e1, e2)
    end
end

convergence()
````

````
  λ =  2.0  u の誤差 7.056e-03 (次数 NaN)  ψ の誤差 2.894e-02 (次数 NaN)  steps 150000  2 s
  λ =  4.0  u の誤差 3.780e-03 (次数 0.90)  ψ の誤差 8.169e-03 (次数 1.82)  steps 35000  1 s
  λ =  8.0  u の誤差 1.218e-03 (次数 1.63)  ψ の誤差 2.166e-03 (次数 1.91)  steps 120000  5 s

````

## 3. 薄い電気二重層の極限(Helmholtz–Smoluchowski)

λ = 4 格子のまま流路幅 H を広げ、中央の速度を u_HS と比べる。小さい ζ(0.25)では Debye–Hückel の
中央の値 `1 - 1/cosh(H/(2λ))` とも比べる。

````julia
function thin_layer_limit()
    println("H/λ   u_c/u_HS(sim)  1-ψ_ref(c)/ζ  1-1/cosh(H/2λ)")
    for Hλ in (2, 4, 8, 16)
        r = eo_flow(4.0; Hλ, ζ = 0.25)
        uHS = -r.ε * r.ζ * r.E₀ / r.μ
        # H が偶数なので中央は節点の間: 2 節点の平均
        uc = (r.u[r.H÷2] + r.u[r.H÷2+1]) / 2
        ψc = (r.ref[r.H÷2] + r.ref[r.H÷2+1]) / 2
        @printf("%3d   %.5f        %.5f       %.5f\n", Hλ, uc / uHS, 1 - ψc / r.ζ, 1 - 1 / cosh(Hλ / 2))
    end
end

thin_layer_limit()
````

````
H/λ   u_c/u_HS(sim)  1-ψ_ref(c)/ζ  1-1/cosh(H/2λ)
  2   0.34897        0.34816       0.35195
  4   0.73320        0.73258       0.73420
  8   0.96191        0.96314       0.96338
 16   0.99730        0.99932       0.99933

````

H/λ = 16 で sim が 0.2% 小さいのは、λ = 4 での離散化誤差(上の収束の表の u の誤差と同じ程度)。

## 4. 計算の費用

2 次元の流路(nx × 66、λ = 4、ζ = 1)で、1 ステップの時間を、流れと 2 つのイオンだけを一方向に
進めた場合(ポアソン無し)と比べる。`poisson_interval` を 1 と 10 にする。CPU の Float32。
他の計算と同じ Mac で走らせているので、交互に 3 回ずつ測り、中央値と最良を示す。

````julia
function timing(; nx = 128, ny = 66, steps = 500, T = Float32)
    λ, c₀ = 4.0, 1e-4
    wall(i, j) = j == 1 || j == ny
    function build(interval)
        sim = Simulation(D2Q9(), (nx, ny); T, collision = TRT(ν = 1 / 6), solid = wall,
                         force = zeros(T, nx, ny, 2))
        init(s) = (i, j) -> c₀ * (1 + s * 0.1 * sin(2π * i / nx))
        a = ScalarField(sim; κ = 0.05, reference = c₀, initial = init(1))
        b = ScalarField(sim; κ = 0.05, reference = c₀, initial = init(-1))
        p = PoissonSolver(sim; ε = 2λ^2 * c₀, wall_value = 1.0)
        interval == 0 && return () -> (step!(sim); step!(a, sim); step!(b, sim))
        sys = NernstPlanckPoisson(sim, (a => 1, b => -1), p; applied_field = (0.05, 0.0),
                                  poisson_interval = interval)
        return () -> step!(sys)
    end
    cases = (("流れ + 2 イオン(連成なし)", 0), ("NernstPlanckPoisson, interval 1", 1),
             ("NernstPlanckPoisson, interval 10", 10))
    runs = [build(k) for (_, k) in cases]
    foreach(f -> foreach(_ -> f(), 1:steps), runs)      ## 定常に近づけ、コンパイルも済ませる
    times = [Float64[] for _ in cases]
    for _ in 1:3, (k, f) in enumerate(runs)
        push!(times[k], @elapsed(foreach(_ -> f(), 1:steps)) / steps)
    end
    for ((name, _), t) in zip(cases, times)
        @printf("%-34s 中央値 %.3f ms/step  最良 %.3f ms/step\n", name, 1e3 * sort(t)[2], 1e3 * minimum(t))
    end
end

timing()
````

````
流れ + 2 イオン(連成なし)          中央値 0.162 ms/step  最良 0.159 ms/step
NernstPlanckPoisson, interval 1    中央値 2.392 ms/step  最良 2.348 ms/step
NernstPlanckPoisson, interval 10   中央値 0.407 ms/step  最良 0.404 ms/step

````

