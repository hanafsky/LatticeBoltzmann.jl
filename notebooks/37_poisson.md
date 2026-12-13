# ポアソンのソルバー(issue #104)

`-ε∇²ψ = f` を、LBM と同じ格子(節点中心、間隔 1、固体節点と halfway の壁)の上で解く。
Nernst–Planck–Poisson(#105)の電位に使う部品。

方式: 5 点(2 次元)/ 7 点(3 次元)の 2 次精度の差分を有限体積の形で書き、壁は

- 電位の固定(`wall_value`): 壁までの距離 `δ`(halfway なら 1/2)で `(ψ_I - ψ_w)/δ`
- 流束(`wall_flux`、表面電荷): `j = -ε∂ψ/∂n` が面から入る

とする。行列は対称(半)正定値なので、ヤコビ前処理付きの共役勾配法(CG)で解く。カーネルは
KernelAbstractions で書いたので GPU でもそのまま動く。

````julia
using LatticeBoltzmann
using Printf
````

## 1. 1 次元の放物線(一様な f、両端で固定)

流体の節点は `j = 2..n-1`、壁は `y = 1.5` と `y = n - 0.5`(格子単位)。厳密解は
`ψ = f y (L - y) / (2ε)`、`y = j - 1.5`、`L = n - 2`。
境界の行を手で解くと、離散解は厳密解に一様な `f/(8ε)` を足したものになる(内部の行は 2 次式に
厳密、境界の行の残差が `3f/4` で、これを `2c = f/4` が埋める)。誤差は格子幅の 2 乗で減る。

````julia
function parabola(n; ε = 2.0, f = 1e-3, T = Float64)
    solver = PoissonSolver((1, n); T, ε, solid = (i, j) -> j == 1 || j == n, wall_value = 0.0)
    ψ = zeros(T, 1, n)
    stats = solve_poisson!(solver, ψ, f)
    L = n - 2
    y = (2:n-1) .- 1.5
    exact = @. f * y * (L - y) / (2ε)
    return ψ[1, 2:n-1], exact, stats
end

for n in (10, 18, 34, 66)
    ψ, exact, stats = parabola(n)
    offset = maximum(abs, ψ .- exact .- 1e-3 / (8 * 2.0))
    err = maximum(abs, ψ .- exact) / maximum(exact)
    @printf("n = %3d  iterations = %3d  relative error = %.3e  |ψ - exact - f/8ε| = %.1e\n",
            n, stats.iterations, err, offset)
end
````

````
n =  10  iterations =   4  relative error = 1.587e-02  |ψ - exact - f/8ε| = 1.2e-18
n =  18  iterations =   8  relative error = 3.922e-03  |ψ - exact - f/8ε| = 1.4e-17
n =  34  iterations =  16  relative error = 9.775e-04  |ψ - exact - f/8ε| = 7.6e-17
n =  66  iterations =  32  relative error = 2.442e-04  |ψ - exact - f/8ε| = 4.6e-16

````

## 2. 2 次元の正弦波の積(周期領域)

`ψ = sin(kx) sin(ky)`、`k = 2π/N`、`f = 2εk² ψ`。周期領域なので固定値が無く、行列は特異
(定数が零空間)。f の平均は 0 なので取り除く量 `background` も 0 のはず。

````julia
function sines(N; ε = 1.5, T = Float64)
    k = 2π / N
    exact = [sin(k * (i - 1)) * sin(k * (j - 1)) for i in 1:N, j in 1:N]
    solver = PoissonSolver((N, N); T, ε)
    ψ = zeros(T, N, N)
    stats = solve_poisson!(solver, ψ, T.(2ε * k^2 .* exact))
    E = zeros(T, N, N, 2)
    electric_field!(E, solver, ψ)
    Ex = [-k * cos(k * (i - 1)) * sin(k * (j - 1)) for i in 1:N, j in 1:N]
    return maximum(abs, ψ .- exact), maximum(abs, E[:, :, 1] .- Ex) / k, stats
end

for N in (16, 32, 64, 128)
    eψ, eE, stats = sines(N)
    @printf("N = %3d  iterations = %4d  error ψ = %.3e  error E = %.3e  background = %.1e\n",
            N, stats.iterations, eψ, eE, stats.background)
end
````

````
N =  16  iterations =    1  error ψ = 1.295e-02  error E = 1.288e-02  background = -2.8e-19
N =  32  iterations =    1  error ψ = 3.219e-03  error E = 3.215e-03  background = -2.9e-19
N =  64  iterations =    1  error ψ = 8.036e-04  error E = 8.033e-04  background = -2.0e-20
N = 128  iterations =    1  error ψ = 2.008e-04  error E = 2.008e-04  background = 1.6e-20

````

## 3. 流束(表面電荷)の 1 次元の解

下の壁(`j = 1`)に表面電荷 `σ`(流体へ入る流束 `j = -ε∂ψ/∂n = σ`)、上の壁(`j = n`)で `ψ = 0`。
厳密解は `ψ = σ(L - y)/ε + f(L² - y²)/(2ε)`、`y = j - 1.5`。`f = 0` なら直線で、丸め誤差まで一致する。
電場 `E = σ/ε + f y/ε`。

````julia
function charged_plate(n; σ = 2e-3, f = 0.0, ε = 0.5, T = Float64)
    solver = PoissonSolver((1, n); T, ε, solid = (i, j) -> j == 1 || j == n,
                           wall_flux = (i, j) -> j == 1 ? σ : nothing,
                           wall_value = (i, j) -> j == n ? 0.0 : nothing)
    ψ = zeros(T, 1, n)
    stats = solve_poisson!(solver, ψ, f)
    E = zeros(T, 1, n, 2)
    electric_field!(E, solver, ψ)
    L = n - 2
    y = (2:n-1) .- 1.5
    exact = @. σ * (L - y) / ε + f * (L^2 - y^2) / (2ε)
    Eexact = @. σ / ε + f * y / ε
    return maximum(abs, ψ[1, 2:n-1] .- exact) / maximum(exact),
           maximum(abs, E[1, 2:n-1, 2] .- Eexact) / maximum(abs, Eexact), stats
end

for n in (10, 18, 34, 66)
    e0, E0, _ = charged_plate(n)
    e1, E1, _ = charged_plate(n; f = 1e-4)
    @printf("n = %3d  f = 0: error ψ = %.1e, E = %.1e   f ≠ 0: error ψ = %.3e, E = %.3e\n", n, e0, E0, e1, E1)
end
````

````
n =  10  f = 0: error ψ = 1.9e-15, E = 3.0e-15   f ≠ 0: error ψ = 6.873e-04, E = 1.262e-15
n =  18  f = 0: error ψ = 2.1e-15, E = 4.3e-15   f ≠ 0: error ψ = 2.855e-04, E = 3.909e-15
n =  34  f = 0: error ψ = 1.5e-14, E = 3.0e-14   f ≠ 0: error ψ = 1.095e-04, E = 9.516e-15
n =  66  f = 0: error ψ = 3.0e-14, E = 5.5e-14   f ≠ 0: error ψ = 3.767e-05, E = 1.755e-14

````

## 4. 壁の隣の電場

1 次元の放物線(1 節)の電場 `E = -f(L - 2y)/(2ε)`。壁の隣の節点の微分の取り方を比べる:

- 実装: 壁から離れる向きの流体節点 3 点の片側差分(2 次)
- 比較: 壁の値 `ψ_w` を `δ = 1/2` に置いた放物線(壁の値と節点の値を混ぜる)

離散解は厳密解に一様な `f/(8ε)` を足したものなので、片側差分はその定数を消して厳密になり、
壁の値を混ぜると `O(f)` の誤差(最大の電場 `fL/2ε` に対して `1/L`、1 次)が残るはず。

````julia
function parabola_field(n; ε = 2.0, f = 1e-3)
    solver = PoissonSolver((1, n); T = Float64, ε, solid = (i, j) -> j == 1 || j == n, wall_value = 0.0)
    ψ = zeros(1, n)
    solve_poisson!(solver, ψ, f)
    E = zeros(1, n, 2)
    electric_field!(E, solver, ψ)
    L = n - 2
    y = (2:n-1) .- 1.5
    Eexact = @. -f * (L - 2y) / (2ε)
    # the parabola through ψ_w = 0 at -1/2, ψ₂ and ψ₃ (at the first fluid node j = 2)
    mixed = -(-4 / 3 * 0 + ψ[1, 2] + ψ[1, 3] / 3)
    scale = f * L / (2ε)
    return maximum(abs, E[1, 2:n-1, 2] .- Eexact) / scale, abs(mixed - Eexact[1]) / scale
end

for n in (10, 18, 34, 66)
    e, emixed = parabola_field(n)
    @printf("n = %3d  error of E (implemented) = %.1e   with the wall value mixed in = %.3e\n", n, e, emixed)
end
````

````
n =  10  error of E (implemented) = 5.4e-16   with the wall value mixed in = 4.167e-02
n =  18  error of E (implemented) = 1.3e-15   with the wall value mixed in = 2.083e-02
n =  34  error of E (implemented) = 1.5e-15   with the wall value mixed in = 1.042e-02
n =  66  error of E (implemented) = 3.8e-15   with the wall value mixed in = 5.208e-03

````

## 5. 円と球の内部(曲がった壁)

半径 `R` の円(球)の内部で `-ε∇²ψ = f`、壁で `ψ = 0`。厳密解は `ψ = f(R² - r²)/(2Dε)`
(`D` は次元)、電場は `E = f r/(Dε)` の向きが外向き。中心は格子に揃わない位置に置く。

- 階段状の壁: 外側の節点を固体にして halfway の壁(`solid` で与える)。壁の位置が半格子まで
  ずれるので 1 次に落ちるはず
- 形状の壁: `shape = !Sphere(center, R)` で、軸方向の壁までの距離を使う(Gibou らの対称な離散化)

````julia
using LatticeBoltzmann: position
function ball(R, D; useshape, ε = 1.0, T = Float64)
    N = 2 * ceil(Int, R) + 4
    dims = ntuple(_ -> N, D)
    center = ntuple(d -> N / 2 + (0.31, 0.17, -0.23)[d], D)
    grid = Grid(dims)
    r(I) = sqrt(sum(abs2, position(grid, I) .- center))
    f = 2D * ε / R^2               # ψ(0) = 1
    solver = if useshape
        PoissonSolver(dims; T, ε, shape = !Sphere(center, R), wall_value = 0.0)
    else
        PoissonSolver(dims; T, ε, solid = (I...) -> r(CartesianIndex(I)) > R, wall_value = 0.0)
    end
    ψ = zeros(T, dims)
    stats = solve_poisson!(solver, ψ, f)
    E = zeros(T, dims..., D)
    electric_field!(E, solver, ψ)
    fluid = .!issolid(solver)
    eψ = maximum(abs(ψ[I] - f * (R^2 - r(I)^2) / (2D * ε)) for I in CartesianIndices(dims) if fluid[I])
    eE = maximum(CartesianIndices(dims)) do I
        fluid[I] || return 0.0
        x = position(grid, I) .- center
        maximum(abs(E[I, d] - f * x[d] / (D * ε)) for d in 1:D)
    end
    return eψ, eE / (f * R / (D * ε)), stats
end

for D in (2, 3), useshape in (false, true)
    println(D, "D, ", useshape ? "shape (wall distances)" : "staircase (halfway)")
    for R in (D == 2 ? (8, 16, 32, 64) : (6, 12, 24))
        eψ, eE, stats = ball(R, D; useshape)
        @printf("  R = %3d  iterations = %4d  error ψ = %.3e  error E = %.3e\n", R, stats.iterations, eψ, eE)
    end
end
````

````
2D, staircase (halfway)
  R =   8  iterations =   56  error ψ = 7.011e-02  error E = 4.483e-01
  R =  16  iterations =  107  error ψ = 3.492e-02  error E = 4.808e-01
  R =  32  iterations =  195  error ψ = 1.848e-02  error E = 4.959e-01
  R =  64  iterations =  384  error ψ = 9.935e-03  error E = 5.265e-01
2D, shape (wall distances)
  R =   8  iterations =   52  error ψ = 3.594e-03  error E = 1.480e-02
  R =  16  iterations =   90  error ψ = 9.265e-04  error E = 6.132e-03
  R =  32  iterations =  172  error ψ = 2.271e-04  error E = 3.634e-03
  R =  64  iterations =  330  error ψ = 5.857e-05  error E = 1.893e-03
3D, staircase (halfway)
  R =   6  iterations =   45  error ψ = 7.368e-02  error E = 4.839e-01
  R =  12  iterations =   85  error ψ = 3.990e-02  error E = 4.956e-01
  R =  24  iterations =  148  error ψ = 2.423e-02  error E = 5.062e-01
3D, shape (wall distances)
  R =   6  iterations =   41  error ψ = 6.346e-03  error E = 2.451e-02
  R =  12  iterations =   75  error ψ = 1.611e-03  error E = 1.165e-02
  R =  24  iterations =  142  error ψ = 4.083e-04  error E = 6.087e-03

````

## 6. 曲がった壁の表面電荷

`wall_flux` は階段の面ごとに単位面積で数えるので、円の周りの面の数は周長 `2πR` より多い
(面の数 / 周長 → 4/π ≈ 1.27)。全電荷が大事なら面あたりの値を割り引いて与える。

````julia
for R in (8, 16, 32, 64)
    N = 2R + 4
    c = (N / 2 + 0.31, N / 2 + 0.17)
    solid = [hypot(i - 0.5 - c[1], j - 0.5 - c[2]) <= R for i in 1:N, j in 1:N]
    faces = sum(solid[i, j] != solid[mod1(i + 1, N), j] for i in 1:N, j in 1:N) +
            sum(solid[i, j] != solid[i, mod1(j + 1, N)] for i in 1:N, j in 1:N)
    @printf("R = %3d  faces / circumference = %.4f  (4/π = %.4f)\n", R, faces / (2π * R), 4 / π)
end
````

````
R =   8  faces / circumference = 1.2732  (4/π = 1.2732)
R =  16  faces / circumference = 1.2732  (4/π = 1.2732)
R =  32  faces / circumference = 1.2732  (4/π = 1.2732)
R =  64  faces / circumference = 1.2732  (4/π = 1.2732)

````

## 7. 周期領域で f の平均が 0 でないとき

固定値の無い(特異な)問題では、f の平均を取り除いて解く(一様な中和の背景電荷。フーリエの
ソルバーで k = 0 の成分を落とすのと同じ)。取り除いた量は `background` で返り、ψ の平均は 0。

````julia
let N = 32, k = 2π / 32, ε = 1.0
    exact = [sin(k * (i - 1)) * cos(2k * (j - 1)) for i in 1:N, j in 1:N]
    f = 5ε * k^2 .* exact          # discrete: not exact, but the mean is zero
    s = PoissonSolver((N, N); T = Float64, ε)
    ψ1, ψ2 = zeros(N, N), zeros(N, N)
    st1 = solve_poisson!(s, ψ1, f)
    st2 = solve_poisson!(s, ψ2, f .+ 0.25)
    @printf("background = %.3e (0.25 added), max |ψ(f + 0.25) - ψ(f)| = %.1e, mean ψ = %.1e\n",
            st2.background, maximum(abs, ψ2 .- ψ1), sum(ψ2) / N^2)
end
````

````
background = 2.500e-01 (0.25 added), max |ψ(f + 0.25) - ψ(f)| = 2.2e-16, mean ψ = 4.9e-19

````

## 8. 反復回数と時間

四方を固定値の壁で囲んだ箱(2 次元 `N²`、3 次元 `N³`)で、滑らかな f を初期値 0 から解く。
共役勾配法の反復回数は条件数の平方根、つまり一辺の節点数に比例して増えるはず。

続いて「前のステップの解を初期値にする」場合: f を相対的に `δ` だけ変えて解き直す
(Nernst–Planck–Poisson では 1 ステップでのイオン濃度の変化が小さい)。

````julia
function box_problem(N, D; T = Float64)
    dims = ntuple(_ -> N + 2, D)
    wall(I) = any(i -> i == 1 || i == N + 2, Tuple(I))
    k = 2π / N
    f = [T(1e-3 * (1 + sin(k * I[1]) * cos(k * I[2]) + 0.3 * cos(3k * I[D]))) for I in CartesianIndices(dims)]
    solver = PoissonSolver(dims; T, solid = (I...) -> wall(CartesianIndex(I)), wall_value = 0.0)
    return solver, f
end

println("threads = ", Threads.nthreads())
for (D, Ns) in ((2, (32, 64, 128, 256, 512)), (3, (16, 32, 64, 128))), T in (Float64, Float32)
    println(D, "D ", T)
    for N in Ns
        solver, f = box_problem(N, D; T)
        ψ = zeros(T, size(solver))
        solve_poisson!(solver, copy(ψ), f)                       # compile
        t = @elapsed (stats = solve_poisson!(solver, ψ, f))
        # the next "time step": f changed by a relative 1e-3 and 1e-2
        warm = map((1e-3, 1e-2)) do δ
            f2 = f .* T.(1 .+ δ .* sin.(0.1 .* reshape(1:length(f), size(f))))
            ψ2 = copy(ψ)
            tw = @elapsed (st = solve_poisson!(solver, ψ2, f2))
            (st.iterations, tw)
        end
        @printf("  N = %4d  cold: %5d iterations, %8.3f s (%.2f μs per iteration and 1000 nodes)  warm (δ = 1e-3): %4d, %7.3f s  (δ = 1e-2): %4d, %7.3f s  converged = %s\n",
                N, stats.iterations, t, 1e6 * t / stats.iterations / (length(f) / 1000), warm[1]..., warm[2]...,
                stats.converged)
    end
end
````

````
threads = 4
2D Float64
  N =   32  cold:   103 iterations,    0.001 s (12.44 μs per iteration and 1000 nodes)  warm (δ = 1e-3):   75,   0.001 s  (δ = 1e-2):   83,   0.000 s  converged = true
  N =   64  cold:   198 iterations,    0.004 s (5.09 μs per iteration and 1000 nodes)  warm (δ = 1e-3):  180,   0.004 s  (δ = 1e-2):  198,   0.005 s  converged = true
  N =  128  cold:   384 iterations,    0.028 s (4.28 μs per iteration and 1000 nodes)  warm (δ = 1e-3):  338,   0.025 s  (δ = 1e-2):  373,   0.027 s  converged = true
  N =  256  cold:   769 iterations,    0.166 s (3.24 μs per iteration and 1000 nodes)  warm (δ = 1e-3):  536,   0.114 s  (δ = 1e-2):  635,   0.130 s  converged = true
  N =  512  cold:  1545 iterations,    1.576 s (3.86 μs per iteration and 1000 nodes)  warm (δ = 1e-3):  570,   0.634 s  (δ = 1e-2):  951,   0.973 s  converged = true
2D Float32
  N =   32  cold:    81 iterations,    0.001 s (5.75 μs per iteration and 1000 nodes)  warm (δ = 1e-3):   28,   0.000 s  (δ = 1e-2):   53,   0.000 s  converged = true
  N =   64  cold:   164 iterations,    0.005 s (6.35 μs per iteration and 1000 nodes)  warm (δ = 1e-3):  123,   0.003 s  (δ = 1e-2):  140,   0.004 s  converged = true
  N =  128  cold:   333 iterations,    0.025 s (4.46 μs per iteration and 1000 nodes)  warm (δ = 1e-3):  203,   0.015 s  (δ = 1e-2):  266,   0.020 s  converged = true
  N =  256  cold:  1162 iterations,    0.239 s (3.09 μs per iteration and 1000 nodes)  warm (δ = 1e-3):  442,   0.090 s  (δ = 1e-2):  451,   0.093 s  converged = true
  N =  512  cold:  2440 iterations,    1.794 s (2.78 μs per iteration and 1000 nodes)  warm (δ = 1e-3):  953,   0.688 s  (δ = 1e-2):  953,   0.695 s  converged = true
3D Float64
  N =   16  cold:    62 iterations,    0.002 s (6.17 μs per iteration and 1000 nodes)  warm (δ = 1e-3):   47,   0.002 s  (δ = 1e-2):   53,   0.002 s  converged = true
  N =   32  cold:   127 iterations,    0.020 s (4.05 μs per iteration and 1000 nodes)  warm (δ = 1e-3):   40,   0.007 s  (δ = 1e-2):   66,   0.011 s  converged = true
  N =   64  cold:   255 iterations,    0.321 s (4.37 μs per iteration and 1000 nodes)  warm (δ = 1e-3):  156,   0.197 s  (δ = 1e-2):  183,   0.230 s  converged = true
  N =  128  cold:   512 iterations,    3.719 s (3.31 μs per iteration and 1000 nodes)  warm (δ = 1e-3):  347,   2.495 s  (δ = 1e-2):  404,   2.959 s  converged = true
3D Float32
  N =   16  cold:    51 iterations,    0.002 s (6.01 μs per iteration and 1000 nodes)  warm (δ = 1e-3):   21,   0.001 s  (δ = 1e-2):   34,   0.001 s  converged = true
  N =   32  cold:   105 iterations,    0.018 s (4.28 μs per iteration and 1000 nodes)  warm (δ = 1e-3):   27,   0.005 s  (δ = 1e-2):   28,   0.005 s  converged = true
  N =   64  cold:   214 iterations,    0.219 s (3.56 μs per iteration and 1000 nodes)  warm (δ = 1e-3):   83,   0.085 s  (δ = 1e-2):   94,   0.096 s  converged = true
  N =  128  cold:   433 iterations,    2.693 s (2.83 μs per iteration and 1000 nodes)  warm (δ = 1e-3):  191,   1.177 s  (δ = 1e-2):  220,   1.410 s  converged = true

````

## 9. 比較: 拡散の LBM を定常まで回す(擬似時間の緩和)

1 節の放物線を `ScalarField`(D2Q5、TRT `Λ = 1/4`、`κ = 1/6`)の生成項と固定値の壁で、定常に
なるまで回す。必要なステップ数は `L²/κ` に比例し、共役勾配法の反復回数(`L/2`)よりずっと多い。

````julia
function lbm_relaxation(n; f = 1e-3)
    field = ScalarField(D2Q5(), (1, n); κ = 1 / 6, Λ = 1 / 4, T = Float64, solid = (i, j) -> j == 1 || j == n,
                        wall_value = 0.0, source = f)
    L = n - 2
    exact = [f * (j - 1.5) * (L - (j - 1.5)) / (2 / 6) for j in 2:n-1]   # κ ∇²φ = -f
    # until the error is 1e-6 of the maximum away from the steady state of the LBM itself
    final = scalar(step!(ScalarField(D2Q5(), (1, n); κ = 1 / 6, Λ = 1 / 4, T = Float64,
                                     solid = (i, j) -> j == 1 || j == n, wall_value = 0.0, source = f), 400 * n^2))
    steps = 0
    while maximum(abs, scalar(field) .- final) > 1e-6 * maximum(final)
        step!(field, 10)
        steps += 10
    end
    return steps, maximum(abs, final[1, 2:n-1] .- exact) / maximum(exact)
end

for n in (18, 34, 66)
    steps, err = lbm_relaxation(n)
    solver = PoissonSolver((1, n); T = Float64, solid = (i, j) -> j == 1 || j == n, wall_value = 0.0)
    stats = solve_poisson!(solver, zeros(1, n), 1e-3; tol = 1e-6)
    @printf("n = %3d  LBM: %6d steps to 1e-6 of its steady state (error of that state %.1e)   CG: %3d iterations\n",
            n, steps, err, stats.iterations)
end
````

````
n =  18  LBM:   2160 steps to 1e-6 of its steady state (error of that state 1.3e-03)   CG:   8 iterations
n =  34  LBM:   8620 steps to 1e-6 of its steady state (error of that state 3.3e-04)   CG:  16 iterations
n =  66  LBM:  34490 steps to 1e-6 of its steady state (error of that state 8.1e-05)   CG:  32 iterations

````

## 10. 単精度で残差がどこまで下がるか

単精度では `A ψ` の計算の丸め(`ε_mach · 2D · |ψ|` 程度)より残差を小さくできない。
倍精度の解を単精度に丸めたもの(単精度で表せる最良の解)の残差を測ると、`‖r‖/‖b‖` は格子が
大きいほど(条件数 ∝ N² とともに)大きくなる。一方 `‖r‖ / (ε_mach · 2D · ‖ψ‖)` はほぼ一定のはず。
停止の判定はこの丸めの床を足した `‖r‖ ≤ tol ‖b‖ + 4 ε_mach · 2D · ‖ψ‖` にする。単精度で解いた ψ の誤差
(倍精度の解との差)も見る。

````julia
const LB = LatticeBoltzmann
for (D, N) in ((2, 64), (2, 128), (2, 256), (2, 512), (3, 32), (3, 64), (3, 128))
    s64, f64 = box_problem(N, D; T = Float64)
    x64 = zeros(size(s64))
    solve_poisson!(s64, x64, f64; tol = 1e-12)
    s32, f32 = box_problem(N, D; T = Float32)
    copyto!(s32.x, Float32.(x64))
    LB._poisson_load!(s32.b, f32)
    LB.poisson_rhs_kernel!(s32.backend)(s32.b, s32.x, s32.flags, s32.bwall, inv(s32.ε); ndrange = size(s32))
    bn = sqrt(LB._poisson_dot(s32, s32.b, s32.b))
    LB._poisson_residual!(s32)
    rn = sqrt(LB._poisson_dot(s32, s32.r, s32.r))
    xn = sqrt(LB._poisson_dot(s32, s32.x, s32.x))
    # the single-precision solve itself, against the double-precision solution
    ψ32 = zeros(Float32, size(s32))
    st = solve_poisson!(s32, ψ32, f32)
    @printf("%dD N = %4d  rounded solution: ‖r‖/‖b‖ = %.2e, ‖r‖/(ε_mach 2D ‖ψ‖) = %.2f   Float32 solve: %4d iterations, converged = %s, residual = %.1e, max error / max ψ = %.1e\n",
            D, N, rn / bn, rn / (eps(Float32) * 2D * xn), st.iterations, st.converged, st.residual,
            maximum(abs, ψ32 .- x64) / maximum(abs, x64))
end
````

````
2D N =   64  rounded solution: ‖r‖/‖b‖ = 2.90e-05, ‖r‖/(ε_mach 2D ‖ψ‖) = 0.40   Float32 solve:  164 iterations, converged = true, residual = 1.9e-04, max error / max ψ = 1.1e-06
2D N =  128  rounded solution: ‖r‖/‖b‖ = 1.16e-04, ‖r‖/(ε_mach 2D ‖ψ‖) = 0.41   Float32 solve:  333 iterations, converged = true, residual = 1.1e-03, max error / max ψ = 1.5e-06
2D N =  256  rounded solution: ‖r‖/‖b‖ = 4.57e-04, ‖r‖/(ε_mach 2D ‖ψ‖) = 0.40   Float32 solve: 1162 iterations, converged = true, residual = 1.6e-03, max error / max ψ = 2.7e-06
2D N =  512  rounded solution: ‖r‖/‖b‖ = 1.83e-03, ‖r‖/(ε_mach 2D ‖ψ‖) = 0.40   Float32 solve: 2440 iterations, converged = true, residual = 8.3e-03, max error / max ψ = 8.7e-06
3D N =   32  rounded solution: ‖r‖/‖b‖ = 8.07e-06, ‖r‖/(ε_mach 2D ‖ψ‖) = 0.48   Float32 solve:  105 iterations, converged = true, residual = 3.5e-05, max error / max ψ = 8.1e-07
3D N =   64  rounded solution: ‖r‖/‖b‖ = 3.15e-05, ‖r‖/(ε_mach 2D ‖ψ‖) = 0.48   Float32 solve:  214 iterations, converged = true, residual = 1.9e-04, max error / max ψ = 1.8e-06
3D N =  128  rounded solution: ‖r‖/‖b‖ = 1.25e-04, ‖r‖/(ε_mach 2D ‖ψ‖) = 0.48   Float32 solve:  433 iterations, converged = true, residual = 1.0e-03, max error / max ψ = 3.4e-06

````

## 11. 単精度での `tol` と ψ の誤差

残差が小さくても、滑らかな成分は `1/λ_min ∝ N²` 倍されて ψ の誤差になる。壁の固定値が右辺の
大部分を占める問題(球の電極、上の壁に表面電荷、下の壁で 0)で、単精度の `tol` と ψ の誤差
(倍精度で `tol = 1e-12` まで解いたものとの差)を比べる。

````julia
function electrode_box(N, D, T)
    dims = ntuple(_ -> N, D)
    shape = Sphere(ntuple(d -> N / 2 + 0.3 * d, D), N / 6)
    PoissonSolver(dims; T, shape, solid = (I...) -> I[D] == 1 || I[D] == N,
                  wall_value = (I...) -> I[D] == 1 ? 0.0 : I[D] == N ? nothing : 1.0,
                  wall_flux = (I...) -> I[D] == N ? 2e-3 : nothing)
end

for (D, N) in ((2, 48), (2, 128), (3, 24), (3, 64))
    dims = ntuple(_ -> N, D)
    f = [1f-3 * (1 + sin(0.3f0 * I[1]) * cos(0.2f0 * I[D])) for I in CartesianIndices(dims)]
    ψ64 = zeros(dims)
    solve_poisson!(electrode_box(N, D, Float64), ψ64, f; tol = 1e-12)
    s32 = electrode_box(N, D, Float32)
    print("$(D)D N = $N:")
    for tol in (1e-4, 1e-5, 1e-6, 1e-7, 1e-8)
        ψ = zeros(Float32, dims)
        st = solve_poisson!(s32, ψ, f; tol)
        @printf("  tol %.0e: %4d it, error %.1e;", tol, st.iterations, maximum(abs, ψ .- ψ64) / maximum(abs, ψ64))
    end
    println()
end
````

````
2D N = 48:  tol 1e-04:   88 it, error 2.1e-03;  tol 1e-05:  101 it, error 3.7e-04;  tol 1e-06:  121 it, error 1.8e-05;  tol 1e-07:  133 it, error 1.8e-06;  tol 1e-08:  144 it, error 1.1e-06;
2D N = 128:  tol 1e-04:  218 it, error 5.6e-03;  tol 1e-05:  253 it, error 4.4e-04;  tol 1e-06:  307 it, error 4.0e-05;  tol 1e-07:  339 it, error 4.5e-06;  tol 1e-08:  484 it, error 9.3e-06;
3D N = 24:  tol 1e-04:   47 it, error 3.3e-02;  tol 1e-05:   62 it, error 3.0e-03;  tol 1e-06:   74 it, error 1.4e-04;  tol 1e-07:   86 it, error 3.3e-05;  tol 1e-08:  100 it, error 2.2e-06;
3D N = 64:  tol 1e-04:  134 it, error 2.4e-02;  tol 1e-05:  169 it, error 2.8e-03;  tol 1e-06:  200 it, error 1.4e-04;  tol 1e-07:  227 it, error 1.3e-05;  tol 1e-08:  251 it, error 2.2e-06;

````

