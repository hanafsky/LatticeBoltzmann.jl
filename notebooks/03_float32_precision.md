# Float32 の丸め誤差

Metal は単精度しか扱えないので、Float32 でどこまで正しく計算できるかがそのまま実用上の精度になる。
ここでは同じ計算を Float32 と Float64 で走らせ、その差(丸め誤差だけを取り出したもの)を測る。

分布を重みを引いた形 `h_q = f_q - w_q` で持つ(DDF shifting)前後で、この表を見比べる。

````julia
using LatticeBoltzmann
using Printf
````

## Poiseuille流れ

壁位置が厳密になる TRT(Λ = 3/16)では、離散化誤差がゼロなので解析解との差がそのまま丸め誤差になる。

````julia
function poiseuille_error(T; n = 34, umax = 0.05, nsteps = 40_000)
    op = TRT(τ = 0.8)
    H, ν = n - 2, viscosity(op)
    g = 8ν * umax / H^2
    sim = Simulation(D2Q9(), (4, n); collision = op, T, force = (g, 0),
                     solid = (i, j) -> j == 1 || j == n)
    step!(sim, nsteps)
    u = velocity(sim)
    y = (2:n-1) .- 1.5
    exact = @. g / (2ν) * y * (H - y)
    return maximum(abs, u[1, 2:n-1, 1] .- exact) / umax
end
````

````
poiseuille_error (generic function with 1 method)
````

## Taylor-Green減衰渦

速度の振幅 `u0` を小さくすると、分布の「1 に対する小さな変化」が Float32 の桁に埋もれていく。
Float64 の結果を基準に、Float32 の速度場の相対 L2 差を測る。

````julia
function taylor_green_velocity(T, N, u0; ν = 0.05, nsteps = N^2 ÷ 4)
    k = 2π / N
    sim = Simulation(D2Q9(), (N, N); collision = BGK(; ν), T,
                     density = (i, j) -> 1 - 3 * u0^2 / 4 * (cos(2k * (i - 1)) + cos(2k * (j - 1))),
                     velocity = (i, j) -> (-u0 * cos(k * (i - 1)) * sin(k * (j - 1)),
                                           u0 * sin(k * (i - 1)) * cos(k * (j - 1))))
    step!(sim, nsteps)
    return Float64.(velocity(sim))
end

function taylor_green_rounding(N, u0)
    u32 = taylor_green_velocity(Float32, N, u0)
    u64 = taylor_green_velocity(Float64, N, u0)
    return sqrt(sum(abs2, u32 .- u64) / sum(abs2, u64))
end
````

````
taylor_green_rounding (generic function with 1 method)
````

## 結果

````julia
function report()
    @printf("Poiseuille (TRT, n = 34): Float64 %.1e, Float32 %.1e\n",
            poiseuille_error(Float64), poiseuille_error(Float32))
    println("Taylor-Green: Float32 と Float64 の速度場の相対差")
    for N in (32, 64), u0 in (1e-1, 1e-2, 1e-3, 1e-4)
        @printf("  N = %3d, u0 = %.0e: %.1e\n", N, u0, taylor_green_rounding(N, u0))
    end
end

report()
````

````
Poiseuille (TRT, n = 34): Float64 3.5e-15, Float32 2.1e-05
Taylor-Green: Float32 と Float64 の速度場の相対差
  N =  32, u0 = 1e-01: 3.8e-06
  N =  32, u0 = 1e-02: 4.1e-06
  N =  32, u0 = 1e-03: 4.1e-06
  N =  32, u0 = 1e-04: 3.7e-06
  N =  64, u0 = 1e-01: 1.5e-05
  N =  64, u0 = 1e-02: 1.5e-05
  N =  64, u0 = 1e-03: 1.5e-05
  N =  64, u0 = 1e-04: 1.5e-05

````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

