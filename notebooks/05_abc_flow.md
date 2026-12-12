# 3Dの検証: Arnold-Beltrami-Childress (ABC) 流れ

3Dの Taylor-Green 渦には閉じた形の解が無く、検証には他の計算の参照データが要る。
ここでは代わりに、3Dで厳密解が書ける ABC 流れを使う。周期 N の立方領域、波数 k = 2π/N で

```math
\mathbf{u} = u_0 \, e^{-\nu k^2 t}
\begin{pmatrix} \sin kz + \cos ky \\ \sin kx + \cos kz \\ \sin ky + \cos kx \end{pmatrix}
```

は渦度が速度に比例する(∇×u = k u)Beltrami流れで、非線形項が勾配 ∇(|u|²/2) になるので、
非圧縮Navier-Stokes方程式の厳密解になる。圧力は p = -|u|²/2(定数を除く)。
3方向すべてに速度と勾配があるので、D3Q19 と D3Q27 の3Dの streaming と衝突を一通り試せる。

````julia
using LatticeBoltzmann
using Printf

function abc_flow(N, u0, ν, I, t)
    k = 2π / N
    x, y, z = (I .- 1) .* k
    d = u0 * exp(-ν * k^2 * t)
    return (d * (sin(z) + cos(y)), d * (sin(x) + cos(z)), d * (sin(y) + cos(x)))
end
````

````
abc_flow (generic function with 1 method)
````

時刻 t = nsteps での速度の相対L2誤差。

````julia
function abc_flow_error(lattice, N; ν, u0, nsteps, collision = BGK(; ν), T = Float64, kwargs...)
    sim = Simulation(lattice, (N, N, N); collision, T,
                     density = (I...) -> 1 - 3 * sum(abs2, abc_flow(N, u0, ν, I, 0)) / 2,
                     velocity = (I...) -> abc_flow(N, u0, ν, I, 0), kwargs...)
    step!(sim, nsteps)
    u = velocity(sim)
    num = den = 0.0
    for I in CartesianIndices((N, N, N))
        e = abc_flow(N, u0, ν, Tuple(I), nsteps)
        num += sum(abs2, ntuple(d -> u[I, d] - e[d], 3))
        den += sum(abs2, e)
    end
    return sqrt(num / den)
end
````

````
abc_flow_error (generic function with 1 method)
````

## 収束

拡散スケーリング(ν 固定、u0 ∝ 1/N、ステップ数 ∝ N²)で格子を細かくする。
N²/4 ステップで速度は exp(-ν π²) ≈ 0.61 倍に減衰する。

````julia
function convergence(; ν = 0.05, Ns = (16, 32, 64))
    for lat in (D3Q19(), D3Q27()), op in (BGK(; ν), TRT(; ν))
        @printf("%s %s\n", nameof(typeof(lat)), nameof(typeof(op)))
        prev = nothing
        for N in Ns
            t = @elapsed err = abc_flow_error(lat, N; ν, u0 = 0.08 / N, nsteps = N^2 ÷ 4, collision = op)
            @printf("  N = %3d  誤差 %.3e  比 %s  (%.1f 秒)\n", N, err,
                    prev === nothing ? "-" : string(round(prev / err, digits = 2)), t)
            prev = err
        end
    end
end

convergence()
````

````
D3Q19 BGK
  N =  16  誤差 6.203e-03  比 -  (0.6 秒)
  N =  32  誤差 1.471e-03  比 4.22  (0.3 秒)
  N =  64  誤差 3.624e-04  比 4.06  (8.9 秒)
D3Q19 TRT
  N =  16  誤差 2.229e-03  比 -  (0.1 秒)
  N =  32  誤差 6.294e-04  比 3.54  (0.2 秒)
  N =  64  誤差 1.610e-04  比 3.91  (7.6 秒)
D3Q27 BGK
  N =  16  誤差 6.202e-03  比 -  (0.9 秒)
  N =  32  誤差 1.471e-03  比 4.22  (0.3 秒)
  N =  64  誤差 3.624e-04  比 4.06  (12.4 秒)
D3Q27 TRT
  N =  16  誤差 2.237e-03  比 -  (0.6 秒)
  N =  32  誤差 6.295e-04  比 3.55  (0.4 秒)
  N =  64  誤差 1.610e-04  比 3.91  (13.7 秒)

````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

