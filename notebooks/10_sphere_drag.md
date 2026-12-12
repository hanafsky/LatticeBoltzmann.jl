# 球の抗力: 単純立方格子に並んだ球を過ぎる遅い流れ

周期領域に球を1つ置いて外力で流すと、単純立方格子に並んだ球の列を過ぎる流れになる。
遅い流れ(Stokes流れ)では、球にかかる力は

    F = 6π μ a U K(φ)

と書ける。`a` は球の半径、`U` は領域全体(球の中は速度ゼロ)で平均した流速、`φ` は球の体積分率。
`K` は孤立した球(Stokes の抵抗則)からのずれで、Zick & Homsy (1982) が数値的に求めている。

| φ     | K     |
|-------|-------|
| 0.027 | 2.008 |
| 0.064 | 2.810 |
| 0.125 | 4.292 |
| 0.216 | 7.442 |

この表は記憶から書き、Zick & Homsy の Table 2 を転載したコード
(https://basilisk.fr/sandbox/ghigo/src/test-stokes/spheres.c)と一致する、とコードレビューで報告を受けた。
転載元も原論文も、自分では照合していない。φ が小さいところでは Hasimoto (1959) の
展開 1/K = 1 − 1.7601 φ^(1/3) + φ − 1.5593 φ² と合う(φ = 0.027 で K = 2.009)。

````julia
using LatticeBoltzmann
using Printf

const ZICK_HOMSY = ((0.027, 2.008), (0.064, 2.810), (0.125, 4.292), (0.216, 7.442))

hasimoto(φ) = 1 / (1 - 1.7601 * cbrt(φ) + φ - 1.5593 * φ^2)
````

````
hasimoto (generic function with 1 method)
````

## 計算

一辺 `L` の周期領域に、体積分率が `φ` になる半径の球を置く。外力 `g` は流体だけにかかるが、
流れの場は平均の圧力勾配 `g` で流す場合と同じで、そのとき球が受ける力は `g L³`
(圧力勾配が球の体積にかける分を含む)。文献の `F` はこの力なので、

    K = g L³ / (6π ν a U)

で比べる。あわせて、momentum exchange で求めた力が `g × (流体の体積)` とつり合うことも見る。

````julia
function sphere_array(L, φ; interpolated = true, T = Float64, backend = CPU(), ν = 1 / 6,
                      offset = (0.3, 0.2, 0.4), tol = 1e-7)
    a = L * cbrt(3φ / (4π))
    g = 1e-6 * ν / a                             # U が 1e-4 程度になる大きさ(Re ≪ 1)
    shape = Sphere(L / 2 .+ offset, a)
    sim = Simulation(D3Q19(), (L, L, L); collision = TRT(ν = ν), T, backend, force = (g, 0, 0),
                     shape, interpolated)
    # 平均流速が変わらなくなるまで進める
    U = 0.0
    while true
        step!(sim, 500)
        Unew = sum(view(velocity(sim), :, :, :, 1)) / L^3
        converged = abs(Unew - U) < tol * abs(Unew)
        U = Unew
        (converged || sim.nsteps >= 200_000) && break
    end
    solid = issolid(sim)
    F = wall_force(sim, solid)
    K = g * L^3 / (6π * ν * a * U)
    return (; K, U, a, Re = 2a * U / ν, balance = F[1] / (g * count(!, solid)),
            φgrid = count(solid) / L^3, nsteps = sim.nsteps)
end

function sphere_report(; sizes = (16, 32), kwargs...)
    println("単純立方格子の球の抗力(K = F / 6πμaU)")
    results = []
    for (φ, Kref) in ZICK_HOMSY, L in sizes, interpolated in (false, true)
        r = sphere_array(L, φ; interpolated, kwargs...)
        @printf("φ = %.3f  L = %2d (a = %5.2f)  %-7s  K = %.4f  参照 %.3f  差 %+.2f%%  力のつり合い %.6f  (%d steps)\n",
                φ, L, r.a, interpolated ? "補間" : "halfway", r.K, Kref, 100 * (r.K / Kref - 1),
                r.balance, r.nsteps)
        push!(results, (; φ, L, interpolated, Kref, r...))
    end
    return results
end
````

````
sphere_report (generic function with 1 method)
````

## 結果の読み方

`sizes = (16, 32, 48)` で計算した、参照値との差(CPU、倍精度)。

| φ     | 壁      | L = 16 | L = 32 | L = 48 |
|-------|---------|--------|--------|--------|
| 0.027 | halfway | −1.25% | +0.87% | +1.09% |
| 0.027 | 補間    | −4.55% | −1.11% | −0.47% |
| 0.064 | halfway | +1.80% | +1.50% | +1.31% |
| 0.064 | 補間    | −3.10% | −0.78% | −0.34% |
| 0.125 | halfway | +1.74% | +1.87% | +1.52% |
| 0.125 | 補間    | −2.92% | −0.77% | −0.33% |
| 0.216 | halfway | +1.58% | +2.35% | +2.00% |
| 0.216 | 補間    | −3.37% | −0.80% | −0.34% |

- 補間bounce-backは、格子を細かくすると参照値に近づく。L を2倍にすると差が約4分の1、
  1.5倍で約2.3分の1になり、格子幅の2次に近い。
- halfwayは球の表面が階段状になり、差が1〜2%のまま減らない。
- momentum exchange で求めた力は、どの条件でも外力の合計と6桁まで一致する。
- 既定の `sizes = (16, 32)` は約1分半、L = 48 を加えると約8分半かかる。

````julia
sphere_results = sphere_report()
nothing   # 表示は上の出力だけにする
````

````
単純立方格子の球の抗力(K = F / 6πμaU)
φ = 0.027  L = 16 (a =  2.98)  halfway  K = 1.9829  参照 2.008  差 -1.25%  力のつり合い 1.000000  (4500 steps)
φ = 0.027  L = 16 (a =  2.98)  補間     K = 1.9166  参照 2.008  差 -4.55%  力のつり合い 1.000000  (4500 steps)
φ = 0.027  L = 32 (a =  5.96)  halfway  K = 2.0255  参照 2.008  差 +0.87%  力のつり合い 1.000000  (15500 steps)
φ = 0.027  L = 32 (a =  5.96)  補間     K = 1.9858  参照 2.008  差 -1.11%  力のつり合い 1.000000  (15500 steps)
φ = 0.064  L = 16 (a =  3.97)  halfway  K = 2.8606  参照 2.810  差 +1.80%  力のつり合い 1.000000  (3000 steps)
φ = 0.064  L = 16 (a =  3.97)  補間     K = 2.7228  参照 2.810  差 -3.10%  力のつり合い 1.000000  (3000 steps)
φ = 0.064  L = 32 (a =  7.94)  halfway  K = 2.8522  参照 2.810  差 +1.50%  力のつり合い 1.000000  (9500 steps)
φ = 0.064  L = 32 (a =  7.94)  補間     K = 2.7880  参照 2.810  差 -0.78%  力のつり合い 1.000000  (10000 steps)
φ = 0.125  L = 16 (a =  4.96)  halfway  K = 4.3665  参照 4.292  差 +1.74%  力のつり合い 1.000000  (2000 steps)
φ = 0.125  L = 16 (a =  4.96)  補間     K = 4.1665  参照 4.292  差 -2.92%  力のつり合い 1.000000  (2000 steps)
φ = 0.125  L = 32 (a =  9.93)  halfway  K = 4.3725  参照 4.292  差 +1.87%  力のつり合い 1.000000  (6000 steps)
φ = 0.125  L = 32 (a =  9.93)  補間     K = 4.2591  参照 4.292  差 -0.77%  力のつり合い 1.000000  (6500 steps)
φ = 0.216  L = 16 (a =  5.96)  halfway  K = 7.5593  参照 7.442  差 +1.58%  力のつり合い 1.000000  (1500 steps)
φ = 0.216  L = 16 (a =  5.96)  補間     K = 7.1909  参照 7.442  差 -3.37%  力のつり合い 1.000000  (1500 steps)
φ = 0.216  L = 32 (a = 11.91)  halfway  K = 7.6170  参照 7.442  差 +2.35%  力のつり合い 1.000000  (4000 steps)
φ = 0.216  L = 32 (a = 11.91)  補間     K = 7.3823  参照 7.442  差 -0.80%  力のつり合い 1.000000  (4000 steps)

````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

