# 差温キャビティを `wall_value` で解く(issue #102)

scripts/30_boussinesq_cavity.jl では、高温・低温の壁の温度を、`field.g` を各ステップの前に直接
書き換える anti-bounce-back で入れていた。今は `ScalarField` の `wall_value` で同じ境界条件を
与えられる。壁の熱流束も `boundary_flux` で読める。

確かめること:
1. 手で書き換える版(scripts/30 と同じ関数)と `wall_value` の版が、同じステップ数のあとで
   丸め誤差まで一致する。
2. `wall_value` の版で定常まで進めた Nusselt 数が、scripts/30 の表(Ra = 10⁴、H = 32 で 2.2540)
   と一致する。

````julia
using LatticeBoltzmann
using Printf

const LAT5 = D2Q5()
const QPX = findfirst(c -> c == LatticeBoltzmann.SVector(1, 0), velocities(LAT5))
const QMX = findfirst(c -> c == LatticeBoltzmann.SVector(-1, 0), velocities(LAT5))
const W5 = weights(LAT5, Float64)
````

````
(0.3333333333333333, 0.16666666666666666, 0.16666666666666666, 0.16666666666666666, 0.16666666666666666)
````

scripts/30 の手で書き換える版(そのまま写した)

````julia
function dirichlet_walls!(field, H, Th, Tc)
    g, φ0 = field.g, field.reference
    flux_hot, flux_cold = 0.0, 0.0
    for j in 2:H+1
        out = g[2, j, QMX]
        flux_hot += 2 * (W5[QMX] * (Th - φ0) - out)
        g[2, j, QMX] = -out + 2 * W5[QMX] * (Th - φ0)
        out = g[H+1, j, QPX]
        flux_cold += 2 * (W5[QPX] * (Tc - φ0) - out)
        g[H+1, j, QPX] = -out + 2 * W5[QPX] * (Tc - φ0)
    end
    return flux_hot, -flux_cold
end
````

````
dirichlet_walls! (generic function with 1 method)
````

`api = true` なら `wall_value` で、`false` なら手で書き換えて温度を与える。`nsteps` を与えれば
そのステップ数で止め、与えなければ定常(1000 ステップでの Nu の変化が 1e-7 未満)まで進める。

````julia
function cavity(Ra, H; api = true, nsteps = nothing, Pr = 0.71, U0 = 0.1, T = Float64)
    Th, Tc = 1.0, 0.0
    Tm, ΔT = (Th + Tc) / 2, Th - Tc
    ν = U0 * H * sqrt(Pr / Ra)
    κ = ν / Pr
    gβ = Ra * ν * κ / (ΔT * H^3)
    N = H + 2
    wall = (i, j) -> i == 1 || i == N || j == 1 || j == N
    T0(i, j) = Th - ΔT * (i - 1.5) / H
    F = zeros(T, N, N, 2)
    F[:, :, 2] .= [wall(i, j) ? 0.0 : gβ * (T0(i, j) - Tm) for i in 1:N, j in 1:N]
    sim = Simulation(D2Q9(), (N, N); T, collision = TRT(ν = ν), solid = wall, force = F)
    # 左の壁(i = 1)は高温、右の壁(i = N)は低温、上下の壁は断熱(nothing)
    hotcold = (i, j) -> j == 1 || j == N ? nothing : i == 1 ? Th : i == N ? Tc : nothing
    field = api ? ScalarField(sim; κ, Λ = 3 / 16, lattice = LAT5, initial = T0, reference = Tm,
                              wall_value = hotcold) :
            ScalarField(sim; κ, Λ = 3 / 16, lattice = LAT5, initial = T0, reference = Tm)
    Nu_old, Nu, n = Inf, (0.0, 0.0), 0
    while nsteps === nothing ? n < 2_000_000 : n < nsteps
        for _ in 1:1000
            φ = scalar(field)
            @. F[:, :, 2] = gβ * (φ - Tm)
            set_force!(sim, F)
            step!(sim)
            if api
                fl = boundary_flux(field)
                Nu = (sum(fl[2, :]), -sum(fl[H+1, :])) ./ (κ * ΔT)
            else
                Nu = dirichlet_walls!(field, H, Th, Tc) ./ (κ * ΔT)
            end
            step!(field, sim)
        end
        n += 1000
        nsteps === nothing && abs(Nu[1] - Nu_old) < 1e-7 && break
        Nu_old = Nu[1]
    end
    return (; Nu, steps = n, φ = scalar(field), u = velocity(sim))
end
````

````
cavity (generic function with 1 method)
````

## 1. 手で書き換える版との比較

角の節点(i = 2, j = 2 など)は、高温の壁と断熱の壁の両方に接する。`wall_value` では、リンクごとに
上流の固体節点の値を使うので、角でも高温の壁のリンクだけが温度固定になる(手で書き換える版と同じ)。

````julia
a = cavity(1e4, 32; api = true, nsteps = 5000)
b = cavity(1e4, 32; api = false, nsteps = 5000)
@printf("5000 ステップ後: 温度の差の最大 %.1e、速度の差の最大 %.1e、Nu %.10f / %.10f(API / 手書き)\n",
        maximum(abs, a.φ .- b.φ), maximum(abs, a.u .- b.u), a.Nu[1], b.Nu[1])
````

````
5000 ステップ後: 温度の差の最大 0.0e+00、速度の差の最大 0.0e+00、Nu 2.2559599734 / 2.2559599734(API / 手書き)

````

## 2. 定常の Nusselt 数

````julia
r = cavity(1e4, 32)
@printf("Ra = 1e4、H = 32: Nu(高温) = %.4f、Nu(低温) = %.4f、%d ステップ(scripts/30 は 2.2540)\n",
        r.Nu..., r.steps)
````

````
Ra = 1e4、H = 32: Nu(高温) = 2.2540、Nu(低温) = 2.2540、18000 ステップ(scripts/30 は 2.2540)

````

