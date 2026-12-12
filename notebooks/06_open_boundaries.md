# 開境界: 速度流入と圧力流出

流路の両端に開境界を置き、Poiseuille流れの解析解と比べる。
境界の節点では、regularized境界条件(Latt & Chopard 2008)で分布を作り直す。

確かめること:
1. 両端に密度(圧力)を与えると、圧力差で決まる放物線の速度分布になる
2. 流入に放物線の速度、流出に密度を与えると、同じ流れが再現され、圧力が直線的に下がる
3. 2Dと3D、二格子とesoteric pullのどちらでも動く

````julia
using LatticeBoltzmann
using Printf
````

壁は最後の軸の両端。壁面は固体節点と流体節点の中間にあるので、流路の幅は `H = n - 2`。
流れは第1軸の向き。第1軸の両端の、壁でない節点が開境界になる。

````julia
profile(y, H, umax) = 4umax * y * (H - y) / H^2

function channel(lattice, nx, n; ν = 0.1, umax = 0.02, inlet = :velocity, streaming = TwoGrid(),
                 T = Float64, collision = BGK(ν = ν), nsteps = 20_000)
    D = spacedim(lattice)
    H = n - 2
    L = nx - 1                                 # 流入の節点から流出の節点までの距離
    dims = ntuple(d -> d == 1 ? nx : d == D ? n : 4, D)
    # 放物線の流れを保つ圧力勾配: dp/dx = -8 ν umax / H²、p = δρ / 3
    Δρ = 3 * 8ν * umax / H^2 * L
    y(I) = I[D] - 1.5
    wall(I...) = I[D] == 1 || I[D] == n
    vbc(I...) = inlet == :velocity && I[1] == 1 && !wall(I...) ?
                ntuple(d -> d == 1 ? profile(y(I), H, umax) : 0.0, D) : nothing
    ρbc(I...) = wall(I...) ? nothing :
                I[1] == nx ? 1.0 :
                (inlet == :density && I[1] == 1) ? 1 + Δρ : nothing
    sim = Simulation(lattice, dims; collision, T, streaming, solid = wall,
                     velocity_bc = vbc, density_bc = ρbc)
    step!(sim, nsteps)
    u, ρ = velocity(sim), density(sim)
    mid = ntuple(d -> d == 1 ? nx ÷ 2 : d == D ? (2:n-1) : 2, D)
    ux = u[mid..., 1]
    exact = [profile(j - 1.5, H, umax) for j in 2:n-1]
    err = maximum(abs, ux .- exact) / umax
    # 中心線に沿った密度。直線からのずれを見る
    line = ntuple(d -> d == 1 ? (1:nx) : d == D ? n ÷ 2 : 2, D)
    ρline = ρ[line...]
    ρexact = [1 + Δρ * (nx - i) / L for i in 1:nx]
    perr = maximum(abs, ρline .- ρexact) / Δρ
    return (; err, perr, Δρ, sim)
end
````

````
channel (generic function with 1 method)
````

## 結果

````julia
function report()
    println("ケース                                   速度の誤差/umax   密度の誤差/Δρ")
    for (name, lat, kw) in (
            ("D2Q9  密度-密度 TwoGrid", D2Q9(), (inlet = :density,)),
            ("D2Q9  速度-密度 TwoGrid", D2Q9(), (inlet = :velocity,)),
            ("D2Q9  速度-密度 EsotericPull", D2Q9(), (inlet = :velocity, streaming = EsotericPull())),
            ("D2Q9  速度-密度 TRT", D2Q9(), (inlet = :velocity, collision = TRT(ν = 0.1))),
            ("D3Q19 速度-密度 TwoGrid", D3Q19(), (inlet = :velocity,)),
            ("D3Q27 速度-密度 EsotericPull", D3Q27(), (inlet = :velocity, streaming = EsotericPull())))
        r = channel(lat, 40, 22; kw...)
        @printf("%-38s %12.3e %15.3e\n", name, r.err, r.perr)
    end
end

function convergence()
    # 流速を格子幅に比例して下げる(diffusive scaling)。流速を固定すると、流路に沿った密度の
    # 変化による圧縮性の誤差が格子幅の1次で残り、境界条件の次数が見えない。
    println("\n格子幅収束(D2Q9、速度-密度、流路の縦横比を固定、umax ∝ 1/H)")
    for n in (10, 18, 34)
        H = n - 2
        r = channel(D2Q9(), 2H + 1, n; umax = 0.02 * 8 / H, nsteps = 40 * H^2 * 10)
        @printf("H = %2d  速度の誤差 %.3e  密度の誤差 %.3e\n", H, r.err, r.perr)
    end
end

report()
convergence()
````

````
ケース                                   速度の誤差/umax   密度の誤差/Δρ
D2Q9  密度-密度 TwoGrid                   4.515e-03       1.057e-03
D2Q9  速度-密度 TwoGrid                   2.862e-03       7.226e-03
D2Q9  速度-密度 EsotericPull              2.862e-03       7.226e-03
D2Q9  速度-密度 TRT                       2.211e-03       5.405e-03
D3Q19 速度-密度 TwoGrid                   2.862e-03       7.224e-03
D3Q27 速度-密度 EsotericPull              2.862e-03       7.226e-03

格子幅収束(D2Q9、速度-密度、流路の縦横比を固定、umax ∝ 1/H)
H =  8  速度の誤差 9.062e-03  密度の誤差 2.357e-02
H = 16  速度の誤差 2.395e-03  密度の誤差 5.751e-03
H = 32  速度の誤差 6.127e-04  密度の誤差 1.427e-03

````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

