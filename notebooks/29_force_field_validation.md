# 節点ごとの外力の検証(issue #101)

`Simulation(...; force = ...)` が、一様な外力(タプル)に加えて、形 `(dims..., D)` の配列と、
添字を受けてタプルを返す関数を受け付けるようにした。外力は一様な場合と同じ Guo の外力項で入り、
`velocity(sim)` は節点の外力で半ステップずらした速度 `ρu = Σ c f + F/2` を返す。

ここでは

1. 一様な外力を配列で与えると、タプルで与えた計算とビット単位で一致すること
2. 場所によって変わる外力で解析解のある流れ(Kolmogorov 流れ)で2次収束すること

を確かめる。Boussinesq 近似の熱対流は scripts/30_boussinesq_cavity.jl。

````julia
using LatticeBoltzmann
using Printf
````

## 1. 一様な外力を配列で与える

上下を壁にした流路に一様な外力。同じ値を配列で与えた計算と、40 ステップ後の速度・密度を
ビット単位で比べる(`0.0` と `-0.0` も区別する)。衝突演算子、streaming、精度を変えて調べる。
本体のテスト(test/force_field.jl)では、動く壁、スポンジ層、多孔度、補間 bounce-back、
`set_force!`、MPI の分割(`LocalExchange`)も同じように比べている。

````julia
bitequal(a, b) = all(reinterpret(UInt8, vec(a)) .== reinterpret(UInt8, vec(b)))

function uniform_vs_array(lat, op, streaming, T; n = 16, steps = 40)
    D = spacedim(lat)
    dims = (ntuple(_ -> 6, D - 1)..., n)
    F = ntuple(d -> d == 1 ? 1e-5 : 1e-7 * d, D)
    Farr = cat((fill(T(F[d]), dims) for d in 1:D)...; dims = D + 1)
    kw = (; collision = op, streaming, T, solid = (I...) -> I[end] == 1 || I[end] == n)
    ref = step!(Simulation(lat, dims; force = F, kw...), steps)
    arr = step!(Simulation(lat, dims; force = Farr, kw...), steps)
    return bitequal(velocity(ref), velocity(arr)) && bitequal(density(ref), density(arr))
end

bitcases = [(D2Q9(), BGK(ν = 0.05)), (D2Q9(), TRT(ν = 0.05)), (D2Q9(), Regularized(ν = 0.05)),
         (D2Q9(), RecursiveRegularized(ν = 0.05)), (D2Q9(), CentralMoment(ν = 0.05)),
         (D2Q9(), Cumulant(ν = 0.05)), (D2Q9(), Smagorinsky(TRT(ν = 0.01))), (D2Q9(), WALE(TRT(ν = 0.01))),
         (D3Q19(), TRT(ν = 0.05)), (D3Q27(), Cumulant(ν = 0.05))]
for (lat, op) in bitcases, streaming in (TwoGrid(), EsotericPull()), T in (Float32, Float64)
    ok = uniform_vs_array(lat, op, streaming, T)
    @printf("%-6s %-22s %-13s %-8s bitwise equal: %s\n", nameof(typeof(lat)), nameof(typeof(op)),
            nameof(typeof(streaming)), T, ok)
end
````

````
D2Q9   BGK                    TwoGrid       Float32  bitwise equal: true
D2Q9   BGK                    TwoGrid       Float64  bitwise equal: true
D2Q9   BGK                    EsotericPull  Float32  bitwise equal: true
D2Q9   BGK                    EsotericPull  Float64  bitwise equal: true
D2Q9   TRT                    TwoGrid       Float32  bitwise equal: true
D2Q9   TRT                    TwoGrid       Float64  bitwise equal: true
D2Q9   TRT                    EsotericPull  Float32  bitwise equal: true
D2Q9   TRT                    EsotericPull  Float64  bitwise equal: true
D2Q9   Regularized            TwoGrid       Float32  bitwise equal: true
D2Q9   Regularized            TwoGrid       Float64  bitwise equal: true
D2Q9   Regularized            EsotericPull  Float32  bitwise equal: true
D2Q9   Regularized            EsotericPull  Float64  bitwise equal: true
D2Q9   RecursiveRegularized   TwoGrid       Float32  bitwise equal: true
D2Q9   RecursiveRegularized   TwoGrid       Float64  bitwise equal: true
D2Q9   RecursiveRegularized   EsotericPull  Float32  bitwise equal: true
D2Q9   RecursiveRegularized   EsotericPull  Float64  bitwise equal: true
D2Q9   CentralMoment          TwoGrid       Float32  bitwise equal: true
D2Q9   CentralMoment          TwoGrid       Float64  bitwise equal: true
D2Q9   CentralMoment          EsotericPull  Float32  bitwise equal: true
D2Q9   CentralMoment          EsotericPull  Float64  bitwise equal: true
D2Q9   Cumulant               TwoGrid       Float32  bitwise equal: true
D2Q9   Cumulant               TwoGrid       Float64  bitwise equal: true
D2Q9   Cumulant               EsotericPull  Float32  bitwise equal: true
D2Q9   Cumulant               EsotericPull  Float64  bitwise equal: true
D2Q9   Smagorinsky            TwoGrid       Float32  bitwise equal: true
D2Q9   Smagorinsky            TwoGrid       Float64  bitwise equal: true
D2Q9   Smagorinsky            EsotericPull  Float32  bitwise equal: true
D2Q9   Smagorinsky            EsotericPull  Float64  bitwise equal: true
D2Q9   WALE                   TwoGrid       Float32  bitwise equal: true
D2Q9   WALE                   TwoGrid       Float64  bitwise equal: true
D2Q9   WALE                   EsotericPull  Float32  bitwise equal: true
D2Q9   WALE                   EsotericPull  Float64  bitwise equal: true
D3Q19  TRT                    TwoGrid       Float32  bitwise equal: true
D3Q19  TRT                    TwoGrid       Float64  bitwise equal: true
D3Q19  TRT                    EsotericPull  Float32  bitwise equal: true
D3Q19  TRT                    EsotericPull  Float64  bitwise equal: true
D3Q27  Cumulant               TwoGrid       Float32  bitwise equal: true
D3Q27  Cumulant               TwoGrid       Float64  bitwise equal: true
D3Q27  Cumulant               EsotericPull  Float32  bitwise equal: true
D3Q27  Cumulant               EsotericPull  Float64  bitwise equal: true

````

読み方: すべての組み合わせでビット単位で一致する。一様な外力の経路と、配列から読む経路は、
節点で使う外力の値が同じなら同じ計算になる。

## 2. Kolmogorov 流れ

周期的な領域 `L × L`(流れの方向は 4 節点で十分)に外力 `F_x = A sin(k y)`、`k = 2π/L` を掛ける。
定常解は

    u_x = A / (ν k²) sin(k y),   u_y = 0

拡散スケーリング: `ν` を固定し、速度の振幅 `U = A/(ν k²)` を `1/L` に比例させる(`U = 0.02 · 16/L`)。
振幅を固定すると、圧縮性の誤差(`U²` の大きさ)が格子によらず残り、収束が頭打ちになる。
初期値に解析解を与え、残る過渡(減衰率 `ν k²`)が十分に減るまで `8/(ν k²)` ステップ進める。
誤差は定常解に対する相対 L2 誤差。

````julia
function kolmogorov(L, op; ν, T = Float64)
    k = 2π / L
    U = 0.02 * 16 / L
    A = U * ν * k^2
    y(j) = j - 1
    sim = Simulation(D2Q9(), (4, L); T, collision = op, force = (i, j) -> (A * sin(k * y(j)), 0.0),
                     velocity = (i, j) -> (U * sin(k * y(j)), 0.0))
    step!(sim, round(Int, 8 / (ν * k^2)))
    u = velocity(sim)
    exact = [U * sin(k * y(j)) for j in 1:L]
    return sqrt(sum(abs2, u[1, :, 1] .- exact) / sum(abs2, exact)), maximum(abs, u[:, :, 2]) / U
end

println()
println("Kolmogorov 流れ: 相対 L2 誤差(ν = 0.1)")
println("  衝突              L=16        L=32        L=64        L=128     次数(最後の2つ)")
for (name, op) in (("BGK", BGK(ν = 0.1)), ("TRT(Λ=3/16)", TRT(ν = 0.1)), ("TRT(Λ=1/4)", TRT(ν = 0.1, Λ = 1 / 4)),
                   ("Cumulant", Cumulant(ν = 0.1)))
    errs = [kolmogorov(L, op; ν = 0.1)[1] for L in (16, 32, 64, 128)]
    @printf("  %-14s %s   %.2f\n", name, join((@sprintf("%.3e", e) for e in errs), "  "),
            log2(errs[end-1] / errs[end]))
end
println("u_y の最大値 / U (L = 64, TRT): ", kolmogorov(64, TRT(ν = 0.1); ν = 0.1)[2])
````

````

Kolmogorov 流れ: 相対 L2 誤差(ν = 0.1)
  衝突              L=16        L=32        L=64        L=128     次数(最後の2つ)
  BGK            1.634e-02  4.105e-03  1.027e-03  2.569e-04   2.00
  TRT(Λ=3/16)    6.324e-03  1.600e-03  4.011e-04  1.003e-04   2.00
  TRT(Λ=1/4)     9.955e-05  6.194e-06  3.867e-07  2.416e-08   4.00
  Cumulant       1.018e-02  2.563e-03  6.420e-04  1.606e-04   2.00
u_y の最大値 / U (L = 64, TRT): 6.654290833629783e-16

````

読み方: BGK、TRT(Λ = 3/16)、Cumulant は2次収束する。TRT の Λ = 1/4 では4次になった(この流れでは
主要な誤差項が Λ = 1/4 で打ち消される。正弦波1つの流れに限った性質で、一般の流れの精度ではない)。
`u_y` は丸め誤差の大きさ。

粘性を変えても2次であることを、TRT(Λ = 3/16)で確かめる。

````julia
println()
println("Kolmogorov 流れ(TRT, Λ = 3/16): 粘性を変える")
for ν in (0.02, 0.5)
    errs = [kolmogorov(L, TRT(; ν); ν)[1] for L in (16, 32, 64)]
    @printf("  ν = %-5g %s   次数 %.2f\n", ν, join((@sprintf("%.3e", e) for e in errs), "  "),
            log2(errs[end-1] / errs[end]))
end
````

````

Kolmogorov 流れ(TRT, Λ = 3/16): 粘性を変える
  ν = 0.02  6.324e-03  1.600e-03  4.011e-04   次数 2.00
  ν = 0.5   6.325e-03  1.600e-03  4.011e-04   次数 2.00

````

## 3. 線形の摩擦を足した Kolmogorov 流れ

参照データの計算(issue #54)では、Kolmogorov 流れに線形の摩擦 `-γ ρ u` を足した形を使う。
摩擦は既存の Brinkman 多孔度(`brinkman = γ`、一様な数)で表せる。節点ごとの外力と組んだときの
定常解は `u_x = A / (ν k² + γ) sin(k y)`。摩擦の強さ `γ` は `ν k²` と同じ割合で格子に合わせる
(`γ = 0.5 ν k²`。拡散スケーリング)。

````julia
function kolmogorov_friction(L, op; ν, T = Float64)
    k = 2π / L
    γ = 0.5 * ν * k^2
    U = 0.02 * 16 / L
    A = U * (ν * k^2 + γ)
    sim = Simulation(D2Q9(), (4, L); T, collision = op, brinkman = γ,
                     force = (i, j) -> (A * sin(k * (j - 1)), 0.0),
                     velocity = (i, j) -> (U * sin(k * (j - 1)), 0.0))
    step!(sim, round(Int, 8 / (ν * k^2 + γ)))
    exact = [U * sin(k * (j - 1)) for j in 1:L]
    u = velocity(sim)
    return sqrt(sum(abs2, u[1, :, 1] .- exact) / sum(abs2, exact))
end

println()
println("摩擦つき Kolmogorov 流れ(γ = ν k²/2、ν = 0.1): 相対 L2 誤差")
for (name, op) in (("BGK", BGK(ν = 0.1)), ("TRT(Λ=3/16)", TRT(ν = 0.1)))
    errs = [kolmogorov_friction(L, op; ν = 0.1) for L in (16, 32, 64)]
    @printf("  %-14s %s   次数 %.2f\n", name, join((@sprintf("%.3e", e) for e in errs), "  "),
            log2(errs[end-1] / errs[end]))
end
````

````

摩擦つき Kolmogorov 流れ(γ = ν k²/2、ν = 0.1): 相対 L2 誤差
  BGK            1.096e-02  2.740e-03  6.851e-04   次数 2.00
  TRT(Λ=3/16)    4.225e-03  1.067e-03  2.674e-04   次数 2.00

````

読み方: TRT の誤差は粘性によらない(Λ を固定した TRT の性質)。摩擦つきでも2次収束する。
摩擦を `brinkman` で入れる形は、参照データの計算(issue #54)が Kolmogorov 流れを強制するのにそのまま使える。

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

