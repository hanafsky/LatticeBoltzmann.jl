# # 節点ごとの拡散係数と乱流 Prandtl 数(issue #191)
#
# `ScalarField` の `κ` を配列か関数で与えると、節点ごとの `κ` で `∂φ/∂t + ∇·(φu) = ∇·(κ∇φ) + S` を解く。
# ここでは次を確かめる。
#
# 1. 定常 1 次元の熱伝導: 節点間の抵抗が `1/(2κ_i) + 1/(2κ_{i+1})` になること(丸め誤差まで)と、
#    なめらかな `κ(x)` での収束次数。生成項があるときと、`κ` が 2 方向に変わるときの収束次数
# 2. `Pr_t` を与えた `ThermalFlow`: Smagorinsky の Couette 流れ(ν_t が一様)と Poiseuille 流れ
# 3. 一様な `κ` のカーネルが変わっていないこと(チェックサム)は `scripts/35_scalar_bc_benchmark.jl` と
#    `scripts/79_node_diffusivity_benchmark.jl`

using LatticeBoltzmann
using Printf

# ## 1 次元の定常熱伝導
#
# 節点 `i = 2:N+1` が流体で、壁は `i = 3/2` と `N + 3/2`。`x = (i - 3/2) / N`。

function conduction(κ, N; Λ, lattice = D2Q5(), source = nothing, tol = 1e-15)
    dims = ntuple(d -> d == 1 ? N + 2 : 1, spacedim(lattice))
    κi = (i, _...) -> κ((i - 1.5) / N)
    field = ScalarField(lattice, dims; κ = κi, Λ, T = Float64, solid = (i, _...) -> i == 1 || i == N + 2,
                        wall_value = (i, _...) -> i == 1 ? 1.0 : 0.0, source, initial = (i, _...) -> 1 - (i - 1.5) / N)
    old = scalar(field)
    while true
        step!(field, 20N)
        new = scalar(field)
        maximum(abs, new - old) < tol && break
        old = new
        field.nsteps > 4000 * N && field.nsteps > 200 * N^2 && break
    end
    return field
end

# 離散の厳密解: 流束 `J = 1 / Σ 1/κ_i`、節点の値は左からの抵抗の和で決まる
function discrete_solution(κs)
    J = 1 / sum(inv, κs)
    φ = [1 - J * (sum(inv, κs[1:i-1]; init = 0.0) + 1 / 2κs[i]) for i in eachindex(κs)]
    return J, φ
end

println("離散の厳密解との差(なめらかな κ、2 層、乱数)")
rough = [0.02 + 0.3 * mod(7.77i^2, 1) for i in 1:16]
for (name, κ) in (("なめらか", x -> 0.1 * exp(1.5x)), ("2 層 1:100", x -> x < 0.5 ? 0.005 : 0.5),
                  ("乱れた κ", x -> rough[round(Int, 16x + 0.5)])), Λ in (nothing, 1 / 4, 3 / 16), lattice in (D2Q5(), D3Q7(), D2Q9())
    N = 16
    lattice isa D2Q5 || Λ == 1 / 4 || continue
    field = conduction(κ, N; Λ, lattice)
    κs = vec(diffusivity(field))[2:N+1]
    J, φ = discrete_solution(κs)
    flux = vec(boundary_flux(field))
    @printf("  %-10s %-5s Λ = %-8s φ: %.1e  流束: %.1e %.1e\n", name, nameof(typeof(lattice)), Λ,
            maximum(abs, vec(scalar(field))[2:N+1] - φ), flux[2] / J - 1, -flux[N+1] / J - 1)
end

# なめらかな `κ = κ₀ exp(a x)` の連続の厳密解と比べる(2 次収束)。`κ₀` は一定で、`N` だけ変える。
println("連続の解との差(κ = 0.1 exp(1.5x))")
a, κ₀ = 1.5, 0.1
exact(x) = (exp(-a * x) - exp(-a)) / (1 - exp(-a))
for Λ in (nothing, 1 / 4)
    errs = map((8, 16, 32, 64)) do N
        field = conduction(x -> κ₀ * exp(a * x), N; Λ)
        J = κ₀ * a / (1 - exp(-a)) / N
        x = ((1:N) .- 0.5) ./ N
        maximum(abs, vec(scalar(field))[2:N+1] - exact.(x)), abs(vec(boundary_flux(field))[2] / J - 1)
    end
    println("  Λ = ", Λ, "  φ: ", round.(first.(errs); sigdigits = 3), " 次数 ", round.(log2.(first.(errs[1:3]) ./ first.(errs[2:4])); digits = 2),
            "  流束: ", round.(last.(errs); sigdigits = 3), " 次数 ", round.(log2.(last.(errs[1:3]) ./ last.(errs[2:4])); digits = 2))
end

# ## 2 次元、生成項あり(製造解)
#
# 周期領域で `φ = sin(2πx) cos(2πy)`、`κ = κ₀ (1 + 0.5 sin(2πx + 1) sin(2πy))`、`S = -∇·(κ∇φ)`。
# 定常まで進めて、平均を引いて比べる(`κ` の変化と流束の向きが揃わない場合)。

function manufactured(N; Λ, u = (0.0, 0.0))
    h, k = 1 / N, 2π
    f(x, y) = sin(k * x) * cos(k * y)
    κ(x, y) = 0.1 * (1 + 0.5 * sin(k * x + 1) * sin(k * y))
    κx(x, y) = 0.05k * cos(k * x + 1) * sin(k * y)
    κy(x, y) = 0.05k * sin(k * x + 1) * cos(k * y)
    fx(x, y) = k * cos(k * x) * cos(k * y)
    fy(x, y) = -k * sin(k * x) * sin(k * y)
    v = u ./ N        # 拡散スケーリング: u ∝ 1/N
    S(x, y) = -(κx(x, y) * fx(x, y) + κy(x, y) * fy(x, y) - 2k^2 * κ(x, y) * f(x, y)) * h^2 +
              (v[1] * fx(x, y) + v[2] * fy(x, y)) * h
    at(g) = (i, j) -> g((i - 0.5) * h, (j - 0.5) * h)
    field = ScalarField(D2Q5(), (N, N); κ = at(κ), Λ, T = Float64, source = at(S), initial = at(f), velocity = v)
    step!(field, 6 * N^2)
    φ = scalar(field)
    e = φ - [at(f)(i, j) for i in 1:N, j in 1:N]
    return maximum(abs, e .- sum(e) / N^2)
end
println("製造解(2 次元、κ が両方向に変わる)")
for Λ in (nothing, 1 / 4), u in ((0.0, 0.0), (0.8, 0.4))
    errs = [manufactured(N; Λ, u) for N in (16, 32, 64)]
    println("  Λ = ", Λ, " u N = ", u, "  ", round.(errs; sigdigits = 3), " 次数 ", round.(log2.(errs[1:2] ./ errs[2:3]); digits = 2))
end

# ## 乱流 Prandtl 数
#
# Couette 流れ(壁の速度 U)。Smagorinsky の `ν_t = (CΔ)² |∂u/∂y|` は一様。上下の壁の温度を固定すると、
# 熱流束は `(κ + ν_t/Pr_t) ΔT / H`。`C` を大きくして `ν_t/Pr_t` を `κ` と同じ程度にする。
# Poiseuille 流れでは `ν_t` が壁からの距離で変わり、熱流束は `ΔT / Σ 1/(κ + ν_t,j/Pr_t)`。

function sheared(; streaming = TwoGrid(), C = 2.0, H = 16, U = 0.05, Pr_t = 0.85, κ = 0.01, force = (0, 0), Λ = 1 / 4,
                 op = TRT(ν = 0.02), n = 60_000)
    sim = Simulation(D2Q9(), (4, H + 2); T = Float64, collision = Smagorinsky(op; C), solid = (i, j) -> j == 1 || j == H + 2,
                     wall_velocity = iszero(U) ? nothing : (i, j) -> j == H + 2 ? (U, 0) : (0, 0), force, streaming)
    tf = ThermalFlow(sim; κ, Pr_t, Λ, boundaries = (((i, j) -> j == 1) => WallTemperature(1.0),
                                                    ((i, j) -> j == H + 2) => WallTemperature(0.0)))
    step!(tf, n)
    return tf
end

let H = 16, U = 0.05, C = 2.0, Pr_t = 0.85, κ = 0.01
    for streaming in (TwoGrid(), EsotericPull())
        tf = sheared(; streaming)
        νt = C^2 * U / H
        Nu = nusselt(tf, (i, j) -> j == 1; L = H, ΔT = 1)
        @printf("Couette %-12s ν_t = %.6g(式 %.6g) Nu = %.8f(式 %.8f)\n", nameof(typeof(streaming)),
                eddy_viscosity(tf.flow)[2, 8], νt, Nu, 1 + νt / Pr_t / κ)
    end
    tf = sheared(; U = 0, force = (2e-5, 0))
    κe = diffusivity(tf.field)[2, 2:H+1]
    Nu = nusselt(tf, (i, j) -> j == 1; L = H, ΔT = 1)
    @printf("Poiseuille κ_eff = %.4g … %.4g  Nu = %.8f(抵抗の和 %.8f)\n", extrema(κe)..., Nu, H / sum(inv, κe) / κ)
    νt = eddy_viscosity(tf.flow)[2, 2:H+1]
    @printf("  κ_eff と κ + ν_t/Pr_t の差 %.1e\n", maximum(abs, κe - (κ .+ νt ./ Pr_t)))
end
