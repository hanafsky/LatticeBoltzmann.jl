# # 気液二相流: 静止した液滴と Laplace 則
#
# `TwoPhase` は界面(`PhaseField`)と流体を一緒に進める。周期領域の中央に半径 `R` の液滴
# (密度比 10)を置くと、表面張力で内側の圧力が `σ/R` だけ高くなる。
#
# 数秒で終わる。最後に、圧力差、残る流れ(spurious current)、`φ` の総量の保存を確かめる。
#
# 限界(Laplace 則の圧力差が小さく出る、体積粘性で速い流れが発散しやすい、など)は references/two-phase.md を先に読む。

using LatticeBoltzmann

N, R, W, σ = 64, 16, 4, 1e-3
center = N / 2 + 0.5
# φ = 1 が液滴(密度 10)、φ = 0 が周り(密度 1)。界面は interface_profile で tanh 形にして始める。
# W = 4、M = 0.02 は notebooks/18 の指針の範囲
tp = TwoPhase(D2Q9(), (N, N); density = (10, 1), viscosity = (0.1, 0.1), surface_tension = σ,
              width = W, mobility = 0.02, T = Float64,
              phase = (i, j) -> interface_profile(R - hypot(i - center, j - center), W))
φ0 = sum(scalar(tp))
step!(tp, 6000)

p = pressure(tp)
jump = p[N÷2, N÷2] - p[1, 1]          # 中心と領域の隅の圧力差
laplace_error = jump / (σ / R) - 1
u = velocity(tp)
spurious = maximum(hypot.(u[:, :, 1], u[:, :, 2]))
phase_drift = abs(sum(scalar(tp)) - φ0) / φ0

# 検査
#
# W = 4 では ∇φ の差分の誤差で圧力差が数%小さく出る(notebooks/18: 密度比 10 で -2〜-4%)

-0.06 < laplace_error < -0.01 || error("Laplace 則の圧力差が記録の範囲にありません: $laplace_error")
spurious < 5e-6 || error("残る流れが大きすぎます: $spurious")
phase_drift < 1e-12 || error("φ の総量が保存していません: $phase_drift")
(; laplace_error, spurious, phase_drift)
