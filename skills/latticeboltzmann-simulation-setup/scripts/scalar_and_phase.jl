# # 流体に運ばれるスカラー場と phase field(一方向の連成)
#
# 流体の `Simulation` を進め、その速度場で `ScalarField`(温度・濃度)と `PhaseField`(界面)を
# 進める。流体への反作用は無い。どちらも周期領域・固体節点の壁で総量を保存する。
#
# 数秒で終わる。最後に、拡散の減衰率と総量の保存を確かめる。

using LatticeBoltzmann

# ## 1. 純拡散: 正弦波の減衰
#
# 速度場を自分で持つ形(1つ目のコンストラクタ)。`φ = 1 + 0.1 sin(kx)` は `exp(-κ k² t)` で減衰する。

N, κ = 32, 0.05
k = 2π / N
field = ScalarField(D2Q5(), (N, 4); κ, T = Float64, initial = (i, j) -> 1 + 0.1 * sin(k * (i - 1)))
nsteps = 400
step!(field, nsteps)
φ = scalar(field)
amplitude = (maximum(φ) - minimum(φ)) / 2
expected = 0.1 * exp(-κ * k^2 * nsteps)
diffusion_error = abs(amplitude - expected) / expected

# ## 2. 流体と組む: 流路の中のスカラーと界面
#
# `ScalarField(sim; ...)` と `PhaseField(sim; ...)` は、寸法・精度・バックエンド・固体節点を `sim` に
# 合わせる。進めるときは `step!(field, sim)`(`sim` は進めない)。

nx, ny = 64, 34
wall(i, j) = j == 1 || j == ny
sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.1), T = Float64, force = (1e-5, 0), solid = wall)
dye = ScalarField(sim; κ = 0.05, initial = (i, j) -> i < 8 && !wall(i, j) ? 1.0 : 0.0)
# 界面は interface_profile で tanh 形にして始める。W = 4、M = 0.01 は notebooks/16 の指針の範囲
phase = PhaseField(sim; mobility = 0.01, width = 4,
                   initial = (i, j) -> wall(i, j) ? 0.0 : interface_profile(8 - hypot(i - 20, j - 17.5), 4))
dye0, phase0 = sum(scalar(dye)), sum(scalar(phase))
for _ in 1:500
    step!(sim)
    step!(dye, sim)
    step!(phase, sim)
end
dye_drift = abs(sum(scalar(dye)) - dye0) / dye0
phase_drift = abs(sum(scalar(phase)) - phase0) / phase0

# 検査

diffusion_error < 1e-2 || error("拡散の減衰率が合いません: $diffusion_error")
dye_drift < 1e-10 || error("スカラーの総量が保存していません: $dye_drift")
phase_drift < 1e-10 || error("φ の総量が保存していません: $phase_drift")
(; diffusion_error, dye_drift, phase_drift)
