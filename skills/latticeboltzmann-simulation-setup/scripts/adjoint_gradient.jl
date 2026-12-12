# # 離散随伴で勾配を求め、差分で確かめる
#
# 障害物のある周期流路で、`nsteps` ステップ後の運動エネルギーの、外力・動粘性係数についての
# 勾配を `adjoint_gradient` で求め、`gradient_check`(中心差分との比較)で確かめる。
# 定常状態の勾配は `steady_adjoint` で求める(下の2節)。
#
# 随伴の対象は CPU の `Array`、`streaming = TwoGrid()`、静止壁と周期境界だけ(開境界・補間
# bounce-back・動く壁・スポンジ層・乱流モデルは ArgumentError)。BGK と TRT は手書きの VJP で
# 本体だけで動く。ほかの衝突演算子は `using Enzyme`(パッケージ拡張)が要る。ここは TRT なので要らない。
#
# 数秒で終わる。勾配の確認は倍精度で行う。

using LatticeBoltzmann

nx, ny = 16, 12
ν = 0.1
F = (5e-4, 0.0)
solid(i, j) = j == 1 || j == ny || (6 <= i <= 8 && 4 <= j <= 7)   # 上下の壁と四角い障害物
make(op, force) = Simulation(D2Q9(), (nx, ny); collision = op, T = Float64, force, solid)

sim = make(TRT(; ν), F)
obj = KineticEnergy()
nsteps = 40

# ## 1. 非定常: nsteps ステップ後の目的関数の勾配
#
# `adjoint_gradient` は `sim` を書き換えない。`forward_objective` は同じ目的関数を、外力や衝突演算子を
# 差し替えて順方向に評価する(差分に使う)。

r = adjoint_gradient(sim, obj, nsteps)
cF = gradient_check(x -> forward_objective(sim, obj, nsteps; force = x), collect(F), collect(r.force);
                    direction = [0.8, 0.6], steps = [1e-5, 1e-6, 1e-7])
cν = gradient_check(x -> forward_objective(sim, obj, nsteps; collision = TRT(; ν = x)), ν, r.viscosity;
                    steps = [1e-4, 1e-5, 1e-6])

# `TRT(; ν = x)` は Λ = 3/16 を保つ。`r.viscosity` も Λ を固定した勾配(viscosity_gradient)なので比べられる。

# ## 2. 定常: 定常状態での流量の、外力についての勾配
#
# `steady_adjoint` は、`sim` が定常状態まで進めてあることを前提にする。

steady = make(TRT(; ν), F)
step!(steady, 4_000)
s = steady_adjoint(steady, FlowRate(1); tol = 1e-12)

# 外力を少し変えて定常まで計算し直した差分と比べる。

function steady_flow(force)
    other = make(TRT(; ν), force)
    step!(other, 4_000)
    return objective_value(other, FlowRate(1))
end
cs = gradient_check(steady_flow, collect(F), collect(s.force); direction = [1.0, 0.0], steps = [1e-6])

# 検査

minimum(cF.relative_error) < 1e-6 || error("外力についての勾配が差分と合いません: $(cF.relative_error)")
minimum(cν.relative_error) < 1e-6 || error("粘性についての勾配が差分と合いません: $(cν.relative_error)")
s.converged || error("定常随伴の反復が収束しませんでした")
minimum(cs.relative_error) < 1e-5 || error("定常の勾配が差分と合いません: $(cs.relative_error)")
(; force = minimum(cF.relative_error), viscosity = minimum(cν.relative_error),
   steady = minimum(cs.relative_error), s.forward_residual)
