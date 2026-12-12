# AD経路の確認: 衝突演算子のスカラーを勾配降下で同定する (issue #53)

Phase 8(機械学習との融合)の最初の一歩。学習の前に、展開したソルバーを通る勾配が端から端まで正しいことを
確かめる。題材は衝突演算子の持つスカラー1個: 動粘性係数 `ν`(BGK、TRT)、TRT の magic parameter `Λ`、
Smagorinsky 定数 `C_s`。

- **勾配**: 離散随伴(`adjoint_gradient`、notebooks/17)は、緩和率についての感度 `relaxation` を返す。
  これまで出せたのは初期状態・外力・緩和率(`ν`)・逆透過率・壁までの距離についての勾配で、乱流モデルは
  受け付けなかった。今回、`Smagorinsky` を通し(節点の中で閉じた衝突なので、局所の VJP がそのまま使える)、
  モデル定数 `C` を緩和率と同じ並び(`relaxation_rates`)の末尾に置いた。`C` の微分は Enzyme が
  衝突演算子の構造体のフィールドとして返す。換算は `viscosity_gradient`(`ν`)、`magic_parameter_gradient`
  (`Λ`)、`smagorinsky_gradient`(`C`)。streaming の転置や随伴の掃引には手を入れていない
- **観測との誤差**: 目的関数 `VelocityMisfit(u_obs)` = `Σ |u - u_obs|² / 2`(終端の速度場)を足した
- **同定**: 正のスカラーなので `log x` を Adam で動かす(数行の自前の実装)

倍精度、Apple M2、Julia 1.12.5(4 スレッド)。数字は末尾の「計測」の出力から。同じマシンでほかの計算も
走っていたので、時間は目安。

## 結論

1. **10〜100 ステップの展開を通した勾配は正しい**。中心差分との相対誤差の最小値は、2D(D2Q9)の
   `ν`(BGK、TRT、Smagorinsky(BGK))、`C_s`(Smagorinsky(BGK)、Smagorinsky(TRT))で 1e-11〜1e-9、
   TRT の `Λ` で 2〜6e-9、3D(D3Q19)の `ν`(BGK)と `C_s`(Smagorinsky(BGK))で 1e-11〜5e-10。刻み幅を
   10 分の1にすると誤差は 100 分の1になり(打ち切り誤差 `h²`)、`h/x = 1e-5` 付近で丸め誤差に当たって
   底を打つ。正しい勾配の振る舞い。Smagorinsky のひずみの大きさ `√(2Π′:Π′)` は、ひずみがゼロの節点で
   Enzyme が `∞ × 0 = NaN` を作ったので、`√` に 0 以下を渡さない形にした(順方向の値は変わらない)。
2. **C_s の感度は条件を選ぶ**。double shear layer(64²、U = 0.04)で `ν = 1e-4`(Re = 25600)なら渦粘性が
   分子粘性と同程度(領域平均で 0.5〜1.0 倍、最大 4〜7 倍)になり、`C_s` を 10% 変えると 400 ステップ後の
   速度場が 0.39% 変わる(`ν` を 10% 変えたときの 6 倍)。`ν = 2e-3` では渦粘性は平均 1.5% で、`C_s` の
   感度は `ν` の数分の1。Taylor-Green 渦(32²、`ν = 0.02`)では渦粘性が 0.3% で、`C_s` の感度は 2e-4 と
   小さい。同定には double shear layer の `ν = 1e-4` を使った。
3. **既知の値を再同定できる**。Taylor-Green 渦の `ν`(真値 0.02、観測は 100 ステップ後の速度場)は、
   初期値 0.04 と 0.008 から、double shear layer の `C_s`(真値 0.1、観測は 400 ステップ後)は 0.2 と 0.05
   から、Adam の 100 回の更新で相対誤差 1e-14 以下(丸め誤差の水準)まで戻った。Adam の既定値
   (`β₁ = 0.9`、`β₂ = 0.999`)では振動や停滞で数%の誤差が残ったので、`β₁ = 0.5`、`β₂ = 0.9` と減衰する
   歩幅を使った。
4. **ノイズ**: 観測に一様ノイズ `[-a, a] × U` を足すと、同定値のずれは `a` に比例した(3 つの乱数列それぞれで
   `a` を 0.01、0.05、0.1 と変えると、ずれもほぼ 1、5、10 倍)。`a = 0.1`(速度の rms の 8.5%)でずれは
   +0.33%、+0.20%、-5.6%。線形化した見積もり(ずれ ≈ ノイズの `∂u/∂C` 方向の成分)の標準偏差 2.4% と同じ桁。
5. **展開の長さ**: 勾配と差分の一致は、Taylor-Green 渦で 3000 ステップ、double shear layer で 3200 ステップ
   まで 2e-9 以下を保った(勾配の計算は長い展開でも壊れていない)。初期状態についての勾配の大きさ
   `‖∂J/∂f⁰‖` は、Taylor-Green 渦では渦が減衰するにつれて縮み(300 ステップの 0.25 から 3000 ステップで
   2.6e-6)、double shear layer ではせん断層が巻き上がるにつれて伸びた(300 ステップで 0.12、1000 で 19、
   3200 で 160)。同定は Taylor-Green 渦では 3000 ステップでも成功し(勾配が小さくても Adam の歩幅は勾配の
   大きさによらない)、double shear layer では 1000 ステップまで成功、**3200 ステップで失敗した**:
   目的関数 `J(C_s)` に真値のほかの極小(`C_s` ≈ 0.06 と 0.18)が現れ、初期値 0.2 から 0.177 に落ちた。
   勾配は正しいが、目的関数が多峰になる。学習の展開の長さは、流れが巻き上がる時間より短くとる必要がある。
6. **コストとメモリ**: 随伴1回は順方向だけの 5.5〜6.6 倍(手書きの VJP、2D・3D)、8〜9.5 倍(Enzyme の VJP。
   Smagorinsky を含む。2回の実行で値が 1 割ほど揺れた)。順方向の状態を全部保存するので、メモリは `(N + 1) × 格子点数 × Q × 8` バイトで、
   実測もこの式に合う(2D 64² × 1000 ステップで 282 MB、3D 32³ × 50 ステップで 242 MB)。3D 128³ を
   100 ステップ展開すると 30 GB、1000 ステップで 300 GB になるので、3D や長い展開の学習には
   checkpointing が要る。

限界と未確認の点は「計測」の前にまとめる。

````julia
using LatticeBoltzmann
using LatticeBoltzmann: SVector, node_collide
using Enzyme
using Printf
````

## 問題の設定

### 2次元 Taylor-Green 渦

周期 `N × N` の領域で、速度 `u0` の Taylor-Green 渦を減衰させる。運動エネルギーは `exp(-4 ν k² t)` で
減るので、終端の速度場は `ν` に強く依存する。

````julia
function taylor_green(N; collision, u0 = 0.05, kwargs...)
    k = 2π / N
    vel(i, j) = (-u0 * cos(k * (i - 1)) * sin(k * (j - 1)), u0 * sin(k * (i - 1)) * cos(k * (j - 1)))
    rho(i, j) = 1 - 3 * u0^2 / 4 * (cos(2k * (i - 1)) + cos(2k * (j - 1)))
    return Simulation(D2Q9(), (N, N); collision, T = Float64, velocity = vel, density = rho, kwargs...)
end
````

````
taylor_green (generic function with 1 method)
````

3次元(D3Q19)の Taylor-Green 渦。`z` 方向にも変化する初期条件(`u = u0 sin x cos y cos z` など)。

````julia
function taylor_green_3d(N; collision, u0 = 0.05, kwargs...)
    k = 2π / N
    function vel(i, j, l)
        x, y, z = k * (i - 1), k * (j - 1), k * (l - 1)
        return (u0 * sin(x) * cos(y) * cos(z), -u0 * cos(x) * sin(y) * cos(z), 0.0)
    end
    return Simulation(D3Q19(), (N, N, N); collision, T = Float64, velocity = vel, kwargs...)
end
````

````
taylor_green_3d (generic function with 1 method)
````

### double shear layer

周期 `N × N` の領域に向きの逆な2本のせん断層を置き、弱い横向きの擾乱を与える(`scripts/11` と同じ
Minion & Brown 1997 の形)。せん断層の厚さは `N/κ` 節点で、ひずみ速度は `U κ / N` 程度。
Smagorinsky の渦粘性 `ν_t = C² |S|` が分子粘性 `ν` と同じ程度になるように `ν` を選ぶ。

````julia
function shear_layer(N; collision, U = 0.04, κ = 80, δ = 0.05, kwargs...)
    function u0(i, j)
        x, y = (i - 0.5) / N, (j - 0.5) / N
        return (y <= 0.5 ? U * tanh(κ * (y - 0.25)) : U * tanh(κ * (0.75 - y)),
                δ * U * sin(2π * (x + 0.25)))
    end
    return Simulation(D2Q9(), (N, N); collision, T = Float64, velocity = u0, kwargs...)
end
````

````
shear_layer (generic function with 1 method)
````

再現できる擬似乱数([-1, 1] の一様)。テストと同じ形。

````julia
pseudo(seed, dims...) =
    reshape([2 * mod(sin(seed + 12.9898 * k) * 43758.5453, 1) - 1 for k in 1:prod(dims)], dims)
````

````
pseudo (generic function with 1 method)
````

## パラメータとその勾配

衝突演算子の持つスカラーを1つ選んで、演算子を作る関数 `make(x)` と、随伴の `relaxation`(緩和率に
ついての感度)をそのスカラーについての感度に直す関数 `grad(op, g)` の組で表す。

| 名前 | 演算子 | 勾配 |
|---|---|---|
| ν (BGK) | `BGK(ν = x)` | `viscosity_gradient` |
| ν (TRT, Λ 固定) | `TRT(ν = x, Λ)` | `viscosity_gradient` |
| Λ (TRT, ν 固定) | `TRT(ν, Λ = x)` | `magic_parameter_gradient` |
| C_s (Smagorinsky(BGK)) | `Smagorinsky(BGK(ν); C = x)` | `smagorinsky_gradient` |
| ν (Smagorinsky(BGK), C 固定) | `Smagorinsky(BGK(ν = x); C)` | `viscosity_gradient` |

````julia
param_bgk_ν() = (; name = "ν (BGK)", make = x -> BGK(ν = x), grad = viscosity_gradient)
param_trt_ν(Λ = 3 / 16) = (; name = "ν (TRT)", make = x -> TRT(ν = x, Λ = Λ), grad = viscosity_gradient)
param_trt_Λ(ν) = (; name = "Λ (TRT)", make = x -> TRT(ν = ν, Λ = x), grad = magic_parameter_gradient)
param_smag_C(ν; inner = BGK) =
    (; name = "C_s (Smagorinsky($(nameof(inner))))", make = x -> Smagorinsky(inner(ν = ν); C = x),
     grad = smagorinsky_gradient)
param_smag_ν(C; inner = BGK) =
    (; name = "ν (Smagorinsky($(nameof(inner))), C 固定)", make = x -> Smagorinsky(inner(ν = x); C = C),
     grad = viscosity_gradient)
````

````
param_smag_ν (generic function with 1 method)
````

随伴で、パラメータ `x` についての目的関数とその勾配を求める。初期状態 `initial` は固定する
(`Simulation` の構築は粘性に応じて初期分布の非平衡部分を作るが、その分は勾配に入らない)。

````julia
function value_and_gradient(sim, obj, N, p, x; initial = nothing, time = :final)
    op = p.make(x)
    r = adjoint_gradient(sim, obj, N; collision = op, initial, time)
    return r.value, p.grad(op, r.relaxation), r
end

forward_value(sim, obj, N, p, x; initial = nothing, time = :final) =
    forward_objective(sim, obj, N; collision = p.make(x), initial, time)
````

````
forward_value (generic function with 1 method)
````

中心差分と比べる。刻み幅はパラメータの大きさに比例させる(`h = s x`)。

````julia
function parameter_check(sim, obj, N, p, x; steps = 10.0 .^ (-2:-1:-7), initial = nothing)
    _, g, _ = value_and_gradient(sim, obj, N, p, x; initial)
    return gradient_check(y -> forward_value(sim, obj, N, p, y; initial), x, g; steps = x .* steps)
end
````

````
parameter_check (generic function with 1 method)
````

## 感度の大きさ

同定の前に、観測(終端の速度場)がパラメータにどれだけ敏感かを測る。パラメータを 10% 変えたときの
終端の速度場の相対変化 `‖u(1.1 x) - u(x)‖ / ‖u(x)‖` と、渦粘性と分子粘性の比(領域平均と最大)。
C_s の感度がほとんど無い条件(渦粘性が分子粘性よりずっと小さい)では、同定は意味を持たない。

````julia
function final_velocity(sim, N, op; initial = nothing)
    # 終端の分布を取り出すため、forward_objective と同じ前進(内部関数)を自前で回す
    f = initial === nothing ? LatticeBoltzmann._state(sim) : copy(initial)
    fnew = zero(f)
    for _ in 1:N
        LatticeBoltzmann._forward_step!(fnew, f, sim, op, sim.force)
        f, fnew = fnew, f
    end
    lat = sim.lattice
    D = spacedim(lat)
    u = zeros(size(sim)..., D)
    for I in CartesianIndices(sim.flags)
        fl = ntuple(q -> f[I, q], Val(nq(lat)))
        _, v = LatticeBoltzmann.moments(fl, lat, -sim.force)
        for d in 1:D
            u[I, d] = v[d]
        end
    end
    return u, f
end

function sensitivity(sim, N, p, x; initial = nothing)
    u0, f = final_velocity(sim, N, p.make(x); initial)
    u1, _ = final_velocity(sim, N, p.make(1.1x); initial)
    return sqrt(sum(abs2, u1 .- u0) / sum(abs2, u0)), u0, f
end
````

````
sensitivity (generic function with 1 method)
````

渦粘性(Smagorinsky)を、分布 `f`(衝突後)から次のステップで使う値として求める。

````julia
function eddy_ratio(sim, f, op)
    s = Simulation(sim.lattice, size(sim); collision = op, T = Float64)
    R = CartesianIndices(f)
    copyto!(s.f, R, f, R)
    νt = eddy_viscosity(s)
    return sum(νt) / length(νt) / viscosity(op), maximum(νt) / viscosity(op)
end
````

````
eddy_ratio (generic function with 1 method)
````

条件を振って、ν と C_s の感度と渦粘性の比を表にする。初期分布は平衡分布(`nonequilibrium = false`)に
して、パラメータによらないようにする。

````julia
function sensitivity_table(setup, νs, C, nsteps; io = stdout)
    println(io, "  ν        ステップ   ν を10%: Δu/u   C_s を10%: Δu/u   ν_t/ν(平均)  ν_t/ν(最大)")
    rows = []
    for ν in νs, n in nsteps
        sim = setup(BGK(ν = ν))
        sν, _, _ = sensitivity(sim, n, param_smag_ν(C), ν)
        sC, _, f = sensitivity(sim, n, param_smag_C(ν), C)
        mean_r, max_r = eddy_ratio(sim, f, Smagorinsky(BGK(ν = ν); C))
        @printf(io, "  %.1e  %5d      %.3e         %.3e          %.3f        %.3f\n", ν, n, sν, sC, mean_r, max_r)
        push!(rows, (; ν, n, sν, sC, mean_r, max_r))
    end
    return rows
end
````

````
sensitivity_table (generic function with 1 method)
````

## 同定: Adam で log x を動かす

パラメータは正なので `θ = log x` を動かす(`C_s` が負にならず、`ν` と `C_s` の大きさの違いも吸収される)。
勾配は `dJ/dθ = x dJ/dx`。Adam(Kingma & Ba 2015)の更新は数行で書ける:

    m ← β₁ m + (1 - β₁) g,   v ← β₂ v + (1 - β₂) g²,   θ ← θ - η m̂ / (√v̂ + ε)

`m̂`、`v̂` は初期のゼロへの偏りを補正したもの。Adam の1歩はほぼ `η` で、勾配の大きさによらない。
目的関数のスケールに依存しないので、どの問題にも同じ `η` を使える。

既定値(`β₁ = 0.9`、`β₂ = 0.999`)のままでは、スカラー1個の同定ではうまく収束しなかった。歩幅を固定すると
最適値のまわりで振動し続け(`η = 0.05` で、60 回のあとも真値の ±10% を行き来した)、歩幅を減らすと、
初めの大きな勾配を覚えた `v` のせいで、行き過ぎたあと戻る歩幅が小さくなりすぎる(100 回で真値の 4.5% 手前で
止まった)。Taylor-Green 渦の ν で試した中では、`β₁ = 0.5`、`β₂ = 0.9`、歩幅 `η γ^(k-1)`(`η = 0.1`、
`γ = 0.97`)が、2つの初期値(真値の 2 倍と 0.4 倍)から 100 回で丸め誤差の水準まで戻った。
以下ではこの設定をすべての問題に使う。

````julia
function identify(sim, obj, N, p, x0; iterations = 100, η = 0.1, γ = 0.97, β1 = 0.5, β2 = 0.9, ε = 1e-12,
                  initial = nothing, verbose = false)
    θ, m, v = log(x0), 0.0, 0.0
    history = NamedTuple[]
    for k in 1:iterations
        x = exp(θ)
        J, dJdx, _ = value_and_gradient(sim, obj, N, p, x; initial)
        g = x * dJdx
        push!(history, (; k, x, J, g = dJdx))
        verbose && @printf("  %3d  x = %.6e  J = %.6e  dJ/dx = % .3e\n", k, x, J, dJdx)
        m = β1 * m + (1 - β1) * g
        v = β2 * v + (1 - β2) * g^2
        m̂, v̂ = m / (1 - β1^k), v / (1 - β2^k)
        θ -= η * γ^(k - 1) * m̂ / (sqrt(v̂) + ε)
    end
    # 最後の更新のあとの値も記録する(`k` は「k - 1 回更新したあと」)
    push!(history, (; k = iterations + 1, x = exp(θ), J = forward_value(sim, obj, N, p, exp(θ); initial), g = NaN))
    return exp(θ), history
end
````

````
identify (generic function with 1 method)
````

観測データ: 真の値 `x_true` で `N` ステップ進めた終端の速度場。`noise` を与えると、速度の大きさの
代表値 `scale` に対する相対的な大きさの一様ノイズ(`[-noise, noise] × scale`)を足す。

````julia
function observation(sim, N, p, x_true; noise = 0.0, scale = 1.0, seed = 1)
    u, _ = final_velocity(sim, N, p.make(x_true))
    noise == 0 || (u .+= noise * scale .* pseudo(seed, size(u)...))
    return u
end
````

````
observation (generic function with 1 method)
````

## 展開の長さ

ステップ数 `N` を伸ばしたときの、真値から外れた点 `x0` での勾配(中心差分との一致、大きさ)と、
初期状態についての勾配 `∂J/∂f⁰` の大きさ(随伴変数が `N` ステップさかのぼって伸びるか縮むか)、
目的関数の形(`x` を振ったときの `J`)、同定の結果を記録する。

````julia
function horizon_row(sim, p, x_true, x0, N; identify_too = true, scan = (0.5, 1.5))
    u_obs = observation(sim, N, p, x_true)
    obj = VelocityMisfit(u_obs)
    t = @elapsed (J, g, r) = value_and_gradient(sim, obj, N, p, x0)
    chk = gradient_check(y -> forward_value(sim, obj, N, p, y), x0, g; steps = x0 .* 10.0 .^ (-3:-1:-6))
    λnorm = sqrt(sum(abs2, r.initial))
    Js = [forward_value(sim, obj, N, p, s * x_true) for s in scan]
    x = identify_too ? first(identify(sim, obj, N, p, x0)) : NaN
    return (; N, J, g, relerr = minimum(chk.relative_error), λnorm, Js, x, t)
end

function horizon_table(sim, p, x_true, x0, Ns; io = stdout, identify_max = 1000, kwargs...)
    println(io, "  N      J(x0)        dJ/dx(x0)     差分との誤差  ‖∂J/∂f⁰‖     J(0.5x*)/J(x0)  J(1.5x*)/J(x0)  同定値/真値-1  随伴1回")
    rows = []
    for N in Ns
        r = horizon_row(sim, p, x_true, x0, N; identify_too = N <= identify_max, kwargs...)
        @printf(io, "  %-5d  %.3e    % .4e   %.1e       %.3e    %.3f           %.3f           % .1e       %.0f ms\n",
                N, r.J, r.g, r.relerr, r.λnorm, r.Js[1] / r.J, r.Js[end] / r.J, r.x / x_true - 1, 1000 * r.t)
        push!(rows, r)
    end
    return rows
end
````

````
horizon_table (generic function with 1 method)
````

## コストとメモリ

随伴1回(順方向で状態を全部保存し、逆向きに戻る)の時間を、順方向だけ(`forward_objective`)の時間と比べる。
順方向の状態の保存に要るメモリは `(N + 1) × 格子点数 × Q × 8` バイト(倍精度)で、`@allocated` でも測る。

````julia
function cost_row(name, sim, obj, N, op; vjp = LatticeBoltzmann.default_vjp(op), repeats = 3)
    forward_objective(sim, obj, 1; collision = op)
    adjoint_gradient(sim, obj, 1; collision = op, vjp)
    tf = minimum(@elapsed(forward_objective(sim, obj, N; collision = op)) for _ in 1:repeats)
    ta = minimum(@elapsed(adjoint_gradient(sim, obj, N; collision = op, vjp)) for _ in 1:repeats)
    bytes = @allocated adjoint_gradient(sim, obj, N; collision = op, vjp)
    formula = (N + 1) * length(sim.flags) * nq(sim.lattice) * 8
    @printf("  %-34s %6d   %7.3f s   %7.3f s   %5.1f 倍    %8.1f MB   %8.1f MB\n", name, N, tf, ta, ta / tf,
            formula / 2^20, bytes / 2^20)
    return (; name, N, tf, ta, ratio = ta / tf, formula, bytes)
end
````

````
cost_row (generic function with 1 method)
````

## 勾配チェックの表

観測は `0.75 x` で作った終端の速度場とし、`x` で勾配を求める(目的関数がゼロでない点で比べる)。

````julia
const CHECK_STEPS = 10.0 .^ (-2:-1:-7)

function check_row(case, sim, p, x, N)
    obj = VelocityMisfit(observation(sim, N, p, 0.75x))
    c = parameter_check(sim, obj, N, p, x; steps = CHECK_STEPS)
    @printf("  %-22s %-34s %4d   % .5e   %s   %.1e\n", case, p.name, N, c.adjoint / 1,
            join((@sprintf("%.0e", e) for e in c.relative_error), " "), minimum(c.relative_error))
    return (; case, name = p.name, N, g = c.adjoint, relerr = c.relative_error)
end

function check_header()
    println("  ", rpad("問題", 22), " ", rpad("パラメータ", 34), "   N    dJ/dx           ",
            "相対誤差(h/x = ", join((@sprintf("%.0e", h) for h in CHECK_STEPS), ", "), ")   最小")
end
````

````
check_header (generic function with 1 method)
````

## 目的関数の形

観測を `x*` で作り、`x` を振ったときの `J(x)` を順方向だけで求める。

````julia
landscape(sim, p, x_true, N, xs) =
    (obj = VelocityMisfit(observation(sim, N, p, x_true)); [forward_value(sim, obj, N, p, x) for x in xs])
````

````
landscape (generic function with 1 method)
````

## 図

パッケージを足さずに SVG を書く(`scripts/22` と同じ方法)。

````julia
figure_path(name) = basename(pwd()) == "notebooks" ? joinpath(mkpath("figures"), name) : joinpath(mktempdir(), name)
````

````
figure_path (generic function with 1 method)
````

折れ線の図。`series` は `(ラベル, x の列, y の列, 色)` の列。`logy` なら y を対数で描く。

````julia
function write_lines_svg(path, series; xlabel, ylabel, logy = false, logx = false, width = 560, height = 320,
                         ylim = nothing, xticks = nothing, yticks = nothing, hline = nothing)
    m, mr = 60, 170
    tx(v) = logx ? log10(v) : v
    ty(v) = logy ? log10(v) : v
    xs = [tx(x) for s in series for x in s[2]]
    # 対数軸で下限より小さい値(ゼロを含む)は下限に置く
    floor_y(v) = logy && ylim !== nothing ? max(v, ylim[1]) : v
    series = [(l, x, floor_y.(y), c) for (l, x, y, c) in series]
    ys = [ty(y) for s in series for y in s[3] if isfinite(ty(y))]
    xlo, xhi = extrema(xs)
    ylo, yhi = ylim === nothing ? extrema(ys) : (ty(ylim[1]), ty(ylim[2]))
    X(v) = m + (width - m - mr) * (tx(v) - xlo) / (xhi - xlo)
    Y(v) = height - m - (height - 2m) * (clamp(ty(v), ylo, yhi) - ylo) / (yhi - ylo)
    open(path, "w") do io
        println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$width" height="$height" viewBox="0 0 $width $height" """,
                """font-family="sans-serif" font-size="12"><rect width="100%" height="100%" fill="#fff"/>""")
        for v in (yticks === nothing ? range(ylo, yhi; length = 5) : ty.(yticks))
            yv = logy ? 10^v : v
            println(io, """<line x1="$m" y1="$(Y(yv))" x2="$(width - mr)" y2="$(Y(yv))" stroke="#eee"/>""")
            label = logy ? @sprintf("1e%d", round(Int, v)) : @sprintf("%.3g", v)
            println(io, """<text x="$(m - 6)" y="$(Y(yv) + 4)" text-anchor="end">$label</text>""")
        end
        for v in (xticks === nothing ? range(xlo, xhi; length = 5) : tx.(xticks))
            xv = logx ? 10^v : v
            println(io, """<text x="$(X(xv))" y="$(height - m + 16)" text-anchor="middle">$(@sprintf("%.3g", xv))</text>""")
        end
        if hline !== nothing
            println(io, """<line x1="$m" y1="$(Y(hline))" x2="$(width - mr)" y2="$(Y(hline))" stroke="#888" stroke-dasharray="4,3"/>""")
        end
        println(io, """<line x1="$m" y1="$(height - m)" x2="$(width - mr)" y2="$(height - m)" stroke="#444"/>""")
        println(io, """<line x1="$m" y1="$m" x2="$m" y2="$(height - m)" stroke="#444"/>""")
        println(io, """<text x="$((width - mr + m) / 2)" y="$(height - 14)" text-anchor="middle">$xlabel</text>""")
        println(io, """<text x="12" y="$(m - 18)">$ylabel</text>""")
        for (k, (label, x, y, color)) in enumerate(series)
            pts = join((@sprintf("%.1f,%.1f", X(x[i]), Y(y[i])) for i in eachindex(x) if isfinite(ty(y[i]))), " ")
            println(io, """<polyline points="$pts" fill="none" stroke="$color" stroke-width="2"/>""")
            println(io, """<text x="$(width - mr + 10)" y="$(m + 18k)" fill="$color">$label</text>""")
        end
        println(io, "</svg>")
    end
    return path
end
````

````
write_lines_svg (generic function with 1 method)
````

## 限界と未確認の点

- **対象のパラメータ**: 衝突演算子のスカラーは、計算全体で一様な値だけ。節点ごとの緩和率についての勾配
  (`relaxation_field`)も返るが、今回は使っていない。WALE は隣の節点の速度を読むので随伴の対象外のまま。
  `Smagorinsky` と多孔度(`brinkman`)の併用は、順方向と同じく受け付けない。`Smagorinsky` の随伴は、ここでの
  周期領域のほか、壁(halfway)・開境界・補間bounce-back のある小さな流路でも `C` の勾配が差分と合うことを
  テスト(test/parameter_identification.jl)で確かめた。`steady_adjoint` との組み合わせは試していない。
- **再同定したのは** BGK の `ν` と Smagorinsky(BGK) の `C_s`。TRT の `ν`・`Λ` と Smagorinsky(TRT) は勾配の
  一致だけを確かめた。周期の Taylor-Green 渦では `Λ` の感度がとても小さい(相対感度 `x dJ/dx` が `ν` の 5e-4 倍(10 ステップ)〜
  5e-6 倍(100 ステップ))。
  `Λ` は壁の位置に効くので、同定するなら壁のある流れを選ぶ。
- **観測は1時刻**(終端の速度場)。`VelocityMisfit` は時刻ごとに目標を変えられない。数時刻の観測を使うなら、
  `AdjointWorkspace` と `adjoint_step!` で自前の掃引を書き、観測の時刻で `∂J/∂f` を足す。
  (追記: その後 `VelocityMisfit(targets, times)` で複数時刻の観測を扱えるようにした。notebooks/26)
- **初期状態は固定**。勾配は初期分布を固定したもので、初期分布は平衡分布(`nonequilibrium = false`)にした。
  既定の `nonequilibrium = true` は粘性から初期分布を作るので、その分は勾配に入らない。
- **ノイズ**: 乱数列は3本だけで、ずれの分布(標準偏差)は線形化した見積もりとの桁の比較にとどまる。
- **GPU**: 随伴は CPU の `Array` でだけ動く(`_check_adjoint` が GPU の配列を受け付けない)。GPU では
  試していない。Enzyme の VJP は、以前の調査でカーネルの中から呼べなかったので、ホストのスレッドで回している。
- **checkpointing**: 実装していない。状態を全部保存する方式で、上の見積もりのとおり 3D の長い展開には
  足りない。
  (追記: その後 `adjoint_gradient` の `checkpoints` で入れた。notebooks/26)

## 計測

````julia
const TG_N, TG_ν = 32, 0.02          # 2次元 Taylor-Green 渦
const SL_N, SL_ν, SL_C = 64, 1e-4, 0.1   # double shear layer(U = 0.04、Re = U N / ν = 25600)

if !@isdefined(AD24_NO_AUTORUN)
    println("Julia $(VERSION)、スレッド $(Threads.nthreads())")

    println("\n# 1. 節点1つの衝突の VJP: Smagorinsky(BGK) の Enzyme 版と中心差分(h = 1e-6)")
    let lat = D2Q9(), fl = Tuple(0.01 .* pseudo(3, 9)), F = SVector(1e-4, -2e-4), λ = Tuple(pseudo(5, 9))
        sm = Smagorinsky(BGK(ν = 0.01); C = 0.15)
        _, g, _ = collision_vjp(EnzymeVJP(), sm, fl, lat, F, λ)
        J(op) = sum(λ .* node_collide(op, fl, lat, F))
        h = 1e-6
        fdω = (J(Smagorinsky(BGK(sm.op.ω + h), 0.15)) - J(Smagorinsky(BGK(sm.op.ω - h), 0.15))) / 2h
        fdC = (J(Smagorinsky(sm.op, 0.15 + h)) - J(Smagorinsky(sm.op, 0.15 - h))) / 2h
        @printf("  ∂/∂ω: Enzyme % .12e  差分 % .12e\n  ∂/∂C: Enzyme % .12e  差分 % .12e\n", g[1], fdω, g[2], fdC)
        z = ntuple(_ -> 0.0, 9)
        λin, gz, _ = collision_vjp(EnzymeVJP(), sm, z, lat, zero(F), λ)
        println("  ひずみがゼロの節点(静止状態)で NaN が出ないか: ", any(isnan, (λin..., gz...)) ? "出る" : "出ない")
    end

    println("\n# 2. 展開を通した勾配と中心差分(VelocityMisfit、観測は 0.75 x で作った終端の速度場)")
    check_header()
    checks = []
    let sim = taylor_green(TG_N; collision = BGK(ν = TG_ν), nonequilibrium = false)
        for N in (10, 30, 100)
            push!(checks, check_row("TG 2D 32²", sim, param_bgk_ν(), TG_ν, N))
            push!(checks, check_row("TG 2D 32²", sim, param_trt_ν(), TG_ν, N))
            push!(checks, check_row("TG 2D 32²", sim, param_trt_Λ(TG_ν), 3 / 16, N))
        end
    end
    let sim = shear_layer(SL_N; collision = BGK(ν = SL_ν), nonequilibrium = false)
        for N in (10, 30, 100)
            push!(checks, check_row("shear layer 2D 64²", sim, param_smag_C(SL_ν), SL_C, N))
            push!(checks, check_row("shear layer 2D 64²", sim, param_smag_C(SL_ν; inner = TRT), SL_C, N))
            push!(checks, check_row("shear layer 2D 64²", sim, param_smag_ν(SL_C), SL_ν, N))
        end
    end
    let sim = taylor_green_3d(16; collision = BGK(ν = 0.005), nonequilibrium = false)
        for N in (10, 30)
            push!(checks, check_row("TG 3D 16³(D3Q19)", sim, param_bgk_ν(), 0.005, N))
            push!(checks, check_row("TG 3D 16³(D3Q19)", sim, param_smag_C(0.005), SL_C, N))
        end
    end

    println("\n# 3. 感度: パラメータを 10% 変えたときの終端の速度場の相対変化、渦粘性と分子粘性の比(C_s = 0.1)")
    println("double shear layer 64²")
    sens_sl = sensitivity_table(op -> shear_layer(SL_N; collision = op, nonequilibrium = false), (1e-4, 5e-4, 2e-3),
                                SL_C, (100, 400, 1000))
    println("Taylor-Green 渦 32²")
    sens_tg = sensitivity_table(op -> taylor_green(TG_N; collision = op, nonequilibrium = false), (2e-3, 2e-2),
                                SL_C, (100, 400))

    println("\n# 4a. 同定: Taylor-Green 渦の ν(BGK、真値 $(TG_ν)、観測は 100 ステップ後の速度場)")
    tg = taylor_green(TG_N; collision = BGK(ν = TG_ν), nonequilibrium = false)
    tg_obs = observation(tg, 100, param_bgk_ν(), TG_ν)
    hist_tg = Dict()
    for x0 in (2TG_ν, 0.4TG_ν)
        t = @elapsed x, h = identify(tg, VelocityMisfit(tg_obs), 100, param_bgk_ν(), x0)
        hist_tg[x0] = h
        @printf("  初期値 %.4f → %.12f(真値との相対誤差 %.1e)、100 回、%.1f 秒\n", x0, x, abs(x / TG_ν - 1), t)
    end

    println("\n# 4b. 同定: double shear layer の C_s(Smagorinsky(BGK)、ν = $(SL_ν)、真値 $(SL_C)、観測は 400 ステップ後)")
    sl = shear_layer(SL_N; collision = BGK(ν = SL_ν), nonequilibrium = false)
    psl = param_smag_C(SL_ν)
    sl_obs = observation(sl, 400, psl, SL_C)
    hist_sl = Dict()
    for x0 in (2SL_C, 0.5SL_C)
        t = @elapsed x, h = identify(sl, VelocityMisfit(sl_obs), 400, psl, x0)
        hist_sl[x0] = h
        @printf("  初期値 %.3f → %.12f(真値との相対誤差 %.1e)、100 回、%.1f 秒\n", x0, x, abs(x / SL_C - 1), t)
    end

    println("\n# 4c. 観測にノイズを足す(double shear layer の C_s、初期値 0.2。ノイズは [-a, a] × U の一様、U = 0.04)")
    rms_u = sqrt(sum(abs2, sl_obs) / length(sl_obs))
    # 線形化した見積もり: 同定値のずれ ≈ ⟨ノイズ, ∂u/∂C⟩ / ‖∂u/∂C‖² なので、標準偏差は σ / ‖∂u/∂C‖
    # (σ = a U / √3 は一様ノイズの1成分の標準偏差)
    dudC = (first(final_velocity(sl, 400, psl.make(1.01SL_C))) .- first(final_velocity(sl, 400, psl.make(0.99SL_C)))) ./
           (0.02SL_C)
    @printf("  ‖∂u/∂C‖ = %.4f。ずれの標準偏差の見積もり: a × %.3f(相対値)\n", sqrt(sum(abs2, dudC)),
            0.04 / sqrt(3) / sqrt(sum(abs2, dudC)) / SL_C)
    noise_rows = []
    for a in (0.01, 0.05, 0.1), seed in (1, 2, 3)
        obs = observation(sl, 400, psl, SL_C; noise = a, scale = 0.04, seed)
        x, _ = identify(sl, VelocityMisfit(obs), 400, psl, 2SL_C)
        push!(noise_rows, (; a, seed, x))
        @printf("  a = %.2f(速度の rms %.4f に対して %.1f%%)  乱数 %d  → C_s = %.6f(%+.2e)\n", a, rms_u,
                100 * a * 0.04 / sqrt(3) / rms_u, seed, x, x / SL_C - 1)
    end

    println("\n# 5a. 展開の長さ: Taylor-Green 渦の ν(初期値 = 2 × 真値)")
    hor_tg = horizon_table(tg, param_bgk_ν(), TG_ν, 2TG_ν, (10, 30, 100, 300, 1000, 3000); identify_max = 3000)
    println("\n# 5b. 展開の長さ: double shear layer の C_s(初期値 = 2 × 真値)")
    hor_sl = horizon_table(sl, psl, SL_C, 2SL_C, (10, 30, 100, 300, 1000, 3200); identify_max = 3200)

    println("\n# 5c. 目的関数の形: J(C_s) / J(2 C_s*)(double shear layer)")
    Cs = SL_C .* 2 .^ range(-1, 1; length = 25)
    land = Dict(N => landscape(sl, psl, SL_C, N, Cs) for N in (100, 1000, 3200))
    for N in (100, 1000, 3200)
        Jn = land[N] ./ land[N][end]
        loc = [k for k in 2:length(Cs)-1 if Jn[k] < Jn[k-1] && Jn[k] < Jn[k+1]]
        @printf("  N = %4d: 内部の極小 %s\n", N, join((@sprintf("C = %.4f(J/J(2C*) = %.3f)", Cs[k], Jn[k]) for k in loc), "、"))
    end

    println("\n# 6. コストとメモリ(随伴1回 = 順方向で状態を保存 + 逆向き)")
    println("  問題                               ステップ  順方向      随伴        比       状態(式)    確保した量")
    costs = []
    let D2 = zeros(64, 64, 2), sim = taylor_green(64; collision = BGK(ν = TG_ν), nonequilibrium = false)
        push!(costs, cost_row("TG 2D 64² BGK(手書き VJP)", sim, VelocityMisfit(D2), 1000, BGK(ν = TG_ν)))
        push!(costs, cost_row("TG 2D 64² TRT(手書き VJP)", sim, VelocityMisfit(D2), 1000, TRT(ν = TG_ν)))
        push!(costs, cost_row("TG 2D 64² BGK(Enzyme VJP)", sim, VelocityMisfit(D2), 1000, BGK(ν = TG_ν);
                                vjp = EnzymeVJP()))
        push!(costs, cost_row("shear 2D 64² Smagorinsky(BGK)", sl, VelocityMisfit(D2), 1000, Smagorinsky(BGK(ν = SL_ν); C = SL_C)))
    end
    let sim = taylor_green_3d(32; collision = BGK(ν = 0.005), nonequilibrium = false), D3 = zeros(32, 32, 32, 3)
        push!(costs, cost_row("TG 3D 32³ BGK(手書き VJP)", sim, VelocityMisfit(D3), 50, BGK(ν = 0.005)))
        push!(costs, cost_row("TG 3D 32³ Smagorinsky(BGK)", sim, VelocityMisfit(D3), 50, Smagorinsky(BGK(ν = 0.005); C = SL_C)))
    end
    println("  状態の保存に要るメモリの見積もり((N + 1) × 格子点数 × Q × 8 バイト)")
    for (name, n, Q, N) in (("2D 256²", 256^2, 9, 1000), ("2D 1024²", 1024^2, 9, 1000), ("3D 64³", 64^3, 19, 100),
                            ("3D 128³", 128^3, 19, 100), ("3D 128³", 128^3, 19, 1000))
        @printf("    %-9s × %4d ステップ: %8.1f GB\n", name, N, (N + 1) * n * Q * 8 / 2^30)
    end

    # 図
    hist_series = [("TG ν、初期値 2ν*", [h.k for h in hist_tg[2TG_ν]], [abs(h.x / TG_ν - 1) for h in hist_tg[2TG_ν]], "#1f6fb4"),
                   ("TG ν、初期値 0.4ν*", [h.k for h in hist_tg[0.4TG_ν]], [abs(h.x / TG_ν - 1) for h in hist_tg[0.4TG_ν]], "#7fb2e0"),
                   ("shear C_s、初期値 2C*", [h.k for h in hist_sl[2SL_C]], [abs(h.x / SL_C - 1) for h in hist_sl[2SL_C]], "#d9711c"),
                   ("shear C_s、初期値 0.5C*", [h.k for h in hist_sl[0.5SL_C]], [abs(h.x / SL_C - 1) for h in hist_sl[0.5SL_C]], "#f0b27a")]
    write_lines_svg(figure_path("24_identification.svg"),
                    [(l, x .- 1, y, c) for (l, x, y, c) in hist_series];
                    xlabel = "更新の回数", ylabel = "|x / 真値 - 1|", logy = true, ylim = (1e-16, 10), yticks = 10.0 .^ (-16:4:0))
    write_lines_svg(figure_path("24_landscape.svg"),
                    [("N = 100", Cs, land[100] ./ land[100][end], "#1f6fb4"),
                     ("N = 1000", Cs, land[1000] ./ land[1000][end], "#2a9d4b"),
                     ("N = 3200", Cs, land[3200] ./ land[3200][end], "#d9711c")];
                    xlabel = "C_s(真値 0.1)", ylabel = "J(C_s) / J(0.2)", logx = true, logy = true,
                    xticks = [0.05, 0.07, 0.1, 0.14, 0.2], ylim = (1e-4, 3), yticks = 10.0 .^ (-4:0))
    nothing
end
````

````
Julia 1.12.5、スレッド 4

# 1. 節点1つの衝突の VJP: Smagorinsky(BGK) の Enzyme 版と中心差分(h = 1e-6)
  ∂/∂ω: Enzyme  1.073310523000e-02  差分  1.073310522751e-02
  ∂/∂C: Enzyme -1.259955030539e-03  差分 -1.259955029198e-03
  ひずみがゼロの節点(静止状態)で NaN が出ないか: 出ない

# 2. 展開を通した勾配と中心差分(VelocityMisfit、観測は 0.75 x で作った終端の速度場)
  問題                   パラメータ                           N    dJ/dx           相対誤差(h/x = 1e-02, 1e-03, 1e-04, 1e-05, 1e-06, 1e-07)   最小
  TG 2D 32²              ν (BGK)                              10    3.90464e-03   2e-05 2e-07 2e-09 1e-10 8e-10 4e-09   9.9e-11
  TG 2D 32²              ν (TRT)                              10    4.38086e-03   4e-05 4e-07 4e-09 1e-10 4e-11 1e-09   4.0e-11
  TG 2D 32²              Λ (TRT)                              10    2.17409e-07   8e-05 8e-07 8e-09 3e-09 3e-09 4e-07   3.1e-09
  TG 2D 32²              ν (BGK)                              30    3.05987e-02   9e-06 9e-08 9e-10 4e-11 2e-10 4e-09   3.7e-11
  TG 2D 32²              ν (TRT)                              30    3.06122e-02   1e-05 1e-07 1e-09 4e-11 2e-10 5e-10   4.2e-11
  TG 2D 32²              Λ (TRT)                              30    1.95175e-07   5e-05 5e-07 6e-09 6e-09 3e-08 1e-07   6.2e-09
  TG 2D 32²              ν (BGK)                             100    2.80184e-01   3e-05 3e-07 3e-09 8e-12 3e-10 9e-09   8.2e-12
  TG 2D 32²              ν (TRT)                             100    2.78690e-01   3e-05 3e-07 3e-09 7e-11 2e-10 2e-09   7.4e-11
  TG 2D 32²              Λ (TRT)                             100    1.52304e-07   2e-05 2e-07 2e-09 7e-09 2e-08 5e-07   2.2e-09
  shear layer 2D 64²     C_s (Smagorinsky(BGK))               10    4.93055e-05   2e-04 2e-06 2e-08 1e-11 2e-09 6e-08   1.2e-11
  shear layer 2D 64²     C_s (Smagorinsky(TRT))               10    3.15378e-04   2e-04 2e-06 2e-08 2e-10 4e-10 4e-10   1.6e-10
  shear layer 2D 64²     ν (Smagorinsky(BGK), C 固定)         10    1.14312e-03   1e-06 1e-08 8e-10 6e-09 1e-07 2e-07   7.6e-10
  shear layer 2D 64²     C_s (Smagorinsky(BGK))               30    3.36653e-04   2e-04 2e-06 2e-08 1e-10 1e-09 5e-08   1.5e-10
  shear layer 2D 64²     C_s (Smagorinsky(TRT))               30    2.22387e-03   1e-04 1e-06 1e-08 2e-10 9e-12 4e-09   8.7e-12
  shear layer 2D 64²     ν (Smagorinsky(BGK), C 固定)         30    9.55704e-03   3e-06 3e-08 7e-10 6e-09 1e-07 1e-07   7.0e-10
  shear layer 2D 64²     C_s (Smagorinsky(BGK))              100    2.65235e-03   1e-04 1e-06 1e-08 9e-11 2e-09 2e-08   9.2e-11
  shear layer 2D 64²     C_s (Smagorinsky(TRT))              100    1.16193e-02   9e-05 9e-07 9e-09 2e-10 3e-10 2e-09   1.6e-10
  shear layer 2D 64²     ν (Smagorinsky(BGK), C 固定)        100    6.52392e-02   8e-06 8e-08 1e-09 9e-09 1e-07 2e-07   1.1e-09
  TG 3D 16³(D3Q19)       ν (BGK)                              10    5.19633e-02   6e-06 6e-08 6e-10 1e-11 2e-09 2e-08   9.6e-12
  TG 3D 16³(D3Q19)       C_s (Smagorinsky(BGK))               10    2.70578e-05   2e-04 2e-06 2e-08 2e-10 1e-08 4e-08   2.5e-10
  TG 3D 16³(D3Q19)       ν (BGK)                              30    3.69174e-01   4e-05 4e-07 4e-09 1e-10 4e-10 2e-09   1.4e-10
  TG 3D 16³(D3Q19)       C_s (Smagorinsky(BGK))               30    1.55600e-04   2e-04 2e-06 2e-08 4e-10 9e-09 1e-07   4.5e-10

# 3. 感度: パラメータを 10% 変えたときの終端の速度場の相対変化、渦粘性と分子粘性の比(C_s = 0.1)
double shear layer 64²
  ν        ステップ   ν を10%: Δu/u   C_s を10%: Δu/u   ν_t/ν(平均)  ν_t/ν(最大)
  1.0e-04    100      2.049e-04         1.430e-03          0.600        3.754
  1.0e-04    400      6.056e-04         3.855e-03          0.482        3.835
  1.0e-04   1000      4.122e-03         2.599e-02          1.034        6.610
  5.0e-04    100      8.787e-04         1.272e-03          0.095        0.705
  5.0e-04    400      2.205e-03         2.790e-03          0.063        0.605
  5.0e-04   1000      7.032e-03         7.636e-03          0.088        0.552
  2.0e-03    100      2.535e-03         8.969e-04          0.015        0.147
  2.0e-03    400      5.512e-03         1.414e-03          0.014        0.101
  2.0e-03   1000      1.318e-02         2.713e-03          0.018        0.068
Taylor-Green 渦 32²
  ν        ステップ   ν を10%: Δu/u   C_s を10%: Δu/u   ν_t/ν(平均)  ν_t/ν(最大)
  2.0e-03    100      1.568e-03         2.673e-04          0.040        0.100
  2.0e-03    400      6.119e-03         9.345e-04          0.037        0.091
  2.0e-02    100      1.526e-02         2.222e-04          0.003        0.008
  2.0e-02    400      5.970e-02         6.857e-04          0.002        0.005

# 4a. 同定: Taylor-Green 渦の ν(BGK、真値 0.02、観測は 100 ステップ後の速度場)
  初期値 0.0400 → 0.020000000000(真値との相対誤差 2.0e-15)、100 回、1.6 秒
  初期値 0.0080 → 0.020000000000(真値との相対誤差 2.6e-15)、100 回、1.3 秒

# 4b. 同定: double shear layer の C_s(Smagorinsky(BGK)、ν = 0.0001、真値 0.1、観測は 400 ステップ後)
  初期値 0.200 → 0.100000000000(真値との相対誤差 1.2e-14)、100 回、39.2 秒
  初期値 0.050 → 0.100000000000(真値との相対誤差 4.9e-15)、100 回、39.0 秒

# 4c. 観測にノイズを足す(double shear layer の C_s、初期値 0.2。ノイズは [-a, a] × U の一様、U = 0.04)
  ‖∂u/∂C‖ = 0.9534。ずれの標準偏差の見積もり: a × 0.242(相対値)
  a = 0.01(速度の rms 0.0273 に対して 0.8%)  乱数 1  → C_s = 0.100033(+3.27e-04)
  a = 0.01(速度の rms 0.0273 に対して 0.8%)  乱数 2  → C_s = 0.100020(+2.00e-04)
  a = 0.01(速度の rms 0.0273 に対して 0.8%)  乱数 3  → C_s = 0.099444(-5.56e-03)
  a = 0.05(速度の rms 0.0273 に対して 4.2%)  乱数 1  → C_s = 0.100164(+1.64e-03)
  a = 0.05(速度の rms 0.0273 に対して 4.2%)  乱数 2  → C_s = 0.100099(+9.92e-04)
  a = 0.05(速度の rms 0.0273 に対して 4.2%)  乱数 3  → C_s = 0.097209(-2.79e-02)
  a = 0.10(速度の rms 0.0273 に対して 8.5%)  乱数 1  → C_s = 0.100331(+3.31e-03)
  a = 0.10(速度の rms 0.0273 に対して 8.5%)  乱数 2  → C_s = 0.100196(+1.96e-03)
  a = 0.10(速度の rms 0.0273 に対して 8.5%)  乱数 3  → C_s = 0.094391(-5.61e-02)

# 5a. 展開の長さ: Taylor-Green 渦の ν(初期値 = 2 × 真値)
  N      J(x0)        dJ/dx(x0)     差分との誤差  ‖∂J/∂f⁰‖     J(0.5x*)/J(x0)  J(1.5x*)/J(x0)  同定値/真値-1  随伴1回
  10     1.426e-04     1.3908e-02   2.0e-12       4.000e-02    0.292           0.257            6.7e-15       1 ms
  30     1.161e-03     1.1327e-01   3.9e-11       1.074e-01    0.265           0.256            2.2e-14       3 ms
  100    9.440e-03     8.7306e-01   6.9e-11       2.466e-01    0.315           0.270            2.0e-15       23 ms
  300    3.436e-02     2.7035e+00   7.2e-11       2.543e-01    0.493           0.311            2.2e-15       32 ms
  1000   1.790e-02     7.5131e-01   2.1e-11       2.119e-02    2.184           0.467           -3.3e-16       134 ms
  3000   5.948e-05     2.7185e-04   2.0e-10       2.555e-06    84.594           0.828            3.5e-06       352 ms

# 5b. 展開の長さ: double shear layer の C_s(初期値 = 2 × 真値)
  N      J(x0)        dJ/dx(x0)     差分との誤差  ‖∂J/∂f⁰‖     J(0.5x*)/J(x0)  J(1.5x*)/J(x0)  同定値/真値-1  随伴1回
  10     2.367e-05     6.1156e-04   1.4e-10       1.750e-02    0.068           0.180           -2.2e-10       14 ms
  30     1.502e-04     3.7507e-03   1.7e-10       4.006e-02    0.074           0.187           -1.9e-10       26 ms
  100    9.049e-04     1.9991e-02   1.8e-11       8.046e-02    0.102           0.215           -3.5e-12       109 ms
  300    3.036e-03     5.9025e-02   1.1e-11       1.201e-01    0.186           0.253           -4.0e-14       302 ms
  1000   4.245e-02     5.0408e-01   3.4e-10       1.857e+01    1.035           0.486           -2.2e-16       1106 ms
  3200   1.873e-01     2.2763e+00   1.6e-09       1.586e+02    0.834           1.154            7.7e-01       4274 ms

# 5c. 目的関数の形: J(C_s) / J(2 C_s*)(double shear layer)
  N =  100: 内部の極小 C = 0.1000(J/J(2C*) = 0.000)
  N = 1000: 内部の極小 C = 0.1000(J/J(2C*) = 0.000)
  N = 3200: 内部の極小 C = 0.0595(J/J(2C*) = 0.852)、C = 0.1000(J/J(2C*) = 0.000)、C = 0.1782(J/J(2C*) = 0.820)

# 6. コストとメモリ(随伴1回 = 順方向で状態を保存 + 逆向き)
  問題                               ステップ  順方向      随伴        比       状態(式)    確保した量
  TG 2D 64² BGK(手書き VJP)            1000     0.059 s     0.370 s     6.3 倍       281.5 MB      282.6 MB
  TG 2D 64² TRT(手書き VJP)            1000     0.065 s     0.403 s     6.2 倍       281.5 MB      282.6 MB
  TG 2D 64² BGK(Enzyme VJP)            1000     0.083 s     0.660 s     7.9 倍       281.5 MB      284.4 MB
  shear 2D 64² Smagorinsky(BGK)        1000     0.080 s     0.768 s     9.5 倍       281.5 MB      284.4 MB
  TG 3D 32³ BGK(手書き VJP)              50     0.069 s     0.381 s     5.5 倍       242.2 MB      257.5 MB
  TG 3D 32³ Smagorinsky(BGK)             50     0.073 s     0.618 s     8.4 倍       242.2 MB      257.8 MB
  状態の保存に要るメモリの見積もり((N + 1) × 格子点数 × Q × 8 バイト)
    2D 256²   × 1000 ステップ:      4.4 GB
    2D 1024²  × 1000 ステップ:     70.4 GB
    3D 64³    ×  100 ステップ:      3.7 GB
    3D 128³   ×  100 ステップ:     30.0 GB
    3D 128³   × 1000 ステップ:    297.2 GB

````

Adam の反復での、同定値と真値の相対誤差(青は Taylor-Green 渦の ν、橙は double shear layer の C_s):

![同定の履歴](figures/24_identification.svg)

double shear layer の目的関数 `J(C_s)`(観測は `C_s = 0.1` で作った `N` ステップ後の速度場。`C_s = 0.2` での
値で割った):

![目的関数の形](figures/24_landscape.svg)

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

