# 57. 接触角(濡れ性)の境界(issue #40)

`TwoPhase` の壁に接触角 `contact_angle`(度、`φ = 1` の相の内側で測る)を与える。
平らな壁に置いた2次元の液滴を平衡まで緩和させ、φ = 1/2 の等値線に円を当てはめて接触角を測り、
設定値と比べる。

## 結果

- 密度比 1、W = 4、初めの半径 R0 = 20 と 40 で、30°〜150° の7つの角度の測定値は設定値から
  1.8° 以内(60°〜150° では 0.6° 以内)。濡れる側(30°, 45°)では少し小さく出る(30° で 28.3°, 28.5°)。
  R0 を 20 から 40 にしても誤差はほとんど変わらない(W を固定しているので、界面の幅の離散化の誤差が残る)。
- 密度比 1000(液滴が重い相、動粘性率は液 0.002、気体 0.1)で 60° → 59.7°、120° → 120.6°
  (液の動粘性率 0.01 では 150000 ステップでもまだ動いていた)。3次元(D3Q19、R0 = 12)で
  60° → 59.4°、120° → 120.3°。
- φ の総和は丸め誤差(1e-15)まで保存する(半分の位置の跳ね返しで壁を通る流束が 0)。
- 既定(`contact_angle` を与えない、または 90)は、変更前の main と結果がビット単位で同じ
  (2次元の密度比 1000 の液滴と3次元の液滴で、φ、速度、圧力を比べた)。
- 固体側の値を Benioug の式 (37)–(38)(壁の面での中心差分)で作ると、cos θ が 2〜4% 大きく出た
  (30° → 25.4°、150° → 152.6°)。条件を壁の法線に沿って厳密に積分した形にして直した(下の「方式」)。

## 方式と出典

壁での条件は Benioug, Appl. Comput. Mech. 19 (2025) 21–48 の式 (3):

    ∂φ/∂n = (4/W) φ (1 - φ) cos θ     (n は流体から壁へ向かう単位法線)

この論文は保存型 Allen-Cahn の位相場と Fakhari ら (Phys. Rev. E 96, 053301 (2017)) の流れの模型
(このパッケージの `TwoPhase` と同じ組み合わせ)を3次元に広げたもの。

- tanh の分布 `interface_profile(d, W)` は `∇φ = (4/W) φ(1-φ) ∇d` を満たす。界面が壁と
  (φ = 1 の側で)角度 θ をなすとき、壁へ向かう法線 n について `n·∇d = cos θ`
  なので、まっすぐな界面はこの条件をちょうど満たす。符号はこの導出で決め、θ = 60° で液滴が
  広がることで確かめた(下の「符号の確かめ」)。論文の本文の「v·n = cos θ」の記述は式 (3) と
  符号が合わないように読めるので使わなかった。
- 表面エネルギーの形にすると、自由エネルギーの係数 `β = 12σ/W`, `κ = 3σW/2`(twophase.jl)から
  `√(2β/κ) = √(16/W²) = 4/W` で、立方の壁エネルギーの条件と同じ形になる。
- 差分が固体の節点に届く方向では、既存の中立の壁と同じ鏡映の節点 x_m(流体)の値を読む
  (`mirror_node`)。固体の節点 x_g と x_m は壁の面をはさんで 1/2 ずつ離れ、法線に沿って 1 離れている。
  新しく要るのは x_m の値から x_g の値への変換だけ。
- 変換は、条件を法線に沿うロジスティック方程式 `dφ/dn = (4 cos θ/W) φ(1-φ)` とみて、距離 1 だけ
  厳密に積分したもの:

      logit φ_g = logit φ_m + 4 cos θ / W,   φ_g = φ_m + k φ_m (1 - φ_m) / (1 + k φ_m),   k = e^{4 cos θ/W} - 1

  まっすぐな tanh の界面では厳密で、cos θ の1次は式 (3) そのもの。
- Benioug の論文は、壁の面での中心差分 `(φ_g - φ_m)/(2δ)`(式 37)と、壁の値
  `φ_b = (φ_g + φ_m)/2` で右辺を評価して得る2次方程式の解(式 38)を使う。抽出した本文では
  式 (38) の係数が `a = 4δ/ξ` と読めて cos θ が見当たらなかったので、自分で導き直すと
  `φ_g - φ_m = 2a φ_b (1 - φ_b)`, `a = 2 cos θ / W`(δ = 1/2)、
  `φ_g + φ_m = 4 φ_m / ((1 - a) + √((1 - a)² + 4a φ_m))`。これは厳密な積分より `φ_g - φ_m` が
  `φ_m = 1/2` で `(4 cos θ/W)³/192` だけ大きい(θ = 30°, W = 4 で 1.6%)。最初はこちらで実装し、
  測った cos θ が 2〜4% 大きく出たので、厳密な積分に変えた(下に記録)。
- 位相場の LB は半分の位置の跳ね返しなので、壁を通る流束は 0 のまま。接触角は差分 `∇φ`, `∇²φ`
  (鋭くする流束の法線と表面張力)に入るだけなので、φ の総和は丸め誤差まで保存する。差分の式で
  Allen-Cahn を解く方式では壁で質量がずれるので全体の補正が要る、と Bello ら
  (arXiv 2607.25444、2026) が書いているが、ここでは要らない。

幾何的な方式(壁に沿う勾配から法線方向の勾配を決める。Ding & Spelt (2007) などで知られ、Bello らの
式 (42)–(46) もこの形)も候補だったが、壁に沿う勾配を作る手間が増えるので、表面エネルギーの形にした。

````julia
ENV["GKSwstype"] = "100"   # GR をヘッドレスで
using LatticeBoltzmann
using Printf
using LinearAlgebra
using Plots

figure_path(name) = basename(pwd()) == "notebooks" ? joinpath(mkpath("figures"), name) :
                    joinpath(mktempdir(), name)
````

````
figure_path (generic function with 1 method)
````

## 測り方

下の壁(j = 1 が固体)の上に半円(90°)の液滴を置き、設定した接触角まで緩和させる。上の壁(j = ny)も
固体にして、y 方向の周期で液滴の頂上が下の壁とつながらないようにする。壁の面は y_w = 1.5。

φ = 1/2 の点を、各列(縦の走査)と各行(横の走査)で線形補間して集め、壁から W より遠い点に
円を当てはめる(Kåsa の代数的な最小2乗)。接触角は円と壁の交わりから(Bello らの式 57 と同じ)

    θ = acos((y_w - y_c) / R)

2次元では円の一部(弓形)なので、面積の保存から平衡の半径も出る:
`A = R² (θ - sin θ cos θ)`(θ はラジアン)。

````julia
function contour_points(φ, solid; level = 0.5)
    nx, ny = size(φ)
    pts = NTuple{2,Float64}[]
    for i in 1:nx, j in 1:ny-1
        (solid[i, j] || solid[i, j+1]) && continue
        a, b = φ[i, j] - level, φ[i, j+1] - level
        a * b < 0 && push!(pts, (i, j + a / (a - b)))
    end
    for j in 1:ny, i in 1:nx-1
        (solid[i, j] || solid[i+1, j]) && continue
        a, b = φ[i, j] - level, φ[i+1, j] - level
        a * b < 0 && push!(pts, (i + a / (a - b), j))
    end
    return pts
end
````

````
contour_points (generic function with 1 method)
````

代数的な円の当てはめ: x² + y² + D x + E y + F = 0

````julia
function fit_circle(pts)
    A = [p[k] for p in pts, k in 1:2]
    M = hcat(A, ones(length(pts)))
    rhs = -(A[:, 1] .^ 2 .+ A[:, 2] .^ 2)
    D, E, F = M \ rhs
    xc, yc = -D / 2, -E / 2
    return xc, yc, sqrt(xc^2 + yc^2 - F)
end

function measure_angle(tp; yw = 1.5, W = interface_width(tp))
    φ = scalar(tp)
    pts = filter(p -> p[2] > yw + W, contour_points(φ, issolid(tp)))
    xc, yc, R = fit_circle(pts)
    θ = acosd(clamp((yw - yc) / R, -1, 1))
    return (; θ, R, xc, yc, npts = length(pts))
end
````

````
measure_angle (generic function with 1 method)
````

2次元の液滴。`R0` は初めの半円の半径。

````julia
function sessile_drop(θ, R0; W = 4, M = 0.02, σ = 0.01, ν = 0.1, viscosity = (ν, ν), density = (1, 1),
                      T = Float64, nx = 6R0, ny = 2R0, kwargs...)
    xc = nx / 2 + 0.5
    TwoPhase(D2Q9(), (nx, ny); density, viscosity, surface_tension = σ, width = W,
             mobility = M, T, contact_angle = θ,
             solid = (i, j) -> j == 1 || j == ny,
             phase = (i, j) -> interface_profile(R0 - hypot(i - xc, j - 1.5), W), kwargs...)
end
````

````
sessile_drop (generic function with 1 method)
````

1000 ステップごとに角度を測り、変化が `tol`(度)より小さくなったら止める。終わりの近くでは角度は
1000 ステップごとにおよそ 0.9 倍ずつ設定値の側へ近づく(下の「収束の確かめ」)ので、止めたときの
残りは `tol` の約 10 倍(0.002 なら 0.02°)。

````julia
function relax!(tp; chunk = 1000, tol = 0.002, maxsteps = 400_000)
    θs = Float64[]
    prev = measure_angle(tp).θ
    while tp.nsteps < maxsteps
        step!(tp, chunk)
        m = measure_angle(tp)
        push!(θs, m.θ)
        abs(m.θ - prev) < tol && break
        prev = m.θ
    end
    return θs
end
````

````
relax! (generic function with 1 method)
````

## 符号の確かめ

θ = 60° で液滴が広がる(φ = 1 の相が壁を濡らす)ことを見る。

````julia
tp = sessile_drop(60, 20)
mass0 = sum(scalar(tp))
θhist = relax!(tp)
m = measure_angle(tp);
````

````julia
@printf("steps = %d, θ = %.2f°, R = %.2f, Σφ の相対変化 = %.1e, 最大の速さ = %.1e\n",
        tp.nsteps, m.θ, m.R, sum(scalar(tp)) / mass0 - 1,
        maximum(sqrt.(sum(abs2, velocity(tp); dims = 3))))
````

````
steps = 38000, θ = 59.42°, R = 32.38, Σφ の相対変化 = -3.3e-16, 最大の速さ = 4.1e-05

````

角度は 90° から 60° へ単調に近づき(1000 ステップごとの値は `θhist`)、Σφ は丸め誤差まで保存した。
θ < 90° で φ = 1 の相が壁を濡らす向きで、符号は合っている。

````julia
round.(θhist[1:4:end]; digits = 2)
````

````
10-element Vector{Float64}:
 84.89
 67.48
 62.6
 60.75
 59.99
 59.67
 59.52
 59.46
 59.44
 59.42
````

## 設定値と測定値(密度比 1、2段の格子)

半径 R0 = 20 と 40(界面の幅 W = 4 は格子単位で固定なので、細かい格子ほど液滴に比べて界面が薄い)。
領域は 6R0 × 2R0(30° の弓形の底の幅は約 4.2 R0)。動粘性率 0.1、σ = 0.01、M = 0.02、倍精度。
液滴の大きさで時間の尺度が変わるので、止める判定は角度の変化 `tol` で決める。
「面積から」は弓形の面積 `R² (θ - sin θ cos θ)` を初めの半円の面積に等しいとして出した半径。

````julia
angles = (30, 45, 60, 90, 120, 135, 150)
area_radius(θ, R0) = R0 * sqrt((π / 2) / (deg2rad(θ) - sind(θ) * cosd(θ)))

function sweep(R0; angles = angles, maxsteps = 400_000, kwargs...)
    rows = []
    for θ in angles
        tp = sessile_drop(θ, R0; kwargs...)
        mass0 = sum(scalar(tp))
        t = @elapsed relax!(tp; maxsteps)
        m = measure_angle(tp)
        push!(rows, (; θset = θ, R0, θ = m.θ, R = m.R, Rarea = area_radius(θ, R0), steps = tp.nsteps,
                     mass = sum(scalar(tp)) / mass0 - 1, time = t, φ = scalar(tp)))
        @printf("R0 = %3d  θ = %3d°: 測定 %6.2f° (差 %+5.2f°), R = %6.2f (面積から %6.2f), %6d steps, Σφ %.1e, %.0f s\n",
                R0, θ, m.θ, m.θ - θ, m.R, area_radius(θ, R0), tp.nsteps, rows[end].mass, t)
    end
    return rows
end

rows20 = sweep(20);
````

````
R0 =  20  θ =  30°: 測定  28.28° (差 -1.72°), R =  90.55 (面積から  83.28), 173000 steps, Σφ -2.3e-15, 39 s
R0 =  20  θ =  45°: 測定  43.95° (差 -1.05°), R =  48.45 (面積から  46.92),  68000 steps, Σφ 4.4e-16, 15 s
R0 =  20  θ =  60°: 測定  59.42° (差 -0.58°), R =  32.38 (面積から  31.98),  38000 steps, Σφ -3.3e-16, 8 s
R0 =  20  θ =  90°: 測定  89.99° (差 -0.01°), R =  20.00 (面積から  20.00),   6000 steps, Σφ -2.2e-16, 2 s
R0 =  20  θ = 120°: 測定 120.06° (差 +0.06°), R =  15.76 (面積から  15.77),  25000 steps, Σφ -1.4e-15, 6 s
R0 =  20  θ = 135°: 測定 134.85° (差 -0.15°), R =  14.84 (面積から  14.83),  33000 steps, Σφ -3.3e-16, 7 s
R0 =  20  θ = 150°: 測定 149.57° (差 -0.43°), R =  14.37 (面積から  14.35),  53000 steps, Σφ -3.3e-16, 12 s

````

````julia
rows40 = sweep(40);
````

````
R0 =  40  θ =  30°: 測定  28.46° (差 -1.54°), R = 179.70 (面積から 166.57), 315000 steps, Σφ 0.0e+00, 264 s
R0 =  40  θ =  45°: 測定  44.02° (差 -0.98°), R =  96.71 (面積から  93.84), 130000 steps, Σφ 2.2e-16, 108 s
R0 =  40  θ =  60°: 測定  59.44° (差 -0.56°), R =  64.74 (面積から  63.97),  73000 steps, Σφ 0.0e+00, 60 s
R0 =  40  θ =  90°: 測定  89.98° (差 -0.02°), R =  40.01 (面積から  40.00),   3000 steps, Σφ 0.0e+00, 2 s
R0 =  40  θ = 120°: 測定 120.34° (差 +0.34°), R =  31.48 (面積から  31.53),  50000 steps, Σφ 0.0e+00, 41 s
R0 =  40  θ = 135°: 測定 135.45° (差 +0.45°), R =  29.62 (面積から  29.66),  66000 steps, Σφ 2.2e-16, 55 s
R0 =  40  θ = 150°: 測定 150.52° (差 +0.52°), R =  28.69 (面積から  28.70), 102000 steps, Σφ 4.4e-16, 84 s

````

まとめの表(測定値は度)。

````julia
println("| 設定値 | R0 = 20 | R0 = 40 |")
println("|---:|---:|---:|")
for (a, b) in zip(rows20, rows40)
    @printf("| %d° | %.2f° (%+.2f) | %.2f° (%+.2f) |\n", a.θset, a.θ, a.θ - a.θset, b.θ, b.θ - b.θset)
end
````

````
| 設定値 | R0 = 20 | R0 = 40 |
|---:|---:|---:|
| 30° | 28.28° (-1.72) | 28.46° (-1.54) |
| 45° | 43.95° (-1.05) | 44.02° (-0.98) |
| 60° | 59.42° (-0.58) | 59.44° (-0.56) |
| 90° | 89.99° (-0.01) | 89.98° (-0.02) |
| 120° | 120.06° (+0.06) | 120.34° (+0.34) |
| 135° | 134.85° (-0.15) | 135.45° (+0.45) |
| 150° | 149.57° (-0.43) | 150.52° (+0.52) |

````

液滴の形(R0 = 40、φ = 1/2 の等値線)。下の壁の面は y = 1.5。

````julia
let p = plot(; aspect_ratio = :equal, xlabel = "x", ylabel = "y", legend = :outertopright,
             size = (900, 320), ylims = (0, 60), title = "R0 = 40, W = 4")
    for r in rows40
        nx, ny = size(r.φ)
        pts = contour_points(r.φ, [j == 1 || j == ny for i in 1:nx, j in 1:ny])
        scatter!(p, first.(pts), last.(pts); markersize = 1.5, markerstrokewidth = 0, label = "$(r.θset)°")
    end
    hline!(p, [1.5]; color = :black, label = "wall")
    savefig(p, figure_path("57_shapes.png"))
end;
````

![液滴の形](figures/57_shapes.png)

## 収束の確かめ(長く回す)

止める判定のあとも角度が動き続けていないかを、θ = 150° の R0 = 20 を 150000 ステップまで回して見る。

````julia
function long_history(θ, R0; nsteps = 300_000, chunk = 5000, kwargs...)
    tp = sessile_drop(θ, R0; kwargs...)
    hist = Tuple{Int,Float64,Float64}[]
    while tp.nsteps < nsteps
        step!(tp, chunk)
        push!(hist, (tp.nsteps, measure_angle(tp).θ, maximum(sqrt.(sum(abs2, velocity(tp); dims = 3)))))
    end
    return tp, hist
end

tpL, histL = long_history(150, 20; nsteps = 150_000)
foreach(h -> @printf("%7d steps: θ = %.3f°, 最大の速さ %.1e\n", h...), histL[1:3:end])
````

````
   5000 steps: θ = 131.597°, 最大の速さ 8.0e-04
  20000 steps: θ = 148.164°, 最大の速さ 8.8e-05
  35000 steps: θ = 149.421°, 最大の速さ 1.1e-04
  50000 steps: θ = 149.566°, 最大の速さ 1.1e-04
  65000 steps: θ = 149.584°, 最大の速さ 1.1e-04
  80000 steps: θ = 149.586°, 最大の速さ 1.1e-04
  95000 steps: θ = 149.586°, 最大の速さ 1.1e-04
 110000 steps: θ = 149.586°, 最大の速さ 1.1e-04
 125000 steps: θ = 149.586°, 最大の速さ 1.1e-04
 140000 steps: θ = 149.586°, 最大の速さ 1.1e-04

````

止める判定(上の表)の値との差は 0.02° 程度で、そのあとは動かない。速さは寄生流(1e-4 程度)。

## 界面の幅への依存

濡れる側(30°)の誤差は R0 を大きくしても(W = 4 のまま)ほとんど減らない。界面の幅の離散化の
誤差とみて、R0 = 20 で W を変える(W = 4 は上の表)。

````julia
function width_scan(θ, R0, widths; kwargs...)
    map(widths) do W
        tp = sessile_drop(θ, R0; W, kwargs...)
        relax!(tp)
        m = measure_angle(tp)
        @printf("θ = %3d°, R0 = %d, W = %d: 測定 %.2f° (差 %+.2f°), cos の比 %.4f, %d steps\n",
                θ, R0, W, m.θ, m.θ - θ, cosd(m.θ) / cosd(θ), tp.nsteps)
        (; θset = θ, R0, W, θ = m.θ)
    end
end

ws30 = width_scan(30, 20, (3, 5));
````

````
θ =  30°, R0 = 20, W = 3: 測定 27.43° (差 -2.57°), cos の比 1.0249, 176000 steps
θ =  30°, R0 = 20, W = 5: 測定 28.68° (差 -1.32°), cos の比 1.0130, 183000 steps

````

````julia
ws150 = width_scan(150, 20, (3, 5));
````

````
θ = 150°, R0 = 20, W = 3: 測定 150.87° (差 +0.87°), cos の比 1.0087, 48000 steps
θ = 150°, R0 = 20, W = 5: 測定 148.61° (差 -1.39°), cos の比 0.9857, 64000 steps

````

30° では W = 3, 4, 5 で 27.4°, 28.3°, 28.7° と W を広げるほど設定値に近づく。150° では
W = 5 で 148.6° と小さく出るが、この液滴(半径 14)では界面の幅が半径に比べて大きい。

### 最初の実装(Benioug の式 37–38)で測った値(記録)

固体側の値を壁の面での中心差分の2次方程式で作っていたとき(このファイルの以前の版で測定、
止める判定は同じ)の値。cos θ の比で 2〜4% 大きく、R0 を大きくしても減らなかった。

| 設定値 | R0 = 20 | 備考 |
|---:|---:|---|
| 30° | 25.40° | W = 3: 21.6°, W = 5: 26.9°, W = 6: 27.7° |
| 45° | 42.90° | |
| 60° | 59.13° | |
| 90° | 89.99° | |
| 120° | 120.35° | |
| 135° | 135.84° | |
| 150° | 152.58° | W = 3: 156.8°, W = 5: 150.5°, W = 6: 149.4° |

厳密な積分の形(現在)では W = 4 で 30° → 28.3°, 150° → 149.6° になった。

## テスト用の小さな液滴

テスト(test/contact_angle.jl)は数秒で終わらせたいので、R0 = 12 で 20000 ステップだけ回したときの
角度を見て、許す誤差(1.5°)を決める。

````julia
function small_case(θ; R0 = 12, nsteps = 20_000, T = Float64)
    tp = sessile_drop(θ, R0; T)
    mass0 = sum(scalar(tp))
    t = @elapsed step!(tp, nsteps)
    m = measure_angle(tp)
    @printf("R0 = %d, θ = %3d°, %d steps (%s): 測定 %.2f° (差 %+.2f°), Σφ %.1e, %.1f s\n",
            R0, θ, nsteps, T, m.θ, m.θ - θ, sum(scalar(tp)) / mass0 - 1, t)
    return m.θ
end

foreach(θ -> small_case(θ), (45, 60, 120, 135))
small_case(60; T = Float32);
````

````
R0 = 12, θ =  45°, 20000 steps (Float64): 測定 44.46° (差 -0.54°), Σφ -4.4e-16, 2.6 s
R0 = 12, θ =  60°, 20000 steps (Float64): 測定 59.50° (差 -0.50°), Σφ 2.2e-16, 2.4 s
R0 = 12, θ = 120°, 20000 steps (Float64): 測定 119.56° (差 -0.44°), Σφ -1.4e-15, 2.4 s
R0 = 12, θ = 135°, 20000 steps (Float64): 測定 133.83° (差 -1.17°), Σφ -1.0e-15, 2.4 s
R0 = 12, θ =  60°, 20000 steps (Float32): 測定 59.50° (差 -0.50°), Σφ 8.2e-06, 3.6 s

````

単精度では Σφ の相対変化が 1e-5 程度になる(丸め誤差)。

## 3次元(D3Q19)

3次元でも同じ境界が働くかを、R0 = 12 の半球の液滴で見る(壁は z = 1 と z = nz、領域 48 × 48 × 24)。
中心を節点に置き、中央の xz 面の φ に円を当てはめる。

````julia
function sessile_drop3d(θ, R0; W = 4, M = 0.02, σ = 0.01, ν = 0.1, T = Float64,
                        nx = 4R0, nz = 2R0)
    c = nx ÷ 2
    TwoPhase(D3Q19(), (nx, nx, nz); density = (1, 1), viscosity = (ν, ν), surface_tension = σ,
             width = W, mobility = M, T, contact_angle = θ,
             solid = (i, j, k) -> k == 1 || k == nz,
             phase = (i, j, k) -> interface_profile(R0 - sqrt((i - c)^2 + (j - c)^2 + (k - 1.5)^2), W))
end

function measure_angle3d(tp; yw = 1.5, W = interface_width(tp))
    c = size(tp)[1] ÷ 2
    φ = scalar(tp)[:, c, :]
    pts = filter(p -> p[2] > yw + W, contour_points(φ, issolid(tp)[:, c, :]))
    xc, yc, R = fit_circle(pts)
    return (; θ = acosd(clamp((yw - yc) / R, -1, 1)), R)
end

function case3d(θ; R0 = 12, nsteps = 20_000, chunk = 5000)
    tp = sessile_drop3d(θ, R0)
    mass0 = sum(scalar(tp))
    hist = Float64[]
    t = @elapsed while tp.nsteps < nsteps
        step!(tp, chunk)
        push!(hist, measure_angle3d(tp).θ)
    end
    # 球冠の体積の保存から決まる半径(Benioug の式 46)
    Rcap = R0 * cbrt(2 / (2 - 3cosd(θ) + cosd(θ)^3))
    m = measure_angle3d(tp)
    @printf("3D R0 = %d, θ = %3d°: 測定 %.2f° (差 %+.2f°), R = %.2f (体積から %.2f), Σφ %.1e, %.0f s\n",
            R0, θ, m.θ, m.θ - θ, m.R, Rcap, sum(scalar(tp)) / mass0 - 1, t)
    println("  5000 ステップごとの角度: ", round.(hist; digits = 2))
    return (; θset = θ, θ = m.θ, R = m.R, Rcap, hist)
end

r3d = [case3d(60), case3d(120)];
````

````
3D R0 = 12, θ =  60°: 測定 59.39° (差 -0.61°), R = 17.83 (体積から 17.68), Σφ 4.4e-16, 162 s
  5000 ステップごとの角度: [60.66, 59.46, 59.39, 59.39]
3D R0 = 12, θ = 120°: 測定 120.25° (差 +0.25°), R = 10.05 (体積から 10.08), Σφ -4.4e-16, 161 s
  5000 ステップごとの角度: [119.02, 120.2, 120.25, 120.25]

````

## 密度比 1000

液滴(φ = 1)を重い相にする。密度比 1000、動粘性率は液 0.002、気体 0.1(粘性率の比 20)。
慣性で角度が振動するので、止める判定は使わず、5000 ステップごとの角度の履歴を見る。
(液の動粘性率 0.01 では緩和が遅く、150000 ステップで 60° → 66.6°、120° → 118.8° とまだ動いていた。)

````julia
function heavy_case(θ; R0 = 20, nsteps = 200_000, viscosity = (0.002, 0.1))
    tp, hist = long_history(θ, R0; nsteps, density = (1000, 1), viscosity)
    m = measure_angle(tp)
    @printf("密度比 1000, R0 = %d, θ = %3d°: 測定 %.2f° (差 %+.2f°), 最大の速さ %.1e\n",
            R0, θ, m.θ, m.θ - θ, hist[end][3])
    println("  角度の履歴(10000 ステップごと): ", [round(h[2]; digits = 2) for h in hist[2:2:end]])
    return (; θset = θ, θ = m.θ, hist)
end

heavy = [heavy_case(60), heavy_case(120)];
````

````
密度比 1000, R0 = 20, θ =  60°: 測定 59.71° (差 -0.29°), 最大の速さ 6.1e-06
  角度の履歴(10000 ステップごと): [87.67, 77.8, 69.54, 65.21, 63.25, 62.17, 61.43, 60.89, 60.52, 60.27, 60.1, 59.98, 59.89, 59.83, 59.79, 59.76, 59.74, 59.72, 59.71, 59.71]
密度比 1000, R0 = 20, θ = 120°: 測定 120.60° (差 +0.60°), 最大の速さ 6.5e-06
  角度の履歴(10000 ステップごと): [94.22, 106.11, 118.46, 124.57, 125.21, 123.38, 121.37, 120.22, 119.94, 120.13, 120.43, 120.63, 120.69, 120.68, 120.63, 120.6, 120.59, 120.59, 120.59, 120.6]

````

## 設定値と測定値の差の図

````julia
let p = plot(; xlabel = "set angle [°]", ylabel = "measured - set [°]", legend = :bottomright,
             xticks = collect(angles), size = (700, 420))
    hline!(p, [0]; color = :gray, label = "")
    plot!(p, [r.θset for r in rows20], [r.θ - r.θset for r in rows20]; marker = :circle, label = "2D, R0 = 20")
    plot!(p, [r.θset for r in rows40], [r.θ - r.θset for r in rows40]; marker = :square, label = "2D, R0 = 40")
    scatter!(p, [r.θset for r in heavy], [r.θ - r.θset for r in heavy]; marker = :diamond, markersize = 6,
             label = "2D, R0 = 20, density ratio 1000")
    scatter!(p, [r.θset for r in r3d], [r.θ - r.θset for r in r3d]; marker = :utriangle, markersize = 6,
             label = "3D (D3Q19), R0 = 12")
    savefig(p, figure_path("57_error.png"))
end;
````

![設定値と測定値の差](figures/57_error.png)

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

