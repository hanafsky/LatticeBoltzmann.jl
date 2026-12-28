# # 固体の熱伝導と流れの熱輸送の連成(共役熱伝達)の検証(issue #192)
#
# `ScalarField(…; conducting, capacity)` と `ThermalFlow(…; solids)` を、厳密解と文献の値に比べる。方式の試作は
# scripts/86_conjugate_heat_prototype.jl。引数で部分を選べる(`julia -t 2 scripts/87_conjugate_heat.jl contact house`)。
#
# - `contact`: 温度の違う 2 つの物体の接触(非定常)
# - `layers`: 定常の 2 層、熱伝導率の比 10⁴
# - `channel`: 流れのある層と固体の層、壁の温度が `cos(kx + ωt)`
# - `cylinder`: 一様な温度勾配の中の円柱(階段状の界面だけの誤差)と、2 層の円環
# - `house`: 伝導する正方形を中央に置いたキャビティ(House, Beckermann & Smith 1990)
# - `float32`: 熱容量の大きい固体がゆっくり温まるときの単精度の誤差
# - `chip`: 固体の発熱と熱の収支

using LatticeBoltzmann, Printf
using LinearAlgebra: \

# ## 1. 接触
# 相補誤差関数(Simpson 則)
function erfc_(x)
    x < 0 && return 2 - erfc_(-x)
    x > 6 && return 0.0
    n = 400; h = x / n
    return 1 - 2 / sqrt(π) * h / 3 * sum((i in (0, n) ? 1 : isodd(i) ? 4 : 2) * exp(-(i * h)^2) for i in 0:n)
end

# 左は固体(T = 1)、右は流体(T = 0)。`Rk`、`RC` は固体 ÷ 流体、`N` は片側の節点の数、`α` は流体の拡散係数
function contact(N, Rk, RC; α = 0.02, Fo = 0.01, T = Float64, lattice = D2Q5(), kw...)
    n = 2N + 2
    dims = ntuple(d -> d == 1 ? n : 1, spacedim(lattice))
    left(i) = 1 < i <= N + 1
    field = ScalarField(lattice, dims; T, κ = (i, _...) -> left(i) ? α * Rk : α, capacity = (i, _...) -> left(i) ? RC : 1.0,
                        solid = (i, _...) -> i <= N + 1 || i == n, conducting = (i, _...) -> left(i),
                        initial = (i, _...) -> left(i) ? 1.0 : 0.0, wall_value = (i, _...) -> i == 1 ? 1.0 : i == n ? 0.0 : nothing, kw...)
    αl = α * Rk / RC
    nt = round(Int, Fo * N^2 / max(α, αl))
    step!(field, nt)
    E = sqrt(Rk * RC); Ti = E / (1 + E)
    exact(y) = y < 0 ? 1 - erfc_(-y / (2 * sqrt(αl * nt))) / (1 + E) : Ti * erfc_(y / (2 * sqrt(α * nt)))
    φ = vec(scalar(field))[2:n-1]
    err = maximum(abs(φ[j] - exact(j - N - 0.5)) for j in 1:2N)
    return (; err, Ti = (Rk * φ[N] + φ[N+1]) / (Rk + 1), exact = Ti, nt)
end

function contacts()
    println("1. 接触")
    for lattice in (D2Q5(), D3Q7())
        e = [contact(N, 4, 4; lattice) for N in (50, 100, 200)]
        @printf("  %s k 比 4、C 比 4: 界面 %.5f(厳密 0.8)、N = 50、100、200 の最大誤差 %.2e、%.2e、%.2e\n", nameof(typeof(lattice)),
                e[end].Ti, getfield.(e, :err)...)
    end
    for (name, Rk, RC, N, Fo) in (("金属と空気", 1e4, 3000.0, 100, 0.01), ("アルミと水", 390.0, 0.58, 1600, 0.026)), Λ in (nothing, 1 / 4)
        r = contact(N, Rk, RC; Fo, Λ)
        @printf("  %s(k 比 %g、C 比 %g)%s: 界面 %.5f(厳密 %.5f)、最大誤差 %.1e\n", name, Rk, RC, Λ === nothing ? "BGK" : "TRT", r.Ti, r.exact, r.err)
    end
end

# ## 2. 定常の 2 層
function layers()
    println("2. 定常の 2 層(k 比 10⁴)")
    N = 8
    for C in (1.0, 10.0), T in (Float64, Float32)
        k(i) = i <= N + 1 ? 500.0 : 0.05
        R = N / 500 + N / 0.05
        φ(i) = i <= N + 1 ? 1 - (i - 1.5) / 500 / R : (2N + 1.5 - i) / 0.05 / R
        field = ScalarField(D2Q5(), (2N + 2, 1); T, κ = (i, _) -> k(i), capacity = (i, _) -> i <= N + 1 ? C : 1.0,
                            solid = (i, _) -> i <= N + 1 || i == 2N + 2, conducting = (i, _) -> 1 < i <= N + 1,
                            wall_value = (i, _) -> i == 1 ? 1.0 : i == 2N + 2 ? 0.0 : nothing, initial = (i, _) -> φ(i))
        step!(field, 100_000)
        @printf("  C 比 %4.1f %s: 最大誤差 %.1e\n", C, T, maximum(abs(scalar(field)[i, 1] - φ(i)) for i in 2:2N+1))
    end
end

# ## 3. 流れのある層と固体の層
# `T = Re[e^{i(κx + ωt)} f(y)]`、各層で `f'' = λ² f`、`λ² = κ² + i(ω + u κ)/α`。両端で f = 1、界面で f と k f' が連続
function channel(H, α2, k2; α1 = 0.05, Pe = 20, W = 20, periods = 1.5, Λ = 1 / 4)
    h = H ÷ 2
    U = Pe * α1 / H
    κ, ω = 2π / H, W * α1 / H^2
    λ1, λ2 = sqrt(κ^2 + im * (ω + U * κ) / α1), sqrt(κ^2 + im * ω / (α1 * α2))
    A = ComplexF64[1 1 0 0; 0 0 exp(λ2*h) exp(-λ2*h); exp(λ1*h) exp(-λ1*h) -1 -1; λ1*exp(λ1*h) -λ1*exp(-λ1*h) -k2*λ2 k2*λ2]
    a = A \ ComplexF64[1, 1, 0, 0]
    f(y) = y < h ? a[1] * exp(λ1 * y) + a[2] * exp(-λ1 * y) : a[3] * exp(λ2 * (y - h)) + a[4] * exp(-λ2 * (y - h))
    φ(x, y, t) = real(cis(κ * x + ω * t) * f(y))
    fluid(j) = 1 < j <= h + 1
    field = ScalarField(D2Q5(), (H, H + 2); T = Float64, Λ, κ = (i, j) -> fluid(j) ? α1 : α1 * k2,
                        capacity = (i, j) -> fluid(j) ? 1.0 : k2 / α2, solid = (i, j) -> !fluid(j),
                        conducting = (i, j) -> h + 1 < j < H + 2, velocity = (U, 0.0), initial = (i, j) -> φ(i, j - 1.5, 0),
                        wall_value = (i, j) -> j in (1, H + 2) ? cos(κ * i) : nothing)
    nt = round(Int, periods * 2π / ω)
    for n in 1:nt
        ## 壁のリンクの中央を通るのは半ステップ目
        set_wall_value!(field, (i, j) -> j in (1, H + 2) ? cos(κ * i + ω * (n - 0.5)) : nothing)
        step!(field)
    end
    d = scalar(field)[:, 2:H+1] - [φ(i, j - 0.5, nt) for i in 1:H, j in 1:H]
    return sqrt(sum(abs2, d) / sum(abs2, φ(i, j - 0.5, nt) for i in 1:H, j in 1:H))
end

function channels()
    println("3. 流れのある層と固体の層(相対 L2 誤差、H = 16、32、64)")
    for (α2, k2) in ((10, 100), (1, 0.4))
        e = [channel(H, α2, k2) for H in (16, 32, 64)]
        @printf("  k 比 %g、C 比 %g: %.2e、%.2e、%.2e(次数 %.2f、%.2f)\n", k2, k2 / α2, e..., log2(e[1] / e[2]), log2(e[2] / e[3]))
    end
end

# ## 4. 曲がった界面
# 熱伝導率の比 `K` の円柱(半径 `R`)が一様な温度勾配の中にある。中は `T = 2x/(K+1)`、外は `T = x (1 - (K-1)/(K+1) R²/r²)`。箱
# (一辺 4R)の壁の温度は厳密解で与えるので、誤差は階段状の界面だけから来る。円柱の中心を格子に対して 4 通りにずらして平均する
function cylinder(R, K; offset = (0.0, 0.0), Λ = 1 / 4)
    n = 4R + 2
    x0 = (n + 1) / 2 .+ offset
    φ(x, y) = (r2 = x^2 + y^2; (r2 < R^2 ? 2x / (K + 1) : x * (1 - (K - 1) / (K + 1) * R^2 / r2)) / R)
    inside(i, j) = (i - x0[1])^2 + (j - x0[2])^2 < R^2
    wall(i, j) = i in (1, n) || j in (1, n)
    ## 壁(節点の中間)の位置の値
    w(i, j) = wall(i, j) ? φ(clamp(i, 1.5, n - 0.5) - x0[1], clamp(j, 1.5, n - 0.5) - x0[2]) : nothing
    ## 定常解だけが要るので熱容量の比は 1
    κ = K > 1 ? 1 / 6 : 1 / 6 / K
    field = ScalarField(D2Q5(), (n, n); T = Float64, Λ, κ = (i, j) -> inside(i, j) ? κ * K : κ, solid = (i, j) -> wall(i, j) || inside(i, j),
                        conducting = inside, wall_value = w, initial = (i, j) -> φ(i - x0[1], j - x0[2]))
    step!(field, 200R^2)
    a = scalar(field)
    d = [(a[i, j] - φ(i - x0[1], j - x0[2]))^2 for i in 2:n-1, j in 2:n-1]
    ## 円柱の中の勾配(厳密には 2/(K+1)/R)
    c = [(i - x0[1], a[i, j]) for i in 1:n, j in 1:n if inside(i, j)]
    g = sum(x * t for (x, t) in c) / sum(x^2 for (x, _) in c)
    return sqrt(sum(d) / length(d)), abs(g * R * (K + 1) / 2 - 1)
end

# 2 層の円環(半径の比 1 : 2 : 3)。内側の半径 `R` の壁が T = 1、固体(k = K)、半径 2R の外は流体(k = 1)、3R の壁が T = 0
function annulus(R, K; offset = (0.0, 0.0), Λ = 1 / 4)
    n = 6R + 4
    x0 = (n + 1) / 2 .+ offset
    r(i, j) = hypot(i - x0[1], j - x0[2])
    κ = 1 / 6 / max(K, 1) * min(K, 6)
    field = ScalarField(D2Q5(), (n, n); T = Float64, Λ, κ = (i, j) -> r(i, j) < 2R ? κ * K : κ,
                        solid = (i, j) -> r(i, j) < 2R || r(i, j) >= 3R, conducting = (i, j) -> R <= r(i, j) < 2R,
                        wall_value = (i, j) -> r(i, j) < R ? 1.0 : r(i, j) >= 3R ? 0.0 : nothing, initial = 0.5)
    step!(field, 60R^2 * ceil(Int, 1 / 6 / κ))
    Q = sum(boundary_flux(field)[i, j] for i in 1:n, j in 1:n if r(i, j) < 1.5R)
    Qe = 2π * κ / (log(2) / K + log(1.5))
    return Q / Qe - 1
end

function cylinders()
    offsets = ((0.0, 0.0), (0.5, 0.0), (0.25, 0.15), (0.4, 0.35))
    println("4. 一様な温度勾配の中の円柱(4 通りの位置の平均)")
    for K in (0.1, 10.0, 1000.0)
        e = [[cylinder(R, K; offset) for offset in offsets] for R in (6, 12, 24)]
        l2, g = [sum(first, x) / 4 for x in e], [sum(last, x) / 4 for x in e]
        @printf("  k 比 %6g: 温度の L2 誤差 R = 6、12、24 で %.2e、%.2e、%.2e(次数 %.2f、%.2f)、円柱の中の勾配の誤差 %.2f、%.2f、%.2f %%\n",
                K, l2..., log2(l2[1] / l2[2]), log2(l2[2] / l2[3]), 100 .* g...)
    end
    for Λ in (nothing, 1 / 4), R in (6, 12)
        l2, g = cylinder(R, 1000.0; offset = (0.25, 0.15), Λ)
        @printf("  k 比 1000、R = %2d、%s: 温度の L2 誤差 %.2e、円柱の中の勾配の誤差 %.3g 倍\n", R, Λ === nothing ? "BGK" : "TRT", l2, g)
    end
    println("  2 層の円環、熱流の相対誤差(絶対値の平均)")
    for K in (0.25, 4.0)
        e = [sum(abs(annulus(R, K; offset)) for offset in offsets) / 4 for R in (6, 12, 24)]
        @printf("  k 比 %4g: R = 6、12、24 で %.2f、%.2f、%.2f %%\n", K, 100 .* e...)
    end
end

# ## 5. 伝導する正方形を中央に置いたキャビティ
# House, Beckermann & Smith (1990) の表 2。左の壁が高温、右が低温、上下は断熱。一辺 0.5 の正方形、Pr = 0.71
function house(H, Ra, kr; C = 1.0, T = Float64, U = 0.1, tol = 1e-5, Λ = 1 / 4)
    Pr, N = 0.71, H + 2
    wall(i, j) = i in (1, N) || j in (1, N)
    block(i, j) = H ÷ 4 + 1 < i <= 3H ÷ 4 + 1 && H ÷ 4 + 1 < j <= 3H ÷ 4 + 1
    ν = Ra == 0 ? 0.05 : U * H * sqrt(Pr / Ra)
    κ = ν / Pr
    sim = Simulation(D2Q9(), (N, N); T, collision = TRT(ν = ν), solid = (i, j) -> wall(i, j) || block(i, j),
                     force = zeros(T, N, N, 2))
    hot, cold = ((i, j) -> i == 1), ((i, j) -> i == N)
    tf = ThermalFlow(sim; κ, Λ, gravity = (0, -Ra * ν * κ / H^3), T_ref = 0.5, initial = (i, j) -> 1 - (i - 1.5) / H,
                     boundaries = (hot => WallTemperature(1), cold => WallTemperature(0)),
                     solids = block => SolidMaterial(conductivity = kr, heat_capacity = C))
    Nu() = nusselt(tf, hot; L = H, ΔT = 1)
    old, chunk = Nu(), round(Int, 0.1 * H^2 / κ)
    for _ in 1:60
        step!(tf, chunk)
        new = Nu()
        abs(new - old) < tol * abs(new) && break
        old = new
    end
    return (; Nu = Nu(), Nuc = -nusselt(tf, cold; L = H, ΔT = 1), Q = heat_flux(tf, block), steps = tf.nsteps)
end

function houses(Hs = (64, 128))
    println("5. 伝導する正方形を中央に置いたキャビティ(House ほか 1990、表 2)")
    for (Ra, refs) in ((0, (0.7069, 1.0, 1.4138)), (1e5, (4.6257, 4.5061, 4.3221))), (kr, ref) in zip((0.2, 1.0, 5.0), refs)
        for H in Hs
            r = house(H, Ra, kr)
            @printf("  Ra = %g k* = %g H = %3d: Nu 高温 %.4f 低温 %.4f、文献 %.4f(%+.2f %%)、正方形から出る熱 %.1e、%d ステップ\n",
                    Ra, kr, H, r.Nu, r.Nuc, ref, 100 * (r.Nu / ref - 1), r.Q, r.steps)
            flush(stdout)
        end
    end
end

# ## 6. 単精度
# 発熱で熱容量の大きい固体が温まる(両端は 0 度の壁)。単精度と倍精度の差を、そのときの最高温度に対する割合で見る
function heating(::Type{T}, C, n; N = 16, Rk = 1e3, α = 0.05) where {T}
    s(i) = N + 1 < i <= 2N + 1
    field = ScalarField(D2Q5(), (3N + 2, 1); T, κ = (i, _) -> s(i) ? α * Rk : α, capacity = (i, _) -> s(i) ? C : 1.0,
                        solid = (i, _) -> i == 1 || i == 3N + 2 || s(i), conducting = (i, _) -> s(i),
                        wall_value = (i, _) -> i in (1, 3N + 2) ? 0.0 : nothing, source = (i, _) -> s(i) ? α / (N * N) : 0.0)
    step!(field, n)
    return scalar(field)
end

function float32()
    println("6. 単精度(定常の最高温度は約 0.5)")
    for C in (1.0, 100.0, 3000.0), tn in (0.1, 1.0, 8.0)
        ## 時定数 `C N / (2 α / N)`
        n = round(Int, tn * C * 16^2 / 2 / 0.05)
        a, b = heating(Float64, C, n), heating(Float32, C, n)
        @printf("  C 比 %5g、時間 %.1f 時定数(%8d ステップ): 最高温度 %.4f、単精度との差 %.1e\n", C, tn, n, maximum(a), maximum(abs, a - b) / maximum(a))
    end
end

# ## 7. 固体の発熱と熱の収支
# 流路の下の壁に置いた発熱体(熱容量は流体の 2 倍)を流れが冷やす
function chip()
    println("7. 発熱体のある流路")
    nx, ny = 96, 34
    wall(i, j) = j == 1 || j == ny
    block(i, j) = 25 <= i <= 40 && 2 <= j <= 11
    sim = Simulation(D2Q9(), (nx, ny); T = Float64, collision = TRT(ν = 0.05), solid = (i, j) -> wall(i, j) || block(i, j),
                     velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.04 * 4 * (j - 1.5) * (ny - 0.5 - j) / (ny - 2)^2, 0.0) : nothing,
                     density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing, outflow = AveragedOutflow())
    q = 1e-4
    inlet, outlet = ((i, j) -> i == 1), ((i, j) -> i == nx)
    tf = ThermalFlow(sim; κ = 0.05, initial = 0.0, boundaries = (inlet => InletTemperature(0.0), outlet => OutletZeroGradient()),
                     solids = block => SolidMaterial(conductivity = 20, heat_capacity = 2, heat_source = q))
    step!(tf, 60_000)
    hot = maximum_temperature(tf)
    @printf("  発熱 %.6e、界面から流体へ %.6e、出入口から %.6e、最高温度 %.4f(節点 %s)\n", q * 160, heat_flux(tf, block),
            -heat_flux(tf, inlet) - heat_flux(tf, outlet), hot.value, Tuple(hot.index))
end

if abspath(PROGRAM_FILE) == @__FILE__
    parts = ["contact" => contacts, "layers" => layers, "channel" => channels, "cylinder" => cylinders, "house" => houses,
             "float32" => float32, "chip" => chip]
    for (name, f) in parts
        isempty(ARGS) || name in ARGS || continue
        f()
        flush(stdout)
    end
end

# ## 結果(2026-12-28)
#
# 1. **接触**(k 比 4、C 比 4): 界面の温度は 0.80000。最大誤差は N = 50、100、200 で 1.02e-3、2.56e-4、6.40e-5(2 次)。D3Q7 も
#    同じ。階段状の初期温度から `nonequilibrium = false` で始めると 1.3e-4(N = 100)と小さい。金属と空気(k 比 10⁴、C 比 3000)は
#    BGK 1.4e-3、TRT 1.1e-3、アルミと水(k 比 390、C 比 0.58)は 1.8e-4 と 3.4e-4 で、ここでは BGK と TRT の優劣は決まらない。
# 2. **定常の 2 層**(k 比 10⁴): 倍精度で 1.2e-15(C 比 1)、1.1e-14(C 比 10)、単精度で 1.4e-6 と 2.3e-6。
# 3. **流れのある 2 層**: 相対 L2 誤差は k 比 100、C 比 10 で 3.15e-2、8.55e-3、2.18e-3、k 比 0.4、C 比 0.4 で 3.40e-2、9.22e-3、
#    2.35e-3(H = 16、32、64)。次数は 1.88 と 1.97。
# 4. **曲がった界面**(階段状): 円柱の温度の次数は 1.1–1.5(R = 6–24)。円環の熱流の誤差は k 比 4 で 0.57、0.52、0.27 %、
#    k 比 0.25 で 1.70、0.51、0.28 %。次数は一定しないので、1 次程度としか言えない。k 比 1000 では BGK の温度の誤差が TRT の
#    2.5–5 倍で、円柱の中に無いはずの勾配(厳密値の 30–60 倍)ができる。既定を TRT(Λ = 1/4)にした理由。
# 5. **キャビティ**(House ほか): H = 128 で 0.7070、1.0000、1.4140(Ra = 0)、4.6261、4.5062、4.3218(Ra = 10⁵)。文献との差は
#    0.01 % 以下だが、文献の値そのものに 1 % 程度の偏りがある(物体なしで 4.561、de Vahl Davis は 4.519)。Ra = 10⁵、
#    H = 32 は 30 万–50 万ステップで発散する。固体を断熱の壁にしても、固体が無くても同じで、流れの格子が粗い(τ = 0.526)ため。
# 6. **単精度**: 倍精度との差は、C 比 1、100、3000 のどれでも最高温度の 2.1e-5 以下(8 時定数、C 比 3000 で 6 千万ステップ)。
#    静止成分の丸めを補償しないと、C 比 3000 では温度が本来の半分で止まった(差 0.54)。
# 7. **発熱体**: 発熱 1.600000e-2 = 界面から流体へ 1.600000e-2 = 出入口から 1.600000e-2。
