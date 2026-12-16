```@meta
EditURL = "../scripts/59_sponge_reflection.jl"
```

# 59. スポンジ層での圧力波の反射(issue #36)

`sponge_layer` は流出の手前で粘性を上げる層(PR #65)。開境界の安定限界(`U/ν`)を超える計算を
完走させる用途では効果を確かめてあるが、流出の境界で反射する圧力波(音波)をどれだけ減らすかは
測っていなかった。ここで、密度境界(`density_bc`)だけのときと、層の幅・倍率を変えたときの
反射率を測る。

## 測り方と出典

- **反射率の定義**: Wissocq, Gourdain, Malaspinas & Eyssartier, "Regularized characteristic
  boundary conditions for the Lattice-Boltzmann methods at high Reynolds number flows",
  J. Comput. Phys. 331 (2017) 1–18(doi:10.1016/j.jcp.2016.11.037、arXiv:1701.07734 で確認)の
  式 (46) `r = (R − A_ref)/|I|`。同じ点での「反射のない参照計算」(流出を十分遠くに置いた計算)の
  値 `A_ref` を引いたものを反射波とし、入射波の振幅 `I` で割る。同論文の平面波の試験も
  一様流(u0 = 0.1)の中のガウス型の密度パルスを流出に向けて送っている。
- **パルスの形**: Xu & Sagaut, "Analysis of the absorbing layers for the weakly-compressible
  lattice Boltzmann methods", J. Comput. Phys. 245 (2013) 14–42(doi:10.1016/j.jcp.2013.02.051、
  arXiv:1203.6350 で確認)の式 (65) `ρ' = ε exp(−α r²)`、`α = ln 2 / b²`(b は半値半幅)。
  ここでは平面波(x だけの関数)にする。同論文の式 (68) は領域内の L2 誤差で吸収を評価しているので、
  その流儀の値(参照計算との差の L2 ノルム ÷ 初期パルスの L2 ノルム)も並べる。
- 同論文の 4.1 節は、層の中で緩和の周波数を物理の値から 1 へ線形に下げる(粘性を上げる)層を
  比較に使い、「かなりの反射が残る」「吸収の性能は弱い」と書いている。ここの `sponge_layer` は
  この種類の層にあたる。

パルスは右へ進む成分だけにする(線形の音響の単純波 `u' = c_s ρ'/ρ0`)。こうすると流入の境界を
最初は叩かないので、流出からの反射だけが戻ってくる。

流出の境界の改良(#63)と比べられるように、測定の関数は「節点数 `nx` と初期の密度・速度の関数を
受け取って `Simulation` を返す関数」`build` を受け取る形にした(`reflection(build, build_ref; ...)`)。

**結果の要約**(詳しくは末尾の「読み方」):

- 粘性の層は音波を粘性で弱めるだけで、効き目は層の分布の下の面積 `(factor − 1) width / (power + 1)` と
  波長で決まる。半値半幅 3 節点のパルスの反射率は width = 80、×50 で 0.74 → 0.31 に下がるが、
  10 節点では 0.96 → 0.67、30 節点では 0.98 → 0.93 で、流路の長さほどの波にはほとんど効かない。
- 2D-2(N = 20)では、係数は層の有無でほぼ同じ(差は C_Dmax で 0.06%、C_Lmax で 0.3% まで)。層は渦が流出を横切ることで
  出る上流の圧力の揺らぎ(2f の成分)を半分以下にし、係数を流出を遠ざけた計算の値に近づける。
- 推奨: width は物体の大きさの 2〜4 倍、factor は 5〜20、`power` は既定の 2。

````julia
using LatticeBoltzmann
using Printf
using Serialization
import Plots

const LB = LatticeBoltzmann
const cs = 1 / sqrt(3)
````

## 平面波の流路

D2Q9、y は周期(ny = 4)。i = 1 が速度境界(一様流 u0)、i = nx が密度境界(ρ = 1)。
`sponge` には `nx` を受け取ってスポンジ層を返す関数(または `nothing`)を渡す。

````julia
function plane_channel(nx, density, velocity; ν = 0.008, u0 = 0.04, collision = TRT, sponge = nothing,
                       ny = 4)
    Simulation(D2Q9(), (nx, ny); collision = collision(ν = ν), T = Float64,
               velocity_bc = (i, j) -> i == 1 ? (u0, 0.0) : nothing,
               density_bc = (i, j) -> i == nx ? 1.0 : nothing,
               density, velocity, sponge = sponge === nothing ? nothing : sponge(nx))
end
````

````
plane_channel (generic function with 1 method)
````

## 測定の関数

`pulse_history(build, nx; ...)` は、`build(nx, density, velocity)` で作った計算に右向きのパルスを
入れ、`nsteps` ステップの間の中心線(j = 1)の密度を記録する。密度境界には周期2の振動が残る
(`docs/src/manual/boundaries_geometry.md`)ので、連続する2ステップの平均を記録する。

````julia
gauss(x, x0, b) = exp(-log(2) * (x - x0)^2 / b^2)

function pulse_history(build, nx; x0, b, ε = 1e-3, u0 = 0.04, nsteps, every = 2)
    g(i) = ε * gauss(i, x0, b)
    sim = build(nx, (i, j) -> 1 + g(i), (i, j) -> (u0 + cs * g(i), 0.0))
    prev = LB.density(sim)[:, 1]
    cols = Vector{Vector{Float64}}()
    times = Int[]
    for n in 1:nsteps
        step!(sim)
        cur = LB.density(sim)[:, 1]
        if n % every == 0
            push!(cols, (prev .+ cur) ./ 2 .- 1)
            push!(times, n)
        end
        prev = cur
    end
    return (; t = times, ρ = reduce(hcat, cols))   # ρ[i, k]: 時刻 t[k] の i での密度のずれ
end
````

````
pulse_history (generic function with 1 method)
````

`reflection(build, build_ref; L, ...)` が本体。`build` の計算は内側の長さ `L`(層を置く場合は
`nx = L + width`、層は i > L に入る)、参照は `build_ref` で十分長い領域。i ≤ L の内側で比べる。

- `R_peak`: 測定点 `probe` で、差 `ρ − ρ_ref` の時間の最大 ÷ 参照の(入射の)最大(Wissocq ら 式 46)。
- `R_L2`: 内側 i ≤ L の差の L2 ノルムの時間の最大 ÷ 初期パルスの L2 ノルム(Xu–Sagaut 式 68 の流儀)。

記録は、流出(i = nx)で反射した波が測定点を通り過ぎるまで。流入で再び反射した波が戻ってくる前に
止める。参照の領域は、その時間内に参照の流出からの反射が i ≤ L へ戻らない長さにとる。

````julia
function reflection(build, build_ref; L = 400, width = 0, x0 = L ÷ 2, probe = 3L ÷ 4, b = 10,
                    ε = 1e-3, u0 = 0.04)
    nx = L + width
    c⁺, c⁻ = cs + u0, cs - u0
    # 流出で反射した波の後ろの端が測定点を過ぎる時刻
    nsteps = ceil(Int, (nx - x0) / c⁺ + (nx - probe + 4b) / c⁻)
    # 参照の流出からの反射が i = L に届く時刻が nsteps より後になる長さ
    nx_ref = ceil(Int, (nsteps + (x0 + 4b) / c⁺ + L / c⁻) * c⁺ * c⁻ / (c⁺ + c⁻)) + 20
    h = pulse_history(build, nx; x0, b, ε, u0, nsteps)
    r = pulse_history(build_ref, nx_ref; x0, b, ε, u0, nsteps)
    d = h.ρ[1:L, :] .- r.ρ[1:L, :]
    R_peak = maximum(abs, d[probe, :]) / maximum(abs, r.ρ[probe, :])
    g0 = [ε * gauss(i, x0, b) for i in 1:L]
    R_L2 = maximum(k -> sqrt(sum(abs2, view(d, :, k))), axes(d, 2)) / sqrt(sum(abs2, g0))
    return (; R_peak, R_L2, t = h.t, probe_signal = h.ρ[probe, :], probe_ref = r.ρ[probe, :], nsteps, nx_ref)
end
````

````
reflection (generic function with 1 method)
````

平面波の流路での反射率。層は `sponge_layer(nx, width, factor; power)` で、`width = 0` は層なし。

````julia
function plane_reflection(; width = 0, factor = 1, power = 2, ν = 0.008, u0 = 0.04, collision = TRT,
                          b = 10, L = max(400, 40b), kwargs...)
    sp = width == 0 ? nothing : (nx -> sponge_layer(nx, width, factor; power))
    build(nx, ρ, u) = plane_channel(nx, ρ, u; ν, u0, collision, sponge = sp)
    build_ref(nx, ρ, u) = plane_channel(nx, ρ, u; ν, u0, collision)
    return reflection(build, build_ref; L, width, b, u0, kwargs...)
end
````

````
plane_reflection (generic function with 1 method)
````

他のスクリプト(#63 の流出境界の比較など)からここの関数だけを使うときは、`include` の前に
`SPONGE_REFLECTION_REPORT = false` を定義しておくと、下の集計を省ける。

````julia
run_report = !(@isdefined(SPONGE_REFLECTION_REPORT) && !SPONGE_REFLECTION_REPORT)
````

````
true
````

## 音波の減衰率の校正

粘性の層が音波をどれだけ弱めるかの見積もりに、まず一様な粘性での減衰率を測る。周期の領域に
右向きの正弦波 `ρ' = ε cos(kx)` を入れ、振幅が `exp(−Γ k² t)` で減るとして `Γ` を求める。
(この見積もりはここで導いたもので、文献からの引用ではない。)

````julia
function sound_damping(; ν = 0.008, λ = 20, collision = TRT, u0 = 0.0, ε = 1e-4, nsteps = 400)
    k = 2π / λ
    g(i) = ε * cos(k * i)
    sim = Simulation(D2Q9(), (λ, 2); collision = collision(ν = ν), T = Float64,
                     density = (i, j) -> 1 + g(i), velocity = (i, j) -> (u0 + cs * g(i), 0.0))
    amp() = 2 / λ * abs(sum(LB.density(sim)[i, 1] * cis(-k * i) for i in 1:λ))
    # 最初の数ステップ(非平衡部分のなじみ)を捨て、log 振幅を直線で当てはめる
    step!(sim, 20)
    ts, la = Float64[], Float64[]
    for n in 1:nsteps
        step!(sim)
        n % 2 == 0 && (push!(ts, n); push!(la, log(amp())))
    end
    t̄, l̄ = sum(ts) / length(ts), sum(la) / length(la)
    slope = sum((ts .- t̄) .* (la .- l̄)) / sum(abs2, ts .- t̄)
    return -slope / k^2
end
````

````
sound_damping (generic function with 1 method)
````

ガウス型のパルスは `exp(−Γ k² t)` を受けても形はガウス型のままで、分散が `2∫Γ dt` だけ増える。
振幅は `σ/√(σ² + 2Θ)`(`σ² = b²/(2 ln 2)`、`Θ = ∫Γ dt` は通った道の上の積分)になる。
反射波は流出まで行って戻るので、層の中では往復で `Θ` を受ける。層の倍率の分布 `s(x)` について
`∫(s − 1) dx = (factor − 1) width / (power + 1)`。`Γ` が粘性に比例するとすれば(下で確かめる)、

`R_pred = R_bc √((σ² + 2Θ_inc) / (σ² + 2Θ_refl))`、
`Θ_inc = Γ0 (probe − x0)/c⁺`、
`Θ_refl = Γ0 [(nx − x0)/c⁺ + (nx − probe)/c⁻ + (factor − 1) width/(power + 1) (1/c⁺ + 1/c⁻)]`

で、`R_bc` は密度境界そのものの反射率(層なしの測定から決める)。

````julia
function predicted_reflection(; width = 0, factor = 1, power = 2, Γ0, u0 = 0.04, b = 10,
                              L = max(400, 40b), x0 = L ÷ 2, probe = 3L ÷ 4, R_bc = 1.0)
    σ² = b^2 / (2log(2))
    c⁺, c⁻ = cs + u0, cs - u0
    nx = L + width
    Θinc = Γ0 * (probe - x0) / c⁺
    Θrefl = Γ0 * ((nx - x0) / c⁺ + (nx - probe) / c⁻ + (factor - 1) * width / (power + 1) * (1 / c⁺ + 1 / c⁻))
    return R_bc * sqrt((σ² + 2Θinc) / (σ² + 2Θrefl))
end
````

````
predicted_reflection (generic function with 1 method)
````

図の置き場。notebooks/ で実行したとき(Literate)だけ `figures/` に書く。

````julia
figure_path(name) = basename(pwd()) == "notebooks" ? joinpath(mkpath("figures"), name) : joinpath(mktempdir(), name)
````

````
figure_path (generic function with 1 method)
````

## 円柱の後流(Schäfer–Turek 2D-2)

`08_cylinder_vortex_shedding.jl` の `shedding_setup` をそのまま使い、層の有無・幅・倍率と、
流出を遠ざけた長い領域(`Lx = 44`、層なし)を比べる。力の係数に加えて、密度(圧力)を2点で記録する。

- 上流: 流入と円柱の間の中心線(i = N/2、流入から直径の半分)
- 後流: 円柱の後ろ 10 直径(i = 12N)。どの層よりも上流にある

密度は連続する2ステップの平均を記録する(密度境界の周期2の振動を除く)。

Literate で実行するときも見つかるように、場所はパッケージのディレクトリから決める。

````julia
SHEDDING_REPORT = false
include(joinpath(pkgdir(LatticeBoltzmann), "scripts", "08_cylinder_vortex_shedding.jl"))

function wake_history(N; periods = 40, kwargs...)
    s = shedding_setup(N; kwargs...)
    ny = size(s.sim.ρ, 2)
    probes = (upstream = CartesianIndex(N ÷ 2, ny ÷ 2), wake = CartesianIndex(12N, ny ÷ 2))
    period = s.D / (0.3 * s.ū)
    every = 2 * max(1, round(Int, period / 200))
    nsamples = round(Int, periods * period / every)
    cd, cl = Float64[], Float64[]
    ρp = Dict(k => Float64[] for k in keys(probes))
    for _ in 1:nsamples
        step!(s.sim, every - 1)
        ρa = LB.density(s.sim)
        step!(s.sim)
        ρb = LB.density(s.sim)
        for (k, I) in pairs(probes)
            push!(ρp[k], (ρa[I] + ρb[I]) / 2)
        end
        F = wall_force(s.sim, s.body)
        push!(cd, 2F[1] / (s.ū^2 * s.D))
        push!(cl, 2F[2] / (s.ū^2 * s.D))
    end
    return (; cd, cl, every, s.ū, s.D, s.ν, ρp, probes)
end
````

````
wake_history (generic function with 1 method)
````

揚力の周期で区切った最後の `ncycles` 周期の窓で、密度の平均からのずれを周波数 m f(m = 1, 2, 3)の
成分に分け、その振幅と、m = 1〜4 を除いた残りの RMS を返す。残りは渦放出に同期しない揺らぎの大きさ。

````julia
function probe_harmonics(x, h; ncycles = 10)
    cl = h.cl
    tail = length(cl) ÷ 2 : length(cl)
    mcl = sum(cl[tail]) / length(tail)
    crossings = Float64[]
    for k in first(tail):length(cl)-1
        a, b = cl[k] - mcl, cl[k+1] - mcl
        a < 0 <= b && push!(crossings, k + a / (a - b))
    end
    k1, k2 = ceil(Int, crossings[end-ncycles]), floor(Int, crossings[end])
    w = x[k1:k2]
    n = length(w)
    ts = 0:n-1
    T = (crossings[end] - crossings[end-ncycles]) / ncycles      # 周期(標本の数で)
    w = w .- sum(w) / n
    amp(m) = 2 / n * abs(sum(w .* cis.(-2π * m .* ts ./ T)))
    resid = copy(w)
    for m in 1:4
        c = 2 / n * sum(w .* cis.(-2π * m .* ts ./ T))
        resid .-= real.(c .* cis.(2π * m .* ts ./ T))
    end
    return (; a1 = amp(1), a2 = amp(2), a3 = amp(3), rms = sqrt(sum(abs2, w) / n), resid = sqrt(sum(abs2, resid) / n))
end
````

````
probe_harmonics (generic function with 1 method)
````

流入の速度境界と流出の密度境界はどちらも音波をほぼ全反射するので、その間の流路は一端が閉じ
一端が開いた管として、1/4 波長の共鳴 `f_qw ≈ c_s / (4 nx)` の定在波を持ちうる(ここでの見積もり)。
その振幅を、`f_qw` の前後 ±20% で一番大きいスペクトルの値として測る。

````julia
function quarter_wave_amplitude(x, every, nx)
    n = length(x)
    w = x .- sum(x) / n
    fq = cs / (4nx)
    return maximum(range(0.8fq, 1.2fq; length = 81)) do f
        2 / n * abs(sum(w[k] * cis(-2π * f * k * every) for k in 1:n))
    end
end
````

````
quarter_wave_amplitude (generic function with 1 method)
````

同じ共鳴を、壁も円柱もない平面の流路(`plane_channel`、長さ 441)で直接作り、層で減衰が速くなるかを見る。
初期の密度を 1/4 波長の形 `ε cos(π (i − 1) / (2(nx − 1)))`(流入で最大、流出で 0)にし、流入の隣の
節点の密度の1周期ごとの最大値から減衰率(1ステップあたり)を求める。

````julia
function quarter_wave_decay(; width = 0, factor = 1, nx = 441, u0 = 0.04, ν = 0.008, ε = 1e-4, ncycles = 12,
                            collision = TRT)
    sp = width == 0 ? nothing : (n -> sponge_layer(n, width, factor))
    mode(i) = ε * cos(π * (i - 1) / (2 * (nx - 1)))
    sim = plane_channel(nx, (i, j) -> 1 + mode(i), (i, j) -> (u0, 0.0); ν, u0, collision, sponge = sp)
    m = floor(Int, 4nx / cs)            # 周期の目安(ステップ)
    x = Float64[]
    prev = LB.density(sim)[2, 1]
    for n in 1:ncycles*m
        step!(sim)
        cur = LB.density(sim)[2, 1]
        push!(x, (prev + cur) / 2 - 1)
        prev = cur
    end
    # 1周期ごとの最大振幅の log を直線で当てはめる(最初の1周期は捨てる)
    ks = collect(2:ncycles) .* m
    la = [log(maximum(abs, x[(k-1)*m+1:k*m])) for k in 2:ncycles]
    t̄, l̄ = sum(ks) / length(ks), sum(la) / length(la)
    return -sum((ks .- t̄) .* (la .- l̄)) / sum(abs2, ks .- t̄)
end
````

````
quarter_wave_decay (generic function with 1 method)
````

## 結果の保存

重い計算(円柱は1本 1〜2 分)の結果は `data/sponge_reflection/`(`.gitignore` 済み)に保存し、あれば
読み直す(`scripts/36_reference_data.jl` と同じ形、Serialization なので Julia の版に依存する)。キーは
名前だけなので、設定を変えたらこのディレクトリを消すこと。

````julia
const CACHE59 = joinpath(pkgdir(LatticeBoltzmann), "data", "sponge_reflection")

function cached59(f, name)
    path = joinpath(CACHE59, name * ".jls")
    isfile(path) && return deserialize(path)
    result = f()
    mkpath(CACHE59)
    serialize(path, result)
    return result
end

damping_data() = cached59("damping") do
    [(; C = nameof(C), ν, Γ10 = sound_damping(; ν, λ = 10, collision = C),
      Γ40 = sound_damping(; ν, λ = 40, collision = C, nsteps = 2000))
     for C in (BGK, TRT, Cumulant) for ν in (0.008, 0.04, 0.16, 0.4)]
end

plane_sweep_data() = cached59("plane_sweep") do
    out = []
    for b in (3, 10, 30)
        r0 = plane_reflection(; b)
        Rbc = r0.R_peak / predicted_reflection(; b, Γ0 = 0.008)
        push!(out, (; b, width = 0, factor = 1, power = 2, R = r0.R_peak, R_L2 = r0.R_L2, pred = r0.R_peak, Rbc))
        for power in (2, 1), width in (10, 20, 40, 80), factor in (2, 5, 20, 50)
            r = plane_reflection(; b, width, factor, power)
            pred = predicted_reflection(; b, width, factor, power, Γ0 = 0.008, R_bc = Rbc)
            push!(out, (; b, width, factor, power, R = r.R_peak, R_L2 = r.R_L2, pred, Rbc))
        end
    end
    out
end

extra_data() = cached59("extra") do
    Rbc = plane_reflection(; b = 3).R_peak / predicted_reflection(; b = 3, Γ0 = 0.008)
    sharp = [(; width, factor, power, R = plane_reflection(; b = 3, width, factor, power).R_peak,
              pred = predicted_reflection(; b = 3, width, factor, power, Γ0 = 0.008, R_bc = Rbc))
             for (width, factor, power) in ((2, 50, 1), (5, 50, 1), (5, 50, 2))]
    still = [(; b, R0 = plane_reflection(; b, u0 = 0.0).R_peak,
              R = plane_reflection(; b, u0 = 0.0, width = 40, factor = 20).R_peak) for b in (3, 10)]
    ops = [(; C = nameof(C), b, R0 = plane_reflection(; b, collision = C).R_peak,
            R = plane_reflection(; b, collision = C, width = 40, factor = 20).R_peak)
           for C in (BGK, TRT, Cumulant) for b in (3, 10)]
    (; Rbc, sharp, still, ops)
end

const WAKE_CASES = [(; label = "none", Lx = 22, width = 0, factor = 1);
                    [(; label = "W = $width, ×$factor", Lx = 22, width, factor) for width in (20, 40, 80)
                     for factor in (5, 20)];
                    (; label = "none, Lx = 44", Lx = 44, width = 0, factor = 1)]

wake_data(c; N = 20) = cached59("wake_N$(N)_Lx$(c.Lx)_W$(c.width)_f$(c.factor)") do
    sp = c.width == 0 ? nothing : ((nx, N) -> sponge_layer(nx, c.width, c.factor))
    h = wake_history(N; periods = 60, Lx = c.Lx, sponge = sp)
    up = h.ρp[:upstream]
    (; c..., shedding_statistics(h)..., up = probe_harmonics(up, h), wk = probe_harmonics(h.ρp[:wake], h),
     qw = quarter_wave_amplitude(up[end÷2:end], h.every, c.Lx * N + 1),
     upstream = up[end÷2:end], h.every, h.ū, h.D)
end
````

````
wake_data (generic function with 1 method)
````

# 結果

## 音波の減衰率

一様な粘性での減衰率 `Γ`(`exp(−Γ k² t)`)。波長 λ = 10, 40 節点。

````julia
if run_report
    for d in damping_data()
        @printf("%-9s ν = %.3f   Γ(λ=10) = %.4f   Γ(λ=40) = %.4f   Γ(λ=40)/ν = %.3f\n", d.C, d.ν, d.Γ10, d.Γ40,
                d.Γ40 / d.ν)
    end
end
````

````
BGK       ν = 0.008   Γ(λ=10) = 0.0080   Γ(λ=40) = 0.0080   Γ(λ=40)/ν = 1.000
BGK       ν = 0.040   Γ(λ=10) = 0.0401   Γ(λ=40) = 0.0400   Γ(λ=40)/ν = 1.000
BGK       ν = 0.160   Γ(λ=10) = 0.1648   Γ(λ=40) = 0.1603   Γ(λ=40)/ν = 1.002
BGK       ν = 0.400   Γ(λ=10) = 0.1154   Γ(λ=40) = 0.4048   Γ(λ=40)/ν = 1.012
TRT       ν = 0.008   Γ(λ=10) = 0.0080   Γ(λ=40) = 0.0080   Γ(λ=40)/ν = 1.000
TRT       ν = 0.040   Γ(λ=10) = 0.0401   Γ(λ=40) = 0.0400   Γ(λ=40)/ν = 1.000
TRT       ν = 0.160   Γ(λ=10) = 0.1648   Γ(λ=40) = 0.1603   Γ(λ=40)/ν = 1.002
TRT       ν = 0.400   Γ(λ=10) = 0.1154   Γ(λ=40) = 0.4048   Γ(λ=40)/ν = 1.012
Cumulant  ν = 0.008   Γ(λ=10) = 0.0862   Γ(λ=40) = 0.0873   Γ(λ=40)/ν = 10.907
Cumulant  ν = 0.040   Γ(λ=10) = 0.1033   Γ(λ=40) = 0.1033   Γ(λ=40)/ν = 2.583
Cumulant  ν = 0.160   Γ(λ=10) = 0.1689   Γ(λ=40) = 0.1636   Γ(λ=40)/ν = 1.023
Cumulant  ν = 0.400   Γ(λ=10) = 0.1637   Γ(λ=40) = 0.2845   Γ(λ=40)/ν = 0.711

````

- BGK と TRT では λ = 40 で `Γ = ν` が 1% 以内で成り立つ。粘性を s 倍にする層は、音波の減衰を s 倍に
  する。λ = 10 で ν = 0.4 のように波長が短く粘性が大きいと、この関係から外れる。
- `Cumulant` は体積粘性の緩和(`ωb`、既定 1)を `scale_viscosity` で変えないので、`Γ` に ν によらない
  大きな部分(≈ 0.08)があり、層で増えるのはずり粘性の分(ν が増えた分の約半分)だけになる。

## 平面のパルスの反射率

u0 = 0.04、ν = 0.008(2D-2 の N = 20 と同じ)、TRT。パルスの半値半幅 b = 3, 10, 30 節点。
各行は層の分布の次数 `power` と幅 `width`、列は倍率 `factor`。値は `R_peak`、括弧の中は上の見積もり
`R_pred`(`Γ0 = ν`、`R_bc` は層なしの測定から決めた値)。

````julia
if run_report
    sweep = plane_sweep_data()
    for b in (3, 10, 30)
        r0 = only(filter(p -> p.b == b && p.width == 0, sweep))
        @printf("b = %2d  層なし: R_peak = %.3f  R_L2 = %.3f  (密度境界そのものの反射率 R_bc = %.3f)\n",
                b, r0.R, r0.R_L2, r0.Rbc)
        for power in (2, 1), width in (10, 20, 40, 80)
            @printf("   power = %d  width = %2d :", power, width)
            for factor in (2, 5, 20, 50)
                p = only(filter(p -> (p.b, p.width, p.factor, p.power) == (b, width, factor, power), sweep))
                @printf("  ×%-2d %.3f (%.3f)", factor, p.R, p.pred)
            end
            println()
        end
    end
    @printf("見積もりとの差の最大: %.3f\n", maximum(p -> abs(p.R - p.pred), sweep))
end
````

````
b =  3  層なし: R_peak = 0.743  R_L2 = 0.800  (密度境界そのものの反射率 R_bc = 0.944)
   power = 2  width = 10 :  ×2  0.732 (0.725)  ×5  0.723 (0.712)  ×20 0.683 (0.657)  ×50 0.641 (0.577)
   power = 2  width = 20 :  ×2  0.711 (0.708)  ×5  0.693 (0.685)  ×20 0.620 (0.596)  ×50 0.535 (0.488)
   power = 2  width = 40 :  ×2  0.681 (0.678)  ×5  0.647 (0.639)  ×20 0.529 (0.511)  ×50 0.416 (0.390)
   power = 2  width = 80 :  ×2  0.629 (0.627)  ×5  0.574 (0.569)  ×20 0.426 (0.414)  ×50 0.310 (0.297)
   power = 1  width = 10 :  ×2  0.730 (0.723)  ×5  0.714 (0.704)  ×20 0.651 (0.629)  ×50 0.588 (0.530)
   power = 1  width = 20 :  ×2  0.707 (0.704)  ×5  0.680 (0.671)  ×20 0.575 (0.554)  ×50 0.469 (0.434)
   power = 1  width = 40 :  ×2  0.675 (0.671)  ×5  0.626 (0.616)  ×20 0.478 (0.461)  ×50 0.355 (0.337)
   power = 1  width = 80 :  ×2  0.619 (0.616)  ×5  0.544 (0.538)  ×20 0.372 (0.363)  ×50 0.260 (0.251)
b = 10  層なし: R_peak = 0.957  R_L2 = 0.913  (密度境界そのものの反射率 R_bc = 0.992)
   power = 2  width = 10 :  ×2  0.954 (0.952)  ×5  0.952 (0.949)  ×20 0.944 (0.933)  ×50 0.930 (0.904)
   power = 2  width = 20 :  ×2  0.948 (0.948)  ×5  0.942 (0.942)  ×20 0.916 (0.911)  ×50 0.875 (0.859)
   power = 2  width = 40 :  ×2  0.939 (0.939)  ×5  0.925 (0.927)  ×20 0.869 (0.872)  ×50 0.785 (0.786)
   power = 2  width = 80 :  ×2  0.920 (0.923)  ×5  0.894 (0.900)  ×20 0.794 (0.807)  ×50 0.671 (0.683)
   power = 1  width = 10 :  ×2  0.954 (0.952)  ×5  0.950 (0.947)  ×20 0.933 (0.924)  ×50 0.906 (0.882)
   power = 1  width = 20 :  ×2  0.946 (0.947)  ×5  0.937 (0.937)  ×20 0.894 (0.894)  ×50 0.829 (0.822)
   power = 1  width = 40 :  ×2  0.936 (0.937)  ×5  0.916 (0.919)  ×20 0.833 (0.842)  ×50 0.724 (0.732)
   power = 1  width = 80 :  ×2  0.915 (0.919)  ×5  0.878 (0.886)  ×20 0.743 (0.760)  ×50 0.598 (0.616)
b = 30  層なし: R_peak = 0.984  R_L2 = 0.925  (密度境界そのものの反射率 R_bc = 0.997)
   power = 2  width = 10 :  ×2  0.984 (0.984)  ×5  0.984 (0.983)  ×20 0.984 (0.981)  ×50 0.983 (0.977)
   power = 2  width = 20 :  ×2  0.983 (0.983)  ×5  0.983 (0.983)  ×20 0.982 (0.979)  ×50 0.979 (0.971)
   power = 2  width = 40 :  ×2  0.982 (0.982)  ×5  0.981 (0.981)  ×20 0.975 (0.973)  ×50 0.964 (0.957)
   power = 2  width = 80 :  ×2  0.979 (0.980)  ×5  0.976 (0.977)  ×20 0.960 (0.961)  ×50 0.932 (0.932)
   power = 1  width = 10 :  ×2  0.984 (0.984)  ×5  0.984 (0.983)  ×20 0.983 (0.980)  ×50 0.982 (0.974)
   power = 1  width = 20 :  ×2  0.983 (0.983)  ×5  0.983 (0.982)  ×20 0.980 (0.976)  ×50 0.974 (0.964)
   power = 1  width = 40 :  ×2  0.982 (0.982)  ×5  0.980 (0.980)  ×20 0.968 (0.968)  ×50 0.948 (0.945)
   power = 1  width = 80 :  ×2  0.979 (0.980)  ×5  0.974 (0.975)  ×20 0.949 (0.952)  ×50 0.905 (0.911)
見積もりとの差の最大: 0.064

````

下の図は、全部の点を層の分布の下の面積 `(factor − 1) width / (power + 1)` に対して並べたもの。

````julia
if run_report
    fig = Plots.plot(; xscale = :log10, xlabel = "(factor − 1) width / (power + 1)", ylabel = "R_peak",
                     legend = :bottomleft, title = "Plane pulse, TRT, ν = 0.008, u0 = 0.04")
    for (b, col) in ((3, :steelblue), (10, :orangered), (30, :seagreen))
        pts = filter(p -> p.b == b && p.width > 0, sweep)
        area = [(p.factor - 1) * p.width / (p.power + 1) for p in pts]
        Plots.scatter!(fig, area, [p.R for p in pts]; color = col, label = "b = $b measured")
        o = sortperm(area)
        Plots.plot!(fig, area[o], [p.pred for p in pts][o]; color = col, label = "b = $b estimate")
    end
    Plots.savefig(fig, figure_path("59_reflection_vs_area.png"))
    nothing
end
````

![反射率と層の面積](figures/59_reflection_vs_area.png)

測定点での密度の時系列(b = 10)。左の山が入射、右の山が流出で反射して戻ってきた波(符号が反転する)。

````julia
if run_report
    fig = Plots.plot(; xlabel = "step", ylabel = "ρ − 1 at the probe", legend = :bottomright,
                     title = "Probe signal, b = 10")
    for (lab, kw) in (("no layer", (;)), ("width 80, ×20", (; width = 80, factor = 20)),
                      ("width 80, ×50", (; width = 80, factor = 50)))
        r = plane_reflection(; b = 10, kw...)
        Plots.plot!(fig, r.t, r.probe_signal; label = lab)
    end
    Plots.savefig(fig, figure_path("59_probe_signal.png"))
    nothing
end
````

![測定点の信号](figures/59_probe_signal.png)

## 急な層、流れのないとき、ほかの演算子

層が薄くて倍率が大きい(粘性が数節点で数十倍になる)ときに、粘性の段差での反射が出るかを見る(b = 3)。
あわせて u0 = 0 の場合と、BGK・`Cumulant` での値(width = 40、factor = 20)。

````julia
if run_report
    ex = extra_data()
    for s in ex.sharp
        @printf("width = %d  factor = %d  power = %d :  R_peak = %.3f  (見積もり %.3f)\n", s.width, s.factor,
                s.power, s.R, s.pred)
    end
    for s in ex.still
        @printf("u0 = 0  b = %2d :  層なし %.3f   width = 40, factor = 20 で %.3f\n", s.b, s.R0, s.R)
    end
    for s in ex.ops
        @printf("%-9s b = %2d :  層なし %.3f   width = 40, factor = 20 で %.3f\n", s.C, s.b, s.R0, s.R)
    end
end
````

````
width = 2  factor = 50  power = 1 :  R_peak = 0.747  (見積もり 0.680)
width = 5  factor = 50  power = 1 :  R_peak = 0.687  (見積もり 0.610)
width = 5  factor = 50  power = 2 :  R_peak = 0.717  (見積もり 0.645)
u0 = 0  b =  3 :  層なし 0.786   width = 40, factor = 20 で 0.568
u0 = 0  b = 10 :  層なし 0.963   width = 40, factor = 20 で 0.883
BGK       b =  3 :  層なし 0.743   width = 40, factor = 20 で 0.529
BGK       b = 10 :  層なし 0.957   width = 40, factor = 20 で 0.869
TRT       b =  3 :  層なし 0.743   width = 40, factor = 20 で 0.529
TRT       b = 10 :  層なし 0.957   width = 40, factor = 20 で 0.869
Cumulant  b =  3 :  層なし 0.573   width = 40, factor = 20 で 0.495
Cumulant  b = 10 :  層なし 0.764   width = 40, factor = 20 で 0.695

````

## 円柱の後流

N = 20(直径 20 格子)、umax = 0.06、TRT、60 周期。層はベンチマークの領域(長さ 22N)の中、流出の手前に
置く。`Lx = 44` は流出を2倍遠くに置いた層なしの計算。上流と後流の点の密度について、渦放出の周波数 f
と 2f の成分の振幅、f〜4f を除いた残りの RMS(`resid`)、1/4 波長の共鳴の振幅(`f_qw`)を示す。
密度の揺らぎは格子単位で、動圧 ρ ū²/2 を密度に直すと 3ū²/2 = 2.4e-3。

````julia
if run_report
    wake = [wake_data(c) for c in WAKE_CASES]
    @printf("%-15s %7s %7s %7s %7s | %-26s | %-26s\n", "", "C_Dmax", "C_Dmin", "C_Lmax", "St",
            "upstream: 2f  resid  f_qw", "wake: f     2f    resid")
    for r in wake
        @printf("%-15s %7.4f %7.4f %7.4f %7.4f | %.1e %.1e %.1e | %.1e %.1e %.1e\n", r.label, r.cdmax,
                r.cdmin, r.clmax, r.St, r.up.a2, r.up.resid, r.qw, r.wk.a1, r.wk.a2, r.wk.resid)
    end
end
````

````
                 C_Dmax  C_Dmin  C_Lmax      St | upstream: 2f  resid  f_qw  | wake: f     2f    resid   
none             3.2741  3.2089  0.9400  0.3015 | 7.3e-05 2.6e-05 8.6e-05 | 1.5e-04 8.9e-05 1.7e-05
W = 20, ×5       3.2737  3.2096  0.9402  0.3015 | 6.6e-05 1.4e-05 5.5e-05 | 1.5e-04 8.6e-05 9.0e-06
W = 20, ×20      3.2742  3.2108  0.9409  0.3015 | 5.3e-05 4.6e-06 2.6e-05 | 1.5e-04 8.5e-05 3.1e-06
W = 40, ×5       3.2737  3.2100  0.9404  0.3015 | 6.1e-05 1.1e-05 4.6e-05 | 1.5e-04 8.5e-05 7.1e-06
W = 40, ×20      3.2747  3.2117  0.9413  0.3015 | 4.3e-05 2.2e-06 1.6e-05 | 1.5e-04 8.3e-05 1.5e-06
W = 80, ×5       3.2738  3.2106  0.9407  0.3015 | 5.2e-05 8.1e-06 3.8e-05 | 1.5e-04 8.3e-05 5.3e-06
W = 80, ×20      3.2756  3.2132  0.9421  0.3015 | 2.8e-05 9.1e-07 8.5e-06 | 1.5e-04 8.2e-05 7.2e-07
none, Lx = 44    3.2756  3.2131  0.9425  0.3016 | 8.2e-06 8.7e-05 2.1e-04 | 1.5e-04 7.3e-05 7.9e-05

````

上流の密度のスペクトル(後半 30 周期)。層なし、一番強い層(W = 80、×20)、長い領域。

````julia
if run_report
    fig = Plots.plot(; xlabel = "f / f_shed", ylabel = "amplitude of ρ'", yscale = :log10,
                     title = "Upstream density spectrum (2D-2, N = 20)", legend = :topright,
                     size = (800, 450))
    for (lab, col) in (("none", :steelblue), ("W = 80, ×20", :orangered), ("none, Lx = 44", :seagreen))
        r = only(filter(r -> r.label == lab, wake))
        x = r.upstream
        n = length(x)
        w = x .- sum(x) / n
        fshed = r.St * r.ū / r.D
        fs = range(0.05, 3.5; length = 700) .* fshed
        P = [2 / n * abs(sum(w[k] * cis(-2π * f * k * r.every) for k in 1:n)) for f in fs]
        Plots.plot!(fig, fs ./ fshed, P; color = col, label = lab, linewidth = 1.5)
    end
    Plots.savefig(fig, figure_path("59_upstream_spectrum.png"))
    nothing
end
````

![上流の密度のスペクトル](figures/59_upstream_spectrum.png)

後半 30 周期を 10 周期ずつ3つの窓に分けて、上流の共鳴(`f_qw`)と 2f の振幅を時間の順に並べる。

````julia
if run_report
    for r in wake
        x = r.upstream
        m = length(x) ÷ 3
        f2 = 2 * r.St * r.ū / r.D
        win(k) = x[(k-1)*m+1:k*m]
        qw = [quarter_wave_amplitude(win(k), r.every, r.Lx * 20 + 1) for k in 1:3]
        a2 = map(1:3) do k
            w = win(k) .- sum(win(k)) / m
            2 / m * abs(sum(w[j] * cis(-2π * f2 * j * r.every) for j in 1:m))
        end
        @printf("%-15s f_qw: %s    2f: %s\n", r.label, join((@sprintf("%.1e", v) for v in qw), " → "),
                join((@sprintf("%.1e", v) for v in a2), " → "))
    end
end
````

````
none            f_qw: 1.5e-04 → 7.0e-05 → 3.9e-05    2f: 7.3e-05 → 7.1e-05 → 7.3e-05
W = 20, ×5      f_qw: 1.0e-04 → 4.2e-05 → 2.2e-05    2f: 6.5e-05 → 6.4e-05 → 6.5e-05
W = 20, ×20     f_qw: 5.2e-05 → 1.7e-05 → 9.1e-06    2f: 5.3e-05 → 5.3e-05 → 5.3e-05
W = 40, ×5      f_qw: 8.6e-05 → 3.4e-05 → 1.8e-05    2f: 6.1e-05 → 6.0e-05 → 6.1e-05
W = 40, ×20     f_qw: 3.3e-05 → 8.4e-06 → 5.3e-06    2f: 4.4e-05 → 4.3e-05 → 4.3e-05
W = 80, ×5      f_qw: 7.3e-05 → 2.6e-05 → 1.4e-05    2f: 5.3e-05 → 5.2e-05 → 5.2e-05
W = 80, ×20     f_qw: 2.0e-05 → 3.9e-06 → 2.3e-06    2f: 2.9e-05 → 2.8e-05 → 2.8e-05
none, Lx = 44   f_qw: 3.0e-04 → 1.8e-04 → 1.2e-04    2f: 1.9e-05 → 1.3e-05 → 9.4e-06

````

平面の流路(壁なし)での 1/4 波長の共鳴の減衰率(1ステップあたり)。比べる値は一様な粘性での
減衰 `Γ k² = ν (π / (2(nx − 1)))²` = 1.02e-7。

````julia
if run_report
    qwd = cached59("quarter_wave_decay") do
        [(; width, factor, rate = quarter_wave_decay(; width, factor))
         for (width, factor) in ((0, 1), (20, 5), (20, 20), (80, 5), (80, 20))]
    end
    for q in qwd
        @printf("width = %2d  factor = %2d :  減衰率 %.3e\n", q.width, q.factor, q.rate)
    end
end
````

````
width =  0  factor =  1 :  減衰率 1.026e-07
width = 20  factor =  5 :  減衰率 1.027e-07
width = 20  factor = 20 :  減衰率 1.031e-07
width = 80  factor =  5 :  減衰率 1.036e-07
width = 80  factor = 20 :  減衰率 1.069e-07

````

## 読み方

**平面のパルス**

- 密度境界は圧力パルスをほぼ全反射する(符号は反転)。道中の粘性の減衰を除いた境界そのものの反射率
  `R_bc` は 0.944(b = 3)、0.992(b = 10)、0.997(b = 30)。
- 粘性の層は、音波を粘性で弱めるだけで、境界での反射率 `R_bc` は変えない。測った反射率は「通った道の上の
  `∫ν dt` だけガウス型のパルスが広がる」見積もりと、幅 10 以上の層で 0.064 以内で合う
  (96 点中 85 点が 0.02 以内)。効き目は層の分布の下の面積 `(factor − 1) width / (power + 1)` と
  パルスの幅で決まり、同じ面積なら分布の形(`power`)は関係しない。
- 効くのは短い波だけ。width = 80、factor = 50 で、b = 3 は 0.74 → 0.31、b = 10 は 0.96 → 0.67、
  b = 30 は 0.98 → 0.93。流路の長さの 1/4 波長の共鳴(波長 1764 節点)の減衰率は、層なし 1.03e-7 に
  対して width = 80、×20 でも 1.07e-7 で、ほぼ変わらない。
- 薄くて急な層(幅 2 で ×50)は効かない(0.747、層なしは 0.743)。幅 5 でも見積もりより 0.07 大きい。
  粘性の段差での反射か、短い波で `Γ = ν` が崩れるためかは、この測定では分けられない。
- BGK と TRT は、減衰率も反射率も同じ値になった。`Cumulant` は体積粘性の
  緩和が既定で強く(`Γ ≈ 0.087`、TRT の約11倍)、層なしでも反射が小さい(b = 10 で 0.76)が、層は
  ずり粘性しか変えないので、層を足した効き目は TRT より小さい。
- Xu & Sagaut (2013) の 4.1 節の「粘性を上げる層では吸収が弱く、かなりの反射が残る」という記述と
  合う。

**円柱の後流(2D-2、N = 20)**

- 係数はどの層でもほとんど変わらない: C_Dmax 3.2737〜3.2756、C_Lmax 0.9400〜0.9421、St 0.3015。
  層を強くするほど、流出を2倍遠くに置いた計算(3.2756、0.9425、0.3016)に近づき、width = 80、×20 で
  C_Dmax が4桁まで一致する。違いは C_Dmax で 0.06%、C_Lmax で 0.3% と小さい。
- 上流の密度の 2f の成分(渦放出に同期し、時間で減らない)は、層なしの 7.3e-5 から width = 80、×20 で
  2.8e-5 に下がる。流出を遠ざけた計算では 8.2e-6 なので、層なしの 2f の大部分は、渦が流出を横切るときに
  出る圧力の乱れとみられる。層はこれを半分以下にするが、遠い流出の水準までは下げない。
  渦は流速(ū = 0.04)で層を通るので、音速(c_s ± ū ≈ 0.6)で通る音波より十数倍長く層にとどまり、
  粘性の効き目(`∫ν dt`)もそのぶん大きい(ここでの見積もり)。
- 上流の一番大きな揺らぎは、流入と流出の間の 1/4 波長の共鳴(`f_qw = 0.54 f`、その奇数倍)で、
  起動の過渡から残ってゆっくり減る。層があると減り方が速い(10 周期ごとに、層なし 1.5e-4 → 7.0e-5 →
  3.9e-5、width = 80、×20 で 2.0e-5 → 3.9e-6 → 2.3e-6)。ただし壁のない平面の流路では層はこの共鳴の
  減衰を変えないので、後流の計算での速い減衰は層での音波の吸収ではない。仕組みは調べていない。
  流出を遠ざけた計算では共鳴の振幅が大きく、減りも遅い(3.0e-4 → 1.2e-4)。

**推奨値**

- 物体の後流を流出に流す計算: width は物体の大きさの 2〜4 倍(ここでは 40〜80 節点)、factor は 5〜20、
  `power` は既定の 2。試した中では width = 4D、×20 が係数でも上流の揺らぎでも一番よかった。
  ν = 0.008 で ×20 は、流出の節点で ν = 0.16、緩和時間 τ = 3ν + 1/2 ≈ 0.98。
- 層の中の粘性 `factor ν` は 0.16(τ ≈ 1)くらいまでにする。校正では、波長 10 節点の波の減衰率は
  ν = 0.16 までは ν に比例したが、ν = 0.4 では 0.29ν に落ちた。それより大きい倍率は短い波に効かない。
- 開境界の安定限界(`U/ν`)を超える計算を完走させる用途では、流出の節点で `U/(factor ν)` が限界を
  下回る倍率にする(`scripts/14_open_boundary_stability.jl`)。
- 分布の形は面積を通してしか効かないので、`power = 1` は同じ幅・倍率で面積が 1.5 倍になるだけ。
  実装を変える必要は見つからなかった。
- 層は音波の吸収層ではない。波長が数十節点より長い圧力波は、層があってもほぼ全部反射する。
  音響の反射を抑えたいときは、特性波の流出境界(#63)か、目標の状態へ引き戻す吸収項
  (Xu & Sagaut 2013 の型)が要る。

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

