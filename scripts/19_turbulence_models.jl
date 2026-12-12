# # 乱流モデル: Smagorinsky と WALE
#
# 衝突演算子を包んで渦粘性を足す2つのモデル(issue #35)を確かめ、issue #37 の検証のうち乱流モデルに
# 関わる部分を進める。
#
# 1. 層流のせん断流: Smagorinsky の渦粘性を解析解と比べる。WALE ではゼロになる
# 2. 3次元 Taylor-Green 渦 Re = 1600: 散逸率 `-dE/dt` の時間変化
# 3. double shear layer(Re = 30000): BGK・TRT が発散する条件で走り切るか
# 4. 計算コスト: 6つの演算子 × モデルなし・Smagorinsky・WALE の MLUPS
#
# 円柱 Re = 3900 は実施していない(最後の節)。描画パッケージは入れていないので、結果は表で出す。
#
# ## モデル
#
# どちらも渦粘性モデルで、節点ごとに `ν_t` を求め、粘性を `ν + ν_t` にした演算子で衝突させる。
#
# **Smagorinsky**: `ν_t = C² |S|`、`|S| = √(2 S:S)`(格子幅は1)。ひずみ速度 `S` は、その節点の非平衡応力
# `Π = Σ c c (f - f^eq)` から求める(Hou et al. 1996)。Chapman-Enskog 展開の1次で `Π = -(2/3) ρ τ S`。
# ここで `τ` は渦粘性を含む緩和時間 `τ = τ₀ + 3 ν_t` なので、`Q = √(2 Π′:Π′)`(`Π′` は `Π` のトレースを
# 除いた部分)として `|S| = 3 Q / (2 ρ τ)`、
#
# ```math
# \tau = \tau_0 + \frac{9 C^2 Q}{2 \rho \tau}
# \quad\Rightarrow\quad
# \tau = \frac{1}{2} \left( \tau_0 + \sqrt{\tau_0^2 + 18 C^2 Q / \rho} \right)
# ```
#
# 隣の節点を読まないので、`collide` の中だけで閉じる。
#
# **WALE**(Nicoud & Ducros 1999): 速度勾配 `g = ∇u` の2乗の対称部分からトレースを除いた `Sᵈ` を使う。
#
# ```math
# \nu_t = C^2 \frac{(S^d : S^d)^{3/2}}{(S : S)^{5/2} + (S^d : S^d)^{5/4}}
# ```
#
# 純粋なせん断(`g² = 0`)でゼロになる。速度勾配の回転の成分は非平衡応力からは分からないので、
# 速度の配列を隣の節点と差分する。
#
# ### WALE の速度勾配の求め方
#
# 比べた方法:
#
# | 方法 | 追加の読み書き(節点あたり) | 追加の配列 | EsotericPull | カーネルの変更 |
# |---|---|---|---|---|
# | (a) 毎ステップ `sim.u` を更新して差分する | 分布 Q 個を読み、D + 1 個を書く(別のカーネル) | なし | 使える | なし |
# | (b) 隣の節点の分布から速度を求める | 分布 2D × Q 個を読む | なし | 使えない(隣の分布はステップの途中で書き換わる) | pull のほかに隣の分布を読む |
# | (c) 衝突のときに速度を別の配列に書き、次のステップで読む | D 個を書く | 速度の配列2本 | 使える | 偶奇で読み書きの配列を入れ替える |
#
# どれも、差分に使うのは1ステップ前の衝突後の速度で、得られる勾配は同じ。採ったのは (a)。
# `macroscopic!` と同じカーネルを衝突の前に1回走らせるだけで、節点更新のカーネルには手を入れずに済み
# (`local_collision(op, I)` でその節点の演算子を取り出す口は、スポンジ層と共通)、壁の速度や開境界の
# 値が入った `sim.u` をそのまま使える。代わりに1ステップあたりカーネルが1つ増える(コストは最後の節)。
# (c) は読み書きが少なく速いはずだが、配列が増え、ステップの偶奇を演算子に渡す仕組みが要る。
# 実装も計測もしていない。

using LatticeBoltzmann
using LatticeBoltzmann: velocity_gradient
using Printf
using Metal

# `15_cumulant_collision.jl` の関数(`shear_layer`、`survival`、`max_vorticity`、`tgv3d`、`kinetic_energy`)を使う
CUMULANT_REPORT = false
include(joinpath(pkgdir(LatticeBoltzmann), "scripts", "15_cumulant_collision.jl"))
nothing #hide

# ## 層流のせん断流
#
# 体積力 `g` で流す平行平板間の流れ。運動量の釣り合い `(ν + ν_t) u' = g (H/2 - y)` に `ν_t = C² |u'|` を
# 入れると、`u'` の2次方程式になり、閉じた式で解ける:
#
# ```math
# |u'| = \frac{\sqrt{\nu^2 + 4 C^2 g\,|H/2 - y|} - \nu}{2 C^2}
# ```
#
# Smagorinsky は層流でも効く(速度分布が放物線からずれる)。計算の渦粘性 `eddy_viscosity(sim)` を
# この式の `C² |u'|` と比べる。WALE は純粋なせん断でゼロなので、放物線のままになる。
# 効果が見えるよう、定数は実用の値よりずっと大きくしてある。

function laminar_report(; ny = 66, ν = 0.02, g = 2e-6, C = 0.6, nsteps = 150_000)
    H = ny - 2
    y = (2:ny-1) .- 1.5
    root(s) = sqrt(ν^2 + 4 * C^2 * g * s)
    shear(y) = (root(abs(H / 2 - y)) - ν) / (2 * C^2)
    exact(y) = (-ν * y + (root(H / 2)^3 - root(H / 2 - y)^3) / (6 * C^2 * g)) / (2 * C^2)
    uexact = [exact(min(yj, H - yj)) for yj in y]
    parabola = @. g / 2ν * y * (H - y)
    println("Poiseuille流れ(D2Q9、H = $(H)、ν = $(ν)、C = $(C)、倍精度)")
    println("  解析解: 中央の流速 $(@sprintf("%.5f", maximum(uexact)))(放物線なら $(@sprintf("%.5f", maximum(parabola))))、",
            "壁ぎわの ν_t/ν = $(@sprintf("%.3f", C^2 * shear(0.5) / ν))")
    results = []
    for (name, make) in OPERATORS, (model, wrap) in (("Smagorinsky", op -> Smagorinsky(op; C)), ("WALE", op -> WALE(op; C)))
        sim = Simulation(D2Q9(), (4, ny); collision = wrap(make(ν)), T = Float64, force = (g, 0),
                         solid = (i, j) -> j == 1 || j == ny)
        step!(sim, nsteps)
        u = velocity(sim)[2, 2:ny-1, 1]
        νt = eddy_viscosity(sim)[2, 2:ny-1]
        ref = model == "Smagorinsky" ? uexact : parabola
        νref = model == "Smagorinsky" ? C^2 .* shear.(y) : zero(y)
        r = (; name, model, uerr = maximum(abs, u .- ref) / maximum(ref),
             νerr = maximum(abs, νt .- νref) / (C^2 * shear(0.5)), νmax = maximum(νt) / ν)
        @printf("  %-11s + %-21s 流速の誤差 %.1e  渦粘性の誤差 %.1e  max ν_t/ν = %.2e\n", model, name, r.uerr,
                r.νerr, r.νmax)
        push!(results, r)
    end
    return results
end

# ## 3次元 Taylor-Green 渦 Re = 1600
#
# 設定は `15_cumulant_collision.jl` と同じ(周期 `N` の立方領域、`L = N / 2π`、`Re = U L / ν`、`U = 0.05`)。
# 運動エネルギー `E = ⟨|u|²⟩ / 2` を無次元時刻 `t U / L` の刻み 0.25 ごとに記録し、散逸率
# `ε = -dE/dt`(`U³/L` で無次元化、中心差分)を求める。
#
# 参照解: 高次精度 CFD ワークショップ(HiOCFD)の Taylor-Green 渦 Re = 1600 の参照データ
# `spectral_Re1600_512.gdiag`(擬スペクトル法 512³、時刻・運動エネルギー・散逸率・エンストロフィー)。
# 元の配布先(cfd.ku.edu)は現在は取得できないので、同じファイルを同梱している PeleC(`Exec/RegTests/TG/refdata/`)、
# NVIDIA cuDecomp、slitvinov/dns の写しを取得し、3つの数値が一致することを確かめた(2026-12-13)。
# 散逸率の最大は `ε = 0.01286`(`t = 8.97`)。下の表の時刻では
#
# | t     | 4      | 6      | 8      | 9      | 10     | 12     | 16     |
# |-------|--------|--------|--------|--------|--------|--------|--------|
# | ε     | 0.0021 | 0.0055 | 0.0104 | 0.0129 | 0.0113 | 0.0084 | 0.0036 |
#
# で、`t = 10` の運動エネルギーは初期の 0.596 倍。出典と照合の状態は `docs/references.md`。
#
# 比べるのは、モデルなしで発散しない演算子(`Cumulant`、`RecursiveRegularized`、数値散逸の大きい
# `CentralMoment`)と、BGK・`Cumulant` に Smagorinsky(`C = 0.1`)・WALE(`C = 0.325`)を足したもの。
# BGK と TRT だけでは、この条件で発散する(`15_cumulant_collision.jl`)。

const TGV_CASES = (("BGK", ν -> BGK(; ν)),
                   ("RecursiveRegularized", ν -> RecursiveRegularized(; ν)),
                   ("CentralMoment", ν -> CentralMoment(; ν)),
                   ("Cumulant", ν -> Cumulant(; ν)),
                   ("Smagorinsky(BGK)", ν -> Smagorinsky(BGK(; ν))),
                   ("WALE(BGK)", ν -> WALE(BGK(; ν))),
                   ("Smagorinsky(Cumulant)", ν -> Smagorinsky(Cumulant(; ν))),
                   ("WALE(Cumulant)", ν -> WALE(Cumulant(; ν))))

# 運動エネルギーの履歴と、`tprobe` での渦粘性の平均(分子粘性との比)。発散したらそこで打ち切る。
function tgv_history(N; collision, U = 0.05, Re = 1600, tmax = 20, dt = 0.25, tprobe = 9, kwargs...)
    sim = tgv3d(N; collision, U, kwargs...)
    L = N / 2π
    ν = U * L / Re
    energy(sim) = sum(abs2, Float64.(velocity(sim))) / (2 * N^3 * U^2)
    times, energies = [0.0], [energy(sim)]
    νt = NaN
    for n in 1:round(Int, tmax / dt)
        step!(sim, round(Int, n * dt * L / U) - sim.nsteps)
        e = energy(sim)
        isfinite(e) || break
        push!(times, n * dt)
        push!(energies, e)
        n * dt == tprobe && (νt = sum(Float64, eddy_viscosity(sim)) / N^3 / ν)
    end
    return (; times, energies, completed = times[end] == tmax, νt)
end

dissipation(h) = [-(h.energies[i+1] - h.energies[i-1]) / (h.times[i+1] - h.times[i-1]) for i in 2:length(h.times)-1]

function tgv_report(; sizes = (32, 64), T = Float64, backend = CPU(), lattice = D3Q27(), cases = TGV_CASES,
                    marks = (4, 6, 8, 9, 10, 12, 16), kwargs...)
    println("3次元 Taylor-Green 渦 Re = 1600($(nameof(typeof(lattice)))、$(T)、$(nameof(typeof(backend))))")
    println("  散逸率 ε = -dE/dt(U³/L 単位)。最後の列は t = 9 での渦粘性の平均 / 分子粘性")
    @printf("  %3s %-22s %s  %-16s %6s  %s\n", "N", "", join((@sprintf("t=%-5g", t) for t in marks), " "),
            "最大(時刻)", "E(10)", "⟨ν_t⟩/ν")
    results = []
    for N in sizes, (name, make) in cases
        ν = 0.05 * N / 2π / 1600
        h = tgv_history(N; collision = make(ν), T, backend, lattice, kwargs...)
        if h.completed
            ε = dissipation(h)
            at(t) = ε[findfirst(==(t), h.times)-1]
            εmax, imax = findmax(ε)
            @printf("  %3d %-22s %s  %.4f (t=%5.2f) %6.3f  %s\n", N, name,
                    join((@sprintf("%.4f ", at(t)) for t in marks), " "), εmax, h.times[imax+1],
                    h.energies[findfirst(==(10.0), h.times)] / h.energies[1],
                    isfinite(h.νt) && h.νt > 0 ? @sprintf("%.2f", h.νt) : "-")
        else
            @printf("  %3d %-22s t = %.2f の後に発散\n", N, name, h.times[end])
        end
        push!(results, (; N, name, h...))
    end
    return results
end

# ## double shear layer
#
# `11_regularized_collision.jl`、`15_cumulant_collision.jl` と同じ設定(`Re = U N / ν = 30000`、
# `t = 2 N / U` まで)。BGK と TRT に乱流モデルを足して、走り切るかを見る。モデルなしで走り切る
# `Cumulant` を並べ、運動エネルギーの残りと渦度の最大値を比べる。

const SHEAR_CASES = (("BGK", ν -> BGK(; ν)), ("TRT", ν -> TRT(; ν)), ("Cumulant", ν -> Cumulant(; ν)),
                     ("Smagorinsky(BGK)", ν -> Smagorinsky(BGK(; ν))),
                     ("Smagorinsky(TRT)", ν -> Smagorinsky(TRT(; ν))),
                     ("WALE(BGK)", ν -> WALE(BGK(; ν))), ("WALE(TRT)", ν -> WALE(TRT(; ν))),
                     ("Smagorinsky(Cumulant)", ν -> Smagorinsky(Cumulant(; ν))))

function shear_report(; sizes = (64, 128, 256), Re = 30_000, Us = (0.04, 0.1), turnovers = 2, cases = SHEAR_CASES)
    println("double shear layer: Re = $(Re)、t = $(turnovers) N/U まで(D2Q9、倍精度)")
    results = []
    for U in Us, N in sizes, (name, make) in cases
        ν = U * N / Re
        sim = shear_layer(N; collision = make(ν), U)
        e0 = sum(abs2, velocity(sim))
        nsteps = round(Int, turnovers * N / U)
        died = survival(sim, nsteps)
        if died === nothing
            u = velocity(sim)
            νt = eddy_viscosity(sim)
            @printf("  U = %.2f  N = %3d  %-22s 発散せず  E/E0 = %.4f  max|ω|N/U = %5.1f  ν_t/ν: 平均 %.2f 最大 %.1f\n",
                    U, N, name, sum(abs2, u) / e0, max_vorticity(u, N, U), sum(νt) / length(νt) / ν,
                    maximum(νt) / ν)
        else
            @printf("  U = %.2f  N = %3d  %-22s %5d ステップまでに発散(予定 %d)\n", U, N, name, died, nsteps)
        end
        push!(results, (; U, N, name, nsteps, died))
    end
    return results
end

# ## 計算コスト
#
# 周期領域での MLUPS(100万節点更新/秒)。10ステップのウォームアップのあと、`steps` ステップを
# `reps` 回計って最良値を採る(`15_cumulant_collision.jl` の `mlups`)。演算子ごとに、モデルなし・
# Smagorinsky・WALE の順に測る。`CentralMoment` と `Cumulant` は D3Q19 では使えない。

const MODELS = (("なし", identity), ("Smagorinsky", op -> Smagorinsky(op)), ("WALE", op -> WALE(op)))

function turbulence_cost_report(; backend = CPU(), T = Float32,
                                cases = ((D2Q9(), (1024, 1024)), (D3Q19(), (96, 96, 96)), (D3Q27(), (96, 96, 96))),
                                kwargs...)
    println("MLUPS($(nameof(typeof(backend)))、$(T)、Juliaのスレッド数 $(Threads.nthreads()))。",
            "括弧内は同じ格子の BGK(モデルなし)との比")
    results = []
    for (lattice, dims) in cases
        @printf("  %s %s\n", nameof(typeof(lattice)), join(dims, "×"))
        @printf("    %-21s %s\n", "", join((@sprintf("%-14s", m) for (m, _) in MODELS), " "))
        base = NaN
        for (name, make) in OPERATORS
            lattice isa D3Q19 && name in ("CentralMoment", "Cumulant") && continue
            values = [mlups(lattice, dims; collision = wrap(make(0.05)), T, backend, kwargs...) for (_, wrap) in MODELS]
            isnan(base) && (base = values[1])
            @printf("    %-21s %s\n", name, join((@sprintf("%5.0f (%4.2f)  ", v, v / base) for v in values), " "))
            push!(results, (; lattice, dims, name, values))
        end
    end
    return results
end

# ## 結果の読み方
#
# 下の出力から読み取れること。CPU の MLUPS は同じマシンで他の計算が走っている状態で測っていて、
# 実行ごとに2〜3割ぶれる。
#
# 層流のせん断流
#
# - Smagorinsky: 6つの演算子すべてで、流速は解析解と 0.1% 以内、渦粘性は `C² |u'|` と 0.1% 以内で合う。
#   実効的な緩和時間の式(係数 18、ノルムの √2)が合っていることの確認になる。層流でも渦粘性が出て、
#   速度分布が放物線からずれる(Smagorinsky モデルの既知の性質)。
# - WALE: 渦粘性は丸め誤差の程度(分子粘性の 1e-30 倍以下)で、流速は放物線のまま。
#
# 3次元 Taylor-Green 渦 Re = 1600
#
# - N = 32、64 では BGK は途中で発散する(`t ≈ 14〜15` の後)。Smagorinsky か WALE を足すと最後まで走る。
#   N = 128(Metal、単精度)では BGK もモデルなしで走り切った。
# - 散逸率の最大値と時刻は、N = 32 では 0.010〜0.016、`t ≈ 5.75〜6.75` で、どの組み合わせも早すぎる。
#   N = 64 で 0.0118〜0.0129、`t ≈ 8.25〜8.5`。N = 128 で 0.0118〜0.0127、`t ≈ 8.25〜9.0`。
#   多くの組み合わせで、格子を細かくすると最大の時刻が参照解(0.0129、`t = 8.97`)に近づく
#   (`CentralMoment` は N = 64 の 0.0129、`t = 8.5` から N = 128 の 0.0123、`t = 8.25` へ、かえって離れる)。
#   N = 128 で参照解にいちばん近いのは、乱流モデルも正則化も無い BGK(0.0127、`t = 9.0`)で、表の7つの時刻の
#   散逸率が、表示の4桁で参照解と 0.0005 以内(`t = 10` で 0.0118 対 0.0113 がいちばん離れる)、`t = 10` の
#   運動エネルギーも 0.589 対 0.596。ほかの組み合わせは N = 128 でも最大が 0.0118〜0.0123 と 5〜8% 低い。
#   比べたのは散逸率の時間変化と運動エネルギーだけで、スペクトルや渦の構造は見ていない。
# - 渦粘性の平均は、N = 32 で分子粘性の 0.8〜2 倍、N = 64 で 0.3〜0.6 倍、N = 128 で 0.10〜0.15 倍
#   (`t = 9`)。格子が細かくなるとモデルの寄与は減る。
# - Smagorinsky は遷移の前(`t = 4〜6`)から散逸を増やす。N = 64 の `t = 6` で、`Cumulant` の 0.0074 に
#   対して `Smagorinsky(Cumulant)` は 0.0087。この段階の流れは滑らかで、本来は渦粘性が要らない。
#   WALE もこの流れでは同じ程度に効いている(`WALE(Cumulant)` 0.0086): Taylor-Green 渦は初めから
#   回転とひずみの両方を持ち、純粋なせん断ではないので、WALE の利点(せん断だけの所で消える)は出ない。
# - 数値散逸の大きい `CentralMoment` との関係: N = 64 の `t = 10` での運動エネルギーは、`CentralMoment` が
#   初期の 45%、`Cumulant` が 54%、`Smagorinsky(Cumulant)` が 51%、`WALE(Cumulant)` が 52%。つまり
#   `CentralMoment` の数値散逸は、`C = 0.1` の Smagorinsky が足す散逸より大きい。`CentralMoment` に
#   乱流モデルを重ねると散逸が二重になるので、勧めない(この組み合わせは走らせていない)。
# - N = 32 の `WALE(BGK)` は、走り切るが散逸が小さく(最大 0.0098)、`t = 16` でも散逸率が他の2倍ある。
#   BGK の格子スケールの振動が残っていると考えられるが、確かめていない。走り切ることと解が
#   正しいことは別。
#
# double shear layer(Re = 30000)
#
# - BGK が発散する条件(N = 64、128)では、`Smagorinsky(BGK)` も `WALE(BGK)` も走り切る。
#   運動エネルギーの残りと渦度の最大値は、モデルなしで走り切る `Cumulant` に近い(N = 128、U = 0.04 で
#   E/E0 は 0.969〜0.976 対 0.977)。N = 256 では BGK 自身が走り切り、モデルを足しても結果はほぼ同じ。
# - TRT は6条件すべてで発散する。`Smagorinsky(TRT)` は6条件すべてで走り切るが、渦度の最大値が
#   他の2〜3倍(`max|ω|N/U` が 90〜170)あり、渦粘性も分子粘性の 0.6〜4 倍(平均)と大きい。
#   格子スケールの振動を渦粘性が抑え込んでいるだけで、解としては信用できない。
# - **`WALE(TRT)` は6条件すべてで発散する**(TRT とほぼ同じステップ数)。WALE はせん断層(純粋な
#   せん断に近い)では渦粘性をほとんど出さないので、TRT のこの不安定を止められない。
#   乱流モデルは安定化の手段としては演算子を選ぶ。低粘性で発散しないことが目的なら、
#   `Cumulant` や `RecursiveRegularized` を使う方が確実。
#
# 計算コスト
#
# - Smagorinsky: 同じ演算子のモデルなしに比べて、Metal の D2Q9・D3Q19 で2割以内の低下、CPU(単精度)で
#   1〜4割の低下(平方根と割り算が節点ごとに入る)。
# - WALE: 同じ演算子のモデルなしのおよそ半分(CPU で 0.4〜0.65 倍、Metal の D2Q9・D3Q19 で 0.4〜0.55 倍)。
#   毎ステップ、速度を計算するカーネルが1つ増え、節点更新でも隣の速度を 2D × D 個読む。
# - **下の Metal の D3Q27 128³ の値は信用できない。** 同じマシンでほかの計算が走っていたためとみているが(確かめていない)、
#   モデルなしの BGK が 137、TRT が 310 と、演算子の違いでは説明できない幅でぶれている(D3Q19 の
#   `RecursiveRegularized` の行も同じ)。別の時刻に測った値を benchmark/README.md に載せてあるが、
#   そちらにも同じ種類のぶれがある。D3Q27 の乱流モデルのコストは、空いたマシンで測り直す必要がある。
#
# ## 実施していないこと
#
# - **円柱 Re = 3900(issue #37)は実施していない。** 3次元でスパン方向に直径の π 倍程度、後流を
#   十分に取る領域が要り、補間bounce-back・流出側のスポンジ層(`sponge_layer`)と組み合わせる計算に
#   なる。部品の組み合わせ(開境界・補間bounce-back・スポンジ層と乱流モデル)が動くことは、2次元の
#   小さな流路でテストしてある(test/turbulence.jl)が、抗力係数や剥離点の検証はしていない。
# - Taylor-Green 渦の参照解との比較は、表の7つの時刻の散逸率と `t = 10` の運動エネルギーだけ
#   (参照データの全時刻の曲線とは重ねていない)。エネルギースペクトル、エンストロフィーから求めた
#   散逸率との比較(数値散逸の切り分け)はしていない。
# - モデル定数の調整。`C = 0.1`(Smagorinsky)、`C = 0.325`(WALE)の1点だけ。
# - 壁のある乱流(流路)での検証。Smagorinsky の壁ぎわの減衰関数(van Driest)は入れていない。
# - WALE の速度勾配を、衝突のときに書き出した速度から求める方法(冒頭の表の (c))の実装と計測。

# ## 実行
#
# `TURBULENCE_REPORT = false` としてから読み込むと、関数の定義だけを取り込める。
# Taylor-Green 渦の N = 64、128 と Metal のコストは、Metal が使える環境でだけ測る。

if !@isdefined(TURBULENCE_REPORT) || TURBULENCE_REPORT
    laminar_results = laminar_report()
    tgv_results = tgv_report(; sizes = (32,))
    if Metal.functional()
        tgv_results_gpu = tgv_report(; sizes = (64, 128), T = Float32, backend = MetalBackend())
    end
    shear_results = shear_report()
    cost_results = turbulence_cost_report()
    if Metal.functional()
        cost_results_gpu = turbulence_cost_report(; backend = MetalBackend(),
                                                  cases = ((D2Q9(), (1024, 1024)), (D3Q19(), (128, 128, 128)),
                                                           (D3Q27(), (128, 128, 128))))
    end
end
nothing   # 表示は上の出力だけにする
