# 乱流モデル: Smagorinsky と WALE

衝突演算子を包んで渦粘性を足す2つのモデル(issue #35)を確かめ、issue #37 の検証のうち乱流モデルに
関わる部分を進める。

1. 層流のせん断流: Smagorinsky の渦粘性を解析解と比べる。WALE ではゼロになる
2. 3次元 Taylor-Green 渦 Re = 1600: 散逸率 `-dE/dt` の時間変化
3. double shear layer(Re = 30000): BGK・TRT が発散する条件で走り切るか
4. 計算コスト: 6つの演算子 × モデルなし・Smagorinsky・WALE の MLUPS

円柱 Re = 3900 は実施していない(最後の節)。描画パッケージは入れていないので、結果は表で出す。

## モデル

どちらも渦粘性モデルで、節点ごとに `ν_t` を求め、粘性を `ν + ν_t` にした演算子で衝突させる。

**Smagorinsky**: `ν_t = C² |S|`、`|S| = √(2 S:S)`(格子幅は1)。ひずみ速度 `S` は、その節点の非平衡応力
`Π = Σ c c (f - f^eq)` から求める(Hou et al. 1996)。Chapman-Enskog 展開の1次で `Π = -(2/3) ρ τ S`。
ここで `τ` は渦粘性を含む緩和時間 `τ = τ₀ + 3 ν_t` なので、`Q = √(2 Π′:Π′)`(`Π′` は `Π` のトレースを
除いた部分)として `|S| = 3 Q / (2 ρ τ)`、

```math
\tau = \tau_0 + \frac{9 C^2 Q}{2 \rho \tau}
\quad\Rightarrow\quad
\tau = \frac{1}{2} \left( \tau_0 + \sqrt{\tau_0^2 + 18 C^2 Q / \rho} \right)
```

隣の節点を読まないので、`collide` の中だけで閉じる。

**WALE**(Nicoud & Ducros 1999): 速度勾配 `g = ∇u` の2乗の対称部分からトレースを除いた `Sᵈ` を使う。

```math
\nu_t = C^2 \frac{(S^d : S^d)^{3/2}}{(S : S)^{5/2} + (S^d : S^d)^{5/4}}
```

純粋なせん断(`g² = 0`)でゼロになる。速度勾配の回転の成分は非平衡応力からは分からないので、
速度の配列を隣の節点と差分する。

### WALE の速度勾配の求め方

比べた方法:

| 方法 | 追加の読み書き(節点あたり) | 追加の配列 | EsotericPull | カーネルの変更 |
|---|---|---|---|---|
| (a) 毎ステップ `sim.u` を更新して差分する | 分布 Q 個を読み、D + 1 個を書く(別のカーネル) | なし | 使える | なし |
| (b) 隣の節点の分布から速度を求める | 分布 2D × Q 個を読む | なし | 使えない(隣の分布はステップの途中で書き換わる) | pull のほかに隣の分布を読む |
| (c) 衝突のときに速度を別の配列に書き、次のステップで読む | D 個を書く | 速度の配列2本 | 使える | 偶奇で読み書きの配列を入れ替える |

どれも、差分に使うのは1ステップ前の衝突後の速度で、得られる勾配は同じ。採ったのは (a)。
`macroscopic!` と同じカーネルを衝突の前に1回走らせるだけで、節点更新のカーネルには手を入れずに済み
(`local_collision(op, I)` でその節点の演算子を取り出す口は、スポンジ層と共通)、壁の速度や開境界の
値が入った `sim.u` をそのまま使える。代わりに1ステップあたりカーネルが1つ増える(コストは最後の節)。
(c) は読み書きが少なく速いはずだが、配列が増え、ステップの偶奇を演算子に渡す仕組みが要る。
実装も計測もしていない。

````julia
using LatticeBoltzmann
using LatticeBoltzmann: velocity_gradient
using Printf
using Metal
````

`15_cumulant_collision.jl` の関数(`shear_layer`、`survival`、`max_vorticity`、`tgv3d`、`kinetic_energy`)を使う

````julia
CUMULANT_REPORT = false
include(joinpath(pkgdir(LatticeBoltzmann), "scripts", "15_cumulant_collision.jl"))
````

## 層流のせん断流

体積力 `g` で流す平行平板間の流れ。運動量の釣り合い `(ν + ν_t) u' = g (H/2 - y)` に `ν_t = C² |u'|` を
入れると、`u'` の2次方程式になり、閉じた式で解ける:

```math
|u'| = \frac{\sqrt{\nu^2 + 4 C^2 g\,|H/2 - y|} - \nu}{2 C^2}
```

Smagorinsky は層流でも効く(速度分布が放物線からずれる)。計算の渦粘性 `eddy_viscosity(sim)` を
この式の `C² |u'|` と比べる。WALE は純粋なせん断でゼロなので、放物線のままになる。
効果が見えるよう、定数は実用の値よりずっと大きくしてある。

````julia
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
````

````
laminar_report (generic function with 1 method)
````

## 3次元 Taylor-Green 渦 Re = 1600

設定は `15_cumulant_collision.jl` と同じ(周期 `N` の立方領域、`L = N / 2π`、`Re = U L / ν`、`U = 0.05`)。
運動エネルギー `E = ⟨|u|²⟩ / 2` を無次元時刻 `t U / L` の刻み 0.25 ごとに記録し、散逸率
`ε = -dE/dt`(`U³/L` で無次元化、中心差分)を求める。

参照解: 高次精度 CFD ワークショップ(HiOCFD)の Taylor-Green 渦 Re = 1600 の参照データ
`spectral_Re1600_512.gdiag`(擬スペクトル法 512³、時刻・運動エネルギー・散逸率・エンストロフィー)。
元の配布先(cfd.ku.edu)は現在は取得できないので、同じファイルを同梱している PeleC(`Exec/RegTests/TG/refdata/`)、
NVIDIA cuDecomp、slitvinov/dns の写しを取得し、3つの数値が一致することを確かめた(2026-12-13)。
散逸率の最大は `ε = 0.01286`(`t = 8.97`)。下の表の時刻では

| t     | 4      | 6      | 8      | 9      | 10     | 12     | 16     |
|-------|--------|--------|--------|--------|--------|--------|--------|
| ε     | 0.0021 | 0.0055 | 0.0104 | 0.0129 | 0.0113 | 0.0084 | 0.0036 |

で、`t = 10` の運動エネルギーは初期の 0.596 倍。出典と照合の状態は `docs/references.md`。

比べるのは、モデルなしで発散しない演算子(`Cumulant`、`RecursiveRegularized`、数値散逸の大きい
`CentralMoment`)と、BGK・`Cumulant` に Smagorinsky(`C = 0.1`)・WALE(`C = 0.325`)を足したもの。
BGK と TRT だけでは、この条件で発散する(`15_cumulant_collision.jl`)。

````julia
const TGV_CASES = (("BGK", ν -> BGK(; ν)),
                   ("RecursiveRegularized", ν -> RecursiveRegularized(; ν)),
                   ("CentralMoment", ν -> CentralMoment(; ν)),
                   ("Cumulant", ν -> Cumulant(; ν)),
                   ("Smagorinsky(BGK)", ν -> Smagorinsky(BGK(; ν))),
                   ("WALE(BGK)", ν -> WALE(BGK(; ν))),
                   ("Smagorinsky(Cumulant)", ν -> Smagorinsky(Cumulant(; ν))),
                   ("WALE(Cumulant)", ν -> WALE(Cumulant(; ν))))
````

````
(("BGK", Main.var"##3599".var"#137#138"()), ("RecursiveRegularized", Main.var"##3599".var"#139#140"()), ("CentralMoment", Main.var"##3599".var"#141#142"()), ("Cumulant", Main.var"##3599".var"#143#144"()), ("Smagorinsky(BGK)", Main.var"##3599".var"#145#146"()), ("WALE(BGK)", Main.var"##3599".var"#147#148"()), ("Smagorinsky(Cumulant)", Main.var"##3599".var"#149#150"()), ("WALE(Cumulant)", Main.var"##3599".var"#151#152"()))
````

運動エネルギーの履歴と、`tprobe` での渦粘性の平均(分子粘性との比)。発散したらそこで打ち切る。

````julia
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
````

````
tgv_report (generic function with 1 method)
````

## double shear layer

`11_regularized_collision.jl`、`15_cumulant_collision.jl` と同じ設定(`Re = U N / ν = 30000`、
`t = 2 N / U` まで)。BGK と TRT に乱流モデルを足して、走り切るかを見る。モデルなしで走り切る
`Cumulant` を並べ、運動エネルギーの残りと渦度の最大値を比べる。

````julia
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
````

````
shear_report (generic function with 1 method)
````

## 計算コスト

周期領域での MLUPS(100万節点更新/秒)。10ステップのウォームアップのあと、`steps` ステップを
`reps` 回計って最良値を採る(`15_cumulant_collision.jl` の `mlups`)。演算子ごとに、モデルなし・
Smagorinsky・WALE の順に測る。`CentralMoment` と `Cumulant` は D3Q19 では使えない。

````julia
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
````

````
turbulence_cost_report (generic function with 1 method)
````

## 結果の読み方

下の出力から読み取れること。CPU の MLUPS は同じマシンで他の計算が走っている状態で測っていて、
実行ごとに2〜3割ぶれる。

層流のせん断流

- Smagorinsky: 6つの演算子すべてで、流速は解析解と 0.1% 以内、渦粘性は `C² |u'|` と 0.1% 以内で合う。
  実効的な緩和時間の式(係数 18、ノルムの √2)が合っていることの確認になる。層流でも渦粘性が出て、
  速度分布が放物線からずれる(Smagorinsky モデルの既知の性質)。
- WALE: 渦粘性は丸め誤差の程度(分子粘性の 1e-30 倍以下)で、流速は放物線のまま。

3次元 Taylor-Green 渦 Re = 1600

- N = 32、64 では BGK は途中で発散する(`t ≈ 14〜15` の後)。Smagorinsky か WALE を足すと最後まで走る。
  N = 128(Metal、単精度)では BGK もモデルなしで走り切った。
- 散逸率の最大値と時刻は、N = 32 では 0.010〜0.016、`t ≈ 5.75〜6.75` で、どの組み合わせも早すぎる。
  N = 64 で 0.0118〜0.0129、`t ≈ 8.25〜8.5`。N = 128 で 0.0118〜0.0127、`t ≈ 8.25〜9.0`。
  多くの組み合わせで、格子を細かくすると最大の時刻が参照解(0.0129、`t = 8.97`)に近づく
  (`CentralMoment` は N = 64 の 0.0129、`t = 8.5` から N = 128 の 0.0123、`t = 8.25` へ、かえって離れる)。
  N = 128 で参照解にいちばん近いのは、乱流モデルも正則化も無い BGK(0.0127、`t = 9.0`)で、表の7つの時刻の
  散逸率が、表示の4桁で参照解と 0.0005 以内(`t = 10` で 0.0118 対 0.0113 がいちばん離れる)、`t = 10` の
  運動エネルギーも 0.589 対 0.596。ほかの組み合わせは N = 128 でも最大が 0.0118〜0.0123 と 5〜8% 低い。
  比べたのは散逸率の時間変化と運動エネルギーだけで、スペクトルや渦の構造は見ていない。
- 渦粘性の平均は、N = 32 で分子粘性の 0.8〜2 倍、N = 64 で 0.3〜0.6 倍、N = 128 で 0.10〜0.15 倍
  (`t = 9`)。格子が細かくなるとモデルの寄与は減る。
- Smagorinsky は遷移の前(`t = 4〜6`)から散逸を増やす。N = 64 の `t = 6` で、`Cumulant` の 0.0074 に
  対して `Smagorinsky(Cumulant)` は 0.0087。この段階の流れは滑らかで、本来は渦粘性が要らない。
  WALE もこの流れでは同じ程度に効いている(`WALE(Cumulant)` 0.0086): Taylor-Green 渦は初めから
  回転とひずみの両方を持ち、純粋なせん断ではないので、WALE の利点(せん断だけの所で消える)は出ない。
- 数値散逸の大きい `CentralMoment` との関係: N = 64 の `t = 10` での運動エネルギーは、`CentralMoment` が
  初期の 45%、`Cumulant` が 54%、`Smagorinsky(Cumulant)` が 51%、`WALE(Cumulant)` が 52%。つまり
  `CentralMoment` の数値散逸は、`C = 0.1` の Smagorinsky が足す散逸より大きい。`CentralMoment` に
  乱流モデルを重ねると散逸が二重になるので、勧めない(この組み合わせは走らせていない)。
- N = 32 の `WALE(BGK)` は、走り切るが散逸が小さく(最大 0.0098)、`t = 16` でも散逸率が他の2倍ある。
  BGK の格子スケールの振動が残っていると考えられるが、確かめていない。走り切ることと解が
  正しいことは別。

double shear layer(Re = 30000)

- BGK が発散する条件(N = 64、128)では、`Smagorinsky(BGK)` も `WALE(BGK)` も走り切る。
  運動エネルギーの残りと渦度の最大値は、モデルなしで走り切る `Cumulant` に近い(N = 128、U = 0.04 で
  E/E0 は 0.969〜0.976 対 0.977)。N = 256 では BGK 自身が走り切り、モデルを足しても結果はほぼ同じ。
- TRT は6条件すべてで発散する。`Smagorinsky(TRT)` は6条件すべてで走り切るが、渦度の最大値が
  他の2〜3倍(`max|ω|N/U` が 90〜170)あり、渦粘性も分子粘性の 0.6〜4 倍(平均)と大きい。
  格子スケールの振動を渦粘性が抑え込んでいるだけで、解としては信用できない。
- **`WALE(TRT)` は6条件すべてで発散する**(TRT とほぼ同じステップ数)。WALE はせん断層(純粋な
  せん断に近い)では渦粘性をほとんど出さないので、TRT のこの不安定を止められない。
  乱流モデルは安定化の手段としては演算子を選ぶ。低粘性で発散しないことが目的なら、
  `Cumulant` や `RecursiveRegularized` を使う方が確実。

計算コスト

- Smagorinsky: 同じ演算子のモデルなしに比べて、Metal の D2Q9・D3Q19 で2割以内の低下、CPU(単精度)で
  1〜4割の低下(平方根と割り算が節点ごとに入る)。
- WALE: 同じ演算子のモデルなしのおよそ半分(CPU で 0.4〜0.65 倍、Metal の D2Q9・D3Q19 で 0.4〜0.55 倍)。
  毎ステップ、速度を計算するカーネルが1つ増え、節点更新でも隣の速度を 2D × D 個読む。
- **下の Metal の D3Q27 128³ の値は信用できない。** 同じマシンでほかの計算が走っていたためとみているが(確かめていない)、
  モデルなしの BGK が 137、TRT が 310 と、演算子の違いでは説明できない幅でぶれている(D3Q19 の
  `RecursiveRegularized` の行も同じ)。別の時刻に測った値を benchmark/README.md に載せてあるが、
  そちらにも同じ種類のぶれがある。D3Q27 の乱流モデルのコストは、空いたマシンで測り直す必要がある。

## 実施していないこと

- **円柱 Re = 3900(issue #37)は実施していない。** 3次元でスパン方向に直径の π 倍程度、後流を
  十分に取る領域が要り、補間bounce-back・流出側のスポンジ層(`sponge_layer`)と組み合わせる計算に
  なる。部品の組み合わせ(開境界・補間bounce-back・スポンジ層と乱流モデル)が動くことは、2次元の
  小さな流路でテストしてある(test/turbulence.jl)が、抗力係数や剥離点の検証はしていない。
- Taylor-Green 渦の参照解との比較は、表の7つの時刻の散逸率と `t = 10` の運動エネルギーだけ
  (参照データの全時刻の曲線とは重ねていない)。エネルギースペクトル、エンストロフィーから求めた
  散逸率との比較(数値散逸の切り分け)はしていない。
- モデル定数の調整。`C = 0.1`(Smagorinsky)、`C = 0.325`(WALE)の1点だけ。
- 壁のある乱流(流路)での検証。Smagorinsky の壁ぎわの減衰関数(van Driest)は入れていない。
- WALE の速度勾配を、衝突のときに書き出した速度から求める方法(冒頭の表の (c))の実装と計測。

## 実行

`TURBULENCE_REPORT = false` としてから読み込むと、関数の定義だけを取り込める。
Taylor-Green 渦の N = 64、128 と Metal のコストは、Metal が使える環境でだけ測る。

````julia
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
````

````
Poiseuille流れ(D2Q9、H = 64、ν = 0.02、C = 0.6、倍精度)
  解析解: 中央の流速 0.04937(放物線なら 0.05119)、壁ぎわの ν_t/ν = 0.054
  Smagorinsky + BGK                   流速の誤差 6.8e-04  渦粘性の誤差 3.5e-04  max ν_t/ν = 5.38e-02
  WALE        + BGK                   流速の誤差 9.9e-04  渦粘性の誤差 4.8e-40  max ν_t/ν = 2.58e-41
  Smagorinsky + TRT                   流速の誤差 4.4e-04  渦粘性の誤差 7.3e-04  max ν_t/ν = 5.38e-02
  WALE        + TRT                   流速の誤差 7.5e-04  渦粘性の誤差 3.6e-40  max ν_t/ν = 1.95e-41
  Smagorinsky + Regularized           流速の誤差 6.5e-04  渦粘性の誤差 3.5e-04  max ν_t/ν = 5.38e-02
  WALE        + Regularized           流速の誤差 9.5e-04  渦粘性の誤差 2.0e-40  max ν_t/ν = 1.09e-41
  Smagorinsky + RecursiveRegularized  流速の誤差 6.5e-04  渦粘性の誤差 3.5e-04  max ν_t/ν = 5.38e-02
  WALE        + RecursiveRegularized  流速の誤差 9.5e-04  渦粘性の誤差 4.6e-36  max ν_t/ν = 2.46e-37
  Smagorinsky + CentralMoment         流速の誤差 6.5e-04  渦粘性の誤差 3.5e-04  max ν_t/ν = 5.38e-02
  WALE        + CentralMoment         流速の誤差 9.5e-04  渦粘性の誤差 6.5e-32  max ν_t/ν = 3.48e-33
  Smagorinsky + Cumulant              流速の誤差 6.5e-04  渦粘性の誤差 3.5e-04  max ν_t/ν = 5.38e-02
  WALE        + Cumulant              流速の誤差 9.5e-04  渦粘性の誤差 6.5e-32  max ν_t/ν = 3.49e-33
3次元 Taylor-Green 渦 Re = 1600(D3Q27、Float64、POCLBackend)
  散逸率 ε = -dE/dt(U³/L 単位)。最後の列は t = 9 での渦粘性の平均 / 分子粘性
    N                        t=4     t=6     t=8     t=9     t=10    t=12    t=16     最大(時刻)        E(10)  ⟨ν_t⟩/ν
   32 BGK                    t = 14.25 の後に発散
   32 RecursiveRegularized   0.0050  0.0133  0.0123  0.0096  0.0074  0.0045  0.0017   0.0140 (t= 6.75)  0.423  -
   32 CentralMoment          0.0069  0.0151  0.0129  0.0100  0.0073  0.0041  0.0017   0.0156 (t= 6.50)  0.335  -
   32 Cumulant               0.0052  0.0133  0.0123  0.0096  0.0073  0.0045  0.0017   0.0141 (t= 6.75)  0.419  -
   32 Smagorinsky(BGK)       0.0051  0.0120  0.0111  0.0098  0.0089  0.0057  0.0020   0.0121 (t= 6.75)  0.438  1.98
   32 WALE(BGK)              0.0044  0.0096  0.0088  0.0075  0.0072  0.0056  0.0037   0.0098 (t= 5.75)  0.541  1.75
   32 Smagorinsky(Cumulant)  0.0065  0.0137  0.0118  0.0092  0.0070  0.0045  0.0018   0.0140 (t= 6.50)  0.391  0.81
   32 WALE(Cumulant)         0.0063  0.0136  0.0117  0.0092  0.0072  0.0047  0.0019   0.0139 (t= 6.50)  0.398  1.32
3次元 Taylor-Green 渦 Re = 1600(D3Q27、Float32、MetalBackend)
  散逸率 ε = -dE/dt(U³/L 単位)。最後の列は t = 9 での渦粘性の平均 / 分子粘性
    N                        t=4     t=6     t=8     t=9     t=10    t=12    t=16     最大(時刻)        E(10)  ⟨ν_t⟩/ν
   64 BGK                    t = 15.00 の後に発散
   64 RecursiveRegularized   0.0029  0.0073  0.0114  0.0113  0.0102  0.0073  0.0038   0.0122 (t= 8.25)  0.547  -
   64 CentralMoment          0.0037  0.0114  0.0124  0.0118  0.0100  0.0057  0.0033   0.0129 (t= 8.50)  0.454  -
   64 Cumulant               0.0029  0.0074  0.0114  0.0114  0.0102  0.0072  0.0038   0.0122 (t= 8.50)  0.544  -
   64 Smagorinsky(BGK)       0.0032  0.0080  0.0121  0.0111  0.0102  0.0075  0.0033   0.0123 (t= 8.25)  0.526  0.50
   64 WALE(BGK)              0.0029  0.0077  0.0118  0.0109  0.0100  0.0082  0.0037   0.0119 (t= 8.25)  0.548  0.56
   64 Smagorinsky(Cumulant)  0.0036  0.0087  0.0111  0.0111  0.0102  0.0066  0.0036   0.0119 (t= 8.50)  0.514  0.32
   64 WALE(Cumulant)         0.0035  0.0086  0.0111  0.0109  0.0103  0.0067  0.0038   0.0118 (t= 8.50)  0.520  0.48
  128 BGK                    0.0021  0.0056  0.0105  0.0127  0.0118  0.0085  0.0033   0.0127 (t= 9.00)  0.589  -
  128 RecursiveRegularized   0.0023  0.0058  0.0108  0.0116  0.0102  0.0069  0.0040   0.0118 (t= 8.75)  0.597  -
  128 CentralMoment          0.0025  0.0070  0.0120  0.0113  0.0105  0.0072  0.0038   0.0123 (t= 8.25)  0.561  -
  128 Cumulant               0.0023  0.0058  0.0108  0.0115  0.0102  0.0068  0.0040   0.0118 (t= 8.75)  0.597  -
  128 Smagorinsky(BGK)       0.0024  0.0062  0.0110  0.0121  0.0111  0.0082  0.0035   0.0121 (t= 8.75)  0.576  0.12
  128 WALE(BGK)              0.0023  0.0061  0.0107  0.0120  0.0108  0.0078  0.0033   0.0121 (t= 8.75)  0.582  0.15
  128 Smagorinsky(Cumulant)  0.0025  0.0063  0.0113  0.0114  0.0104  0.0066  0.0037   0.0118 (t= 8.75)  0.580  0.10
  128 WALE(Cumulant)         0.0024  0.0062  0.0112  0.0115  0.0102  0.0066  0.0038   0.0119 (t= 8.75)  0.583  0.13
double shear layer: Re = 30000、t = 2 N/U まで(D2Q9、倍精度)
  U = 0.04  N =  64  BGK                     1500 ステップまでに発散(予定 3200)
  U = 0.04  N =  64  TRT                     1700 ステップまでに発散(予定 3200)
  U = 0.04  N =  64  Cumulant               発散せず  E/E0 = 0.9699  max|ω|N/U =  52.8  ν_t/ν: 平均 0.00 最大 0.0
  U = 0.04  N =  64  Smagorinsky(BGK)       発散せず  E/E0 = 0.9415  max|ω|N/U =  44.7  ν_t/ν: 平均 0.91 最大 3.9
  U = 0.04  N =  64  Smagorinsky(TRT)       発散せず  E/E0 = 0.9070  max|ω|N/U =  91.1  ν_t/ν: 平均 4.29 最大 20.4
  U = 0.04  N =  64  WALE(BGK)              発散せず  E/E0 = 0.9647  max|ω|N/U =  46.3  ν_t/ν: 平均 1.05 最大 16.1
  U = 0.04  N =  64  WALE(TRT)               1600 ステップまでに発散(予定 3200)
  U = 0.04  N =  64  Smagorinsky(Cumulant)  発散せず  E/E0 = 0.9481  max|ω|N/U =  43.7  ν_t/ν: 平均 0.55 最大 1.3
  U = 0.04  N = 128  BGK                     2600 ステップまでに発散(予定 6400)
  U = 0.04  N = 128  TRT                     2600 ステップまでに発散(予定 6400)
  U = 0.04  N = 128  Cumulant               発散せず  E/E0 = 0.9773  max|ω|N/U =  65.1  ν_t/ν: 平均 0.00 最大 0.0
  U = 0.04  N = 128  Smagorinsky(BGK)       発散せず  E/E0 = 0.9694  max|ω|N/U =  57.7  ν_t/ν: 平均 0.15 最大 0.5
  U = 0.04  N = 128  Smagorinsky(TRT)       発散せず  E/E0 = 0.9295  max|ω|N/U = 153.8  ν_t/ν: 平均 1.30 最大 9.9
  U = 0.04  N = 128  WALE(BGK)              発散せず  E/E0 = 0.9763  max|ω|N/U =  59.3  ν_t/ν: 平均 0.17 最大 5.1
  U = 0.04  N = 128  WALE(TRT)               2400 ステップまでに発散(予定 6400)
  U = 0.04  N = 128  Smagorinsky(Cumulant)  発散せず  E/E0 = 0.9693  max|ω|N/U =  57.9  ν_t/ν: 平均 0.14 最大 0.5
  U = 0.04  N = 256  BGK                    発散せず  E/E0 = 0.9789  max|ω|N/U =  68.2  ν_t/ν: 平均 0.00 最大 0.0
  U = 0.04  N = 256  TRT                     5800 ステップまでに発散(予定 12800)
  U = 0.04  N = 256  Cumulant               発散せず  E/E0 = 0.9788  max|ω|N/U =  68.4  ν_t/ν: 平均 0.00 最大 0.0
  U = 0.04  N = 256  Smagorinsky(BGK)       発散せず  E/E0 = 0.9766  max|ω|N/U =  64.9  ν_t/ν: 平均 0.04 最大 0.1
  U = 0.04  N = 256  Smagorinsky(TRT)       発散せず  E/E0 = 0.9788  max|ω|N/U = 129.9  ν_t/ν: 平均 0.64 最大 5.1
  U = 0.04  N = 256  WALE(BGK)              発散せず  E/E0 = 0.9784  max|ω|N/U =  66.2  ν_t/ν: 平均 0.05 最大 1.4
  U = 0.04  N = 256  WALE(TRT)               6000 ステップまでに発散(予定 12800)
  U = 0.04  N = 256  Smagorinsky(Cumulant)  発散せず  E/E0 = 0.9764  max|ω|N/U =  64.9  ν_t/ν: 平均 0.04 最大 0.1
  U = 0.10  N =  64  BGK                      900 ステップまでに発散(予定 1280)
  U = 0.10  N =  64  TRT                     1000 ステップまでに発散(予定 1280)
  U = 0.10  N =  64  Cumulant               発散せず  E/E0 = 0.9674  max|ω|N/U =  50.6  ν_t/ν: 平均 0.00 最大 0.0
  U = 0.10  N =  64  Smagorinsky(BGK)       発散せず  E/E0 = 0.9381  max|ω|N/U =  45.3  ν_t/ν: 平均 0.91 最大 3.8
  U = 0.10  N =  64  Smagorinsky(TRT)       発散せず  E/E0 = 0.9050  max|ω|N/U =  94.6  ν_t/ν: 平均 4.25 最大 23.9
  U = 0.10  N =  64  WALE(BGK)              発散せず  E/E0 = 0.9566  max|ω|N/U =  44.3  ν_t/ν: 平均 1.20 最大 15.1
  U = 0.10  N =  64  WALE(TRT)               1000 ステップまでに発散(予定 1280)
  U = 0.10  N =  64  Smagorinsky(Cumulant)  発散せず  E/E0 = 0.9449  max|ω|N/U =  41.7  ν_t/ν: 平均 0.55 最大 1.3
  U = 0.10  N = 128  BGK                     1300 ステップまでに発散(予定 2560)
  U = 0.10  N = 128  TRT                     1400 ステップまでに発散(予定 2560)
  U = 0.10  N = 128  Cumulant               発散せず  E/E0 = 0.9731  max|ω|N/U =  61.3  ν_t/ν: 平均 0.00 最大 0.0
  U = 0.10  N = 128  Smagorinsky(BGK)       発散せず  E/E0 = 0.9644  max|ω|N/U =  53.8  ν_t/ν: 平均 0.14 最大 0.5
  U = 0.10  N = 128  Smagorinsky(TRT)       発散せず  E/E0 = 0.9266  max|ω|N/U = 145.2  ν_t/ν: 平均 1.31 最大 7.4
  U = 0.10  N = 128  WALE(BGK)              発散せず  E/E0 = 0.9739  max|ω|N/U =  57.0  ν_t/ν: 平均 0.15 最大 4.9
  U = 0.10  N = 128  WALE(TRT)               1300 ステップまでに発散(予定 2560)
  U = 0.10  N = 128  Smagorinsky(Cumulant)  発散せず  E/E0 = 0.9648  max|ω|N/U =  53.4  ν_t/ν: 平均 0.14 最大 0.5
  U = 0.10  N = 256  BGK                    発散せず  E/E0 = 0.9736  max|ω|N/U =  62.7  ν_t/ν: 平均 0.00 最大 0.0
  U = 0.10  N = 256  TRT                     2700 ステップまでに発散(予定 5120)
  U = 0.10  N = 256  Cumulant               発散せず  E/E0 = 0.9738  max|ω|N/U =  62.6  ν_t/ν: 平均 0.00 最大 0.0
  U = 0.10  N = 256  Smagorinsky(BGK)       発散せず  E/E0 = 0.9715  max|ω|N/U =  59.8  ν_t/ν: 平均 0.04 最大 0.1
  U = 0.10  N = 256  Smagorinsky(TRT)       発散せず  E/E0 = 0.9762  max|ω|N/U = 169.6  ν_t/ν: 平均 0.65 最大 4.6
  U = 0.10  N = 256  WALE(BGK)              発散せず  E/E0 = 0.9731  max|ω|N/U =  61.7  ν_t/ν: 平均 0.05 最大 1.3
  U = 0.10  N = 256  WALE(TRT)               2800 ステップまでに発散(予定 5120)
  U = 0.10  N = 256  Smagorinsky(Cumulant)  発散せず  E/E0 = 0.9714  max|ω|N/U =  59.5  ν_t/ν: 平均 0.04 最大 0.1
MLUPS(POCLBackend、Float32、Juliaのスレッド数 4)。括弧内は同じ格子の BGK(モデルなし)との比
  D2Q9 1024×1024
                          なし           Smagorinsky    WALE          
    BGK                     255 (1.00)     185 (0.73)     127 (0.50)  
    TRT                     234 (0.92)     169 (0.66)     120 (0.47)  
    Regularized             229 (0.90)     166 (0.65)     119 (0.47)  
    RecursiveRegularized    211 (0.83)     144 (0.57)     110 (0.43)  
    CentralMoment           286 (1.12)     177 (0.69)     118 (0.46)  
    Cumulant                222 (0.87)     154 (0.60)     111 (0.43)  
  D3Q19 96×96×96
                          なし           Smagorinsky    WALE          
    BGK                     101 (1.00)      84 (0.83)      62 (0.62)  
    TRT                      95 (0.94)      77 (0.76)      57 (0.56)  
    Regularized              88 (0.88)      73 (0.72)      53 (0.52)  
    RecursiveRegularized     77 (0.76)      63 (0.62)      48 (0.47)  
  D3Q27 96×96×96
                          なし           Smagorinsky    WALE          
    BGK                      64 (1.00)      54 (0.84)      41 (0.64)  
    TRT                      58 (0.91)      51 (0.79)      39 (0.60)  
    Regularized              56 (0.87)      49 (0.77)      36 (0.56)  
    RecursiveRegularized     44 (0.68)      39 (0.60)      31 (0.48)  
    CentralMoment            62 (0.97)      57 (0.89)      41 (0.64)  
    Cumulant                 59 (0.92)      54 (0.84)      37 (0.58)  
MLUPS(MetalBackend、Float32、Juliaのスレッド数 4)。括弧内は同じ格子の BGK(モデルなし)との比
  D2Q9 1024×1024
                          なし           Smagorinsky    WALE          
    BGK                    1235 (1.00)    1196 (0.97)     658 (0.53)  
    TRT                    1228 (0.99)    1163 (0.94)     618 (0.50)  
    Regularized            1213 (0.98)    1183 (0.96)     636 (0.52)  
    RecursiveRegularized   1197 (0.97)    1154 (0.93)     619 (0.50)  
    CentralMoment          1188 (0.96)     996 (0.81)     568 (0.46)  
    Cumulant               1177 (0.95)    1038 (0.84)     585 (0.47)  
  D3Q19 128×128×128
                          なし           Smagorinsky    WALE          
    BGK                     587 (1.00)     540 (0.92)     302 (0.51)  
    TRT                     583 (0.99)     487 (0.83)     244 (0.42)  
    Regularized             582 (0.99)     509 (0.87)     281 (0.48)  
    RecursiveRegularized    283 (0.48)     230 (0.39)     137 (0.23)  
  D3Q27 128×128×128
                          なし           Smagorinsky    WALE          
    BGK                     137 (1.00)     155 (1.13)      72 (0.53)  
    TRT                     310 (2.27)     156 (1.14)     106 (0.78)  
    Regularized             166 (1.22)     151 (1.10)      66 (0.48)  
    RecursiveRegularized    145 (1.06)     183 (1.34)      86 (0.63)  
    CentralMoment           220 (1.61)     126 (0.92)     107 (0.79)  
    Cumulant                152 (1.11)      83 (0.60)      59 (0.43)  

````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

