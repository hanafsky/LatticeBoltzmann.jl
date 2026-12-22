# 円柱からの渦放出: Schäfer-Turek 2D-2(Re = 100)

`07_cylinder_drag.jl` と同じチャネル内の円柱を、Re = 100 で計算する。流れは周期的な渦放出に
なるので、抗力・揚力係数の最大値と Strouhal 数 St = f D / Ū を取り出す。

比べる値は2種類ある。

- FEATFLOW のベンチマークのページ
  (https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark2_re100.html、
  2026-12-12 閲覧)に載っている計算例の最も細かい条件(Q2/P1disc、レベル6、時間刻み 1/200):
  C_Dmax = 3.2200、C_Lmax = 0.9859、St = 0.30188。ページはこれを確定した参照値とはしていない。
- 同じページの「New reference results」(2014 年、力の線積分を高次にした計算)のデータファイル
  `20141124_dfg_bench2_official.zip` のうち、レベル6・時間刻み 1/1600 の `bdforces_q2_lv6_dt4`
  (t = 9〜10、約3周期)から求めた値: C_Dmax = 3.2274、C_Lmax = 0.9866(C_Lmin = -1.0213)、St = 0.3018。
  ページに数値は書かれていないので、データから自分で読み取った値(2026-12-13)。
- Schäfer & Turek (1996) の Table 4 が示す範囲: C_Dmax = 3.22〜3.24、C_Lmax = 0.99〜1.01、
  St = 0.295〜0.305(原典で確認)。上の高精度の C_Lmax 0.9866 はこの範囲の外にある。

揚力の符号: 定常の 2D-1 で FEATFLOW の参照値(+0.0106)とこのコード(+0.0107〜0.0109)の符号が一致し、
2D-2 でも最大と最小の大きさの大小(|最小| が大きい)が一致するので、最大どうしを比べてよい。
出典と照合の状態は `docs/references.md`。

````julia
using LatticeBoltzmann
using Printf
````

## 計算の設定

チャネル 2.2 × 0.41、円柱の直径 0.1、中心 (0.2, 0.2)。流入は放物線で平均流速 Ū。
円柱が流路の中心から少しずれているので、対称性が破れて渦放出が自然に始まる。
`sponge` には、流れ方向の節点数 `nx` と直径 `N` を受けてスポンジ層(粘性の倍率の関数)を返す関数を渡す。
`Lx` はチャネルの長さ(直径の何倍か、ベンチマークは 22)。流出を遠ざけた比較(`59_sponge_reflection.jl`)用。

````julia
function shedding_setup(N; Re = 100, umax = 0.06, T = Float64, backend = CPU(), interpolated = true,
                        collision = ν -> TRT(ν = ν), sponge = nothing, Lx = 22)
    N % 10 == 0 || throw(ArgumentError("N は10の倍数にしてください"))
    D = N
    H = 41 * (N ÷ 10)
    nx, ny = Lx * N + 1, H + 2
    ū = 2umax / 3
    ν = ū * D / Re
    grid = Grid((nx, ny); origin = (-0.5, -1.0))
    shape = Sphere((2.0N, 2.0N), N / 2)
    wall(i, j) = j == 1 || j == ny
    inflow(i, j) = i == 1 && !wall(i, j) ? (4umax * (j - 1.5) * (H - (j - 1.5)) / H^2, 0.0) : nothing
    outflow(i, j) = i == nx && !wall(i, j) ? 1.0 : nothing
    # 静止した流体に流入を急に与えると、強い圧力波が流入と流出の間を往復して発散する
    # (Re = 100 では粘性が小さく減衰しない)。初期場を流入と同じ放物線にして波を弱める。
    profile(i, j) = (4umax * (j - 1.5) * (H - (j - 1.5)) / H^2, 0.0)
    sim = Simulation(D2Q9(), (nx, ny); collision = collision(ν), T, backend, grid, shape,
                     interpolated, solid = wall, velocity_bc = inflow, density_bc = outflow,
                     velocity = profile, sponge = sponge === nothing ? nothing : sponge(nx, N))
    body = [i in 1.4N:2.6N+2 && j in 1.4N:2.6N+2 for i in 1:nx, j in 1:ny] .& issolid(sim)
    return (; sim, body, ū, D, ν, nx)
end
````

````
shedding_setup (generic function with 1 method)
````

## 係数の時系列

力を `every` ステップごとに取り、係数 C = 2F / (ρ Ū² D) の時系列にする。

````julia
function shedding_history(N; periods = 60, every = nothing, kwargs...)
    s = shedding_setup(N; kwargs...)
    # 渦放出の周期の目安(St ≈ 0.3)。1周期に約100点取る
    period = s.D / (0.3 * s.ū)
    every = every === nothing ? max(1, round(Int, period / 100)) : every
    nsamples = round(Int, periods * period / every)
    cd, cl = Float64[], Float64[]
    for _ in 1:nsamples
        step!(s.sim, every)
        F = wall_force(s.sim, s.body)
        push!(cd, 2F[1] / (s.ū^2 * s.D))
        push!(cl, 2F[2] / (s.ū^2 * s.D))
    end
    return (; cd, cl, every, s.ū, s.D, s.ν, s.sim)
end
````

````
shedding_history (generic function with 1 method)
````

## 周期と最大値

揚力係数が平均値を下から上へ横切る時刻(線形補間)の間隔を周期とする。最後の `ncycles` 周期を
使い、周期のばらつきも返す(周期的な状態に達したかの目安)。

````julia
function shedding_statistics(h; ncycles = 10)
    cl, cd = h.cl, h.cd
    tail = length(cl) ÷ 2 : length(cl)
    mean_cl = sum(cl[tail]) / length(tail)
    crossings = Float64[]
    for k in first(tail):length(cl)-1
        a, b = cl[k] - mean_cl, cl[k+1] - mean_cl
        a < 0 <= b && push!(crossings, (k + a / (a - b)) * h.every)
    end
    length(crossings) > ncycles || error("周期が $(length(crossings) - 1) 個しか取れていません")
    periods = diff(crossings)[end-ncycles+1:end]
    period = sum(periods) / ncycles
    # 最後の `ncycles` 周期の内側の標本だけを使う
    last = ceil(Int, crossings[end-ncycles] / h.every):floor(Int, crossings[end] / h.every)
    return (; St = h.D / (period * h.ū), cdmax = maximum(cd[last]), cdmin = minimum(cd[last]),
            clmax = maximum(cl[last]), clmin = minimum(cl[last]),
            period_spread = (maximum(periods) - minimum(periods)) / period)
end

function shedding_report(; cases = ((20, 0.06), (20, 0.03)), kwargs...)
    println("Schäfer-Turek 2D-2(FEATFLOW の計算例: C_Dmax 3.2200、C_Lmax 0.9859、St 0.30188)")
    results = []
    for (N, umax) in cases
        h = shedding_history(N; umax, kwargs...)
        r = shedding_statistics(h)
        @printf("N = %2d  umax = %.3f  C_Dmax = %.4f  C_Lmax = %.4f  C_Lmin = %.4f  St = %.4f  (周期のばらつき %.1e)\n",
                N, umax, r.cdmax, r.clmax, r.clmin, r.St, r.period_spread)
        push!(results, (; N, umax, r...))
    end
    return results
end
````

````
shedding_report (generic function with 1 method)
````

## 結果の読み方

60周期ぶん計算した値(CPU、倍精度。N = 40 はMetalの単精度で40周期)。

| N  | umax | C_Dmax | C_Lmax | St     |
|----|------|--------|--------|--------|
| 20 | 0.06 | 3.2741 | 0.9399 | 0.3015 |
| 20 | 0.03 | 3.2532 | 0.9290 | 0.3011 |
| 40 | 0.06 | 3.2815 | 1.0116 | 0.3018 |

- Strouhal 数は N = 20 でも 0.3015 で、FEATFLOW の 0.30188(2014 年のデータでは 0.3018)と 0.2% 以内で合う。
- 揚力係数の最大値は、FEATFLOW の 0.9859(2014 年のデータでは 0.9866)に対して N = 20 で約5%小さく、
  N = 40 で約3%大きい。N = 40 の超過は倍精度でも同じで(+2.2%)、流入速度を
  下げると小さくなる(umax = 0.03 で +0.7%)ので、単精度ではなく圧縮性の誤差による(`benchmark/README.md` の 2D-2 の節)。
  Schäfer & Turek (1996) の範囲 0.99〜1.01 には、どの値も入らない(N = 20 は下、N = 40 の 1.0116 は上限を
  0.0016 上回る)。高精度の値 0.9866 自体も範囲の外。
- 抗力係数の最大値は、FEATFLOW の計算例 3.2200 より約2%、2014 年のデータの 3.2274 より約1.4%(N = 20)〜
  1.7%(N = 40)大きい。Schäfer & Turek (1996) の範囲 3.22〜3.24 も、どちらも上に外れる。
  流入速度を半分にすると 3.274 → 3.253 に下がるので、定常の 2D-1 と同じく圧縮性の誤差が含まれるとみている。
- 揚力の最大と最小の大きさが違うのは、円柱が流路の中心からずれているため。
- N = 10(円柱の直径が10格子、緩和時間 τ ≈ 0.512)は、そのままでは BGK でも TRT でも
  `Regularized` 系でも発散する。円柱は関係がなく、開境界での流速と動粘性係数の比 |u|/ν が
  開境界の安定限界を超えているため(`14_open_boundary_stability.jl`)。開境界の近くで粘性を上げる層を
  `sponge` で置くと完走する。BGK なら流出の手前だけでよい
  (`shedding_setup(10; collision = ν -> BGK(ν = ν), sponge = (nx, N) -> sponge_layer(nx, 2N, 5))`)。
  既定の TRT(Λ = 3/16)では流入側にも層が要る。ただし N = 10 の値は演算子によって大きくばらつき
  (C_Dmax 3.10〜3.54、C_Lmax 0.66〜1.02、St 0.294〜0.306)、解像が足りていない。
  N = 20 に同じ流出の層を置いても、値は 3.2737、0.9404、0.3015 とほとんど変わらない。
- 流出は密度固定で、ベンチマークのdo-nothing条件とは厳密には違う。

他のスクリプトからここの関数だけを使うときは、`include` の前に `SHEDDING_REPORT = false` を
定義しておくと、下の集計(数分かかる)を省ける。

````julia
(@isdefined(SHEDDING_REPORT) && !SHEDDING_REPORT) || (shedding_results = shedding_report())
nothing   # 表示は上の出力だけにする
````

````
Schäfer-Turek 2D-2(FEATFLOW の計算例: C_Dmax 3.2200、C_Lmax 0.9859、St 0.30188)
N = 20  umax = 0.060  C_Dmax = 3.2741  C_Lmax = 0.9399  C_Lmin = -0.9719  St = 0.3015  (周期のばらつき 1.7e-04)
N = 20  umax = 0.030  C_Dmax = 3.2532  C_Lmax = 0.9290  C_Lmin = -0.9606  St = 0.3011  (周期のばらつき 2.7e-04)

````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

