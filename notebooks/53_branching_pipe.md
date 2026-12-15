# 53. 分岐管のチュートリアル: 斜めの枝からの脈動流入、枝ごとの流量、分岐部の力

docs のチュートリアル "A branching pipe"(`docs/src/tutorials/branching_pipe.md`)の数値と図を作る。
形状は `python/examples/branching_pipe.py`(build123d)で作った `test/data/branching_pipe`:

- 主管: 直径 20 mm、長さ 120 mm、x 方向。両端が出口(`outlet_left` x = 0、`outlet_right` x = 120)。
- 枝: 直径 14 mm、主管の上に 45° でつながる。枝は -x 側へ立ち上がり、枝を下る流れは +x へ向かう。
  端の斜めの円が入口(`inlet`)。
- 壁は3つの領域: `branch`(枝の側面)、`tee`(主管の x = 25〜65、分岐部)、`wall`(残り)。

入口は `VelocityOpening`(Poiseuille の分布を点の関数で)、出口は軸に垂直な面の `density_bc`。
静止から立ち上げ(1 - cos のランプ)、その後に 30 % の脈動を `set_openings!(sim; scale)` で与える。
枝ごとの流量は主管の左右の断面(x = 15、100 mm)の Σ ρ u_x、分岐部の力は `wall_force` を領域名で。

````julia
using LatticeBoltzmann
using Printf
using Metal

const DATA = joinpath(pkgdir(LatticeBoltzmann), "test", "data", "branching_pipe")
geom = read_geometry(DATA)
````

````
CADGeometry("branching_pipe", 802 triangles, interior = fluid, regions = [inlet::inlet, outlet_left::outlet, outlet_right::outlet, branch::wall, tee::wall, wall::wall])
````

## 設定

格子単位: 入口の平均速度 `U`、枝の直径 `Db = 14 / h` 節点、`Re = U Db / ν`。
時間は `h` に反比例させる(同じ物理時間を比べる): 基準の `h0 = 2` mm でランプ `Tr0`、周期 `P0`。

````julia
const AXIS = (-cos(π / 4), 0.0, sin(π / 4))   # 枝の軸、外向き
const FOOT = (50.0, 0.0, 0.0)                  # 枝の軸が主管の軸と交わる点 (mm)
const RB = 7.0                                 # 枝の半径 (mm)

function branching_setup(h; Re = 30, U = 0.04, T = Float32, backend = CPU())
    grid = Grid(geom; spacing = h)
    left = region_nodes(geom, grid, "outlet_left")
    right = region_nodes(geom, grid, "outlet_right")
    Db = 2RB / h
    ν = U * Db / Re
    function inflow(x)                          # Poiseuille の分布、平均 U、枝に沿って流体の中へ
        r = x .- FOOT
        s = r[1] * AXIS[1] + r[2] * AXIS[2] + r[3] * AXIS[3]
        w = 2U * max(1 - (sum(abs2, r) - s^2) / RB^2, 0.0)
        return (-w * AXIS[1], -w * AXIS[2], -w * AXIS[3])
    end
    sim = Simulation(D3Q19(), size(grid); collision = TRT(ν = ν), shape = geom, grid, T, backend,
                     openings = ("inlet" => VelocityOpening(inflow),),
                     density_bc = (I...) -> left[I...] || right[I...] ? 1.0 : nothing)
    return (; sim, grid, ν, U, Db, h)
end
````

````
branching_setup (generic function with 1 method)
````

断面 x = x0 の主管の質量流量 Σ ρ u_x(格子単位、節点1つが面積 1)。x = 15 mm の断面は上の方で枝も
切るので、主管の中(z < 10 mm)の節点だけを足す。

````julia
section(grid, x0) = round(Int, (x0 - grid.origin[1]) / grid.spacing + 1 / 2)
function flux_x(u, ρ, grid, i; zmax = 10.0)
    s = 0.0
    for k in axes(u, 3), j in axes(u, 2)
        grid.origin[3] + (k - 1 / 2) * grid.spacing < zmax || continue
        s += ρ[i, j, k] * u[i, j, k, 1]
    end
    return s
end
````

````
flux_x (generic function with 1 method)
````

## 走らせる

- `n` から `n + 1` へのステップの前に、時刻 `n + 1/2` の倍率を `set_openings!` で与える(開口は動く壁と
  同じく streaming の中で働く)。
- 倍率は `ramp(t) (1 + A sin(2π t / P))`。`ramp` は `Tr` ステップの間 `(1 - cos(π t / Tr)) / 2`、その後 1。
  (はじめは立ち上げの後に `1 + A sin(2π (t - Tr) / P)` をつないだが、つなぎ目で倍率の傾きが 0 から跳ぶ
  ので、流量と力の履歴に小さな圧力波の乱れが出た。立ち上げを脈動全体に掛けると滑らか。)
- `every` ステップごとに、左右の断面の流量と、3つの壁の領域の力を記録する。

````julia
function run_branching(h; Re = 30, U = 0.04, A = 0.3, h0 = 2.0, Tr0 = 1000, P0 = 2000, periods = 3,
                       every0 = 50, T = Float32, backend = CPU())
    c = branching_setup(h; Re, U, T, backend)
    (; sim, grid) = c
    r = h0 / h
    Tr, P, every = round(Int, Tr0 * r), round(Int, P0 * r), round(Int, every0 * r)
    nsteps = Tr + periods * P
    iL, iR = section(grid, 15.0), section(grid, 100.0)
    links = Dict(name => wall_links(sim, geom, grid, name) for name in ("tee", "branch", "wall"))
    scale(t) = (t < Tr ? (1 - cos(π * t / Tr)) / 2 : 1.0) * (1 + A * sin(2π * t / P))
    Qin = U * π * (RB / h)^2                     # 倍率 1 の流入の質量流量(ρ = 1)
    rows = NamedTuple[]
    for n in 0:nsteps-1
        set_openings!(sim; scale = scale(n + 0.5))
        step!(sim)
        t = n + 1
        if t % every == 0
            u, ρ = velocity(sim), density(sim)
            F = Dict(name => wall_force(sim, l) for (name, l) in links)
            push!(rows, (; t, s = scale(t), Qin = scale(t) * Qin,
                         QL = -flux_x(u, ρ, grid, iL), QR = flux_x(u, ρ, grid, iR),
                         Ftee = F["tee"], Fbranch = F["branch"], Fwall = F["wall"],
                         umax = maximum(sqrt.(sum(abs2, u; dims = 4))),
                         finite = all(isfinite, u)))
        end
    end
    return (; c..., Tr, P, nsteps, Qin, rows, links)
end
````

````
run_branching (generic function with 1 method)
````

## 最後の1周期の解析

最後の1周期(40 点)で、平均と、流入の脈動 `sin(2π t / P)` に対する1次のフーリエ成分(振幅と
位相、進みを正)をとる。流量は平均の流入 `Qin` で、力は `ρ U² A_in`(`A_in = π (Rb/h)²`、入口の面積)で
割った係数にする。

````julia
function fourier(t, y, P)
    φ = @. 2π * t / P
    a = 2 * sum(y .* sin.(φ)) / length(y)
    b = 2 * sum(y .* cos.(φ)) / length(y)
    return (; mean = sum(y) / length(y), amp = hypot(a, b), phase = rad2deg(atan(b, a)))
end

function summary(r)
    last = filter(row -> row.t > r.nsteps - r.P, r.rows)
    t = [row.t for row in last]
    Fref = r.U^2 * π * (RB / r.h)^2
    q(f) = fourier(t, [f(row) for row in last] ./ r.Qin, r.P)
    c(f) = fourier(t, [f(row) for row in last] ./ Fref, r.P)
    return (; h = r.h, grid = size(r.grid), Db = r.Db, τ = 3r.ν + 1 / 2, nsteps = r.nsteps,
            umax = maximum(row.umax for row in r.rows), finite = all(row.finite for row in r.rows),
            QL = q(row -> row.QL), QR = q(row -> row.QR), Qsum = q(row -> row.QL + row.QR),
            tee_x = c(row -> row.Ftee[1]), tee_z = c(row -> row.Ftee[3]),
            branch_x = c(row -> row.Fbranch[1]), branch_z = c(row -> row.Fbranch[3]),
            total_x = c(row -> row.Ftee[1] + row.Fbranch[1] + row.Fwall[1]),
            total_z = c(row -> row.Ftee[3] + row.Fbranch[3] + row.Fwall[3]))
end

function print_summary(s)
    @printf("h = %.2f mm  grid %s  Db = %.0f nodes  τ = %.4f  %d steps  max|u| = %.3f  finite = %s\n",
            s.h, s.grid, s.Db, s.τ, s.nsteps, s.umax, s.finite)
    for k in (:QL, :QR, :Qsum)
        v = getfield(s, k)
        @printf("  %-8s mean %.4f  amplitude %.4f  phase %+6.1f°\n", k, v.mean, v.amp, v.phase)
    end
    for k in (:tee_x, :tee_z, :branch_x, :branch_z, :total_x, :total_z)
        v = getfield(s, k)
        @printf("  C %-9s mean %+.4f  amplitude %.4f  phase %+6.1f°\n", k, v.mean, v.amp, v.phase)
    end
end
````

````
print_summary (generic function with 1 method)
````

## docs の @example と同じ計算(h = 2 mm、CPU、Float32)

docs のビルドで実行するのはこれだけ。時間を測る(このセッションのスレッド数で)。

````julia
println("threads: ", Threads.nthreads())
t2 = @elapsed r2 = run_branching(2.0)
@printf("h = 2 mm: %.1f s\n", t2)
s2 = summary(r2)
print_summary(s2)
````

````
threads: 4
h = 2 mm: 4.6 s
h = 2.00 mm  grid (62, 12, 28)  Db = 7 nodes  τ = 0.5280  7000 steps  max|u| = 0.108  finite = true
  QL       mean 0.4697  amplitude 0.1794  phase  +18.7°
  QR       mean 0.5174  amplitude 0.1543  phase  -26.4°
  Qsum     mean 0.9871  amplitude 0.3083  phase   -2.1°
  C tee_x     mean -0.0550  amplitude 0.1055  phase -171.1°
  C tee_z     mean -1.5808  amplitude 0.7767  phase -168.9°
  C branch_x  mean +2.1585  amplitude 0.7142  phase  +21.1°
  C branch_z  mean -1.2629  amplitude 0.3491  phase +157.2°
  C total_x   mean +2.7517  amplitude 0.7803  phase   +6.2°
  C total_z   mean -2.7811  amplitude 1.0599  phase -177.4°

````

同じ計算を Float64 で(丸め誤差の目安)

````julia
s2d = summary(run_branching(2.0; T = Float64))
print_summary(s2d)
````

````
h = 2.00 mm  grid (62, 12, 28)  Db = 7 nodes  τ = 0.5280  7000 steps  max|u| = 0.108  finite = true
  QL       mean 0.4697  amplitude 0.1794  phase  +18.7°
  QR       mean 0.5174  amplitude 0.1543  phase  -26.4°
  Qsum     mean 0.9871  amplitude 0.3083  phase   -2.1°
  C tee_x     mean -0.0550  amplitude 0.1055  phase -171.1°
  C tee_z     mean -1.5808  amplitude 0.7767  phase -168.9°
  C branch_x  mean +2.1585  amplitude 0.7142  phase  +21.1°
  C branch_z  mean -1.2629  amplitude 0.3491  phase +157.2°
  C total_x   mean +2.7517  amplitude 0.7803  phase   +6.2°
  C total_z   mean -2.7811  amplitude 1.0599  phase -177.4°

````

## 細かい格子

`Re`、`U`、物理時間を固定して `h` を半分ずつにする(`ν = U Db / Re ∝ Db ∝ 1/h` で、`τ` は 1/2 から離れる)。
h = 1 mm は CPU、h = 0.5 mm は Metal(あれば)。

````julia
t1 = @elapsed r1 = run_branching(1.0)
@printf("h = 1 mm: %.1f s\n", t1)
s1 = summary(r1)
print_summary(s1)

gpu = Metal.functional() ? MetalBackend() : CPU()
t05 = @elapsed r05 = run_branching(0.5; backend = gpu)
@printf("h = 0.5 mm (%s): %.1f s\n", gpu, t05)
s05 = summary(r05)
print_summary(s05)
````

````
h = 1 mm: 16.6 s
h = 1.00 mm  grid (122, 22, 53)  Db = 14 nodes  τ = 0.5560  14000 steps  max|u| = 0.103  finite = true
  QL       mean 0.4609  amplitude 0.1729  phase  +19.7°
  QR       mean 0.5247  amplitude 0.1549  phase  -25.5°
  Qsum     mean 0.9856  amplitude 0.3027  phase   -1.6°
  C tee_x     mean -0.0510  amplitude 0.0999  phase -169.1°
  C tee_z     mean -1.5912  amplitude 0.7674  phase -167.1°
  C branch_x  mean +2.2037  amplitude 0.7288  phase  +19.8°
  C branch_z  mean -1.3159  amplitude 0.3940  phase +157.7°
  C total_x   mean +2.8056  amplitude 0.8010  phase   +5.4°
  C total_z   mean -2.8460  amplitude 1.0886  phase -177.0°
h = 0.5 mm (MetalBackend()): 86.8 s
h = 0.50 mm  grid (242, 42, 103)  Db = 28 nodes  τ = 0.6120  28000 steps  max|u| = 0.103  finite = true
  QL       mean 0.4593  amplitude 0.1730  phase  +20.2°
  QR       mean 0.5380  amplitude 0.1593  phase  -25.3°
  Qsum     mean 0.9973  amplitude 0.3065  phase   -1.6°
  C tee_x     mean -0.0551  amplitude 0.1053  phase -167.9°
  C tee_z     mean -1.6231  amplitude 0.7841  phase -167.3°
  C branch_x  mean +2.2902  amplitude 0.7609  phase  +19.6°
  C branch_z  mean -1.4087  amplitude 0.4228  phase +160.8°
  C total_x   mean +2.9171  amplitude 0.8377  phase   +5.2°
  C total_z   mean -2.9679  amplitude 1.1392  phase -176.6°

````

h = 1 → 0.5 で力の係数が数 % 動く。格子と一緒に `τ` も変わる(0.556 → 0.612)ので、`τ` や Mach 数の
せいでないかを見る: h = 1 mm で `U` を半分(`ν` も半分で `τ = 0.528`、時間は倍)にする。

````julia
sA = summary(run_branching(1.0; U = 0.02, Tr0 = 2000, P0 = 4000, every0 = 100))
print_summary(sA)
````

````
h = 1.00 mm  grid (122, 22, 53)  Db = 14 nodes  τ = 0.5280  28000 steps  max|u| = 0.052  finite = true
  QL       mean 0.4604  amplitude 0.1706  phase  +21.1°
  QR       mean 0.5254  amplitude 0.1520  phase  -24.8°
  Qsum     mean 0.9858  amplitude 0.2973  phase   -0.4°
  C tee_x     mean -0.0513  amplitude 0.0992  phase -167.7°
  C tee_z     mean -1.5921  amplitude 0.7582  phase -166.4°
  C branch_x  mean +2.2006  amplitude 0.7189  phase  +20.4°
  C branch_z  mean -1.3142  amplitude 0.3936  phase +158.0°
  C total_x   mean +2.8039  amplitude 0.7902  phase   +5.8°
  C total_z   mean -2.8450  amplitude 1.0782  phase -176.5°

````

## 表(docs に載せる)

````julia
function table(ss)
    println("| `h` (mm) | grid | nodes across the branch | ``\\tau`` | left / right / sum, mean | left / right, amplitude | left / right, phase | ``C_z`` tee, mean ± amplitude | ``C_x`` branch, mean ± amplitude |")
    println("|---|---|---|---|---|---|---|---|---|")
    for s in ss
        @printf("| %g | %s | %.0f | %.3f | %.3f / %.3f / %.3f | %.3f / %.3f | %+.0f° / %+.0f° | %.3f ± %.3f | %.3f ± %.3f |\n",
                s.h, join(s.grid, " × "), s.Db, s.τ, s.QL.mean, s.QR.mean, s.Qsum.mean, s.QL.amp, s.QR.amp,
                s.QL.phase, s.QR.phase, s.tee_z.mean, s.tee_z.amp, s.branch_x.mean, s.branch_x.amp)
    end
end
table((s2, s1, s05))
````

````
| `h` (mm) | grid | nodes across the branch | ``\tau`` | left / right / sum, mean | left / right, amplitude | left / right, phase | ``C_z`` tee, mean ± amplitude | ``C_x`` branch, mean ± amplitude |
|---|---|---|---|---|---|---|---|---|
| 2 | 62 × 12 × 28 | 7 | 0.528 | 0.470 / 0.517 / 0.987 | 0.179 / 0.154 | +19° / -26° | -1.581 ± 0.777 | 2.158 ± 0.714 |
| 1 | 122 × 22 × 53 | 14 | 0.556 | 0.461 / 0.525 / 0.986 | 0.173 / 0.155 | +20° / -26° | -1.591 ± 0.767 | 2.204 ± 0.729 |
| 0.5 | 242 × 42 × 103 | 28 | 0.612 | 0.459 / 0.538 / 0.997 | 0.173 / 0.159 | +20° / -25° | -1.623 ± 0.784 | 2.290 ± 0.761 |

````

## 図(h = 1 mm の履歴)

docs の環境には Plots も CairoMakie も無いので、scripts/31_tutorial_figures.jl と同じ自前の SVG の
折れ線を使う(関数はそこからの写し)。

````julia
function nice_ticks(lo, hi; n = 5)
    raw = (hi - lo) / n
    p = 10.0^floor(log10(raw))
    step = p * (raw / p < 1.5 ? 1 : raw / p < 3 ? 2 : raw / p < 7 ? 5 : 10)
    return collect(ceil(lo / step - 1e-9) * step:step:hi + 1e-9 * step)
end

fmt(v) = abs(v) < 1e-12 ? "0" : @sprintf("%g", round(v; sigdigits = 4))

function line_svg(path, panels; xlabel, xlim, width = 640, panel_height = 190)
    ml, mr, mt, gap, mb = 70, 20, 14, 26, 46
    np = length(panels)
    H = mt + np * panel_height + (np - 1) * gap + mb
    X(x) = ml + (x - xlim[1]) / (xlim[2] - xlim[1]) * (width - ml - mr)
    xt = [(v, fmt(v)) for v in nice_ticks(xlim...)]
    open(path, "w") do io
        println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$width" height="$H" """,
                """viewBox="0 0 $width $H" font-family="sans-serif" font-size="12">""")
        println(io, """<rect width="100%" height="100%" fill="#fff"/>""")
        for (p, panel) in enumerate(panels)
            top = mt + (p - 1) * (panel_height + gap)
            bottom = top + panel_height
            ylim = panel.ylim
            Y(y) = bottom - (y - ylim[1]) / (ylim[2] - ylim[1]) * panel_height
            for (v, s) in [(v, fmt(v)) for v in nice_ticks(ylim...)]
                y = Y(v)
                println(io, @sprintf("""<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" stroke="#e3e3e3"/>""",
                                     ml, width - mr, y, y))
                println(io, @sprintf("""<text x="%d" y="%.1f" text-anchor="end">%s</text>""",
                                     ml - 6, y + 4, s))
            end
            for (v, s) in xt
                x = X(v)
                println(io, @sprintf("""<line x1="%.1f" x2="%.1f" y1="%d" y2="%d" stroke="#e3e3e3"/>""",
                                     x, x, top, bottom))
                p == np && println(io, @sprintf("""<text x="%.1f" y="%d" text-anchor="middle">%s</text>""",
                                                x, bottom + 16, s))
            end
            println(io, """<rect x="$ml" y="$top" width="$(width - ml - mr)" height="$panel_height" """,
                    """fill="none" stroke="#000"/>""")
            println(io, @sprintf("""<text transform="translate(%d %.1f) rotate(-90)" text-anchor="middle">%s</text>""",
                                 16, (top + bottom) / 2, panel.ylabel))
            for (k, s) in enumerate(panel.series)
                pts = join((@sprintf("%.1f,%.1f", X(x), Y(y)) for (x, y) in zip(s.x, s.y)), " ")
                dash = get(s, :dash, false) ? """ stroke-dasharray="6 4\"""" : ""
                println(io, """<polyline fill="none" stroke="$(s.colour)" stroke-width="1.6"$dash points="$pts"/>""")
                ly = top + 16 + 16 * (k - 1)
                println(io, """<line x1="$(ml + 10)" x2="$(ml + 34)" y1="$ly" y2="$ly" stroke="$(s.colour)" stroke-width="2"$dash/>""")
                println(io, """<text x="$(ml + 40)" y="$(ly + 4)" stroke="#fff" stroke-width="3" paint-order="stroke">$(s.label)</text>""")
            end
        end
        println(io, @sprintf("""<text x="%.1f" y="%d" text-anchor="middle">%s</text>""",
                             (ml + width - mr) / 2, H - 8, xlabel))
        println(io, "</svg>")
    end
    return path
end

function history_figure(r, path)
    t = [row.t / r.P for row in r.rows]
    Fref = r.U^2 * π * (RB / r.h)^2
    col(f) = [f(row) for row in r.rows]
    line_svg(path,
             [(; series = [(; x = t, y = col(row -> row.Qin) ./ r.Qin, colour = "#555555", label = "inflow (prescribed)", dash = true),
                           (; x = t, y = col(row -> row.QL) ./ r.Qin, colour = "#1f5fa8", label = "left leg"),
                           (; x = t, y = col(row -> row.QR) ./ r.Qin, colour = "#c2541b", label = "right leg")],
                ylabel = "flow rate / mean inflow", ylim = (0.0, 1.6)),
              (; series = [(; x = t, y = col(row -> row.Ftee[3]) ./ Fref, colour = "#1f5fa8", label = "tee, z"),
                           (; x = t, y = col(row -> row.Fbranch[1]) ./ Fref, colour = "#c2541b", label = "branch, x"),
                           (; x = t, y = col(row -> row.Fbranch[3]) ./ Fref, colour = "#2a8a4a", label = "branch, z")],
                ylabel = "force / (ρ U² A_in)", ylim = (-3.0, 5.0))];
             xlabel = "time t / P (P: period of the pulsation)", xlim = (0, r.nsteps / r.P), panel_height = 170)
end

history_figure(r1, joinpath(pkgdir(LatticeBoltzmann), "docs", "src", "assets", "tutorials", "branching_pipe_history.svg"))
````

## 他のツールの STL からでも同じ形になるか(`lbm_export.py import`)

チュートリアルでは、build123d を使わない人のために `lbm_export.py import` も紹介する。fixture の領域ごとの
STL を、Gmsh や snappyHexMesh 向けのツールが書くような multi-solid ASCII STL(solid 名 = 領域名、座標は
7 桁)に書き直し、`import` で `geom.json` を作り直して、同じ格子で solid の節点が一致するかを見る。
`uv` が無い環境では飛ばす。

````julia
function write_multisolid_ascii(path, dir)
    names = [r.name for r in geom.regions]
    open(path, "w") do io
        for name in names
            data = read(joinpath(dir, name * ".stl"))
            n = reinterpret(UInt32, data[81:84])[1]
            println(io, "solid ", name)
            for k in 0:n-1
                v = reinterpret(Float32, data[85+50k:85+50k+47])
                @printf(io, "  facet normal %.7g %.7g %.7g\n    outer loop\n", v[1], v[2], v[3])
                for m in 0:2
                    @printf(io, "      vertex %.7g %.7g %.7g\n", v[4+3m], v[5+3m], v[6+3m])
                end
                println(io, "    endloop\n  endfacet")
            end
            println(io, "endsolid ", name)
        end
    end
    return path
end

if Sys.which("uv") !== nothing
    tmp = mktempdir()
    stl = write_multisolid_ascii(joinpath(tmp, "branching_pipe.stl"), DATA)
    exporter = joinpath(pkgdir(LatticeBoltzmann), "python", "lbm_export.py")
    out = read(`uv run --quiet $exporter import $stl -o $(joinpath(tmp, "imported")) --unit mm
                --kind inlet=inlet --kind outlet_left=outlet --kind outlet_right=outlet`, String)
    print(replace(out, tmp => "<tmp>"))
    gi = read_geometry(joinpath(tmp, "imported"))
    for h in (2.0, 1.0)
        println("h = $h: same solid nodes as the fixture: ",
                solid_mask(gi, Grid(gi; spacing = h)) == solid_mask(geom, Grid(geom; spacing = h)))
    end
end
````

````
<tmp>/imported/geom.json: 802 triangles, unit mm
  inlet        inlet      1 faces,      61 triangles, area 153.683
  outlet_left  outlet     1 faces,      61 triangles, area 313.639
  outlet_right outlet     1 faces,      61 triangles, area 313.639
  branch       wall       1 faces,     151 triangles, area 1661.69
  tee          wall       1 faces,     216 triangles, area 2278.27
  wall         wall       1 faces,     252 triangles, area 5024.47
  welded 0 vertices (tolerance 0.000132, largest move 1.89e-06), split 0 triangles at T-junctions
h = 2.0: same solid nodes as the fixture: true
h = 1.0: same solid nodes as the fixture: true

````

## 記録: 初回のコンパイル(TTFX)、docs の Troubleshooting のページ用

新しいセッション(`julia_restart` の直後、Apple M2、Julia 1.12.5、4 スレッド)で1回だけ測った値。
新しいセッションでしか測れないので、このノートの実行には含めていない。

| 操作 | 時間 |
|---|---|
| `using LatticeBoltzmann` | 0.69 s |
| 最初の `Simulation(D2Q9(), (64, 64); collision = TRT(ν = 0.1))` | 1.12 s |
| 最初の `step!(sim, 10)` | 0.96 s |
| 2回目の `step!(sim, 10)` | 0.3 ms |
| 続けて `Simulation(D3Q19(), …; collision = TRT, shape = 分岐管, grid)`(h = 2 mm) | 1.26 s |
| その最初の `step!(sim, 10)` / 2回目 | 1.14 s / 1.4 ms |
| `using Metal` | 1.21 s |
| Metal の `Simulation(D2Q9(), (64, 64))` / 最初の `step!(sim, 10)` + `velocity` / 2回目 | 0.35 s / 4.96 s / 0.8 ms |

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

