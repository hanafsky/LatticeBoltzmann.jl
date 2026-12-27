# # 細い孔で、TRT の Λ による透過率の誤差を測る(issue #229 の続き)
#
# CT 画像の岩石では、1ボクセル1格子でも Λ = 0.01 なら、ボクセルを分割した極限に近い透過率が出た。偶然の打ち消し合いかを、
# 小さい形で確かめる。壁は halfway bounce-back、遅い流れ、D3Q19、倍精度。
# 1. まっすぐな四角い管(幅 n 格子)。厳密解 `k = 0.0351443 n²`(管の断面あたり)がある
# 2. 階段状の斜めの管(xy 面で 45°)、3. 広い部屋と細い首が交互に続く管。基準は分割した計算の外挿
using LatticeBoltzmann, Printf

const ΛS = (0.001, 0.01, 1 / 12, 3 / 16, 1 / 4, 1.0)

function permeability(solid; Λ, ν = 1 / 6, g = 1e-7, check = 200, tol = 1e-7, maxsteps = 200_000)
    sim = Simulation(D3Q19(), size(solid); collision = TRT(; ν, Λ), solid, force = (g, 0, 0))
    U = 0.0
    while sim.nsteps < maxsteps
        step!(sim, check)
        new = sum(view(velocity(sim), :, :, :, 1)) / length(solid)
        isfinite(new) || return NaN
        abs(new - U) < tol * abs(new) && return ν * new / g
        U = new
    end
    @warn "not converged" Λ size(solid)
    return ν * U / g
end

## 平均流速の係数(級数解)
duct_factor() = 1 / 12 * (1 - 192 / π^5 * sum(tanh(i * π / 2) / i^5 for i in 1:2:99))

function duct(n)
    s = trues(4, n + 2, n + 2) |> Array
    s[:, 2:end-1, 2:end-1] .= false
    return s
end

## 45° の階段: 固体の中を、y 方向に幅 w、z 方向に高さ w の溝が (1, 1, 0) の向きへ進む
function diagonal(w; period = 2w + 2)
    s = trues(period, period, w + 1) |> Array
    for i in 1:period, j in 1:period, k in 1:w
        s[i, j, k] = mod(j - i, period) >= w
    end
    return s
end

## 幅 a の部屋(長さ a)と、幅 b の首(長さ b)が交互に続く
function throats(a, b)
    s = trues(a + b, a + 2, a + 2) |> Array
    s[1:a, 2:a+1, 2:a+1] .= false
    o = (a - b) ÷ 2
    s[a+1:a+b, 2+o:1+o+b, 2+o:1+o+b] .= false
    return s
end

split_voxels(s, m) = repeat(s; inner = (m, m, m))

row(label, errors) = (println(rpad(label, 26), join((@sprintf("%9.1f", 100e) for e in errors))); flush(stdout))

function straight(ns = (1, 2, 3, 4, 6, 8))
    println("straight duct: error of k [%] against the exact solution")
    println(rpad("Λ", 26), join((@sprintf("%9.3f", Λ) for Λ in ΛS)))
    for n in ns
        exact = duct_factor() * n^2 * n^2 / (n + 2)^2
        row("width $n", [permeability(duct(n); Λ) / exact - 1 for Λ in ΛS])
    end
    exact = duct_factor() * 2^4 / 4^2
    row("width 2, ν = 0.02", [permeability(duct(2); Λ, ν = 0.02) / exact - 1 for Λ in ΛS])
end

function staircase(; fine = (4, 6))
    shapes = ["diagonal, width $w" => diagonal(w) for w in (2, 3)]   # 幅 1 は、孔が辺だけでつながり面でつながらないので使わない
    append!(shapes, ["rooms $a, necks $b" => throats(a, b) for (a, b) in ((3, 1), (4, 2), (6, 2))])
    println("\nother shapes: error of k [%] against the extrapolation of the split voxels (Λ = 3/16; last column: same from Λ = 0.01)")
    for (name, s) in shapes
        limit(Λ) = begin
            k1, k2 = (permeability(split_voxels(s, m); Λ) / m^2 for m in fine)
            (fine[2] * k2 - fine[1] * k1) / (fine[2] - fine[1])
        end
        k = limit(3 / 16)
        for m in (1, 2, 3)
            errors = [permeability(split_voxels(s, m); Λ) / m^2 / k - 1 for Λ in ΛS]
            row("$name, m = $m", m == 1 ? [errors; limit(0.01) / k - 1] : errors)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    straight()
    staircase()
end

# ## 結果(2026-12-27、Apple M2、CPU、倍精度)。透過率の誤差 [%]
#
# まっすぐな四角い管(厳密解との差)。ν = 1/6 と 0.02 で、幅 2 の値は同じ:
#
# | 幅 | Λ = 0.001 | 0.01 | 1/12 | 3/16 | 1/4 | 1 |
# |---|---|---|---|---|---|---|
# | 1 | -99.5 | -95.3 | -60.5 | -11.1 | 18.6 | 374.2 |
# | 2 | -11.0 | -9.9 | -1.2 | 11.1 | 18.6 | 107.5 |
# | 3 | -6.2 | -5.5 | 0.2 | 7.5 | 11.5 | 54.9 |
# | 4 | -3.6 | -3.2 | 0.3 | 4.9 | 7.4 | 34.4 |
# | 8 | -0.9 | -0.8 | 0.1 | 1.4 | 2.2 | 10.6 |
#
# 角のある形(m = 4 と 6 の分割から1次で外挿した値との差。基準は、Λ = 3/16 と 0.01 のどちらから外挿するかで 3〜17 % 変わる):
#
# | 形 | Λ = 0.01、m = 1 | m = 2 | m = 3 | Λ = 3/16、m = 1 | m = 2 | m = 3 |
# |---|---|---|---|---|---|---|
# | 斜め、幅 2 | -63 | -26 | 3 | 158 | 84 | 54 |
# | 斜め、幅 3 | -45 | -2 | 8 | 87 | 48 | 32 |
# | 部屋 3、首 1 | -21 | -22 | 0 | 349 | 93 | 53 |
# | 部屋 4、首 2 | -29 | -4 | 1 | 75 | 29 | 18 |
# | 部屋 6、首 2 | -27 | -4 | 1 | 82 | 30 | 19 |
#
# - Λ = 0.01 は、幅 1〜3 格子の孔では透過率を低く出す(幅 1 はほとんど流れない)。Λ = 3/16 は角のある形で大きく高く出す。
# - したがって、岩石で Λ = 0.01、分割なしの値が極限に近かったのは、この設定が正確だからではなく、誤差の打ち消し合いか、
#   流れの多くが太い孔を通るためと考えられる(どちらかは確かめていない)。
# - 3 分割すると、Λ = 0.01 の誤差は試した形で 8 % 以内で、Λ = 3/16 よりずっと小さい。2 分割では狭い形でまだ 22〜26 % 低い。
