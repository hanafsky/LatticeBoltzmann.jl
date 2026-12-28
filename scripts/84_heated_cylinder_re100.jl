# # 加熱された円柱 Re = 100: 渦が出る流れの時間平均の Nusselt 数(issue #191)
#
# `scripts/67_heated_cylinder.jl` の組み立てを使い、流れと温度の壁をどちらも真の円の位置に置く(`shape`)。
# Pr = 0.7、温度一定の円柱。渦の放出が周期的になってから、揚力の周期の整数倍で平均する。
#
# 参照値(温度一定、Pr ≈ 0.7): Baranyi (2003) 5.132、arXiv:2501.00143 5.13、arXiv:2403.02293 5.02
# (St 0.172、C_D 1.317)、Churchill–Bernstein の式 5.156、Hilpert の式 5.185。目安は 5.0–5.2。
#
# 対称な流れからは渦がなかなか出ないので、立ち上げの前半だけ入口の速度に 5 % の横成分を加える。
#
# 実行: `julia --project=scripts scripts/84_heated_cylinder_re100.jl D k [U]`
# (`k = 1` は閉塞率 5 %、`k = 2` は領域を縦横 2 倍にした 2.5 %)

let source = read(joinpath(@__DIR__, "67_heated_cylinder.jl"), String)
    include_string(Main, first(split(source, "# ## 1. 階段の周の長さ")), "67_heated_cylinder.jl")
end

# 揚力が平均を下から上に横切る時刻(標本の番号、線形補間)。圧力波の揺れで数えすぎないよう、
# 振幅の 3 割を下回ってから次の交差を数える
function upcrossings(x)
    m = sum(x) / length(x)
    a = (maximum(x) - minimum(x)) / 2
    out, armed = Float64[], false
    for i in 2:length(x)
        x[i] - m < -0.3a && (armed = true)
        if armed && x[i-1] < m <= x[i]
            push!(out, i - 1 + (m - x[i-1]) / (x[i] - x[i-1]))
            armed = false
        end
    end
    return out
end

# 標本の区間 `[a, b]`(実数の番号)での台形則の平均
function mean_between(x, a, b)
    at(s) = (i = clamp(floor(Int, s), 1, length(x) - 1); x[i] + (s - i) * (x[i+1] - x[i]))
    s = [a; (floor(Int, a)+1):(ceil(Int, b)-1); b]
    return sum((s[i+1] - s[i]) * (at(s[i]) + at(s[i+1])) / 2 for i in 1:length(s)-1) / (b - a)
end

function run_shedding(D, k; Re = 100, U = 0.05, ramp = 60k, settle = 100k, measure = 80k, kw...)
    c = heated_cylinder(D, Re; U, up = 10k, down = 20k, height = 20k, thermal_walls = true, kw...)
    tf, flow = c.tf, c.tf.flow
    Tr = round(Int, ramp * D / U)
    sample = max(1, round(Int, D / (10U)))
    t = @elapsed begin
        set_velocity_bc!(flow, (i, j) -> i == 1 ? (U, 0.05U) : nothing; scale = 0)
        for n in 1:Tr
            n == Tr ÷ 2 && set_velocity_bc!(flow, (i, j) -> i == 1 ? (U, 0.0) : nothing; scale = 0.5)
            set_velocity_bc!(flow; scale = (1 - cos(π * n / Tr)) / 2)
            step!(tf)
        end
        set_velocity_bc!(flow; scale = 1)
        step!(tf, round(Int, settle * D / U))
        Nu, CD, CL, Qin, Qout = (Float64[] for _ in 1:5)
        for _ in 1:round(Int, measure * D / U / sample)
            step!(tf, sample)
            F = wall_force(flow, c.cyl)
            push!(Nu, nusselt(tf, c.cyl; L = D, ΔT = 1, area = π * D))
            push!(CD, 2F[1] / (U^2 * D))
            push!(CL, 2F[2] / (U^2 * D))
            push!(Qin, heat_flux(tf, c.inlet))
            push!(Qout, heat_flux(tf, c.outlet))
        end
    end
    x = upcrossings(CL)
    length(x) >= 5 || error("only $(length(x)) periods of lift found")
    mid = x[(length(x)+1)÷2]
    avg(y) = mean_between(y, x[1], x[end])
    r = (; Nu = avg(Nu), CD = avg(CD), St = (length(x) - 1) / (x[end] - x[1]) * D / (sample * U),
         CL = (maximum(CL) - minimum(CL)) / 2, periods = length(x) - 1,
         halves = mean_between(Nu, mid, x[end]) / mean_between(Nu, x[1], mid) - 1,
         balance = _balance(c, avg(Nu), avg(CD), avg(Qin), avg(Qout)), swing = extrema(Nu),
         steps = tf.nsteps, seconds = t)
    @printf("D %2d  閉塞 %.1f%%  U %.3f  Nu %.4f (%.3f–%.3f、前半と後半の差 %+.1e)  C_D %.4f  C_L' %.3f  St %.4f  %d 周期  収支 %+.1e  %d steps  %.0f s\n",
            D, 5 / k, U, r.Nu, r.swing..., r.halves, r.CD, r.CL, r.St, r.periods, r.balance, r.steps, r.seconds)
    flush(stdout)
    return r
end

if abspath(PROGRAM_FILE) == @__FILE__
    D, k = parse.(Int, ARGS[1:2])
    U = length(ARGS) > 2 ? parse(Float64, ARGS[3]) : 0.05
    Base.invokelatest(run_shedding, D, k; U, GPU...)
end

# ## 結果(2026-12-28、Apple M2、Metal の `Float32`。時間は 2 本同時に走らせたもの)
#
# ```
# D 10  閉塞 5.0%  U 0.050  Nu 5.0168 (5.004–5.031、前半と後半の差 -2.8e-04)  C_D 1.4335  C_L' 0.313  St 0.1677  12 周期  収支 +1.2e-04  48000 steps  48 s
# D 16  閉塞 5.0%  U 0.050  Nu 5.1446 (5.133–5.156、前半と後半の差 -2.7e-04)  C_D 1.3990  C_L' 0.330  St 0.1691  12 周期  収支 +3.0e-04  76800 steps  173 s
# D 20  閉塞 5.0%  U 0.050  Nu 5.1706 (5.159–5.182、前半と後半の差 -2.6e-04)  C_D 1.4065  C_L' 0.347  St 0.1693  12 周期  収支 +2.8e-04  96000 steps  188 s
# D 20  閉塞 5.0%  U 0.025  Nu 5.1657 (5.165–5.166、前半と後半の差 +2.8e-07)  C_D 1.4027  C_L' 0.342  St 0.1691  12 周期  収支 -8.3e-05  192000 steps  445 s
# D 40  閉塞 5.0%  U 0.050  Nu 5.1730 (5.161–5.185、前半と後半の差 -1.5e-04)  C_D 1.3934  C_L' 0.344  St 0.1699  13 周期  収支 -2.8e-04  192000 steps  821 s
# D 10  閉塞 2.5%  U 0.050  Nu 4.9868 (4.977–4.996、前半と後半の差 -1.1e-04)  C_D 1.3936  C_L' 0.304  St 0.1645  25 周期  収支 -1.6e-04  96000 steps  235 s
# D 20  閉塞 2.5%  U 0.050  Nu 5.1324 (5.125–5.140、前半と後半の差 -1.4e-04)  C_D 1.3664  C_L' 0.335  St 0.1658  26 周期  収支 -2.6e-04  192000 steps  997 s
# ```
#
# - 閉塞率 5 % では D = 20 と 40 の Nu の差は 0.05 %(2.5 % では D = 40 を計算していない)。D = 10 は 3 % 低く、粗すぎる。
# - 閉塞率 2.5 % では Nu が 0.6–0.7 %、C_D が 3 %、St が 2 % 下がる。D = 20 の Nu 5.132 は文献の中心 5.13 に合う。
#   C_D 1.366 は、読んだ計算の値(1.32–1.35)よりまだ 1–4 % 高い。
# - U = 0.025 では Nu の差は −0.1 %。測定区間全体での Nu の最小と最大は 5.159–5.182 から 5.165–5.166 に縮む。
#   U = 0.05 での揺れには圧力波が効いていると見られるが、ν と κ も半分になるので、原因は切り分けていない。
# - 渦の放出が周期的になったことは、決まった時間だけ待ち、平均の前半と後半の差(3e-4 以下)で確かめただけ。
