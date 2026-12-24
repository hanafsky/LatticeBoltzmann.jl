# # 圧力波を反射しない流出境界の試作 (issue #220)
#
# 流入(速度指定)と流出(密度指定)は圧力波を反射し、波が箱の中を往復する。ここでは流出の密度を毎ステップ
# 外から与え直して(`set_density_bc!`)、波を吸収する条件を試す。
#
# 流出の節点で、内向き法線の運動量を m、密度の偏差を δρ とする。質量の関係式は δρ - m = S で、S は内側から来る分布だけで
# 決まる。外から波が入らない条件は δρ - δρ₀ = -(m - m̄)/c なので、連立すると
#
#     δρ = (c δρ₀ + S + m̄) / (1 + c),   c = c_s - m̄
#
# c_s ではなく c = c_s + U(流出の流速 U = -m̄)なのは、平均流に乗った波の運動量が m' = -(c_s + U) δρ' だから。
# m̄ は m のゆっくりした時間平均(時定数 `N` ステップ)。定常なら m = m̄ で δρ = δρ₀ となり、定常解は変わらない。
# S は次のステップで流れ込む分布から前もって計算する。1 ステップ前の値を使うと、密度境界にある固有値 -1 付近のモードを
# 増幅して発散した。
#
# - `:node`: 節点ごとに適用する(LODI に近い)。
# - `:package`: `:node` をパッケージに入れたもの(`AbsorbingOutflow`)。
# - `:mean`: S と m̄ を出口の断面で平均する。非圧縮の渦は断面の流量を変えないので、平面波だけに効く。
#
# ## 結論
#
# - 平面パルスの反射率は 92 % から 0.1〜3 % に下がった(時定数 k = N/(L/c_s) = 1〜30。k = 3 で 0.9 %)。
# - 円柱(#115 の箱、Re = 100、U = 0.05)の抗力の揺れ幅は、D = 16 で 0.25 → 0.026、D = 32 で 0.13 → 0.024(基準値 0.0235)。
#   平均の抗力、揚力の振幅、St はほとんど変わらない。
# - 節点ごと(`:node`)の方が断面平均(`:mean`、D = 16 で 0.052)より良い。節点の中で閉じるので、こちらを `AbsorbingOutflow` にした。
# - k = 1〜10 では結果がほとんど変わらない。k = 30 では t = 100 D/U でも平均が落ち着かない(平均の抗力 +4.8 %)。
# - 流入をなめらかに上げる時間は 20 D/U から 2 D/U に縮めても、同じ値に落ち着いた。
# - 流入は反射するままにした。片方で吸収すれば波は往復しない。
#
#     julia --project=scripts -t 2 scripts/71_nonreflecting_outflow.jl pulse
#     julia --project=scripts -t 2 scripts/71_nonreflecting_outflow.jl cylinder <Re> <D> <U> <fixed|node|mean|package> <N/(L/c_s)> <ramp [D/U]> <t_end>

include(joinpath(@__DIR__, "..", "benchmark", "waterlily", "lbm_case.jl"))
using Printf

const CS = 1 / sqrt(3)

mutable struct Absorber
    mode::Symbol
    N::Float64
    mbar::Vector{Float64}       # 節点ごとの m̄(`:mean` では全部同じ値)
    ρ::Vector{Float64}
end

"次のステップで出口(i = nx、内向き法線は -x)の節点 j に流れ込む分布から決まる S = δρ - m"
function incoming_sum(sim, j)
    f, c = sim.f, LatticeBoltzmann.velocities(sim.lattice)
    nx, ny = size(sim.ρ)
    S = 0.0
    for q in 1:9
        cx, cy = c[q]
        cx < 0 && continue                      # 外から来る方向
        S += (1 + cx) * f[nx-cx, mod1(j - cy, ny), q]
    end
    return S
end

function Absorber(sim, mode, N)
    ny = size(sim.ρ, 2)
    return Absorber(mode, N, [-incoming_sum(sim, j) for j in 1:ny], ones(ny))
end

"次のステップの出口の密度を決めて与える"
function absorb!(a::Absorber, sim)
    a.mode in (:fixed, :package) && return
    ny = length(a.ρ)
    S = [incoming_sum(sim, j) for j in 1:ny]
    a.mode == :mean && fill!(S, sum(S) / ny)
    @. a.ρ = 1 + (S + a.mbar) / (1 + CS - a.mbar)
    @. a.mbar += (a.ρ - 1 - S - a.mbar) / a.N
    nx = size(sim.ρ, 1)
    set_density_bc!(sim, (i, j) -> i == nx ? a.ρ[j] : nothing)
    return
end

treatment(mode, N) = mode == :package ? AbsorbingOutflow(time = N) : RegularizedOutflow()

# ## 平面パルスの反射率
# 一様流 U に右向きのパルス(δρ = u'/c_s)を重ね、出口で反射して戻る波の最大値を測る。

function pulse(mode, k; nx = 401, ny = 8, U = 0.05, A = 1e-3, w = 12)
    x0 = 200
    g(i) = A * exp(-((i - x0) / w)^2)
    N = k * nx / CS
    sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.01), T = Float64, density = (i, j) -> 1 + g(i),
                     velocity = (i, j) -> (U + CS * g(i), 0.0), velocity_bc = (i, j) -> i == 1 ? (U, 0.0) : nothing,
                     density_bc = (i, j) -> i == nx ? 1.0 : nothing, outflow = treatment(mode, N))
    a = Absorber(sim, mode, N)
    fill!(a.mbar, -U)
    steps = round(Int, (nx - x0 + 100) / CS)       # 反射波が中央の少し右(i = 300)に来る時刻
    for _ in 1:steps
        absorb!(a, sim); step!(sim, 1)
    end
    ρ = Array(density(sim))[:, 1] .- 1
    return maximum(abs, ρ[210:390]) / A
end

# ## 円柱

function advance_absorbing!(c, a, Δt)
    for _ in 1:max(1, round(Int, Δt * c.D / c.U))
        absorb!(a, c.sim)
        if c.steps * c.U / c.D <= c.ramp + 0.02 && (c.steps % max(1, round(Int, 0.01c.D / c.U)) == 0)
            x = c.ramp == 0 ? 1.0 : min(1.0, (c.steps + 1) * c.U / c.D / c.ramp)
            s, b = c.U * (1 - cospi(x)) / 2, c.U * c.tilt * sinpi(x)^2
            set_velocity_bc!(c.sim, (i, j) -> i == 1 ? (s, b) : nothing)
        end
        step!(c.sim, 1)
        c.steps += 1
    end
end

function run(Re, D, U, mode, k, ramp, t_end)
    c = cylinder(D; Re, U, T = Float64, ramp, tilt = Re > 50 ? 0.2 : 0, outflow = treatment(mode, k * 16D / CS))
    a = Absorber(c.sim, mode, k * 16D / CS)
    t, cd, cl = Float64[], Float64[], Float64[]
    while now(c) < t_end
        advance_absorbing!(c, a, 0.05)
        x = coefficients(c)
        push!(t, now(c)); push!(cd, x[1]); push!(cl, x[2])
    end
    ρm = sum(a.ρ) / length(a.ρ) - 1
    return t, cd, cl, ρm
end

function report(args)
    Re, D, U, mode, k, ramp, t_end = parse(Int, args[1]), parse(Int, args[2]), parse(Float64, args[3]), Symbol(args[4]),
        parse(Float64, args[5]), parse(Float64, args[6]), parse(Float64, args[7])
    t, cd, cl, ρm = run(Re, D, U, mode, k, ramp, t_end)
    @printf("Re %d D %d U %.2f %-5s k = %.1f ramp %4.1f:", Re, D, U, mode, k, ramp)
    for w in (0.25:0.25:1) .* t_end
        v = cd[(t .> w - 0.15t_end) .& (t .<= w)]
        @printf("  t=%.0f %.4f±%.4f", w, sum(v) / length(v), (maximum(v) - minimum(v)) / 2)
    end
    if Re > 50
        p = [i for i in 2:length(cl) if cl[i-1] < 0 <= cl[i]][max(1, end - 5):end]
        r = p[1]:p[end]
        @printf("\n    last %d periods: C_D %.4f (%+.2f %%), swing %.4f, C_L amp %.4f (%+.2f %%), St %.4f (%+.2f %%)", length(p) - 1,
                sum(cd[r]) / length(r), 100 * (sum(cd[r]) / length(r) / 1.5576 - 1), maximum(cd[r]) - minimum(cd[r]),
                (maximum(cl[r]) - minimum(cl[r])) / 2, 100 * ((maximum(cl[r]) - minimum(cl[r])) / 2 / 0.3772 - 1),
                (length(p) - 1) / (t[p[end]] - t[p[1]]), 100 * ((length(p) - 1) / (t[p[end]] - t[p[1]]) / 0.18485 - 1))
    end
    @printf("\n    mean outlet density - 1 = %.2e\n", ρm)
end

if abspath(PROGRAM_FILE) == @__FILE__
    if ARGS[1] == "pulse"
        println("reflection fixed: ", round(pulse(:fixed, 1); digits = 4))
        for mode in (:node, :mean, :package), k in (1, 3, 10, 30)
            println("reflection $mode k = $k: ", round(pulse(mode, k); digits = 4))
        end
    else
        report(ARGS[2:end])
    end
end
