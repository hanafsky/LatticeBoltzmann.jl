# # 加熱された円柱まわりの強制対流: 平均 Nusselt 数の検証(issue #191)
#
# 一様な流れの中に、温度を一定に保った円柱を置く(2 次元、浮力なし `gravity = nothing`)。
# Pr = 0.7、定常の Re = 10、20、40 で、円柱の表面で平均した Nusselt 数 `Nu = h D / k` を文献の値と
# 比べる。確かめること:
#
# 1. `nusselt` の「面積」: 階段状の円柱では、既定の面積(軸方向のリンクの数)は真の周の長さ `π D` では
#    なく、ちょうど `4D` になる。
# 2. 定常の熱の収支: 円柱から入る熱 = 出口から出る熱 − 入口から入る熱。
# 3. 解像度 `D` = 10、20、40(Re = 20 では 12〜80)での収束。
# 4. 領域の大きさ、流速(圧縮性)、流れの壁の扱い、精度の影響。
#
# ## 参照値
#
# 元の論文は開いていない。次の 2 つの表で照合した値だけを使う。
#
# - arXiv:2403.02293(Deka & Sen、"A new transient higher order compact scheme ...")の
#   Table 8(本文は Pr = 0.7。表の見出しには Nu が書かれていないが、Nu の行がある)。各研究自身の Pr は
#   確かめていない:
#
#   | Re | Bharti et al. (2007) | Dennis, Hudson & Smith (1968) | Lange, Durst & Breuer (1998) | Soares et al. (2005) |
#   |----|--------|--------|--------|------|
#   | 10 | 1.8623 | 1.8673 | 1.8101 | 1.86 |
#   | 20 | 2.4653 | 2.5216 | 2.4087 | 2.43 |
#   | 40 | 3.2825 | 3.4317 | 3.2805 | 3.20 |
#
#   同じ表の抗力係数 C_D(8 つの研究の範囲): Re = 10 で 2.690–3.170、Re = 20 で 1.949–2.160、
#   Re = 40 で 1.439–1.589。
# - arXiv:2303.17562(Singhal, Dutta & Kalita)の Table 2(Pr = 0.71): Re = 20 で Biswas & Sarkar 2.4483、
#   Jafroudi & Yang 2.433。Re = 40 で Biswas & Sarkar 3.2351、Jafroudi & Yang 3.2、Apelt & Ledwich 3.255。
#
# 主な比較の相手は Bharti et al. とし、研究の間の幅(Re = 40 で 3.20–3.43)も示す。Lange et al. の
# 相関式そのものは照合できていない(上の表の値だけを使う)。Pr = 0.7 は Table 8 に合わせた。

using LatticeBoltzmann
using Printf

const REF = Dict(10 => (Bharti = 1.8623, Dennis = 1.8673, Lange = 1.8101, Soares = 1.86),
                 20 => (Bharti = 2.4653, Dennis = 2.5216, Lange = 2.4087, Soares = 2.43),
                 40 => (Bharti = 3.2825, Dennis = 3.4317, Lange = 3.2805, Soares = 3.20))
const CD_RANGE = Dict(10 => (2.690, 3.170), 20 => (1.949, 2.160), 40 => (1.439, 1.589))

# ## 組み立て
#
# - 流れ: D2Q9、TRT(`Λ = 3/16`)。円柱は `Sphere`(2 次元では円)を `shape` で渡し、補間 bounce-back
#   (`interpolated = true`、真の円の位置に壁)。`interpolated = false` なら階段状の壁(halfway)。
# - 温度: `ThermalFlow` の既定の D2Q5、TRT(`Λ = 3/16`、scripts/64 と同じ。`Λ = nothing` は BGK)。熱の壁は円の内側の固体節点の halfway の階段
#   (温度の壁を補間しない、既定の扱い。補間した壁の結果は scripts/82_heated_cylinder_curved_walls.jl)。壁の温度 `T_w = 1`、入口の温度 `T_∞ = 0`、`ΔT = 1`。
# - 入口(`i = 1`): 一様な速度 `U` と `InletTemperature(0)`。出口(`i = nx`): 密度一定と
#   `OutletZeroGradient()`。流れの出口は `AveragedOutflow()`: 既定の `RegularizedOutflow()` では出口の節点の
#   速度が 1 ステップごとに振れ(D = 8 の小さな領域で 0.021 と 0.099、平均 0.06)、温度もそれに乗って
#   出口の熱流が 1 ステップごとに符号を変える(+0.41 と −1.24、円柱からの熱は 0.28)。この固有値 −1 の
#   モードを消すのが `AveragedOutflow` で、定常解は変わらない(src/outflow.jl)。上下の端は周期境界(既定)なので、間隔 `H` で並んだ円柱の列になる。
#   定常で上下対称な流れでは、これは `±H/2` に滑りの壁を置いたのと同じ。閉塞率は `D/H`。
# - 円の中心はセルの角(格子点の間)に置く。円周の上にちょうど乗る格子点が無く、流れは上下に対称。
#
# 長さは直径 `D`(格子間隔の数)の倍数: 円柱の中心から上流に `up D`、下流に `down D`、高さ `height D`。
# 既定は 10D、20D、20D(閉塞率 5 %)。

function heated_cylinder(D, Re; Pr = 0.7, U = 0.05, up = 10, down = 20, height = 20, T = Float64,
                         backend = CPU(), interpolated = true, Λ = 3 / 16,
                         outflow = AveragedOutflow(), thermal_walls = false)
    nx, ny = round(Int, (up + down) * D), round(Int, height * D)
    iseven(ny) || (ny += 1)
    ν = U * D / Re
    κ = ν / Pr
    center = (Float64(round(Int, up * D)), ny / 2)        # セルの角
    ## 静止から始めて、入口の速度を徐々に上げる。入口の節点の分布は `velocity_bc` の値で作られるので、
    ## 速度 0 で作ってから、`U` を基準の値として倍率 0 で与える(`set_velocity_bc!` の docstring の例)
    shape = Sphere(center, D / 2)
    sim = Simulation(D2Q9(), (nx, ny); T, collision = TRT(ν = ν), backend,
                     shape, grid = Grid((nx, ny)), interpolated,
                     velocity_bc = (i, j) -> i == 1 ? (0.0, 0.0) : nothing,
                     density_bc = (i, j) -> i == nx ? 1.0 : nothing, outflow)
    set_velocity_bc!(sim, (i, j) -> i == 1 ? (U, 0.0) : nothing; scale = 0)
    cyl = issolid(sim)                                     # 固体節点はすべて円柱
    inlet = (i, j) -> i == 1
    outlet = (i, j) -> i == nx
    ## `thermal_walls = true`: 温度の壁も真の円の位置に置く(scripts/82_heated_cylinder_curved_walls.jl)
    tf = ThermalFlow(sim; κ, Λ, shape = thermal_walls ? shape : nothing,
                     boundaries = (cyl => WallTemperature(1.0), inlet => InletTemperature(0.0),
                                   outlet => OutletZeroGradient()))
    return (; tf, cyl, inlet, outlet, D, Re, Pr, U, ν, κ, nx, ny, center)
end

# 固体節点の集まりに入る軸方向のリンクの数(= 階段の周の長さ)。`nusselt` の既定の面積はこれ
function staircase_perimeter(solid)
    n = 0
    for I in CartesianIndices(solid), d in ((1, 0), (-1, 0), (0, 1), (0, -1))
        J = CartesianIndex(mod1(I[1] + d[1], size(solid, 1)), mod1(I[2] + d[2], size(solid, 2)))
        n += !solid[I] && solid[J]
    end
    return n
end

# ## 立ち上がり、定常の判定、平均
#
# 一様な速度でいきなり始めると、音波(入口の速度境界と出口の密度境界の間の縦の定在波と、周期的な
# 上下方向の波)が強く立ち、粘性でしか減らないので、何万ステップも Nu と C_D が揺れ続ける(D = 10、
# Re = 20 で 24 万ステップ後も Nu が ±0.1 %、C_D が ±2 %)。そこで静止から始め、入口の速度を
# `Tr = 60 D/U` ステップかけて `(1 - cos(π t/Tr))/2` で上げる。そのあと `20 D/U` ステップの区間ごとに
# Nu、C_D、入口と出口の熱流を平均し、続く 2 つの区間の平均 Nu の相対差が `tol` 未満で、かつ熱の収支
# (円柱、入口、出口から流体に入る熱の和 ÷ 円柱の熱)が `2e-3` 未満になったら止める。円柱の近くの Nu が
# 落ち着いても、下流の温度場がまだ育っていることがあるので、収支も見る。残った音波の揺れは区間の平均で
# ならす。`maxwindows` 区間で止まらなければ警告を出す(`converged = false`)。
#
# 1 区間の中の標本は `D/(5U)` ステップごと(D = 10 で 40 ステップ)。`heat_flux` は分布をホストに
# 写すので、毎ステップは測らない。

# 定常の熱の収支(区間の平均): 円柱、入口、出口から流体に入る熱の和は 0(heat_flux は流体に入る向きが正)。
# 円柱の熱は Nu から戻す: `Nu = Q / (π κ ΔT)`(κ は格子の緩和率から決まる値 `diffusivity`)
function _balance(c, Nu, CD, Qin, Qout)
    Q = Nu * π * diffusivity(c.tf.field)
    return (Q + Qin + Qout) / Q
end

function run_steady(D, Re; tol = 2e-5, ramp = 60, window = 20, maxwindows = 40, verbose = false, kw...)
    c = heated_cylinder(D, Re; kw...)
    tf, flow = c.tf, c.tf.flow
    Tr = round(Int, ramp * D / c.U)
    W = round(Int, window * D / c.U)
    sample = max(1, round(Int, D / (5c.U)))
    converged = false
    means = NTuple{4,Float64}[]
    t = @elapsed begin
        for n in 1:Tr
            set_velocity_bc!(flow; scale = (1 - cos(π * n / Tr)) / 2)
            step!(tf)
        end
        set_velocity_bc!(flow; scale = 1)
        while length(means) < maxwindows
            Nu = CD = Qin = Qout = 0.0
            k = 0
            for _ in 1:(W ÷ sample)
                step!(tf, sample)
                Nu += nusselt(tf, c.cyl; L = D, ΔT = 1, area = π * D)
                CD += 2wall_force(flow, c.cyl)[1] / (c.U^2 * D)
                Qin += heat_flux(tf, c.inlet)
                Qout += heat_flux(tf, c.outlet)
                k += 1
            end
            push!(means, (Nu / k, CD / k, Qin / k, Qout / k))
            isfinite(Nu) || error("diverged at step $(tf.nsteps)")
            verbose && @printf("    step %8d  <Nu> = %.6f  <C_D> = %.5f\n", tf.nsteps, Nu / k, CD / k)
            converged = length(means) >= 2 && abs(means[end][1] / means[end-1][1] - 1) < tol &&
                        abs(_balance(c, means[end]...)) < 2e-3
            converged && break
        end
    end
    converged || @warn "D = $D, Re = $Re: not steady after $maxwindows windows"
    Nu, CD, Qin, Qout = means[end]
    ## 面積の比べ方: 既定の面積(軸方向のリンクの数)の Nu は、同じ熱流で面積だけが違う
    Nu_now = nusselt(tf, c.cyl; L = D, ΔT = 1, area = π * D)
    links = π * D * Nu_now / nusselt(tf, c.cyl; L = D, ΔT = 1)
    nsolid = count(c.cyl)
    return (; D, Re, Nu, Nu_links = Nu * π * D / links, links = round(Int, links), nsolid,
            D_eff = sqrt(4nsolid / π), CD, balance = _balance(c, Nu, CD, Qin, Qout), converged,
            last_change = length(means) >= 2 ? means[end][1] / means[end-1][1] - 1 : NaN,
            steps = tf.nsteps, seconds = t, τ = 3c.ν + 0.5, U_over_ν = c.U / c.ν)
end

function print_row(r; ref = get(REF, r.Re, nothing))
    @printf("  Re %3d  D %3d  Nu %.4f  (4D: %.4f)  ", r.Re, r.D, r.Nu, r.Nu_links)
    ref === nothing ? print("            ") : @printf("Bharti %+6.2f%%  ", 100 * (r.Nu / ref.Bharti - 1))
    @printf("C_D %.4f  links %4d (4D = %4d)  D_eff %.3f  収支 %+.1e  Δ %+.0e  %7d steps  %6.1f s\n",
            r.CD, r.links, 4r.D, r.D_eff, r.balance, r.last_change, r.steps, r.seconds)
    flush(stdout)
end

# ## 計算の場所
#
# Apple M2 の GPU(Metal、`Float32`)があればそれを使う。この組み立ては開境界と補間 bounce-back を含み、
# CPU(PoCL、8 スレッド)では 25 MLUPS(`Float64`)、Metal では D = 40 の格子で 250 MLUPS だった。
# 精度の影響は 6 節で `Float64`(CPU)と比べる。

using Metal
const GPU = Metal.functional() ? (T = Float32, backend = MetalBackend()) : (T = Float64, backend = CPU())
const CPU64 = (T = Float64, backend = CPU())
println("計算: ", GPU.T, " ", nameof(typeof(GPU.backend)))

# ## 1. 階段の周の長さ
#
# 円の内側の格子点を固体にした階段の円柱に、流体の節点から入る軸方向のリンクの数を数える。
# 固体節点が各行・各列で連続している図形(円など)の階段の周の長さは、固体節点の列の数 `n_x` と行の数
# `n_y` から `2(n_x + n_y)`。ここで使う偶数の D と、セルの角に置いた中心では `n_x = n_y = D` なので
# ちょうど `4D` になる(奇数の D、たとえば D = 9 なら 8 行 8 列で 32)。解像度を上げても `π D` には
# 近づかない。固体節点の数から求めた等価な直径 `D_eff = √(4 n/π)` も並べる。

println("\n1. 階段の周の長さ")
for D in (10, 12, 16, 20, 24, 32, 40, 80)
    ny = 20D
    center = (10.0D, ny / 2)
    solid = solid_mask(Sphere(center, D / 2), Grid((30D, ny)))
    n = count(solid)
    @printf("  D %3d: リンク %4d (4D = %4d、π D = %6.1f)、固体節点 %5d、D_eff = %.3f\n",
            D, staircase_perimeter(solid), 4D, π * D, n, sqrt(4n / π))
end

# 3 次元の球も同じ: 階段の面の数は 3 つの座標面への射影の面積の和の 2 倍で、`1.5 π D²` に近づく
# (真の表面積 `π D²` の 1.5 倍)。

function staircase_area(solid)
    n = 0
    for I in CartesianIndices(solid), d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
        J = CartesianIndex(ntuple(k -> mod1(I[k] + d[k], size(solid, k)), 3))
        n += !solid[I] && solid[J]
    end
    return n
end
for D in (10, 20, 40)
    N = D + 6
    solid = solid_mask(Sphere((N / 2, N / 2, N / 2), D / 2), Grid((N, N, N)))
    n = staircase_area(solid)
    @printf("  球 D %2d: 面 %5d、π D² = %7.1f、比 %.4f\n", D, n, π * D^2, n / (π * D^2))
end

# 結果は末尾。リンクの数はどの D でもちょうど 4D。したがって `nusselt` の既定の面積で割ると、
# Nu は熱流によらず `π/4`(−21.5 %)倍になる。曲がった壁では `area` に真の面積(ここでは `π D`)を渡す。
# 2 次元で `L = D`、`area = π D` なら `Nu = Q / (π κ ΔT)` で、D そのものは消える。

# ## 2. 主な表: Re = 10、20、40、D = 10、20、40

results = Dict{Any,Any}()
println("\n2. Re = 10、20、40")
for D in (10, 20, 40), Re in (10, 20, 40)
    r = run_steady(D, Re; GPU...)
    results[(Re, D)] = r
    print_row(r)
end

# ## 3. Re = 20 の解像度: D = 12〜80

println("\n3. Re = 20 の解像度")
for D in (12, 14, 16, 18, 24, 28, 32, 36, 48, 80)
    r = run_steady(D, 20; GPU...)
    results[(20, D)] = r
    print_row(r)
end

# ## 4. 領域の大きさ
#
# 上流 20D、下流 40D、高さ 40D(閉塞率 2.5 %、`2x`)と、上流 40D、下流 80D、高さ 80D(1.25 %、`4x`)に
# 広げた計算と比べる。境界層が厚く、閉塞と開境界の影響を最も受けやすいのは Re = 10。
#
# - D = 10: Re = 10、20、40 で `2x`、Re = 20 で `4x`
# - D = 20: Re = 10 で `2x`
#
# 立ち上がりと平均の区間も `k` 倍にする。音波の周期は領域の長さに比例するので、区間が既定のままだと
# 広い領域では音波の 1 周期より短くなり、平均が揺れる(`4x` で区間の平均 Nu が 1 % 変わり、止まらなかった)。

println("\n4. 領域の大きさ")
for (D, Re, k) in ((10, 10, 2), (10, 20, 2), (10, 40, 2), (10, 20, 4), (20, 10, 2))
    r = run_steady(D, Re; up = 10k, down = 20k, height = 20k, ramp = 60k, window = 20k, GPU...)
    results[(Symbol("x", k), Re, D)] = r
    print("$(k)x:")
    print_row(r)
    @printf("  既定の領域との差: Nu %+.2f%%、C_D %+.2f%%\n",
            100 * (r.Nu / results[(Re, D)].Nu - 1), 100 * (r.CD / results[(Re, D)].CD - 1))
end

# ## 5. 流速と流れの壁(D = 20、Re = 20)
#
# - 流速を半分(`U = 0.025`、`ν` も半分): 圧縮性の誤差(Ma² に比例)の目安。緩和時間も変わるので、差の全部が圧縮性によるとは限らない
# - 流れの壁も階段(`interpolated = false`): 流れと温度が同じ階段を見る

println("\n5. 流速と流れの壁")
for (label, kw) in (("U = 0.025", (; U = 0.025)), ("流れも階段", (; interpolated = false)))
    r = run_steady(20, 20; kw..., GPU...)
    results[(label, 20, 20)] = r
    print(label, ":")
    print_row(r)
end

# ## 6. 精度(D = 10 と 20、Re = 20): CPU の `Float64`

println("\n6. 精度")
for D in (10, 20)
    r = run_steady(D, 20; CPU64...)
    results[(:f64, 20, D)] = r
    print_row(r)
    @printf("  Float64 と %s の差: Nu %+.1e、C_D %+.1e\n", GPU.T,
            r.Nu / results[(20, D)].Nu - 1, r.CD / results[(20, D)].CD - 1)
end

# ## 7. 温度の衝突: BGK(`Λ = nothing`、`ScalarField` と `ThermalFlow` の既定)
#
# ここまでの温度は TRT(`Λ = 3/16`)。BGK では halfway の壁の位置が緩和時間に依存するので、
# D = 10 と 20、Re = 20(CPU の `Float64`)で比べる。

println("\n7. 温度の衝突")
for D in (10, 20)
    r = run_steady(D, 20; Λ = nothing, CPU64...)
    results[(:bgk, 20, D)] = r
    print_row(r)
    @printf("  BGK と TRT(Λ = 3/16)の差: Nu %+.2f%%\n", 100 * (r.Nu / results[(:f64, 20, D)].Nu - 1))
end

# ## 結果(Apple M2、Metal の `Float32`。6、7 節は CPU 4 スレッドの `Float64`)
#
# 数字は 2026-12-20 の実行から。4 節の D = 10 の行、3 節の D = 14、18、28、36、48、6 節と 7 節の D = 20
# の行は、同じ関数を別のプロセスで走らせたもの。2、3、5 節と 4 節の D = 20 は、入口の分布を一様速度で
# 作っていた版(倍率 0 から上げる前に入口の節点だけ速度 `U` の平衡分布)で走らせた。直した版で D = 10 の
# 3 つの Re を走らせ直した値は末尾。
#
# ### 1. 階段の周の長さ
#
# リンクの数は D = 10、12、16、20、24、32、40、80 のすべてでちょうど 4D(π D の 1.27 倍)。D_eff は
# 10.093、11.942、16.274、20.059、23.883、32.154、40.117、79.980。球(D = 10、20、40)の面の数は
# 480、1896、7584 で、π D² の 1.528、1.509、1.509 倍。
#
# ### 2. 主な表(Nu は `area = π D`、括弧は既定の面積 4D の値)
#
# | Re | D  | Nu               | Bharti との差 | C_D    | 収支     | ステップ | 秒    |
# |----|----|------------------|---------------|--------|----------|----------|-------|
# | 10 | 10 | 1.9222 (1.5097)  | +3.22 %       | 3.0458 | +7.5e-05 | 24000    | 20    |
# | 10 | 20 | 1.9012 (1.4932)  | +2.09 %       | 3.0447 | −1.6e-04 | 48000    | 72    |
# | 10 | 40 | 1.8961 (1.4892)  | +1.82 %       | 3.0440 | −7.0e-04 | 96000    | 314   |
# | 20 | 10 | 2.5503 (2.0030)  | +3.45 %       | 2.1802 | +1.0e-03 | 24000    | 20    |
# | 20 | 20 | 2.5123 (1.9732)  | +1.91 %       | 2.1764 | +8.4e-04 | 48000    | 74    |
# | 20 | 40 | 2.5034 (1.9662)  | +1.55 %       | 2.1747 | +3.6e-04 | 96000    | 317   |
# | 40 | 10 | 3.4178 (2.6844)  | +4.12 %       | 1.6292 | −2.9e-04 | 32000    | 26    |
# | 40 | 20 | 3.3504 (2.6314)  | +2.07 %       | 1.6194 | +6.9e-05 | 56000    | 113   |
# | 40 | 40 | 3.3337 (2.6183)  | +1.56 %       | 1.6162 | −3.2e-04 | 112000   | 368   |
#
# - 既定の面積の Nu はちょうど π/4 倍(−21.5 %)。
# - D = 10、20、40 の差の比は Re = 10、20、40 で 4.1、4.3、4.0(2 次収束に見える)。ただし 3 節のとおり、
#   これはこの 3 つの D の階段がたまたま似ていたため。
# - C_D は Table 8 の範囲(2.69–3.17、1.95–2.16、1.44–1.59)と比べ、Re = 20、40 で少し上。閉塞の影響(4 節)。
#
# ### 3. Re = 20 の解像度
#
# | D  | Nu     | D_eff/D − 1 |      | D  | Nu     | D_eff/D − 1 |
# |----|--------|-------------|------|----|--------|-------------|
# | 10 | 2.5503 | +0.93 %     |      | 28 | 2.4959 | +0.02 %     |
# | 12 | 2.4982 | −0.48 %     |      | 32 | 2.5087 | +0.48 %     |
# | 14 | 2.5236 | +0.66 %     |      | 36 | 2.4975 | +0.11 %     |
# | 16 | 2.5499 | +1.71 %     |      | 40 | 2.5034 | +0.29 %     |
# | 18 | 2.5076 | +0.30 %     |      | 48 | 2.4879 | −0.15 %     |
# | 20 | 2.5123 | +0.30 %     |      | 80 | 2.4889 | −0.03 %     |
# | 24 | 2.4848 | −0.49 %     |      |    |        |             |
#
# 収束は不規則で、階段の大きさ(D_eff)に従う: 階段が小さい D = 12、24 は低く、大きい D = 16 は高い。
# D ≥ 18 では 2.499 ± 0.6 %、D ≥ 36 では 2.496 ± 0.3 %。D = 80 は 10、20、40 の 2 次収束の続きにならない
# (外挿すると 2.500 だが D = 80 は 2.4889)。D = 80 は 192000 ステップ、1977 秒。
#
# ### 4. 領域の大きさ
#
# 立ち上がりと区間を `k` 倍にした計算(PR #208 のあとのコード)。既定の領域(5 %)との差:
#
# | D  | Re | 領域 | Nu     | Nu の差  | C_D    | C_D の差 | ステップ |
# |----|----|------|--------|----------|--------|----------|----------|
# | 10 | 10 | 2x   | 1.8947 | −1.43 %  | 2.8828 | −5.3 %   | 56000    |
# | 10 | 20 | 2x   | 2.5189 | −1.23 %  | 2.0792 | −4.6 %   | 64000    |
# | 10 | 40 | 2x   | 3.3791 | −1.13 %  | 1.5594 | −4.3 %   | 64000    |
# | 10 | 20 | 4x   | 2.5055 | −1.76 %  | 2.0379 | −6.5 %   | 128000   |
# | 20 | 10 | 2x   | 1.8743 | −1.41 %  | 2.8823 | −5.3 %   | 112000   |
#
# - 閉塞率を半分にするごとに Nu の変化はおよそ半分(5 → 2.5 % で −1.23 %、2.5 → 1.25 % で −0.53 %)。
#   等比で外挿すると、閉塞の無い円柱は 5 % の領域より約 2 % 低い。D ≥ 36 の 2.496 に当てると約 2.44 で、
#   Bharti et al. より約 1 % 低く、Table 8 の 4 研究の幅(2.41–2.52)の中。
# - 区間を既定のまま(`k` 倍にしない)で走らせると、`4x` では区間の平均 Nu が 1 % 動いて止まらず(172000
#   ステップで打ち切り)、`2x` の Re = 40 も区間の差 1e-4 で打ち切りだった(3.3785)。Re = 10、20 の `2x` は
#   止まり、値は 1.8952、2.5196 でほぼ同じ。
#
# ### 5. 流速と流れの壁(D = 20、Re = 20)
#
# - U = 0.025: Nu 2.5105(−0.07 %)、C_D 2.1728。圧縮性の影響は小さい。
# - 流れも階段: Nu 2.4975(−0.59 %)、C_D 2.1867(+0.47 %)。
#
# ### 6. 精度
#
# D = 10: `Float64` 2.5504、`Float32` との差は Nu で 4.9e-6、C_D で 3.5e-6。D = 20: `Float64` 2.5124
# (`Float32` 2.5123)。
#
# ### 7. 温度の衝突(CPU の `Float64`)
#
# BGK は D = 10 で 2.5988(TRT の 2.5504 より +1.90 %)、D = 20 で 2.5239(+0.46 %)。差は D⁻² に
# 近い減り方(比 4.1、2 点だけ)をしたが、粗い格子では大きい。TRT(`Λ = 3/16`)を使う。
#
# ### 入口の分布を直した版での再実行(D = 10)
#
# Re = 10、20、40: Nu 1.9222、2.5503、3.4179(直す前 1.9222、2.5503、3.4178)、C_D 3.0457、2.1795、1.6295。
# 定常の値は変わらない。
#
# ### 温度の基準の修正(PR #208、偏差 `T − T₀` を運ぶ)のあとの再実行(CPU の `Float64`)
#
# ここでは `T₀ = T_ref = 0` で入口の温度も 0 なので、変わらないはず。D = 10: Re = 10、20、40 で Nu 1.9222466、
# 2.5503470(修正前 2.5503470)、3.4179079。D = 20、Re = 20: 2.5123728(修正前 2.5124)。
