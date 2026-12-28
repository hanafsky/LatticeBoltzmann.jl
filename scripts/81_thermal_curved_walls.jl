# # 温度の曲面壁: 補間した壁(`shape`)と階段状の壁(halfway)の精度(issue #191)
#
# `ScalarField(…; shape, grid)` の壁の精度を、厳密解のある熱伝導で測る。式の導出は `src/scalar.jl` の
# `ScalarWallLinks` の下のコメントにある。確かめること:
#
# 1. 平板: 任意の壁の距離 `d` で線形分布が丸め誤差まで厳密か(節点ごとの κ の跳びも含む)。
# 2. 安定性: `d`、緩和時間、`Λ` を広く振ったときの、1 ステップの行列のスペクトル半径。
# 3. 同心円環(固定温度): 対数分布と熱流の誤差の次数。中心の位置を変えて平均する。
# 4. 同心円環(内側に熱流束): 全熱量と温度の次数。
# 5. 断熱の円のまわりの一様な勾配: 壁に沿う勾配がある場合の次数(流束の壁の本当の次数)。
# 6. 面積: 円は πD、球は πD²。
#
# 実行: `julia -t 3 --project=scripts scripts/81_thermal_curved_walls.jl`

using LatticeBoltzmann
using LinearAlgebra: eigvals, norm
using Printf

const LB = LatticeBoltzmann
order(e1, e2) = log2(e1 / e2)
mean(x) = sum(x) / length(x)

# ## 1. 平板

function plates(d1, d2, N; κ = 0.1, Λ = nothing, lattice = D2Q5(), T = Float64, nsteps = 200N^2, kw...)
    ## 流体の節点は i = 2 … N+1(位置 i - 1/2)。壁は 3/2 - d1 と N + 1/2 + d2
    a, b = 1.5 - d1, N + 0.5 + d2
    dims = (N + 2, ntuple(_ -> 1, spacedim(lattice) - 1)...)
    e = ntuple(k -> k == 1 ? 1.0 : 0.0, length(dims))
    shape = HalfSpace(a .* e, e) ∪ HalfSpace(b .* e, .-e)
    φ(x) = (b - x) / (b - a)
    f = ScalarField(lattice, dims; κ, Λ, T, shape, wall_value = (i, _...) -> i == 1 ? 1.0 : 0.0,
                    initial = (i, _...) -> 0.5, kw...)
    step!(f, nsteps)
    return f, [φ(i - 0.5) for i in 2:N+1], b - a
end

println("## 1. 平板(線形分布の誤差)")
for lattice in (D2Q5(), D3Q7(), D2Q9()), Λ in (nothing, 1 / 4)
    err = 0.0
    for d1 in (1e-3, 0.2, 0.5, 0.77, 0.999), d2 in (0.05, 0.5, 0.9), N in (1, 2, 6)
        f, φ, H = plates(d1, d2, N; lattice, Λ, nsteps = 6000)
        err = max(err, maximum(abs, vec(scalar(f))[2:N+1] .- φ), abs(vec(boundary_flux(f))[2] * H / 0.1 - 1) * (N > 1))
    end
    @printf("%s Λ = %-7s 最大誤差 %.1e\n", nameof(typeof(lattice)), string(Λ), err)
end

# ## 2. 安定性(1 次元、流れなし)

function spectral_radius(d1, d2, N; κ, Λ)
    f, _, _ = plates(d1, d2, N; κ, Λ, nsteps = 0, wall_value = (I...) -> 0.0)
    n = 5N
    A = zeros(n, n)
    for k in 1:n
        fill!(f.g, 0)
        view(f.g, 2:N+1, 1, :)[k] = 1
        step!(f)
        A[:, k] .= vec(view(f.g, 2:N+1, 1, :))
    end
    return maximum(abs, eigvals(A))
end
println("\n## 2. 1 ステップの行列のスペクトル半径の最大値")
for Λ in (nothing, 1 / 12, 1 / 4, 1.0)
    r = [spectral_radius(d1, d2, N; κ, Λ) for d1 in (1e-6, 0.1, 0.49, 0.5, 0.51, 0.8, 0.999999),
         d2 in (1e-6, 0.3, 0.5, 0.7, 0.999999), N in (1, 2, 5), κ in (1e-3, 0.02, 1 / 6, 0.6, 3.0)]
    @printf("Λ = %-8s 最大 %.8f\n", string(Λ === nothing ? "BGK" : round(Λ; digits = 3)), maximum(r))
end

# ## 3, 4. 同心円環
#
# 内半径 `R`、外半径 `2R`。中心を格子に対してずらした 4 通りの平均。

const OFFSETS = ((0.0, 0.0), (0.31, 0.12), (0.5, 0.27), (0.13, 0.44))

function annulus(R, off; interpolated, flux = false, κ = 0.2, Λ = 1 / 4, T = Float64, kwall...)
    n = 4R + 6
    c = (n / 2 + off[1], n / 2 + off[2])
    r(i, j) = hypot(i - 0.5 - c[1], j - 0.5 - c[2])
    shape = Sphere(c, float(R)) ∪ !Sphere(c, 2.0R)
    q = κ / (R * log(2))                       # 固定温度の解と同じ熱流束
    φ(i, j) = log(2R / r(i, j)) / log(2)
    inner(i, j) = r(i, j) < 1.5R
    walls = flux ? (; wall_value = (i, j) -> inner(i, j) ? nothing : 0.0, wall_flux = (i, j) -> inner(i, j) ? q : nothing) :
            (; wall_value = (i, j) -> inner(i, j) ? 1.0 : 0.0)
    solidset = interpolated ? (; shape) : (; solid = solid_mask(shape, Grid((n, n))))
    f = ScalarField(D2Q5(), (n, n); κ, Λ, T, initial = (i, j) -> R <= r(i, j) <= 2R ? φ(i, j) : 0.0, walls..., solidset...)
    step!(f, round(Int, 8 * R^2 / (π^2 * κ) * (flux ? 6 : 2)))
    fluid = .!issolid(f)
    e = [scalar(f)[I] - φ(Tuple(I)...) for I in findall(fluid)]
    fl = boundary_flux(f)
    Q = sum(fl[I] for I in CartesianIndices(fl) if r(Tuple(I)...) < 1.5R)
    return sqrt(sum(abs2, e) / length(e)), maximum(abs, e), Q / (2π * κ / log(2)) - 1
end

function convergence(name; Rs = (6, 12, 24), kw...)
    println("\n## ", name)
    for interpolated in (false, true)
        rows = [annulus(R, off; interpolated, kw...) for R in Rs, off in OFFSETS]
        E = [mean(abs(rows[k, m][j]) for m in eachindex(OFFSETS)) for k in eachindex(Rs), j in 1:3]
        for k in eachindex(Rs)
            @printf("%-9s R = %2d: L2 %.2e  最大 %.2e  熱流 %.2e", interpolated ? "補間" : "halfway", Rs[k], E[k, :]...)
            k > 1 ? @printf("   次数 %.2f %.2f %.2f\n", (order(E[k-1, j], E[k, j]) for j in 1:3)...) : println()
        end
    end
end
convergence("3. 円環、両側とも固定温度")
convergence("4. 円環、内側は熱流束"; flux = true)

# ## 5. 断熱の円のまわりの一様な勾配
#
# `φ = (r + R²/r) cos θ`。外側の円(3R)に厳密値を与える(壁の値は固体の節点ごとなので、壁の上の値を
# 角度から決める)。

function insulated_circle(R, off; interpolated, κ = 0.2, Λ = 1 / 4)
    n = 6R + 6
    c = (n / 2 + off[1], n / 2 + off[2])
    xy(i, j) = (i - 0.5 - c[1], j - 0.5 - c[2])
    r(i, j) = hypot(xy(i, j)...)
    φ(i, j) = xy(i, j)[1] / R * (1 + R^2 / r(i, j)^2)
    inner, outer = Sphere(c, float(R)), !Sphere(c, 3.0R)
    ## 外側はどちらの場合も、節点での厳密値を与える(誤差は内側の壁だけから来る)
    pinned(i, j) = r(i, j) >= 3R
    solid = [pinned(i, j) || (!interpolated && r(i, j) < R) for i in 1:n, j in 1:n]
    mid(i, j) = pinned(i, j) ? φ(i, j) : nothing
    f = ScalarField(D2Q5(), (n, n); κ, Λ, T = Float64, solid, initial = (i, j) -> R <= r(i, j) < 3R ? φ(i, j) : 0.0,
                    wall_value = mid, (interpolated ? (; shape = inner) : (;))...)
    step!(f, round(Int, 8 * (3R)^2 / (π^2 * κ)))
    near = [I for I in findall(.!issolid(f)) if r(Tuple(I)...) < 2R]
    a = scalar(f)
    e = [a[I] - φ(Tuple(I)...) for I in near]
    return sqrt(sum(abs2, e) / length(e)), maximum(abs, e)
end
println("\n## 5. 断熱の円(壁に沿う勾配)")
for interpolated in (false, true)
    E = [mean(insulated_circle(R, off; interpolated)[k] for off in OFFSETS) for R in (6, 12, 24), k in 1:2]
    @printf("%-9s L2 %s 次数 %.2f %.2f, 最大 %s\n", interpolated ? "shape" : "halfway",
            join((@sprintf("%.2e", x) for x in E[:, 1]), " "), order(E[1, 1], E[2, 1]), order(E[2, 1], E[3, 1]),
            join((@sprintf("%.2e", x) for x in E[:, 2]), " "))
end

# ## 6. 面積(単位の熱流束を与えたときの全熱量)

function area(lattice, D, off)
    n = D + 5
    dims = ntuple(_ -> n, spacedim(lattice))
    body = Sphere(n ./ 2 .+ off[1:length(dims)], D / 2)
    f = ScalarField(lattice, dims; κ = 0.1, T = Float64, shape = body, wall_flux = 1.0)
    return sum(boundary_flux(f))
end
println("\n## 6. 面積の相対誤差(中心の 4 通りの位置での最大)")
offs = ((0.0, 0.0, 0.0), (0.31, 0.12, 0.4), (0.5, 0.27, 0.1), (0.13, 0.44, 0.22))
for (lattice, A) in ((D2Q5(), D -> π * D), (D2Q9(), D -> π * D), (D3Q7(), D -> π * D^2), (D3Q19(), D -> π * D^2))
    @printf("%-6s", nameof(typeof(lattice)))
    for D in (8, 16, 32, 64)
        spacedim(lattice) == 3 && D > 32 && continue
        @printf("  D = %2d: %.2e", D, maximum(abs(area(lattice, D, o) / A(D) - 1) for o in offs))
    end
    println()
end

# ## 結果(CPU の `Float64`)
#
# ```
# 1. 平板(線形分布の誤差)
# D2Q5 Λ = nothing 最大誤差 3.5e-14
# D2Q5 Λ = 0.25    最大誤差 1.8e-14
# D3Q7 Λ = nothing 最大誤差 2.8e-14
# D3Q7 Λ = 0.25    最大誤差 2.4e-14
# D2Q9 Λ = nothing 最大誤差 3.4e-14
# D2Q9 Λ = 0.25    最大誤差 2.8e-14
#
# 2. 1 ステップの行列のスペクトル半径の最大値
# Λ = BGK      最大 0.99970725
# Λ = 0.083    最大 0.99971186
# Λ = 0.25     最大 0.99972086
# Λ = 1.0      最大 0.99975766
#
# 3. 円環、両側とも固定温度
# halfway   R =  6: L2 1.95e-02  最大 7.34e-02  熱流 1.42e-02
# halfway   R = 12: L2 8.10e-03  最大 4.00e-02  熱流 6.88e-03   次数 1.27 0.87 1.05
# halfway   R = 24: L2 3.40e-03  最大 2.10e-02  熱流 5.11e-03   次数 1.25 0.93 0.43
# 補間      R =  6: L2 2.63e-03  最大 1.26e-02  熱流 2.88e-03
# 補間      R = 12: L2 6.18e-04  最大 3.54e-03  熱流 7.02e-04   次数 2.09 1.83 2.04
# 補間      R = 24: L2 1.49e-04  最大 9.72e-04  熱流 1.72e-04   次数 2.05 1.87 2.03
#
# 4. 円環、内側は熱流束
# halfway   R =  6: L2 1.21e-01  最大 3.57e-01  熱流 2.60e-01
# halfway   R = 12: L2 1.26e-01  最大 3.44e-01  熱流 2.67e-01   次数 -0.06 0.05 -0.04
# halfway   R = 24: L2 1.28e-01  最大 3.34e-01  熱流 2.70e-01   次数 -0.02 0.04 -0.02
# 補間      R =  6: L2 5.57e-03  最大 2.44e-02  熱流 6.10e-03
# 補間      R = 12: L2 1.88e-03  最大 1.01e-02  熱流 2.17e-03   次数 1.56 1.27 1.49
# 補間      R = 24: L2 6.68e-04  最大 4.25e-03  熱流 7.67e-04   次数 1.49 1.25 1.50
#
# 5. 断熱の円(壁に沿う勾配)
# halfway   L2 5.77e-02 2.90e-02 1.50e-02 次数 0.99 0.96, 最大 1.50e-01 8.01e-02 4.85e-02
# shape     L2 5.77e-02 2.90e-02 1.50e-02 次数 0.99 0.96, 最大 1.50e-01 8.01e-02 4.85e-02
#
# 6. 面積の相対誤差(中心の 4 通りの位置での最大)
# D2Q5    D =  8: 4.64e-02  D = 16: 1.65e-02  D = 32: 5.84e-03  D = 64: 2.07e-03
# D2Q9    D =  8: 3.10e-02  D = 16: 9.51e-03  D = 32: 3.82e-03  D = 64: 1.20e-03
# D3Q7    D =  8: 2.87e-02  D = 16: 8.48e-03  D = 32: 1.44e-03
# D3Q19   D =  8: 2.33e-02  D = 16: 5.62e-03  D = 32: 1.34e-03
# ```
#
# - 平板は、壁の距離によらず丸め誤差まで厳密(節点ごとの κ の跳びは test/scalar_walls.jl)。1 ステップの行列の
#   固有値は、`d` = 1e-6〜1、κ = 1e-3〜3、Λ = 1/12〜1 と BGK のどれでも 1 未満。
# - 固定温度の壁は 2 次。R = 24 で誤差は halfway の 1/20 以下。
# - 熱流束の壁は、面積の補正で全熱量が合う(残りはリンクの和が面積を近似する誤差)。補正の無い階段は
#   解像度によらず 27 % 多い(4/π 倍)。壁に沿う勾配があると(5 節)、壁の近くの温度は 1 次精度のまま。
# - 固定温度の壁の誤差は κ にも依存する(halfway の壁と TRT の定常解は依存しない)。R = 5、10、20 の L2:
#   κ = 0.2、Λ = 1/4 で 3.9e-3、9.1e-4、2.1e-4。κ = 1、Λ = 1/4 で 1.1e-2、2.6e-3、6.6e-4。BGK は κ = 0.02 で
#   2.5e-3、6.5e-4、1.7e-4 だが、κ = 1 では 8.4e-2、3.1e-2、8.9e-3 と halfway(8.7e-2、3.2e-2、9.6e-3)と
#   変わらない。TRT を使う。
