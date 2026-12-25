# # 多孔質材料: 焼結した球のランダム充填の透過率(OpenFOAM との比較の下調べ)
#
# 直径 `D` の球を周期的な立方体にランダムに置く。中心どうしの距離は `0.8D` 以上とし、近い球は重なって首でつながる
# (焼結体に近い形)。形は中心の表だけで決まるので、別のコードにもまったく同じ形を渡せる。
#
# 遅い流れを外力 `g` で流し、Darcy の法則 `U = k g / ν` から透過率 `k` を求める(`U` は固体も含む全体の平均流速)。
# ここで見るのは、必要な格子の細かさと計算時間の見当だけ。時間は1回の測定。

using LatticeBoltzmann
using LatticeBoltzmann: AbstractShape
using Metal, Printf, Random, StaticArrays

# ## 形
#
# 球の数が多いので、`∪` を重ねずに、升目に分けて近くの球だけを調べる形を1つ定義する。

struct SpherePack <: AbstractShape{3}
    centers::Vector{SVector{3,Float64}}
    radius::Float64
    L::Float64
    n::Int                                    # 1辺の升目の数(升の幅は半径以上)
    bins::Array{Vector{Int32},3}
end

function SpherePack(centers, radius, L)
    n = floor(Int, L / radius)
    n >= 3 || throw(ArgumentError("the box must be at least 3 radii wide"))
    bins = [Int32[] for _ in 1:n, _ in 1:n, _ in 1:n]
    for (k, c) in enumerate(centers)
        push!(bins[(min.(floor.(Int, c ./ L .* n), n - 1) .+ 1)...], k)
    end
    return SpherePack(centers, radius, L, n, bins)
end

# 表面の位置と符号は正確。どの球からも升1つ分より遠い点では、距離を小さめに返す
function LatticeBoltzmann.sdf(s::SpherePack, x::SVector{3})
    p = mod.(SVector{3,Float64}(x), s.L)
    b = min.(floor.(Int, p ./ s.L .* s.n), s.n - 1)
    d2 = (s.L / s.n)^2
    for O in CartesianIndices((-1:1, -1:1, -1:1))
        for k in s.bins[(mod.(b .+ Tuple(O), s.n) .+ 1)...]
            r = p - s.centers[k]
            r = r - s.L * round.(r / s.L)
            d2 = min(d2, sum(abs2, r))
        end
    end
    return sqrt(d2) - s.radius
end

# 1辺 `m` 個分(直径の `m` 倍)の箱に、`target` 個まで順に置く
function random_centers(; m = 5, target = 150, gap = 0.8, seed = 1)
    rng, cs = Xoshiro(seed), SVector{3,Float64}[]
    for _ in 1:5_000_000
        c = rand(rng, SVector{3,Float64}) * m
        all(cs) do o
            r = c - o
            sum(abs2, r - m * round.(r / m)) >= gap^2
        end && push!(cs, c)
        length(cs) == target && break
    end
    return cs
end

# ## 計算

function permeability(cs, N; m = 5, ν = 1 / 6, Re = 0.05, tol = 2e-4, interpolated = true)
    L = m * N
    t0 = time()
    pack = SpherePack([c * N for c in cs], N / 2, Float64(L))
    kguess = 1.5e-3 * N^2
    g = Re * ν^2 / (kguess * N)
    sim = Simulation(D3Q19(), (L, L, L); collision = TRT(ν = ν), T = Float32, backend = MetalBackend(),
                     force = (g, 0, 0), shape = pack, interpolated)
    setup = time() - t0
    φ = 1 - count(issolid(sim)) / L^3
    step!(sim, 2)
    t0, U, Us = time(), 0.0, Float64[]
    while sim.nsteps < 20_000
        step!(sim, 200)
        Unew = sum(Float64, view(Array(velocity(sim)), :, :, :, 1)) / L^3
        push!(Us, Unew)
        abs(Unew - U) < tol * abs(Unew) && break
        U = Unew
    end
    wall = time() - t0
    k = Us[end] * ν / g / N^2
    @printf("N = %2d  %3d^3  %-7s  porosity %.4f  k/D^2 = %.5e  Re = %.3f  steps %5d  setup %5.1f s  run %5.1f s  %4.0f MLUPS\n",
            N, L, interpolated ? "interp" : "halfway", φ, k, Us[end] * N / ν, sim.nsteps, setup, wall,
            L^3 * sim.nsteps / wall / 1e6)
    flush(stdout)
    return (; N, k, φ, setup, wall)
end

function porous_pilot(; sizes = (8, 12, 16, 24, 32))
    cs = random_centers()
    println("spheres: ", length(cs))
    permeability(cs, 8)                       # コンパイル
    for N in sizes, interpolated in (true, false)
        permeability(cs, N; interpolated)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    porous_pilot()
end

# ## 四角い管に詰めた充填(OpenFOAM と同じ問題)
#
# 断面 `m × m`、長さ `m + 2`(単位は `D`)の管の中央に球を置く。前後に `D` ずつ空間を設け、側面は滑りなしの壁。
# 流入は一様流、流出は圧力一定。圧力差 `Δp` から `k = ν U (m + 2) / Δp` とする(前後の空間も含む見かけの値)。
# 中心の表 `file` は OpenFOAM のケースと同じもの。

struct DuctPack <: AbstractShape{3}
    pack::SpherePack
    shift::Float64                            # 充填の左端の位置
    width::Float64
end

function LatticeBoltzmann.sdf(s::DuctPack, x::SVector{3})
    p = SVector{3,Float64}(x) - SVector(s.shift, 0.0, 0.0)
    wall = min(p[2], p[3], s.width - p[2], s.width - p[3])
    ## 充填は周期的に扱われるので、元の位置から外れた写しを除くために箱を大きめに取ってある
    return min(wall, sdf(s.pack, p .+ 2 * s.pack.radius))
end

function duct_permeability(file, N; m = 3, ν = 1 / 6, Re = 0.05, T = Float32, backend = MetalBackend(),
                           interpolated = true, tol = 2e-4)
    t0 = time()
    r = N / 2
    cs = [SVector{3,Float64}(parse.(Float64, split(l))) * N .+ 2r for l in eachline(file)]
    ## 側面の壁の固体の層を 1 節点ずつ加える。h = 1、管の内側は節点 2 から mN + 1
    dims = ((m + 2) * N, m * N + 2, m * N + 2)
    shape = DuctPack(SpherePack(cs, r, Float64((m + 4) * N)), Float64(N), Float64(m * N))
    U = Re * ν / N
    grid = Grid(dims; origin = (0.0, -1.0, -1.0), spacing = 1.0)
    sim = Simulation(D3Q19(), dims; collision = TRT(ν = ν), T, backend, shape, grid, interpolated,
                     velocity = (I...) -> (U, 0.0, 0.0),
                     velocity_bc = (i, j, k) -> i == 1 ? (U, 0.0, 0.0) : nothing,
                     density_bc = (i, j, k) -> i == dims[1] ? 1.0 : nothing)
    setup = time() - t0
    inner = .!issolid(sim)
    plane(ρ, i) = sum(Float64.(ρ[i, :, :]) .* inner[i, :, :]) / count(inner[i, :, :])
    step!(sim, 2)
    t0, Δp = time(), 0.0
    while sim.nsteps < 40_000
        step!(sim, 200)
        ρ = Array(density(sim))
        new = (plane(ρ, 2) - plane(ρ, dims[1] - 1)) / 3
        done = abs(new - Δp) < tol * abs(new)
        Δp = new
        done && break
    end
    wall = time() - t0
    ## OpenFOAM のケース(ν = 1、U = 0.05、D = 1)の圧力差に直す
    p = Δp * N^2 / ν^2
    @printf("N = %2d %-7s %s porosity %.4f  dp = %.3f (U D/nu = %.3g)  steps %5d  setup %5.1f s  run %5.1f s\n",
            N, interpolated ? "interp" : "halfway", T, count(inner) / (m^2 * (m + 2) * N^3), p, Re, sim.nsteps, setup, wall)
    flush(stdout)
    return p
end

# ## 圧力差で流す
#
# 流入の速度を決めると、管の圧力が上がり切るまで待つ必要がある。両端の圧力を決め、初めから直線の圧力分布を与えれば
# 待ち時間が短くなるはず。流量が落ち着くまで進め、`Re = 0.05` での圧力差に直した値(Stokes 流れなので比例)を返す。

function duct_pressure_driven(file, N; m = 3, ν = 1 / 6, Re = 0.02, dpguess = 120.0, T = Float32,
                              backend = MetalBackend(), interpolated = true, tol = 2e-4, check = 100, verbose = false)
    t0 = time()
    r = N / 2
    cs = [SVector{3,Float64}(parse.(Float64, split(l))) * N .+ 2r for l in eachline(file)]
    dims = ((m + 2) * N, m * N + 2, m * N + 2)
    shape = DuctPack(SpherePack(cs, r, Float64((m + 4) * N)), Float64(N), Float64(m * N))
    Δρ = 3 * dpguess * Re / 0.05 * ν^2 / N^2
    ## 圧力は充填の部分(長さ m)でだけ下がると見る
    ρ0(i, j, k) = 1 + Δρ * (0.5 - clamp((i - 0.5 - N) / (m * N), 0, 1))
    grid = Grid(dims; origin = (0.0, -1.0, -1.0), spacing = 1.0)
    sim = Simulation(D3Q19(), dims; collision = TRT(ν = ν), T, backend, shape, grid, interpolated, density = ρ0,
                     density_bc = (i, j, k) -> i == 1 ? 1 + Δρ / 2 : i == dims[1] ? 1 - Δρ / 2 : nothing)
    setup = time() - t0
    ## 質量の流量を充填の内側の全断面で平均する(定常では断面によらない)
    inner = (N+1):((m + 1) * N)
    flux(s) = sum(Float64.(Array(density(s))[inner, :, :]) .* Float64.(Array(velocity(s))[inner, :, :, 1])) /
              (length(inner) * (m * N)^2)
    step!(sim, 2)
    t0, U = time(), 0.0
    while sim.nsteps < 40_000
        step!(sim, check)
        new = flux(sim)
        verbose && @printf("   %6d  %.6g\n", sim.nsteps, 0.05 / (new * N / ν) * Δρ / 3 * N^2 / ν^2)
        done = abs(new - U) < tol * abs(new)
        U = new
        done && break
    end
    wall = time() - t0
    p = 0.05 / (U * N / ν) * Δρ / 3 * N^2 / ν^2
    @printf("pressure-driven N = %2d %-7s %s %s  dp = %.3f  Re = %.3f  steps %5d  setup %5.1f s  run %5.1f s\n",
            N, interpolated ? "interp" : "halfway", T, nameof(typeof(backend)), p, U * N / ν, sim.nsteps, setup, wall)
    flush(stdout)
    return p
end

# ## ここまでの結果(球 32 個、`3D × 3D` の管、2026-12-25、Apple M2、1 回の測定)
#
# `U = 0.05`(`ν = D = 1`)に直した圧力差。CPU、倍精度、4 スレッドまたは 4 プロセス。
#
# | コード(圧力差で流す) | 格子 | 圧力差 | 準備 / 格子作り | 計算 |
# |---|---|---|---|---|
# | LBM、補間壁 | N = 12 | 110.67 | 0.6 s | 1.7 s |
# | LBM、補間壁 | N = 16 | 114.55 | 1.0 s | 5.6 s |
# | OpenFOAM | 25.6 万セル | 109.74 | 16 s | 17 s |
# | OpenFOAM | 44.7 万セル | 113.79 | 32 s | 21 s |
# | OpenFOAM | 73.4 万セル | 114.51 | 35 s | 96 s |
#
# - LBM の N = 24(Metal、単精度)は 117.62。正しい値はまだ決めていない。
# - 流入の速度を決めると LBM は約 13,000 ステップかかる。圧力差で流すと 900〜1,400 ステップ。
# - 速度を決めた LBM の圧力差(N = 12 で 116.2)は高めに出る。管の圧力の分だけ入口の密度が上がり(N = 12 で約 7 %)、
#   質量の流量が増えるため、と見積もった。OpenFOAM では2つの流し方の差は 0.4 % 以内。
# - この表の OpenFOAM の計算時間は長すぎる。流量は 20〜50 回の反復で 0.1 % 以内に落ち着くのに、80〜210 回まで回していた。
# - 設定を調整し、球を 90 個に増やした本測定は `benchmark/openfoam/run_porous.jl`、結果は `benchmark/README.md` にある。
#   同じ圧力差で比べると、格子作りを含めて LBM が 7〜10 倍速く、計算だけならほぼ同じ。
