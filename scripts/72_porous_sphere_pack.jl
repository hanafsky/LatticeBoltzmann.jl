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
