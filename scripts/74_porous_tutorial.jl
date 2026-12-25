# # チュートリアル「多孔質の透過率」の数値(docs/src/tutorials/permeability.md)
#
# 周期的な立方体(一辺 `3D`)に、一部が重なる直径 `D` の球をランダムに詰める。体積力で流し、透過率 `k = ν U / g` を求める。
# 壁の3方式と格子の細かさ、粘性、0/1 の配列(CT 画像の代わり)から始めた場合を比べる。

using LatticeBoltzmann, Metal, Printf, Random
using LatticeBoltzmann: SVector

struct Grains <: LatticeBoltzmann.AbstractShape{3}
    centers::Vector{SVector{3,Float64}}
    width::Float64
end

## 周期の向こう側の球も含めた、最も近い球の表面までの距離
function LatticeBoltzmann.sdf(s::Grains, x::SVector{3})
    d2 = minimum(s.centers) do c
        r = x - c
        r -= s.width * round.(r / s.width)
        sum(abs2, r)
    end
    return sqrt(d2) - 0.5
end

function random_grains(width, count; gap = 0.8, seed = 1)
    rng, grains = Xoshiro(seed), Grains(SVector{3,Float64}[], width)
    for _ in 1:1_000_000
        length(grains.centers) == count && return grains
        x = width * rand(rng, SVector{3,Float64})
        (isempty(grains.centers) || LatticeBoltzmann.sdf(grains, x) + 0.5 >= gap) && push!(grains.centers, x)
    end
    error("only $(length(grains.centers)) grains fit")
end

## `solid`: 形、または 0/1 の配列。返すのは `k / Δx²`、空隙率、ステップ数
function permeability(; ν = 1 / 6, g = 1e-6, T = Float32, backend = MetalBackend(), dims, kwargs...)
    sim = Simulation(D3Q19(), dims; collision = TRT(ν = ν), force = (g, 0, 0), T, backend, kwargs...)
    U = 0.0
    while sim.nsteps < 100_000
        step!(sim, 200)
        new = sum(Float64, view(velocity(sim), :, :, :, 1)) / prod(dims)
        done = abs(new - U) < 1e-4 * abs(new)
        U = new
        done && return (; k = ν * U / g, porosity = count(!, issolid(sim)) / prod(dims), steps = sim.nsteps, U)
    end
    error("not converged")
end

function report()
    W = 3
    grains = random_grains(W, 30)
    grid(N) = Grid((W * N, W * N, W * N); spacing = 1 / N)
    walls = ("halfway" => (; interpolated = false), "default" => (;), "central" => (; wall_interpolation = CentralInterpolation()))
    for N in (8, 12, 16, 24, 32, 48), (name, kw) in walls
        t = @elapsed r = permeability(; dims = size(grid(N)), shape = grains, grid = grid(N), kw...)
        @printf("N = %2d  %-8s k/D² = %.4e  porosity %.4f  steps %5d  %5.1f s  Re = %.1e\n", N, name, r.k / N^2, r.porosity, r.steps, t, r.U * N * 6)
        flush(stdout)
    end
    for ν in (0.02, 0.5), (name, kw) in walls
        r = permeability(; ν, dims = size(grid(12)), shape = grains, grid = grid(12), kw...)
        @printf("N = 12 ν = %.2f %-8s k/D² = %.4e\n", ν, name, r.k / 144)
    end
    ## CPU の倍精度との比較
    r = permeability(; T = Float64, backend = CPU(), dims = size(grid(12)), shape = grains, grid = grid(12), wall_interpolation = CentralInterpolation())
    @printf("N = 12 central, CPU Float64: k/D² = %.4e\n", r.k / 144)
    ## 0/1 の配列から: 画素の数を固定し、1画素を m³ 個の節点に分ける
    for N in (8, 16, 32), m in (1, 2, 3)      # N m > 48 は省く
        N * m <= 48 || continue
        image = solid_mask(grains, grid(N))
        solid = repeat(image; inner = (m, m, m))
        r = permeability(; dims = size(solid), solid)
        @printf("image N = %2d, %d nodes per voxel: k/D² = %.4e  porosity %.4f\n", N, m, r.k / (N * m)^2, r.porosity)
    end
    ε = count(!, solid_mask(grains, grid(48))) / (W * 48)^3
    @printf("Kozeny-Carman: %.3e\n", ε^3 / (180 * (1 - ε)^2))
end

if abspath(PROGRAM_FILE) == @__FILE__
    report()
end

# ## 結果(2026-12-26、Apple M2、Metal、単精度)。`k/D² × 10³`
#
# | N | halfway | 既定の補間壁 | CentralInterpolation |
# |---|---|---|---|
# | 8 | 1.844 | 2.255 | 1.794 |
# | 12 | 1.695 | 1.958 | 1.724 |
# | 16 | 1.666 | 1.863 | 1.720 |
# | 24 | 1.678 | 1.800 | 1.730 |
# | 32 | 1.674 | 1.773 | 1.732 |
# | 48 | 1.686 | 1.756 | 1.737 |
#
# - N = 12 で ν = 0.02 / 1/6 / 0.5: 既定 1.754 / 1.958 / 2.360、CentralInterpolation は 1.724 のまま。CPU の倍精度でも同じ値。
# - 0/1 の配列では、1画素を 1、2、3 節点に分けると N = 8 で 1.844 / 1.376 / 1.236、N = 16 で 1.666 / 1.430 / 1.352。
#   細かくすると階段状の形の値に近づき、元の球の値から離れる。
# - 配列を 3 画素の移動平均でならし、値 0.5 の面を補間壁にする方法も試した。1画素1節点で +19 %(N = 8)、+8 %(N = 16)、
#   +5 %(N = 24)と高く、配列をそのまま使うより悪かった(狭い隙間の形が変わるためと見ている)。
