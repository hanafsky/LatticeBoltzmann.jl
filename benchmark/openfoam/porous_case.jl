# Sintered sphere pack in a square duct, driven by a pressure difference: the geometry and the LBM side of the
# comparison with OpenFOAM (issue #223). Lengths are in sphere diameters D.
#
# The duct has a cross-section `width × width` and runs from x = -1 to x = width + 1. The spheres sit between x = 0 and
# x = width; neighbours are at least 0.8 D apart, so many of them overlap and form necks. The table of centers
# is the whole geometry, and both codes read it.

using LatticeBoltzmann, Random, StaticArrays
using LatticeBoltzmann: AbstractShape

"Place spheres at random, at least `gap` apart, until there are `count` or `tries` positions have been drawn."
function sphere_centers(width, count; gap = 0.8, seed = 1, tries = 20_000_000)
    rng, centers = Xoshiro(seed), SVector{3,Float64}[]
    for _ in 1:tries
        length(centers) == count && break
        c = SVector(0.5 + rand(rng) * (width - 1), rand(rng) * width, rand(rng) * width)
        all(o -> sum(abs2, c - o) >= gap^2, centers) && push!(centers, c)
    end
    return centers
end

read_centers(file) = [SVector{3,Float64}(parse.(Float64, split(l))) for l in eachline(file) if !startswith(l, "#")]

"""
The solid of the case, as a signed distance in units of D: the spheres (sorted into cells of width 1/2, so that a
point only looks at its neighbourhood) and the duct walls. Sign and surface are exact; far from every sphere the
distance returned is smaller than the true one, which `sdf` allows.
"""
struct SpherePackDuct <: AbstractShape{3}
    centers::Vector{SVector{3,Float64}}
    width::Float64
    cells::Dict{NTuple{3,Int},Vector{Int}}
end

function SpherePackDuct(centers, width)
    cells = Dict{NTuple{3,Int},Vector{Int}}()
    for (k, c) in enumerate(centers)
        push!(get!(() -> Int[], cells, Tuple(floor.(Int, 2c))), k)
    end
    return SpherePackDuct(centers, width, cells)
end

function LatticeBoltzmann.sdf(s::SpherePackDuct, x::SVector{3})
    p = SVector{3,Float64}(x)
    walls = min(p[2], p[3], s.width - p[2], s.width - p[3])
    cell, d2 = Tuple(floor.(Int, 2p)), 0.5^2 + 0.25
    for O in CartesianIndices((-1:1, -1:1, -1:1))
        for k in get(s.cells, cell .+ Tuple(O), ())
            d2 = min(d2, sum(abs2, p - s.centers[k]))
        end
    end
    return min(walls, sqrt(d2) - 0.5)
end

"""
    porous_lbm(centers, width, N; ...)

The LBM simulation with `N` cells per diameter, and a function that returns the pressure drop at the current flow rate,
in units of `ν U / D` with `U` the mean velocity over the cross-section. `dp` is a guess of this number; it only
sets the applied density difference (the pack of 90 spheres has about 6500, so its Reynolds number is about 0.008).
`interpolated` is `true` (`BouzidiInterpolation`), `false` (halfway walls) or `:central` (`CentralInterpolation`).
"""
function porous_lbm(centers, width, N; T = Float64, backend = CPU(), interpolated = true, ν = 1 / 6, Re = 0.02, dp = 2400.0)
    h = 1 / N
    ## one layer of solid nodes for the duct walls
    dims = ((width + 2) * N, width * N + 2, width * N + 2)
    grid = Grid(dims; origin = (-1.0, -h, -h), spacing = h)
    Δρ = 3 * dp * Re * ν^2 / N^2
    ## the initial pressure falls linearly over the pack
    start(i, j, k) = 1 + Δρ * (0.5 - clamp(((i - 0.5) * h - 1) / width, 0, 1))
    sim = Simulation(D3Q19(), dims; collision = TRT(ν = ν), T, backend, grid, interpolated = interpolated !== false,
                     wall_interpolation = interpolated === :central ? CentralInterpolation() : BouzidiInterpolation(),
                     shape = SpherePackDuct(centers, Float64(width)), density = start,
                     density_bc = (i, j, k) -> i == 1 ? 1 + Δρ / 2 : i == dims[1] ? 1 - Δρ / 2 : nothing)
    ## The mass flow is averaged over all cross-sections of the pack; in the steady state it is the same in each
    pack = (N+1):((width + 1) * N)
    function drop()
        ρ, u = Array(density(sim)), Array(velocity(sim))
        flow = sum(Float64(ρ[i, j, k]) * Float64(u[i, j, k, 1]) for i in pack, j in axes(ρ, 2), k in axes(ρ, 3)) /
               (length(pack) * (width * N)^2)
        return Δρ / 3 * N / (ν * flow)
    end
    return sim, drop
end
