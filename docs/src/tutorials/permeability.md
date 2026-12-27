```@meta
CurrentModule = LatticeBoltzmann
```

# Permeability of a porous medium

Slow flow through a porous medium follows Darcy's law: the mean velocity over the whole cross-section (the superficial velocity) is

```math
U = \frac{k}{\mu} \frac{\Delta p}{L},
```

with the permeability ``k``, an area that depends only on the geometry of the pores. This page computes ``k`` for a pack of sintered grains, checks the resolution, converts the result to
physical units, and shows the same for a 3D image such as a segmented CT scan. No mesh is needed: a function that tells how far a point is from the solid, or an array of solid voxels, is enough.

## The geometry

The pack is a periodic cube of width 3 (in grain diameters) with 30 spheres at random positions. Neighbours may come as close as 0.8 diameters, so many of them overlap and form necks. Any
geometry can be described by a type with a method of [`sdf`](@ref), the signed distance to the surface, negative inside the solid:

```@example perm
using LatticeBoltzmann, Random, Printf
using LatticeBoltzmann: SVector

struct Grains <: LatticeBoltzmann.AbstractShape{3}
    centers::Vector{SVector{3,Float64}}
    width::Float64
end

function LatticeBoltzmann.sdf(s::Grains, x::SVector{3})
    d2 = minimum(s.centers) do c
        r = x - c
        r -= s.width * round.(r / s.width)      # the nearest periodic image
        sum(abs2, r)
    end
    return sqrt(d2) - 0.5
end

function random_grains(width, count; gap = 0.8, seed = 1)
    rng, grains = Xoshiro(seed), Grains(SVector{3,Float64}[], width)
    while length(grains.centers) < count
        x = width * rand(rng, SVector{3,Float64})
        free = isempty(grains.centers) || LatticeBoltzmann.sdf(grains, x) + 0.5 >= gap
        free && push!(grains.centers, x)
    end
    return grains
end

grains = random_grains(3, 30)
nothing # hide
```

(The loop does not end if you ask for more grains than fit.) For a single body or a CAD part, use the built-in shapes or a triangle mesh instead; see [Boundaries and geometry](@ref).

## The flow

A uniform body force `g` along `x` replaces the pressure gradient. In lattice units (density 1) Darcy's law then reads `U = k g / ν`, so `k = ν U / g` in units of the squared grid spacing:

```@example perm
function permeability(dims; ν = 1 / 6, g = 1e-6, kwargs...)
    sim = Simulation(D3Q19(), dims; collision = TRT(ν = ν), force = (g, 0, 0), kwargs...)
    U = 0.0
    while sim.nsteps < 100_000                  # run until U stops changing
        step!(sim, 200)
        Unew = sum(Float64, view(velocity(sim), :, :, :, 1)) / prod(dims)   # solid nodes count, with velocity 0
        converged = abs(Unew - U) < 1e-4 * abs(Unew)
        U = Unew
        converged && return (; k = ν * U / g, U, porosity = count(!, issolid(sim)) / prod(dims))
    end
    error("not converged after $(sim.nsteps) steps")
end

for N in (8, 12)                                # nodes per grain diameter
    grid = Grid((3N, 3N, 3N); spacing = 1 / N)
    r = permeability(size(grid); shape = grains, grid, wall_interpolation = CentralInterpolation())
    @printf("N = %2d: k/D² = %.3e, porosity %.3f, Re = %.0e\n", N, r.k / N^2, r.porosity, r.U * N * 6)
end
```

The pores must connect the inlet side to the outlet side: without a connected path `U` tends to 0, the relative test never holds and the function ends with the error.

Three choices matter:

- **`TRT` and `wall_interpolation = CentralInterpolation()`.** With them the permeability does not depend on the viscosity in lattice units. With the default walls it does: at `N = 12` this pack gives
  ``k/D^2`` = 1.75, 1.96 and 2.36 × 10⁻³ for `ν` = 0.02, 1/6 and 0.5, and 1.72 × 10⁻³ for all three with the central ones ([Viscosity and the wall position](@ref)).
- **`ν = 1/6`** settles quickly. A larger one settles faster still, but the velocity must stay small.
- **A small `g`.** Darcy's law holds for ``Re = U D / \nu \ll 1``. Since ``U`` grows with the square of the resolution, check `Re` on the finest grid; if it is not small, lower `g`.

## Is the grid fine enough?

Repeat the run on finer grids until the result stops changing. For this pack (`scripts/74_porous_tutorial.jl`, on the GPU of an Apple M2), ``k/D^2`` × 10³:

| Nodes per diameter | `CentralInterpolation()` | default walls | halfway (`interpolated = false`) |
|---|---|---|---|
| 8 | 1.794 | 2.255 | 1.844 |
| 12 | 1.724 | 1.958 | 1.695 |
| 16 | 1.720 | 1.863 | 1.666 |
| 24 | 1.730 | 1.800 | 1.678 |
| 32 | 1.732 | 1.773 | 1.674 |
| 48 | 1.737 | 1.756 | 1.686 |

From 12 nodes per diameter on, the central walls stay within 1 % of their value at 48 nodes (1.737). The default walls are still 1.1 % above that value at 48 nodes. The exact permeability of this pack is not known. What counts is the number of nodes across the pores, so a denser pack needs more.

Finer grids belong on a GPU: add `backend = MetalBackend()` or `CUDABackend()` to the call ([GPU backends](@ref)). The run with 24 nodes per diameter (72³ nodes) took about 3 s on the M2.

As a rough check, the Kozeny–Carman formula for packed spheres, ``k = D^2 \varepsilon^3 / (180 (1 - \varepsilon)^2)`` with the porosity ``\varepsilon``, gives 1.5 × 10⁻³ for the porosity of this pack, 0.44. It is an empirical formula for spheres that touch without
overlapping, so expect the order of magnitude, not agreement.

## Physical units

The permeability is an area: multiply `k` in lattice units by the squared grid spacing. For grains of 200 µm:

```@example perm
N = 12
grid = Grid((3N, 3N, 3N); spacing = 1 / N)
r = permeability(size(grid); shape = grains, grid, wall_interpolation = CentralInterpolation())

D = 200e-6                      # grain diameter [m]
Δx = D / N                      # grid spacing [m]
k = r.k * Δx^2                  # [m²]
darcy = 9.869233e-13            # [m²]
μ, gradient = 1.0e-3, 1000.0    # water [Pa s], pressure gradient [Pa/m]
@printf("k = %.2e m² = %.0f darcy\n", k, k / darcy)
@printf("superficial velocity at %.0f Pa/m: %.2e m/s\n", gradient, k / μ * gradient)
```

The viscosity and the density of the real fluid are not needed for `k`; they enter only through Darcy's law.

## Starting from a 3D image

A segmented CT scan is an array with one value per voxel. Pass the solid voxels as `solid`, one node per voxel. Here the "scan" is made from the same grains, with 16 voxels per diameter:

```@example perm
image = solid_mask(grains, Grid((48, 48, 48); spacing = 1 / 16))    # a Bool array, true in the solid
voxel = D / 16                                                      # voxel size [m]
r = permeability(size(image); solid = image)
@printf("k = %.2e m²\n", r.k * voxel^2)
```

- **The image limits the accuracy.** It holds a staircase instead of the smooth surface. With one node per voxel this pack gives ``k/D^2`` = 1.84, 1.67 and 1.67 × 10⁻³ for 8, 16 and 32 voxels per diameter: 6 % above and 4 % below the value of the smooth grains.
- **The grid adds a second error.** Many pores are only a few voxels wide, and one node per voxel hardly resolves the flow in them. In this pack that error raises the permeability while the staircase lowers it, so they partly cancel. Do not
  count on that for another image.
- **Splitting the voxels shows the error of the grid only.** The result converges to the permeability of the staircase, not of the grains: with 1, 2 and 3 nodes per voxel edge it falls from 1.84 to 1.38 and 1.24 × 10⁻³ for 8 voxels per diameter, and from
  1.67 to 1.43 and 1.35 × 10⁻³ for 16. To see the error of the image, compare scans of different voxel size.
- **Edges.** The domain is periodic and a scan is not, so pores that reach one face meet other pores or solid on the opposite one. Mirroring the image along the flow, `cat(image, reverse(image; dims = 1); dims = 1)`, makes the
  faces match there at twice the cost.
- **Sample size.** A small cube is not the rock. Compute several crops and compare; for the other directions, turn the force and average the
  velocity component along it (the `1` in `view(velocity(sim), :, :, :, 1)`).

### Two real rocks

`scripts/75_ct_permeability.jl` computes two segmented images that others have used: a [Fontainebleau sandstone](https://github.com/fkrzikalla/drp-benchmarks) (288 × 288 × 300 voxels of 7.5 µm) and a
[Berea sandstone](https://www.imperial.ac.uk/engineering/departments/earth-science/research/research-groups/pore-scale-modelling/micro-ct-images-and-networks/berea-sandstone/) (400³ voxels of 5.345 µm). The images are not part of this package.
Permeabilities in millidarcy, with one node per voxel and `TRT(ν = 0.01, Λ = Λ)`:

| | x | y | z | mean |
|---|---|---|---|---|
| Fontainebleau, `Λ = 3/16` (default) | 1550 | 1344 | 1614 | 1502 |
| Fontainebleau, `Λ = 0.01` | 963 | 826 | 1023 | 938 |
| published, lattice Boltzmann ([Andrä et al. 2013](https://doi.org/10.1016/j.cageo.2012.09.008)) | 1556 | 1328 | 1624 | 1503 |
| published, GeoDict (same source) | 1975 | 1693 | 2073 | 1914 |
| Berea, `Λ = 3/16` (default) | 1926 | 1833 | 1760 | 1839 |
| Berea, `Λ = 0.01` | 1436 | 1371 | 1304 | 1370 |
| published, lattice Boltzmann (Imperial College London, the page linked above) | 1360 | 1304 | 1193 | 1286 |

Other lattice Boltzmann results for the same Berea image are [1302](https://doi.org/10.3390/app13169112) and [1785](https://arxiv.org/abs/2506.09242) (one direction). The published values disagree by tens of percent, and so do
ours when only the magic parameter `Λ` changes. Agreement with one published number is therefore weak evidence: two codes can share the same error of the grid.

Splitting the voxels of a 96³ crop shows the size of that error:

| Nodes per voxel edge | Fontainebleau, `Λ = 3/16` | `Λ = 0.01` | Berea, `Λ = 3/16` | `Λ = 0.01` |
|---|---|---|---|---|
| 1 | 2801 | 2052 | 948 | 646 |
| 2 | 2381 | 1995 | 784 | 634 |
| 3 | 2182 | 1985 | 729 | 649 |
| 4 | 2138 | 1996 | 700 | 643 |

Linear extrapolation in the node spacing gives roughly 1850–2000 and 600–660 millidarcy, depending on the points used. By this estimate the default `Λ` with one node per voxel is 40–60 % too high for these staircase geometries,
and `Λ = 0.01` happens to be close to the limit without splitting.

Do not rely on that. `scripts/76_magic_parameter_pores.jl` measures the error of the permeability in small shapes, in percent; "split 3" has 3 nodes per voxel edge:

| Shape (widths in voxels) | `Λ = 0.01` | split 3 | `Λ = 3/16` | split 3 |
|---|---|---|---|---|
| straight square duct, width 1 | −95 | −5.5 | −11 | +7.5 |
| straight square duct, width 2 | −10 | −1.4 | +11 | +2.4 |
| staircase duct at 45°, width 2 | −63 | +3 | +158 | +54 |
| staircase duct at 45°, width 3 | −45 | +8 | +87 | +32 |
| rooms of width 3, necks of width 1 | −21 | 0 | +349 | +53 |
| rooms of width 4, necks of width 2 | −29 | +1 | +75 | +18 |
| rooms of width 6, necks of width 2 | −27 | +1 | +82 | +19 |

The straight ducts are compared with the exact solution, the others with an extrapolation from finer grids. That reference is uncertain too: extrapolating with one `Λ` or the other changes it by 3–17 %. The default `Λ` overestimates the flow around corners, while `Λ = 0.01` without splitting underestimates
the permeability of all these shapes and nearly closes a straight duct of one node.

For a CT image we therefore suggest `collision = TRT(ν = 0.01, Λ = 0.01)` with 3 nodes per voxel edge: `repeat(image; inner = (3, 3, 3))`, and a third of the voxel size.
Two nodes were enough for the two rock crops above, where the result changes by about 2 % between 2 and 4 nodes, but still gave 22–26 % too little in the narrowest shapes of the table.
This rests on two rocks and a few simple shapes, so compare 2 and 3 nodes on a crop of your own image. That checks the error of the grid, not the error of the image.

## How it compares

On a pack of 90 such grains in a duct, this package needed less time than OpenFOAM to reach the same pressure drop, mainly because there is nothing to mesh; the numbers and their limits are in
[Compared with OpenFOAM](@ref).
