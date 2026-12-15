# Visualization with Plots.jl

Loading [Plots.jl](https://docs.juliaplots.org) next to LatticeBoltzmann.jl activates the package
extension `LatticeBoltzmannPlotsExt`. It draws 2D fields (and planes of 3D fields) as heatmaps,
outlines the bodies, and writes GIFs while the simulation runs. Plots is not a dependency of the
package: add it to your own environment (`] add Plots`).

The examples on this page are not run when the documentation is built. The Makie extension draws
the same quantities with the same keywords ([Visualization with Makie](@ref)).

## A field as a heatmap

```julia
using LatticeBoltzmann, Plots

nx, ny = 200, 50
grid = Grid((nx, ny); spacing = 1e-3)        # 1 mm between nodes
cylinder = Sphere((0.05, 0.026), 0.005)
sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.0075), shape = cylinder, grid,
                 solid = (i, j) -> j == 1 || j == ny,
                 velocity_bc = (i, j) -> i == 1 && 1 < j < ny ? (0.05, 0.0) : nothing,
                 density_bc = (i, j) -> i == nx && 1 < j < ny ? 1.0 : nothing,
                 velocity = (i, j) -> (0.05, 0.0))
step!(sim, 6000)

heatmap(sim, :vorticity; coordinates = grid, outline = cylinder, size = (900, 300))
```

The second argument names the quantity:

| name | quantity | sources |
|---|---|---|
| `:speed` (default for a `Simulation`) | magnitude of the velocity | `Simulation`, `TwoPhase` |
| `:ux`, `:uy`, `:uz` | a component of the velocity | `Simulation`, `TwoPhase` |
| `:vorticity` | `∂u_y/∂x - ∂u_x/∂y` (central differences) | `Simulation`, `TwoPhase` |
| `:density` | `ρ` | `Simulation`, `TwoPhase` |
| `:pressure` | `(ρ - 1)/3`, or `pressure(tp)` | `Simulation`, `TwoPhase` |
| `:scalar` (default for the others) | the scalar or the phase field | `ScalarField`, `PhaseField`, `TwoPhase` |

All values are in lattice units. Solid nodes are left blank. The vorticity is drawn with a
diverging colour map centred on zero; pass `clims` to fix the range.

Keywords of the recipe:

- `coordinates = grid`: physical axes from a [`Grid`](@ref) (usually the one given to
  `Simulation`). Without it the axes are the node indices `i`, `j`.
- `outline`: `true` (default) outlines the solid nodes, halfway between solid and fluid nodes where
  the walls of halfway bounce-back lie; `outline = shape` draws the surface of an `AbstractShape`
  (the zero level of its SDF) instead; `false` draws no outline.
- `slice = axis => index`: for a 3D source, the plane through node `index` normal to `axis`
  (default: the middle plane normal to the third axis). The vorticity is then the component normal
  to the plane.

The recipe cannot take the names `grid` and `shape` that `Simulation` uses: Plots reads `grid` as the
grid lines of the axes and `shape` as `markershape` before a recipe sees them. Any other Plots
attribute works as usual (`size`, `clims`, `color`, `title`, ...), and so do other series types:
`contourf(sim, :pressure)`, `plot(field)` for a `ScalarField`.

## GIFs while the simulation runs

```julia
gif(sim, :vorticity, "vorticity.gif"; frames = 40, every = 50, fps = 15,
    coordinates = grid, outline = cylinder, clims = (-0.02, 0.02), size = (900, 300))
```

The first frame is the current state, and `step!(sim, every)` runs between frames (with Plots'
`@animate`). For anything other than plain stepping, pass a function that advances the state, for
example a scalar carried by the flow:

```julia
field = ScalarField(sim; κ = 0.01, initial = (i, j) -> 20 < i < 30 && 20 < j < 32 ? 1.0 : 0.0)
gif(field, :scalar, "scalar.gif"; frames = 60, coordinates = grid, outline = cylinder) do field
    for _ in 1:50
        step!(sim)
        step!(field, sim)
    end
end
```

For full control, write the loop yourself with `@animate` and `heatmap`.

## The data without drawing

[`field2d`](@ref) returns what the recipe draws, as plain arrays: the node coordinates `x` and `y`,
the `values` (first index along `x`, `NaN` at solid nodes), the solid nodes, the outline as a
level set, and the labels. Use it to draw with another package or to post-process a plane.

```julia
d = field2d(sim, :vorticity; coordinates = grid)
contour(d.x, d.y, permutedims(d.values))    # Plots wants z[y, x]
```

## `density` in Plots and in LatticeBoltzmann.jl

Plots exports a function `density` too. After `using LatticeBoltzmann, Plots`, call
`LatticeBoltzmann.density(sim)` (or `field2d(sim, :density)`) instead of `density(sim)`, or load
only the names you use from Plots: `using Plots: heatmap, gif, plot`.
