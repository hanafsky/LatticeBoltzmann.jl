# Plots with Makie

The plotting functions are in a package extension: they work once a Makie backend is loaded
(`using CairoMakie` for files, `using GLMakie` for a live window). Without one, `fieldplot`
raises a `MethodError` that says to load a backend. The full guide is the "Visualization with
Makie" page of the manual; Plots.jl has an extension too (`heatmap(sim, :vorticity)`, `gif`) with
the same quantities and keywords.

```julia
using LatticeBoltzmann, CairoMakie
using LatticeBoltzmann: Sphere, density   # Makie exports Sphere, Box, density and volume too

grid = Grid((200, 80); spacing = 0.05)
cylinder = Sphere((2.0, 2.0), 0.5)
sim = Simulation(D2Q9(), size(grid); collision = TRT(ν = 0.01), grid, shape = cylinder,
                 force = (1e-5, 0))
step!(sim, 2000)

fig, ax, p = fieldplot(sim, :vorticity; coordinates = grid, outline = cylinder)
save("vorticity.png", fig)
animate!(sim, :speed; frames = 50, every = 20, coordinates = grid, outline = cylinder,
         colorrange = (0, 0.1), path = "speed.mp4")
```

- `fieldplot(source, name; coordinates, outline, slice)` draws what `field2d` returns: a heatmap,
  solid nodes grey, the outline of the bodies. A `Simulation` keeps neither `grid` nor `shape`: pass
  them again as `coordinates = grid` (physical axes) and `outline = shape` (default `true`: the
  outline of the solid nodes). For 3D, `slice = 3 => k` picks the plane (default: the middle plane
  normal to z); `outline` can then be a `CADGeometry` or `TriangleMesh`.
- Names (as in `field2d`): `:speed`, `:ux`, `:uy`, `:uz`, `:vorticity`, `:density`, `:pressure` for
  a `Simulation` or `TwoPhase`; `:scalar` for a `ScalarField`, `PhaseField` or `TwoPhase`. Lattice
  units. The vorticity is drawn with the colour map `:balance`, centred on zero.
- `heatmap(sim, :speed)`, `contourf(sim, :speed)`: Makie's own plots, axes in node indices.
- 3D: `contour(sim, :q_criterion; levels = [q0])` (isosurfaces) and `volume(sim, :vorticity)` need
  GLMakie; CairoMakie draws nothing for them. With CairoMakie, use
  `mesh(isosurface(q_criterion(sim), grid; level = q0))`. `mesh(geom)` draws a `CADGeometry`.
- `animate!(source, name; frames, every, path)` (the arguments of `gif` of the Plots extension):
  video or GIF with `path`, a live window (GLMakie) without. Give `colorrange`, or the colours change
  every frame. For a coupled field, pass the stepping:
  `animate!(dye, :scalar; frames) do dye; ...; end` where the block advances to the next frame.
- Own layouts: `obs = Observable(sim)`, `fieldplot(obs, :speed)`, then `step!(sim, n)` and
  `notify(obs)` redraws. Fields are copied from the GPU only when redrawn.
- Without a plotting package: `field2d(sim, :vorticity)` (plain arrays, solid nodes `NaN`) and
  `q_criterion(sim)`.
