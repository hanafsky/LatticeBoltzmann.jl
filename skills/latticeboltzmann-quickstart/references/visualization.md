# Plots with Makie

The plotting functions are in a package extension: they work once a Makie backend is loaded
(`using CairoMakie` for files, `using GLMakie` for a live window). Without one, `fieldplot`
raises a `MethodError` that says to load a backend. The full guide is the "Visualization" page of the
manual.

```julia
using LatticeBoltzmann, CairoMakie
using LatticeBoltzmann: Sphere, density   # Makie exports Sphere, Box, density and volume too

grid = Grid((200, 80); spacing = 0.05)
cylinder = Sphere((2.0, 2.0), 0.5)
sim = Simulation(D2Q9(), size(grid); collision = TRT(ν = 0.01), grid, shape = cylinder,
                 force = (1e-5, 0))
step!(sim, 2000)

fig, ax, p = fieldplot(sim, :vorticity; grid, shape = cylinder, colormap = :balance)
save("vorticity.png", fig)
animate!(sim, 1000; every = 20, field = :speed, grid, shape = cylinder,
         colorrange = (0, 0.1), path = "speed.mp4")
```

- `fieldplot(obj, name; grid, shape, slice)`: a heatmap of the field, solid nodes grey, the outline
  of `shape`. A `Simulation` keeps neither `grid` nor `shape`: pass them again for physical axes
  and the outline. For 3D, `slice = (:z, k)` picks the plane (default: the middle of the last axis).
- Names (`field_values`): `:speed`, `:ux`, `:uy`, `:uz`, `:vorticity`, `:q_criterion`, `:density`,
  `:pressure` for a `Simulation`; `:scalar` for a `ScalarField`; `:phase` for a `PhaseField` or
  `TwoPhase`. All in lattice units.
- `heatmap(sim, :speed)`, `contourf(sim, :speed)`: Makie's own plots, axes in lattice units.
- 3D: `contour(sim, :q_criterion; levels = [q0])` (isosurfaces) and `volume` need GLMakie;
  CairoMakie draws nothing for them. `mesh(geom)` draws a `CADGeometry` or `TriangleMesh`.
- `animate!(obj, nsteps; every, path)`: video or GIF with `path`, a live window (GLMakie) without.
  Give `colorrange`, or the colours change every frame. For a coupled field, pass the stepping:
  `animate!(field, n) do k; ...; end` where the block advances `k` steps.
- Own layouts: `obs = Observable(sim)`, `fieldplot(obs, :speed)`, then `step!(sim, n)` and
  `notify(obs)` redraws. Fields are copied from the GPU only when redrawn.
- Without Makie: `field_values(sim, :vorticity)` (solid nodes `NaN`), `vorticity(sim)`,
  `q_criterion(sim)` give the arrays for any plotting package.
