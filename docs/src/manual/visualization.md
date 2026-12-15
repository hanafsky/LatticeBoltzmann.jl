```@meta
CurrentModule = LatticeBoltzmann
```

# Visualization

Loading [Makie](https://docs.makie.org) draws the fields of a simulation in a few lines,
without leaving Julia. The plotting code lives in a package extension
(`LatticeBoltzmannMakieExt`), so LatticeBoltzmann itself does not depend on Makie; the
extension is loaded as soon as a Makie backend is: CairoMakie for files (PNG, SVG, PDF, GIF,
MP4) and GLMakie for an interactive window. For ParaView, write the fields with
[`write_vti`](@ref) instead.

```@example viz
using LatticeBoltzmann, CairoMakie
using LatticeBoltzmann: Sphere, density   # see "Names exported by both packages" below
CairoMakie.activate!(type = "png")        # hide
nothing # hide
```

What there is:

| | |
|---|---|
| [`fieldplot`](@ref) | a field as a heatmap, with the solid nodes in a flat colour, the outline of `shape`, physical axes from `grid`, and slices of 3D objects |
| `heatmap(sim, :speed)`, `contour`, `contourf`, `surface` | Makie's own plots of a 2D field |
| `volume(sim, :speed)`, `contour(sim, :q_criterion; levels)` | volume rendering and isosurfaces of a 3D field (GLMakie) |
| `mesh(geometry)`, `wireframe(geometry)` | the triangles of a [`TriangleMesh`](@ref), a [`CADGeometry`](@ref) or one of its regions |
| [`animate!`](@ref) | run the simulation and draw it every few steps, live or into a video |

The fields are those of [`field_values`](@ref): `:speed`, `:ux`, `:uy`, `:uz`, `:vorticity`,
`:q_criterion`, `:density`, `:pressure` for a [`Simulation`](@ref), `:scalar` for a
[`ScalarField`](@ref), `:phase` for a [`PhaseField`](@ref) or [`TwoPhase`](@ref). All are in
lattice units.

## A field with walls and a shape

A [`Simulation`](@ref) keeps neither its `grid` nor its `shape`, so pass them again to draw
the axes in physical coordinates and the outline of the shape. Here a cylinder in a channel,
20 nodes across the diameter:

```@example viz
N = 20
grid = Grid((11N, 4N + 2); origin = (0.0, -0.05), spacing = 1 / N)
cylinder = Sphere((2.0, 2.0), 0.5)
walls(i, j) = j == 1 || j == 4N + 2
inflow(i, j) = i == 1 && !walls(i, j) ? (0.05, 0.0) : nothing
outflow(i, j) = i == 11N && !walls(i, j) ? 1.0 : nothing
sim = Simulation(D2Q9(), size(grid); collision = TRT(ν = 0.01), grid, shape = cylinder,
                 solid = walls, velocity_bc = inflow, density_bc = outflow,
                 velocity = (i, j) -> walls(i, j) ? (0.0, 0.0) : (0.05, 0.0))
step!(sim, 3000)

fig = Figure(size = (800, 520))
ax1 = Axis(fig[1, 1]; aspect = DataAspect(), title = "speed")
p1 = fieldplot!(ax1, sim, :speed; grid, shape = cylinder)
Colorbar(fig[1, 2], p1)
ax2 = Axis(fig[2, 1]; aspect = DataAspect(), title = "vorticity")
p2 = fieldplot!(ax2, sim, :vorticity; grid, shape = cylinder, colormap = :balance,
                colorrange = (-0.02, 0.02))
Colorbar(fig[2, 2], p2)
fig
```

`fieldplot` takes the attributes of a heatmap (`colormap`, `colorrange`, `colorscale`,
`lowclip`, `highclip`, `interpolate`) and its own: `solidcolor` for the solid nodes,
`shapecolor` and `shapewidth` for the outline. The outline is the zero level of the SDF
(sampled `shaperesolution = 4` times per node); the solid nodes, drawn in grey, are where the
lattice puts the wall.

Without `grid`, the axes are in lattice units: node `i` lies at `i - 1/2` and the domain
spans `0` to `n`, as for a `Simulation` built without `grid`. Makie's own plots work the same
way, with the solid nodes as `NaN` (drawn in `nan_color`):

```@example viz
fig = Figure(size = (800, 260))
heatmap(fig[1, 1], sim, :pressure; axis = (; aspect = DataAspect()), nan_color = :gray70)
contourf(fig[1, 2], sim, :speed; levels = 8, axis = (; aspect = DataAspect()))
fig
```

## Live drawing and videos

[`animate!`](@ref) runs the simulation for a number of steps and redraws every `every` steps.
With `path` it writes a video or a GIF (any backend); without `path` it draws live in the
window of an interactive backend such as GLMakie. It returns the figure:

```@example viz
gif = joinpath(mktempdir(), "vorticity.gif")
animate!(sim, 400; every = 40, field = :vorticity, path = gif, grid, shape = cylinder,
         colormap = :balance, colorrange = (-0.02, 0.02), figure = (; size = (800, 330)))
```

Give `colorrange` so that the colours do not change from frame to frame. When a step
involves more than one object, pass a function that advances the computation by `n` steps,
here a dye carried by the flow:

```@example viz
dye = ScalarField(sim; κ = 0.002, initial = (i, j) -> (i - 15)^2 + (j - 30)^2 < 36 ? 1.0 : 0.0)
animate!(dye, 600; every = 60, path = joinpath(mktempdir(), "dye.mp4"), grid,
         shape = cylinder, colorrange = (0, 1), figure = (; size = (800, 330))) do n
    for _ in 1:n
        step!(sim)
        step!(dye, sim)
    end
end
```

`animate!` is a thin layer over Makie's observables. To build your own layout, wrap the
simulation in an `Observable`, plot it, and `notify` it after each batch of steps:

```julia
obs = Observable(sim)
fig, ax, p = fieldplot(obs, :vorticity; grid, shape = cylinder, colorrange = (-0.02, 0.02))
record(fig, "vorticity.mp4", 1:100) do _
    step!(sim, 20)
    notify(obs)
end
```

The fields are copied to the host only when the plot is redrawn, so a simulation on a GPU
(`backend = MetalBackend()` or `CUDABackend()`) runs at full speed between frames.

## Three dimensions

A 3D object is drawn one plane at a time: `slice = (axis, index)` picks the plane normal to
`axis` (1, 2, 3 or `:x`, `:y`, `:z`) through the node `index`. The default is the middle of
the last axis. The outline of a triangle mesh is where its triangles cross the plane.

```@example viz
geom = read_geometry(joinpath(pkgdir(LatticeBoltzmann), "test", "data", "channel_cylinder"))
grid3 = Grid(geom; spacing = 0.02)
inlet = region_nodes(geom, grid3, "inlet")
outlet = region_nodes(geom, grid3, "outlet")
channel = Simulation(D3Q19(), size(grid3); collision = TRT(ν = 0.01), shape = geom, grid = grid3,
                     velocity = (I...) -> (0.04, 0, 0),
                     velocity_bc = (I...) -> inlet[I...] ? (0.04, 0, 0) : nothing,
                     density_bc = (I...) -> outlet[I...] ? 1 : nothing)
step!(channel, 1500)

fig = Figure(size = (800, 560))
z = LatticeBoltzmann.node_coordinates(grid3)[3]
k = argmin(abs.(z .- 0.1))                 # the nodes closest to the mid-plane z = 0.1
ax = Axis(fig[1, 1]; aspect = DataAspect(), title = "speed in the plane z = $(round(z[k]; digits = 3))")
p = fieldplot!(ax, channel, :speed; grid = grid3, shape = geom, slice = (:z, k))
Colorbar(fig[1, 2], p)
ax3 = Axis3(fig[2, 1:2]; aspect = :data, azimuth = -0.4π, elevation = 0.15π)
for r in geom.regions
    mesh!(ax3, r; color = r.kind === :inlet ? :steelblue : r.kind === :outlet ? :tomato :
                          r.name == "cylinder" ? :gray50 : (:gray85, 0.3))
end
fig
```

`mesh` draws the triangles as they are, with one normal per triangle so that the edges of
the parts stay sharp. There is no surface reconstruction and no dependency on Meshing.jl.

Isosurfaces and volume rendering use Makie's `contour` and `volume` on the 3D field, which
only GLMakie (and WGLMakie) can draw; CairoMakie leaves the panel empty. A vortex core is
where the Q-criterion ([`q_criterion`](@ref)) is positive, so an isosurface at a small
positive value shows the vortices:

```julia
using GLMakie
q = q_criterion(channel)
fig = Figure()
ax = Axis3(fig[1, 1]; aspect = :data)
contour!(ax, channel, :q_criterion; levels = [0.05 * maximum(q)], alpha = 0.6)
GLMakie.volume(channel, :speed; algorithm = :mip)   # maximum intensity projection
```

The volumes span the domain `0` to `n` along each axis (lattice units), with the solid nodes
set to 0. For a [`DistributedSimulation`](@ref), [`gather`](@ref) the fields to one rank first.

## Names exported by both packages

Makie exports `density`, `volume`, `Sphere` and `Box` too. After
`using LatticeBoltzmann, CairoMakie` these names are ambiguous, and Julia asks you to qualify
them. Import the ones you use from LatticeBoltzmann explicitly, and call Makie's versions
through the backend:

```julia
using LatticeBoltzmann, CairoMakie
using LatticeBoltzmann: Sphere, Box, density, volume
CairoMakie.volume(channel, :speed)       # Makie's volume plot
CairoMakie.density(randn(100))           # Makie's density plot
```

## Other plotting packages

The plots above take their data from functions of LatticeBoltzmann that do not depend on
Makie: [`field_values`](@ref) (a field by name, with `NaN` at solid nodes),
[`vorticity`](@ref) and [`q_criterion`](@ref). Any plotting package can use them:

```@example viz
ω = field_values(sim, :vorticity)
(size(ω), count(isnan, ω), extrema(filter(!isnan, ω)))
```
