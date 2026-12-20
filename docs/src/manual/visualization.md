```@meta
CurrentModule = LatticeBoltzmann
```

# Visualization with Makie

Loading [Makie](https://docs.makie.org) draws the fields of a simulation in a few lines,
without leaving Julia. The plotting code lives in a package extension
(`LatticeBoltzmannMakieExt`), so LatticeBoltzmann itself does not depend on Makie; the
extension is loaded as soon as a Makie backend is: CairoMakie for files (PNG, SVG, PDF, GIF,
MP4) and GLMakie for an interactive window. Add the backend to your own environment
(`] add CairoMakie`).

The quantities, the axes and the outlines are those of [`field2d`](@ref), which the Plots.jl
extension draws too ([Visualization with Plots.jl](@ref)), so both packages show the same
picture with the same keywords. For ParaView, write the fields with [`write_vti`](@ref)
instead (scalar fields, the temperature of a [`ThermalFlow`](@ref) and other arrays can be written to
the same file).

```@example viz
using LatticeBoltzmann, CairoMakie
using LatticeBoltzmann: Sphere, density   # see "Names exported by both packages" below
CairoMakie.activate!(type = "png")        # hide
nothing # hide
```

What there is:

| | |
|---|---|
| [`fieldplot`](@ref) | a field as a heatmap, with the solid nodes in a flat colour, the outline of the bodies, physical axes, and planes of 3D sources |
| `heatmap(sim, :speed)`, `image`, `contour`, `contourf`, `surface` | Makie's own plots of a plane |
| `volume(sim, :speed)`, `contour(sim, :q_criterion; levels)` | volume rendering and isosurfaces of a 3D field (GLMakie) |
| `mesh(geometry)`, `wireframe(geometry)` | the triangles of a [`TriangleMesh`](@ref), a [`CADGeometry`](@ref) or one of its regions |
| [`animate!`](@ref) | run the simulation and draw it at each frame, live or into a video |

The second argument names the quantity, as in [`field2d`](@ref): `:speed` (the default for
a `Simulation`), `:ux`, `:uy`, `:uz`, `:vorticity`, `:density`, `:pressure` for a
[`Simulation`](@ref) or a [`TwoPhase`](@ref), and `:scalar` (the default for the others) for a
[`ScalarField`](@ref), a [`PhaseField`](@ref) or the phase field of a `TwoPhase`. All are in
lattice units.

## A field with walls and a body

A [`Simulation`](@ref) does not keep its `grid` or its `shape`, so pass them again:
`coordinates = grid` for axes in physical coordinates and `outline = shape` for the surface
of the body. Here a cylinder in a channel, 20 nodes across the diameter:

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
p1 = fieldplot!(ax1, sim, :speed; coordinates = grid, outline = cylinder)
Colorbar(fig[1, 2], p1)
ax2 = Axis(fig[2, 1]; aspect = DataAspect(), title = "vorticity")
p2 = fieldplot!(ax2, sim, :vorticity; coordinates = grid, outline = cylinder)
Colorbar(fig[2, 2], p2)
fig
```

The keywords of `fieldplot` are those of the Plots recipe:

- `coordinates = grid`: physical axes from a [`Grid`](@ref). Without it the axes are the node
  indices.
- `outline`: `true` (the default) outlines the solid nodes, halfway between solid and fluid
  nodes, where the walls of halfway bounce-back lie; `outline = shape` draws the surface of an
  `AbstractShape` (the zero level of its SDF); `false` draws none. With Makie, a triangle mesh
  works too (see below).
- `slice = axis => index`: the plane of a 3D source.

and the attributes of a heatmap (`colormap`, `colorrange`, `colorscale`, `lowclip`,
`highclip`, `interpolate`), with `solidcolor` for the solid nodes and `outlinecolor`,
`outlinewidth` for the outline. The vorticity is drawn with the diverging colour map
`:balance` centred on zero unless `colormap` or `colorrange` is given. The keywords are not
called `grid` and `shape` as in `Simulation` because Plots takes those names for itself.

Makie's own plots take the plane of [`field2d`](@ref) in node indices, with the solid nodes as
`NaN` (drawn in `nan_color`):

```@example viz
fig = Figure(size = (800, 260))
heatmap(fig[1, 1], sim, :pressure; axis = (; aspect = DataAspect()), nan_color = :gray70)
contourf(fig[1, 2], sim, :speed; levels = 8, axis = (; aspect = DataAspect()))
fig
```

## Live drawing and videos

[`animate!`](@ref) follows `gif` of the Plots extension: `frames` frames, the first one the
current state, with `step!(sim, every)` in between. With `path` (a keyword, or the third
argument as for `gif`) it writes a video or a GIF (any backend); without `path` it draws live
in the window of an interactive backend such as GLMakie. It returns the figure:

```@example viz
gif = joinpath(mktempdir(), "vorticity.gif")
animate!(sim, :vorticity; frames = 11, every = 40, path = gif, coordinates = grid,
         outline = cylinder, colorrange = (-0.02, 0.02), figure = (; size = (800, 330)))
```

Give `colorrange` so that the colours do not change from frame to frame. When a step
involves more than the source, pass a function that advances it, here a dye carried by the
flow:

```@example viz
dye = ScalarField(sim; κ = 0.002, initial = (i, j) -> (i - 15)^2 + (j - 30)^2 < 36 ? 1.0 : 0.0)
animate!(dye, :scalar; frames = 11, path = joinpath(mktempdir(), "dye.mp4"), coordinates = grid,
         outline = cylinder, colorrange = (0, 1), figure = (; size = (800, 330))) do dye
    for _ in 1:60
        step!(sim)
        step!(dye, sim)
    end
end
```

`animate!` is a thin layer over Makie's observables. To build your own layout, wrap the
simulation in an `Observable`, plot it, and `notify` it after each batch of steps:

```julia
obs = Observable(sim)
fig, ax, p = fieldplot(obs, :vorticity; coordinates = grid, outline = cylinder,
                       colorrange = (-0.02, 0.02))
record(fig, "vorticity.mp4", 1:100) do _
    step!(sim, 20)
    notify(obs)
end
```

The fields are copied to the host only when the plot is redrawn, so a simulation on a GPU
(`backend = MetalBackend()` or `CUDABackend()`) runs at full speed between frames.

## Three dimensions

A 3D source is drawn one plane at a time: `slice = axis => index` picks the plane normal to
`axis` (1, 2 or 3) through the node `index`, as in [`field2d`](@ref); the default is the
middle plane normal to the third axis. The outline can be a triangle mesh or a
[`CADGeometry`](@ref): it is drawn where the triangles cross the plane.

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
z = grid3.origin[3] .+ ((1:size(grid3)[3]) .- 0.5) .* grid3.spacing
k = argmin(abs.(z .- 0.1))                 # the nodes closest to the mid-plane z = 0.1
ax = Axis(fig[1, 1]; aspect = DataAspect(), title = "speed in the plane z = $(round(z[k]; digits = 3))")
p = fieldplot!(ax, channel, :speed; coordinates = grid3, outline = geom, slice = 3 => k)
Colorbar(fig[1, 2], p)
ax3 = Axis3(fig[2, 1:2]; aspect = :data, azimuth = -0.4π, elevation = 0.15π)
for r in geom.regions
    mesh!(ax3, r; color = r.kind === :inlet ? :steelblue : r.kind === :outlet ? :tomato :
                          r.name == "cylinder" ? :gray50 : (:gray85, 0.3))
end
fig
```

`mesh` draws the triangles as they are, with one normal per triangle so that the edges of
the parts stay sharp.

Isosurfaces and volume rendering use Makie's `contour` and `volume` on the whole 3D field,
which only GLMakie (and WGLMakie) can draw; CairoMakie leaves the panel empty. A vortex core
is where the Q-criterion ([`q_criterion`](@ref)) is positive, so an isosurface at a small
positive value shows the vortices:

```julia
using GLMakie
fig = Figure()
ax = Axis3(fig[1, 1]; aspect = :data)
contour!(ax, channel, :q_criterion; levels = [1e-6], alpha = 0.6)
GLMakie.volume(channel, :vorticity; algorithm = :mip)   # |∇ × u|, maximum intensity projection
```

The names are those of [`field2d`](@ref) and `:q_criterion`; `:vorticity` is the magnitude
`|∇ × u|`, and the solid nodes are 0. The volume spans the node indices, node `i` at `i`
(not the physical coordinates of a `grid`). With CairoMakie, turn the isosurface into a
triangle mesh with [`isosurface`](@ref), which places it in physical coordinates, and draw
it with `mesh`:

```@example viz
q = q_criterion(channel)
q[issolid(channel)] .= 0
cores = isosurface(q, grid3; level = 0.05 * maximum(q))
fig = Figure(size = (800, 360))
ax = Axis3(fig[1, 1]; aspect = :data, azimuth = -0.4π, elevation = 0.2π,
           title = "isosurface Q = 0.05 max Q")
mesh!(ax, cores; color = :orange)
mesh!(ax, region(geom, "cylinder"); color = :gray50)
fig
```

For a [`DistributedSimulation`](@ref), [`gather`](@ref) the fields to one rank first.

## Names exported by both packages

Makie exports `density`, `volume`, `Sphere` and `Box` too. After
`using LatticeBoltzmann, CairoMakie` these names are ambiguous, and Julia asks you to qualify
them. Call `LatticeBoltzmann.density(sim)` (or use `field2d(sim, :density)`), or import the
names you use from LatticeBoltzmann explicitly and call Makie's versions through the backend:

```julia
using LatticeBoltzmann, CairoMakie
using LatticeBoltzmann: Sphere, Box, density, volume
density(sim)                       # LatticeBoltzmann's density
CairoMakie.density(randn(100))     # Makie's density plot
```

## The data without drawing

[`field2d`](@ref) returns what `fieldplot` draws, as plain arrays (see
[Visualization with Plots.jl](@ref)), and [`q_criterion`](@ref) the Q-criterion of the whole
field:

```@example viz
d = field2d(sim, :vorticity; coordinates = grid)
(size(d.values), count(isnan, d.values), d.xlims, d.ylims)
```
