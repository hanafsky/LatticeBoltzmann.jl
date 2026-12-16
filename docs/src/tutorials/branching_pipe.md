```@meta
CurrentModule = LatticeBoltzmann
```

# A branching pipe: pulsating inflow and forces on the junction

This tutorial builds on [From build123d to a flow simulation](@ref) with a geometry that is
closer to a real part: a pipe that is fed through a side branch at 45°. It shows

1. how to name the faces of a build123d model so that each opening and each piece of wall
   can be addressed from Julia, and how to get the same from STL files of another tool,
2. an inlet that is not normal to a coordinate axis ([`VelocityOpening`](@ref)),
3. a smooth start from rest followed by a pulsating inflow ([`set_openings!`](@ref)),
4. the flow rate through cross-sections of each leg, and the force on the junction by the
   name of its region ([`wall_links`](@ref), [`wall_force`](@ref)),
5. what the results are worth on coarse and fine grids.

The Python part is not run when this documentation is built: its output is in the
repository under `test/data/branching_pipe/`, and the Julia part reads it from there.

## The geometry

The main pipe (diameter 20 mm, length 120 mm) lies along x and is open at both ends. The
fluid comes in through a branch of diameter 14 mm that joins the top of the main pipe at
45°. The branch rises towards −x, so the fluid coming down it moves towards +x. The end cap
of the branch, an inclined circle, is the inlet.

```
                inlet (inclined)
                  \  \
                   \  \  branch, 45°
                    \  \
  outlet_left  ______\  \_______________________  outlet_right
     x = 0    |        tee                     |   x = 120
              |________________________________|
                  x = 25 ... 65
```

The outlets have to be faces normal to a coordinate axis: they are given by
`density_bc` on a flat layer of nodes ([`region_nodes`](@ref)), and pressure openings on
inclined faces are not available. Inlets can have any orientation. So the inclined face is
the inlet and the two ends of the main pipe are the outlets.

### Naming the faces in build123d

The script is `python/examples/branching_pipe.py`. Its core:

```python
import math
from build123d import Align, Cylinder, Pos, Rot, SkipClean
from lbm_export import Region, export_geometry, normal_along, on_plane

RADIUS, LENGTH, TEE = 10.0, 120.0, (25.0, 65.0)
BRANCH_RADIUS, BRANCH_FOOT, BRANCH_LENGTH = 7.0, 50.0, 50.0
AXIS = (-math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4))   # along the branch, outwards

def main_segment(x0, x1):
    return Pos(x0, 0, 0) * Rot(0, 90, 0) * Cylinder(
        RADIUS, x1 - x0, align=(Align.CENTER, Align.CENTER, Align.MIN))

branch = Pos(BRANCH_FOOT, 0, 0) * Rot(0, -45, 0) * Cylinder(
    BRANCH_RADIUS, BRANCH_LENGTH, align=(Align.CENTER, Align.CENTER, Align.MIN))
with SkipClean():   # keep the side of the main pipe split into three faces
    fluid = main_segment(0, TEE[0]) + main_segment(*TEE) + main_segment(TEE[1], LENGTH) + branch

def on_tee(face):     # the side of the main pipe between x = 25 and x = 65
    box = face.bounding_box()
    return (not face.is_planar and abs(box.min.X - TEE[0]) < 1e-6
            and abs(box.max.X - TEE[1]) < 1e-6 and box.max.Z <= RADIUS + 1e-6)

def on_branch(face):  # the side of the branch: curved faces above the main pipe
    return not face.is_planar and face.bounding_box().max.Z > RADIUS + 1e-6

export_geometry(
    fluid, "test/data/branching_pipe",
    regions={
        "inlet": Region("inlet", where=normal_along(AXIS)),     # the inclined end cap
        "outlet_left": Region("outlet", where=on_plane(x=0.0)),
        "outlet_right": Region("outlet", where=on_plane(x=LENGTH)),
        "branch": Region("wall", where=on_branch),
        "tee": Region("wall", where=on_tee),
    },
    unit="mm", tolerance=0.05, angular_tolerance=0.2,
)
```

- A region is a set of **faces** of the CAD model, so a piece of wall that should get its own
  force must be a face of its own. build123d merges faces that lie on the same surface after
  a boolean operation; `SkipClean()` keeps the three pieces of the main pipe as separate
  faces, so that the middle piece, around the junction, can become the region `tee`.
- Faces are chosen with predicates (`where=`). `normal_along` picks planar faces by their
  outward normal, which is how the inclined inlet is found; `on_plane` picks faces on an
  axis-aligned plane; your own function can look at anything build123d knows about a face
  (here its bounding box). Faces that no region selects go to the region `wall`.
- The unit is millimetres (the build123d default), and `tolerance=0.05` mm is 0.1 of the
  finest grid spacing used below (0.5 mm). The full script also passes `name="branching_pipe"`
  and makes `lbm_export` importable from `python/`.

```
$ uv run python/examples/branching_pipe.py test/data/branching_pipe
test/data/branching_pipe: 802 triangles, volume 43296.5 (CAD 43359.5)
  inlet        inlet      61 triangles, area 153.683 (CAD 153.938)
  outlet_left  outlet     61 triangles, area 313.639 (CAD 314.159)
  outlet_right outlet     61 triangles, area 313.639 (CAD 314.159)
  branch       wall      151 triangles, area 1661.69 (CAD 1661.95)
  tee          wall      216 triangles, area 2278.27 (CAD 2278.33)
  wall         wall      252 triangles, area 5024.47 (CAD 5026.55)
$ uv run python/lbm_export.py check test/data/branching_pipe
OK: watertight, 802 triangles, 403 vertices, volume 43296.5162, area 9745.39202
```

### The same geometry from another tool

Without build123d, the surface can come from any tool that writes STL. A multi-solid ASCII
STL (one `solid` per patch, as written for snappyHexMesh, or exported from Gmsh with physical
surfaces) is turned into the same directory by `lbm_export.py import`. The solid names become
the region names; `--kind` marks the open boundaries, and the other patches are walls:

```
$ uv run python/lbm_export.py import branching_pipe.stl -o branching_pipe --unit mm \
      --kind inlet=inlet --kind outlet_left=outlet --kind outlet_right=outlet
branching_pipe/geom.json: 802 triangles, unit mm
  inlet        inlet      1 faces,      61 triangles, area 153.683
  outlet_left  outlet     1 faces,      61 triangles, area 313.639
  outlet_right outlet     1 faces,      61 triangles, area 313.639
  branch       wall       1 faces,     151 triangles, area 1661.69
  tee          wall       1 faces,     216 triangles, area 2278.27
  wall         wall       1 faces,     252 triangles, area 5024.47
  welded 0 vertices (tolerance 0.000132, largest move 1.89e-06), split 0 triangles at T-junctions
```

Here `branching_pipe.stl` was written from the fixture with 7 significant digits per
coordinate; the imported geometry gives the same solid nodes as the fixture with 2 mm and
1 mm spacing (`scripts/53_branching_pipe.jl`). STL does not record units, so `--unit` is
required. When the patches of a file do not close up, `import` reports where the holes are;
see [Your own geometry](@ref) in the first tutorial and [Troubleshooting](@ref).

## Reading the geometry and making the grid

```@example branch
using LatticeBoltzmann
using Printf

dir = joinpath(pkgdir(LatticeBoltzmann), "test", "data", "branching_pipe")
geom = read_geometry(dir)
```

The spacing `h` is in the unit of the geometry, millimetres. To keep this page fast it is
2 mm: 10 nodes across the main pipe and 7 across the branch. That is coarse; the section
[Results on finer grids](@ref branching-finer-grids) shows what finer grids change.

```@example branch
h = 2.0
grid = Grid(geom; spacing = h)
left = region_nodes(geom, grid, "outlet_left")     # flat layers of nodes for density_bc
right = region_nodes(geom, grid, "outlet_right")
@printf("grid %s, fluid nodes %d, outlet nodes %d + %d\n",
        size(grid), count(!, solid_mask(geom, grid)), count(left), count(right))
```

## Setting up the flow

The flow is set by the Reynolds number of the branch, ``Re = U D_b / \nu``, with the mean
inflow speed ``U`` and the branch diameter ``D_b``. In lattice units:

```@example branch
Re = 30
U = 0.04                   # mean inflow speed, lattice units
Db = 14 / h                # branch diameter in nodes
ν = U * Db / Re
τ = 3ν + 1 / 2
(; Db, ν, τ)
```

``\tau = 0.528`` is already close to 1/2: a higher Reynolds number at this spacing brings
``\tau`` closer still, and the run becomes less accurate and eventually unstable (see
[Troubleshooting](@ref)). Only Re = 30 was tried here. For water (``\nu = 10^{-6}`` m²/s), Re = 30 in
a 14 mm branch is a mean speed of about 2 mm/s.

The inflow is a Poiseuille profile across the branch, given as a function of the point on
the inlet (in millimetres, the unit of the geometry). [`VelocityOpening`](@ref) evaluates it
where each link crosses the inlet face; the velocity points into the fluid, against the
outward normal `a` of the inlet:

```@example branch
a = (-cos(π / 4), 0.0, sin(π / 4))   # axis of the branch, outwards
foot = (50.0, 0.0, 0.0)              # a point on the axis (mm)
Rb = 7.0                             # radius of the branch (mm)
function inflow(x)
    r = (x[1] - foot[1], x[2] - foot[2], x[3] - foot[3])
    s = r[1] * a[1] + r[2] * a[2] + r[3] * a[3]               # distance along the axis
    w = 2U * max(1 - (sum(abs2, r) - s^2) / Rb^2, 0.0)       # speed at that radius
    return (-w * a[1], -w * a[2], -w * a[3])
end

sim = Simulation(D3Q19(), size(grid); collision = TRT(ν = ν),
                 shape = geom, grid,                                  # interpolated walls
                 openings = ("inlet" => VelocityOpening(inflow),),   # the inclined inlet
                 density_bc = (I...) -> left[I...] || right[I...] ? 1.0 : nothing)
nothing # hide
```

Both outlets are at the same density 1, the reference pressure. The fluid starts at rest.
An opening needs interpolated bounce-back (`shape`), and an outlet with `density_bc`:
velocity openings fix the velocity only, not the pressure.

## Forces by region and flow rates by section

The links of each wall region are found once:

```@example branch
links = Dict(name => wall_links(sim, geom, grid, name) for name in ("tee", "branch", "wall"))
links["tee"]
```

The flow rate through a cross-section of a leg is the sum of ``\rho u_x`` over the nodes of
a plane of nodes (in lattice units each node stands for an area of 1). The plane at x = 15 mm
also cuts the branch higher up, so only the nodes inside the main pipe (z < 10 mm) are
counted:

```@example branch
section(x) = round(Int, (x - grid.origin[1]) / h + 1 / 2)   # plane of nodes nearest to x
inmain(k) = grid.origin[3] + (k - 1 / 2) * h < 10.0
flow_rate(u, ρ, i) = sum(ρ[i, j, k] * u[i, j, k, 1] for j in axes(u, 2), k in axes(u, 3) if inmain(k))
iL, iR = section(15.0), section(100.0)
```

Flow rates are divided by the mean inflow ``U \pi R_b^2`` and forces by
``\rho U^2 A_\text{in}`` with the inlet area ``A_\text{in} = \pi R_b^2`` (all in lattice units),
to get numbers that do not depend on the grid.

## Starting from rest and pulsating

The velocity of the openings is multiplied by a factor between steps with
[`set_openings!`](@ref). Here the factor is a pulsation of ±30 % with period `P`, multiplied
by a smooth ramp over the first half period:

```@example branch
P = 2000                   # period of the pulsation, steps
Tr = P ÷ 2                 # length of the ramp
ramp(t) = t < Tr ? (1 - cos(π * t / Tr)) / 2 : 1.0
scale(t) = ramp(t) * (1 + 0.3 * sin(2π * t / P))
nothing # hide
```

Multiplying the whole pulsation by the ramp keeps the slope of the factor continuous. Starting
the pulsation abruptly after the ramp (a jump in the slope) sends a small pressure wave through
the pipe, visible as wiggles in the flow rates and forces. The Womersley number of the branch,
``R_b \sqrt{2\pi / (P \nu)}``, is 2.

An opening acts during the streaming of a step, like a moving wall, so the factor for the
step from time `n` to `n + 1` is taken at the midpoint `n + 1/2` (by analogy with moving
walls; this has not been checked against an analytic solution). (A velocity *boundary*
given with `velocity_bc` takes the value at the end of the step, `n + 1`; see
[Open boundaries that change in time](@ref).) Changing the factor costs nothing on the
device and needs no transfer, so it can be done every step, also on a GPU.

Run three and a half periods, recording the flow rates and the forces every 50 steps
([`velocity`](@ref), [`density`](@ref) and [`wall_force`](@ref) copy data to the host, so do
not call them every step), and write four VTK files over the last period:

```@example branch
Qin = U * π * (Rb / h)^2          # mean inflow, lattice units (ρ = 1)
Fref = U^2 * π * (Rb / h)^2       # ρ U² A_in
outdir = mktempdir()
history, files, times = NamedTuple[], String[], Int[]
for n in 0:(Tr + 3P - 1)
    set_openings!(sim; scale = scale(n + 1 / 2))
    step!(sim)
    t = n + 1
    if t % 50 == 0
        u, ρ = velocity(sim), density(sim)
        F = Dict(name => wall_force(sim, l) ./ Fref for (name, l) in links)
        push!(history, (; t, inflow = scale(t), left = -flow_rate(u, ρ, iL) / Qin,
                        right = flow_rate(u, ρ, iR) / Qin, tee = F["tee"], branch = F["branch"],
                        wall = F["wall"]))
    end
    if t > Tr + 2P && t % (P ÷ 4) == 0
        push!(files, write_vti(joinpath(outdir, "branch_$t.vti"), sim; grid = grid))
        push!(times, t)
    end
end
write_pvd(joinpath(outdir, "branch.pvd"), files, times)
readdir(outdir)
```

The left flow rate has a minus sign because that leg flows towards -x. The last period, every
eighth of a period:

```@example branch
println("  t/P  inflow   left  right   tee Fz  branch Fx  branch Fz")
for r in history
    r.t > Tr + 2P && r.t % (P ÷ 8) == 0 || continue
    @printf("%5.3f  %6.3f %6.3f %6.3f  %7.3f  %9.3f  %9.3f\n", r.t / P, r.inflow, r.left, r.right,
            r.tee[3], r.branch[1], r.branch[3])
end
```

The mean over the last period and the first harmonic (amplitude, and phase relative to the
inflow ``\sin(2\pi t / P)``, positive when it leads):

```@example branch
lastperiod = filter(r -> r.t > Tr + 2P, history)
function harmonic(y)
    φ = [2π * r.t / P for r in lastperiod]
    s, c = 2sum(y .* sin.(φ)) / length(y), 2sum(y .* cos.(φ)) / length(y)
    return (mean = sum(y) / length(y), amplitude = hypot(s, c), phase = rad2deg(atan(c, s)))
end
for (label, y) in ("left leg" => [r.left for r in lastperiod],
                   "right leg" => [r.right for r in lastperiod],
                   "left + right" => [r.left + r.right for r in lastperiod],
                   "tee, Fz" => [r.tee[3] for r in lastperiod],
                   "branch, Fx" => [r.branch[1] for r in lastperiod],
                   "branch, Fz" => [r.branch[3] for r in lastperiod])
    v = harmonic(y)
    @printf("%-12s  mean %+.3f  amplitude %.3f  phase %+5.0f°\n", label, v.mean, v.amplitude, v.phase)
end
```

What the numbers say:

- **The split.** The right leg is almost twice as long as the left one, yet on average it
  takes slightly more of the flow (52 % against 47 %): the branch points towards +x, and the
  flow coming out of it keeps that direction.
- **The phase.** The flow in the left leg leads the inflow by about 20° and the right one lags
  by about 25°. The longer right leg holds more fluid to accelerate, so when the inflow speeds up
  the short leg takes a larger share first.
- **The forces.** The flow from the branch pushes the bottom of the tee down (``F_z < 0``),
  by 1.6 ± 0.8 ``\rho U^2 A_\text{in}`` over a period. The force on the branch points mostly
  along the flow in the branch (+x, −z): at this Reynolds number most of it is friction.
  The force is that of the pressure relative to the reference density 1 (the outlets), plus
  friction: the momentum exchange works with the distributions minus their values at rest
  at density 1, so a fluid at rest at density 1 exerts no force.
- **Conservation.** The two legs together carry 98.7 % of the nominal inflow on this grid;
  the next section explains the missing 1.3 %.

### Looking at it in ParaView

Open `branch.pvd` in ParaView to step through the four frames of the last period. The files
hold `density`, `velocity` and `solid` as cell data at the physical coordinates (mm), so they
overlay the STL files of `test/data/branching_pipe/`. A `Slice` normal to y through the axis
(y = 0), coloured by `velocity`, shows the jet from the branch hitting the bottom of the
tee; `Threshold` on `solid` (keep 0) and a `Stream Tracer` seeded near the inlet show the paths
into the two legs.

For a quick look without leaving Julia, draw a slice with Makie (see
[Visualization with Makie](@ref)).
The nodes nearest to y = 0 lie 1 mm off the axis on this grid. The outline is where the
triangles of the geometry cross the plane:

```@example branch
using CairoMakie
CairoMakie.activate!(type = "png")   # hide
ys = grid.origin[2] .+ ((1:size(grid)[2]) .- 0.5) .* grid.spacing
jy = argmin(abs.(ys))                # the nodes closest to the plane y = 0
fig = Figure(size = (800, 360))
ax = Axis(fig[1, 1]; aspect = DataAspect(), xlabel = "x (mm)", ylabel = "z (mm)",
          title = "speed in the plane y = $(round(ys[jy]; digits = 2)) mm at t = $(sim.nsteps / P) P")
p = fieldplot!(ax, sim, :speed; coordinates = grid, outline = geom, slice = 2 => jy)
Colorbar(fig[1, 2], p; label = "speed (lattice units)")
fig
```

## [Results on finer grids](@id branching-finer-grids)

The run above uses the coarsest grid tested. `scripts/53_branching_pipe.jl` repeats it with
the spacing halved twice, keeping the Reynolds number, the lattice speed `U` and the physical
times fixed (so `P` and the ramp grow as `1/h`, and `ν` and ``\tau`` grow with the number of
nodes across the branch). Single precision; `h` = 2 and 1 mm on the CPU (a few seconds and
about 17 s with 4 threads on an Apple M2), `h` = 0.5 mm on the Metal GPU of the same machine
(about 90 s). The
flow rates are fractions of the nominal mean inflow; the forces are in units of
``\rho U^2 A_\text{in}``; means and amplitudes are over the last period.

| `h` (mm) | grid | nodes across the branch | ``\tau`` | flow, left / right / sum: mean | flow, left / right: amplitude | flow, left / right: phase | tee ``F_z``: mean ± amplitude | branch ``F_x``: mean ± amplitude |
|---|---|---|---|---|---|---|---|---|
| 2 | 62 × 12 × 28 | 7 | 0.528 | 0.470 / 0.517 / 0.987 | 0.179 / 0.154 | +19° / −26° | −1.581 ± 0.777 | 2.158 ± 0.714 |
| 1 | 122 × 22 × 53 | 14 | 0.556 | 0.461 / 0.525 / 0.986 | 0.173 / 0.155 | +20° / −26° | −1.591 ± 0.767 | 2.204 ± 0.729 |
| 0.5 | 242 × 42 × 103 | 28 | 0.612 | 0.459 / 0.538 / 0.997 | 0.173 / 0.159 | +20° / −25° | −1.623 ± 0.784 | 2.290 ± 0.761 |

The history recorded by the run above (`h = 2 mm`) over the whole run:

```@example branch
t = [r.t / P for r in history]
fig = Figure(size = (800, 600))
ax1 = Axis(fig[1, 1]; ylabel = "flow rate / mean inflow")
lines!(ax1, t, [r.inflow for r in history]; color = :gray40, linestyle = :dash,
       label = "inflow (prescribed)")
lines!(ax1, t, [r.left for r in history]; label = "left leg")
lines!(ax1, t, [r.right for r in history]; label = "right leg")
axislegend(ax1; position = :rb)
ax2 = Axis(fig[2, 1]; xlabel = "time t / P (P: period of the pulsation)",
           ylabel = "force / (ρ U² A_in)")
lines!(ax2, t, [r.tee[3] for r in history]; label = "tee, z")
lines!(ax2, t, [r.branch[1] for r in history]; label = "branch, x")
lines!(ax2, t, [r.branch[3] for r in history]; label = "branch, z")
axislegend(ax2; position = :rc)
linkxaxes!(ax1, ax2)
fig
```

After the ramp, the flow settles into a periodic state within about one period. The finer
grids of the table give the same picture.

**What can be trusted, and how far:**

- **The inflow through an opening is not exactly the nominal one.** A velocity opening sets
  the velocity on the links that cross the inlet face, so the flow that enters follows the
  discretized face, not the exact area ``\pi R_b^2``. Here the legs together carry 1.3–1.4 %
  less than ``U \pi R_b^2`` with 7 and 14 nodes across the branch, and 0.3 % less with 28.
  (In a straight pipe with an inclined inlet and 8 nodes across, the delivered flow was
  within 0.3–1 %; see [Openings: inclined inlets and partial openings](@ref).) If the
  absolute flow rate matters, measure it at a section, as here, rather than relying on the
  nominal value.
- **The split converges slowly.** The fraction through the left leg changes by 0.4 % between
  the two finest grids, the right one by 2.5 % (partly because more flow enters on the finest
  grid). The ratio right/left goes 1.10, 1.14, 1.17.
- **The forces are not converged to better than a few percent.** From `h = 1` to `0.5` mm, the
  force on the tee changes by 2 % and the force on the branch by 4 % (``F_x``) and 7 %
  (``F_z``), more than from `h = 2` to `1`: the coarser grids are not yet in the range where
  the error falls steadily with `h`. Changing ``\tau`` and the Mach number at `h = 1` mm (half
  the lattice speed, ``\tau = 0.528``) moves the mean force on the branch by only 0.1 % (its
  amplitude by 1.4 %), which suggests that the spatial resolution is the main source of the
  differences. A grid twice finer again (8 million nodes) would be the next check; it was not
  run.
- **Precision.** The same run in `Float64` gives the same numbers to four digits (checked with
  2 mm spacing).
- **What is not available.** Outlets with a prescribed pressure on inclined faces (pressure
  openings) are not provided, so outlets must be faces normal to an axis with `density_bc`.
  Flow that reverses through a velocity opening and the stability limits of open boundaries in
  three dimensions have not been checked.

## Variations

- **An inlet normal to an axis.** If the inlet face is normal to a coordinate axis, it can be
  a node layer with `velocity_bc` instead of an opening. Build the simulation with zero inlet
  velocities, make the profile the base and scale it, giving the factor at the end of the step:

  ```julia
  inlet = region_nodes(geom, grid, "inlet")
  rest(I...) = inlet[I...] ? (0.0, 0.0, 0.0) : nothing
  sim = Simulation(D3Q19(), size(grid); collision = TRT(ν = ν), shape = geom, grid,
                   velocity_bc = rest, density_bc = outflow)
  set_velocity_bc!(sim, profile; scale = 0)       # profile(I...) returns a tuple on inlet nodes
  for n in 0:nsteps-1
      set_velocity_bc!(sim; scale = scale(n + 1))
      step!(sim)
  end
  ```

- **An oscillating outlet pressure.** `set_density_bc!(sim; scale = s)` multiplies ``\rho - 1``
  of the base values; give a base with ``\rho \ne 1`` first with
  `set_density_bc!(sim, f)`.
- **Higher Reynolds numbers.** Refine the grid so that ``\tau`` stays away from 1/2, keep the
  largest velocity below about 0.1, and if an outlet becomes unstable, add a
  [`sponge_layer`](@ref) in front of it (see [Troubleshooting](@ref)).
- **On a GPU.** Load the GPU package (`using Metal` or `using CUDA`) and pass
  `backend = MetalBackend()` (or `CUDABackend()`) to `Simulation`; everything above runs
  unchanged ([GPU backends](@ref)). `set_openings!` needs no transfer; [`wall_force`](@ref) copies the
  distributions to the host, so call it every few tens of steps, not every step.
