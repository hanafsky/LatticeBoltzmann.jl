```@meta
CurrentModule = LatticeBoltzmann
```

# Cylinder in a channel

The flow past a cylinder in a channel of Schäfer and Turek (1996) is a standard test with
published reference values. It exercises three things you need for most practical cases:
curved walls, open boundaries (an inflow and an outflow), and forces on a body.

- **2D-1**: steady flow at Re = 20. Reference values: drag coefficient
  ``C_D = 5.5795`` and lift coefficient ``C_L = 0.0106`` (FEATFLOW benchmark page, values of
  Nabh (1998)); the range given by Schäfer & Turek is ``C_D`` 5.57–5.59 and ``C_L``
  0.0104–0.0110.
- **2D-2**: periodic vortex shedding at Re = 100. FEATFLOW lists ``C_{D,\max} = 3.2200``,
  ``C_{L,\max} = 0.9859`` and Strouhal number ``St = 0.30188`` as exemplary results; its
  2014 reference data give ``C_{D,\max} = 3.2274``, ``C_{L,\max} = 0.9866``,
  ``C_{L,\min} = -1.0213`` and ``St = 0.3018``. The range of Schäfer & Turek is
  ``C_{D,\max}`` 3.22–3.24, ``C_{L,\max}`` 0.99–1.01 and ``St`` 0.295–0.305.

The sources of these values and how they were checked are listed in `docs/references.md` in
the repository.

## Geometry in lattice units

The channel is 2.2 × 0.41 and the cylinder of diameter 0.1 is centred at (0.2, 0.2), slightly
below the centre line. With `N` nodes across the cylinder, one unit of length is `10N` cells.
The inflow profile is parabolic with mean speed ``\bar U``, the Reynolds number is
``Re = \bar U D / \nu``, and the coefficients are ``C = 2F / (\rho \bar U^2 D)``.

The rows `j = 1` and `j = ny` are solid nodes for the channel walls. A [`Grid`](@ref) with
origin `(-0.5, -1.0)` puts node `(i, j)` at `(i - 1, j - 1.5)`, so the inflow nodes lie on
`x = 0` and the halfway walls on `y = 0` and `y = H`. The cylinder is a [`Sphere`](@ref) in
two dimensions (a circle) passed as `shape`, which places its wall by interpolated
bounce-back at the true distance from each node.

```@example cylinder
using LatticeBoltzmann
using Printf

function channel_cylinder(N; Re = 20, umax = 0.06, interpolated = true, T = Float64)
    N % 10 == 0 || throw(ArgumentError("N must be a multiple of 10"))
    D = N                              # diameter in cells
    H = 41 * (N ÷ 10)                  # channel height in cells (4.1 D)
    nx, ny = 22N + 1, H + 2
    ū = 2umax / 3                      # mean inflow speed
    ν = ū * D / Re
    grid = Grid((nx, ny); origin = (-0.5, -1.0))
    wall(i, j) = j == 1 || j == ny
    profile(j) = 4umax * (j - 1.5) * (H - (j - 1.5)) / H^2
    inflow(i, j) = i == 1 && !wall(i, j) ? (profile(j), 0.0) : nothing
    outflow(i, j) = i == nx && !wall(i, j) ? 1.0 : nothing
    sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = ν), T,
                     grid, shape = Sphere((2.0N, 2.0N), N / 2), interpolated,
                     solid = wall, velocity_bc = inflow, density_bc = outflow,
                     velocity = (i, j) -> (profile(j), 0.0))
    ## the solid nodes of the cylinder (not those of the channel walls)
    body = [i in 1.4N:2.6N+2 && j in 1.4N:2.6N+2 for i in 1:nx, j in 1:ny] .& issolid(sim)
    return (; sim, body, ū, D, ν, nx)
end
nothing # hide
```

Two details matter for the open boundaries: the wall nodes are excluded from the inflow and
outflow (`!wall(i, j)`), because a node cannot be both, and the initial velocity is the
inflow profile, which avoids a strong pressure wave at the start.

## 2D-1: steady flow at Re = 20

With 10 nodes across the cylinder the grid is 221 × 43. Six flow-through times (the time for
the mean flow to cross the channel) are enough to reach a steady state to about three digits:

```@example cylinder
c = channel_cylinder(10)
nsteps = round(Int, 6 * c.nx / c.ū)
step!(c.sim, nsteps)
F = wall_force(c.sim, c.body)
@printf("τ = %.3f, %d steps: C_D = %.4f, C_L = %.4f (reference 5.5795, 0.0106)\n",
        3c.ν + 0.5, nsteps, 2F[1] / (c.ū^2 * c.D), 2F[2] / (c.ū^2 * c.D))
```

[`wall_force`](@ref) computes the force on the given solid nodes by momentum exchange.

The flow can be drawn with Makie ([Visualization with Makie](@ref)). The simulation does not
keep its grid and shape, so they are passed again for the axes and the outline of the
cylinder:

```@example cylinder
using CairoMakie
using LatticeBoltzmann: Sphere          # Makie exports a Sphere too
CairoMakie.activate!(type = "png")      # hide
grid = Grid(size(c.sim); origin = (-0.5, -1.0))
fig = Figure(size = (800, 230))
ax = Axis(fig[1, 1]; aspect = DataAspect(), xlabel = "x / cell", ylabel = "y / cell",
          title = "speed, 2D-1 with N = 10")
p = fieldplot!(ax, c.sim, :speed; coordinates = grid, outline = Sphere((20.0, 20.0), 5.0))
Colorbar(fig[1, 2], p)
fig
```

### Where the remaining error comes from

The script `scripts/31_tutorial_figures.jl` repeats the computation for twenty flow-through
times with different resolutions, wall treatments and inflow speeds. It starts from a fluid
at rest instead of the inflow profile, which changes only the transient: at `N = 10` the two drag
coefficients differ by about 0.01 %.

| `N` | wall | `umax` | ``\tau`` | ``C_D`` | ``C_L`` |
|---|---|---|---|---|---|
| 10 | halfway | 0.06 | 0.560 | 5.8777 | 0.0126 |
| 10 | interpolated | 0.06 | 0.560 | 5.6855 | 0.0118 |
| 20 | halfway | 0.06 | 0.620 | 5.7796 | 0.0105 |
| 20 | interpolated | 0.06 | 0.620 | 5.6606 | 0.0109 |
| 20 | interpolated | 0.03 | 0.560 | 5.6085 | 0.0108 |
| 40 | interpolated | 0.06 | 0.740 | 5.6524 | 0.0107 |
| reference | | | | 5.5795 | 0.0106 |

All runs are in double precision on the CPU, except `N = 40`, which ran in single precision
on a Metal GPU. Between the last two samples (one flow-through time apart) the drag
coefficient changed by less than 3e-6.

- **Wall treatment.** With `interpolated = false`, the shape is only turned into solid
  nodes and the cylinder becomes a staircase (halfway bounce-back). The staircase makes the
  drag noticeably too large at coarse resolution; interpolated bounce-back is closer at the
  same resolution.
- **Resolution.** Doubling `N` brings the interpolated result closer to the reference.
- **Compressibility.** The lattice Boltzmann method is weakly compressible, with an error
  that grows with the square of the flow speed. Halving the inflow speed at `N = 20` (and
  halving ``\nu`` with it, to keep Re) lowers the drag further. Check this whenever a result
  matters: if halving the speed changes the result, the speed was too high.
- **Outflow.** The benchmark uses a "do-nothing" outflow, while the code here fixes the
  density at the outflow. The two are not exactly the same condition.

## 2D-2: vortex shedding at Re = 100

The same function with `Re = 100` gives periodic vortex shedding. The cylinder is slightly
off the centre line, so the shedding starts by itself. This takes several minutes, so it is
not run here:

```julia
c = channel_cylinder(20; Re = 100)
period = c.D / (0.3 * c.ū)          # the shedding period, from St ≈ 0.3
every = round(Int, period / 100)    # about 100 samples per period
cd, cl = Float64[], Float64[]
for _ in 1:round(Int, 60 * period / every)
    step!(c.sim, every)
    F = wall_force(c.sim, c.body)
    push!(cd, 2F[1] / (c.ū^2 * c.D))
    push!(cl, 2F[2] / (c.ū^2 * c.D))
end
```

The maxima are taken over the last ten periods; the period is the time between upward
crossings of the mean lift (the functions are in `scripts/08_cylinder_vortex_shedding.jl`).
With `N = 20` and sixty periods:

| | ``C_{D,\max}`` | ``C_{L,\max}`` | ``C_{L,\min}`` | ``St`` |
|---|---|---|---|---|
| this run (`N = 20`, `umax = 0.06`) | 3.2741 | 0.9399 | −0.9719 | 0.3015 |
| FEATFLOW, 2014 reference data | 3.2274 | 0.9866 | −1.0213 | 0.3018 |
| FEATFLOW, exemplary results | 3.2200 | 0.9859 | | 0.30188 |
| Schäfer & Turek, range | 3.22–3.24 | 0.99–1.01 | | 0.295–0.305 |

![History of the drag and lift coefficients, 2D-2 with N = 20](../assets/tutorials/cylinder_2d2_history.svg)

![Vorticity, 2D-2 with N = 20](../assets/tutorials/cylinder_2d2_vorticity.svg)

The Strouhal number agrees with the reference data to 0.1 %. The maximum drag is 1.4 %
too high and the maximum lift 4.7 % too low, both outside the range of Schäfer & Turek:
the unsteady case is more demanding than the steady one at the same resolution. The
studies of resolution and inflow speed for this case are in
`scripts/08_cylinder_vortex_shedding.jl` and its output in `notebooks/` in the repository.
The lift is not symmetric (``|C_{L,\min}| > C_{L,\max}``) because the cylinder is off the
centre line; the reference data show the same.

At `N = 10` (``\tau \approx 0.512``) this case diverges with the plain set-up, with BGK as
well as TRT and the regularized operators (`notebooks/08` and `notebooks/14` in the
repository). The cause is the open boundaries, not the cylinder: the ratio of the speed to
the viscosity at the boundaries exceeds their stability limit. Sponge layers that raise the
viscosity near the boundaries let it run: with BGK a layer in front of the outflow is
enough, while the default TRT (``\Lambda = 3/16``) also needs one behind the inflow
([Complex geometries: troubleshooting](@ref) explains how). The results at `N = 10` still
vary a lot between collision operators, so this resolution is too coarse for this flow.
