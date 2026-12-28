```@meta
CurrentModule = LatticeBoltzmann
```

# From build123d to heat transfer: cooling a heated block

This tutorial follows a part drawn in CAD to a heat-transfer result. It takes these steps:

1. Draw the fluid region with [build123d](https://github.com/gumyr/build123d) and give the
   heated surface a region name of its own.
2. Export one STL file per region and a `geom.json` file with `python/lbm_export.py`.
3. Read the export in Julia and choose the grid and the lattice parameters from physical
   units.
4. Couple the flow with its temperature ([`ThermalFlow`](@ref)), with the thermal boundary
   conditions given by region name.
5. Compute the heat leaving the part (in watts), its Nusselt number and the outlet
   temperature, and check the heat balance.

The flow is laminar forced convection. Buoyancy is not included (`gravity = nothing`) to keep the
example simple; it can be added (see [Heat transfer](../manual/heat_transfer.md)). The tutorial [From build123d to a flow simulation](@ref) explains the
export and the grid in more detail; this page assumes them.

The case is a block of 10 × 10 × 5 mm on the floor of a rectangular duct of 60 × 20 × 20 mm,
like an electronic component on a circuit board cooled by a stream of air. The block is held at
60 °C, and air enters at 20 °C and 5 cm/s.

The Python part is not run when this documentation is built. Its output is in the
repository under `test/data/heated_block/`, and the Julia part reads it from there.

## 1. The geometry in build123d

The script is `python/examples/heated_block.py`. Its core (the full script also puts `python/`
on the import path, so that `lbm_export` is found):

```python
from build123d import Align, Box, Pos
from lbm_export import Region, export_geometry, on_plane

LENGTH, WIDTH, HEIGHT = 60.0, 20.0, 20.0     # the duct (x, y, z), mm
BLOCK_MIN = (15.0, 5.0, 0.0)                 # corner of the block on the floor
BLOCK_SIZE = (10.0, 10.0, 5.0)               # the block (x, y, z), mm

def build_fluid():
    """The duct minus the block. The block starts 1 mm below the floor, so that the cut
    does not have to handle coplanar faces."""
    duct = Box(LENGTH, WIDTH, HEIGHT, align=Align.MIN)
    sx, sy, sz = BLOCK_SIZE
    block = Pos(BLOCK_MIN[0], BLOCK_MIN[1], BLOCK_MIN[2] - 1.0) * Box(sx, sy, sz + 1.0, align=Align.MIN)
    return duct - block

def on_block(face) -> bool:
    """The faces of the block: their bounding box lies inside the box of the block."""
    box = face.bounding_box()
    lo, hi = tuple(box.min), tuple(box.max)
    return all(BLOCK_MIN[d] - 1e-6 <= lo[d] and hi[d] <= BLOCK_MIN[d] + BLOCK_SIZE[d] + 1e-6
               for d in range(3))

export_geometry(
    build_fluid(),
    "test/data/heated_block",
    regions={
        "inlet": Region("inlet", where=on_plane(x=0.0)),
        "outlet": Region("outlet", where=on_plane(x=LENGTH)),
        # the five faces of the block that touch the air: a wall with its own name
        "block": Region("wall", where=on_block),
    },
    unit="mm",
    tolerance=0.05,
    name="heated_block",
)
```

The heated surface is a region of kind `wall` called `block`. In the simulation it is a wall
like the others, but its name lets the Julia side give it a temperature and measure the heat
through it. Every face that is not selected (the floor, the ceiling and the side walls of the
duct) goes to the default region `wall`.

```
$ uv run python/examples/heated_block.py test/data/heated_block
test/data/heated_block: 28 triangles, volume 23500 (CAD 23500)
  inlet    inlet       2 triangles, area 400 (CAD 400)
  outlet   outlet      2 triangles, area 400 (CAD 400)
  block    wall       10 triangles, area 300 (CAD 300)
  wall     wall       14 triangles, area 4700 (CAD 4700)
```

All dimensions are whole millimetres. On grids with a spacing of 1 mm or 0.5 mm, every face
then lies on a face of the lattice cells, which matters for the temperature (section 3).

## 2. Physical units and lattice parameters

```@example heat
using LatticeBoltzmann
using Printf

geom = read_geometry(joinpath(pkgdir(LatticeBoltzmann), "test", "data", "heated_block"))
```

The properties of air near 20 °C, and the operating point:

```@example heat
ν_air = 1.5e-5            # kinematic viscosity, m²/s
κ_air = ν_air / 0.71      # thermal diffusivity, m²/s (Prandtl number 0.71)
ρ_air, cp_air = 1.2, 1005.0   # density (kg/m³) and specific heat (J/(kg K))
U = 0.05                  # inflow speed, m/s
T_in, T_block = 20.0, 60.0    # °C
H = 0.020                 # height of the duct, m
nothing # hide
```

The Reynolds number on the height of the duct is ``UH/\nu = 67``, and 17 on the height of the
block: the flow is laminar and steady.

Two choices fix the lattice, and the relaxation times follow from them:

- **The spacing ``\Delta x``.** It sets the resolution. With ``\Delta x`` = 1 mm, the duct
  is 20 nodes high and the block 5 nodes high. That is coarse, but it keeps this page fast.
  Section 7 repeats the run with 0.5 mm.
- **The lattice velocity of the inflow.** It sets the time step
  ``\Delta t = u_\text{lattice} \Delta x / U``. Keep it at or below about 0.1: the lattice
  flow is weakly compressible, and the error grows with its square. Here it is 0.05.
- **The relaxation times** are not a third choice. The spacing and the time step fix the lattice viscosity
  ``\nu_\text{lattice} = \nu \Delta t / \Delta x^2``, and with it the relaxation time of the
  flow, ``\tau = 3\nu_\text{lattice} + 1/2``. The thermal diffusivity in lattice units
  follows in the same way. Its relaxation time on the D3Q7 lattice of the temperature is
  ``\tau_T = 4\kappa_\text{lattice} + 1/2``. Both should stay clear of 1/2; the converters
  warn below 0.51.

[`UnitConverter`](@ref) does this arithmetic, and [`scalar_parameters`](@ref) does it for the
thermal diffusivity:

```@example heat
h = 1.0                                  # grid spacing in mm, the unit of the geometry
uc = UnitConverter(D3Q19(); L = H, U = U, ν = ν_air, ρ = ρ_air, N = H / (h * 1e-3),
                   u_lattice = 0.05)
```

```@example heat
th = scalar_parameters(uc, κ_air)
```

The flow relaxes with ``\tau`` = 0.545 and the temperature with ``\tau_T`` = 0.585. The time
step is 1 ms. The Péclet number ``UH/\kappa`` is 47, so the heat is carried mainly by the flow.
At the open boundaries, ``u/\nu`` in lattice units is 3.3, well below the limit of the outflow
(see [Boundaries and geometry](@ref)).

## 3. The grid and the flow

```@example heat
grid = Grid(geom; spacing = h)
solid = solid_mask(geom, grid)
inlet = region_nodes(geom, grid, "inlet")
outlet = region_nodes(geom, grid, "outlet")
@printf("grid %s, fluid volume %.0f mm³ (CAD: 23500 mm³)\n", size(grid), count(!, solid) * h^3)
```

By default the temperature sees **halfway walls**: the wall lies on the cell faces between solid
and fluid nodes. Interpolated walls place the walls at the true surface instead: `shape = geom` in
[`Simulation`](@ref) for the flow and `shape = geom` in [`ThermalFlow`](@ref) for the temperature. This tutorial builds
both from the solid nodes (`solid = solid`), so that both see the same walls. Here this
costs nothing: every face of the block and of the duct lies on a cell face, and the fluid
volume of the grid equals the CAD volume. For a curved or inclined heated surface, give `shape = geom`
to both (see [Curved walls](@ref heat_curved_walls)) and refine the grid until the result stops changing (section 7
shows how).

The open boundaries of the flow are those of the flow tutorial: a uniform velocity on the
inlet nodes and the density 1 on the outlet nodes. The whole field starts at the inflow
velocity. `outflow = AveragedOutflow()` damps the period-2 oscillation that a density outlet
otherwise keeps (see [Boundaries and geometry](@ref)). That oscillation would make the heat
leaving through the outlet swing from step to step.

```@example heat
ū = uc.u_lattice
sim = Simulation(D3Q19(), size(grid);
                 collision = TRT(ν = viscosity(uc)), solid = solid,
                 velocity = (I...) -> (ū, 0, 0),
                 velocity_bc = (I...) -> inlet[I...] ? (ū, 0, 0) : nothing,
                 density_bc = (I...) -> outlet[I...] ? 1 : nothing,
                 outflow = AveragedOutflow())
nothing # hide
```

## 4. The temperature, with boundaries by region name

[`ThermalFlow`](@ref) builds the temperature field on the same lattice. The thermal boundary
conditions are pairs `region name => condition`. Pass `geometry` and `grid` to make the names
available:

```@example heat
ΔT = T_block - T_in
tf = ThermalFlow(sim; κ = th.κ, geometry = geom, grid = grid, initial = T_in,
                 boundaries = ("block" => WallTemperature(T_block),
                               "inlet" => InletTemperature(T_in),
                               "outlet" => OutletZeroGradient()))
```

- `WallTemperature` holds the block at a fixed temperature. `WallHeatFlux(q)` would instead
  give the heat flux per unit area, for a component with a known power.
- `InletTemperature` sets the temperature carried in, and `OutletZeroGradient` (zero gradient of the
  temperature) lets the heat leave with the flow.
- The region `wall` is not listed, so it is insulated: no heat crosses the duct walls.

**The temperatures are in °C**, and `initial = T_in` starts the air at the inlet temperature.
Kelvin would give the same result: only temperature differences matter. That is not automatic
for a lattice Boltzmann scheme. The lattice flow is weakly compressible: the density falls by
about 2 % along this duct with the pressure, so ``\nabla\cdot\mathbf{u} \neq 0``. Carried in
the conservative form ``\nabla\cdot(\mathbf{u} T)``, a temperature ``T_0 + \theta`` would get a
spurious source ``-T_0 \nabla\cdot\mathbf{u}`` that grows with the offset ``T_0``. So the field
carries the deviation ``T - T_0`` from its reference ``T_0``. `ThermalFlow` takes ``T_0`` from
`T_ref` if given, otherwise from a uniform `initial`, here the inlet temperature (see
[Heat transfer](../manual/heat_transfer.md)). Section 7 has the numbers.

The heat in lattice units (temperature × volume per time step) becomes watts with
``\rho c_p \Delta x^3 / \Delta t``.

```@example heat
watts = ρ_air * cp_air * uc.Δx^3 / uc.Δt
nothing # hide
```

## 5. Running to a steady state

One flow-through time (60 mm at 5 cm/s) is 1.2 s, or 1200 steps. Run 2.5 of them, and watch
the heat leaving the block:

```@example heat
for n in 1:5
    step!(tf, 600)
    @printf("t = %.1f s   Q_block = %.4f W\n", tf.nsteps * uc.Δt, heat_flux(tf, "block") * watts)
end
```

[`heat_flux`](@ref)`(tf, "block")` sums the heat through every link from a fluid node into a
solid node of the region `block`. It settles with a slowly decaying oscillation. In the longer run
of section 7, the value after 2.5 flow-through times is within 0.1 % of the value after 4.

## 6. Results

### Heat flow and Nusselt number

```@example heat
Q = heat_flux(tf, "block")              # lattice units
L = 0.010 / uc.Δx                       # length of the block in lattice units
A = 300e-6 / uc.Δx^2                    # its wetted area (top and four sides) in lattice units
Nu = nusselt(tf, "block"; L = L, ΔT = ΔT, area = A)
h_conv = Q * watts / (300e-6 * ΔT)      # heat transfer coefficient, W/(m² K)
@printf("Q = %.4f W, Nu = %.2f, heat transfer coefficient %.1f W/(m² K)\n", Q * watts, Nu, h_conv)
```

The Nusselt number is ``\mathrm{Nu} = (Q/A)\,L / (\kappa \Delta T)`` in lattice units, here with
the length of the block as ``L``. In physical units it is ``h_\text{conv} L / k`` with the
thermal conductivity ``k = \rho c_p \kappa`` of the air. By default [`nusselt`](@ref) takes the number of axial links through the
surface as its area. For this block, those links give exactly the 300 mm² of the CAD model,
so `area` could be left out. For a curved surface, give the true area, as here, or build the `ThermalFlow` with
`shape = geom`, which makes the true area the default.

### Outlet temperature

```@example heat
T = temperature(tf)                     # °C
ux = velocity(sim)[:, :, :, 1]
nodes = findall(outlet)
T_bulk = sum(ux[I] * T[I] for I in nodes) / sum(ux[I] for I in nodes)
T_nominal = T_in + Q * watts / (ρ_air * cp_air * U * 400e-6)
@printf("outlet: mean %.2f °C, bulk (mixing-cup) %.2f °C, from Q / (ρ c_p U A) %.2f °C\n",
        mean_temperature(tf, "outlet"), T_bulk, T_nominal)
```

[`mean_temperature`](@ref)`(tf, "outlet")` is the plain average over the outlet nodes. The
bulk (mixing-cup) temperature weights it with the velocity, which is what an energy balance
needs. The last number is the outlet temperature that the heat of the block would give in the
nominal mass flow ``\rho U A`` (inlet area ``A`` = 400 mm²). The lattice flow through the outlet
differs slightly from the nominal one, mostly because its density is not exactly 1 at the inlet.

### Heat balance

In a steady state, the heat leaving the block must leave through the outlet. Two checks:

```@example heat
Q_in, Q_out, Q_wall = heat_flux(tf, "inlet"), heat_flux(tf, "outlet"), heat_flux(tf, "wall")
enthalpy = sum(ux[I] * (T[I] - T_in) for I in nodes)   # Σ uₓ (T - T_in) over the outlet nodes
@printf("block %+.5f W, inlet %+.5f W, outlet %+.5f W, walls %+.5f W, sum %+.1e W\n",
        Q * watts, Q_in * watts, Q_out * watts, Q_wall * watts, (Q + Q_in + Q_out + Q_wall) * watts)
@printf("heat carried out by the flow %.5f W, differs from the heat of the block by %+.2f %%\n",
        enthalpy * watts, 100 * (enthalpy / Q - 1))
```

The first line is the discrete balance. Away from the boundaries the scheme conserves the
heat exactly, so the heat through all the boundaries is exactly the change of the heat
content during the next step. Through the inlet and the outlet, [`heat_flux`](@ref) counts
the heat carried by the flow from the reference temperature, here ``T_\text{in}``. The insulated walls let nothing through. The sum is not
quite zero, because after 2.5 flow-through times the air downstream is still warming up
slowly.

The second line computes the heat carried out by the flow, ``\sum u_x (T - T_\text{in})``
over the outlet nodes, from the velocity and temperature fields rather than from the
distributions at the boundary. It agrees with the heat through the outlet links of the first
line to about 0.02 %. It falls short of the heat of the block by about 0.3 %, which is the sum of
the first line: the heat still being stored while the air downstream warms up. After 4
flow-through times (section 7) the difference is 0.03 %.

### Temperature in two planes

```@example heat
using CairoMakie
CairoMakie.activate!(type = "png")   # hide
centres(d) = grid.origin[d] .+ ((1:size(grid)[d]) .- 0.5) .* grid.spacing
jy = argmin(abs.(centres(2) .- 10))  # the nodes nearest to the mid-plane y = 10 mm
kz = argmin(abs.(centres(3) .- 2.5)) # and to half the height of the block, z = 2.5 mm
fig = Figure(size = (800, 600))
ax1 = Axis(fig[1, 1]; aspect = DataAspect(), ylabel = "z (mm)",
           title = "side view: the plane y = $(centres(2)[jy]) mm")
p = fieldplot!(ax1, tf.field, :scalar; coordinates = grid, outline = geom, slice = 2 => jy,
               colormap = :inferno, colorrange = (T_in, T_block))
ax2 = Axis(fig[2, 1]; aspect = DataAspect(), xlabel = "x (mm)", ylabel = "y (mm)",
           title = "top view: the plane z = $(centres(3)[kz]) mm")
fieldplot!(ax2, tf.field, :scalar; coordinates = grid, outline = geom, slice = 3 => kz,
           colormap = :inferno, colorrange = (T_in, T_block))
Colorbar(fig[1:2, 2], p; label = "T (°C)")
fig
```

The block is grey, and so is the layer of solid nodes around the duct. The air heats up in a
thin layer on the front and top faces of the block. Heat also diffuses a few millimetres
upstream into the slow air in front of it. Behind the block, a warm wake fills the lower
half of the duct and spreads across its width before it reaches the outlet.

## 7. Results on a finer grid, and what to trust

`scripts/68_cad_heated_block.jl` runs the same case for 4 flow-through times with spacings of
1 mm and 0.5 mm. It keeps the lattice inflow speed at 0.05, so the relaxation times move away
from 1/2 as the grid is refined. Single precision; CPU, 8 threads, Apple M2.

| `h` (mm) | grid | nodes across the block height | ``\tau`` | ``\tau_T`` | steps | ``Q`` (W) | Nu | outlet, bulk (°C) | outlet, mean (°C) | heat carried out / ``Q`` − 1 | time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 62 × 22 × 22 | 5 | 0.545 | 0.585 | 4800 | 0.1292 | 4.23 | 25.25 | 25.64 | −0.03 % | 6 |
| 0.5 | 122 × 42 × 42 | 10 | 0.590 | 0.669 | 9600 | 0.1257 | 4.11 | 25.10 | 25.52 | 0.00 % | 55 |

Over the last flow-through time, the heat of the block changes by less than 0.1 % on both
grids.

What this does and does not show:

- **The Nusselt number changes by 2.7 % between the two grids.** With the block only 5
  nodes high on the coarse grid, the thermal boundary layer on its front face is barely
  resolved. The change measures the sensitivity to the grid; it is not an error bound. To
  estimate the discretization error, add a finer grid.
- **There is no reference value for this geometry.** As a rough plausibility check only, the
  laminar flat-plate correlation ``\mathrm{Nu} = 0.664\, \mathrm{Re}_L^{1/2} \mathrm{Pr}^{1/3}``
  gives 3.4 for the top face alone (``\mathrm{Re}_L`` = 33 on the length of the block). The
  front face of the block meets the oncoming air and transfers more, so a mean Nusselt number
  somewhat above that is expected.
- **Walls are staircases for the temperature unless you give `shape`.** This run uses halfway walls, and
  the heated surface is exact only because it lies on the cell faces. For a curved part without `shape`,
  the surface seen by the temperature, and the area that [`nusselt`](@ref) counts by default,
  depend on the grid.
- **The temperature scale does not matter.** The script also solves the case on the 1 mm grid
  with the temperatures measured from the inlet (inlet 0, block 40) and in kelvin. All three give
  the same heat flow, Nusselt number and outlet temperatures to the digits shown, because the field
  carries the deviation from the inlet temperature (section 4). The coldest air is at 19.91 °C on
  the 1 mm grid, slightly below the inlet, and at 20.00 °C on the 0.5 mm grid. Carried in the
  conservative form instead, the same run in °C had air at 19.07 °C and a heat balance off by
  7.7 %, and in kelvin it was useless (`scripts/69_thermal_offset.jl` shows the same effect in a
  cavity). The spurious source grows with the offset of the temperature and with the change of the
  density along the flow, which in this duct comes from the pressure drop between the inlet and the
  outlet.
- **Use an outflow that damps the period-2 oscillation.** With the default
  `RegularizedOutflow`, the steady heat flow of the block is the same, but the heat through
  the outlet swings by about ±0.01 W from step to step. The heat carried out at the outlet
  nodes then differs from the heat of the block by 2 %.

## Your own part

- **Name the surfaces that matter.** Give every heated surface its own region of kind `wall`
  in build123d. A heat sink with several fins can be one region or one region per fin. A
  region name in `boundaries` selects the solid nodes behind that region. Each link is
  labelled with the region of the triangle it crosses first, and a solid node reached by
  links of several regions goes to the region with the most links. Near the edge between two
  regions, a few links therefore carry the condition of the neighbouring region.
- **Known power instead of known temperature.** `"block" => WallHeatFlux(q)` lets a fixed
  heat flux `q` into the fluid per unit area. `q` is in lattice units; with `c_p` in the `UnitConverter`,
  `ThermalFlow(sim, uc; …)` takes it in W/m² (see [Inputs in physical units](@ref)). The surface
  temperature is then a result. [`temperature`](@ref) gives it on the fluid nodes, half a
  spacing from the wall; on a flat wall, the surface is warmer by about
  ``q_\text{lattice} / (2\kappa_\text{lattice})``. On a curved surface give `ThermalFlow` the
  `shape`; otherwise the heat let in follows the staircase of solid nodes, not the CAD area. Check the total with
  [`heat_flux`](@ref).
- **Resolution.** Choose the spacing from the thinnest thermal boundary layer that matters,
  then check the result on a grid twice as fine. Keep ``\tau`` and ``\tau_T`` above about
  0.51 and the lattice inflow speed at or below 0.1.
- **Buoyancy.** Build the `Simulation` with a per-node force and give `gravity`, `β` and `T_ref` to
  `ThermalFlow`. It works in a closed box and with an inlet and an outlet; read
  [Buoyancy with an inlet and an outlet](@ref) before choosing `T_ref` and the outlet.
- **Conduction inside the part** (conjugate heat transfer) is left out here: the block is
  either at a fixed temperature or lets a fixed heat flux into the air. The tutorial
  [A heat sink on a chip: conduction and air cooling](@ref) solves the temperature inside the parts as well.
