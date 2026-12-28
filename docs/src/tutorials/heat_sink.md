```@meta
CurrentModule = LatticeBoltzmann
```

# A heat sink on a chip: conduction and air cooling

How hot does a chip get under a heat sink in a stream of air? This tutorial answers it from the CAD model, with the heat conduction in the parts and the
flow of the air solved together (conjugate heat transfer). It takes these steps:

1. Draw the air, the heat sink and the chip with [build123d](https://github.com/gumyr/build123d) and export each of them as a closed body.
2. Take the walls of the flow from the air, and give each part its material (`solids` of [`ThermalFlow`](@ref)).
3. Run to a steady state and read off the hottest temperature of the chip, the thermal resistance and the heat balance.
4. Check the result against simple estimates, and see how much it changes on finer grids.

The tutorial [From build123d to heat transfer: cooling a heated block](@ref) comes before this one: it explains the export, the choice of the lattice parameters and
the open boundaries, which are only repeated briefly here.

The case is a duct of 50 × 32 × 20 mm with a chip of 10 × 10 × 2 mm on its floor. On the chip stands an aluminium heat sink: a base of 20 × 20 × 2 mm and four fins along
the flow, 2 mm thick, 10 mm tall and 4 mm apart. The chip generates 0.5 W, and air enters at 20 °C and 0.1 m/s.

The Python part is not run when this documentation is built. Its output is in the repository under `test/data/heat_sink/`.

## 1. Three closed bodies from build123d

The script is `python/examples/heat_sink.py`. Its core (the full script also puts `python/` on the import path, so that `lbm_export` is found):

```python
from build123d import Align, Box, Pos
from lbm_export import Region, export_geometry, on_plane

def block(corner, size):
    return Pos(*corner) * Box(*size, align=Align.MIN)

def build_chip():
    return block((17, 11, 0), (10, 10, 2))

def build_sink():
    """The base and the fins. The fins start inside the base, so that the union does not have
    to handle coplanar faces."""
    sink = block((12, 6, 2), (20, 20, 2))
    for i in range(4):
        sink += block((12, 6 + 6 * i, 3), (20, 2, 11))
    return sink

def build_fluid():
    """The duct minus the parts. The chip that is cut out reaches 1 mm below the floor and 1 mm
    into the heat sink, again to avoid coplanar faces; the exported chip has its true size."""
    duct = block((0, 0, 0), (50, 32, 20))
    return duct - build_sink() - block((17, 11, -1), (10, 10, 4))

openings = {"inlet": Region("inlet", where=on_plane(x=0)), "outlet": Region("outlet", where=on_plane(x=50))}
common = {"unit": "mm", "tolerance": 0.05}
export_geometry(build_fluid(), "test/data/heat_sink/fluid", regions=openings, name="heat_sink_fluid", **common)
export_geometry(build_sink(), "test/data/heat_sink/sink", interior="solid", name="heat_sink", **common)
export_geometry(build_chip(), "test/data/heat_sink/chip", interior="solid", name="chip", **common)
```

```
$ uv run python/examples/heat_sink.py test/data/heat_sink
test/data/heat_sink/fluid: 92 triangles, volume 29400 (CAD 29400), inside fluid
  inlet    inlet       2 triangles, area 640 (CAD 640)
  outlet   outlet      2 triangles, area 640 (CAD 640)
  wall     wall       88 triangles, area 7800 (CAD 7800)
test/data/heat_sink/sink: 60 triangles, volume 2400 (CAD 2400), inside solid
  wall     wall       60 triangles, area 2720 (CAD 2720)
test/data/heat_sink/chip: 12 triangles, volume 200 (CAD 200), inside solid
  wall     wall       12 triangles, area 280 (CAD 280)
```

- **One directory per body**, all in the same coordinates and the same unit.
- **`interior="solid"` for the parts.** The default, `"fluid"`, says that the inside of the surface is the region of the flow, as it is for the air.
- **The parts must fill what is cut out of the air.** Every solid node that belongs to no part is an insulator. A thin gap between a part and the air, or between two
  parts, would keep the heat in without any other sign; `ThermalFlow` looks for such gaps and warns.
- All dimensions are whole millimetres, so with a spacing of 1, 1/2 or 1/3 mm every face lies on a face of the lattice cells.

## 2. The flow

```@example sink
using LatticeBoltzmann
using Printf

dir = joinpath(pkgdir(LatticeBoltzmann), "test", "data", "heat_sink")
air = read_geometry(joinpath(dir, "fluid"))
sink = read_geometry(joinpath(dir, "sink"))
chip = read_geometry(joinpath(dir, "chip"))
```

The properties of air near 20 °C, the operating point and the lattice. With the specific heat `c_p`, the [`UnitConverter`](@ref) also converts heat:

```@example sink
ν_air = 1.5e-5                # kinematic viscosity, m²/s
κ_air = ν_air / 0.71          # thermal diffusivity, m²/s (Prandtl number 0.71)
ρ_air, cp_air = 1.2, 1005.0   # density (kg/m³) and specific heat (J/(kg K))
U, T_in = 0.1, 20.0           # inflow speed (m/s) and temperature (°C)
P = 0.5                       # power of the chip, W

h = 1.0                       # grid spacing in mm, the unit of the geometry
uc = UnitConverter(D3Q19(); L = 0.020, U, ν = ν_air, ρ = ρ_air, N = 20 / h, u_lattice = 0.05, c_p = cp_air)
```

The Reynolds number on the height of the duct is 133: the flow is laminar. The spacing of 1 mm keeps this page fast, but it puts only 2 nodes across a fin and
4 across a gap; section 6 has finer grids. The walls of the flow are everything outside the air, so the parts are solid without being named:

```@example sink
grid = Grid(air; spacing = h)
solid = solid_mask(air, grid)
inlet, outlet = region_nodes(air, grid, "inlet"), region_nodes(air, grid, "outlet")
u = uc.u_lattice
sim = Simulation(D3Q19(), size(grid); collision = TRT(ν = viscosity(uc)), solid,
                 velocity = (I...) -> solid[I...] ? (0, 0, 0) : (u, 0, 0),
                 velocity_bc = (I...) -> inlet[I...] ? (u, 0, 0) : nothing,
                 density_bc = (I...) -> outlet[I...] ? 1 : nothing,
                 outflow = AveragedOutflow())
nothing # hide
```

## 3. The materials

A [`SolidMaterial`](@ref) has a conductivity, a heat capacity and a heat source per volume. The power of the chip is divided by the volume of its CAD model:

```@example sink
V_chip = LatticeBoltzmann.volume(chip.mesh) * chip.unit_to_m^3      # m³
c_air = ρ_air * cp_air                                              # J/(m³ K)
aluminium = SolidMaterial(conductivity = 200.0, heat_capacity = c_air)
package = SolidMaterial(conductivity = 2.0, heat_capacity = c_air, heat_source = P / V_chip)
```

- **The heat capacity is that of air, on purpose.** The steady temperature does not depend on it, only the time to get there does. Aluminium stores 2000 times
  as much heat per volume as air and would need a run longer by about that factor. For a transient, give the true values.
- **The conductivity of the chip is an effective value** for the whole package, silicon and mould compound together, with the heat generated evenly in it. Take it from the data
  sheet of a real component. The conductivity of the heat sink is that of a common aluminium alloy.
- The parts are in perfect contact. A layer of thermal paste would need a body of its own, at least one node thick.

The geometries themselves select the nodes:

```@example sink
tf = ThermalFlow(sim, uc; κ = κ_air, initial = T_in, geometry = air, grid,
                 solids = (sink => aluminium, chip => package),
                 boundaries = ("inlet" => InletTemperature(T_in), "outlet" => OutletZeroGradient()))
```

No condition is given at the surfaces of the parts: the temperature and the heat flux are continuous there. The walls of the duct are insulated.

The parts fit the solid nodes of the flow, so there was no warning. The heat is generated in the nodes of the chip, so their volume must be that of the CAD model:

```@example sink
@printf("chip %d nodes, %.0f mm³ (CAD 200); heat sink %d nodes, %.0f mm³ (CAD 2400)\n",
        count(solid_mask(chip, grid)), count(solid_mask(chip, grid)) * h^3,
        count(solid_mask(sink, grid)), count(solid_mask(sink, grid)) * h^3)
```

## 4. Running to a steady state

The air passes the duct once in 0.5 s, or 1000 steps. Watch the hottest temperature of the chip and the heat that enters the air:

```@example sink
watts(selector) = to_physical(uc, :heat_flow, heat_flux(tf, selector))
for _ in 1:6
    step!(tf, 1000)
    @printf("%5d steps: chip at most %.2f °C, heat into the air %.4f W\n", tf.nsteps,
            maximum_temperature(tf, chip).value, watts(sink) + watts(chip))
end
```

The time in this run has no meaning, since the parts have the heat capacity of air. Only the final state counts.

## 5. Results

### Hottest temperature and thermal resistance

```@example sink
hot = maximum_temperature(tf, chip)
R = (hot.value - T_in) / P
@printf("hottest node: %.2f °C at (%.1f, %.1f, %.1f) mm\n", hot.value, hot.position...)
@printf("thermal resistance from the chip to the incoming air: %.1f K/W\n", R)
@printf("heat sink: %.2f to %.2f °C\n", minimum_temperature(tf, sink).value, maximum_temperature(tf, sink).value)
```

The chip is hottest at its bottom, slightly downstream of its centre (22, 16): the air that reaches the rear of the heat sink is already warm. The heat sink is almost at one
temperature, so the resistance lies nearly all between its surface and the air, and in the chip itself. As long as the material properties are constant, all temperature
differences are proportional to the power, and `R` holds for any power.

### Heat balance

```@example sink
@printf("into the air: heat sink %.4f W, chip %.4f W; out through the outlet %.4f W\n",
        watts(sink), watts(chip), -watts("outlet"))
```

[`heat_flux`](@ref) of a part is the heat that crosses its surface into the air, not the heat it passes on to another part. 99 % of the heat of the chip goes through the heat sink. The sum
is the power of the chip and also what leaves through the outlet.

### Two simple estimates

```@example sink
L, A, k = 0.002, 1e-4, 2.0                      # thickness, area and conductivity of the chip
drop = P * L / (2k * A) * (1 - (h * 1e-3 / 2L)^2)
@printf("across the chip: %.2f K, one-dimensional estimate %.2f K\n", hot.value - maximum_temperature(tf, sink).value, drop)
T_out = T_in + P / (c_air * U * 640e-6)
@printf("mean temperature of the air at the outlet from the balance: %.1f °C\n", T_out)
```

- **Across the chip.** With all the heat leaving through its top, the temperature falls by ``P L / (2 k A)`` = 2.5 K from the bottom to the top. The hottest node lies half a spacing above the
  bottom, which gives the factor. The bottom surface itself is hotter by the rest, 0.16 K on this grid.
- **Heating of the air.** The air can only take up the heat by warming up, on average by 6.5 K. That is a large part of the 18 K between the heat sink and the incoming air:
  a faster stream would help more than a better metal.

### Temperature in two planes

```@example sink
using CairoMakie
CairoMakie.activate!(type = "png")   # hide
centres(d) = grid.origin[d] .+ ((1:size(grid)[d]) .- 0.5) .* grid.spacing
jy, ix = argmin(abs.(centres(2) .- 13.5)), argmin(abs.(centres(1) .- 23.5))
look = (; coordinates = grid, outline = air, outlinecolor = :white, colormap = :inferno, colorrange = (T_in, hot.value))
fig = Figure(size = (800, 640))
ax1 = Axis(fig[1, 1]; aspect = DataAspect(), xlabel = "x (mm)", ylabel = "z (mm)",
           title = "along the flow, through a fin: y = $(centres(2)[jy]) mm")
p = fieldplot!(ax1, tf.field, :scalar; slice = 2 => jy, look...)
ax2 = Axis(fig[2, 1]; aspect = DataAspect(), xlabel = "y (mm)", ylabel = "z (mm)",
           title = "across the flow: x = $(centres(1)[ix]) mm")
fieldplot!(ax2, tf.field, :scalar; slice = 1 => ix, look...)
Colorbar(fig[1:2, 2], p; label = "T (°C)")
fig
```

The white line is the surface of the air. The walls of the duct are grey; the heat sink and the chip have a temperature of their own. The heat sink has nearly one colour, the chip is hotter towards
its bottom. The air between the fins is already warm where it meets the middle of the heat sink, and little of the cold air above and beside the fins is used.

One layer of air behind the fins appears hotter than the metal it touches, by up to 1.1 K, which is impossible: the grid is too coarse for the thin layer in which the temperature changes there
(``U h / \kappa`` = 4.7 per node). In the same way some air is up to 1.0 K colder than the inlet. With half the spacing both are below 0.1 K.

## 6. Finer grids, and what to trust

`scripts/89_cad_heat_sink.jl` runs the same case for 10 passages of the air with spacings of 1, 1/2 and 1/3 mm, at the same lattice inflow speed (single precision; CPU, 4 threads of an
Apple M2 shared with other work, so the times are only a rough guide).

| `h` (mm) | grid | nodes across a fin / a gap / the chip | ``\tau`` | steps | hottest node (°C) | ``R`` (K/W) | heat sink, mean (°C) | across the chip: result / estimate (K) | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 52 × 34 × 22 | 2 / 4 / 2 | 0.522 | 10000 | 40.38 | 40.75 | 37.80 | 2.41 / 2.34 | 10 |
| 1/2 | 102 × 66 × 42 | 4 / 8 / 4 | 0.545 | 20000 | 40.60 | 41.19 | 37.96 | 2.47 / 2.46 | 199 |
| 1/3 | 152 × 98 × 62 | 6 / 12 / 6 | 0.568 | 30000 | 40.61 | 41.22 | 37.97 | 2.48 / 2.48 | 886 |

On all grids the heat into the air equals the power to better than 0.001 %, and the hottest temperature changes by less than 0.0001 K during the last passage. The differences quoted below are taken before rounding.

- **The grid.** The hottest temperature changes by 0.22 K, 1 % of its rise above the inlet, from 1 mm to 1/2 mm and by 0.02 K from there to 1/3 mm. About half of the first change, 0.12 K, comes
  from the hottest node moving closer to the bottom of the chip.
- **The lattice speed.** The refinement does not show the error of the weakly compressible flow, which depends on `u_lattice` and not on the spacing. On the 1 mm grid the hottest node is at 39.58, 40.38 and
  40.56 °C with `u_lattice` = 0.1, 0.05 and 0.025. The error falls with the square of the speed, so about 0.25 K are left at 0.05, more than between the two finer grids. Next to the heat sink the air is 2.4 times as fast as at the inlet.
- **Conduction and convection separately.** With an extremely good conductor (20 000 W/(m K)) as both materials the parts are practically at one temperature. The hottest node then gives 35.557 K/W. A run without any conduction,
  the surfaces of both parts held at one temperature with `WallTemperature`, gives 35.563 K/W. The two use different boundary treatments and agree to 0.02 %.
- **The heat capacity of the solids** does not matter: with 10 times the value the final temperatures are the same in all digits shown.

What has not been checked, or is left out:

- **There is no reference value for this geometry**, neither measured nor from another code. The checks above show that the equations are solved consistently, not that the model describes a real heat sink.
- **Buoyancy is neglected, and it is not small by the usual criterion**: the Richardson number ``g \beta \Delta T H / U^2`` is about 1. With buoyancy (`T_ref` at the mean outlet temperature, 1 mm grid) the
  hottest node is at 40.16 °C, 0.21 K lower. The effect stays that small only for this case. With `T_ref` at the inlet temperature the run diverged; see [Buoyancy with an inlet and an outlet](@ref).
- **Also neglected**: radiation, thermal contact resistance, heat into a circuit board, and the change of the properties of air with temperature. In real devices the contact and the board are often as important as the air.
- **Flat faces on cell faces.** The surfaces of the parts are staircases of nodes. Here that is exact, because every face lies on a cell face on all three grids. For round pins or inclined fins it is not, and the error
  falls more slowly ([Conduction in solids](@ref)).
- **The uniform inflow** 12 mm in front of the heat sink and the outlet 18 mm behind it are choices of the model. A longer duct was not tried.

## Your own heat sink

- **One body per material.** Export every part that has its own material or heat source, and cut all of them out of the air. Parts may touch; where they overlap, the later pair of `solids` wins.
- **Parts below the floor.** `Grid(air; spacing)` covers the air and one more node on each side. For a board or a chip below the floor give enough `padding`, for example
  `Grid(air; spacing, padding = 5)`; otherwise the part is cut off, with a warning.
- **Resolution.** Choose the spacing from the gaps and the thickness of the fins, and check it on a finer grid. Give inclined or curved parts more nodes: their surfaces are staircases for the heat
  ([Conduction in solids](@ref)).
- **Speed.** ``U h / \nu`` in the inlet, here 6.7, is limited by the stability of the open boundaries (a warning is given above about 9 at this ``\Lambda``). A faster stream needs a finer grid, and
  a turbulent one a turbulence model.
- **Without CAD.** Shapes work in the same way: `Box((17, 11, 0), (27, 21, 2)) => package`.
