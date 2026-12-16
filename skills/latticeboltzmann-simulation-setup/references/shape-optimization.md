# Shape optimization (bodies set by a few parameters)

Numbers and results are those in notebooks/22_shape_optimization.md. Conditions: Apple M2, double precision, D2Q9, TRT.
The channel is 181×51, the body diameter is 12, Re = 20, with a velocity inflow and a density outflow.
The smallest example of checking the gradient is scripts/shape_gradient.jl (a few seconds). The example that runs the optimization is
scripts/22_shape_optimization.jl in the repository (tens of minutes). The conditions of the adjoint itself are in references/adjoint.md.

## Shape: `FourierShape`

- `FourierShape(center, radius, a)` is an area-preserving star-shaped 2D shape.
  - The contour radius is `r₀ (1 + Σ_k a_k cos kφ)` (`k = 2, 3, …`).
  - `r₀ = radius / √(1 + Σa²/2)`, so the area stays `π radius²` whatever the coefficients. No area constraint is needed.
  - `ArgumentError` unless `Σ|a_k| < 1`.
  - `k = 2` changes the aspect ratio, `k = 3` the front-back asymmetry.
  - `center` is the origin of the polar coordinates, not the centroid.
- `FourierBody(center, radius)` builds `p -> FourierShape(center, radius, p)` (a shape family).
- The parameter derivative of the SDF is hand-written (`sdf_parameter_gradient`) and agrees with Enzyme to 3e-16.
  - For other families (any function that takes `p` and returns a shape), `sdf_with_gradient` uses central differences. Accuracy is about 1e-9.

## Two routes

Build `design = ShapeDesign(family, sim; grid, width = 1, αmax = 1.5)` from a simulation `sim` without the body.
- Use `brinkman = 0`, `T = Float64`, CPU, `TwoGrid`.
- `grid` is the lattice coordinates. Use the same one as in the simulation you pass `shape` to.
- `design.active` is the nodes where the body may be placed (the fluid nodes of `sim`).

**Route A: SDF → smooth porosity**
- Map: `α = αmax (1 - tanh(d/ε))/2` (`ε = width`). Compute it with `inverse_permeability(design, p)` and
  set it with `set_inverse_permeability!`.
- Objective: `BrinkmanForce(direction; region)` (the sum of the drag force on the body `Σ α ρ u`).
  - The pressure drop (`pressure_objective`) includes the friction of the channel walls, so it cannot replace the body drag.
- Gradient: `design_gradient(design, p, r.brinkman_field)`.
- The smoothed area is `body_area(design, p)`. It is not exactly constant: in the notebooks/22 optimization it went 115.68 → 116.73.

**Route B: SDF → wall distance → interpolated bounce-back**
- Simulation: `Simulation(...; grid, shape = family(p))`.
- Objective: `wall_force_objective(sim, body, direction)` returns `InterpolatedWallForce`.
  - The interpolation of the returning distributions depends on `qw`, so it also has an explicit gradient with respect to `qw`.
  - `body` is the solid nodes of the body. Build it with `issolid(sim) .& design.active`.
- The adjoint (`adjoint_gradient`, `steady_adjoint`) returns `wall_distance_field`, the sensitivity with respect to the per-link wall distance.
- Gradient: `wall_distance_gradient(design, p, sim, r.wall_distance_field)`. It chains to `p` by the implicit function theorem.
- Compute the distances for another `p` with `wall_distances(design, p, sim)`.
  - `ArgumentError` if the layout of solid nodes differs from that of the shape given by `p`.
  - Forward evaluation is `forward_objective(sim, obj, n; wall_distance = qw)`.
  - Rebuild `wall_force_objective(...; wall_distance = qw)` with the same `qw` too.
- `steady_adjoint` uses `sim.qw`.
  - To change the distances, rebuild the simulation with the new shape and run it to the steady state.
  - `ArgumentError` if some fluid is not connected to a density boundary (interpolation does not conserve mass exactly).

```julia
r = adjoint_gradient(sim, wall_force_objective(sim, body, 1), 120)
g = wall_distance_gradient(design, p, sim, r.wall_distance_field)
```

## Record (notebooks/22)

- Gradient check (relative error against central differences):
  - Unsteady: route A 3e-10, route B 2.6e-9 with respect to `q` and 1e-8 with respect to `p`.
  - Steady: route A 6e-7 to 1.0e-6, route B 5e-7. Making the step size smaller, the error bottoms out at the error of convergence to the steady state.
- Optimization (from a circle, gradient descent + Armijo, accepting only points where the drag actually decreased): the drag decreased monotonically on both routes.
  - Route A: −23.5% (20 iterations). The final shape has length 17.7 and width 8.2 (the circle has diameter 12).
  - Re-evaluating the route A optimum with a sharp wall gives −24.0%.
  - Route B: −26.2% (15 iterations).
- The drag of the porous body is about 1.5 times that of a sharp wall with the same shape (ε = 1, αmax = 1.5), because the body is effectively thicker.
  The relative change with shape agrees well.
- Where solid nodes switch, the drag jumps by 2e-5 to 3e-5. This is 15 to 25% of the change over one step (Δa₂ = 0.0025).

## Exporting the shape (STL)

`isosurface(shape, grid; extrude = (zmin, zmax))` samples the SDF at the nodes of `grid` (any grid, finer than the flow
lattice for a smoother mesh) and returns a closed `TriangleMesh` of the solid; write it with `write_stl`. For the route A
optimum the cross-section is within 6.8e-4 of `π R²` at spacing 0.5 and 1.7e-4 at 0.25 (notebooks/54).

## Limitations

- The route B gradient keeps the layout of solid nodes fixed. The discontinuity from switching the layout is not in the gradient.
  - The line search accepts only points that decrease, which keeps the decrease monotonic.
  - For links that graze the wall, `∂q/∂p` becomes large and the gradient may jump.
- The route B optimization stopped at the shape constraint `Σ|a_k| ≤ 0.8`. The shape has small bumps on top and bottom. Its physical meaning has not been checked.
- Open-boundary flow leaves a period-2 component near the density outflow (eigenvalue about -1 + 1e-8 here, #79).
  - Since #79, `steady_state!` removes it by averaging two consecutive steps (scripts/43_steady_open_boundary.jl).
    scripts/22_shape_optimization.jl wraps `steady_state!` and averaged two steps itself when the period-2 component dominated.
  - With the new `steady_state!`, the floor of the route A steady gradient check stays at about 1.6e-6 (notebooks/43):
    it is not caused by this component.
- No comparison with known optimal shapes. The minimum-drag shape in Stokes flow is, in 3D, tangent to a cone with a 120° apex angle at the tips
  (Pironneau 1973, checked in the original), and in 2D has an interior angle of 102.5° at both front and rear tips (Richardson 1995, checked in secondary sources).
  Sources are in docs/references.md. The 4-term Fourier shape cannot represent sharp tips.
- The body diameter is only 12 nodes. Grid refinement, 3D and GPU have not been tried.
