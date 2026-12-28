# Scalar field and phase field

Both are distributions separate from the fluid, carried by a given velocity field (one-way coupling).
Feedback on the fluid (buoyancy, surface tension, density differences) is not added automatically.
For heat transfer (natural, forced and mixed convection) use `ThermalFlow` (see "Heat transfer" below),
which feeds the buoyancy back through a per-node force. For gas-liquid two-phase flow, where surface tension and density
differences act on the fluid, use `TwoPhase` ([two-phase.md](two-phase.md)).

## Common usage

- With your own velocity field: `ScalarField(lattice, dims; κ, velocity, solid, T, backend, …)`.
  `velocity` is a uniform tuple, a function, or an array of shape `(dims..., D)`. Advance with `step!(field, n)`.
- Coupled with the fluid: `ScalarField(sim; κ, …)`, `PhaseField(sim; mobility, width, …)`. Dims, precision,
  backend and solid nodes follow `sim`. Advance in turn with the fluid:

```julia
sim = Simulation(D2Q9(), (64, 32); collision = TRT(ν = 0.1), force = (1e-5, 0),
                 solid = (i, j) -> j == 1 || j == 32)
field = ScalarField(sim; κ = 0.05, initial = (i, j) -> i < 8 ? 1 : 0)
for _ in 1:1000
    step!(sim)           # advance the fluid one step
    step!(field, sim)    # advance the scalar one step in that velocity field (does not advance sim)
end
φ = scalar(field)
```

- For your own time-dependent velocity field, use `step!(field, u)` (`u` is an array of the same type, precision and backend as the distributions).
- Values: `scalar(field)`. Solid nodes hold `reference` in a `ScalarField` (conducting ones their own solution) and 0 in a `PhaseField`.
- ParaView: `write_vti("out.vti", sim; fields = ("concentration" => field,))` writes the scalar next to the
  density and velocity (any array of size `size(sim)` or `(size(sim)..., D)` can be added the same way).
- The total amount is conserved with periodic domains and walls at solid nodes (to rounding error).

How the boundaries of the fluid are treated on the scalar side (the same for both fields):

- Open-boundary nodes are plain fluid nodes unless something is specified, and the edges stay periodic. `ScalarField` can
  specify inflow and outflow with `inflow` / `outflow` ("Scalar boundary conditions" below). `PhaseField` has neither.
- The wall distances of interpolated bounce-back are not used by default: scalar walls are halfway walls and can be up to
  half a lattice spacing away from the fluid walls. `ScalarField` (and `ThermalFlow`) take `shape` and `grid`, the ones the
  `Simulation` was built with, to put their walls at the true position ("Curved walls" below); `PhaseField` does not.
- Moving walls are treated as stationary walls (`ArgumentError` with `shape`).

## ScalarField (temperature, concentration)

- `κ`: diffusivity (required). `τ = κ / c_s² + 1/2`. `c_s²` is 1/3 for `D2Q5()` and 1/4 for `D3Q7()`.
  A number, or per node as an array or a function of the indices: then `∇·(κ ∇φ)` (flux form) is solved, second order, and an
  interface halfway between nodes is exact in steady 1D conduction. Fixed after construction; `diffusivity(field)` returns the array. Not
  accepted by `ThermalFlow`, `NernstPlanckPoisson`, `ButlerVolmerElectrode` (`ArgumentError`).
- Conduction in solids: `conducting` (Bool array or function, solid nodes where `φ` is solved too) and `capacity` (heat capacity per node over that of the
  fluid, 1 in the fluid) with `κ` per node as the conductivity over the fluid's heat capacity. For heat use `ThermalFlow(…; solids)` below.
- Lattice: when coupled with the fluid, the default is `D2Q5()` in 2D and `D3Q7()` in 3D. `D2Q9()` and others also work.
- `Λ = nothing` (BGK) or a number (the magic parameter of TRT). For pure diffusion and flows with walls (Taylor dispersion)
  TRT (`Λ = 1/6` to `1/4`) had smaller errors; for advection–diffusion in a uniform flow without walls BGK had smaller errors (notebooks/12).
- The equilibrium distribution is linear in the velocity, so the diffusivity in the flow direction becomes `κ (1 - u²/c_s²)` (at `u = 0.1`, about 3% smaller for D2Q5 and about 4% smaller for D3Q7).
- `reference`: a reference value that prevents cancellation in single-precision simulations where `φ` varies by small amounts around `φ₀`.
- `advect_deviation = false`: `true` carries `φ - φ₀` instead of `φ` (`∂φ/∂t + ∇·((φ - φ₀) u) = …`). The lattice flow is weakly
  compressible (`∇·u = O(Ma²)`), so in the default conservative form a constant offset of `φ` acts as a spurious source
  `-φ₀ ∇·u`; with `true` the result depends only on `φ - φ₀` (temperatures in °C or K give the same result). Use it for
  temperatures (`ThermalFlow` does); keep the default for ions, whose electromigration velocity has a real divergence.

### Scalar boundary conditions and sources

Each keyword takes a function of the node indices (`nothing` for nodes without the condition) or an
array; `wall_value` and `wall_flux` apply to solid nodes, `inflow` and `outflow` to open fluid nodes on
the edges of the box.

```julia
nx, ny = 96, 22
wall(i, j) = j == 1 || j == ny
sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.05), solid = wall,
                 velocity_bc = (i, j) -> i == 1 ? (0.05, 0.0) : nothing,
                 density_bc = (i, j) -> i == nx ? 1.0 : nothing)
field = ScalarField(sim; κ = 0.02,
                    wall_value = (i, j) -> j == 1 ? 1.0 : nothing,    # fixed value (Dirichlet)
                    wall_flux = (i, j) -> j == ny ? 1e-4 : nothing,   # flux into the fluid (Neumann)
                    inflow = (i, j) -> i == 1 ? 0.0 : nothing,        # fixed inflow value
                    outflow = (i, j) -> i == nx,                      # zero gradient
                    source = 1e-5)                                    # number, array or function
for _ in 1:1000
    step!(sim)
    step!(field, sim)
end
```

- `wall_value`: anti-bounce-back, the value on the wall halfway between the solid and the fluid node
  (second order). `wall_flux`: flux per unit wall area into the fluid, exact on flat walls. Solid
  nodes without either are impermeable (zero flux).
- Curved walls: pass `shape` (SDF, triangle mesh or CAD geometry) and `grid` to `ScalarField` / `ThermalFlow`. `wall_value` is then second order at the
  true wall, `wall_flux` counts per true area (a circle gets `π D j`, not `4D j`), `nusselt` divides by the true area. Flux and insulated walls are
  first order in the temperature next to the wall. Use `Λ = 1/4`: with BGK and a large `κ` (about 1) the walls are no better than the staircase.
  `ArgumentError` with moving walls, `openings`, `NernstPlanckPoisson`, `ButlerVolmerElectrode`, `PoissonSolver(field)`. Up to 9 % slower.
  ```julia
  body, grid = Sphere((nx / 4, ny / 2), D / 2), Grid((nx, ny))
  sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = ν), shape = body, grid)
  tf = ThermalFlow(sim; κ, Λ = 1 / 4, shape = body, grid, boundaries = (issolid(sim) => WallTemperature(1.0),))
  ```
- Change values between steps with `set_wall_value!`, `set_wall_flux!` (a number replaces the other
  kind on those nodes), `set_inflow!`. The kind of open node is fixed at construction.
- `boundary_flux(field)`: per fluid node, what enters through the boundaries in the next step (mass
  balance of a channel, flux through an electrode).
- `source`: second order (half-step shift as Guo's forcing). `set_source!(field, S)` replaces it
  between steps; start from an array if it will vary per node. On a GPU, a device array of the field's
  own type is copied on the device.
- Reactions that depend on `φ` or couple several fields: operator splitting, advance each field with
  `step!`, solve the reaction per node, write back with `set_scalar!(field, φ)` (keeps the
  non-equilibrium part). Example A + B → C: `scripts/33_scalar_source.jl` in the repository.
- Use D2Q5 / D3Q7 with `wall_value`, `inflow`, `outflow` in shear flows (D2Q9 has about 1% error at
  outflow corners). With the fluid's open boundaries, weak compressibility makes the outflow `Σu`
  differ from the inflow by about 2% at `Ma ≈ 0.09`, which shows up as the same difference in `φ`
  at the outlet; the scalar mass balance itself closes to rounding.
- Not used by `adjoint_gradient`. With MPI: `ScalarField(dsim; κ, …)` (references/distributed.md); only with a flow, there is
  no distributed `ScalarField(lattice, dims; …)`.

## Heat transfer: ThermalFlow (temperature + flow, Boussinesq buoyancy)

`ThermalFlow(sim; κ, gravity, β = 1, T_ref, boundaries, …)` builds the temperature field
(`ScalarField(sim; κ, …)`; its keywords such as `Λ`, `lattice`, `initial`, `reference` pass through)
and couples it with the flow. `step!(tf, n)` computes the buoyancy `F = -β (T - T_ref) g` on the
device from the temperature, advances the flow, then the temperature in the new velocity (the same
order as the loop with `set_force!` below).

```julia
H = 32; N = H + 2; Pr = 0.71; Ra = 1e4
ν = 0.1 * H * sqrt(Pr / Ra); κ = ν / Pr; gβ = Ra * ν * κ / H^3   # ΔT = 1, U0 = sqrt(gβΔT H) = 0.1
wall(i, j) = i == 1 || i == N || j == 1 || j == N
hot(i, j) = i == 1
cold(i, j) = i == N
sim = Simulation(D2Q9(), (N, N); T = Float64, collision = TRT(ν = ν), solid = wall,
                 force = zeros(N, N, 2))                    # buoyancy needs a per-node force
tf = ThermalFlow(sim; κ, Λ = 3 / 16, gravity = (0, -gβ), T_ref = 0.5, initial = 0.5,
                 boundaries = (hot => WallTemperature(1.0), cold => WallTemperature(0.0)))
step!(tf, 20_000)
nusselt(tf, hot; L = H, ΔT = 1)     # 2.254; de Vahl Davis 2.243
```

- `gravity` points down (`(0, -g)`), so hot fluid rises; any direction, 2D and 3D. From the
  dimensionless numbers: `κ = ν / Pr`, `β |g| = Ra ν κ / (ΔT H³)`; keep `√(β |g| ΔT H) ≲ 0.1`.
- Physical units: `ThermalFlow(sim, uc; …)` with a `UnitConverter` takes the same keywords in SI units: `κ` m²/s,
  `gravity` m/s², `β` 1/K, `WallHeatFlux(q)` W/m², `source` W/m³, temperatures all in °C or all in K. Fluxes and
  sources need `c_p` in the converter; `gravity` needs `β` and T_ref; without T_ref give `initial`. Outputs other than
  temperatures stay in lattice units: `to_physical(uc, :heat_flow, heat_flux(tf, wall))` is W (W/m in 2D; the kind is not
  `:heat_flux_density`, which is W/m²). With Unitful the inputs can be quantities; temperatures with units become kelvin.

```julia
uc = UnitConverter(D2Q9(); L = 0.01, U = 0.005, ν = 1.5e-5, ρ = 1.2, N = 16, τ = 1.0, c_p = 1005.0)   # air
bottom(i, j) = j == 1
top(i, j) = j == 18
sim = Simulation(D2Q9(), (4, 18); collision = TRT(ν = viscosity(uc)), solid = (i, j) -> bottom(i, j) || top(i, j))
tf = ThermalFlow(sim, uc; κ = 2.1e-5, initial = 20.0,
                 boundaries = (bottom => WallHeatFlux(50.0), top => WallTemperature(20.0)))
step!(tf, round(Int, to_lattice(uc, :time, 60.0)))
maximum_temperature(tf).value                              # °C
to_physical(uc, :heat_flow, heat_flux(tf, bottom))         # W per metre of depth
```

- Temperature scale: °C, K or a dimensionless temperature give the same result (to rounding). The field
  carries `T - T₀` (`advect_deviation = true`) with `T₀ = reference`, which defaults to the reference
  temperature T_ref, else to a uniform `initial` (forced convection: start at the inlet temperature),
  else 0. With buoyancy give T_ref in the same scale (it is 0 when not given). `heat_flux` through
  inlets and outlets counts the heat carried by the flow from `T₀`. A field built by hand (second form
  `ThermalFlow(sim, field)` or the loop below) needs `advect_deviation = true` for the same behaviour.
- `gravity = nothing`: forced convection (no per-node force needed, works with `velocity_bc` /
  `density_bc`). Buoyancy works with them too. A constant outlet density is inconsistent with a
  stratified outflow along gravity (horizontal channel, vertical outlet): a spurious flow over about one channel height. Set T_ref near the
  temperature of the outflow (= the inlet temperature if it leaves at about that; the mean outlet temperature if the walls heat it), or give
  `density_bc` the hydrostatic profile, `∂ρ/∂y = -3β (T - T_ref) g_y` (`scripts/80_buoyancy_open_boundaries.jl`).
  `body_force` adds a uniform force to the buoyancy (mixed convection in a periodic channel).
- `boundaries`: pairs `selector => condition`. Conditions: `WallTemperature(T)`, `WallHeatFlux(q)`,
  `Insulated()` (solid nodes), `InletTemperature(T)`, `OutletZeroGradient()` (open nodes). Selectors:
  a function of the indices returning `true`, a `Bool` array, a closed body (shape, `TriangleMesh`, or `CADGeometry` exported with
  `interior="solid"`: the nodes inside it; pass `grid`), or a region name of `read_geometry` (pass `geometry` and `grid`). Later pairs override earlier ones; a pair that selects nothing throws.
- Turbulence: with `Smagorinsky` or `WALE` in the flow, the temperature diffuses with the molecular `κ` alone unless
  `Pr_t = …` is given (`ThermalFlow(sim; κ, Pr_t = 0.85, …)`, first form only; no default value): then `κ + ν_t / Pr_t` per node, updated on the
  device at every step (about 0.5–0.75 times the speed on the CPU). `diffusivity(tf.field)` is the effective diffusivity; `nusselt` divides by the molecular `κ`.
- Conjugate heat transfer: `solids = selector => SolidMaterial(; conductivity, heat_capacity, heat_source = 0)` (or a tuple of pairs; selector: function, `Bool` array or closed body with `grid`, no
  region names) solves the temperature in those solid nodes too. Ratios to the fluid (`k_s/k_f`, `(ρc_p)_s/(ρc_p)_f`) in `ThermalFlow(sim; …)`, W/(m K), J/(m³ K), W/m³ in
  `ThermalFlow(sim, uc; …)` (or `density` and `specific_heat`). No condition at the interface; `boundaries` on conducting nodes throws (`Insulated()` has no effect); other solid nodes stay walls.
  Default `Λ = 1/4`; keep it. For a steady state set the heat capacity of the solid to about that of the fluid: the solution is the same and the run far shorter.
  `heat_flux(tf, solid)` is the heat into the fluid (at steady state = the heat generated). Surfaces are staircases. `ArgumentError` with `shape` of the temperature
  or a moving conducting solid. Works with MPI (selectors in global indices, functions or `Bool` arrays; closed bodies throw, give `solid_mask(body, grid)`).
  CAD parts: export the fluid region and each part (`interior="solid"` in `python/lbm_export.py`) to their own directories, same coordinates and unit;
  `solid = solid_mask(air, grid)` for the flow, `solids = (sink => m1, chip => m2)` with `grid`, then `maximum_temperature(tf, chip)`. Do not ignore the warnings:
  "separate a body from the fluid" means an insulating layer of solid nodes, "extends beyond the lattice" that heat is cut off (more `padding` in `Grid`).
  Power in W: `heat_source = P / (volume(chip.mesh) * chip.unit_to_m^3)`. Example: `docs/src/tutorials/heat_sink.md`.

```julia
chip(i, j) = 20 <= i <= 30 && 2 <= j <= 8           # solid nodes of `sim`
tf = ThermalFlow(sim; κ, solids = chip => SolidMaterial(conductivity = 100, heat_capacity = 1, heat_source = 1e-5),
                 boundaries = (inlet => InletTemperature(0.0), outlet => OutletZeroGradient()))
```

- Outputs: `heat_flux(tf, selector)` (link by link, positive into the fluid), `nusselt(tf, selector; L, ΔT)`
  (`Nu = (Q/A) L / (κ ΔT)`, the area A is the number of axial links by default), `mean_temperature(tf)`, `temperature(tf)`,
  `maximum_temperature(tf[, selector])` and `minimum_temperature` (`(; value, index, position)`, solid nodes left out unless they conduct;
  `position` is `nothing` without `grid`).
  On a curved wall give `ThermalFlow` the `shape`: A is then the true area. Without it the default A is the area of the halfway staircase, and refining does not fix it: about `4D`
  instead of `π D` for a circle of diameter D (Nu about 21 % too low, a factor `π/4`), about `1.5 π D²` instead of
  `π D²` for a sphere. Pass the true area, for a circle (2D) `nusselt(tf, body; L = D, ΔT, area = π * D)`.
  `write_vti("out.vti", tf)` writes density, velocity, solid and `temperature` (the temperature as is, also at
  solid nodes, where it holds the reference value unless they conduct).
- Staggering: the force uses `T^n`, the temperature `u^{n+1}`; a coupling error of order Δt that is
  second order in the diffusive scaling and vanishes in steady states (`scripts/65_thermal_flow_staggering.jl`).
- Validation: de Vahl Davis cavity (`scripts/64_thermal_flow_cavity.jl`), Rayleigh–Bénard onset near
  Ra = 1708 (`scripts/66_rayleigh_benard_onset.jl`), heated cylinder in cross flow at Re = 10–40 against
  Bharti et al. 2007 (`scripts/67_heated_cylinder.jl` with a halfway staircase for the temperature,
  `scripts/83_heated_cylinder_curved_walls.jl` with `shape` for both). Works with `EsotericPull`, GPU backends and 16-bit
  storage (check the Nusselt number against `Float32` storage). With MPI: `ThermalFlow(dsim; …)`, see references/distributed.md.

## Buoyancy by hand and other per-node forces

`Simulation(...; force = F)` takes a per-node force: an array of shape `(dims..., D)` or a function of
the indices returning a tuple (`nothing` means zero). It enters through Guo's forcing term, like the
uniform force, and `velocity(sim)` includes the half-step shift `F/(2ρ)` with the force of each node. `set_force!(sim, F)`
replaces it between steps (array, function, or a tuple for the same force everywhere). The kind of
force is fixed at construction: start from `zeros(dims..., D)` if the force will vary later.

```julia
H = 64; N = H + 2; Pr = 0.71; Ra = 1e4
ν = 0.1 * H * sqrt(Pr / Ra); κ = ν / Pr; gβ = Ra * ν * κ / H^3   # ΔT = 1, U0 = sqrt(gβΔT H) = 0.1
wall(i, j) = i == 1 || i == N || j == 1 || j == N
F = zeros(Float64, N, N, 2)
sim = Simulation(D2Q9(), (N, N); T = Float64, collision = TRT(ν = ν), solid = wall, force = F)
field = ScalarField(sim; κ, initial = (i, j) -> 1 - (i - 1.5) / H, reference = 0.5, advect_deviation = true)
for n in 1:1000
    F[:, :, 2] = map(θ -> gβ * (θ - 0.5), scalar(field))   # Boussinesq: F_y = g β (T - T_m)
    set_force!(sim, F)
    step!(sim)
    step!(field, sim)
end
```

- `velocity(sim)` right after `set_force!` still uses the force of the last step (the new one takes
  effect at the next `step!`).
- On a GPU, pass a device array of the simulation's own type (`similar(sim.u)`); it is copied on the
  device. Host arrays and functions are transferred.
- Fixed wall temperatures: `ScalarField(sim; κ, wall_value = (i, j) -> i == 1 ? 1.0 : i == N ? 0.0 : nothing)`.
  `scripts/30_boussinesq_cavity.jl` reproduces Nu = 2.245 (Ra = 1e4) and 4.525 (Ra = 1e5) at H = 128
  for the de Vahl Davis cavity by editing the distributions by hand; `wall_value` gives bitwise the
  same fields (`scripts/34_boussinesq_wall_value.jl`).
- Works with open boundaries (references/boundaries.md). The adjoint accepts a per-node force held fixed over the rollout (not
  with open boundaries, not `topology_optimize!`), but does not differentiate through the coupling to a `ScalarField` (buoyancy). A linear friction `-γ ρ u` is `brinkman = γ` (`0 ≤ γ < 2`).
- Validation (Kolmogorov flow, second order; bitwise checks): `scripts/29_force_field_validation.jl`.

## Poisson equation (electric potential)

`PoissonSolver` solves `-ε ∇²ψ = f` on the nodes of the flow (same solid nodes, halfway walls,
periodic edges, lattice units). Conjugate gradients with a Jacobi preconditioner, KernelAbstractions
kernels (GPU as is), no allocation per solve on the CPU.

```julia
nx, ny = 64, 34
wall(i, j) = j == 1 || j == ny
sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.1), solid = wall,
                 force = zeros(Float32, nx, ny, 2))
cation = ScalarField(sim; κ = 0.05, initial = 1.0)
anion = ScalarField(sim; κ = 0.05, initial = 1.0)
poisson = PoissonSolver(sim; ε = 1.0, wall_flux = -1e-4)   # surface charge on the walls
ψ, E = zeros(Float32, nx, ny), zeros(Float32, nx, ny, 2)
for n in 1:100
    ## (the ions only diffuse and follow the flow here; NernstPlanckPoisson below adds the migration)
    ρe = scalar(cation) .- scalar(anion)
    stats = solve_poisson!(poisson, ψ, ρe)    # ψ on entry is the initial guess (warm start)
    electric_field!(E, poisson, ψ)            # E = -∇ψ, shape (dims..., D)
    set_force!(sim, ρe .* E)
    step!(sim)
    step!(cation, sim)
    step!(anion, sim)
end
```

- Forms: `PoissonSolver(dims; ε, T, backend, solid, wall_value, wall_flux, shape, grid)`,
  `PoissonSolver(sim; ε, wall_value, wall_flux, interpolated)`, `PoissonSolver(field; ε, …)`.
  `wall_value` / `wall_flux` are given as for `ScalarField` (function of the indices on solid nodes
  returning `nothing` for none, array, or number). Change them with `set_wall_value!` / `set_wall_flux!`.
- `wall_value`: fixed potential at the halfway wall (second order; a uniform `f` between flat walls
  gives the exact parabola plus `f/(8ε)`). `wall_flux`: `j = -ε ∂ψ/∂n` into the fluid, the surface
  charge. Solid nodes without either: zero flux (uncharged insulator).
- `solve_poisson!(solver, ψ, f; tol, maxiter)` returns `(; iterations, residual, converged, background)`;
  not converging is no error. Defaults `tol = 1e-10` (Float64), `1e-7` (Float32); the error of `ψ`
  can be 100-1000 times `tol` when the walls carry most of the right side.
- No fixed value in a connected part of the fluid (periodic box, only charged walls): the mean of the
  source plus the wall fluxes over that part is removed (uniform neutralizing background, returned
  as `background`; in the example above the wall charge alone gives a nonzero one) and
  `ψ` has zero mean there. Two such parts: `ArgumentError`.
- Curved walls: staircase walls make `ψ` first order and the field wrong by O(1) at nodes next to the wall.
  `shape` (or a `Simulation` built with `shape`) uses the wall distances for `wall_value`: `ψ` second
  order, the field first order next to the wall. `wall_flux` counts every staircase face with unit area
  (total charge too large by about 4/π on a circle).
- Iterations from scratch grow linearly with the size (about 3N in 2D, 4N in 3D for a box of side N
  at `tol = 1e-10`); warm starts from the previous `ψ` save 25-75%. Uniform `ε` only, no MPI
  (`DistributedSimulation` throws). A uniform applied field is not periodic as a potential: add it to the field array.
- Validation and timings: `scripts/37_poisson.jl` in the repository; manual page "Poisson equation".

## Electrokinetics: NernstPlanckPoisson (ions + potential + flow)

`NernstPlanckPoisson` couples ion `ScalarField`s (valence `z`), a `PoissonSolver` and a `Simulation`.
Each ion is advected by `u + z D E / V_T` (electromigration), `-ε∇²ψ = e Σ z c`, and the flow gets
`ρ_e E` as a per-node force. Lattice units; `V_T = k_BT/e` (`thermal_voltage`, default 1: ψ in units
of k_BT/e) and `e` (`charge`, default 1).

```julia
nx, ny = 1, 66
wall(i, j) = j == 1 || j == ny
c₀, λ = 1e-4, 4.0
ε = 2λ^2 * c₀                                    # Debye length λ_D = √(ε V_T / (2 e c₀)) nodes
sim = Simulation(D2Q9(), (nx, ny); T = Float64, collision = TRT(ν = 1/6), solid = wall,
                 force = zeros(nx, ny, 2))      # per-node force required
H = ny - 2
ψ₀(j) = cosh((j - 1.5 - H / 2) / λ) / cosh(H / (2λ))  # Debye–Hückel estimate of ψ/ζ
cation = ScalarField(sim; κ = 0.05, reference = c₀, initial = (i, j) -> c₀ * exp(-ψ₀(j)))
anion = ScalarField(sim; κ = 0.05, reference = c₀, initial = (i, j) -> c₀ * exp(ψ₀(j)))
poisson = PoissonSolver(sim; ε, wall_value = 1.0)   # ζ = 1 k_BT/e; wall_flux = surface charge
sys = NernstPlanckPoisson(sim, (cation => 1, anion => -1), poisson; applied_field = (0.05, 0.0))
step!(sys, 1000)
ψ, E, ρe = potential(sys), electric_field(sys), charge_density(sys)
u, c = velocity(sim), scalar(cation)
```

- Closed channel (impermeable ion walls): the totals fix the bulk potential. Uniform initial ions with
  `wall_value = ζ` on all walls are already in equilibrium (ψ = ζ everywhere, no double layer, no
  flow). Start from a Boltzmann distribution `c₀ exp(∓ψ₀)` as above, or use `wall_flux` (surface
  charge) with neutralizing counter-ions, or an ion `wall_value` reservoir.
- Without flow: `NernstPlanckPoisson((cation => 1, anion => -1), poisson)` (ions built with
  `ScalarField(D2Q5(), dims; …)`, solver with `PoissonSolver(cation; …)`).
- Order of a step: couplings from time n (ρ_e, E, u), ions and flow advanced explicitly, then ψ solved
  for the new concentrations (warm start; with `poisson_interval = k`, only every k-th step). First
  order in time; steady states do not depend on it. Needs `poisson_interval × D / λ_D² ≲ 1`.
- Keywords: `applied_field` (uniform E₀, not periodic as a potential), `body_force` (uniform, added to
  ρ_e E), `poisson_interval = 1`, `tol`, `max_velocity = 0.1`, `check_interval = 10`, `reactions = ()`
  (a tuple of `ButlerVolmerElectrode`s, updated with `react!` at the start of every step; see the next section).
- Another Poisson solver (non-uniform `ε`, dielectric solids, a finite-element package): subtype
  `AbstractPoissonSolver{D,T}` and define `Base.size`, `LatticeBoltzmann.issolid`,
  `LatticeBoltzmann.solve_poisson!(s, ψ, f; tol)` (returns a NamedTuple with at least `converged`
  and `residual`) and `LatticeBoltzmann.electric_field!(E, s, ψ)` on the lattice nodes; pass it as
  `poisson`. Arrays come with the backend of the ions. Contract and example: docstring of
  `AbstractPoissonSolver`, manual page "Poisson equation".
- Warns once when `|u + u_m|` exceeds `max_velocity` (`sys.max_speed`): near a wall of potential ζ,
  `|u_m| ≈ 2 D |sinh(zζ/2V_T)|/λ_D`. Fix: more nodes per Debye length, smaller `κ`, weaker field.
- Choose `c₀` small (osmotic pressure `2 e c₀ V_T (cosh(zζ/V_T) - 1)` ≪ 1/3), then
  `ε = 2 λ_D² e z² c₀ / V_T` (symmetric z:z electrolyte).
- Ion walls without a condition: zero total flux, so each species and the charge are conserved to
  rounding. Ion `wall_value` = reservoir. Charged walls with `wall_flux` only: start neutral and watch
  `sys.poisson_stats.background` (of a `PoissonSolver`; should stay 0).
- Accuracy (scripts/40, 41 in the repository): ψ error 1.4% at λ_D = 4 nodes (ζ = 2 k_BT/e), second
  order, mostly the Poisson wall discretization. Electroosmotic velocity within 0.4% of
  `-(εE₀/μ)(ζ - ψ)` at λ_D = 4; Helmholtz–Smoluchowski `u_HS = -εζE₀/μ` in the thin-layer limit.
- Cost: the Poisson solve dominates (15-20× the uncoupled flow + ions step in Float32 on a CPU at
  128 × 66); `poisson_interval = 10` cut it to 2.5-3.5×.
- Not with `DistributedSimulation`, or with open boundaries of the flow (`ArgumentError`). The
  adjoint does not cover the coupled system (the ions and the Poisson equation); it differentiates
  only a `Simulation` with its force held fixed.
- Manual page "Electrokinetics (Nernst–Planck–Poisson)" also shows the same loop written from the parts.

## Electrode reactions: ButlerVolmerElectrode (Butler–Volmer kinetics)

A redox couple `O + n e⁻ ⇌ R` reacts on the walls of chosen solid nodes; the reaction enters the species
(`ScalarField`s, or fixed concentrations) as a flux through those walls. Net oxidation rate per unit area
`r = j₀/(nF) [(c_R,w/c_R*) exp(α_a n η/V_T) - (c_O,w/c_O*) exp(-α_c n η/V_T)]`, current `i = nF r`
(positive = anodic). O enters the fluid with flux `r`, R with `-r`.

```julia
# reduction of O at the wall i = 1, R in large excess (fixed), a reservoir of O at i = N + 2
N = 32
O = ScalarField(D2Q5(), (N + 2, 1); κ = 0.1, T = Float64, solid = (i, j) -> i == 1 || i == N + 2,
                initial = 1.0, wall_value = (i, j) -> i == N + 2 ? 1.0 : nothing)
el = ButlerVolmerElectrode(; nodes = (i, j) -> i == 1, oxidized = O, reduced = 1.0,
                           exchange_current = 1e-3, overpotential = -2.0)
step!(el, 100_000)                  # react!(el), then step!(O), every step
i = sum(electrode_current(el))      # negative: cathodic. Matches the exact steady rate
                                    # (k_a - k_c)/(1 + k_c N/κ) to 1e-12, k_a,c = j₀ exp(±η/2)
set_overpotential!(el, -4.0)        # a potential step
```

- Keywords: `nodes` (function of the indices or `Bool` array, solid nodes only; selected nodes without an
  axial fluid neighbour are skipped, so `nodes = issolid(sim)` works for a body), `oxidized`, `reduced` (a
  `ScalarField` or a number; at least one field), `exchange_current` (`j₀` at the reference
  concentrations), `overpotential = 0` (number, array or function of the indices), `αa = 0.5`,
  `αc = 0.5`, `electrons = 1`, `reference = (1, 1)` (`(c_O*, c_R*)`), `thermal_voltage = 1`, `charge = 1`.
- The fields must be built with boundary conditions (any boundary keyword, e.g.
  `wall_flux = (i, j) -> nothing`), and the electrode nodes must not have a `wall_value`. An electrode node
  may not neighbour an `inflow` / `outflow` node of a species.
- Stepping: `react!(el)` sets the wall flux of the next step from the current concentrations; call it once
  before advancing the species. `step!(el, n)` (fields with their own velocity) and `step!(el, sim, n)`
  (fields in a flow) do both. In `NernstPlanckPoisson(sim, ions, poisson; reactions = (el,))` the system
  calls `react!` itself; the species must be among the ions, the `thermal_voltage` and `charge` must be
  the system's, and one node carries at most one reaction per species.
- `η` is given (change it with `set_overpotential!`); it does not follow the solution potential `ψ`. To include
  the ohmic drop, compute `η` from `potential(sys)` before each step. No Frumkin or double-layer corrections.
- Keep `κ ≤ 1/2` (`τ ≤ 2` on D2Q5 / D3Q7) for the reacting species (the diffusion-limited flux `2κ c` empties
  the wall node in one step at `κ = 1/2`; the constructor warns). When the consumed species is a field, large `|η|` is
  safe: the rate is bounded by its diffusion limit. A fixed (number) species is never depleted, so when it is the one
  consumed (R fixed and `η > 0`, or O fixed and `η < 0`) the rate grows as `exp(α n η / V_T)` with nothing to bound it,
  and the other species receives that flux. The rate does not overflow unless its value exceeds the precision.
- Accuracy (scripts/58_butler_volmer.jl, notebooks/58): the whole steady current–overpotential curve in 1D to
  1e-11; potential-step transients second order (Cottrell and irreversible kinetics); Lévêque mass transfer in
  Poiseuille flow within 1.0% to 0.46% (electrode length 32 to 256 nodes, `Pe = 800`). Validated only on flat walls along the lattice axes: on curved or staircase walls
  every link passes the flux `r` (no area correction; a cylinder of radius 4–16 nodes was off by 0.6–1.9%).
- With the migration velocity of `NernstPlanckPoisson` at the wall the surface extrapolation (purely diffusive)
  is approximate. Porous electrodes are not modeled.

## PhaseField (interface transport, conservative Allen-Cahn)

`φ = 0` and `φ = 1` are the two phases; the interface has a tanh profile of width `width`. Build the initial value with `interface_profile(d, width)`
(`d` is the signed distance from the interface; `d > 0` is `φ = 1`).

```julia
sim = Simulation(D2Q9(), (128, 128); collision = TRT(ν = 0.1))
phase = PhaseField(sim; mobility = 0.01, width = 4,
                   initial = (i, j) -> interface_profile(20 - hypot(i - 64, j - 64), 4))
for _ in 1:1000
    step!(sim)
    step!(phase, sim)
end
φ = scalar(phase)
```

Guidelines for `width` and `mobility` (notebooks/16; `U` is the speed at which the interface moves):

- Use `width = 4` as the standard. 5 reduces the overshoot to 1e-5 or less, but thin shapes vanish more easily. 3 gives an overshoot of
  about 1e-3. 2 cannot be used. The smallest width to resolve should be at least `2.5 width`.
- `mobility = 0.005` to `0.02` (`Pe = U W / M` of 10–40 at `U = 0.05`, `W = 4`). `M ≥ 0.05` rounds the corners
  and the shape error accumulates. `M ≤ 0.002` increases the error and the overshoot at stretched interfaces. `M = 0.0005` diverged.
- Collision is BGK (the default `Λ = nothing`). Keep the default lattices for the distributions and the gradients (D2Q9 / D3Q19).
- `|u| ≲ 0.1`. A velocity toward a wall makes `φ` pile up next to the wall. Walls are neutral (90°). A contact angle
  needs surface tension: use `TwoPhase(…; contact_angle = θ)` (references/two-phase.md).
- `φ` does not stay strictly within 0–1 (1e-3 or less within these guidelines).

Read the settings with `mobility(phase)`, `interface_width(phase)`. Example: scripts/scalar_and_phase.jl.
