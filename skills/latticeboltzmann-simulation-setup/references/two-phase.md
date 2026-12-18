# Gas-liquid two-phase flow (TwoPhase)

`TwoPhase` pairs a `PhaseField` that carries the interface (conservative Allen-Cahn) with a pressure- and velocity-based
flow LBE (Fakhari et al., Phys. Rev. E 96, 053301 (2017)). Surface tension, gravity, and differences in density and
viscosity act on the flow. It is a separate type from `Simulation`; the arguments of `Simulation` (collision operators,
open boundaries, `shape`, etc.) cannot be used. **Experimental feature.** The numbers come from notebooks/18
(scripts/18_two_phase_flow.jl) and notebooks/27 (scripts/27_two_phase_pressure_gauge.jl: the fix for the pressure
gauge, and the changes it caused).

## Limitations to know first

- **Pressure gauge**: adding a constant to the initial `pressure` leaves the velocity and `φ` unchanged to rounding
  error (the fix for issue #76; the defaults `pressure_coupling = :invariant` and `bulk_relaxation = :auto`). For a
  static flat interface (density ratio 1000) the velocity difference is below 1e-15. For the density-ratio-1000
  rising bubble, changing the gauge from -1.5 to +2 (in units of the hydrostatic pressure over the width of the
  domain) changed the centroid height at time 3 by less than 1e-5 (notebooks/27).
  `pressure_coupling = :force` is the form up to PR #75 (the paper's form) and depends on the gauge (at density
  ratio 1000 the centroid height changes by about 10%). It is kept only for comparison.
  In single precision, keep the gauge of the same order as the pressure variations in the flow (when `|p₀|` is much
  larger than the variations, subtracting nearly equal pressures loses digits). In single precision the
  heavy-phase pressure has a rounding error of about 1% of the maximum pressure, compared with double precision.
- **Side effect of bulk viscosity**: when the densities of the two phases differ, the trace of the stress is relaxed
  with rate 1 by default (`bulk_relaxation = :auto` → 1; needed for the stability of the gauge-independent
  treatment). This makes flows with low viscosity and high velocity diverge more easily. In a Poiseuille flow between walls (uniform viscosity, started from the parabolic velocity) the highest peak velocity that ran with `:regularized` was
  0.15 at kinematic viscosity 0.002, 0.1 at 0.001 and 0.05 at 0.0003. **`:trt` is much worse**: at 0.002 or below it
  diverges even at 0.02, and at 0.01 it runs up to 0.05 (without bulk viscosity all of them run up to 0.2). When the two densities are equal, no bulk viscosity is added.
- **Initial pressure**: with gravity, pass the hydrostatic pressure as `pressure` (leaving the default zero sends out
  sound waves at the start). The gauge (where the zero is) is free.
- **Conditions that diverged**: in the density-ratio-1000 rising bubble (bubble diameter 32 lattice units),
  `collision = :bgk`, `M = 0.002`, `W = 3` and a liquid kinematic viscosity of 0.0005 / 0.00016 diverged with the PR #75 form but
  ran with the default form (notebooks/27). Records with the PR #75 form (notebooks/18; not measured again with the default form): for a droplet
  carried by a uniform flow, `:bgk` diverged with kinematic viscosity 0.01 in both phases, and with 0.001 in both phases it did not diverge but the velocity broke down.
- **The Laplace pressure jump comes out too small**: at `W = 4`, about -7% at density ratio 1, -2 to -3% at 10, and -0.5 to -2% at 1000 (default form; -1 to -3% with the PR #75 form).
  At density ratio 1, `W` of 5 / 6 / 8 gives -4.6 / -3.1 / -1.2%.
- **`interpolation = :dynamic` (default) converges at first order in shear flows along the interface**. In a layered two-phase Poiseuille flow
  (channel width 64, viscosity ratio 100) the error is 0.33 with `:dynamic` and 0.025 with `:harmonic`.
- **Moving interfaces in 3D are not validated** (in 3D only a static droplet, and agreement between CPU and Metal).
- **Contact angle only on flat walls along the lattice axes** (`contact_angle`, section below; neutral 90° by default).
  Next to edges and corners the angle applies only partly, and staircase walls of curved bodies do not get it accurately.
  Momentum is not in conservative form (the total of `φ` is conserved).
- The reference values of the rising bubble (Hysing et al. 2009) were checked against the tables of the original paper (docs/references.md). The centroid height (t = 3) with the default form is
  1.0762 at N = 160 and 1.0783 at N = 320 for case 1 (reference 1.0799–1.0817), and 1.1055 at N = 160 and
  1.1163 at N = 320 for case 2 (reference 1.1249–1.1380); both are slightly below the reference range (notebooks/27).
  With the PR #75 form (`pressure_coupling = :force`), case 1 was within 0.7% at N = 160 and case 2 gave 1.123 at N = 320,
  but case 2 moves by 10% with the pressure gauge (notebooks/18).
  Rayleigh-Taylor is not compared numerically, because the literature gives its values only as figures (notebooks/18).

## Construction

`φ = 1` is the first phase and `φ = 0` the second. `density` and `viscosity` (kinematic viscosity) are given in the order
(first, second).

```julia
N, W = 64, 4
tp = TwoPhase(D2Q9(), (N, N); density = (10, 1), viscosity = (0.1, 0.1),
              surface_tension = 1e-3, width = W, mobility = 0.02, T = Float64,
              phase = (i, j) -> interface_profile(16 - hypot(i - 32.5, j - 32.5), W))
step!(tp, 6000)              # the interface and the flow advance together
p = pressure(tp)             # pressure; scalar(tp) is φ, also velocity(tp), density(tp)
jump = p[32, 32] - p[1, 1]   # ≈ σ/R (R = 16); a few % smaller at W = 4
```

- Lattices: `D2Q9()`, `D3Q19()`, `D3Q27()`. Give the initial interface the tanh profile with `interface_profile`.
- `solid` gives solid nodes (halfway bounce-back, no slip). The edges of the domain are periodic.
- `contact_angle = 90`: the contact angle of the solid-node walls in degrees, in (0, 180), measured inside the `φ = 1`
  phase (below 90° the `φ = 1` phase wets the walls). See "Contact angle" below.
- `gravity = (0, -g)` is the body force `ρ g`. `force` is a uniform body force independent of the density (flows driven by a pressure gradient).
- `pressure` is the initial pressure (a number, an array, or a function of the indices). With gravity, give the hydrostatic pressure (limitations above).
- `velocity` is the initial velocity. `backend` and `T` as in `Simulation` (default Float32).
- Read the settings with `surface_tension(tp)`, `mobility(tp)`, `interface_width(tp)`. `tp.phase` is the inner
  `PhaseField` (read only; do not advance the interface alone with `step!(tp.phase)`).

Example: scripts/two_phase_droplet.jl.

## Contact angle

```julia
N = 120
tp = TwoPhase(D2Q9(), (N, 40); density = (1, 1), viscosity = (0.1, 0.1),
              surface_tension = 0.01, width = 4, mobility = 0.02, contact_angle = 60,
              solid = (i, j) -> j == 1 || j == 40,
              phase = (i, j) -> interface_profile(20 - hypot(i - N / 2, j - 1.5), 4))
step!(tp, 40_000)   # the half-circle droplet (φ = 1) on the wall j = 1 spreads towards 60°
```

- The wall condition is `∂φ/∂n = (4/W) φ(1 - φ) cos θ` (Benioug 2025), imposed through the value of `φ` that the
  differences read at solid neighbours. The phase-field populations still bounce back, so the total of `φ` is conserved.
- Applied per stencil direction where exactly one component points into a solid axial neighbour: flat walls along the
  lattice axes get the angle; nodes next to edges and corners get it only partly (the other directions stay neutral);
  staircase walls of curved bodies do not get it accurately. `shape` and `EsotericPull()` are rejected as without it.
- Validation (scripts/57_contact_angle.jl, notebooks/57): a 2D droplet on a flat wall (density ratio 1, `W = 4`)
  relaxed to within 1.8° of the set angle for 30°–150° (within 0.6° for 60°–150°) at initial radii 20 and 40; slightly
  too small on the wetting side (28.3°–28.5° for 30°), which a wider interface reduces but a larger droplet does not.
  Density ratio 1000 (heavy droplet, kinematic viscosities 0.002 / 0.1) and 3D (D3Q19, radius 12) came within 0.7° for
  60° and 120°. Below 30° and above 150° it was not checked.
- The angle relaxes slowly: with `M = 0.02`, `ν = 0.1`, `σ = 0.01`, 25,000–170,000 steps for an initial radius of
  20 nodes (longer for smaller angles), about twice as many for 40 nodes. Check that the angle has stopped moving.
- `PhaseField(lattice, dims; …)` also takes `contact_angle` (`PhaseField(sim; …)` does not), but without surface tension it only changes the normal of the
  sharpening flux at walls; the angle itself is reached through the flow of `TwoPhase`.

## Parameter guidelines

- Interface width `W = 4`–`5`, mobility `M = 0.02`–`0.1`.
- Velocity `|u| ≲ 0.1`. For flows with gravity, make the characteristic velocity √(g L) 0.005–0.04. When the densities differ and the
  viscosity is low (0.002 or below), keep the velocity up to about 0.05 ("Side effect of bulk viscosity" above).
- Kinematic viscosity down to about 0.002 in both phases.
- Surface tension from 1e-4 to 1e-2 was checked. The flow left around a static droplet (spurious current), as dynamic viscosity ×
  velocity ÷ surface tension, is 2e-4 (density ratio 1) to 8e-4 (density ratio 1000).
- `collision`: the default `:regularized`. `:trt` diverges easily in fast flows with different densities (limitations above).
- `interpolation` (how the viscosity inside the interface is set): the default `:dynamic`. Use `:harmonic` only for steady flows dominated by shear
  along the interface (layered flows). `:harmonic` gives large velocity errors with moving interfaces (6e-3 times the
  velocity in a translation at density ratio 1000; `:dynamic` 1e-5 times or less).
- Density ratios from 1 to 1000 were checked. It also runs in single precision.
- Speed is about 1/5 of a single-phase `Simulation` (notebooks/18). On Metal the default form is slower than the PR #75 form,
  by about 10% for D2Q9 and about 35% for D3Q19 (notebooks/27; it also reads the pressure of the neighbours).

## Unsupported combinations

All of these throw an `ArgumentError` at construction: open boundaries (`velocity_bc` / `density_bc`), interpolated bounce-back
(`shape`, `interpolated`), moving walls (`wall_velocity`), `EsotericPull()`, sponge layers (`sponge`),
`D2Q5()` / `D3Q7()`, 16-bit storage (`storage`). Collision operators of `Simulation` (`TRT(ν = …)` etc.) and turbulence models cannot be passed either
(`collision` is one of the symbols `:regularized`, `:trt`, `:bgk`).
MPI decomposition (`DistributedSimulation`) splits a `Simulation`; `TwoPhase` cannot be split.
