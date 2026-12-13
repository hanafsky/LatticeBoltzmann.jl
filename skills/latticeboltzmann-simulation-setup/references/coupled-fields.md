# スカラー場と phase field

どちらも流体とは別の分布で、与えられた速度場に運ばれる(一方向の連成)。流体への反作用
(浮力、表面張力、密度差)は自動では入らない。Buoyancy can be fed back by hand through a per-node
force (see "Buoyancy" below).表面張力と密度差が流体に効く気液二相流は `TwoPhase`
([two-phase.md](two-phase.md))。

## 共通の使い方

- 速度場を自分で持つ形: `ScalarField(lattice, dims; κ, velocity, solid, T, backend, …)`。
  `velocity` は一様なタプル、関数、`(dims..., D)` の配列。`step!(field, n)` で進める。
- 流体と組む形: `ScalarField(sim; κ, …)`、`PhaseField(sim; mobility, width, …)`。寸法・精度・
  バックエンド・固体節点を `sim` に合わせる。進めるときは流体と交互に:

```julia
sim = Simulation(D2Q9(), (64, 32); collision = TRT(ν = 0.1), force = (1e-5, 0),
                 solid = (i, j) -> j == 1 || j == 32)
field = ScalarField(sim; κ = 0.05, initial = (i, j) -> i < 8 ? 1 : 0)
for _ in 1:1000
    step!(sim)           # 流体を1ステップ
    step!(field, sim)    # その速度場でスカラーを1ステップ(sim は進めない)
end
φ = scalar(field)
```

- 時間とともに変わる自前の速度場は `step!(field, u)`(`u` は分布と同じ型・精度・バックエンドの配列)。
- 値は `scalar(field)`。固体節点には `ScalarField` では `reference`、`PhaseField` では 0 が入る。
- 総量は周期領域と固体節点の壁で保存する(丸め誤差まで)。

流体側の境界がスカラー側でどう扱われるか(どちらの場でも同じ):

- 開境界の節点は、何も指定しなければただの流体節点で、端は周期のまま。`ScalarField` は `inflow` /
  `outflow` で流入・流出を指定できる(下の "Scalar boundary conditions")。`PhaseField` には無い。
- 補間 bounce-back の壁距離は使わない。スカラーの壁は halfway で、流体の壁と最大で半格子ずれる。
- 動く壁は静止壁と同じに扱う。

## ScalarField(温度・濃度)

- `κ`: 拡散係数(必須)。`τ = κ / c_s² + 1/2`。`c_s²` は `D2Q5()` で 1/3、`D3Q7()` で 1/4。
- 格子: 流体と組む形の既定は2次元 `D2Q5()`、3次元 `D3Q7()`。`D2Q9()` なども使える。
- `Λ = nothing`(BGK)か数(TRT の magic parameter)。純拡散と壁のある流れ(Taylor 分散)では
  TRT(`Λ = 1/6` から `1/4`)、壁のない一様流中の移流拡散では BGK の誤差が小さかった(notebooks/12)。
- 平衡分布が速度について線形なので、流れ方向の拡散係数が `κ (1 - u²/c_s²)` になる(`u = 0.1` で D2Q5 は約3%、D3Q7 は約4%小さい)。
- `reference`: `φ` が `φ₀` のまわりで小さく変動する単精度の計算で桁落ちを防ぐ基準値。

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
- Not used by `adjoint_gradient` / `DistributedSimulation` (they do not handle `ScalarField`).

## Buoyancy and other per-node forces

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
field = ScalarField(sim; κ, initial = (i, j) -> 1 - (i - 1.5) / H, reference = 0.5)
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
- Not with open boundaries or the adjoint. A linear friction `-γ ρ u` is `brinkman = γ` (`0 ≤ γ < 2`).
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
  ρ_e E), `poisson_interval = 1`, `tol`, `max_velocity = 0.1`, `check_interval = 10`.
- Warns once when `|u + u_m|` exceeds `max_velocity` (`sys.max_speed`): near a wall of potential ζ,
  `|u_m| ≈ 2 D |sinh(zζ/2V_T)|/λ_D`. Fix: more nodes per Debye length, smaller `κ`, weaker field.
- Choose `c₀` small (osmotic pressure `2 e c₀ V_T (cosh(zζ/V_T) - 1)` ≪ 1/3), then
  `ε = 2 λ_D² e z² c₀ / V_T` (symmetric z:z electrolyte).
- Ion walls without a condition: zero total flux, so each species and the charge are conserved to
  rounding. Ion `wall_value` = reservoir. Charged walls with `wall_flux` only: start neutral and watch
  `sys.poisson_stats.background` (should stay 0).
- Accuracy (scripts/40, 41 in the repository): ψ error 1.4% at λ_D = 4 nodes (ζ = 2 k_BT/e), second
  order, mostly the Poisson wall discretization. Electroosmotic velocity within 0.4% of
  `-(εE₀/μ)(ζ - ψ)` at λ_D = 4; Helmholtz–Smoluchowski `u_HS = -εζE₀/μ` in the thin-layer limit.
- Cost: the Poisson solve dominates (15-20× the uncoupled flow + ions step in Float32 on a CPU at
  128 × 66); `poisson_interval = 10` cut it to 2.5-3.5×.
- Not with `DistributedSimulation`, the adjoint, or open boundaries (per-node force).
- Manual page "Electrokinetics (Nernst–Planck–Poisson)" also shows the same loop written from the parts.

## PhaseField(界面の輸送、conservative Allen-Cahn)

`φ = 0` と `φ = 1` が2つの相、界面は幅 `width` の tanh 形。初期値は `interface_profile(d, width)`
(`d` は界面からの符号つき距離、`d > 0` が `φ = 1`)で作る。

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

`width` と `mobility` の指針(notebooks/16。`U` は界面が動く速さ):

- `width = 4` を標準にする。5 ははみ出しが 1e-5 以下に減るが細い形が消えやすい。3 ははみ出しが
  1e-3 程度。2 は使えない。解像したい最小の幅は `2.5 width` 以上。
- `mobility = 0.005` から `0.02`(`U = 0.05`、`W = 4` で `Pe = U W / M` が 10〜40)。`M ≥ 0.05` は角が丸まり
  形の誤差がたまる。`M ≤ 0.002` は引き伸ばされる界面で誤差とはみ出しが増える。`M = 0.0005` は発散した。
- 衝突は BGK(既定の `Λ = nothing`)。分布と勾配の格子は既定の D2Q9 / D3Q19 のまま。
- `|u| ≲ 0.1`。壁に向かう速度があると壁際に `φ` が積もる。接触角は 90° だけ。
- `φ` は 0〜1 に厳密には収まらない(指針の範囲で 1e-3 以下)。

`mobility(phase)`、`interface_width(phase)` で設定値を読める。例: scripts/scalar_and_phase.jl。
