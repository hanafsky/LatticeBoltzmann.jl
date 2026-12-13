# Coarse-graining and comparing reference data

Tools that map high-resolution results of a 2D periodic flow onto a coarse grid, compare a coarse simulation
with them, and read and write the fields without extra packages. They are meant for training and evaluating
learned closures (issues #54–#56). The file format and the conventions are in docs/reference_data.md.

| Function | What it does |
|---|---|
| `block_average(A, r; D = 2)` | Average over `r^D` nodes in the first `D` dimensions |
| `coarse_grain(ρ, u, r)` | `ρ̄ = ⟨ρ⟩`, `ū = ⟨ρu⟩/⟨ρ⟩`; conserves mass and momentum |
| `fourier_resample(A, n)` | Truncated Fourier series evaluated at cell centres (coarsening or interpolation) |
| `vorticity(u)` | Second-order central-difference vorticity (grid spacing 1) |
| `vorticity_correlation(a, b)` | `Σab/√(Σa² Σb²)` |
| `decorrelation_time(t, c; threshold = 0.95)` | First time the correlation drops below the threshold |
| `energy_spectrum(u)` | Shell sums of `|û|²/2` (`sum(E) = mean(|u|²)/2`) |
| `random_velocity_field(n; seed, k0, urms)` | Divergence-free random velocity (SplitMix64, version independent) |
| `kolmogorov_force(n; k, amplitude)` | Array `(n, n, 2)` with `g_x = amplitude sin(k y_j)` at cell centres |
| `write_fields(prefix, data; metadata)` / `read_fields(prefix)` | Raw little-endian Float32 + JSON |
| `distribution(sim)` / `set_distribution!(sim, f)` | Get and replace the distribution (`TwoGrid` only) |

All positions follow the cell-centre convention `(j - 1/2) L / n`, so the centre of an `r × r` block of fine
nodes coincides with a coarse node.

```julia
using LatticeBoltzmann
nf, r = 128, 4
u = random_velocity_field(nf; seed = 1, k0 = 4, urms = 0.02)
ρ = ones(nf, nf)
ρc, uc = coarse_grain(ρ, u, r)                 # 32 × 32, mass and momentum conserved
sim = Simulation(D2Q9(), (nf ÷ r, nf ÷ r); collision = Cumulant(ν = 1e-3), T = Float64, density = ρc,
                 velocity = (i, j) -> (uc[i, j, 1], uc[i, j, 2]))
step!(sim, 10)
vorticity_correlation(vorticity(velocity(sim)), vorticity(uc))
energy_spectrum(velocity(sim))
```

Forced Kolmogorov flow (the reference dataset of notebooks/36): the body force is a per-node `force` array
and the linear friction `-γ ρ u` is a uniform `brinkman = γ` (Brinkman can be combined with `Smagorinsky`,
not with `WALE`).

```julia
using LatticeBoltzmann
n, U = 64, 0.02
dx = 2π / n
sim = Simulation(D2Q9(), (n, n); collision = Cumulant(ν = U / (1000 * dx)),
                 force = kolmogorov_force(n; k = 4, amplitude = U^2 * dx), brinkman = 0.1 * U * dx,
                 velocity = (i, j) -> (U * sin(4 * cell_center(j, n)), 0.0))
step!(sim, 100)
```

- Start a coarse simulation by passing the coarse-grained `(ρ, u)` as `density` and `velocity`, keeping the
  default `nonequilibrium = true`. Among the initialisations compared for #54 that need no fine-grid data
  beyond `(ρ, u)` (equilibrium only, spectral truncation) and the block average of the fine `f`, this gave
  the smallest initial layer. Building the non-equilibrium part from the coarse-grained fine-grid stress
  lowered it further, but that stress is not stored in the dataset.
- `set_distribution!` takes a post-collision distribution with the weights included (as returned by
  `distribution`). It does not overwrite `sim.ρ` and `sim.u`; `velocity(sim)` recomputes them.
- `fourier_resample` uses dense DFT matrices, so it is meant for grids up to a few thousand nodes per side.
