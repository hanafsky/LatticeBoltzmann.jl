# Spatially varying force, linear friction and coarse-graining of reference data

Tools for periodic flows with a body force that varies in space and a uniform friction (such as the
forced Kolmogorov flow), and for mapping high-resolution results onto a coarse grid to compare them. The
dataset format is in docs/reference_data.md; generation and analysis are in scripts/27_reference_data.jl
and notebooks/27.

## Spatially varying force and friction

Pass `force` as a function of the node indices returning a tuple of length `D`, or as an array of shape
`(dims..., D)`. A uniform force is still a tuple. `friction = γ` applies `-γ ρ u` at fluid nodes
(`0 ≤ γ < 2`, lattice units).

```julia
using LatticeBoltzmann
n = 64
g = kolmogorov_force(n; k = 4, amplitude = 1e-5)   # g_x = A sin(k y_j), y_j = (j - 1/2) 2π/n
sim = Simulation(D2Q9(), (n, n); collision = Cumulant(ν = 1e-3), force = g, friction = 1e-4)
step!(sim, 1000)
body_force(sim)                                      # per-node force (without the uniform part)
```

- The force enters through Guo forcing; the friction is solved implicitly in the velocity (closed form).
  `velocity(sim)` returns the velocity at time `n`, with half the force removed.
- Allowed together: `Smagorinsky`, `sponge`, `EsotericPull`, GPU. Not allowed (`ArgumentError`): `WALE`,
  open boundaries, `brinkman`, the adjoint, `DistributedSimulation`. For a friction that varies in space
  use `brinkman` (only with a uniform force).
- A simulation with only a uniform `force` and `friction = 0` is bit-identical to before.

## Coarse-graining and comparison tools (2D periodic domain)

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
| `write_fields(prefix, data; metadata)` / `read_fields(prefix)` | Raw little-endian Float32 + JSON |
| `distribution(sim)` / `set_distribution!(sim, f)` | Get and replace the distribution (`TwoGrid` only) |

All positions follow the cell-centre convention `(j - 1/2) L / n`: the centre of an `r × r` block of fine
nodes coincides with a coarse node. Start a coarse simulation by passing the coarse-grained `(ρ, u)` as
`density` and `velocity` (keeping the default `nonequilibrium = true`); this gave the smallest initial
layer among the options compared in notebooks/27 (section 4).
