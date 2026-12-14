# Format of the reference data (issue #54)

Specification of the coarse-grained reference data of forced Kolmogorov flow used by the learned
collision operator (#55) and its comparison (#56). The data are not in the repository (`/data/` in
`.gitignore`). Only a very small example for the tests is kept in
`test/data/kolmogorov_tiny.{bin,json}`. The functions for reading and writing, coarse graining and
the evaluation metrics are in `src/reference.jl` (`read_fields`, `coarse_grain`,
`vorticity_correlation`, `energy_spectrum` and others).

The script for generation and analysis is `scripts/36_reference_data.jl`; the results and the
reasons for the choices are in the notebook `notebooks/36_reference_data.md`. The body force
`sin(k y) x̂` of forced Kolmogorov flow is given as a per-node force array
(`Simulation(...; force = kolmogorov_force(...))`), and the linear friction `-γ ρ u` as a Brinkman
drag (`brinkman = γ`, a uniform number). Brinkman can be combined with `Smagorinsky` (not with
`WALE`).

## Regeneration

```julia
# At the repository root, from Julia in the scripts environment
include("scripts/36_reference_data.jl")
```

- Output: `data/kolmogorov/` (can be changed with the environment variable `LBM_REFERENCE_DIR`)
- Run time: about 65 minutes in total on the GPU of an Apple M2 (Metal, single precision, about
  1.2 GLUPS). The dataset takes about 45 minutes (about 2.5 minutes per trajectory, about 13 minutes
  for the 2048² run at Re = 2000), the analysis (convergence, twin runs, initial layer, baselines)
  about 20 minutes. The breakdown is in the timing section at the end of the notebook
- Disk: 213 MB for the dataset (12 trajectories of 16 MB each plus the 3 for generalization), 180 MB
  for the analysis cache (`cache/`)
- Files that already exist are not regenerated. To regenerate, delete the files in the output
  directory
- The random numbers come from our own SplitMix64 (`random_velocity_field`), so the initial fields
  are the same whatever the Julia version. The GPU computation is deterministic (no atomic
  operations), but on another GPU or on the CPU the values change within rounding error, and since
  the flow is chaotic the trajectories become different by physical time 20–25 (section 3 of the
  notebook)

## Layout of the files

```
data/kolmogorov/
  index.json                 list of the splits and trajectories
  train/seed001.{bin,json}   … seed008
  val/seed009, seed010
  test/seed011, seed012
  gen_re500/seed021          generalization: Re = 500
  gen_re2000/seed022         generalization: Re = 2000 (reference on 2048², recorded for physical time 5)
  gen_shear/thin_shear       generalization: doubly periodic shear layer (no body force, no friction)
  cache/                     intermediate results of the analysis (Julia's Serialization; not part of the dataset)
```

## One trajectory: `<name>.bin` and `<name>.json`

Read and written by `write_fields` / `read_fields`. So that they can be read outside Julia, the
format is as follows.

- `.bin`: raw bytes of Float32, little-endian, column-major (the Fortran and Julia order; the first
  index varies fastest). No header. The size is `4 × prod(shape)` bytes
- `.json`: metadata. Keys always present:

| Key | Meaning |
|---|---|
| `format` | `"LatticeBoltzmann.jl fields v1"` |
| `dtype`, `byte_order`, `order` | `"float32"`, `"little"`, `"column-major"` |
| `shape` | `[64, 64, 3, nsnapshots]` (`[x, y, field, time]`) |
| `data_file` | File name of the corresponding `.bin` |

Keys of the trajectories in the dataset:

| Key | Meaning |
|---|---|
| `fields` | `["rho", "ux", "uy"]`: the order along the third index. **In lattice units of the coarse lattice** (density, lattice velocity) |
| `split`, `name`, `seed` | Split, name, random seed of the initial field |
| `flow` | Kind of flow |
| `Re`, `viscosity_physical` | Reynolds number and kinematic viscosity in physical units (`ν = 1/Re` for Kolmogorov flow) |
| `U` | Lattice velocity corresponding to physical velocity 1 (0.02). Physical velocity = lattice velocity / `U` |
| `domain_length` | Length of the domain, `2π` (physical units) |
| `forcing_wavenumber`, `forcing_amplitude_physical`, `drag_physical` | Force `sin(k y) x̂ - drag u` |
| `coarse` | Of the coarse lattice: `N` (64), `nu`, `tau`, `force_amplitude`, `friction` (lattice units; the uniform α passed to `brinkman`), `dt_physical` |
| `reference` | Reference lattice `N`, collision operator (Cumulant), precision, `nu`, `tau`, lattice and duration of the spin-up, discarded time |
| `coarse_graining` | Space (block average), factor `r`, correspondence in time, convention for positions |
| `snapshot_every_coarse_steps` | Interval between snapshots (in steps of the coarse lattice; 16) |
| `snapshot_dt_physical` | Interval between snapshots (physical time) |
| `nsnapshots` | Number of snapshots (including the initial state) |
| `initial_distribution` | How the distributions of the coarse lattice are built (below) |

`index.json` holds the list `trajectories` (`split`, `name`, `prefix`).

## Conventions of the coarse graining

- **Positions**: node `j` of a lattice of `N` nodes is at `x_j = (j - 1/2) L / N` (cell center). The
  center of a block of `r × r` nodes of the fine lattice coincides with a node of the coarse lattice.
  The body force `sin(k y_j)` is also evaluated at these positions (`kolmogorov_force`)
- **Space**: block average. The density is averaged; the velocity is the average momentum divided
  by the average density (`coarse_grain`). Mass and momentum are conserved by the coarse graining,
  both in total and block by block
- **Time**: acoustic scaling. `U` is the same on every lattice, so the Mach number is the same too,
  and one step of the coarse lattice is `r` steps of the fine lattice. Snapshot `k` (starting from 1)
  is the state `(k - 1) × 16` steps of the coarse lattice after the start of the recording
- **Conversion to lattice units** (lattice `N`, `Δx = 2π/N`): 1 step = physical time `U Δx`,
  `ν_lb = ν U / Δx`, force amplitude `U² Δx`, friction coefficient `drag × U Δx`

## Starting a run on the coarse lattice

The distributions are built from the `(ρ, u)` of a snapshot as the equilibrium distribution plus the
Chapman-Enskog non-equilibrium part (central differences of `u`). Compared with the equilibrium
distribution alone, spectral truncation, and the block average of the fine-lattice distributions,
this method gave the smallest initial layer (relative error of the velocity after 1 step 9.9e-3,
against 3.0e-2 for the equilibrium distribution alone). Building the non-equilibrium part from the
coarse-grained stress of the fine lattice gives an even smaller one (5.3e-3), but that stress is not
included in the dataset.

```julia
using LatticeBoltzmann
data, meta = read_fields("data/kolmogorov/test/seed011")
c = meta["coarse"]
n = c["N"]
ρ, u = Float64.(data[:, :, 1, 1]), Float64.(data[:, :, 2:3, 1])
sim = Simulation(D2Q9(), (n, n); collision = Cumulant(ν = c["nu"]),
                 force = kolmogorov_force(n; k = meta["forcing_wavenumber"], amplitude = c["force_amplitude"]),
                 brinkman = c["friction"], density = ρ, velocity = (i, j) -> (u[i, j, 1], u[i, j, 2]))
step!(sim, meta["snapshot_every_coarse_steps"])
vorticity_correlation(vorticity(velocity(sim)), vorticity(Float64.(data[:, :, 2:3, 2])))
```

The shear layer (`gen_shear`) has neither a body force nor friction (`force_amplitude = 0`, `friction = 0`). Run it without a body force and without passing `brinkman`.
