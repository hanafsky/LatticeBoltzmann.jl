# # Scalar field and phase field advected by the flow (one-way coupling)
#
# Advance the fluid `Simulation`, and advance a `ScalarField` (temperature, concentration) and a `PhaseField`
# (interface) with its velocity field. There is no feedback on the fluid. Both conserve the total amount in a
# periodic domain with solid-node walls.
#
# Runs in a few seconds. At the end, the diffusion decay rate and the conservation of the total amount are checked.

using LatticeBoltzmann

# ## 1. Pure diffusion: decay of a sine wave
#
# The form that holds its own velocity field (the first constructor). `φ = 1 + 0.1 sin(kx)` decays as `exp(-κ k² t)`.

N, κ = 32, 0.05
k = 2π / N
field = ScalarField(D2Q5(), (N, 4); κ, T = Float64, initial = (i, j) -> 1 + 0.1 * sin(k * (i - 1)))
nsteps = 400
step!(field, nsteps)
φ = scalar(field)
amplitude = (maximum(φ) - minimum(φ)) / 2
expected = 0.1 * exp(-κ * k^2 * nsteps)
diffusion_error = abs(amplitude - expected) / expected

# ## 2. Coupled to the flow: a scalar and an interface in a channel
#
# `ScalarField(sim; ...)` and `PhaseField(sim; ...)` take the dims, precision, backend and solid nodes from `sim`.
# Advance them with `step!(field, sim)` (this does not advance `sim`).

nx, ny = 64, 34
wall(i, j) = j == 1 || j == ny
sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.1), T = Float64, force = (1e-5, 0), solid = wall)
dye = ScalarField(sim; κ = 0.05, initial = (i, j) -> i < 8 && !wall(i, j) ? 1.0 : 0.0)
# Start the interface with a tanh profile from interface_profile. W = 4 and M = 0.01 are within the guidelines of notebooks/16
phase = PhaseField(sim; mobility = 0.01, width = 4,
                   initial = (i, j) -> wall(i, j) ? 0.0 : interface_profile(8 - hypot(i - 20, j - 17.5), 4))
dye0, phase0 = sum(scalar(dye)), sum(scalar(phase))
for _ in 1:500
    step!(sim)
    step!(dye, sim)
    step!(phase, sim)
end
dye_drift = abs(sum(scalar(dye)) - dye0) / dye0
phase_drift = abs(sum(scalar(phase)) - phase0) / phase0

# Checks

diffusion_error < 1e-2 || error("the diffusion decay rate does not match: $diffusion_error")
dye_drift < 1e-10 || error("the total amount of the scalar is not conserved: $dye_drift")
phase_drift < 1e-10 || error("the total amount of φ is not conserved: $phase_drift")
(; diffusion_error, dye_drift, phase_drift)
