# # Gas-liquid two-phase flow: a static droplet and Laplace's law
#
# `TwoPhase` advances the interface (`PhaseField`) and the fluid together. Placing a droplet of radius `R`
# (density ratio 10) at the center of a periodic domain, surface tension raises the inside pressure by `σ/R`.
#
# Runs in a few seconds. At the end, the pressure difference, the remaining flow (spurious current) and the
# conservation of the total amount of `φ` are checked.
#
# Read references/two-phase.md first for the limitations (the Laplace pressure difference comes out too small,
# fast flows tend to diverge because of the bulk viscosity, etc.).

using LatticeBoltzmann

N, R, W, σ = 64, 16, 4, 1e-3
center = N / 2 + 0.5
# φ = 1 is the droplet (density 10), φ = 0 the surroundings (density 1). Start the interface with a tanh profile
# from interface_profile. W = 4 and M = 0.02 are within the guidelines of notebooks/18
tp = TwoPhase(D2Q9(), (N, N); density = (10, 1), viscosity = (0.1, 0.1), surface_tension = σ,
              width = W, mobility = 0.02, T = Float64,
              phase = (i, j) -> interface_profile(R - hypot(i - center, j - center), W))
φ0 = sum(scalar(tp))
step!(tp, 6000)

p = pressure(tp)
jump = p[N÷2, N÷2] - p[1, 1]          # pressure difference between the center and the corner of the domain
laplace_error = jump / (σ / R) - 1
u = velocity(tp)
spurious = maximum(hypot.(u[:, :, 1], u[:, :, 2]))
phase_drift = abs(sum(scalar(tp)) - φ0) / φ0

# Checks
#
# With W = 4, the finite-difference error in ∇φ makes the pressure difference a few % too small
# (notebooks/18: -2 to -4% at density ratio 10)

-0.06 < laplace_error < -0.01 || error("the Laplace pressure difference is outside the recorded range: $laplace_error")
spurious < 5e-6 || error("the remaining flow is too large: $spurious")
phase_drift < 1e-12 || error("the total amount of φ is not conserved: $phase_drift")
(; laplace_error, spurious, phase_drift)
