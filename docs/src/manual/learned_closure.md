```@meta
CurrentModule = LatticeBoltzmann
```

# Learned closures

[`LearnedCumulant`](@ref) is the [`Cumulant`](@ref) collision with the relaxation rates of the
third- and fourth-order cumulants chosen at every node and step by a small neural network
(issue #55). The idea is to correct the closure of an under-resolved (coarse-grid) simulation
with rates learned from a resolved reference, while leaving the physics that the operator
already gets right untouched:

- the shear rate (the viscosity) and the bulk rate are fixed; the network changes neither,
  and the stress after collision is that of `Cumulant`;
- the network sees only invariants of the local non-equilibrium moments under the symmetries
  of the square lattice (rotations by 90° and reflections), made dimensionless with the
  density and fixed scales;
- its outputs are mapped into a fixed interval inside `(0, 2)` (default `(0.05, 1.95)`), so
  the rates stay bounded whatever the weights;
- with a zero last layer and bounds symmetric about 1 (the default), the rates are exactly 1
  and the operator reproduces `Cumulant` bit for bit, so training starts from the baseline.

The operator works on `D2Q9` only.

## The network

The network is a [`StaticMLP`](@ref): a small fully connected network (`tanh` hidden layers,
linear output) whose weights are static arrays. It is isbits, so the operator is passed to the
collision kernels like any other and runs on GPUs. The package does not depend on a
deep-learning framework: a model defined and initialized with Lux.jl converts directly,
because `StaticMLP(ps)` reads the parameters `ps` of a Lux `Chain` of `Dense` layers (a
`NamedTuple` of layers with `weight` and `bias`):

```julia
using Lux, Random
model = Chain(Dense(4 => 8, tanh), Dense(8 => 8, tanh), Dense(8 => 2))
ps, st = Lux.setup(Xoshiro(1), model)
op = LearnedCumulant(ν = 1e-4, model = StaticMLP(ps), scale = (1e-4, 1e-5, 1e-6))
sim = Simulation(D2Q9(), (64, 64); collision = op, backend = MetalBackend())
```

The activations of the Lux model are not read; they must be `tanh` for the hidden layers and
the identity for the last one. Choose `scale` as typical magnitudes of the second-, third- and
fourth-order non-equilibrium cumulants in the flow (for example their root mean square in the
training data), so that the inputs are of order one.

## Training a-posteriori with the discrete adjoint

The closure is trained a-posteriori: run the coarse simulation for a number of steps from a
coarse-grained reference state, and compare its velocity with the coarse-grained reference
along the way ([`VelocityMisfit`](@ref) with several observation times). The gradient with
respect to the weights comes from the discrete adjoint:

```julia
using Enzyme   # the node collision of LearnedCumulant is differentiated with Enzyme
sim = Simulation(D2Q9(), (64, 64); collision = op)   # the adjoint needs a CPU simulation
obj = VelocityMisfit(targets, times)        # coarse-grained reference velocities
r = adjoint_gradient(sim, obj, nsteps; vjp = EnzymeVJP())
g = closure_gradient(op, r.relaxation)      # dJ/dθ, in the order of network_parameters(op.model)
```

This works because [`relaxation_rates`](@ref) of a `LearnedCumulant` lists the shear and bulk
rates followed by every weight of the network: the adjoint accumulates the sensitivity of each
node collision to each weight, and their sum over nodes and steps is the gradient. The cost of
one gradient is one forward and one backward sweep, independently of the number of weights
(finite differences would need two forward runs per weight). The adjoint stores the per-node
sensitivities of every rate, so its memory grows with the number of nodes times the number of
weights (132 values per node for a 4-8-8-2 network). The adjoint runs on the CPU only, so
training is done on the CPU; the trained operator runs on any backend.

The adjoint supports what the forced Kolmogorov flow of the reference data
([`kolmogorov_force`](@ref), a linear drag through `brinkman`) needs: a per-node force, and a
`VelocityMisfit` together with `brinkman`.

The training loop itself (model definition, optimizer, sampling of the training data) is not
part of the package. A complete example, with the reference data of issue #54, the choice of
the input scales, a finite-difference check of the gradient, the training and the evaluation
against the constant-rate `Cumulant`, is `scripts/39_learned_closure.jl` (notebook
`notebooks/39_learned_closure.md`).

## Results on the forced Kolmogorov flow

A small experiment (`scripts/39_learned_closure.jl`): a 4-8-8-2 network (130 weights), the
64² coarse-grained data of issue #54, rollouts of 32 and then 64 coarse steps, 120 Adam updates
of 4 samples each (about one minute on the CPU per training run). The score is the time at
which the vorticity correlation with the coarse-grained reference drops below 0.95, on two test
trajectories × three start times, rolled out in single precision (mean and range):

| Collision                                                  | Test             | Validation       |
|:-----------------------------------------------------------|:-----------------|:-----------------|
| `Cumulant` (`ωh = 1`)                                      | 3.04 (2.80–3.33) | 3.56 (2.64–4.15) |
| network, learning rate `1e-3` (the first run)              | 3.34 (3.05–3.68) | 3.86 (2.83–4.49) |
| constant `ω₃`, `ω₄` (only the two output biases trained)   | 3.90 (3.52–4.24) | 4.46 (3.64–5.31) |
| network, learning rate chosen on validation (`3e-2`)       | 3.91 (3.52–4.24) | 4.49 (3.64–5.37) |

- The adjoint gradient agrees with central differences to a relative error of 5e-10. One
  gradient (64², 32 steps) takes 0.08 s after compilation, against 0.02 s for the forward run.
- The gain comes from changing the rates, not from varying them per node. With the learning
  rate chosen on the validation loss for both, the network converges to nearly uniform rates
  (`ω₃ ≈ 0.051`, `ω₄ ≈ 1.945` at every node of the snapshot inspected; the pre-activations are
  nearly uniform too) at the edges of the default interval `(0.05, 1.95)`, and it scores about
  the same as the constant-rate ablation. Under these training conditions no benefit of per-node
  rates was found; at the edges the `tanh` saturates, which also leaves little gradient to learn
  per-node variation.
- With those rates the tail of the energy spectrum is much closer to the reference (ratio to
  the reference at `k = 24`: 0.12 for `Cumulant`, 0.82 for the constant rates, 0.86 for the
  selected network; at `k = 31`: 0.02, 0.46 and 0.51). No run diverged over the records (about
  5000 coarse steps). Both rates were changed together, so the experiment does not separate the
  contributions of the third- and fourth-order rates.
- Caveats: one flow at one Reynolds number; both learning rates were selected at the top of
  the tried range and the validation loss was still decreasing at the last update; the test set
  was first looked at with the learning rate `1e-3`, before the learning rates were selected on
  validation. The behaviour with wider bounds (stability included) and on other flows is left
  for the validation of issue #56.

On a GPU (Metal, single precision), the learned operator agrees with the CPU to a relative
velocity difference of 5e-7 after 160 steps, and costs about 2.5× the `Cumulant` step at 64²
(median 0.034 ms against 0.014 ms; a grid this small is not representative of GPU throughput).

## Reference

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["learned.jl"]
Private = false
```
