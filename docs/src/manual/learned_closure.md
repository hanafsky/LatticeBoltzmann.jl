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
- with a zero last layer the rates are exactly 1, and the operator reproduces `Cumulant`
  bit for bit, so training starts from the baseline.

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
obj = VelocityMisfit(targets, times)        # coarse-grained reference velocities
r = adjoint_gradient(sim, obj, nsteps; vjp = EnzymeVJP())
g = closure_gradient(op, r.relaxation)      # dJ/dθ, in the order of network_parameters(op.model)
```

This works because [`relaxation_rates`](@ref) of a `LearnedCumulant` lists the shear and bulk
rates followed by every weight of the network: the adjoint accumulates the sensitivity of each
node collision to each weight, and their sum over nodes and steps is the gradient. The cost of
one gradient is one forward and one backward sweep, independently of the number of weights
(finite differences would need two forward runs per weight). The adjoint runs on the CPU only,
so training is done on the CPU; the trained operator runs on any backend.

The adjoint supports what the forced Kolmogorov flow of the reference data
([`kolmogorov_force`](@ref), a linear drag through `brinkman`) needs: a per-node force, and a
`VelocityMisfit` together with `brinkman`.

The training loop itself (model definition, optimizer, sampling of the training data) is not
part of the package. A complete example, with the reference data of issue #54, the choice of
the input scales, a finite-difference check of the gradient, the training and the evaluation
against the constant-rate `Cumulant`, is `scripts/38_learned_closure.jl` (notebook
`notebooks/38_learned_closure.md`).

## Reference

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["learned.jl"]
Private = false
```
