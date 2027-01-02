"""
    LatticeBoltzmann

A lattice Boltzmann solver. The same kernels run in 2D and 3D, on CPUs and GPUs.
Version 0.2 is a complete rewrite; the legacy implementation is kept at tag `v0.1.0`. The API may
still change between 0.x releases.
"""
module LatticeBoltzmann

using KernelAbstractions
using KernelAbstractions: @kernel, @index, @Const
using StaticArrays: SVector
import Adapt
# `step!` extends `CommonSolve.step!` (the function SciMLBase / DifferentialEquations.jl also export), so that
# `using DifferentialEquations, LatticeBoltzmann` does not make `step!` ambiguous. All `step!` methods
# below are methods of this one function.
import CommonSolve: step!

const KA = KernelAbstractions

export D2Q9, D3Q19, D3Q27, D2Q5, D3Q7, velocities, weights, opposite, nq, spacedim
export BGK, TRT, Regularized, RecursiveRegularized, CentralMoment, Cumulant, viscosity
export Simulation, step!, macroscopic!, density, velocity, issolid, wall_force, set_wall_velocity!, set_force!
export sponge_layer, distribution, set_distribution!
export kolmogorov_force, cell_center, block_average, coarse_grain, fourier_resample
export vorticity, vorticity_correlation, decorrelation_time, energy_spectrum, random_velocity_field
export write_fields, read_fields, field2d
export Smagorinsky, WALE, eddy_viscosity
export TwoGrid, EsotericPull
export FP16S, FP16C, storage_format
export AbstractWallInterpolation, BouzidiInterpolation, CentralInterpolation
export AbstractOutflow, RegularizedOutflow, AveragedOutflow, ExtrapolatedOutflow, AbsorbingOutflow
export DistributedSimulation, LocalExchange, gather, local_field, select_device!
export ScalarField, scalar, diffusivity, set_source!, set_scalar!, boundary_flux
export set_wall_value!, set_wall_flux!, set_inflow!
export ThermalFlow, AbstractThermalCondition, WallTemperature, WallHeatFlux, Insulated, InletTemperature
export SolidMaterial, OutletZeroGradient, temperature, mean_temperature, maximum_temperature
export minimum_temperature, heat_flux, nusselt
export DistributedScalarField, DistributedThermalFlow
export PhaseField, mobility, interface_width, interface_profile
export TwoPhase, pressure, surface_tension
export CPU
export gradient_check, GradientCheck
export AnalyticVJP, EnzymeVJP, collision_vjp, relaxation_rates, viscosity_gradient
export magic_parameter_gradient, smagorinsky_gradient, VelocityMisfit
export KineticEnergy, FlowRate, LinearObjective, wall_force_objective, objective_value
export forward_objective, adjoint_gradient, steady_adjoint, AdjointWorkspace, adjoint_step!
export BinomialCheckpoints, checkpoint_schedule
export LearnedCumulant, StaticMLP, StaticDense, network_parameters, with_network_parameters, closure_gradient
export closure_features, closure_rates
export Brinkman, BrinkmanNode, inverse_permeability, set_inverse_permeability!
export BrinkmanDissipation, BrinkmanForce, InterpolatedWallForce, pressure_objective
export heaviside_projection, heaviside_projection_derivative
export brinkman_interpolation, brinkman_interpolation_derivative
export DensityFilter, filter_density, filter_density_transpose
export TopologyDesign, filtered_density, physical_density, design_gradient
export volume_fraction, volume_gradient
export MMA, mma_update!, steady_state!, topology_optimize!
export UnitConverter, to_lattice, to_physical, scalar_parameters
export AbstractPoissonSolver, PoissonSolver, solve_poisson!, electric_field!
export NernstPlanckPoisson, potential, electric_field, charge_density
export ButlerVolmerElectrode, react!, set_overpotential!, electrode_current
export q_criterion, fieldplot, fieldplot!, animate!

include("lattices.jl")
include("collision.jl")
include("units.jl")
include("moments.jl")
include("cumulant.jl")
include("sponge.jl")
include("node_force.jl")
include("outflow.jl")
include("kernels.jl")
include("esoteric.jl")
include("storage.jl")
include("geometry/grid.jl")
include("simulation.jl")
include("turbulence.jl")
include("scalar.jl")
include("scalar_capacity.jl")   # ScalarField with conducting solids (a heat capacity per node)
include("phasefield.jl")
include("twophase.jl")
include("porosity.jl")
include("checkpointing.jl")
include("reference.jl")
include("adjoint.jl")
include("learned.jl")
include("topology.jl")
include("geometry/sdf.jl")
include("geometry/stl.jl")
include("geometry/isosurface.jl")
include("geometry/cad.jl")
include("geometry/links.jl")
include("geometry/wall_links.jl")
include("scalar_walls.jl")   # interpolated walls of ScalarField, from the shapes and meshes above
include("geometry/openings.jl")
include("shape.jl")
# Uses the types of the geometry (geometry/) and porosity (porosity.jl), so it is loaded after them
include("distributed.jl")
include("open_values.jl")
include("refinement.jl")
include("poisson.jl")
include("electrokinetics.jl")
include("solid_bodies.jl")   # shapes, meshes and CAD geometries as selectors of ThermalFlow
include("thermal.jl")      # uses the helpers of electrokinetics.jl and the CAD regions
include("distributed_fields.jl")   # ScalarField and ThermalFlow on a DistributedSimulation
include("electrode.jl")
include("vtk.jl")
include("fields2d.jl")
include("visualization.jl")   # uses the helpers of fields2d.jl
include("skills.jl")

end
