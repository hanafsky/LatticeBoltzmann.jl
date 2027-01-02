# Kernels must not keep calls to other Julia functions (issues #91 and #129).
#
# A closure on the kernel path that Julia does not inline (an `ntuple(q -> …)` or `map(x -> …)` without
# `@inline`) stays a call in the device code: `call.uni` in CUDA's PTX, once per node and direction. It made
# the D3Q27 Cumulant kernel 1.8 times slower on CUDA (#129). Such a call is an `invoke` statement in the
# optimized Julia IR of the kernel, and the number of non-throwing `invoke`s matched the number of
# `call.uni` in the PTX in every case measured (CUDA.jl 6.6, scripts/38_gpu_inline_closures.jl).
#
# The IR is taken from GPUCompiler (`code_typed` of the `CompilerJob` of each kernel launched, collected
# with `with_compile_hook`). Since KernelAbstractions 0.10, `CPU` is the POCL backend, which compiles
# kernels with GPUCompiler too, so the same check runs without a GPU (test/qa/runtests.jl). On a GPU it is
# run by test/gpu/runtests.jl with the backend's GPUCompiler. Calls on the exception paths (`throw_*`,
# such as `throw_boundserror` or `throw_complex_domainerror`) are not counted.
#
# Every case also checks that the kernels it is meant to cover were seen, so that a hook that saw nothing
# cannot pass. The hook reports cached kernels as well (GPUCompiler 2), so the order of the tests does not
# matter.

using LatticeBoltzmann
using Test

# The method called by an `invoke` statement (a `CodeInstance` on Julia 1.12, a `MethodInstance` before).
function invoked_method(ex::Expr)
    target = ex.args[1]
    target isa Core.CodeInstance && (target = target.def)
    target isa Core.MethodInstance && (target = target.def)
    return target
end
callee_name(m::Method) = String(m.name)
callee_name(x) = string(x)
describe(m::Method) = string(m.name, " at ", m.file, ":", m.line)
describe(x) = string(x)

throws(m) = occursin("throw", callee_name(m))

# The non-throwing calls left in the optimized Julia IR of a GPUCompiler job.
function kernel_invokes(GPUCompiler, job)
    ci = only(GPUCompiler.code_typed(job)).first
    callees = [invoked_method(s) for s in ci.code if s isa Expr && s.head === :invoke]
    return [describe(m) for m in callees if !throws(m)]
end

# For each kernel of this package that `f()` launches: its name (e.g. `gpu_stream_collide_kernel!`) and the
# calls left in it. Kernels of other packages (GPUArrays' broadcast and `fill!` on a GPU) are not checked.
function launched_kernels(f, GPUCompiler)
    jobs = Any[]
    GPUCompiler.with_compile_hook(job -> push!(jobs, job)) do
        f()
    end
    ours = filter(job -> parentmodule(job.source.def) === LatticeBoltzmann, jobs)
    return map(unique(job -> job.source, ours)) do job
        (name = String(job.source.def.name), calls = kernel_invokes(GPUCompiler, job))
    end
end

# The cases: a label, the kernels that must be launched (names without the `gpu_` prefix), and the
# computation, in Float32 on `backend`. Short runs on small grids: only the kernel types matter.
function kernel_call_cases(backend)
    T = Float32
    sc = ["stream_collide_kernel!", "macroscopic_kernel!"]
    eso = ["esoteric_step_kernel!", "esoteric_macroscopic_kernel!"]
    interp = ["stream_collide_interpolated_kernel!", "macroscopic_kernel!"]
    run!(sim, n = 2) = (step!(sim, n); macroscopic!(sim); sim)

    ## A channel driven by a force, with static walls or a moving top wall (the two forms of the pull)
    function channel(lat, op, streaming; moving = false, storage = nothing)
        D = spacedim(lat)
        dims = ntuple(d -> d == D ? 8 : 6, D)
        lid(I...) = I[D] == 8 ? ntuple(d -> d == 1 ? 0.05f0 : 0.0f0, D) : nothing
        return Simulation(lat, dims; T, backend, collision = op, streaming, force = ntuple(d -> d == 1 ? 1e-5 : 0, D),
                          solid = (I...) -> I[D] == 1 || I[D] == 8, wall_velocity = moving ? lid : nothing, storage)
    end
    ## An open channel (velocity inlet, density outlet) with a sphere: open boundaries and interpolated
    ## bounce-back in one kernel
    function open_channel(lat, op; kwargs...)
        D = spacedim(lat)
        nx, n = 24, 12
        dims = ntuple(d -> d == 1 ? nx : d == D ? n : 6, D)
        wall(I...) = I[D] == 1 || I[D] == n
        y(I) = (I[D] - 1.5f0) / (n - 2)
        inflow(I...) = ntuple(d -> d == 1 ? 0.12f0 * y(I) * (1 - y(I)) : 0.0f0, D)
        return Simulation(lat, dims; T, backend, collision = op, solid = wall,
                          shape = Sphere(ntuple(d -> d == 1 ? 8.3 : d == D ? n / 2 + 0.2 : 3.2, D), 2.4),
                          velocity_bc = (I...) -> I[1] == 1 && !wall(I...) ? inflow(I...) : nothing,
                          density_bc = (I...) -> I[1] == nx && !wall(I...) ? 1.0f0 : nothing, kwargs...)
    end

    bulk = vec([(lat, op) for lat in (D2Q9(), D3Q19(), D3Q27()),
                              op in (BGK(τ = 0.8), TRT(τ = 0.8), Regularized(τ = 0.8), RecursiveRegularized(τ = 0.8))])
    central = vec([(lat, op) for lat in (D2Q9(), D3Q27()),
                                 op in (CentralMoment(τ = 0.8, ωb = 1.2, ωh = 0.9), Cumulant(τ = 0.8, ωb = 1.2, ωh = 0.9))])
    name(x) = nameof(typeof(x))

    cases = Any[]
    for (lat, op) in [bulk; central], streaming in (TwoGrid(), EsotericPull()), moving in (false, true)
        push!(cases, ("$(name(lat)) $(name(op)) $(name(streaming))$(moving ? " moving wall" : "")",
                      streaming isa TwoGrid ? sc : eso, () -> run!(channel(lat, op, streaming; moving))))
    end
    ## The other form of the wall pull (issue #121): `step!` reads the bounce-back value only where it is
    ## used on GPUs and selects without a branch on the CPU. Launched directly with the form `step!` does
    ## not use on this backend, so that both forms are checked on each
    other_gather = LatticeBoltzmann._branch_gather(backend) === Val(true) ? Val(false) : Val(true)
    other!(sim) = LatticeBoltzmann._step_gather!(sim, other_gather, 2)
    for (lat, op) in ((D2Q9(), BGK(τ = 0.8)), (D3Q19(), TRT(τ = 0.8)), (D3Q27(), Cumulant(τ = 0.8, ωb = 1.2, ωh = 0.9))),
        moving in (false, true)

        push!(cases, ("$(name(lat)) $(name(op)) TwoGrid$(moving ? " moving wall" : "") other gather form",
                      ["stream_collide_kernel!"], () -> other!(channel(lat, op, TwoGrid(); moving))))
    end
    ## 16-bit storage of the distributions (issue #120): a conversion on every read and write, in both forms of
    ## the wall pull, in place, with moving walls, and with open boundaries, interpolated bounce-back and openings
    for storage in (Float16, FP16S, FP16C)
        push!(cases, ("D2Q9 BGK TwoGrid storage = $storage", sc,
                      () -> run!(channel(D2Q9(), BGK(τ = 0.8), TwoGrid(); storage))))
        push!(cases, ("D3Q19 TRT TwoGrid moving wall storage = $storage other gather form", ["stream_collide_kernel!"],
                      () -> other!(channel(D3Q19(), TRT(τ = 0.8), TwoGrid(); moving = true, storage))))
        push!(cases, ("D3Q19 TRT EsotericPull moving wall storage = $storage", eso,
                      () -> run!(channel(D3Q19(), TRT(τ = 0.8), EsotericPull(); moving = true, storage))))
        push!(cases, ("D2Q9 TRT open + interpolated storage = $storage", interp,
                      () -> run!(open_channel(D2Q9(), TRT(ν = 0.05); storage))))
    end
    push!(cases, ("D2Q9 TRT open + openings storage = FP16C", ["stream_collide_openings_kernel!", "macroscopic_kernel!"],
                  () -> run!(open_channel(D2Q9(), TRT(ν = 0.05); storage = FP16C,
                                          openings = ((x -> x[1] < 8.3) => VelocityOpening((-0.01, 0.0)),)))))
    for (lat, op) in ((D2Q9(), TRT(ν = 0.05)), (D2Q9(), RecursiveRegularized(ν = 0.05)), (D2Q9(), Cumulant(ν = 0.05)),
                      (D3Q19(), Regularized(ν = 0.05)), (D3Q27(), Cumulant(ν = 0.05)), (D3Q27(), CentralMoment(ν = 0.05)))
        push!(cases, ("$(name(lat)) $(name(op)) open + interpolated", interp, () -> run!(open_channel(lat, op))))
    end
    ## Openings (velocity openings and the experimental pressure openings) on the surface of the sphere
    openings_k = ["stream_collide_openings_kernel!", "macroscopic_kernel!"]
    for (lat, op) in ((D2Q9(), TRT(ν = 0.05)), (D3Q19(), Regularized(ν = 0.05)), (D3Q27(), Cumulant(ν = 0.05)))
        D = spacedim(lat)
        openings = ((x -> x[1] < 8.3) => VelocityOpening(ntuple(d -> d == 1 ? -0.01 : 0.0, D)),
                    (x -> x[1] >= 8.3) => LatticeBoltzmann.PressureOpening(1.0))
        push!(cases, ("$(name(lat)) $(name(op)) open + openings", openings_k,
                      () -> run!(open_channel(lat, op; openings))))
    end
    ## The other treatments of the outflow (issue #63), which read the neighbour of the boundary node: with
    ## interpolated bounce-back, with openings, and with open boundaries only (no shape). The code does not
    ## depend on the lattice, so D3Q19 is checked in one case only (to keep the compile time down)
    for outflow in (AveragedOutflow(), ExtrapolatedOutflow(), AbsorbingOutflow()), lat in (D2Q9(),)
        D = spacedim(lat)
        op = BGK(ν = 0.05)
        push!(cases, ("$(name(lat)) $(name(op)) $(name(outflow)) open + interpolated", interp,
                      () -> run!(open_channel(lat, op; outflow))))
        openings = ((x -> x[1] < 8.3) => VelocityOpening(ntuple(d -> d == 1 ? -0.01 : 0.0, D)),)
        push!(cases, ("$(name(lat)) $(name(op)) $(name(outflow)) open + openings", openings_k,
                      () -> run!(open_channel(lat, op; outflow, openings))))
        push!(cases, ("$(name(lat)) $(name(op)) $(name(outflow)) open", sc,
                      () -> run!(open_channel(lat, op; outflow, shape = nothing))))
        push!(cases, ("$(name(lat)) $(name(op)) $(name(outflow)) open + per-node force", sc,
                      () -> run!(open_channel(lat, op; outflow, shape = nothing, force = (I...) -> ntuple(_ -> 1e-5, D)))))
    end
    for lat in (D3Q19(), D3Q27())
        push!(cases, ("$(name(lat)) TRT open + interpolated + per-node force", interp,
                      () -> run!(open_channel(lat, TRT(ν = 0.05); force = (I...) -> (1e-5, 0.0, 0.0)))))
    end
    push!(cases, ("D2Q9 TRT EsotericPull open + per-node force", eso,
                  () -> run!(open_channel(D2Q9(), TRT(ν = 0.05); shape = nothing, streaming = EsotericPull(),
                                          force = (I...) -> (1e-5, 0.0)))))
    push!(cases, ("D3Q19 Regularized ExtrapolatedOutflow open + interpolated", interp,
                  () -> run!(open_channel(D3Q19(), Regularized(ν = 0.05); outflow = ExtrapolatedOutflow()))))
    ## Open boundaries changed between steps (set_velocity_bc!, set_density_bc!): the kernels that write the
    ## values of the boundary nodes, with a function and with a scale; and the scale of the openings
    for lat in (D2Q9(), D3Q19())
        D = spacedim(lat)
        push!(cases, ("$(name(lat)) time-dependent open boundaries",
                      ["open_velocity_kernel!", "open_density_kernel!", "stream_collide_interpolated_kernel!"],
                      () -> begin
                          sim = open_channel(lat, TRT(ν = 0.05))
                          set_velocity_bc!(sim, (I...) -> I[1] == 1 && !(I[D] == 1 || I[D] == 12) ?
                                                          ntuple(d -> d == 1 ? 0.01f0 : 0.0f0, D) : nothing)
                          set_velocity_bc!(sim; scale = 0.5)
                          set_density_bc!(sim; scale = 2)
                          run!(sim)
                      end))
        openings = ((x -> x[1] < 8.3) => VelocityOpening(ntuple(d -> d == 1 ? -0.01 : 0.0, D)),)
        push!(cases, ("$(name(lat)) scaled openings", openings_k,
                      () -> run!(set_openings!(open_channel(lat, TRT(ν = 0.05); openings); scale = 0.5))))
    end
    for (lat, op) in ((D2Q9(), BGK(ν = 0.004)), (D3Q19(), Regularized(ν = 0.004)), (D2Q9(), Cumulant(ν = 0.004)))
        push!(cases, ("$(name(lat)) $(name(op)) sponge", interp,
                      () -> run!(open_channel(lat, op; sponge = sponge_layer(24, 6, 5)))))
    end
    for Model in (Smagorinsky, WALE),
        (lat, op) in ((D2Q9(), BGK(ν = 0.002)), (D2Q9(), Cumulant(ν = 0.002)), (D3Q19(), TRT(ν = 0.002)),
                      (D3Q19(), RecursiveRegularized(ν = 0.002)), (D3Q27(), CentralMoment(ν = 0.002))),
        streaming in (TwoGrid(), EsotericPull())

        push!(cases, ("$(Model)($(name(op))) $(name(lat)) $(name(streaming))", streaming isa TwoGrid ? sc : eso,
                      () -> run!(channel(lat, Model(op; C = 0.4), streaming))))
    end
    for Model in (Smagorinsky, WALE), op in (TRT(ν = 0.004), Cumulant(ν = 0.004))
        push!(cases, ("$(Model)($(name(op))) D2Q9 open + interpolated + sponge", interp,
                      () -> run!(open_channel(D2Q9(), Model(op; C = 0.3); sponge = sponge_layer(24, 6, 5)))))
    end

    ## Local grid refinement: the exchange between the levels
    for lat in (D2Q9(), D3Q19(), D3Q27())
        D = spacedim(lat)
        push!(cases, ("RefinedSimulation $(name(lat))",
                      ["macroscopic_nodes_kernel!", "ghost_values_kernel!", "ghost_fill_kernel!", "ghost_fill_mean_kernel!", "inner_fill_kernel!"],
                      () -> step!(RefinedSimulation(lat, ntuple(_ -> 12, D); T, backend, collision = RecursiveRegularized(ν = 0.05),
                                                    refine = (ntuple(_ -> 4:9, D),)), 2)))
    end

    ## Porous medium (Brinkman), on the kernel path of the porous and topology-optimization flows
    for lat in (D2Q9(), D3Q19()), streaming in (TwoGrid(), EsotericPull())
        D = spacedim(lat)
        push!(cases, ("$(name(lat)) Brinkman(TRT) $(name(streaming))",
                      [streaming isa TwoGrid ? sc : eso; "brinkman_velocity_kernel!"],
                      () -> run!(Simulation(lat, ntuple(d -> d == D ? 8 : 6, D); T, backend, collision = TRT(ν = 0.1), streaming,
                                            force = ntuple(d -> d == 1 ? 1e-5 : 0, D), solid = (I...) -> I[D] == 1 || I[D] == 8,
                                            brinkman = (I...) -> 2 <= I[1] <= 4 ? 0.3f0 : 0.0f0))))
    end

    ## Learned closure (D2Q9 only), with a deterministic network 4 → 6 → 2
    W(o, i) = [T(0.1) * sin(T(a + 3b)) for a in 1:o, b in 1:i]
    mlp = StaticMLP((layer_1 = (weight = W(6, 4), bias = W(6, 1)[:]), layer_2 = (weight = W(2, 6), bias = W(2, 1)[:])); T)
    learned = LearnedCumulant(ν = 0.01, model = mlp, scale = (1e-3, 1e-4, 1e-5))
    for streaming in (TwoGrid(), EsotericPull())
        push!(cases, ("D2Q9 LearnedCumulant $(name(streaming))", streaming isa TwoGrid ? sc : eso,
                      () -> run!(channel(D2Q9(), learned, streaming))))
    end
    push!(cases, ("D2Q9 LearnedCumulant open + interpolated", interp, () -> run!(open_channel(D2Q9(), learned))))

    ## Advection-diffusion: plain, with boundary conditions and a source, and coupled to a flow
    for lat in (D2Q5(), D3Q7())
        D = spacedim(lat)
        dims = ntuple(d -> d == 1 ? 12 : 8, D)
        push!(cases, ("ScalarField $(name(lat))", ["scalar_stream_collide_kernel!", "scalar_macroscopic_kernel!"],
                      () -> run!(ScalarField(lat, dims; κ = 0.05, T, backend, velocity = (I...) -> ntuple(d -> d == 1 ? 0.01f0 : 0.0f0, D),
                                             initial = (I...) -> I[1] < 6 ? 1 : 0))))
        push!(cases, ("ScalarField $(name(lat)) boundaries and source",
                      ["scalar_wall_terms_kernel!", "scalar_stream_collide_bc_kernel!", "scalar_macroscopic_source_kernel!"],
                      () -> run!(ScalarField(lat, dims; κ = 0.05, Λ = 1 / 4, T, backend, reference = 0.5,
                                             solid = (I...) -> I[D] == 1 || I[D] == 8,
                                             velocity = (I...) -> ntuple(d -> d == 1 ? 0.01f0 : 0.0f0, D),
                                             wall_value = (I...) -> I[D] == 1 ? 1.0 : nothing,
                                             wall_flux = (I...) -> I[D] == 8 ? 1e-3 : nothing,
                                             inflow = (I...) -> I[1] == 1 ? 0.2 : nothing, outflow = (I...) -> I[1] == 12,
                                             source = 1.0f-4, initial = 0.5))))
    end
    ## A diffusivity per node, alone and as κ + ν_t / Pr_t of a turbulence model
    push!(cases, ("ScalarField D2Q5 κ per node", ["scalar_stream_collide_node_kernel!"],
                  () -> run!(ScalarField(D2Q5(), (12, 8); κ = (i, j) -> 0.01 * i, Λ = 1 / 4, T, backend, source = 1.0f-4,
                                         solid = (i, j) -> j == 1, wall_value = (i, j) -> 1.0, initial = 0.5))))
    ## Conducting solids
    push!(cases, ("ScalarField D2Q5 conducting solids",
                  ["capacity_stream_collide_kernel!", "capacity_macroscopic_kernel!", "capacity_set_kernel!"],
                  () -> begin
                      field = ScalarField(D2Q5(), (12, 8); κ = 0.05, T, backend, source = 1.0f-4, solid = (i, j) -> j <= 3,
                                          conducting = (i, j) -> j in (2, 3), capacity = (i, j) -> j <= 3 ? 5.0 : 1.0,
                                          wall_value = (i, j) -> j == 1 ? 1.0 : nothing, initial = 0.5)
                      run!(field)
                      set_scalar!(field, 0.4)
                  end))
    for Model in (Smagorinsky, WALE)
        push!(cases, ("ThermalFlow Pr_t D2Q9 $Model conducting solids",
                      ["capacity_stream_collide_kernel!", "solid_conductivity_kernel!", "capacity_buoyancy_kernel!"],
                      () -> begin
                          sim = Simulation(D2Q9(), (6, 8); T, backend, collision = Model(TRT(ν = 0.1)), force = zeros(T, 6, 8, 2),
                                           solid = (i, j) -> j == 1 || j == 8, wall_velocity = (i, j) -> j == 8 ? (0.05, 0.0) : nothing)
                          step!(ThermalFlow(sim; κ = 0.05, Pr_t = 0.85, gravity = (0, -1e-4), T_ref = 0.5,
                                            solids = ((i, j) -> j == 1) => SolidMaterial(conductivity = 5, heat_capacity = 2)), 2)
                      end))
    end
    for lat in (D2Q9(), D3Q19()), streaming in (TwoGrid(), EsotericPull()), Model in (Smagorinsky, WALE)
        D = spacedim(lat)
        push!(cases, ("ThermalFlow Pr_t $(name(lat)) $Model $(name(streaming))",
                      ["scalar_stream_collide_node_kernel!",
                       Model === WALE ? "wale_diffusivity_kernel!" : "smagorinsky_diffusivity_kernel!"],
                      () -> step!(ThermalFlow(channel(lat, Model(TRT(ν = 0.1)), streaming); κ = 0.05, Pr_t = 0.85), 2)))
    end
    push!(cases, ("ThermalFlow Pr_t D2Q9 open + interpolated", ["smagorinsky_diffusivity_kernel!"],
                  () -> step!(ThermalFlow(open_channel(D2Q9(), Smagorinsky(TRT(ν = 0.1))); κ = 0.05, Pr_t = 0.85), 2)))
    for streaming in (TwoGrid(), EsotericPull())
        push!(cases, ("ScalarField coupled to D2Q9 $(name(streaming))",
                      ["scalar_stream_collide_kernel!", "scalar_macroscopic_kernel!"],
                      () -> begin
                          sim = channel(D2Q9(), TRT(ν = 0.1), streaming)
                          field = ScalarField(sim; κ = 0.05, initial = (i, j) -> exp(-(i - 3.0f0)^2 / 4))
                          step!(sim)
                          step!(field, sim)
                          macroscopic!(field)
                      end))
    end

    ## Phase field, with and without solid nodes
    for lat in (D2Q9(), D3Q19()), walls in (false, true)
        D = spacedim(lat)
        dims = ntuple(_ -> 12, D)
        push!(cases, ("PhaseField $(name(lat)) solid = $walls", ["phase_stream_collide_kernel!", "phase_pull_sum_kernel!"],
                      () -> step!(PhaseField(lat, dims; mobility = 0.02, width = 4, T, backend,
                                             solid = walls ? (I...) -> I[D] == 1 : nothing,
                                             velocity = (I...) -> ntuple(d -> d == 1 ? 0.01f0 : 0.0f0, D),
                                             initial = (I...) -> interface_profile(4 - sqrt(sum(abs2, I .- 6.5f0)), 4)), 2)))
    end

    ## Two-phase flow
    for (lat, collision, pressure_coupling) in ((D2Q9(), :trt, :invariant), (D2Q9(), :regularized, :force),
                                                (D3Q19(), :trt, :invariant), (D3Q27(), :bgk, :invariant)),
        walls in (false, true)

        D = spacedim(lat)
        dims = ntuple(_ -> 12, D)
        push!(cases, ("TwoPhase $(name(lat)) $collision $pressure_coupling solid = $walls",
                      ["twophase_stream_collide_kernel!", "phase_pull_sum_kernel!"],
                      () -> step!(TwoPhase(lat, dims; density = (100, 1), viscosity = (0.05, 0.1), surface_tension = 1.0f-3,
                                           width = 4, mobility = 0.02, T, backend, collision, pressure_coupling,
                                           gravity = ntuple(d -> d == D ? -2.0f-6 : 0, D),
                                           solid = walls ? (I...) -> I[D] == 1 || I[D] == 12 : nothing,
                                           phase = (I...) -> interface_profile(4 - sqrt(sum(abs2, I .- 6.5f0)), 4)), 2)))
    end
    ## Poisson solver (conjugate gradients) and the Nernst–Planck–Poisson coupling
    for D in (2, 3)
        n = D == 2 ? 16 : 10
        dims = ntuple(_ -> n, D)
        push!(cases, ("PoissonSolver $(D)D", ["poisson_apply_kernel!", "poisson_rhs_kernel!", "poisson_finish_kernel!",
                                             "poisson_field_kernel!"],
                      () -> begin
                          s = PoissonSolver(dims; T, backend, shape = Sphere(ntuple(d -> n / 2 + 0.3d, D), n / 6),
                                            solid = (I...) -> I[D] == 1 || I[D] == n,
                                            wall_value = (I...) -> I[D] == 1 ? 0.0 : I[D] == n ? nothing : 1.0,
                                            wall_flux = (I...) -> I[D] == n ? 2e-3 : nothing)
                          dev(A) = (B = similar(s.x, eltype(A), size(A)); copyto!(B, A); B)
                          ψ, E = dev(zeros(T, dims)), dev(zeros(T, dims..., D))
                          solve_poisson!(s, ψ, dev(fill(T(1e-3), dims)); tol = 1e-4)
                          electric_field!(E, s, ψ)
                      end))
    end
    push!(cases, ("NernstPlanckPoisson D2Q9", ["stream_collide_kernel!", "scalar_stream_collide_kernel!"],
                  () -> begin
                      sim = Simulation(D2Q9(), (12, 14); T, backend, collision = TRT(ν = 0.1),
                                       solid = (i, j) -> j == 1 || j == 14, force = zeros(T, 12, 14, 2))
                      cation = ScalarField(sim; κ = 0.05, reference = 1e-3, initial = 1e-3)
                      anion = ScalarField(sim; κ = 0.05, reference = 1e-3, initial = 1e-3)
                      poisson = PoissonSolver(sim; ε = 0.02, wall_value = (i, j) -> j == 1 ? 1.0 : 0.5)
                      sys = NernstPlanckPoisson(sim, (cation => 1, anion => -1), poisson; applied_field = (0.05, 0.0))
                      step!(sys, 2)
                  end))
    return cases
end

# The test: every kernel of every case was launched and has no calls left.
function test_kernel_calls(GPUCompiler, backend)
    @testset "$label" for (label, expected, f) in kernel_call_cases(backend)
        kernels = launched_kernels(f, GPUCompiler)
        names = [k.name for k in kernels]
        @test setdiff("gpu_" .* expected, names) == String[]
        for k in kernels
            @test (k.name, k.calls) == (k.name, String[])
        end
    end
end
