# Per-node body force (issue #101): `force` given as an array of shape `(dims..., D)` or as a
# function of the indices, and `set_force!` between steps.
using LatticeBoltzmann, Test
using LatticeBoltzmann: NodeForce, SVector

# Bitwise equality of arrays (distinguishes 0.0 from -0.0)
ff_bitequal(a, b) = size(a) == size(b) && all(reinterpret(UInt8, vec(a)) .== reinterpret(UInt8, vec(b)))

# The same uniform force as a tuple and as an array of shape `(dims..., D)`
ff_array(F, dims, T) = cat((fill(T(F[d]), dims) for d in eachindex(F))...; dims = length(dims) + 1)

# A channel with walls at the ends of the last axis and a uniform force along the first axis
function ff_channel(lat, force; T = Float64, n = 12, kwargs...)
    D = spacedim(lat)
    dims = (ntuple(_ -> 6, D - 1)..., n)
    wall = (I...) -> I[end] == 1 || I[end] == n
    return Simulation(lat, dims; T, force, solid = wall, kwargs...)
end

@testset "Per-node force" begin
    @testset "uniform force as an array is bitwise equal: $(nameof(typeof(lat))) $(nameof(typeof(op))) $(nameof(typeof(streaming))) $T" for
        (lat, op) in ((D2Q9(), BGK(ν = 0.05)), (D2Q9(), TRT(ν = 0.05)), (D2Q9(), Regularized(ν = 0.05)),
                      (D2Q9(), RecursiveRegularized(ν = 0.05)), (D2Q9(), CentralMoment(ν = 0.05)),
                      (D2Q9(), Cumulant(ν = 0.05)), (D2Q9(), Smagorinsky(TRT(ν = 0.01))),
                      (D2Q9(), WALE(TRT(ν = 0.01))), (D3Q19(), TRT(ν = 0.05)), (D3Q27(), Cumulant(ν = 0.05))),
        streaming in (TwoGrid(), EsotericPull()), T in (Float32, Float64)

        D = spacedim(lat)
        F = ntuple(d -> d == 1 ? 1e-5 : 2e-7 * d, D)
        ## A nonzero initial velocity also tests the initial (post-collision) distributions
        v0 = (I...) -> ntuple(d -> d == 1 ? 0.01 * sin(I[end] / 3) : 0.0, D)
        ref = ff_channel(lat, F; T, collision = op, streaming, velocity = v0)
        dims = size(ref)
        arr = ff_channel(lat, ff_array(F, dims, T); T, collision = op, streaming, velocity = v0)
        fun = ff_channel(lat, (I...) -> F; T, collision = op, streaming, velocity = v0)
        @test ref.force isa SVector && arr.force isa NodeForce && fun.force isa NodeForce
        for sim in (arr, fun)
            @test ff_bitequal(velocity(sim), velocity(ref))
            for n in (1, 6)
                step!(ref, n)
                step!(sim, n)
                @test ff_bitequal(velocity(sim), velocity(ref))
                @test ff_bitequal(density(sim), density(ref))
            end
            ## the reference has advanced twice as far now; rebuild it for the next candidate
            ref = ff_channel(lat, F; T, collision = op, streaming, velocity = v0)
        end
        if op isa Smagorinsky
            @test ff_bitequal(eddy_viscosity(arr), eddy_viscosity(step!(ff_channel(lat, F; T, collision = op,
                                                                                   streaming, velocity = v0), 7)))
        end
    end

    @testset "uniform force as an array, other features: $name $(nameof(typeof(streaming)))" for
        (name, kw) in (("moving wall", (; wall_velocity = (i, j) -> j == 12 ? (0.02, 0.0) : nothing)),
                       ("sponge", (; sponge = (i, j) -> 1 + j / 4)),
                       ("brinkman", (; brinkman = (i, j) -> i == 3 ? 0.4 : 0.0))),
        streaming in (TwoGrid(), EsotericPull())

        F = (1e-5, -3e-6)
        ref = ff_channel(D2Q9(), F; collision = TRT(ν = 0.05), streaming, kw...)
        arr = ff_channel(D2Q9(), ff_array(F, size(ref), Float64); collision = TRT(ν = 0.05), streaming, kw...)
        step!(ref, 9)
        step!(arr, 9)
        @test ff_bitequal(velocity(arr), velocity(ref))
        @test ff_bitequal(density(arr), density(ref))
    end

    @testset "uniform force as an array, interpolated walls" begin
        shape = Sphere((16.0, 10.0), 4.3)
        F = (1e-5, 0.0)
        ref = Simulation(D2Q9(), (40, 20); T = Float64, collision = TRT(ν = 0.05), force = F, shape)
        arr = Simulation(D2Q9(), (40, 20); T = Float64, collision = TRT(ν = 0.05),
                         force = ff_array(F, (40, 20), Float64), shape)
        step!(ref, 11)
        step!(arr, 11)
        @test ff_bitequal(velocity(arr), velocity(ref))
    end

    @testset "set_force! $(nameof(typeof(streaming))) $kind" for streaming in (TwoGrid(), EsotericPull()),
        kind in (:uniform, :array, :function, :tuple_into_field)

        F1, F2 = (1e-5, 0.0), (-2e-6, 3e-6)
        dims = (6, 12)
        build(F) = ff_channel(D2Q9(), F; collision = TRT(ν = 0.05), streaming)
        ## The reference runs with uniform forces
        ref = build(F1)
        sim = kind === :uniform ? build(F1) : build(ff_array(F1, dims, Float64))
        new = kind === :uniform ? F2 : kind === :array ? ff_array(F2, dims, Float64) :
              kind === :function ? ((i, j) -> F2) : F2
        step!(ref, 5)
        step!(sim, 5)
        u0 = velocity(sim)
        set_force!(ref, F2)
        set_force!(sim, new)
        ## The state of the current time does not change until the next step
        @test ff_bitequal(velocity(sim), u0)
        @test ff_bitequal(velocity(ref), u0)
        ## Setting it again before stepping overwrites the pending force
        set_force!(sim, new)
        @test ff_bitequal(velocity(sim), u0)
        step!(ref, 4)
        step!(sim, 4)
        @test ff_bitequal(velocity(sim), velocity(ref))
        @test ff_bitequal(density(sim), density(ref))
        @test !(velocity(sim) ≈ velocity(step!(build(F1), 9)))
    end

    @testset "set_force! history: $kind" for kind in (:uniform, :array)
        FA, FB, FC = (1e-5, 0.0), (-2e-6, 3e-6), (4e-6, -1e-6)
        dims = (6, 12)
        conv(F) = kind === :uniform ? F : ff_array(F, dims, Float64)
        build(F) = ff_channel(D2Q9(), conv(F); collision = TRT(ν = 0.05))
        ## reference: A for 3 steps, then C for 3 steps
        ref = build(FA)
        step!(ref, 3)
        set_force!(ref, conv(FC))
        step!(ref, 3)
        ## A → B → C → step: C is applied, and the velocity before the step uses A
        sim = build(FA)
        step!(sim, 3)
        u0 = velocity(sim)
        set_force!(sim, conv(FB))
        set_force!(sim, conv(FC))
        @test ff_bitequal(velocity(sim), u0)
        ## a failed call and a zero-step step! keep C pending
        @test_throws ArgumentError set_force!(sim, kind === :uniform ? (1.0, 2.0, 3.0) : zeros(2, 2, 2))
        step!(sim, 0)
        @test sim.force_pending && ff_bitequal(velocity(sim), u0)
        step!(sim, 3)
        @test ff_bitequal(velocity(sim), velocity(ref))
        ## after the step, a failed call keeps C applied
        @test_throws ArgumentError set_force!(sim, kind === :uniform ? (1.0, 2.0, 3.0) : zeros(2, 2, 2))
        @test !sim.force_pending && ff_bitequal(velocity(sim), velocity(ref))
        step!(ref, 2)
        step!(sim, 2)
        @test ff_bitequal(velocity(sim), velocity(ref))
    end

    @testset "ScalarField after set_force! uses the velocity of the current state" begin
        dims = (6, 12)
        a = ff_channel(D2Q9(), ff_array((1e-5, 0.0), dims, Float64); collision = TRT(ν = 0.05))
        b = ff_channel(D2Q9(), ff_array((1e-5, 0.0), dims, Float64); collision = TRT(ν = 0.05))
        fa = ScalarField(a; κ = 0.05, initial = (i, j) -> i)
        fb = ScalarField(b; κ = 0.05, initial = (i, j) -> i)
        step!(a, 4)
        step!(b, 4)
        set_force!(a, ff_array((-3e-5, 2e-5), dims, Float64))   # not yet applied
        step!(fa, a)
        step!(fb, b)
        @test ff_bitequal(scalar(fa), scalar(fb))
    end

    @testset "set_force! with WALE and ScalarField read the force of the last step" begin
        F1, F2 = (1e-5, 0.0), (-2e-5, 1e-5)
        dims = (6, 12)
        ref = ff_channel(D2Q9(), F1; collision = WALE(TRT(ν = 0.01)))
        sim = ff_channel(D2Q9(), ff_array(F1, dims, Float64); collision = WALE(TRT(ν = 0.01)))
        fref = ScalarField(ref; κ = 0.05, initial = (i, j) -> j)
        fsim = ScalarField(sim; κ = 0.05, initial = (i, j) -> j)
        for (s, f) in ((ref, fref), (sim, fsim))
            step!(s, 3)
            set_force!(s, s === ref ? F2 : ff_array(F2, dims, Float64))
            step!(f, s)
            step!(s, 3)
            step!(f, s)
        end
        @test ff_bitequal(velocity(sim), velocity(ref))
        @test ff_bitequal(scalar(fsim), scalar(fref))
    end

    @testset "a force that varies in space: Kolmogorov flow" begin
        ## F_x = A sin(2π y / L) in a periodic box; steady state u_x = A / (ν k²) sin(k y)
        L, ν, U = 32, 0.1, 0.01
        k = 2π / L
        A = U * ν * k^2
        y(j) = j - 1
        sim = Simulation(D2Q9(), (4, L); T = Float64, collision = TRT(ν = ν),
                         force = (i, j) -> (A * sin(k * y(j)), 0.0),
                         velocity = (i, j) -> (U * sin(k * y(j)), 0.0))
        step!(sim, 2000)
        u = velocity(sim)
        exact = [U * sin(k * y(j)) for j in 1:L]
        @test maximum(abs, u[1, :, 1] .- exact) / U < 2e-3
        @test maximum(abs, u[:, :, 2]) < 1e-12
    end

    @testset "Kolmogorov flow with linear friction (brinkman)" begin
        ## F_x = A sin(k y) - γ ρ u: steady state u_x = A / (ν k² + γ) sin(k y)
        L, ν, γ, U = 32, 0.1, 0.002, 0.01
        k = 2π / L
        A = U * (ν * k^2 + γ)
        sim = Simulation(D2Q9(), (4, L); T = Float64, collision = TRT(ν = ν), brinkman = γ,
                         force = (i, j) -> (A * sin(k * (j - 1)), 0.0),
                         velocity = (i, j) -> (U * sin(k * (j - 1)), 0.0))
        step!(sim, 3000)
        u = velocity(sim)
        @test maximum(abs, u[1, :, 1] .- [U * sin(k * (j - 1)) for j in 1:L]) / U < 3e-3
    end

    @testset "MPI decomposition (LocalExchange) $(nameof(typeof(streaming))) $form" for
        streaming in (TwoGrid(), EsotericPull()), form in (:array, :function)

        dims = (10, 8)
        Ffun = (i, j) -> (1e-5 * sin(j / 2), 1e-6 * i)
        Farr = [Ffun(i, j)[d] for i in 1:dims[1], j in 1:dims[2], d in 1:2]
        force = form === :array ? Farr : Ffun
        kw = (; T = Float64, collision = TRT(ν = 0.05), streaming, solid = (i, j) -> j == 1 || j == 8)
        ref = Simulation(D2Q9(), dims; force, kw...)
        dsim = DistributedSimulation(D2Q9(), dims; comm = LocalExchange(), halo = :all, force, kw...)
        step!(ref, 5)
        step!(dsim, 5)
        @test ff_bitequal(gather(velocity, dsim), velocity(ref))
        new = form === :array ? 2 .* Farr : ((i, j) -> 2 .* Ffun(i, j))
        set_force!(ref, new)
        set_force!(dsim, new)
        @test ff_bitequal(gather(velocity, dsim), velocity(ref))
        step!(ref, 4)
        step!(dsim, 4)
        @test ff_bitequal(gather(velocity, dsim), velocity(ref))
        @test_throws ArgumentError set_force!(dsim, zeros(3, 3, 2))
        @test_throws ArgumentError DistributedSimulation(D2Q9(), dims; comm = LocalExchange(), halo = :all,
                                                         force = zeros(3, 3, 2), kw...)
    end

    @testset "errors" begin
        dims = (6, 12)
        field = ff_channel(D2Q9(), zeros(dims..., 2); collision = TRT(ν = 0.05))
        uniform = ff_channel(D2Q9(), (1e-5, 0.0); collision = TRT(ν = 0.05))
        ## wrong shapes and values
        @test_throws ArgumentError ff_channel(D2Q9(), zeros(5, 12, 2); collision = TRT(ν = 0.05))
        @test_throws ArgumentError ff_channel(D2Q9(), (i, j) -> (1.0, 2.0, 3.0); collision = TRT(ν = 0.05))
        @test_throws ArgumentError ff_channel(D2Q9(), (i, j) -> (NaN, 0.0); collision = TRT(ν = 0.05))
        @test_throws ArgumentError ff_channel(D2Q9(), (1e-5, 0.0, 0.0); collision = TRT(ν = 0.05))
        @test_throws ArgumentError ff_channel(D2Q9(), 1e-5; collision = TRT(ν = 0.05))
        @test_throws ArgumentError set_force!(field, zeros(dims..., 3))
        @test_throws ArgumentError set_force!(field, (i, j) -> (Inf, 0.0))
        ## the kind of force is fixed at construction
        @test_throws r"uniform force" set_force!(uniform, zeros(dims..., 2))
        @test_throws r"uniform force" set_force!(uniform, (i, j) -> (0.0, 0.0))
        ## a failed call leaves the state unchanged
        @test !field.force_pending && !uniform.force_pending
        ## open boundaries
        open = (; velocity_bc = (i, j) -> i == 1 ? (0.01, 0.0) : nothing,
                density_bc = (i, j) -> i == 6 ? 1.0 : nothing)
        @test_throws r"per-node force" ff_channel(D2Q9(), zeros(dims..., 2); collision = TRT(ν = 0.05), open...)
        @test_throws r"per-node force" ff_channel(D2Q9(), (i, j) -> nothing; collision = TRT(ν = 0.05), open...)
        osim = ff_channel(D2Q9(), (0.0, 0.0); collision = TRT(ν = 0.05), open...)
        @test_throws r"cannot be combined with a body force" set_force!(osim, (1e-5, 0.0))
        set_force!(osim, (0.0, 0.0))
        ## adjoint
        ## the adjoint accepts a per-node force: a zero force array gives the gradient of a zero uniform force
        zero_uniform = ff_channel(D2Q9(), (0.0, 0.0); collision = TRT(ν = 0.05))
        rf, ru = adjoint_gradient(field, KineticEnergy(), 2), adjoint_gradient(zero_uniform, KineticEnergy(), 2)
        @test rf.value == ru.value && rf.relaxation == ru.relaxation && rf.force == ru.force
        @test rf.initial == ru.initial && rf.force_field == ru.force_field
        @test forward_objective(field, KineticEnergy(), 2) == forward_objective(zero_uniform, KineticEnergy(), 2)
        set_force!(uniform, (2e-5, 0.0))
        @test_throws r"set_force!" adjoint_gradient(uniform, KineticEnergy(), 2)
        step!(uniform)
        @test adjoint_gradient(uniform, KineticEnergy(), 2) !== nothing
    end

    @testset "show" begin
        sim = ff_channel(D2Q9(), zeros(6, 12, 2); collision = BGK(ν = 0.1))
        @test occursin("force field", sprint(show, sim))
        @test !occursin("force field", sprint(show, ff_channel(D2Q9(), (0, 0); collision = BGK(ν = 0.1))))
    end
end
