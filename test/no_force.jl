# Simulations without a body force (issue #119): `step!` passes `NoForce` to the kernels, which leave out
# the force terms. Adding a zero force can only change the sign of an exact zero, so the results are
# compared with the kernels run with the zero force (`_step_gather!` with the force given), and `set_force!`
# must switch to the force path.
using LatticeBoltzmann, Test
using LatticeBoltzmann: NoForce, NodeForce, SVector

const LB_NF = LatticeBoltzmann

# A velocity that varies along every axis, so that errors in any direction show
function nf_sim(lat, dims, T, op; streaming = TwoGrid(), boundary = :periodic, force = nothing)
    D = length(dims)
    vel(I...) = ntuple(D) do d
        0.02 * sinpi(2 * (I[mod1(d + 1, D)] - 0.3d) / dims[mod1(d + 1, D)]) +
            0.01 * cospi(2 * (I[d] + 0.7) / dims[d]) * (1 + 0.1 * I[1] / dims[1])
    end
    walls = (I...) -> I[D] == 1 || I[D] == dims[D]
    kw = (; collision = op, T, streaming, velocity = vel)
    force === nothing || (kw = (; kw..., force))
    if boundary === :periodic
        return Simulation(lat, dims; kw...)
    elseif boundary === :walls
        return Simulation(lat, dims; kw..., solid = walls)
    elseif boundary === :moving
        lid = (I...) -> I[D] == dims[D] ? ntuple(d -> d == 1 ? 0.03 : 0.0, D) : nothing
        return Simulation(lat, dims; kw..., solid = walls, wall_velocity = lid)
    elseif boundary === :open
        vbc = (I...) -> walls(I...) ? nothing : I[1] == 1 ? ntuple(d -> d == 1 ? 0.02 : 0.0, D) : nothing
        ρbc = (I...) -> walls(I...) ? nothing : I[1] == dims[1] ? 1.0 : nothing
        return Simulation(lat, dims; kw..., solid = walls, velocity_bc = vbc, density_bc = ρbc)
    else # :shape, interpolated bounce-back on a sphere
        c = ntuple(d -> dims[d] / 2 + 0.1d, D)
        return Simulation(lat, dims; kw..., shape = Sphere(c, dims[D] / 4), interpolated = true)
    end
end

# Steps with the force of the simulation passed to the kernels as it is (a zero `SVector`): the force path
zero_force_step!(sim, n) = LB_NF._step_gather!(sim, LB_NF._branch_gather(sim.backend), n, sim.force)

nf_state(sim) = (Array(sim.f), density(sim), velocity(sim))

@testset "No body force (NoForce)" begin
    @testset "same as a zero force: $(nameof(typeof(lat))) $T $(nameof(typeof(op))) $(nameof(typeof(streaming))) $boundary" for
        (lat, dims) in ((D2Q9(), (41, 24)), (D3Q19(), (21, 12, 9))), T in (Float32, Float64),
        op in (BGK(ν = 0.05), TRT(ν = 0.05)), streaming in (TwoGrid(), EsotericPull()),
        boundary in (:periodic, :walls, :moving, :open, :shape)

        streaming isa EsotericPull && boundary === :shape && continue   # interpolated walls need TwoGrid
        a = nf_sim(lat, dims, T, op; streaming, boundary)
        b = nf_sim(lat, dims, T, op; streaming, boundary)
        @test iszero(a.force) && LB_NF._kernel_force(a) === NoForce{spacedim(lat),T}()
        step!(a, 20)
        zero_force_step!(b, 20)
        @test a.nsteps == b.nsteps == 20
        sa, sb = nf_state(a), nf_state(b)
        @test all(map(==, sa, sb))
        ## Bit for bit as well on these cases (only the sign of an exact zero could differ)
        @test all(map(isequal, sa, sb))
    end

    @testset "other operators and wrappers: $name" for (name, op, kw) in
        (("Regularized", Regularized(ν = 0.05), (;)), ("Cumulant", Cumulant(ν = 0.05), (;)),
         ("Smagorinsky", Smagorinsky(TRT(ν = 0.01)), (;)), ("WALE", WALE(TRT(ν = 0.01)), (;)),
         ("Brinkman", BGK(ν = 0.05), (; brinkman = (I...) -> I[1] < 6 ? 0.05 : 0.0)),
         ("sponge", TRT(ν = 0.05), (; sponge = (I...) -> I[1] > 12 ? 3 : nothing)))

        lat = op isa Cumulant ? D3Q27() : D2Q9()
        dims = lat isa D3Q27 ? (9, 8, 7) : (17, 12)
        make() = Simulation(lat, dims; collision = op, T = Float64, solid = (I...) -> I[end] == 1 || I[end] == dims[end],
                            velocity = (I...) -> ntuple(d -> d == 1 ? 0.02 * sinpi(I[end] / dims[end]) : 0.0, length(dims)),
                            kw...)
        a, b = make(), make()
        @test LB_NF._kernel_force(a) isa NoForce
        step!(a, 10)
        zero_force_step!(b, 10)
        @test all(map(==, nf_state(a), nf_state(b)))
    end

    @testset "openings and outflows" begin
        ## A channel along x with a velocity opening on a cut through the fluid and a density outlet
        nx, ny = 30, 13
        grid = Grid((nx, ny); origin = (0.0, -0.13), spacing = 0.1)
        cut = HalfSpace((0.6, 0.5), (-1.0, 0.5))
        fluid = HalfSpace((0.0, 0.0), (0.0, -1.0)) ∩ HalfSpace((0.0, 1.0), (0.0, 1.0)) ∩ cut
        solid = solid_mask(!fluid, grid)
        oncut(x) = abs(LB_NF.sdf(cut, x)) < 1e-9
        make() = Simulation(D2Q9(), (nx, ny); T = Float64, collision = TRT(ν = 0.05), shape = !fluid, grid,
                            openings = (oncut => VelocityOpening(x -> (0.03 * x[2] * (1 - x[2]), 0.0)),),
                            density_bc = (i, j) -> i == nx && !solid[i, j] ? 1.0 : nothing)
        a, b = make(), make()
        @test a.openings !== nothing && LB_NF._kernel_force(a) isa NoForce
        step!(a, 15)
        zero_force_step!(b, 15)
        @test all(map(==, nf_state(a), nf_state(b)))
        for outflow in (AveragedOutflow(), ExtrapolatedOutflow())
            mk() = Simulation(D2Q9(), (24, 12); collision = TRT(ν = 0.05), T = Float64,
                              solid = (i, j) -> j == 1 || j == 12,
                              velocity_bc = (i, j) -> i == 1 && 1 < j < 12 ? (0.02, 0.0) : nothing,
                              density_bc = (i, j) -> i == 24 && 1 < j < 12 ? 1.0 : nothing, outflow)
            a, b = mk(), mk()
            step!(a, 15)
            zero_force_step!(b, 15)
            @test all(map(==, nf_state(a), nf_state(b)))
        end
    end

    @testset "set_force! switches to the force path and back: $(nameof(typeof(streaming)))" for
        streaming in (TwoGrid(), EsotericPull())

        lat, dims, T, op = D2Q9(), (24, 14), Float64, TRT(ν = 0.05)
        F = (2e-5, -1e-6)
        a = nf_sim(lat, dims, T, op; streaming, boundary = :walls)
        b = nf_sim(lat, dims, T, op; streaming, boundary = :walls)
        c = nf_sim(lat, dims, T, op; streaming, boundary = :walls)
        step!(a, 5)
        zero_force_step!(b, 5)
        step!(c, 5)
        set_force!(a, F)
        set_force!(b, F)
        @test LB_NF._kernel_force(a) === SVector{2,T}(F)
        ## With a force, `step!` must give exactly the kernels run with that force
        step!(a, 7)
        zero_force_step!(b, 7)
        step!(c, 7)
        @test all(map(isequal, nf_state(a), nf_state(b)))
        @test !(Array(a.f) == Array(c.f))     # the force acted
        ## Back to no force: the force terms are left out again
        set_force!(a, (0.0, 0.0))
        set_force!(b, (0.0, 0.0))
        @test LB_NF._kernel_force(a) === NoForce{2,T}()
        step!(a, 6)
        zero_force_step!(b, 6)
        step!(c, 6)
        @test all(map(==, nf_state(a), nf_state(b)))
        @test a.nsteps == c.nsteps && velocity(a) != velocity(c)
    end

    @testset "a force given at construction uses the force path" begin
        F = (1e-5, 0.0)
        a = nf_sim(D2Q9(), (20, 12), Float64, BGK(ν = 0.05); boundary = :walls, force = F)
        b = nf_sim(D2Q9(), (20, 12), Float64, BGK(ν = 0.05); boundary = :walls, force = F)
        @test LB_NF._kernel_force(a) === a.force && !iszero(a.force)
        step!(a, 10)
        zero_force_step!(b, 10)
        @test all(map(isequal, nf_state(a), nf_state(b)))
    end

    @testset "a per-node force uses the force path even when it is zero" begin
        a = Simulation(D2Q9(), (10, 8); collision = BGK(ν = 0.05), T = Float64, force = (i, j) -> (0.0, 0.0))
        @test a.force isa NodeForce && LB_NF._kernel_force(a) === a.force
    end

    @testset "NoForce in the node functions" begin
        lat, T = D2Q9(), Float64
        fl = ntuple(q -> T(0.001q) - T(0.004), 9)
        z = zero(SVector{2,T})
        @test LB_NF.node_force(NoForce{2,T}(), CartesianIndex(1, 1)) === NoForce{2,T}()
        @test -NoForce{2,T}() === NoForce{2,T}()
        @test LB_NF.moments(fl, lat, NoForce{2,T}()) == LB_NF.moments(fl, lat, z)
        δρ, u = LB_NF.moments(fl, lat, z)
        for op in (LB_NF.with_precision(T, BGK(ν = 0.1)), LB_NF.with_precision(T, TRT(ν = 0.1)))
            @test LB_NF.collide(op, fl, δρ, u, lat, NoForce{2,T}()) == LB_NF.collide(op, fl, δρ, u, lat, z)
        end
    end
end
