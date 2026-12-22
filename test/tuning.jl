# The two forms of the wall pull (issue #121): reading the bounce-back value only when it is used (a branch,
# the form `step!` uses on GPUs) and reading both candidates and selecting without a branch (the CPU form)
# give bit-for-bit the same result. scripts/61_gpu_tuning.jl has the measurements on the GPU;
# test/gpu/runtests.jl repeats the check there.
using LatticeBoltzmann, Test

# A channel between walls driven by a force, optionally with a moving top wall, starting from a shear wave
function tuning_channel(lat, op, streaming; moving = false)
    D = spacedim(lat)
    dims = ntuple(d -> d == D ? 10 : (d == 1 ? 12 : 6), D)
    lid(I...) = I[D] == dims[D] ? ntuple(d -> d == 1 ? 0.05 : 0.0, D) : nothing
    return Simulation(lat, dims; T = Float32, collision = op, streaming, force = ntuple(d -> d == 1 ? 1e-5 : 0, D),
                      solid = (I...) -> I[D] == 1 || I[D] == dims[D], wall_velocity = moving ? lid : nothing,
                      velocity = (I...) -> ntuple(d -> d == 1 ? 0.01 * sinpi(2 * I[D] / dims[D]) : 0.0, D))
end

# An open channel (velocity inlet, density outlet), with a disk (interpolated bounce-back) unless `shape = false`
function tuning_open(lat; shape = true, openings = nothing)
    D = spacedim(lat)
    nx, n = 24, 12
    dims = ntuple(d -> d == 1 ? nx : d == D ? n : 6, D)
    wall(I...) = I[D] == 1 || I[D] == n
    y(I) = (I[D] - 1.5) / (n - 2)
    inflow(I...) = ntuple(d -> d == 1 ? 0.08 * y(I) * (1 - y(I)) : 0.0, D)
    return Simulation(lat, dims; T = Float32, collision = TRT(ν = 0.05), solid = wall,
                      shape = shape ? Sphere(ntuple(d -> d == 1 ? 9.3 : d == D ? n / 2 + 0.2 : 3.2, D), 2.4) : nothing,
                      velocity_bc = (I...) -> I[1] == 1 && !wall(I...) ? inflow(I...) : nothing,
                      density_bc = (I...) -> I[1] == nx && !wall(I...) ? 1.0 : nothing, openings)
end

@testset "gather forms" begin
    LB = LatticeBoltzmann

    ## the form is chosen by the type of the backend
    @test LB._branch_gather(CPU()) === Val(false)

    @testset "same results: $name" for (name, make) in (
        "D2Q9 BGK TwoGrid" => () -> tuning_channel(D2Q9(), BGK(ν = 0.05), TwoGrid()),
        "D3Q19 TRT TwoGrid" => () -> tuning_channel(D3Q19(), TRT(ν = 0.05), TwoGrid()),
        "D3Q27 Cumulant TwoGrid" => () -> tuning_channel(D3Q27(), Cumulant(ν = 0.05), TwoGrid()),
        "D3Q19 BGK EsotericPull" => () -> tuning_channel(D3Q19(), BGK(ν = 0.05), EsotericPull()),
        "D2Q9 TRT EsotericPull moving wall" => () -> tuning_channel(D2Q9(), TRT(ν = 0.05), EsotericPull(); moving = true),
        "D2Q9 TRT TwoGrid moving wall" => () -> tuning_channel(D2Q9(), TRT(ν = 0.05), TwoGrid(); moving = true),
        "D3Q19 BGK TwoGrid moving wall" => () -> tuning_channel(D3Q19(), BGK(ν = 0.05), TwoGrid(); moving = true),
        "D2Q9 TRT open" => () -> tuning_open(D2Q9(); shape = false),
        "D2Q9 TRT open + interpolated" => () -> tuning_open(D2Q9()),
        "D2Q9 TRT open + openings" => () -> tuning_open(D2Q9(); openings = ((x -> x[1] < 9.3) => VelocityOpening((-0.01, 0.0)),)))
        ## `isequal` tells +0.0 from -0.0, unlike `==`
        state(sim) = (Array(sim.f), density(sim), velocity(sim))
        ref = state(step!(make(), 30))
        sim = make()
        for _ in 1:30
            LB._step_gather!(sim, Val(true), 1)
        end
        @test sim.nsteps == 30
        @test isequal(state(sim), ref)
        ## the select form directly gives the result of `step!` on the CPU too
        @test isequal(state(LB._step_gather!(make(), Val(false), 30)), ref)
    end
end

# The step in two passes on the CPU (`_step_two_passes!`): the branch-free kernel on all nodes, then the general
# kernel on the open-boundary nodes and the nodes next to moving or interpolated walls. It gives the results of
# the general kernel on all nodes bit for bit. scripts/70_cpu_two_pass.jl has the measurements.
@testset "two passes" begin
    LB = LatticeBoltzmann
    state(sim) = (Array(sim.f), density(sim), velocity(sim))

    ## A channel with whatever `kwargs` add. The cylinder is off the lattice, so all wall distances occur
    function twopass_channel(lat, op, T; open = true, disk = false, lid = false, n = 14, nx = 26, kwargs...)
        D = spacedim(lat)
        dims = ntuple(d -> d == 1 ? nx : d == D ? n : 8, D)
        wall(I...) = I[D] == 1 || I[D] == n
        ex(v) = ntuple(d -> d == 1 ? v : 0.0, D)
        profile(I...) = ex(0.2 * (I[D] - 1.5) * (n - 0.5 - I[D]) / (n - 2)^2)
        bcs = open ? (; velocity_bc = (I...) -> I[1] == 1 && !wall(I...) ? profile(I...) : nothing,
                      density_bc = (I...) -> I[1] == nx && !wall(I...) ? 1.0 : nothing) : (;)
        body = disk ? (; shape = Sphere(ntuple(d -> d == 1 ? 9.3 : d == D ? n / 2 + 0.2 : 4.2, D), 2.4)) : (;)
        top = lid ? (; wall_velocity = (I...) -> I[D] == n ? ex(0.05) : nothing) : (;)
        return Simulation(lat, dims; T, collision = op, solid = wall, velocity = profile, bcs..., body..., top..., kwargs...)
    end

    opening = ((x -> x[1] < 9.3) => VelocityOpening((-0.01, 0.0)),)
    @testset "same results: $name $T" for T in (Float32, Float64), (name, make) in (
        "D2Q9 TRT open" => T -> twopass_channel(D2Q9(), TRT(ν = 0.05), T),
        "D2Q9 BGK interpolated" => T -> twopass_channel(D2Q9(), BGK(ν = 0.05), T; open = false, disk = true, force = (1e-5, 0)),
        "D2Q9 Cumulant open + interpolated" => T -> twopass_channel(D2Q9(), Cumulant(ν = 0.05), T; disk = true),
        "D2Q9 TRT openings" => T -> twopass_channel(D2Q9(), TRT(ν = 0.05), T; disk = true, openings = opening),
        "D2Q9 TRT moving wall" => T -> twopass_channel(D2Q9(), TRT(ν = 0.05), T; open = false, lid = true),
        "D2Q9 TRT extrapolated outflow" => T -> twopass_channel(D2Q9(), TRT(ν = 0.05), T; outflow = ExtrapolatedOutflow()),
        "D2Q9 TRT sponge" => T -> twopass_channel(D2Q9(), TRT(ν = 0.05), T; sponge = (i, j) -> 1 + i / 26),
        "D2Q9 TRT brinkman" => T -> twopass_channel(D2Q9(), TRT(ν = 0.05), T; brinkman = (i, j) -> 10 < i < 15 ? 0.1 : 0.0),
        "D3Q19 TRT open + interpolated" => T -> twopass_channel(D3Q19(), TRT(ν = 0.05), T; disk = true),
        "D3Q19 Smagorinsky open" => T -> twopass_channel(D3Q19(), Smagorinsky(TRT(ν = 0.05)), T),
        "D3Q19 WALE moving wall" => T -> twopass_channel(D3Q19(), WALE(TRT(ν = 0.05)), T; open = false, lid = true),
        "D3Q27 Cumulant open + interpolated" => T -> twopass_channel(D3Q27(), Cumulant(ν = 0.05), T; disk = true))
        a, b = make(T), make(T)
        @test LB._second_pass_length(b) > 0
        LB._step_one_pass!(a, Val(false), 30)
        LB._step_two_passes!(b, 30)
        @test a.nsteps == b.nsteps == 30
        @test isequal(state(a), state(b))
        @test all(isfinite, a.f)
    end

    @testset "16-bit storage" begin
        make() = twopass_channel(D2Q9(), TRT(ν = 0.05), Float32; disk = true, storage = FP16C)
        a, b = make(), make()
        LB._step_one_pass!(a, Val(false), 30)
        LB._step_two_passes!(b, 30)
        @test isequal((density(a), velocity(a)), (density(b), velocity(b)))
    end

    @testset "when it is used" begin
        op = TRT(ν = 0.05)
        large(; kwargs...) = twopass_channel(D2Q9(), op, Float64; n = 66, nx = 130, kwargs...)
        @test LB._use_two_passes(large())
        @test LB._use_two_passes(large(open = false, disk = true))
        ## not on small grids, without such nodes, with in-place streaming, or in a mostly solid domain
        @test !LB._use_two_passes(twopass_channel(D2Q9(), op, Float64))
        @test !LB._use_two_passes(large(open = false))
        @test !LB._use_two_passes(large(streaming = EsotericPull()))
        @test !LB._use_two_passes(Simulation(D2Q9(), (130, 66); collision = op, T = Float64, solid = (i, j) -> j == 1 || j > 30,
                                             wall_velocity = (i, j) -> j == 1 ? (0.05, 0.0) : nothing))
        ## a wall set in motion after construction
        sim = large(open = false)
        set_wall_velocity!(sim, (i, j) -> j == 66 ? (0.05, 0.0) : nothing)
        @test LB._use_two_passes(sim)
        ref = large(open = false, lid = true)
        @test isequal(state(step!(sim, 20)), state(LB._step_one_pass!(ref, Val(false), 20)))
        ## the second pass covers the open nodes and, only where needed, the nodes next to walls
        s = large()
        @test LB._second_pass_length(s) == s.nopen == 2 * 64
        @test length(s.boundary_nodes) > s.nopen && allunique(s.boundary_nodes)
    end
end
