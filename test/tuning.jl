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
