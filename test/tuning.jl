# Fine tuning of the flow kernels (issue #121, src/tuning.jl): Int32 offsets, the workgroup size and the
# branching pull change only the generated code, never the result. scripts/61_gpu_tuning.jl has the
# measurements on the GPU; test/gpu/runtests.jl repeats the bit-for-bit checks there.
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

@testset "kernel tuning" begin
    LB = LatticeBoltzmann

    @testset "settings" begin
        @test LB.kernel_tuning() == LB.KernelTuning()
        @test LB.KernelTuning().index32 == false
        @test LB.KernelTuning().workgroupsize === nothing
        @test LB.KernelTuning().gather === :auto
        @test_throws ArgumentError LB.KernelTuning(gather = :fast)
        @test_throws ArgumentError LB.KernelTuning(workgroupsize = (32, 0))
        @test_throws ArgumentError LB.KernelTuning(workgroupsize = (1, 2, 3, 4))
        @test_throws ArgumentError LB.KernelTuning(workgroupsize = 1.5)
        @test LB.KernelTuning(workgroupsize = (32, 4)).workgroupsize === (32, 4)

        old = LB.set_kernel_tuning!(; index32 = true, workgroupsize = 64)
        try
            @test old == LB.KernelTuning()
            ## settings not given keep their values
            LB.set_kernel_tuning!(; gather = :branch)
            @test LB.kernel_tuning() == LB.KernelTuning(index32 = true, workgroupsize = 64, gather = :branch)
        finally
            LB.set_kernel_tuning!(old)
        end
        @test LB.kernel_tuning() == LB.KernelTuning()

        ## `:auto` reads only the value it uses on GPUs, and selects without a branch on the CPU
        @test LB._branch_gather(LB.KernelTuning(), CPU()) == false
        @test LB._branch_gather(LB.KernelTuning(gather = :branch), CPU()) == true
        @test LB._branch_gather(LB.KernelTuning(gather = :select), CPU()) == false

        ## an `Int` is the size along the first dimension; a tuple must match the dimensions
        sim = Simulation(D3Q19(), (6, 5, 4); collision = BGK(ν = 0.1))
        @test LB._launch_workgroupsize(nothing, sim) === nothing
        @test LB._launch_workgroupsize(32, sim) === (32, 1, 1)
        @test LB._launch_workgroupsize((8, 4, 2), sim) === (8, 4, 2)
        @test_throws ArgumentError LB._launch_workgroupsize((8, 4), sim)
        ## Int32 offsets are never used on the CPU (KernelAbstractions indexes in `Int` there too)
        @test !LB._use_index32(LB.KernelTuning(index32 = true), sim)
        ## elsewhere, only if asked for and if every array fits (lazy arrays stand for the arrays of a
        ## simulation on another backend; nothing is allocated)
        small = CartesianIndices((4, 4))
        arrays(f) = (; backend = nothing, f, ftmp = small, flags = small, ρ = small, u = small, qw = small)
        @test LB._use_index32(LB.KernelTuning(index32 = true), arrays(small))
        @test !LB._use_index32(LB.KernelTuning(index32 = false), arrays(small))
        @test !LB._use_index32(LB.KernelTuning(index32 = true), arrays(CartesianIndices((2^16, 2^15))))
    end

    @testset "Index32Array" begin
        A = reshape(Float32.(1:6*5*4*3), 6, 5, 4, 3)
        B = LB.Index32Array(A)
        @test size(B) == size(A) && size(B) isa NTuple{4,Int}
        @test LB.index_size(B) === Int32.(size(A))
        @test LB.index_size(A) === size(A)
        @test all(B[I] == A[I] for I in CartesianIndices(A))
        @test parent(B) === A
        B[2, 3, 4, 1] = -1
        @test A[2, 3, 4, 1] == -1
        ## each subscript is checked, not only the linear index (B[7, 1, 1, 1] would be A[1, 2, 1, 1])
        @test_throws BoundsError B[7, 1, 1, 1]
        @test_throws BoundsError B[1, 0, 1, 1]
        @test_throws BoundsError (B[7, 1, 1, 1] = 0)
        ## the limit: the last linear index must fit in an Int32 (a lazy array, nothing is allocated)
        @test LB.fits_index32(CartesianIndices((2^16, 2^15 - 1)))
        @test !LB.fits_index32(CartesianIndices((2^16, 2^15)))
        @test !LB.fits_index32(CartesianIndices((typemax(Int32), 1)))
        @test_throws ArgumentError LB.Index32Array(CartesianIndices((2^16, 2^15)))
        ## D3Q19 at 483³ nodes fits, at 484³ it does not
        @test LB.fits_index32(CartesianIndices((483, 483, 483, 19)))
        @test !LB.fits_index32(CartesianIndices((484, 484, 484, 19)))
    end

    @testset "upstream in Int32" begin
        sz = (5, 4, 3)
        for I in CartesianIndices(sz), c in LB.velocities(D3Q27())
            @test LB.upstream(I, c, Int32.(sz)) == LB.upstream(I, c, sz)
        end
    end

    ## Every setting gives bit-for-bit the same distributions and fields as the default. The Int32 offsets
    ## are launched directly on the CPU (`step!` keeps `Int` there).
    @testset "same results: $name" for (name, make) in (
        "D2Q9 BGK TwoGrid" => () -> tuning_channel(D2Q9(), BGK(ν = 0.05), TwoGrid()),
        "D3Q19 TRT TwoGrid" => () -> tuning_channel(D3Q19(), TRT(ν = 0.05), TwoGrid()),
        "D3Q19 BGK EsotericPull" => () -> tuning_channel(D3Q19(), BGK(ν = 0.05), EsotericPull()),
        "D2Q9 TRT EsotericPull moving wall" => () -> tuning_channel(D2Q9(), TRT(ν = 0.05), EsotericPull(); moving = true),
        "D2Q9 TRT TwoGrid moving wall" => () -> tuning_channel(D2Q9(), TRT(ν = 0.05), TwoGrid(); moving = true),
        "D2Q9 TRT open" => () -> tuning_open(D2Q9(); shape = false),
        "D2Q9 TRT open + interpolated" => () -> tuning_open(D2Q9()),
        "D2Q9 TRT open + openings" => () -> tuning_open(D2Q9(); openings = ((x -> x[1] < 9.3) => VelocityOpening((-0.01, 0.0)),)))
        ## `isequal` tells +0.0 from -0.0, unlike `==`
        state(sim) = (Array(sim.f), density(sim), velocity(sim))
        ref = state(step!(make(), 30))
        for (index32, branch, wg) in ((false, true, nothing), (true, false, nothing), (true, true, nothing),
                                      (false, false, (4, 2)), (true, true, (8, 1)))
            sim = make()
            wgD = wg === nothing ? nothing : ntuple(d -> d <= 2 ? wg[d] : 1, ndims(sim.flags))
            for _ in 1:30
                LB._step_tuned!(sim, Val(index32), branch, wgD, 1)
            end
            @test isequal(state(sim), ref)
        end
        ## through `step!` and the settings
        old = LB.set_kernel_tuning!(; gather = :branch, workgroupsize = 8)
        try
            @test isequal(state(step!(make(), 30)), ref)
        finally
            LB.set_kernel_tuning!(old)
        end
    end
end
