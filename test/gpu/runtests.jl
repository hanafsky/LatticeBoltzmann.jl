# Tests of the GPU backends. Run by hand on a machine with a GPU (they do not run on CI).
#
# Physical correctness is checked by the main tests (test/runtests.jl, CPU) against analytical solutions.
# Here the same simulations run on the GPU and must agree with the CPU Float32 results.
#
# The backend is chosen with the environment variable `LBM_TEST_BACKEND` (`Metal` or `CUDA`). The default is
# Metal on macOS and CUDA elsewhere. Include this file from an environment that has that package and
# LatticeBoltzmann.

using LatticeBoltzmann
using Test

const BACKEND_NAME = get(ENV, "LBM_TEST_BACKEND", Sys.isapple() ? "Metal" : "CUDA")
@eval using $(Symbol(BACKEND_NAME))
const GPU = getfield(@__MODULE__, Symbol(BACKEND_NAME, "Backend"))()

# The order of operations is the same on CPU and GPU, but fused multiply-add (FMA) cannot be made to match,
# so agreement is checked to rounding error, as a difference relative to a typical velocity.
const RTOL = 1.0f-5
# For phase field the direction of the normal ∇φ/|∇φ| is sensitive to rounding error (far from the interface
# the gradient itself is of the size of rounding error), so CPU and GPU differ more than for
# advection-diffusion.
const PHASE_TOL = 1.0f-4

function both(lattice, dims; nsteps, kwargs...)
    run(backend) = step!(Simulation(lattice, dims; T = Float32, backend, kwargs...), nsteps)
    return run(CPU()), run(GPU)
end

# The errors of CPU and GPU Float32 relative to CPU Float64. In simulations with a relaxation time close to
# 1/2, among others, the rounding error of CPU Float32 itself can reach `RTOL`, and the CPU-GPU difference is
# about the sum of the two errors (measured on CUDA in issue #23). There, instead of comparing the difference
# directly, check that the GPU error is within `FLOAT32_FACTOR` times the CPU Float32 error (with a floor
# of `FLOAT32_FLOOR`).
const FLOAT32_FACTOR = 3
const FLOAT32_FLOOR = 1.0e-6

function float64_reference(lattice, dims; nsteps, kwargs...)
    run(backend, T) = step!(Simulation(lattice, dims; T, backend, kwargs...), nsteps)
    ref, cpu, gpu = run(CPU(), Float64), run(CPU(), Float32), run(GPU, Float32)
    uref, ρref = velocity(ref), density(ref)
    scale = maximum(abs, uref)
    err(sim) = (maximum(abs, velocity(sim) .- uref) / scale, maximum(abs, density(sim) .- ρref))
    return cpu, gpu, err(cpu), err(gpu)
end

within_float32(gpu_error, cpu_error) = gpu_error <= max(FLOAT32_FACTOR * cpu_error, FLOAT32_FLOOR)

# The same comparison for `TwoPhase` (not a `Simulation`). `make(backend, T)` builds the problem. Returns the
# Float32 runs and their errors against CPU Float64: velocity and pressure relative to their maxima, φ absolute.
function twophase_float64_reference(make; nsteps)
    run(backend, T) = (tp = make(backend, T); step!(tp, nsteps); tp)
    ref, cpu, gpu = run(CPU(), Float64), run(CPU(), Float32), run(GPU, Float32)
    uref, pref, φref = velocity(ref), pressure(ref), scalar(ref)
    uscale, pscale = maximum(abs, uref), maximum(abs, pref)
    err(tp) = (u = maximum(abs, velocity(tp) .- uref) / uscale, p = maximum(abs, pressure(tp) .- pref) / pscale,
               φ = maximum(abs, scalar(tp) .- φref))
    return cpu, gpu, err(cpu), err(gpu)
end

function compare(cpu, gpu)
    uc, ug = velocity(cpu), velocity(gpu)
    ρc, ρg = density(cpu), density(gpu)
    scale = maximum(abs, uc)
    return maximum(abs, uc .- ug) / scale, maximum(abs, ρc .- ρg)
end

include(joinpath(@__DIR__, "..", "qa", "kernel_calls.jl"))

# A Poisson solver of the interface (`AbstractPoissonSolver`, #150) that forwards to a `PoissonSolver` and
# records the types of the arrays `NernstPlanckPoisson` passes to it
mutable struct ForwardingPoisson{D,T,S<:PoissonSolver{D,T}} <: AbstractPoissonSolver{D,T}
    const inner::S
    argtypes::Vector{Type}
end
ForwardingPoisson(inner::PoissonSolver{D,T}) where {D,T} = ForwardingPoisson{D,T,typeof(inner)}(inner, Type[])
Base.size(s::ForwardingPoisson) = size(s.inner)
LatticeBoltzmann.issolid(s::ForwardingPoisson) = issolid(s.inner)
function LatticeBoltzmann.solve_poisson!(s::ForwardingPoisson, ψ, f; kwargs...)
    push!(s.argtypes, typeof(ψ), typeof(f))
    return solve_poisson!(s.inner, ψ, f; kwargs...)
end
function LatticeBoltzmann.electric_field!(E, s::ForwardingPoisson, ψ)
    push!(s.argtypes, typeof(E))
    return electric_field!(E, s.inner, ψ)
end
gpucompiler(::Val{:Metal}) = Metal.GPUCompiler
gpucompiler(::Val{:CUDA}) = isdefined(CUDA, :CUDACore) ? CUDA.CUDACore.GPUCompiler : CUDA.GPUCompiler

# The conversions of the 16-bit storage formats alone, on the device (issue #120)
const KA = LatticeBoltzmann.KernelAbstractions
KA.@kernel function decode_kernel!(y, r, ::Type{S}) where {S}
    i = KA.@index(Global)
    @inbounds y[i] = LatticeBoltzmann.decode_storage(S, r[i])
end
KA.@kernel function encode_kernel!(r, x, ::Type{S}) where {S}
    i = KA.@index(Global)
    @inbounds r[i] = LatticeBoltzmann.encode_storage(S, x[i])
end
function on_device(kernel!, out::Type, input, S)
    din = KA.allocate(GPU, eltype(input), length(input))
    copyto!(din, input)
    dout = KA.allocate(GPU, out, length(input))
    kernel!(GPU)(dout, din, S; ndrange = length(input))
    KA.synchronize(GPU)
    return Array(dout)
end

@testset "$BACKEND_NAME" begin
    @testset "result arrays come back to the host" begin
        sim = Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.1), backend = GPU)
        @test eltype(sim) == Float32
        @test !(sim.f isa Array)
        @test velocity(step!(sim, 2)) isa Array{Float32,3}
        @test density(sim) isa Array{Float32,2}
        @test issolid(sim) isa AbstractArray{Bool,2}
    end

    @testset "channel $(nameof(typeof(lat))) $(nameof(typeof(op))) U = $U $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q19(), D3Q27()), op in (BGK(τ = 0.9), TRT(τ = 0.8)), U in (0.0, 0.05),
        streaming in (TwoGrid(), EsotericPull())

        ## driven by a body force, with the top wall moving at velocity U. U = 0 goes through the
        ## stationary-wall kernel
        D, n = spacedim(lat), 18
        dims = (ntuple(_ -> 4, D - 1)..., n)
        cpu, gpu = both(lat, dims; nsteps = 2000, collision = op, streaming,
                        force = ntuple(d -> d == 1 ? 1e-5 : 0, D),
                        solid = (I...) -> I[end] == 1 || I[end] == n,
                        wall_velocity = (I...) -> ntuple(d -> d == 1 && I[end] == n ? U : 0.0, D))
        @test cpu.moving_walls == gpu.moving_walls == (U != 0)
        ## EsotericPull has a different layout after even and odd steps, so take the macroscopic fields
        ## after both
        for _ in 1:2
            du, dρ = compare(cpu, gpu)
            @test du < RTOL
            @test dρ < RTOL
            step!(cpu)
            step!(gpu)
        end
    end

    @testset "porosity $(nameof(typeof(lat))) $(nameof(typeof(streaming)))" for lat in (D2Q9(), D3Q19()),
        streaming in (TwoGrid(), EsotericPull())

        ## part of the channel is porous and the flow is driven by a body force (forward only; the adjoint
        ## is CPU only)
        D = spacedim(lat)
        dims = ntuple(d -> d == 1 ? 24 : 12, D)
        kw = (; nsteps = 801, collision = TRT(ν = 0.1), streaming, force = ntuple(d -> d == 1 ? 1e-5 : 0, D),
              solid = (I...) -> I[end] == 1 || I[end] == 12,
              brinkman = (I...) -> 8 <= I[1] <= 14 ? 0.5f0 * (1 + sinpi(I[end] / 6)) / 2 : 0.0f0)
        cpu, gpu = both(lat, dims; kw...)
        @test gpu.collision isa Brinkman && !(gpu.collision.α isa Array)
        du, dρ = compare(cpu, gpu)
        @test du < RTOL
        @test dρ < RTOL
        ## reading and setting the inverse permeability
        @test inverse_permeability(gpu) == inverse_permeability(cpu)
        set_inverse_permeability!(gpu, 0.1)
        set_inverse_permeability!(cpu, 0.1)
        step!(cpu, 100)
        step!(gpu, 100)
        du, dρ = compare(cpu, gpu)
        @test du < RTOL
        @test dρ < RTOL
    end

    @testset "per-node force $(nameof(typeof(lat))) $(nameof(typeof(streaming)))" for lat in (D2Q9(), D3Q19()),
        streaming in (TwoGrid(), EsotericPull())

        ## A force that varies across the channel and along it, then replaced with set_force!
        D, n = spacedim(lat), 14
        dims = (16, ntuple(_ -> 4, D - 2)..., n)
        Ffun = (I...) -> ntuple(d -> d == 1 ? 1.0f-5 * (1 + sinpi(I[1] / 8)) : d == D ? 2.0f-6 * cospi(I[end] / 7) : 0.0f0, D)
        F2 =[d == 1 ? -5.0f-6 * cospi(Tuple(J)[D] / 7) : 0.0f0 for J in CartesianIndices(dims), d in 1:D]
        kw = (; nsteps = 600, collision = TRT(ν = 0.1), streaming, force = Ffun,
              solid = (I...) -> I[end] == 1 || I[end] == n)
        cpu, gpu = both(lat, dims; kw...)
        @test gpu.force isa LatticeBoltzmann.NodeForce && !(gpu.force.F isa Array)
        du, dρ = compare(cpu, gpu)
        @test du < RTOL
        @test dρ < RTOL
        ## Host array (transferred) on the CPU run, device array (copied on the device) on the GPU run
        u0 = velocity(gpu)
        set_force!(cpu, F2)
        Fdev = similar(gpu.u)
        copyto!(Fdev, F2)
        Fdev0 = copy(Fdev)
        set_force!(gpu, Fdev)
        @test velocity(gpu) == u0
        for _ in 1:2
            step!(cpu, 151)
            step!(gpu, 151)
            du, dρ = compare(cpu, gpu)
            @test du < RTOL
            @test dρ < RTOL
        end
        ## A force updated on the device every step, without reading anything back in between
        for n in 1:60
            s = Float32(cospi(n / 30))
            Fdev .= s .* Fdev0
            set_force!(gpu, Fdev)
            step!(gpu)
            set_force!(cpu, s .* F2)
            step!(cpu)
        end
        du, dρ = compare(cpu, gpu)
        @test du < RTOL
        @test dρ < RTOL
        ## A uniform force as an array matches the uniform force on the GPU too
        uni = ntuple(d -> d == 1 ? 1.0f-5 : 0.0f0, D)
        Fu = similar(gpu.u)
        copyto!(Fu, [uni[d] for _ in CartesianIndices(dims), d in 1:D])
        ref = step!(Simulation(lat, dims; T = Float32, backend = GPU, collision = TRT(ν = 0.1), streaming,
                               force = uni, solid = (I...) -> I[end] == 1 || I[end] == n), 50)
        arr = step!(Simulation(lat, dims; T = Float32, backend = GPU, collision = TRT(ν = 0.1), streaming,
                               force = Array(Fu), solid = (I...) -> I[end] == 1 || I[end] == n), 50)
        @test velocity(arr) == velocity(ref)
    end

    @testset "Taylor-Green $(nameof(typeof(op)))" for op in (BGK(ν = 0.05), TRT(ν = 0.05))
        ## a periodic domain without walls, starting from a non-uniform initial field
        N, u0 = 64, 0.02
        k = 2π / N
        cpu, gpu = both(D2Q9(), (N, N); nsteps = 1000, collision = op,
                        density = (i, j) -> 1 - 3 * u0^2 / 4 * (cos(2k * (i - 1)) + cos(2k * (j - 1))),
                        velocity = (i, j) -> (-u0 * cos(k * (i - 1)) * sin(k * (j - 1)),
                                              u0 * sin(k * (i - 1)) * cos(k * (j - 1))))
        du, dρ = compare(cpu, gpu)
        @test du < RTOL
        @test dρ < RTOL
    end

    @testset "Regularized family $(nameof(typeof(lat))) $(nameof(typeof(op))) $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q19(), D3Q27()), op in (Regularized(τ = 0.7), RecursiveRegularized(τ = 0.7)),
        streaming in (TwoGrid(), EsotericPull())

        ## flow driven by a body force through a periodic domain with an obstacle. Starts from a non-uniform
        ## initial field, so that the higher-order terms are non-zero too
        D = spacedim(lat)
        dims = ntuple(d -> d == 1 ? 32 : 24, D)
        cpu, gpu = both(lat, dims; nsteps = 501, collision = op, streaming,
                        force = ntuple(d -> d == 1 ? 1e-5 : 0, D),
                        solid = (I...) -> sum(abs2, I .- 10.5) < 4.2^2,
                        velocity = (I...) -> ntuple(d -> 0.03f0 * sinpi((I[1] + 3d) / 16), D))
        du, dρ = compare(cpu, gpu)
        @test du < RTOL
        @test dρ < RTOL
    end

    @testset "Regularized family: open boundaries and interpolated bounce-back $(nameof(typeof(op)))" for
        op in (Regularized(ν = 0.05), RecursiveRegularized(ν = 0.05))

        ## a channel with velocity inflow and density outflow, and a cylinder at a position off the lattice
        nx, ny = 48, 22
        wall(i, j) = j == 1 || j == ny
        y(j) = (j - 1.5f0) / (ny - 2)
        cpu, gpu = both(D2Q9(), (nx, ny); nsteps = 501, collision = op, solid = wall,
                        shape = Sphere((16.3, 11.2), 3.4),
                        velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.12f0 * y(j) * (1 - y(j)), 0.0f0) : nothing,
                        density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0f0 : nothing)
        @test gpu.open_boundaries && !isempty(gpu.qw)
        du, dρ = compare(cpu, gpu)
        @test du < RTOL
        @test dρ < RTOL
    end

    @testset "central-moment and cumulant $(nameof(typeof(lat))) $(nameof(typeof(op))) $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q27()),
        op in (CentralMoment(τ = 0.7), Cumulant(τ = 0.7), Cumulant(τ = 0.7, ωb = 1.2, ωh = 0.9)),
        streaming in (TwoGrid(), EsotericPull())

        ## same layout as the Regularized family. D3Q27 cumulant has the largest node-update kernel
        D = spacedim(lat)
        dims = ntuple(d -> d == 1 ? 32 : 24, D)
        cpu, gpu = both(lat, dims; nsteps = 501, collision = op, streaming,
                        force = ntuple(d -> d == 1 ? 1e-5 : 0, D),
                        solid = (I...) -> sum(abs2, I .- 10.5) < 4.2^2,
                        velocity = (I...) -> ntuple(d -> 0.03f0 * sinpi((I[1] + 3d) / 16), D))
        du, dρ = compare(cpu, gpu)
        @test du < RTOL
        @test dρ < RTOL
    end

    @testset "central-moment and cumulant: open boundaries and interpolated bounce-back $(nameof(typeof(op)))" for
        op in (CentralMoment(ν = 0.05), Cumulant(ν = 0.05))

        nx, ny = 48, 22
        wall(i, j) = j == 1 || j == ny
        y(j) = (j - 1.5f0) / (ny - 2)
        cpu, gpu = both(D2Q9(), (nx, ny); nsteps = 501, collision = op, solid = wall,
                        shape = Sphere((16.3, 11.2), 3.4),
                        velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.12f0 * y(j) * (1 - y(j)), 0.0f0) : nothing,
                        density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0f0 : nothing)
        @test gpu.open_boundaries && !isempty(gpu.qw)
        du, dρ = compare(cpu, gpu)
        @test du < RTOL
        @test dρ < RTOL
    end

    @testset "central-moment and cumulant: 3D open boundaries $(nameof(typeof(op)))" for
        op in (CentralMoment(τ = 0.8), Cumulant(τ = 0.8))

        nx, n = 24, 12
        dims = (nx, 4, n)
        wall(I...) = I[3] == 1 || I[3] == n
        y(I) = (I[3] - 1.5f0) / (n - 2)
        cpu, gpu = both(D3Q27(), dims; nsteps = 501, collision = op, solid = wall,
                        velocity_bc = (I...) -> I[1] == 1 && !wall(I...) ?
                                      (0.08f0 * y(I) * (1 - y(I)), 0.0f0, 0.0f0) : nothing,
                        density_bc = (I...) -> I[1] == nx && !wall(I...) ? 1.0f0 : nothing)
        @test cpu.open_boundaries && gpu.open_boundaries
        du, dρ = compare(cpu, gpu)
        @test du < RTOL
        @test dρ < RTOL
    end

    @testset "grid refinement $(nameof(typeof(lat)))" for lat in (D2Q9(), D3Q19())
        D = spacedim(lat); dims = (48, 32, 32)[1:D]; U = 0.05
        function run(backend)
            sim = RefinedSimulation(lat, dims; T = Float32, backend, collision = RecursiveRegularized(ν = 0.02), grid = Grid(dims),
                                    refine = (ntuple(_ -> 8:25, D), ntuple(_ -> 11:22, D)), shape = Sphere(ntuple(_ -> 16.2, D), 3.0),
                                    velocity = (I...) -> ntuple(d -> d == 1 ? U : 0.0, D),
                                    velocity_bc = (I...) -> I[1] == 1 ? ntuple(d -> d == 1 ? U : 0.0, D) : nothing,
                                    density_bc = (I...) -> I[1] == dims[1] ? 1.0 : nothing)
            return step!(sim, 100)
        end
        cpu, gpu = run(CPU()), run(GPU)
        for l in 0:2
            use = active_nodes(cpu, l)
            d = abs.(velocity(cpu, l) .- velocity(gpu, l))
            @test maximum(maximum(selectdim(d, D + 1, a)[use]) for a in 1:D) < RTOL
        end
        @test isapprox(wall_force(cpu, (I...) -> true)[1], wall_force(gpu, (I...) -> true)[1]; rtol = 1e-3)
    end

    @testset "3D flow around an obstacle" begin
        ## a wall not aligned with the lattice (a sphere) combined with periodic boundaries
        dims = (32, 24, 24)
        sphere = (i, j, k) -> (i - 10)^2 + (j - 12.5)^2 + (k - 12.5)^2 < 5^2
        cpu, gpu = both(D3Q19(), dims; nsteps = 500, collision = TRT(ν = 0.05), streaming = EsotericPull(),
                        force = (1e-5, 0, 0), solid = sphere)
        du, dρ = compare(cpu, gpu)
        @test du < RTOL
        @test dρ < RTOL
        @test issolid(gpu) == issolid(cpu)
    end

    @testset "open boundaries $(nameof(typeof(lat))) $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q19(), D3Q27()), streaming in (TwoGrid(), EsotericPull())

        ## a channel with velocity inflow and density outflow
        D = spacedim(lat)
        nx, n = 24, 12
        dims = ntuple(d -> d == 1 ? nx : d == D ? n : 4, D)
        wall(I...) = I[D] == 1 || I[D] == n
        y(I) = (I[D] - 1.5f0) / (n - 2)
        cpu, gpu = both(lat, dims; nsteps = 501, collision = TRT(τ = 0.8), streaming, solid = wall,
                        velocity_bc = (I...) -> I[1] == 1 && !wall(I...) ?
                                      ntuple(d -> d == 1 ? 0.08f0 * y(I) * (1 - y(I)) : 0.0f0, D) : nothing,
                        density_bc = (I...) -> I[1] == nx && !wall(I...) ? 1.0f0 : nothing)
        @test cpu.open_boundaries && gpu.open_boundaries
        du, dρ = compare(cpu, gpu)
        @test du < RTOL
        @test dρ < RTOL
    end

    @testset "open boundaries with a per-node force $(nameof(typeof(outflow))) $(nameof(typeof(streaming))) shape = $curved" for
        (outflow, streaming, curved) in ((RegularizedOutflow(), TwoGrid(), false), (RegularizedOutflow(), EsotericPull(), false),
                                         (AveragedOutflow(), TwoGrid(), false), (ExtrapolatedOutflow(), TwoGrid(), true),
                                         (AbsorbingOutflow(), TwoGrid(), false), (AbsorbingOutflow(), TwoGrid(), true))

        nx, n = 24, 12
        wall(i, j) = j == 1 || j == n
        y(j) = (j - 1.5f0) / (n - 2)
        F(i, j) = (1.0f-5 * sin(0.7f0 * i + j), 2.0f-5 * cos(0.4f0 * i))
        kw = curved ? (; shape = Sphere((9.3, 6.4), 2.2)) : (;)
        cpu, gpu = both(D2Q9(), (nx, n); nsteps = 101, collision = TRT(τ = 0.8), streaming, outflow, solid = wall, force = F,
                        velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.08f0 * y(j) * (1 - y(j)), 0.0f0) : nothing,
                        density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0f0 : nothing, kw...)
        ## a force that changes between the steps (the outflow treatments read the force of the last step)
        for k in 1:10, sim in (cpu, gpu)
            step!(set_force!(sim, (i, j) -> F(i + k, j)), 3)
        end
        du, dρ = compare(cpu, gpu)
        @test du < RTOL
        @test dρ < RTOL
    end

    @testset "sponge layer $(nameof(typeof(lat))) $(nameof(typeof(op))) $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q19()), op in (BGK(ν = 0.004), TRT(ν = 0.004, Λ = 1 / 100), Regularized(ν = 0.004)),
        streaming in (TwoGrid(), EsotericPull())

        ## an open-boundary channel with a relaxation time close to 1/2. The viscosity is raised before the
        ## outflow (the array of factors is on the GPU)
        D = spacedim(lat)
        nx, n = 48, 22
        dims = ntuple(d -> d == 1 ? nx : d == D ? n : 4, D)
        wall(I...) = I[D] == 1 || I[D] == n
        y(I) = (I[D] - 1.5f0) / (n - 2)
        profile(I...) = ntuple(d -> d == 1 ? 0.24f0 * y(I) * (1 - y(I)) : 0.0f0, D)
        kw = (; collision = op, streaming, solid = wall, sponge = sponge_layer(nx, 12, 5), velocity = profile,
              velocity_bc = (I...) -> I[1] == 1 && !wall(I...) ? profile(I...) : nothing,
              density_bc = (I...) -> I[1] == nx && !wall(I...) ? 1.0f0 : nothing)
        ## the first few steps come before rounding error grows, so compare CPU and GPU Float32 directly
        ## (reading a neighbour node at the wrong time, or a race, shows up here as a large difference)
        early = compare(both(lat, dims; nsteps = 20, kw...)...)
        @test early[1] < RTOL
        @test early[2] < RTOL
        if lat isa D3Q19 && !(op isa Regularized)
            ## for D3Q19 BGK and TRT, τ ≈ 0.512, so CPU Float32 itself is off from Float64 by about `RTOL`,
            ## and after 1501 steps the CPU-GPU difference exceeds `RTOL`. Measured on an RTX A2000 (CUDA)
            ## (issue #23): for BGK, CPU32 error 1.06e-5, CUDA32 error 1.25e-5, difference between them
            ## 1.87e-5 (TRT: 4.95e-6, 8.01e-6, 1.11e-5). Here compare against Float64, and also put a fixed
            ## upper bound on the GPU error. The inputs keep their Float32 values, so the reference solves
            ## the same discrete problem.
            cpu, gpu, (ucpu, ρcpu), (ugpu, ρgpu) = float64_reference(lat, dims; nsteps = 1501, kw...)
            @test ucpu < 5.0e-5 && ρcpu < 5.0e-5
            @test within_float32(ugpu, ucpu) && ugpu < 5.0e-5
            @test within_float32(ρgpu, ρcpu) && ρgpu < 5.0e-5
        else
            cpu, gpu = both(lat, dims; nsteps = 1501, kw...)
            du, dρ = compare(cpu, gpu)
            @test du < RTOL
            @test dρ < RTOL
        end
        @test cpu.collision isa LatticeBoltzmann.LocalViscosity
        @test !(gpu.collision.scale isa Array)
        @test all(isfinite, velocity(gpu))
    end

    @testset "turbulence model $(Model) $(nameof(typeof(lat))) $(nameof(typeof(op))) $(nameof(typeof(streaming)))" for
        Model in (Smagorinsky, WALE),
        (lat, op) in ((D2Q9(), BGK(ν = 0.002)), (D2Q9(), Cumulant(ν = 0.002)), (D3Q19(), TRT(ν = 0.002)),
                      (D3Q19(), RecursiveRegularized(ν = 0.002)), (D3Q27(), CentralMoment(ν = 0.002))),
        streaming in (TwoGrid(), EsotericPull())

        ## a vortex in a domain with a wall and a body force, under conditions where the eddy viscosity
        ## matters (C is set large)
        D, N = spacedim(lat), 16
        dims = ntuple(_ -> N, D)
        k = 2.0f0 * Float32(π) / N
        vel(I...) = ntuple(d -> d == 1 ? 0.05f0 * sin(k * I[1]) * cos(k * I[2]) :
                                d == 2 ? -0.05f0 * cos(k * I[1]) * sin(k * I[2]) : 0.0f0, D)
        cpu, gpu = both(lat, dims; nsteps = 101, collision = Model(op; C = 0.4), streaming, velocity = vel,
                        solid = (I...) -> I[end] == 1, force = ntuple(d -> d == 1 ? 1e-5 : 0, D))
        ## the velocity array held by WALE is on the GPU (it is the simulation's own array)
        Model === WALE && @test gpu.collision.u === gpu.u && !(gpu.collision.u isa Array)
        for _ in 1:2
            du, dρ = compare(cpu, gpu)
            @test du < RTOL
            @test dρ < RTOL
            νc, νg = eddy_viscosity(cpu), eddy_viscosity(gpu)
            @test νg isa Array{Float32,D}
            @test maximum(νc) > 1.0f-4
            @test maximum(abs, νc .- νg) / maximum(νc) < 1.0f-3
            step!(cpu)
            step!(gpu)
        end
    end

    @testset "turbulence model: open boundaries, interpolated bounce-back, sponge layer $(Model) $(nameof(typeof(op)))" for
        Model in (Smagorinsky, WALE), op in (TRT(ν = 0.004, Λ = 1 / 100), Cumulant(ν = 0.004))

        nx, ny, U = 48, 26, 0.04f0
        wall(i, j) = j == 1 || j == ny
        cpu, gpu = both(D2Q9(), (nx, ny); nsteps = 801, collision = Model(op; C = 0.3), solid = wall,
                        shape = LatticeBoltzmann.Sphere((12.3, 13.2), 3.2),
                        velocity = (i, j) -> (U, 0.0f0), sponge = sponge_layer(nx, 12, 10),
                        velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (U, 0.0f0) : nothing,
                        density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0f0 : nothing)
        @test gpu.collision isa LatticeBoltzmann.LocalViscosity{<:Model}
        @test !isempty(gpu.qw)
        @test all(isfinite, velocity(gpu))
        du, dρ = compare(cpu, gpu)
        @test du < RTOL
        @test dρ < RTOL
        νc, νg = eddy_viscosity(cpu), eddy_viscosity(gpu)
        @test maximum(νc) > 1.0f-5
        @test maximum(abs, νc .- νg) / maximum(νc) < 1.0f-3
    end

    @testset "interpolated bounce-back and force $(nameof(typeof(lat)))" for lat in (D2Q9(), D3Q19())
        ## a cylinder or sphere placed off the lattice. The wall-distance array is on the GPU
        D = spacedim(lat)
        dims = D == 2 ? (40, 32) : (32, 24, 24)
        shape = D == 2 ? Sphere((14.3, 16.2), 4.6) : Sphere((10.3, 12.2, 12.4), 4.6)
        cpu, gpu = both(lat, dims; nsteps = 500, collision = TRT(ν = 0.05), shape,
                        force = ntuple(d -> d == 1 ? 1e-5 : 0, D))
        @test !isempty(gpu.qw) && !(gpu.qw isa Array)
        du, dρ = compare(cpu, gpu)
        @test du < RTOL
        @test dρ < RTOL
        body = issolid(cpu)
        Fc, Fg = wall_force(cpu, body), wall_force(gpu, body)
        @test Fc[1] > 0
        @test maximum(abs, Fc .- Fg) < 1e-4 * abs(Fc[1])
        ## the central interpolation passes the wall distances in a wrapper
        cpu, gpu = both(lat, dims; nsteps = 500, collision = TRT(ν = 0.05), shape, wall_interpolation = CentralInterpolation(),
                        force = ntuple(d -> d == 1 ? 1e-5 : 0, D))
        du, dρ = compare(cpu, gpu)
        @test du < RTOL
        @test dρ < RTOL
    end

    @testset "CAD geometry (wall distances from a mesh)" begin
        ## the build123d fixture. The wall distances are computed on the host and moved to the GPU
        geom = read_geometry(joinpath(@__DIR__, "..", "data", "channel_cylinder"))
        grid = Grid(geom; spacing = 0.02)
        cpu, gpu = both(D3Q19(), size(grid); nsteps = 300, collision = TRT(ν = 0.05), shape = geom, grid,
                        force = (1e-5, 0, 0))
        @test !isempty(gpu.qw)
        du, dρ = compare(cpu, gpu)
        @test du < RTOL
        @test dρ < RTOL
        ## the force on a named region: the links are found on the host from the solid nodes on the GPU
        wc, wg = wall_links(cpu, geom, grid, "cylinder"), wall_links(gpu, geom, grid, "cylinder")
        @test wc.nodes == wg.nodes && wc.dirs == wg.dirs
        Fc, Fg = wall_force(cpu, wc), wall_force(gpu, wg)
        @test maximum(abs, Fc) > 0
        @test maximum(abs, Fc .- Fg) < 1e-4 * maximum(abs, Fc)
    end

    @testset "openings (CAD regions by name)" begin
        ## the inclined inlet of the scarf pipe and the inclined branch of the duct (python/examples/inclined_openings.py);
        ## the opening arrays are built on the host and moved to the GPU. The experimental pressure opening
        ## is run on the outlet to cover its kernel path
        geom = read_geometry(joinpath(@__DIR__, "..", "data", "branch_duct"))
        grid = Grid(geom; spacing = 0.1)
        a = (-cos(π / 4), 0.0, sin(π / 4))
        U = 0.02
        cpu, gpu = both(D3Q19(), size(grid); nsteps = 300, collision = TRT(ν = 0.05), shape = geom, grid,
                        openings = ("inlet" => VelocityOpening((U, 0.0, 0.0)), "branch" => VelocityOpening(.-U .* a),
                                    "outlet" => LatticeBoltzmann.PressureOpening(1.0)))
        @test gpu.openings !== nothing && !(gpu.openings.kind isa Array)
        du, dρ = compare(cpu, gpu)
        @test du < RTOL
        @test dρ < RTOL
        geom = read_geometry(joinpath(@__DIR__, "..", "data", "scarf_pipe"))
        grid = Grid(geom; spacing = 0.1)
        outlet = region_nodes(geom, grid, "outlet")
        cpu, gpu = both(D3Q19(), size(grid); nsteps = 300, collision = TRT(ν = 0.05), shape = geom, grid,
                        openings = ("inlet" => VelocityOpening(x -> (2U * max(0.0, 1 - 4 * (x[2]^2 + x[3]^2)), 0.0, 0.0)),),
                        density_bc = (I...) -> outlet[I...] ? 1.0 : nothing)
        du, dρ = compare(cpu, gpu)
        @test du < RTOL
        @test dρ < RTOL
    end

    @testset "changing the wall velocity $(nameof(typeof(streaming)))" for streaming in (TwoGrid(), EsotericPull())
        ## advance with stationary walls, then move them, reverse the direction and stop
        n, U = 18, 0.05f0
        sims = map((CPU(), GPU)) do backend
            Simulation(D2Q9(), (4, n); T = Float32, backend, collision = TRT(τ = 0.8), streaming,
                       solid = (i, j) -> j == 1 || j == n)
        end
        for (nsteps, v) in ((5, U), (200, -U / 2), (201, 0.0f0))
            foreach(s -> step!(s, nsteps), sims)
            foreach(s -> set_wall_velocity!(s, (i, j) -> j == n ? (v, 0) : nothing), sims)
            @test sims[1].moving_walls == sims[2].moving_walls == (v != 0)
        end
        foreach(s -> step!(s, 50), sims)
        du, dρ = compare(sims...)
        @test du < RTOL
        @test dρ < RTOL
    end

    @testset "time-dependent open boundaries $(nameof(typeof(lat))) $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q19()), streaming in (TwoGrid(), EsotericPull())
        ## a pulsating inflow (scale every step), a new profile now and then (function), an oscillating
        ## outlet pressure
        D = spacedim(lat)
        dims = D == 2 ? (24, 12) : (16, 8, 8)
        wall(I...) = any(d -> I[d] == 1 || I[d] == dims[d], 2:D)
        ## every component nonzero and varying from node to node (the strides of the components)
        inflow(s) = (I...) -> I[1] == 1 && !wall(I...) ?
                              ntuple(d -> s * (d == 1 ? 0.03f0 : 0.001f0 * (I[d] - 3)), D) : nothing
        outflow(I...) = I[1] == dims[1] && !wall(I...) ? 1.002 : nothing
        sims = map((CPU(), GPU)) do backend
            Simulation(lat, dims; T = Float32, backend, collision = TRT(ν = 0.05), streaming, solid = wall,
                       velocity_bc = inflow(1), density_bc = outflow)
        end
        for n in 1:120
            s = 1 + 0.5f0 * sin(0.1f0 * n)
            if n % 40 == 0
                foreach(sim -> set_velocity_bc!(sim, inflow(0.8f0); scale = s), sims)
            else
                foreach(sim -> set_velocity_bc!(sim; scale = s), sims)
            end
            foreach(sim -> set_density_bc!(sim; scale = cos(0.05f0 * n)), sims)
            foreach(step!, sims)
        end
        @test !(sims[2].open_values.vbase isa Array)
        du, dρ = compare(sims...)
        @test du < RTOL
        @test dρ < RTOL
    end

    @testset "scaling the openings" begin
        geom = read_geometry(joinpath(@__DIR__, "..", "data", "branch_duct"))
        grid = Grid(geom; spacing = 0.1)
        U = 0.02
        outlet = region_nodes(geom, grid, "outlet")
        sims = map((CPU(), GPU)) do backend
            Simulation(D3Q19(), size(grid); T = Float32, backend, collision = TRT(ν = 0.05), shape = geom, grid,
                       openings = ("inlet" => VelocityOpening((U, 0.0, 0.0)),),
                       density_bc = (I...) -> outlet[I...] ? 1.0 : nothing)
        end
        for n in 1:100
            foreach(sim -> set_openings!(sim; scale = 1 - cos(0.05 * n)), sims)
            foreach(step!, sims)
        end
        du, dρ = compare(sims...)
        @test du < RTOL
        @test dρ < RTOL
    end

    @testset "scalar advection-diffusion $(nameof(typeof(lat))) Λ = $Λ" for lat in (D2Q5(), D3Q7()),
        Λ in (nothing, 1 / 4)

        ## a given (non-uniform) velocity field and a solid obstacle
        D = spacedim(lat)
        dims = ntuple(_ -> 24, D)
        fields = map((CPU(), GPU)) do backend
            ScalarField(lat, dims; κ = 0.08, Λ, T = Float32, backend, reference = 1,
                        solid = (I...) -> sum(abs2, I .- 12.5f0) < 4.2f0^2,
                        velocity = (I...) -> ntuple(d -> 0.05f0 * sin(2.0f0 * π * I[mod1(d + 1, D)] / 24) +
                                                         0.03f0 * sin(2.0f0 * π * I[d] / 24), D),
                        initial = (I...) -> 1 + 0.5f0 * sin(2.0f0 * π * I[1] / 24))
        end
        @test !(fields[2].g isa Array)
        fluid = .!issolid(fields[1])
        @test issolid(fields[2]) == issolid(fields[1])
        φ0 = scalar(fields[2])
        total0 = sum(Float64, φ0[fluid])
        foreach(f -> step!(f, 500), fields)
        φc, φg = scalar.(fields)
        @test φg isa Array{Float32,D}
        @test maximum(abs, φc .- φg) < RTOL
        ## the field has changed and the total is conserved
        @test maximum(abs, φg[fluid] .- φ0[fluid]) > 0.1
        @test abs(sum(Float64, φg[fluid]) / total0 - 1) < 1e-5
    end

    @testset "fluid-scalar coupling $(nameof(typeof(lat))) $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q19()), streaming in (TwoGrid(), EsotericPull())

        ## a scalar carried by channel flow. The solid flags and the velocity field share arrays on the GPU
        D, n = spacedim(lat), 14
        dims = (24, ntuple(_ -> 4, D - 2)..., n)
        pairs = map((CPU(), GPU)) do backend
            sim = Simulation(lat, dims; T = Float32, backend, collision = TRT(ν = 0.1), streaming,
                             force = ntuple(d -> d == 1 ? 2.0f-5 : 0, D),
                             solid = (I...) -> I[end] == 1 || I[end] == n)
            field = ScalarField(sim; κ = 0.05, initial = (I...) -> exp(-(I[1] - 8.0f0)^2 / 8))
            for _ in 1:400
                step!(sim)
                step!(field, sim)
            end
            sim, field
        end
        @test pairs[2][2].flags === pairs[2][1].flags
        du, dρ = compare(pairs[1][1], pairs[2][1])
        @test du < RTOL
        φc, φg = scalar(pairs[1][2]), scalar(pairs[2][2])
        @test maximum(abs, φc .- φg) < RTOL
        ## carried by the flow, the blob has moved downstream (a downstream shift gives a negative phase)
        shift = angle(sum(φg[I] * cis(-2.0f0 * π * (I[1] - 8) / 24) for I in CartesianIndices(φg)))
        @test shift < -0.05
    end

    @testset "ScalarField boundary conditions and source $(nameof(typeof(lat)))" for lat in (D2Q5(), D3Q7())
        ## A channel along x with walls at both ends of the last axis: the lower wall at a fixed value, the
        ## upper wall with a given flux, inflow at i = 1, outflow at i = n, a source per node that is replaced
        ## (from a device array on the GPU), then new wall values and set_scalar!
        D, n = spacedim(lat), 24
        dims = (n, ntuple(_ -> 6, D - 2)..., 12)
        S1 = [1f-4 * sin(2.0f0 * π * I[1] / n) for I in CartesianIndices(dims)]
        S2 = 0.5f0 .* S1
        fields = map((CPU(), GPU)) do backend
            field = ScalarField(lat, dims; κ = 0.05, Λ = 1 / 4, T = Float32, backend, reference = 0.5,
                                solid = (I...) -> I[end] == 1 || I[end] == 12,
                                velocity = (I...) -> ntuple(d -> d == 1 ? 0.04f0 * (I[end] - 1) * (12 - I[end]) / 30 : 0.0f0, D),
                                wall_value = (I...) -> I[end] == 1 ? 1.0 : nothing,
                                wall_flux = (I...) -> I[end] == 12 ? 1e-3 : nothing,
                                inflow = (I...) -> I[1] == 1 ? 0.2 : nothing, outflow = (I...) -> I[1] == n,
                                source = S1, initial = 0.5)
            step!(field, 200)
            set_source!(field, backend isa CPU ? S2 : (A = similar(field.φ); copyto!(A, S2); A))
            set_wall_value!(field, (I...) -> I[end] == 1 ? 0.8 : nothing)
            step!(field, 200)
            set_scalar!(field, scalar(field) .+ 0.01f0)
            step!(field, 100)
            field
        end
        @test !(fields[2].g isa Array)
        φc, φg = scalar.(fields)
        @test φg isa Array{Float32,D}
        @test maximum(abs, φc .- φg) < RTOL
        @test maximum(abs, boundary_flux(fields[1]) .- boundary_flux(fields[2])) < RTOL
        ## The boundaries did something
        @test maximum(φg) > 0.6 && minimum(φg[2:end-1, ntuple(_ -> :, D - 1)...]) < 0.45
    end

    @testset "ScalarField with interpolated walls $(nameof(typeof(lat))) κ $κname" for lat in (D2Q5(), D2Q9(), D3Q7()),
        (κname, κ) in (("uniform", 0.05), ("per node", (I...) -> 0.05 + 0.02 * sin(I[1])))

        ## A ring (fixed value inside, given flux outside), with a velocity
        D, n = spacedim(lat), 20
        c = ntuple(d -> 10.2 - 0.1d, D)
        shape = Sphere(c, 4.1) ∪ !Sphere(c, 8.7)
        inside = (I...) -> sum(abs2, I .- 0.5 .- c) < 36
        fields = map((CPU(), GPU)) do backend
            field = ScalarField(lat, ntuple(_ -> n, D); κ, Λ = 1 / 4, T = Float32, backend, shape,
                                velocity = (I...) -> ntuple(d -> d == 1 ? 0.02f0 : 0.0f0, D),
                                wall_value = (I...) -> inside(I...) ? 1.0 : nothing,
                                wall_flux = (I...) -> inside(I...) ? nothing : 1e-3)
            step!(field, 200)
        end
        @test !(fields[2].wall_links.node isa Array)
        @test maximum(abs, scalar(fields[1]) .- scalar(fields[2])) < RTOL
        @test maximum(abs, boundary_flux(fields[1]) .- boundary_flux(fields[2])) < RTOL
        @test maximum(scalar(fields[2])) > 0.5
    end

    @testset "ScalarField with conducting solids $(nameof(typeof(lat)))" for lat in (D2Q5(), D2Q9(), D3Q7())
        ## A heated metal block (3000 times the heat capacity of the fluid) and every kind of boundary condition
        D, n = spacedim(lat), 16
        block(I...) = all(i -> 6 <= i <= 10, I)
        fields = map((CPU(), GPU)) do backend
            field = ScalarField(lat, ntuple(_ -> n, D); κ = (I...) -> block(I...) ? 500.0 : 0.05, T = Float32, backend, reference = 0.5,
                                solid = (I...) -> I[D] in (1, n) || block(I...), conducting = block,
                                capacity = (I...) -> block(I...) ? 3000.0 : 1.0, source = (I...) -> block(I...) ? 1e-2 : 0.0,
                                velocity = (I...) -> ntuple(d -> d == 1 ? 0.03 : 0.0, D), initial = (I...) -> block(I...) ? 1.0 : 0.5,
                                wall_value = (I...) -> I[D] == 1 ? 1.0 : nothing, wall_flux = (I...) -> I[D] == n ? 1e-3 : nothing,
                                inflow = (I...) -> I[1] == 1 ? 0.5 : nothing, outflow = (I...) -> I[1] == n)
            step!(field, 200)
            set_scalar!(field, scalar(field) .+ 0.01f0)
            set_source!(field, (I...) -> block(I...) ? 2e-2 : 0.0)
            step!(field, 200)
        end
        @test !(fields[2].capacity.C isa Array) && !(fields[2].capacity.low isa Array)
        @test maximum(abs, scalar(fields[1]) .- scalar(fields[2])) < RTOL
        @test maximum(abs, boundary_flux(fields[1]) .- boundary_flux(fields[2])) < RTOL
        ## The part of the rest population below its last digit survives the compiler of the GPU: the heat a step brings in
        ## (1e-5) is less than half the last digit of the heat content of the block (3000). Half of the nodes have capacity 1
        runs = map(((CPU(), Float64), (GPU, Float32))) do (backend, T)
            scalar(step!(ScalarField(lat, ntuple(_ -> 4, D); κ = 0.1, T, backend, solid = trues(ntuple(_ -> 4, D)),
                                     conducting = trues(ntuple(_ -> 4, D)), capacity = (I...) -> I[1] <= 2 ? 3000.0 : 1.0, source = 1e-5,
                                     initial = 1.0), 30_000))
        end
        @test runs[1][1] ≈ 1 + 0.6 / 3001 rtol = 1e-6
        @test maximum(abs, runs[2] .- runs[1]) < 2e-6
    end

    @testset "ThermalFlow with conducting solids $(nameof(typeof(lat))) Pr_t = $Pr_t" for lat in (D2Q9(), D3Q19()), Pr_t in (nothing, 0.85)
        ## a box heated from one side wall with a conducting, heated block in it and a moving lid
        D, n = spacedim(lat), 12
        dims = ntuple(_ -> n, D)
        block(I...) = all(i -> 5 <= i <= 8, I)
        wall(I...) = any(i -> i in (1, n), I)
        runs = map((CPU(), GPU)) do backend
            sim = Simulation(lat, dims; T = Float32, backend, collision = Pr_t === nothing ? TRT(ν = 0.05) : Smagorinsky(TRT(ν = 0.01); C = 0.3),
                             solid = (I...) -> wall(I...) || block(I...), force = zeros(Float32, dims..., D),
                             wall_velocity = (I...) -> I[D] == n ? ntuple(d -> d == 1 ? 0.03 : 0.0, D) : nothing)
            tf = ThermalFlow(sim; κ = 0.03, Pr_t, gravity = ntuple(d -> d == D ? -1.0f-4 : 0.0f0, D), T_ref = 0.5,
                             boundaries = (((I...) -> I[1] == 1) => WallTemperature(1.0), ((I...) -> I[1] == n) => WallTemperature(0.0)),
                             solids = block => SolidMaterial(conductivity = 20, heat_capacity = 10, heat_source = 1e-3))
            step!(tf, 200)
        end
        @test maximum(abs, temperature(runs[1]) .- temperature(runs[2])) < RTOL
        @test maximum(abs, velocity(runs[1].flow) .- velocity(runs[2].flow)) < RTOL
        @test all(≈(0.6f0), diffusivity(runs[2].field)[ntuple(_ -> 5:8, D)...])
        @test heat_flux(runs[1], block) ≈ heat_flux(runs[2], block) rtol = 1e-3
        set_wall_velocity!(runs[2].flow, (I...) -> block(I...) ? ntuple(_ -> 0.01, D) : nothing)
        @test_throws "conducting solids must be at rest" step!(runs[2])
    end

    @testset "ScalarField boundary conditions coupled with the flow $(nameof(typeof(lat)))" for lat in (D2Q9(), D3Q19())
        ## Inflow and outflow at the open boundaries of the flow, a fixed-value wall and a uniform source
        D, nx, n = spacedim(lat), 32, 10
        dims = (nx, ntuple(_ -> 4, D - 2)..., n)
        U = 0.04f0
        prof(I) = 6U * (I[end] - 1.5f0) * (n - 0.5f0 - I[end]) / (n - 2)^2
        pairs = map((CPU(), GPU)) do backend
            sim = Simulation(lat, dims; T = Float32, backend, collision = TRT(ν = 0.05),
                             solid = (I...) -> I[end] == 1 || I[end] == n,
                             velocity_bc = (I...) -> I[1] == 1 ? ntuple(d -> d == 1 ? prof(I) : 0.0f0, D) : nothing,
                             density_bc = (I...) -> I[1] == nx ? 1.0f0 : nothing)
            field = ScalarField(sim; κ = 0.03, wall_value = (I...) -> I[end] == 1 ? 1.0 : nothing,
                                inflow = (I...) -> I[1] == 1 ? 0.0 : nothing, outflow = (I...) -> I[1] == nx,
                                source = 1f-4)
            for _ in 1:300
                step!(sim)
                step!(field, sim)
            end
            sim, field
        end
        @test pairs[2][2].flags === pairs[2][1].flags
        φc, φg = scalar(pairs[1][2]), scalar(pairs[2][2])
        @test maximum(abs, φc .- φg) < RTOL
        @test maximum(φg) > 0.1
    end

    @testset "ThermalFlow with a turbulent Prandtl number $(nameof(typeof(lat))) $Model $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q19()), Model in (Smagorinsky, WALE), streaming in (TwoGrid(), EsotericPull())

        ## the box of the next test with a vortical flow; κ + ν_t / Pr_t is computed on the device
        D, n = spacedim(lat), 12
        dims = ntuple(_ -> n, D)
        runs = map((CPU(), GPU)) do backend
            sim = Simulation(lat, dims; T = Float32, backend, streaming, collision = Model(TRT(ν = 0.01); C = 0.5),
                             solid = (I...) -> I[1] == 1 || I[1] == n, force = zeros(Float32, dims..., D),
                             velocity = (I...) -> ntuple(d -> d <= 2 ? 0.04f0 * sin(2.0f0 * π * I[3-d] / n) : 0.0f0, D))
            tf = ThermalFlow(sim; κ = 0.01, Pr_t = 0.85, Λ = 1 / 4, gravity = ntuple(d -> d == D ? -1.0f-4 : 0.0f0, D),
                             T_ref = 0.5, initial = 0.5,
                             boundaries = (((I...) -> I[1] == 1) => WallTemperature(1.0),
                                           ((I...) -> I[1] == n) => WallTemperature(0.0)))
            step!(tf, 101)
        end
        @test !(runs[2].field.relaxation.κ isa Array)
        @test maximum(abs, temperature(runs[1]) .- temperature(runs[2])) < RTOL
        @test maximum(abs, diffusivity(runs[1].field) .- diffusivity(runs[2].field)) < RTOL / 10
        @test maximum(diffusivity(runs[2].field)) > 0.0105
    end

    @testset "ThermalFlow (buoyancy computed on the device) $(nameof(typeof(lat)))" for lat in (D2Q9(), D3Q19())
        ## a box heated from one side wall and cooled at the opposite one, gravity along the last axis
        D, n = spacedim(lat), 12
        dims = ntuple(_ -> n, D)
        runs = map((CPU(), GPU)) do backend
            sim = Simulation(lat, dims; T = Float32, backend, collision = TRT(ν = 0.05),
                             solid = (I...) -> I[1] == 1 || I[1] == n, force = zeros(Float32, dims..., D))
            tf = ThermalFlow(sim; κ = 0.05, gravity = ntuple(d -> d == D ? -1.0f-4 : 0.0f0, D), T_ref = 0.5,
                             initial = 0.5,
                             boundaries = (((I...) -> I[1] == 1) => WallTemperature(1.0),
                                           ((I...) -> I[1] == n) => WallTemperature(0.0)))
            step!(tf, 300)
        end
        @test !(runs[2].flow.force.F isa Array)
        @test maximum(abs, temperature(runs[1]) .- temperature(runs[2])) < RTOL
        @test maximum(abs, velocity(runs[1].flow) .- velocity(runs[2].flow)) < RTOL
        @test nusselt(runs[2], (I...) -> I[1] == 1; L = n - 2, ΔT = 1) ≈
              nusselt(runs[1], (I...) -> I[1] == 1; L = n - 2, ΔT = 1) rtol = 1e-4
    end

    @testset "phase field $(nameof(typeof(lat))) solid = $walls" for lat in (D2Q9(), D2Q5(), D3Q19(), D3Q7()),
        walls in (false, true)

        ## an interface carried by a non-uniform velocity field (shear flow). With solids, the interface
        ## touches the wall. The velocity has only components along the wall (zero along the last axis)
        D = spacedim(lat)
        dims = ntuple(_ -> 32, D)
        fields = map((CPU(), GPU)) do backend
            PhaseField(lat, dims; mobility = 0.02, width = 4, T = Float32, backend,
                       solid = walls ? (I...) -> I[end] <= 8 : nothing,
                       velocity = (I...) -> ntuple(d -> d == D ? 0.0f0 : 0.04f0 * sin(2.0f0 * π * I[d + 1] / 32), D),
                       initial = (I...) -> interface_profile(8 - sqrt(sum(abs2, I .- 14.5f0)), 4))
        end
        @test !(fields[2].g isa Array)
        @test fields[1].walls === fields[2].walls === Val(walls)
        fluid = .!issolid(fields[1])
        @test issolid(fields[2]) == issolid(fields[1])
        φ0 = scalar(fields[2])
        total0 = sum(Float64, φ0[fluid])
        foreach(f -> step!(f, 500), fields)
        φc, φg = scalar.(fields)
        @test φg isa Array{Float32,D}
        @test maximum(abs, φc .- φg) < PHASE_TOL
        ## the interface has moved and the total is conserved
        @test maximum(abs, φg[fluid] .- φ0[fluid]) > 0.5
        @test abs(sum(Float64, φg[fluid]) / total0 - 1) < 1e-5
        @test -0.01 < minimum(φg) && maximum(φg) < 1.01
    end

    @testset "fluid-phase field coupling $(nameof(typeof(lat))) $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q19()), streaming in (TwoGrid(), EsotericPull())

        ## a droplet carried by channel flow. The solid flags and the velocity field share arrays on the GPU
        D, n = spacedim(lat), 18
        dims = (32, ntuple(_ -> 4, D - 2)..., n)
        pairs = map((CPU(), GPU)) do backend
            sim = Simulation(lat, dims; T = Float32, backend, collision = TRT(ν = 0.1), streaming,
                             force = ntuple(d -> d == 1 ? 2.0f-5 : 0, D),
                             solid = (I...) -> I[end] == 1 || I[end] == n)
            phase = PhaseField(sim; mobility = 0.02, width = 3,
                               initial = (I...) -> interface_profile(5 - hypot(I[1] - 10.0f0, I[end] - 9.5f0), 3))
            for _ in 1:400
                step!(sim)
                step!(phase, sim)
            end
            sim, phase
        end
        @test pairs[2][2].flags === pairs[2][1].flags
        du, dρ = compare(pairs[1][1], pairs[2][1])
        @test du < RTOL
        φc, φg = scalar(pairs[1][2]), scalar(pairs[2][2])
        @test maximum(abs, φc .- φg) < PHASE_TOL
        ## carried by the flow, the droplet has moved downstream (a downstream shift gives a negative phase)
        shift = angle(sum(φg[I] * cis(-2.0f0 * π * (I[1] - 10) / 32) for I in CartesianIndices(φg)))
        @test shift < -0.05
    end

    ## Pressure coupling: the default :invariant (replaces the pressure part of arriving populations) and
    ## the paper's :force (pressure-correction force; overwrites the node density in place)
    @testset "two-phase flow $(nameof(typeof(lat))) $collision $pressure_coupling solid = $walls" for
        (lat, collision, pressure_coupling) in ((D2Q9(), :trt, :invariant), (D2Q9(), :regularized, :invariant),
                                                (D3Q19(), :trt, :invariant), (D3Q27(), :bgk, :invariant),
                                                (D2Q9(), :regularized, :force)),
        walls in (false, true)

        ## a droplet with density ratio 1000 moves through fluid with gravity and an initial velocity.
        ## With solids there is a floor and a ceiling
        D = spacedim(lat)
        dims = ntuple(d -> d == D ? 34 : 28, D)
        make(backend, T) = TwoPhase(lat, dims; density = (1000, 1), viscosity = (0.05, 0.1), surface_tension = 2.0f-3,
                                    width = 4, mobility = 0.02, T, backend, collision, pressure_coupling,
                                    gravity = ntuple(d -> d == D ? -2.0f-6 : 0, D),
                                    force = ntuple(d -> d == D ? 2.0f-6 : 0, D),
                                    velocity = ntuple(d -> d == 1 ? 0.02f0 : 0, D),
                                    solid = walls ? (I...) -> I[end] == 1 || I[end] == 34 : nothing,
                                    phase = (I...) -> interface_profile(7 - sqrt(sum(abs2, I .- 14.5f0)), 4))
        φ0 = scalar(make(CPU(), Float32))
        ## Early steps, before roundoff grows: compare CPU and GPU Float32 directly (a race or a wrong read
        ## time of neighbour densities or pressures shows up here). The pressure is not compared directly:
        ## in Float32 the heavy-phase pressure already carries 0.05-0.5% roundoff after 20 steps (below)
        early = map(backend -> (tp = make(backend, Float32); step!(tp, 20); tp), (CPU(), GPU))
        uscale = maximum(abs, velocity(early[1]))
        @test maximum(abs, velocity(early[1]) .- velocity(early[2])) < RTOL * uscale
        @test maximum(abs, scalar(early[1]) .- scalar(early[2])) < RTOL
        ## After 300 steps: errors against CPU Float64. The heavy-phase pressure is `ρ c_s² p*`, and the last
        ## bit of `p*` is amplified by the density ratio 1000: the CPU Float32 pressure error is 4e-4 to 8e-3 of
        ## the maximum pressure (velocity 1e-6 to 4e-6, φ 1e-6 to 3e-6; Metal measurements for these ten
        ## cases, section 6 of scripts/27). The error is localized at the heavy side of the interface;
        ## subtracting the mean (the gauge) changes it by less than 5%, so the raw pressure is compared.
        ## GPU errors must be within `FLOAT32_FACTOR` times the CPU errors, with fixed caps.
        cpu, gpu, ecpu, egpu = twophase_float64_reference(make; nsteps = 300)
        @test !(gpu.g isa Array)
        @test cpu.phase.walls === gpu.phase.walls === Val(walls)
        φc, φg = scalar(cpu), scalar(gpu)
        ug = velocity(gpu)
        @test φg isa Array{Float32,D} && ug isa Array{Float32,D + 1}
        @test all(isfinite, ug)
        @test ecpu.u < 5.0e-5 && ecpu.p < 2.0e-2 && ecpu.φ < 5.0e-5
        @test within_float32(egpu.u, ecpu.u) && egpu.u < 5.0e-5
        @test within_float32(egpu.φ, ecpu.φ) && egpu.φ < 5.0e-5
        @test within_float32(egpu.p, ecpu.p) && egpu.p < 2.0e-2
        ## κ is computed with `newton_inv`, which gives the same value on CPU and GPU (the GPU fast division
        ## differed in the last bit and grew into a 0.5% pressure difference). On Metal the arithmetic matches
        ## the CPU, so the results agree bitwise
        BACKEND_NAME == "Metal" && @test pressure(cpu) == pressure(gpu) && φc == φg
        ## the droplet has moved and the total is conserved
        @test maximum(abs, φg .- φ0) > 0.3
        @test abs(sum(Float64, φg) / sum(Float64, φ0) - 1) < 1e-5
    end

    @testset "Poisson solver $(D)D" for D in (2, 3)
        ## A box with a fixed value at the bottom, a surface charge at the top, a curved wall from a shape
        ## (wall distances) and a nonuniform charge; then a periodic (singular) problem with a net charge.
        ## Reduction orders differ between CPU and GPU, so the converged solutions are compared against
        ## the CPU Float64 solution within the single-precision accuracy.
        n = D == 2 ? 48 : 24
        dims = ntuple(_ -> n, D)
        shape = Sphere(ntuple(d -> n / 2 + 0.3 * d, D), n / 6)
        f = [1f-3 * (1 + sin(0.3f0 * I[1]) * cos(0.2f0 * I[D])) for I in CartesianIndices(dims)]
        make(backend, T) = PoissonSolver(dims; T, backend, shape, solid = (I...) -> I[D] == 1 || I[D] == n,
                                         wall_value = (I...) -> I[D] == 1 ? 0.0 : I[D] == n ? nothing : 1.0,
                                         wall_flux = (I...) -> I[D] == n ? 2e-3 : nothing)
        ref = make(CPU(), Float64)
        ψref, Eref = zeros(dims), zeros(dims..., D)
        @test solve_poisson!(ref, ψref, f; tol = 1e-12).converged
        electric_field!(Eref, ref, ψref)
        results = map((CPU(), GPU)) do backend
            s = make(backend, Float32)
            ## device arrays for ψ, f and E on the GPU (no transfer), host arrays on the CPU
            dev(A) = backend isa CPU ? A : (B = similar(s.x, eltype(A), size(A)); copyto!(B, A); B)
            ψ, E = dev(zeros(Float32, dims)), dev(zeros(Float32, dims..., D))
            stats = solve_poisson!(s, ψ, dev(f))
            electric_field!(E, s, ψ)
            ## warm start after a small change of the charge
            warm = solve_poisson!(s, ψ, dev(f .* 1.001f0))
            electric_field!(E, s, ψ)
            (; stats, warm, ψ = Array(ψ), E = Array(E))
        end
        @test !(make(GPU, Float32).x isa Array)
        ψref2, Eref2 = zeros(dims), zeros(dims..., D)
        solve_poisson!(ref, ψref2, f .* 1.001; tol = 1e-12)
        electric_field!(Eref2, ref, ψref2)
        for r in results
            @test r.stats.converged && r.warm.converged
            @test r.warm.iterations < r.stats.iterations
            ## the warm start stops at tol relative to the right side, dominated by the wall values here
            @test maximum(abs, r.ψ .- ψref2) / maximum(abs, ψref2) < 3e-4
            @test maximum(abs, r.E .- Eref2) / maximum(abs, Eref2) < 1e-3
        end
        @test maximum(abs, results[1].ψ .- results[2].ψ) / maximum(abs, ψref2) < 3e-4

        ## periodic, net charge removed as a uniform background
        ps = map((CPU(), GPU)) do backend
            s = PoissonSolver(dims; T = Float32, backend)
            ψ = zeros(Float32, dims)
            stats = solve_poisson!(s, ψ, f)
            (; stats, ψ)
        end
        s64 = PoissonSolver(dims; T = Float64)
        ψ64 = zeros(dims)
        st64 = solve_poisson!(s64, ψ64, f; tol = 1e-12)
        for p in ps
            @test p.stats.converged
            @test p.stats.background ≈ st64.background rtol = 1e-5
            @test maximum(abs, p.ψ .- ψ64) / maximum(abs, ψ64) < 1e-4
        end
    end

    @testset "Nernst–Planck–Poisson (electroosmotic flow, 2D)" begin
        ## Charged plates (fixed potential), an applied field along x, a perturbed initial concentration.
        ## The Poisson solves reduce in another order on the GPU, so CPU and GPU in Float32 are both
        ## compared with the CPU in Float64.
        nx, ny, c₀, λ = 16, 26, 1e-3, 3.0
        wall(i, j) = j == 1 || j == ny
        function run(backend, T; wrap = identity)
            sim = Simulation(D2Q9(), (nx, ny); T, backend, collision = TRT(ν = 0.1), solid = wall,
                             force = zeros(T, nx, ny, 2))
            init(s) = (i, j) -> c₀ * (1 + s * 0.2 * sin(2π * i / nx) * sin(π * (j - 1.5) / (ny - 2)))
            cation = ScalarField(sim; κ = 0.05, reference = c₀, initial = init(1))
            anion = ScalarField(sim; κ = 0.05, Λ = 1 / 4, reference = c₀, initial = init(-1))
            poisson = wrap(PoissonSolver(sim; ε = 2λ^2 * c₀, wall_value = (i, j) -> j == 1 ? 1.0 : 0.5))
            sys = NernstPlanckPoisson(sim, (cation => 1, anion => -1), poisson; applied_field = (0.05, 0.0))
            fluid = .!issolid(sim)
            total(f) = sum(Float64.(scalar(f))[fluid])
            N0 = (total(cation), total(anion))
            step!(sys, 2000)
            return (; u = velocity(sim), ψ = potential(sys), c = scalar(cation), sys, N0,
                    N = (total(cation), total(anion)))
        end
        ref, cpu, gpu = run(CPU(), Float64), run(CPU(), Float32), run(GPU, Float32)
        @test !(gpu.sys.ψ isa Array)
        rel(a, b) = maximum(abs, a .- b) / maximum(abs, b)
        for r in (cpu, gpu)
            @test rel(r.u, ref.u) < 1e-3
            @test rel(r.ψ, ref.ψ) < 1e-4
            @test rel(r.c, ref.c) < 1e-4
            @test r.sys.max_speed ≈ ref.sys.max_speed rtol = 1e-3
            ## impermeable ion walls: both species are conserved to single-precision rounding
            @test maximum(abs, (r.N .- r.N0) ./ r.N0) < 1e-6
        end
        @test maximum(abs, (ref.N .- ref.N0) ./ ref.N0) < 1e-12
        @test rel(gpu.u, cpu.u) < 1e-3
        ## a solver of the interface gets device arrays of the ions' type and gives the same bits
        fwd = run(GPU, Float32; wrap = ForwardingPoisson)
        types = fwd.sys.poisson.argtypes      # (ψ, f) per solve, then E
        @test length(types) == 3 * 2001
        @test all(types[k] === typeof(fwd.sys.ψ) for k in eachindex(types) if mod(k, 3) != 0)
        @test all(types[k] === typeof(fwd.sys.E) for k in 3:3:length(types))
        @test !(typeof(fwd.sys.ψ) <: Array)
        @test typeof(gpu.sys.ψ) == typeof(gpu.sys.poisson.x)      # the arrays of the solver's own type
        @test fwd.u == gpu.u && fwd.ψ == gpu.ψ && fwd.c == gpu.c
    end

    ## The two forms of the wall pull (issue #121): `step!` reads the bounce-back value only when it is used
    ## on GPUs; the CPU form reads both candidates and selects without a branch. Both give bit-for-bit the
    ## same result on the GPU.
    @testset "gather forms $name" for (name, make) in (
        "D2Q9 BGK TwoGrid" => () -> (D2Q9(), (20, 18), (; collision = BGK(ν = 0.05))),
        "D3Q19 TRT TwoGrid" => () -> (D3Q19(), (16, 8, 14), (; collision = TRT(ν = 0.05))),
        "D3Q19 BGK EsotericPull" => () -> (D3Q19(), (16, 8, 14), (; collision = BGK(ν = 0.05), streaming = EsotericPull())),
        "D3Q27 Cumulant TwoGrid" => () -> (D3Q27(), (12, 8, 14), (; collision = Cumulant(ν = 0.05))),
        "D2Q9 TRT moving wall" => () -> (D2Q9(), (20, 18), (; collision = TRT(ν = 0.05), moving = true)),
        "D2Q9 TRT EsotericPull moving wall" =>
            () -> (D2Q9(), (20, 18), (; collision = TRT(ν = 0.05), streaming = EsotericPull(), moving = true)),
        "D2Q9 TRT open + interpolated" => () -> (D2Q9(), (24, 12), (; collision = TRT(ν = 0.05), open = true)))
        function build()
            lat, dims, kw = make()
            D, n = length(dims), dims[end]
            wall(I...) = I[D] == 1 || I[D] == n
            y(I) = (I[D] - 1.5f0) / (n - 2)
            open = get(kw, :open, false)
            moving = get(kw, :moving, false)
            return Simulation(lat, dims; T = Float32, backend = GPU, collision = kw.collision,
                              streaming = get(kw, :streaming, TwoGrid()), solid = wall,
                              force = open ? ntuple(_ -> 0, D) : ntuple(d -> d == 1 ? 1e-5 : 0, D),
                              wall_velocity = moving ? (I...) -> (I[D] == n ? ntuple(d -> d == 1 ? 0.05 : 0.0, D) : nothing) :
                                              nothing,
                              velocity = (I...) -> ntuple(d -> d == 1 ? 0.01 * sinpi(2 * I[D] / n) : 0.0, D),
                              shape = open ? Sphere((9.3, n / 2 + 0.2), 2.4) : nothing,
                              velocity_bc = open ? (I...) -> (I[1] == 1 && !wall(I...) ? (0.08f0 * y(I) * (1 - y(I)), 0.0f0) :
                                                              nothing) : nothing,
                              density_bc = open ? (I...) -> (I[1] == dims[1] && !wall(I...) ? 1.0f0 : nothing) : nothing)
        end
        state(sim) = (Array(sim.f), density(sim), velocity(sim))
        @test LatticeBoltzmann._branch_gather(GPU) === Val(true)
        ## `isequal` tells +0.0 from -0.0, unlike `==`
        ref = state(LatticeBoltzmann._step_gather!(build(), Val(false), 41))
        @test isequal(state(step!(build(), 41)), ref)
        @test isequal(state(LatticeBoltzmann._step_gather!(build(), Val(true), 41)), ref)
    end

    ## The conversions alone must give the same bits as on the CPU (no fused multiply-add is involved):
    ## every stored pattern decoded, and Float32 numbers around every rounding boundary encoded. Float32
    ## subnormal inputs are left out (GPUs may flush them to zero; they all encode to zero anyway)
    @testset "16-bit storage: conversions on the device $S" for S in (Float16, FP16S, FP16C)
        raw = S === FP16C ? UInt16.(0:typemax(UInt16)) : reinterpret.(Float16, UInt16.(0:typemax(UInt16)))
        dec = LatticeBoltzmann.decode_storage.(S, raw)
        @test isequal(on_device(decode_kernel!, Float32, raw, S), dec)
        v = sort(filter(isfinite, dec))
        mids = Float32.((Float64.(v[1:end-1]) .+ Float64.(v[2:end])) ./ 2)
        x = [v; mids; prevfloat.(mids); nextfloat.(mids); 2.0f0; 3.0f0; 1.0f30; Inf32; -Inf32; NaN32]
        x = filter(y -> !issubnormal(y), x)
        enc = on_device(encode_kernel!, LatticeBoltzmann.storage_eltype(S), x, S)
        @test isequal(enc, LatticeBoltzmann.encode_storage.(S, x))
    end

    ## 16-bit storage of the distributions (issue #120). The conversions are the same integer and
    ## floating-point operations on the CPU and the GPU, so the stored values agree as long as the Float32
    ## results before the rounding agree. Fused multiply-add can change a Float32 result by one ulp and with
    ## it the rounding to 16 bits, by one step of the format (on Metal no value differed). One step is
    ## compared value by value; longer runs are compared with Float32 storage on the CPU: the GPU error must
    ## be within `FLOAT32_FACTOR` times the CPU error of the same format.
    @testset "16-bit storage $S $name" for S in (Float16, FP16S, FP16C), (name, make) in (
        "D2Q9 TRT walls TwoGrid" => (backend, storage) -> begin
            n, U = 32, 0.05
            k = 2π / n
            Simulation(D2Q9(), (n, n); T = Float32, backend, storage, collision = TRT(ν = 0.02),
                       solid = (i, j) -> j == 1 || j == n,
                       velocity = (i, j) -> (U * sin(k * (i - 0.5)) * cos(k * (j - 0.5)),
                                             -U * cos(k * (i - 0.5)) * sin(k * (j - 0.5))))
        end,
        "D3Q19 BGK moving lid EsotericPull" => (backend, storage) -> begin
            n = 12
            Simulation(D3Q19(), (n, n, n); T = Float32, backend, storage, collision = BGK(ν = 0.05),
                       streaming = EsotericPull(), solid = (i, j, k) -> k == 1 || k == n,
                       wall_velocity = (i, j, k) -> k == n ? (0.05, 0.0, 0.0) : nothing)
        end,
        "D2Q9 TRT open + interpolated" => (backend, storage) -> begin
            nx, ny = 40, 18
            wall(i, j) = j == 1 || j == ny
            Simulation(D2Q9(), (nx, ny); T = Float32, backend, storage, collision = TRT(ν = 0.05), solid = wall,
                       shape = Sphere((11.3, 9.2), 3.0),
                       velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.04, 0.0) : nothing,
                       density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing)
        end)

        cpu1, gpu1 = step!(make(CPU(), S), 1), step!(make(GPU, S), 1)
        @test gpu1.f isa LatticeBoltzmann.StoredArray
        fc, fg = Array(cpu1.f), Array(gpu1.f)
        @test count(fc .!= fg) <= length(fc) ÷ 100
        @test maximum(abs, fc .- fg) <= 1.0f-3 * maximum(abs, fc)
        nsteps = 200
        ref = velocity(step!(make(CPU(), nothing), nsteps))
        cpu, gpu = step!(make(CPU(), S), nsteps), step!(make(GPU, S), nsteps)
        scale = maximum(abs, ref)
        ecpu = maximum(abs, velocity(cpu) .- ref) / scale
        egpu = maximum(abs, velocity(gpu) .- ref) / scale
        @test within_float32(egpu, ecpu)
        @test all(isfinite, density(gpu))
    end

    ## Kernels must not keep calls to other Julia functions (issue #91): the same check as test/qa on the
    ## CPU, here with the GPU compiler (its method overlays and inlining). Each backend package has its own
    ## path to GPUCompiler: `Metal.GPUCompiler`; `CUDA.CUDACore.GPUCompiler` since CUDA.jl 6 (before it
    ## `CUDA.GPUCompiler`).
    @testset "Kernel calls" begin
        test_kernel_calls(gpucompiler(Val(Symbol(BACKEND_NAME))), GPU)
    end

    @testset "backends that cannot handle Float64 raise an error" begin
        if BACKEND_NAME == "Metal"
            @test_throws Exception step!(Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.1),
                                                    T = Float64, backend = GPU))
        end
    end
end
