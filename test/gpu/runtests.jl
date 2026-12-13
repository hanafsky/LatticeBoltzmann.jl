# GPUバックエンドのテスト。GPUのあるマシンで手動で走らせる(CIでは走らない)。
#
# 物理的な正しさは本体のテスト(test/runtests.jl、CPU)が解析解と比べて確かめている。
# ここでは同じ計算をGPUで走らせ、CPUのFloat32の結果と一致することを確かめる。
#
# バックエンドは環境変数 `LBM_TEST_BACKEND`(`Metal` か `CUDA`)で選ぶ。既定はmacOSでMetal、
# それ以外でCUDA。そのパッケージと LatticeBoltzmann が入った環境から include する。

using LatticeBoltzmann
using Test

const BACKEND_NAME = get(ENV, "LBM_TEST_BACKEND", Sys.isapple() ? "Metal" : "CUDA")
@eval using $(Symbol(BACKEND_NAME))
const GPU = getfield(@__MODULE__, Symbol(BACKEND_NAME, "Backend"))()

# 演算の順序はCPUとGPUで同じだが、積和の融合(FMA)の有無まではそろえられないので、
# 一致は丸め誤差の範囲で見る。速度の代表値に対する相対差で測る。
const RTOL = 1.0f-5
# phase field は、法線 ∇φ/|∇φ| の向きが丸め誤差に敏感なので(界面から遠い所では勾配そのものが
# 丸め誤差の大きさ)、CPUとGPUの差が移流拡散より大きい。
const PHASE_TOL = 1.0f-4

function both(lattice, dims; nsteps, kwargs...)
    run(backend) = step!(Simulation(lattice, dims; T = Float32, backend, kwargs...), nsteps)
    return run(CPU()), run(GPU)
end

# CPU の Float64 を基準にした、CPU と GPU の Float32 の誤差。緩和時間が 1/2 に近い計算などでは、
# CPU の Float32 自身の丸め誤差が `RTOL` に届くことがあり、CPU と GPU の差はおよそ2つの誤差の和に
# なる(issue #23 の CUDA での実測)。そこでは差を直接比べず、GPU の誤差が CPU の Float32 の誤差の
# `FLOAT32_FACTOR` 倍以内(下限 `FLOAT32_FLOOR`)であることを確かめる。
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
gpucompiler(::Val{:Metal}) = Metal.GPUCompiler
gpucompiler(::Val{:CUDA}) = isdefined(CUDA, :CUDACore) ? CUDA.CUDACore.GPUCompiler : CUDA.GPUCompiler

@testset "$BACKEND_NAME" begin
    @testset "結果の配列はホストに戻る" begin
        sim = Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.1), backend = GPU)
        @test eltype(sim) == Float32
        @test !(sim.f isa Array)
        @test velocity(step!(sim, 2)) isa Array{Float32,3}
        @test density(sim) isa Array{Float32,2}
        @test issolid(sim) isa AbstractArray{Bool,2}
    end

    @testset "流路 $(nameof(typeof(lat))) $(nameof(typeof(op))) U = $U $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q19(), D3Q27()), op in (BGK(τ = 0.9), TRT(τ = 0.8)), U in (0.0, 0.05),
        streaming in (TwoGrid(), EsotericPull())

        ## 体積力で駆動し、上の壁を速度 U で動かす。U = 0 は静止壁用のカーネルを通る
        D, n = spacedim(lat), 18
        dims = (ntuple(_ -> 4, D - 1)..., n)
        cpu, gpu = both(lat, dims; nsteps = 2000, collision = op, streaming,
                        force = ntuple(d -> d == 1 ? 1e-5 : 0, D),
                        solid = (I...) -> I[end] == 1 || I[end] == n,
                        wall_velocity = (I...) -> ntuple(d -> d == 1 && I[end] == n ? U : 0.0, D))
        @test cpu.moving_walls == gpu.moving_walls == (U != 0)
        ## EsotericPull は偶数ステップ後と奇数ステップ後で配置が違うので、両方から巨視量を取る
        for _ in 1:2
            du, dρ = compare(cpu, gpu)
            @test du < RTOL
            @test dρ < RTOL
            step!(cpu)
            step!(gpu)
        end
    end

    @testset "多孔度 $(nameof(typeof(lat))) $(nameof(typeof(streaming)))" for lat in (D2Q9(), D3Q19()),
        streaming in (TwoGrid(), EsotericPull())

        ## 流路の一部を多孔質にして体積力で流す(順方向だけ。随伴はCPUのみ)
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
        ## 逆透過率の出し入れ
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
        ## 壁のない周期領域で、一様でない初期場から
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

    @testset "Regularized系 $(nameof(typeof(lat))) $(nameof(typeof(op))) $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q19(), D3Q27()), op in (Regularized(τ = 0.7), RecursiveRegularized(τ = 0.7)),
        streaming in (TwoGrid(), EsotericPull())

        ## 障害物のある周期領域を体積力で流す。一様でない初期場から始め、高次の項にも値が入るようにする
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

    @testset "Regularized系: 開境界と補間bounce-back $(nameof(typeof(op)))" for
        op in (Regularized(ν = 0.05), RecursiveRegularized(ν = 0.05))

        ## 速度流入・密度流出の流路に、格子に沿わない位置の円柱を置く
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

    @testset "central-moment と cumulant $(nameof(typeof(lat))) $(nameof(typeof(op))) $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q27()),
        op in (CentralMoment(τ = 0.7), Cumulant(τ = 0.7), Cumulant(τ = 0.7, ωb = 1.2, ωh = 0.9)),
        streaming in (TwoGrid(), EsotericPull())

        ## Regularized系と同じ配置。D3Q27 の cumulant は節点の更新がいちばん大きいカーネルになる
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

    @testset "central-moment と cumulant: 開境界と補間bounce-back $(nameof(typeof(op)))" for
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

    @testset "central-moment と cumulant: 3次元の開境界 $(nameof(typeof(op)))" for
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

    @testset "3Dの障害物まわりの流れ" begin
        ## 壁が格子に沿わない形(球)と周期境界の組み合わせ
        dims = (32, 24, 24)
        sphere = (i, j, k) -> (i - 10)^2 + (j - 12.5)^2 + (k - 12.5)^2 < 5^2
        cpu, gpu = both(D3Q19(), dims; nsteps = 500, collision = TRT(ν = 0.05), streaming = EsotericPull(),
                        force = (1e-5, 0, 0), solid = sphere)
        du, dρ = compare(cpu, gpu)
        @test du < RTOL
        @test dρ < RTOL
        @test issolid(gpu) == issolid(cpu)
    end

    @testset "開境界 $(nameof(typeof(lat))) $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q19(), D3Q27()), streaming in (TwoGrid(), EsotericPull())

        ## 速度流入と密度流出のある流路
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

    @testset "スポンジ層 $(nameof(typeof(lat))) $(nameof(typeof(op))) $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q19()), op in (BGK(ν = 0.004), TRT(ν = 0.004, Λ = 1 / 100), Regularized(ν = 0.004)),
        streaming in (TwoGrid(), EsotericPull())

        ## 緩和時間が 1/2 に近い開境界の流路。流出の手前で粘性を上げる(倍率の配列がGPUに載る)
        D = spacedim(lat)
        nx, n = 48, 22
        dims = ntuple(d -> d == 1 ? nx : d == D ? n : 4, D)
        wall(I...) = I[D] == 1 || I[D] == n
        y(I) = (I[D] - 1.5f0) / (n - 2)
        profile(I...) = ntuple(d -> d == 1 ? 0.24f0 * y(I) * (1 - y(I)) : 0.0f0, D)
        kw = (; collision = op, streaming, solid = wall, sponge = sponge_layer(nx, 12, 5), velocity = profile,
              velocity_bc = (I...) -> I[1] == 1 && !wall(I...) ? profile(I...) : nothing,
              density_bc = (I...) -> I[1] == nx && !wall(I...) ? 1.0f0 : nothing)
        ## 最初の数ステップは丸め誤差が育つ前なので、CPU と GPU の Float32 を直接比べる
        ## (隣の節点を読む時刻のずれや競合は、ここで大きな差になる)
        early = compare(both(lat, dims; nsteps = 20, kw...)...)
        @test early[1] < RTOL
        @test early[2] < RTOL
        if lat isa D3Q19 && !(op isa Regularized)
            ## D3Q19 の BGK と TRT では、τ ≈ 0.512 のため CPU の Float32 自身が Float64 から `RTOL`
            ## 程度ずれ、1501 ステップ後の CPU と GPU の差が `RTOL` を超える。RTX A2000(CUDA)での
            ## 実測(issue #23)は、BGK で CPU32 の誤差 1.06e-5、CUDA32 の誤差 1.25e-5、両者の差
            ## 1.87e-5(TRT は 4.95e-6、8.01e-6、1.11e-5)。ここは Float64 を基準に比べ、GPU の誤差に
            ## 固定の上限も置く。入力は Float32 の値のままなので、基準は同じ離散問題を解いている。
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

    @testset "乱流モデル $(Model) $(nameof(typeof(lat))) $(nameof(typeof(op))) $(nameof(typeof(streaming)))" for
        Model in (Smagorinsky, WALE),
        (lat, op) in ((D2Q9(), BGK(ν = 0.002)), (D2Q9(), Cumulant(ν = 0.002)), (D3Q19(), TRT(ν = 0.002)),
                      (D3Q19(), RecursiveRegularized(ν = 0.002)), (D3Q27(), CentralMoment(ν = 0.002))),
        streaming in (TwoGrid(), EsotericPull())

        ## 壁と外力のある領域の渦。渦粘性が効く条件(C を大きめにする)
        D, N = spacedim(lat), 16
        dims = ntuple(_ -> N, D)
        k = 2.0f0 * Float32(π) / N
        vel(I...) = ntuple(d -> d == 1 ? 0.05f0 * sin(k * I[1]) * cos(k * I[2]) :
                                d == 2 ? -0.05f0 * cos(k * I[1]) * sin(k * I[2]) : 0.0f0, D)
        cpu, gpu = both(lat, dims; nsteps = 101, collision = Model(op; C = 0.4), streaming, velocity = vel,
                        solid = (I...) -> I[end] == 1, force = ntuple(d -> d == 1 ? 1e-5 : 0, D))
        ## WALE が持つ速度の配列はGPUに載っている(計算の配列そのもの)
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

    @testset "乱流モデル: 開境界・補間bounce-back・スポンジ層 $(Model) $(nameof(typeof(op)))" for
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

    @testset "補間bounce-backと力 $(nameof(typeof(lat)))" for lat in (D2Q9(), D3Q19())
        ## 格子に沿わない位置に置いた円柱・球。壁距離の配列がGPUに載る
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
    end

    @testset "CADの形状(メッシュからの壁距離)" begin
        ## build123d のフィクスチャ。壁距離はホストで求めてGPUに載せる
        geom = read_geometry(joinpath(@__DIR__, "..", "data", "channel_cylinder"))
        grid = Grid(geom; spacing = 0.02)
        cpu, gpu = both(D3Q19(), size(grid); nsteps = 300, collision = TRT(ν = 0.05), shape = geom, grid,
                        force = (1e-5, 0, 0))
        @test !isempty(gpu.qw)
        du, dρ = compare(cpu, gpu)
        @test du < RTOL
        @test dρ < RTOL
    end

    @testset "壁の速度の変更 $(nameof(typeof(streaming)))" for streaming in (TwoGrid(), EsotericPull())
        ## 静止壁で進めてから動かし、向きを変え、止める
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

    @testset "スカラーの移流拡散 $(nameof(typeof(lat))) Λ = $Λ" for lat in (D2Q5(), D3Q7()),
        Λ in (nothing, 1 / 4)

        ## 与えた速度場(一様でない)と固体の障害物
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
        ## 場は変化していて、総量は保存している
        @test maximum(abs, φg[fluid] .- φ0[fluid]) > 0.1
        @test abs(sum(Float64, φg[fluid]) / total0 - 1) < 1e-5
    end

    @testset "流体とスカラーの連成 $(nameof(typeof(lat))) $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q19()), streaming in (TwoGrid(), EsotericPull())

        ## 流路の流れにスカラーを乗せる。固体のフラグと速度場はGPU上の配列を共有する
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
        ## 流れに運ばれて、塊が下流へずれている(下流へずれると位相は負になる)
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

    @testset "phase field $(nameof(typeof(lat))) 固体 = $walls" for lat in (D2Q9(), D2Q5(), D3Q19(), D3Q7()),
        walls in (false, true)

        ## 一様でない速度場(せん断流)で界面を運ぶ。固体のある場合は、界面が壁に触れている。
        ## 速度は壁に沿う成分だけ(最後の軸の成分はゼロ)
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
        ## 界面は動いていて、総量は保存している
        @test maximum(abs, φg[fluid] .- φ0[fluid]) > 0.5
        @test abs(sum(Float64, φg[fluid]) / total0 - 1) < 1e-5
        @test -0.01 < minimum(φg) && maximum(φg) < 1.01
    end

    @testset "流体と phase field の連成 $(nameof(typeof(lat))) $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q19()), streaming in (TwoGrid(), EsotericPull())

        ## 流路の流れに滴を乗せる。固体のフラグと速度場はGPU上の配列を共有する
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
        ## 流れに運ばれて、滴が下流へずれている(下流へずれると位相は負になる)
        shift = angle(sum(φg[I] * cis(-2.0f0 * π * (I[1] - 10) / 32) for I in CartesianIndices(φg)))
        @test shift < -0.05
    end

    ## Pressure coupling: the default :invariant (replaces the pressure part of arriving populations) and
    ## the paper's :force (pressure-correction force; overwrites the node density in place)
    @testset "二相流 $(nameof(typeof(lat))) $collision $pressure_coupling 固体 = $walls" for
        (lat, collision, pressure_coupling) in ((D2Q9(), :trt, :invariant), (D2Q9(), :regularized, :invariant),
                                                (D3Q19(), :trt, :invariant), (D3Q27(), :bgk, :invariant),
                                                (D2Q9(), :regularized, :force)),
        walls in (false, true)

        ## 密度比 1000 の滴が、重力と初期速度のある流体の中を動く。固体のある場合は床と天井がある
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
        ## 滴は動いていて、総量は保存している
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
        function run(backend, T)
            sim = Simulation(D2Q9(), (nx, ny); T, backend, collision = TRT(ν = 0.1), solid = wall,
                             force = zeros(T, nx, ny, 2))
            init(s) = (i, j) -> c₀ * (1 + s * 0.2 * sin(2π * i / nx) * sin(π * (j - 1.5) / (ny - 2)))
            cation = ScalarField(sim; κ = 0.05, reference = c₀, initial = init(1))
            anion = ScalarField(sim; κ = 0.05, Λ = 1 / 4, reference = c₀, initial = init(-1))
            poisson = PoissonSolver(sim; ε = 2λ^2 * c₀, wall_value = (i, j) -> j == 1 ? 1.0 : 0.5)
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
    end

    ## Kernels must not keep calls to other Julia functions (issue #91): the same check as test/qa on the
    ## CPU, here with the GPU compiler (its method overlays and inlining). Each backend package has its own
    ## path to GPUCompiler: `Metal.GPUCompiler`; `CUDA.CUDACore.GPUCompiler` since CUDA.jl 6 (before it
    ## `CUDA.GPUCompiler`).
    @testset "Kernel calls" begin
        test_kernel_calls(gpucompiler(Val(Symbol(BACKEND_NAME))), GPU)
    end

    @testset "Float64 を扱えないバックエンドではエラーになる" begin
        if BACKEND_NAME == "Metal"
            @test_throws Exception step!(Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.1),
                                                    T = Float64, backend = GPU))
        end
    end
end
