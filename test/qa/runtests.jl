# 静的解析と品質検査。JETが新しいJuliaを要求するので、本体のテストとは別の環境で動かす。
#
#     julia --project=test/qa test/qa/runtests.jl

using LatticeBoltzmann
using LatticeBoltzmann: pull, moments, collide, with_precision, SVector, StaticWalls, MovingWalls
using LatticeBoltzmann: esoteric_step!, OpenBoundaries, open_flag
using LatticeBoltzmann: scalar_stream_collide!, scalar_macroscopic!, ScalarBoundaries, UniformSource, NodeSource
using LatticeBoltzmann: phase_stream_collide!, phase_pull_sum!
using LatticeBoltzmann: poisson_apply, poisson_gradient
using LatticeBoltzmann: twophase_stream_collide!
using LatticeBoltzmann: adjoint_collide!, adjoint_stream!, stream_collide!, Brinkman, VELOCITY_BC, DENSITY_BC
using LatticeBoltzmann: InterpolatedAdjoint, adjoint_stream_interpolated!, adjoint_wall_distance!
using Test
using JET
using Aqua

# カーネルの中身(節点1つ分の更新)。`@kernel` の殻を除いた普通の関数として調べる。
# 壁が静止している場合と動く場合で pull の形が違うので、両方を調べる。
function node_update(walls, f, flags, ρ, u, lat, op, F, I)
    fl, δρ, v = LatticeBoltzmann.node_state(pull(walls, f, flags, u, lat, I), flags[I], ρ, u, lat, F, I)
    return collide(op, fl, δρ, v, lat, F)
end

# 格子と衝突演算子の組。central-moment と cumulant は、速度集合が直積の格子(D2Q9、D3Q27)だけ。
# 緩和率を既定の 1 以外にして、高次の項が定数として消えない形で調べる。
const CENTRAL_OPERATORS = (CentralMoment(τ = 0.8, ωb = 1.2, ωh = 0.9), Cumulant(τ = 0.8, ωb = 1.2, ωh = 0.9))
const NODE_UPDATE_CASES = [
    [(lat, op) for lat in (D2Q9(), D3Q19(), D3Q27()),
                   op in (BGK(τ = 0.8), TRT(τ = 0.8), Regularized(τ = 0.8), RecursiveRegularized(τ = 0.8))]...,
    [(lat, op) for lat in (D2Q9(), D3Q27()), op in CENTRAL_OPERATORS]...]

@testset "QA" begin
    @testset "Aqua" begin
        Aqua.test_all(LatticeBoltzmann)
    end

    @testset "JET: パッケージ全体" begin
        JET.test_package(LatticeBoltzmann; target_modules = (LatticeBoltzmann,))
    end

    @testset "JET: 節点更新 $(nameof(typeof(lat))) $(nameof(typeof(op))) $T $(nameof(typeof(walls)))" for
        (lat, op) in NODE_UPDATE_CASES,
        T in (Float32, Float64), walls in (StaticWalls(), MovingWalls(), OpenBoundaries())

        D, Q = spacedim(lat), nq(lat)
        dims = ntuple(_ -> 4, D)
        f = rand(T, dims..., Q)
        flags = zeros(UInt8, dims)
        flags[1] = 0x01
        u = zeros(T, dims..., D)
        ρ = ones(T, dims)
        F = zero(SVector{D,T})
        opT = with_precision(T, op)
        I = CartesianIndex(ntuple(_ -> 2, D))
        ## 開境界の経路は、開境界の節点そのもので確かめる
        walls isa OpenBoundaries && (flags[I] = open_flag(0x02, 2))

        ## 型が確定していて動的ディスパッチが無いこと
        @test_opt node_update(walls, f, flags, ρ, u, lat, opT, F, I)
        @test_call node_update(walls, f, flags, ρ, u, lat, opT, F, I)
        ## 精度が保たれ、アロケーションが無いこと
        @test node_update(walls, f, flags, ρ, u, lat, opT, F, I) isa NTuple{Q,T}
        node_update(walls, f, flags, ρ, u, lat, opT, F, I)
        @test (@allocated node_update(walls, f, flags, ρ, u, lat, opT, F, I)) == 0

        ## 配列をその場で書き換えるstreaming。偶数ステップと奇数ステップは別の関数になる
        for par in (Val(false), Val(true))
            @test_opt esoteric_step!(f, flags, ρ, u, lat, opT, F, walls, I, par)
            @test_call esoteric_step!(f, flags, ρ, u, lat, opT, F, walls, I, par)
            esoteric_step!(f, flags, ρ, u, lat, opT, F, walls, I, par)
            @test (@allocated esoteric_step!(f, flags, ρ, u, lat, opT, F, walls, I, par)) == 0
        end
    end

    @testset "JET: スカラーの節点更新 $(nameof(typeof(lat))) $T" for
        lat in (D2Q5(), D3Q7(), D2Q9(), D3Q19()), T in (Float32, Float64)

        D, Q = spacedim(lat), nq(lat)
        dims = ntuple(_ -> 4, D)
        g = rand(T, dims..., Q)
        gnew = similar(g)
        flags = zeros(UInt8, dims)
        flags[1] = 0x01
        u = rand(T, dims..., D) ./ 10
        φ = zeros(T, dims)
        ωs, ωa, φ₀ = T(0.7), T(1.6), T(1)
        I = CartesianIndex(ntuple(_ -> 2, D))

        @test_opt scalar_stream_collide!(gnew, g, flags, u, lat, ωs, ωa, φ₀, I)
        @test_call scalar_stream_collide!(gnew, g, flags, u, lat, ωs, ωa, φ₀, I)
        scalar_stream_collide!(gnew, g, flags, u, lat, ωs, ωa, φ₀, I)
        @test (@allocated scalar_stream_collide!(gnew, g, flags, u, lat, ωs, ωa, φ₀, I)) == 0
        @test_opt scalar_macroscopic!(φ, g, φ₀, lat, I)
        @test_call scalar_macroscopic!(φ, g, φ₀, lat, I)
        scalar_macroscopic!(φ, g, φ₀, lat, I)
        @test (@allocated scalar_macroscopic!(φ, g, φ₀, lat, I)) == 0

        ## With boundary conditions (every kind of node present) and sources
        kind = fill(LatticeBoltzmann.BC_NONE, dims)
        kind[1] = LatticeBoltzmann.BC_VALUE
        kind[2] = LatticeBoltzmann.BC_WALL
        kind[ntuple(_ -> 2, D)...] = LatticeBoltzmann.bc_open(LatticeBoltzmann.BC_INFLOW, velocities(lat)[2])
        kind[ntuple(_ -> 3, D)...] = LatticeBoltzmann.bc_open(LatticeBoltzmann.BC_OUTFLOW, velocities(lat)[3])
        bc = ScalarBoundaries(kind, rand(T, dims))
        for src in (nothing, UniformSource(T(1e-3)), NodeSource(rand(T, dims))), b in (nothing, bc),
            J in (I, CartesianIndex(ntuple(_ -> 3, D)))

            @test_opt scalar_stream_collide!(gnew, g, flags, u, lat, ωs, ωa, φ₀, b, src, J)
            @test_call scalar_stream_collide!(gnew, g, flags, u, lat, ωs, ωa, φ₀, b, src, J)
            scalar_stream_collide!(gnew, g, flags, u, lat, ωs, ωa, φ₀, b, src, J)
            @test (@allocated scalar_stream_collide!(gnew, g, flags, u, lat, ωs, ωa, φ₀, b, src, J)) == 0
        end
        for src in (UniformSource(T(1e-3)), NodeSource(rand(T, dims)))
            @test_opt scalar_macroscopic!(φ, g, flags, φ₀, src, lat, I)
            @test_call scalar_macroscopic!(φ, g, flags, φ₀, src, lat, I)
            scalar_macroscopic!(φ, g, flags, φ₀, src, lat, I)
            @test (@allocated scalar_macroscopic!(φ, g, flags, φ₀, src, lat, I)) == 0
        end
    end

    # 随伴の節点演算(手書きのVJP)。Enzyme 版は本体のテスト(test/adjoint.jl、test/porosity.jl)で調べる。
    # 多孔度つき(Brinkman)と、開境界の節点(速度、密度)も調べる。
    @testset "JET: 随伴の節点演算 $(nameof(typeof(lat))) $(nameof(typeof(op))) $T $case" for
        lat in (D2Q9(), D3Q19(), D3Q27()), op in (BGK(τ = 0.8), TRT(τ = 0.8)), T in (Float32, Float64),
        case in (:plain, :brinkman, :velocity_bc, :density_bc)

        D, Q = spacedim(lat), nq(lat)
        dims = ntuple(_ -> 4, D)
        f = rand(T, dims..., Q) ./ 10
        λ, μ = rand(T, dims..., Q), zeros(T, dims..., Q)
        flags = zeros(UInt8, dims)
        flags[1] = 0x01
        ρ, u = ones(T, dims), zeros(T, dims..., D)
        I = CartesianIndex(ntuple(_ -> 2, D))
        opT = case === :plain ? with_precision(T, op) : Brinkman(with_precision(T, op), fill(T(0.3), dims))
        gω, gF = zeros(T, dims..., length(relaxation_rates(opT))), zeros(T, dims..., D)
        gα = zeros(T, dims)
        open = case in (:velocity_bc, :density_bc)
        walls = open ? OpenBoundaries() : StaticWalls()
        if open
            flags[I] = open_flag(case === :velocity_bc ? VELOCITY_BC : DENSITY_BC, 2)
            opT.α[I] = 0
            u[I, 1] = T(0.02)
        end
        ## 開境界のある計算では外力はゼロ
        F = open ? zero(SVector{D,T}) : SVector{D,T}(ntuple(d -> T(0.01) * d, D))
        vjp = AnalyticVJP()
        ## 開境界の形では、ただの流体節点も調べる
        for J in (open ? (I, CartesianIndex(ntuple(_ -> 3, D))) : (I,))
            @test_opt adjoint_collide!(μ, gω, gF, gα, λ, f, flags, ρ, u, lat, opT, F, vjp, walls, J)
            @test_call adjoint_collide!(μ, gω, gF, gα, λ, f, flags, ρ, u, lat, opT, F, vjp, walls, J)
            adjoint_collide!(μ, gω, gF, gα, λ, f, flags, ρ, u, lat, opT, F, vjp, walls, J)
            @test (@allocated adjoint_collide!(μ, gω, gF, gα, λ, f, flags, ρ, u, lat, opT, F, vjp, walls, J)) == 0
        end
        @test_opt adjoint_stream!(λ, μ, flags, lat, I)
        @test_call adjoint_stream!(λ, μ, flags, lat, I)
        adjoint_stream!(λ, μ, flags, lat, I)
        @test (@allocated adjoint_stream!(λ, μ, flags, lat, I)) == 0

        ## 補間bounce-back(issue #51)。距離は 1/2 の前後を両方含む
        qw = T(0.3) .+ T(0.4) .* rand(T, dims..., Q)
        iw = InterpolatedAdjoint(qw)
        for J in (open ? (I, CartesianIndex(ntuple(_ -> 3, D))) : (I,))
            @test_opt adjoint_collide!(μ, gω, gF, gα, λ, f, flags, ρ, u, lat, opT, F, vjp, iw, J)
            @test_call adjoint_collide!(μ, gω, gF, gα, λ, f, flags, ρ, u, lat, opT, F, vjp, iw, J)
            adjoint_collide!(μ, gω, gF, gα, λ, f, flags, ρ, u, lat, opT, F, vjp, iw, J)
            @test (@allocated adjoint_collide!(μ, gω, gF, gα, λ, f, flags, ρ, u, lat, opT, F, vjp, iw, J)) == 0
        end
        @test_opt adjoint_stream_interpolated!(λ, μ, flags, qw, lat, I)
        @test_call adjoint_stream_interpolated!(λ, μ, flags, qw, lat, I)
        adjoint_stream_interpolated!(λ, μ, flags, qw, lat, I)
        @test (@allocated adjoint_stream_interpolated!(λ, μ, flags, qw, lat, I)) == 0
        gq = zeros(T, dims..., Q)
        @test_opt adjoint_wall_distance!(gq, μ, f, flags, qw, lat, I)
        @test_call adjoint_wall_distance!(gq, μ, f, flags, qw, lat, I)
        adjoint_wall_distance!(gq, μ, f, flags, qw, lat, I)
        @test (@allocated adjoint_wall_distance!(gq, μ, f, flags, qw, lat, I)) == 0
    end

    # 多孔度つきの節点更新。演算子を包んだ `Brinkman` から節点の演算子を取り出して衝突させる。
    @testset "JET: 多孔質の節点更新 $(nameof(typeof(lat))) $(nameof(typeof(op))) $T" for
        (lat, op) in NODE_UPDATE_CASES, T in (Float32, Float64)

        D, Q = spacedim(lat), nq(lat)
        dims = ntuple(_ -> 4, D)
        f = rand(T, dims..., Q) ./ 10
        fnew = similar(f)
        flags = zeros(UInt8, dims)
        flags[1] = 0x01
        u, ρ = zeros(T, dims..., D), ones(T, dims)
        F = SVector{D,T}(ntuple(d -> T(0.01) * d, D))
        b = Brinkman(with_precision(T, op), fill(T(0.3), dims))
        I = CartesianIndex(ntuple(_ -> 2, D))
        node = LatticeBoltzmann.local_collision(b, I)
        @test node isa BrinkmanNode{typeof(b.op),T} && isbits(node)
        @test_opt LatticeBoltzmann.local_collision(b, I)
        for walls in (StaticWalls(), MovingWalls(), OpenBoundaries())
            @test_opt stream_collide!(fnew, f, flags, ρ, u, lat, b, F, walls, I)
            @test_call stream_collide!(fnew, f, flags, ρ, u, lat, b, F, walls, I)
            stream_collide!(fnew, f, flags, ρ, u, lat, b, F, walls, I)
            @test (@allocated stream_collide!(fnew, f, flags, ρ, u, lat, b, F, walls, I)) == 0
            for par in (Val(false), Val(true))
                @test_opt esoteric_step!(f, flags, ρ, u, lat, b, F, walls, I, par)
                esoteric_step!(f, flags, ρ, u, lat, b, F, walls, I, par)
                @test (@allocated esoteric_step!(f, flags, ρ, u, lat, b, F, walls, I, par)) == 0
            end
        end
    end

    @testset "JET: node update with a per-node force $(nameof(typeof(lat))) $(nameof(typeof(op))) $T" for
        (lat, op) in NODE_UPDATE_CASES, T in (Float32, Float64)

        D, Q = spacedim(lat), nq(lat)
        dims = ntuple(_ -> 4, D)
        f = rand(T, dims..., Q) ./ 10
        fnew = similar(f)
        flags = zeros(UInt8, dims)
        flags[1] = 0x01
        u, ρ = zeros(T, dims..., D), ones(T, dims)
        F = LatticeBoltzmann.NodeForce{D,T}(rand(T, dims..., D) ./ 100)
        opT = with_precision(T, op)
        I = CartesianIndex(ntuple(_ -> 2, D))
        @test_opt LatticeBoltzmann.node_force(F, I)
        @test LatticeBoltzmann.node_force(F, I) isa SVector{D,T}
        for walls in (StaticWalls(), MovingWalls())
            @test_opt stream_collide!(fnew, f, flags, ρ, u, lat, opT, F, walls, I)
            @test_call stream_collide!(fnew, f, flags, ρ, u, lat, opT, F, walls, I)
            stream_collide!(fnew, f, flags, ρ, u, lat, opT, F, walls, I)
            @test (@allocated stream_collide!(fnew, f, flags, ρ, u, lat, opT, F, walls, I)) == 0
            for par in (Val(false), Val(true))
                @test_opt esoteric_step!(f, flags, ρ, u, lat, opT, F, walls, I, par)
                esoteric_step!(f, flags, ρ, u, lat, opT, F, walls, I, par)
                @test (@allocated esoteric_step!(f, flags, ρ, u, lat, opT, F, walls, I, par)) == 0
            end
        end
        @test_opt LatticeBoltzmann.macroscopic!(ρ, u, f, flags, lat, F, I)
        LatticeBoltzmann.macroscopic!(ρ, u, f, flags, lat, F, I)
        @test (@allocated LatticeBoltzmann.macroscopic!(ρ, u, f, flags, lat, F, I)) == 0
    end

    @testset "allocations of step! and set_force! with a per-node force" begin
        allocated(sim, n) = (step!(sim, n); @allocated step!(sim, n))
        for lat in (D2Q9(), D3Q19()), T in (Float32, Float64), streaming in (TwoGrid(), EsotericPull())
            D = spacedim(lat)
            dims = ntuple(_ -> 8, D)
            F = zeros(T, dims..., D)
            F[ntuple(_ -> Colon(), D)..., 1] .= T(1e-5)
            sim = Simulation(lat, dims; collision = TRT(ν = 0.1), T, streaming, force = F,
                             solid = (J...) -> J[end] == 1 || J[end] == 8)
            allocated(sim, 9)
            @test allocated(sim, 9) == 0
            ## An array of the simulation's own type is copied without allocating
            set_force!(sim, F)
            @test (@allocated set_force!(sim, F)) == 0
            macroscopic!(sim)
            @test (@allocated macroscopic!(sim)) < 2000
        end
    end

    @testset "多孔度つきの step! と随伴のアロケーション" begin
        allocated(sim, n) = (step!(sim, n); @allocated step!(sim, n))
        adjoint_allocated(ws, f) = (adjoint_step!(ws, f); @allocated adjoint_step!(ws, f))
        for lat in (D2Q9(), D3Q19()), T in (Float32, Float64), collision in (BGK(ν = 0.1), TRT(ν = 0.1))
            D = spacedim(lat)
            dims = ntuple(_ -> 8, D)
            wall(J...) = J[end] == 1 || J[end] == 8
            for streaming in (TwoGrid(), EsotericPull())
                sim = Simulation(lat, dims; collision, T, streaming, solid = wall, brinkman = 0.2,
                                 force = ntuple(d -> d == 1 ? 1e-5 : 0, D))
                allocated(sim, 9)
                @test allocated(sim, 9) == 0
                macroscopic!(sim)
                @test (@allocated macroscopic!(sim)) < 2000
            end
            ## 開境界つき(多孔度は開境界の節点を除いて入れる)
            sim = Simulation(lat, dims; collision, T, solid = wall,
                             brinkman = (J...) -> 1 < J[1] < 8 ? 0.2 : 0.0,
                             velocity_bc = (J...) -> J[1] == 1 && !wall(J...) ? ntuple(d -> d == 1 ? 0.01 : 0.0, D) : nothing,
                             density_bc = (J...) -> J[1] == 8 && !wall(J...) ? 1.0 : nothing)
            allocated(sim, 9)
            @test allocated(sim, 9) == 0
            ws = AdjointWorkspace(sim)
            @test ws.walls isa OpenBoundaries && size(ws.brinkman_field) == dims
            @test minimum(adjoint_allocated(ws, sim.f) for _ in 1:3) == 0
        end
    end

    @testset "随伴の1ステップのアロケーション" begin
        allocated(ws, f) = (adjoint_step!(ws, f); @allocated adjoint_step!(ws, f))
        for lat in (D2Q9(), D3Q19()), T in (Float32, Float64), collision in (BGK(ν = 0.1), TRT(ν = 0.1))
            D = spacedim(lat)
            sim = Simulation(lat, ntuple(_ -> 8, D); collision, T, solid = (I...) -> I[end] == 1,
                             force = ntuple(d -> d == 1 ? 1e-5 : 0, D))
            ws = AdjointWorkspace(sim)
            ## 最初の数回は、カーネルの初回実行に伴うアロケーションが混ざることがある
            @test minimum(allocated(ws, sim.f) for _ in 1:3) == 0
        end
    end

    @testset "ScalarField の step! のアロケーション" begin
        allocated(args...) = (step!(args...); @allocated step!(args...))
        for (lat, fluid) in ((D2Q5(), D2Q9()), (D3Q7(), D3Q19())), T in (Float32, Float64),
            Λ in (nothing, 1 / 4)

            D = spacedim(lat)
            dims = ntuple(_ -> 8, D)
            solid = (I...) -> I[end] == 1
            field = ScalarField(lat, dims; κ = 0.1, Λ, T, solid, velocity = ntuple(_ -> 0.02, D),
                                initial = (I...) -> I[1] / 8)
            allocated(field, 9)
            @test allocated(field, 9) == 0
            ## 速度場を配列で渡す形
            allocated(field, field.u, 3)
            @test allocated(field, field.u, 3) == 0
            ## 流体の計算から速度を受け取る形
            for streaming in (TwoGrid(), EsotericPull())
                sim = Simulation(fluid, dims; collision = TRT(ν = 0.1), T, solid, streaming,
                                 force = ntuple(d -> d == 1 ? 1e-5 : 0, D))
                coupled = ScalarField(sim; κ = 0.1, Λ, initial = (I...) -> I[1] / 8)
                step!(sim)
                allocated(coupled, sim)
                @test allocated(coupled, sim) == 0
            end
            ## With boundary conditions and a source (per node and uniform)
            for source in (0.1, zeros(dims))
                bcfield = ScalarField(lat, dims; κ = 0.1, Λ, T, solid, velocity = ntuple(_ -> 0.02, D),
                                      wall_value = (I...) -> 1.0, source,
                                      inflow = (I...) -> I[1] == 1 && I[end] > 1 ? 0.5 : nothing,
                                      outflow = (I...) -> I[1] == 8 && I[end] > 1)
                allocated(bcfield, 9)
                @test allocated(bcfield, 9) == 0
            end
        end
    end

    @testset "JET: Poisson node operations $(D)D $T" for D in (1, 2, 3), T in (Float32, Float64)
        dims = ntuple(_ -> 5, D)
        p = rand(T, dims)
        flags = zeros(UInt8, dims)
        flags[1] = 0x01
        flags[end] = 0x01
        kind = zeros(UInt8, dims)
        kind[1] = LatticeBoltzmann.PW_VALUE
        kind[end] = LatticeBoltzmann.PW_FLUX
        value, diag = rand(T, dims), fill(T(2D), dims)
        I = CartesianIndex(ntuple(_ -> 2, D))
        @test_opt poisson_apply(p, flags, diag, I)
        @test_call poisson_apply(p, flags, diag, I)
        poisson_apply(p, flags, diag, I)
        @test (@allocated poisson_apply(p, flags, diag, I)) == 0
        for dist in (nothing, fill(T(0.3), dims..., 2D)), J in (I, CartesianIndex(ntuple(_ -> 4, D)))
            @test_opt poisson_gradient(p, flags, kind, value, dist, T(0.5), J, 1)
            @test_call poisson_gradient(p, flags, kind, value, dist, T(0.5), J, D)
            @test poisson_gradient(p, flags, kind, value, dist, T(0.5), J, 1) isa T
            @test (@allocated poisson_gradient(p, flags, kind, value, dist, T(0.5), J, D)) == 0
        end
    end

    @testset "allocations of solve_poisson! and electric_field!" begin
        for (dims, kw) in (((16, 16), (; solid = (i, j) -> j == 1, wall_value = 0.0)), ((16, 16), (;)),
                           ((8, 8, 8), (; solid = (I...) -> I[3] == 1, wall_flux = 1e-3))),
            T in (Float32, Float64)

            s = PoissonSolver(dims; T, kw...)
            ψ, f = zeros(T, dims), rand(T, dims)
            E = zeros(T, dims..., length(dims))
            ## (the first two launches fill the kernel cache of the backend: warm up twice)
            solved(g) = (for _ in 1:2; fill!(ψ, 0); solve_poisson!(s, ψ, g); end;
                         fill!(ψ, 0); @allocated solve_poisson!(s, ψ, g))
            field() = (electric_field!(E, s, ψ); electric_field!(E, s, ψ); @allocated electric_field!(E, s, ψ))
            @test solved(f) == 0
            @test solved(T(1e-3)) == 0
            @test field() == 0
        end
    end

    @testset "JET: phase field の節点更新 $(nameof(typeof(lat))) $T 固体 = $(walls isa Val{true})" for
        lat in (D2Q9(), D2Q5(), D3Q19(), D3Q7(), D3Q27()), T in (Float32, Float64),
        walls in (Val(false), Val(true))

        D, Q = spacedim(lat), nq(lat)
        stencil = D == 2 ? D2Q9() : lat isa D3Q27 ? D3Q27() : D3Q19()
        dims = ntuple(_ -> 4, D)
        g = rand(T, dims..., Q)
        gnew = similar(g)
        flags = zeros(UInt8, dims)
        ## 固体のある形は、軸方向の隣と斜めの隣が固体の節点(折り返しの分岐を通る節点)で調べる
        if walls isa Val{true}
            flags[CartesianIndex(ntuple(d -> d == 1 ? 3 : 2, D))] = 0x01
            flags[CartesianIndex(ntuple(d -> d <= 2 ? 3 : 2, D))] = 0x01
        end
        u = rand(T, dims..., D) ./ 10
        φ = rand(T, dims)
        ωs, ωa, a = T(0.7), T(1.6), T(0.05)
        I = CartesianIndex(ntuple(_ -> 2, D))

        @test_opt phase_pull_sum!(φ, g, flags, lat, I)
        @test_call phase_pull_sum!(φ, g, flags, lat, I)
        phase_pull_sum!(φ, g, flags, lat, I)
        @test (@allocated phase_pull_sum!(φ, g, flags, lat, I)) == 0
        @test_opt phase_stream_collide!(gnew, g, φ, flags, u, lat, stencil, walls, ωs, ωa, a, I)
        @test_call phase_stream_collide!(gnew, g, φ, flags, u, lat, stencil, walls, ωs, ωa, a, I)
        phase_stream_collide!(gnew, g, φ, flags, u, lat, stencil, walls, ωs, ωa, a, I)
        @test (@allocated phase_stream_collide!(gnew, g, φ, flags, u, lat, stencil, walls, ωs, ωa, a, I)) == 0
    end

    @testset "PhaseField の step! のアロケーション" begin
        allocated(args...) = (step!(args...); @allocated step!(args...))
        for lat in (D2Q9(), D2Q5(), D3Q19(), D3Q7()), T in (Float32, Float64), Λ in (nothing, 1 / 12),
            solid in (nothing, (I...) -> I[end] == 1)

            D = spacedim(lat)
            dims = ntuple(_ -> 8, D)
            phase = PhaseField(lat, dims; mobility = 0.05, width = 3, Λ, T, solid,
                               velocity = ntuple(_ -> 0.02, D),
                               initial = (I...) -> interface_profile(2 - abs(I[1] - 4.5), 3))
            @test phase.walls === Val(solid !== nothing)
            allocated(phase, 9)
            @test allocated(phase, 9) == 0
            ## 速度場を配列で渡す形
            allocated(phase, phase.u, 3)
            @test allocated(phase, phase.u, 3) == 0
            ## 流体の計算から速度を受け取る形
            for streaming in (TwoGrid(), EsotericPull())
                sim = Simulation(D == 2 ? D2Q9() : D3Q19(), dims; collision = TRT(ν = 0.1), T, solid, streaming,
                                 force = ntuple(d -> d == 1 ? 1e-5 : 0, D))
                coupled = PhaseField(sim; mobility = 0.05, width = 3, Λ, lattice = lat,
                                     initial = (I...) -> interface_profile(2 - abs(I[1] - 4.5), 3))
                step!(sim)
                allocated(coupled, sim)
                @test allocated(coupled, sim) == 0
            end
        end
    end

    @testset "JET: 二相流の節点更新 $(nameof(typeof(lat))) $T $collision $interpolation $dg $pc 固体 = $(walls isa Val{true})" for
        lat in (D2Q9(), D3Q19(), D3Q27()), T in (Float32, Float64),
        (collision, interpolation, dg) in ((:trt, :dynamic, :log), (:bgk, :harmonic, :linear),
                                           (:regularized, :kinematic, :log), (:trt, :kinematic_harmonic, :log)),
        walls in (Val(true), Val(false)), pc in (:invariant, :force)

        D, Q = spacedim(lat), nq(lat)
        dims = ntuple(_ -> 4, D)
        tp = TwoPhase(lat, dims; density = (1000, 1), viscosity = (0.05, 0.1), surface_tension = 1e-3,
                      width = 3, mobility = 0.05, T, collision, interpolation, density_gradient = dg, pressure_coupling = pc,
                      gravity = ntuple(d -> 1e-6 * d, D), force = ntuple(d -> 1e-6, D),
                      velocity = ntuple(_ -> 0.02, D), solid = (I...) -> I[end] == 1,
                      phase = (I...) -> interface_profile(1 - abs(I[1] - 2.5), 3))
        prm, st = tp.parameters, tp.phase.stencil
        @test isbits(prm)
        g, gnew, p, pnew, ρ = tp.g, tp.gtmp, tp.p, tp.ptmp, tp.ρ
        u, φ, flags = tp.phase.u, tp.phase.φ, tp.phase.flags
        ## 壁に面した節点(勾配の差分が折り返しの分岐を通る)
        I = CartesianIndex(ntuple(_ -> 2, D))
        @test_opt twophase_stream_collide!(gnew, pnew, u, g, p, ρ, φ, flags, lat, st, walls, prm, I)
        @test_call twophase_stream_collide!(gnew, pnew, u, g, p, ρ, φ, flags, lat, st, walls, prm, I)
        twophase_stream_collide!(gnew, pnew, u, g, p, ρ, φ, flags, lat, st, walls, prm, I)
        @test (@allocated twophase_stream_collide!(gnew, pnew, u, g, p, ρ, φ, flags, lat, st, walls, prm, I)) == 0
        @test all(isfinite, gnew[I, :]) && isfinite(pnew[I])
    end

    @testset "TwoPhase の step! のアロケーション" begin
        allocated(args...) = (step!(args...); @allocated step!(args...))
        for lat in (D2Q9(), D3Q19(), D3Q27()), T in (Float32, Float64),
            collision in (:bgk, :trt, :regularized), solid in (nothing, (I...) -> I[end] == 1)

            D = spacedim(lat)
            tp = TwoPhase(lat, ntuple(_ -> 8, D); density = (100, 1), viscosity = (0.05, 0.1),
                          surface_tension = 1e-3, width = 3, mobility = 0.05, T, collision, solid,
                          gravity = ntuple(d -> d == D ? -1e-6 : 0, D),
                          phase = (I...) -> interface_profile(2 - abs(I[1] - 4.5), 3))
            @test tp.phase.walls === Val(solid !== nothing)
            allocated(tp, 9)
            @test allocated(tp, 9) == 0
        end
    end

    @testset "スポンジ層 $(nameof(typeof(lat))) $(nameof(typeof(op))) $T" for lat in (D2Q9(), D3Q19()),
        op in (BGK(τ = 0.8), TRT(τ = 0.8), Regularized(τ = 0.8), RecursiveRegularized(τ = 0.8)),
        T in (Float32, Float64)

        D = spacedim(lat)
        dims = ntuple(_ -> 8, D)
        I = CartesianIndex(ntuple(_ -> 2, D))
        lv = LatticeBoltzmann.LocalViscosity(with_precision(T, op), fill(T(2), dims))
        ## 節点ごとの演算子は元と同じ型で、取り出しにアロケーションが無い
        @test_opt LatticeBoltzmann.local_collision(lv, I)
        @test_call LatticeBoltzmann.local_collision(lv, I)
        @test LatticeBoltzmann.local_collision(lv, I) isa typeof(lv.op)
        @test (@allocated LatticeBoltzmann.local_collision(lv, I)) == 0
        ## 開境界と組み合わせた step!
        allocated(sim, n) = (step!(sim, n); @allocated step!(sim, n))
        wall(J...) = J[end] == 1 || J[end] == 8
        for streaming in (TwoGrid(), EsotericPull())
            sim = Simulation(lat, dims; collision = op, T, streaming, solid = wall,
                             sponge = sponge_layer(8, 4, 3),
                             velocity_bc = (J...) -> J[1] == 1 && !wall(J...) ?
                                           ntuple(d -> d == 1 ? 0.01 : 0.0, D) : nothing,
                             density_bc = (J...) -> J[1] == 8 && !wall(J...) ? 1.0 : nothing)
            allocated(sim, 9)
            @test allocated(sim, 9) == 0
        end
    end

    @testset "スポンジ層 $(nameof(typeof(lat))) $(nameof(typeof(op))) $T" for lat in (D2Q9(), D3Q27()),
        op in (CentralMoment(τ = 0.8), Cumulant(τ = 0.8)), T in (Float32, Float64)

        D = spacedim(lat)
        dims = ntuple(_ -> 8, D)
        I = CartesianIndex(ntuple(_ -> 2, D))
        lv = LatticeBoltzmann.LocalViscosity(with_precision(T, op), fill(T(2), dims))
        @test_opt LatticeBoltzmann.local_collision(lv, I)
        @test_call LatticeBoltzmann.local_collision(lv, I)
        @test LatticeBoltzmann.local_collision(lv, I) isa typeof(lv.op)
        @test (@allocated LatticeBoltzmann.local_collision(lv, I)) == 0
        allocated(sim, n) = (step!(sim, n); @allocated step!(sim, n))
        for streaming in (TwoGrid(), EsotericPull())
            sim = Simulation(lat, dims; collision = op, T, streaming, solid = (J...) -> J[end] == 1,
                             sponge = sponge_layer(8, 4, 3))
            allocated(sim, 9)
            @test allocated(sim, 9) == 0
        end
    end

    ## 乱流モデル。Smagorinsky は衝突演算子として節点更新にそのまま入る。WALE は節点ごとの演算子を
    ## `local_collision` で取り出す(速度の配列を読む)
    @testset "乱流モデル $(nameof(typeof(lat))) $(nameof(typeof(op))) $T" for (lat, op) in NODE_UPDATE_CASES,
        T in (Float32, Float64)

        D, Q = spacedim(lat), nq(lat)
        dims = ntuple(_ -> 4, D)
        f = rand(T, dims..., Q) ./ 100
        flags = zeros(UInt8, dims)
        flags[1] = 0x01
        u = rand(T, dims..., D) ./ 10
        ρ = ones(T, dims)
        F = SVector{D,T}(ntuple(d -> 1e-4 * d, D))
        I = CartesianIndex(ntuple(_ -> 2, D))
        sm = with_precision(T, Smagorinsky(op; C = 0.17))
        @test isbits(sm)
        for walls in (StaticWalls(), MovingWalls(), OpenBoundaries())
            @test_opt node_update(walls, f, flags, ρ, u, lat, sm, F, I)
            @test_call node_update(walls, f, flags, ρ, u, lat, sm, F, I)
            @test node_update(walls, f, flags, ρ, u, lat, sm, F, I) isa NTuple{Q,T}
            @test (@allocated node_update(walls, f, flags, ρ, u, lat, sm, F, I)) == 0
        end
        ## スポンジ層と重ねた形。節点ごとの演算子は Smagorinsky のまま
        lv = LatticeBoltzmann.LocalViscosity(sm, fill(T(2), dims))
        @test_opt LatticeBoltzmann.local_collision(lv, I)
        @test LatticeBoltzmann.local_collision(lv, I) isa typeof(sm)
        @test (@allocated LatticeBoltzmann.local_collision(lv, I)) == 0

        w = LatticeBoltzmann.attach_fields(with_precision(T, WALE(op; C = 0.5)), flags, u)
        opT = with_precision(T, op)
        for model in (w, LatticeBoltzmann.LocalViscosity(w, fill(T(2), dims)))
            @test_opt LatticeBoltzmann.local_collision(model, I)
            @test_call LatticeBoltzmann.local_collision(model, I)
            @test LatticeBoltzmann.local_collision(model, I) isa typeof(opT)
            LatticeBoltzmann.local_collision(model, I)
            @test (@allocated LatticeBoltzmann.local_collision(model, I)) == 0
        end
        @test LatticeBoltzmann.eddy_viscosity(w, I) isa T
        ## カーネルの中身ごと(節点の1ステップ)
        for par in (Val(false), Val(true)), model in (sm, w)
            @test_opt esoteric_step!(f, flags, ρ, u, lat, model, F, StaticWalls(), I, par)
            esoteric_step!(f, flags, ρ, u, lat, model, F, StaticWalls(), I, par)
            @test (@allocated esoteric_step!(f, flags, ρ, u, lat, model, F, StaticWalls(), I, par)) == 0
        end
    end

    @testset "乱流モデルの step! のアロケーション" begin
        allocated(sim, n) = (step!(sim, n); @allocated step!(sim, n))
        for Model in (Smagorinsky, WALE), lat in (D2Q9(), D3Q19(), D3Q27()), T in (Float32, Float64),
            streaming in (TwoGrid(), EsotericPull()), collision in (TRT(ν = 0.01), CENTRAL_OPERATORS[2]),
            sponge in (nothing, sponge_layer(8, 4, 3))

            lat isa D3Q19 && collision in CENTRAL_OPERATORS && continue
            D = spacedim(lat)
            for U in (0, 0.05)
                sim = Simulation(lat, ntuple(_ -> 8, D); collision = Model(collision), T, streaming, sponge,
                                 solid = (I...) -> I[end] == 1, force = ntuple(d -> d == 1 ? 1e-5 : 0, D),
                                 wall_velocity = (I...) -> (U, ntuple(_ -> 0, D - 1)...))
                allocated(sim, 9)
                @test allocated(sim, 9) == 0
            end
            ## 開境界
            wall(J...) = J[end] == 1 || J[end] == 8
            sim = Simulation(lat, ntuple(_ -> 8, D); collision = Model(collision), T, streaming, sponge,
                             solid = wall,
                             velocity_bc = (J...) -> J[1] == 1 && !wall(J...) ?
                                           ntuple(d -> d == 1 ? 0.01 : 0.0, D) : nothing,
                             density_bc = (J...) -> J[1] == 8 && !wall(J...) ? 1.0 : nothing)
            allocated(sim, 9)
            @test allocated(sim, 9) == 0
        end
    end

    @testset "領域分割した計算(1プロセスでの交換)" begin
        allocated(dsim, n) = (step!(dsim, n); @allocated step!(dsim, n))
        for lat in (D2Q9(), D3Q19()), T in (Float32, Float64), streaming in (TwoGrid(), EsotericPull())
            D = spacedim(lat)
            dsim = DistributedSimulation(lat, ntuple(_ -> 6, D); comm = LocalExchange(), halo = :all,
                                         collision = TRT(ν = 0.1), T, streaming, solid = (I...) -> I[end] == 1)
            ## カーネルの起動(KernelAbstractions の内側)は調べない
            @test_opt target_modules = (LatticeBoltzmann,) LatticeBoltzmann.exchange_halos!(dsim)
            @test_call target_modules = (LatticeBoltzmann,) LatticeBoltzmann.exchange_halos!(dsim)
            @test_opt target_modules = (LatticeBoltzmann,) step!(dsim, 3)
            allocated(dsim, 3)
            @test allocated(dsim, 3) == 0
        end
    end

    @testset "step! のアロケーション" begin
        ## 計測を関数に包み、同じ呼び出しで一度ウォームアップしてから測る
        allocated(sim, n) = (step!(sim, n); @allocated step!(sim, n))
        for lat in (D2Q9(), D3Q19(), D3Q27()), T in (Float32, Float64), U in (0, 0.05),
            streaming in (TwoGrid(), EsotericPull()),
            collision in (TRT(ν = 0.1), Regularized(ν = 0.1), RecursiveRegularized(ν = 0.1), CENTRAL_OPERATORS...)

            lat isa D3Q19 && collision in CENTRAL_OPERATORS && continue
            D = spacedim(lat)
            sim = Simulation(lat, ntuple(_ -> 8, D); collision, T, streaming,
                             solid = (I...) -> I[end] == 1,
                             wall_velocity = (I...) -> (U, ntuple(_ -> 0, D - 1)...))
            @test sim.moving_walls == (U != 0)
            ## 奇数回にして、偶数・奇数どちらのステップから始まる場合も通す
            allocated(sim, 9)
            @test allocated(sim, 9) == 0
        end
    end
end

# Kernels must not keep calls to other Julia functions (issue #91). Since KernelAbstractions 0.10 the CPU
# backend compiles kernels with GPUCompiler, so the IR checked here is the same kind as on a GPU (see
# kernel_calls.jl). GPUCompiler comes through KernelAbstractions, which is not a direct dependency here.
include("kernel_calls.jl")
@testset "Kernel calls (CPU)" begin
    test_kernel_calls(LatticeBoltzmann.KernelAbstractions.GPUCompiler, CPU())
end
