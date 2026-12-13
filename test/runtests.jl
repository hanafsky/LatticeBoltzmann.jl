using LatticeBoltzmann
using LatticeBoltzmann: equilibrium, moments, collide, with_precision
using LatticeBoltzmann: esoteric_step!, StaticWalls, MovingWalls, OpenBoundaries, open_flag, SVector
using Test

# 旧実装のテストはタグ v0.1.0 にある。

const LATTICES = (D2Q9(), D3Q19(), D3Q27())

# The suite is split into groups so that CI can run them in parallel (see .github/workflows/CI.yml).
# LBM_TEST_GROUP selects one group: "core", "physics" or "adjoint_mpi". Unset or "all" runs everything.
# Files that share helpers (validation.jl with regularized.jl and cumulant.jl, geometry_stl.jl with
# mesh_links.jl, scalar_boundaries.jl with electrokinetics.jl) must stay in the same group.
const TEST_GROUP = get(ENV, "LBM_TEST_GROUP", "all")
TEST_GROUP in ("all", "core", "physics", "adjoint_mpi") ||
    error("unknown LBM_TEST_GROUP = $(repr(TEST_GROUP)); use core, physics, adjoint_mpi or all")
ingroup(g) = TEST_GROUP == "all" || TEST_GROUP == g

# 平行平板間の流れ。最後の軸の両端を固体にし、壁は固体節点と流体節点の中間にある。
# 流路幅は H = n - 2、壁からの距離は y = j - 3/2。
function channel(lattice, n; kwargs...)
    D = spacedim(lattice)
    dims = (ntuple(_ -> 4, D - 1)..., n)
    wall = (I...) -> I[end] == 1 || I[end] == n
    return Simulation(lattice, dims; solid = wall, kwargs...)
end

# 読み書きした添字を記録する配列。その場で書き換えるstreamingで、節点どうしの読み書きが
# 重ならないことを確かめるのに使う。
struct Recording{T,N} <: AbstractArray{T,N}
    data::Array{T,N}
    reads::Vector{NTuple{N,Int}}
    writes::Vector{NTuple{N,Int}}
end
Recording(data::Array{T,N}) where {T,N} = Recording(data, NTuple{N,Int}[], NTuple{N,Int}[])
Base.size(A::Recording) = size(A.data)
Base.getindex(A::Recording{T,N}, I::Vararg{Int,N}) where {T,N} = (push!(A.reads, I); A.data[I...])
Base.setindex!(A::Recording{T,N}, v, I::Vararg{Int,N}) where {T,N} = (push!(A.writes, I); A.data[I...] = v)

# 流路中央の列の、最初の軸方向の速度分布。
function profile(sim)
    u = velocity(sim)
    D = ndims(u) - 1
    n = size(u, D)
    return [u[ntuple(_ -> 1, D - 1)..., j, 1] for j in 2:n-1]
end

if ingroup("core")
@testset "LatticeBoltzmann.jl" begin
    @testset "格子 $(nameof(typeof(lat)))" for lat in LATTICES
        D, Q = spacedim(lat), nq(lat)
        c, w = velocities(lat), weights(lat, Float64)
        @test length(c) == length(w) == Q
        @test sum(w) ≈ 1
        @test all(iszero, c[1])
        @test all(c[opposite(q)] == -c[q] for q in 1:Q)
        @test all(opposite(opposite(q)) == q for q in 1:Q)
        @test allunique(c)
        ## 2次までのモーメントの等方性(音速の2乗は1/3)
        @test all(abs(sum(w[q] * c[q][a] for q in 1:Q)) < 1e-15 for a in 1:D)
        @test all(sum(w[q] * c[q][a] * c[q][b] for q in 1:Q) ≈ (a == b) / 3 for a in 1:D, b in 1:D)
        ## 3次のモーメントは消える
        @test all(abs(sum(w[q] * c[q][a] * c[q][b] * c[q][d] for q in 1:Q)) < 1e-15
                  for a in 1:D, b in 1:D, d in 1:D)
        ## 4次のモーメントは等方的: Σ w c_a c_b c_d c_e = (δab δde + δad δbe + δae δbd) / 9
        δ(i, j) = i == j
        @test all(sum(w[q] * c[q][a] * c[q][b] * c[q][d] * c[q][e] for q in 1:Q) ≈
                  (δ(a, b) * δ(d, e) + δ(a, d) * δ(b, e) + δ(a, e) * δ(b, d)) / 9
                  for a in 1:D, b in 1:D, d in 1:D, e in 1:D)
        ## 奇数次のモーメントが厳密に消えるよう、重みは逆向きの対で等しい
        @test all(w[opposite(q)] == w[q] for q in 1:Q)
        ## 重みは有理数から作られ、精度を落としても和が1に保たれる
        @test weights(lat, Rational{Int}) isa NTuple{Q,Rational{Int}}
        @test sum(weights(lat, Rational{Int})) == 1
        @test weights(lat, Float32) isa NTuple{Q,Float32}
        @test sum(weights(lat, Float32)) ≈ 1
    end

    @testset "平衡分布と衝突 $(nameof(typeof(lat))) $T" for lat in LATTICES, T in (Float32, Float64)
        D, Q = spacedim(lat), nq(lat)
        V = LatticeBoltzmann.SVector{D,T}
        ρ = T(1.1)
        u = V(ntuple(d -> T(0.02) * d, D))
        zeroF = zero(V)
        ## 分布は重みを引いた形、密度は偏差 δρ = ρ - 1 で扱う
        feq = equilibrium(ρ - 1, u, lat)
        @test feq isa NTuple{Q,T}
        δρ2, u2 = moments(feq, lat, zeroF)
        @test 1 + δρ2 ≈ ρ
        @test u2 ≈ u
        ## 静止状態は厳密にゼロ
        @test all(iszero, equilibrium(zero(T), zero(V), lat))

        ## 平衡からずらした分布で、衝突が質量を保存し、運動量を外力の分だけ変えること
        fl = ntuple(q -> feq[q] * (1 + T(0.01) * T(sin(q))), Q)
        F = V(ntuple(d -> T(1e-3) / d, D))
        c = velocities(lat)
        for op in (BGK(τ = 0.8), TRT(τ = 0.8), TRT(ν = 0.05, Λ = 0.25))
            opT = with_precision(T, op)
            δρl, ul = moments(fl, lat, F)
            fo = collide(opT, fl, δρl, ul, lat, F)
            @test fo isa NTuple{Q,T}
            @test sum(fo) ≈ sum(fl)
            @test sum(fo[q] * c[q] for q in 1:Q) ≈ sum(fl[q] * c[q] for q in 1:Q) + F rtol = 100eps(T)
        end
    end

    @testset "衝突演算子の指定" begin
        @test viscosity(BGK(ν = 0.1)) ≈ 0.1
        @test viscosity(BGK(τ = 0.8)) ≈ 0.1
        @test viscosity(TRT(ν = 0.1)) ≈ 0.1
        trt = TRT(τ = 0.8)
        @test (1 / trt.ωp - 0.5) * (1 / trt.ωm - 0.5) ≈ 3 / 16
        @test_throws ArgumentError BGK()
        @test_throws ArgumentError BGK(ν = 0.1, τ = 0.8)
    end

    @testset "緩い型の入力から具体型へ" begin
        sim = Simulation(D2Q9(), [8, 8]; collision = BGK(ν = 1 // 10), force = [1e-5, 0])
        @test sim isa Simulation{2,9,Float32}
        @test isconcretetype(typeof(sim))
        @test sim.collision isa BGK{Float32}
        @test size(sim) == (8, 8)
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8, 8); collision = BGK(ν = 0.1))
        step!(sim, 3)
        @test sim.nsteps == 3
        @test sum(density(sim)) ≈ 64
    end

    @testset "Poiseuille $(nameof(typeof(lat))) $(nameof(typeof(op)))" for lat in LATTICES,
        op in (BGK(τ = 0.5 + sqrt(3 / 16)), TRT(τ = 0.8))

        ## Λ = 3/16 では放物線分布が丸め誤差まで再現される
        n, umax = 18, 0.05
        H = n - 2
        ν = viscosity(op)
        g = 8ν * umax / H^2
        force = (g, ntuple(_ -> 0, spacedim(lat) - 1)...)
        sim = channel(lat, n; collision = op, force, T = Float64)
        step!(sim, 12_000)
        y = (2:n-1) .- 1.5
        exact = @. g / (2ν) * y * (H - y)
        @test maximum(abs, profile(sim) .- exact) / umax < 1e-10
        @test sum(density(sim)[.!issolid(sim)]) ≈ count(!, issolid(sim))
    end

    @testset "Poiseuille 2次収束" begin
        ## Λ ≠ 3/16 では壁の位置がずれ、誤差は格子幅の2乗で減る
        errs = map((10, 18, 34)) do n
            H, umax, op = n - 2, 0.05, BGK(τ = 0.8)
            ν = viscosity(op)
            g = 8ν * umax / H^2
            sim = channel(D2Q9(), n; collision = op, force = (g, 0), T = Float64)
            step!(sim, 60 * H^2)
            y = (2:n-1) .- 1.5
            maximum(abs, profile(sim) .- @. g / (2ν) * y * (H - y)) / umax
        end
        @test 3.9 < errs[1] / errs[2] < 4.1
        @test 3.9 < errs[2] / errs[3] < 4.1
    end

    @testset "Couette $(nameof(typeof(lat)))" for lat in LATTICES
        ## 上の壁だけが動く。定常解は直線分布で、halfway bounce-backで厳密に再現される
        n, U = 18, 0.05
        H = n - 2
        D = spacedim(lat)
        lid = (I...) -> I[end] == n ? (U, ntuple(_ -> 0, D - 1)...) : ntuple(_ -> 0, D)
        sim = channel(lat, n; collision = TRT(τ = 0.8), wall_velocity = lid, T = Float64)
        step!(sim, 12_000)
        y = (2:n-1) .- 1.5
        @test maximum(abs, profile(sim) .- U .* y ./ H) / U < 1e-10
    end

    @testset "構築直後の場は与えた初期場" begin
        ## 外力があっても、非平衡部分を与えても、密度と速度は与えた値のまま
        N, k = 16, 2π / 16
        ρ0 = (i, j) -> 1 + 0.01 * cos(k * (i - 1))
        u0 = (i, j) -> (0.02 * sin(k * (j - 1)), 0.01 * cos(k * (i - 1)))
        for op in (BGK(ν = 0.1), TRT(ν = 0.1)), nonequilibrium in (true, false)
            sim = Simulation(D2Q9(), (N, N); collision = op, T = Float64, force = (1e-3, -2e-3),
                             density = ρ0, velocity = u0, nonequilibrium)
            @test sim.nsteps == 0
            @test density(sim) ≈ [ρ0(i, j) for i in 1:N, j in 1:N] rtol = 1e-13
            u = velocity(sim)
            @test u[:, :, 1] ≈ [u0(i, j)[1] for i in 1:N, j in 1:N] rtol = 1e-12
            @test u[:, :, 2] ≈ [u0(i, j)[2] for i in 1:N, j in 1:N] rtol = 1e-12
        end
    end

    @testset "EsotericPull は TwoGrid と一致 $(nameof(typeof(lat))) $(nameof(typeof(op))) U = $U" for
        lat in LATTICES, op in (BGK(τ = 0.9), TRT(τ = 0.8)), U in (0.0, 0.05)

        ## 格子に沿わない障害物のある流路。体積力で駆動し、上の壁を速度 U で動かす。
        ## 一様でない初期場から始め、偶数・奇数どちらのステップ数でも比べる
        D, n = spacedim(lat), 12
        dims = (ntuple(d -> 6 + d, D - 1)..., n)
        solid = (I...) -> I[end] == 1 || I[end] == n || sum(abs2, I .- 5) < 5
        make(streaming) = Simulation(lat, dims; collision = op, T = Float64, streaming, solid,
            force = ntuple(d -> d == 1 ? 1e-4 : -2e-5, D),
            wall_velocity = (I...) -> ntuple(d -> d == 1 && I[end] == n ? U : 0.0, D),
            density = (I...) -> 1 + 0.01 * sin(I[1]),
            velocity = (I...) -> ntuple(d -> 0.01 * cos(I[1] + d), D))
        a, b = make(TwoGrid()), make(EsotericPull())
        @test length(b.ftmp) == 0
        for nsteps in (0, 1, 2, 7, 40)
            step!(a, nsteps - a.nsteps)
            step!(b, nsteps - b.nsteps)
            @test velocity(b) ≈ velocity(a) rtol = 1e-12
            @test density(b) ≈ density(a) rtol = 1e-13
        end
    end

    @testset "EsotericPull の読み書きは節点間で重ならない $(nameof(typeof(lat))) $(nameof(typeof(walls))) P = $P" for
        lat in LATTICES, walls in (StaticWalls(), MovingWalls(), OpenBoundaries()), P in (false, true)

        ## 節点を1つずつ処理し、分布の配列のどこを読み書きしたかを記録する。並列に実行しても
        ## 安全であるためには、ある節点が書く場所を、別の節点が読んでも書いてもいけない
        D, Q = spacedim(lat), nq(lat)
        dims = ntuple(d -> 4 + d, D)
        flags = zeros(UInt8, dims)
        for I in CartesianIndices(dims)
            ## 壁、孤立した固体節点、周期境界をまたぐ流体をすべて含む配置
            (I[D] == 1 || sum(abs2, Tuple(I) .- 3) <= 1) && (flags[I] = 0x01)
        end
        u = zeros(dims..., D)
        u[flags .== 0x01, 1] .= 0.05
        ρ = ones(dims)
        if walls isa OpenBoundaries
            ## 速度境界と密度境界の節点を1つずつ置く(法線は格子速度2番)
            flags[CartesianIndex(ntuple(d -> d == D ? 2 : 1, D))] = open_flag(0x02, 2)
            flags[CartesianIndex(ntuple(d -> d == D ? 3 : 1, D))] = open_flag(0x03, 2)
        end
        f = Recording(0.01 .* rand(dims..., Q))
        op, F = with_precision(Float64, TRT(τ = 0.8)), zero(SVector{D,Float64})
        readers, writers = Dict{NTuple{D + 1,Int},Vector{Int}}(), Dict{NTuple{D + 1,Int},Vector{Int}}()
        for (node, I) in enumerate(CartesianIndices(dims))
            empty!(f.reads)
            empty!(f.writes)
            esoteric_step!(f, flags, ρ, u, lat, op, F, walls, I, Val(P))
            if flags[I] == 0x01
                ## 固体節点は、書くとしても自分の静止方向のスロットだけ
                @test all(==((Tuple(I)..., 1)), f.writes)
                walls isa StaticWalls || @test isempty(f.reads) && isempty(f.writes)
            else
                @test length(f.reads) == Q && allunique(f.reads)
                @test length(f.writes) == Q && allunique(f.writes)
            end
            foreach(loc -> push!(get!(readers, loc, Int[]), node), f.reads)
            foreach(loc -> push!(get!(writers, loc, Int[]), node), f.writes)
        end
        @test all(allequal, values(writers))
        @test all(loc -> all(==(writers[loc][1]), get(readers, loc, Int[])), keys(writers))
    end

    @testset "分布の配列の余白" begin
        pad, crowding = LatticeBoltzmann._storage_padding, LatticeBoltzmann._stream_crowding
        ## 面の大きさがキャッシュのウェイの倍数でなければ付けない。小さな計算にも付けない
        @test pad(D2Q9(), (1000, 1000), 4) == (0, 0)
        @test pad(D3Q19(), (100, 100, 100), 4) == (0, 0, 0)
        @test pad(D2Q9(), (8, 8), 8) == (0, 0)
        ## 2の冪の寸法では全部の流れが同じセットに重なる。余白で4本以下になる
        for (lat, dims, s) in ((D2Q9(), (1024, 1024), 4), (D2Q9(), (1024, 1024), 8),
                               (D3Q19(), (128, 128, 128), 4), (D3Q27(), (128, 128, 128), 8),
                               (D3Q19(), (96, 96, 96), 4), (D2Q9(), (1000, 1024), 4))
            p = pad(lat, dims, s)
            @test crowding(lat, dims, s)[1] > 8
            @test any(>(0), p) && all(in(0:4), p)
            @test crowding(lat, dims .+ p, s)[1] <= 4
        end
    end

    @testset "余白を付けた配列の中身" begin
        A = rand(Float32, 3, 4, 5)
        B = LatticeBoltzmann._padded(A, (2, 1))
        @test size(B) == (5, 5, 5)
        @test B[1:3, 1:4, :] == A
        @test iszero(B[4:5, :, :]) && iszero(B[:, 5:5, :])
        @test LatticeBoltzmann._padded(A, (0, 0)) === A
    end

    @testset "余白は結果を変えない $(nameof(typeof(lat))) $(nameof(typeof(streaming))) U = $U" for
        (lat, dims) in ((D2Q9(), (64, 64)), (D3Q19(), (16, 16, 16))),
        streaming in (TwoGrid(), EsotericPull()), U in (0.0, 0.05)

        ## 余白が付く寸法で、余白を取り除いた配列に差し替えた計算とビット単位で一致する
        D = spacedim(lat)
        make() = Simulation(lat, dims; collision = TRT(τ = 0.8), T = Float32, streaming,
            solid = (I...) -> I[end] == 1 || I[end] == dims[end] || sum(abs2, I .- 6) < 6,
            force = ntuple(d -> d == 1 ? 1e-4 : -2e-5, D),
            wall_velocity = (I...) -> ntuple(d -> d == 1 && I[end] == dims[end] ? U : 0.0, D),
            velocity = (I...) -> ntuple(d -> 0.01 * cos(I[1] + d), D))
        a, b = make(), make()
        @test size(a.f)[1:D] != dims && size(a.f, D + 1) == nq(lat)
        b.f = b.f[axes(b.flags)..., :]
        isempty(b.ftmp) || (b.ftmp = b.ftmp[axes(b.flags)..., :])
        for nsteps in (0, 1, 8)
            step!(a, nsteps - a.nsteps)
            step!(b, nsteps - b.nsteps)
            @test reinterpret(UInt32, velocity(a)) == reinterpret(UInt32, velocity(b))
            @test reinterpret(UInt32, density(a)) == reinterpret(UInt32, density(b))
        end
        if streaming isa TwoGrid && U == 0
            body = (I...) -> sum(abs2, I .- 6) < 6
            @test wall_force(a, body) == wall_force(b, body)
        end
    end

    @testset "ステップ数の検査 $(nameof(typeof(streaming)))" for streaming in (TwoGrid(), EsotericPull())
        sim = Simulation(D2Q9(), (4, 4); collision = BGK(ν = 0.1), streaming,
                         velocity = (i, j) -> (0.01 * i, 0.0))
        u0 = velocity(sim)
        @test step!(sim, 0) === sim
        @test step!(sim, UInt(0)).nsteps == 0
        @test_throws ArgumentError step!(sim, -1)
        @test sim.nsteps == 0
        @test velocity(sim) == u0
        @test step!(sim, UInt(3)).nsteps == 3
    end

    @testset "Float32" begin
        n, umax, op = 18, 0.05, TRT(τ = 0.8)
        H, ν = n - 2, viscosity(op)
        g = 8ν * umax / H^2
        sim = channel(D2Q9(), n; collision = op, force = (g, 0))
        step!(sim, 12_000)
        @test eltype(velocity(sim)) == Float32
        y = (2:n-1) .- 1.5
        ## 分布を重みを引いた形で持つので、単精度でも丸め誤差は 1e-4 を下回る
        @test maximum(abs, profile(sim) .- @. g / (2ν) * y * (H - y)) / umax < 1e-4

        ## 流速が小さくても丸め誤差が増えないこと: 同じ計算の倍精度との差で測る
        N, k = 32, 2π / 32
        tg(T, u0) = Float64.(velocity(step!(Simulation(D2Q9(), (N, N); collision = BGK(ν = 0.05), T,
            velocity = (i, j) -> (-u0 * cos(k * (i - 1)) * sin(k * (j - 1)),
                                  u0 * sin(k * (i - 1)) * cos(k * (j - 1)))), N^2 ÷ 4)))
        for u0 in (1e-2, 1e-4)
            u32, u64 = tg(Float32, u0), tg(Float64, u0)
            @test sqrt(sum(abs2, u32 .- u64) / sum(abs2, u64)) < 1e-4
        end
    end
end
end # ingroup("core")

if ingroup("core")
    include("validation.jl")
    include("open_boundaries.jl")
    include("geometry_sdf.jl")
    include("geometry_stl.jl")
    include("geometry_fixture.jl")
    include("interpolated.jl")
    include("vtk.jl")
    include("moving_walls.jl")
    include("mesh_links.jl")
    include("scalar.jl")
    include("scalar_boundaries.jl")
    include("poisson.jl")
    include("electrokinetics.jl")
    include("regularized.jl")
    include("cumulant.jl")
    include("sponge.jl")
    include("units.jl")
    include("units_unitful.jl")   # after units.jl, which runs without Unitful loaded
    include("skills.jl")
    include("readme.jl")
end
if ingroup("physics")
    include("phasefield.jl")
    include("twophase.jl")
    include("turbulence.jl")
    include("porosity.jl")
    include("force_field.jl")
    include("reference.jl")
    include("kolmogorov.jl")
end
if ingroup("adjoint_mpi")
    include("adjoint.jl")
    include("parameter_identification.jl")
    include("checkpointing.jl")
    include("learned.jl")
    include("topology.jl")
    include("shape.jl")
end

# MPI は弱い依存。読み込めれば領域分割と halo 交換(パッケージ拡張 LatticeBoltzmannMPIExt)を調べる。
# `Pkg.test` では `[extras]` から入る。CI では読み込めなければ失敗にする。
const HAS_MPI = try
    @eval using MPI
    true
catch
    false
end
if !ingroup("adjoint_mpi")
    # the MPI tests belong to the adjoint_mpi group
elseif HAS_MPI
    include("mpi.jl")
elseif get(ENV, "CI", "false") == "true"
    @test HAS_MPI
end
