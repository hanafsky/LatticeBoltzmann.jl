# 領域分割と halo 交換(issue #44、#46)。
#
# (a) 1プロセスで走る単体テスト: 分割の計算、pack / unpack、自分自身との交換
#     (`LocalExchange()` と `halo = :all`。周期の折り返しを halo の交換で置き換えた計算が、
#     ふつうの `Simulation` とビット単位で一致すること)。
# (b) 複数ランクのテスト: test/mpi/ のスクリプトを `mpiexec` で起動する。MPI.jl が読み込めるときだけ。

using LatticeBoltzmann: Decomposition, block_range, global_index, window_size, interior, crossing_directions

include(joinpath(@__DIR__, "mpi", "cases.jl"))

@testset "領域分割と halo 交換(1プロセス)" begin
    @testset "ブロックの範囲" begin
        for N in 1:20, P in 1:min(N, 7)
            r = [block_range(N, P, c) for c in 0:P-1]
            @test first(r[1]) == 1 && last(r[end]) == N
            @test all(first(r[c+1]) == last(r[c]) + 1 for c in 1:P-1)
            @test maximum(length, r) - minimum(length, r) <= 1
        end
        dec = Decomposition((10, 7), (3, 1), (2, 0))
        @test dec.lo == (8, 1) && dec.n == (3, 7) && dec.halo == (1, 0)
        @test window_size(dec) == (5, 7)
        @test interior(dec) == CartesianIndices((2:4, 1:7))
        ## halo は全体の端で周期に折り返す
        @test global_index(dec, (1, 1)) == (7, 1)
        @test global_index(dec, (5, 7)) == (1, 7)
        @test_throws ArgumentError Decomposition((3, 3), (4, 1), (0, 0))
    end

    @testset "面を横切る方向" begin
        for (lat, M) in ((D2Q9(), 3), (D3Q19(), 5), (D3Q27(), 9))
            for d in 1:spacedim(lat), s in (-1, 1)
                dirs = crossing_directions(lat, d, s)
                @test length(dirs) == M
                @test all(velocities(lat)[q][d] == s for q in dirs)
            end
        end
    end

    @testset "自分自身との交換 $(nameof(typeof(lat))) $(nameof(typeof(streaming))) $(case.name)" for
        lat in (D2Q9(), D3Q19(), D3Q27()), streaming in (TwoGrid(), EsotericPull()),
        (k, case) in applicable_cases(lat, streaming)

        dims = distributed_dims(lat)
        ## 衝突演算子は、最初の題材ですべて、他の題材では BGK と TRT を調べる
        collisions = k == 1 ? distributed_collisions(lat) : distributed_collisions(lat)[1:2]
        for collision in collisions, T in (k == 1 || get(case, :float32, false) ? (Float64, Float32) : (Float64,))
            collision_applies(case, collision) || continue
            kw = (; collision, streaming, T, case.kw...)
            ref = Simulation(lat, dims; kw...)
            dsim = DistributedSimulation(lat, dims; comm = LocalExchange(), halo = :all, kw...)
            @test size(dsim.sim) == dims .+ 2
            ## 偶数・奇数のステップの後でビット一致(0.0 と -0.0 も区別する)
            for n in (2, 5)
                step!(ref, n)
                step!(dsim, n)
                solid = issolid(ref)
                @test gather(issolid, dsim) == solid
                @test bit_equal(gather(velocity, dsim), velocity(ref))
                @test bit_equal(gather(density, dsim), density(ref))
                @test bit_equal_fluid(gather(post_collision, dsim), post_collision(ref), solid)
                ## 1ブロックなので和の順も全体と同じで、力もビット一致する
                if haskey(case, :body) && streaming isa TwoGrid
                    @test isequal(wall_force(dsim, case.body), wall_force(ref, case.body))
                end
            end
        end
    end

    @testset "step! のアロケーション $(nameof(typeof(streaming)))" for streaming in (TwoGrid(), EsotericPull())
        dsim = DistributedSimulation(D3Q19(), (6, 5, 4); comm = LocalExchange(), halo = :all,
                                     collision = TRT(ν = 0.05), streaming, solid = (I...) -> I[end] == 1)
        ## Warm up, then take the minimum of a few measurements: the kernel launches allocate lazily
        ## at calls that depend on timing (see `min_allocated` in test/qa/runtests.jl)
        allocated(dsim, n) = (step!(dsim, n); step!(dsim, n); minimum(@allocated(step!(dsim, n)) for _ in 1:5))
        ## Julia 1.10 ではカーネルの起動に小さなアロケーションが残る(本体の step! のゼロアロケーションも
        ## QA(Julia 1.12)でだけ調べている)ので、新しい Julia でだけ調べる
        if VERSION >= v"1.11"
            @test allocated(dsim, 3) == 0
        end
    end

    @testset "壁の速度の入れ直し $(nameof(typeof(streaming)))" for streaming in (TwoGrid(), EsotericPull())
        dims = (9, 8)
        kw = (; collision = TRT(ν = 0.05), streaming, solid = (i, j) -> j == 1 || j == 8)
        ref = Simulation(D2Q9(), dims; kw...)
        dsim = DistributedSimulation(D2Q9(), dims; comm = LocalExchange(), halo = :all, kw...)
        @test !dsim.sim.moving_walls
        for n in 1:4
            lid = (i, j) -> j == 8 ? (0.05 * sin(0.3 * n), 0.0) : nothing
            set_wall_velocity!(ref, lid)
            set_wall_velocity!(dsim, lid)
            step!(ref)
            step!(dsim)
        end
        @test dsim.sim.moving_walls
        @test bit_equal(gather(velocity, dsim), velocity(ref))
        ## 値が有限でなければ、どこも書き換えずに例外
        @test_throws ArgumentError set_wall_velocity!(dsim, (i, j) -> j == 8 ? (NaN, 0.0) : nothing)
        @test bit_equal(gather(velocity, dsim), velocity(ref))
    end

    @testset "逆透過率の入れ直しと開境界に接する壁" begin
        dims = (13, 10)
        case = only(filter(c -> c.name == "多孔度", open_cases(D2Q9())))
        kw = (; collision = TRT(ν = 0.05), T = Float64, case.kw...)
        ref = Simulation(D2Q9(), dims; kw...)
        dsim = DistributedSimulation(D2Q9(), dims; comm = LocalExchange(), halo = :all, kw...)
        α = (i, j) -> 4 <= i <= 8 && 3 <= j <= 7 ? 0.5 : 0.0
        step!(ref, 3); step!(dsim, 3)
        set_inverse_permeability!(ref, α)
        set_inverse_permeability!(dsim, α)
        step!(ref, 3); step!(dsim, 3)
        @test bit_equal(gather(velocity, dsim), velocity(ref))
        @test bit_equal(gather(inverse_permeability, dsim), inverse_permeability(ref))
        ## 範囲外の値なら、どこも書き換えずに例外
        @test_throws r"0 ≤ α < 2" set_inverse_permeability!(dsim, (i, j) -> i == 6 && j == 5 ? 2.0 : 0.0)
        @test bit_equal(gather(inverse_permeability, dsim), inverse_permeability(ref))
        @test_throws r"size of brinkman" set_inverse_permeability!(dsim, zeros(3, 3))
        ## 開境界に接する壁は動かせない(単一領域と同じ検査が、内部の節点で働く)
        open = only(filter(c -> c.name == "開境界と障害物", open_cases(D2Q9())))
        dsim = DistributedSimulation(D2Q9(), dims; comm = LocalExchange(), halo = :all,
                                     collision = TRT(ν = 0.05), open.kw...)
        @test_throws r"touches a moving wall" set_wall_velocity!(dsim, (i, j) -> j == 10 ? (0.01, 0.0) : nothing)
        @test !dsim.sim.moving_walls
        ## 開境界から離れた障害物だけなら動かせる
        set_wall_velocity!(dsim, (i, j) -> j in 2:9 ? (0.0, 0.01) : nothing)
        @test dsim.sim.moving_walls
    end

    @testset "引数の検査" begin
        dims = (8, 8)
        ex = LocalExchange()
        @test_throws ArgumentError DistributedSimulation(D2Q9(), dims; comm = ex, collision = WALE(TRT(ν = 0.1)))
        ## 開境界の配置の誤り(内部の節点の法線が決まらない)は単一領域と同じく例外。halo では
        ## 例外にしないので、全体の端に接する開境界の節点(halo = :all では halo にも現れる)も通る
        wall = (i, j) -> j == 1 || j == 8
        @test_throws r"cannot determine the normal" DistributedSimulation(D2Q9(), dims; comm = ex, halo = :all,
            collision = TRT(ν = 0.1), solid = wall, velocity_bc = (i, j) -> i == 3 && !wall(i, j) ? (0.01, 0.0) : nothing)
        @test_throws r"cannot be combined with a body force" DistributedSimulation(D2Q9(), dims; comm = ex, halo = :all,
            collision = TRT(ν = 0.1), solid = (i, j) -> wall(i, j) || i == 8, force = (1e-5, 0),
            density_bc = (i, j) -> i == 1 && !wall(i, j) ? 1.0 : nothing)
        ## メッシュの形状と、全体と寸法の違う grid・brinkman
        tri = (LatticeBoltzmann.SVector(0.0, 0, 0), LatticeBoltzmann.SVector(1.0, 0, 0),
               LatticeBoltzmann.SVector(0.0, 1, 0))
        @test_throws r"SDF shape" DistributedSimulation(D3Q19(), (4, 4, 4); comm = ex, collision = TRT(ν = 0.1),
                                                          shape = TriangleMesh([tri]))
        @test_throws r"global lattice" DistributedSimulation(D2Q9(), dims; comm = ex, collision = TRT(ν = 0.1),
                                                         shape = Sphere((4.0, 4.0), 1.5), grid = Grid((10, 8)))
        @test_throws r"size of brinkman" DistributedSimulation(D2Q9(), dims; comm = ex, collision = TRT(ν = 0.1),
                                                              brinkman = zeros(4, 4))
        @test_throws r"together with shape" DistributedSimulation(D2Q9(), dims; comm = ex, collision = TRT(ν = 0.1),
                                                           grid = Grid(dims))
        @test_throws ArgumentError DistributedSimulation(D2Q9(), dims; comm = ex, collision = BGK(ν = 0.1),
                                                         procs = (2, 1))
        @test_throws ArgumentError DistributedSimulation(D2Q9(), dims; comm = ex, collision = BGK(ν = 0.1),
                                                         solid = falses(4, 4))
        @test_throws ArgumentError DistributedSimulation(D2Q9(), dims; comm = ex, collision = BGK(ν = 0.1),
                                                         procs = (1, 1, 1))
        ## 倍率を精度 T に丸めると 1 になるスポンジ層は、全体の計算と同じく無いものとして扱う
        kw = (; collision = TRT(ν = 0.1), T = Float32, sponge = (i, j) -> 1 + 1e-9)
        @test !(DistributedSimulation(D2Q9(), dims; comm = ex, halo = :all, kw...).sim.collision isa
                LatticeBoltzmann.LocalViscosity)
        @test !(Simulation(D2Q9(), dims; kw...).collision isa LatticeBoltzmann.LocalViscosity)
    end
end

# (b) 複数ランク。CI では少ない組(TRT、Float64)を 2 と 4 ランクで調べる。手元で全部の組を
# 調べるには LBM_MPI_FULL=1、ランク数は LBM_MPI_RANKS=2,3,4,8 のように指定する。
# MPICH は物理コア数を超えるランク数でもそのまま起動する(OpenMPI の --oversubscribe は要らない)。
@testset "複数ランク(mpiexec)" begin
    script = joinpath(@__DIR__, "mpi", "compare.jl")
    ranks = parse.(Int, split(get(ENV, "LBM_MPI_RANKS", "2,4"), ","))
    full = get(ENV, "LBM_MPI_FULL", "0") == "1"
    for n in ranks
        base = MPI.mpiexec()
        cmd = `$base -n $n $(Base.julia_cmd()) --startup-file=no -t 1 --project=$(Base.active_project()) $script`
        cmd = addenv(Cmd(cmd; env = base.env), "JULIA_NUM_THREADS" => "1", "LBM_MPI_FULL" => full ? "1" : "0")
        out = Pipe()
        proc = run(pipeline(cmd; stdout = out, stderr = out); wait = false)
        close(out.in)
        log = @async read(out, String)
        ## MPI の起動が止まったときに CI の時間を使い切らないよう、期限を設ける
        ## (2 ランクと 4 ランクの2回で、CI のジョブの残り時間に収まる長さ)
        finished = timedwait(() -> process_exited(proc), 480.0) == :ok
        if !finished
            kill(proc)
            timedwait(() -> process_exited(proc), 30.0) == :ok || kill(proc, 9)   # SIGKILL
        end
        ## 子プロセスが残ってパイプが閉じない場合にも止まらないよう、ログの読み取りにも期限を設ける
        text = timedwait(() -> istaskdone(log), 30.0) == :ok ? fetch(log) : "(ログを読み切れませんでした)"
        @test finished
        @test finished && success(proc)
        finished && success(proc) || print(text)
        for line in split(text, '\n')
            startswith(line, "ランク数") && println(line)
        end
    end
end
