# 複数ランクで分割した計算を、ランク 0 で全体を1つの `Simulation` で進めた計算と比べる(issue #46)。
#
#     mpiexec -n 4 julia --project=<環境> test/mpi/compare.jl
#
# test/mpi.jl がこのスクリプトを `mpiexec` で起動する。一致しない組があれば終了コード 1 で終わる。
# 分割数は既定(`MPI.Dims_create`)のほか、1つの軸だけを分ける形も試す(1ランクあたり1〜2節点
# しかない極端な分割になる)。

using MPI
using LatticeBoltzmann

MPI.Init()
const comm = MPI.COMM_WORLD
const rank = MPI.Comm_rank(comm)
const nranks = MPI.Comm_size(comm)

include(joinpath(@__DIR__, "cases.jl"))

# LBM_MPI_FULL=1 ですべての組、それ以外は少ない組(CI 用)
const FULL = get(ENV, "LBM_MPI_FULL", "1") == "1"

# CI の少ない組で調べる開境界の題材(issue #78)。コア数の少ない macOS の CI でも4ランクの時間に収まるよう、
# D2Q9 は TwoGrid のすべてと EsotericPull の1つ、D3Q19 は TwoGrid の2つ、D3Q27 は調べない
function in_ci_subset(lat, streaming, case)
    case.name in map(c -> c.name, open_cases(lat)) || return true
    lat isa D2Q9 && return streaming isa TwoGrid || case.name == "開境界と障害物"
    lat isa D3Q19 && return streaming isa TwoGrid && case.name in ("開境界と障害物", "開境界と補間bounce-back")
    return false
end

# 試す分割数。寸法を超える分割数は除く
function procs_choices(lat)
    D = spacedim(lat)
    dims = distributed_dims(lat)
    choices = [Tuple(MPI.Dims_create(nranks, zeros(Int, D)))]
    for d in 1:D
        push!(choices, ntuple(e -> e == d ? nranks : 1, D))
    end
    choices = unique(filter(p -> all(p .<= dims), choices))
    return FULL ? choices : choices[1:min(2, end)]
end

# 力の総和の、全体の計算との相対差の上限。ランクごとの和を足すので加算の順が変わる。
# 倍精度の和で、測った差は(compare の出力の「力の相対差の最大」)これより何桁も小さい
const FORCE_RTOL = 1e-12
const MAX_FORCE_DIFF = Ref(0.0)

function compare(lat, streaming, case, collision, T, procs)
    dims = distributed_dims(lat)
    kw = (; collision, streaming, T, case.kw...)
    dsim = DistributedSimulation(lat, dims; procs, kw...)
    ref = rank == 0 ? Simulation(lat, dims; kw...) : nothing
    ok = true
    ## 偶数・奇数のステップの後で比べる
    for n in (2, 5)
        step!(dsim, n)
        u, ρ, s, f = gather(velocity, dsim), gather(density, dsim), gather(issolid, dsim),
                     gather(post_collision, dsim)
        withforce = haskey(case, :body) && streaming isa TwoGrid
        F = withforce ? wall_force(dsim, case.body) : nothing
        ## どのランクも同じ力を受け取る
        sameforce = !withforce || MPI.Allreduce(Vector(F), max, comm) == MPI.Allreduce(Vector(F), min, comm)
        rank == 0 || continue
        step!(ref, n)
        if withforce
            Fref = wall_force(ref, case.body)
            rel = maximum(abs, F - Fref) / max(maximum(abs, Fref), floatmin(Float64))
            MAX_FORCE_DIFF[] = max(MAX_FORCE_DIFF[], rel)
            if !(rel <= FORCE_RTOL && sameforce)
                println("力の不一致: ", nameof(typeof(lat)), " ", case.name, " ", nameof(typeof(collision)), " ",
                        T, " procs = ", procs, " 相対差 ", rel, " ランク間で同じ ", sameforce)
                ok = false
            end
        end
        uref, ρref, solid = velocity(ref), density(ref), issolid(ref)
        same = s == solid && bit_equal(u, uref) && bit_equal(ρ, ρref) &&
               bit_equal_fluid(f, post_collision(ref), solid)
        if !same
            println("不一致: ", nameof(typeof(lat)), " ", nameof(typeof(streaming)), " ", case.name, " ",
                    nameof(typeof(collision)), " ", T, " procs = ", procs, " ステップ ", ref.nsteps,
                    " 速度の差の最大 ", maximum(abs, u - uref), " 密度の差の最大 ", maximum(abs, ρ - ρref))
        end
        ok &= same
    end
    return ok
end

# 1つのランクだけで検査に失敗しても、すべてのランクが例外を投げ(集団通信で止まらない)、
# どのランクも書き換えないこと
function collective_failures()
    ok = true
    dims = distributed_dims(D2Q9())
    nx, n = dims
    procs = (nranks, 1)
    ## 構築: 開境界の節点の法線が決まらない(最後のランクの内部の節点だけ)
    wall = (i, j) -> j == 1 || j == n
    bad_bc = (i, j) -> i == nx - 1 && !wall(i, j) ? 1.0 : nothing
    threw = try
        DistributedSimulation(D2Q9(), dims; procs, collision = TRT(ν = 0.05), solid = wall, density_bc = bad_bc)
        false
    catch e
        e isa ArgumentError
    end
    ok &= MPI.Allreduce(threw, &, comm)
    ## 逆透過率の入れ直し: 範囲外の値は最初のランクの内部の節点だけ
    dsim = DistributedSimulation(D2Q9(), dims; procs, collision = TRT(ν = 0.05), T = Float64, solid = wall,
                                 brinkman = 0.1)
    before = local_field(inverse_permeability, dsim)
    threw = try
        set_inverse_permeability!(dsim, (i, j) -> i == 3 && j == 3 ? 2.0 : 0.3)
        false
    catch e
        e isa ArgumentError
    end
    ok &= MPI.Allreduce(threw && local_field(inverse_permeability, dsim) == before, &, comm)
    return ok
end

let total = 0, failed = 0
    t0 = time()
    ok = collective_failures()
    total += 1
    failed += !ok
    rank == 0 && !ok && println("不一致: 1つのランクだけの検査の失敗が、すべてのランクの例外にならない")
    for lat in (D2Q9(), D3Q19(), D3Q27()), streaming in (TwoGrid(), EsotericPull()),
        (k, case) in applicable_cases(lat, streaming)

        FULL || in_ci_subset(lat, streaming, case) || continue
        collisions = !FULL ? (TRT(ν = 0.05),) :
                     k == 1 ? distributed_collisions(lat) : distributed_collisions(lat)[1:2]
        types = FULL && (k == 1 || get(case, :float32, false)) ? (Float64, Float32) : (Float64,)
        for procs in procs_choices(lat), collision in collisions, T in types
            collision_applies(case, collision) || continue
            ok = compare(lat, streaming, case, collision, T, procs)
            total += 1
            failed += !ok
        end
    end
    ## MPI を通した step! のアロケーション(MPI.jl の呼び出し由来の分を測る。合否には使わない)
    for streaming in (TwoGrid(), EsotericPull())
        dsim = DistributedSimulation(D3Q19(), (8, 6, 5); collision = TRT(ν = 0.05), streaming,
                                     solid = (I...) -> I[end] == 1)
        step!(dsim, 3)
        bytes = MPI.Allreduce(@allocated(step!(dsim, 3)), max, comm)
        rank == 0 && println("step! のアロケーション(", nameof(typeof(streaming)), "、3 ステップ、",
                             "ランクの最大): ", bytes, " バイト")
    end
    failed = MPI.Bcast(failed, 0, comm)
    if rank == 0
        println("ランク数 ", nranks, ": ", total, " 組のうち ", total - failed, " 組がビット一致 (",
                round(time() - t0; digits = 1), " 秒)、力の相対差の最大 ", MAX_FORCE_DIFF[])
    end
    MPI.Barrier(comm)
    exit(failed == 0 ? 0 : 1)
end
