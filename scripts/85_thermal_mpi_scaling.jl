# # 熱流体(`ThermalFlow`)の分割実行の速さ
#
# 全体の格子を固定して、ランク数を変えたときの `ThermalFlow` の速さを測る。流れだけの
# `DistributedSimulation` と並べて、温度の halo 交換が増えた影響を見る。
#
# 1 回の実行が 1 つのランク数にあたる。1 ランク 1 スレッドで走らせる:
#
# ```julia
# using MPI
# for n in (1, 2, 4)
#     run(`$(MPI.mpiexec()) -n $n $(Base.julia_cmd()) -t 1 --project=scripts scripts/85_thermal_mpi_scaling.jl`)
# end
# ```

using MPI, LatticeBoltzmann

MPI.Init()
const comm = MPI.COMM_WORLD
const rank = MPI.Comm_rank(comm)

# 温度差のある密閉容器。流れの力は節点ごと(浮力のため)
function setup(lattice, dims)
    wall(I...) = any(d -> I[d] == 1 || I[d] == dims[d], eachindex(dims))
    D = length(dims)
    dsim = DistributedSimulation(lattice, dims; collision = TRT(ν = 0.02), solid = wall, force = (I...) -> nothing)
    tf = ThermalFlow(dsim; κ = 0.028, Λ = 1 / 4, gravity = ntuple(d -> d == D ? -1e-5 : 0.0, D), T_ref = 0.5,
                     boundaries = (((I...) -> I[1] == 1) => WallTemperature(1.0),
                                   ((I...) -> I[1] == dims[1]) => WallTemperature(0.0)))
    return dsim, tf
end

# 1 ステップあたりの時間から MLUPS を出す。5 回測って最も速いもの
function mlups(x, dims, n)
    step!(x, 2)
    best = Inf
    for _ in 1:5
        MPI.Barrier(comm)
        t = @elapsed step!(x, n)
        best = min(best, MPI.Allreduce(t, max, comm))
    end
    return prod(dims) * n / best / 1e6
end

# 1 ステップのうち、流れと温度それぞれの halo 交換の時間の割合(別に測る)
function exchange_share(x, dims, n, speed)
    MPI.Barrier(comm)
    t = @elapsed for _ in 1:n
        LatticeBoltzmann.exchange_halos!(x)
    end
    return MPI.Allreduce(t, max, comm) / n / (prod(dims) / speed / 1e6)
end

for (lattice, dims, n) in ((D2Q9(), (1024, 1024), 10), (D3Q19(), (96, 96, 96), 10))
    dsim, tf = setup(lattice, dims)
    thermal = mlups(tf, dims, n)
    share = exchange_share(tf.flow, dims, n, thermal), exchange_share(tf.field, dims, n, thermal)
    flow = mlups(dsim, dims, n)
    rank == 0 && println(MPI.Comm_size(comm), " ranks, ", nameof(typeof(lattice)), " ", join(dims, "×"), " Float32: ThermalFlow ",
                         round(thermal; digits = 1), " MLUPS, flow only ", round(flow; digits = 1),
                         " MLUPS, halo exchange of the flow ", round(100share[1]; digits = 1), " % and of the temperature ",
                         round(100share[2]; digits = 1), " % of a step")
end
