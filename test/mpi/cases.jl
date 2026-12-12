# 分割した計算と全体の計算を比べる題材。test/mpi.jl(1プロセス)と test/mpi/compare.jl(複数ランク)
# の両方から読む。どれも全体の添字で与える関数だけで組む。

# 寸法は分割数で割り切れないものにしてある
distributed_dims(lat) = spacedim(lat) == 2 ? (13, 10) : (7, 6, 5)

function distributed_cases(lat)
    D = spacedim(lat)
    dims = distributed_dims(lat)
    n = dims[end]
    walls = (I...) -> I[end] == 1 || I[end] == n
    ## 円柱(球)の障害物と上下の壁
    obstacle = D == 2 ? ((i, j) -> (i - 5)^2 + (j - 5)^2 <= 4 || walls(i, j)) :
               ((i, j, k) -> (i - 3)^2 + (j - 3)^2 <= 2 || walls(i, j, k))
    ## 全体の端(周期の継ぎ目)と分割の境界に載る障害物。1つ目の軸の 1 番と、2分割したときの境界の
    ## 両側(13 節点なら 7|8、7 節点なら 4|5)の面の一部を固体にする
    b = last(LatticeBoltzmann.block_range(dims[1], 2, 0))
    edge = (I...) -> (I[1] in (1, b, b + 1) && 3 <= I[2] <= 5) || walls(I...)
    force = ntuple(d -> d == 1 ? 1e-5 : 0.0, D)
    tg = (I...) -> (0.02 * sin(2π * I[1] / dims[1]) * cos(2π * I[2] / dims[2]),
                    -0.02 * cos(2π * I[1] / dims[1]) * sin(2π * I[2] / dims[2]), ntuple(_ -> 0.0, D - 2)...)
    lid = (I...) -> I[end] == n ? (0.05, ntuple(_ -> 0.0, D - 1)...) : nothing
    return [
        (name = "障害物と外力", kw = (; solid = obstacle, force)),
        (name = "境界上の障害物", kw = (; solid = edge, force)),
        (name = "Taylor-Green", kw = (; velocity = tg)),
        (name = "動く壁", kw = (; solid = walls, wall_velocity = lid)),
        (name = "スポンジ層", kw = (; solid = obstacle, force, sponge = sponge_layer(dims[1], 3, 4))),
    ]
end

# 衝突演算子。central-moment と cumulant は D2Q9 と D3Q27 だけ
distributed_collisions(lat) = lat isa D3Q19 ? (BGK(ν = 0.05), TRT(ν = 0.05), Smagorinsky(TRT(ν = 0.05))) :
                              (BGK(ν = 0.05), TRT(ν = 0.05), Smagorinsky(TRT(ν = 0.05)), Cumulant(ν = 0.05))

# 各節点の衝突後の分布(節点..., Q)。streaming の方式によらず、節点ごとの値で比べる
function post_collision(sim::Simulation{D,Q}) where {D,Q}
    sz = size(sim.flags)
    f, flags = Array(sim.f), Array(sim.flags)
    A = Array{eltype(sim)}(undef, sz..., Q)
    for I in CartesianIndices(sz)
        fo = if sim.streaming isa TwoGrid
            ntuple(q -> f[I, q], Q)
        else
            ## 次のステップの偶奇で置き場所が決まる(esoteric.jl)
            LatticeBoltzmann.esoteric_own(f, flags, sim.lattice, I, Val(isodd(sim.nsteps)))
        end
        for q in 1:Q
            A[I, q] = fo[q]
        end
    end
    return A
end

# ビット単位の一致(`==` と違い、0.0 と -0.0 を区別する)。固体節点の分布は使われないので流体節点だけ比べる
bit_equal(a, b) = size(a) == size(b) && isequal(a, b)
function bit_equal_fluid(a::AbstractArray, b::AbstractArray, solid::AbstractArray{Bool,D}) where {D}
    size(a) == size(b) || return false
    return all(isequal(a[I, q], b[I, q]) for I in CartesianIndices(solid) if !solid[I] for q in axes(a, D + 1))
end
