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
        (name = "障害物と外力", kw = (; solid = obstacle, force), body = obstacle),
        (name = "境界上の障害物", kw = (; solid = edge, force)),
        (name = "Taylor-Green", kw = (; velocity = tg)),
        (name = "動く壁", kw = (; solid = walls, wall_velocity = lid)),
        (name = "スポンジ層", kw = (; solid = obstacle, force, sponge = sponge_layer(dims[1], 3, 4))),
        ## Per-node force given with global indices (issue #101)
        (name = "per-node force", kw = (; solid = obstacle,
                                         force = (I...) -> ntuple(d -> d == 1 ? 1e-5 * (1 + sin(2π * I[2] / dims[2])) :
                                                                  d == 2 ? 1e-6 * cos(2π * I[1] / dims[1]) : 0.0, D))),
        open_cases(lat)...,
    ]
end

# 開境界のある題材(issue #78)。1つ目の軸の両端に流入(速度)と流出(密度)、最後の軸の両端に壁。
# 分割する軸が開境界に垂直な場合(1つ目の軸)と平行な場合(他の軸)の両方が、compare.jl の分割数の
# 選び方に入る。`twogrid = true` の題材は補間 bounce-back なので `TwoGrid` だけで調べる。
# `body` があれば `wall_force` も比べる。
function open_cases(lat)
    D = spacedim(lat)
    dims = distributed_dims(lat)
    nx, n = dims[1], dims[end]
    wall = (I...) -> I[end] == 1 || I[end] == n
    ## 流入は壁の間の放物線(壁の位置は節点の中間)
    profile = (I...) -> 0.02 * 4 * (I[end] - 1.5) * (n - 0.5 - I[end]) / (n - 2)^2
    inflow = (I...) -> I[1] == 1 && !wall(I...) ? (profile(I...), ntuple(_ -> 0.0, D - 1)...) : nothing
    outflow = (I...) -> I[1] == nx && !wall(I...) ? 1.0 + 1e-4 * I[2] : nothing
    ## 初期場は流入と同じ流れ
    init = (I...) -> (wall(I...) ? 0.0 : profile(I...), ntuple(_ -> 0.0, D - 1)...)
    open = (; solid = wall, velocity_bc = inflow, density_bc = outflow, velocity = init)
    obstacle = D == 2 ? ((i, j) -> (i - 6)^2 + (j - 5)^2 <= 3 || wall(i, j)) :
               ((i, j, k) -> (i - 4)^2 + (j - 3)^2 <= 1 || wall(i, j, k))
    cylinder = (I...) -> obstacle(I...) && !wall(I...)
    ## 形状は原点と間隔が2進で割り切れない格子に置く(窓の座標の丸めが全体と同じかを調べる)
    h = 0.1
    origin = D == 2 ? (0.03, -0.07) : (0.03, -0.07, 0.011)
    grid = Grid(dims; origin, spacing = h)
    node = (x...) -> ntuple(d -> origin[d] + (x[d] - 0.5) * h, D)
    shape = D == 2 ? Sphere(node(6.3, 5.4), 1.7h) : Sphere(node(4.2, 3.3, 3.1), 1.05h)
    near = (I...) -> 3 <= I[1] <= nx - 2 && !wall(I...)
    ## 全体の端(周期の継ぎ目)にまたがる形状。halo の節点の座標が、折り返した先の節点の座標になるかを調べる
    seam = D == 2 ? Sphere(node(1.2, 4.6), 1.6h) : Sphere(node(1.2, 3.4, 3.0), 1.2h)
    force = ntuple(d -> d == 1 ? 1e-5 : 0.0, D)
    return [
        (name = "開境界と障害物", kw = (; open..., solid = obstacle), body = cylinder),
        (name = "開境界と補間bounce-back", kw = (; open..., shape, grid), body = near, twogrid = true,
         float32 = true),
        (name = "継ぎ目の形状(補間)", kw = (; solid = wall, shape = seam, grid, force),
         body = (I...) -> !wall(I...), twogrid = true),
        (name = "継ぎ目の形状(halfway)", kw = (; solid = wall, shape = seam, grid, force, interpolated = false)),
        (name = "開境界とスポンジ層", kw = (; open..., solid = obstacle, sponge = sponge_layer(nx, 3, 4)),
         body = cylinder),
        (name = "多孔度", kw = (; open..., brinkman = (I...) -> obstacle(I...) && !wall(I...) ? 0.3 : 0.0)),
    ]
end

# この streaming で調べる題材と、その番号(最初の題材だけ衝突演算子をすべて調べる)
case_applies(case, streaming) = !(get(case, :twogrid, false) && streaming isa EsotericPull)
applicable_cases(lat, streaming) =
    [(k, case) for (k, case) in enumerate(distributed_cases(lat)) if case_applies(case, streaming)]
# Whether the collision operator applies to this case (porosity cannot be combined with WALE)
collision_applies(case, collision) =
    !(haskey(case.kw, :brinkman) && LatticeBoltzmann.turbulence_model(collision) isa WALE)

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
