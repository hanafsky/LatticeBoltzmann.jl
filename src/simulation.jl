"""
    AbstractStreaming

分布を隣の節点へ運ぶ方式。`Simulation` の `streaming` で選ぶ。
"""
abstract type AbstractStreaming end

"""
    TwoGrid()

分布の配列を2本持ち、一方から読んでもう一方に書く(既定)。
"""
struct TwoGrid <: AbstractStreaming end

"""
    EsotericPull()

分布の配列1本をその場で書き換える。分布に使うメモリが `TwoGrid` の半分になる。
結果は `TwoGrid` と丸め誤差の範囲で一致する。速度は単精度では `TwoGrid` と同程度、
CPUの倍精度では遅くなる(benchmark/mlups.jl)。
"""
struct EsotericPull <: AbstractStreaming end

"""
    Simulation(lattice, dims; collision, kwargs...)

格子 `lattice`、寸法 `dims` の計算を組み立てる。引数は緩い型で受け取り、
内部ではすべて精度 `T` の具体型に揃える。

# キーワード引数
- `collision`: 衝突演算子。`BGK(ν = 0.1)` や `TRT(ν = 0.1)` など(必須)
- `T = Float32`: 計算の精度
- `backend = CPU()`: KernelAbstractionsのバックエンド。`MetalBackend()` や `CUDABackend()` も渡せる
- `streaming = TwoGrid()`: streamingの方式。`EsotericPull()` でメモリを節約できる
- `force`: 一様な体積力。長さ `D` のタプルやベクトル
- `solid`: 固体節点。`Bool` の配列か、添字 `(i, j[, k])` を受けて `Bool` を返す関数
- `wall_velocity`: 固体節点の壁の速度。添字を受けて長さ `D` のタプルを返す関数
- `velocity_bc`: 速度を与える開境界。添字を受けて、境界の節点なら速度のタプル、
  そうでなければ `nothing` を返す関数
- `density_bc`: 密度を与える開境界。添字を受けて、境界の節点なら密度、そうでなければ
  `nothing` を返す関数。圧力は `p = (ρ - 1) / 3`
- `density = 1`: 初期密度。数か、添字を受ける関数
- `velocity`: 初期速度。添字を受けて長さ `D` のタプルを返す関数
- `nonequilibrium = true`: 初期速度の勾配から分布の非平衡部分を与えるか

領域の端は周期的につながる。周期でない境界は固体節点で作る。壁の位置は
固体節点と流体節点の中間になる。

構築直後の `density(sim)` と `velocity(sim)` は与えた初期場に一致し、`n` ステップ後には
時刻 `n` の場を返す。`nonequilibrium = true`(既定)では、初期速度の勾配(中心差分)から
分布の非平衡部分も与えるので、初期のせん断応力が初期速度場と整合する。`false` では
平衡分布だけで始める。

開境界(`velocity_bc`、`density_bc`)の節点は流体として扱われ、毎ステップ、与えた値に合うように
分布が作り直される(regularized境界条件)。開境界の節点は平らな面に並べ、面の片側だけが
流体になるようにする: 軸方向の隣に、ただの流体節点がちょうど1つ必要で、その向きが内向きの
法線になる。流入と流出を領域の両端に置けば、端の周期的なつながりは開境界で断ち切られる。
開境界は外力 `force` と併用できず、開境界に接する壁は静止していなければならない。
開境界の節点には初期場の非平衡部分を与えない。

壁が動くかどうかは構築時の `wall_velocity` で決まる。構築後に `sim.u` を書き換えて
壁を動かすことはできない。
"""
mutable struct Simulation{D,Q,T<:AbstractFloat,L<:AbstractLattice{D,Q},C<:AbstractCollision,
                          S<:AbstractStreaming,B,
                          AF<:AbstractArray{T},AG<:AbstractArray{UInt8,D},AR<:AbstractArray{T,D}}
    const lattice::L
    const collision::C
    const streaming::S
    const force::SVector{D,T}
    const backend::B
    f::AF
    ## `TwoGrid` の書き込み先。`EsotericPull` では使わないので長さ0
    ftmp::AF
    const flags::AG
    const ρ::AR
    const u::AF
    ## 動く壁があるか。構築時の壁の速度から決まり、カーネルの形を選ぶ(kernels.jl)。
    const moving_walls::Bool
    ## 開境界の節点があるか。あれば一般形のカーネルを使う
    const open_boundaries::Bool
    nsteps::Int
end

_at(x::Number, I) = x
_at(x::AbstractArray, I) = x[I]
_at(x, I) = x(Tuple(I)...)

function Simulation(lattice::AbstractLattice{D,Q}, dims; collision::AbstractCollision,
                    T::Type{<:AbstractFloat} = Float32, backend = CPU(),
                    streaming::AbstractStreaming = TwoGrid(),
                    force = ntuple(_ -> 0, Val(D)), solid = nothing, wall_velocity = nothing,
                    density = 1, velocity = nothing, nonequilibrium::Bool = true,
                    velocity_bc = nothing, density_bc = nothing) where {D,Q}
    length(dims) == D || throw(ArgumentError("dims の長さは格子の次元 $D と一致させてください"))
    length(force) == D || throw(ArgumentError("force の長さは格子の次元 $D と一致させてください"))
    sz = ntuple(d -> Int(dims[d]), Val(D))

    ## 初期場はホスト側で組み立ててからバックエンドに送る
    flags = fill(FLUID, sz)
    ρ = Array{T}(undef, sz)
    u = zeros(T, sz..., D)
    f = Array{T}(undef, sz..., Q)
    moving_walls = false
    for I in CartesianIndices(sz)
        issolid = solid !== nothing && _at(solid, I)
        ub = issolid || velocity_bc === nothing ? nothing : velocity_bc(Tuple(I)...)
        ρb = issolid || density_bc === nothing ? nothing : density_bc(Tuple(I)...)
        ub === nothing || ρb === nothing ||
            throw(ArgumentError("節点 $(Tuple(I)) に velocity_bc と density_bc の両方が指定されています"))
        ## 開境界の種別だけ先に入れ、法線は全節点の種別が決まってから求める
        ub === nothing || (flags[I] = VELOCITY_BC)
        ρb === nothing || (flags[I] = DENSITY_BC)
        ρ[I] = issolid ? one(T) : T(ρb === nothing ? _at(density, I) : ρb)
        v = if issolid
            wall_velocity === nothing ? nothing : wall_velocity(Tuple(I)...)
        elseif ub !== nothing
            ub
        else
            velocity === nothing ? nothing : velocity(Tuple(I)...)
        end
        vI = v === nothing ? zero(SVector{D,T}) : SVector{D,T}(v)
        u[I, :] .= vI
        if issolid
            flags[I] = SOLID
            moving_walls |= !iszero(vI)
            f[I, :] .= zero(T)
        else
            ## 分布は重みを引いた形で持つ(collision.jl)。偏差は与えられた型のまま引いてから丸める。
            f[I, :] .= equilibrium(T((ρb === nothing ? _at(density, I) : ρb) - 1), vI, lattice)
        end
    end
    open_boundaries = _set_normals!(flags, lattice)
    if open_boundaries
        ## 開境界の作り直しは外力を考慮していない
        iszero(SVector{D,T}(force)) || throw(ArgumentError(
            "開境界(velocity_bc、density_bc)と外力 force は併用できません"))
        _check_open_neighbors(flags, u, lattice)
    end

    op, F = with_precision(T, collision), SVector{D,T}(force)
    _to_postcollision!(f, u, flags, lattice, op, F, nonequilibrium && velocity !== nothing)
    return _simulation(lattice, op, streaming, F, backend, f, flags, ρ, u, moving_walls,
                       open_boundaries)
end

# 開境界の節点に内向きの法線を書き込む。開境界の節点が1つでもあれば `true` を返す。
# 法線は、軸方向の隣がただの流体節点である向き。ちょうど1つでなければ決められない。
function _set_normals!(flags::Array{UInt8,D}, lattice::AbstractLattice{D,Q}) where {D,Q}
    c = velocities(lattice)
    sz = size(flags)
    found = false
    for I in CartesianIndices(flags)
        kind = flags[I]
        (kind == VELOCITY_BC || kind == DENSITY_BC) || continue
        found = true
        ## 隣 I + c[q] は upstream(I, -c[q]) で、領域の端は周期で折り返す
        inward = [q for q in 2:Q if sum(abs, c[q]) == 1 && flags[upstream(I, -c[q], sz)] == FLUID]
        length(inward) == 1 || throw(ArgumentError(
            "開境界の節点 $(Tuple(I)) の法線が決まりません: 軸方向の隣にある流体節点が " *
            "$(length(inward)) 個です(ちょうど1個にしてください)"))
        flags[I] = open_flag(kind, inward[1])
    end
    return found
end

# 開境界の節点のまわりの配置を検査する。
# - 外向き(法線と逆向きの成分を持つ方向)の隣がただの流体だと、その流体節点が領域の端の周期を
#   越えて開境界の分布を読んでしまう。
# - 隣の壁が動いていると、壁の補正に使う密度に、領域の外から来る意味のない分布が混ざる。
function _check_open_neighbors(flags::Array{UInt8,D}, u, lattice::AbstractLattice{D,Q}) where {D,Q}
    c = velocities(lattice)
    sz = size(flags)
    for I in CartesianIndices(flags)
        t = flags[I]
        (t == FLUID || t == SOLID) && continue
        n = c[node_normal(t)]
        for q in 2:Q
            J = upstream(I, -c[q], sz)
            if sdot(c[q], n) < 0 && flags[J] == FLUID
                throw(ArgumentError("開境界の節点 $(Tuple(I)) の外側 $(Tuple(J)) が流体です。" *
                                    "開境界の面の片側だけが流体になるようにしてください"))
            end
            if flags[J] == SOLID && !iszero(view(u, J, :))
                throw(ArgumentError("開境界の節点 $(Tuple(I)) に動く壁 $(Tuple(J)) が接しています。" *
                                    "開境界に接する壁は静止させてください"))
            end
        end
    end
    return nothing
end

# 節点 `I` での速度の勾配 `g[a] = ∂u/∂x_a` を中心差分で求める。領域の端は周期で折り返す。
# 差分が固体節点にかかる方向は(壁の位置が半格子ずれていて差分が合わないので)ゼロとする。
function _velocity_gradient(u::Array{T}, flags::Array{UInt8,D}, I::CartesianIndex{D}) where {T,D}
    sz = size(flags)
    return ntuple(Val(D)) do a
        e = SVector{D,Int}(ntuple(d -> Int(d == a), Val(D)))
        Ip, Im = upstream(I, -e, sz), upstream(I, e, sz)
        if flags[Ip] != SOLID && flags[Im] != SOLID
            (node_velocity(u, Ip, T) - node_velocity(u, Im, T)) / 2
        else
            zero(SVector{D,T})
        end
    end
end

# 平衡分布で埋めた `f` を、内部で持つ形(時刻0の衝突後の分布)に直す。
#
# - 衝突は運動量を `F` だけ増やす。衝突後の運動量が `ρu + F/2` になるよう1次の項を足す。
#   こうすると `velocity(sim)` が構築直後に与えた速度を返す(kernels.jl の `macroscopic!`)。
# - `nonequilibrium` なら、Chapman-Enskog展開の1次の非平衡部分
#   `f¹_q = -3 τ w_q ρ (c_q c_q - I/3) : ∇u` を衝突させたもの `(1 - ω) f¹_q` を足す。
function _to_postcollision!(f::Array{T}, u::Array{T}, flags::Array{UInt8,D},
                            lattice::AbstractLattice{D,Q}, op, F::SVector{D,T},
                            nonequilibrium::Bool) where {T,D,Q}
    c, w = velocities(lattice), weights(lattice, T)
    ω = shear_relaxation(op)
    for I in CartesianIndices(flags)
        flags[I] == FLUID || continue
        ρI = node_density(f, I, Val(Q))
        g = nonequilibrium ? _velocity_gradient(u, flags, I) : ntuple(_ -> zero(SVector{D,T}), Val(D))
        divu = sum(ntuple(a -> g[a][a], Val(D)))
        for q in 1:Q
            cgc = sum(ntuple(a -> c[q][a] * sdot(c[q], g[a]), Val(D)))
            f[I, q] += w[q] * (3 * sdot(c[q], F) / 2 - (1 - ω) / ω * 3 * ρI * (cgc - divu / 3))
        end
    end
    return f
end

# 関数バリア: ここから先は型が確定している。
function _simulation(lattice::L, collision::C, streaming::S, force::SVector{D,T}, backend::B,
                     fh::Array{T}, flagsh::Array{UInt8,D}, ρh::Array{T,D},
                     uh::Array{T}, moving_walls::Bool,
                     open_boundaries::Bool) where {D,Q,T,L<:AbstractLattice{D,Q},C,S,B}
    fh = _layout(streaming, fh, lattice)
    f = KA.allocate(backend, T, size(fh))
    ftmp = KA.allocate(backend, T, _scratch_size(streaming, size(fh)))
    flags = KA.allocate(backend, UInt8, size(flagsh))
    ρ = KA.allocate(backend, T, size(ρh))
    u = KA.allocate(backend, T, size(uh))
    copyto!(f, fh)
    length(ftmp) == length(fh) && copyto!(ftmp, fh)
    copyto!(flags, flagsh)
    copyto!(ρ, ρh)
    copyto!(u, uh)
    return Simulation{D,Q,T,L,C,S,B,typeof(f),typeof(flags),typeof(ρ)}(
        lattice, collision, streaming, force, backend, f, ftmp, flags, ρ, u, moving_walls,
        open_boundaries, 0)
end

Base.size(sim::Simulation) = size(sim.flags)
Base.eltype(::Simulation{D,Q,T}) where {D,Q,T} = T

function Base.show(io::IO, sim::Simulation{D,Q,T}) where {D,Q,T}
    print(io, "Simulation(", nameof(typeof(sim.lattice)), ", ", join(size(sim), "×"), ", ", T,
          ", ", nameof(typeof(sim.collision)), ", ", nameof(typeof(sim.backend)),
          ", ", sim.nsteps, " steps)")
end

"""
    step!(sim, n = 1)

`n` ステップ進める。
"""
function step!(sim::Simulation, n::Integer = 1)
    n >= 0 || throw(ArgumentError("ステップ数は0以上にしてください: $n"))
    ## 壁の扱いは型で選ぶ。ここで分けておけば、その先は型が確定している。
    if sim.open_boundaries
        _step!(sim, OpenBoundaries(), Int(n))
    elseif sim.moving_walls
        _step!(sim, MovingWalls(), Int(n))
    else
        _step!(sim, StaticWalls(), Int(n))
    end
    return sim
end

# ホスト側で組んだ分布(節点ごとの衝突後の分布)を、streamingの方式が使う配置に直す。
_layout(::TwoGrid, fh, lattice) = fh
_layout(::EsotericPull, fh, lattice) = esoteric_layout(fh, lattice)
_scratch_size(::TwoGrid, sz) = sz
_scratch_size(::EsotericPull, sz) = map(_ -> 0, sz)

function _step!(sim::Simulation{D,Q,T,L,C,EsotericPull}, walls, n::Int) where {D,Q,T,L,C}
    kernel! = esoteric_step_kernel!(sim.backend)
    nd = size(sim.flags)
    for k in 0:n-1
        ## 偶奇は型で渡す。分岐して書くことで、どちらの呼び出しも型が確定する
        if isodd(sim.nsteps + k)
            kernel!(sim.f, sim.flags, sim.ρ, sim.u, sim.lattice, sim.collision, sim.force, walls,
                    Val(true);
                    ndrange = nd)
        else
            kernel!(sim.f, sim.flags, sim.ρ, sim.u, sim.lattice, sim.collision, sim.force, walls,
                    Val(false);
                    ndrange = nd)
        end
    end
    KA.synchronize(sim.backend)
    sim.nsteps += n
    return nothing
end

function _step!(sim::Simulation{D,Q,T,L,C,TwoGrid}, walls, n::Int) where {D,Q,T,L,C}
    kernel! = stream_collide_kernel!(sim.backend)
    nd = size(sim.flags)
    for _ in 1:n
        kernel!(sim.ftmp, sim.f, sim.flags, sim.ρ, sim.u, sim.lattice, sim.collision, sim.force,
                walls;
                ndrange = nd)
        sim.f, sim.ftmp = sim.ftmp, sim.f
    end
    KA.synchronize(sim.backend)
    sim.nsteps += n
    return nothing
end

"""
    macroscopic!(sim)

流体節点の密度と速度を計算して `sim.ρ` と `sim.u` に書き込む。
"""
function macroscopic!(sim::Simulation{D,Q,T,L,C,TwoGrid}) where {D,Q,T,L,C}
    macroscopic_kernel!(sim.backend)(sim.ρ, sim.u, sim.f, sim.flags, sim.lattice, sim.force;
                                     ndrange = size(sim.flags))
    KA.synchronize(sim.backend)
    return sim
end

function macroscopic!(sim::Simulation{D,Q,T,L,C,EsotericPull}) where {D,Q,T,L,C}
    kernel! = esoteric_macroscopic_kernel!(sim.backend)
    nd = size(sim.flags)
    if isodd(sim.nsteps)
        kernel!(sim.ρ, sim.u, sim.f, sim.flags, sim.lattice, sim.force, Val(true); ndrange = nd)
    else
        kernel!(sim.ρ, sim.u, sim.f, sim.flags, sim.lattice, sim.force, Val(false); ndrange = nd)
    end
    KA.synchronize(sim.backend)
    return sim
end

"""
    density(sim)

現在の密度場をホストの `Array` で返す。
"""
density(sim::Simulation) = Array(macroscopic!(sim).ρ)

"""
    velocity(sim)

現在の速度場をホストの `Array` で返す。形は `(格子寸法..., D)`。固体節点には壁の速度が入る。
"""
velocity(sim::Simulation) = Array(macroscopic!(sim).u)

"""
    issolid(sim)

固体節点を示す `Bool` 配列をホストの `Array` で返す。
"""
issolid(sim::Simulation) = Array(sim.flags) .== SOLID
