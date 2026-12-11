"""
    Simulation(lattice, dims; collision, kwargs...)

格子 `lattice`、寸法 `dims` の計算を組み立てる。引数は緩い型で受け取り、
内部ではすべて精度 `T` の具体型に揃える。

# キーワード引数
- `collision`: 衝突演算子。`BGK(ν = 0.1)` や `TRT(ν = 0.1)` など(必須)
- `T = Float32`: 計算の精度
- `backend = CPU()`: KernelAbstractionsのバックエンド。`MetalBackend()` や `CUDABackend()` も渡せる
- `force`: 一様な体積力。長さ `D` のタプルやベクトル
- `solid`: 固体節点。`Bool` の配列か、添字 `(i, j[, k])` を受けて `Bool` を返す関数
- `wall_velocity`: 固体節点の壁の速度。添字を受けて長さ `D` のタプルを返す関数
- `density = 1`: 初期密度。数か、添字を受ける関数
- `velocity`: 初期速度。添字を受けて長さ `D` のタプルを返す関数

領域の端は周期的につながる。周期でない境界は固体節点で作る。壁の位置は
固体節点と流体節点の中間になる。

初期場は平衡分布で与える。内部では衝突後の分布として持つので、一様でない初期速度を
与えた場合、構築直後の `velocity(sim)` は与えた場から1ステップ分ずれる。

壁が動くかどうかは構築時の `wall_velocity` で決まる。構築後に `sim.u` を書き換えて
壁を動かすことはできない。
"""
mutable struct Simulation{D,Q,T<:AbstractFloat,L<:AbstractLattice{D,Q},C<:AbstractCollision,B,
                          AF<:AbstractArray{T},AG<:AbstractArray{UInt8,D},AR<:AbstractArray{T,D}}
    const lattice::L
    const collision::C
    const force::SVector{D,T}
    const backend::B
    f::AF
    ftmp::AF
    const flags::AG
    const ρ::AR
    const u::AF
    ## 動く壁があるか。構築時の壁の速度から決まり、カーネルの形を選ぶ(kernels.jl)。
    const moving_walls::Bool
    nsteps::Int
end

_at(x::Number, I) = x
_at(x::AbstractArray, I) = x[I]
_at(x, I) = x(Tuple(I)...)

function Simulation(lattice::AbstractLattice{D,Q}, dims; collision::AbstractCollision,
                    T::Type{<:AbstractFloat} = Float32, backend = CPU(),
                    force = ntuple(_ -> 0, Val(D)), solid = nothing, wall_velocity = nothing,
                    density = 1, velocity = nothing) where {D,Q}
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
        ρ[I] = issolid ? one(T) : T(_at(density, I))
        v = if issolid
            wall_velocity === nothing ? nothing : wall_velocity(Tuple(I)...)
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
            f[I, :] .= equilibrium(T(_at(density, I) - 1), vI, lattice)
        end
    end

    return _simulation(lattice, with_precision(T, collision), SVector{D,T}(force), backend,
                       f, flags, ρ, u, moving_walls)
end

# 関数バリア: ここから先は型が確定している。
function _simulation(lattice::L, collision::C, force::SVector{D,T}, backend::B,
                     fh::Array{T}, flagsh::Array{UInt8,D}, ρh::Array{T,D},
                     uh::Array{T}, moving_walls::Bool) where {D,Q,T,L<:AbstractLattice{D,Q},C,B}
    f = KA.allocate(backend, T, size(fh))
    ftmp = KA.allocate(backend, T, size(fh))
    flags = KA.allocate(backend, UInt8, size(flagsh))
    ρ = KA.allocate(backend, T, size(ρh))
    u = KA.allocate(backend, T, size(uh))
    copyto!(f, fh)
    copyto!(ftmp, fh)
    copyto!(flags, flagsh)
    copyto!(ρ, ρh)
    copyto!(u, uh)
    return Simulation{D,Q,T,L,C,B,typeof(f),typeof(flags),typeof(ρ)}(
        lattice, collision, force, backend, f, ftmp, flags, ρ, u, moving_walls, 0)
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
    ## 壁の扱いは型で選ぶ。ここで分けておけば、その先は型が確定している。
    sim.moving_walls ? _step!(sim, MovingWalls(), n) : _step!(sim, StaticWalls(), n)
    return sim
end

function _step!(sim::Simulation, walls, n::Integer)
    kernel! = stream_collide_kernel!(sim.backend)
    nd = size(sim.flags)
    for _ in 1:n
        kernel!(sim.ftmp, sim.f, sim.flags, sim.u, sim.lattice, sim.collision, sim.force, walls;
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
function macroscopic!(sim::Simulation)
    sim.moving_walls ? _macroscopic!(sim, MovingWalls()) : _macroscopic!(sim, StaticWalls())
    return sim
end

function _macroscopic!(sim::Simulation, walls)
    macroscopic_kernel!(sim.backend)(sim.ρ, sim.u, sim.f, sim.flags, sim.lattice, sim.force, walls;
                                     ndrange = size(sim.flags))
    KA.synchronize(sim.backend)
    return nothing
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
