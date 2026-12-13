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
- `collision`: 衝突演算子(必須)。`BGK(ν = 0.1)`、`TRT(ν = 0.1)`、`Regularized(ν = 0.1)`、
  `RecursiveRegularized(ν = 0.1)`、`CentralMoment(ν = 0.1)`、`Cumulant(ν = 0.1)`。乱流モデルは
  これらを包んで指定する: `Smagorinsky(TRT(ν = 1e-4))`、`WALE(TRT(ν = 1e-4))`
- `T = Float32`: 計算の精度
- `backend = CPU()`: KernelAbstractionsのバックエンド。`MetalBackend()` や `CUDABackend()` も渡せる
- `streaming = TwoGrid()`: streamingの方式。`EsotericPull()` でメモリを節約できる
- `force`: body force density. A tuple or vector of length `D` gives a uniform force. An array
  of shape `(dims..., D)`, or a function that takes the indices `(i, j[, k])` and returns a tuple
  of length `D` (or `nothing` for zero), gives a per-node force (e.g. buoyancy or an electric
  force). The force enters through Guo's forcing term as the uniform force does, and `velocity(sim)`
  includes the half-step shift with the force of the node. Change it between steps with
  [`set_force!`](@ref). A per-node force cannot be combined with open boundaries or with the
  adjoint, and it doubles the memory for the force (`2 D` numbers per node, to keep
  `velocity(sim)` consistent across [`set_force!`](@ref))
- `solid`: 固体節点。`Bool` の配列か、添字 `(i, j[, k])` を受けて `Bool` を返す関数
- `wall_velocity`: 固体節点の壁の速度。添字を受けて長さ `D` のタプルを返す関数。壁の補正は
  基準の密度 1 で行うので、流体の密度は 1 の近くで使う(密度 ρ0 の流体には速度 `U/ρ0` の壁として働く)
- `velocity_bc`: 速度を与える開境界。添字を受けて、境界の節点なら速度のタプル、
  そうでなければ `nothing` を返す関数
- `density_bc`: 密度を与える開境界。添字を受けて、境界の節点なら密度、そうでなければ
  `nothing` を返す関数。圧力は `p = (ρ - 1) / 3`
- `sponge`: スポンジ層。添字を受けて、その節点の動粘性係数に掛ける倍率(正の数。`nothing` は1)を
  返す関数か、倍率の配列。[`sponge_layer`](@ref) で流出の手前の層を作れる
- `brinkman`: inverse permeability `α` of the Brinkman porosity model (`0 ≤ α < 2`): a number, an array
  of the grid size, or a function of the indices (`nothing` means 0). Each fluid node gets the drag
  `-α ρ u`; `α` must be 0 on open-boundary nodes. Change it later with [`set_inverse_permeability!`](@ref).
  A uniform number gives a linear friction (as in forced Kolmogorov flow). Can be combined with
  `Smagorinsky` (also in the adjoint), not with `WALE`
- `shape`: 形状。SDF(`Sphere`、`Box` などとその合成)、三角形メッシュ(`TriangleMesh`)、
  CADの形状(`read_geometry` の戻り値)。固体の節点は `solid_mask(shape, grid)` で決まり、
  `solid` と両方あれば和を取る。メッシュは3次元だけ
- `grid = Grid(dims)`: `shape` の座標と節点の対応
- `interpolated`: 壁までの距離を使う補間bounce-back(線形Bouzidi)にするか。`shape` があれば
  既定で `true`。曲がった壁や斜めの壁の位置が、節点の中間に限られなくなる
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

開境界には安定限界がある。境界での流速 `U` と動粘性係数 `ν` の比 `U/ν`(格子Reynolds数)が
大きいと、境界に張り付いたモードが成長して発散する。密度を与える境界から流れが出ていく場合の限界は
BGK で 7〜8、`Regularized` で 5〜6、TRT(`Λ = 3/16`)で約 20。TRT では速度を与える流入側にも限界があり、
`Λ = 3/16` で 10〜14(`Λ` を小さくすると上がる)。構築時に分かる範囲で超えていれば警告が出る。
緩和時間が 1/2 に近い計算では、開境界の近くに粘性を上げた層を置く(`sponge`)。層の中では粘性が
変わるので、測りたい領域(物体や検査面)は層の外に置く。

構築後に壁の速度を変えるには [`set_wall_velocity!`](@ref) を使う。`sim.u` を直接書き換えると、
カーネルの選び直しと開境界の検査が行われない(静止壁だけの計算は、壁の速度を読まない
カーネルで進める)。
"""
mutable struct Simulation{D,Q,T<:AbstractFloat,L<:AbstractLattice{D,Q},C<:AbstractCollision,
                          S<:AbstractStreaming,B,
                          AF<:AbstractArray{T},AG<:AbstractArray{UInt8,D},AR<:AbstractArray{T,D},
                          FF<:Union{SVector{D,T},NodeForce{D,T}}}
    const lattice::L
    const collision::C
    const streaming::S
    ## Force of the next step: `SVector{D,T}` (uniform) or `NodeForce` (per node). `set_force!` writes it
    force::FF
    ## Force used by the last completed step, while `set_force!` has set a new one that no step has used
    ## yet (`force_pending`). `macroscopic!` needs it to subtract the half-step shift of that step.
    ## For a `NodeForce`, `set_force!` swaps the two buffers instead of copying.
    last_force::FF
    force_pending::Bool
    const backend::B
    f::AF
    ## `TwoGrid` の書き込み先。`EsotericPull` では使わないので長さ0
    ftmp::AF
    const flags::AG
    const ρ::AR
    const u::AF
    ## 壁までの距離(補間bounce-back用)。`qw[I, q]` は、方向 `q` の上流が固体のときの、`I` から
    ## 壁までの距離を1リンクの長さで割った値。使わないときは長さ0
    const qw::AF
    ## 動く壁があるか。壁の速度から決まり、カーネルの形を選ぶ(kernels.jl)。
    ## `set_wall_velocity!` で変わる。
    moving_walls::Bool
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
                    velocity_bc = nothing, density_bc = nothing, sponge = nothing,
                    brinkman = nothing, shape = nothing, grid = nothing,
                    interpolated::Bool = shape !== nothing) where {D,Q}
    return build_simulation(lattice, dims, nothing; collision, T, backend, streaming, force, solid,
                            wall_velocity, density, velocity, nonequilibrium, velocity_bc, density_bc,
                            sponge, brinkman, shape, grid, interpolated)
end

# `Simulation` の本体。`owned` は、開境界の配置を検査する節点の範囲(`nothing` はすべての節点)。
# 分割実行(distributed.jl)は、局所の窓のうち自分の内部の節点だけを渡す: halo の節点の隣は窓の
# 反対側に折り返していて、そこで検査すると誤って失敗する。halo の節点の配置は、その節点を内部に
# 持つランクが検査する。
function build_simulation(lattice::AbstractLattice{D,Q}, dims, owned; collision::AbstractCollision,
                          T::Type{<:AbstractFloat} = Float32, backend = CPU(),
                          streaming::AbstractStreaming = TwoGrid(),
                          force = ntuple(_ -> 0, Val(D)), solid = nothing, wall_velocity = nothing,
                          density = 1, velocity = nothing, nonequilibrium::Bool = true,
                          velocity_bc = nothing, density_bc = nothing, sponge = nothing,
                          brinkman = nothing, shape = nothing, grid = nothing,
                          interpolated::Bool = shape !== nothing) where {D,Q}
    length(dims) == D || throw(ArgumentError("dims の長さは格子の次元 $D と一致させてください"))
    check_collision(collision, lattice)
    sz = ntuple(d -> Int(dims[d]), Val(D))
    Fh = _host_force(T, force, sz)

    ## 形状(SDF)から固体の節点を決める。`solid` と両方あれば和を取る
    usersolid = nothing
    if shape === nothing
        interpolated && throw(ArgumentError("interpolated = true には shape が必要です"))
        grid === nothing || throw(ArgumentError("grid は shape と一緒に指定してください"))
    else
        grid = grid === nothing ? Grid(sz) : grid
        _isgrid(grid, Val(D)) && size(grid) == sz ||
            throw(ArgumentError("grid の節点数 $(size(grid)) が dims $sz と一致しません"))
        shape isa AbstractShape && !(shape isa AbstractShape{D}) &&
            throw(ArgumentError("shape の次元が格子の次元 $D と一致しません"))
        shape isa AbstractShape || D == 3 ||
            throw(ArgumentError("メッシュの形状は3次元の格子でだけ使えます"))
        inshape = _shape_mask(shape, grid)
        ## `solid` で与えた壁は、形状と重なっていても節点の中間にある壁として扱う
        usersolid = solid === nothing ? nothing : [Bool(_at(solid, I)) for I in CartesianIndices(sz)]
        solid = usersolid === nothing ? inshape : inshape .| usersolid
    end
    solid isa AbstractArray && size(solid) != sz &&
        throw(ArgumentError("solid の大きさ $(size(solid)) が dims $sz と一致しません"))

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
    owned = owned === nothing ? CartesianIndices(sz) : owned
    open_boundaries = _set_normals!(flags, lattice, owned)
    if open_boundaries
        ## 開境界の作り直しは外力を考慮していない
        _check_open_force(Fh)
        _check_open_neighbors(flags, u, lattice, owned)
    end

    qw = if interpolated
        moving_walls && throw(ArgumentError("補間bounce-back(shape)と動く壁は併用できません"))
        streaming isa TwoGrid || throw(ArgumentError(
            "補間bounce-back(shape)は streaming = TwoGrid() でだけ使えます"))
        _wall_distances(T, shape, grid, flags, usersolid, lattice)
    else
        Array{T}(undef, ntuple(_ -> 0, Val(D + 1)))
    end

    op = with_precision(T, collision)
    scale = _viscosity_scale(T, sponge, sz)
    open_boundaries && _check_open_stability(flags, u, lattice, op, scale, owned)
    if scale !== nothing
        applicable(scale_viscosity, op, one(T)) || throw(ArgumentError(
            "衝突演算子 $(nameof(typeof(op))) はスポンジ層(sponge)に対応していません"))
        op = LocalViscosity(op, scale)
    end
    α = _brinkman_field(T, brinkman, flags)
    ## Smagorinsky computes its eddy viscosity inside the node collision, from the velocity and force that
    ## `BrinkmanNode` has already corrected, so the two compose. WALE is refused: it reads the velocity
    ## array of the simulation (the velocity before the Brinkman correction), and the binding of its
    ## arrays (`attach_fields`, `before_step!`) does not look inside `Brinkman`.
    α === nothing || !(turbulence_model(op) isa WALE) || throw(ArgumentError(
        "brinkman cannot be combined with WALE (Smagorinsky can)"))
    α === nothing || (op = Brinkman(op, α))
    _to_postcollision!(f, u, flags, lattice, op, Fh, nonequilibrium && velocity !== nothing)
    return _simulation(lattice, op, streaming, Fh, backend, f, flags, ρ, u, qw, moving_walls,
                       open_boundaries)
end

# A uniform force: a tuple, an `SVector` or a vector (a per-node force array has `D + 1` dimensions)
_isuniform(force) = force isa Union{Tuple,AbstractVector}

# The force on the host: `SVector{D,T}` for a uniform force, `NodeForce` holding an `Array{T}` of shape
# `(sz..., D)` for an array or a function of the indices. Values at solid nodes are kept but never used.
function _host_force(::Type{T}, force, sz::NTuple{D,Int}) where {T,D}
    if _isuniform(force)
        length(force) == D || throw(ArgumentError(
            "a uniform force must have length $D (the lattice dimension), got $(length(force))"))
        return SVector{D,T}(force)
    end
    force isa Number && throw(ArgumentError(
        "force must be a tuple of length $D, an array of size $((sz..., D)), or a function of the indices"))
    F = if force isa AbstractArray
        size(force) == (sz..., D) || throw(ArgumentError(
            "the force array must have size $((sz..., D)) (dims..., D), got $(size(force))"))
        Array{T}(Array(force))
    else
        A = Array{T}(undef, sz..., D)
        for I in CartesianIndices(sz)
            v = force(Tuple(I)...)
            v === nothing || length(v) == D || throw(ArgumentError(
                "the force function must return a tuple of length $D or nothing: got $v at node $(Tuple(I))"))
            vI = v === nothing ? zero(SVector{D,T}) : SVector{D,T}(Tuple(v))
            for d in 1:D
                A[I, d] = vI[d]
            end
        end
        A
    end
    all(isfinite, F) || throw(ArgumentError("the force must be finite"))
    return NodeForce{D,T}(F)
end

# Open boundaries are rebuilt without a force (`open_boundary` in kernels.jl), so a force must not act there.
# A per-node force is rejected as a whole: checking that it vanishes on the boundary nodes would need a
# pass over the array at every `set_force!`, which the device-array path is meant to avoid.
_check_open_force(F::SVector) = iszero(F) || throw(ArgumentError(
    "開境界(velocity_bc、density_bc)と外力 force は併用できません"))
_check_open_force(::NodeForce) = throw(ArgumentError(
    "open boundaries (velocity_bc, density_bc) cannot be combined with a per-node force " *
    "(force given as an array or a function); the open-boundary reconstruction does not include a force"))

# `grid` に渡せる型(分割実行の窓の格子は distributed.jl で足す)と、形状の固体の節点
_isgrid(::Grid{D}, ::Val{D}) where {D} = true
_isgrid(grid, ::Val) = false
_shape_mask(shape, grid::Grid) = solid_mask(shape, grid)

# 補間bounce-back用の壁までの距離。方向 `q` の上流が固体である流体節点について、逆向きに形状の
# 表面まで進む距離を求める。形状の表面が見つからないリンク(`solid` で与えた壁や、領域の端の
# 周期をまたぐリンク)は 1/2、つまりhalfway bounce-backにする。リンクの先が `solid` で与えた
# 壁でもあるなら、近い方の壁を取る。
function _wall_distances(::Type{T}, shape, grid, flags::Array{UInt8,D}, usersolid,
                         lattice::AbstractLattice{D,Q}) where {T,D,Q}
    c = velocities(lattice)
    sz = size(flags)
    qw = fill(T(0.5), sz..., Q)
    distance = _link_caster(shape, grid, flags .== SOLID)
    for I in CartesianIndices(flags)
        flags[I] == SOLID && continue
        x = position(grid, I)
        for q in 2:Q
            J = upstream(I, c[q], sz)
            flags[J] == SOLID || continue
            ## メッシュで交点が見つからないリンクは、節点の中間の壁(0.5)のままにする
            d = distance(I, x, -c[q])
            d <= 1 || continue
            qw[I, q] = usersolid !== nothing && usersolid[J] ? T(min(d, 0.5)) : T(d)
        end
    end
    return qw
end

# 開境界の節点に内向きの法線を書き込む。開境界の節点が1つでもあれば `true` を返す。
# 法線は、軸方向の隣がただの流体節点である向き。ちょうど1つでなければ決められない。
# `owned` の外の節点(分割実行の halo)では、決まらなくても例外にせず、軸方向の向きのどれかを
# 入れておく(カーネルが範囲外の番号を読まないように。halo の節点の計算結果は使われない)。
function _set_normals!(flags::Array{UInt8,D}, lattice::AbstractLattice{D,Q},
                       owned::CartesianIndices{D} = CartesianIndices(flags)) where {D,Q}
    c = velocities(lattice)
    sz = size(flags)
    found = false
    for I in CartesianIndices(flags)
        kind = flags[I]
        (kind == VELOCITY_BC || kind == DENSITY_BC) || continue
        found = true
        ## 隣 I + c[q] は upstream(I, -c[q]) で、領域の端は周期で折り返す
        inward = [q for q in 2:Q if sum(abs, c[q]) == 1 && flags[upstream(I, -c[q], sz)] == FLUID]
        if length(inward) != 1
            I in owned && throw(ArgumentError(
                "開境界の節点 $(Tuple(I)) の法線が決まりません: 軸方向の隣にある流体節点が " *
                "$(length(inward)) 個です(ちょうど1個にしてください)"))
            inward = [findfirst(q -> sum(abs, c[q]) == 1, 2:Q) + 1]
        end
        flags[I] = open_flag(kind, inward[1])
    end
    return found
end

# 開境界の節点のまわりの配置を検査する。
# - 外向き(法線と逆向きの成分を持つ方向)の隣がただの流体だと、その流体節点が領域の端の周期を
#   越えて開境界の分布を読んでしまう。
# - 隣の壁が動いていると、壁の補正に使う密度に、領域の外から来る意味のない分布が混ざる。
# `owned` の外の節点(分割実行の halo)は調べない。
function _check_open_neighbors(flags::Array{UInt8,D}, u, lattice::AbstractLattice{D,Q},
                               owned::CartesianIndices{D} = CartesianIndices(flags)) where {D,Q}
    c = velocities(lattice)
    sz = size(flags)
    for I in owned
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

# 開境界(regularized境界条件)の安定限界の目安。境界での流速 `U` と動粘性係数 `ν` の比(格子Reynolds数
# `U/ν`)がこれを超えると、境界に張り付いたモード(境界に沿って1節点ごとに符号が変わる)が成長して
# 発散する。一様流に小さな乱れを入れて成長率を測った値で、緩和時間にはほとんどよらない
# (scripts/14_open_boundary_stability.jl)。`inflow` は速度を与える境界から流れが入る場合、
# `outflow` は密度を与える境界から流れが出る場合。測っていない演算子には限界を設けない。
# 下の関数が返すのは警告を出す目安で、測った範囲の下端かそれより少し小さい値(安全側)にしてある。
# TRT の流入側は `6 / Λ^(1/4)`(Λ = 3/16 で 9.1、1/12 で 11.2、1/24 で 13.3)、流出側は Λ ≥ 3/16 で 18、
# それより小さい Λ では BGK と同じ 7。
#
# 成長が始まる U/ν の測定値:
#
# | 演算子                 | inflow        | outflow |
# |------------------------|---------------|---------|
# | BGK                    | 30 まで安定   | 7〜8    |
# | Regularized            | 30 まで安定   | 5〜6    |
# | RecursiveRegularized   | 30 まで安定   | 6〜7    |
# | TRT(Λ = 3/16)         | 10〜14        | 18〜22  |
# | TRT(Λ = 1/12)         | 10〜15        | 9〜10   |
# | TRT(Λ = 1/24)         | 14〜18        | 8〜10   |
open_boundary_limits(::AbstractCollision) = (inflow = Inf, outflow = Inf)
open_boundary_limits(::BGK) = (inflow = Inf, outflow = 7.0)
open_boundary_limits(::Regularized) = (inflow = Inf, outflow = 5.0)
open_boundary_limits(::RecursiveRegularized) = (inflow = Inf, outflow = 6.0)
function open_boundary_limits(op::TRT)
    Λ = (1 / op.ωp - 1 / 2) * (1 / op.ωm - 1 / 2)
    return (inflow = 6 / sqrt(sqrt(Λ)), outflow = Λ >= 0.18 ? 18.0 : 7.0)
end

# 構築時に分かる範囲で、開境界の格子Reynolds数を限界と比べ、超えていれば警告する。
# - 速度境界: その節点に与えた速度が内向き(法線との内積が正)なら、その大きさを使う。
#   速度境界から流れが出ていく場合は調べない。
# - 密度境界: 流れの向きも大きさも計算してみるまで分からないので、開境界の節点に与えた速度
#   (速度境界の値と、密度境界の節点の初期速度)の最大値を、どの密度境界の節点にも当てはめる。
#   流れが入ってくる密度境界や、流速の小さい密度境界では過大な見積もりになる。
# `scale` はスポンジ層の粘性の倍率(無ければ `nothing`)。`owned` の外の節点(分割実行の halo)は見ない。
function _check_open_stability(flags::Array{UInt8,D}, u::Array{T}, lattice::AbstractLattice{D},
                               op::AbstractCollision, scale,
                               owned::CartesianIndices{D} = CartesianIndices(flags)) where {D,T}
    limits = open_boundary_limits(op)
    ## 限界を設けていない演算子では何も調べない(`viscosity` を持たない演算子でも通る)
    isfinite(limits.inflow) || isfinite(limits.outflow) || return nothing
    ν = viscosity(op)
    c = velocities(lattice)
    speed(I) = sqrt(sum(abs2, view(u, I, :)))
    at(I) = scale === nothing ? one(T) : scale[I]
    isopen(t) = t != FLUID && t != SOLID
    umax = maximum(I -> isopen(flags[I]) ? speed(I) : zero(T), owned; init = zero(T))
    inflow, outflow = zero(T), zero(T)
    for I in owned
        t = flags[I]
        isopen(t) || continue
        if node_kind(t) == VELOCITY_BC
            inward = sdot(c[node_normal(t)], node_velocity(u, I, T)) > 0
            inward && (inflow = max(inflow, speed(I) / (ν * at(I))))
        else
            outflow = max(outflow, umax / (ν * at(I)))
        end
    end
    if inflow > limits.inflow
        @warn "速度を与える開境界(velocity_bc)での格子Reynolds数 |u|/ν が大きく、流入側で発散するおそれが" *
              "あります。境界の近くで粘性を上げる(sponge)か、TRT の Λ を小さくしてください。" inflow limit =
            limits.inflow
    end
    if outflow > limits.outflow
        @warn "密度を与える開境界(density_bc)での格子Reynolds数 |u|/ν が大きく、流出側で発散するおそれが" *
              "あります。流出の手前で粘性を上げてください(sponge = sponge_layer(...))。" outflow limit =
            limits.outflow
    end
    return nothing
end

# 節点 `I` での速度の勾配 `g[a] = ∂u/∂x_a` を中心差分で求める。領域の端は周期で折り返す。
# 差分が固体節点にかかる方向は(壁の位置が半格子ずれていて差分が合わないので)ゼロとする。
function _velocity_gradient(u::Array{T}, flags::Array{UInt8,D}, I::CartesianIndex{D}) where {T,D}
    sz = size(flags)
    return ntuple(Val(D)) do a
        @inline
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
#   応力で書けば `(1 - ω) Π¹`、`Π¹ = -(τ ρ / 3) (∇u + ∇uᵀ)` の射影。
# - 衝突演算子が3次以上の成分を持つなら(`RecursiveRegularized`)、それも足す(`initial_higher`)。
#   一様な流れが衝突で変わらない分布になる。
function _to_postcollision!(f::Array{T}, u::Array{T}, flags::Array{UInt8,D},
                            lattice::AbstractLattice{D,Q}, op, F::Union{SVector{D,T},NodeForce{D,T}},
                            nonequilibrium::Bool) where {T,D,Q}
    c, w = velocities(lattice), weights(lattice, T)
    for I in CartesianIndices(flags)
        flags[I] == FLUID || continue
        ## スポンジ層では節点ごとに緩和率が違う
        opI = local_collision(op, I)
        ω = shear_relaxation(opI)
        ρI = node_density(f, I, Val(Q))
        g = nonequilibrium ? _velocity_gradient(u, flags, I) : ntuple(_ -> zero(SVector{D,T}), Val(D))
        divu = sum(ntuple(a -> g[a][a], Val(D)))
        ## 衝突後の応力(行の組)。`g[a][b] = ∂u_b/∂x_a`
        Πo = ntuple(a -> SVector{D,T}(ntuple(b -> -(1 - ω) / ω * ρI / 3 * (g[a][b] + g[b][a]), Val(D))),
                    Val(D))
        high = initial_higher(opI, lattice, ρI, Πo, node_velocity(u, I, T))
        ## 多孔質の節点では、抵抗力も含めた力を使う(porosity.jl)
        FI = local_force(opI, node_force(F, I), ρI, node_velocity(u, I, T))
        for q in 1:Q
            cgc = sum(ntuple(a -> c[q][a] * sdot(c[q], g[a]), Val(D)))
            f[I, q] += w[q] * (3 * sdot(c[q], FI) / 2 - (1 - ω) / ω * 3 * ρI * (cgc - divu / 3)) + high[q]
        end
    end
    return f
end

# 関数バリア: ここから先は型が確定している。
function _simulation(lattice::L, collision::C, streaming::S, forceh, backend::B,
                     fh::Array{T}, flagsh::Array{UInt8,D}, ρh::Array{T,D},
                     uh::Array{T}, qwh::Array{T}, moving_walls::Bool,
                     open_boundaries::Bool) where {D,Q,T,L<:AbstractLattice{D,Q},C,S,B}
    collision = _to_backend(backend, collision)
    flags = KA.allocate(backend, UInt8, size(flagsh))
    ## ホストのメモリで走るバックエンド(CPU)では、分布の配列に余白を付けることがある
    pad = flags isa Array ? _storage_padding(lattice, size(flagsh), sizeof(T)) : ntuple(_ -> 0, Val(D))
    fh = _padded(_layout(streaming, fh, lattice), pad)
    f = KA.allocate(backend, T, size(fh))
    ftmp = KA.allocate(backend, T, _scratch_size(streaming, size(fh)))
    ρ = KA.allocate(backend, T, size(ρh))
    u = KA.allocate(backend, T, size(uh))
    copyto!(f, fh)
    length(ftmp) == length(fh) && copyto!(ftmp, fh)
    copyto!(flags, flagsh)
    copyto!(ρ, ρh)
    copyto!(u, uh)
    qw = KA.allocate(backend, T, size(qwh))
    isempty(qwh) || copyto!(qw, qwh)
    ## 速度の配列を読む演算子(WALE)に配列を持たせる。ふつうの演算子では何もしない(turbulence.jl)
    collision = attach_fields(collision, flags, u)
    force, last_force = _force_to_backend(backend, forceh), _force_to_backend(backend, forceh)
    return Simulation{D,Q,T,L,typeof(collision),S,B,typeof(f),typeof(flags),typeof(ρ),typeof(force)}(
        lattice, collision, streaming, force, last_force, false, backend, f, ftmp, flags, ρ, u, qw,
        moving_walls, open_boundaries, 0)
end

_force_to_backend(backend, F::SVector) = F
function _force_to_backend(backend, F::NodeForce{D,T}) where {D,T}
    A = KA.allocate(backend, T, size(F.F))
    copyto!(A, F.F)
    return NodeForce{D,T}(A)
end

# The force of the last completed step (what `macroscopic!` must subtract half of)
@inline _macroscopic_force(sim::Simulation) = sim.force_pending ? sim.last_force : sim.force

# Called before each kernel launch of `step!`: the hook of the collision operator (WALE recomputes the
# velocity with the force of the last step), then the pending force (if any) becomes the applied one.
@inline function _before_kernel!(sim::Simulation, step::Int)
    before_step!(sim, step)
    sim.force_pending = false
    return nothing
end

# 衝突演算子が持つ配列(スポンジ層の倍率)をバックエンドに送る
_to_backend(backend, op::AbstractCollision) = op
function _to_backend(backend, lv::LocalViscosity)
    scale = KA.allocate(backend, eltype(lv.scale), size(lv.scale))
    copyto!(scale, lv.scale)
    return LocalViscosity(lv.op, scale)
end

Base.size(sim::Simulation) = size(sim.flags)
Base.eltype(::Simulation{D,Q,T}) where {D,Q,T} = T

function Base.show(io::IO, sim::Simulation{D,Q,T}) where {D,Q,T}
    print(io, "Simulation(", nameof(typeof(sim.lattice)), ", ", join(size(sim), "×"), ", ", T,
          ", ", nameof(typeof(base_collision(sim.collision))),
          has_sponge(sim.collision) ? " + sponge" : "",
          sim.collision isa Brinkman ? " + brinkman" : "", sim.force isa NodeForce ? " + force field" : "",
          ", ", nameof(typeof(sim.backend)),
          ", ", sim.nsteps, " steps)")
end

"""
    step!(sim, n = 1)

`n` ステップ進める。
"""
function step!(sim::Simulation, n::Integer = 1)
    n >= 0 || throw(ArgumentError("ステップ数は0以上にしてください: $n"))
    ## 壁の扱いは型で選ぶ。ここで分けておけば、その先は型が確定している。
    if !isempty(sim.qw)
        _step!(sim, InterpolatedWalls(), Int(n))
    elseif sim.open_boundaries
        _step!(sim, OpenBoundaries(), Int(n))
    elseif sim.moving_walls
        _step!(sim, MovingWalls(), Int(n))
    else
        _step!(sim, StaticWalls(), Int(n))
    end
    return sim
end

"""
    set_wall_velocity!(sim, wall_velocity)

固体節点の壁の速度を入れ直す。`wall_velocity` は構築時と同じく、添字を受けて長さ `D` の
タプル(または静止を表す `nothing`)を返す関数。すべての固体節点について呼ばれる。

ステップの合間に呼べば、時間変化する壁(振動する板、加速する蓋など)を扱える。
静止していた壁を動かすことも、その逆もできる。

```julia
for n in 1:1000
    ## 時刻 n-1 から n へ進むステップなので、中間の時刻の速度を与える
    set_wall_velocity!(sim, (i, j) -> j == ny ? (U * sin(ω * (n - 0.5)), 0) : nothing)
    step!(sim)
end
```

制約:
- 補間bounce-back(`shape`)の壁は動かせない。
- 開境界に接する壁は静止していなければならない。
- 速度の配列をホストで組んで転送するので、GPUでは呼ぶたびに転送が入る。
"""
function set_wall_velocity!(sim::Simulation, wall_velocity)
    u, moving = _wall_velocity_field(sim, wall_velocity, CartesianIndices(size(sim)))
    copyto!(sim.u, u)
    sim.moving_walls = moving
    return sim
end

"""
    set_force!(sim, force)

Replace the body force used from the next step on. Call it between steps.

- A `Simulation` built with a uniform force (a tuple, the default) takes a tuple or vector of
  length `D`.
- A `Simulation` built with a per-node force (`force` given as an array of shape `(dims..., D)`
  or as a function of the indices) takes an array of that shape, a function of the indices
  (returning a tuple of length `D` or `nothing`), or a tuple (the same force on every node).
  An array of the same type as the simulation's own arrays (on a GPU, the device array type,
  e.g. `similar(sim.u)`) is copied on the device without a transfer through the host and without
  checking its values. Any other array or a function is evaluated on the host, checked to be
  finite and copied to the backend.

The kind of force (uniform or per node) is fixed when the `Simulation` is built.

`velocity(sim)` and `density(sim)` keep returning the state of the current time after
`set_force!`: the half-step shift of the velocity uses the force of the step that produced the
current state until the next `step!`.

```julia
## Boussinesq buoyancy from a coupled ScalarField (temperature θ), updated every step
F = zeros(Float32, size(sim)..., 2)
for n in 1:nsteps
    F[:, :, 2] .= gβ .* (scalar(field) .- θ0)
    set_force!(sim, F)
    step!(sim)
    step!(field, sim)
end
```
"""
function set_force!(sim::Simulation{D,Q,T}, force) where {D,Q,T}
    _commit_force!(sim, _new_force(sim, sim.force, force))
    return sim
end

# Keep the force of the last step in `last_force` and make `new` the force of the next step. While a force is
# already pending, overwrite it. For a `NodeForce`, the new values are written into the buffer that is not in
# use (`last_force` holds a stale copy when nothing is pending) before the buffers are swapped, so a failed copy
# leaves the force of the last step intact.
function _commit_force!(sim::Simulation, new::SVector)
    sim.force_pending || (sim.last_force = sim.force)
    sim.force = new
    sim.force_pending = true
    return nothing
end

function _commit_force!(sim::Simulation, new::AbstractArray)
    if sim.force_pending
        copyto!(sim.force.F, new)
    else
        copyto!(sim.last_force.F, new)
        sim.force, sim.last_force = sim.last_force, sim.force
        sim.force_pending = true
    end
    return nothing
end

# Check and prepare the new force without writing anything (a failed call leaves `sim` unchanged)
function _new_force(sim::Simulation{D,Q,T}, ::SVector, force) where {D,Q,T}
    _isuniform(force) || throw(ArgumentError(
        "this Simulation was built with a uniform force, so set_force! takes a tuple of length $D. " *
        "To use a per-node force, pass `force` as an array or a function when building the Simulation"))
    F = _host_force(T, force, size(sim))
    sim.open_boundaries && _check_open_force(F)
    return F
end

function _new_force(sim::Simulation{D,Q,T}, nf::NodeForce, force) where {D,Q,T}
    if force isa typeof(nf.F)
        size(force) == size(nf.F) || throw(ArgumentError(
            "the force array must have size $(size(nf.F)) (dims..., D), got $(size(force))"))
        return force
    end
    F = _host_force(T, force, size(sim))
    return F isa NodeForce ? F.F : _filled_force(F, size(sim))
end

_filled_force(F::SVector{D,T}, sz::NTuple{D,Int}) where {D,T} =
    cat(ntuple(d -> fill(F[d], sz), Val(D))...; dims = D + 1)

# The force on the host (for computations done on the host, e.g. `eddy_viscosity`)
_host_copy(F::SVector) = F
_host_copy(F::NodeForce{D,T}) where {D,T} = NodeForce{D,T}(Array(F.F))

# 壁の速度を入れた速度の配列(ホスト)と、動く壁があるかを返す。書き込みはしない。
# 開境界の配置は `owned` の節点だけ検査する(分割実行では halo を除く)。
function _wall_velocity_field(sim::Simulation{D,Q,T}, wall_velocity, owned::CartesianIndices{D}) where {D,Q,T}
    isempty(sim.qw) || throw(ArgumentError("補間bounce-back(shape)の壁は動かせません"))
    flags = Array(sim.flags)
    u = Array(sim.u)
    moving = false
    for I in CartesianIndices(flags)
        flags[I] == SOLID || continue
        v = wall_velocity(Tuple(I)...)
        vI = v === nothing ? zero(SVector{D,T}) : SVector{D,T}(v)
        all(isfinite, vI) || throw(ArgumentError("壁の速度が有限ではありません: 節点 $(Tuple(I))"))
        for d in 1:D
            u[I, d] = vI[d]
        end
        moving |= !iszero(vI)
    end
    ## 検査を通ってから書き込む(失敗したら元のまま)
    sim.open_boundaries && _check_open_neighbors(flags, u, sim.lattice, owned)
    return u, moving
end

# 分布の配列の余白。
#
# カーネルは方向ごとに読む流れと書く流れ(二格子pullで合計 2Q 本)を同時に進める。分布の配列は
# `f[節点..., q]` の並びなので、流れどうしのアドレスの差は「方向ごとの面」の大きさで決まる。
# 面のバイト数がキャッシュの1ウェイの大きさの倍数に近いと、多くの流れが同じセットに入って
# 追い出し合う。Apple M2 では、L1データキャッシュ(8ウェイ、1ウェイ16 KiB)の同じセットに
# 9本以上入る寸法(1024²、128³ のほか 96³ や 1000×1024 も)で、速度が半分近くまで落ちる
# (scripts/13_cpu_performance.jl)。
#
# そこで、配列の空間方向の寸法を計算領域より少し大きく取って、面の大きさをずらす。カーネルは
# 節点の範囲を `flags` の大きさから決めるので、余白の要素は読まれも書かれもせず、計算の結果は
# 1ビットも変わらない。余白は、重なりが小さければ付けない。流れの数え方は二格子pullのものだが、
# Esoteric pull でも読み書きの流れは同じ面の間隔で並ぶので、同じ余白を使う(効果は測ってある)。

# 周期 `period` バイトで折り返したとき、幅 `width` バイトの窓に同時に入る流れの最大数。
_crowding(offsets, period, width) =
    maximum(a -> count(b -> mod(b - a, period) < width, offsets), offsets)

# 空間方向の寸法が `psz`、要素が `s` バイトの配列での、流れの重なり。
# 1つ目はL1キャッシュの同じセット(16 KiB 周期、64 B の行)に入る流れの数、2つ目はページ番号の
# 下位が同じになる(1 MiB 周期、16 KiB のページ)流れの数。定数は Apple M2 のもの。
function _stream_crowding(lattice::AbstractLattice{D,Q}, psz::NTuple{D,Int}, s::Int) where {D,Q}
    c = velocities(lattice)
    stride = ntuple(d -> s * prod(psz[1:d-1]), Val(D))
    plane = s * prod(psz)
    offsets = [(q - 1) * plane - r for q in 1:Q for r in (0, sum(c[q] .* stride))]
    return _crowding(offsets, 16384, 64), _crowding(offsets, 1 << 20, 16384)
end

# 各方向の余白(0〜4)のうち、重なりが許容範囲(セットに4本、ページに8本まで)に収まる
# いちばん小さいものを選ぶ。収まるものが無ければ、重なりがいちばん小さいものにする。
# 面が1ウェイより小さい計算では流れが近いのは当たり前で、害もないので、余白を付けない。
function _storage_padding(lattice::AbstractLattice{D}, sz::NTuple{D,Int}, s::Int) where {D}
    best, bestkey = ntuple(_ -> 0, Val(D)), nothing
    s * prod(sz) < 16384 && return best
    for P in CartesianIndices(ntuple(_ -> 0:4, Val(D)))
        pad = Tuple(P)
        sets, pages = _stream_crowding(lattice, sz .+ pad, s)
        key = (max(sets, 4), max(pages, 8), prod(sz .+ pad))
        if bestkey === nothing || key < bestkey
            best, bestkey = pad, key
        end
    end
    return best
end

# 分布の配列の空間方向に余白を付ける。余白の中身はゼロ(使われない)。
function _padded(fh::Array{T}, pad::NTuple{D,Int}) where {T,D}
    all(iszero, pad) && return fh
    sz = size(fh)
    A = zeros(T, (ntuple(d -> sz[d], Val(D)) .+ pad)..., sz[D+1])
    copyto!(A, CartesianIndices(sz), fh, CartesianIndices(sz))
    return A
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
        _before_kernel!(sim, sim.nsteps + k)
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

function _step!(sim::Simulation{D,Q,T,L,C,TwoGrid}, ::InterpolatedWalls, n::Int) where {D,Q,T,L,C}
    kernel! = stream_collide_interpolated_kernel!(sim.backend)
    nd = size(sim.flags)
    for _ in 1:n
        _before_kernel!(sim, sim.nsteps)
        kernel!(sim.ftmp, sim.f, sim.flags, sim.ρ, sim.u, sim.qw, sim.lattice, sim.collision,
                sim.force;
                ndrange = nd)
        sim.f, sim.ftmp = sim.ftmp, sim.f
    end
    KA.synchronize(sim.backend)
    sim.nsteps += n
    return nothing
end

function _step!(sim::Simulation{D,Q,T,L,C,TwoGrid}, walls, n::Int) where {D,Q,T,L,C}
    kernel! = stream_collide_kernel!(sim.backend)
    nd = size(sim.flags)
    for _ in 1:n
        _before_kernel!(sim, sim.nsteps)
        kernel!(sim.ftmp, sim.f, sim.flags, sim.ρ, sim.u, sim.lattice, sim.collision, sim.force,
                walls;
                ndrange = nd)
        sim.f, sim.ftmp = sim.ftmp, sim.f
    end
    KA.synchronize(sim.backend)
    sim.nsteps += n
    return nothing
end

# カーネルが書いた巨視量の、衝突演算子ごとの補正。多孔度(porosity.jl)だけが使う。
correct_macroscopic!(sim, ::AbstractCollision) = nothing

"""
    macroscopic!(sim)

流体節点の密度と速度を計算して `sim.ρ` と `sim.u` に書き込む。
"""
function macroscopic!(sim::Simulation{D,Q,T,L,C,TwoGrid}) where {D,Q,T,L,C}
    macroscopic_kernel!(sim.backend)(sim.ρ, sim.u, sim.f, sim.flags, sim.lattice, _macroscopic_force(sim);
                                     ndrange = size(sim.flags))
    KA.synchronize(sim.backend)
    correct_macroscopic!(sim, sim.collision)
    return sim
end

function macroscopic!(sim::Simulation{D,Q,T,L,C,EsotericPull}) where {D,Q,T,L,C}
    kernel! = esoteric_macroscopic_kernel!(sim.backend)
    nd = size(sim.flags)
    if isodd(sim.nsteps)
        kernel!(sim.ρ, sim.u, sim.f, sim.flags, sim.lattice, _macroscopic_force(sim), Val(true); ndrange = nd)
    else
        kernel!(sim.ρ, sim.u, sim.f, sim.flags, sim.lattice, _macroscopic_force(sim), Val(false); ndrange = nd)
    end
    KA.synchronize(sim.backend)
    correct_macroscopic!(sim, sim.collision)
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

"""
    distribution(sim)

Return the current (post-collision, time `sim.nsteps`) distribution `f` as a host `Array` of shape
`(dims..., Q)`. Internally the weights are subtracted; the returned `f` has them added back. Values at solid
nodes are meaningless. Only for `streaming = TwoGrid()`.
"""
distribution(sim::Simulation) = _distribution(sim.streaming, sim)
function _distribution(::TwoGrid, sim::Simulation{D,Q,T}) where {D,Q,T}
    f = Array{T}(undef, size(sim.flags)..., Q)
    R = CartesianIndices(f)
    copyto!(f, R, Array(sim.f), R)
    w = weights(sim.lattice, T)
    for q in 1:Q
        selectdim(f, D + 1, q) .+= w[q]
    end
    return f
end
_distribution(::AbstractStreaming, sim) =
    throw(ArgumentError("distribution is only available with streaming = TwoGrid()"))

"""
    set_distribution!(sim, f)

Replace the distribution by `f` (shape `(dims..., Q)`, a post-collision distribution with the weights
included, as returned by [`distribution`](@ref)). Values at solid nodes are ignored. Used to start from a
coarse-grained distribution. Macroscopic fields are recomputed from `f` by the next `velocity(sim)` etc.
(`sim.u` and `sim.ρ` are not overwritten). Only for `streaming = TwoGrid()`.
"""
set_distribution!(sim::Simulation, f::AbstractArray{<:Real}) = _set_distribution!(sim.streaming, sim, f)
function _set_distribution!(::TwoGrid, sim::Simulation{D,Q,T}, f) where {D,Q,T}
    size(f) == (size(sim.flags)..., Q) || throw(ArgumentError(
        "the size $(size(f)) of f does not match (dims..., Q) = $((size(sim.flags)..., Q))"))
    f = Array(f)                     # one transfer if f lives on a device
    w = weights(sim.lattice, T)
    flags = Array(sim.flags)
    h = zeros(T, size(sim.f))
    for q in 1:Q, I in CartesianIndices(flags)
        flags[I] == SOLID || (h[I, q] = T(f[I, q] - w[q]))
    end
    copyto!(sim.f, h)
    return sim
end
_set_distribution!(::AbstractStreaming, sim, f) =
    throw(ArgumentError("set_distribution! is only available with streaming = TwoGrid()"))

"""
    wall_force(sim, body)

流体が物体に及ぼす力(格子単位、1ステップあたりの運動量)。`body` は物体の固体節点を選ぶ
`Bool` の配列か、添字を受ける関数。

momentum exchange法(Ladd, J. Fluid Mech. 271, 285 (1994))による。流体節点 `x` から物体へ
向かうリンク `o` ごとに、壁へ向かう衝突後の分布と、壁から戻ってくる分布(逆向き `q`)の和が
壁に渡る運動量になる:

    F = Σ c_o (f*_o(x) + f_q(x, 次のステップ))

戻ってくる分布は、ステップと同じ壁の扱い(halfway、または補間bounce-back)で求める。
現在の状態から次の1ステップの間の力にあたる。分布は重みを引いた形のまま足す: 流体に囲まれた
閉じた物体では重みの寄与は打ち消し合うので結果は変わらず、単精度での桁落ちが減る。
閉じていない選び方(片側の壁だけ、他の固体に接する物体)では、基準の圧力(密度1)を
差し引いた力になる。

開境界の節点から出るリンクは数えない(そこでは壁から戻る分布が使われない)。物体は開境界から
離して選ぶ。

壁が静止していて、`streaming = TwoGrid()` の計算でだけ使える。分布をホストに写して計算する。
"""
function wall_force(sim::Simulation, body)
    sim.streaming isa TwoGrid ||
        throw(ArgumentError("wall_force は streaming = TwoGrid() の計算でだけ使えます"))
    sim.moving_walls && throw(ArgumentError("wall_force は壁が静止している計算でだけ使えます"))
    f, flags, qw = Array(sim.f), Array(sim.flags), Array(sim.qw)
    if body isa AbstractArray
        size(body) == size(flags) ||
            throw(ArgumentError("body の大きさ $(size(body)) が計算領域 $(size(flags)) と一致しません"))
        body = Array(body)
    end
    return _wall_force(f, flags, qw, sim.lattice, body)
end

# `nodes` は和を取る流体節点の範囲(分割実行では halo を除いた内部)。
function _wall_force(f::Array{T}, flags::Array{UInt8,D}, qw::Array{T},
                     lat::AbstractLattice{D,Q}, body,
                     nodes::CartesianIndices{D} = CartesianIndices(flags)) where {T,D,Q}
    c = velocities(lat)
    sz = size(flags)
    ## 和は倍精度で取る
    F = zero(SVector{D,Float64})
    for I in nodes
        flags[I] == FLUID || continue
        hit = false
        for q in 2:Q
            J = upstream(I, c[q], sz)
            hit |= flags[J] == SOLID && _at(body, J)
        end
        hit || continue
        fl = isempty(qw) ? pull(f, flags, lat, I) : pull_interpolated(f, flags, qw, lat, I)
        for q in 2:Q
            J = upstream(I, c[q], sz)
            (flags[J] == SOLID && _at(body, J)) || continue
            o = opposite(q)
            F += (Float64(f[I, o]) + Float64(fl[q])) * SVector{D,Float64}(c[o])
        end
    end
    return F
end
