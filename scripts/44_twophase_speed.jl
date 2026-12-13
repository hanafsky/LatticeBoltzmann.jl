# # TwoPhase の `pressure_coupling = :invariant` と `:force` の速さ(issue #130)
#
# #23 の CUDA の計測(v0.2.0、RTX A2000、Float32、各 1 回)で、TwoPhase D2Q9 512² の
# `:invariant`(既定)が 115 MLUPS、`:force` が 616 MLUPS だった。D3Q19 96³ では 267 / 265 で差が無い。
# D2Q9 の `:invariant` は最初に測ったケースだったので、コンパイルや GPU のクロックの影響の可能性がある。
#
# ここでは Metal で、順序を入れ替えた繰り返しで測り直す。同じ寸法の単相の BGK を毎ラウンド一緒に
# 測り、他の worker の計算による負荷の変化の基準にする。
#
# 実行: `include("scripts/44_twophase_speed.jl")`(scripts 環境、Metal が使えること)。

using LatticeBoltzmann
using Metal
using KernelAbstractions
using Printf
using Statistics

const MTL = MetalBackend()

# ## 1. 測るもの
#
# - `:bgk`: 単相の `Simulation`(BGK、ν = 0.05)。基準。
# - `:invariant`、`:force`: TwoPhase(密度比 100、粘性 (0.05, 0.1)、中央に半径 N/4 の液滴、
#   W = 4、mobility 0.02、既定の `collision = :regularized`)。`:invariant` は `bulk_relaxation = :auto`
#   で体積粘性 `ωb = 1` が入り、`:force` には入らない(既定どおり)。
#
# TwoPhase の 1 ステップは 3 つのカーネル(phase field の streaming、流れ、phase field の衝突)。
# MLUPS は 1 ステップ全体の時間から求める。

function droplet(dims)
    c = (dims .+ 1) ./ 2
    R = minimum(dims) / 4
    return (I...) -> interface_profile(R - sqrt(sum(abs2, I .- c)), 4)
end

function make_case(kind::Symbol, lattice, dims; backend = MTL, T = Float32, kw...)
    kind === :bgk && return Simulation(lattice, dims; collision = BGK(ν = 0.05), T, backend)
    return TwoPhase(lattice, dims; density = (100, 1), viscosity = (0.05, 0.1), surface_tension = 1e-3,
                    width = 4, mobility = 0.02, T, backend, phase = droplet(dims), pressure_coupling = kind, kw...)
end

# 1 サンプル = `step!(obj, n)` 1 回(`step!` は最後にデバイスを同期する)。
function time_steps(obj, n)
    t0 = time_ns()
    step!(obj, n)
    return (time_ns() - t0) / 1e9
end

# 1 サンプルが約 `target` 秒になるステップ数
function calibrate(obj; target = 0.15)
    n = 10
    t = time_steps(obj, n)
    while t < target / 4
        n *= 4
        t = time_steps(obj, n)
    end
    return max(10, round(Int, n * target / t))
end

finite_state(obj::Simulation) = all(isfinite, velocity(obj))
finite_state(obj::TwoPhase) = all(isfinite, velocity(obj)) && all(isfinite, pressure(obj))

"""
    measure(lattice, dims; kinds, rounds, target)

各ケースを作ってウォームアップ(コンパイルを含む、計時しない)したあと、`rounds` ラウンド測る。
ラウンドごとに順序を入れ替える(奇数ラウンドは `kinds` の順、偶数ラウンドは逆順)。各ラウンドで
各ケース 1 サンプル。サンプルごとの MLUPS と、その時点の loadavg を返す。
"""
function measure(lattice, dims; kinds = (:bgk, :invariant, :force), rounds = 7, target = 0.15,
                 extra = NamedTuple())
    objs = Dict(k => make_case(k, lattice, dims; get(extra, k, NamedTuple())...) for k in kinds)
    for k in kinds
        step!(objs[k], 20)                     # compilation and first touch
    end
    nsteps = Dict(k => calibrate(objs[k]; target) for k in kinds)
    mlups = Dict(k => Float64[] for k in kinds)
    load = Float64[]
    nodes = prod(dims)
    for r in 1:rounds
        push!(load, Sys.loadavg()[1])
        order = isodd(r) ? kinds : reverse(kinds)
        for k in order
            push!(mlups[k], nodes * nsteps[k] / time_steps(objs[k], nsteps[k]) / 1e6)
        end
    end
    for k in kinds
        finite_state(objs[k]) || @warn "$k $(dims) diverged"
    end
    return (; lattice = string(nameof(typeof(lattice))), dims, kinds, mlups, nsteps, load)
end

function report(res)
    @printf("%s %-14s load %.1f–%.1f\n", res.lattice, join(res.dims, "×"), extrema(res.load)...)
    b = res.mlups[:bgk]
    for k in res.kinds
        m = res.mlups[k]
        ## ratio to BGK in the same round (cancels the load drift)
        rel = k === :bgk ? "" : @sprintf("  /BGK per round: median %.3f", median(m ./ b))
        @printf("    %-12s median %8.1f  best %8.1f  (n = %d, %d steps)%s\n", k, median(m), maximum(m),
                length(m), res.nsteps[k], rel)
    end
end

# ## 2. Metal での計測
#
# D2Q9 は 128²〜1024²、D3Q19 は 32³〜96³。寸法ごとに 3 ケースを作って交互に測る。

d2_sizes = [(128, 128), (256, 256), (512, 512), (1024, 1024)]
d3_sizes = [(32, 32, 32), (64, 64, 64), (96, 96, 96)]

function run_all(; rounds = 7, sizes2 = d2_sizes, sizes3 = d3_sizes)
    out = Any[]
    for (lat, sizes) in ((D2Q9(), sizes2), (D3Q19(), sizes3)), dims in sizes
        res = measure(lat, dims; rounds)
        report(res)
        push!(out, res)
        GC.gc()
    end
    return out
end

# ## 3. カーネルごとの時間
#
# 1 ステップの 3 つのカーネルを別々に `n` 回ずつ起動して時間を測る(入力は毎回同じ。出力の
# 配列は入れ替えない)。カーネルの引数は `_twophase_step!` と同じ。

const LB = LatticeBoltzmann

function kernel_seconds(f, backend, n)
    f()
    KernelAbstractions.synchronize(backend)
    t0 = time_ns()
    for _ in 1:n
        f()
    end
    KernelAbstractions.synchronize(backend)
    return (time_ns() - t0) / 1e9 / n
end

function kernel_times(tp::TwoPhase; n = 200)
    field = tp.phase
    be = tp.backend
    nd = size(field.flags)
    pullsum! = LB.phase_pull_sum_kernel!(be)
    sharpen! = LB.phase_stream_collide_kernel!(be)
    fluid! = LB.twophase_stream_collide_kernel!(be)
    t1 = kernel_seconds(() -> pullsum!(field.φ, field.g, field.flags, field.lattice; ndrange = nd), be, n)
    t2 = kernel_seconds(() -> fluid!(tp.gtmp, tp.ptmp, field.u, tp.g, tp.p, tp.ρ, field.φ, field.flags, tp.lattice,
                                     field.stencil, field.walls, tp.parameters; ndrange = nd), be, n)
    t3 = kernel_seconds(() -> sharpen!(field.gtmp, field.g, field.φ, field.flags, field.u, field.lattice, field.stencil,
                                       field.walls, field.ωs, field.ωa, field.sharpening; ndrange = nd), be, n)
    return (; pullsum = t1, fluid = t2, sharpen = t3)
end

# 流れのカーネルの変種: `:invariant` から体積粘性を外したもの(`bulk_relaxation = nothing`)、
# κ の形だけが違う `:sender`、`:transport`(`newton_inv(ρnew)` は q によらない)、`:force_reciprocal`。
variants = [
    "invariant" => (; pressure_coupling = :invariant),
    "invariant, no bulk" => (; pressure_coupling = :invariant, bulk_relaxation = nothing),
    "sender" => (; pressure_coupling = :sender),
    "transport" => (; pressure_coupling = :transport),
    "force" => (; pressure_coupling = :force),
    "force + bulk" => (; pressure_coupling = :force, bulk_relaxation = 1),
]

function make_variant(lattice, dims, kw)
    kw2 = Base.structdiff(kw, (; pressure_coupling = 0))
    return make_case(kw.pressure_coupling, lattice, dims; kw2...)
end

"""
    kernel_table(lattice, dims; rounds = 5, n)

`variants` のそれぞれで、3 つのカーネルの時間(μs/回)を `rounds` ラウンド(順序を交互に)測り、
中央値と最小値を表示する。
"""
function kernel_table(lattice, dims; rounds = 5, n = 100, vars = variants)
    objs = [make_variant(lattice, dims, kw) for (_, kw) in vars]
    foreach(o -> step!(o, 5), objs)
    ts = [NamedTuple[] for _ in vars]
    for r in 1:rounds
        order = isodd(r) ? eachindex(vars) : reverse(eachindex(vars))
        for k in order
            push!(ts[k], kernel_times(objs[k]; n))
        end
    end
    @printf("%s %s (μs per launch, median / best)\n", nameof(typeof(lattice)), join(dims, "×"))
    @printf("    %-20s %17s %17s %17s\n", "variant", "phase pull", "flow", "phase collide")
    for (k, (name, _)) in enumerate(vars)
        cols = map((:pullsum, :fluid, :sharpen)) do s
            x = 1e6 .* getfield.(ts[k], s)
            @sprintf("%7.1f / %7.1f", median(x), minimum(x))
        end
        @printf("    %-20s %s\n", name, join(cols, " "))
    end
    return ts
end

# ## 4. `:invariant` の流れのカーネルのどこが重いか
#
# ライブラリを変えずに、`:invariant` の `twophase_pull` の一部だけを変えた結合(coupling)の型を
# ここで定義し、`:invariant` で作った TwoPhase の `parameters` の `coupling` だけを差し替えて
# 流れのカーネルの時間を比べる。`mode` は次のとおり。
#
# - `:ref`: ライブラリの `:invariant` と同じ式(ここで定義し直したもの。差し替えの影響が無いことの確認)
# - `:sel`: 隣の圧力の読み出しのアドレスを `flags[J]` によらないようにする。ライブラリは
#   `K = ifelse(fluid, J, I)` を作ってから `p[K]` を読むので、`p` の読み出しのアドレスが `flags[J]` の
#   読み出しの結果を待つ(19 方向それぞれで 2 段の読み出し)。`:sel` は `p[J]` を無条件に読んで
#   `ifelse(fluid, p[J], P_I)` で選ぶ(`pull` と同じ形)。`K = I` のとき `p[K] = P_I` なので結果は同じ
# - `:phi`: 上流の密度を `ρn` から取らず、`φ[K]` から計算し直す(`ρn` を pull まで持たない)
# - `:div`: κ を `newton_inv` でなく割り算 `2/(ρnew + ρK)` で求める
# - `:nop`: 隣の圧力を読まない(`P_K = P_I`。物理としては誤り、時間の比較だけ)
# - `:nokappa`: κ を定数にする(`newton_inv` を呼ばない。物理としては誤り、時間の比較だけ)

struct InvariantVariant{mode} end

LB.stores_pressure_free(::InvariantVariant) = true
LB.pressure_density_gradient(::InvariantVariant, ρ::T, ρn::NTuple{Q,T}, st::LB.AbstractLattice{D,Q}) where {D,Q,T} =
    zero(LB.SVector{D,T})

@inline _rho_up(::InvariantVariant{:phi}, ρn, φ, K, q, lat, st, prm) = LB.twophase_density(prm, @inbounds(φ[K]))
@inline _rho_up(::InvariantVariant, ρn, φ, K, q, lat, st, prm) = LB.upstream_density(ρn, φ, K, q, lat, st, prm)
@inline _kappa(::InvariantVariant{:div}, ρK::T, ρnew::T) where {T} = 2 / (ρnew + ρK)
@inline _kappa(::InvariantVariant{:nokappa}, ρK::T, ρnew::T) where {T} = T(0.5)
@inline _kappa(::InvariantVariant, ρK::T, ρnew::T) where {T} = 2 * LB.newton_inv(ρnew + ρK)
@inline _p_up(::InvariantVariant{:nop}, p, J, K, fluid, PI) = PI
@inline _p_up(::InvariantVariant{:sel}, p, J, K, fluid, PI) = ifelse(fluid, @inbounds(p[J]), PI)
@inline _p_up(::InvariantVariant, p, J, K, fluid, PI) = @inbounds p[K]

@inline function LB.twophase_pull(pc::InvariantVariant, g, p, ρ, ρn, φ, flags, ρnew::T, lat::LB.AbstractLattice{D,Q},
                                  st::LB.AbstractLattice, I::CartesianIndex{D}, prm) where {T,D,Q}
    c = LB.velocities(lat)
    w = LB.weights(lat, T)
    sz = size(flags)
    PI = @inbounds p[I]
    base = PI / ρnew
    return ntuple(Val(Q)) do q
        @inline
        J = LB.upstream(I, c[q], sz)
        fluid = @inbounds flags[J] != LB.SOLID
        K = ifelse(fluid, J, I)
        hq = @inbounds ifelse(fluid, g[J, q], g[I, LB.opposite(q)])
        PK = _p_up(pc, p, J, K, fluid, PI)
        ρK = ifelse(fluid, _rho_up(pc, ρn, φ, K, q, lat, st, prm), ρnew)
        hq + w[q] * (base + _kappa(pc, ρK, ρnew) * (PK - PI))
    end
end

# `tp` の結合だけを `pc` に替えた TwoPhase(配列は共有する)
function with_coupling(tp::TwoPhase{D,Q,T}, pc) where {D,Q,T}
    o = tp.parameters
    prm = LB.TwoPhaseParameters{D,T,typeof(o.viscosity),typeof(o.collision),typeof(o.density_gradient),typeof(pc)}(
        o.ρ0, o.ρ1, o.viscosity, o.collision, o.density_gradient, pc, o.β4, o.κ, o.gravity, o.force)
    return typeof(tp).name.wrapper{D,Q,T,typeof(tp.lattice),typeof(tp.phase),typeof(prm),typeof(tp.backend),
                                   typeof(tp.g),typeof(tp.p)}(tp.lattice, tp.phase, prm, tp.surface_tension,
                                                              tp.backend, tp.g, tp.gtmp, tp.p, tp.ptmp, tp.ρ, 0)
end

function flow_seconds(tp; n = 100)
    field = tp.phase
    fluid! = LB.twophase_stream_collide_kernel!(tp.backend)
    return kernel_seconds(() -> fluid!(tp.gtmp, tp.ptmp, field.u, tp.g, tp.p, tp.ρ, field.φ, field.flags, tp.lattice,
                                       field.stencil, field.walls, tp.parameters; ndrange = size(field.flags)),
                          tp.backend, n)
end

# Metal のパイプラインの `maxTotalThreadsPerThreadgroup`(レジスタを多く使うカーネルほど小さい)。
# KernelAbstractions の起動の内部(`launch_kernel` と同じ手順)でカーネルを取り出して読む。
function flow_maxthreads(tp)
    KA = KernelAbstractions
    field = tp.phase
    obj = KA.sizes_only(LB.twophase_stream_collide_kernel!(tp.backend))
    nd = size(field.flags)
    args = (tp.gtmp, tp.ptmp, field.u, tp.g, tp.p, tp.ρ, field.φ, field.flags, tp.lattice, field.stencil, field.walls,
            tp.parameters)
    ndrange, wgs, iterspace, _ = KA.launch_config(obj, nd, nothing)
    launch = KA.select_launch(obj, wgs, iterspace)
    ctx = KA.mkcontext(obj, ndrange, iterspace, launch; subgroups = KA.kernel_subgroups(obj))
    _, tt = KA.prepare_arguments(tp.backend, LB.twophase_stream_collide_kernel!(tp.backend).f, ctx, args)
    k = KA.KI.kernel_function(tp.backend, LB.twophase_stream_collide_kernel!(tp.backend).f, tt)
    return k.kern.maxthreads
end

const pull_modes = (:ref, :sel, :phi, :div, :nop, :nokappa)

function pull_table(lattice, dims; rounds = 5, n = 100, bulk = :auto)
    base = make_case(:invariant, lattice, dims; bulk_relaxation = bulk)
    step!(base, 5)
    force = make_case(:force, lattice, dims; bulk_relaxation = bulk === :auto ? :auto : bulk)
    step!(force, 5)
    cases = Any["library :invariant" => base, "library :force" => force]
    for m in pull_modes
        push!(cases, "variant $m" => with_coupling(base, InvariantVariant{m}()))
    end
    ts = [Float64[] for _ in cases]
    for r in 1:rounds
        order = isodd(r) ? eachindex(cases) : reverse(eachindex(cases))
        for k in order
            push!(ts[k], 1e6 * flow_seconds(cases[k][2]; n))
        end
    end
    @printf("%s %s, bulk_relaxation = %s: flow kernel (μs per launch, median / best)\n", nameof(typeof(lattice)),
            join(dims, "×"), repr(bulk))
    for (k, (name, _)) in enumerate(cases)
        @printf("    %-22s %8.1f / %8.1f\n", name, median(ts[k]), minimum(ts[k]))
    end
    return ts
end

if !@isdefined(SPEED_NO_AUTORUN) || !SPEED_NO_AUTORUN
    results = run_all()
    kernel_table(D2Q9(), (512, 512))
    kernel_table(D3Q19(), (64, 64, 64))
    pull_table(D2Q9(), (512, 512))
    pull_table(D3Q19(), (64, 64, 64))
end
