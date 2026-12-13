# # TwoPhase の `pressure_coupling = :invariant` と `:force` の速さ(issue #130)
#
# #23 の CUDA の計測(v0.2.0、RTX A2000、Float32、各 1 回)で、TwoPhase D2Q9 512² の
# `:invariant`(既定)が 115 MLUPS、`:force` が 616 MLUPS だった。D3Q19 96³ では 267 / 265 で差が無い。
# D2Q9 の `:invariant` は最初に測ったケースだったので、コンパイルや GPU のクロックの影響の可能性がある。
#
# ここでは Metal で、順序を入れ替えた繰り返しで測り直す。同じ寸法の単相の BGK を毎ラウンド一緒に
# 測り、他の worker の計算による負荷の変化の基準にする。
#
# 実行: `include("scripts/45_twophase_speed.jl")`(scripts 環境、Metal が使えること)。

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

# 比べる設定: `:invariant` から体積粘性を外したもの(`bulk_relaxation = nothing`)、κ の形だけが違う
# `:sender`、`:transport`(`newton_inv(ρnew)` は q によらない)、`:force` に体積粘性を入れたもの。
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
# - `:early`: 隣の圧力をカーネルの最初にまとめて読む(下の `twophase_stream_collide!` の定義を参照)
# - `:phi`: 上流の密度を `ρn` から取らず、`φ[K]` から計算し直す(`ρn` を pull まで持たない)
# - `:div`: κ を `newton_inv` でなく割り算 `2/(ρnew + ρK)` で求める
# - `:nop`: 隣の圧力を読まない(`P_K = P_I`。物理としては誤り、時間の比較だけ)
# - `:noread`: 隣の圧力を読まず `P_K = 1.0000001 P_I` とする(κ の計算は残る。時間の比較だけ)。
#   `:nop` では `P_K - P_I = 0` が畳み込まれて κ の計算ごと消えうるので、それと分けるため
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
@inline _p_up(::InvariantVariant{:noread}, p, J, K, fluid, PI::T) where {T} = PI * T(1.0000001)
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

# `:early`: 隣の圧力 19(D2Q9 では 9)個を、カーネルの最初に、`φ` の差分と同じ添字
# (`upstream(I, -c_q)` = `I + c_q`)でまとめて読む。pull の方向 `q` の上流 `I - c_q` は stencil の方向
# `opposite(q)` なので `Pn[opposite(q)]` を使う(`ρn` の再利用と同じ形。stencil が流れの格子と同じとき)。
# 上流が固体のときは `P_I`(ライブラリと同じ値)。
@inline function LB.twophase_stream_collide!(gnew, pnew, u, g, p, ρ, φ::AbstractArray{T}, flags,
                                             lat::LB.AbstractLattice{D,Q}, st::LB.AbstractLattice{D}, walls,
                                             prm::LB.TwoPhaseParameters{D,T,<:Any,<:Any,<:Any,InvariantVariant{:early}},
                                             I::CartesianIndex{D}) where {D,Q,T}
    c = LB.velocities(lat)
    w = LB.weights(lat, T)
    sz = size(flags)
    Pn = ntuple(@inline(q -> @inbounds(p[LB.upstream(I, -c[q], sz)])), Val(Q))
    ∇φ, Δφ, Gμ, Gp, ρn = LB.twophase_derivatives(φ, flags, st, I, walls, prm)
    φI = @inbounds φ[I]
    ρI = LB.twophase_density(prm, φI)
    PI = @inbounds p[I]
    base = PI / ρI
    gl = ntuple(Val(Q)) do q
        @inline
        J = LB.upstream(I, c[q], sz)
        fluid = @inbounds flags[J] != LB.SOLID
        hq = @inbounds ifelse(fluid, g[J, q], g[I, LB.opposite(q)])
        PK = ifelse(fluid, Pn[LB.opposite(q)], PI)
        ρK = ifelse(fluid, ρn[LB.opposite(q)], ρI)
        hq + w[q] * (base + 2 * LB.newton_inv(ρI + ρK) * (PK - PI))
    end
    pI, v, ω, acc, Π = LB.twophase_moments(gl, φI, ∇φ, Δφ, Gμ, Gp, lat, prm)
    go = LB.stored_distribution(prm.coupling, LB.twophase_collide(prm.collision, gl, pI, v, ω, acc, Π, lat), pI, lat)
    fluid = @inbounds(flags[I]) != LB.SOLID
    LB.store!(gnew, I, ntuple(@inline(q -> ifelse(fluid, go[q], zero(T))), Val(Q)))
    LB.store_velocity!(u, I, ifelse(fluid, v, zero(v)))
    @inbounds pnew[I] = ifelse(fluid, pI * ρI, zero(T))
    return nothing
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

const pull_modes = (:ref, :sel, :early, :phi, :div, :nop, :noread, :nokappa)

function pull_table(lattice, dims; rounds = 5, n = 100, bulk = :auto)
    base = make_case(:invariant, lattice, dims; bulk_relaxation = bulk)
    step!(base, 5)
    force = make_case(:force, lattice, dims; bulk_relaxation = bulk)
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

# 変種のうち物理を変えないもの(`:ref`、`:sel`、`:early`)が、ライブラリの `:invariant` と
# ビット単位で同じ結果になることを確かめる(周期領域、`nsteps` ステップ後の速度・圧力・φ)。
function same_as_library(lattice, dims, mode; nsteps = 50)
    a = make_case(:invariant, lattice, dims)
    b = with_coupling(make_case(:invariant, lattice, dims), InvariantVariant{mode}())
    step!(a, nsteps)
    step!(b, nsteps)
    return velocity(a) == velocity(b) && pressure(a) == pressure(b) && scalar(a) == scalar(b)
end

# ## 5. カーネルの中の関数呼び出し(Julia の IR の `invoke`)
#
# scripts/38 と同じ方法で、新しくコンパイルされた流れのカーネルの Julia の最適化後の IR に残る
# `invoke`(例外を投げる関数は除く)を数える。キャッシュ済みのカーネルは出てこないので、
# 新しいセッションで最初に呼ぶ。

const GPUC = Metal.GPUCompiler
callee_name(ex::Expr) = string(ex.args[1] isa Core.CodeInstance ? ex.args[1].def.def : ex.args[1])

function julia_invokes(job)
    ci = only(GPUC.code_typed(job)).first
    calls = [callee_name(s) for s in ci.code if s isa Expr && s.head === :invoke]
    return filter(n -> !occursin(r"\bthrow|throw_", n), calls)
end

function count_invokes(f)
    jobs = Any[]
    GPUC.with_compile_hook(job -> push!(jobs, job)) do
        f()
    end
    return map(unique(j -> j.source, jobs)) do job
        name = string(job.source.specTypes.parameters[1])
        (; kernel = first(name, 60), invokes = julia_invokes(job))
    end
end

function invoke_table()
    for (lat, dims) in ((D2Q9(), (16, 16)), (D3Q19(), (8, 8, 8))), kind in (:invariant, :force)
        res = count_invokes(() -> step!(make_case(kind, lat, dims), 1))
        for r in res
            @printf("%-6s %-10s %-60s invoke %d %s\n", nameof(typeof(lat)), kind, r.kernel, length(r.invokes),
                    join(unique(r.invokes), ", "))
        end
    end
end

if !@isdefined(SPEED_NO_AUTORUN) || !SPEED_NO_AUTORUN
    invoke_table()
    results = run_all()
    kernel_table(D2Q9(), (512, 512))
    kernel_table(D3Q19(), (64, 64, 64))
    pull_table(D2Q9(), (512, 512); rounds = 7)
    pull_table(D3Q19(), (64, 64, 64); rounds = 7)
    for (lat, dims) in ((D2Q9(), (64, 64)), (D3Q19(), (24, 24, 24))), m in (:ref, :sel, :early)
        println(nameof(typeof(lat)), " $m bit-identical: ", same_as_library(lat, dims, m))
    end
    for (lat, dims) in ((D2Q9(), (64, 64)), (D3Q19(), (16, 16, 16)))
        base, force = make_case(:invariant, lat, dims), make_case(:force, lat, dims)
        println(nameof(typeof(lat)), " flow kernel maxTotalThreadsPerThreadgroup: invariant ", flow_maxthreads(base),
                ", force ", flow_maxthreads(force), ", ",
                join(("$m " * string(flow_maxthreads(with_coupling(base, InvariantVariant{m}())))
                      for m in (:sel, :early, :nop, :noread)), ", "))
    end
end

# ## 6. 結果(2026-12-14、Apple M2、Julia 1.12.5、Metal 1.13.0、main cd6a106、Float32)
#
# 他の worker の計算が同じマシンで走っていた(1 分の loadavg 1.6〜2.7)。各寸法で 3 ケースを
# 順序を入れ替えながら 7 ラウンド測った(各サンプル約 0.15 秒、コンパイルを含む最初の 20 ステップは
# 計時しない)。同じ条件で 2 回通して測った。下の表は 2 回目(`include` で通したもの)。1 回目の数値はここには
# 残していないが、中央値の差は TwoPhase のケースで 2% 以内、BGK で 4% 以内だった。
#
# **1 ステップ全体の MLUPS(中央値 / 最良)**
#
# | 格子、寸法 | BGK(単相、基準) | `:invariant` | `:force` | `:invariant` / `:force` |
# |---|---|---|---|---|
# | D2Q9 128² | 1175 / 1180 | 262 / 262 | 278 / 278 | 0.94 |
# | D2Q9 256² | 1652 / 1653 | 347 / 349 | 392 / 395 | 0.89 |
# | D2Q9 512² | 1194 / 1241 | 322 / 323 | 354 / 356 | 0.91 |
# | D2Q9 1024² | 1203 / 1232 | 328 / 330 | 370 / 373 | 0.89 |
# | D3Q19 32³ | 694 / 695 | 80 / 80 | 112 / 113 | 0.71 |
# | D3Q19 64³ | 565 / 570 | 91 / 91 | 131 / 132 | 0.69 |
# | D3Q19 96³ | 567 / 578 | 93 / 94 | 132 / 132 | 0.71 |
#
# - 同じラウンドの BGK との比も、`:invariant` / `:force` の比と同じ傾向(例: D2Q9 512² で 0.270 / 0.297)。
#   最良と中央値の差は TwoPhase のケースで 1% 前後(BGK で最大 4%)で、`:invariant` と `:force` の
#   差は負荷によるものではない。
# - **CUDA の D2Q9 512² の 5 倍の差(115 対 616)は Metal では再現しない**。D2Q9 では `:invariant` が
#   6〜11% 遅いだけ。issue の表の Metal D2Q9 128²(`:invariant` 150、`:force` 97 で逆)も再現しない
#   (262 / 278)。ただし issue の表は v0.2.0 での値なので、1 回の計測の揺れなのか、版の違いなのかは
#   区別できない(下の「見立て」)。
# - D3Q19 では `:invariant` が約 30% 遅い。issue の表の Metal D3Q19 32³(61 / 88 = 0.69)と同じ比で、
#   これは再現する(CUDA の D3Q19 96³ では 267 / 265 で差が無かった)。
#
# **カーネルごとの時間(μs/回、中央値)**
#
# | 設定 | D2Q9 512²: φ の streaming / 流れ / φ の衝突 | D3Q19 64³: 同じ順 |
# |---|---|---|
# | `:invariant` | 121 / **419** / 266 | 261 / **1795** / 796 |
# | `:invariant`、体積粘性なし | 116 / 412 / 263 | 254 / 1782 / 800 |
# | `:sender` | 110 / 409 / 260 | 261 / 1789 / 796 |
# | `:transport` | 121 / 393 / 259 | 262 / 1631 / 792 |
# | `:force` | 118 / **347** / 258 | 257 / **899** / 797 |
# | `:force` + 体積粘性 | 124 / 327 / 262 | 256 / 978 / 809 |
#
# 差はすべて流れのカーネルにある(phase field の 2 つのカーネルは同じ)。`:invariant` から体積粘性
# (`ωb = 1`)を外しても 1〜2% しか変わらず、κ の形の違い(`:invariant`、`:sender`)も効かない。
# ただし `:force` に体積粘性を足すと D2Q9 で 6% 速く、D3Q19 で 9% 遅くなっており、この程度の差は
# コード生成の揺れで出る。`:transport`(κ が q によらず `newton_inv` が 1 回)の 6〜9% もその範囲。
#
# **流れのカーネルの変種(μs/回、中央値、7 ラウンド)**
#
# | 変種 | D2Q9 512² | D3Q19 64³ |
# |---|---|---|
# | ライブラリの `:invariant` | 418 | 1801 |
# | ライブラリの `:force` | 347 | 910 |
# | `:ref`(同じ式を定義し直したもの) | 418 | 1784 |
# | `:sel`(`p[J]` を無条件に読んで選ぶ) | 370 | 1890 |
# | `:early`(隣の圧力を最初にまとめて読む) | 369 | 1855 |
# | `:phi`(上流の密度を `φ` から計算し直す) | 456 | 2980 |
# | `:div`(κ を割り算で) | 443 | 3070 |
# | `:nop`(隣の圧力を読まない、κ も消える) | 334 | 1033 |
# | `:noread`(隣の圧力を読まない、κ は残る) | 331 | 1078 |
# | `:nokappa`(κ を定数に) | 386 | 1631 |
#
# - **一番大きく効くのは隣の圧力 `P_J` の読み出し**(D2Q9 で 9 個、D3Q19 で 19 個)。それを除いた
#   `:noread` は D2Q9 では `:force` より速い(331 対 347)。D3Q19 では 1801 → 1078 と差の約 8 割が
#   消えるが、`:force`(910)よりまだ 18% 遅い。
# - D3Q19 の流れのカーネルの時間は、小さな変更で大きく変わる。読み出しを増やさない `:div`(κ を割り算に
#   するだけ)でも 1.7 倍になる。`:phi` が遅いのも、読み出しが増えたせいと決めることはできない
#   (レジスタの割り当てなど、コード生成の違いの可能性がある)。D2Q9 の差は小さい(+6〜9%)。
# - `newton_inv` は 8〜9%(`:nokappa`)。
# - 流れのカーネルのパイプラインの `maxTotalThreadsPerThreadgroup` は、D2Q9 で `:invariant` 448、
#   `:force` 832(`:nop`、`:noread` は 512)、D3Q19 ではどれも 384。これは速さを予言しない。D3Q19 は
#   同じ値なのに差が大きく、D2Q9 の `:noread`(512)は `:force`(832)より速い。Metal ではこの値が
#   ワークグループの大きさにもなるので、占有率の指標としても純粋ではない。
# - `:sel`、`:early` は結果がビット単位で同じ(上の `same_as_library`)。D2Q9 では流れのカーネルが
#   12% 速くなるが、D3Q19 では 3〜6% 遅くなる。1 ステップ全体では D2Q9 で約 6% で、CUDA でどうなるかも
#   分からないので、ライブラリには入れない。
# - Julia の最適化後の IR の `invoke` は、TwoPhase の 3 つのカーネルとも、`:invariant`、`:force`、
#   D2Q9、D3Q19 のすべてで 0。
#
# **見立て**
#
# - Metal での `:invariant` / `:force` の比は D2Q9 で 0.89〜0.94。CUDA の 1 回の計測の 0.19(115 / 616)
#   とは大きく違う。Metal で見える余分(主に隣の圧力の読み出し)では、CUDA の差は説明できない。
# - D3Q19 の Metal での 30% の差は Metal に固有。CUDA の D3Q19 96³ では差が無かった(267 / 265)。
# - **注意: ここでの計測は main cd6a106 で、#23 の CUDA の計測は v0.2.0。** その間の #129(PR #132、
#   f6070dc)で、GPU のカーネルの無名関数に `@inline` が付いた。そのうち `stored_distribution` と、
#   `ωb` がある場合の `bulk_stress` の無名関数は、`:invariant` の経路(`bulk_relaxation = :auto` で
#   `ωb = 1`)でしか通らない。issue #130 によると、v0.2.0 の PTX では TwoPhase の 4 ケースとも、別関数の
#   呼び出しもローカルメモリも無かった。それでも、v0.2.0 と main ではコードが違う。CUDA の D2Q9 の
#   遅さについては、次の 2 つを区別できない。
#   - 最初に測ったケースだったことによる、コンパイルか GPU のクロック(起動直後の低いクロック)の影響
#   - #129 の前のコードに固有の問題
#   Metal の数値も、issue の表(150 / 97、v0.2.0)とは版が違う。Julia の IR の `invoke` が 0 なのも、
#   main の Metal についての結果。
# - そこで利用者に、CUDA で main(と、できれば v0.2.0)の計測を頼む。内容は次の 3 つ。
#   - 順序を入れ替えた繰り返しの計測
#   - カーネルごとの時間
#   - 流れのカーネルのレジスタ数とローカルメモリ
#   どちらの版でも差が無ければ、1 回の計測の揺れ(コンパイルかクロック)とみなす。v0.2.0 でだけ差があれば、
#   #129 で直ったとみなす。
# - D3Q19 の Metal での差を縮めるには、隣の値の読み出しを減らす必要がある(例えば `φ` と `P` を
#   1 つの配列に並べて 1 回で読む)。ただし `:noread` でも `:force` との差が 18% 残るので、それだけでは
#   足りない。配列の持ち方を変える大きな変更なので、CUDA の結果を見てから判断する。
