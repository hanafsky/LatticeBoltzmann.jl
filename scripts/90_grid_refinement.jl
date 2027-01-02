# # 局所的な格子の細分化の試作(#122)
#
# 粗い格子 `C` と、その一部(矩形)を 2 倍に細かくした格子 `F` を、どちらも普通の `Simulation` として持ち、
# 境目の受け渡しだけを足す。`src/` のカーネルは変えない。
#
# 方式はセル中心の体積型(Rohde ら 2006、Schornbaum & Rüde 2016)で、粗→細は線形の explosion
# (Schukmann ら 2023 の式 56–58)。分布は換算せず、時間の補間もしない。粗い 1 ステップの間に細かい格子は 2 ステップ進む。
#
# - 粘性は `ν_f = 2ν_c`、加速度は `a_f = a_c / 2`(どちらも格子単位)。TRT の Λ は共通
# - 粗→細: 粗い節点の衝突後の分布を、界面に沿う勾配つきで細かい節点に配る(`E`)
# - 細→粗: 細かい 2 ステップの後に粗い節点へ届く分布を、子の節点で平均する
#
# このパッケージは衝突後の分布を保存し、pull の並進と衝突が 1 つのカーネルなので、手順は次のようになる。
# `y` は細かい格子の縁の外側の 1 層、`q` はそこから内側へ向かう方向。
#
# 1. `F.f[y, q] = E(y, q)` として `F` を 1 ステップ進める
# 2. `F.f[y, q] = E(y - c_q, q)` で上書きする(縁の外では衝突せず、並進だけするため)
# 3. 粗い節点 `x` に細かい側から届く分布を求め、`C.f[x - c_q, q]` に書く。子 `z` ごとに
#    `z - c_q` が細かい領域なら時刻 t + 1/2 の値、そうでなく `z - 2c_q` が細かい領域なら時刻 t の値、どちらでもなければ
#    `E(z - 2c_q, q)`。対象は、`c_q` の成分の空でない部分集合 `S` のどれかで `x - c_S` が細かい領域にある `(x, q)`
#    (`x - c_q` だけを見ると、角で質量が保存しない)
# 4. `C` を 1 ステップ、`F` をもう 1 ステップ進める
#
# `E` はすべて、3 で `C.f` に書く前に求める。矩形は、軸ごとに周期的な全幅か、領域の端と壁から離れた範囲に限る。

using LatticeBoltzmann
using LatticeBoltzmann: velocities, weights, equilibrium, node_force, shear_relaxation, macroscopic!, initial_higher, SOLID
using LinearAlgebra, StaticArrays
using Printf

# `E(y, q)`: 親の粗い節点 `X` の値と、界面に沿う方向の中心差分
const OPS = (; trt = ν -> TRT(; ν), bgk = ν -> BGK(; ν), rr = ν -> RecursiveRegularized(; ν))

struct Explosion{D}
    X::CartesianIndex{D}
    q::Int
    n::NTuple{D,NTuple{2,CartesianIndex{D}}}  # 軸ごとの両隣
    w::NTuple{D,Float64}                       # その差にかける重み(使わない軸は 0)
end
@inline function (e::Explosion{D})(f) where {D}
    v = f[e.X, e.q]
    for d in 1:D
        e.w[d] == 0 || (v += oftype(v, e.w[d]) * (f[e.n[d][2], e.q] - f[e.n[d][1], e.q]))
    end
    return v
end

struct Refined{D,SC,SF}
    C::SC
    F::SF
    box::NTuple{D,UnitRange{Int}}              # 細かくする粗い節点の範囲
    h::NTuple{D,Int}                           # 軸ごとの縁の幅(周期的な全幅なら 0)
    halo::Vector{Tuple{CartesianIndex{D},Int,Explosion{D},Explosion{D}}}
    target::Vector{Tuple{CartesianIndex{D},Int}}
    mid::Vector{Vector{CartesianIndex{D}}}     # 時刻 t + 1/2 の細かい値
    old::Vector{Vector{CartesianIndex{D}}}     # 時刻 t の細かい値
    thru::Vector{Vector{Explosion{D}}}
    buf::Vector{Float64}
end

halo_widths(dims, box) = ntuple(d -> box[d] == 1:dims[d] ? 0 : 1, length(dims))
fine_dims(dims, box) = 2 .* length.(box) .+ 2 .* halo_widths(dims, box)

# 細かい格子の局所的な添字から、粗い格子の間隔を 1 とする座標(粗い節点 `i` が `i - 1/2`)へ
fine_position(dims, box, I) = (h = halo_widths(dims, box);
    ntuple(d -> first(box[d]) - 1 + (I[d] - h[d] - 0.5) / 2, length(dims)))

function couple(C, F, box::NTuple{D}; linear = true, corner = true) where {D}
    N = size(C.flags); h = halo_widths(N, box); c = velocities(C.lattice); Q = length(c)
    size(F.flags) == fine_dims(N, box) || error("細かい格子の大きさが合わない")
    for d in 1:D
        h[d] == 0 || (first(box[d]) >= 3 && last(box[d]) <= N[d] - 2) || error("矩形が端に近すぎる")
    end
    fl = Array(C.flags)
    wrap(X) = CartesianIndex(ntuple(d -> mod1(X[d], N[d]), D))
    inbox(X) = all(d -> mod1(X[d], N[d]) in box[d], 1:D)
    lo = ntuple(d -> 2 * (first(box[d]) - 1), D)
    parent(y) = ntuple(d -> fld(y[d] + 1, 2), D)                       # 全体の細かい添字 → 粗い添字
    loc(y) = CartesianIndex(ntuple(d -> h[d] == 0 ? mod1(y[d] - lo[d], 2N[d]) : y[d] - lo[d] + h[d], D))
    unit(d) = ntuple(k -> Int(k == d), D)
    function E(y, q)
        X = parent(y); v = Tuple(c[q])
        fl[wrap(X)] == SOLID && error("界面が固体に接している")
        δ = ntuple(d -> isodd(y[d]) ? -0.25 : 0.25, D)
        s = sum(v .* δ) / sum(abs2, v)
        nb = ntuple(d -> (wrap(X .- unit(d)), wrap(X .+ unit(d))), D)
        w = ntuple(D) do d
            ok = linear && !inbox(X .- unit(d)) && !inbox(X .+ unit(d))
            ok && any(n -> fl[n] == SOLID, nb[d]) && error("界面が固体に近すぎる")
            ok ? (δ[d] - v[d] * s) / 2 : 0.0
        end
        return Explosion{D}(wrap(X), q, nb, w)
    end
    halo = Tuple{CartesianIndex{D},Int,Explosion{D},Explosion{D}}[]
    for I in CartesianIndices(F.flags), q in 2:Q
        y = Tuple(I) .- h .+ lo; v = Tuple(c[q])
        (!inbox(parent(y)) && inbox(parent(y .+ v))) || continue
        all(d -> 1 <= I[d] + v[d] <= size(F.flags, d) || h[d] == 0, 1:D) || continue
        push!(halo, (I, q, E(y, q), E(y .- v, q)))
    end
    target = Tuple{CartesianIndex{D},Int}[]; I1 = CartesianIndex{D}
    mid = Vector{I1}[]; old = Vector{I1}[]; thru = Vector{Explosion{D}}[]
    for x in CartesianIndices(C.flags), q in 2:Q
        inbox(Tuple(x)) && continue
        v = Tuple(c[q])
        need = corner ? any(S -> any(S .* v .!= 0) && inbox(Tuple(x) .- S .* v), Iterators.product(ntuple(_ -> 0:1, D)...)) :
               inbox(Tuple(x) .- v)
        need || continue
        m = I1[]; o = I1[]; t = Explosion{D}[]
        for b in Iterators.product(ntuple(_ -> 0:1, D)...)
            z = 2 .* Tuple(x) .- 1 .+ b
            if inbox(parent(z .- v))
                push!(m, loc(z .- v))
            elseif inbox(parent(z .- 2 .* v))
                push!(o, loc(z .- 2 .* v))
            else
                push!(t, E(z .- 2 .* v, q))
            end
        end
        push!(target, (wrap(Tuple(x) .- v), q)); push!(mid, m); push!(old, o); push!(thru, t)
    end
    allunique(target) || error("同じ場所に 2 回書く")
    return Refined{D,typeof(C),typeof(F)}(C, F, box, h, halo, target, mid, old, thru, zeros(length(target)))
end

function coarse_step!(R::Refined{D}) where {D}
    C, F = R.C, R.F
    for (I, q, e, _) in R.halo; F.f[I, q] = e(C.f); end
    step!(F)
    for (I, q, _, e) in R.halo; F.f[I, q] = e(C.f); end
    ## `step!` は配列を入れ替えるので、時刻 t の値は `ftmp` に残っている
    for k in eachindex(R.target)
        q = R.target[k][2]; s = 0.0
        for I in R.mid[k]; s += F.f[I, q]; end
        for I in R.old[k]; s += F.ftmp[I, q]; end
        for e in R.thru[k]; s += e(C.f); end
        R.buf[k] = s / 2^D
    end
    ## 覆われた粗い節点は使わない。意味のない値が育たないように 0(密度 1 の静止)に戻しておく
    for q in axes(C.f, D + 1), X in CartesianIndices(R.box); C.f[X, q] = 0; end
    for k in eachindex(R.target); C.f[R.target[k]...] = R.buf[k]; end
    step!(C); step!(F)
    return R
end

# ## もう 1 つの結合: 密度と速度から分布を作り直す
#
# 粗い格子を先に 1 ステップ進め、細かい格子の縁には、粗い節点の密度と速度を双 2 次で補間し(時刻 t + 1/2 は両端の平均)、
# 速度勾配とその格子の緩和率から衝突後の分布を作り直して入れる(`_to_postcollision!` と同じ式)。細→粗は、矩形の内側
# 2 層目の粗い節点に、細かい節点 4 点の 3 次補間から同じように作る(1 層目は粗い格子が自分で進めた値を使う)。
# 重なりの幅が h の程度なので、渡す速度の誤差が h² だと勾配では h になり、全体が 1 次に落ちる。子の平均では足りない。
# 質量は厳密には保存しない。TRT と BGK だけ。

struct Ghost{D}
    I::CartesianIndex{D}
    nodes::Vector{CartesianIndex{D}}
    w::Vector{Float64}
    dw::Vector{NTuple{D,Float64}}   # 行き先の格子の間隔を 1 とする微分
    d2::Vector{NTuple{D,SVector{D,Float64}}} # 同じく 2 階微分
end

struct Rebuilt{D,SC,SF}
    C::SC
    F::SF
    box::NTuple{D,UnitRange{Int}}
    h::NTuple{D,Int}
    ghosts::Vector{Ghost{D}}       # 細かい格子の縁 ← 粗い節点
    covered::Vector{Ghost{D}}      # 矩形の内側 2 層目の粗い節点 ← 細かい節点
end

function couple_rebuilt(C, F, box::NTuple{D}) where {D}
    N = size(C.flags); h = halo_widths(N, box); R1 = CartesianIndex{D}
    wrap(X) = CartesianIndex(ntuple(d -> mod1(X[d], N[d]), D))
    lo = ntuple(d -> 2 * (first(box[d]) - 1), D); fl = Array(C.flags); ff = Array(F.flags)
    L(s) = (s * (s - 1) / 2, 1 - s^2, s * (s + 1) / 2); dL(s) = (s - 0.5, -2s, s + 0.5); ddL = (1.0, -2.0, 1.0)
    M = (-1, 9, 9, -1) ./ 16; dM = (1, -27, 27, -1) ./ 24; ddM = (1, -1, -1, 1) ./ 2      # 4 点の中央での値と微分
    ## 積の形の重み: 軸 a と b でそれぞれ 1 回(a = b なら 2 回)微分する
    hess(w0, w1, w2, k, scale) = ntuple(a -> SVector{D,Float64}(ntuple(D) do b
        scale * prod(d -> (d == a == b ? w2(d) : d == a || d == b ? w1(d) : w0(d))[k[d]], 1:D)
    end), D)
    ghosts = Ghost{D}[]
    for I in CartesianIndices(F.flags)
        any(d -> h[d] == 1 && I[d] in (1, size(F.flags, d)), 1:D) || continue
        y = Tuple(I) .- h .+ lo; X = fld.(y .+ 1, 2); s = ntuple(d -> isodd(y[d]) ? -0.25 : 0.25, D)
        nodes = R1[]; w = Float64[]; dw = NTuple{D,Float64}[]; d2 = NTuple{D,SVector{D,Float64}}[]
        for b in Iterators.product(ntuple(_ -> 1:3, D)...)
            J = wrap(X .+ b .- 2); fl[J] == SOLID && error("界面が固体に近すぎる")
            push!(nodes, J); push!(w, prod(d -> L(s[d])[b[d]], 1:D))
            push!(dw, ntuple(a -> prod(d -> d == a ? dL(s[d])[b[d]] : L(s[d])[b[d]], 1:D) / 2, D))
            push!(d2, hess(d -> L(s[d]), d -> dL(s[d]), d -> ddL, b, 1 / 4))
        end
        push!(ghosts, Ghost{D}(I, nodes, w, dw, d2))
    end
    covered = Ghost{D}[]
    for X in CartesianIndices(box)
        minimum(d -> h[d] == 1 ? min(X[d] - first(box[d]), last(box[d]) - X[d]) : 9, 1:D) == 1 || continue
        nodes = R1[]; w = Float64[]; dw = NTuple{D,Float64}[]; d2 = NTuple{D,SVector{D,Float64}}[]
        for b in Iterators.product(ntuple(_ -> 1:4, D)...)
            J = CartesianIndex(ntuple(d -> (j = 2X[d] - 3 + b[d] - lo[d] + h[d]; h[d] == 0 ? mod1(j, size(ff, d)) : j), D))
            ff[J] == SOLID && error("物体が界面に近すぎる")
            push!(nodes, J); push!(w, prod(d -> M[b[d]], 1:D))
            push!(dw, ntuple(a -> 2 * prod(d -> d == a ? dM[b[d]] : M[b[d]], 1:D), D))
            push!(d2, hess(d -> M, d -> dM, d -> ddM, b, 4))
        end
        push!(covered, Ghost{D}(X, nodes, w, dw, d2))
    end
    return Rebuilt{D,typeof(C),typeof(F)}(C, F, box, h, ghosts, covered)
end

odd_time(op::TRT) = 1 / op.ωm
odd_time(op::BGK) = 1 / op.ω
odd_time(op::RecursiveRegularized) = one(shear_relaxation(op))      # 3 次以上は平衡値に置き換わる

@inline add_second(H, u::SVector{D,T}, d2) where {D,T} =
    ntuple(i -> ntuple(a -> H[i][a] + u[i] * SVector{D,T}(d2[a]), Val(D)), Val(D))

# 補間した密度・速度とその微分
function gather(g::Ghost{D}, ρ::Array{T}, u::Array{T}) where {D,T}
    r = zero(T); v = zero(SVector{D,T}); G = zero(SMatrix{D,D,T})
    H = ntuple(_ -> ntuple(_ -> zero(SVector{D,T}), Val(D)), Val(D))    # H[i][a][b] = ∂a ∂b u_i
    for k in eachindex(g.nodes)
        J = g.nodes[k]; uJ = SVector{D,T}(ntuple(d -> u[J, d], Val(D)))
        r += g.w[k] * (ρ[J] - 1); v += g.w[k] * uJ; G += SVector{D,T}(g.dw[k]) * uJ'
        H = add_second(H, uJ, g.d2[k])
    end
    return r, v, G, H
end

function put!(sim, I::CartesianIndex{D}, (r, v, G, H)) where {D}
    T = eltype(sim.f); c = velocities(sim.lattice); w = weights(sim.lattice, T); ω = T(shear_relaxation(sim.collision))
    fe = equilibrium(T(r), v, sim.lattice); FI = node_force(sim.force, I); divu = tr(G)
    ## 奇数次の非平衡部のうち、速度の 2 階微分に比例する項。TRT の展開で衝突後は (τ⁻ - 1)(τ⁺ - 1/2)(c·∇)² e⁻ から運動量の成分を除いたもの。
    ## これを落とすと、渡す分布に h² の誤差が残り、界面の法線方向に速度が変わる流れが 1 次になる
    a = SECOND[] ? (odd_time(sim.collision) - 1) * (1 / ω - T(0.5)) : zero(T)
    ## 同じく、速度の 2 乗の勾配に比例する項 -(τ⁻ - 1) w (9 (c·u)(c·Gc) - 3 c·(Gu + Gᵀu + u ∇·u))。質量と運動量の和は 0
    b = ADVECT[] ? odd_time(sim.collision) - 1 : zero(T)
    B = G * v + G' * v + v * divu
    M = SVector{D,T}(ntuple(i -> (sum(k -> H[i][k][k], 1:D) + 2 * sum(j -> H[j][i][j], 1:D)) / 3, Val(D)))
    Πo = ntuple(i -> SVector{D,T}(ntuple(j -> -(1 - ω) / ω * (1 + r) / 3 * (G[i, j] + G[j, i]), Val(D))), Val(D))
    high = initial_higher(sim.collision, sim.lattice, 1 + r, Πo, v)
    for q in eachindex(c)
        cq = SVector{D,T}(c[q]...)
        sim.f[I, q] = fe[q] + high[q] + w[q] * (3 * dot(cq, FI) / 2 - (1 - ω) / ω * 3 * (1 + r) * (dot(cq, G * cq) - divu / 3) +
            3a * (sum(i -> cq[i] * sum(k -> cq[k] * dot(cq, H[i][k]), 1:D), 1:D) - dot(cq, M)) -
            b * (9 * dot(cq, v) * dot(cq, G * cq) - 3 * dot(cq, B)))
    end
end

const SECOND = Ref(true)          # 2 階微分の項を入れるか(効果を見るため)
const ADVECT = Ref(true)          # 速度の 2 乗の勾配の項を入れるか(同)

restrict!(R::Rebuilt) = (macroscopic!(R.F); for g in R.covered; put!(R.C, g.I, gather(g, R.F.ρ, R.F.u)); end)

mean2(a, b) = (a + b) / 2
mean2(a::Tuple, b::Tuple) = mean2.(a, b)

function coarse_step!(R::Rebuilt)
    C, F = R.C, R.F
    macroscopic!(C); m0 = [gather(g, C.ρ, C.u) for g in R.ghosts]
    step!(C)
    macroscopic!(C); m1 = [gather(g, C.ρ, C.u) for g in R.ghosts]
    for (g, m) in zip(R.ghosts, m0); put!(F, g.I, m); end
    step!(F)
    for (g, a, b) in zip(R.ghosts, m0, m1); put!(F, g.I, mean2.(a, b)); end
    step!(F)
    ## 深い所の粗い節点は使わない。意味のない値が育たないように静止に戻す
    deep = CartesianIndices(ntuple(d -> first(R.box[d])+R.h[d]:last(R.box[d])-R.h[d], ndims(C.flags)))
    for q in axes(C.f, ndims(C.f)), X in deep; C.f[X, q] = 0; end
    restrict!(R)
    return R
end

# 有効な節点: `C` は矩形の外、`F` は縁の内側
const Pair2{D} = Union{Refined{D},Rebuilt{D}}
coarse_nodes(R) = [I for I in CartesianIndices(R.C.flags) if !(I in CartesianIndices(R.box))]
fine_nodes(R::Pair2{D}) where {D} =
    CartesianIndices(ntuple(d -> (1 + R.h[d]):(size(R.F.flags, d) - R.h[d]), D))

# 質量と運動量の合計(細かい節点を 1 とする体積で重みをつける。力がない場合)
function totals(R::Pair2{D}) where {D}
    c = velocities(R.C.lattice); t = zeros(D + 1)
    for (f, nodes, V) in ((R.C.f, coarse_nodes(R), 2^D), (R.F.f, fine_nodes(R), 1)), q in eachindex(c)
        a = V * sum(I -> f[I, q], nodes)
        t .+= a .* (1, c[q]...)
    end
    return t
end

# `vel(x, y)` は粗い格子の間隔を 1 とする座標の関数。`force` は粗い格子の加速度
function refined(lat, dims, box; ν, vel, rho = nothing, force = nothing, linear = true, corner = true, rebuilt = false,
                 op = ν -> TRT(; ν), T = Float64, extra_c = (;), extra_f = (;))
    at(x) = (I...) -> vel((I .- 0.5)...)
    fd = fine_dims(dims, box); pos(I) = fine_position(dims, box, I)
    fc = force === nothing ? (;) : (; force = (I...) -> force((I .- 0.5)...))
    ff = force === nothing ? (;) : (; force = (I...) -> force(pos(I)...) ./ 2)
    rc = rho === nothing ? (;) : (; density = (I...) -> rho((I .- 0.5)...)); rf = rho === nothing ? (;) : (; density = (I...) -> rho(pos(I)...))
    C = Simulation(lat, dims; collision = op(ν), T, velocity = at(0), fc..., rc..., extra_c...)
    F = Simulation(lat, fd; collision = op(2ν), T, velocity = (I...) -> vel(pos(I)...), ff..., rf..., extra_f...)
    rebuilt || return couple(C, F, box; linear, corner)
    R = couple_rebuilt(C, F, box); restrict!(R)
    return R
end

# ## 1. 静止と一様流、周期的な箱での保存

function conservation(; lat = D2Q9(), N = 32, steps = 300)
    D = length(velocities(lat)[1]); dims = ntuple(_ -> N, D)
    box = ntuple(d -> (N ÷ 3):(N ÷ 3 + N ÷ 3 - d), D)
    U = ntuple(d -> 0.05 / d, D)
    R = refined(lat, dims, box; ν = 0.02, vel = (x...) -> U)
    for _ in 1:steps; coarse_step!(R); end
    uc, uf = velocity(R.C), velocity(R.F)
    dev = max(maximum(abs(uc[I, d] - U[d]) for I in coarse_nodes(R), d in 1:D),
              maximum(abs(uf[I, d] - U[d]) for I in fine_nodes(R), d in 1:D))
    @printf("%s 一様流のずれ %.1e\n", nameof(typeof(lat)), dev)
    k = 2π / N
    vel(x...) = ntuple(d -> 0.03 + 0.04 * sin(k * x[mod1(d + 1, D)] + d) * cos(k * x[d]), D)
    for corner in (false, true), linear in (false, true)
        R = refined(lat, dims, box; ν = 0.02, vel, linear, corner)
        a = totals(R); for _ in 1:steps; coarse_step!(R); end
        d = totals(R) - a
        @printf("  角の規則 %-5s 線形 %-5s  質量 %.1e  運動量 %.1e(全質量 %d)\n", corner, linear, d[1],
                maximum(abs, d[2:end]), (2N)^D)
    end
    R = refined(lat, dims, box; ν = 0.02, vel, rebuilt = true)
    a = totals(R); for _ in 1:steps; coarse_step!(R); end
    d = totals(R) - a
    @printf("  作り直す方式  質量 %.1e  運動量 %.1e\n", d[1], maximum(abs, d[2:end]))
end

# ## 2. 界面が流れに平行・垂直なせん断流
#
# `u_x = U sin(ky)`。力で保つ定常の流れと、力がなく減衰する流れ。界面は `x` 一定(垂直)か `y` 一定(平行)。
# `:transverse` は `u_y = U sin(kx)` で、界面に沿う流れが界面の法線方向に変わる。格子を細かくするとき `U ∝ 1/N`、`ν` は一定。
# 一様な粗い格子・細かい格子の誤差も並べる。誤差は厳密解との差の L2 と最大を、`U` で割ったもの。

function shear(N; flow, box, forced, ν = 0.05, linear = true, rebuilt = false, op = ν -> TRT(; ν))
    dims = (N, N); k = 2π / N; U = 0.02 * 16 / N
    dir(s) = flow === :transverse ? (0.0, s) : (s, 0.0)
    prof(x, y) = sin(k * (flow === :transverse ? x : y))
    vel(x, y) = dir(U * prof(x, y)); g = ν * k^2 * U
    force = forced ? (x, y) -> dir(g * prof(x, y)) : nothing
    n = round(Int, (forced ? 6 : 1) / (ν * k^2)); decay = forced ? 1.0 : exp(-ν * k^2 * n)
    comp = flow === :transverse ? 2 : 1
    err(u, nodes, pos, V) = [(V, (u[I, comp] / U - decay * prof(pos(I)...))) for I in vec(collect(nodes))]
    stat(e) = (sqrt(sum(v * d^2 for (v, d) in e) / sum(first, e)), maximum(abs(last(p)) for p in e))
    function uniform(s)
        f = forced ? (; force = (I...) -> force(((I .- 0.5) ./ s)...) ./ s) : (;)
        sim = Simulation(D2Q9(), s .* dims; collision = op(s * ν), T = Float64, velocity = (I...) -> vel(((I .- 0.5) ./ s)...), f...)
        step!(sim, s * n)
        return stat(err(velocity(sim), CartesianIndices(sim.flags), I -> (Tuple(I) .- 0.5) ./ s, 1))
    end
    R = refined(D2Q9(), dims, box(N); ν, vel, force, linear, rebuilt, op)
    for _ in 1:n; coarse_step!(R); end
    e = vcat(err(velocity(R.C), coarse_nodes(R), I -> Tuple(I) .- 0.5, 4),
             err(velocity(R.F), fine_nodes(R), I -> fine_position(dims, R.box, I), 1))
    return (; refined = stat(e), coarse = uniform(1), fine = uniform(2))
end

const BOXES = (; normal = N -> (N÷4+1:3N÷4, 1:N), parallel = N -> (1:N, N÷4+1:3N÷4), patch = N -> (N÷4+1:3N÷4, N÷4+1:3N÷4))

function shear_table(; Ns = (16, 32, 64), rebuilt = false)
    cases = [(f, b, g, l) for f in (:streamwise, :transverse) for b in (:normal, :patch) for g in (false, true) for l in (false, true)]
    push!(cases, (:streamwise, :parallel, true, true), (:streamwise, :parallel, false, true))
    rebuilt && filter!(c -> c[4], cases)      # `linear` は関係しない
    res = Vector{Any}(undef, length(cases))
    Threads.@threads :dynamic for i in eachindex(cases)
        f, b, g, l = cases[i]
        res[i] = [shear(N; flow = f, box = BOXES[b], forced = g, linear = l, rebuilt) for N in Ns]
    end
    println("流れ 界面 力 線形 | L2 誤差 細分化(N = ", Ns, ") 次数 | 最大 | 一様・粗 L2 | 一様・細 L2")
    for (c, r) in zip(cases, res)
        e = [x.refined[1] for x in r]; p = log2.(e[1:end-1] ./ e[2:end])
        println(rpad(join(c, " "), 36), "| ", join((@sprintf("%.2e", x) for x in e), " "), " | ", join((@sprintf("%.2f", x) for x in p), " "),
                " | ", join((@sprintf("%.1e", x.refined[2]) for x in r), " "), " | ", join((@sprintf("%.1e", x.coarse[1]) for x in r), " "),
                " | ", join((@sprintf("%.1e", x.fine[1]) for x in r), " "))
    end
end

# ## 3. チャネル内の円柱(Schäfer–Turek 2D-1)
#
# 座標は円柱の直径 `Dc` 個の粗い節点を単位とし、領域の左端と下の壁が 0。流入・流出は粗い格子にあり、矩形は壁から離す。
# 一様な格子も同じ座標で作るので、同じ細かさの一様格子とは円柱のまわりの節点の位置が一致する。
# 合格の幅(測る前に決めた): 同じ細かさの一様格子との差が C_D で 0.5 %、C_L で 3 % 以内。
# 流入の節点は左端から半マスの所にあり、格子ごとに位置が違う。C_D は流入までの距離に敏感なので、一様な細かい格子は左端の節点を `cut` 個
# 削った場合も計算し、0 個と 1 個の平均を、粗い格子と同じ位置に流入がある場合の基準値とする。
# 定常の判定: 1/4 通過時間ごとの相対変化が 2 回続けて、C_D は `tol`、C_L は `100tol` 未満。

function cylinder_setup(Dc; method, scale = 1, umax = 0.06, span = ((1.0, 4.5), (1.0, 3.1)), Re = 20, cut = 0, op = OPS.trt, outflow = RegularizedOutflow())
    H = 41Dc ÷ 10; nx, ny = 22Dc, H + 2; ū = 2umax / 3; ν = ū * Dc / Re
    shape = Sphere((2.0Dc, 2.0Dc), Dc / 2); prof(y) = 4umax * y * (H - y) / H^2
    function channel(s)
        n = (s * nx - cut, s * H + 2); g = Grid(n; origin = (cut / s, -1 / s), spacing = 1 / s)
        y(j) = (j - 1.5) / s; wall(i, j) = j == 1 || j == n[2]
        body = s == scale && method === :uniform ? (; shape, grid = g) : (;)
        return Simulation(D2Q9(), n; collision = op(s * ν), T = Float64, solid = wall, outflow, body...,
            velocity = (i, j) -> wall(i, j) ? (0.0, 0.0) : (prof(y(j)), 0.0),
            velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (prof(y(j)), 0.0) : nothing,
            density_bc = (i, j) -> i == n[1] && !wall(i, j) ? 1.0 : nothing)
    end
    if method === :uniform
        sim = channel(scale); s = scale; advance! = n -> step!(sim, scale * n)
        isbody = issolid(sim); isbody[:, [1, end]] .= false; updates = scale * length(sim.flags)
        F = sim
    else
        s = 2; C = channel(1)
        box = (round(Int, span[1][1] * Dc)+1:round(Int, span[1][2] * Dc), round(Int, span[2][1] * Dc)+2:round(Int, span[2][2] * Dc)+1)
        fd = fine_dims((nx, ny), box); o = (first(box[1]) - 1 - 0.5, first(box[2]) - 2 - 0.5)
        F = Simulation(D2Q9(), fd; collision = op(2ν), T = Float64, shape, grid = Grid(fd; origin = o, spacing = 0.5),
                       velocity = (i, j) -> (prof(o[2] + (j - 0.5) / 2), 0.0))
        R = method === :rebuilt ? couple_rebuilt(C, F, box) : couple(C, F, box; linear = true)
        method === :rebuilt && restrict!(R)
        advance! = n -> (for _ in 1:n; coarse_step!(R); end)
        isbody = issolid(F); updates = length(C.flags) + 2 * length(F.flags)
    end
    return (; F, isbody, advance!, updates, ū, nx, s)
end

function cylinder(Dc; tol = 1e-5, maxflow = 12, kwargs...)
    (; F, isbody, advance!, updates, ū, nx, s) = cylinder_setup(Dc; kwargs...)
    coef() = 2 .* wall_force(F, isbody) ./ (ū^2 * s * Dc)
    block = round(Int, nx / ū / 4); cd = Inf; cl = Inf; hits = 0; n = 0; t = 0.0
    advance!(2)
    while n < 4maxflow && hits < 2
        t += @elapsed advance!(block); n += 1
        new = coef(); hits = abs(new[1] / cd - 1) < tol && abs(new[2] / cl - 1) < 100tol ? hits + 1 : 0; cd, cl = new
    end
    return (; cd, cl, flow = n / 4, converged = hits == 2, updates, t_per_step = t / (n * block))
end

function cylinder_case(Dc, method, scale; cut = 0, wide = false, umax = 0.06, op = :trt)
    span = wide ? ((0.6, 8.0), (0.6, 3.5)) : ((1.0, 4.5), (1.0, 3.1))
    r = cylinder(Dc; method, scale, cut, span, umax, op = OPS[op])
    @printf("円柱 %s umax = %.3f 項 %s cut = %d 矩形 %s Dc = %d %-8s 細かさ %d  C_D = %.4f  C_L = %.5f  通過 %.2f 回 収束 %s  更新数/粗ステップ %d  %.3f ms/粗ステップ\n",
            op, umax, ADVECT[], cut, wide ? "広い" : "狭い", Dc, method, method === :uniform ? scale * Dc : 2Dc, r.cd, r.cl, r.flow, r.converged, r.updates, 1e3 * r.t_per_step)
end

# ### 渦の出る流れ(2D-2、Re = 100)
#
# 合格の幅(測る前に決めた): 同じ細かさ・同じ流入位置の一様格子との差が C_D の最大 0.5 %、C_L の最大 2 %、St 0.5 % 以内で、
# かつ一様な粗い格子の差の 1/3 以下。最後の 10 周期と、その前の 10 周期を比べて、周期的になったかも見る。

function shedding(Dc; periods = 45, kwargs...)
    (; F, isbody, advance!, updates, ū, s) = cylinder_setup(Dc; Re = 100, kwargs...)
    every = max(1, round(Int, Dc / (0.3ū) / 200)); n = round(Int, periods * Dc / (0.3ū) / every)
    cd = zeros(n); cl = zeros(n); t = 0.0
    for i in 1:n
        t += @elapsed advance!(every)
        cd[i], cl[i] = 2 .* wall_force(F, isbody) ./ (ū^2 * s * Dc)
    end
    function stats(r)
        m = sum(cl[r]) / length(r); up = [i + (m - cl[i]) / (cl[i+1] - cl[i]) for i in r[1:end-1] if cl[i] < m <= cl[i+1]]
        St = length(up) > 1 ? (length(up) - 1) / ((up[end] - up[1]) * every) * Dc / ū : NaN
        ## 揚力の周期ごとに最大・最小を取って平均する(往復する圧力波の影響を小さくする)
        cyc = [r[1]-1+ceil(Int, a - r[1] + 1):r[1]-1+floor(Int, b - r[1] + 1) for (a, b) in zip(up, up[2:end])]
        avg(g, x) = isempty(cyc) ? NaN : sum(c -> g(x[c]), cyc) / length(cyc)
        return (avg(maximum, cd), avg(maximum, cl), avg(minimum, cl), St)
    end
    w = 2000
    return (; last = stats(n-w+1:n), before = stats(n-2w+1:n-w), updates, ms = 1e3t / (n * every))
end

const SPANS = (; narrow = ((1.0, 4.5), (1.0, 3.1)), wide = ((0.6, 12.0), (0.6, 3.5)))

function shedding_case(Dc, method, scale, cut, span; op = :rr, outflow = RegularizedOutflow())
    r = shedding(Dc; method, outflow, scale, cut, span = SPANS[span], op = OPS[op])
    f(x) = @sprintf("%.4f %.4f %.4f %.4f", x...)
    println("2D-2 $op Dc = $Dc $method 細かさ $(method === :uniform ? scale * Dc : 2Dc) cut = $cut $span | C_D最大 C_L最大 C_L最小 St: ", f(r.last), " | その前の 10 周期 ", f(r.before),
            @sprintf(" | 更新数/粗ステップ %d  %.3f ms", r.updates, r.ms))
end

# 速さ(粗い 1 ステップ = 細かい 2 ステップあたり)。ほかの計算を止めて測る。交互に 5 回測った中央値
function timing(; rounds = 5)
    for Dc in (10, 20)
        runs = [(name, cylinder_setup(Dc; Re = 100, op = OPS.rr, kw...)) for (name, kw) in
                (("一様・細", (; method = :uniform, scale = 2)), ("細分化・狭い", (; method = :rebuilt, span = SPANS.narrow)),
                 ("細分化・広い", (; method = :rebuilt, span = SPANS.wide)), ("一様・粗", (; method = :uniform, scale = 1)))]
        foreach(r -> r[2].advance!(3), runs); n = 2000 ÷ Dc; t = zeros(rounds, length(runs))
        for i in 1:rounds, j in eachindex(runs); t[i, j] = 1e3 * (@elapsed runs[j][2].advance!(n)) / n; end
        for j in eachindex(runs)
            x = sort(t[:, j]); @printf("Dc = %d スレッド %d %-8s 更新数 %7d  %.3f ms(%.3f〜%.3f)\n", Dc, Threads.nthreads(), runs[j][1], runs[j][2].updates, x[(end+1)÷2], x[1], x[end])
        end
    end
end

# ## 4. 界面を横切る渦、音波、質量のずれ
#
# Taylor–Green 渦を一様流に乗せ、角のある矩形を通す。流速と Re を固定(`ν ∝ N`)し、一様な細かい格子との差を見る。

childmean(u, X) = sum(u[2X[1]-1+a, 2X[2]-1+b, :] for a in 0:1, b in 0:1) ./ 4


# 速度と圧力 `p = (ρ - 1)/3`
fields(sim) = cat(velocity(sim), (density(sim) .- 1) ./ 3; dims = 3)
parts(d) = [d[1]^2 + d[2]^2, d[3]^2, d[3], 0.0]

# 速度の誤差、圧力の誤差、平均のずれを除いた圧力の誤差
rms(e, n, a) = (sqrt(e[1] / n) / a, sqrt(e[2] / n) / a^2, sqrt(max(e[2] / n - (e[3] / n)^2, 0)) / a^2)

function vortex(N; method, op = OPS.trt, U = 0.05, a = 0.03, Re = 100, passes = 1)
    k = 2π / N; ν = a * N / Re; n = round(Int, passes * N / U)
    vel(x, y) = (U + a * sin(k * x) * cos(k * y), 0.3U - a * cos(k * x) * sin(k * y))
    rho(x, y) = 1 + 0.75a^2 * (cos(2k * x) + cos(2k * y))
    uni(s) = (sim = Simulation(D2Q9(), (s * N, s * N); collision = op(s * ν), T = Float64, velocity = (I...) -> vel(((I .- 0.5) ./ s)...),
                               density = (I...) -> rho(((I .- 0.5) ./ s)...)); step!(sim, s * n); fields(sim))
    uf = uni(2); box = BOXES.patch(N)
    if method === :uniform
        uc = uni(1); e = sum(parts(uc[X, :] .- childmean(uf, X)) for X in CartesianIndices((N, N)))
        return rms(e, N^2, a)
    end
    R = refined(D2Q9(), (N, N), box; ν, vel, rho, op, rebuilt = method === :rebuilt)
    for _ in 1:n; coarse_step!(R); end
    uc, ur = fields(R.C), fields(R.F); e = zeros(4)
    for X in coarse_nodes(R); e += 4parts(uc[X, :] .- childmean(uf, X)); end
    for I in fine_nodes(R); J = CartesianIndex(Tuple(I) .- R.h .+ 2 .* (first.(box) .- 1)); e += parts(ur[I, :] .- uf[J, :]); end
    return rms(e, 4N^2, a)
end

function vortex_table(name; Ns = (16, 32, 64), Res = (100, 1000, 10000))
    for Re in Res, m in (:uniform, :volume, :rebuilt)
        e = [vortex(N; method = m, Re, op = OPS[name]) for N in Ns]
        print("渦 $name Re = ", rpad(Re, 6), rpad(m, 8))
        for (k, what) in ((1, "速度"), (2, "圧力"), (3, "圧力(平均のずれを除く)"))
            print(" | $what ", join((@sprintf("%.2e", x[k]) for x in e), " "), "  次数 ", join((@sprintf("%.2f", log2(e[i][k] / e[i+1][k])) for i in 1:length(e)-1), " "))
        end
        println()
    end
end

# 平面の音波のパルスが界面(`x` 一定)に入るときの反射。粗い側に残る密度のずれを、パルスの高さで割る。
function pulse(; method, σ = 6.0, amp = 1e-4, ν = 0.001)
    nx = 240; x0 = 60.0; cs = 1 / sqrt(3); box = (121:180, 1:4); n = round(Int, 110 / cs)   # パルスの中心は x = 170
    g(x, y) = amp * exp(-(x - x0)^2 / 2σ^2)
    uni = Simulation(D2Q9(), (nx, 4); collision = TRT(; ν), T = Float64, velocity = (i, j) -> (cs * g(i - 0.5, 0), 0.0), density = (i, j) -> 1 + g(i - 0.5, 0))
    R = refined(D2Q9(), (nx, 4), box; ν, vel = (x, y) -> (cs * g(x, y), 0.0), rho = (x, y) -> 1 + g(x, y), rebuilt = method === :rebuilt)
    step!(uni, n); for _ in 1:n; coarse_step!(R); end
    ρu, ρc, ρf = density(uni), density(R.C), density(R.F)
    fine = [(ρf[1+2i, 1] + ρf[2i, 1]) / 2 for i in 1:60]
    return maximum(abs(ρc[i, 1] - ρu[i, 1]) for i in 5:118) / amp, maximum(abs(fine[i] - ρu[120+i, 1]) for i in 3:58) / amp
end

function drift(; op = OPS.rr)
    N = 32; k = 2π / N; vel(x, y) = (0.03 + 0.04sin(k * y + 1) * cos(k * x), 0.03 + 0.04sin(k * x + 2) * cos(k * y))
    for ν in (0.02, 0.002)
        R = refined(D2Q9(), (N, N), (10:19, 10:18); ν, vel, op, rebuilt = true); m = totals(R)[1]; n = 0
        print("質量のずれ(全質量 4096) ν = $ν:")
        for t in (300, 1200, 4800, 19200, 76800); while n < t; coarse_step!(R); n += 1; end; @printf("  %d: %.2e", t, totals(R)[1] - m); end
        println()
    end
end

# ## 結果(2027-01-02、Apple M2、倍精度)
#
# **方式 B(作り直す方式)を選び、`src/refinement.jl` の `RefinedSimulation` にした。** 衝突則は RR(`RecursiveRegularized`)に限る。
#
# - **A(体積の方式)**: 質量と運動量は丸め誤差まで保存するが、界面を横切る流れで 1 次に近い。界面に垂直なせん断流では一様な粗い格子より悪い。
# - **B**: RR と BGK で、界面の角を横切る渦の速度が 2.1〜2.2 次(Re = 100〜10⁴)。圧力は平均のずれを除くとほぼ 2 次。
# - **TRT** は Re ≥ 1000 で A・B とも発散した。粘性が低いと奇数次の緩和時間が非常に長くなるためと見ている。
# - **音波の反射**(パルスの高さに対して、TRT): B 0.12 %・0.04 %、A 0.35 %・0.09 %(パルスの幅 σ = 4・8)。
# - **閉じた箱の質量のずれ**(RR、全質量に対して): ν = 0.02 で 0.0013 %、ν = 0.002 で 0.007〜0.009 %。どちらも頭打ち(76800 ステップまで)。
#
# 渦の出る円柱(2D-2、RR、`AbsorbingOutflow`、粗い格子 D = 20、物体のまわり D = 40、最後の 10 周期の平均):
#
# | 格子 | C_D 最大 | C_L 最大 | C_L 最小 | St |
# |---|---|---|---|---|
# | 一様 D = 40、左端を削らない | 3.2603 | 0.9945 | −1.0295 | 0.3024 |
# | 一様 D = 40、左端を 1 列削る | 3.2760 | 1.0123 | −1.0481 | 0.3029 |
# | 細分化(狭い矩形) | 3.2653 | 1.0033 | −1.0385 | 0.3027 |
# | 一様 D = 20 | 3.2777 | 0.9511 | −0.9859 | 0.3018 |
#
# 流入節点の位置は格子ごとに半格子ずれるので、一様 D = 40 の 2 本で挟む。細分化の値は 2 本の間に入る。文献値(3.2274、0.9866、−1.0213、0.3018)
# との差は、一様な細かい格子にもある誤差(圧縮性など)による分を含む。
#
# 粗い 1 ステップの時間(単独で計測、5 回の中央値): 一様 D = 40 は 1 スレッド 7.41 ms・4 スレッド 2.48 ms、`RefinedSimulation` は 1.58 ms・0.58 ms。

if abspath(PROGRAM_FILE) == @__FILE__
    what = isempty(ARGS) ? "all" : ARGS[1]
    what in ("all", "conservation") && conservation()
    what in ("all", "conservation3d") && conservation(; lat = D3Q19(), N = 15, steps = 60)
    what in ("all", "shear") && shear_table()
    what in ("all", "shear_rebuilt") && shear_table(; rebuilt = true)
    what == "cylinder" && cylinder_case(parse(Int, ARGS[2]), Symbol(ARGS[3]), parse(Int, ARGS[4]);
                                         cut = length(ARGS) > 4 ? parse(Int, ARGS[5]) : 0, wide = "wide" in ARGS,
                                         umax = "slow" in ARGS ? 0.03 : 0.06,
                                         op = "bgk" in ARGS ? :bgk : "rr" in ARGS ? :rr : :trt)
    what == "shedding" && shedding_case(parse(Int, ARGS[2]), Symbol(ARGS[3]), parse(Int, ARGS[4]), parse(Int, ARGS[5]), Symbol(ARGS[6]);
                                         outflow = "extrapolated" in ARGS ? ExtrapolatedOutflow() : "absorbing" in ARGS ? AbsorbingOutflow() : RegularizedOutflow())
    what == "timing" && timing()
    what in ("all", "vortex") && vortex_table(Symbol(ARGS[2]))
    what in ("all", "drift") && drift()
    what in ("all", "pulse") && for m in (:volume, :rebuilt), σ in (4.0, 8.0)
        a, b = pulse(; method = m, σ); @printf("音波 %-8s σ = %.0f  粗い側に残るずれ %.1e  細かい側の一様な粗い格子との差 %.1e\n", m, σ, a, b)
    end
end
