# 随伴の checkpointing(issue #85)。
#
# 非定常の随伴は、順方向の状態 f^0 … f^N を逆の順に使う。全部を保存するとメモリが
# `(N + 1) × 分布の配列` になるので、一部の時刻の状態(チェックポイント)だけを持ち、残りは
# チェックポイントから順方向を計算し直して作る。順方向は決定的(節点ごとの書き込みだけで、和を取らない)
# なので、計算し直した状態は保存した状態とビット単位で一致する。
#
# 保存と再生はこのファイルの `_reverse_sweep!` に閉じ込める。呼び出し側(adjoint.jl の
# `_adjoint_gradient`)は
#
#     step!(dst, src)       # 順方向の1ステップ(dst ← Φ(src))
#     onforward(n, f)       # 状態 f^n が初めてできたとき(n = 0, 1, …, N の順に1回ずつ)
#     onreverse(n, f)       # 逆向きの処理(n = N, N-1, …, 0 の順に1回ずつ)
#
# の3つを渡す。`onreverse` に渡した配列は、呼び出しから戻ったあと書き換えられることがある。

"""
    BinomialCheckpoints(snapshots)

[`adjoint_gradient`](@ref) の `checkpoints` に渡す、binomial checkpointing(Griewank の Revolve 型)の指定。
同時に持つ状態(チェックポイント)を `snapshots` 個(初期状態を含む)に抑え、その条件で順方向の計算し直しが
最も少なくなる順に進める。`snapshots ≥ 1`。

`nsteps` ステップの展開で、`β(s, t) = binomial(s + t, s) ≥ nsteps` となる最小の `t` を使うと、順方向の
ステップ数は(最初の1回を含めて)およそ `t × nsteps` で済む(`s = snapshots`)。メモリは状態 `s` 個と作業用の
数個で、展開の長さによらない。
"""
struct BinomialCheckpoints
    snapshots::Int
    function BinomialCheckpoints(s::Integer)
        s >= 1 || throw(ArgumentError("BinomialCheckpoints のスナップショット数は1以上にしてください: $s"))
        return new(Int(s))
    end
end

# 一様な checkpointing: `interval` ステップごとに保存する。`interval = 1` が全保存。
struct UniformCheckpoints
    interval::Int
end

"""
    checkpoint_schedule(checkpoints, nsteps)

[`adjoint_gradient`](@ref) の `checkpoints` の値を、内部のスケジュールに直す。

- `:all`: 全ステップを保存する(`interval = 1`)
- 正の整数 `k`: `k` ステップごとに保存し、逆向きには区間ごとに順方向を計算し直す
- `:auto`: `k = round(√nsteps)`(メモリは状態およそ `2√nsteps` 個)
- [`BinomialCheckpoints`](@ref)`(s)`: 状態を `s` 個までに抑える binomial checkpointing
"""
function checkpoint_schedule(c::Symbol, nsteps::Integer)
    c === :all && return UniformCheckpoints(1)
    c === :auto && return UniformCheckpoints(max(1, round(Int, sqrt(nsteps))))
    throw(ArgumentError("checkpoints は :all、:auto、正の整数、BinomialCheckpoints(s) のどれかにしてください: :$c"))
end
checkpoint_schedule(b::Bool, nsteps::Integer) = throw(ArgumentError(
    "checkpoints は :all、:auto、正の整数、BinomialCheckpoints(s) のどれかにしてください: $b"))
function checkpoint_schedule(k::Integer, nsteps::Integer)
    k >= 1 || throw(ArgumentError("checkpoints(保存の間隔)は1以上にしてください: $k"))
    return UniformCheckpoints(Int(k))
end
checkpoint_schedule(b::BinomialCheckpoints, nsteps::Integer) = b
checkpoint_schedule(c, nsteps::Integer) = throw(ArgumentError(
    "checkpoints は :all、:auto、正の整数、BinomialCheckpoints(s) のどれかにしてください: $c"))

# 状態の配列の置き場。使い終わった配列は `pool` に戻して使い回す(GC に返すより、ピークのメモリが読める)。
# 使い回す配列には `step!` の書き込み先だけを入れるので、固体節点はゼロのまま(順方向のカーネルは固体節点に
# ゼロを書くか、書かない)。呼び出し側の初期状態 `f0` は `pool` に入れない。
mutable struct StateTape{A}
    const f0::A
    const pool::Vector{A}
    ## このテープが確保した配列の数(使い回すので、これがピークのメモリ)
    allocated::Int
    ## チェックポイントとして持っている状態の数(初期状態を含む)と、その最大
    held::Int
    peak_held::Int
    ## `step!` を呼んだ回数(最初の順方向を含む)
    steps::Int
end
StateTape(f0::A) where {A} = StateTape{A}(f0, A[], 0, 1, 1, 0)

function _take!(tape::StateTape)
    isempty(tape.pool) || return pop!(tape.pool)
    tape.allocated += 1
    return zero(tape.f0)
end
_give!(tape::StateTape, f) = (f === tape.f0 || push!(tape.pool, f); nothing)

function _hold!(tape::StateTape)
    tape.held += 1
    tape.peak_held = max(tape.peak_held, tape.held)
    return nothing
end
_unhold!(tape::StateTape) = (tape.held -= 1; nothing)

@inline function _step!(tape::StateTape, step!, dst, src)
    step!(dst, src)
    tape.steps += 1
    return dst
end

"""
    _reverse_sweep!(schedule, f0, N, step!, onforward, onreverse) -> StateTape

順方向に `N` ステップ進めて、状態を逆の順に `onreverse` へ渡す(ファイル冒頭の説明)。戻り値のテープに、
確保した配列の数(`allocated`)、同時に持ったチェックポイントの数(`peak_held`、初期状態を含む)、
`step!` を呼んだ回数(`steps`)が入る。
"""
function _reverse_sweep!(sched::UniformCheckpoints, f0, N::Int, step!::S, onforward::O,
                         onreverse::R) where {S,O,R}
    tape = StateTape(f0)
    k = sched.interval
    ## 順方向: 0, k, 2k, … (< N) の状態をチェックポイントとして持つ
    checkpoints = [f0]
    onforward(0, f0)
    cur = f0
    for n in 1:N
        dst = _take!(tape)
        _step!(tape, step!, dst, cur)
        ## 1つ前の状態がチェックポイントでなければ、使い回す
        (n - 1) % k == 0 || _give!(tape, cur)
        cur = dst
        onforward(n, cur)
        if n % k == 0 && n < N
            push!(checkpoints, cur)
            _hold!(tape)
        end
    end
    ## 逆方向。f^N は順方向の終わりの状態をそのまま使う
    onreverse(N, cur)
    N == 0 && return tape
    ## f^N はチェックポイントにしない(区間の始めにならない)ので、すぐ戻す
    _give!(tape, cur)
    segment = typeof(f0)[]
    for i in length(checkpoints):-1:1
        s = (i - 1) * k
        e = min(s + k, N)
        ## 区間 [s, e) の状態を、チェックポイント f^s から計算し直す
        push!(segment, checkpoints[i])
        for n in s+1:e-1
            push!(segment, _step!(tape, step!, _take!(tape), segment[end]))
        end
        for n in e-1:-1:s
            onreverse(n, segment[n-s+1])
        end
        for f in segment
            _give!(tape, f)
        end
        empty!(segment)
        checkpoints[i] = f0
        i > 1 && _unhold!(tape)
    end
    return tape
end

# β(s, t) = binomial(s + t, s): スナップショット s 個(初期状態を含む)で、順方向をそれぞれ t 回まで
# 計算し直してよいとき、逆向きに処理できるステップ数の上限(Griewank 1992)。
_binomial_reach(s::Int, t::Int) = binomial(s + t, s)

"""
    binomial_split(l, s) -> m

binomial checkpointing で、`l` ステップの区間をスナップショット `s` 個(区間の始めの状態を含む)で逆向きに
処理するとき、次のチェックポイントを置く位置(区間の始めから `m` ステップ先)。`l ≥ 2`、`s ≥ 2`。

`β(s, t-1) < l ≤ β(s, t)` となる `t` について、後ろの区間を `β(s-1, t-1) ≤ l - m ≤ β(s-1, t)`、
前の区間を `β(s, t-2) ≤ m ≤ β(s, t-1)` に収めると、順方向のステップ数
`p(l, s) = min_m [m + p(l-m, s-1) + p(m, s)] = t l - β(s+1, t-1)` が最小になる(Griewank 1992 の
記述による。記憶による、未照合。最小になることは動的計画法と比べるテストで確かめている)。その範囲で
後ろの区間をできるだけ長くとる。
"""
function binomial_split(l::Int, s::Int)
    t = 0
    while _binomial_reach(s, t) < l
        t += 1
    end
    lower = t >= 2 ? _binomial_reach(s, t - 2) : 1
    return clamp(max(lower, l - _binomial_reach(s - 1, t)), 1, l - 1)
end

function _reverse_sweep!(sched::BinomialCheckpoints, f0, N::Int, step!::S, onforward::O,
                         onreverse::R) where {S,O,R}
    tape = StateTape(f0)
    onforward(0, f0)
    if N == 0
        onreverse(0, f0)
        return tape
    end
    ## frontier: 初めて計算した状態の添字の最大(onforward を1回ずつ呼ぶため)
    frontier = Ref(0)
    _binomial!(tape, frontier, f0, 0, N, N, min(sched.snapshots, N), step!, onforward, onreverse)
    return tape
end

# f^a から n ステップ進めた状態を、新しい(テープの)配列に作る。f^a は書き換えない。
function _advance!(tape::StateTape, frontier, fa, a::Int, n::Int, step!::S, onforward::O) where {S,O}
    cur = fa
    for j in 1:n
        dst = _take!(tape)
        _step!(tape, step!, dst, cur)
        cur === fa || _give!(tape, cur)
        cur = dst
        if a + j > frontier[]
            frontier[] = a + j
            onforward(a + j, cur)
        end
    end
    return cur
end

# 区間 [a, b) を逆向きに処理する(n = b-1, …, a の順に onreverse)。f^a は持っているチェックポイントで、
# s はそれを含めて使ってよいスナップショットの数。b = N の区間では、最初に f^N も処理する。
function _binomial!(tape::StateTape, frontier, fa, a::Int, b::Int, N::Int, s::Int, step!::S, onforward::O,
                    onreverse::R) where {S,O,R}
    l = b - a
    if l <= s + 1
        ## 区間の状態を全部持てる(f^{a+1} … f^{b-2} をチェックポイント、f^{b-1} を作業用に)。
        ## binomial_split が m = 1 を選び続ける場合と同じステップ数で、再帰が深くならない
        states = [fa]
        for n in a+1:b-1
            push!(states, _advance!(tape, frontier, states[end], n - 1, 1, step!, onforward))
            n < b - 1 && _hold!(tape)
        end
        if b == N
            fN = _advance!(tape, frontier, states[end], b - 1, 1, step!, onforward)
            onreverse(N, fN)
            _give!(tape, fN)
        end
        for n in b-1:-1:a
            onreverse(n, states[n-a+1])
            if n > a
                _give!(tape, states[n-a+1])
                n < b - 1 && _unhold!(tape)
            end
        end
    elseif s == 1
        ## スナップショットが始めの状態だけ: 毎回 f^a から進め直す
        for n in b-1:-1:a+1
            fn = _advance!(tape, frontier, fa, a, n - a, step!, onforward)
            if n == b - 1 && b == N
                fN = _advance!(tape, frontier, fn, n, 1, step!, onforward)
                onreverse(N, fN)
                _give!(tape, fN)
            end
            onreverse(n, fn)
            _give!(tape, fn)
        end
        onreverse(a, fa)
    else
        m = binomial_split(l, s)
        fm = _advance!(tape, frontier, fa, a, m, step!, onforward)
        _hold!(tape)
        _binomial!(tape, frontier, fm, a + m, b, N, s - 1, step!, onforward, onreverse)
        _give!(tape, fm)
        _unhold!(tape)
        _binomial!(tape, frontier, fa, a, a + m, N, s, step!, onforward, onreverse)
    end
    return nothing
end
