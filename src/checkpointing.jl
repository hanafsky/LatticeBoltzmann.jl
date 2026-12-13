# Checkpointing for the adjoint (issue #85).
#
# The unsteady adjoint uses the forward states f^0 … f^N in reverse order. Storing them all takes
# `(N + 1) × the distribution array` of memory, so only the states at some times (checkpoints) are kept,
# and the rest are rebuilt by recomputing forward from a checkpoint. The forward pass is deterministic
# (per-node writes only, no reductions), so a recomputed state matches the stored one bit for bit.
#
# Storing and replaying are confined to `_reverse_sweep!` in this file. The caller (`_adjoint_gradient`
# in adjoint.jl) passes three functions:
#
#     step!(dst, src)       # one forward step (dst ← Φ(src))
#     onforward(n, f)       # when state f^n is first produced (once each, in the order n = 0, 1, …, N)
#     onreverse(n, f)       # the reverse processing (once each, in the order n = N, N-1, …, 0)
#
# An array passed to `onreverse` may be overwritten after the call returns.

"""
    BinomialCheckpoints(snapshots)

Binomial checkpointing (Griewank's Revolve type), passed as `checkpoints` to [`adjoint_gradient`](@ref).
It keeps at most `snapshots` states (checkpoints) at a time (including the initial state) and proceeds
in the order that minimizes forward recomputation under that limit. `snapshots ≥ 1`.

For an unroll of `nsteps` steps, with the smallest `t` such that `β(s, t) = binomial(s + t, s) ≥ nsteps`,
the number of forward steps (including the first pass) is about `t × nsteps` (`s = snapshots`). The
memory is `s` states plus a few work arrays, independent of the unroll length.
"""
struct BinomialCheckpoints
    snapshots::Int
    function BinomialCheckpoints(s::Integer)
        s >= 1 || throw(ArgumentError("the number of snapshots of BinomialCheckpoints must be at least 1: $s"))
        return new(Int(s))
    end
end

# Uniform checkpointing: store every `interval` steps. `interval = 1` stores everything.
struct UniformCheckpoints
    interval::Int
end

"""
    checkpoint_schedule(checkpoints, nsteps)

Convert the `checkpoints` value of [`adjoint_gradient`](@ref) into the internal schedule.

- `:all`: store every step (`interval = 1`)
- a positive integer `k`: store every `k` steps and, in the reverse pass, recompute forward segment by segment
- `:auto`: `k = round(√nsteps)` (memory of about `2√nsteps` states)
- [`BinomialCheckpoints`](@ref)`(s)`: binomial checkpointing with at most `s` states
"""
function checkpoint_schedule(c::Symbol, nsteps::Integer)
    c === :all && return UniformCheckpoints(1)
    c === :auto && return UniformCheckpoints(max(1, round(Int, sqrt(nsteps))))
    throw(ArgumentError("checkpoints must be :all, :auto, a positive integer or BinomialCheckpoints(s): :$c"))
end
checkpoint_schedule(b::Bool, nsteps::Integer) = throw(ArgumentError(
    "checkpoints must be :all, :auto, a positive integer or BinomialCheckpoints(s): $b"))
function checkpoint_schedule(k::Integer, nsteps::Integer)
    k >= 1 || throw(ArgumentError("checkpoints (the storage interval) must be at least 1: $k"))
    return UniformCheckpoints(Int(k))
end
checkpoint_schedule(b::BinomialCheckpoints, nsteps::Integer) = b
checkpoint_schedule(c, nsteps::Integer) = throw(ArgumentError(
    "checkpoints must be :all, :auto, a positive integer or BinomialCheckpoints(s): $c"))

# Storage for the state arrays. Arrays no longer needed go back to `pool` and are reused (rather than
# returned to the GC, which makes the peak memory predictable). Only `step!` destinations go into the
# pool, so solid nodes stay zero (the forward kernel writes zero to solid nodes or does not write them).
# The caller's initial state `f0` never goes into `pool`.
mutable struct StateTape{A}
    const f0::A
    const pool::Vector{A}
    ## Number of arrays this tape allocated (they are reused, so this is the peak memory)
    allocated::Int
    ## Number of states held as checkpoints (including the initial state), and its maximum
    held::Int
    peak_held::Int
    ## Number of `step!` calls (including the first forward pass)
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

Advance `N` steps forward and pass the states to `onreverse` in reverse order (see the comment at the
top of the file). The returned tape holds the number of arrays allocated (`allocated`), the maximum
number of checkpoints held at once (`peak_held`, including the initial state) and the number of `step!`
calls (`steps`).
"""
function _reverse_sweep!(sched::UniformCheckpoints, f0, N::Int, step!::S, onforward::O,
                         onreverse::R) where {S,O,R}
    tape = StateTape(f0)
    k = sched.interval
    ## Forward: keep the states 0, k, 2k, … (< N) as checkpoints
    checkpoints = [f0]
    onforward(0, f0)
    cur = f0
    for n in 1:N
        dst = _take!(tape)
        _step!(tape, step!, dst, cur)
        ## Reuse the previous state unless it is a checkpoint
        (n - 1) % k == 0 || _give!(tape, cur)
        cur = dst
        onforward(n, cur)
        if n % k == 0 && n < N
            push!(checkpoints, cur)
            _hold!(tape)
        end
    end
    ## Reverse. f^N is the final state of the forward pass, used as is
    onreverse(N, cur)
    N == 0 && return tape
    ## f^N is not a checkpoint (it never starts a segment), so return it right away
    _give!(tape, cur)
    segment = typeof(f0)[]
    for i in length(checkpoints):-1:1
        s = (i - 1) * k
        e = min(s + k, N)
        ## Recompute the states of segment [s, e) from checkpoint f^s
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

# β(s, t) = binomial(s + t, s): the maximum number of steps that can be reversed with s snapshots
# (including the initial state) when each forward step may be recomputed at most t times (Griewank 1992).
_binomial_reach(s::Int, t::Int) = binomial(s + t, s)

"""
    binomial_split(l, s) -> m

In binomial checkpointing, where to place the next checkpoint (`m` steps after the start of the
segment) when reversing a segment of `l` steps with `s` snapshots (including the state at the start of
the segment). `l ≥ 2`, `s ≥ 2`.

With `t` such that `β(s, t-1) < l ≤ β(s, t)`, keeping the later segment within
`β(s-1, t-1) ≤ l - m ≤ β(s-1, t)` and the earlier one within `β(s, t-2) ≤ m ≤ β(s, t-1)` minimizes the
number of forward steps `p(l, s) = min_m [m + p(l-m, s-1) + p(m, s)] = t l - β(s+1, t-1)`. The recursion,
the closed form and the definition of `t` agree with Proposition 2.1 and Eq. (13) of H. Zhang and
E. M. Constantinescu, "Optimal checkpointing for adjoint multistage time-stepping schemes",
arXiv:2106.13879, which quote A. Griewank and A. Walther, "Algorithm 799: revolve", ACM Trans. Math. Softw.
26, 19–45 (2000) (checked against Zhang & Constantinescu; Griewank & Walther itself was not accessible).
The range of `m` above is not stated there. A test compares the number of forward steps obtained with the
split chosen here against the dynamic-programming optimum. Within that range the later segment is taken as
long as possible.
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
    ## frontier: the largest index of a state computed so far (so that onforward is called once each)
    frontier = Ref(0)
    _binomial!(tape, frontier, f0, 0, N, N, min(sched.snapshots, N), step!, onforward, onreverse)
    return tape
end

# Build the state n steps after f^a in a new (tape) array. f^a is not modified.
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

# Reverse the segment [a, b) (onreverse in the order n = b-1, …, a). f^a is a checkpoint already held,
# and s is the number of snapshots available including it. For the segment with b = N, f^N is processed first.
function _binomial!(tape::StateTape, frontier, fa, a::Int, b::Int, N::Int, s::Int, step!::S, onforward::O,
                    onreverse::R) where {S,O,R}
    l = b - a
    if l <= s + 1
        ## All states of the segment fit (f^{a+1} … f^{b-2} as checkpoints, f^{b-1} as work array).
        ## Same number of steps as binomial_split choosing m = 1 every time, without deep recursion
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
        ## The only snapshot is the initial state: advance again from f^a every time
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
