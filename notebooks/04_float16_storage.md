# Float16 で分布を保持できるか

分布を Float16 で保存し、計算は Float32 で行えば、メモリも帯域も半分になる。
それが成り立つには、各バックエンドで Float16 の読み書き(Float32 との変換)が
効率よくコンパイルされる必要がある。ここでは最小のカーネルでそれを確かめる。

カーネルは LBM の1ステップと同じ形にしてある: 節点ごとに Q 個の値を読み、
Float32 で少し計算し、Q 個の値を別の配列に書く。

````julia
using KernelAbstractions
using Metal
using Printf

const Q = 19

@inline load(a, I, ::Type{T}) where {T} = ntuple(q -> T(@inbounds a[I, q]), Val(Q))

@kernel inbounds = true function relax_kernel!(b, @Const(a), ::Type{T}) where {T}
    I = @index(Global, Cartesian)
    x = load(a, I, T)
    m = sum(x) / Q
    ω = T(0.5)
    ntuple(q -> (b[I, q] = x[q] - ω * (x[q] - m); nothing), Val(Q))
end
````

````
relax_kernel! (generic function with 4 methods)
````

保存の型 `S`、計算の型 `T` で `n` ステップ進めた結果をホストの配列で返す。初期値 `x0` は共通。

````julia
function run(backend, S, T, x0, n)
    dims = size(x0)[1:end-1]
    a = KernelAbstractions.allocate(backend, S, size(x0))
    b = KernelAbstractions.allocate(backend, S, size(x0))
    copyto!(a, S.(x0))
    kernel! = relax_kernel!(backend)
    t0 = time_ns()
    for _ in 1:n
        kernel!(b, a, T; ndrange = dims)
        a, b = b, a
    end
    KernelAbstractions.synchronize(backend)
    return Array(a), (time_ns() - t0) / 1e9
end
````

````
run (generic function with 1 method)
````

速度(MLUPS相当)。`reps` 回の最良値。

````julia
function throughput(backend, S, T, x0; steps = 20, reps = 3)
    run(backend, S, T, x0, 2)                                # ウォームアップ
    best = minimum(run(backend, S, T, x0, steps)[2] for _ in 1:reps)
    return prod(size(x0)[1:end-1]) * steps / best / 1e6
end
````

````
throughput (generic function with 1 method)
````

精度。平均への緩和なので、節点ごとの和は厳密には保存される。数ステップ後に

- 節点ごとの和が初期値(保存の型に丸めた後)からどれだけずれたかの最大値
- 同じ計算を Float32 保存でやった結果との、要素ごとの差の最大値

を見る。値は LBM の重みを引いた分布を想定して 0.01 程度の大きさにする。

````julia
nodesum(a) = dropdims(sum(Float64, a; dims = ndims(a)); dims = ndims(a))

function precision(backend, S, T, x0; steps = 5)
    a, _ = run(backend, S, T, x0, steps)
    ref, _ = run(backend, Float32, T, x0, steps)
    drift = maximum(abs, nodesum(a) .- nodesum(S.(x0)))
    return drift, maximum(abs, Float64.(a) .- Float64.(ref))
end
````

````
precision (generic function with 1 method)
````

## 結果

コンパイルできない組み合わせはエラーの種類だけ記録する。

````julia
function report(; dims = (120, 120, 120))
    x0 = 0.01f0 .* (rand(Float32, dims..., Q) .- 0.5f0)
    @printf("値の大きさ: %.3g(最大)\n", maximum(abs, x0))
    @printf("%-6s %-8s %10s %16s %18s\n", "backend", "保存", "MLUPS", "節点和のずれ", "Float32保存との差")
    for (name, backend) in (("CPU", CPU()), ("Metal", MetalBackend())), S in (Float32, Float16)
        try
            m = throughput(backend, S, Float32, x0)
            drift, diff = precision(backend, S, Float32, x0)
            @printf("%-6s %-8s %10.1f %16.2e %18.2e\n", name, S, m, drift, diff)
        catch e
            @printf("%-6s %-8s %10s   %s\n", name, S, "失敗", nameof(typeof(e)))
        end
    end
end

report()
````

````
値の大きさ: 0.005(最大)
backend 保存          MLUPS     節点和のずれ  Float32保存との差
CPU    Float32       113.7         1.35e-08           0.00e+00
CPU    Float16       145.7         2.53e-05           2.32e-06
Metal  Float32       354.5         1.35e-08           0.00e+00
Metal  Float16       839.9         2.53e-05           2.32e-06

````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

