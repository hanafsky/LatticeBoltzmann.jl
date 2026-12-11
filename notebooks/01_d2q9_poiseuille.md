# D2Q9 Poiseuille流れ: 新設計の最小の縦切り

書き直しの最初の試作。次の設計要素を1本のスクリプトで確かめる。

- 格子をシングルトン型 `D2Q9` で表し、速度集合と重みをコンパイル時定数にする
- 精度 `T` を1つの型パラメータで通し、Float32 / Float64 の両方で動かす
- カーネル本体は `@inline` の普通の関数で書き、KernelAbstractions の `@kernel` は薄い殻にする
- 同じカーネルを CPU と Metal で動かす

問題設定は体積力駆動の平行平板間流れ。x方向は周期、y方向の上下はhalfway bounce-backの壁。
壁は格子点の半格子外側(y = 1/2 と y = ny + 1/2)にあり、流路幅は H = ny。解析解は

```math
u_x(y) = \frac{g}{2\nu}\, y\,(H - y), \qquad y = j - \tfrac12
```

````julia
using KernelAbstractions
using StaticArrays
const KA = KernelAbstractions
````

````
KernelAbstractions
````

## 格子記述子

フィールドを持たない型にして、速度・重み・逆方向を関数で返す。
戻り値はタプルなので、カーネルの中では定数として畳み込まれる。

````julia
struct D2Q9 end

nq(::D2Q9) = 9
velocities(::D2Q9) = (
    SVector(0, 0),
    SVector(1, 0), SVector(0, 1), SVector(-1, 0), SVector(0, -1),
    SVector(1, 1), SVector(-1, 1), SVector(-1, -1), SVector(1, -1),
)
opposite(::D2Q9) = (1, 4, 5, 2, 3, 8, 9, 6, 7)
function weights(::D2Q9, ::Type{T}) where {T}
    a, b, c = T(4) / 9, T(1) / 9, T(1) / 36
    return (a, b, b, b, b, c, c, c, c)
end
````

````
weights (generic function with 1 method)
````

## カーネル本体(普通の関数)

ここはバックエンドを知らない。JETやAllocCheckで直接調べられるよう、`@kernel` の外に置く。
浮動小数リテラルは使わず、すべて `T(...)` から作る(MetalはFloat64を扱えない)。

pull streaming: 行き先 (i, j) に入ってくる分布を上流から集める。
上流が壁の外なら、自分の逆方向の分布を使う(halfway bounce-back)。

````julia
@inline function pull(f, lat, i, j)
    nx, ny = size(f, 1), size(f, 2)
    c = velocities(lat)
    opp = opposite(lat)
    return ntuple(Val(nq(lat))) do q
        is = i - c[q][1]
        is = ifelse(is < 1, nx, ifelse(is > nx, 1, is))   # x方向は周期
        js = j - c[q][2]
        inside = (1 <= js) & (js <= ny)
        @inbounds inside ? f[is, js, q] : f[i, j, opp[q]]
    end
end
````

````
pull (generic function with 1 method)
````

密度と速度。Guo forcingでは速度に F/2 を加える。

````julia
@inline function moments(fl::NTuple{Q,T}, lat, F) where {Q,T}
    c = velocities(lat)
    ρ = sum(fl)
    j = sum(ntuple(q -> fl[q] * c[q], Val(Q))) + F / 2
    return ρ, j / ρ
end

@inline function equilibrium(ρ::T, u, lat, q) where {T}
    c = velocities(lat)[q]
    w = weights(lat, T)[q]
    cu = c[1] * u[1] + c[2] * u[2]
    uu = u[1] * u[1] + u[2] * u[2]
    return w * ρ * (1 + 3 * cu + T(9) / 2 * cu * cu - T(3) / 2 * uu)
end
````

````
equilibrium (generic function with 1 method)
````

BGK衝突とGuoの外力項。

````julia
@inline function collide_bgk(fl::NTuple{Q,T}, ρ, u, lat, ω::T, F) where {Q,T}
    cs = velocities(lat)
    ws = weights(lat, T)
    return ntuple(Val(Q)) do q
        c = cs[q]
        cu = c[1] * u[1] + c[2] * u[2]
        S = ws[q] * (3 * ((c[1] - u[1]) * F[1] + (c[2] - u[2]) * F[2]) +
                     9 * cu * (c[1] * F[1] + c[2] * F[2]))
        fl[q] - ω * (fl[q] - equilibrium(ρ, u, lat, q)) + (1 - ω / 2) * S
    end
end
````

````
collide_bgk (generic function with 1 method)
````

## KernelAbstractionsの殻

streamingと衝突を1つのカーネルに融合する(二格子pull)。

````julia
@kernel inbounds = true function stream_collide!(fnew, @Const(f), lat, ω, F)
    i, j = @index(Global, NTuple)
    fl = pull(f, lat, i, j)
    ρ, u = moments(fl, lat, F)
    fo = collide_bgk(fl, ρ, u, lat, ω, F)
    for q in 1:nq(lat)
        fnew[i, j, q] = fo[q]
    end
end
````

````
stream_collide! (generic function with 4 methods)
````

## 実行ドライバ

引数は緩い型で受け、ここで `T` に揃えてからカーネルに渡す(関数バリア)。

````julia
function run_poiseuille(; backend = CPU(), T = Float64, nx = 4, ny = 32,
                        τ = 0.5 + sqrt(3 / 16), umax = 0.05, nsteps = 40_000)
    lat = D2Q9()
    ν = (τ - 0.5) / 3
    g = 8 * ν * umax / ny^2
    ω = T(1 / τ)
    F = SVector{2,T}(g, 0)

    f0 = zeros(T, nx, ny, nq(lat))
    for q in 1:nq(lat)
        f0[:, :, q] .= weights(lat, T)[q]          # 静止・密度1
    end
    f = KA.allocate(backend, T, nx, ny, nq(lat))
    fnew = KA.allocate(backend, T, nx, ny, nq(lat))
    copyto!(f, f0)
    copyto!(fnew, f0)

    f = time_loop!(fnew, f, stream_collide!(backend), lat, ω, F, nsteps)
    KA.synchronize(backend)

    # 後処理はホスト側で行う。配列に入っているのは衝突後の分布なので、
    # カーネルと同じ `pull` で流してからモーメントを取る(衝突前の値が物理的な速度)。
    fh = Array(f)
    ux = [moments(pull(fh, lat, 1, j), lat, F)[2][1] for j in 1:ny]
    y = (1:ny) .- 0.5
    ua = @. g / (2ν) * y * (ny - y)
    err = maximum(abs.(ux .- ua)) / umax
    return (; ux, ua, err, T, ny, τ)
end

function time_loop!(fnew, f, kernel!, lat, ω, F, nsteps)
    nd = (size(f, 1), size(f, 2))
    for _ in 1:nsteps
        kernel!(fnew, f, lat, ω, F; ndrange = nd)
        f, fnew = fnew, f
    end
    return f
end
````

````
time_loop! (generic function with 1 method)
````

## CPUでの結果

BGKでは τ = 1/2 + √(3/16) のとき、halfway bounce-backの壁位置が厳密に半格子になり、
放物線分布が丸め誤差まで再現される。それ以外の τ では壁位置がずれ、誤差は格子幅の2乗で減る。

````julia
function report(r, label)
    println(rpad(label, 22), " T=", rpad(r.T, 8), " ny=", rpad(r.ny, 4),
            " τ=", rpad(round(r.τ, digits = 4), 7), " 最大誤差/umax = ", r.err)
end

report(run_poiseuille(T = Float64), "CPU 厳密な壁位置")
report(run_poiseuille(T = Float32), "CPU 厳密な壁位置")
````

````
CPU 厳密な壁位置       T=Float64  ny=32   τ=0.933   最大誤差/umax = 1.6653345369377348e-12
CPU 厳密な壁位置       T=Float32  ny=32   τ=0.933   最大誤差/umax = 0.00025768578052517976

````

τ = 0.8 での格子収束(拡散時間が ny² に比例するのでステップ数も増やす)

````julia
for ny in (8, 16, 32)
    report(run_poiseuille(T = Float64, ny = ny, τ = 0.8, nsteps = 60 * ny^2), "CPU 収束")
end
````

````
CPU 収束               T=Float64  ny=8    τ=0.8     最大誤差/umax = 0.008124999999961219
CPU 収束               T=Float64  ny=16   τ=0.8     最大誤差/umax = 0.002031249999881503
CPU 収束               T=Float64  ny=32   τ=0.8     最大誤差/umax = 0.000507812499789019

````

## Metalでの結果

同じカーネルをApple GPUで動かす。Float64が混入していればここでコンパイルに失敗する。

````julia
using Metal
if Metal.functional()
    report(run_poiseuille(backend = MetalBackend(), T = Float32), "Metal 厳密な壁位置")
else
    println("Metalは使えない環境なのでスキップ")
end
````

````
Metal 厳密な壁位置     T=Float32  ny=32   τ=0.933   最大誤差/umax = 0.00025768578052517976

````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

