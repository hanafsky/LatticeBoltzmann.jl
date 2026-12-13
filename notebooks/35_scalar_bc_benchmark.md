# ScalarField の境界条件と生成項: 速さと、指定しない場合の結果が変わらないこと(issue #102、#103)

境界条件も生成項も指定しない `ScalarField` は、以前と同じカーネル(`scalar_stream_collide_kernel!`)
で進む。境界条件か生成項があると、リンクごとの配列を読む一般形のカーネルになる。

ここでは CPU(Float32)で次を測る。他の計算と同じマシンを共有しているので、場合を交互に
複数回測り、中央値とベストを書く。

- 指定なし(以前と同じカーネル)
- 壁の値の固定(`wall_value`)
- 一様な生成項(`source`)
- 節点ごとの生成項(配列)

指定なしの結果が以前とビット単位で同じことは、このスクリプトの `reference_checksum` を
変更前のコード(origin/main の src/scalar.jl)と変更後で走らせて比べた(結果は下の「読み方」)。

````julia
using LatticeBoltzmann
using Printf
using Statistics: median
````

指定なしの場の結果のチェックサム(変更の前後で比べる)。固体、一様でない速度、TRT、基準値つき。

````julia
function reference_checksum()
    out = UInt64[]
    for (lat, dims) in ((D2Q5(), (40, 24)), (D3Q7(), (16, 12, 10))), T in (Float32, Float64)
        D = length(dims)
        field = ScalarField(lat, dims; κ = 0.07, Λ = 1 / 4, T, reference = 1,
                            solid = (I...) -> I[end] == 1 || sum(abs2, I .- 8.5) < 9,
                            velocity = (I...) -> ntuple(d -> 0.04 * sin(2π * I[mod1(d + 1, D)] / 12), D),
                            initial = (I...) -> 1 + 0.3 * sin(2π * I[1] / dims[1]))
        step!(field, 200)
        push!(out, hash(scalar(field)))
    end
    return out
end

function mlups(field, n)
    step!(field, 5)
    t = @elapsed step!(field, n)
    return prod(size(field)) * n / t / 1e6
end

function benchmark(lat, dims; n, repeats = 5, cases)
    D = length(dims)
    wall = (I...) -> I[end] == 1 || I[end] == dims[end]
    common = (; κ = 0.05, T = Float32, solid = wall, velocity = ntuple(d -> d == 1 ? 0.02 : 0.0, D),
              initial = (I...) -> sin(2π * I[1] / dims[1]))
    fields = map(cases) do case
        case == :plain ? ScalarField(lat, dims; common...) :
        case == :wall_value ? ScalarField(lat, dims; common..., wall_value = (I...) -> I[end] == 1 ? 1.0 : 0.0) :
        case == :uniform_source ? ScalarField(lat, dims; common..., source = 1e-4) :
        ScalarField(lat, dims; common..., source = fill(1f-4, dims))
    end
    times = [Float64[] for _ in cases]
    for _ in 1:repeats, (k, f) in enumerate(fields)
        push!(times[k], mlups(f, n))
    end
    for (k, case) in enumerate(cases)
        @printf("  %-15s 中央値 %7.1f MLUPS  ベスト %7.1f MLUPS\n", case, median(times[k]), maximum(times[k]))
    end
end

println("チェックサム: ", reference_checksum())

const NEW_API = isdefined(LatticeBoltzmann, :set_source!)
cases = NEW_API ? (:plain, :wall_value, :uniform_source, :node_source) : (:plain,)
println("D2Q5 512×512 Float32")
benchmark(D2Q5(), (512, 512); n = 200, cases)
println("D3Q7 96×96×96 Float32")
benchmark(D3Q7(), (96, 96, 96); n = 50, cases)
````

````
チェックサム: UInt64[0x4b06d34eb3fc1942, 0x92a060cfdef4dc49, 0x33c29a59158a0327, 0x186a89ab6624e087]
D2Q5 512×512 Float32
  plain           中央値   786.9 MLUPS  ベスト   791.8 MLUPS
  wall_value      中央値   537.7 MLUPS  ベスト   542.1 MLUPS
  uniform_source  中央値   643.8 MLUPS  ベスト   662.2 MLUPS
  node_source     中央値   543.8 MLUPS  ベスト   547.3 MLUPS
D3Q7 96×96×96 Float32
  plain           中央値   239.3 MLUPS  ベスト   239.9 MLUPS
  wall_value      中央値   226.8 MLUPS  ベスト   227.5 MLUPS
  uniform_source  中央値   241.0 MLUPS  ベスト   241.6 MLUPS
  node_source     中央値   229.2 MLUPS  ベスト   231.9 MLUPS

````

