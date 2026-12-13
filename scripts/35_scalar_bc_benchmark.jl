# # ScalarField の境界条件と生成項: 速さと、指定しない場合の結果が変わらないこと(issue #102、#103)
#
# 境界条件も生成項も指定しない `ScalarField` は、以前と同じカーネル(`scalar_stream_collide_kernel!`)
# で進む。境界条件か生成項があると、節点ごとの境界の種類と値、生成項を読む一般形のカーネルになる。
#
# ここでは CPU(Float32)で次を測る。他の計算と同じマシンを共有しているので、場合を交互に
# 複数回測り、中央値とベストを書く。
#
# - 指定なし(以前と同じカーネル)
# - 壁の値の固定(`wall_value`)
# - 一様な生成項(`source`)
# - 節点ごとの生成項(配列)
#
# 指定なしの結果が以前とビット単位で同じことは、このスクリプトの `reference_checksum` を
# 変更前のコード(origin/main の src/scalar.jl)と変更後で走らせて比べた(結果は下の「読み方」)。

using LatticeBoltzmann
using Printf
using Statistics: median

# 指定なしの場の結果のチェックサム(変更の前後で比べる)。固体、一様でない速度、TRT、基準値つき。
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

# ## 読み方
#
# 変更前のコード(origin/main の src/scalar.jl を一時的に戻して計測)の結果:
#
# - チェックサム: `UInt64[0x4b06d34eb3fc1942, 0x92a060cfdef4dc49, 0x33c29a59158a0327, 0x186a89ab6624e087]`。
#   変更後と同じで、指定なしの場はビット単位で変わらない
# - plain: D2Q5 512² で中央値 796.7(ベスト 817.3)MLUPS、D3Q7 96³ で 241.6(242.5)MLUPS。変更後も
#   同じカーネルなので同じ速さ(差は測定のばらつきの範囲)
#
# 境界条件のある場の設計で速さが大きく変わった。CPU(KernelAbstractions の POCL バックエンド)は節点の
# ループをベクトル化するが、リンクごとに上流の節点から `g[J, q]` と固体フラグ以外の値(壁の値など)を
# もう一つ読むと、ベクトル化が止まって 3〜4 倍遅くなった(D2Q5 で約 220 MLUPS)。節点 `I` 自身の値を
# 読むのは速い。そこで、固体節点の分布(これまで使っていなかった)に、壁が出ていくリンクに足す量
# `2 w_q (φ_w - φ₀)` または `2 w_q j / c_s²` を毎ステップ書いておき、流体節点はリンクごとに、上流の
# 種類と分布の 2 つだけを読む形にした(`bc_wall_terms`)。境界条件のある場は D2Q5 で plain の約 7 割、
# D3Q7 ではほぼ同じ速さ。節点ごとの生成項は配列を 1 つ多く読むぶん遅い(D2Q5 で約 7 割)。
