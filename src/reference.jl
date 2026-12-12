# 参照データの生成と粗視化(issue #54): 2次元の周期領域の場を扱う道具。
#
# 学習型の衝突演算子(#55)と、その比較(#56)が使う。高解像度の計算の場を粗い格子へ写し(粗視化)、
# 粗い格子の計算と比べる指標(渦度の相関、エネルギースペクトル)を求め、生のバイナリ + JSON で
# 読み書きする。パッケージは足していない: フーリエ変換は密行列の積で書き(格子は高々 2048 程度)、
# 乱数は自前の SplitMix64(Julia の版によらず同じ列になる)を使う。
#
# 座標の約束: `n` 節点の周期領域 `[0, L)` で、節点 `j` の位置は `x_j = (j - 1/2) L / n`(セル中心)。
# この約束なら、細かい格子の `r × r` 節点のブロック平均の位置が、粗い格子の節点の位置にちょうど重なる。
# 外力などの場を作るときも、すべての格子でこの位置で評価する。

"""
    cell_center(j, n, L = 2π)

`n` 節点の周期領域 `[0, L)` での節点 `j` の位置 `(j - 1/2) L / n`(セル中心の約束)。
"""
cell_center(j, n, L = 2π) = (j - 1 // 2) * L / n

"""
    kolmogorov_force(n; k = 4, amplitude, T = Float64)

`n × n` の周期領域での Kolmogorov 流れの体積力 `g_x = amplitude ⋅ sin(k y_j)`、`g_y = 0` を
`(n, n, 2)` の配列で返す(`y_j` はセル中心、領域の長さを `2π` とした位置)。`Simulation` の `force` に
そのまま渡せる。`amplitude` は格子単位の力(密度 1 あたり、1 ステップあたり)。
"""
function kolmogorov_force(n::Integer; k::Integer = 4, amplitude::Real, T::Type{<:AbstractFloat} = Float64)
    g = zeros(T, n, n, 2)
    for j in 1:n
        g[:, j, 1] .= T(amplitude * sin(k * cell_center(j, n)))
    end
    return g
end

# ---------------------------------------------------------------------------------------
# 粗視化
# ---------------------------------------------------------------------------------------

"""
    block_average(A, r; D = 2)

配列 `A` の先頭 `D` 個の次元(空間)を、`r^D` 節点ずつのブロック平均で `1/r` に縮める。残りの次元
(速度の成分など)はそのまま。各寸法は `r` で割り切れること。和の順は決まっているので、結果は
実行のたびに同じ。
"""
function block_average(A::AbstractArray{T}, r::Integer; D::Integer = 2) where {T}
    sz = size(A)
    ndims(A) >= D || throw(ArgumentError("配列の次元 $(ndims(A)) が空間の次元 $D より小さい"))
    all(d -> sz[d] % r == 0, 1:D) || throw(ArgumentError("寸法 $(sz[1:D]) が $r で割り切れません"))
    csz = ntuple(d -> d <= D ? sz[d] ÷ r : sz[d], ndims(A))
    S = float(T)
    B = zeros(S, csz)
    for I in CartesianIndices(A)
        J = CartesianIndex(ntuple(d -> d <= D ? (I[d] - 1) ÷ r + 1 : I[d], ndims(A)))
        B[J] += A[I]
    end
    B ./= r^D
    return B
end

"""
    coarse_grain(ρ, u, r)

密度 `ρ`(形は `(n, n)`)と速度 `u`(`(n, n, 2)`)をブロック平均で `1/r` の格子に写す。速度は運動量
`ρu` を平均して密度の平均で割る(`ū = ⟨ρu⟩ / ⟨ρ⟩`)。こうすると、領域全体の質量と運動量が
粗視化の前後で(丸め誤差を除いて)厳密に保たれ、ブロックごとにも保たれる。`(ρ̄, ū)` を返す。
"""
function coarse_grain(ρ::AbstractArray{<:Real,D}, u::AbstractArray{<:Real}, r::Integer) where {D}
    size(u) == (size(ρ)..., D) || throw(ArgumentError("u の大きさ $(size(u)) が (size(ρ)..., $D) と一致しません"))
    ρc = block_average(ρ, r; D)
    jc = block_average(u .* ρ, r; D)
    return ρc, jc ./ ρc
end

# 周期関数のフーリエ級数を、波数 `|κ| ≤ m` で打ち切って、`n` 節点のセル中心で評価する行列(`n × N`)。
# `A' = M A Mᵀ` で2次元の場を写せる。`κ = ±N/2`(ナイキスト)は実数の場にならないので落とす。
function _fourier_matrix(n::Integer, N::Integer, m::Integer)
    M = zeros(Float64, n, N)
    for j in 1:N, i in 1:n
        Δ = 2π * (cell_center(i, n, 1) - cell_center(j, N, 1))
        ## 1 + 2 Σ_{κ=1}^{m} cos(κΔ) を閉じた形(Dirichlet 核)で
        h = sin(Δ / 2)
        M[i, j] = (abs(h) < 1e-12 ? 2m + 1 : sin((m + 1 / 2) * Δ) / h) / N
    end
    return M
end

"""
    fourier_resample(A, n)

2次元の周期的な場 `A`(`(N, N)` か、成分の次元が付いた `(N, N, C)`)を、`n × n` の格子へ
スペクトル法で写す。波数を `|κ_x|, |κ_y| < min(N, n)/2` で打ち切ったフーリエ級数を、新しい格子の
セル中心で評価する。`n < N` ならスペクトルの打ち切りによる粗視化、`n > N` ならスペクトル補間
(ゼロ詰め)になる。打ち切りでは平均(波数0)は変わらないので、領域全体の和は保たれる。
密行列の積で計算するので、`N` が 2048 程度までを想定している。
"""
function fourier_resample(A::AbstractArray{<:Real}, n::Integer)
    N = size(A, 1)
    size(A, 2) == N || throw(ArgumentError("正方形の格子にしてください: $(size(A))"))
    m = (min(N, n) - 1) ÷ 2
    M = _fourier_matrix(n, N, m)
    out = zeros(Float64, n, n, size(A)[3:end]...)
    for c in CartesianIndices(size(A)[3:end])
        out[:, :, c] = M * Float64.(A[:, :, c]) * M'
    end
    return out
end

# ---------------------------------------------------------------------------------------
# 指標
# ---------------------------------------------------------------------------------------

"""
    vorticity(u)

2次元の周期的な速度場 `u`(`(n, n, 2)`、格子単位)の渦度 `∂u_y/∂x - ∂u_x/∂y` を2次の中心差分で
求める(格子幅 1)。
"""
function vorticity(u::AbstractArray{<:Real,3})
    n1, n2 = size(u, 1), size(u, 2)
    ω = zeros(Float64, n1, n2)
    for j in 1:n2, i in 1:n1
        ip, im = mod1(i + 1, n1), mod1(i - 1, n1)
        jp, jm = mod1(j + 1, n2), mod1(j - 1, n2)
        ω[i, j] = (u[ip, j, 2] - u[im, j, 2]) / 2 - (u[i, jp, 1] - u[i, jm, 1]) / 2
    end
    return ω
end

"""
    vorticity_correlation(ωa, ωb)

2つの場の相関 `Σ ωa ωb / √(Σ ωa² Σ ωb²)`(Kochkov et al. 2021 の渦度の相関と同じ考え方の指標。
周期領域の渦度は平均がゼロなので、平均を引かない形にしてある)。どちらかが有限でなければ `NaN`。
"""
function vorticity_correlation(a::AbstractArray{<:Real}, b::AbstractArray{<:Real})
    size(a) == size(b) || throw(ArgumentError("大きさが違います: $(size(a)) と $(size(b))"))
    sab, saa, sbb = 0.0, 0.0, 0.0
    for i in eachindex(a, b)
        x, y = Float64(a[i]), Float64(b[i])
        sab += x * y
        saa += x * x
        sbb += y * y
    end
    c = sab / sqrt(saa * sbb)
    return isfinite(c) ? c : NaN
end

"""
    decorrelation_time(t, c; threshold = 0.95)

時刻の列 `t` と相関の列 `c` から、相関が初めて `threshold` を下回る(または有限でなくなる)時刻を
返す。最後まで下回らなければ `Inf`。
"""
function decorrelation_time(t::AbstractVector, c::AbstractVector; threshold::Real = 0.95)
    length(t) == length(c) || throw(ArgumentError("t と c の長さが違います"))
    for i in eachindex(t, c)
        (isfinite(c[i]) && c[i] >= threshold) || return float(t[i])
    end
    return Inf
end

# `n` 節点の DFT の波数(0, 1, …, n/2 - 1, -n/2, …, -1)
_wavenumbers(n) = [k <= (n - 1) ÷ 2 ? k : k - n for k in 0:n-1]

function _dft(A::AbstractMatrix{<:Real})
    n = size(A, 1)
    F = [cis(-2π * k * (j - 1) / n) for k in 0:n-1, j in 1:n]
    return F * A * transpose(F)
end

"""
    energy_spectrum(u)

2次元の周期的な速度場 `u`(`(n, n, 2)`)のエネルギースペクトル。波数の大きさ `|κ|` を整数に丸めた
殻ごとに `|û|²/2` を足したもの `E(k)`(`k = 0, 1, …`)を返す。`û` は `1/n²` で規格化した DFT で、
Parseval の等式から `sum(E) = mean(|u|²)/2`。`(k, E)` を返す。波数は領域の長さを `2π` とした単位。
"""
function energy_spectrum(u::AbstractArray{<:Real,3})
    n = size(u, 1)
    size(u, 2) == n || throw(ArgumentError("正方形の格子にしてください: $(size(u))"))
    κ = _wavenumbers(n)
    kmax = ceil(Int, sqrt(2) * (n ÷ 2)) + 1
    E = zeros(Float64, kmax + 1)
    for c in 1:2
        û = _dft(Float64.(view(u, :, :, c))) ./ n^2
        for j in 1:n, i in 1:n
            k = round(Int, hypot(κ[i], κ[j]))
            E[k+1] += abs2(û[i, j]) / 2
        end
    end
    return collect(0:kmax), E
end

# ---------------------------------------------------------------------------------------
# 乱数の初期場
# ---------------------------------------------------------------------------------------

# SplitMix64(Steele, Lea & Flood, OOPSLA 2014)。Julia の既定の乱数の列は版で変わりうるので、
# 参照データの初期場には、版によらず同じ列になるこの生成器を使う。
mutable struct SplitMix64
    s::UInt64
end

function _next!(r::SplitMix64)
    r.s += 0x9e3779b97f4a7c15
    z = r.s
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end

# [0, 1) の一様乱数(53ビット)
_uniform!(r::SplitMix64) = (_next!(r) >> 11) * 0x1.0p-53
# 標準正規乱数(Box-Muller)
_normal!(r::SplitMix64) = sqrt(-2 * log(1 - _uniform!(r))) * cos(2π * _uniform!(r))

"""
    random_velocity_field(n; seed, k0 = 4, kmax = 4k0, urms = 1)

`n × n` の周期領域(長さ `2π`)に、発散のない乱数の速度場を作る(`(n, n, 2)`、Float64)。流れ関数を
フーリエモード `|κ| ≤ kmax`(半平面)の和 `ψ = Σ a_κ cos(κ⋅x + φ_κ)` で作り、`u = ∂ψ/∂y`、
`v = -∂ψ/∂x` とする。振幅は、エネルギースペクトルの形が `(k/k0)⁴ exp(-2 (k/k0)²)`(`k0` で最大)に
なるように選び、正規乱数を掛ける。最後に速度の大きさの二乗平均の平方根 `√⟨|u|²⟩` が `urms` になるように
全体を拡大・縮小する(`n > 2 kmax` なら、格子での平均はフーリエ級数の平均に厳密に一致するので、
倍率は `n` によらない)。

乱数は `seed` から作る SplitMix64 の列で、Julia の版やスレッド数によらず同じ場になる。位置は
セル中心なので、同じ `seed` で別の `n` に作った場は、同じ連続関数を別の格子で評価したものになる。
"""
function random_velocity_field(n::Integer; seed::Integer, k0::Real = 4, kmax::Integer = round(Int, 4k0),
                               urms::Real = 1)
    rng = SplitMix64(UInt64(seed))
    modes = Tuple{Int,Int,Float64,Float64}[]
    for kx in 0:kmax, ky in -kmax:kmax
        (kx == 0 && ky <= 0) && continue
        k = hypot(kx, ky)
        k > kmax && continue
        ## 殻 k に約 πk 個のモードがあり、1個のモードの平均エネルギーは a² k² / 4
        S = (k / k0)^4 * exp(-2 * (k / k0)^2)
        a = sqrt(S / (π * k)) / k * _normal!(rng)
        φ = 2π * _uniform!(rng)
        push!(modes, (kx, ky, a, φ))
    end
    x = [cell_center(i, n) for i in 1:n]
    u = zeros(Float64, n, n, 2)
    for (kx, ky, a, φ) in modes
        cx, sx = cos.(kx .* x), sin.(kx .* x)
        cy, sy = cos.(ky .* x .+ φ), sin.(ky .* x .+ φ)
        ## sin(kx x + ky y + φ) = sin(kx x) cos(ky y + φ) + cos(kx x) sin(ky y + φ)
        s = sx * cy' .+ cx * sy'
        @. u[:, :, 1] -= a * ky * s
        @. u[:, :, 2] += a * kx * s
    end
    n > 2kmax || throw(ArgumentError("n = $n は 2 kmax = $(2kmax) より大きくしてください"))
    u .*= urms / sqrt(sum(abs2, u) / n^2)
    return u
end

# ---------------------------------------------------------------------------------------
# 読み書き: 生のバイナリ(Float32、リトルエンディアン、列優先) + JSON のメタデータ
# ---------------------------------------------------------------------------------------

const FIELDS_FORMAT = "LatticeBoltzmann.jl fields v1"

"""
    write_fields(prefix, data; metadata = Dict())

配列 `data` を `prefix * ".bin"`(Float32、リトルエンディアン、列優先 = Julia・Fortran の並び)に、
形と型と `metadata` を `prefix * ".json"` に書く。仕様は `docs/reference_data.md`。書いた2つの
ファイルの名前を返す。
"""
function write_fields(prefix::AbstractString, data::AbstractArray{<:Real}; metadata = Dict{String,Any}())
    bin, meta = prefix * ".bin", prefix * ".json"
    mkpath(dirname(abspath(bin)))
    open(bin, "w") do io
        write(io, htol.(Float32.(data)))
    end
    m = Dict{String,Any}(string(k) => v for (k, v) in metadata)
    m["format"] = FIELDS_FORMAT
    m["dtype"] = "float32"
    m["byte_order"] = "little"
    m["order"] = "column-major"
    m["shape"] = collect(size(data))
    m["data_file"] = basename(bin)
    open(meta, "w") do io
        JSON.json(io, m; pretty = true)
    end
    return bin, meta
end

"""
    read_fields(prefix)

[`write_fields`](@ref) で書いた配列とメタデータを読む。`(data::Array{Float32}, metadata)` を返す。
ファイルの大きさが形と合わなければエラー。
"""
function read_fields(prefix::AbstractString)
    meta = JSON.parsefile(prefix * ".json")
    get(meta, "format", "") == FIELDS_FORMAT || throw(ArgumentError("形式が $(FIELDS_FORMAT) ではありません"))
    meta["dtype"] == "float32" && meta["byte_order"] == "little" && meta["order"] == "column-major" ||
        throw(ArgumentError("対応していない並び: $(meta["dtype"]), $(meta["byte_order"]), $(meta["order"])"))
    shape = Tuple(Int.(meta["shape"]))
    bin = joinpath(dirname(prefix * ".json"), meta["data_file"])
    filesize(bin) == 4 * prod(shape) ||
        throw(ArgumentError("$(bin) の大きさ $(filesize(bin)) バイトが形 $shape と合いません"))
    data = Array{Float32}(undef, shape)
    open(io -> read!(io, data), bin)
    data .= ltoh.(data)
    return data, meta
end
