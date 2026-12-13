# Reference data and coarse-graining (issue #54): tools for fields on a 2D periodic domain.
#
# Used by the learned collision operator (#55) and its comparison (#56). They map high-resolution fields
# to a coarse grid (coarse-graining), compute the metrics used to compare coarse simulations (vorticity
# correlation, energy spectrum) and read and write raw binary + JSON. No packages were added: Fourier
# transforms are dense matrix products (grids up to about 2048), and the random numbers come from an
# in-house SplitMix64 (the same sequence on every Julia version).
#
# Position convention: on a periodic domain `[0, L)` with `n` nodes, node `j` sits at
# `x_j = (j - 1/2) L / n` (cell centres). With this convention the centre of an `r × r` block of fine
# nodes coincides with a coarse node. Forcing and other fields are evaluated at these positions on every grid.

"""
    cell_center(j, n, L = 2π)

Position `(j - 1/2) L / n` of node `j` on a periodic domain `[0, L)` with `n` nodes (cell-centre convention).
"""
cell_center(j, n, L = 2π) = (j - 1 // 2) * L / n

"""
    kolmogorov_force(n; k = 4, amplitude, T = Float64)

Kolmogorov-flow body force `g_x = amplitude ⋅ sin(k y_j)`, `g_y = 0` on an `n × n` periodic domain, as an
`(n, n, 2)` array (`y_j` is the cell centre, with domain length `2π`). `amplitude` is in lattice units
(force per unit density per step). The array has the layout of a per-node force (`(dims..., D)`); passing it
as the `force` of `Simulation` needs per-node forces (issue #101). The current `Simulation` takes only a
uniform force.
"""
function kolmogorov_force(n::Integer; k::Integer = 4, amplitude::Real, T::Type{<:AbstractFloat} = Float64)
    g = zeros(T, n, n, 2)
    for j in 1:n
        g[:, j, 1] .= T(amplitude * sin(k * cell_center(j, n)))
    end
    return g
end

# ---------------------------------------------------------------------------------------
# Coarse-graining
# ---------------------------------------------------------------------------------------

"""
    block_average(A, r; D = 2)

Shrink the first `D` (spatial) dimensions of `A` by `1/r`, averaging blocks of `r^D` nodes. The remaining
dimensions (velocity components etc.) are kept. Every spatial size must be divisible by `r`. The
summation order is fixed, so results are reproducible.
"""
function block_average(A::AbstractArray{T}, r::Integer; D::Integer = 2) where {T}
    r = Int(r)
    r >= 1 || throw(ArgumentError("the factor r must be positive: $r"))
    sz = size(A)
    ndims(A) >= D || throw(ArgumentError("the array has $(ndims(A)) dimensions, fewer than the spatial dimension $D"))
    all(d -> sz[d] % r == 0, 1:D) || throw(ArgumentError("the sizes $(sz[1:D]) are not divisible by $r"))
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

Block-average the density `ρ` (shape `(n, n)`) and velocity `u` (`(n, n, 2)`) onto a grid `1/r` as fine.
The velocity is the averaged momentum divided by the averaged density (`ū = ⟨ρu⟩ / ⟨ρ⟩`), so mass and
momentum are conserved exactly (up to rounding), in total and block by block. Returns `(ρ̄, ū)`.
The density must be positive (a block with zero total density has no defined velocity).
"""
function coarse_grain(ρ::AbstractArray{<:Real,D}, u::AbstractArray{<:Real}, r::Integer) where {D}
    size(u) == (size(ρ)..., D) || throw(ArgumentError("the size $(size(u)) of u does not match (size(ρ)..., $D)"))
    ρc = block_average(ρ, r; D)
    jc = block_average(u .* ρ, r; D)
    return ρc, jc ./ ρc
end

# Matrix (`n × N`) that truncates the Fourier series of a periodic function at `|κ| ≤ m` and evaluates it at
# the `n` cell centres; a 2D field maps as `A' = M A Mᵀ`. `κ = ±N/2` (Nyquist) is dropped (not real-valued).
function _fourier_matrix(n::Integer, N::Integer, m::Integer)
    M = zeros(Float64, n, N)
    for j in 1:N, i in 1:n
        Δ = 2π * (cell_center(i, n, 1) - cell_center(j, N, 1))
        ## 1 + 2 Σ_{κ=1}^{m} cos(κΔ) in closed form (Dirichlet kernel)
        h = sin(Δ / 2)
        M[i, j] = (abs(h) < 1e-12 ? 2m + 1 : sin((m + 1 / 2) * Δ) / h) / N
    end
    return M
end

"""
    fourier_resample(A, n)

Map a 2D periodic field `A` (`(N, N)`, or `(N, N, C)` with a component dimension) spectrally onto an
`n × n` grid: the Fourier series truncated at `|κ_x|, |κ_y| < min(N, n)/2` is evaluated at the cell
centres of the new grid. For `n < N` this is coarse-graining by spectral truncation, for `n > N` spectral
interpolation (zero padding). Truncation keeps the mean (wavenumber 0), so the domain integral
(the mean times the area) is conserved; the plain sum over nodes scales by `(n/N)^2`.
Uses dense matrix products; intended for `N` up to about 2048.
"""
function fourier_resample(A::AbstractArray{<:Real}, n::Integer)
    N = size(A, 1)
    size(A, 2) == N || throw(ArgumentError("the grid must be square: $(size(A))"))
    m = (min(N, n) - 1) ÷ 2
    M = _fourier_matrix(n, N, m)
    out = zeros(Float64, n, n, size(A)[3:end]...)
    for c in CartesianIndices(size(A)[3:end])
        out[:, :, c] = M * Float64.(A[:, :, c]) * M'
    end
    return out
end

# ---------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------

"""
    vorticity(u)

Vorticity `∂u_y/∂x - ∂u_x/∂y` of a 2D periodic velocity field `u` (`(n, n, 2)`, lattice units) by
second-order central differences (grid spacing 1).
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

Correlation `Σ ωa ωb / √(Σ ωa² Σ ωb²)` of two fields (the same idea as the vorticity correlation of
Kochkov et al. 2021; the mean is not subtracted because vorticity on a periodic domain has zero mean).
`NaN` if either field is not finite.
"""
function vorticity_correlation(a::AbstractArray{<:Real}, b::AbstractArray{<:Real})
    size(a) == size(b) || throw(ArgumentError("sizes differ: $(size(a)) and $(size(b))"))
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

The first time in `t` at which the correlation `c` drops below `threshold` (or stops being finite).
`Inf` if it never does.
"""
function decorrelation_time(t::AbstractVector, c::AbstractVector; threshold::Real = 0.95)
    length(t) == length(c) || throw(ArgumentError("t and c have different lengths"))
    for i in eachindex(t, c)
        (isfinite(c[i]) && c[i] >= threshold) || return float(t[i])
    end
    return Inf
end

# DFT wavenumbers for `n` nodes (0, 1, …, n/2 - 1, -n/2, …, -1)
_wavenumbers(n) = [k <= (n - 1) ÷ 2 ? k : k - n for k in 0:n-1]

function _dft(A::AbstractMatrix{<:Real})
    n = size(A, 1)
    F = [cis(-2π * k * (j - 1) / n) for k in 0:n-1, j in 1:n]
    return F * A * transpose(F)
end

"""
    energy_spectrum(u)

Energy spectrum of a 2D periodic velocity field `u` (`(n, n, 2)`): `E(k)` (`k = 0, 1, …`) is the sum of
`|û|²/2` over the shell where `|κ|` rounds to `k`. `û` is the DFT normalised by `1/n²`, so by Parseval
`sum(E) = mean(|u|²)/2`. Returns `(k, E)`; wavenumbers are in units of a domain of length `2π`.
"""
function energy_spectrum(u::AbstractArray{<:Real,3})
    n = size(u, 1)
    size(u, 2) == n || throw(ArgumentError("the grid must be square: $(size(u))"))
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
# Random initial fields
# ---------------------------------------------------------------------------------------

# SplitMix64 (Steele, Lea & Flood, OOPSLA 2014). Julia's default random stream may change between versions,
# so the initial fields of the reference data use this generator, whose sequence is version independent.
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

# Uniform random number in [0, 1) (53 bits)
_uniform!(r::SplitMix64) = (_next!(r) >> 11) * 0x1.0p-53
# Standard normal random number (Box-Muller)
_normal!(r::SplitMix64) = sqrt(-2 * log(1 - _uniform!(r))) * cos(2π * _uniform!(r))

"""
    random_velocity_field(n; seed, k0 = 4, kmax = 4k0, urms = 1)

Divergence-free random velocity field on an `n × n` periodic domain of length `2π` (`(n, n, 2)`, Float64).
The stream function is a sum of Fourier modes `|κ| ≤ kmax` (half plane), `ψ = Σ a_κ cos(κ⋅x + φ_κ)`, and
`u = ∂ψ/∂y`, `v = -∂ψ/∂x`. Amplitudes follow an energy spectrum of shape `(k/k0)⁴ exp(-2 (k/k0)²)`
(peak at `k0`) times normal random numbers. The field is then scaled so that `√⟨|u|²⟩ = urms` (for
`n > 2 kmax` the grid mean equals the mean of the Fourier series exactly, so the scale does not depend on `n`).

The random numbers are the SplitMix64 sequence for `seed`, identical across Julia versions and thread
counts. Positions are cell centres, so fields with the same `seed` on different `n` are the same
continuous function sampled on different grids.
"""
function random_velocity_field(n::Integer; seed::Integer, k0::Real = 4, kmax::Integer = round(Int, 4k0),
                               urms::Real = 1)
    k0 > 0 && kmax >= 1 || throw(ArgumentError("k0 must be positive and kmax at least 1: k0 = $k0, kmax = $kmax"))
    n > 2kmax || throw(ArgumentError("n = $n must be larger than 2 kmax = $(2kmax)"))
    rng = SplitMix64(UInt64(seed))
    modes = Tuple{Int,Int,Float64,Float64}[]
    for kx in 0:kmax, ky in -kmax:kmax
        (kx == 0 && ky <= 0) && continue
        k = hypot(kx, ky)
        k > kmax && continue
        ## a shell k holds about πk modes, each with mean energy a² k² / 4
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
    u .*= urms / sqrt(sum(abs2, u) / n^2)
    return u
end

# ---------------------------------------------------------------------------------------
# I/O: raw binary (Float32, little-endian, column-major) + JSON metadata
# ---------------------------------------------------------------------------------------

const FIELDS_FORMAT = "LatticeBoltzmann.jl fields v1"

"""
    write_fields(prefix, data; metadata = Dict())

Write `data` to `prefix * ".bin"` (Float32, little-endian, column-major = Julia/Fortran order) and its shape,
type and `metadata` to `prefix * ".json"`. The format is described in `docs/reference_data.md`. Returns the
two file names.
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

Read an array and its metadata written by [`write_fields`](@ref). Returns `(data::Array{Float32}, metadata)`.
Throws if the file size does not match the shape.
"""
function read_fields(prefix::AbstractString)
    meta = JSON.parsefile(prefix * ".json")
    get(meta, "format", "") == FIELDS_FORMAT || throw(ArgumentError("the format is not $(FIELDS_FORMAT)"))
    layout = (get(meta, "dtype", nothing), get(meta, "byte_order", nothing), get(meta, "order", nothing))
    layout == ("float32", "little", "column-major") ||
        throw(ArgumentError("unsupported layout (dtype, byte_order, order) = $layout"))
    shape = Tuple(Int.(meta["shape"]))
    all(>=(0), shape) || throw(ArgumentError("negative dimension in the shape $shape"))
    nbytes = try
        foldl(Base.checked_mul, shape; init = 4)
    catch e
        e isa OverflowError || rethrow()
        throw(ArgumentError("the shape $shape is too large"))
    end
    bin = joinpath(dirname(prefix * ".json"), meta["data_file"])
    filesize(bin) == nbytes ||
        throw(ArgumentError("the size of $(bin), $(filesize(bin)) bytes, does not match the shape $shape"))
    data = Array{Float32}(undef, shape)
    open(io -> read!(io, data), bin)
    data .= ltoh.(data)
    return data, meta
end
