# 16-bit storage of the distributions (issue #120).
#
# The kernels compute in `T = Float32`, but the distribution arrays can be stored in a 16-bit format, which
# halves the memory traffic of the fused stream-and-collide kernel. The stored array is wrapped in a
# `StoredArray`, an `AbstractArray{T}` that converts on every read (to `T`) and write (to the format), so the
# kernels index it exactly as a plain array and are not changed. Without `storage` (the default) the
# distributions are plain arrays of `T` and nothing here is used.
#
# The formats follow Lehmann et al., Phys. Rev. E 106, 015308 (2022), Sec. III A. The distributions are
# stored with the lattice weights subtracted (DDF shifting, collision.jl), so they are small numbers around
# zero, which is where these formats are accurate. The conversions below were written from the description
# in the text of that paper (bit layout, bias, rounding, saturation), not from any implementation.

"""
    FP16S

16-bit storage format for the distributions: IEEE-754 half precision (`Float16`, 1 sign, 5 exponent and
10 mantissa bits) scaled by `2^-15`, so that its range is `±1.9990` instead of `±65504` and the smallest
numbers it resolves are `2^15` times smaller (the exponent bias is effectively 30). The conversions are
`Float16(x * 2^15)` (round to nearest even) and `Float32(h) * 2^-15`, done by the hardware.

Use it as `Simulation(...; storage = FP16S)` (computation stays in `Float32`). Values beyond the range
become infinite. See [`FP16C`](@ref) for a format with one more mantissa bit and [16-bit storage](@ref)
in the GPU manual for the accuracy of each format.

Lehmann, Krause, Amati, Sega, Harting & Gekle, Phys. Rev. E 106, 015308 (2022), Sec. III A 2.
"""
struct FP16S end

"""
    FP16C

Custom 16-bit storage format for the distributions: 1 sign, 4 exponent (bias 15) and 11 mantissa bits.
Compared with `Float16` it trades one exponent bit for one more mantissa bit (half the rounding error);
the range is `±1.99951`, the smallest normal number `2^-14` and the smallest subnormal number `2^-25`.
There is no infinity or NaN: values beyond the range saturate to `±1.99951`. The conversion from
`Float32` rounds to nearest, with ties away from zero. The conversions are integer bit operations (and,
for subnormal numbers, one exact floating-point scaling and rounding), so CPUs and GPUs give the same bits.

Use it as `Simulation(...; storage = FP16C)` (computation stays in `Float32`). Because values saturate, a
diverging simulation does not produce NaN: watch the density and velocity instead. The accuracy is
discussed in [16-bit storage](@ref).

Lehmann, Krause, Amati, Sega, Harting & Gekle, Phys. Rev. E 106, 015308 (2022), Sec. III A 2 and 4.
"""
struct FP16C end

# The formats accepted by `storage`, besides `T` itself
const STORAGE16 = (Float16, FP16S, FP16C)

# Element type of the stored array
storage_eltype(::Type{Float16}) = Float16
storage_eltype(::Type{FP16S}) = Float16
storage_eltype(::Type{FP16C}) = UInt16

# Largest magnitude of the format (for the range check at construction)
storage_floatmax(::Type{Float16}) = Float64(floatmax(Float16))
storage_floatmax(::Type{FP16S}) = Float64(floatmax(Float16)) / 2^15
storage_floatmax(::Type{FP16C}) = 2 - 2.0^-11

"""
    encode_storage(S, x::Float32)
    decode_storage(S, raw) -> Float32

Convert between `Float32` and the stored representation of format `S` (`Float16`, [`FP16S`](@ref),
[`FP16C`](@ref)). `encode_storage(S, decode_storage(S, r)) == r` holds for every stored value `r` (except
NaN), so a stored value read and written again does not change.
"""
function encode_storage end

@inline encode_storage(::Type{Float16}, x::Float32) = Float16(x)
@inline decode_storage(::Type{Float16}, h::Float16) = Float32(h)

@inline encode_storage(::Type{FP16S}, x::Float32) = Float16(x * 32768.0f0)
@inline decode_storage(::Type{FP16S}, h::Float16) = Float32(h) * 3.0517578f-5          # 2^-15, exact

# FP16C: s eeee mmmmmmmmmmm. A normal number (e ≥ 1) is 2^(e-15) (1 + m/2^11), a subnormal one (e = 0) is
# m 2^-25. In Float32 (8 exponent bits, bias 127, 23 mantissa bits) the exponents of the normal range are
# 113..127, so a normal FP16C number is the Float32 bit pattern without its lowest 12 mantissa bits and with
# the exponent lowered by 112. Rounding adds half of the dropped part (0x800) before the bits are dropped; a
# carry out of the mantissa moves to the exponent, which is the correctly rounded result. Below 2^-14 the
# subnormal mantissa is |x| 2^25 (an exact product, below 2^11) rounded to an integer, ties away from zero.
# A subnormal that rounds up to 2^11 gives the bit pattern 0x0800 of the smallest normal number, which is the
# right result. Both candidates are computed and one is selected (no branch). The subnormal path uses
# floating-point instructions rather than an integer shift by a variable count: on the Apple M2 GPU this made
# the D3Q19 kernel about 3% faster.
@inline function encode_storage(::Type{FP16C}, x::Float32)
    b = reinterpret(UInt32, x)
    sign = ((b >> 16) & 0x00008000) % UInt16
    a = b & 0x7fffffff                                        # |x|
    r = a + 0x00000800                                        # round half away from zero
    normal = (((r >> 12) - (UInt32(112) << 11)) & 0x00007fff) % UInt16
    ## |x| is clamped to 2^-14 so that the conversion to an integer stays in range where it is not used
    y = reinterpret(Float32, min(a, 0x38800000)) * 3.3554432f7          # |x| 2^25
    sub = unsafe_trunc(UInt32, round(y, RoundNearestTiesAway)) % UInt16
    bits = ifelse(a < 0x38800000, sub, normal)                # 0x38800000 = 2^-14
    ## Saturate after rounding (a value that rounds to 2 or more, including Inf and NaN)
    bits = ifelse(r >= 0x40000000, 0x7fff, bits)
    return sign | bits
end

@inline function decode_storage(::Type{FP16C}, h::UInt16)
    m = h & 0x7fff
    normal = reinterpret(Float32, (UInt32(m) << 12) + 0x38000000)   # exponent raised by 112
    sub = Float32(m) * 2.9802322f-8                                  # m 2^-25, exact
    v = ifelse(m >= 0x0800, normal, sub)
    return reinterpret(Float32, reinterpret(UInt32, v) | (UInt32(h & 0x8000) << 16))
end

"""
    StoredArray{T,N,S,A} <: AbstractArray{T,N}

The distribution array of a `Simulation` built with a 16-bit `storage`: holds an array `data` of the
element type of format `S` and reads and writes it as numbers of type `T` (converting on every access).
The kernels index it like a plain array. On the host, `Array(A)` returns the decoded values and
`copyto!(A, src::Array)` encodes them.
"""
struct StoredArray{T,N,S,A<:AbstractArray} <: AbstractArray{T,N}
    data::A
end
StoredArray{T,S}(data::AbstractArray{<:Any,N}) where {T,S,N} = StoredArray{T,N,S,typeof(data)}(data)

Base.size(A::StoredArray) = size(A.data)
Base.@propagate_inbounds Base.getindex(A::StoredArray{T,N,S}, I::Vararg{Int,N}) where {T,N,S} =
    decode_storage(S, A.data[I...])
Base.@propagate_inbounds function Base.setindex!(A::StoredArray{T,N,S}, v, I::Vararg{Int,N}) where {T,N,S}
    A.data[I...] = encode_storage(S, convert(T, v))
    return A
end

# Turn the array into its device-side form when it is passed to a kernel (also applies `@Const`)
Adapt.adapt_structure(to, A::StoredArray{T,N,S}) where {T,N,S} = StoredArray{T,S}(Adapt.adapt(to, A.data))
KA.get_backend(A::StoredArray) = KA.get_backend(A.data)

# The gather of `pull` on GPUs (`Val(true)`, kernels.jl) reads only the value it uses, with a branch. Read
# through `getindex`, the conversion follows the load in both arms of each branch, and the FP16C kernel ran at
# 0.8 times the speed of Float32 storage on the Apple M2 GPU (D3Q19, 128³; Float16 was not affected). Here the
# branch reads the stored value and the conversion follows the branch: 1.2 times the speed of Float32 storage.
# Selecting the position first and reading once was slower for every format. The values are the same.
@inline function pull(f::StoredArray{T,N,S}, flags, lat::AbstractLattice{D,Q}, I::CartesianIndex{D},
                      ::Val{true}) where {T,N,S,D,Q}
    c = velocities(lat)
    sz = size(flags)
    data = f.data
    return ntuple(Val(Q)) do q
        @inline
        J = upstream(I, c[q], sz)
        raw = @inbounds flags[J] != SOLID ? data[J, q] : data[I, opposite(q)]
        decode_storage(S, raw)
    end
end

# Host copies (one transfer of the 16-bit data, converted on the host)
Base.Array(A::StoredArray{T,N,S}) where {T,N,S} = Array{T,N}(map(h -> decode_storage(S, h), Array(A.data)))
function Base.copyto!(A::StoredArray{T,N,S}, src::Array{<:Real,N}) where {T,N,S}
    size(src) == size(A) || throw(DimensionMismatch("cannot copy an array of size $(size(src)) to size $(size(A))"))
    copyto!(A.data, map(x -> encode_storage(S, T(x)), src))
    return A
end

"""
    storage_format(sim)

The format the distributions of `sim` are stored in: the precision `T` of the simulation (the default), or
the 16-bit format given as `storage` (`Float16`, [`FP16S`](@ref), [`FP16C`](@ref)).
"""
storage_format(sim) = _storage_format(sim.f)
_storage_format(::StoredArray{T,N,S}) where {T,N,S} = S
_storage_format(f::AbstractArray) = eltype(f)

# The format given as `storage` to `Simulation`: `nothing` or `T` itself is the plain array (the default).
function _check_storage(::Type{T}, storage) where {T}
    (storage === nothing || storage === T) && return T
    storage in STORAGE16 || throw(ArgumentError(
        "storage must be the precision T = $T of the simulation (the default), Float16, FP16S or FP16C; got $storage"))
    T === Float32 || throw(ArgumentError(
        "16-bit storage (storage = $storage) requires T = Float32 (the computation is done in Float32); got T = $T"))
    return storage
end

# Allocate the distribution array on the backend and copy the host values `fh` into it
function _allocate_distributions(backend, ::Type{T}, ::Type{S}, sz) where {T,S}
    if S === T
        return KA.allocate(backend, T, sz)
    else
        return StoredArray{T,S}(KA.allocate(backend, storage_eltype(S), sz))
    end
end

# The distributions (with the weights subtracted) given at construction or to `set_distribution!` must lie in
# the range of the format. In a flow the
# distributions stay below about `2 ρ δ` (Lehmann et al. 2022, Eq. (6) and Table I), so this range limits the
# density to about 3 (D2Q9) to 6 (D3Q19)
function _check_storage_range(fh::Array{T}, ::Type{S}) where {T,S}
    S === T && return nothing
    m = maximum(abs, fh; init = zero(T))
    m <= storage_floatmax(S) || throw(ArgumentError(
        "the distributions (largest magnitude $m with the weights subtracted) exceed the range " *
        "±$(Float32(storage_floatmax(S))) of storage = $S; keep the density well below 2–3"))
    return nothing
end

# Features that need the distributions in the precision of the computation
_check_plain_storage(sim, what) = sim.f isa StoredArray && throw(ArgumentError(
    "$what is not available with 16-bit storage (storage = $(storage_format(sim))); build the Simulation " *
    "without storage"))
