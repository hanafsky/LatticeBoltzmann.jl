# Fine tuning of the flow kernels on GPUs (issue #121): the integer type of the array offsets, the workgroup
# size, and how `pull` reads the bounce-back value. Measured in scripts/61_gpu_tuning.jl.

"""
    KernelTuning(; index32 = false, workgroupsize = nothing, gather = :auto)

Settings for the kernel launches of `step!` on a [`Simulation`](@ref). They change only the generated
code and the launch geometry, never the result: every combination gives bit-for-bit the same
distributions. Internal; read and changed with [`kernel_tuning`](@ref) and [`set_kernel_tuning!`](@ref).

- `index32`: on a GPU, compute the offsets into the arrays of the step kernels in `Int32` instead of
  `Int` (wrapping them in an [`Index32Array`](@ref)). This uses fewer registers. It is applied only if
  every wrapped array has fewer than `typemax(Int32)` elements; larger simulations (for example D3Q19
  with more than about 113 million nodes) silently keep `Int`. Ignored on the CPU, where KernelAbstractions
  also indexes in `Int`, so that the loop over the nodes stays vectorized.
- `workgroupsize`: `nothing` lets KernelAbstractions choose (the maximum the kernel allows on Metal, the
  occupancy API on CUDA). A tuple with one entry per dimension of the simulation is passed on to the
  launch; an `Int` `n` means `(n, 1, …)`.
- `gather`: how `pull` reads the distribution that bounces back from a solid upstream node, in the
  `TwoGrid` kernel for stationary and moving walls (`StaticWalls`, `MovingWalls`). Open boundaries,
  interpolated bounce-back and `EsotericPull` (which already reads one location per direction) are not
  affected. `:select` reads both candidates and selects one with `ifelse` (no
  branch, so the CPU vectorizes the loop over the nodes); `:branch` reads only the one that is used.
  `:auto` (the default) is `:select` on the CPU and `:branch` on GPUs: on Metal (Apple M2), `:branch` was
  3% faster for D3Q19 and 5% faster for D3Q27 BGK at 120³; at 128³, where `:select` sometimes ran at
  half speed, up to 1.5 times faster.
"""
struct KernelTuning
    index32::Bool
    workgroupsize::Union{Nothing,Int,Dims{2},Dims{3}}
    gather::Symbol
    function KernelTuning(; index32::Bool = false, workgroupsize = nothing, gather::Symbol = :auto)
        gather in (:auto, :select, :branch) ||
            throw(ArgumentError("gather must be :auto, :select or :branch, got $(repr(gather))"))
        wg = workgroupsize isa Tuple ? Tuple(Int.(workgroupsize)) : workgroupsize
        (wg === nothing || wg isa Union{Int,Dims{2},Dims{3}}) ||
            throw(ArgumentError("workgroupsize must be nothing, an Int or a tuple of 2 or 3 Ints, " *
                                "got $(repr(workgroupsize))"))
        wg === nothing || all(>(0), wg) ||
            throw(ArgumentError("workgroupsize must be positive, got $(repr(workgroupsize))"))
        return new(index32, wg, gather)
    end
end

const KERNEL_TUNING = Ref(KernelTuning())

"""
    kernel_tuning()

The current [`KernelTuning`](@ref).
"""
kernel_tuning() = KERNEL_TUNING[]

"""
    set_kernel_tuning!(; index32, workgroupsize, gather)

Change the [`KernelTuning`](@ref) used by every later `step!` of a `Simulation`. Settings not given keep
their current values. Returns the previous settings, so that they can be restored with
`set_kernel_tuning!(old)`.
"""
function set_kernel_tuning!(; index32::Bool = KERNEL_TUNING[].index32,
                            workgroupsize = KERNEL_TUNING[].workgroupsize, gather::Symbol = KERNEL_TUNING[].gather)
    return set_kernel_tuning!(KernelTuning(; index32, workgroupsize, gather))
end
function set_kernel_tuning!(t::KernelTuning)
    old = KERNEL_TUNING[]
    KERNEL_TUNING[] = t
    return old
end

# Whether `pull` reads only the value it uses (see `gather`)
_branch_gather(t::KernelTuning, backend) =
    t.gather === :auto ? !(backend isa KA.CPU) : t.gather === :branch

"""
    Index32Array(A)

A view of the array `A` whose indices are turned into an offset with `Int32` arithmetic. The step
kernels receive their arrays in this form when [`KernelTuning`](@ref) asks for `index32`. `A` must
have fewer than `typemax(Int32)` elements. `size` still returns `Int`s; [`index_size`](@ref) gives the
`Int32` sizes, which `upstream` uses so that the periodic wrap is computed in `Int32` as well.
"""
struct Index32Array{T,N,A<:AbstractArray{T,N}} <: AbstractArray{T,N}
    data::A
    dims::NTuple{N,Int32}
    strides::NTuple{N,Int32}
    global _index32(data::A, dims, strides) where {T,N,A<:AbstractArray{T,N}} =
        new{T,N,A}(data, dims, strides)
end

function Index32Array(A::AbstractArray)
    fits_index32(A) ||
        throw(ArgumentError("an array of $(length(A)) elements cannot be indexed with Int32 offsets"))
    return _index32(A, map(Int32, size(A)), map(Int32, Base.size_to_strides(1, size(A)...)))
end

"""
    fits_index32(A)

Whether `A` can be wrapped in an [`Index32Array`](@ref): it has fewer than `typemax(Int32)` elements.
Then every linear index fits in an `Int32`, and so does the periodic wrap of `upstream`, which goes at
most one past a size.
"""
fits_index32(A::AbstractArray) = length(A) < typemax(Int32)

# On the device: convert the wrapped array, keep the sizes
Adapt.adapt_structure(to, A::Index32Array) = _index32(Adapt.adapt(to, A.data), A.dims, A.strides)

Base.size(A::Index32Array) = map(Int, A.dims)
Base.parent(A::Index32Array) = A.data

# 1-based linear index from the subscripts and the strides, in Int32 (column-major, as `LinearIndices`).
# Written as a sum of `(i - 1) * stride` so that terms shared by several reads (the same node, the same
# direction) are computed once.
@inline _offset32(st::Tuple{Any}, I::Tuple) = I[1] % Int32
@inline _offset32(st::Tuple, I::Tuple) =
    _offset32(Base.front(st), Base.front(I)) + (I[end] % Int32 - Int32(1)) * st[end]

# The bounds are checked per subscript (an index past one size would otherwise land on another element);
# the kernels index with `@inbounds`, which removes the check
Base.@propagate_inbounds function Base.getindex(A::Index32Array{T,N}, I::Vararg{Int,N}) where {T,N}
    @boundscheck checkbounds(A, I...)
    return @inbounds A.data[_offset32(A.strides, I)]
end
Base.@propagate_inbounds function Base.setindex!(A::Index32Array{T,N}, v, I::Vararg{Int,N}) where {T,N}
    @boundscheck checkbounds(A, I...)
    @inbounds A.data[_offset32(A.strides, I)] = v
    return A
end

"""
    index_size(A)

The sizes in the integer type in which the kernels compute indices into `A`: `size(A)` (`Int`), or
the `Int32` sizes of an [`Index32Array`](@ref).
"""
@inline index_size(A::AbstractArray) = size(A)
@inline index_size(A::Index32Array) = A.dims

# The arrays of the step kernels, in the form asked for. `Val(true)` wraps them in `Index32Array`.
@inline _indexed(::Val{false}, A) = A
@inline _indexed(::Val{true}, A::AbstractArray) = Index32Array(A)

# The workgroup size passed to the launches of `sim`: an `Int` is the size along the first dimension
_launch_workgroupsize(::Nothing, sim) = nothing
_launch_workgroupsize(wg::Int, sim) = ntuple(d -> d == 1 ? wg : 1, ndims(sim.flags))
function _launch_workgroupsize(wg::Tuple, sim)
    length(wg) == ndims(sim.flags) ||
        throw(ArgumentError("workgroupsize $wg does not match the $(ndims(sim.flags)) dimensions of the " *
                            "simulation"))
    return wg
end

# Whether to wrap the arrays of `sim` (all of them must fit)
_use_index32(t::KernelTuning, sim) =
    t.index32 && !(sim.backend isa KA.CPU) &&
    all(fits_index32, (sim.f, sim.ftmp, sim.flags, sim.ρ, sim.u, sim.qw))
