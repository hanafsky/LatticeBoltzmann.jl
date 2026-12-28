# Compares a simulation decomposed over several ranks with the same simulation run as one global
# `Simulation` on rank 0 (issue #46).
#
#     mpiexec -n 4 julia --project=<env> test/mpi/compare.jl
#
# test/mpi.jl runs this script with `mpiexec`. Exits with code 1 if any combination does not match.
# Besides the default block counts (`MPI.Dims_create`), splitting along a single axis is also tried (an
# extreme decomposition with only 1-2 nodes per rank).

using MPI
using LatticeBoltzmann

MPI.Init()
const comm = MPI.COMM_WORLD
const rank = MPI.Comm_rank(comm)
const nranks = MPI.Comm_size(comm)

include(joinpath(@__DIR__, "cases.jl"))

# LBM_MPI_FULL=1 for every combination, otherwise a small set (for CI)
const FULL = get(ENV, "LBM_MPI_FULL", "1") == "1"

# Open-boundary cases checked in the small CI set (issue #78). To fit in the time for 4 ranks even on macOS CI
# with few cores: on D2Q9 all with TwoGrid and one with EsotericPull, on D3Q19 two with TwoGrid, none on D3Q27
function in_ci_subset(lat, streaming, case)
    case.name in map(c -> c.name, open_cases(lat)) || return true
    lat isa D2Q9 && return streaming isa TwoGrid || case.name == "open boundary and obstacle"
    lat isa D3Q19 && return streaming isa TwoGrid &&
        case.name in ("open boundary and obstacle", "open boundary and interpolated bounce-back")
    return false
end

# Block counts to try. Block counts larger than the dims are excluded
function procs_choices(lat)
    D = spacedim(lat)
    dims = distributed_dims(lat)
    choices = [Tuple(MPI.Dims_create(nranks, zeros(Int, D)))]
    for d in 1:D
        push!(choices, ntuple(e -> e == d ? nranks : 1, D))
    end
    choices = unique(filter(p -> all(p .<= dims), choices))
    return FULL ? choices : choices[1:min(2, end)]
end

# Upper bound on the relative difference of the force sum from the global simulation. The per-rank sums are
# added, so the order of addition changes. In double precision the measured difference ("max relative force
# difference" in the output of compare) is many orders of magnitude smaller
const FORCE_RTOL = 1e-12
const MAX_FORCE_DIFF = Ref(0.0)

function compare(lat, streaming, case, collision, T, procs; gpu_aware = :auto)
    dims = distributed_dims(lat)
    kw = (; collision, streaming, T, case.kw...)
    dsim = DistributedSimulation(lat, dims; procs, gpu_aware, kw...)
    ref = rank == 0 ? Simulation(lat, dims; kw...) : nothing
    ## On the CPU the halo buffers go through host mirrors only when that is forced (issue #45)
    ok = (dsim.host_buffers !== nothing) == (gpu_aware === false)
    ok || println("wrong halo path: gpu_aware = ", gpu_aware, " host buffers ", typeof(dsim.host_buffers))
    ## Compare after an even and an odd number of steps
    for n in (2, 5)
        step!(dsim, n)
        u, ρ, s, f = gather(velocity, dsim), gather(density, dsim), gather(issolid, dsim),
                     gather(post_collision, dsim)
        withforce = haskey(case, :body) && streaming isa TwoGrid
        F = withforce ? wall_force(dsim, case.body) : nothing
        ## Every rank receives the same force
        sameforce = !withforce || MPI.Allreduce(Vector(F), max, comm) == MPI.Allreduce(Vector(F), min, comm)
        rank == 0 || continue
        step!(ref, n)
        if withforce
            Fref = wall_force(ref, case.body)
            rel = maximum(abs, F - Fref) / max(maximum(abs, Fref), floatmin(Float64))
            MAX_FORCE_DIFF[] = max(MAX_FORCE_DIFF[], rel)
            if !(rel <= FORCE_RTOL && sameforce)
                println("force mismatch: ", nameof(typeof(lat)), " ", case.name, " ",
                        nameof(typeof(collision)), " ", T, " procs = ", procs, " relative difference ", rel,
                        " same on all ranks ", sameforce)
                ok = false
            end
        end
        uref, ρref, solid = velocity(ref), density(ref), issolid(ref)
        same = s == solid && bit_equal(u, uref) && bit_equal(ρ, ρref) &&
               bit_equal_fluid(f, post_collision(ref), solid)
        if !same
            println("mismatch: ", nameof(typeof(lat)), " ", nameof(typeof(streaming)), " ", case.name, " ",
                    nameof(typeof(collision)), " ", T, " procs = ", procs, " gpu_aware = ", gpu_aware,
                    " step ", ref.nsteps,
                    " max velocity difference ", maximum(abs, u - uref),
                    " max density difference ", maximum(abs, ρ - ρref))
        end
        ok &= same
    end
    return ok
end

# Even if a check fails on one rank only, every rank throws (no hang in a collective call)
# and no rank changes anything
function collective_failures()
    ok = true
    dims = distributed_dims(D2Q9())
    nx, n = dims
    procs = (nranks, 1)
    ## Construction: the normal of an open-boundary node cannot be determined (only at interior nodes of the
    ## last rank)
    wall = (i, j) -> j == 1 || j == n
    bad_bc = (i, j) -> i == nx - 1 && !wall(i, j) ? 1.0 : nothing
    threw = try
        DistributedSimulation(D2Q9(), dims; procs, collision = TRT(ν = 0.05), solid = wall, density_bc = bad_bc)
        false
    catch e
        e isa ArgumentError
    end
    ok &= MPI.Allreduce(threw, &, comm)
    ## Resetting the inverse permeability: the value out of range is only at interior nodes of the first rank
    dsim = DistributedSimulation(D2Q9(), dims; procs, collision = TRT(ν = 0.05), T = Float64, solid = wall,
                                 brinkman = 0.1)
    before = local_field(inverse_permeability, dsim)
    threw = try
        set_inverse_permeability!(dsim, (i, j) -> i == 3 && j == 3 ? 2.0 : 0.3)
        false
    catch e
        e isa ArgumentError
    end
    ok &= MPI.Allreduce(threw && local_field(inverse_permeability, dsim) == before, &, comm)
    return ok
end

# Open boundaries changed between steps (set_velocity_bc!, set_density_bc!, issue #152), split along the flow
# so that the ranks in the middle have no boundary node. A function that is wrong only at an interior node of
# the last rank makes every rank throw, and nothing changes.
function time_dependent_open()
    dims = distributed_dims(D2Q9())
    nx, n = dims
    wall = (i, j) -> j == 1 || j == n
    vbc(s) = (i, j) -> i == 1 && !wall(i, j) ? (s * 0.002 * (j - 1.5) * (n - 0.5 - j), 0.0) : nothing
    dbc(s) = (i, j) -> i == nx && !wall(i, j) ? 1 + s * 1e-3 : nothing
    ok = true
    for streaming in (TwoGrid(), EsotericPull())
        kw = (; collision = TRT(ν = 0.05), streaming, T = Float64, solid = wall, velocity_bc = vbc(1),
              density_bc = dbc(1))
        dsim = DistributedSimulation(D2Q9(), dims; procs = (nranks, 1), kw...)
        ref = rank == 0 ? Simulation(D2Q9(), dims; kw...) : nothing
        for k in 1:5
            s = 1 + 0.5 * sin(0.4k)
            if isodd(k)
                set_velocity_bc!(dsim, vbc(s)); set_density_bc!(dsim; scale = s)
                rank == 0 && (set_velocity_bc!(ref, vbc(s)); set_density_bc!(ref; scale = s))
            else
                set_velocity_bc!(dsim; scale = s); set_density_bc!(dsim, dbc(s))
                rank == 0 && (set_velocity_bc!(ref; scale = s); set_density_bc!(ref, dbc(s)))
            end
            step!(dsim)
            rank == 0 && step!(ref)
        end
        u, ρ = gather(velocity, dsim), gather(density, dsim)
        if rank == 0
            same = bit_equal(u, velocity(ref)) && bit_equal(ρ, density(ref))
            same || println("mismatch: time-dependent open boundaries ", nameof(typeof(streaming)))
            ok &= same
        end
        before = local_field(velocity, dsim)
        threw = try
            set_velocity_bc!(dsim, (i, j) -> (i, j) == (nx - 2, 3) ? (0.0, 0.0) : vbc(1)(i, j))
            false
        catch e
            e isa ArgumentError
        end
        ## a scale that is invalid on one rank only (here infinite, on the last rank)
        threw2 = try
            set_velocity_bc!(dsim; scale = rank == nranks - 1 ? Inf : 0.5)
            false
        catch e
            e isa ArgumentError
        end
        good = MPI.Allreduce(threw && threw2 && local_field(velocity, dsim) == before, &, comm)
        good || (rank == 0 && println("mismatch: a wrong velocity_bc on one rank only"))
        ok = MPI.Allreduce(ok, &, comm) && good
    end
    return ok
end

# Device selection (issue #45): on each node the node-local ranks are a permutation of 0:n-1, and the CPU has
# one device
function device_selection()
    lr = LatticeBoltzmann.node_local_rank(comm)
    all_lr = MPI.gather((gethostname(), lr), comm)
    ok = select_device!(CPU()) == 1
    if rank == 0
        for host in unique(first.(all_lr))
            ok &= sort([l for (h, l) in all_lr if h == host]) == 0:count(x -> x[1] == host, all_lr)-1
        end
    end
    ok = MPI.Allreduce(ok, &, comm)
    rank == 0 && !ok && println("mismatch: node-local ranks or device selection")
    return ok
end

# Heat transfer (issues #191 and #192): the flow, the temperature and the extreme temperatures bit for bit, the sums over the
# ranks to a tolerance, and every rank receives the same numbers
const MAX_SUM_DIFF = Ref(0.0)
function compare_thermal(case, procs; kw...)
    tf = thermal_distributed(case; procs, kw...)
    ref = rank == 0 ? thermal_single(case) : nothing
    ok = true
    for n in (0, 1, 4)
        step!(tf, n)
        out = thermal_outputs(tf, case.walls)
        numbers = [collect(out.sums); [Float64(x.value) for x in out.extremes]; [i for x in out.extremes for i in Tuple(x.index)]]
        ok &= isequal(MPI.Allreduce(numbers, max, comm), MPI.Allreduce(numbers, min, comm))
        rank == 0 || continue
        step!(ref, n)
        outref = thermal_outputs(ref, case.walls)
        bad = thermal_mismatches(out, outref)
        isempty(bad) || println("mismatch: ", case.name, " procs = ", procs, " ", (; kw...), " step ", ref.nsteps, ": ", join(bad, ", "))
        MAX_SUM_DIFF[] = max(MAX_SUM_DIFF[], maximum(abs, out.sums .- outref.sums))
        ok &= isempty(bad)
    end
    return ok
end

# Equal temperatures on every rank: the first node of the global array is found, not that of the first rank. An initial
# value, a selector or a boundary value that is wrong on the last rank only makes every rank throw, and nothing changes
function thermal_failures(procs)
    tf = thermal_distributed(thermal_cavity(a = 0.0); procs)
    ok = maximum_temperature(tf).index == minimum_temperature(tf).index == CartesianIndex(2, 2)
    ## With 2 × 2 blocks the node (2, 8) belongs to rank 1 and (10, 2), the earlier one in the array, to rank 2
    ok &= maximum_temperature(tf, (I...) -> I in ((2, 8), (10, 2))).index == CartesianIndex(10, 2)
    corner = size(tf) .- 1
    before = local_field(temperature, tf)
    throws(f) = try
        f(); false
    catch e
        e isa ArgumentError
    end
    ok &= throws(() -> thermal_distributed(thermal_cavity(bad = corner); procs))
    ok &= throws(() -> heat_flux(tf, (I...) -> I == corner ? 1 : false))
    ok &= throws(() -> gather(f -> rank == nranks - 1 ? throw(ArgumentError("on one rank")) : temperature(f), tf))
    ok &= throws(() -> set_wall_value!(tf.field, (I...) -> I == size(tf) ? NaN : 1.0))
    ok &= local_field(temperature, tf) == before
    return MPI.Allreduce(ok, &, comm)
end

# Conducting solids: what one rank finds, or no rank, makes every rank throw, and what the whole lattice decides is the same
# on every rank: `C₀`, the diffusivity of the fluid (one of 4 ranks has no fluid) and the kind of source
function conjugate_failures(procs)
    case = thermal_conjugate()
    dsim = DistributedSimulation(case.lattice, case.dims; procs, T = Float64, case.flow...)
    m = SolidMaterial(conductivity = 2, heat_capacity = 1)
    ## Arrays, so that the setup is compiled once
    nodes(f) = [f(i, j) for i in 1:13, j in 1:10]
    slab = nodes((i, j) -> 4 <= i <= 8)
    κ = nodes((i, j) -> 4 <= i <= 8 ? 0.4 : 0.02)
    changed(A, I, x) = (B = copy(A); B[I...] = x; B)
    ## Every rank throws, and at least one of them with this message (the others say that it failed elsewhere)
    throws(f, message) = MPI.Allreduce(try
        f(); false
    catch e
        e isa ArgumentError || rethrow()
        occursin(message, e.msg)
    end, |, comm)
    make(; kw...) = ScalarField(dsim; κ, conducting = slab, kw...)
    ok = throws(() -> ThermalFlow(dsim; κ = 0.02, solids = (slab => m, changed(falses(13, 10), (10, 5), true) => m)), "selects no solid node")
    ok &= throws(() -> ThermalFlow(dsim; κ = 0.02, solids = ((i, j) -> (i, j) == (6, 9) ? 1 : slab[i, j]) => m), "got 1 at node (6, 9)")
    ok &= throws(() -> make(conducting = falses(13, 10)), "conducting selects no solid node")
    ok &= throws(() -> make(capacity = changed(ones(13, 10), (6, 9), -1.0)), "got -1.0 at node (6, 9)")
    ok &= throws(() -> ThermalFlow(dsim, make(κ = changed(κ, (11, 5), 0.03))), "uniform diffusivity")
    field = make(capacity = changed(ones(13, 10), (6, 9), 0.5), source = 0.0)
    ok &= field.window.capacity.reference == 0.5
    tf = ThermalFlow(dsim, field)
    ok &= tf.window.κ == 0.02
    step!(tf, 2)
    ## A conducting node, in the window of one rank of 4 only, gets a wall velocity
    set_wall_velocity!(dsim, (I...) -> I == (6, 9) ? (0.01, 0.0) : nothing)
    before = local_field(temperature, tf)
    ok &= all(f -> throws(f, "must be at rest"), (() -> step!(tf), () -> step!(field, dsim), make))
    ok &= local_field(temperature, tf) == before
    ## A source for the heat of the solids exists on every rank, also where no solid is heated
    tf = thermal_distributed(merge(case, (; thermal = Base.structdiff(case.thermal, (; source = 0)))); procs)
    set_source!(tf.field, (i, j) -> 1e-3)
    return MPI.Allreduce(ok, &, comm)
end

let total = 0, failed = 0
    t0 = time()
    ok = collective_failures()
    total += 1
    failed += !ok
    rank == 0 && !ok && println("mismatch: a failed check on one rank only does not make every rank throw")
    ok = device_selection()
    total += 1
    failed += !ok
    ## The halo buffers staged through host mirrors (the path of GPUs without a GPU-aware MPI), forced on
    ## the CPU: the first case of each lattice and streaming
    for lat in (D2Q9(), D3Q19()), streaming in (TwoGrid(), EsotericPull())
        k, case = first(applicable_cases(lat, streaming))
        ok = compare(lat, streaming, case, TRT(ν = 0.05), Float64, first(procs_choices(lat)); gpu_aware = false)
        total += 1
        failed += !ok
    end
    ok = time_dependent_open()
    total += 1
    failed += !ok
    for lat in (D2Q9(), D3Q19(), D3Q27()), streaming in (TwoGrid(), EsotericPull()),
        (k, case) in applicable_cases(lat, streaming)

        FULL || in_ci_subset(lat, streaming, case) || continue
        collisions = !FULL ? (TRT(ν = 0.05),) :
                     k == 1 ? distributed_collisions(lat) : distributed_collisions(lat)[1:2]
        types = FULL && (k == 1 || get(case, :float32, false)) ? (Float64, Float32) : (Float64,)
        for procs in procs_choices(lat), collision in collisions, T in types
            collision_applies(case, collision) || continue
            ok = compare(lat, streaming, case, collision, T, procs)
            total += 1
            failed += !ok
        end
    end
    ## Heat transfer, after the flows, whose compiled code it shares. The first case with staged halos. Nearly all of the
    ## time is compilation, which is slowest when 4 ranks share the few cores of a CI machine: there the CI set has
    ## the first case and one with conducting solids only, and 2 ranks have the others. More arrangements of the blocks cost almost nothing
    tthermal = time()
    cases = FULL ? (thermal_cases()..., thermal_periodic(), conjugate_cases()...) : (thermal_cases()..., conjugate_cases()...)
    for (k, case) in enumerate(cases)
        D = length(case.dims)
        ## conducting solids: in 2D on 4 ranks (one has no fluid), in 3D on 2
        FULL || k == 1 || nranks <= 2 && !(haskey(case.thermal, :solids) && D == 2) ||
            nranks > 2 && haskey(case.thermal, :solids) && D == 2 || continue
        tcase = time()
        choices = [Tuple(MPI.Dims_create(nranks, zeros(Int, D))); [ntuple(e -> e == d ? nranks : 1, D) for d in 1:D]]
        choices = unique(filter(p -> all(p .<= case.dims), choices))
        for procs in choices
            ok = compare_thermal(case, procs; gpu_aware = k == 1 ? false : :auto)
            total += 1
            failed += !ok
        end
        if FULL && !haskey(case.flow, :shape)
            ok = compare_thermal(case, first(choices); streaming = EsotericPull())
            total += 1
            failed += !ok
        end
        rank == 0 && println("ranks ", nranks, ": ", case.name, " ", round(time() - tcase; digits = 1), " s")
    end
    if FULL || nranks > 2
        tcase = time()
        ok = conjugate_failures((nranks, 1))
        total += 1
        failed += !ok
        rank == 0 && !ok && println("mismatch: conducting solids, a wrong input on one rank only or a value of the whole lattice")
        rank == 0 && println("ranks ", nranks, ": checks of conducting solids ", round(time() - tcase; digits = 1), " s")
    end
    ok = thermal_failures(Tuple(MPI.Dims_create(nranks, zeros(Int, 2))))
    total += 1
    failed += !ok
    rank == 0 && !ok && println("mismatch: extreme temperatures on a tie, or a wrong input on one rank only")
    rank == 0 && println("ranks ", nranks, ": heat transfer ", round(time() - tthermal; digits = 1),
                         " s, max difference of the sums ", MAX_SUM_DIFF[])
    ## step! allocations through MPI (measures the part from MPI.jl calls; not used for pass/fail)
    for streaming in (TwoGrid(), EsotericPull())
        dsim = DistributedSimulation(D3Q19(), (8, 6, 5); collision = TRT(ν = 0.05), streaming,
                                     solid = (I...) -> I[end] == 1)
        step!(dsim, 3)
        bytes = MPI.Allreduce(@allocated(step!(dsim, 3)), max, comm)
        rank == 0 && println("step! allocations (", nameof(typeof(streaming)), ", 3 steps, ",
                             "max over ranks): ", bytes, " bytes")
    end
    failed = MPI.Bcast(failed, 0, comm)
    if rank == 0
        println("ranks ", nranks, ": ", total - failed, " of ", total, " combinations match bit for bit (",
                round(time() - t0; digits = 1), " s), max relative force difference ", MAX_FORCE_DIFF[])
    end
    MPI.Barrier(comm)
    exit(failed == 0 ? 0 : 1)
end
