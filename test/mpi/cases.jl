# Cases that compare a decomposed simulation with the global simulation. Read by both test/mpi.jl (one
# process) and test/mpi/compare.jl (several ranks). All are built only from functions of global indices.

# The dims are chosen so that they are not divisible by the number of blocks
distributed_dims(lat) = spacedim(lat) == 2 ? (13, 10) : (7, 6, 5)

function distributed_cases(lat)
    D = spacedim(lat)
    dims = distributed_dims(lat)
    n = dims[end]
    walls = (I...) -> I[end] == 1 || I[end] == n
    ## A cylinder (sphere) obstacle and walls at the top and bottom
    obstacle = D == 2 ? ((i, j) -> (i - 5)^2 + (j - 5)^2 <= 4 || walls(i, j)) :
               ((i, j, k) -> (i - 3)^2 + (j - 3)^2 <= 2 || walls(i, j, k))
    ## Obstacles on the edge of the global lattice (the periodic seam) and on block boundaries: part of the
    ## planes at index 1 of the first axis and on both sides of the boundary between 2 blocks (7|8 for 13
    ## nodes, 4|5 for 7 nodes) is solid
    b = last(LatticeBoltzmann.block_range(dims[1], 2, 0))
    edge = (I...) -> (I[1] in (1, b, b + 1) && 3 <= I[2] <= 5) || walls(I...)
    force = ntuple(d -> d == 1 ? 1e-5 : 0.0, D)
    tg = (I...) -> (0.02 * sin(2π * I[1] / dims[1]) * cos(2π * I[2] / dims[2]),
                    -0.02 * cos(2π * I[1] / dims[1]) * sin(2π * I[2] / dims[2]), ntuple(_ -> 0.0, D - 2)...)
    lid = (I...) -> I[end] == n ? (0.05, ntuple(_ -> 0.0, D - 1)...) : nothing
    return [
        (name = "obstacle and force", kw = (; solid = obstacle, force), body = obstacle),
        (name = "obstacle on the seam and block boundaries", kw = (; solid = edge, force)),
        (name = "Taylor-Green", kw = (; velocity = tg)),
        (name = "moving wall", kw = (; solid = walls, wall_velocity = lid)),
        (name = "sponge layer", kw = (; solid = obstacle, force, sponge = sponge_layer(dims[1], 3, 4))),
        ## Per-node force given with global indices (issue #101)
        (name = "per-node force", kw = (; solid = obstacle,
                                         force = (I...) -> ntuple(d -> d == 1 ? 1e-5 * (1 + sin(2π * I[2] / dims[2])) :
                                                                  d == 2 ? 1e-6 * cos(2π * I[1] / dims[1]) : 0.0, D))),
        open_cases(lat)...,
    ]
end

# Cases with open boundaries (issue #78). Inflow (velocity) and outflow (density) at both ends of the first
# axis, walls at both ends of the last axis. The choice of block counts in compare.jl covers both splitting
# an axis normal to the open boundaries (the first axis) and parallel to them (the other axes). Cases with
# `twogrid = true` use interpolated bounce-back, so they are checked only with `TwoGrid`. If `body` is given,
# `wall_force` is compared too.
function open_cases(lat)
    D = spacedim(lat)
    dims = distributed_dims(lat)
    nx, n = dims[1], dims[end]
    wall = (I...) -> I[end] == 1 || I[end] == n
    ## The inflow is a parabola between the walls (the walls sit halfway between nodes)
    profile = (I...) -> 0.02 * 4 * (I[end] - 1.5) * (n - 0.5 - I[end]) / (n - 2)^2
    inflow = (I...) -> I[1] == 1 && !wall(I...) ? (profile(I...), ntuple(_ -> 0.0, D - 1)...) : nothing
    outflow = (I...) -> I[1] == nx && !wall(I...) ? 1.0 + 1e-4 * I[2] : nothing
    ## The initial field is the same flow as the inflow
    init = (I...) -> (wall(I...) ? 0.0 : profile(I...), ntuple(_ -> 0.0, D - 1)...)
    open = (; solid = wall, velocity_bc = inflow, density_bc = outflow, velocity = init)
    obstacle = D == 2 ? ((i, j) -> (i - 6)^2 + (j - 5)^2 <= 3 || wall(i, j)) :
               ((i, j, k) -> (i - 4)^2 + (j - 3)^2 <= 1 || wall(i, j, k))
    cylinder = (I...) -> obstacle(I...) && !wall(I...)
    ## The shapes are placed on a grid whose origin and spacing are not exact in binary (checks that the
    ## coordinates of the window are rounded the same way as in the global lattice)
    h = 0.1
    origin = D == 2 ? (0.03, -0.07) : (0.03, -0.07, 0.011)
    grid = Grid(dims; origin, spacing = h)
    node = (x...) -> ntuple(d -> origin[d] + (x[d] - 0.5) * h, D)
    shape = D == 2 ? Sphere(node(6.3, 5.4), 1.7h) : Sphere(node(4.2, 3.3, 3.1), 1.05h)
    near = (I...) -> 3 <= I[1] <= nx - 2 && !wall(I...)
    ## A shape across the edge of the global lattice (the periodic seam). Checks that a halo node gets the
    ## coordinates of the node it wraps to
    seam = D == 2 ? Sphere(node(1.2, 4.6), 1.6h) : Sphere(node(1.2, 3.4, 3.0), 1.2h)
    force = ntuple(d -> d == 1 ? 1e-5 : 0.0, D)
    return [
        (name = "open boundary and obstacle", kw = (; open..., solid = obstacle), body = cylinder),
        (name = "open boundary and interpolated bounce-back", kw = (; open..., shape, grid), body = near,
         twogrid = true, float32 = true),
        (name = "shape on the seam (interpolated)", kw = (; solid = wall, shape = seam, grid, force),
         body = (I...) -> !wall(I...), twogrid = true),
        (name = "shape on the seam (halfway)",
         kw = (; solid = wall, shape = seam, grid, force, interpolated = false)),
        (name = "open boundary and sponge layer",
         kw = (; open..., solid = obstacle, sponge = sponge_layer(nx, 3, 4)), body = cylinder),
        (name = "open boundary and per-node force",
         kw = (; open..., solid = obstacle,
               force = (I...) -> ntuple(d -> 1e-5 * sin(I[1] + 2d * I[2]), D)), body = cylinder),
        (name = "porosity", kw = (; open..., brinkman = (I...) -> obstacle(I...) && !wall(I...) ? 0.3 : 0.0)),
    ]
end

# The cases checked with this streaming scheme, with their numbers (only the first case is checked with
# every collision operator)
case_applies(case, streaming) = !(get(case, :twogrid, false) && streaming isa EsotericPull)
applicable_cases(lat, streaming) =
    [(k, case) for (k, case) in enumerate(distributed_cases(lat)) if case_applies(case, streaming)]
# Whether the collision operator applies to this case (porosity cannot be combined with WALE)
collision_applies(case, collision) =
    !(haskey(case.kw, :brinkman) && LatticeBoltzmann.turbulence_model(collision) isa WALE)

# Collision operators. Central-moment and cumulant only on D2Q9 and D3Q27
distributed_collisions(lat) = lat isa D3Q19 ? (BGK(ν = 0.05), TRT(ν = 0.05), Smagorinsky(TRT(ν = 0.05))) :
                              (BGK(ν = 0.05), TRT(ν = 0.05), Smagorinsky(TRT(ν = 0.05)), Cumulant(ν = 0.05))

# Post-collision distributions at each node (nodes..., Q). Compared per node, whatever the streaming scheme
function post_collision(sim::Simulation{D,Q}) where {D,Q}
    sz = size(sim.flags)
    f, flags = Array(sim.f), Array(sim.flags)
    A = Array{eltype(sim)}(undef, sz..., Q)
    for I in CartesianIndices(sz)
        fo = if sim.streaming isa TwoGrid
            ntuple(q -> f[I, q], Q)
        else
            ## Where they are stored depends on the parity of the next step (esoteric.jl)
            LatticeBoltzmann.esoteric_own(f, flags, sim.lattice, I, Val(isodd(sim.nsteps)))
        end
        for q in 1:Q
            A[I, q] = fo[q]
        end
    end
    return A
end

# Bit-for-bit equality (unlike `==`, tells 0.0 and -0.0 apart). Distributions at solid nodes are not used,
# so only fluid nodes are compared
bit_equal(a, b) = size(a) == size(b) && isequal(a, b)
function bit_equal_fluid(a::AbstractArray, b::AbstractArray, solid::AbstractArray{Bool,D}) where {D}
    size(a) == size(b) || return false
    return all(isequal(a[I, q], b[I, q]) for I in CartesianIndices(solid) if !solid[I] for q in axes(a, D + 1))
end
