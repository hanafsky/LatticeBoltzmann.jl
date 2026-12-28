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

# ---- heat transfer (issue #191) ----

# Cases of a `ThermalFlow`, compared by `thermal_mismatches`: `flow` are the keywords of the simulation, `thermal` those of the
# `ThermalFlow`, `walls` a selector (in global indices) for the heat flux. Every array and function covers the
# global lattice. The heated walls, the inlet and the shape lie in the blocks of some ranks only.
thermal_cases() = (thermal_cavity(), thermal_channel(), thermal_cylinder())

# Closed cavity: walls of different temperature on the left and right, buoyancy, a source per node. With `a = 0` the
# initial temperature is uniform (and there is no source); it is not finite at the node `bad`. The compiled code is the
# same for all of them.
function thermal_cavity(; a = 0.1, bad = (0, 0))
    dims, wall = (11, 9), (i, j) -> i in (1, 11) || j in (1, 9)
    return (; name = "natural convection", lattice = D2Q9(), dims,
            flow = (; collision = TRT(ν = 0.05), solid = wall, force = (i, j) -> nothing),
            thermal = (; κ = 0.07, Λ = 3 / 16, gravity = (0, -1e-3), T_ref = 0.4,
                       initial = (i, j) -> (i, j) == bad ? NaN : 0.5 + a * sin(i + 2j),
                       source = [1e-3 * a * i * j for i in 1:11, j in 1:9],
                       boundaries = (((i, j) -> i == 1) => WallTemperature(1.0),
                                     [i == 11 for i in 1:11, j in 1:9] => WallTemperature(0.0))),
            walls = (i, j) -> i == 1)
end

# Channel with an obstacle: inlet, outlet, a wall with a given flux; no buoyancy
function thermal_channel()
    dims, wall, post = (8, 6, 5), (i, j, k) -> k in (1, 5), (i, j, k) -> (i, j) == (4, 3)
    return (; name = "forced convection", lattice = D3Q19(), dims,
            flow = (; collision = TRT(ν = 0.05), solid = (I...) -> wall(I...) || post(I...),
                    velocity = (I...) -> (0.02, 0.0, 0.0),
                    velocity_bc = (i, j, k) -> i == 1 && !wall(i, j, k) ? (0.02, 0.0, 0.0) : nothing,
                    density_bc = (i, j, k) -> i == 8 && !wall(i, j, k) ? 1.0 : nothing),
            thermal = (; κ = 0.03, initial = 20.0,
                       boundaries = (((i, j, k) -> k == 1) => WallHeatFlux(1e-3), post => WallTemperature(21.0),
                                     ((i, j, k) -> i == 1) => InletTemperature(20.5),
                                     ((i, j, k) -> i == 8) => OutletZeroGradient())),
            walls = (i, j, k) -> k == 1)
end

# Mixed convection around a heated cylinder on interpolated walls, with a turbulent Prandtl number
function thermal_cylinder()
    dims, h, origin, wall = (13, 10), 0.1, (0.03, -0.07), (i, j) -> j in (1, 10)
    grid = Grid(dims; origin, spacing = h)
    shape = Sphere((origin[1] + 5.9h, origin[2] + 4.8h), 1.7h)
    return (; name = "Pr_t and interpolated walls", lattice = D2Q9(), dims,
            flow = (; collision = Smagorinsky(TRT(ν = 0.01)), solid = wall, shape, grid, force = zeros(dims..., 2),
                    velocity = (i, j) -> (0.03 + 0.01 * sin(j), 0.01 * cos(i)),
                    velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.03, 0.0) : nothing,
                    density_bc = (i, j) -> i == 13 && !wall(i, j) ? 1.0 : nothing),
            thermal = (; κ = 0.02, Λ = 1 / 4, Pr_t = 0.85, gravity = (1e-4, -1e-3), body_force = (1e-6, 0), T_ref = 300,
                       shape, grid, initial = (i, j) -> 300 + 0.1 * cos(i * j),
                       boundaries = (((i, j) -> !wall(i, j)) => WallTemperature(301.0),
                                     ((i, j) -> i == 1) => InletTemperature(300.0),
                                     ((i, j) -> i == 13) => OutletZeroGradient())),
            walls = (i, j) -> !wall(i, j))
end

# Everything crosses the edges of the lattice, in the direction of both axes: a heated cylinder on the seam (interpolated
# walls), buoyancy, `Pr_t` and a diagonal flow. With one block that exchanges with itself only this case and the periodic
# axis of the channel use the halo, since the other cases have walls or open boundaries at the edges
function thermal_periodic()
    dims, shape = (9, 8), Sphere((0.4, 3.7), 1.6)
    ## The nodes across the seam get the coordinates of the other end, so the cylinder has a half at each end
    shape = shape ∪ Sphere((9.4, 3.7), 1.6)
    return (; name = "periodic", lattice = D2Q9(), dims,
            flow = (; collision = Smagorinsky(TRT(ν = 0.01)), shape, force = (i, j) -> nothing,
                    velocity = (i, j) -> (0.03 + 0.01 * sin(j), 0.02 * cos(i))),
            thermal = (; κ = 0.02, Λ = 1 / 4, Pr_t = 0.85, gravity = (1e-4, -1e-3), T_ref = 0.2, shape,
                       initial = (i, j) -> 0.1 * cos(i * j), boundaries = ((i, j) -> true) => WallTemperature(1.0)),
            walls = (i, j) -> true)
end

# Conducting solids (issue #192). In 2D a slab from wall to wall, which a rank of 4 along the first axis has all to itself
# (no fluid, halo included), and a heated block of the smallest heat capacity on the periodic seam; a moving lid, buoyancy, `Pr_t` and
# the default `Λ`. In 3D a heated chip on the floor of a channel, in the block of one rank only
conjugate_cases() = (thermal_conjugate(), thermal_chip())

function thermal_conjugate()
    dims, slab, block = (13, 10), (i, j) -> 4 <= i <= 8, (i, j) -> i in (1, 13) && 4 <= j <= 6
    lid = (i, j) -> j == 10 && !slab(i, j)
    return (; name = "conducting solids", lattice = D2Q9(), dims,
            flow = (; collision = Smagorinsky(TRT(ν = 0.01)), solid = (i, j) -> j in (1, 10) || slab(i, j) || block(i, j),
                    force = (i, j) -> nothing, velocity = (i, j) -> (0.02 * sin(j), 0.02 * cos(i)),
                    wall_velocity = (i, j) -> lid(i, j) ? (0.03, 0.0) : nothing),
            thermal = (; κ = 0.02, Pr_t = 0.85, gravity = (1e-4, -1e-3), T_ref = 0.2, initial = (i, j) -> 0.1 * cos(i * j),
                       source = (i, j) -> 1e-5 * i * j,
                       solids = (slab => SolidMaterial(conductivity = 20, heat_capacity = 3),
                                 [block(i, j) for i in 1:13, j in 1:10] =>
                                     SolidMaterial(conductivity = 0.3, heat_capacity = 0.5, heat_source = 1e-3)),
                       boundaries = (lid => WallTemperature(1.0), ((i, j) -> j == 1 && !slab(i, j)) => WallHeatFlux(1e-3))),
            walls = (i, j) -> slab(i, j) || block(i, j))
end

function thermal_chip()
    channel, chip = thermal_channel(), (i, j, k) -> i in (5, 6) && j in (4, 5) && k == 2
    solid = channel.flow.solid
    return (; name = "heated chip", channel.lattice, channel.dims,
            flow = (; channel.flow..., solid = (I...) -> solid(I...) || chip(I...)),
            thermal = (; channel.thermal..., solids = chip => SolidMaterial(conductivity = 50, heat_capacity = 2, heat_source = 1e-3)),
            walls = chip)
end

# The simulation and the `ThermalFlow` of a case: of the whole lattice, or distributed with the keywords `kw`
function thermal_single(case; T = Float64, flow...)
    return ThermalFlow(Simulation(case.lattice, case.dims; T, case.flow..., flow...); case.thermal...)
end
function thermal_distributed(case; T = Float64, kw...)
    return ThermalFlow(DistributedSimulation(case.lattice, case.dims; T, case.flow..., kw...); case.thermal...)
end

# Relative tolerance of the sums over the ranks (mean temperature, heat flux): the order of the additions differs
const THERMAL_RTOL = 1e-12

# What `tf` gives, a single process or a distributed run (then collective)
function thermal_outputs(tf, walls)
    ## `gather` for a distributed run, the array itself for a single process
    all_nodes(f, x) = tf isa ThermalFlow ? f(x) : gather(f, x)
    node_diffusivity(f) = f.relaxation isa LatticeBoltzmann.NodeDiffusivity ? diffusivity(f) : zeros(eltype(f), size(f))
    some = (I...) -> I[1] in (2, 6)
    fields = (; T = all_nodes(temperature, tf), u = all_nodes(velocity, tf.flow), ρ = all_nodes(density, tf.flow),
              flux = all_nodes(boundary_flux, tf.field), κ = all_nodes(node_diffusivity, tf.field))
    extremes = (maximum_temperature(tf), minimum_temperature(tf), maximum_temperature(tf, some))
    sums = (mean_temperature(tf), mean_temperature(tf, some), heat_flux(tf, walls),
            nusselt(tf, walls; L = 3, ΔT = 0.5))
    return (; fields, extremes, sums)
end

# The outputs that do not match, by name. The scale of the heat fluxes is the sum of the amounts, which may cancel
function thermal_mismatches(out, ref; tol = THERMAL_RTOL)
    bad = [string(k) for k in keys(ref.fields) if !bit_equal(out.fields[k], ref.fields[k])]
    isequal(out.extremes, ref.extremes) || push!(bad, "extreme temperatures")
    scale = sum(abs, ref.fields.flux) + 1
    all(isapprox.(out.sums, ref.sums; rtol = tol, atol = tol * scale)) || push!(bad, "sums $(out.sums .- ref.sums)")
    return bad
end
