# Closed bodies (shapes, triangle meshes, CAD geometries) as selectors of nodes in a `ThermalFlow`, and the checks of the
# bodies given in `solids` against the solid nodes of the flow (issue #192).
#
# The solid nodes of the flow and the nodes of the bodies come from separate voxelizations: usually the flow from the
# fluid region and every solid part from a surface of its own. Meshes that share a face divide the nodes between them without gap or overlap
# (geometry/stl.jl), so the two agree when the parts fit together. When they do not, the result would be wrong without
# any sign of it: a layer of solid nodes that belongs to no body insulates the body from the fluid. So this is looked for.

const SolidBody = Union{AbstractShape,TriangleMesh,CADGeometry}

# The nodes inside `body`, as a Bool array on the host
function _nodes_inside(body::SolidBody, geometry, grid, sz::NTuple{D,Int}) where {D}
    grid === nothing && throw(ArgumentError(
        "a shape, a mesh or a CAD geometry as a selector needs the grid the Simulation was built on: give grid to " *
        "ThermalFlow (not available on a DistributedSimulation)"))
    body isa AbstractShape && !(body isa AbstractShape{D}) && throw(ArgumentError(
        "the dimension of the shape $(repr(body)) does not match the lattice dimension $D"))
    body isa AbstractShape || D == 3 || throw(ArgumentError(
        "a mesh or a CAD geometry as a selector needs a 3D lattice"))
    if body isa CADGeometry
        body.interior === :solid || throw(ArgumentError(
            "the inside of the CAD geometry $(repr(body.name)) is fluid (interior = \"fluid\"), so it is not a solid body. Export a " *
            "solid part with export_geometry(…, interior=\"solid\"), or select the inside of the closed surface with the mesh of the geometry (geometry.mesh)"))
        _check_body_unit(body, geometry)
    end
    return solid_mask(body, grid)
end

# The bodies share the coordinates of the grid, so they must share the unit too
_check_body_unit(body, other) = nothing
_check_body_unit(body::CADGeometry, other::CADGeometry) = body.unit_to_m ≈ other.unit_to_m || throw(ArgumentError(
    "the CAD geometries $(repr(other.name)) and $(repr(body.name)) have different units ($(other.unit) and $(body.unit)); " *
    "export them in the same unit"))

_first_cad(pairs) = (n = findfirst(p -> p.first isa CADGeometry, pairs); n === nothing ? nothing : pairs[n].first)

# ---- checks of the bodies of `solids` ----

# One body: `solid` are its solid nodes, `fluid` its nodes that the flow takes as fluid
function _check_body(body::SolidBody, solid::AbstractArray{Bool,D}, fluid::AbstractArray{Bool,D}, grid) where {D}
    any(solid) || throw(ArgumentError(
        "no solid node of the flow lies inside $(repr(body)), given in solids" *
        (any(fluid) ? ": the flow has fluid there. The solid parts must be cut out of the fluid region" :
         ": it holds no node at all. It lies outside the lattice or is thinner than the spacing")))
    _warn_cut_off(body, grid)
    n = count(fluid)
    n == 0 && return nothing
    ## A thin mismatch stays next to solid nodes of the body. A fin that is missing in the flow does not
    nodes = CartesianIndices(solid)
    around = CartesianIndices(ntuple(_ -> -1:1, Val(D)))
    deep = findfirst(I -> fluid[I] && !any(o -> checkbounds(Bool, solid, I + o) && solid[I+o], around), nodes)
    what = "$n of the $(n + count(solid)) nodes inside $(repr(body)), given in solids, are fluid in the flow"
    deep === nothing || throw(ArgumentError(
        "$what, some of them away from its solid nodes, for example $(Tuple(deep)): the body and the solid nodes of the flow do not " *
        "match. Cut the body out of the fluid region and keep the same coordinates. To take the solid nodes inside the body as " *
        "they are, give the Bool array solid_mask(body, grid)"))
    @warn "$what, in a layer one node thick (for example $(Tuple(findfirst(fluid)))). They stay fluid, so the solid is smaller " *
          "than the body by this layer, and so is the heat that a heat_source generates"
    return nothing
end

# A body that sticks out of the lattice, for example one below the floor of the duct whose fluid region set the grid
_warn_cut_off(body::AbstractShape, grid) = nothing
function _warn_cut_off(body::Union{TriangleMesh,CADGeometry}, grid)
    lo, hi = body isa CADGeometry ? (body.lo, body.hi) : bounding_box(body)
    tol = 1e-4 * grid.spacing        # STL coordinates are single precision
    glo, ghi = grid.origin, grid.origin .+ SVector(size(grid)) .* grid.spacing
    all(lo .>= glo .- tol) && all(hi .<= ghi .+ tol) && return nothing
    @warn "$(repr(body)), given in solids, extends beyond the lattice: from $(Tuple(lo)) to $(Tuple(hi)), the lattice from " *
          "$(Tuple(glo)) to $(Tuple(ghi)). What lies outside is cut off, and so is its heat_source. Grid(geometry; spacing, " *
          "padding) with more padding makes the lattice larger"
    return nothing
end

# All bodies: `part[I]` is the number of the pair of `solids` that node `I` belongs to (0 for none) and `bodies[k]` whether pair `k` is a
# body. Looks for solid nodes of no pair that separate a body from the fluid or from another pair by a single node, and for
# bodies whose heat cannot get to the fluid, not even through other pairs (unless such a node is next to them already).
# As for the temperature, the edges of the lattice are periodic. Only the separating nodes are not looked for across an edge, where they are
# the outer walls of the domain
function _check_contacts(part::Array{Int,D}, solid::AbstractArray{Bool,D}, bodies, pairs) where {D}
    nodes = CartesianIndices(part)
    steps = ntuple(d -> SVector{D,Int}(ntuple(a -> Int(a == d), Val(D))), Val(D))
    n = length(bodies)
    gap, example, reached, contact = 0, nothing, fill(false, n), fill(false, n, n)
    for I in nodes
        k = part[I]
        k == 0 && !solid[I] && continue
        separates = false
        for e in steps, s in (e, -e)
            B = upstream(I, -s, size(part))
            if k != 0
                solid[B] || (reached[k] = true)
                part[B] ∉ (0, k) && (contact[k, part[B]] = contact[part[B], k] = true)
            else
                A = upstream(I, s, size(part))
                ## `A` and `B` on the two sides, not across an edge
                Tuple(B) == Tuple(I) .+ Tuple(s) && Tuple(A) == Tuple(I) .- Tuple(s) || continue
                part[A] != 0 && bodies[part[A]] && (!solid[B] || part[B] ∉ (0, part[A])) || continue
                separates = reached[part[A]] = true
            end
        end
        separates || continue
        gap += 1
        example === nothing && (example = I)
    end
    gap == 0 || @warn "$gap solid nodes of the flow (for example $(Tuple(example))) belong to none of the solids and separate a body from the " *
        "fluid or from another solid by one node. They insulate: no heat passes through them. If this layer is not meant, the bodies " *
        "do not fit the solid nodes of the flow; build both from the same CAD model, or give the layer a SolidMaterial of its own"
    for _ in 1:n, k in 1:n
        reached[k] |= any(l -> contact[k, l] && reached[l], 1:n)
    end
    for k in findall(bodies)
        reached[k] || !any(==(k), part) || @warn "$(repr(pairs[k].first)), given in solids, touches the fluid neither itself nor through other " *
            "solids: its heat can leave only through thermal walls next to it. Check that it is where the flow has its solid nodes"
    end
    return nothing
end
