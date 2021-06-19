module LatticeBoltzmann

# Write your package code here.

using FromFile, Chain
using Lazy:@forward

export Status1D, Status2D,Status3D
export get_ρ, get_u, get_v, get_w

abstract type Status end
struct Status1D<:Status
    ρ
    u
end
struct Status2D<:Status 
    s::Status1D
    v
    Status2D(ρ,u,v) = new(
        Status1D(ρ,u), 
        v)
end
struct Status3D<:Status
    s::Status2D
    w
    Status3D(ρ,u,v,w) = new(
        Status2D(ρ,u,v),
        w,
    )
end

# Accessors
get_ρ(t::Status1D) = t.ρ
get_u(t::Status1D) = t.u
@forward Status2D.s get_ρ,get_u
get_v(t::Status2D) = t.v
@forward Status3D.s get_ρ,get_u,get_v
get_w(t::Status3D) = t.w



end # module
