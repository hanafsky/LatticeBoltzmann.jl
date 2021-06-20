module LatticeBoltzmann

# Write your package code here.

using FromFile, Chain, Parameters
using Lazy:@forward

export Status1D, Status2D,Status3D, D1Q3,D2Q9,D3Q15,D3Q19
export get_ρ, get_u, get_v, get_w, update!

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



abstract type Vset end
abstract type Vset1D<:Vset end
abstract type Vset2D<:Vset end
abstract type Vset3D<:Vset end

@with_kw struct D1Q3<:Vset1D
    dimension = 2
    velocities_set= 3
    stream_direction = [1,-1,0]
    uplus=[1]
    uminus=[2]
    refrection_index = [2,1]
    weight=[1/6,1/6,2/3]
end
@with_kw struct D2Q9<:Vset2D 
    dimension = 2
    velocities_set = 9
    stream_direction =[(1,0),(0,1),(-1,0),(0,-1),(1,1),(-1,1),(-1,-1,),(1,-1),(0,0)]
    uplus = [1,5,8]
    vplus = [2,5,6]
    uminus = [3,6,7]
    vminus = [4,7,8]
    refrection_index = [3,4,1,2,7,8,5,6]
    weight = [1/9,1/9,1/9,1/9,1/36,1/36,1/36,1/36,4/9]
end

@with_kw struct D3Q15<:Vset3D
    dimension=3
    velocities_set=15
    stream_direction = [(1,0,0,),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1),
                        (1,1,1),(-1,-1,-1),(1,1,-1),(-1,-1,1),
                        (1,-1,1),(-1,1,-1),(-1,1,1),(1,-1,-1),(0,0,0)]
    uplus=[1,7,9,11,14]
    uminus=[2,8,10,12,13]
    vplus=[3,7,9,12,13]
    vminus=[4,8,10,11,14]
    wplus=[5,7,10,11,13]
    wminus=[6,8,9,12,14]
    reflection_index=[2,1,4,3,6,5,8,7,10,9,12,11,14,13]
    weight=[1/9,1/9,1/9,1/9,1/9,1/9,
            1/72,1/72,1/72,1/72,
            1/72,1/72,1/72,1/72,
            2/9]
end
@with_kw struct D3Q19<:Vset3D
    dimension=3
    velocities_set=19
    stream_direction = [(1,0,0,),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1),
                        (1,1,0),(-1,-1,0),(1,0,1),(-1,0,-1),
                        (0,1,1),(0,-1,-1),(1,-1,0),(-1,1,0),
                        (1,0,-1),(-1,0,1),(0,1,-1),(0,-1,1),
                        (0,0,0)]
    uplus=[1,7,9,13,15]
    uminus=[2,8,10,14,16]
    vplus=[3,7,11,14,17]
    vminus=[4,8,12,13,18]
    wplus=[5,9,11,16,18]
    wminus=[6,10,12,15,17]
    reflection_index=[2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15,18,17]
    weight=[1/18,1/18,1/18,1/18,1/18,1/18,
            1/36,1/36,1/36,1/36,
            1/36,1/36,1/36,1/36,
            1/36,1/36,1/36,1/36,
            1/3]
end
"""
    update!(S::Array{T},F,V::T) where {T<:Vset}
"""
function update!(S::Array{Status1D,1},F,V::T) where {T<:Vset1D}
    @unpack uplus, uminus=V
    NX = size(S)[1]
    for x in 1:NX
        # println(x)
        ρ = sum(F[:,x])
        u = (sum(F[uplus,x])-sum(F[uminus,x]))/ρ
        S[x] = Status1D(ρ,u)
    end
end

function update!(S::Array{Status2D,2},F,V::Vset2D)
    @unpack uplus, vplus, uminus, vminus=V
    NX,NY = size(S)
    for x in 1:NX, y in 1:NY
        ρ = sum(F[:,x,y])
        u = (sum(F[uplus,x,y])-sum(F[uminus,x,y]))/ρ
        v = (sum(F[vplus,x,y])-sum(F[vminus,x,y]))/ρ
        S[x,y] = Status2D(ρ,u,v)
    end
end

function update!(S::Array{Status3D,3},F,V::Vset3D)
    @unpack uplus, vplus,uminus,vminus,wplus,wminus=V
    NX,NY,NZ = size(S)
    for x in 1:NX, y in 1:NY, z in 1:NZ
        ρ = sum(F[:,x,y,z])
        u = (sum(F[uplus,x,y,z])-sum(F[uminus,x,y,z]))/ρ
        v = (sum(F[vplus,x,y,z])-sum(F[vminus,x,y,z]))/ρ
        w = (sum(F[wplus,x,y,z])-sum(F[wminus,x,y,z]))/ρ
        S[x,y,z] = Status3D(ρ,u,v,w)
    end
end

end # module