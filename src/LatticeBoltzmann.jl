module LatticeBoltzmann

# Write your package code here.

using FromFile, Chain
using Lazy:@forward
import Base:@kwdef

export Status1D, Status2D, Status3D, get_ρ, get_u, get_v, get_w
export D1Q3, D2Q9, D3Q15, D3Q19
export update!
export equilibrium, equilibrium!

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

abstract type Collision end

@kwdef struct SRT{T}<:Collision
    τ::T = sqrt(3/16) + 0.5
    ω::T = 1/τ
    ν::T = (2τ-1)/6
end

function collision!(F,FEQ,C::SRT)
    F[:] =  (1-C.ω)*F + C.ω*FEQ
end

abstract type Vset end
abstract type Vset1D<:Vset end
abstract type Vset2D<:Vset end
abstract type Vset3D<:Vset end

@kwdef struct D1Q3<:Vset1D
    dimension = 2
    velocities_set= 3
    stream_direction = [1,-1,0]
    uplus=[1]
    uminus=[2]
    refrection_index = [2,1]
    weight=[1/6,1/6,2/3]
end

@kwdef struct D2Q9<:Vset2D 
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

@kwdef struct D3Q15<:Vset3D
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

@kwdef struct D3Q19<:Vset3D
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
function update!(S::Array{Status1D,1},F,V::Vset1D)
    (;uplus, uminus)=V
    NX = length(S)
    for x in 1:NX
        ρ = sum(F[:,x])
        u = (sum(F[uplus,x])-sum(F[uminus,x]))/ρ
        S[x] = Status1D(ρ,u)
    end
end

function update!(S::Array{Status2D,2},F,V::Vset2D)
    (;uplus, vplus, uminus, vminus)=V
    NX,NY = size(S)
    for x in 1:NX, y in 1:NY
        ρ = sum(F[:,x,y])
        u = (sum(F[uplus,x,y])-sum(F[uminus,x,y]))/ρ
        v = (sum(F[vplus,x,y])-sum(F[vminus,x,y]))/ρ
        S[x,y] = Status2D(ρ,u,v)
    end
end

function update!(S::Array{Status3D,3},F,V::Vset3D)
    (;uplus, vplus,uminus,vminus,wplus,wminus)=V
    NX,NY,NZ = size(S)
    for x in 1:NX, y in 1:NY, z in 1:NZ
        ρ = sum(F[:,x,y,z])
        u = (sum(F[uplus,x,y,z])-sum(F[uminus,x,y,z]))/ρ
        v = (sum(F[vplus,x,y,z])-sum(F[vminus,x,y,z]))/ρ
        w = (sum(F[wplus,x,y,z])-sum(F[wminus,x,y,z]))/ρ
        S[x,y,z] = Status3D(ρ,u,v,w)
    end
end

function equilibrium(S::Array{Status1D,1},V::Vset1D)
    NX = length(S)
    w = V.weight
    k = V.velocities_set
    c = V.stream_direction
    FEQ = zeros(k,NX)
    for x in 1:NX
        ρ=get_ρ(S[x])
        u=get_u(S[x])
        v=get_v(S[x])
        u2 = u*2
        for i in 1:k
            cx = c[k]
            tmp = u*cx 
            FEQ[i,x] = w[i]*ρ*(1.0 + 3.0*tmp + 4.5*tmp^2 -1.5*u2)
        end
    end
    return FEQ
end

function equilibrium(S::Array{Status2D,2},V::Vset2D)
    NX,NY = size(S)
    w = V.weight
    k = V.velocities_set
    c = V.stream_direction
    FEQ = zeros(k,NX,NY)
    for x in 1:NX, y in 1:NY
        ρ=get_ρ(S[x,y])
        u=get_u(S[x,y])
        v=get_v(S[x,y])
        u2 = u*2 + v*2
        for i in 1:k
            cx,cy = c[k]
            tmp = u*cx + v*cy
            FEQ[i,x,y] = w[i]*ρ*(1.0 + 3.0*tmp + 4.5*tmp^2 -1.5*u2)
        end
    end
    return FEQ
end
function equilibrium(S::Array{Status3D,3},V::Vset3D)
    NX,NY,NZ = size(S)
    w = V.weight
    k = V.velocities_set
    c = V.stream_direction
    FEQ = zeros(k,NX,NY,NZ)
    for x in 1:NX, y in 1:NY, z in 1:NZ
        ρ=get_ρ(S[x,y,z])
        u=get_u(S[x,y,z])
        v=get_v(S[x,y,z])
        u2 = u*2 + v*2
        for i in 1:k
            cx,cy,cz = c[k]
            tmp = u*cx + v*cy + w*cz
            FEQ[i,x,y] = w[i]*ρ*(1.0 + 3.0*tmp + 4.5*tmp^2 -u2)
        end
    end
    return FEQ
end
function equilibrium!(F,S,V::Vset)
    F[:] = equilibrium(S,V)
end


end # module