# # Taylor–Green 渦の無次元 Q と鉛直渦度
module TGV
using LatticeBoltzmann, Metal
const CUMULANT_REPORT = false
include(joinpath(@__DIR__, "..", "..", "scripts", "15_cumulant_collision.jl"))

# 周期境界の中心差分で A = (L/U)∇u を求め、Q = -tr(A²)/2 を保存する。
function volume!(v,u,N,U)
    scale = Float32(N/(4π*U))
    Threads.@threads for k in 1:N
        for j in 1:N, i in 1:N
            @inbounds begin
                a,b,c,d,e,f,g,h,l = ntuple(9) do n
                    m = (n-1)÷3+1
                    r = (n-1)%3
                    scale * (r == 0 ? u[mod1(i+1,N),j,k,m]-u[mod1(i-1,N),j,k,m] :
                             r == 1 ? u[i,mod1(j+1,N),k,m]-u[i,mod1(j-1,N),k,m] :
                                      u[i,j,mod1(k+1,N),m]-u[i,j,mod1(k-1,N),m])
                end
                v[1,i,j,k] = -(a*a+e*e+l*l)/2f0-b*d-c*g-f*h
                v[2,i,j,k] = d-b
            end
        end
    end
end

function capture()
    N, U = 96, 0.05
    ν = U*N/(2π*1600)
    sim = tgv3d(N; U, T=Float32, backend=MetalBackend(), collision=Smagorinsky(BGK(;ν)))
    v = Array{Float16}(undef,2,N,N,N)
    path = joinpath(mkpath(joinpath(@__DIR__, "..","output", "data")), "tgv.rg16")
    open(path*".tmp","w") do io
        for n in 0:120
            n > 0 && step!(sim, 24)
            volume!(v,velocity(sim),N,U)
            all(isfinite,v) || error("nonfinite frame $n")
            write(io,v)
            n%20 == 0 && @show n extrema(v[1,:,:,:])
        end
    end
    mv(path*".tmp",path;force=true)
end
capture()
end
