# # 表面張力でつながった大小の液滴
module Drop
using LatticeBoltzmann, Metal

function capture()
    N = 96
    function phase(i,j,k)
        x,y,z = (i,j,k) .- 48.5
        a = 20 - sqrt((x+12)^2+(y-2)^2+z^2)
        b = 15 - sqrt((x-21)^2+(y+3)^2+z^2)
        interface_profile(max(a,b),4)
    end
    sim = TwoPhase(D3Q19(),(N,N,N); density=(2,1), viscosity=(0.035,0.035),
                   surface_tension=0.012, width=4, mobility=0.02, T=Float32,
                   backend=MetalBackend(), phase)
    path = joinpath(mkpath(joinpath(@__DIR__, "..","output", "data")), "drop.r16")
    initial = sum(Float64,scalar(sim))
    open(path*".tmp","w") do io
        for n in 0:120
            n > 0 && step!(sim, 25)
            φ = scalar(sim)
            all(isfinite,φ) || error("nonfinite frame $n")
            write(io, Float16.(φ))
            if n%20 == 0
                mass_change = sum(Float64,φ)/initial-1
                extent = ntuple(d -> count(>(0.5),maximum(φ;dims=Tuple(setdiff(1:3,d)))),3)
                @show n mass_change extent
            end
        end
    end
    mv(path*".tmp",path;force=true)
end
capture()
end
