# # 円柱後流の撮影用データ
module Capture
using LatticeBoltzmann, Metal
const SHEDDING_REPORT = false
include(joinpath(@__DIR__, "..", "..", "scripts", "08_cylinder_vortex_shedding.jl"))

# 直径40格子。30 fps で約2秒ごとに渦放出が1周期進む。
function capture()
    backend = Metal.functional() ? MetalBackend() : CPU()
    @show backend
    s = shedding_setup(40; T=Float32, backend)
    for n in 1:12
        step!(s.sim, 5000)
        @info "warmup" n
    end
    dir = mkpath(joinpath(@__DIR__, "..", "output", "data"))
    open(joinpath(dir, "omega.f32.tmp"), "w") do io
        for frame in 1:600
            step!(s.sim, 56)
            u = velocity(s.sim)
            ω = [(u[i+1,j,2]-u[i-1,j,2]-u[i,j+1,1]+u[i,j-1,1])/2f0
                 for i in 2:880, j in 2:165]
            all(isfinite, ω) || error("非有限値 frame=$frame")
            write(io, Float32.(ω))
        end
    end
    mv(joinpath(dir,"omega.f32.tmp"), joinpath(dir,"omega.f32"); force=true)
end
capture()
end
