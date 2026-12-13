# # Double pipe — 設計と速度の履歴
module TopologyFilm
const TOPOLOGY_NO_AUTORUN = true
include(joinpath(@__DIR__, "..", "..", "scripts", "20_topology_optimization.jl"))

function capture()
    p = double_pipe(90,60; q=0.01)
    volume = 1/3
    γ = fill(volume,size(p.sim))
    dir = mkpath(joinpath(@__DIR__, "..","output", "data"))
    open(joinpath(dir,"pipe.f32.tmp"),"w") do io
        # 更新直前の設計を保存して、対応する順方向の速度場と組にする。
        function save(x)
            u = velocity(p.sim)[p.interior...,:]
            all(isfinite,u) && all(isfinite,x) || error("nonfinite field")
            write(io,Float32.(x),Float32.(u))
        end
        density_frame() = physical_density(p.design,γ)[p.interior...]
        x = density_frame()
        function callback(k,s)
            save(x)
            k%10 == 0 && @show k s.value
            k == 25 && (p.design.q = 0.1)
            k in (30,45,60) && (p.design.β *= 2)
            x = density_frame()
            false
        end
        history = topology_optimize!(γ,p.sim,p.objective,p.design; volume,iterations=80,
            opt=MMA(length(γ); move=0.2),steady=(;tol=1e-7,maxsteps=2000),
            adjoint=(;tol=1e-5,maxiter=1000),callback)
        final = chain_objective(p,γ;tol=1e-10)
        save(x)
        @show final volume_fraction(p.design,γ) count(history.converged) fluid_components(x)
        ascii_map(stdout,x)
    end
    mv(joinpath(dir,"pipe.f32.tmp"),joinpath(dir,"pipe.f32");force=true)
end
capture()
end
