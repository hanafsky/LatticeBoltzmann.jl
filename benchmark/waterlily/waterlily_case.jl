# WaterLily.jl on the cylinder in a uniform stream (issue #115). Runs in the environment of this directory, which does not
# contain LatticeBoltzmann. Only the public interface is used; the settings are WaterLily's defaults.
#
#     julia --project=benchmark/waterlily -t 4 benchmark/waterlily/waterlily_case.jl      # commands on stdin, see worker.jl

using WaterLily, StaticArrays, Metal
include(joinpath(@__DIR__, "worker.jl"))

"""
    cylinder(D; Re, T = Float32, mem = Array, spot = 0)

A cylinder of diameter `D` cells, 4 D behind the inlet and at mid height of a box of 16 D x 8 D. Inflow speed 1, convective
outflow, periodic sides. WaterLily's inlet gives the normal velocity only, with a zero normal gradient of the tangential
one, so its reference is that of the parts `*-slip` of `openfoam_reference/`. The fluid starts with the inflow velocity,
plus a cross flow of `spot` in a disc of diameter D behind the cylinder, which triggers the vortex shedding.
"""
function cylinder(D::Int; Re, T = Float32, mem = Array, spot = 0)
    R, c, s, v = T(D / 2), SVector{2,T}(4D, 4D), SVector{2,T}(5.5D, 4D), T(spot)
    body = AutoBody((x, t) -> √sum(abs2, x - c) - R)
    u0 = (i, x) -> i == 1 ? one(v) : sum(abs2, x - s) < R^2 ? v : zero(v)      # no type captured, for the GPU
    return Simulation((16D, 8D), (one(T), zero(T)), D; ν = T(D / Re), body, T, mem, u0, perdir = (2,), exitBC = true)
end

function create(q)
    T, mem = q["type"] == "Float64" ? Float64 : Float32, q["device"] == "CPU" ? Array : MtlArray
    return cylinder(q["D"]; Re = q["Re"], T, mem, spot = q["Re"] > 50 ? 0.3 : 0)
end

now(sim) = Float64(sim_time(sim))
nsteps(sim) = sim.clock.it
"(C_D, C_L) of the total force on the body, pressure and viscous. `total_force` has the opposite sign."
coefficients(sim) = Tuple(Float64.(WaterLily.total_force(sim))) .* (-2) ./ sim.L
function advance!(sim, Δt)
    sim_step!(sim, sim_time(sim) + Δt; remeasure = false)
    sim.flow.p isa Array || Metal.synchronize()
    return sim
end
details(sim) = Dict("v_cycles_per_step" => sum(sim.pois.n) / sim.clock.it, "last_step" => sim.clock.Δt / sim.L)

abspath(PROGRAM_FILE) == @__FILE__() && serve()
