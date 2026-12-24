# LatticeBoltzmann.jl on the cylinder in a uniform stream (issue #115), the counterpart of `waterlily_case.jl`.
#
#     julia --project=scripts -t 4 benchmark/waterlily/lbm_case.jl      # commands on stdin, see worker.jl

include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(@__DIR__, "worker.jl"))

mutable struct Case{S,B}
    sim::S
    body::B
    U::Float64
    D::Int
    ramp::Float64       # [D/U]
    tilt::Float64
    steps::Int
end

"""
    cylinder(D; Re, U, T = Float64, backend = CPU(), ramp = 400U, tilt = 0, outflow = RegularizedOutflow())

The box of `waterlily_case.jl` in lattice units: `D` cells across the cylinder, inflow speed `U`, both velocity components
given at the inlet, fixed density at the outlet, periodic sides, interpolated bounce-back on the cylinder, `TRT`.

The inlet and the outlet reflect pressure waves, which decay slowly in this box, so the flow starts from rest and the
inflow rises smoothly over `ramp` D/U. The period of the longest wave is 4 L / c_s, 111 U in units of D/U; `400U` is 3.6 of
them. `tilt` is the largest cross flow of the inlet, relative to `U`, in a smooth pulse during the ramp; it triggers
the vortex shedding.
"""
function cylinder(D::Int; Re, U, T = Float64, backend = CPU(), ramp = 400U, tilt = 0, outflow = RegularizedOutflow())
    nx, ny = 16D + 1, 8D
    sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = U * D / Re), T, backend, outflow,
                     grid = Grid((nx, ny); origin = (-0.5, 0.0)), shape = Sphere((4.0D, 4.0D), D / 2),
                     velocity_bc = (i, j) -> i == 1 ? (U, 0.0) : nothing, density_bc = (i, j) -> i == nx ? 1.0 : nothing)
    return Case(sim, issolid(sim), Float64(U), D, Float64(ramp), Float64(tilt), 0)
end

function create(q)
    T, backend = q["type"] == "Float64" ? Float64 : Float32, q["device"] == "CPU" ? CPU() : metal_backend()
    outflow = get(q, "outflow", "") == "absorbing" ? AbsorbingOutflow() : RegularizedOutflow()
    return cylinder(q["D"]; Re = q["Re"], U = q["U"], T, backend, ramp = get(q, "ramp", 400q["U"]), tilt = q["Re"] > 50 ? 0.2 : 0, outflow)
end

now(c::Case) = c.steps * c.U / c.D
nsteps(c::Case) = c.steps
"(C_D, C_L) of the force on the cylinder (momentum exchange)."
coefficients(c::Case) = Tuple(Float64.(wall_force(c.sim, c.body))) .* 2 ./ (c.U^2 * c.D)

function advance!(c::Case, Δt)
    left = max(1, round(Int, Δt * c.D / c.U))
    while left > 0
        n = left
        if c.steps * c.U / c.D <= c.ramp                # new inflow every 0.01 D/U, one last time after the ramp
            n = min(left, max(1, round(Int, 0.01c.D / c.U)))
            x = min(1.0, (c.steps + n) * c.U / c.D / c.ramp)
            a, b = c.U * (1 - cospi(x)) / 2, c.U * c.tilt * sinpi(x)^2
            set_velocity_bc!(c.sim, (i, j) -> i == 1 ? (a, b) : nothing)
        end
        step!(c.sim, n)
        c.steps += n
        left -= n
    end
    return c
end
details(c::Case) = Dict("nodes" => length(c.body))

abspath(PROGRAM_FILE) == @__FILE__() && serve()
