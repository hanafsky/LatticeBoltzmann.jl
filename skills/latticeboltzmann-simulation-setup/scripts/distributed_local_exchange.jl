# # How to check a distributed run (no MPI, `LocalExchange`)
#
# Passing `comm = LocalExchange()` and `halo = :all` to `DistributedSimulation` keeps the whole domain as one
# block and replaces the periodic wrap-around with a halo exchange (an exchange with itself). This goes through
# pack / unpack, edges and corners, solid nodes, and the even/odd handling of `EsotericPull`, so you can check
# the domain decomposition machinery without MPI.
# For real MPI runs, see references/distributed.md.
#
# Flow driven by a body force, with a cylinder (solid nodes) and top and bottom walls. Compared bit for bit with
# a single-domain `Simulation`.

using LatticeBoltzmann

nx, ny = 24, 12
solid(i, j) = (i - 7)^2 + (j - 6)^2 <= 5 || j == 1 || j == ny

results = map((TwoGrid(), EsotericPull())) do streaming
    kw = (; collision = TRT(ν = 0.05), T = Float64, streaming, solid, force = (1e-5, 0))
    ref = Simulation(D2Q9(), (nx, ny); kw...)
    dsim = DistributedSimulation(D2Q9(), (nx, ny); comm = LocalExchange(), halo = :all, kw...)
    step!(ref, 50)
    step!(dsim, 50)
    ## `isequal` also distinguishes 0.0 and -0.0 (match bit for bit)
    same = isequal(gather(velocity, dsim), velocity(ref)) && isequal(gather(density, dsim), density(ref))
    same || error("$(nameof(typeof(streaming))) does not match the single-domain run")
    nameof(typeof(streaming)) => same
end

# Checks: both streaming schemes matched the single-domain run.
results
