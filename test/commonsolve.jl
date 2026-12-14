# `step!` is `CommonSolve.step!` (#156). A package that exports `CommonSolve.step!` (SciMLBase, and so
# DifferentialEquations.jl) can be loaded together with LatticeBoltzmann without making `step!` ambiguous.
# DifferentialEquations is not a test dependency; importing `step!` from CommonSolve stands in for it.
module CommonSolveTest

using CommonSolve: CommonSolve, step!
using LatticeBoltzmann
using Test

@testset "step! extends CommonSolve.step!" begin
    @test CommonSolve.step! === LatticeBoltzmann.step!
    @test step! === LatticeBoltzmann.step!
    @test parentmodule(step!) === CommonSolve
    @test Base.isexported(LatticeBoltzmann, :step!)

    ## `step!` resolves to the one function in a module that loads both
    sim = Simulation(D2Q9(), (8, 6); collision = BGK(ν = 0.1))
    step!(sim, 3)
    @test sim.nsteps == 3
    step!(sim)
    @test sim.nsteps == 4

    ## the qualified call and the imported call advance the flow in the same way (the numerical results
    ## themselves are checked by the other test files)
    plates() = Simulation(D2Q9(), (8, 6); collision = BGK(ν = 0.1), force = (1e-5, 0.0),
                          solid = (i, j) -> j == 1 || j == 6)
    a, b = plates(), plates()
    step!(a, 20)
    LatticeBoltzmann.step!(b, 20)
    @test velocity(a) == velocity(b)

    ## the other fields are methods of the same function
    for T in (ScalarField, PhaseField, TwoPhase, DistributedSimulation, NernstPlanckPoisson)
        @test hasmethod(step!, Tuple{T,Int})
    end
end

## SciMLBase re-exports `CommonSolve.step!`. A module that does the same stands in for it: a user module
## that loads it and LatticeBoltzmann sees one `step!`, not two conflicting exports.
module ExportsCommonSolveStep
using CommonSolve: step!
export step!
end
module BothLoaded
using ..ExportsCommonSolveStep
using LatticeBoltzmann
end
@testset "another package exporting CommonSolve.step!" begin
    @test isdefined(BothLoaded, :step!)
    @test BothLoaded.step! === LatticeBoltzmann.step!
    sim = Simulation(D2Q9(), (6, 6); collision = BGK(ν = 0.1))
    Core.eval(BothLoaded, :(step!($sim, 2)))
    @test sim.nsteps == 2
end

end # module CommonSolveTest
