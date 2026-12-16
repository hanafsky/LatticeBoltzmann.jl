# Tests of the plotting extensions, in an environment of their own (test/plotting/Project.toml), so
# that the main test jobs do not install and precompile Makie and Plots. Run with
#
#     julia --project=test/plotting -e 'using Pkg; Pkg.develop(PackageSpec(path = pwd())); Pkg.instantiate()'
#     julia --project=test/plotting --check-bounds=yes test/plotting/runtests.jl
#
# from the root of the repository. Each file is a module of its own: Makie and Plots export
# `density` (and Makie `volume`, `Sphere` and `Box`) too.
using Test

@testset "plotting extensions" begin
    include("plots.jl")
    include("makie.jl")
end
