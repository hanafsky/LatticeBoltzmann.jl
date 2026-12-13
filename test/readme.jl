# Run the code examples of README.md, so that they cannot drift from the API.
#
# - Every ```julia block that loads no package other than LatticeBoltzmann runs, in order, in one
#   fresh module (later blocks may use names from earlier ones), inside a temporary directory.
#   Blocks that load other packages (Pkg, Metal, CUDA, MPI, Enzyme) are skipped; they are checked
#   by hand.
# - The results of the Quick start, the cylinder and the adjoint examples are checked.
# - README.ja.md must contain the same code blocks, so that the two versions stay in step.
module ReadmeTest

using LatticeBoltzmann, Test

const README_DIR = normpath(joinpath(@__DIR__, ".."))

function readme_code_blocks(path)
    blocks = String[]
    current = nothing
    for line in readlines(path)
        if current === nothing
            line == "```julia" && (current = String[])
        elseif line == "```"
            push!(blocks, join(current, "\n"))
            current = nothing
        else
            push!(current, line)
        end
    end
    current === nothing || error("$path: unclosed code block")
    return blocks
end

# Top-level packages loaded by the `using` / `import` statements of a block.
function loaded_packages(code)
    pkgs = Symbol[]
    visit(x) = nothing
    function visit(ex::Expr)
        if ex.head in (:using, :import)
            for arg in ex.args
                path = arg.head === :(:) ? arg.args[1] : arg   # `using A: f, g`
                push!(pkgs, path.args[1])
            end
        else
            foreach(visit, ex.args)
        end
    end
    visit(Meta.parseall(code))
    return pkgs
end

runnable(code) = all(==(:LatticeBoltzmann), loaded_packages(code))

@testset "README examples" begin
    blocks = readme_code_blocks(joinpath(README_DIR, "README.md"))
    @test loaded_packages("using LatticeBoltzmann: Simulation, step!\nimport Pkg, MPI") ==
          [:LatticeBoltzmann, :Pkg, :MPI]
    run = filter(runnable, blocks)
    ## Guard against examples being skipped silently
    @test occursin("Poiseuille", read(joinpath(README_DIR, "README.md"), String))
    @test any(b -> occursin("shape = Sphere", b), run)
    @test any(b -> occursin("adjoint_gradient", b), run)
    @test any(b -> occursin("install_skills", b), run)
    @test !any(b -> occursin("MetalBackend", b) || occursin("MPI.Init", b), run)

    @testset "README.ja.md has the same code" begin
        @test readme_code_blocks(joinpath(README_DIR, "README.ja.md")) == blocks
    end

    sandbox = Module(:ReadmeExamples)
    results = Dict{Int,Any}()
    mktempdir() do dir
        cd(dir) do
            for (k, code) in enumerate(blocks)
                runnable(code) || continue
                @testset "block $k" begin
                    ## Hide the @info lines of install_skills; warnings still show
                    logger = Base.CoreLogging.SimpleLogger(stderr, Base.CoreLogging.Warn)
                    @test (results[k] = Base.CoreLogging.with_logger(logger) do
                        Base.include_string(sandbox, code, "README.md block $k")
                    end; true)
                end
            end
            @test isfile("cylinder.vti")
        end
    end

    ## Quick start (the first block that runs): the last line compares with the analytical solution
    quick = results[findfirst(runnable, blocks)]
    @test quick.simulated ≈ quick.analytical rtol = 1e-3
    ## Cylinder: drag coefficient on the coarse grid
    @test 5.4 < Core.eval(sandbox, :C_D) < 6.0
    ## Adjoint: the last line is the smallest relative error of the gradient check
    adjoint = findfirst(b -> occursin("adjoint_gradient", b), blocks)
    @test results[adjoint] < 1e-6
end

end # module
