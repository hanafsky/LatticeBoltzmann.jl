# Run the code examples of README.md, so that they cannot drift from the API.
#
# - Every ```julia block that loads no package other than LatticeBoltzmann runs, in order, in one
#   fresh module (later blocks may use names from earlier ones), inside a temporary directory.
#   Blocks that load Pkg, Metal, CUDA, MPI or Enzyme are skipped (they are checked by hand).
# - The Quick start (the first block that runs) is checked against the analytical solution.
# - README.ja.md must contain the same code blocks, so that the two versions stay in step.
using LatticeBoltzmann, Test

const README_DIR = normpath(joinpath(@__DIR__, ".."))

function julia_blocks(path)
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

# Packages loaded by `using` / `import` lines of a block.
function loaded_packages(code)
    pkgs = String[]
    for line in split(code, '\n')
        m = match(r"^\s*(?:using|import)\s+(.*)$", line)
        m === nothing && continue
        for item in split(replace(m[1], r"#.*$" => ""), ',')
            name = strip(first(split(strip(item), ':')))
            isempty(name) || push!(pkgs, name)
        end
    end
    return pkgs
end

runnable(code) = all(==("LatticeBoltzmann"), loaded_packages(code))

@testset "README examples" begin
    blocks = julia_blocks(joinpath(README_DIR, "README.md"))
    @test !isempty(blocks)
    @test runnable(blocks[3])   # Quick start (after the two installation blocks)
    @test !runnable(blocks[1])

    @testset "README.ja.md has the same code" begin
        @test julia_blocks(joinpath(README_DIR, "README.ja.md")) == blocks
    end

    sandbox = Module(:ReadmeExamples)
    Core.eval(sandbox, :(include(x) = Base.include($sandbox, x)))
    mktempdir() do dir
        cd(dir) do
            first_run = true
            for (k, code) in enumerate(blocks)
                runnable(code) || continue
                @testset "block $k" begin
                    ## Hide the @info lines of install_skills; warnings still show
                    logger = Base.CoreLogging.SimpleLogger(stderr, Base.CoreLogging.Warn)
                    @test (Base.CoreLogging.with_logger(logger) do
                        Base.include_string(sandbox, code, "README.md block $k")
                    end; true)
                end
                if first_run
                    ## Quick start: centreline velocity of the Poiseuille flow
                    sim_u, H = Core.eval(sandbox, :(maximum(u[:, :, 1]), ny - 2))
                    @test sim_u ≈ 1e-5 * H^2 / (8 * 0.1) rtol = 1e-3
                    first_run = false
                end
            end
            @test isfile("cylinder.vti")
            C_D = Core.eval(sandbox, :C_D)
            @test 5.4 < C_D < 6.0
        end
    end
end
