# Tests of the bundled agent skills (skills/latticeboltzmann-*) and install_skills.
#
# Fail when what the skills say drifts away from the API:
# - the frontmatter format and compat
# - running scripts/*.jl (each skill example works with the current API and passes its checks)
# - code blocks in SKILL.md and references/ are valid syntax, and the functions they call, and the
#   keyword arguments they pass to LatticeBoltzmann functions, exist
# - identifiers in backquotes exist
# - every "No" in the combination-constraints table really raises an ArgumentError
using LatticeBoltzmann, Test
using LatticeBoltzmann: _install_skills, _bundled_skills, bundled_skills

const SKILLS_DIR = normpath(joinpath(@__DIR__, "..", "skills"))
const SKILL_NAMES = bundled_skills()

# ---- frontmatter ----

# Read the leading part enclosed in `---`. Values are written on one line by convention, so only handle
# `key: value` and the indented `key: value` under `metadata:`.
function frontmatter(path)
    lines = readlines(path)
    isempty(lines) || lines[1] == "---" || error("$path: does not start with ---")
    stop = findnext(==("---"), lines, 2)
    stop === nothing && error("$path: frontmatter is not closed")
    top, meta = Dict{String,String}(), Dict{String,String}()
    for line in lines[2:stop-1]
        isempty(strip(line)) && continue
        m = match(r"^(\s*)([A-Za-z0-9_-]+):\s*(.*)$", line)
        m === nothing && error("$path: unreadable line: $line")
        value = strip(m[3])
        value = length(value) >= 2 && value[1] == value[end] == '"' ? value[2:end-1] : value
        (isempty(m[1]) ? top : meta)[m[2]] = value
    end
    return top, meta
end

# Whether "LatticeBoltzmann 0.1" agrees with the current version (as in Pkg compat: 0.x is matched up to minor)
function compat_ok(spec, v::VersionNumber)
    m = match(r"^LatticeBoltzmann\s+(\d+)(?:\.(\d+))?(?:\.(\d+))?$", spec)
    m === nothing && return false
    major = parse(Int, m[1])
    minor = m[2] === nothing ? nothing : parse(Int, m[2])
    v.major == major || return false
    return major > 0 || minor === nothing || v.minor == minor
end

# ---- code blocks and identifiers ----

# Extract the ```julia code blocks from Markdown, and the inline code from the rest
function julia_blocks(text)
    return [m[1] for m in eachmatch(r"```julia\n(.*?)```"s, text)]
end
function inline_codes(text)
    prose = replace(text, r"```.*?```"s => "")
    return [m[1] for m in eachmatch(r"`([^`\n]+)`", prose)]
end

# Collect the names (symbols) of the functions called in an expression, and the keyword arguments passed
# to LatticeBoltzmann functions
function walk!(calls, kws, defined, ex)
    ex isa Expr || return
    if ex.head === :call && ex.args[1] isa Symbol
        f = ex.args[1]
        push!(calls, f)
        for a in ex.args[2:end]
            if a isa Expr && a.head === :kw && a.args[1] isa Symbol
                push!(kws, (f, a.args[1]))
            elseif a isa Expr && a.head === :parameters
                for p in a.args
                    if p isa Symbol
                        push!(kws, (f, p))
                    elseif p isa Expr && p.head === :kw && p.args[1] isa Symbol
                        push!(kws, (f, p.args[1]))
                    end
                end
            end
        end
    end
    ## the left-hand side of an assignment or function definition, and a for variable, are names defined there
    if ex.head in (:(=), :function) && !isempty(ex.args)
        lhs = ex.args[1]
        lhs isa Symbol && push!(defined, lhs)
        lhs isa Expr && lhs.head === :call && lhs.args[1] isa Symbol && push!(defined, lhs.args[1])
        lhs isa Expr && lhs.head === :tuple && foreach(x -> x isa Symbol && push!(defined, x), lhs.args)
    end
    for a in ex.args
        walk!(calls, kws, defined, a)
    end
end

# Whether a syntax-error marker appears anywhere in the expression
has_parse_error(ex) = ex isa Expr && (ex.head in (:error, :incomplete) || any(has_parse_error, ex.args))

# Names of the keyword arguments accepted by the methods of function `f`. Methods with only `kwargs...`
# are not counted
function accepted_keywords(f)
    names = Set{Symbol}()
    for m in methods(f)
        for k in Base.kwarg_decl(m)
            endswith(string(k), "...") || push!(names, k)
        end
    end
    return names
end

# Names that appear in the skill texts but are not from LatticeBoltzmann (other packages, symbols, variables)
const KNOWN_NAMES = Set(Symbol.([
    "MetalBackend", "CUDABackend", "Metal", "CUDA", "Enzyme", "MPI", "Revise", "Pkg", "JSON",
    "Makie", "CairoMakie", "GLMakie", "Observable", "save", "heatmap", "contour", "contourf", "mesh",
    "T", "D", "Q", "N", "H", "L", "U", "F", "I", "Re", "Pe", "Ma", "Sc", "W", "M", "C", "C_D", "Fx", "Fy",
    "Λ", "ν", "τ", "κ", "φ", "ρ", "ū", "ω", "ωb", "ωh", "Π",
]))
# Functions declared in LatticeBoltzmann whose methods all come from a package extension (the plotting
# functions of the Makie extension): their keyword arguments cannot be checked here
extension_function(f) = all(m -> m.module !== LatticeBoltzmann, methods(f))
resolvable(s::Symbol) = isdefined(LatticeBoltzmann, s) || isdefined(Base, s) || isdefined(Core, s) ||
                        s in KNOWN_NAMES ||
                        # broadcast operators such as `.-` and `./`
                        (startswith(String(s), ".") && isdefined(Base, Symbol(String(s)[2:end])))

# The files that hold the text (SKILL.md and references/*.md)
skill_docs(name) = [joinpath(SKILLS_DIR, name, "SKILL.md");
                    let r = joinpath(SKILLS_DIR, name, "references")
                        isdir(r) ? [joinpath(r, f) for f in readdir(r) if endswith(f, ".md")] : String[]
                    end]

@testset "skills" begin
    @testset "list of bundled skills" begin
        @test sort(SKILL_NAMES) == ["latticeboltzmann-quickstart", "latticeboltzmann-simulation-setup",
                                    "latticeboltzmann-troubleshooting"]
        ## every folder starting with latticeboltzmann- has a SKILL.md (none is left out of the list)
        for name in readdir(SKILLS_DIR)
            startswith(name, "latticeboltzmann-") && @test isfile(joinpath(SKILLS_DIR, name, "SKILL.md"))
        end
    end

    @testset "frontmatter: $name" for name in SKILL_NAMES
        top, meta = frontmatter(joinpath(SKILLS_DIR, name, "SKILL.md"))
        @test get(top, "name", "") == name
        @test occursin(r"^[a-z0-9]+(-[a-z0-9]+)*$", name) && length(name) <= 64
        description = get(top, "description", "")
        @test !isempty(description) && length(description) <= 1024
        ## contains words that tell when to load the skill
        @test occursin("LatticeBoltzmann.jl", description)
        @test compat_ok(get(meta, "compat", ""), pkgversion(LatticeBoltzmann))
        ## keep the SKILL.md body short (details go in references/)
        @test countlines(joinpath(SKILLS_DIR, name, "SKILL.md")) <= 200
    end

    @testset "compat check" begin
        @test compat_ok("LatticeBoltzmann 0.1", v"0.1.3")
        @test !compat_ok("LatticeBoltzmann 0.1", v"0.2.0")
        @test compat_ok("LatticeBoltzmann 1", v"1.4.0")
        @test !compat_ok("LatticeBoltzmann 1", v"2.0.0")
        @test !compat_ok("Foo 0.1", v"0.1.0")
    end

    @testset "paths referenced in the text: $name" for name in SKILL_NAMES
        for path in skill_docs(name)
            text = read(path, String)
            ## links to references/… and scripts/… exist
            ## files of another skill are written `latticeboltzmann-…/scripts/…`. Those without the prefix are
            ## inside the same skill, or paths from the repository root (scripts/09_… and so on)
            for m in eachmatch(r"((?:latticeboltzmann-[a-z-]+/)?(?:references|scripts)/[A-Za-z0-9_.-]+\.(?:md|jl))", text)
                p = m[1]
                ok = startswith(p, "latticeboltzmann-") ? isfile(joinpath(SKILLS_DIR, p)) :
                     isfile(joinpath(SKILLS_DIR, name, p)) || isfile(joinpath(@__DIR__, "..", p))
                ok || @info "referenced file not found" p path
                @test ok
            end
            ## repository records (including the number-only form such as notebooks/16), benchmark/, docs/,
            ## python/ (also in subdirectories, such as python/examples/…)
            for m in eachmatch(r"\b((?:notebooks|benchmark|docs|python)/[A-Za-z0-9_./-]*[A-Za-z0-9_])", text)
                p = m[1]
                dir, base = dirname(p), basename(p)
                full = joinpath(@__DIR__, "..", dir)
                ok = isfile(joinpath(full, base)) ||
                     (occursin(r"^\d+$", base) && any(f -> startswith(f, base * "_"), readdir(full)))
                ok || @info "referenced repository file not found" p path
                @test ok
            end
        end
    end

    @testset "code blocks: $(basename(dirname(path)))/$(basename(path))" for path in
            reduce(vcat, skill_docs.(SKILL_NAMES))
        text = read(path, String)
        calls, kws, defined = Set{Symbol}(), Set{Tuple{Symbol,Symbol}}(), Set{Symbol}()
        for block in julia_blocks(text)
            ex = Meta.parseall(block)
            ## no syntax errors
            @test !has_parse_error(ex)
            walk!(calls, kws, defined, ex)
        end
        ## the called functions are in LatticeBoltzmann or Base, or defined in the same file
        unknown = filter(f -> !(resolvable(f) || f in defined), calls)
        @test isempty(unknown)
        ## keyword arguments passed to LatticeBoltzmann functions are accepted by that function
        for (f, k) in kws
            isdefined(LatticeBoltzmann, f) && parentmodule(getfield(LatticeBoltzmann, f)) === LatticeBoltzmann ||
                continue
            extension_function(getfield(LatticeBoltzmann, f)) && continue
            ok = k in accepted_keywords(getfield(LatticeBoltzmann, f))
            ok || @info "keyword argument not accepted" f k path
            @test ok
        end
    end

    @testset "keyword arguments of inline calls: $name" for name in SKILL_NAMES
        for path in skill_docs(name)
            for code in inline_codes(read(path, String))
                occursin(r"^[A-Za-z_][A-Za-z0-9_!]*\(.*\)$", code) || continue
                ## the … in `TRT(ν = …, Λ = 3/16)` stands for an omitted value
                ex = Meta.parse(replace(code, "…" => "1"); raise = false)
                calls, kws, defined = Set{Symbol}(), Set{Tuple{Symbol,Symbol}}(), Set{Symbol}()
                walk!(calls, kws, defined, ex)
                for (f, k) in kws
                    isdefined(LatticeBoltzmann, f) && parentmodule(getfield(LatticeBoltzmann, f)) === LatticeBoltzmann ||
                        continue
                    extension_function(getfield(LatticeBoltzmann, f)) && continue
                    ok = k in accepted_keywords(getfield(LatticeBoltzmann, f))
                    ok || @info "keyword argument not accepted" code path
                    @test ok
                end
            end
        end
    end

    @testset "the Simulation table in quickstart" begin
        ## the keywords in the first column are accepted by Simulation
        text = read(joinpath(SKILLS_DIR, "latticeboltzmann-quickstart", "SKILL.md"), String)
        accepted = accepted_keywords(Simulation)
        n = 0
        for m in eachmatch(r"^\| ((?:`[a-z_]+`(?:, )?)+) \|"m, text)
            for k in eachmatch(r"`([a-z_]+)`", m[1])
                n += 1
                @test Symbol(k[1]) in accepted
            end
        end
        @test n >= 10
    end

    @testset "inline identifiers: $name" for name in SKILL_NAMES
        for path in skill_docs(name)
            for code in inline_codes(read(path, String))
                ## things like `Simulation`, `step!(sim)` or `TRT(ν = …)` that start with an identifier and are
                ## a call or a bare identifier. Treated as an API name if uppercase, ending in `!`, or a call
                m = match(r"^([A-Za-z_][A-Za-z0-9_]*!?)(\(.*\))?$", code)
                m === nothing && continue
                id = m[1]
                (isuppercase(id[1]) || endswith(id, "!") || m[2] !== nothing) || continue
                ok = resolvable(Symbol(id))
                ok || @info "undefined identifier" id path
                @test ok
            end
        end
    end

    @testset "scripts: $name/$(basename(script))" for name in SKILL_NAMES,
            script in let d = joinpath(SKILLS_DIR, name, "scripts")
                isdir(d) ? [joinpath(d, f) for f in readdir(d) if endswith(f, ".jl")] : String[]
            end
        ## run in a separate module so as not to pollute the test namespace. A failed check throws an error
        m = Module(gensym(:skill_script))
        @test (redirect_stdout(devnull) do
            Base.include(m, script)
        end; true)
    end

    @testset "combination constraints (simulation-setup table)" begin
        wall(i, j) = j == 1 || j == 8
        inflow(i, j) = i == 1 && !wall(i, j) ? (0.01, 0.0) : nothing
        outflow(i, j) = i == 16 && !wall(i, j) ? 1.0 : nothing
        open = (; solid = wall, velocity_bc = inflow, density_bc = outflow)
        circle = Sphere((8.0, 4.5), 1.5)
        tri = (LatticeBoltzmann.SVector(0.0, 0, 0), LatticeBoltzmann.SVector(1.0, 0, 0),
               LatticeBoltzmann.SVector(0.0, 1, 0))
        moving_wall = (i, j) -> j == 8 ? (0.01, 0) : nothing
        flow(; kw...) = Simulation(D2Q9(), (16, 8); collision = TRT(ν = 0.1), kw...)
        adjoint_sim(; collision = TRT(ν = 0.1), kw...) = Simulation(D2Q9(), (16, 8); collision, T = Float64, kw...)

        ## One check per "No" row of the table. The key is a substring of the row. A new row matches no
        ## key and fails, so add a check here too. The messages are matched as well, so that a different
        ## ArgumentError from a mistake in the setup does not pass
        prohibited = Pair{String,Function}[
            "`RefinedSimulation` +" => function ()
                refined(; collision = RecursiveRegularized(ν = 0.1), refine = ((8:16, 8:16),), kw...) =
                    RefinedSimulation(D2Q9(), (24, 24); collision, refine, kw...)
                @test refined() isa RefinedSimulation
                @test_throws r"requires collision = RecursiveRegularized" refined(collision = TRT(ν = 0.1))
                @test_throws r"too close to a wall" refined(solid = (i, j) -> i == 6)
                @test_throws r"uniform force" refined(force = (i, j) -> (0.0, 0.0))
                for kw in ((; sponge = sponge_layer(24, 4, 3)), (; brinkman = (i, j) -> 0.0), (; wall_velocity = moving_wall), (; openings = ()),
                           (; streaming = EsotericPull()), (; storage = FP16C))
                    @test_throws r"does not support the keyword" refined(; kw...)
                end
            end,
            "+ uniform (tuple) nonzero `force`" => function ()
                @test_throws r"cannot be combined with a body force" flow(; open..., force = (1e-5, 0))
                ## a per-node force works, with every outflow treatment (a "Yes" row)
                for o in (RegularizedOutflow(), AveragedOutflow(), ExtrapolatedOutflow(), AbsorbingOutflow())
                    sim = flow(; open..., force = (i, j) -> (1e-5, 0.0), outflow = o)
                    @test all(isfinite, velocity(step!(sim, 3)))
                end
            end,
            "`set_force!` with an array or function" => function ()
                @test_throws r"uniform force" set_force!(flow(; solid = wall), zeros(16, 8, 2))
                @test_throws r"uniform force" set_force!(flow(; solid = wall), (i, j) -> (0.0, 0.0))
                ## a tuple is accepted
                @test set_force!(flow(; solid = wall), (1e-6, 0.0)) isa Simulation
            end,
            "adjoint right after `set_force!`" => function ()
                sim = set_force!(adjoint_sim(; solid = wall), (1e-6, 0.0))
                @test_throws r"set_force!" adjoint_gradient(sim, KineticEnergy(), 1)
                @test isfinite(adjoint_gradient(step!(sim), KineticEnergy(), 1).value)
            end,
            "Adding or removing open-boundary nodes after construction" => function ()
                sim = flow(; open...)
                @test_throws r"not a velocity-boundary node" set_velocity_bc!(sim,
                    (i, j) -> i <= 2 && !wall(i, j) ? (0.01, 0.0) : nothing)
                @test_throws r"returned nothing at the density-boundary node" set_density_bc!(sim,
                    (i, j) -> i == 16 && j > 2 && !wall(i, j) ? 1.0 : nothing)
                ## new values on the same nodes, and a scale, are accepted
                @test set_velocity_bc!(sim, (i, j) -> i == 1 && !wall(i, j) ? (0.02, 0.0) : nothing) isa Simulation
                @test set_density_bc!(sim; scale = 0.5) isa Simulation
            end,
            "moving wall that touches an open boundary" => function ()
                @test_throws r"touches a moving wall" flow(; open..., wall_velocity = (i, j) -> (0.01, 0.0))
                @test_throws r"touches a moving wall" set_wall_velocity!(flow(; open...), (i, j) -> (0.01, 0.0))
            end,
            "Both `velocity_bc` and `density_bc`" => function ()
                @test_throws r"both velocity_bc and density_bc" flow(; solid = wall, velocity_bc = inflow,
                                                density_bc = (i, j) -> i == 1 ? 1.0 : nothing)
            end,
            "Interpolated bounce-back + moving walls" => function ()
                @test_throws r"cannot be combined with moving walls" flow(; shape = circle, solid = wall, wall_velocity = moving_wall)
                @test_throws r"cannot be moved" set_wall_velocity!(flow(; shape = circle), (i, j) -> (0.01, 0.0))
                ## with interpolated = false the walls are halfway walls and the constraint does not apply
                @test flow(; shape = circle, interpolated = false, solid = wall,
                           wall_velocity = moving_wall) isa Simulation
            end,
            "Interpolated bounce-back + `EsotericPull()`" => function ()
                @test_throws r"interpolated bounce-back \(shape\) is only available with streaming = TwoGrid\(\)" flow(; shape = circle, streaming = EsotericPull())
                @test flow(; shape = circle, interpolated = false, streaming = EsotericPull()) isa Simulation
            end,
            "`wall_interpolation = CentralInterpolation()`" => function ()
                central = (; shape = circle, wall_interpolation = CentralInterpolation())
                @test flow(; central...) isa Simulation
                @test_throws r"requires interpolated bounce-back" flow(; central..., interpolated = false)
                @test_throws r"only available with the default wall_interpolation" flow(; central...,
                    openings = (p -> true) => VelocityOpening((0.01, 0.0)))
                @test_throws r"adjoint does not support wall_interpolation" adjoint_gradient(adjoint_sim(; central...), KineticEnergy(), 1)
                @test_throws r"does not support the arguments wall_interpolation" DistributedSimulation(D2Q9(), (16, 8);
                    comm = LocalExchange(), collision = TRT(ν = 0.1), central...)
            end,
            "`outflow = AveragedOutflow()`" => function ()
                for outflow in (AveragedOutflow(), ExtrapolatedOutflow(), AbsorbingOutflow())
                    @test_throws r"only available with streaming = TwoGrid\(\)" flow(; open..., outflow, streaming = EsotericPull())
                    @test_throws r"adjoint does not support outflow" adjoint_gradient(adjoint_sim(; open..., outflow),
                                                                                    KineticEnergy(), 1)
                    @test_throws r"does not support the arguments outflow" DistributedSimulation(D2Q9(), (16, 8);
                        comm = LocalExchange(), collision = TRT(ν = 0.1), open..., outflow)
                end
                @test flow(; open..., outflow = RegularizedOutflow(), streaming = EsotericPull()) isa Simulation
            end,
            "without `shape`" => function ()
                @test_throws r"requires shape" flow(; interpolated = true)
                @test_throws r"grid must be given together with shape" flow(; grid = Grid((16, 8)))
            end,
            "on a 2D lattice" => function ()
                @test_throws r"only be used with a 3D lattice" flow(; shape = TriangleMesh([tri]))
            end,
            "+ `D3Q19()`" => function ()
                for op in (CentralMoment(ν = 0.1), Cumulant(ν = 0.1))
                    @test_throws r"only available on D2Q9 and D3Q27" Simulation(D3Q19(), (4, 4, 4); collision = op)
                    @test Simulation(D3Q27(), (4, 4, 4); collision = op) isa Simulation
                end
            end,
            "`Simulation` on `D2Q5()`" => function ()
                @test_throws r"cannot be used for the flow" Simulation(D2Q5(), (8, 8); collision = BGK(ν = 0.1))
                @test_throws r"cannot be used for the flow" Simulation(D3Q7(), (4, 4, 4); collision = BGK(ν = 0.1))
            end,
            "Nesting turbulence models" => function ()
                @test_throws r"cannot be nested" Smagorinsky(WALE(TRT(ν = 0.1)))
                @test_throws r"cannot be nested" WALE(Smagorinsky(TRT(ν = 0.1)))
            end,
            "`wall_force` +" => function ()
                body = (i, j) -> wall(i, j)
                @test_throws r"wall_force is only available with streaming = TwoGrid\(\)" wall_force(flow(; solid = wall, streaming = EsotericPull()), body)
                @test_throws r"walls are stationary" wall_force(flow(; solid = wall, wall_velocity = moving_wall), body)
            end,
            "16-bit `storage` (`Float16`" => function ()
                for S in (Float16, FP16S, FP16C)
                    @test_throws r"requires T = Float32" flow(; solid = wall, storage = S, T = Float64)
                    sim = flow(; solid = wall, storage = S)
                    @test storage_format(sim) === S
                    @test_throws r"adjoint is not available with 16-bit storage" adjoint_gradient(sim, KineticEnergy(), 1)
                    @test_throws r"steady_state! is not available with 16-bit storage" steady_state!(sim; maxsteps = 10)
                    @test_throws r"does not support the arguments storage" DistributedSimulation(D2Q9(), (16, 8);
                        comm = LocalExchange(), collision = TRT(ν = 0.1), solid = wall, storage = S)
                    @test_throws r"TwoPhase does not support 16-bit storage" TwoPhase(D2Q9(), (16, 8);
                        density = (1, 1), viscosity = (0.1, 0.1), surface_tension = 1e-3, width = 4,
                        mobility = 0.02, storage = S)
                end
                ## the "Yes" row next to it: open boundaries, shape, moving walls, sponge, a turbulence model,
                ## EsotericPull and a ScalarField
                for kw in ((; open..., sponge = sponge_layer(16, 4, 3), collision = Smagorinsky(TRT(ν = 0.1))),
                           (; shape = circle, solid = wall),
                           (; solid = wall, wall_velocity = moving_wall, streaming = EsotericPull()))
                    sim = flow(; kw..., storage = FP16C)
                    field = ScalarField(sim; κ = 0.05, initial = 1)
                    step!(sim, 3)
                    @test all(isfinite, velocity(sim))
                    @test all(isfinite, scalar(step!(field, sim)))
                end
            end,
            "Adjoint + `EsotericPull`" => function ()
                obj = KineticEnergy()
                for (pattern, kw) in ((r"TwoGrid", (; streaming = EsotericPull(), solid = wall)),
                                      (r"does not support moving walls", (; solid = wall, wall_velocity = moving_wall)),
                                      (r"does not support sponge layers", (; solid = wall, sponge = sponge_layer(16, 4, 3))))
                    @test_throws pattern adjoint_gradient(adjoint_sim(; kw...), obj, 1)
                end
                ## interpolated bounce-back (shape) is supported (a "Yes" row of the table)
                @test isfinite(adjoint_gradient(adjoint_sim(; shape = circle), obj, 2).value)
                @test_throws r"WALE" adjoint_gradient(adjoint_sim(; collision = WALE(TRT(ν = 0.1)), solid = wall), obj, 1)
                ## the GPU row cannot be checked on CI
            end,
            "`brinkman` + `WALE`" => function ()
                @test_throws r"brinkman cannot be combined with WALE" Simulation(D2Q9(), (16, 8);
                    collision = WALE(TRT(ν = 0.1)), solid = wall, brinkman = 0.1)
                ## the "Yes" row next to it
                @test Simulation(D2Q9(), (16, 8); collision = Smagorinsky(TRT(ν = 0.1)), solid = wall,
                                 brinkman = 0.1) isa Simulation
            end,
            "outside `0 ≤ α < 2`" => function ()
                @test_throws r"0 ≤ α < 2" flow(; solid = wall, brinkman = 2.0)
                @test_throws r"0 ≤ α < 2" flow(; solid = wall, brinkman = -0.1)
                @test_throws r"must be 0 at the open-boundary node" flow(; open..., brinkman = 0.1)
                @test flow(; open..., brinkman = (i, j) -> i in (1, 16) ? 0 : 0.1) isa Simulation
            end,
            "`set_inverse_permeability!` on" => function ()
                @test_throws r"built with brinkman" set_inverse_permeability!(flow(; solid = wall), 0.1)
                sim = flow(; solid = wall, brinkman = 0)
                @test inverse_permeability(set_inverse_permeability!(sim, 0.1))[4, 4] ≈ 0.1
            end,
            "Adjoint + open boundaries + body force" => function ()
                sim = adjoint_sim(; open...)
                @test_throws r"cannot be combined with a body force" adjoint_gradient(sim, KineticEnergy(), 1; force = (1e-5, 0.0))
                @test_throws r"together with a per-node force" adjoint_gradient(
                    adjoint_sim(; open..., force = zeros(16, 8, 2)), KineticEnergy(), 1)
                ## without a body force the adjoint with open boundaries works (a "Yes" row of the table)
                @test isfinite(adjoint_gradient(sim, KineticEnergy(), 2).value)
            end,
            "connected only to velocity boundaries" => function ()
                outflow_velocity(i, j) = i == 16 && !wall(i, j) ? (0.01, 0.0) : nothing
                sim = adjoint_sim(; solid = wall,
                                  velocity_bc = (i, j) -> something(inflow(i, j), outflow_velocity(i, j), Some(nothing)))
                @test_throws r"connected only to velocity boundaries" steady_adjoint(sim, KineticEnergy())
            end,
            "`TwoPhase` + open boundaries" => function ()
                two(; lattice = D2Q9(), kw...) = TwoPhase(lattice, (16, 8); density = (10, 1), viscosity = (0.1, 0.1),
                                                          surface_tension = 1e-3, width = 4, mobility = 0.02, kw...)
                @test_throws r"open boundaries" two(; velocity_bc = inflow)
                @test_throws r"open boundaries" two(; density_bc = outflow)
                @test_throws r"interpolated bounce-back" two(; shape = circle)
                @test_throws r"interpolated bounce-back" two(; interpolated = true)
                @test_throws r"moving walls" two(; solid = wall, wall_velocity = moving_wall)
                @test_throws r"TwoPhase is only available with streaming = TwoGrid\(\)" two(; streaming = EsotericPull())
                @test_throws r"sponge layers" two(; sponge = sponge_layer(16, 4, 3))
                @test_throws r"D2Q9, D3Q19, D3Q27" two(; lattice = D2Q5())
                @test_throws r"D2Q9, D3Q19, D3Q27" TwoPhase(D3Q7(), (4, 4, 4); density = (10, 1), viscosity = (0.1, 0.1),
                                                           surface_tension = 1e-3, width = 4, mobility = 0.02)
                ## the "Yes" row of the table: solid-node walls, gravity, a uniform body force
                tp = two(; solid = wall, gravity = (0, -1e-6), force = (1e-6, 0), T = Float64,
                         phase = (i, j) -> wall(i, j) ? 0.0 : interface_profile(4.5 - j, 4))
                @test all(isfinite, velocity(step!(tp, 5)))
            end,
            "`DistributedSimulation` + `WALE`" => function ()
                ## LocalExchange exchanges within one process, so this can be checked without MPI
                dist(; collision = TRT(ν = 0.1), kw...) =
                    DistributedSimulation(D2Q9(), (16, 8); comm = LocalExchange(), halo = :all, collision, kw...)
                @test_throws r"WALE" dist(; collision = WALE(TRT(ν = 0.1)), solid = wall)
                @test_throws r"SDF shape" DistributedSimulation(D3Q19(), (4, 4, 4); comm = LocalExchange(),
                                                                  collision = TRT(ν = 0.1), shape = TriangleMesh([tri]))
                ## the rows for MPI with non-CPU backends cannot be checked on CI
                ## the "Yes" row of the table: EsotericPull, moving walls, sponge, force, Smagorinsky, open boundaries, brinkman, SDF shape
                for kw in ((; streaming = EsotericPull(), solid = wall, force = (1e-6, 0)),
                           (; solid = wall, wall_velocity = moving_wall, collision = Smagorinsky(TRT(ν = 0.1))),
                           (; solid = wall, sponge = sponge_layer(16, 4, 3)),
                           (; open..., streaming = EsotericPull()),
                           (; open..., brinkman = (i, j) -> 6 <= i <= 9 && !wall(i, j) ? 0.2 : 0.0),
                           (; solid = wall, force = (1e-6, 0), brinkman = 0.05,
                              collision = Smagorinsky(TRT(ν = 0.1))),
                           (; open..., shape = circle))
                    dsim = step!(dist(; kw...), 3)
                    @test isequal(gather(velocity, dsim),
                                  velocity(step!(flow(; kw...), 3)))
                end
                ## with a single block, wall_force sums in the same order and matches bit for bit
                kw = (; open..., shape = circle)
                body = (i, j) -> !wall(i, j)
                @test isequal(wall_force(step!(dist(; kw...), 3), body), wall_force(step!(flow(; kw...), 3), body))
            end,
            "Multi-time `VelocityMisfit" => function ()
                sim = adjoint_sim(; solid = wall)
                obj = VelocityMisfit([zeros(16, 8, 2), zeros(16, 8, 2)], [1, 2])
                @test_throws r"holds its own times; do not give time \(:mean\)" adjoint_gradient(sim, obj, 2; time = :mean)
                @test_throws r"only available with adjoint_gradient and forward_objective" steady_adjoint(sim, obj)
                @test_throws r"only available with adjoint_gradient and forward_objective" objective_value(sim, obj)
                @test isfinite(adjoint_gradient(sim, obj, 2; checkpoints = :auto).value)
            end,
            "`PoissonSolver` + `DistributedSimulation`" => function ()
                dsim = DistributedSimulation(D2Q9(), (16, 8); comm = LocalExchange(), halo = :all,
                                             collision = TRT(ν = 0.1))
                @test_throws r"does not support DistributedSimulation" PoissonSolver(dsim)
                @test PoissonSolver(flow(; solid = wall)) isa PoissonSolver
            end,
            "`NernstPlanckPoisson` + `DistributedSimulation`" => function ()
                dsim = DistributedSimulation(D2Q9(), (16, 8); comm = LocalExchange(), halo = :all,
                                             collision = TRT(ν = 0.1))
                @test_throws r"not available for DistributedSimulation" NernstPlanckPoisson(dsim, (), nothing)
            end,
            "`NernstPlanckPoisson` + open boundaries" => function ()
                sim = flow(; open..., force = zeros(16, 8, 2))
                ion = ScalarField(sim; κ = 0.05, initial = 1.0)
                @test_throws r"does not support a Simulation with open boundaries" NernstPlanckPoisson(
                    sim, (ion => 1,), PoissonSolver(sim; wall_value = (i, j) -> 0.0))
            end,
            "in `ThermalFlow` + `DistributedSimulation`" => function ()
                dist(; kw...) = DistributedSimulation(D2Q9(), (16, 8); comm = LocalExchange(), halo = :all,
                                                      collision = TRT(ν = 0.1), solid = wall, kw...)
                @test_throws r"region names .* are not available" ThermalFlow(dist(); κ = 0.05,
                                                                              boundaries = "wall" => WallTemperature(1.0))
                @test_throws r"does not support a CAD geometry" ThermalFlow(dist(); κ = 0.05, geometry = :a_geometry)
                @test_throws r"must be an SDF shape" ThermalFlow(dist(); κ = 0.05, shape = TriangleMesh([tri]))
                ## the "Yes" row
                force = zeros(16, 8, 2)
                kw = (; κ = 0.05, gravity = (0, -1e-5), boundaries = ((i, j) -> j == 1) => WallTemperature(1.0))
                a, b = ThermalFlow(flow(; solid = wall, force); kw...), ThermalFlow(dist(; force); kw...)
                step!(a, 3); step!(b, 3)
                @test isequal(gather(temperature, b), temperature(a))
            end,
            "`ThermalFlow` with buoyancy" => function ()
                @test_throws r"needs a Simulation built with a per-node force" ThermalFlow(flow(; open...);
                    κ = 0.05, gravity = (0, -1e-5))
                @test_throws r"needs a Simulation built with a per-node force" ThermalFlow(flow(; solid = wall);
                    κ = 0.05, gravity = (0, -1e-5))
                ## the "Yes" rows: forced convection and buoyancy with open boundaries, and the combinations below
                @test step!(ThermalFlow(flow(; open...); κ = 0.05)) isa ThermalFlow
                @test step!(ThermalFlow(flow(; open..., force = zeros(16, 8, 2)); κ = 0.05, gravity = (0, -1e-5))) isa ThermalFlow
                for kw in ((; streaming = EsotericPull()), (; storage = FP16C), (; collision = Smagorinsky(TRT(ν = 0.1))),
                           (; wall_velocity = moving_wall), (; shape = circle))
                    tf = ThermalFlow(flow(; solid = wall, force = zeros(16, 8, 2), kw...); κ = 0.05,
                                     gravity = (0, -1e-5), initial = (i, j) -> j / 8)
                    @test all(isfinite, temperature(step!(tf, 3)))
                end
            end,
            "Openings (`openings`" => function ()
                op = ((x -> x[1] < 7) => VelocityOpening((0.01, 0.0)),)
                @test_throws r"require interpolated" flow(; solid = wall, openings = op)
                sim = adjoint_sim(; solid = wall, shape = circle, openings = op)
                @test_throws r"does not support openings" adjoint_gradient(sim, KineticEnergy(), 1)
                @test_throws r"does not support the arguments openings" DistributedSimulation(
                    D2Q9(), (16, 8); comm = LocalExchange(), halo = :all, collision = TRT(ν = 0.1), openings = op)
                ## with interpolated bounce-back it works (velocity openings are a "Yes")
                @test step!(flow(; solid = wall, shape = circle, openings = op)) isa Simulation
            end,
            "`AnalyticVJP()`" => function ()
                sim = adjoint_sim(; collision = Regularized(ν = 0.1), solid = wall)
                @test_throws r"AnalyticVJP is only available for BGK and TRT" adjoint_gradient(sim, KineticEnergy(), 1; vjp = AnalyticVJP())
            end,
        ]
        rows = filter(l -> occursin(r"^\|.*\| No\b", l),
                      readlines(joinpath(SKILLS_DIR, "latticeboltzmann-simulation-setup", "SKILL.md")))
        used = Set{String}()
        for row in rows
            keys = [k for (k, _) in prohibited if occursin(k, row)]
            length(keys) == 1 || @info "table row and test do not correspond one to one" row keys
            @test length(keys) == 1
            length(keys) == 1 || continue
            push!(used, keys[1])
            @testset "$(keys[1])" begin
                Dict(prohibited)[keys[1]]()
            end
        end
        ## no checks are left for rows removed from the table
        @test used == Set(first.(prohibited))

        ## sponge works with all six operators and with the turbulence models
        ops = (BGK(ν = 0.1), TRT(ν = 0.1), Regularized(ν = 0.1), RecursiveRegularized(ν = 0.1),
               CentralMoment(ν = 0.1), Cumulant(ν = 0.1), Smagorinsky(TRT(ν = 0.1)), WALE(TRT(ν = 0.1)))
        for op in ops
            sim = Simulation(D2Q9(), (16, 8); collision = op, open..., sponge = sponge_layer(16, 4, 3))
            @test all(isfinite, velocity(step!(sim, 5)))
        end
        ## turbulence models combined with streaming, open boundaries, shape, sponge and force
        for model in (Smagorinsky(TRT(ν = 0.1)), WALE(TRT(ν = 0.1)))
            for kw in ((; streaming = EsotericPull(), solid = wall), (; open..., sponge = sponge_layer(16, 4, 3)),
                       (; shape = circle, solid = wall, force = (1e-6, 0)))
                @test all(isfinite, velocity(step!(Simulation(D2Q9(), (16, 8); collision = model, kw...), 5)))
            end
        end
        ## scalar fields and phase fields can be combined with flows that have open boundaries, shape or
        ## moving walls
        for kw in (open, (; shape = circle, solid = wall), (; solid = wall, wall_velocity = (i, j) -> j == 8 ? (0.01, 0) : nothing))
            sim = Simulation(D2Q9(), (16, 8); collision = TRT(ν = 0.1), kw...)
            field = ScalarField(sim; κ = 0.05, initial = 1)
            phase = PhaseField(sim; mobility = 0.01, width = 4, initial = (i, j) -> i < 8 ? 1 : 0)
            step!(sim)
            @test all(isfinite, scalar(step!(field, sim)))
            @test all(isfinite, scalar(step!(phase, sim)))
        end
    end

    @testset "install_skills" begin
        mktempdir() do tmp
            ## a fake read-only source (mimicking the unpacked ~/.julia/packages). Also put a skill the user
            ## installed another way (different prefix) and a plain file
            src = joinpath(tmp, "src")
            mkpath(joinpath(src, "latticeboltzmann-a", "references"))
            write(joinpath(src, "latticeboltzmann-a", "SKILL.md"), "---\nname: latticeboltzmann-a\n---\n")
            write(joinpath(src, "latticeboltzmann-a", "references", "x.md"), "x")
            mkpath(joinpath(src, "latticeboltzmann-nofile"))
            mkpath(joinpath(src, "julia-performance"))
            write(joinpath(src, "julia-performance", "SKILL.md"), "user skill")
            write(joinpath(src, "README.md"), "stray")
            for (root, dirs, files) in walkdir(src)
                foreach(f -> chmod(joinpath(root, f), 0o444), files)
            end
            for (root, dirs, files) in walkdir(src; topdown = false)
                foreach(d -> chmod(joinpath(root, d), 0o555), dirs)
            end
            snapshot() = sort([relpath(joinpath(r, f), src) => read(joinpath(r, f), String)
                               for (r, _, fs) in walkdir(src) for f in fs])
            before = snapshot()
            try
                @test _bundled_skills(src) == ["latticeboltzmann-a"]
                dest = joinpath(tmp, "project", ".claude", "skills")
                installed = @test_logs (:warn,) (:info,) match_mode = :any _install_skills(src, dest)
                @test installed == ["latticeboltzmann-a"]
                @test sort(readdir(dest)) == ["latticeboltzmann-a"]
                target = joinpath(dest, "latticeboltzmann-a")
                @test isfile(joinpath(target, "references", "x.md"))
                ## record of the origin
                @test startswith(read(joinpath(target, ".installed-from"), String), "LatticeBoltzmann ")
                ## the copy is writable (even when the source is read-only)
                write(joinpath(target, "SKILL.md"), "edited")
                write(joinpath(target, "references", "x.md"), "edited")
                touch(joinpath(target, "references", "new.md"))
                ## force = false skips existing skills and leaves their contents unchanged
                @test (@test_logs (:warn,) match_mode = :any _install_skills(src, dest)) == String[]
                @test read(joinpath(target, "SKILL.md"), String) == "edited"
                quiet(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())
                ## force = true reinstalls
                @test quiet(() -> _install_skills(src, dest; force = true)) == ["latticeboltzmann-a"]
                @test startswith(read(joinpath(target, "SKILL.md"), String), "---")
                @test !isfile(joinpath(target, "references", "new.md"))
                ## force = true reinstalls even when the copy has become read-only
                chmod(target, 0o555; recursive = true)
                @test quiet(() -> _install_skills(src, dest; force = true)) == ["latticeboltzmann-a"]
                ## the source is unchanged
                @test snapshot() == before
                ## do not install into the source or inside it
                @test_throws ArgumentError _install_skills(src, src)
                @test_throws ArgumentError _install_skills(src, joinpath(src, "latticeboltzmann-a"))
                @test_throws ArgumentError _install_skills(src, tmp)
                ## with no source, do nothing
                @test (@test_logs (:warn, r"not found") _install_skills(joinpath(tmp, "missing"), dest)) == String[]
                ## warn when the record of a skipped skill differs from the current version
                write(joinpath(target, ".installed-from"), "LatticeBoltzmann 0.0.1\n")
                @test (@test_logs (:warn, r"different version") match_mode = :any _install_skills(src, dest)) == String[]
                ## no temporary folder is left behind
                @test sort(readdir(dest)) == ["latticeboltzmann-a"]
            finally
                chmod(src, 0o755; recursive = true)
                ispath(joinpath(tmp, "project")) && chmod(joinpath(tmp, "project"), 0o755; recursive = true)
            end
        end

        ## the real bundled skills: all are installed and the original folders are unchanged
        mktempdir() do tmp
            dest = joinpath(tmp, ".claude", "skills")
            installed = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
                LatticeBoltzmann.install_skills(dest)
            end
            @test sort(installed) == sort(SKILL_NAMES)
            for name in SKILL_NAMES
                @test read(joinpath(dest, name, "SKILL.md")) == read(joinpath(SKILLS_DIR, name, "SKILL.md"))
                @test !ispath(joinpath(SKILLS_DIR, name, ".installed-from"))
            end
            ## the default argument (.claude/skills in the current directory)
            cd(tmp) do
                again = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
                    LatticeBoltzmann.install_skills(; force = true)
                end
                @test again == installed
            end
        end
    end
end
