# 同梱のエージェント向けスキル(skills/latticeboltzmann-*)と install_skills のテスト。
#
# スキルの記述が API からずれたら落ちるようにする:
# - frontmatter の形式と compat
# - scripts/*.jl の実行(各スキルの例が今の API で動き、結果の検査を通る)
# - SKILL.md と references/ のコードブロックが構文として正しく、呼んでいる関数と、
#   LatticeBoltzmann の関数に渡すキーワード引数が実在する
# - バッククォートで囲んだ識別子が実在する
# - every "No" in the combination-constraints table really raises an ArgumentError
using LatticeBoltzmann, Test
using LatticeBoltzmann: _install_skills, _bundled_skills, bundled_skills

const SKILLS_DIR = normpath(joinpath(@__DIR__, "..", "skills"))
const SKILL_NAMES = bundled_skills()

# ---- frontmatter ----

# `---` で囲んだ先頭の部分を読む。値は1行に書く約束なので、`key: value` と、`metadata:` の下の
# 字下げした `key: value` だけを扱う。
function frontmatter(path)
    lines = readlines(path)
    isempty(lines) || lines[1] == "---" || error("$path: 先頭が --- ではありません")
    stop = findnext(==("---"), lines, 2)
    stop === nothing && error("$path: frontmatter が閉じていません")
    top, meta = Dict{String,String}(), Dict{String,String}()
    for line in lines[2:stop-1]
        isempty(strip(line)) && continue
        m = match(r"^(\s*)([A-Za-z0-9_-]+):\s*(.*)$", line)
        m === nothing && error("$path: 読めない行: $line")
        value = strip(m[3])
        value = length(value) >= 2 && value[1] == value[end] == '"' ? value[2:end-1] : value
        (isempty(m[1]) ? top : meta)[m[2]] = value
    end
    return top, meta
end

# "LatticeBoltzmann 0.1" が今のバージョンと矛盾しないか(Pkg の compat と同じ考え方: 0.x は minor まで)
function compat_ok(spec, v::VersionNumber)
    m = match(r"^LatticeBoltzmann\s+(\d+)(?:\.(\d+))?(?:\.(\d+))?$", spec)
    m === nothing && return false
    major = parse(Int, m[1])
    minor = m[2] === nothing ? nothing : parse(Int, m[2])
    v.major == major || return false
    return major > 0 || minor === nothing || v.minor == minor
end

# ---- コードブロックと識別子 ----

# Markdown から ```julia のコードブロックと、それ以外の部分のインラインコードを取り出す
function julia_blocks(text)
    return [m[1] for m in eachmatch(r"```julia\n(.*?)```"s, text)]
end
function inline_codes(text)
    prose = replace(text, r"```.*?```"s => "")
    return [m[1] for m in eachmatch(r"`([^`\n]+)`", prose)]
end

# 式の中で呼ばれている関数名(記号)と、LatticeBoltzmann の関数に渡したキーワード引数を集める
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
    ## 代入や関数定義の左辺、for の変数は、その場で定義された名前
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

# 構文エラーの印が式のどこかに入っていないか
has_parse_error(ex) = ex isa Expr && (ex.head in (:error, :incomplete) || any(has_parse_error, ex.args))

# 関数 `f` のメソッドが受け付けるキーワード引数の名前。`kwargs...` だけのメソッドは数えない
function accepted_keywords(f)
    names = Set{Symbol}()
    for m in methods(f)
        for k in Base.kwarg_decl(m)
            endswith(string(k), "...") || push!(names, k)
        end
    end
    return names
end

# スキルの文章に出てくる、LatticeBoltzmann 以外の名前(ほかのパッケージ、記号、変数)
const KNOWN_NAMES = Set(Symbol.([
    "MetalBackend", "CUDABackend", "Metal", "CUDA", "Enzyme", "MPI", "Revise", "Pkg", "JSON",
    "T", "D", "Q", "N", "H", "L", "U", "F", "I", "Re", "Pe", "Ma", "Sc", "W", "M", "C", "C_D", "Fx", "Fy",
    "Λ", "ν", "τ", "κ", "φ", "ρ", "ū", "ω", "ωb", "ωh", "Π",
]))
resolvable(s::Symbol) = isdefined(LatticeBoltzmann, s) || isdefined(Base, s) || isdefined(Core, s) ||
                        s in KNOWN_NAMES ||
                        # broadcast operators such as `.-` and `./`
                        (startswith(String(s), ".") && isdefined(Base, Symbol(String(s)[2:end])))

# 文章が書かれたファイル(SKILL.md と references/*.md)
skill_docs(name) = [joinpath(SKILLS_DIR, name, "SKILL.md");
                    let r = joinpath(SKILLS_DIR, name, "references")
                        isdir(r) ? [joinpath(r, f) for f in readdir(r) if endswith(f, ".md")] : String[]
                    end]

@testset "skills" begin
    @testset "同梱スキルの一覧" begin
        @test sort(SKILL_NAMES) == ["latticeboltzmann-quickstart", "latticeboltzmann-simulation-setup",
                                    "latticeboltzmann-troubleshooting"]
        ## latticeboltzmann- で始まるフォルダはどれも SKILL.md を持つ(一覧から漏れない)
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
        ## いつ読み込むべきかが分かる語を含む
        @test occursin("LatticeBoltzmann.jl", description)
        @test compat_ok(get(meta, "compat", ""), pkgversion(LatticeBoltzmann))
        ## SKILL.md 本体は長くしすぎない(詳細は references/ へ)
        @test countlines(joinpath(SKILLS_DIR, name, "SKILL.md")) <= 200
    end

    @testset "compat の判定" begin
        @test compat_ok("LatticeBoltzmann 0.1", v"0.1.3")
        @test !compat_ok("LatticeBoltzmann 0.1", v"0.2.0")
        @test compat_ok("LatticeBoltzmann 1", v"1.4.0")
        @test !compat_ok("LatticeBoltzmann 1", v"2.0.0")
        @test !compat_ok("Foo 0.1", v"0.1.0")
    end

    @testset "文章の参照先: $name" for name in SKILL_NAMES
        for path in skill_docs(name)
            text = read(path, String)
            ## references/… と scripts/… へのリンクが実在する
            ## 別のスキルのファイルは `latticeboltzmann-…/scripts/…` と書く。接頭辞の無いものは、
            ## そのスキルの中か、リポジトリのルートからのパス(scripts/09_… など)
            for m in eachmatch(r"((?:latticeboltzmann-[a-z-]+/)?(?:references|scripts)/[A-Za-z0-9_.-]+\.(?:md|jl))", text)
                p = m[1]
                ok = startswith(p, "latticeboltzmann-") ? isfile(joinpath(SKILLS_DIR, p)) :
                     isfile(joinpath(SKILLS_DIR, name, p)) || isfile(joinpath(@__DIR__, "..", p))
                ok || @info "参照先が見つからない" p path
                @test ok
            end
            ## リポジトリの記録(notebooks/16 のような番号だけの書き方も含む)、benchmark/、docs/、python/
            for m in eachmatch(r"\b((?:notebooks|benchmark|docs|python)/[A-Za-z0-9_.-]*[A-Za-z0-9_])", text)
                p = m[1]
                dir, base = dirname(p), basename(p)
                full = joinpath(@__DIR__, "..", dir)
                ok = isfile(joinpath(full, base)) ||
                     (occursin(r"^\d+$", base) && any(f -> startswith(f, base * "_"), readdir(full)))
                ok || @info "リポジトリの参照先が見つからない" p path
                @test ok
            end
        end
    end

    @testset "コードブロック: $(basename(dirname(path)))/$(basename(path))" for path in
            reduce(vcat, skill_docs.(SKILL_NAMES))
        text = read(path, String)
        calls, kws, defined = Set{Symbol}(), Set{Tuple{Symbol,Symbol}}(), Set{Symbol}()
        for block in julia_blocks(text)
            ex = Meta.parseall(block)
            ## 構文エラーが無い
            @test !has_parse_error(ex)
            walk!(calls, kws, defined, ex)
        end
        ## 呼んでいる関数は、LatticeBoltzmann か Base にあるか、同じファイルの中で定義されている
        unknown = filter(f -> !(resolvable(f) || f in defined), calls)
        @test isempty(unknown)
        ## LatticeBoltzmann の関数に渡したキーワード引数は、その関数が受け付ける
        for (f, k) in kws
            isdefined(LatticeBoltzmann, f) && parentmodule(getfield(LatticeBoltzmann, f)) === LatticeBoltzmann ||
                continue
            ok = k in accepted_keywords(getfield(LatticeBoltzmann, f))
            ok || @info "受け付けないキーワード引数" f k path
            @test ok
        end
    end

    @testset "インラインの呼び出しのキーワード引数: $name" for name in SKILL_NAMES
        for path in skill_docs(name)
            for code in inline_codes(read(path, String))
                occursin(r"^[A-Za-z_][A-Za-z0-9_!]*\(.*\)$", code) || continue
                ## `TRT(ν = …, Λ = 3/16)` の … は値の省略
                ex = Meta.parse(replace(code, "…" => "1"); raise = false)
                calls, kws, defined = Set{Symbol}(), Set{Tuple{Symbol,Symbol}}(), Set{Symbol}()
                walk!(calls, kws, defined, ex)
                for (f, k) in kws
                    isdefined(LatticeBoltzmann, f) && parentmodule(getfield(LatticeBoltzmann, f)) === LatticeBoltzmann ||
                        continue
                    ok = k in accepted_keywords(getfield(LatticeBoltzmann, f))
                    ok || @info "受け付けないキーワード引数" code path
                    @test ok
                end
            end
        end
    end

    @testset "quickstart の Simulation の表" begin
        ## 1列目に並べたキーワードは Simulation が受け付ける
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

    @testset "インラインの識別子: $name" for name in SKILL_NAMES
        for path in skill_docs(name)
            for code in inline_codes(read(path, String))
                ## `Simulation`、`step!(sim)`、`TRT(ν = …)` のように、識別子で始まり、呼び出しか
                ## 識別子だけのもの。大文字で始まるか `!` で終わるか呼び出しなら API の名前とみなす
                m = match(r"^([A-Za-z_][A-Za-z0-9_]*!?)(\(.*\))?$", code)
                m === nothing && continue
                id = m[1]
                (isuppercase(id[1]) || endswith(id, "!") || m[2] !== nothing) || continue
                ok = resolvable(Symbol(id))
                ok || @info "定義されていない識別子" id path
                @test ok
            end
        end
    end

    @testset "scripts: $name/$(basename(script))" for name in SKILL_NAMES,
            script in let d = joinpath(SKILLS_DIR, name, "scripts")
                isdir(d) ? [joinpath(d, f) for f in readdir(d) if endswith(f, ".jl")] : String[]
            end
        ## 別のモジュールの中で実行して、テストの名前空間を汚さない。検査に失敗すると error を投げる
        m = Module(gensym(:skill_script))
        @test (redirect_stdout(devnull) do
            Base.include(m, script)
        end; true)
    end

    @testset "併用の制約(simulation-setup の表)" begin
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
            "+ `force`" => function ()
                @test_throws r"cannot be combined with a body force" flow(; open..., force = (1e-5, 0))
            end,
            "per-node `force` (array or function) + open" => function ()
                @test_throws r"per-node force" flow(; open..., force = zeros(16, 8, 2))
                @test_throws r"per-node force" flow(; open..., force = (i, j) -> nothing)
            end,
            "`set_force!` with an array or function" => function ()
                @test_throws r"uniform force" set_force!(flow(; solid = wall), zeros(16, 8, 2))
                @test_throws r"uniform force" set_force!(flow(; solid = wall), (i, j) -> (0.0, 0.0))
                ## a tuple is accepted
                @test set_force!(flow(; solid = wall), (1e-6, 0.0)) isa Simulation
            end,
            "adjoint with a per-node `force`" => function ()
                @test_throws r"per-node force" adjoint_gradient(adjoint_sim(; solid = wall, force = zeros(16, 8, 2)),
                                                               KineticEnergy(), 1)
                sim = set_force!(adjoint_sim(; solid = wall), (1e-6, 0.0))
                @test_throws r"set_force!" adjoint_gradient(sim, KineticEnergy(), 1)
                @test isfinite(adjoint_gradient(step!(sim), KineticEnergy(), 1).value)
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
                ## interpolated = false なら halfway の壁で、制約はかからない
                @test flow(; shape = circle, interpolated = false, solid = wall,
                           wall_velocity = moving_wall) isa Simulation
            end,
            "Interpolated bounce-back + `EsotericPull()`" => function ()
                @test_throws r"interpolated bounce-back \(shape\) is only available with streaming = TwoGrid\(\)" flow(; shape = circle, streaming = EsotericPull())
                @test flow(; shape = circle, interpolated = false, streaming = EsotericPull()) isa Simulation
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
            "Adjoint + `EsotericPull`" => function ()
                obj = KineticEnergy()
                for (pattern, kw) in ((r"TwoGrid", (; streaming = EsotericPull(), solid = wall)),
                                      (r"動く壁", (; solid = wall, wall_velocity = moving_wall)),
                                      (r"スポンジ層", (; solid = wall, sponge = sponge_layer(16, 4, 3))))
                    @test_throws pattern adjoint_gradient(adjoint_sim(; kw...), obj, 1)
                end
                ## interpolated bounce-back (shape) is supported (a "Yes" row of the table)
                @test isfinite(adjoint_gradient(adjoint_sim(; shape = circle), obj, 2).value)
                @test_throws r"WALE" adjoint_gradient(adjoint_sim(; collision = WALE(TRT(ν = 0.1)), solid = wall), obj, 1)
                ## GPU の行は CI では確かめられない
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
                @test_throws r"force は併用できません" adjoint_gradient(sim, KineticEnergy(), 1; force = (1e-5, 0.0))
                ## without a body force the adjoint with open boundaries works (a "Yes" row of the table)
                @test isfinite(adjoint_gradient(sim, KineticEnergy(), 2).value)
            end,
            "connected only to velocity boundaries" => function ()
                outflow_velocity(i, j) = i == 16 && !wall(i, j) ? (0.01, 0.0) : nothing
                sim = adjoint_sim(; solid = wall,
                                  velocity_bc = (i, j) -> something(inflow(i, j), outflow_velocity(i, j), Some(nothing)))
                @test_throws r"速度を与える境界.*にしかつながらない" steady_adjoint(sim, KineticEnergy())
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
                ## MPI なしで確かめられるよう、1プロセスの中で交換する LocalExchange を使う
                dist(; collision = TRT(ν = 0.1), kw...) =
                    DistributedSimulation(D2Q9(), (16, 8); comm = LocalExchange(), halo = :all, collision, kw...)
                @test_throws r"WALE" dist(; collision = WALE(TRT(ν = 0.1)), solid = wall)
                @test_throws r"SDF shape" DistributedSimulation(D3Q19(), (4, 4, 4); comm = LocalExchange(),
                                                                  collision = TRT(ν = 0.1), shape = TriangleMesh([tri]))
                ## MPI で CPU 以外のバックエンドの行は CI では確かめられない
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
                ## wall_force は1ブロックでは和の順も同じでビット一致する
                kw = (; open..., shape = circle)
                body = (i, j) -> !wall(i, j)
                @test isequal(wall_force(step!(dist(; kw...), 3), body), wall_force(step!(flow(; kw...), 3), body))
            end,
            "Multi-time `VelocityMisfit" => function ()
                sim = adjoint_sim(; solid = wall)
                obj = VelocityMisfit([zeros(16, 8, 2), zeros(16, 8, 2)], [1, 2])
                @test_throws r"time" adjoint_gradient(sim, obj, 2; time = :mean)
                @test_throws r"adjoint_gradient と forward_objective でだけ" steady_adjoint(sim, obj)
                @test_throws r"adjoint_gradient と forward_objective でだけ" objective_value(sim, obj)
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
            "`AnalyticVJP()`" => function ()
                sim = adjoint_sim(; collision = Regularized(ν = 0.1), solid = wall)
                @test_throws r"AnalyticVJP は BGK と TRT" adjoint_gradient(sim, KineticEnergy(), 1; vjp = AnalyticVJP())
            end,
        ]
        rows = filter(l -> occursin(r"^\|.*\| No\b", l),
                      readlines(joinpath(SKILLS_DIR, "latticeboltzmann-simulation-setup", "SKILL.md")))
        used = Set{String}()
        for row in rows
            keys = [k for (k, _) in prohibited if occursin(k, row)]
            length(keys) == 1 || @info "表の行とテストの対応が1対1ではありません" row keys
            @test length(keys) == 1
            length(keys) == 1 || continue
            push!(used, keys[1])
            @testset "$(keys[1])" begin
                Dict(prohibited)[keys[1]]()
            end
        end
        ## 表から消えた行の検査が残っていない
        @test used == Set(first.(prohibited))

        ## sponge は6つの演算子と乱流モデルのどれでも使える
        ops = (BGK(ν = 0.1), TRT(ν = 0.1), Regularized(ν = 0.1), RecursiveRegularized(ν = 0.1),
               CentralMoment(ν = 0.1), Cumulant(ν = 0.1), Smagorinsky(TRT(ν = 0.1)), WALE(TRT(ν = 0.1)))
        for op in ops
            sim = Simulation(D2Q9(), (16, 8); collision = op, open..., sponge = sponge_layer(16, 4, 3))
            @test all(isfinite, velocity(step!(sim, 5)))
        end
        ## 乱流モデルと、streaming・開境界・shape・sponge・force の併用
        for model in (Smagorinsky(TRT(ν = 0.1)), WALE(TRT(ν = 0.1)))
            for kw in ((; streaming = EsotericPull(), solid = wall), (; open..., sponge = sponge_layer(16, 4, 3)),
                       (; shape = circle, solid = wall, force = (1e-6, 0)))
                @test all(isfinite, velocity(step!(Simulation(D2Q9(), (16, 8); collision = model, kw...), 5)))
            end
        end
        ## スカラー場と phase field は、開境界・shape・動く壁のある流体と組める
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
            ## 読み取り専用の偽のソース(~/.julia/packages の展開先を模す)。利用者が別の方法で
            ## 入れたスキル(接頭辞が違う)と、ただのファイルも置く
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
                ## 出自の記録
                @test startswith(read(joinpath(target, ".installed-from"), String), "LatticeBoltzmann ")
                ## コピー先は書き込める(元が読み取り専用でも)
                write(joinpath(target, "SKILL.md"), "edited")
                write(joinpath(target, "references", "x.md"), "edited")
                touch(joinpath(target, "references", "new.md"))
                ## force = false では既存を飛ばし、中身を変えない
                @test (@test_logs (:warn,) match_mode = :any _install_skills(src, dest)) == String[]
                @test read(joinpath(target, "SKILL.md"), String) == "edited"
                quiet(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())
                ## force = true では入れ直す
                @test quiet(() -> _install_skills(src, dest; force = true)) == ["latticeboltzmann-a"]
                @test startswith(read(joinpath(target, "SKILL.md"), String), "---")
                @test !isfile(joinpath(target, "references", "new.md"))
                ## 読み取り専用になっていても force = true で入れ直せる
                chmod(target, 0o555; recursive = true)
                @test quiet(() -> _install_skills(src, dest; force = true)) == ["latticeboltzmann-a"]
                ## ソースは変わらない
                @test snapshot() == before
                ## ソースの中やソースそのものには入れない
                @test_throws ArgumentError _install_skills(src, src)
                @test_throws ArgumentError _install_skills(src, joinpath(src, "latticeboltzmann-a"))
                @test_throws ArgumentError _install_skills(src, tmp)
                ## ソースが無ければ何もしない
                @test (@test_logs (:warn, r"not found") _install_skills(joinpath(tmp, "missing"), dest)) == String[]
                ## 飛ばしたスキルの記録が今のバージョンと違えば、そのことを警告する
                write(joinpath(target, ".installed-from"), "LatticeBoltzmann 0.0.1\n")
                @test (@test_logs (:warn, r"different version") match_mode = :any _install_skills(src, dest)) == String[]
                ## 一時フォルダは残らない
                @test sort(readdir(dest)) == ["latticeboltzmann-a"]
            finally
                chmod(src, 0o755; recursive = true)
                ispath(joinpath(tmp, "project")) && chmod(joinpath(tmp, "project"), 0o755; recursive = true)
            end
        end

        ## 本物の同梱スキル: すべて入り、元のフォルダは変わらない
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
            ## 既定の引数(カレントディレクトリの .claude/skills)
            cd(tmp) do
                again = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
                    LatticeBoltzmann.install_skills(; force = true)
                end
                @test again == installed
            end
        end
    end
end
