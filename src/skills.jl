# Distribution of skills for coding agents (Agent Skills).
#
# `skills/latticeboltzmann-*/SKILL.md` at the repository root is unpacked with the same version as the
# package into `~/.julia/packages/LatticeBoltzmann/<slug>/skills/`. This file only holds the functions that
# copy them into the user's project. `using` alone writes nothing.

# Name prefix of the bundled skills. Folders not starting with it (e.g. skills the user installed some
# other way) are left alone
const SKILL_PREFIX = "latticeboltzmann-"

# Name of the file, written in each installed skill folder, that records where the skill came from
const SKILL_ORIGIN_FILE = ".installed-from"

# Folder of the bundled skills. `pkgdir` may return `nothing`, so it is found from the location of this
# file
_skills_source() = normpath(joinpath(@__DIR__, "..", "skills"))

"""
    bundled_skills() -> Vector{String}

The names of the skills bundled with this package (folders whose names start with `latticeboltzmann-`
and that contain a `SKILL.md`). These are the ones [`install_skills`](@ref LatticeBoltzmann.install_skills) copies.
"""
bundled_skills() = _bundled_skills(_skills_source())

function _bundled_skills(src::AbstractString)
    isdir(src) || return String[]
    return [name for name in readdir(src)
            if startswith(name, SKILL_PREFIX) && isfile(joinpath(src, name, "SKILL.md"))]
end

"""
    install_skills(dest = joinpath(pwd(), ".claude", "skills"); force = false) -> Vector{String}

Copy the bundled agent skills (`skills/latticeboltzmann-*`) to `dest` and return the names of the
skills copied. It acts only when the user calls it explicitly (`using LatticeBoltzmann` writes
nothing). The `scripts/` inside the skills are not run.

```julia
using LatticeBoltzmann
LatticeBoltzmann.install_skills()                                   # Claude Code: ./.claude/skills
LatticeBoltzmann.install_skills(joinpath(pwd(), ".agents", "skills"))  # Codex etc.
```

- If a skill of the same name exists in `dest`, it is skipped with a warning when `force = false`
  (default). With `force = true` the folder is deleted and installed again (files the user added to
  the folder are deleted too).
- Skills are copied, not symlinked (the package's install location changes with every version).
  That location is read-only, so the copied files and folders are made writable for the user.
- Folders whose names do not start with `latticeboltzmann-` are ignored.
- Each skill folder gets an `.installed-from` file with one line saying which version it was installed
  from. If the record of a skipped skill differs from the current version, a warning says so. After
  updating the package, reinstall with `force = true` (development versions that keep the same
  version number cannot be told apart).
- A reinstall is assembled in a temporary folder and then swapped in, so the existing skill remains if
  the copy fails.
- What was installed and what was skipped is logged.

It is not exported; call it qualified as `LatticeBoltzmann.install_skills()`.
"""
function install_skills(dest::AbstractString = joinpath(pwd(), ".claude", "skills"); force::Bool = false)
    return _install_skills(_skills_source(), dest; force)
end

function _install_skills(src::AbstractString, dest::AbstractString; force::Bool = false)
    if !isdir(src)
        @warn "the folder of bundled skills was not found" src
        return String[]
    end
    _check_overlap(src, dest)
    origin = "LatticeBoltzmann $(_package_version())"
    installed = String[]
    for name in readdir(src)
        isdir(joinpath(src, name)) || continue
        if !startswith(name, SKILL_PREFIX)
            @warn "skipped because the name does not start with $SKILL_PREFIX" name
            continue
        end
        isfile(joinpath(src, name, "SKILL.md")) || continue
        target = joinpath(dest, name)
        exists = ispath(target) || islink(target)
        if exists && !force
            previous = _installed_origin(target)
            if previous !== nothing && previous != origin
                @warn "skipped because it already exists; it was installed from a different version (use force = true to reinstall)" name target previous current = origin
            else
                @warn "skipped because it already exists (use force = true to reinstall)" name target
            end
            continue
        end
        mkpath(dest)
        ## Check again with the resolved path that the created folder does not overlap the source through a link
        _check_overlap(src, realpath(dest))
        ## Assemble in a temporary folder and then swap in (an existing skill is not deleted if the copy fails)
        staging = mktempdir(dest; prefix = ".install-", cleanup = false)
        try
            staged = joinpath(staging, name)
            cp(joinpath(src, name), staged)
            _make_writable(staged)
            write(joinpath(staged, SKILL_ORIGIN_FILE), origin, "\n")
            if exists
                ## If it is a link, delete the link itself, not its target
                islink(target) || _make_writable(target)
                rm(target; recursive = true, force = true)
            end
            mv(staged, target)
        finally
            rm(staging; recursive = true, force = true)
        end
        @info "installed the skill" name target origin
        push!(installed, name)
    end
    return installed
end

function _check_overlap(src::AbstractString, dest::AbstractString)
    srcparts, destparts = _canonical_parts(src), _canonical_parts(dest)
    (_isprefix(srcparts, destparts) || _isprefix(destparts, srcparts)) &&
        throw(ArgumentError("the destination $dest overlaps the folder of bundled skills $src"))
    return nothing
end

# The origin recorded in the installed skill (`nothing` if none)
function _installed_origin(target::AbstractString)
    path = joinpath(target, SKILL_ORIGIN_FILE)
    isfile(path) || return nothing
    return strip(read(path, String))
end

# The absolute path split into components, for comparison. Symbolic links are resolved in the part that exists
function _canonical_parts(path::AbstractString)
    head, tail = normpath(abspath(path)), String[]
    while !ispath(head) && dirname(head) != head
        isempty(basename(head)) || pushfirst!(tail, basename(head))
        head = dirname(head)
    end
    root = ispath(head) ? realpath(head) : head
    return filter(!isempty, splitpath(normpath(joinpath(root, tail...))))
end

# Whether `a` is the same as `b` or an ancestor of `b`
_isprefix(a::Vector{String}, b::Vector{String}) = length(a) <= length(b) && b[1:length(a)] == a

# If the source (the package's install location) is read-only, the copied files are read-only too.
# Add owner write permission so that the user can edit and delete them and the next `force = true` can
# overwrite them.
function _make_writable(path::AbstractString)
    islink(path) && return nothing
    mode = filemode(path)
    chmod(path, mode | (isdir(path) ? 0o700 : 0o600))
    if isdir(path)
        for name in readdir(path)
            _make_writable(joinpath(path, name))
        end
    end
    return nothing
end

function _package_version()
    v = pkgversion(@__MODULE__)
    return v === nothing ? "unknown" : string(v)
end
