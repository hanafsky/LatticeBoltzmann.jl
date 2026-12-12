# エージェント向けのスキル(Agent Skills)の配布。
#
# リポジトリ直下の `skills/latticeboltzmann-*/SKILL.md` は、パッケージと同じバージョンで
# `~/.julia/packages/LatticeBoltzmann/<slug>/skills/` に展開される。ここではそれを利用者の
# プロジェクトにコピーする関数だけを持つ。`using` しただけでは何も書き込まない。

# 同梱スキルの名前の接頭辞。これで始まらないフォルダ(利用者が別の方法で入れたスキルなど)は扱わない
const SKILL_PREFIX = "latticeboltzmann-"

# インストール先の各スキルのフォルダに書く、出自の記録のファイル名
const SKILL_ORIGIN_FILE = ".installed-from"

# 同梱スキルのフォルダ。`pkgdir` は `nothing` を返しうるので、このファイルの位置から求める
_skills_source() = normpath(joinpath(@__DIR__, "..", "skills"))

"""
    bundled_skills() -> Vector{String}

このパッケージに同梱されているスキルの名前(`latticeboltzmann-` で始まり、`SKILL.md` を持つ
フォルダ)の一覧。[`install_skills`](@ref LatticeBoltzmann.install_skills) がコピーするものと同じ。
"""
bundled_skills() = _bundled_skills(_skills_source())

function _bundled_skills(src::AbstractString)
    isdir(src) || return String[]
    return [name for name in readdir(src)
            if startswith(name, SKILL_PREFIX) && isfile(joinpath(src, name, "SKILL.md"))]
end

"""
    install_skills(dest = joinpath(pwd(), ".claude", "skills"); force = false) -> Vector{String}

同梱のエージェント向けスキル(`skills/latticeboltzmann-*`)を `dest` にコピーし、コピーした
スキルの名前を返す。利用者が明示的に呼んだときだけ動く(`using LatticeBoltzmann` では何も
書き込まない)。スキルの中の `scripts/` は実行しない。

```julia
using LatticeBoltzmann
LatticeBoltzmann.install_skills()                                   # Claude Code: ./.claude/skills
LatticeBoltzmann.install_skills(joinpath(pwd(), ".agents", "skills"))  # Codex など
```

- `dest` に同名のスキルがあれば、`force = false`(既定)では飛ばして警告する。`force = true` では
  そのフォルダを消してから入れ直す(フォルダの中に利用者が足したファイルも消える)。
- シンボリックリンクではなくコピーする(パッケージの展開先はバージョンごとに変わるため)。
  展開先は読み取り専用なので、コピーしたファイルとフォルダは利用者が書き込めるようにする。
- 名前が `latticeboltzmann-` で始まらないフォルダは対象にしない。
- 各スキルのフォルダに、どのバージョンから入れたかを1行で書いた `.installed-from` を置く。
  飛ばしたスキルの記録が今のバージョンと違えば、警告でそれを知らせる。パッケージを更新したら
  `force = true` で入れ直す(バージョン番号が同じままの開発版どうしは見分けられない)。
- 入れ直しは一時フォルダに組み立ててから置き換えるので、コピーに失敗しても既存のスキルは残る。
- 入れたもの・飛ばしたものはログに出す。

export していないので、`LatticeBoltzmann.install_skills()` と修飾して呼ぶ。
"""
function install_skills(dest::AbstractString = joinpath(pwd(), ".claude", "skills"); force::Bool = false)
    return _install_skills(_skills_source(), dest; force)
end

function _install_skills(src::AbstractString, dest::AbstractString; force::Bool = false)
    if !isdir(src)
        @warn "同梱スキルのフォルダが見つかりません" src
        return String[]
    end
    _check_overlap(src, dest)
    origin = "LatticeBoltzmann $(_package_version())"
    installed = String[]
    for name in readdir(src)
        isdir(joinpath(src, name)) || continue
        if !startswith(name, SKILL_PREFIX)
            @warn "名前が $SKILL_PREFIX で始まらないのでスキップしました" name
            continue
        end
        isfile(joinpath(src, name, "SKILL.md")) || continue
        target = joinpath(dest, name)
        exists = ispath(target) || islink(target)
        if exists && !force
            previous = _installed_origin(target)
            if previous !== nothing && previous != origin
                @warn "既にあるのでスキップしました。別のバージョンから入れたものです(入れ直すには force = true)" name target previous current = origin
            else
                @warn "既にあるのでスキップしました(入れ直すには force = true)" name target
            end
            continue
        end
        mkpath(dest)
        ## 作ったフォルダがリンクを通してソースに重なっていないか、実体のパスでもう一度確かめる
        _check_overlap(src, realpath(dest))
        ## 一時フォルダに組み立ててから置き換える(コピーに失敗しても既存のスキルを消さない)
        staging = mktempdir(dest; prefix = ".install-", cleanup = false)
        try
            staged = joinpath(staging, name)
            cp(joinpath(src, name), staged)
            _make_writable(staged)
            write(joinpath(staged, SKILL_ORIGIN_FILE), origin, "\n")
            if exists
                ## リンクなら、リンク先ではなくリンクそのものを消す
                islink(target) || _make_writable(target)
                rm(target; recursive = true, force = true)
            end
            mv(staged, target)
        finally
            rm(staging; recursive = true, force = true)
        end
        @info "スキルを入れました" name target origin
        push!(installed, name)
    end
    return installed
end

function _check_overlap(src::AbstractString, dest::AbstractString)
    srcparts, destparts = _canonical_parts(src), _canonical_parts(dest)
    (_isprefix(srcparts, destparts) || _isprefix(destparts, srcparts)) &&
        throw(ArgumentError("インストール先 $dest が同梱スキルのフォルダ $src と重なっています"))
    return nothing
end

# インストール先に記録された出自(無ければ `nothing`)
function _installed_origin(target::AbstractString)
    path = joinpath(target, SKILL_ORIGIN_FILE)
    isfile(path) || return nothing
    return strip(read(path, String))
end

# 比較用に、絶対パスを要素に分けたもの。存在する部分はシンボリックリンクを解決する
function _canonical_parts(path::AbstractString)
    head, tail = normpath(abspath(path)), String[]
    while !ispath(head) && dirname(head) != head
        isempty(basename(head)) || pushfirst!(tail, basename(head))
        head = dirname(head)
    end
    root = ispath(head) ? realpath(head) : head
    return filter(!isempty, splitpath(normpath(joinpath(root, tail...))))
end

# `a` が `b` と同じか、`b` の祖先か
_isprefix(a::Vector{String}, b::Vector{String}) = length(a) <= length(b) && b[1:length(a)] == a

# コピー元(パッケージの展開先)が読み取り専用だと、コピーしたファイルも読み取り専用になる。
# 利用者が編集・削除でき、次の `force = true` で上書きできるよう、所有者の書き込み権限を足す。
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
