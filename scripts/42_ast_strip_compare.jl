# # 英語化の前後で、文字列を除いた AST が同じかを確かめる(#93)
#
# 元のファイルと新しいファイルを `Meta.parseall` で読み、文字列リテラル(docstring を含む)を
# 空にしてから比べる。文字列の連結と補間は、補間される式だけを残す。コメントは AST に現れない。

function strip_strings(x)
    if x isa String
        return ""
    elseif x isa LineNumberNode
        return nothing
    elseif x isa Expr
        if x.head === :string
            ## 補間: 文字列の部分を落とし、式だけ残す
            return Expr(:string, (strip_strings(a) for a in x.args if !(a isa String))...)
        end
        args = Any[strip_strings(a) for a in x.args if !(a isa LineNumberNode)]
        return Expr(x.head, args...)
    else
        return x
    end
end

## 文字列の連結 `"a" * "b"` は、`*` の引数がすべて空の文字列になるので形だけ比べる
same_ast(old::AbstractString, new::AbstractString) =
    strip_strings(Meta.parseall(read(old, String))) == strip_strings(Meta.parseall(read(new, String)))

# 比べる組は `ENV["AST_PAIRS"]`(`old=new;old=new`)で渡す。
pairs = [split(p, '=') for p in split(get(ENV, "AST_PAIRS", ""), ';') if !isempty(p)]
results = [(basename(new), same_ast(old, new)) for (old, new) in pairs]
foreach(println, results)
