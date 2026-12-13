# # GPU の無い CI でカーネルの関数呼び出しを数える(issue #91)
#
# scripts/38 では、Metal のカーネルについて Julia の最適化後の IR に残る `invoke` を数え、CUDA の
# PTX の `call.uni` と数が一致することを確かめた(#129)。CI には GPU が無いので、同じ数え方を CPU で
# できるかを調べる。
#
# KernelAbstractions 0.10 では `CPU` は `POCLBackend` の別名で、CPU のカーネルも GPUCompiler
# (SPIR-V のターゲット)でコンパイルされる。そこで GPUCompiler の `with_compile_hook` で CPU の
# カーネルの `CompilerJob` を集め、`code_typed(job)` の `invoke` を数える。GPUCompiler は
# KernelAbstractions の依存なので `KernelAbstractions.GPUCompiler` から取れる(1 つの環境に入る
# GPUCompiler は 1 つなので、Metal の環境では `Metal.GPUCompiler` と同じモジュール)。
#
# GPUCompiler 2 では、フックはキャッシュ済みのカーネルの呼び出しでも呼ばれる(`run_compile_hook` の
# docstring)。scripts/38 のころのように「新しいセッションで最初に呼ぶ」必要は無い。
#
# 数える関数とケースは回帰テスト(test/qa/kernel_calls.jl)のものを使う。
#
# 実行: `include("scripts/43_cpu_kernel_invokes.jl")`(scripts 環境)。Metal との比較(3 節)は Metal が
# 使えること。

using LatticeBoltzmann
using KernelAbstractions
using Printf

const GPUC = KernelAbstractions.GPUCompiler
include(joinpath(@__DIR__, "..", "test", "qa", "kernel_calls.jl"))

CPU() isa KernelAbstractions.POCLBackend

# ## 1. CPU で全ケースを数える
#
# テストのケース(125 個)ごとに、起動したカーネルとその中に残った呼び出しの数を表示する。
# 期待するカーネルが起動されなかったときは `MISSING` を付ける。

function survey(backend = CPU(); GPUCompiler = GPUC, io = stdout)
    out = Dict{String,Any}()
    for (label, expected, f) in kernel_call_cases(backend)
        ks = launched_kernels(f, GPUCompiler)
        out[label] = ks
        names = [k.name for k in ks]
        missing_ = filter(e -> !("gpu_" * e in names), expected)
        @printf(io, "%-56s %s%s\n", label, join(unique(["$(k.name)=$(length(k.calls))" for k in ks]), " "),
                isempty(missing_) ? "" : "  MISSING $(missing_)")
    end
    return out
end

# 呼び出しが残ったケースだけを表示する。
function show_calls(results)
    for (label, ks) in sort!(collect(results); by = first), k in ks
        isempty(k.calls) && continue
        println(rpad(label, 56), k.name, " ", length(k.calls), " ", unique(first.(split.(k.calls, " at "))))
    end
end

# 結果(現在の main、Julia 1.12.5、KernelAbstractions 0.10.9、GPUCompiler 2.28.0、Apple M 系の Mac):
# すべてのケースで期待するカーネルが起動され、残った呼び出しは 0。93 ケースの時点(動く壁の TwoGrid と
# 静止壁の EsotericPull を足す前)で約 70 秒(コンパイルを含む)。

# ## 2. 検出力: `@inline` を外すと見つかるか
#
# 次の 2 か所の `@inline` を外し(コミットはしない)、**新しいセッションで**テストを流した。
# Revise で書き換えたコードを読み直すだけでは、inline されない状態が再現しない(scripts/38 の 4 節)。
#
# - `src/cumulant.jl` の `to_moments` の 2 つ目の `ntuple(@inline(p -> …), Val(Q))`
# - `src/kernels.jl` の `open_boundary` の `freg = ntuple(@inline(q -> …), Val(Q))`
#
# 結果(93 ケースの時点): 354 件のうち 36 件が失敗した。残った呼び出しの数:
#
# | ケース | 呼び出し |
# |---|---|
# | D2Q9 Cumulant / CentralMoment(TwoGrid、EsotericPull、乱流モデル、開境界、LearnedCumulant) | `to_moments` の無名関数 9 |
# | D3Q27 Cumulant / CentralMoment(同) | 27 |
# | D3Q19 Regularized 開境界 + 補間 bounce-back(スポンジ付きも) | `open_boundary` の無名関数 19 |
# | D3Q27 Cumulant / CentralMoment 開境界 | 54(両方) |
#
# `to_moments` の 9 と 27 は、PR #132 の前の CUDA の PTX の `call.uni`(D2Q9 Cumulant 9、D3Q27 Cumulant 27、
# #129 の利用者の計測)と同じ数。`open_boundary` の方は D2Q9(Q = 9)では CPU でも inline され、
# 失敗しなかった(Q = 19、27 で見つかる)。

# ## 3. Metal との比較
#
# 同じケースを Metal で流すと(`survey(MetalBackend(); GPUCompiler = Metal.GPUCompiler)`)、CPU では 0 だった
# 所が 1 つ見つかった: D3Q19 の `brinkman_velocity_kernel!` に `brinkman_velocity!` の無名関数
# `ntuple(d -> (u[I, d] *= s; nothing), Val(D))` の呼び出しが 3 回(D = 3 の各成分)残る(D2Q9 では 0)。
# `@inline` で包んで 0 にした(src/porosity.jl)。
#
# CPU(POCL)と Metal では、配列の添字の実装(メソッドの overlay)が違い、inline するかどうかの費用の
# 見積もりも違う。CPU の検査は大きな無名関数(Q 回呼ばれるもの)を確実に見つけるが、境目のものは
# GPU のバックエンドでしか見つからないことがある。そこで同じ検査を GPU のテスト(test/gpu/runtests.jl)
# にも入れた。

# ## 4. まとめ
#
# - CI(GPU なし)では、CPU(POCL)のカーネルを GPUCompiler の IR で調べる検査を QA に入れた
#   (test/qa/runtests.jl の末尾、`Kernel calls (CPU)`、466 件。93 ケースの時点の新しいセッションで約 80 秒)。
# - GPU のテストにも同じ検査を入れた(Metal で 466 件)。GPU では GPUArrays のカーネル(broadcast や
#   `fill!`)もフックに届くので、このパッケージのカーネル(`parentmodule` が LatticeBoltzmann)だけを調べる。
# - CUDA でも、利用者が `LBM_TEST_BACKEND=CUDA` で test/gpu/runtests.jl を流せば同じ検査が走る。
