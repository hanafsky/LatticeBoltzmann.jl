# # 加熱された円柱: 温度の壁も補間した場合の Nusselt 数(issue #191)
#
# `scripts/67_heated_cylinder.jl`(温度の壁は階段状)と同じ計算を、温度の壁を真の円の位置に置いて
# (`ThermalFlow(sim; shape = …)`)繰り返し、解像度への依存を比べる。定常の Re = 20 が中心で、Re = 10、40 は
# D = 10、20 だけ。組み立て、立ち上げ、平均の取り方は 67 のものをそのまま使う(67 の 1 節より前の部分を
# 読み込む)。
#
# 実行: `julia --project=scripts scripts/82_heated_cylinder_curved_walls.jl [D …]`(D を省くと全部)

let source = read(joinpath(@__DIR__, "67_heated_cylinder.jl"), String)
    include_string(Main, first(split(source, "# ## 1. 階段の周の長さ")), "67_heated_cylinder.jl")
end

Ds = isempty(ARGS) ? [10, 12, 16, 20, 24, 32, 40] : parse.(Int, ARGS)
for D in Ds, Re in (D in (10, 20) ? (20, 10, 40) : (20,))
    r = Base.invokelatest(run_steady, D, Re; thermal_walls = true, GPU...)
    ## `Nu_links` は `nusselt` の既定の面積での値。補間した壁では真の面積(リンクの和)
    @printf("Re %2d  D %2d  Nu %.4f(既定の面積 %.4f)  Bharti %+.2f%%  収支 %+.1e  %d steps  %.0f s\n", Re, D, r.Nu,
            r.Nu_links, 100 * (r.Nu / REF[Re].Bharti - 1), r.balance, r.steps, r.seconds)
    flush(stdout)
end

# ## 結果(Metal の `Float32`)
#
# ```
# Re 20  D 10  Nu 2.4885(既定の面積 2.4647)  Bharti +0.94%  収支 +1.1e-03  24000 steps  26 s
# Re 10  D 10  Nu 1.8869(既定の面積 1.8688)  Bharti +1.32%  収支 -2.7e-04  28000 steps  29 s
# Re 40  D 10  Nu 3.3070(既定の面積 3.2753)  Bharti +0.75%  収支 +2.5e-04  28000 steps  29 s
# Re 20  D 12  Nu 2.4901(既定の面積 2.4719)  Bharti +1.01%  収支 +1.0e-03  28800 steps  33 s
# Re 20  D 16  Nu 2.4851(既定の面積 2.4732)  Bharti +0.80%  収支 +9.5e-04  38400 steps  53 s
# Re 20  D 20  Nu 2.4862(既定の面積 2.4777)  Bharti +0.85%  収支 +8.7e-04  48000 steps  79 s
# Re 10  D 20  Nu 1.8862(既定の面積 1.8797)  Bharti +1.28%  収支 -5.1e-04  56000 steps  89 s
# Re 40  D 20  Nu 3.3030(既定の面積 3.2916)  Bharti +0.62%  収支 +9.3e-05  56000 steps  89 s
# Re 20  D 24  Nu 2.4871(既定の面積 2.4806)  Bharti +0.89%  収支 +7.8e-04  57600 steps  110 s
# Re 20  D 32  Nu 2.4856(既定の面積 2.4814)  Bharti +0.83%  収支 +5.9e-04  76800 steps  224 s
# Re 20  D 40  Nu 2.4855(既定の面積 2.4825)  Bharti +0.82%  収支 +3.8e-04  96000 steps  362 s
# ```
#
# - Re = 20 の値は D = 10〜40 で 2.488 の ±0.1 % に収まる。階段状の壁では 2.4848〜2.5503 とばらついた
#   (D = 80 で 2.4889)。
# - 既定の面積(リンクの和)は D = 10 で πD より 1 % 大きく、D = 40 で 0.1 % 大きい。
# - Bharti らとの差(Re = 20 で +0.8 %)は解像度では縮まない。領域の大きさの影響(67)の方が大きい。
