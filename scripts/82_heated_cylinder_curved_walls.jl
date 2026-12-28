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
