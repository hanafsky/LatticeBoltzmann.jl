# # 分割実行の確かめ方(MPI なし、`LocalExchange`)
#
# `DistributedSimulation` に `comm = LocalExchange()` と `halo = :all` を渡すと、全体を1ブロックのまま、
# 周期の折り返しを halo の交換(自分自身との交換)で置き換えた計算になる。pack / unpack、辺・角、
# 固体節点、`EsotericPull` の偶奇の扱いがすべて通るので、MPI を使わずに分割の仕組みを確かめられる。
# 本番の MPI 実行は references/distributed.md。
#
# 円柱(固体節点)と上下の壁のある、体積力で流す流れ。単一領域の `Simulation` とビット単位で比べる。

using LatticeBoltzmann

nx, ny = 24, 12
solid(i, j) = (i - 7)^2 + (j - 6)^2 <= 5 || j == 1 || j == ny

results = map((TwoGrid(), EsotericPull())) do streaming
    kw = (; collision = TRT(ν = 0.05), T = Float64, streaming, solid, force = (1e-5, 0))
    ref = Simulation(D2Q9(), (nx, ny); kw...)
    dsim = DistributedSimulation(D2Q9(), (nx, ny); comm = LocalExchange(), halo = :all, kw...)
    step!(ref, 50)
    step!(dsim, 50)
    ## `isequal` は 0.0 と -0.0 も区別する(ビット単位の一致)
    same = isequal(gather(velocity, dsim), velocity(ref)) && isequal(gather(density, dsim), density(ref))
    same || error("$(nameof(typeof(streaming))) で単一領域と一致しません")
    nameof(typeof(streaming)) => same
end

# 検査: どちらの streaming でも単一領域と一致した。
results
