# build123d の部品から流れ計算まで

CADで作った流体領域を、1つのスクリプトで流れ計算まで通す。

1. build123d(Python)で流体領域を作り、領域別のSTLと `geom.json` を書き出す
2. Juliaで読み、ボクセル化して固体節点と流入・流出の節点を決める
3. 流れを計算し、円柱にかかる力を求め、ParaView用のファイルを書く

形状は `python/examples/channel_cylinder.py` の、円柱の入ったチャネル(2.2 × 0.41 × 0.2 m)。
Schäfer-Turek の2次元の問題を奥行き方向に押し出したもので、3次元のベンチマーク(3D-1Z など)
とは寸法が違う。ここでは値の比較はせず、一連の手順が通ることを確かめる。

````julia
using LatticeBoltzmann
using Printf

# リポジトリのルート(このスクリプトの1つ上)
repo() = dirname(@__DIR__)
````

````
repo (generic function with 1 method)
````

## 1. build123d でエクスポート

`uv run` がスクリプトの先頭に書かれた依存(build123d など)を用意して実行する。
`uv` が無ければ、同じスクリプトで作ってあるテスト用のフィクスチャを使う。

````julia
function export_geometry(dir)
    script = joinpath(repo(), "python", "examples", "channel_cylinder.py")
    if Sys.which("uv") === nothing
        @info "uv が見つからないので、フィクスチャを使う"
        return joinpath(repo(), "test", "data", "channel_cylinder")
    end
    run(pipeline(`uv run $script $dir`; stdout = devnull))
    return dir
end
````

````
export_geometry (generic function with 1 method)
````

## 2. 読み込みとボクセル化

格子幅 `h`(CADの長さの単位、ここでは m)を決めると、節点数は形状から決まる。

````julia
function build_simulation(geom; h = 0.01, Re = 20, ū = 0.04, T = Float32, backend = CPU())
    grid = Grid(geom; spacing = h)
    solid = solid_mask(geom, grid)
    inlet, outlet = region_nodes(geom, grid, "inlet"), region_nodes(geom, grid, "outlet")
    D = 0.1 / h                                  # 円柱の直径(格子単位)
    ν = ū * D / Re
    sim = Simulation(D3Q19(), size(grid); collision = TRT(ν = ν), T, backend, solid,
                     # 起動時の圧力波を弱めるため、初期場も流入と同じ一様流にする
                     velocity = (I...) -> (ū, 0, 0),
                     velocity_bc = (I...) -> inlet[I...] ? (ū, 0, 0) : nothing,
                     density_bc = (I...) -> outlet[I...] ? 1 : nothing)
    # 円柱: 中心 (0.2, 0.2) のまわりの固体節点。奥行き方向の両側の壁(z < 0、z > 0.2)は含めない
    body = map(CartesianIndices(solid)) do I
        x = LatticeBoltzmann.position(grid, I)
        solid[I] && hypot(x[1] - 0.2, x[2] - 0.2) < 0.08 && 0 < x[3] < 0.2
    end
    return (; sim, grid, solid, inlet, outlet, body, D, ū, ν)
end
````

````
build_simulation (generic function with 1 method)
````

## 3. 計算と出力

````julia
function run_channel(; h = 0.01, nsteps = 6000, nframes = 4, outdir = mktempdir(), kwargs...)
    geom = read_geometry(export_geometry(joinpath(outdir, "geometry")))
    println(geom)
    s = build_simulation(geom; h, kwargs...)
    @printf("格子 %s、流体節点 %d、流入 %d、流出 %d、円柱の固体節点 %d\n", size(s.grid),
            count(!, s.solid), count(s.inlet), count(s.outlet), count(s.body))
    files, times = String[], Int[]
    for k in 1:nframes
        step!(s.sim, nsteps ÷ nframes)
        push!(files, write_vti(joinpath(outdir, @sprintf("channel_%04d.vti", k)), s.sim; grid = s.grid))
        push!(times, s.sim.nsteps)
        F = wall_force(s.sim, s.body)
        @printf("step %5d  円柱にかかる力 = (%.4e, %.4e, %.4e)\n", s.sim.nsteps, F...)
    end
    pvd = write_pvd(joinpath(outdir, "channel.pvd"), files, times)
    # 流量の収支: 流入と流出の断面で、質量流量(密度 × 流れ方向の速度の和)が合う
    u, ρ = velocity(s.sim), density(s.sim)
    flux(mask, shift) = sum(ρ[I + shift] * u[I + shift, 1] for I in CartesianIndices(mask) if mask[I])
    e1 = CartesianIndex(1, 0, 0)
    qin, qout = flux(s.inlet, e1), flux(s.outlet, -e1)
    F = wall_force(s.sim, s.body)
    # 抗力係数: 基準面積は 直径 × 奥行き(格子単位)
    depth = 0.2 / h
    cd = 2F[1] / (s.ū^2 * s.D * depth)
    @printf("流量: 流入側 %.5f、流出側 %.5f(差 %.2e)\n", qin, qout, (qout - qin) / qin)
    @printf("抗力係数(参考)C_D = %.3f\n", cd)
    println("ParaView 用の出力: ", pvd)
    return (; s..., geom, qin, qout, cd, pvd)
end

channel_result = run_channel()
nothing   # 表示は上の出力だけにする
````

````
CADGeometry("channel_cylinder", 268 triangles, interior = fluid, regions = [inlet::inlet, outlet::outlet, wall::wall])
格子 (222, 43, 22)、流体節点 178800、流入 820、流出 820、円柱の固体節点 1600
step  1500  円柱にかかる力 = (1.1257e+00, 9.0937e-03, -1.0234e-08)
step  3000  円柱にかかる力 = (1.0975e+00, 9.4759e-03, -1.9674e-08)
step  4500  円柱にかかる力 = (1.0930e+00, 9.4194e-03, -1.2747e-08)
step  6000  円柱にかかる力 = (1.0880e+00, 9.3806e-03, 1.6589e-08)
流量: 流入側 33.95171、流出側 34.20119(差 7.35e-03)
抗力係数(参考)C_D = 6.800
ParaView 用の出力: /var/folders/b5/xyftb0b14330_p62cvfpcmlm0000gn/T/jl_VdmKyv/channel.pvd

````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

