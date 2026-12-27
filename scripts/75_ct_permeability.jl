# # 実物の岩石の CT 画像の透過率(issue #229)
#
# 二値化済みの画像(0 = 空隙、1 = 固体、uint8、x が最も速く変わる順)を `data/ct/` に置いて使う。画像はライセンスの
# 記載がないため、リポジトリには入れない。
# - Fontainebleau: https://github.com/fkrzikalla/drp-benchmarks の `images/fontainebleau/segmented-exxon.raw.gz` を展開
# - Berea: Imperial College London の "Micro-CT Images and Networks" の Berea sandstone の `Berea.raw`
#
# 流れの向きの前後に `buffer` 層の空間を設け、両端の密度を決めて流す。`k = ν U L / Δp`(U は岩石全体の平均流速)。
# `drive = :force`(既定)では、同じ領域を周期境界と体積力で流す(力は空間の部分にもかかるので `Δp = g (L + 空間)`)。
# 粘性が小さいほど圧力が早く落ち着く。遅い流れで halfway bounce-back の壁なら、TRT の結果は Λ で決まり粘性にはほとんどよらない
# (この画像の 96³ の一部で、ν = 0.02 と 1/6 の差は約 0.3 %)ので、小さい粘性(0.01)で計算する。

using LatticeBoltzmann, Metal, Printf, Statistics

const DATA = joinpath(@__DIR__, "..", "data", "ct")
const ROCKS = (fontainebleau = (file = "fontainebleau_288x288x300.raw", dims = (288, 288, 300), voxel = 7.5e-6),
               berea = (file = "berea_400.raw", dims = (400, 400, 400), voxel = 5.345e-6))
const MILLIDARCY = 9.869233e-16

rock_image(rock) = reshape(read(joinpath(DATA, rock.file)), rock.dims) .!= 0

## 流れの向き `axis` を第1軸へ
turned(image, axis) = axis == 1 ? image : permutedims(image, axis == 2 ? (2, 1, 3) : (3, 1, 2))

function ct_permeability(image; axis = 1, buffer = 20, walled = false, drive = :force, collision = TRT(; ν = 0.01), Δρ = 0.002,
                         T = Float32, backend = MetalBackend(), streaming = EsotericPull(), check = 500, tol = 5e-4, maxsteps = 20_000, verbose = false)
    ν = viscosity(collision)
    rock = turned(image, axis)
    L, n2, n3 = size(rock)
    w = walled ? 1 : 0
    nx = L + 2buffer
    solid = falses(nx, n2 + 2w, n3 + 2w) |> Array
    solid[buffer+1:buffer+L, 1+w:n2+w, 1+w:n3+w] .= rock
    walled && (solid[:, [1, end], :] .= true; solid[:, :, [1, end]] .= true)
    Δp = Δρ / 3
    ## 岩石の中で直線的に下がる密度から始めると、圧力が広がるのを待たずに済む
    ρ0(i) = 1 + Δρ * (0.5 - clamp((i - buffer - 0.5) / L, 0, 1))
    sim = if drive == :pressure
        Simulation(D3Q19(), size(solid); collision, solid, T, backend, streaming, density = (i, j, k) -> ρ0(i),
                   density_bc = (i, j, k) -> solid[i, j, k] ? nothing : i == 1 ? 1 + Δρ / 2 : i == nx ? 1 - Δρ / 2 : nothing)
    else
        Simulation(D3Q19(), size(solid); collision, solid, T, backend, streaming, force = (Δp / nx, 0, 0))
    end
    U, inlet, outlet, done = 0.0, 0.0, 0.0, false
    while !done && sim.nsteps < maxsteps
        step!(sim, check)
        ux = view(velocity(sim), :, 1+w:n2+w, 1+w:n3+w, 1)
        slab(r) = sum(Float32, view(ux, r, :, :)) / (length(r) * n2 * n3)
        new = Float64(slab(buffer+1:buffer+L))
        inlet, outlet = slab(buffer+1:buffer+L÷4), slab(buffer+L-L÷4+1:buffer+L)
        isfinite(new) || error("diverged")
        done = abs(new - U) < tol * abs(new) && abs(inlet - outlet) < 1e-2 * abs(new)   # 流速の変化と、前後での流量の一致
        verbose && (@printf("    %6d steps  k = %.5f voxel²  in-out %+.1e\n", sim.nsteps, ν * new * L / Δp, (inlet - outlet) / new); flush(stdout))
        U = new
    end
    return (; k = ν * U * L / Δp, porosity = count(!, rock) / length(rock), steps = sim.nsteps, imbalance = (inlet - outlet) / U, converged = done, U)
end

function show_result(label, rock, r, t)
    @printf("%-44s k = %7.1f mD  (%.5f voxel²)  porosity %.4f  %6d steps %6.1f s  in-out %+.1e%s\n", label, r.k * rock.voxel^2 / MILLIDARCY,
            r.k, r.porosity, r.steps, t, r.imbalance, r.converged ? "" : "  NOT CONVERGED")
    flush(stdout)
end

function run_case(label, rock, image; kwargs...)
    t = @elapsed r = ct_permeability(image; kwargs...)
    show_result(label, rock, r, t)
    return r
end

## 画像の一部(96³)で、測り方と Λ による違いを見る
function check_method(; n = 96)
    rock = ROCKS.fontainebleau
    image = rock_image(rock)[81:80+n, 81:80+n, 81:80+n]
    run_case("force", rock, image)
    run_case("force, buffer 40", rock, image; buffer = 40)
    run_case("force, side walls", rock, image; walled = true)
    run_case("pressure", rock, image; drive = :pressure)
    for Λ in (1 / 100, 1 / 12, 1 / 4, 1.0, 4.0)
        run_case("Λ = $(round(Λ; digits = 3))", rock, image; collision = TRT(; ν = 0.01, Λ))
    end
end

## 画像全体
function whole(name; axes = 1:3, Λs = (3 / 16,), kwargs...)
    rock = ROCKS[name]
    image = rock_image(rock)
    for axis in axes, Λ in Λs
        run_case("$name $("xyz"[axis]) Λ = $(round(Λ; digits = 4))", rock, image; axis, collision = TRT(; ν = 0.01, Λ), verbose = true, kwargs...)
        GC.gc()
    end
end

## 1ボクセルを m³ 個の格子点に分け、階段状の形そのものの透過率へ近づくかを見る。
## 孔の中の流れが落ち着く時間は m²/ν に比例するので、粘性を m² 倍にしてステップ数を抑える
function check_splitting(name = :fontainebleau; n = 96, corner = 81, ms = 1:3, Λs = (1 / 100, 3 / 16, 1.0))
    rock = ROCKS[name]
    r = corner:corner+n-1
    image = rock_image(rock)[r, r, r]
    for m in ms, Λ in Λs
        run_case("$name $(n)³, $m node(s) per voxel, Λ = $(round(Λ; digits = 4))", merge(rock, (; voxel = rock.voxel / m)),
                 repeat(image; inner = (m, m, m)); buffer = 20m, collision = TRT(; ν = 0.01m^2, Λ), tol = 2e-4)
        GC.gc()
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    check_method()
    for name in (:fontainebleau, :berea)
        whole(name; Λs = (1 / 100, 3 / 16))
        check_splitting(name)
        check_splitting(name; ms = 4, Λs = (1 / 100, 3 / 16))    # 1 件 20〜30 分
    end
    whole(:berea; axes = 1, Λs = (1 / 12, 1 / 4))
    whole(:berea; axes = 1, walled = true)
end

# ## 結果(2026-12-27、Apple M2、Metal、単精度、TRT、`EsotericPull`)。単位は mD
#
# 画像全体、1 ボクセル 1 格子、Λ = 3/16:
#
# | | x | y | z | 平均 |
# |---|---|---|---|---|
# | Fontainebleau | 1549.5 | 1343.7 | 1613.9 | 1502 |
# | 文献の LBM(doi:10.1016/j.cageo.2012.09.008 の結果表) | 1556 | 1328 | 1624 | 1503 |
# | 文献の GeoDict(同上) | 1975 | 1693 | 2073 | 1914 |
# | Berea | 1926.1 | 1832.5 | 1759.8 | 1839 |
# | 文献の LBM(Imperial College London) | 1360 | 1304 | 1193 | 1286 |
#
# Berea の x 方向は Λ で変わる: Λ = 0.01 / 1/12 / 3/16 / 1/4 で 1436.4 / 1754.9 / 1926.1 / 1999.1。側面を壁にすると 1846.1(Λ = 3/16)。
#
# 96³ の一部を、1 ボクセルあたり m³ 個の格子点に分けた場合:
#
# | m | Fontainebleau Λ = 0.01 | 3/16 | 1 | Berea Λ = 0.01 | 3/16 | 1 |
# |---|---|---|---|---|---|---|
# | 1 | 2052 | 2801 | 3673 | 646 | 948 | 1288 |
# | 2 | 1995 | 2381 | 2804 | 634 | 784 | 958 |
# | 3 | 1985 | 2182 | 2467 | 649 | 729 | 845 |
# | 4 | 1996 | 2138 | - | 643 | 700 | - |
#
# Λ = 3/16 の値は細かくするほど下がり、Λ = 0.01 の値はほとんど動かない。1/m の1次式で外挿した極限は、使う点によって
# Fontainebleau が約 1850〜2000、Berea が約 600〜660。1次で収束することは確かめていない。1 ボクセル 1 格子の Λ = 3/16 は、この見積もりより
# 4〜6 割ほど高い。分割の計算では粘性も m² 倍にしている。Fontainebleau の m = 2 で ν を 0.01 にすると 2362(0.04 では 2381)で、差は 0.8 %。
# 極限は「ボクセルの階段状の形」の透過率で、実物の岩石の透過率ではない。
#
# 画像全体を Λ = 0.01 で計算した場合(x / y / z、平均):
# Fontainebleau 963.4 / 826.3 / 1023.0(938)、Berea 1436.4 / 1370.6 / 1303.6(1370)。
