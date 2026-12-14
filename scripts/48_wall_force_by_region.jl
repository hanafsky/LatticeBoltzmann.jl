# # 48. CAD の領域名で物体にかかる力を求める(issue #151)
#
# `wall_force(sim, geom, grid, name)` は、補間 bounce-back の各壁リンクが最初に交わる三角形の領域で
# リンクを分け、その領域のリンクだけで運動量交換を合計する。ここでは
#
# 1. 円柱の流路(`test/data/channel_cylinder`、円柱を `cylinder` という壁の領域として書き出し直したもの)で、
#    名前による力と、チュートリアルの座標の条件によるマスクの力を比べる
# 2. どのリンクが違うのかを数える(円柱が側壁 z = 0, 0.2 に接する所)
# 3. 全領域の合計と、全 solid 節点の力の一致
#
# を確かめる。

using LatticeBoltzmann
using LatticeBoltzmann: position, velocities, upstream, SOLID, FLUID, opposite
using Printf

repo() = normpath(joinpath(@__DIR__, ".."))
geom = read_geometry(joinpath(repo(), "test", "data", "channel_cylinder"))

# ## 1. 名前による力とマスクによる力
#
# チュートリアルと同じ設定(h = 0.02、Re = 20)。補間あり・なしの両方。

function setup(h; interpolated = true, T = Float64)
    grid = Grid(geom; spacing = h)
    solid = solid_mask(geom, grid)
    inlet, outlet = region_nodes(geom, grid, "inlet"), region_nodes(geom, grid, "outlet")
    ū = 0.04
    D = 0.1 / h
    ν = ū * D / 20
    sim = Simulation(D3Q19(), size(grid); T, collision = TRT(ν = ν), shape = geom, grid, interpolated,
                     velocity = (I...) -> (ū, 0, 0),
                     velocity_bc = (I...) -> inlet[I...] ? (ū, 0, 0) : nothing,
                     density_bc = (I...) -> outlet[I...] ? 1 : nothing)
    body = map(CartesianIndices(solid)) do I
        x = position(grid, I)
        solid[I] && hypot(x[1] - 0.2, x[2] - 0.2) < 0.08 && 0 < x[3] < 0.2
    end
    return (; sim, grid, body, ū, D, depth = 0.2 / h)
end

results = map((true, false)) do interpolated
    s = setup(0.02; interpolated)
    step!(s.sim, 2000)
    cyl = wall_links(s.sim, geom, s.grid, "cylinder")
    wall = wall_links(s.sim, geom, s.grid, "wall")
    Fc, Fm = wall_force(s.sim, cyl), wall_force(s.sim, s.body)
    Fw, Fall = wall_force(s.sim, wall), wall_force(s.sim, issolid(s.sim))
    cd(F) = 2F[1] / (s.ū^2 * s.D * s.depth)
    @printf("interpolated = %-5s  C_D(name) = %.4f  C_D(mask) = %.4f  rel.diff = %.2e\n",
            interpolated, cd(Fc), cd(Fm), (Fc[1] - Fm[1]) / Fm[1])
    @printf("   cylinder + wall - all solid = %s (|F_all| = %.3e)\n", string(Fc + Fw - Fall), maximum(abs, Fall))
    (; s, cyl, wall, Fc, Fm)
end
nothing #hide

# ## 2. どのリンクが違うか
#
# マスクのリンク(流体節点から body の solid 節点へ)と、名前のリンクを集合として比べる。

function linkset(w::WallLinks)
    S = Set{Tuple{CartesianIndex{3},Int}}()
    for (I, b) in zip(w.nodes, w.dirs), q in 2:19
        (b >> (q - 1)) & 1 == 1 && push!(S, (I, q))
    end
    return S
end
function linkset(sim, body)
    c = velocities(sim.lattice)
    flags = Array(sim.flags)
    S = Set{Tuple{CartesianIndex{3},Int}}()
    for I in CartesianIndices(flags)
        flags[I] == FLUID || continue
        for q in 2:19
            J = upstream(I, c[q], size(flags))
            flags[J] == SOLID && body[J] && push!(S, (I, q))
        end
    end
    return S
end

let r = results[1]
    A, B = linkset(r.cyl), linkset(r.s.sim, r.s.body)
    onlyname, onlymask = setdiff(A, B), setdiff(B, A)
    @printf("links: name %d, mask %d, common %d, only by name %d, only by mask %d\n",
            length(A), length(B), length(A ∩ B), length(onlyname), length(onlymask))
    ## 名前のみのリンクの、流体節点の z 座標と、行き先の solid 節点の z 座標
    c = velocities(D3Q19())
    zs = sort(unique([(round(position(r.s.grid, I)[3]; digits = 3),
                       round(position(r.s.grid, upstream(I, c[q], size(r.s.grid)))[3]; digits = 3))
                      for (I, q) in onlyname]))
    println("only by name: (z of fluid node, z of solid node) = ", zs)
    ## 名前のみのリンクだけの力
    F = zeros(3)
    sim = r.s.sim
    f, flags, qw = Array(sim.f), Array(sim.flags), Array(sim.qw)
    for (I, q) in onlyname
        fl = LatticeBoltzmann.pull_interpolated(f, flags, qw, sim.lattice, I)
        o = opposite(q)
        F .+= (f[I, o] + fl[q]) .* c[o]
    end
    @printf("force of the links only by name: %s, F_name - F_mask = %s\n", string(F), string(r.Fc - r.Fm))
end

# ## 3. 細かい格子(h = 0.01)での差

let s = setup(0.01)
    step!(s.sim, 3000)
    Fc, Fm = wall_force(s.sim, geom, s.grid, "cylinder"), wall_force(s.sim, s.body)
    @printf("h = 0.01: F_x(name) = %.6e, F_x(mask) = %.6e, rel.diff = %.2e\n", Fc[1], Fm[1], (Fc[1] - Fm[1]) / Fm[1])
    t = @elapsed wall_links(s.sim, geom, s.grid, "cylinder")
    w = wall_links(s.sim, geom, s.grid, "cylinder")
    t2 = @elapsed wall_force(s.sim, w)
    t3 = @elapsed wall_force(s.sim, s.body)
    @printf("time: wall_links %.3f s, wall_force(links) %.4f s, wall_force(mask) %.4f s\n", t, t2, t3)
    println(w)
end

# ## 4. チュートリアルの表(scripts/31 の `cad_study`)を名前による力で計算し直す
#
# scripts/31 の `cad_channel` と同じ設定(Float32、Metal、4 回の通過時間、halfway は `solid` のみ、
# 補間ありは `shape = geom`)で、マスクによる C_D と名前による C_D を並べる。マスクの値が
# チュートリアルの表(5.4770 / 5.7461、6.7782 / 6.6525、6.7790 / 6.7041)を再現すれば、差は力の定義だけ。

using Metal
gpu_backend() = Metal.functional() ? MetalBackend() : CPU()

function cad_channel_both(h; interpolated = true, flowthroughs = 4, T = Float32, backend = gpu_backend(),
                          Re = 20, ū = 0.04, samples = 8)
    grid = Grid(geom; spacing = h)
    solid = solid_mask(geom, grid)
    inlet, outlet = region_nodes(geom, grid, "inlet"), region_nodes(geom, grid, "outlet")
    D = 0.1 / h
    ν = ū * D / Re
    walls = interpolated ? (; shape = geom, grid) : (; solid)
    sim = Simulation(D3Q19(), size(grid); collision = TRT(ν = ν), T, backend, walls...,
                     velocity = (I...) -> (ū, 0, 0),
                     velocity_bc = (I...) -> inlet[I...] ? (ū, 0, 0) : nothing,
                     density_bc = (I...) -> outlet[I...] ? 1 : nothing)
    body = map(CartesianIndices(solid)) do I
        x = position(grid, I)
        solid[I] && hypot(x[1] - 0.2, x[2] - 0.2) < 0.08 && 0 < x[3] < 0.2
    end
    cylinder = wall_links(sim, geom, grid, "cylinder")
    depth = 0.2 / h
    nsteps = round(Int, flowthroughs * size(grid, 1) / ū)
    cd(F) = 2F[1] / (ū^2 * D * depth)
    hname, hmask = Float64[], Float64[]
    for _ in 1:samples
        step!(sim, nsteps ÷ samples)
        push!(hname, cd(wall_force(sim, cylinder)))
        push!(hmask, cd(wall_force(sim, body)))
    end
    return (; h, interpolated, grid, cd_name = hname[end], cd_mask = hmask[end],
            change = abs(hname[end] - hname[end-1]), nsteps = sim.nsteps)
end

function cad_study_both(hs)
    for h in hs, interpolated in (false, true)
        t = @elapsed r = cad_channel_both(h; interpolated)
        @printf("h = %.3f  %-12s  grid %-14s  C_D(mask) = %.4f  C_D(name) = %.4f  (%+.2f %%, last change %.1e, %.0f s)\n",
                h, interpolated ? "interpolated" : "halfway", string(size(r.grid)), r.cd_mask, r.cd_name,
                100 * (r.cd_name / r.cd_mask - 1), r.change, t)
    end
end

cad_study_both((0.02, 0.01))

# h = 0.005 は 1 ケース 200〜250 秒かかるので、ノートの書き出しでは流さない。
# `cad_study_both((0.005,))` を別に流した結果(Apple M2、Metal、Float32):
#
# ```
# h = 0.005  halfway       grid (442, 84, 42)   C_D(mask) = 6.7790  C_D(name) = 6.7920  (+0.19 %, last change 1.4e-05, 201 s)
# h = 0.005  interpolated  grid (442, 84, 42)   C_D(mask) = 6.7041  C_D(name) = 6.7182  (+0.21 %, last change 1.6e-05, 250 s)
# ```
#
# ## まとめ
#
# - マスクによる C_D は、チュートリアルの表(scripts/31)を全桁で再現した。名前による C_D との差は、
#   力の定義の違いだけ。
# - 名前による力は、マスクのリンクをすべて含み、さらに円柱が側壁に接する所の斜めのリンク
#   (z = h/2 の流体節点から z = -h/2 の外側の solid 節点へ、または z = 0.2 側の対称な所)を含む。
#   これらのリンクは側壁より先に円柱の面と交わるので、補間 bounce-back でもその壁は円柱として扱われている。
#   差の力は、これらのリンクの運動量交換と丸め誤差まで一致した。
# - 差は h = 0.02 で 1.2〜1.4 %、0.01 で 0.4〜0.5 %、0.005 で 0.2 %(およそ h に比例。側壁の角の
#   リンクの数は周長 / h、全体のリンクの数は周長 × 奥行き / h² に比例するので、比は h / 奥行き)。
# - 全領域(cylinder + wall)の合計は、全 solid 節点の力と丸め誤差(1e-15)まで一致した。
# - `wall_links` の構築は h = 0.01(222×43×22)で 0.04 秒。`wall_force(sim, links)` は全節点を走査しない
#   ので、マスクによる力より速い。
