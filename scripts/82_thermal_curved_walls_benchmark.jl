# # 温度の補間した壁の速さ(issue #191)
#
# `ScalarField` の 1 ステップの速さ(MLUPS)と結果のチェックサムを測る。`shape` を使わない場合は、変更の前後の
# コード(別の作業ツリー)で交互に走らせて比べ、チェックサムが一致することも確かめる。`shape` に対応した
# コードでは、同じ円・球で halfway の壁と補間した壁も比べる。
#
# 実行: `julia -t 3 --project=scripts scripts/82_thermal_curved_walls_benchmark.jl`

using LatticeBoltzmann, Printf

function mlups(f, nsteps; rounds = 5)
    step!(f, 5)
    best = minimum(1:rounds) do _
        t = time_ns()
        step!(f, nsteps)
        (time_ns() - t) / 1e9
    end
    return prod(size(f)) * nsteps / best / 1e6
end

ball(dims) = Sphere(dims ./ 2, dims[1] / 4)
wallT(dims) = (I...) -> 1.0
for (lattice, dims, n) in ((D2Q5(), (512, 512), 60), (D3Q7(), (96, 96, 96), 20)), T in (Float32, Float64)
    solid = solid_mask(ball(dims), Grid(dims))
    κnode = [0.05 + 0.01 * sin(I[1]) for I in CartesianIndices(dims)]
    base = (; T, initial = (I...) -> 0.1 * sin(I[1] / 5), velocity = ntuple(d -> d == 1 ? 0.05 : 0.0, length(dims)))
    cases = Any["壁の条件なし" => (; κ = 0.05, solid), "halfway" => (; κ = 0.05, solid, wall_value = wallT(dims)),
                "halfway、κ は節点ごと" => (; κ = κnode, Λ = 1 / 4, solid, wall_value = wallT(dims))]
    isdefined(LatticeBoltzmann, :ScalarWallLinks) && append!(cases, [
        "補間" => (; κ = 0.05, shape = ball(dims), wall_value = wallT(dims)),
        "補間、κ は節点ごと" => (; κ = κnode, Λ = 1 / 4, shape = ball(dims), wall_value = wallT(dims))])
    for (name, kw) in cases
        f = ScalarField(lattice, dims; base..., kw...)
        v = mlups(f, n)
        @printf("%s %s %-24s %7.1f MLUPS  %016x\n", nameof(typeof(lattice)), T, name, v, hash(scalar(f), hash(boundary_flux(f))))
    end
end

# ## 結果(Apple M2、3 スレッド、変更の前後を交互に 3 回)
#
# `shape` を使わない 12 通りのチェックサム(`scalar` と `boundary_flux`)は、変更の前後ですべて一致した。
# 速さ(MLUPS、3 回の中央値)。前 → 後、同じ形の補間した壁:
#
# | 格子、精度 | 条件なし | halfway | 補間 | 節点ごとの κ | 同、補間 |
# |------------|----------|---------|------|--------------|----------|
# | D2Q5 512²、Float32 | 587 → 583 | 413 → 416 | 379 | 404 → 397 | 384 |
# | D2Q5 512²、Float64 | 215 → 202 | 231 → 234 | 221 | 217 → 218 | 212 |
# | D3Q7 96³、Float32  | 317 → 316 | 282 → 282 | 268 | 270 → 270 | 255 |
# | D3Q7 96³、Float64  | 131 → 133 | 107 → 109 | 104 | 158 → 154 | 151 |
#
# ほかの計算も走っている機械なので、数 % のばらつきがある。補間した壁の追加の時間は 2〜9 %。
