# # `ThermalFlow`: 時間のずらし方、16 ビット保存、GPU(issue #191)
#
# scripts/64 の差温キャビティ(Pr = 0.71、左の壁が高温 1、右が低温 0、上下は断熱)を使って、
# `ThermalFlow` の 1 ステップの中の順序が非定常の精度にどう効くかと、組み合わせ(16 ビット保存、
# Metal の GPU)を確かめる。組み立ての関数は scripts/64 と同じもの。

using LatticeBoltzmann
using Printf

const LAT5 = D2Q5()

# ## 1 つのキャビティの組み立て
#
# 正方形の容器の左の壁を高温 `Th = 1`、右の壁を低温 `Tc = 0` に保ち、上下の壁は断熱。
# `Pr = ν/κ`、`Ra = g β ΔT H³ / (ν κ)`。速度の目安 `U₀ = √(gβΔT H)` を与えて `ν` を決める
# (`ν = U₀ H √(Pr/Ra)`、scripts/30 と同じ)。`scaling = :diffusive` では代わりに `ν` を固定する。

function cavity_parameters(Ra, H; Pr = 0.71, U0 = 0.1, ν = nothing)
    ν = ν === nothing ? U0 * H * sqrt(Pr / Ra) : ν
    κ = ν / Pr
    gβ = Ra * ν * κ / H^3          # ΔT = 1
    return (; ν, κ, gβ)
end

wallmask(N) = (i, j) -> i == 1 || i == N || j == 1 || j == N

# `ThermalFlow` 版。`force` は初期温度(熱伝導の解)の浮力で作る(scripts/34 と同じ)
function thermal_cavity(Ra, H; T = Float64, storage = nothing, backend = CPU(), kw...)
    p = cavity_parameters(Ra, H; kw...)
    N = H + 2
    wall = wallmask(N)
    T0(i, j) = 1 - (i - 1.5) / H
    F = zeros(T, N, N, 2)
    F[:, :, 2] .= [wall(i, j) ? 0.0 : p.gβ * (T0(i, j) - 0.5) for i in 1:N, j in 1:N]
    sim = Simulation(D2Q9(), (N, N); T, collision = TRT(ν = p.ν), solid = wall, force = F, storage, backend)
    hot = (i, j) -> i == 1 && 1 < j < N
    cold = (i, j) -> i == N && 1 < j < N
    tf = ThermalFlow(sim; κ = p.κ, Λ = 3 / 16, lattice = LAT5, initial = T0, T_ref = 0.5,
                     gravity = (0, -p.gβ), β = 1,
                     boundaries = (hot => WallTemperature(1.0), cold => WallTemperature(0.0)))
    return tf, hot, cold, p
end

# ## 1. 時間のずらし方と非定常の格子収束
#
# 1 ステップの中で、流れは温度 `T^n` の浮力で進み、温度は進めたあとの速度 `u^{n+1}` で進む。
# Guo の外力は 1 ステップの中央の時刻に効くので、浮力は理想の時刻より半ステップ遅れ、温度は半ステップ
# 先の速度を見る。どちらも Δt の 1 次の誤差だが、定常では消える(scripts/64 の定常の Nu は影響を受けない)。
# 非定常の量で確かめる: 拡散スケーリング(`ν` を格子単位で固定、Δt ∝ Δx²)なら Δt の 1 次は
# Δx² の 2 次になり、空間の誤差と同じ速さで減るはず。
#
# Ra = 10⁴、`ν = 0.01` に固定し、熱伝導の解から始めて同じ無次元時刻 `t κ / H² = 400 κ / 16²`
# (H = 16 で 400 ステップ、H を倍にするごとに 4 倍)での高温の壁の Nu と、流体全体の運動エネルギーの
# 平均(速度を `κ/H` で無次元化)を比べる。

function transient(H; nsteps16 = 400, kw...)
    tf, hot, _, p = thermal_cavity(1e4, H; ν = 0.01, kw...)
    step!(tf, nsteps16 * (H ÷ 16)^2)
    u = velocity(tf.flow) .* (H / p.κ)
    E = sum(abs2, u) / 2 / H^2           # 壁(固体節点)の速度は 0
    return (; Nu = nusselt(tf, hot; L = H, ΔT = 1), E)
end

tr = Dict(H => transient(H) for H in (16, 32, 64, 128))
println("\n非定常(t κ/H² = $(400 * 0.01 / 0.71 / 256))、拡散スケーリング")
for H in (16, 32, 64, 128)
    @printf("  H = %3d: Nu = %.6f, E = %.4f\n", H, tr[H].Nu, tr[H].E)
end
for q in (:Nu, :E)
    d1 = getproperty(tr[16], q) - getproperty(tr[32], q)
    d2 = getproperty(tr[32], q) - getproperty(tr[64], q)
    d3 = getproperty(tr[64], q) - getproperty(tr[128], q)
    @printf("  %s: 差の比 %.2f, %.2f\n", q, d1 / d2, d2 / d3)
end

# ## 2. 16 ビット保存
#
# 流れの分布を 16 ビットで保存すると、弱い体積力で駆動される遅い流れでは精度が落ちる
# (`latticeboltzmann-quickstart` の "16-bit storage")。自然対流はその種類なので、Ra = 10⁴、H = 64 の
# 定常の Nu を `Float32` の保存と比べる(温度の `ScalarField` は常に `Float32`)。

for storage in (nothing, Float16, FP16S, FP16C)
    let (tf, hot, _, _) = thermal_cavity(1e4, 64; T = Float32, storage)
        step!(tf, 60_000)
        @printf("  保存 %-8s: Nu = %.5f\n", storage === nothing ? "Float32" : string(nameof(storage)),
                nusselt(tf, hot; L = 64, ΔT = 1))
    end
end

# ## 3. GPU(Metal)
#
# 同じ計算を Apple M2 の GPU(Metal、`Float32`)で行い、CPU の `Float32` と比べる。浮力はカーネルで
# デバイスの配列に書くので、ステップの間にホストとの転送は無い。1 ステップに流れ、温度、浮力(温度の
# 計算と同じカーネル)、流れの速度の 4 つのカーネルを順に起動して待つので、小さな格子では起動の時間で
# 決まる。速さは H = 512 で測る。

using Metal
if Metal.functional()
    let (tg, hg, _, _) = thermal_cavity(1e4, 64; T = Float32, backend = MetalBackend()),
        (tc, hc, _, _) = thermal_cavity(1e4, 64; T = Float32)
        step!(tg, 5000)
        step!(tc, 5000)
        @printf("  H = 64、5000 ステップ: Nu は Metal %.7f、CPU %.7f、温度の差の最大 %.1e\n",
                nusselt(tg, hg; L = 64, ΔT = 1), nusselt(tc, hc; L = 64, ΔT = 1),
                maximum(abs, temperature(tg) .- temperature(tc)))
    end
    for backend in (MetalBackend(), CPU())
        let (tf, _, _, _) = thermal_cavity(1e4, 512; T = Float32, backend)
            step!(tf, 10)
            t = @elapsed step!(tf, 500)
            @printf("  H = 512、%-12s: %.1f ms/ステップ、%.0f MLUPS(流れの節点で数える)\n",
                    nameof(typeof(backend)), 1000t / 500, 514^2 * 500 / t / 1e6)
        end
    end
end

# ## 結果(Apple M2、CPU 4 スレッドと Metal)
#
# 1. 非定常(t κ/H² = 0.022、拡散スケーリング):
#
#    | H   | Nu(高温) | 運動エネルギー E |
#    |-----|----------|------------------|
#    | 16  | 1.226049 | 103.1343         |
#    | 32  | 1.209797 | 103.5331         |
#    | 64  | 1.205892 | 103.6581         |
#    | 128 | 1.204924 | 103.6918         |
#
#    差の比は Nu で 4.16、4.03、E で 3.19、3.72。2 次収束で、浮力と温度の半ステップのずれ(Δt の 1 次)は
#    拡散スケーリングでは Δx² の誤差として空間の誤差と同じ速さで減る。
#
# 2. 16 ビット保存(Ra = 10⁴、H = 64、60000 ステップ): Nu は `Float32` 保存で 2.24648、`Float16` で
#    2.24572(−0.03%)、`FP16S` で 2.23508(−0.51%)、`FP16C` で 2.24956(+0.14%)。弱い浮力で動く遅い流れ
#    なので `FP16S` のずれが目立つ。使うなら `Float32` 保存と比べてから。
#
# 3. Metal: H = 64、5000 ステップで CPU の `Float32` とビット単位で一致(温度の差の最大 0)。H = 512 で
#    1 ステップ 1.6 ms(166 MLUPS)、CPU(4 スレッド)は 1.9 ms(136 MLUPS)。1 ステップに 4 つのカーネルを
#    起動して待つので、小さな格子では起動の時間で決まる(H = 64 では CPU の方が速い)。
#
# 上の数字は温度の原点の修正(scripts/69: `ThermalFlow` は `T - T_ref` を移流する)の前のもの。
# `T_ref = 0.5` なので移流する量が `T` から `T - 0.5` に変わり、Nu は相対 1e-6 程度動く
# (scripts/64 の Ra = 10⁴、H = 32 で 2.254020 → 2.254023)。表の桁と結論は変わらない見込み。
