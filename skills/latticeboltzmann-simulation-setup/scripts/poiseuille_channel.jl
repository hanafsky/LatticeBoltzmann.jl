# # 平行平板間の Poiseuille 流れ(体積力で駆動、周期境界、固体節点の壁)
#
# いちばん小さな検証つきの計算。流れ方向(x)は周期、上下の端の節点を固体にする。
# 壁は固体節点と流体節点の中間(halfway)にあるので、流路幅は `H = ny - 2`、
# 壁からの距離は `y = j - 3/2`。解析解は `u(y) = F y (H - y) / (2ν)`。
#
# 数秒で終わる寸法にしてある。最後に解析解との誤差を確かめる。

using LatticeBoltzmann

nx, ny = 4, 18
H = ny - 2
ν = 0.1
F = 1e-5
wall(i, j) = j == 1 || j == ny

sim = Simulation(D2Q9(), (nx, ny);
                 collision = TRT(ν = ν),   # TRT(Λ = 3/16 の既定)なら壁の位置が τ によらない
                 T = Float64,              # 既定は Float32。解析解と比べるときは Float64
                 force = (F, 0),
                 solid = wall)

# 粘性の時間スケール H²/ν の数倍だけ進めて定常にする。

step!(sim, 8_000)

u = velocity(sim)                        # 形は (nx, ny, 2)
exact(j) = F * (j - 1.5) * (H - (j - 1.5)) / (2ν)
umax = F * H^2 / (8ν)
err = maximum(abs(u[1, j, 1] - exact(j)) for j in 2:ny-1) / umax

# 検査: TRT(Λ = 3/16)の壁は厳密に半格子の位置にあるので、誤差は丸め誤差と収束の残りだけ。
# Mach 数の目安 |u| ≲ 0.1 も満たしている。

err < 1e-3 || error("Poiseuille の誤差が大きすぎます: $err")
umax < 0.1 || error("流速が大きすぎます: $umax")
(; err, umax)
