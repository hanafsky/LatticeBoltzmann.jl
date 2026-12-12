# lid-driven cavity の長時間の不安定(issue #83)

D2Q9、N = 32、Re = 100、lid の速度 U = 0.1 の cavity が約 11 万ステップで発散していた。
原因は、動く壁の bounce-back の補正 `6 w_q ρ_w (c_q·u_w)` の壁の密度 `ρ_w` に、その節点に
入ってくる分布の和(節点の密度)を使っていたことだった。このノートでは

1. 発散を再現し、成長するモードの形と時間方向の振る舞いを測る
2. 質量の収支を節点ごとに確かめる
3. 条件(格子、U、Re、衝突演算子、streaming、精度、lid の速度分布、Couette、D3Q19)を振る
4. 壁の密度の取り方を3通り比べ、仕組みを確かめる

の順に調べる。修正後の `src/` は基準の密度 `ρ_w = 1` を使う。

修正前の振る舞いを再現するため、このノートでは補正の関数 `wall_correction` をセッションの中で
定義し直し、壁の密度の取り方を `WALL_RHO[]` で切り替える(`src/` は変えない)。

- `:local`: その節点に入ってくる補正前の分布の和 `1 + Σ fl`。**修正前の実装**
- `:prev`: 前のステップの衝突後の分布の和 `1 + Σ f[I, :]`(前のステップの節点の密度。
  `TwoGrid` でだけ有効。`EsotericPull` では `:local` と同じになる)
- `:one`: 基準の密度 1。**修正後の実装**(`src/kernels.jl` の `wall_correction`)と同じ

````julia
using LatticeBoltzmann
using Printf

const WALL_RHO = Ref(:one)

@eval LatticeBoltzmann @inline function wall_correction(fl::NTuple{Q,T}, flags, u::AbstractArray{T},
                                                        lat::AbstractLattice{D,Q},
                                                        I::CartesianIndex{D}) where {T,D,Q}
    c = velocities(lat)
    w = weights(lat, T)
    sz = size(flags)
    ρ = $(WALL_RHO)[] === :one ? one(T) : 1 + tuplesum(fl)
    return ntuple(Val(Q)) do q
        @inline
        J = upstream(I, c[q], sz)
        @inbounds if flags[J] != SOLID
            fl[q]
        else
            cu = sdot(c[q], node_velocity(u, J, T))
            cu == 0 ? fl[q] : fl[q] + 6 * w[q] * ρ * cu
        end
    end
end

@eval LatticeBoltzmann @inline function pull(f, flags, u, lat::AbstractLattice{D,Q},
                                             I::CartesianIndex{D}) where {D,Q}
    fl = pull(f, flags, lat, I)
    $(WALL_RHO)[] === :prev || return wall_correction(fl, flags, u, lat, I)
    T = eltype(fl)
    c = velocities(lat)
    w = weights(lat, T)
    sz = size(flags)
    ρ = node_density(f, I, Val(Q))
    return ntuple(Val(Q)) do q
        @inline
        J = upstream(I, c[q], sz)
        @inbounds if flags[J] != SOLID
            fl[q]
        else
            cu = sdot(c[q], node_velocity(u, J, T))
            cu == 0 ? fl[q] : fl[q] + 6 * w[q] * ρ * cu
        end
    end
end
````

````
pull (generic function with 6 methods)
````

指定した壁の密度の取り方で `f()` を実行する。

````julia
with_wall_rho(f, mode) = (WALL_RHO[] = mode; try f() finally WALL_RHO[] = :one end)
````

````
with_wall_rho (generic function with 1 method)
````

## 設定

一辺が流体節点 N 個の正方 cavity を固体節点で囲み、上辺の固体節点(隅も含む)に壁の速度を与える。
`lid(i, n)` で lid に沿った速度の分布を変えられる。Re = U N / ν。

````julia
function cavity(N; Re = 100, U = 0.1, collision = TRT(ν = U * N / Re), T = Float64,
                streaming = TwoGrid(), lid = (i, n) -> (U, 0))
    n = N + 2
    wall = (i, j) -> i == 1 || i == n || j == 1 || j == n
    wv = (i, j) -> j == n ? lid(i, n) : (0, 0)
    return Simulation(D2Q9(), (n, n); collision, T, streaming, solid = wall, wall_velocity = wv)
end

fluidmask(sim) = .!issolid(sim)
mass(sim) = sum(Float64, density(sim)[fluidmask(sim)])
````

````
mass (generic function with 1 method)
````

流体節点の速度の全成分と密度を並べたベクトル(2次元・3次元共通)。

````julia
fieldvec(sim) = (m = fluidmask(sim); u = velocity(sim);
                 vcat((selectdim(u, ndims(u), d)[m] for d in 1:size(u, ndims(u)))..., density(sim)[m]))

function diagnostics(sim)
    ρ, u = density(sim), velocity(sim)
    m = fluidmask(sim)
    ke = sum(0.5 .* ρ[m] .* (u[:, :, 1][m] .^ 2 .+ u[:, :, 2][m] .^ 2))
    return (; mass = mass(sim), ke, umax = maximum(abs, [u[:, :, 1][m]; u[:, :, 2][m]]))
end
````

````
diagnostics (generic function with 1 method)
````

## 1. 再現

修正前の実装(`:local`)で、N = 32、Re = 100、U = 0.1、TRT(Λ = 3/16)、Float64 を進める。
質量は流体節点の密度の和から節点数を引いたもの、`umax/U` は流体節点の速度の成分の絶対値の最大。

````julia
with_wall_rho(:local) do
    sim = cavity(32)
    println("  ステップ  質量-N²     運動エネルギー  umax/U")
    while sim.nsteps < 120_000
        step!(sim, 8000)
        d = diagnostics(sim)
        @printf("  %7d  %10.2e  %13.6e  %.4f\n", sim.nsteps, d.mass - 32^2, d.ke, d.umax / 0.1)
        isfinite(d.ke) || break
    end
end
````

````
  ステップ  質量-N²     運動エネルギー  umax/U
     8000    2.27e-13   3.277981e-01  0.9044
    16000    2.27e-13   3.278015e-01  0.9045
    24000    2.27e-13   3.278100e-01  0.9049
    32000    6.82e-13   3.278376e-01  0.9059
    40000    4.55e-13   3.279460e-01  0.9084
    48000    9.09e-13   3.284619e-01  0.9145
    56000    9.09e-13   3.312907e-01  0.9293
    64000    1.14e-12   3.488910e-01  0.9649
    72000    6.82e-13   4.961573e-01  1.6853
    80000    6.82e-13   1.881424e+00  2.4139
    88000    6.82e-13   6.422849e+00  3.0105
    96000    9.09e-13   1.458777e+01  3.7039
   104000    4.55e-13   2.642706e+01  4.5476
   112000         NaN            NaN  NaN

````

運動エネルギーは最初の数千ステップで定常値(0.3278)に近づいたあと、ゆっくり増え続け、
6万ステップ付近から目に見えて増えて、約11万ステップで NaN になる。その間、質量は丸め誤差の
範囲で保たれている(lid の速度が隅まで一様なこの設定では。2節を参照)。

## 成長するモードの時間方向の振る舞いと形

定常解はほぼ動かないので、成長の途中の連続する1ステップの差 `d₁ = x(t+1) - x(t)`、
`d₂ = x(t+2) - x(t+1)` は成長するモードが占める。その相関と大きさの比から、モードの固有値の
符号と大きさがわかる。

````julia
function step_parity(sim, t1)
    step!(sim, t1 - sim.nsteps)
    a = fieldvec(sim); step!(sim, 1)
    b = fieldvec(sim); step!(sim, 1)
    c = fieldvec(sim)
    d1, d2 = b .- a, c .- b
    return (; corr = sum(d1 .* d2) / sqrt(sum(abs2, d1) * sum(abs2, d2)),
            ratio = sqrt(sum(abs2, d2) / sum(abs2, d1)))
end

with_wall_rho(:local) do
    for t1 in (20_000, 40_000, 60_000)
        r = step_parity(cavity(32), t1)
        @printf("  t = %6d: 相関 %.10f  |d₂|/|d₁| = %.7f\n", t1, r.corr, r.ratio)
    end
end
````

````
  t =  20000: 相関 -1.0000000000  |d₂|/|d₁| = 1.0001140
  t =  40000: 相関 -1.0000000000  |d₂|/|d₁| = 1.0001140
  t =  60000: 相関 -0.9999999996  |d₂|/|d₁| = 1.0001140

````

相関は -1、大きさの比は 1.000114 で、時刻によらない。成長するモードは**1ステップごとに符号が
変わり**(固有値 λ ≈ -1.000114)、振幅が1ステップあたり 1.14e-4 の率で増える。倍になるのに
約6千ステップかかる。

モードの形を見る。1ステップの差を、流体節点ごとに最大値で割って -9〜9 の整数で表示する
(上の行が lid に接する節点。両端の 0 の列と行は固体節点)。

````julia
function showmap(a)
    s = maximum(abs, a)
    for j in size(a, 2):-1:1
        println(join((@sprintf("%3d", round(Int, 9 * a[i, j] / s)) for i in axes(a, 1)), ""))
    end
end

with_wall_rho(:local) do
    sim = cavity(32)
    step!(sim, 60_000)
    ρ1, u1 = copy(density(sim)), copy(velocity(sim))
    step!(sim, 1)
    ρ2, u2 = density(sim), velocity(sim)
    println("密度の1ステップの差(上8行)")
    showmap((ρ2 .- ρ1)[:, end-7:end])
    println("x 方向の速度の1ステップの差(上8行)")
    showmap((u2 .- u1)[:, end-7:end, 1])
    dρ = abs.(ρ2 .- ρ1)
    println("密度の差の最大の位置 ", Tuple(argmax(dρ)), "(lid は j = 34、右の壁は i = 34)")
    du = sqrt.((u2[:, :, 1] .- u1[:, :, 1]) .^ 2 .+ (u2[:, :, 2] .- u1[:, :, 2]) .^ 2)
    println("速度の差の最大の位置 ", Tuple(argmax(du)))
    # 上半分と下半分での大きさ
    m = fluidmask(sim)
    top, bottom = 18:34, 1:17
    @printf("密度の差の2乗和の割合: 上半分 %.3f、下半分 %.3f\n",
            sum(abs2, dρ[:, top]) / sum(abs2, dρ), sum(abs2, dρ[:, bottom]) / sum(abs2, dρ))
end
````

````
密度の1ステップの差(上8行)
  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
  0  0 -1  2 -3  3 -4  4 -4  5 -5  5 -5  5 -6  6 -6  6 -6  6 -6  7 -7  7 -7  7 -7  8 -8  9 -9  7 -2  0
  0  0 -1  2 -3  3 -4  4 -4  5 -5  5 -5  6 -6  6 -6  6 -6  7 -7  7 -7  7 -7  8 -8  8 -8  7 -5  2  0  0
  0  0  0  0 -1  1 -2  2 -2  3 -3  3 -3  4 -4  4 -4  5 -5  5 -5  5 -5  5 -5  6 -5  5 -4  2  1 -2  1  0
  0  0  0  0  0  0 -1  1 -2  2 -2  3 -3  3 -3  4 -4  4 -4  5 -5  5 -5  5 -5  5 -4  4 -2  0  1 -1  0  0
  0  0  0  0  0  0  0  1 -1  1 -2  2 -2  2 -3  3 -3  4 -4  4 -4  4 -4  4 -4  4 -3  2  0 -1  1 -1  0  0
  0  0  0  0  0  0  0  0  0  1 -1  1 -2  2 -2  2 -3  3 -3  3 -3  3 -3  3 -2  2 -1  0  1 -2  1 -1  0  0
  0  0  0  0  0  0  0  0  0  0  0  1 -1  1 -1  1 -2  2 -2  2 -2  2 -2  1 -1  0  1 -2  2 -2  1 -1  0  0
x 方向の速度の1ステップの差(上8行)
  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0
  0  0  0  0 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  2 -3  5 -9  0
  0  1 -1  1 -1  1 -1  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0  0 -1  1 -1  1 -1  2 -3  4 -5  0
  0  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -2  2 -3  4 -4  0
  0  2 -2  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  2 -2  3 -3  3 -3  0
  0  2 -2  2 -2  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  2 -2  2 -3  3 -3  3 -3  0
  0  2 -2  2 -2  2 -2  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  1 -1  2 -2  2 -2  3 -3  3 -3  2 -2  0
  0  2 -2  2 -2  2 -2  2 -2  1 -1  1 -1  1 -1  1 -1  1 -1  2 -2  2 -2  2 -2  2 -2  3 -3  2 -2  2 -2  0
密度の差の最大の位置 (31, 33)(lid は j = 34、右の壁は i = 34)
速度の差の最大の位置 (33, 33)
密度の差の2乗和の割合: 上半分 0.965、下半分 0.035

````

密度の差は x 方向に1節点ごとに符号が変わる縞で(y 方向には符号が変わらない)、lid の近くの上半分に広がり、
lid の下流側の隅(右上)の近くで最も大きい。速度の差も右上の隅で最も大きい。
x 方向に1格子ごと、時間方向に1ステップごとに符号が変わる、格子の尺度のモードで、
物理的な流れの不安定(Re = 100 の cavity は定常に向かう)ではない。

## 2. 質量の収支

動く壁の補正が節点 `I` に加える質量は、lid から入ってくる3方向の補正の和
`Σ_q 6 w_q ρ_w (c_q·u_w)`。lid の節点 `i` の速度を `u(i)` とすると、lid に接する流体節点 `i` では
斜めの2方向(c = (1,-1) は `i-1` から、c = (-1,-1) は `i+1` から)が残り、
`S_i = 6 w_d ρ_w,i (u(i-1) - u(i+1))`(`w_d = 1/36`)。

- lid の速度が隅の固体節点まで一様なら、節点ごとに `S_i = 0`。
- 一様でないと節点ごとにはゼロにならない。`ρ_w` が定数なら lid に沿った和は隣どうしで打ち消し合い、
  両端の項 `u(1) + u(2) - u(n-1) - u(n)` だけが残る(対称な lid ではゼロ)。`ρ_w` が節点の密度だと
  打ち消し合わず、和は `ρ_w` の左右の差に比例する。cavity の右上の隅は淀み点で圧力が高い。

lid の両端の流体節点1つずつの速度を止めた cavity(下の `lidcorner(1)`)で、補正が使う密度から
見積もった1ステップあたりの質量の増加 `Σ S_i` と、実際の質量の変化を比べる。

````julia
U1 = 0.1
lidcorner(k) = (i, n) -> (i <= 1 + k || i >= n - k) ? (0, 0) : (U1, 0)
smoothlid(p) = (i, n) -> (x = (i - 1.5) / (n - 2); (U1 * max(0.0, 1 - (2x - 1)^p), 0))

function mass_budget(mode, lid; N = 32, t1 = 20_000)
    with_wall_rho(mode) do
        sim = cavity(N; lid)
        step!(sim, t1)
        n = N + 2
        uw = [lid(i, n)[1] for i in 1:n]
        # 修正前の補正が使う密度: 次のステップでこの節点に入ってくる、補正前の分布の和
        incoming(i) = 1 + sum(LatticeBoltzmann.pull(sim.f, sim.flags, sim.lattice, CartesianIndex(i, n - 1)))
        ρw(i) = mode === :one ? 1.0 : incoming(i)
        predicted = sum(6 / 36 * ρw(i) * (uw[i-1] - uw[i+1]) for i in 2:n-1)
        m0 = mass(sim)
        step!(sim, 1)
        (; predicted, measured = mass(sim) - m0)
    end
end

for mode in (:local, :one)
    r = mass_budget(mode, lidcorner(1))
    @printf("  %-6s 見積もり %.4e、実測 %.4e(1ステップあたり)\n", mode, r.predicted, r.measured)
end
````

````
  local  見積もり 2.5316e-04、実測 2.5316e-04(1ステップあたり)
  one    見積もり 0.0000e+00、実測 -4.5475e-13(1ステップあたり)

````

修正前(`:local`)は1ステップあたり 2.5e-4 の質量が増え、見積もりと実測が丸め誤差の範囲で一致する。
質量の出入りは、lid の両端の数節点の動く壁の補正だけで説明できる。`:one` では丸め誤差の大きさ。
issue の「質量は保存している」は、隅の固体節点まで lid の速度が一様な場合に限られていた。
隅の固体節点に壁の速度を与えなかった計算(issue で「それでも発散する」とされたもの)も、上の式では
`u(1) = 0`、`u(2) = U` なので両端の節点で `S_i` がゼロでなく、`:local` では質量が出入りする
(式からの判断。この設定の質量の変化は、3節の表の `:prev` の列に出ている)。

## 3. 条件を振る

1つの条件を `maxsteps` まで(発散すればそこまで)進め、発散したステップ、質量の変化(Float64 で
和を取る)、最後の1万ステップでの場の変化 ‖Δ‖ を出す。流体節点の速度の絶対値が lid の速度の
1.5 倍を超えたら発散とみなす(定常解では 1 未満)。‖Δ‖ は最後の1万ステップの差と、さらに1ステップ
進めた差の大きい方(1ステップごとに符号の変わる成分は偶数ステップの差に出ないため)。成長率を差の比から見積もる方法は、定常に収束して
差が丸め誤差の大きさになると意味を失うので使わない。

````julia
function cavity3d(N; Re = 100, U = 0.1, collision = TRT(ν = U * N / Re), T = Float64)
    n = N + 2
    wall = (i, j, k) -> i == 1 || i == n || j == 1 || j == n || k == 1 || k == n
    wv = (i, j, k) -> k == n ? (U, 0, 0) : (0, 0, 0)
    return Simulation(D3Q19(), (n, n, n); collision, T, solid = wall, wall_velocity = wv)
end

# x 方向に周期、上の壁が動く Couette
function couette(N; U = 0.1, collision = TRT(ν = U * N / 100), T = Float64)
    n = N + 2
    return Simulation(D2Q9(), (N, n); collision, T, solid = (i, j) -> j == 1 || j == n,
                      wall_velocity = (i, j) -> j == n ? (U, 0) : (0, 0))
end

function run_case(make, U; maxsteps = 300_000, every = 10_000)
    sim = make()
    m0 = mass(sim)
    prev = fieldvec(sim)
    nu = length(prev) - count(fluidmask(sim))
    Δ = NaN
    while sim.nsteps < maxsteps
        step!(sim, every)
        cur = fieldvec(sim)
        if !all(isfinite, cur) || maximum(abs, view(cur, 1:nu)) > 1.5U
            return (; diverged = sim.nsteps, Δm = NaN, Δ = NaN)
        end
        Δ = sqrt(sum(abs2, cur .- prev))
        prev = cur
    end
    # 偶数ステップの差では1ステップごとに符号の変わる成分が消えるので、最後に1ステップの差も見る
    step!(sim, 1)
    Δ1 = sqrt(sum(abs2, fieldvec(sim) .- prev))
    return (; diverged = 0, Δm = mass(sim) - m0, Δ = max(Δ, Δ1))
end

cases = [
    ("N=32 U=0.1 Re=100 TRT", () -> cavity(32), 0.1),
    ("N=16", () -> cavity(16), 0.1),
    ("N=64", () -> cavity(64), 0.1),
    ("U=0.05", () -> cavity(32; U = 0.05), 0.05),
    ("U=0.2", () -> cavity(32; U = 0.2), 0.2),
    ("Re=10", () -> cavity(32; Re = 10), 0.1),
    ("Re=400", () -> cavity(32; Re = 400), 0.1),
    ("BGK", () -> cavity(32; collision = BGK(ν = 0.032)), 0.1),
    ("TRT Λ=1/4", () -> cavity(32; collision = TRT(ν = 0.032, Λ = 1 / 4)), 0.1),
    ("TRT Λ=1/12", () -> cavity(32; collision = TRT(ν = 0.032, Λ = 1 / 12)), 0.1),
    ("TRT Λ=1/100", () -> cavity(32; collision = TRT(ν = 0.032, Λ = 0.01)), 0.1),
    ("Regularized", () -> cavity(32; collision = Regularized(ν = 0.032)), 0.1),
    ("CentralMoment", () -> cavity(32; collision = CentralMoment(ν = 0.032)), 0.1),
    ("EsotericPull", () -> cavity(32; streaming = EsotericPull()), 0.1),
    ("Float32", () -> cavity(32; T = Float32), 0.1),
    ("隅の固体節点 U=0", () -> cavity(32; lid = lidcorner(0)), 0.1),
    ("隅の流体1節点も止める", () -> cavity(32; lid = lidcorner(1)), 0.1),
    ("隅の流体2節点も止める", () -> cavity(32; lid = lidcorner(2)), 0.1),
    ("滑らかな lid p=2", () -> cavity(32; lid = smoothlid(2)), 0.1),
    ("滑らかな lid p=8", () -> cavity(32; lid = smoothlid(8)), 0.1),
    ("Couette N=32", () -> couette(32), 0.1),
    ("D3Q19 N=16(10万まで)", () -> cavity3d(16), 0.1),
]

fmtcase(r) = r.diverged > 0 ? @sprintf("発散 %7d             ", r.diverged) :
             @sprintf("Δm %8.1e ‖Δ‖ %7.1e", r.Δm, r.Δ)

println(rpad("条件", 22), " | ", rpad(":local(修正前)", 25), " | ", rpad(":prev", 25), " | :one(修正後)")
for (name, make, U) in cases
    maxsteps = startswith(name, "D3Q19") ? 100_000 : 300_000
    res = map(mode -> with_wall_rho(() -> run_case(make, U; maxsteps), mode), (:local, :prev, :one))
    println(rpad(name, 22), " | ", join(fmtcase.(res), " | "))
end
````

````
条件                   | :local(修正前)            | :prev                     | :one(修正後)
N=32 U=0.1 Re=100 TRT  | 発散   80000              | Δm  3.4e-12 ‖Δ‖ 9.9e-15 | Δm  2.7e-12 ‖Δ‖ 4.2e-14
N=16                   | 発散   50000              | Δm -2.3e-13 ‖Δ‖ 2.5e-15 | Δm -2.8e-14 ‖Δ‖ 1.2e-14
N=64                   | 発散  150000              | Δm  1.5e-11 ‖Δ‖ 3.2e-10 | Δm  1.8e-12 ‖Δ‖ 5.6e-14
U=0.05                 | Δm  9.1e-13 ‖Δ‖ 2.5e-01 | Δm  9.1e-13 ‖Δ‖ 7.4e-08 | Δm  6.8e-13 ‖Δ‖ 1.1e-14
U=0.2                  | 発散   20000              | Δm -3.4e-12 ‖Δ‖ 3.2e-15 | Δm -2.3e-13 ‖Δ‖ 9.7e-14
Re=10                  | 発散  100000              | Δm  1.8e-12 ‖Δ‖ 8.1e-14 | Δm  0.0e+00 ‖Δ‖ 1.2e-14
Re=400                 | 発散  110000              | Δm  2.5e-12 ‖Δ‖ 1.7e-08 | Δm  9.1e-13 ‖Δ‖ 6.8e-14
BGK                    | 発散   70000              | Δm  2.5e-12 ‖Δ‖ 2.8e-14 | Δm -1.1e-13 ‖Δ‖ 3.4e-13
TRT Λ=1/4              | 発散   80000              | Δm  3.0e-12 ‖Δ‖ 1.1e-14 | Δm  1.4e-12 ‖Δ‖ 2.9e-14
TRT Λ=1/12             | 発散   80000              | Δm  3.2e-12 ‖Δ‖ 2.6e-14 | Δm  4.5e-13 ‖Δ‖ 8.0e-14
TRT Λ=1/100            | 発散   70000              | Δm  4.1e-12 ‖Δ‖ 2.8e-14 | Δm  2.3e-13 ‖Δ‖ 1.5e-13
Regularized            | 発散   60000              | Δm  1.1e-12 ‖Δ‖ 4.6e-14 | Δm  2.3e-13 ‖Δ‖ 1.4e-14
CentralMoment          | 発散   80000              | Δm  0.0e+00 ‖Δ‖ 1.7e-13 | Δm  0.0e+00 ‖Δ‖ 8.1e-14
EsotericPull           | 発散   80000              | 発散   80000              | Δm  2.7e-12 ‖Δ‖ 4.2e-14
Float32                | 発散   80000              | Δm  2.4e-04 ‖Δ‖ 9.4e-06 | Δm  1.1e-04 ‖Δ‖ 2.8e-06
隅の固体節点 U=0       | 発散  100000              | Δm  3.2e+02 ‖Δ‖ 3.9e-01 | Δm  0.0e+00 ‖Δ‖ 7.7e-14
隅の流体1節点も止める  | 発散   70000              | Δm  5.1e+02 ‖Δ‖ 6.4e-01 | Δm -1.1e-13 ‖Δ‖ 5.4e-15
隅の流体2節点も止める  | 発散   70000              | Δm  3.0e+02 ‖Δ‖ 3.5e-01 | Δm  0.0e+00 ‖Δ‖ 3.4e-14
滑らかな lid p=2       | 発散  190000              | Δm  7.3e+01 ‖Δ‖ 7.9e-02 | Δm  9.1e-13 ‖Δ‖ 3.3e-14
滑らかな lid p=8       | 発散   90000              | Δm  2.4e+02 ‖Δ‖ 2.8e-01 | Δm  1.1e-12 ‖Δ‖ 2.0e-14
Couette N=32           | Δm  2.3e-13 ‖Δ‖ 2.5e-13 | Δm  0.0e+00 ‖Δ‖ 2.4e-13 | Δm  0.0e+00 ‖Δ‖ 2.3e-13
D3Q19 N=16(10万まで)   | 発散   50000              | Δm -4.1e-12 ‖Δ‖ 1.6e-09 | Δm -2.7e-12 ‖Δ‖ 2.7e-14

````

条件は、特に書かないものは D2Q9、N = 32、U = 0.1、Re = 100、TRT(Λ = 3/16)、`TwoGrid`、Float64 で、
30万ステップまで(D3Q19 は10万ステップまで)。「隅の流体 k 節点も止める」は隅の固体節点に加えて
lid の両端の k 節点の速度をゼロにしたもの、「滑らかな lid」は u = U(1 − (2x − 1)^p)。

読み取れること:

- **修正前(`:local`)は、衝突演算子・streaming・精度・格子・Re・D3Q19 のどれでも発散する**。
  U = 0.05 だけは30万ステップまでに発散の判定に届かないが、‖Δ‖ = 0.25 で増えている途中
  (issue の「30万ステップ前後から成長」と合う)。Couette(周期 + 動く壁)は発散しない。
- **基準の密度(`:one`)ではすべての条件で定常に収束する**(‖Δ‖ が丸め誤差の大きさ。1ステップの差も含む。Float32 では
  1e-6 程度。質量の 1e-4 は Float32 の丸め誤差(読み出しと時間発展での蓄積)と考えている)。lid の速度が
  一様でなくても質量は保たれる。
- lid の速度が一様でない計算は、`:local` ではどれも発散する(質量の出入りは2節で測った)。
- 前のステップの節点の密度(`:prev`)では、多くの条件で発散しない(`EsotericPull` は `:local` と
  同じ式になるので発散する)が、lid の速度が一様でないと質量が出入りする。N = 64、U = 0.05、
  Re = 400、D3Q19 では最後の ‖Δ‖ が 1e-7〜1e-10 で、`:one` ほど速くは収束していない。

## 4. 仕組み

補正を、基準の密度による部分と、密度の偏差に比例する部分 `6 w_q δρ (c_q·u_w)` に分ける。
後者が修正前の実装にだけある。平らな lid では、lid に接する節点に質量を加えず、x 方向の運動量を
`6 (w_{(1,-1)} + w_{(-1,-1)}) U δρ = (U/3) δρ` だけ加える。つまり、**その時刻の密度の偏差に
比例する力**が、lid に沿った節点に掛かる。

成長するモードは、1ステップごとに符号が変わり、x 方向にも1節点ごとに符号が変わる縞だった(固有値 λ ≈ -1)。このモードは
密度の偏差も運動量の偏差も毎ステップ符号を変える。その時刻の密度に比例する力(`:local`)は
モードと同じ符号で働いて押し上げ、1ステップ前の密度に比例する力(`:prev`)は逆の符号で働いて
押し下げる。基準の密度(`:one`)ではこの力そのものが無い。3節の表で、`:local` が発散し、
`:prev` がほとんどの条件で発散しないことは、この見方と合う。

以上の、符号による説明は測定(λ の符号、`:local` と `:prev` の違い)と矛盾しないが、λ ≈ -1 の
モードがなぜ減衰がほとんど無い(|λ| が 1 に近い)のかは調べていない。halfway bounce-back と
このモードの関係は推測で、確かめていない。

成長率の U への依存を見る(Re = 100 に固定。ν も U に比例して変わる)。

````julia
with_wall_rho(:local) do
    for U in (0.05, 0.1)
        r = step_parity(cavity(32; U), 60_000)
        @printf("  U = %.2f: 相関 %.6f  1ステップあたりの成長率 %.2e\n", U, r.corr, r.ratio - 1)
    end
end
````

````
  U = 0.05: 相関 -1.000000  1ステップあたりの成長率 2.65e-05
  U = 0.10: 相関 -1.000000  1ステップあたりの成長率 1.14e-04

````

U を半分にすると成長率は4分の1程度になる。力は U に比例するが、ν(減衰)も U とともに変わるので、
この比から力の効き方を切り分けることはしていない。

## 5. 修正と、既存の検証の変化

`src/kernels.jl` の `wall_correction` で `ρ_w = 1` にした。既存の検証の値は次のとおり
(どちらも別のセッションで `src/` を差し替えずに測った。2026-12-13)。

| 検証 | 修正前 | 修正後 |
|:--|:--|:--|
| Couette D2Q9 TRT τ = 0.8(誤差/U) | 1.8e-14 | 1.2e-14 |
| Couette D3Q19 TRT τ = 0.8 | 2.5e-14 | 2.5e-14 |
| Couette D2Q9 BGK τ = 0.8 | 3.5e-14 | 3.5e-14 |
| 振動する壁(Stokes の第2問題、誤差/U) | 1.8201e-4 | 1.8201e-4 |
| cavity Ghia N = 64 Re = 100 U = 0.1(2万ステップ、u / v の最大の差) | 0.00498 / 0.00338 | 0.00543 / 0.00374 |
| cavity Ghia N = 64 Re = 400 U = 0.1(4万ステップ) | 0.02081 / 0.02336 | 0.02076 / 0.02331 |
| cavity Ghia N = 32 Re = 100 U = 0.05(6万ステップ) | 0.01117 / 0.00843 | 0.01111 / 0.00833 |
| 動く壁の流路の GPU(Metal)と CPU の差(速度/密度) | 0 / 0 | 0 / 0 |

Couette と振動する壁は、流体の密度がほぼ 1 なので変わらない。cavity の Re = 100、U = 0.1 では
Ghia との差が 0.0005 ほど増えた。隅の密度の偏差(Ma² の程度)が補正に入らなくなった分で、
圧縮性の誤差と同じ大きさだと考えている(推測。確かめていない)。U = 0.05 では差がわずかに減った。

副作用として、流体の密度を 1 から大きく離すと、密度 ρ0 の流体に対して壁の速度が 1/ρ0 倍になったように働く。
密度を一様に ρ0 にした Couette で、壁に接する節点の速度は厳密解の 1/ρ0 倍になった
(ρ0 = 1.05 で 0.952、ρ0 = 2 で 0.500)。このパッケージは密度を基準 1 のまわりの偏差で持つので、
動く壁と使うときは初期密度を 1 の近くにする(制約としてスキルに書いた)。

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

