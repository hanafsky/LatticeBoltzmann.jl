# チャネル内の2次元物体の形状最適化 (issue #51)

上下が壁の流路に置いた2次元物体の形を、少数のパラメータで表し、面積を一定に保ったまま抗力が
小さくなるように勾配法で変える。形は面積を保つ Fourier の星形 `FourierShape`

    r(φ) = r₀ (1 + Σ_{k=2}^{5} a_k cos kφ),      r₀ = R / √(1 + Σ a_k²/2)   (面積 π R² で一定)

で、パラメータは `a = (a₂, a₃, a₄, a₅)`。形の SDF から流れの計算へは2つの経路で渡す。

- **経路A(SDF → 平滑な多孔度)**: 物体の指示関数 `χ = (1 - tanh(d/ε))/2` から逆透過率 `α = α_max χ` を
  作る(Brinkman 多孔度モデル)。定常随伴の `brinkman_field` に `∂α/∂p` を掛けて足せば勾配になる。
  固体節点の配置が変わらないので、目的関数は `p` について滑らか
- **経路B(SDF → 壁までの距離 q → 補間bounce-back)**: ふつうの `Simulation(...; shape)` の計算。随伴を
  補間bounce-backに広げ(streaming の転置を手で書いた)、リンクごとの `q` についての感度
  `wall_distance_field` を求めて、陰関数の定理で求めた `∂q/∂p` に連鎖させる

流れは Schäfer & Turek の 2D-1 に近い設定(流路の幅 4.1 D、放物型の流入、Re = ū D / ν = 20)だが、
物体は流路の中心線上に置いた(上下対称)。D = 2R = 12 節点、流路 181 × 51 節点、TRT、倍精度。

## 結論

計測は Apple M2、Julia 1.12.5(4スレッド)。同じマシンでほかの計算も走っていたので、時間は目安。
数字は末尾の「計測」の出力から。

1. **SDF のパラメータ微分**: 手書きの式と Enzyme は 3e-16 で一致する。中心差分は刻み幅 1e-5〜1e-7 で
   1e-9 程度(打ち切り誤差と丸め誤差の兼ね合い)で、手書きの5倍ほど遅い。本体では、`FourierShape` には
   手書きの式を使い(依存を増やさず、丸め誤差まで正確)、それ以外の形状の族には中心差分を使う
   (任意の SDF の合成に使える。精度は 1e-9 程度で、勾配チェックの目標 1e-6 には十分)。
2. **転置**: 補間bounce-backの streaming の転置は、内積テストで 1e-15 台で成り立つ。
3. **勾配チェック**(中心差分との相対誤差)。非定常(小さな流路、200 ステップ後の力): 経路A 3e-10、
   経路Bの `q` について 2.6e-9、経路Bの `p` について 1e-8。定常(本番の流路): 経路A 0.6〜1.0e-6、
   経路B 5e-7(どちらも刻み幅 1e-4〜1e-5 で、`h²` で減ったあと定常への収束の誤差で底を打つ。経路Aの
   底の値は実行ごとに変わり、1e-6 をわずかに超えることがある)。
4. **抗力の測り方**: 多孔質の物体には、物体が受ける Brinkman の抵抗力の和 `Σ α ρ u_x`(`BrinkmanForce`)を
   使う。定常の運動量のつり合い `Δp H = F_物体 + F_壁` は多孔質の計算で 1e-4 の精度で成り立ち、圧力損失は
   流路の壁の摩擦(物体の抗力と同じくらいの大きさで、形によって 5% ほど変わる)を含むので抗力の代わりに
   ならない。散逸は仕事率で、抗力とは次元が違う。調べた4つの形では、3つの量の大小の順は同じだった。
5. **経路Aの最適化**(20 回の反復): 抗力は反復ごとに単調に減り、円から 23.5% 減った。最適形は流れ方向に
   伸びた、前後がほぼ対称な形(長さ 17.7、幅 8.2、縦横比 2.2。円の直径は 12)。
6. **鋭い壁での評価し直し**: 経路Aの最適形を補間bounce-backの計算(`shape`、`wall_force`)で評価すると、
   抗力は円から 24.0% 減る。多孔質での減少(23.5%)とよく合う。ただし抗力の絶対値は、多孔質の物体のほうが
   約 1.5 倍大きい(物体が実質的に太い)。
7. **経路B**: 補間bounce-backの随伴(streaming の転置、`q` についての感度、力の目的関数の `q` への陽な依存)
   を実装した。固体節点が入れ替わるところで抗力は跳ぶ(`a₂` を 0.0025 ずつ動かすと、跳びは 2〜3e-5 で、
   1刻みぶんの変化 1.5e-4 の 15〜25%)。配置が変わらない区間では、配置を固定した勾配と台形則の予測が
   3e-9 の差で合う。経路Bでも同じ規則で最適化でき、抗力は単調に 26.2% 減った(15 回)。経路Aの最適形より
   さらに 2.9% 小さいが、形の制約 `Σ|a_k| ≤ 0.8` に当たって止まり、上下に小さなこぶのある形になった。

限界と未確認の点は「計測」の前にまとめる。

````julia
using LatticeBoltzmann
using LatticeBoltzmann: SVector, pull_interpolated, adjoint_stream_interpolated!, SOLID, FLUID, upstream
using Enzyme
using Printf
````

再現できる擬似乱数([-1, 1] の一様)。

````julia
pseudo(seed, dims...) =
    reshape([2 * mod(sin(seed + 12.9898 * k) * 43758.5453, 1) - 1 for k in 1:prod(dims)], dims)
````

````
pseudo (generic function with 1 method)
````

## 問題の設定

上下が壁の流路。左端から放物型の速度で流入し、右端で密度 1 を与えて流出する。物体は流路の中心線上。
節点 `(i, j)` の中心は `(i - 1, j - 1.5)`(流入の節点が `x = 0`、壁面が `y = 0` と `y = H`)。

````julia
function channel(; R = 6.0, Re = 20.0, umax = 0.075, height = 4.1, length = 15.0, xbody = 4.0,
                 width = 1.0, αmax = 1.5, T = Float64)
    Db = 2R
    H = round(Int, height * Db)
    nx, ny = round(Int, length * Db) + 1, H + 2
    ū = 2umax / 3
    ν = ū * Db / Re
    grid = Grid((nx, ny); origin = (-0.5, -1.0))
    center = (xbody * Db, H / 2)
    wall(i, j) = j == 1 || j == ny
    profile(j) = 4umax * (j - 1.5) * (H - (j - 1.5)) / H^2
    inflow(i, j) = i == 1 && !wall(i, j) ? (profile(j), 0.0) : nothing
    outflow(i, j) = i == nx && !wall(i, j) ? 1.0 : nothing
    common = (; collision = TRT(; ν), T, solid = wall, velocity_bc = inflow, density_bc = outflow,
              velocity = (i, j) -> wall(i, j) ? (0.0, 0.0) : (profile(j), 0.0))
    porous = Simulation(D2Q9(), (nx, ny); common..., brinkman = 0)
    family = FourierBody(center, R)
    design = ShapeDesign(family, porous; grid, width, αmax)
    # 物体のまわり(力を数える範囲)
    near(i, j) = abs(i - 1 - center[1]) < 3R && abs(j - 1.5 - center[2]) < 3R
    sharp(p) = Simulation(D2Q9(), (nx, ny); common..., grid, shape = family(p))
    return (; porous, design, family, grid, sharp, common, nx, ny, H, ν, ū, Db, center, near)
end
````

````
channel (generic function with 1 method)
````

## SDF のパラメータ微分: 手書き、中心差分、Enzyme

経路A・Bとも、節点(または壁の点)ごとに `∂d/∂p` が要る。3つの求め方を比べる。

- 手書き(`sdf_parameter_gradient`。`r₀` が係数に依存する分も含む)
- パラメータについての中心差分(`sdf_with_gradient` に任意の形状の族を渡したときの既定)
- Enzyme の逆モード(本体の依存には入れられないので、ここで比べるだけ)

````julia
sdf_of(a, body, x) = sdf(FourierShape(body.center, body.radius, a), x)

function sdf_derivative_table(io = stdout; n = 2000)
    body = FourierBody((48.0, 24.5), 6.0)
    a = SVector(0.3, -0.05, 0.1, 0.02)
    xs = [SVector(48.0 + 9 * pseudo(k, 1)[1], 24.5 + 9 * pseudo(k + n, 1)[1]) for k in 1:n]
    _, Gh = sdf_with_gradient(body, collect(a), xs)
    th = @elapsed sdf_with_gradient(body, collect(a), xs)
    generic = p -> FourierShape(body.center, body.radius, p)
    Ge = reduce(vcat, [Enzyme.autodiff(Enzyme.Reverse, sdf_of, Enzyme.Active, Enzyme.Active(a), Enzyme.Const(body),
                                       Enzyme.Const(x))[1][1]' for x in xs])
    te = @elapsed reduce(vcat, [Enzyme.autodiff(Enzyme.Reverse, sdf_of, Enzyme.Active, Enzyme.Active(a),
                                                Enzyme.Const(body), Enzyme.Const(x))[1][1]' for x in xs])
    scale = maximum(abs, Gh)
    @printf(io, "手書き: %d 点で %.2e 秒\n", n, th)
    @printf(io, "Enzyme: 手書きとの差(最大、相対) %.1e、%.2e 秒\n", maximum(abs, Ge .- Gh) / scale, te)
    for step in (1e-3, 1e-5, 1e-7, 1e-9)
        _, Gd = sdf_with_gradient(generic, collect(a), xs; step)
        td = @elapsed sdf_with_gradient(generic, collect(a), xs; step)
        @printf(io, "中心差分 h = %.0e: 手書きとの差 %.1e、%.2e 秒\n", step, maximum(abs, Gd .- Gh) / scale, td)
    end
end
````

````
sdf_derivative_table (generic function with 2 methods)
````

## 補間bounce-backの転置

streaming(補間bounce-back)は分布の1次写像 `P` なので、`⟨P f, μ⟩ = ⟨f, Pᵀ μ⟩` で転置を確かめる。
壁までの距離は乱数で、`d < 1/2`、`d ≥ 1/2`、遠い側の隣が固体の場合(1節点の厚さの板)を含む。

````julia
function transpose_check(; dims = (14, 11), seed = 1, lat = D2Q9())
    Q = nq(lat)
    flags = fill(FLUID, dims)
    for I in CartesianIndices(dims)
        i, j = Tuple(I)
        (j == 1 || (i - 7)^2 + (j - 6)^2 <= 5 || (i == 3 && 3 <= j <= 8)) && (flags[I] = SOLID)
    end
    qw = 0.05 .+ 0.95 .* (pseudo(seed, dims..., Q) .+ 1) ./ 2
    f = pseudo(seed + 1, dims..., Q)
    μ = pseudo(seed + 2, dims..., Q)
    μ[flags .== SOLID, :] .= 0
    Pf = zeros(dims..., Q)
    for I in CartesianIndices(dims)
        flags[I] == SOLID && continue
        Pf[I, :] .= pull_interpolated(f, flags, qw, lat, I)
    end
    λ = zeros(dims..., Q)
    for I in CartesianIndices(dims)
        adjoint_stream_interpolated!(λ, μ, flags, qw, lat, I)
    end
    lhs, rhs = sum(Pf .* μ), sum(f .* λ)
    return abs(lhs - rhs) / abs(lhs)
end
````

````
transpose_check (generic function with 1 method)
````

## 非定常の勾配チェック

現在の状態から `N` ステップ進めた時点の力を目的関数にする。離散随伴は丸め誤差の範囲で厳密なので、
定常への収束の判定に左右されずに、写像の連鎖(SDF → α または q → 流れ → 力)を確かめられる。

````julia
const P0 = [0.15, 0.05, -0.04]     # 円から少しずらした形(どの係数の感度もゼロにならないように)

function unsteady_porous_check(c; p = P0, N = 200, warm = 300, steps = 10.0 .^ (-2:-1:-7), seed = 3)
    sim, design = c.porous, c.design
    set_inverse_permeability!(sim, inverse_permeability(design, p))
    step!(sim, warm)
    obj = BrinkmanForce(1; region = c.near)
    r = adjoint_gradient(sim, obj, N)
    g = design_gradient(design, p, r.brinkman_field)
    J(x) = forward_objective(sim, obj, N; brinkman = inverse_permeability(design, x))
    d = pseudo(seed, length(p))
    return gradient_check(J, p, g; direction = d ./ sqrt(sum(abs2, d)), steps), r.value
end
````

````
unsteady_porous_check (generic function with 1 method)
````

経路B: まず `qw` そのものについての勾配(固体節点の配置は固定)。乱数の方向は、物体へ向かうリンク
だけに入れ、`d = 1/2` の近く(補間の式が切り替わる)を避ける。

````julia
function unsteady_wall_check(c; p = P0, N = 200, warm = 300, steps = 10.0 .^ (-3:-1:-8), seed = 4)
    sim = c.sharp(p)
    step!(sim, warm)
    body = issolid(sim) .& c.design.active
    obj = wall_force_objective(sim, body, 1)
    r = adjoint_gradient(sim, obj, N)
    qw = Array(sim.qw)
    dir = zeros(size(qw))
    for (k, (I, q)) in enumerate(LatticeBoltzmann._body_links(c.design, Array(sim.flags), sim.lattice))
        abs(qw[I, q] - 0.5) > 0.02 && 0.02 < qw[I, q] < 0.98 && (dir[I, q] = pseudo(seed + k, 1)[1])
    end
    dir ./= sqrt(sum(abs2, dir))
    J(x) = forward_objective(sim, wall_force_objective(sim, body, 1; wall_distance = x), N; wall_distance = x)
    return gradient_check(J, qw, r.wall_distance_field; direction = dir, steps), r, sim
end
````

````
unsteady_wall_check (generic function with 1 method)
````

経路Bの、形状のパラメータについての勾配。差分の両側で固体節点の配置が変わらないことを確かめる。

````julia
function unsteady_shape_check(c; p = P0, N = 200, warm = 300, steps = 10.0 .^ (-3:-1:-7), seed = 5)
    _, r, sim = unsteady_wall_check(c; p, N, warm)
    g = wall_distance_gradient(c.design, p, sim, r.wall_distance_field)
    body = issolid(sim) .& c.design.active
    d = pseudo(seed, length(p))
    d ./= sqrt(sum(abs2, d))
    same = all(h -> body_mask(c.design, p .+ h .* d) == body && body_mask(c.design, p .- h .* d) == body, steps)
    function J(x)
        qw = wall_distances(c.design, x, sim)
        return forward_objective(sim, wall_force_objective(sim, body, 1; wall_distance = qw), N; wall_distance = qw)
    end
    return gradient_check(J, p, g; direction = d, steps), same
end
````

````
unsteady_shape_check (generic function with 1 method)
````

## 定常の流れと、抗力の測り方

多孔質の物体では momentum exchange が使えない(壁が無い)。候補は3つ。

- 物体が受ける Brinkman の抵抗力の和 `Σ α ρ u_x`(`BrinkmanForce`): 物体にかかる力そのもの
- 圧力損失 `Δp`(`pressure_objective`): 流入のすぐ内側の断面の平均圧力(流出が基準)
- Brinkman の散逸 `Σ α ρ |u|²`(`BrinkmanDissipation`): 物体の中で失われる仕事率

定常の運動量のつり合いは `Δp H ≈ F_物体 + F_流路の壁`(流入と流出の運動量流束が等しいとき)。
圧力損失は流路の壁の摩擦を含むので、物体の抗力の代わりにはならない(形を変えると壁の摩擦も変わる)。
エネルギーのつり合いは `Δp Q ≈ 粘性散逸 + Brinkman の散逸`。

定常状態まで進める。流入から一様な速度分布で始めると、流出の近くに2ステップ周期の成分(固有値 -1 に
ごく近く、流出に張り付いたモード。#79、`43_steady_open_boundary.jl`)が残り、ほとんど減衰しない(1ステップの変化は 1e-3 のまま、2ステップの
変化は 1e-15)。そこで、2ステップ周期の成分が主なら、続けた2ステップの平均を取って落とす
(`steady_adjoint` が随伴変数に対してしているのと同じ)。
issue #79 で `steady_state!` 本体も同じ平均を取るようになった(`43_steady_open_boundary.jl`)。

````julia
function steady!(sim; tol = 1e-10, maxsteps = 400_000, chunk = 2000)
    total, s = 0, nothing
    while total < maxsteps
        s = steady_state!(sim; tol, maxsteps = min(chunk, maxsteps - total), check = 200)
        total += s.steps
        s.converged && break
        # 1ステップの変化と2ステップの変化を比べる
        f0 = copy(sim.f)
        step!(sim, 2)
        total += 2
        two = maximum(abs, sim.f .- f0)
        one = maximum(abs, sim.f .- sim.ftmp)
        two < 1e-3 * one && (sim.f .= (sim.f .+ sim.ftmp) ./ 2)
    end
    return (; steps = total, s.residual, s.converged)
end
````

````
steady! (generic function with 1 method)
````

速度の勾配(中心差分)から求めた粘性散逸 `Σ 2 ν ρ S:S`(流体節点。壁の近くの片側は1次の差分)。

````julia
function viscous_dissipation(sim, ν)
    u, ρ, solid = velocity(sim), density(sim), issolid(sim)
    nx, ny = size(solid)
    total = 0.0
    for j in 2:ny-1, i in 2:nx-1
        solid[i, j] && continue
        dx(k) = (u[i+1, j, k] - u[i-1, j, k]) / 2
        dy(k) = (u[i, j+1, k] - u[i, j-1, k]) / 2
        S11, S22, S12 = dx(1), dy(2), (dy(1) + dx(2)) / 2
        total += 2ν * ρ[i, j] * (S11^2 + S22^2 + 2 * S12^2)
    end
    return total
end
````

````
viscous_dissipation (generic function with 1 method)
````

流路の各量。`sim` は定常まで進めてあること。

````julia
function balance(c, sim; body = nothing)
    walls = [j == 1 || j == c.ny for i in 1:c.nx, j in 1:c.ny]
    inlet = (i, j) -> i == 2
    Δp = objective_value(sim, pressure_objective(sim, inlet))
    Fwall = wall_force(sim, walls)[1]
    Fbody = body === nothing ? objective_value(sim, BrinkmanForce(1; region = c.near)) : wall_force(sim, body)[1]
    Dα = body === nothing ? objective_value(sim, BrinkmanDissipation()) : 0.0
    Qflow = c.ū * c.H
    return (; Δp, Fbody, Fwall, Dα, Dν = viscous_dissipation(sim, c.ν), momentum = Δp * c.H,
            power = Δp * Qflow, cd = 2Fbody / (c.ū^2 * c.Db))
end

function porous_state(c, p; tol = 1e-10)
    set_inverse_permeability!(c.porous, inverse_permeability(c.design, p))
    s = steady!(c.porous; tol)
    return balance(c, c.porous), s
end

function sharp_state(c, p; tol = 1e-10)
    sim = c.sharp(p)
    s = steady!(sim; tol)
    return balance(c, sim; body = issolid(sim) .& c.design.active), s, sim
end
````

````
sharp_state (generic function with 1 method)
````

## 経路A: 定常の勾配チェック

目的関数は定常状態での物体の抗力 `BrinkmanForce`。`p` を動かして定常状態まで計算し直した中心差分と、
定常随伴の勾配を比べる。差分が勾配の精度を測れるよう、順方向は `1e-14`、随伴は `1e-13` まで詰める。

````julia
porous_objective(c) = BrinkmanForce(1; region = c.near)

function porous_drag(c, p; tol = 1e-14)
    set_inverse_permeability!(c.porous, inverse_permeability(c.design, p))
    s = steady!(c.porous; tol)
    s.converged || @warn "定常状態に収束していません" s
    return objective_value(c.porous, porous_objective(c))
end

function porous_gradient(c, p; tol = 1e-14, adjoint_tol = 1e-13, initial = nothing)
    J = porous_drag(c, p; tol)
    r = steady_adjoint(c.porous, porous_objective(c); tol = adjoint_tol, check = 50, initial)
    return J, design_gradient(c.design, p, r.brinkman_field), r
end

function steady_porous_check(c; p = P0, steps = [1e-2, 1e-3, 1e-4], seed = 7)
    t = @elapsed (J, g, r) = porous_gradient(c, p)
    d = pseudo(seed, length(p))
    d ./= sqrt(sum(abs2, d))
    chk = gradient_check(x -> porous_drag(c, x), p, g; direction = d, steps)
    return chk, J, g, r, t
end
````

````
steady_porous_check (generic function with 1 method)
````

## 最適化

パラメータ化が面積を保つので、制約の無い問題になる。勾配降下に Armijo の後退直線探索を組み合わせ、
定常状態まで計算し直した抗力が実際に減った点だけを受け入れる(反復ごとの単調な減少は、この受け入れの
規則による)。形が `Σ|a_k| ≤ amax` を超える点や、物体が流路の壁に近づく点は、歩幅を縮めてやり直す。
流れ場と随伴変数は前の点から続ける。

````julia
function admissible(c, p; amax = 0.8, gap = 3.0)
    sum(abs, p) <= amax || return false
    shape = c.family(p)
    # 物体の上端と流路の壁の間を `gap` 節点以上あける
    return all(φ -> surface_radius(shape, φ) * abs(sin(φ)) <= c.H / 2 - gap, range(0, 2π; length = 721))
end

function optimize_porous(c; K = 4, iterations = 25, step = 0.05, c1 = 1e-4, tol = 1e-11,
                         adjoint_tol = 1e-9, log = stdout)
    p = zeros(K)
    J = porous_drag(c, p; tol)
    history = [(; iteration = 0, J, p = copy(p), gradnorm = NaN, trials = 0)]
    λ = nothing
    for k in 1:iterations
        r = steady_adjoint(c.porous, porous_objective(c); tol = adjoint_tol, check = 50, initial = λ)
        λ = r.adjoint
        g = design_gradient(c.design, p, r.brinkman_field)
        gn = sqrt(sum(abs2, g))
        accepted, trials = false, 0
        f_accepted = copy(c.porous.f)
        while trials < 12
            trials += 1
            trial = p .- step .* g ./ gn
            if admissible(c, trial)
                Jt = porous_drag(c, trial; tol)
                if Jt <= J - c1 * step * gn
                    p, J, accepted = trial, Jt, true
                    break
                end
            end
            step /= 2
            c.porous.f .= f_accepted
        end
        accepted || (set_inverse_permeability!(c.porous, inverse_permeability(c.design, p)); break)
        push!(history, (; iteration = k, J, p = copy(p), gradnorm = gn, trials))
        log === nothing || @printf(log, "%3d  J = %.6e  |g| = %.3e  歩幅 %.4f  試行 %d  p = %s\n", k, J, gn, step,
                                   trials, join((@sprintf("%+.4f", x) for x in p), " "))
        step *= 1.5
    end
    return (; p, J, history)
end
````

````
optimize_porous (generic function with 1 method)
````

## 経路B: 鋭い壁(補間bounce-back)での定常の勾配

目的関数は `wall_force`(momentum exchange)の x 成分。勾配は固体節点の配置を固定したもので、
差分では `sim.qw` の中身を `wall_distances(design, p ± h d, sim)` に入れ替えて定常まで計算し直す
(配置が変わらないことを確かめる)。

````julia
sharp_body(c, sim) = issolid(sim) .& c.design.active

function sharp_drag!(c, sim, p; tol = 1e-14)
    copyto!(sim.qw, wall_distances(c.design, p, sim))
    s = steady!(sim; tol)
    s.converged || @warn "定常状態に収束していません" s
    return wall_force(sim, sharp_body(c, sim))[1]
end

function sharp_gradient(c, sim, p; tol = 1e-14, adjoint_tol = 1e-13, initial = nothing)
    J = sharp_drag!(c, sim, p; tol)
    obj = wall_force_objective(sim, sharp_body(c, sim), 1)
    r = steady_adjoint(sim, obj; tol = adjoint_tol, check = 50, initial)
    return J, wall_distance_gradient(c.design, p, sim, r.wall_distance_field), r
end

function steady_sharp_check(c; p = P0, steps = [1e-3, 1e-4, 1e-5], seed = 7)
    sim = c.sharp(p)
    t = @elapsed (J, g, r) = sharp_gradient(c, sim, p)
    d = pseudo(seed, length(p))
    d ./= sqrt(sum(abs2, d))
    body = sharp_body(c, sim)
    same = all(h -> body_mask(c.design, p .+ h .* d) == body && body_mask(c.design, p .- h .* d) == body, steps)
    chk = gradient_check(x -> sharp_drag!(c, sim, x), p, g; direction = d, steps)
    return chk, J, g, r, t, same
end
````

````
steady_sharp_check (generic function with 1 method)
````

新しい配置の計算に、前の計算の分布を移す(両方で固体でない節点だけ)。

````julia
function transfer!(new, old)
    keep = .!issolid(new) .& .!issolid(old)
    for q in 1:size(new.f, 3)
        view(new.f, :, :, q)[keep] .= view(old.f, :, :, q)[keep]
    end
    return new
end
````

````
transfer! (generic function with 1 method)
````

1つのパラメータを細かく動かして、鋭い壁での抗力を測る。固体節点の配置が変わるところで抗力が跳ぶ。
各点で経路Bの勾配(配置を固定したもの)も求め、跳びの大きさを勾配 × 刻み幅と比べる。

````julia
function sweep(c, p0, k, values; tol = 1e-11)
    rows = []
    old = nothing
    λ = nothing
    for v in values
        p = copy(p0)
        p[k] = v
        sim = c.sharp(p)
        old === nothing || transfer!(sim, old)
        # 随伴変数も前の点から始める(配置が変わっても、反復のはじめの値としては使える)
        J, g, r = sharp_gradient(c, sim, p; tol, adjoint_tol = 1e-9, initial = λ)
        λ = r.adjoint
        push!(rows, (; v, J, dJ = g[k], nsolid = count(sharp_body(c, sim)), body = sharp_body(c, sim)))
        old = sim
    end
    return rows
end
````

````
sweep (generic function with 1 method)
````

経路Bの最適化。経路Aと同じ規則(後退直線探索、減った点だけを受け入れる)で、点ごとに `Simulation` を
作り直す(配置が変わるため)。勾配は配置を固定したもので、配置が変わるところの跳びは含まない。

````julia
function optimize_sharp(c; K = 4, iterations = 15, step = 0.05, c1 = 1e-4, tol = 1e-11, adjoint_tol = 1e-9,
                        log = stdout)
    p = zeros(K)
    sim = c.sharp(p)
    J = sharp_drag!(c, sim, p; tol)
    history = [(; iteration = 0, J, p = copy(p), gradnorm = NaN, trials = 0)]
    λ = nothing
    for k in 1:iterations
        obj = wall_force_objective(sim, sharp_body(c, sim), 1)
        r = steady_adjoint(sim, obj; tol = adjoint_tol, check = 50, initial = λ)
        λ = r.adjoint
        g = wall_distance_gradient(c.design, p, sim, r.wall_distance_field)
        gn = sqrt(sum(abs2, g))
        accepted, trials = false, 0
        while trials < 12
            trials += 1
            trial = p .- step .* g ./ gn
            if admissible(c, trial)
                new = transfer!(c.sharp(trial), sim)
                Jt = sharp_drag!(c, new, trial; tol)
                if Jt <= J - c1 * step * gn
                    p, J, sim, accepted = trial, Jt, new, true
                    break
                end
            end
            step /= 2
        end
        accepted || break
        push!(history, (; iteration = k, J, p = copy(p), gradnorm = gn, trials))
        log === nothing || @printf(log, "%3d  J = %.6e  |g| = %.3e  歩幅 %.4f  試行 %d  固体節点 %d  p = %s\n", k, J, gn,
                                   step, trials, count(sharp_body(c, sim)), join((@sprintf("%+.4f", x) for x in p), " "))
        step *= 1.5
    end
    return (; p, J, history, sim)
end
````

````
optimize_sharp (generic function with 1 method)
````

## 図

パッケージを足さずに SVG を書く。形の図は、流路の一部(物体のまわり)に、円と2つの最適形の輪郭を重ねる。
履歴の図は、反復ごとの抗力(はじめの円での値で割ったもの)。

````julia
figure_path(name) = basename(pwd()) == "notebooks" ? joinpath(mkpath("figures"), name) : joinpath(mktempdir(), name)

function outline_points(c, p, tr; n = 360)
    shape = c.family(p)
    pts = String[]
    for φ in range(0, 2π; length = n + 1)
        r = surface_radius(shape, φ)
        X, Y = tr(c.center[1] + r * cos(φ), c.center[2] + r * sin(φ))
        push!(pts, @sprintf("%.2f,%.2f", X, Y))
    end
    return join(pts, " ")
end

function write_shapes_svg(path, c, shapes; half = 24.0, scale = 12)
    x0, x1 = c.center[1] - half, c.center[1] + half
    W, Hh = (x1 - x0) * scale, c.H * scale
    tr(x, y) = ((x - x0) * scale, (c.H - y) * scale)
    open(path, "w") do io
        println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$(round(Int, W))" height="$(round(Int, Hh + 40))" """,
                """viewBox="0 0 $(round(Int, W)) $(round(Int, Hh + 40))" font-family="sans-serif" font-size="13">""")
        println(io, """<rect width="100%" height="100%" fill="#fff"/>""")
        println(io, """<line x1="0" y1="0" x2="$W" y2="0" stroke="#444" stroke-width="3"/>""")
        println(io, """<line x1="0" y1="$Hh" x2="$W" y2="$Hh" stroke="#444" stroke-width="3"/>""")
        # 節点(薄く)。節点 (i, j) の中心は (i - 1, j - 1.5)
        for i in ceil(Int, x0):floor(Int, x1), j in 1:c.H
            X, Y = tr(i, j - 0.5)
            println(io, """<circle cx="$X" cy="$Y" r="0.8" fill="#ccc"/>""")
        end
        for (k, (label, p, color, dash)) in enumerate(shapes)
            println(io, """<polyline points="$(outline_points(c, p, tr))" fill="none" stroke="$color" stroke-width="2" """,
                    """stroke-dasharray="$dash"/>""")
            println(io, """<text x="$(10 + 160 * (k - 1))" y="$(Hh + 28)" fill="$color">$label</text>""")
        end
        println(io, """<text x="10" y="22" fill="#444">流れ →</text>""")
        println(io, "</svg>")
    end
    return path
end

function write_history_svg(path, series; width = 520, height = 300)
    m = 50
    nmax = maximum(length(s[2]) for s in series) - 1
    lo = minimum(minimum(s[2]) for s in series)
    ylo, yhi = floor(lo * 20) / 20, 1.0
    X(k) = m + (width - 2m) * k / nmax
    Y(v) = height - m - (height - 2m) * (v - ylo) / (yhi - ylo)
    open(path, "w") do io
        println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$width" height="$height" viewBox="0 0 $width $height" """,
                """font-family="sans-serif" font-size="12"><rect width="100%" height="100%" fill="#fff"/>""")
        for v in ylo:0.05:yhi
            println(io, """<line x1="$m" y1="$(Y(v))" x2="$(width - m)" y2="$(Y(v))" stroke="#eee"/>""")
            println(io, """<text x="$(m - 8)" y="$(Y(v) + 4)" text-anchor="end">$(round(v; digits = 2))</text>""")
        end
        println(io, """<line x1="$m" y1="$(height - m)" x2="$(width - m)" y2="$(height - m)" stroke="#444"/>""")
        println(io, """<line x1="$m" y1="$m" x2="$m" y2="$(height - m)" stroke="#444"/>""")
        for k in 0:5:nmax
            println(io, """<text x="$(X(k))" y="$(height - m + 16)" text-anchor="middle">$k</text>""")
        end
        println(io, """<text x="$(width / 2)" y="$(height - 10)" text-anchor="middle">反復</text>""")
        println(io, """<text x="12" y="$(m - 14)">抗力 / 円の抗力</text>""")
        for (k, (label, v, color)) in enumerate(series)
            pts = join((@sprintf("%.1f,%.1f", X(i - 1), Y(v[i])) for i in eachindex(v)), " ")
            println(io, """<polyline points="$pts" fill="none" stroke="$color" stroke-width="2"/>""")
            for i in eachindex(v)
                println(io, """<circle cx="$(X(i - 1))" cy="$(Y(v[i]))" r="2.5" fill="$color"/>""")
            end
            println(io, """<text x="$(width - m - 150)" y="$(m + 18k)" fill="$color">$label</text>""")
        end
        println(io, "</svg>")
    end
    return path
end
````

````
write_history_svg (generic function with 1 method)
````

形の長さ(流れ方向)、幅、縦横比。

````julia
function shape_summary(c, p)
    s = c.family(p)
    L = surface_radius(s, 0) + surface_radius(s, π)
    W = 2 * maximum(φ -> surface_radius(s, φ) * abs(sin(φ)), range(0, 2π; length = 3601))
    return (; L, W, ratio = L / W)
end
````

````
shape_summary (generic function with 1 method)
````

## 既知の結果との関係

Stokes 流れ(Re → 0)で、体積を固定して抗力を最小にする物体は、前後が尖った形になる。3次元では
前後対称で、先端は頂角 120°(半頂角 60°)の円錐に接する(Pironneau, J. Fluid Mech. 59, 117 (1973)。
原典で確認)。2次元(面積を固定)では Richardson (1995) が解析的に求めていて、先端の内角は前後とも
102.5°(Hinton & Dalwadi, J. Fluid Mech. 1029, A45 (2026) の記述で確認。Richardson の原論文は見ていない)。
以前ここに書いていた「3次元で 90°、2次元で 120°」は誤りだった。90° は Pironneau, J. Fluid Mech. 64, 97
(1974) が Navier-Stokes 流れ(境界層の議論)で示した、2次元の物体の前端の楔の角度で、Stokes 流れの値では
ない。Re が上がると前後の対称が崩れるかどうかは確かめていない(1974 年の論文は前端だけを論じている。
`docs/references.md`)。ここでの形は Fourier の4項(`k = 2〜5`)しか
持たないので、尖った先は表せない。比べられるのは「流れ方向に伸びる」「前後がほぼ対称」という
大まかな傾向だけ。

## 限界と未確認の点

- **多孔質の物体は鋭い壁の物体より強く効く**: 同じ形でも、経路Aの抗力は鋭い壁(補間bounce-back)の
  抗力の約 1.5 倍(ε = 1、α_max = 1.5)。指示関数の裾(`χ` が 0.1 程度)でも `α` が粘性の効き
  (`ν/Δx² = 0.03`)より大きく、物体が実質的に太くなるためとみている。ε = 0.5 でも 1.13 倍。
  抗力の**変化率**は両者でよく合う。
- **最適な形が経路で違う**: 経路Aの最適形を鋭い壁で評価した抗力より、経路Bで最適化した形の抗力が
  さらに数 % 小さい(経路Bは流れ方向にもっと伸びる)。多孔質の物体が実質的に太いぶん、細長い形が
  不利になっているとみている(確かめてはいない)。
- **経路Bは形の制約に当たって止まった**: `Σ|a_k| ≤ 0.8`(半径が正である条件 `Σ|a_k| < 1` に余裕を
  持たせたもの)に届き、歩幅が縮んで止まった。制約の無い経路Bの最適形は調べていない。経路Bの最適形の
  上下には小さなこぶが出る(`a₄` が大きいため)。物理的な意味のある形なのか、配置を固定した勾配と
  固体節点の入れ替わりに引きずられたものなのかは確かめていない。
- **経路Bの勾配は配置を固定したもの**: 固体節点が入れ替わるところで抗力は跳ぶ(スイープを参照)。
  跳びは勾配に入らないので、直線探索で減った点だけを受け入れる規則が、最適化の単調な減少を支えて
  いる。壁をかすめるリンク(リンクに沿った SDF の傾きが小さい)では `∂q/∂p` が大きくなり、勾配が
  跳ねる反復があった。
- **定常の勾配チェックの精度**: 刻み幅を小さくすると定常への収束の誤差が目立ち、相対誤差は 5e-7〜1e-6 で
  底を打つ(非定常のチェックは 1e-8〜1e-10)。
- **流出の近くの2ステップ周期の成分**: 一様な流入速度の分布から始めると残る。続けた2ステップの平均を
  取って落とした(`steady!`。#79 で `steady_state!` 本体も同じことをするようになった)。
- **低解像度**: 物体の直径は 12 節点。格子を細かくしたときの最適形の変化は調べていない。円の抗力係数は
  5.32(鋭い壁)で、Schäfer & Turek の 2D-1(物体が中心線から少しずれている)の 5.58 とは設定が違う。
- **随伴の対象**: 補間bounce-backの随伴は CPU の `TwoGrid` だけ。3次元の形状最適化は試していない。

## 計測

````julia
if !@isdefined(SHAPE_NO_AUTORUN)
    println("# 1. SDF のパラメータ微分(2000 点、係数4つ)")
    sdf_derivative_table()

    println("\n# 2. 補間bounce-backの転置: |⟨P f, μ⟩ - ⟨f, Pᵀ μ⟩| / |⟨P f, μ⟩|")
    println(join((@sprintf("%.1e", transpose_check(; seed)) for seed in 1:3), "  "))

    println("\n# 3. 非定常の勾配チェック(小さな流路 R = 3、200 ステップ後の物体の力)")
    let c = channel(; R = 3.0, length = 8.0, xbody = 3.0)
        chk, _ = unsteady_porous_check(c)
        println("経路A(p → α → 流れ → Σ α ρ u_x)")
        show(stdout, MIME"text/plain"(), chk); println()
        chk, _, _ = unsteady_wall_check(c)
        println("経路B(q → 流れ → wall_force)")
        show(stdout, MIME"text/plain"(), chk); println()
        chk, same = unsteady_shape_check(c)
        println("経路B(p → q → 流れ → wall_force)、差分の両側で固体節点の配置が同じ: ", same)
        show(stdout, MIME"text/plain"(), chk); println()
    end

    c = channel()
    @printf("\n流路 %d×%d、物体の直径 %.0f、ν = %.3f、ū = %.3f、Re = %.1f\n", c.nx, c.ny, c.Db, c.ν, c.ū, c.ū * c.Db / c.ν)

    println("\n# 4. 抗力の測り方(定常)。F は物体の力、Q = ū H は流量")
    println("a₂〜a₅              | 多孔質: Σαρu_x  Δp·H     F+F_壁   Dα        Dν+Dα     Δp·Q     | 鋭い壁: F        Δp·H     F+F_壁")
    for p in ([0.0, 0, 0, 0], [0.2, 0, 0, 0], [-0.2, 0, 0, 0], [0.2, 0.1, 0, 0])
        local b1, b2
        b1, _ = porous_state(c, p)
        b2, _, _ = sharp_state(c, p)
        @printf("%-19s | %.5f         %.5f  %.5f  %.6f  %.6f  %.6f | %.5f  %.5f  %.5f\n",
                join((@sprintf("%+.1f", x) for x in p), " "), b1.Fbody, b1.momentum, b1.Fbody + b1.Fwall, b1.Dα,
                b1.Dν + b1.Dα, b1.power, b2.Fbody, b2.momentum, b2.Fbody + b2.Fwall)
    end

    println("\n# 5. 定常の勾配チェック(経路A、p = $P0)")
    chk, J, g, r, t = steady_porous_check(c; steps = [1e-3, 1e-4, 1e-5])
    @printf("抗力 %.6e、随伴 %d 反復(残差 %.1e、順方向の残差 %.1e)、順方向と随伴で %.0f 秒\n", J, r.iterations, r.residual,
            r.forward_residual, t)
    show(stdout, MIME"text/plain"(), chk); println()
    println("\n# 5b. 定常の勾配チェック(経路B)")
    chk, J, g, r, t, same = steady_sharp_check(c; steps = [1e-3, 1e-4, 1e-5])
    @printf("抗力 %.6e、随伴 %d 反復、%.0f 秒、差分の両側で配置が同じ: %s\n", J, r.iterations, t, same)
    show(stdout, MIME"text/plain"(), chk); println()

    println("\n# 6. 経路Aの最適化(円から、a₂〜a₅)")
    tA = @elapsed resA = optimize_porous(c; iterations = 20)
    JA = [h.J for h in resA.history]
    @printf("%.0f 秒。抗力 %.6e → %.6e(%.1f%% 減)、単調に減った: %s\n", tA, JA[1], JA[end], 100 * (1 - JA[end] / JA[1]),
            all(diff(JA) .< 0))
    sA = shape_summary(c, resA.p)
    @printf("最適形: 長さ %.2f、幅 %.2f、縦横比 %.2f(円は直径 %.0f)\n", sA.L, sA.W, sA.ratio, c.Db)
    @printf("滑らかにした面積: 円 %.2f、最適形 %.2f(形の面積 π R² = %.2f)\n", body_area(c.design, zeros(4)),
            body_area(c.design, resA.p), π * (c.Db / 2)^2)

    println("\n# 7. 経路Aの最適形を鋭い壁(補間bounce-back)で評価し直す")
    b0, _, s0 = sharp_state(c, zeros(4))
    b1, _, s1 = sharp_state(c, resA.p)
    @printf("円: F = %.6e(C_D = %.3f、固体節点 %d)  最適形: F = %.6e(C_D = %.3f、固体節点 %d)\n", b0.Fbody, b0.cd,
            count(sharp_body(c, s0)), b1.Fbody, b1.cd, count(sharp_body(c, s1)))
    @printf("抗力の減少: 鋭い壁 %.1f%%、多孔質 %.1f%%\n", 100 * (1 - b1.Fbody / b0.Fbody), 100 * (1 - JA[end] / JA[1]))

    println("\n# 8. 固体節点が入れ替わるときの跳び(鋭い壁、a₂ を 0 から 0.06 まで)")
    rows = sweep(c, zeros(4), 1, 0.0:0.0025:0.06)
    println("a₂       抗力           dJ/da₂(配置固定)  固体節点  ΔJ - 台形則の予測  配置")
    for (i, row) in enumerate(rows)
        pred = i == 1 ? NaN : (row.J - rows[i-1].J) - 0.0025 * (row.dJ + rows[i-1].dJ) / 2
        changed = i == 1 ? "" : row.body == rows[i-1].body ? "" : "変化"
        @printf("%.4f   %.7e   %+.5e      %3d       %+.2e          %s\n", row.v, row.J, row.dJ, row.nsolid, pred, changed)
    end

    println("\n# 9. 経路Bの最適化(円から、a₂〜a₅)")
    tB = @elapsed resB = optimize_sharp(c; iterations = 15)
    JB = [h.J for h in resB.history]
    @printf("%.0f 秒。抗力 %.6e → %.6e(%.1f%% 減)、単調に減った: %s、Σ|a| = %.3f\n", tB, JB[1], JB[end],
            100 * (1 - JB[end] / JB[1]), all(diff(JB) .< 0), sum(abs, resB.p))
    sB = shape_summary(c, resB.p)
    @printf("最適形: 長さ %.2f、幅 %.2f、縦横比 %.2f\n", sB.L, sB.W, sB.ratio)
    @printf("経路Aの最適形(鋭い壁)%.6e と比べて %.1f%% 小さい\n", b1.Fbody, 100 * (1 - JB[end] / b1.Fbody))

    write_shapes_svg(figure_path("22_shapes.svg"), c,
                     [("円", zeros(4), "#888888", "5,4"), ("経路Aの最適形", resA.p, "#1f6fb4", "none"),
                      ("経路Bの最適形", resB.p, "#d9711c", "none")])
    write_history_svg(figure_path("22_history.svg"),
                      [("経路A(多孔質)", JA ./ JA[1], "#1f6fb4"), ("経路B(鋭い壁)", JB ./ JB[1], "#d9711c")])
    nothing
end
````

````
# 1. SDF のパラメータ微分(2000 点、係数4つ)
手書き: 2000 点で 6.00e-04 秒
Enzyme: 手書きとの差(最大、相対) 3.2e-16、3.29e-04 秒
中心差分 h = 1e-03: 手書きとの差 2.9e-05、3.24e-03 秒
中心差分 h = 1e-05: 手書きとの差 2.9e-09、3.23e-03 秒
中心差分 h = 1e-07: 手書きとの差 1.2e-09、3.23e-03 秒
中心差分 h = 1e-09: 手書きとの差 1.6e-07、3.22e-03 秒

# 2. 補間bounce-backの転置: |⟨P f, μ⟩ - ⟨f, Pᵀ μ⟩| / |⟨P f, μ⟩|
2.6e-16  1.9e-15  1.7e-16

# 3. 非定常の勾配チェック(小さな流路 R = 3、200 ステップ後の物体の力)
経路A(p → α → 流れ → Σ α ρ u_x)
GradientCheck: 随伴の方向微分 = -0.07271247892618062
         h          中心差分          相対誤差
  0.010000000000000002  -0.0726954108905893       0.00023473323758696919
  0.001      -0.07271230816133928      2.3484942867948136e-6
  0.0001     -0.07271247721714336      2.3504043379811308e-8
  1.0e-5     -0.07271247890461296      2.9661552957453045e-10
  1.0e-6     -0.072712478954573        3.9047473106375853e-10
  1.0e-7     -0.0727124780525168       1.2015321644172484e-8
  最小の相対誤差 = 2.9661552957453045e-10
経路B(q → 流れ → wall_force)
GradientCheck: 随伴の方向微分 = 0.000122262341338979
         h          中心差分          相対誤差
  0.001      0.0001222623408556056     3.95357534398997e-9
  0.0001     0.00012226234101520017    2.648230149042479e-9
  1.0e-5     0.0001222623405294776     6.621019872795714e-9
  1.0e-6     0.00012226235995838053    1.5229054588491977e-7
  1.0e-7     0.00012226240853063786    5.495692394261422e-7
  1.0e-8     0.00012226539225501654    2.4953226594024363e-5
  最小の相対誤差 = 2.648230149042479e-9
経路B(p → q → 流れ → wall_force)、差分の両側で固体節点の配置が同じ: true
GradientCheck: 随伴の方向微分 = 0.006321248871992079
         h          中心差分          相対誤差
  0.001      0.006323841965437393      0.0004100503237567892
  0.0001     0.0063212748129676255     4.103756965802079e-6
  1.0e-5     0.006321249155366581      4.482887714916689e-8
  1.0e-6     0.006321248934015866      9.811951371533959e-9
  1.0e-7     0.006321249010343699      2.1886753688157843e-8
  最小の相対誤差 = 9.811951371533959e-9

流路 181×51、物体の直径 12、ν = 0.030、ū = 0.050、Re = 20.0

# 4. 抗力の測り方(定常)。F は物体の力、Q = ū H は流量
a₂〜a₅              | 多孔質: Σαρu_x  Δp·H     F+F_壁   Dα        Dν+Dα     Δp·Q     | 鋭い壁: F        Δp·H     F+F_壁
+0.0 +0.0 +0.0 +0.0 | 0.11849         0.23204  0.23201  0.001414  0.010955  0.011602 | 0.07976  0.17979  0.18055
+0.2 +0.0 +0.0 +0.0 | 0.09996         0.20762  0.20780  0.001252  0.009847  0.010381 | 0.06787  0.16304  0.16413
-0.2 +0.0 +0.0 +0.0 | 0.14842         0.27080  0.27034  0.001748  0.012710  0.013540 | 0.10320  0.21218  0.21211
+0.2 +0.1 +0.0 +0.0 | 0.10450         0.21357  0.21367  0.001345  0.010118  0.010679 | 0.07130  0.16857  0.16907

# 5. 定常の勾配チェック(経路A、p = [0.15, 0.05, -0.04])
┌ Warning: 定常状態に収束していません
│   s = (steps = 400002, residual = 3.052487899915353e-13, converged = false)
└ @ Main.var"##701" 22_shape_optimization.md:6
抗力 1.066328e-01、随伴 77600 反復(残差 9.7e-14、順方向の残差 1.1e-14)、順方向と随伴で 87 秒
GradientCheck: 随伴の方向微分 = 0.004129481686346234
         h          中心差分          相対誤差
  0.001      0.00412868267594263       0.00019348927160669165
  0.0001     0.004129472685326929      2.179697111785377e-6
  1.0e-5     0.004129477400305337      1.0379125572504528e-6
  最小の相対誤差 = 1.0379125572504528e-6

# 5b. 定常の勾配チェック(経路B)
┌ Warning: 定常状態に収束していません
│   s = (steps = 400002, residual = 4.170873603779861e-13, converged = false)
└ @ Main.var"##701" 22_shape_optimization.md:6
┌ Warning: 定常状態に収束していません
│   s = (steps = 400002, residual = 2.2860810668529687e-13, converged = false)
└ @ Main.var"##701" 22_shape_optimization.md:6
抗力 7.303125e-02、随伴 92000 反復、71 秒、差分の両側で配置が同じ: true
GradientCheck: 随伴の方向微分 = -0.010998917394887925
         h          中心差分          相対誤差
  0.001      -0.01099939478255152      4.3401266436193705e-5
  0.0001     -0.010998922652383225     4.780009339448194e-7
  1.0e-5     -0.010998911312981583     5.529549975729951e-7
  最小の相対誤差 = 4.780009339448194e-7

# 6. 経路Aの最適化(円から、a₂〜a₅)
  1  J = 1.125017e-01  |g| = 1.440e-01  歩幅 0.0500  試行 1  p = +0.0449 -0.0058 -0.0208 +0.0045
  2  J = 1.060818e-01  |g| = 1.025e-01  歩幅 0.0750  試行 1  p = +0.1192 -0.0117 -0.0269 -0.0006
  3  J = 9.786570e-02  |g| = 8.261e-02  歩幅 0.1125  試行 1  p = +0.2155 -0.0188 +0.0285 -0.0169
  4  J = 9.138535e-02  |g| = 6.268e-02  歩幅 0.1688  試行 1  p = +0.3675 -0.0261 +0.0997 -0.0008
  5  J = 9.099106e-02  |g| = 2.832e-02  歩幅 0.0316  試行 4  p = +0.3806 -0.0069 +0.1121 -0.0183
  6  J = 9.082851e-02  |g| = 1.872e-02  歩幅 0.0237  試行 2  p = +0.3931 -0.0064 +0.1160 +0.0014
  7  J = 9.075160e-02  |g| = 1.454e-02  歩幅 0.0178  試行 2  p = +0.3999 +0.0027 +0.1212 -0.0113
  8  J = 9.071533e-02  |g| = 1.084e-02  歩幅 0.0133  試行 2  p = +0.4053 +0.0009 +0.1224 +0.0007
  9  J = 9.069715e-02  |g| = 8.156e-03  歩幅 0.0100  試行 2  p = +0.4080 +0.0053 +0.1250 -0.0075
 10  J = 9.068818e-02  |g| = 6.081e-03  歩幅 0.0075  試行 2  p = +0.4106 +0.0038 +0.1252 -0.0006
 11  J = 9.068346e-02  |g| = 4.580e-03  歩幅 0.0056  試行 2  p = +0.4117 +0.0061 +0.1265 -0.0055
 12  J = 9.068108e-02  |g| = 3.415e-03  歩幅 0.0042  試行 2  p = +0.4128 +0.0051 +0.1264 -0.0015
 13  J = 9.067977e-02  |g| = 2.577e-03  歩幅 0.0032  試行 2  p = +0.4132 +0.0063 +0.1271 -0.0043
 14  J = 9.067910e-02  |g| = 1.918e-03  歩幅 0.0024  試行 2  p = +0.4138 +0.0057 +0.1270 -0.0021
 15  J = 9.067871e-02  |g| = 1.452e-03  歩幅 0.0018  試行 2  p = +0.4139 +0.0063 +0.1273 -0.0037
 16  J = 9.067852e-02  |g| = 1.076e-03  歩幅 0.0013  試行 2  p = +0.4142 +0.0060 +0.1273 -0.0025
 17  J = 9.067840e-02  |g| = 8.195e-04  歩幅 0.0010  試行 2  p = +0.4143 +0.0063 +0.1274 -0.0034
 18  J = 9.067835e-02  |g| = 6.029e-04  歩幅 0.0008  試行 2  p = +0.4144 +0.0061 +0.1274 -0.0027
 19  J = 9.067831e-02  |g| = 4.636e-04  歩幅 0.0006  試行 2  p = +0.4144 +0.0063 +0.1275 -0.0032
 20  J = 9.067829e-02  |g| = 3.366e-04  歩幅 0.0004  試行 2  p = +0.4145 +0.0062 +0.1274 -0.0028
497 秒。抗力 1.184858e-01 → 9.067829e-02(23.5% 減)、単調に減った: true
最適形: 長さ 17.69、幅 8.19、縦横比 2.16(円は直径 12)
滑らかにした面積: 円 115.68、最適形 116.73(形の面積 π R² = 113.10)

# 7. 経路Aの最適形を鋭い壁(補間bounce-back)で評価し直す
円: F = 7.976086e-02(C_D = 5.317、固体節点 109)  最適形: F = 6.058374e-02(C_D = 4.039、固体節点 111)
抗力の減少: 鋭い壁 24.0%、多孔質 23.5%

# 8. 固体節点が入れ替わるときの跳び(鋭い壁、a₂ を 0 から 0.06 まで)
a₂       抗力           dJ/da₂(配置固定)  固体節点  ΔJ - 台形則の予測  配置
0.0000   7.9760860e-02   -6.66452e-02      109       +NaN          
0.0025   7.9634167e-02   -6.21437e-02      111       +3.43e-05          変化
0.0050   7.9479167e-02   -6.18723e-02      111       +1.98e-08          
0.0075   7.9324672e-02   -6.16816e-02      111       -5.25e-08          
0.0100   7.9170889e-02   -6.13292e-02      111       -2.00e-08          
0.0125   7.9018400e-02   -6.07467e-02      111       +1.06e-07          
0.0150   7.8847172e-02   -6.20128e-02      115       -1.78e-05          変化
0.0175   7.8692842e-02   -6.14530e-02      115       +2.66e-09          
0.0200   7.8539896e-02   -6.09062e-02      115       +2.79e-09          
0.0225   7.8388300e-02   -6.03735e-02      115       +3.21e-09          
0.0250   7.8238016e-02   -5.98558e-02      115       +2.97e-09          
0.0275   7.8089008e-02   -5.93534e-02      115       +3.12e-09          
0.0300   7.7941236e-02   -5.88662e-02      115       +3.24e-09          
0.0325   7.7794028e-02   -5.92831e-02      115       +4.79e-07          
0.0350   7.7646379e-02   -5.88384e-02      115       +2.92e-09          
0.0375   7.7500017e-02   -5.83284e-02      115       +9.62e-08          
0.0400   7.7354704e-02   -5.79244e-02      115       +2.85e-09          
0.0425   7.7210383e-02   -5.75341e-02      115       +2.56e-09          
0.0450   7.7067022e-02   -5.71573e-02      115       +3.15e-09          
0.0475   7.6924586e-02   -5.67940e-02      115       +2.77e-09          
0.0500   7.6783041e-02   -5.64440e-02      115       +2.46e-09          
0.0525   7.6642370e-02   -5.60193e-02      115       -9.16e-08          
0.0550   7.6502726e-02   -5.56980e-02      115       +2.80e-09          
0.0575   7.6363550e-02   -5.59889e-02      115       +4.32e-07          
0.0600   7.6193348e-02   -5.87673e-02      111       -2.68e-05          変化

# 9. 経路Bの最適化(円から、a₂〜a₅)
  1  J = 7.685522e-02  |g| = 6.847e-02  歩幅 0.0500  試行 1  固体節点 115  p = +0.0487 +0.0001 -0.0103 -0.0049
  2  J = 7.247943e-02  |g| = 5.368e-02  歩幅 0.0750  試行 1  固体節点 115  p = +0.1234 -0.0017 -0.0063 -0.0094
  3  J = 6.704340e-02  |g| = 5.753e-02  歩幅 0.1125  試行 1  固体節点 113  p = +0.2320 -0.0247 +0.0040 +0.0060
  4  J = 6.202031e-02  |g| = 4.123e-02  歩幅 0.1688  試行 1  固体節点 113  p = +0.3517 -0.0079 +0.1100 -0.0449
  5  J = 5.989443e-02  |g| = 2.503e-02  歩幅 0.1266  試行 2  固体節点 114  p = +0.4644 -0.0363 +0.1444 -0.0084
  6  J = 5.979755e-02  |g| = 1.179e-02  歩幅 0.0949  試行 2  固体節点 115  p = +0.5026 -0.0273 +0.2295 -0.0237
  7  J = 5.973659e-02  |g| = 1.052e-02  歩幅 0.0089  試行 5  固体節点 116  p = +0.5108 -0.0304 +0.2286 -0.0232
  8  J = 5.895409e-02  |g| = 1.318e-01  歩幅 0.0133  試行 1  固体節点 113  p = +0.5091 -0.0233 +0.2206 -0.0156
  9  J = 5.887755e-02  |g| = 7.743e-03  歩幅 0.0100  試行 2  固体節点 113  p = +0.5138 -0.0258 +0.2285 -0.0184
 10  J = 5.884935e-02  |g| = 7.543e-03  歩幅 0.0038  試行 3  固体節点 113  p = +0.5157 -0.0269 +0.2314 -0.0194
 11  J = 5.884407e-02  |g| = 7.498e-03  歩幅 0.0007  試行 4  固体節点 113  p = +0.5160 -0.0271 +0.2320 -0.0196
 12  J = 5.884210e-02  |g| = 7.482e-03  歩幅 0.0003  試行 3  固体節点 113  p = +0.5161 -0.0272 +0.2322 -0.0197
 13  J = 5.884062e-02  |g| = 7.477e-03  歩幅 0.0002  試行 2  固体節点 113  p = +0.5162 -0.0273 +0.2323 -0.0198
 14  J = 5.884034e-02  |g| = 7.472e-03  歩幅 0.0000  試行 4  固体節点 113  p = +0.5163 -0.0273 +0.2324 -0.0198
 15  J = 5.884024e-02  |g| = 7.471e-03  歩幅 0.0000  試行 3  固体節点 113  p = +0.5163 -0.0273 +0.2324 -0.0198
409 秒。抗力 7.976086e-02 → 5.884024e-02(26.2% 減)、単調に減った: true、Σ|a| = 0.796
最適形: 長さ 19.48、幅 7.98、縦横比 2.44
経路Aの最適形(鋭い壁)6.058374e-02 と比べて 2.9% 小さい

````

物体のまわりの形(灰色の破線が円、青が経路Aの最適形、橙が経路Bの最適形。点は格子の節点)と、
反復ごとの抗力(はじめの円での値で割ったもの)。

![形](figures/22_shapes.svg)

![履歴](figures/22_history.svg)

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

