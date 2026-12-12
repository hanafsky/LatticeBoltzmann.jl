# 気液二相流: 圧力・速度ベースの流体LBEと表面張力。
#
# 界面は conservative Allen-Cahn の `PhaseField`(phasefield.jl)が運ぶ。ここにあるのは流体の側で、
# 密度が `φ` とともに変わる非圧縮の Navier-Stokes 方程式を解く:
#
#     ∇·u = 0
#     ρ (∂u/∂t + u·∇u) = -∇p + ∇·[μ (∇u + ∇uᵀ)] + F_s + F_b
#
# 定式化は Fakhari, Mitchell, Leonardi & Bolster, Phys. Rev. E 96, 053301 (2017) による。
# 分布のモーメントは密度と運動量ではなく、密度で割った圧力 `p* = p / (ρ c_s²)` と速度 `u`:
#
#     g_q^eq = w_q [ p* + c_q·u/c_s² + (c_q·u)²/(2c_s⁴) - u²/(2c_s²) ]
#
# (論文の `p* w_q + (Γ_q - w_q)`。静止・圧力ゼロで分布がゼロになるので、単相の「重みを引いた分布」と
# 同じく単精度で桁落ちしない。)密度が分布に入らないので、密度比が大きくても分布の大きさが相によって
# 変わらない。代わりに、密度の勾配から出る項を力として足す:
#
#     F = F_s + F_b + F_μ  (+ F_p: pressure_coupling = :force のときだけ)
#     F_s = μ_φ ∇φ                                   表面張力(化学ポテンシャルの形)
#     μ_φ = 4β φ(φ - 1)(φ - 1/2) - κ ∇²φ,  β = 12σ/W,  κ = 3σW/2
#     F_b = ρ g + F_ext                              重力と一様な体積力
#     F_μ = ν [∇u + ∇uᵀ]·∇ρ                          粘性項を ρ で割ったことの補正
#     F_p = -p* c_s² ∇ρ                              圧力を ρ で割ったことの補正(論文の形)
#
# 力は `F_q = w_q c_q·F / (ρ c_s²)` の形で入れ(台形則)、速度は `u = Σ c_q g_q + F/(2ρ)`。
# `F_μ` のひずみ速度は差分ではなく分布の非平衡の2次モーメントから求める(局所的):
#
#     ν [∇u + ∇uᵀ] = -(1 - ω/2) Π^neq,   Π^neq = Σ c_q c_q g_q - p* c_s² I - u u
#
# 1ステップ(`step!` 1回)は、
#
# 1. phase field の streaming。`φⁿ⁺¹` が決まる(phasefield.jl のカーネル)
# 2. 流体を `n → n+1`。`φⁿ⁺¹` とその差分から、節点ごとに密度、緩和率、力を求めて衝突する
#    (カーネル1つ。`uⁿ⁺¹` と `p*` もここで書く)
# 3. phase field の衝突。同じ時刻の `φⁿ⁺¹` と `uⁿ⁺¹` を使う(phasefield.jl のカーネル)
#
# 論文と違うところ:
#
# - 圧力の補正 `F_p` を力で入れず、隣から届いた分布の圧力の部分を直接置き換える(既定の
#   `pressure_coupling = :invariant`。下の「圧力の扱い」)。論文の形 `F_p` では、`p*` が界面で `1/ρ` に
#   比例して変わるので、密度比が大きいと結果が圧力の基準(定数の足し方)に依存した(issue #76、
#   scripts/26_two_phase_pressure_gauge.jl)。置き換えた形は基準によらない(丸め誤差まで)
# - 両相の密度が違うときは、応力の非平衡部分のトレース(`∇·u` に比例する部分)を、せん断とは別の
#   緩和率 `ωb = 1` で緩和する(`bulk_relaxation = :auto`)。音波を減衰させる体積粘性で、置き換えた形の
#   安定性に要る。副作用として、粘性が小さく流れが速いと発散しやすくなる(特に `:trt`)
# - `F_μ` の `∇ρ/ρ` は、既定では `ln ρ` の差分で求める(`density_gradient`)
# - 衝突の既定は regularized、粘性の補間の既定は粘性係数 `μ` の線形補間
#
# 単相の `Simulation` とは別の型で、単相のカーネル(kernels.jl)には手を入れていない。streaming と
# 壁は kernels.jl の `pull` / `store!`(二格子、halfway bounce-back)をそのまま使う。

# ---- 粘性の補間 ----
#
# 界面の中での動粘性係数 `ν(φ)` の決め方。どれも `φ = 0, 1` で各相の値になる。

# どの型も、`a` が `φ = 0` の相、`b` が `φ = 1` の相の値(補間する量そのもの)。`(1 - φ) a + φ b` の形で
# 補間する(`a + φ (b - a)` の形だと、2つの値の大きさが桁違いのとき、単精度で端の値が桁落ちする)。

# 動粘性係数(緩和時間)を線形に補間: ν = (1 - φ) ν₀ + φ ν₁
struct KinematicLinear{T}
    a::T
    b::T
end
# 動粘性係数の逆数を線形に補間: 1/ν = (1 - φ)/ν₀ + φ/ν₁
struct KinematicHarmonic{T}
    a::T
    b::T
end
# 粘性係数 μ = ρν を線形に補間: μ = (1 - φ) μ₀ + φ μ₁、ν = μ/ρ
struct DynamicLinear{T}
    a::T
    b::T
end
# 粘性係数の逆数を線形に補間: 1/μ = (1 - φ)/μ₀ + φ/μ₁、ν = μ/ρ
struct DynamicHarmonic{T}
    a::T
    b::T
end

@inline node_viscosity(v::KinematicLinear, φ, ρ) = (1 - φ) * v.a + φ * v.b
@inline node_viscosity(v::KinematicHarmonic, φ, ρ) = 1 / ((1 - φ) * v.a + φ * v.b)
@inline node_viscosity(v::DynamicLinear, φ, ρ) = ((1 - φ) * v.a + φ * v.b) / ρ
@inline node_viscosity(v::DynamicHarmonic, φ, ρ) = 1 / (((1 - φ) * v.a + φ * v.b) * ρ)

function _viscosity_interpolation(::Type{T}, kind::Symbol, ρ1, ρ0, ν1, ν0) where {T}
    ρ1, ρ0, ν1, ν0 = Float64(ρ1), Float64(ρ0), Float64(ν1), Float64(ν0)
    if kind === :kinematic
        return KinematicLinear{T}(T(ν0), T(ν1))
    elseif kind === :kinematic_harmonic
        return KinematicHarmonic{T}(T(1 / ν0), T(1 / ν1))
    elseif kind === :dynamic
        return DynamicLinear{T}(T(ρ0 * ν0), T(ρ1 * ν1))
    elseif kind === :harmonic
        return DynamicHarmonic{T}(T(1 / (ρ0 * ν0)), T(1 / (ρ1 * ν1)))
    else
        throw(ArgumentError("interpolation は :dynamic、:harmonic、:kinematic、:kinematic_harmonic の" *
                            "どれかにしてください: $(repr(kind))"))
    end
end

# ---- 衝突の種類 ----

# どの型も `ωb` に、応力の非平衡部分の等方的な部分(トレース)の緩和率を持つ。`nothing` ならせん断と
# 同じ `ω`。トレースは `∇·u` に比例し、非圧縮の流れではほぼゼロなので、ここを別の緩和率にしても流れは
# (主要な次数で)変わらず、音波の減衰(体積粘性)だけが変わる。`ωb = 1` はトレースの非平衡部分を1ステップで消す。
# ただし `ω` が 2 に近い(粘性が小さい)ところで `ωb` を `ω` と違う値にすると、速い流れで発散しやすく
# なる(`:trt` で顕著。scripts/26_two_phase_pressure_gauge.jl の5節)。
#
# 単一緩和時間
struct TwoPhaseBGK{B}
    ωb::B
end
TwoPhaseBGK() = TwoPhaseBGK(nothing)
# 二緩和時間。対称成分の緩和率は粘性から、反対称成分は magic parameter `Λ` から節点ごとに決める
struct TwoPhaseTRT{T,B}
    Λ::T
    ωb::B
end
TwoPhaseTRT{T}(Λ) where {T} = TwoPhaseTRT{T,Nothing}(T(Λ), nothing)
# 非平衡部分を2次のモーメント(応力)に射影してから緩和する(regularized)
struct TwoPhaseRegularized{B}
    ωb::B
end
TwoPhaseRegularized() = TwoPhaseRegularized(nothing)

# ---- 圧力の扱い ----
#
# `p*` は節点ごとに自分の密度で割った量なので、密度の違う隣から届いた分布の圧力の部分をどう扱うか
# (issue #76、scripts/26_two_phase_pressure_gauge.jl)。節点 `I` に送り手 `J` から届く方向 `q` の分布の
# 圧力の部分は `w_q p*_J`(`p*_J = p_J/(ρ_J c_s²)`)。最初の3つは、これを
#
#     w_q [p_I/(ρ_I c_s²) + κ (p_J - p_I)/c_s²]
#
# に置き換える(`p_I`、`p_J` は前のステップの圧力、`ρ_I`、`ρ_J` は新しい時刻の密度)。一様な圧力 `p₀` を
# 足すと各方向に `w_q p₀/(ρ_I c_s²)`(平衡分布の圧力の部分)が足されるだけで、これは streaming と
# 衝突で変わらない(圧力の基準によらない)。1次のモーメントは `-κ` で重みを付けた `∇p` の差分になり、
# 圧力の補正の力 `F_p` は要らない。`κ` の選び方で安定性が違う:
#
# - `InvariantPressure`(既定): `κ = 2/(ρ_I + ρ_J)`(リンクの中点の密度で割る)。係数が有界
# - `SenderPressure`: `κ = 1/ρ_J`(圧力の差を送り手の密度で割る)。界面が動くと発散する。比較用
# - `TransportedPressure`: `κ = 1/ρ_I`(`p` そのものを流す)。界面の音波が増幅する(密度比 1000 では体積粘性を入れても)。比較用
#
# 残りの2つは論文の形(PR #75 まで)で、基準に依存する:
#
# - `PressureForce`: 届いた分布はそのまま使い、`F_p = -p* c_s² ∇ρ` を力で入れる(`∇ρ/ρ` は密度の差分を
#   密度で割る)。節点の密度が変わったら `p*` を密度の比で直す。比較用
# - `ReciprocalPressureForce`: `PressureForce` の `∇ρ/ρ` を `-ρ ∇(1/ρ)` の差分にしたもの。比較用
struct InvariantPressure end
struct SenderPressure end
struct TransportedPressure end
struct PressureForce end
struct ReciprocalPressureForce end

"""
    TwoPhaseParameters

二相の流体カーネルに渡す定数の組(isbits)。`ρ0` と `ρ1` は `φ = 0` と `φ = 1` の相の密度、
`viscosity` は粘性の補間、`collision` は衝突の種類、`density_gradient` は粘性の補正に使う密度勾配の
求め方、`coupling` は圧力の扱い(`TransportedPressure` など)、`β4 = 4β`、`κ` は自由エネルギーの
係数、`gravity` は重力加速度、`force` は一様な体積力。
"""
struct TwoPhaseParameters{D,T,V,C,G,K}
    ρ0::T
    ρ1::T
    viscosity::V
    collision::C
    density_gradient::G
    coupling::K
    β4::T
    κ::T
    gravity::SVector{D,T}
    force::SVector{D,T}
end

"""
    TwoPhase(lattice, dims; density, viscosity, surface_tension, width, mobility, kwargs...)

混ざらない2つの流体(気液二相流)の計算。界面は conservative Allen-Cahn の phase field
([`PhaseField`](@ref))が運び、流体は圧力・速度ベースの LBE(Fakhari ら, Phys. Rev. E 96, 053301
(2017))で解く。`step!(tp)` 1回で、界面と流体の両方が1ステップ進む。

`φ = 1` が1つ目の相、`φ = 0` が2つ目の相。密度は `ρ = ρ₀ + φ (ρ₁ - ρ₀)`。

# キーワード引数
- `density = (ρ₁, ρ₀)`: 2つの相の密度(必須)。1つ目が `φ = 1` の相。格子単位で、軽いほうを 1 に
  するのが普通
- `viscosity = (ν₁, ν₀)`: 2つの相の動粘性係数(必須、格子単位)。粘性係数は `μ = ρν`
- `surface_tension`: 表面張力 `σ`(必須、格子単位、0 以上)
- `width`: 界面幅 `W`(必須)。[`PhaseField`](@ref) と同じ
- `mobility`: 移動度 `M`(必須)。[`PhaseField`](@ref) と同じ
- `phase = 0`: `φ` の初期値。数か、配列か、添字 `(i, j[, k])` を受ける関数。界面は
  [`interface_profile`](@ref) で tanh 形にしておく
- `velocity`: 初期速度。長さ `D` のタプル(一様)か、添字を受けて長さ `D` のタプルを返す関数。
  既定は静止
- `pressure = 0`: 初期の圧力 `p`。数か、配列か、添字を受ける関数。重力があるときは静水圧を入れると、
  動き出しの音波が出ない。定数を足しても結果は変わらない(下の「圧力の基準」)
- `gravity`: 重力加速度(長さ `D`)。体積力 `ρ g` になる
- `force`: 一様な体積力(長さ `D`、密度によらない力の密度)。圧力勾配で駆動する流れに使う
- `interpolation = :dynamic`: 界面の中での粘性の決め方。`:dynamic`(粘性係数 `μ` を `φ` で線形に
  補間)、`:harmonic`(`μ` の逆数を線形)、`:kinematic`(動粘性係数 `ν`、つまり緩和時間を線形)、
  `:kinematic_harmonic`(`ν` の逆数を線形)
- `collision = :regularized`: 衝突の種類。`:regularized`、`:trt`(magic parameter は `Λ`)、`:bgk`
- `Λ = 3/16`: `:trt` の magic parameter
- `density_gradient = :log`: 粘性の補正に使う `∇ρ/ρ` の求め方。`:log`(`ln ρ` の差分)か
  `:linear`(密度の差分を密度で割る。論文の形)
- `pressure_coupling = :invariant`: 密度の違う隣から届いた分布の、圧力の部分の扱い(下の「圧力の
  基準」)。`:invariant`(既定)のほかは比較用で、`:force` が論文の形(PR #75 までの既定。圧力の
  基準に依存する)、`:force_reciprocal`、`:sender`、`:transport`
- `bulk_relaxation = :auto`: 応力の非平衡部分のトレース(`∇·u` に比例する部分)の緩和率。(0, 2) の
  数、`nothing`(せん断と同じ緩和率。PR #75 までの挙動)、`:auto`(届いた分布の圧力の部分を置き換える
  扱いで両相の密度が違うときは 1、それ以外は `nothing`)。1 は音波を減衰させる体積粘性で、
  `:invariant` の安定性に要る(`nothing` では界面の音波が増幅する)。非圧縮の流れでは主要な次数で
  結果を変えないが、粘性が小さく流れが速いと発散しやすくする(下の「設定の指針」)
- `solid`: 固体節点。`Bool` の配列か、添字を受けて `Bool` を返す関数
- `T = Float32`: 計算の精度
- `backend = CPU()`: KernelAbstractionsのバックエンド
- `phase_lattice`、`stencil`: phase field の分布の格子と、差分の格子([`PhaseField`](@ref) の
  `lattice` と `stencil`)。既定は2次元で `D2Q9()`、3次元で `D3Q19()`

領域の端は周期的につながる。固体節点との間はhalfway bounce-back(滑りなし、壁は節点の中間)。
壁は中立濡れ(接触角90°)。streaming は二格子だけ。開境界、補間bounce-back、動く壁、
`EsotericPull`、スポンジ層には対応していない(渡すと `ArgumentError`)。

# 設定の指針
数値は `scripts/18_two_phase_flow.jl` と `scripts/26_two_phase_pressure_gauge.jl` で確かめた範囲
(D2Q9 が中心)。

- **界面幅** `W = 4`〜`5`。Laplace 則の圧力差は、密度比 1 で `-16/(15 W²)`(`W = 4` で -7%)だけ
  小さく出る(`∇φ` の差分の誤差)。`W = 3` は密度比 1000 の上昇気泡で、PR #75 の形では発散し、
  既定の形では走った
- **移動度** `M = 0.02`〜`0.1`。小さすぎると界面の形が保てない(密度比 1000 の上昇気泡で `M = 0.002` は
  PR #75 の形では発散、既定の形では走った)。大きすぎると界面が流れに付いていかない
- **速度** `|u| ≲ 0.1`。重力のある流れは代表速度 `√(g L)` を 0.005〜0.04 にする。体積粘性
  (`bulk_relaxation = 1`。密度が違うときの既定)が入ると、粘性が小さいときの上限が下がる: 壁の間の
  Poiseuille 流れ(一様な粘性、放物線の速度から開始)で、`:regularized` は動粘性係数 0.002 で最大流速 0.15、0.001 で 0.1、0.0003 で 0.05 まで走った
  (`nothing` ならどれも 0.2)
- **表面張力** `σ` は 1e-4〜1e-2 を確かめた。spurious current は毛管数 `μ |u| / σ` の形で
  2e-4(密度比 1)〜8e-4(密度比 1000)。`W` を大きくすると減る
- **粘性** 動粘性係数は両相とも 0.002 程度まで。密度比 1000 の上昇気泡(遅い流れ)では、液体の
  `ν = 0.0005`(`Re = 300`)と `0.00016`(`Re = 1000`)は PR #75 の形では発散し、既定の形では走った
- **粘性の補間** 既定の `:dynamic` は動く界面で頑健。界面に沿うせん断が主な定常の流れ(層状の流れ)
  では `:harmonic` が1桁正確(鋭い界面の解に近い)。ただし `:harmonic` は界面の中の動粘性係数が
  両相より小さくなる(密度比 `r` で約 `4/r` 倍)ので、動く界面では速度の誤差が大きい
- **衝突** 既定の `:regularized` が最も頑健。`:trt` は体積粘性と組み合わせると速い流れで発散しやすい
  (壁の間の Poiseuille 流れで、動粘性係数 0.002 以下では最大流速 0.02 でも発散。0.01 で 0.05、0.03 で 0.2 まで)。
  密度が違う流れで `:trt` を使うなら流速を小さく保つ。`:bgk` は PR #75 の形では密度比 1000 の上昇気泡で
  発散したが、既定の形では走った
- **密度比** 1〜1000 を確かめた(10000 も上昇気泡が走った)。単精度でも走る(上昇気泡で倍精度との
  差は `φ` で 1e-3 程度)

# 圧力の基準
初期の圧力に定数 `p₀` を足しても、速度と `φ` は丸め誤差の範囲で変わらず、圧力が `p₀` だけ
ずれる(既定の `pressure_coupling = :invariant`、`bulk_relaxation = :auto`)。分布が持つのは
`p* = p/(ρ c_s²)` なので、隣の節点から届いた分布の圧力の部分 `w_q p*_J` は、そのままでは密度の違う
隣の圧力を自分の密度で割り直したことにならない。そこで、届いた分布の圧力の部分を
`w_q [p_I/(ρ_I c_s²) + 2 (p_J - p_I)/((ρ_I + ρ_J) c_s²)]` に置き換える(`p_I`、`p_J` は前の
ステップの圧力、`ρ` は新しい時刻の密度)。一様な `p₀` は `w_q p₀/(ρ_I c_s²)` だけを足すので、
平衡分布の圧力の部分と同じだけ変わり、速度に効かない。圧力の差は界面の両側の密度の平均で割る。
これだけでは界面をはさむ音波が増幅するので、密度が違うときは応力のトレースを緩和率 1 で緩和する
(`bulk_relaxation = :auto`)。

PR #75 までの形(論文の形。`pressure_coupling = :force, bulk_relaxation = nothing`)では、静止した
平らな界面で重い相の圧力が軽い相の圧力の定数倍に落ち着き(密度比 1000、`W = 4` で約 1/4 倍)、
密度比 1000 の上昇気泡の `t = 3` の重心の高さが基準によって約 10%(幅 160 格子)変わった。既定の形では
1e-5 以下(scripts/26_two_phase_pressure_gauge.jl)。

単精度(`T = Float32`)では、基準は流れの中の圧力の変化と同じ桁にしておく。分布は圧力の部分を除いて
持つが、圧力 `P = p/c_s²` そのものは状態として持つので、`|p₀|` が圧力の変化よりずっと大きいと
`P_J - P_I` の引き算で桁が落ちる(たとえば `|p₀|` が変化の 1e4 倍なら、単精度の有効桁 7 桁のうち
4 桁を失う)。重い相の圧力は単精度では最大の圧力の 1% 程度の丸め誤差を持つ(倍精度との比較)。

# 結果の取り出し
- [`scalar`](@ref)`(tp)`: `φ`
- [`velocity`](@ref)`(tp)`: 速度。形は `(格子寸法..., D)`
- [`pressure`](@ref)`(tp)`: 圧力 `p`
- [`density`](@ref)`(tp)`: 密度 `ρ(φ)`
- `tp.phase`: 界面を運んでいる [`PhaseField`](@ref)(読むだけにする。`step!(tp.phase)` で界面だけを
  進めない)

# 例
```julia
## 静止した液滴(密度比 1000)。内側の圧力が σ/R だけ高くなる
N, R, W = 128, 25, 4
tp = TwoPhase(D2Q9(), (N, N); density = (1000, 1), viscosity = (0.1, 0.1),
              surface_tension = 1e-3, width = W, mobility = 0.02,
              phase = (i, j) -> interface_profile(R - hypot(i - N / 2, j - N / 2), W))
step!(tp, 20000)
p = pressure(tp)
p[N ÷ 2, N ÷ 2] - p[1, 1]    ## ≈ σ/R
```
"""
mutable struct TwoPhase{D,Q,T<:AbstractFloat,L<:AbstractLattice{D,Q},P<:PhaseField{D},
                        PR<:TwoPhaseParameters{D,T},B,AF<:AbstractArray{T},AR<:AbstractArray{T,D}}
    const lattice::L
    ## 界面を運ぶ phase field。固体のフラグ `phase.flags`、`φ` の配列 `phase.φ`、速度の配列
    ## `phase.u` はここにあるものを流体も使う
    const phase::P
    const parameters::PR
    const surface_tension::T
    const backend::B
    ## 衝突後の分布。形は (格子寸法..., Q)。届いた分布の圧力の部分を置き換える扱い(既定の
    ## `:invariant` など)では、衝突後の分布から圧力の部分 `w_q p*` を引いたものを持つ
    ## (`stores_pressure_free`)
    g::AF
    gtmp::AF
    ## 圧力を `c_s²` で割ったもの `P = p/c_s² = p* ρ`。ステップのたびに書き直す
    p::AR
    ## 次のステップの `P` を書く配列(隣の節点の値を読むので、書く配列を分ける)
    ptmp::AR
    ## 流体を最後に進めたときの密度(`:force` と `:force_reciprocal` だけが使う。節点の密度が
    ## 変わったときに `p*` を直す)
    const ρ::AR
    nsteps::Int
end

function _twophase_collision(::Type{T}, kind::Symbol, Λ, ωb) where {T}
    Λ isa Real && isfinite(Λ) && Λ > 0 ||
        throw(ArgumentError("magic parameter Λ は正の有限の数にしてください: $(Λ)"))
    ωb === nothing || (ωb isa Real && 0 < ωb < 2) ||
        throw(ArgumentError("bulk_relaxation は :auto、(0, 2) の数、nothing のどれかにしてください: $(repr(ωb))"))
    b = ωb === nothing ? nothing : T(ωb)
    b === nothing || 0 < b < 2 ||
        throw(ArgumentError("bulk_relaxation = $(ωb) が精度 $T で (0, 2) に入りません"))
    if kind === :bgk
        return TwoPhaseBGK(b)
    elseif kind === :trt
        isfinite(T(Λ)) && T(Λ) > 0 ||
            throw(ArgumentError("magic parameter Λ = $(Λ) が精度 $T で表せません"))
        return TwoPhaseTRT{T,typeof(b)}(T(Λ), b)
    elseif kind === :regularized
        return TwoPhaseRegularized(b)
    else
        throw(ArgumentError("collision は :bgk、:trt、:regularized のどれかにしてください: $(repr(kind))"))
    end
end

_pair(x, name) = x isa Union{Tuple,AbstractVector} && length(x) == 2 && all(v -> v isa Real, x) ?
                 (x[1], x[2]) : throw(ArgumentError("$name は2つの相の値の組 (φ = 1 の相, φ = 0 の相) にしてください: $x"))

function TwoPhase(lattice::AbstractLattice{D,Q}, dims; density, viscosity, surface_tension, width,
                  mobility, phase = 0, velocity = nothing, pressure = 0,
                  gravity = ntuple(_ -> 0, Val(D)), force = ntuple(_ -> 0, Val(D)),
                  interpolation::Symbol = :dynamic, collision::Symbol = :regularized, Λ = 3 / 16,
                  density_gradient::Symbol = :log, pressure_coupling::Symbol = :invariant, bulk_relaxation = :auto,
                  solid = nothing, T::Type{<:AbstractFloat} = Float32, backend = CPU(),
                  phase_lattice::AbstractLattice = _default_phase_lattice(Val(D)),
                  stencil = _default_phase_lattice(Val(D)),
                  streaming::AbstractStreaming = TwoGrid(), wall_velocity = nothing,
                  velocity_bc = nothing, density_bc = nothing, shape = nothing,
                  interpolated::Bool = false, sponge = nothing) where {D,Q}
    inv_cs2(lattice, Float64) == 3 && Q > 2D + 1 || throw(ArgumentError(
        "二相の流体の格子は D2Q9、D3Q19、D3Q27 のどれかにしてください: $(nameof(typeof(lattice)))"))
    streaming isa TwoGrid ||
        throw(ArgumentError("TwoPhase は streaming = TwoGrid() でだけ使えます"))
    velocity_bc === nothing && density_bc === nothing ||
        throw(ArgumentError("TwoPhase は開境界(velocity_bc、density_bc)に対応していません"))
    shape === nothing && !interpolated ||
        throw(ArgumentError("TwoPhase は補間bounce-back(shape、interpolated)に対応していません"))
    wall_velocity === nothing || throw(ArgumentError("TwoPhase は動く壁(wall_velocity)に対応していません"))
    sponge === nothing || throw(ArgumentError("TwoPhase はスポンジ層(sponge)に対応していません"))
    length(gravity) == D || throw(ArgumentError("gravity の長さは格子の次元 $D と一致させてください"))
    length(force) == D || throw(ArgumentError("force の長さは格子の次元 $D と一致させてください"))
    spacedim(phase_lattice) == D ||
        throw(ArgumentError("phase_lattice の次元が格子の次元 $D と一致しません"))
    ρ1, ρ0 = _pair(density, "density")
    ν1, ν0 = _pair(viscosity, "viscosity")
    all(x -> isfinite(x) && x > 0, (ρ1, ρ0)) ||
        throw(ArgumentError("密度 density は正の有限の数にしてください: $density"))
    all(x -> isfinite(x) && x > 0, (ν1, ν0)) ||
        throw(ArgumentError("動粘性係数 viscosity は正の有限の数にしてください: $viscosity"))
    surface_tension isa Real && isfinite(surface_tension) && surface_tension >= 0 ||
        throw(ArgumentError("表面張力 surface_tension は0以上の有限の数にしてください: $surface_tension"))

    ## 界面。引数(dims、mobility、width、solid、velocity、初期値)の検査は PhaseField がする
    field = PhaseField(phase_lattice, dims; mobility, width, stencil, T, backend, solid, velocity,
                       initial = phase)
    σ, W = Float64(surface_tension), Float64(width)
    visc = _viscosity_interpolation(T, interpolation, ρ1, ρ0, ν1, ν0)
    dg = density_gradient === :log ? LogDensityGradient() :
         density_gradient === :linear ? LinearDensityGradient() :
         throw(ArgumentError("density_gradient は :log か :linear にしてください: $(repr(density_gradient))"))
    pc = pressure_coupling === :invariant ? InvariantPressure() :
         pressure_coupling === :sender ? SenderPressure() :
         pressure_coupling === :transport ? TransportedPressure() :
         pressure_coupling === :force ? PressureForce() :
         pressure_coupling === :force_reciprocal ? ReciprocalPressureForce() :
         throw(ArgumentError("pressure_coupling は :invariant、:sender、:transport、:force、:force_reciprocal の" *
                             "どれかにしてください: $(repr(pressure_coupling))"))
    ## 体積粘性は、届いた分布の圧力の部分を置き換える扱いの安定性のため(密度が両相で同じなら
    ## `κ = 1/ρ` で論文の形と一致するので要らない)
    ωb = bulk_relaxation === :auto ? (stores_pressure_free(pc) && ρ1 != ρ0 ? 1 : nothing) : bulk_relaxation
    op = _twophase_collision(T, collision, Λ, ωb)
    prm = TwoPhaseParameters{D,T,typeof(visc),typeof(op),typeof(dg),typeof(pc)}(
        T(ρ0), T(ρ1), visc, op, dg, pc, T(4 * 12σ / W), T(3σ * W / 2),
        SVector{D,T}(gravity), SVector{D,T}(force))
    all(isfinite, (prm.ρ0, prm.ρ1, prm.β4, prm.κ)) && all(isfinite, prm.gravity) &&
        all(isfinite, prm.force) && prm.ρ0 > 0 && prm.ρ1 > 0 ||
        throw(ArgumentError("密度、表面張力、重力、体積力が精度 $T で表せません"))
    ## 緩和率は界面の中でも調べる(`:harmonic` は界面の中で動粘性係数が両相の値より小さくなる)
    for φ in range(zero(T), one(T); length = 101)
        ω = twophase_relaxation(prm, φ, twophase_density(prm, φ))
        isfinite(ω) && 0 < ω < 2 || throw(ArgumentError(
            "動粘性係数 viscosity = $(viscosity)、密度 density = $(density)、interpolation = " *
            "$(repr(interpolation)) の組では、φ = $(φ) での緩和率 $(ω) が精度 $T で (0, 2) に入りません"))
        if op isa TwoPhaseTRT
            ωm = trt_antisymmetric_rate(op, ω)
            isfinite(ωm) && 0 < ωm < 2 || throw(ArgumentError(
                "Λ = $(Λ) では、φ = $(φ) での反対称成分の緩和率 $(ωm) が精度 $T で (0, 2) に入りません"))
        end
    end

    flags, φ, u = Array(field.flags), Array(field.φ), Array(field.u)
    g, p = _twophase_distribution(lattice, field.stencil, flags, φ, u, pressure, prm)
    return _twophase(lattice, field, prm, T(σ), backend, g, p)
end

# 初期の分布(時刻0の衝突後の分布)。与えられた圧力と速度の平衡分布で始める。衝突後の1次の
# モーメントは `u + F/(2ρ)` なので、その分を足す(`F` は表面張力、重力、`:force` のときは圧力の補正。粘性の補正は
# 平衡分布ではゼロ)。
function _twophase_distribution(lattice::AbstractLattice{D,Q}, stencil, flags::Array{UInt8,D},
                                φ::Array{T,D}, u::Array{T}, pressure,
                                prm::TwoPhaseParameters{D,T}) where {D,Q,T}
    pressure isa AbstractArray && size(pressure) != size(flags) &&
        throw(ArgumentError("pressure の大きさ $(size(pressure)) が $(size(flags)) と一致しません"))
    g = zeros(T, size(flags)..., Q)
    p = zeros(T, size(flags))
    c, w = velocities(lattice), weights(lattice, T)
    for I in CartesianIndices(flags)
        flags[I] == SOLID && continue
        ∇φ, Δφ, _, Gp = twophase_derivatives(φ, flags, stencil, I, Val(true), prm)
        ρ = twophase_density(prm, φ[I])
        p[I] = T(3 * _at(pressure, I))
        ps = p[I] / ρ
        isfinite(ps) || throw(ArgumentError("初期の圧力が精度 $T で有限ではありません: 節点 $(Tuple(I))"))
        a = (twophase_chemical_potential(prm, φ[I], Δφ) / ρ) * ∇φ + prm.gravity + prm.force / ρ - (ps / 3) * Gp
        geq = pressure_equilibrium(ps, node_velocity(u, I, T), lattice)
        free = stores_pressure_free(prm.coupling)
        for q in 1:Q
            g[I, q] = geq[q] + w[q] * 3 * sdot(c[q], a) / 2 - ifelse(free, w[q] * ps, zero(T))
        end
    end
    return g, p
end

# 関数バリア: ここから先は型が確定している。
function _twophase(lattice::L, field::P, prm::PR, σ::T, backend::B, gh::Array{T},
                   ph::Array{T,D}) where {D,Q,T,L<:AbstractLattice{D,Q},P<:PhaseField{D},
                                          PR<:TwoPhaseParameters{D,T},B}
    g = KA.allocate(backend, T, size(gh))
    gtmp = KA.allocate(backend, T, size(gh))
    copyto!(g, gh)
    copyto!(gtmp, gh)
    ρh = map(φ -> twophase_density(prm, φ), Array(field.φ))
    p, ptmp, ρ = ntuple(_ -> KA.allocate(backend, T, size(ph)), 3)
    copyto!(p, ph)
    copyto!(ptmp, ph)
    copyto!(ρ, ρh)
    return TwoPhase{D,Q,T,L,P,PR,B,typeof(g),typeof(p)}(lattice, field, prm, σ, backend, g, gtmp, p, ptmp, ρ, 0)
end

Base.size(tp::TwoPhase) = size(tp.phase)
Base.eltype(::TwoPhase{D,Q,T}) where {D,Q,T} = T

function Base.show(io::IO, tp::TwoPhase{D,Q,T}) where {D,Q,T}
    prm = tp.parameters
    print(io, "TwoPhase(", nameof(typeof(tp.lattice)), ", ", join(size(tp), "×"), ", ", T,
          ", ρ = (", prm.ρ1, ", ", prm.ρ0, "), σ = ", tp.surface_tension,
          ", W = ", tp.phase.width, ", ", nameof(typeof(tp.backend)), ", ", tp.nsteps, " steps)")
end

"""
    surface_tension(tp::TwoPhase)

格子単位の表面張力 `σ`。
"""
surface_tension(tp::TwoPhase) = tp.surface_tension

mobility(tp::TwoPhase) = mobility(tp.phase)
interface_width(tp::TwoPhase) = interface_width(tp.phase)

"""
    issolid(tp::TwoPhase)

固体節点を示す `Bool` 配列をホストの `Array` で返す。
"""
issolid(tp::TwoPhase) = issolid(tp.phase)

# ---- 節点ごとの演算 ----

# 粘性の補正に使う、密度の勾配を密度で割ったもの `∇ρ/ρ = ∇ln ρ` の求め方。
#
# - `LogDensityGradient`: `ln ρ` の差分 `(1/c_s²) Σ w_q c_q ln(ρ(x + c_q)/ρ(x))`
# - `LinearDensityGradient`: 密度の差分を密度で割る `(1/c_s²) Σ w_q c_q (ρ(x + c_q) - ρ(x)) / ρ(x)`(論文の形)
#
# 密度比が大きいと、界面の軽い側の裾で密度が1節点あたり `e^(4/W)` 倍の割合で変わる(tanh 形の裾は
# 指数関数)。指数関数 `e^(ax)` の中心差分を自分の値で割ると `sinh(a)` で、`W = 4`(`a = 1`)では
# 本来の `a` より 18% 大きい。`ln ρ` の差分ならこの裾で厳密になる。
struct LogDensityGradient end
struct LinearDensityGradient end

# `ln(a/b)` を `2 atanh(z)`、`z = (a - b)/(a + b)` の級数(z¹¹ まで)で求める。`log` を呼ぶより速く
# (CPUの単精度の D2Q9 で流体と界面を合わせた速さが 45 → 60 MLUPS)、隣り合う節点の密度の比が 4 倍
# (`W = 4` の界面の裾の、斜めの隣)で相対誤差 3e-4、7 倍(`W = 3`)で 3e-3。比が大きいと過小になる
# (100 倍で -23%。段差で始めた界面や、`W` より鋭くなった界面で起こる。粘性の補正が弱まる側の誤差)。
@inline function log_ratio(a::T, b::T) where {T}
    z = (a - b) / (a + b)
    z2 = z * z
    return 2 * z * (1 + z2 * (T(1) / 3 + z2 * (T(1) / 5 + z2 * (T(1) / 7 + z2 * (T(1) / 9 + z2 * (T(1) / 11))))))
end

"""
    twophase_derivatives(φ, flags, stencil, I, walls, prm)

節点 `I` での `∇φ`、`∇²φ` と、密度の勾配を密度で割ったもの2通り(粘性の補正用、圧力の補正用)と、
差分に使った隣の節点の密度(`stencil` の方向ごと。固体の方向は壁で折り返した値)の組。
格子 `stencil` の重みを使う等方的な差分:

    ∇φ  ≈ (1/c_s²) Σ w_q c_q (φ(x + c_q) - φ(x))
    ∇²φ ≈ (2/c_s²) Σ w_q (φ(x + c_q) - φ(x))

粘性の補正用の `∇ρ/ρ` は `prm.density_gradient` に従う(既定は `ln ρ` の差分)。圧力の補正用は
`prm.coupling` に従い、既定の `:invariant`(と `:sender`、`:transport`)では圧力の補正の力を使わない
のでゼロ。`:force` では密度の差分を密度で割る形 `(1/c_s²) Σ w_q c_q (ρ(x + c_q) - ρ(x)) / ρ(x)`
(論文の形)。どちらも密度は `φ` のはみ出しを切り詰めた値を使う。

領域の端は周期。隣が固体節点の方向は、[`phase_gradient`](@ref) と同じく壁の面で折り返した位置の値を
使う(中立濡れ)。`walls = Val(false)` は固体節点の無い領域用で、固体かどうかを調べない。
"""
@inline function twophase_derivatives(φ::AbstractArray{T}, flags, st::AbstractLattice{D,Q},
                                      I::CartesianIndex{D}, walls::Val,
                                      prm::TwoPhaseParameters{D,T}) where {T,D,Q}
    c = velocities(st)
    w = weights(st, T)
    d = phase_differences(φ, flags, st, I, walls)
    k = inv_cs2(st, T)
    φI = @inbounds φ[I]
    ρ = twophase_density(prm, φI)
    ρn = ntuple(q -> twophase_density(prm, φI + d[q]), Val(Q))
    ∇φ = k * tuplesum(ntuple(q -> (w[q] * d[q]) * SVector{D,T}(c[q]), Val(Q)))
    Δφ = 2 * k * tuplesum(ntuple(q -> w[q] * d[q], Val(Q)))
    Gμ = log_density_gradient(prm.density_gradient, ρ, ρn, st)
    Gp = pressure_density_gradient(prm.coupling, ρ, ρn, st)
    return ∇φ, Δφ, Gμ, Gp, ρn
end

# 圧力の補正の力 `F_p/ρ = -(p*/3) Gp` に使う `Gp`(`∇ρ/ρ` の差分)。届いた分布の圧力の部分を置き換える
# 形(`InvariantPressure`、`SenderPressure`、`TransportedPressure`)は力を使わないのでゼロ。
@inline pressure_density_gradient(::Union{InvariantPressure,SenderPressure,TransportedPressure}, ρ::T, ρn::NTuple{Q,T}, st::AbstractLattice{D,Q}) where {D,Q,T} =
    zero(SVector{D,T})
@inline pressure_density_gradient(::PressureForce, ρ::T, ρn::NTuple{Q,T}, st::AbstractLattice{D,Q}) where {D,Q,T} =
    log_density_gradient(LinearDensityGradient(), ρ, ρn, st)
@inline function pressure_density_gradient(::ReciprocalPressureForce, ρ::T, ρn::NTuple{Q,T},
                                           st::AbstractLattice{D,Q}) where {D,Q,T}
    c = velocities(st)
    w = weights(st, T)
    return inv_cs2(st, T) * tuplesum(ntuple(q -> (w[q] * (1 - ρ / ρn[q])) * SVector{D,T}(c[q]), Val(Q)))
end

@inline function log_density_gradient(::LinearDensityGradient, ρ::T, ρn::NTuple{Q,T},
                                      st::AbstractLattice{D,Q}) where {D,Q,T}
    c = velocities(st)
    w = weights(st, T)
    return (inv_cs2(st, T) / ρ) * tuplesum(ntuple(q -> (w[q] * (ρn[q] - ρ)) * SVector{D,T}(c[q]), Val(Q)))
end

@inline function log_density_gradient(::LogDensityGradient, ρ::T, ρn::NTuple{Q,T},
                                      st::AbstractLattice{D,Q}) where {D,Q,T}
    c = velocities(st)
    w = weights(st, T)
    return inv_cs2(st, T) * tuplesum(ntuple(q -> (w[q] * log_ratio(ρn[q], ρ)) * SVector{D,T}(c[q]), Val(Q)))
end

# 各方向の隣との差 `φ(x + c_q) - φ(x)`。固体節点の扱いは `phase_gradient` と同じ。
@inline function phase_differences(φ::AbstractArray{T}, flags, st::AbstractLattice{D,Q},
                                   I::CartesianIndex{D}, ::Val{true}) where {T,D,Q}
    c = velocities(st)
    sz = size(flags)
    φI = @inbounds φ[I]
    return ntuple(Val(Q)) do q
        @inline
        J = upstream(I, -c[q], sz)
        φn = @inbounds if flags[J] != SOLID
            φ[J]
        else
            Jm = mirror_node(I, c[q], flags, sz)
            flags[Jm] != SOLID ? φ[Jm] : φI
        end
        φn - φI
    end
end

@inline function phase_differences(φ::AbstractArray{T}, flags, st::AbstractLattice{D,Q},
                                   I::CartesianIndex{D}, ::Val{false}) where {T,D,Q}
    c = velocities(st)
    sz = size(flags)
    φI = @inbounds φ[I]
    return ntuple(q -> @inbounds(φ[upstream(I, -c[q], sz)]) - φI, Val(Q))
end

# 密度。`φ` のはみ出し(0 より下、1 より上)は切り詰める: 密度比が大きいと、わずかな負の `φ` で
# 密度が負になる。
@inline twophase_density(prm::TwoPhaseParameters{D,T}, φ::T) where {D,T} =
    (φc = clamp(φ, zero(T), one(T)); (1 - φc) * prm.ρ0 + φc * prm.ρ1)

# せん断の緩和率 `ω = 1 / (ν/c_s² + 1/2)`。
@inline twophase_relaxation(prm::TwoPhaseParameters{D,T}, φ::T, ρ::T) where {D,T} =
    1 / (3 * node_viscosity(prm.viscosity, clamp(φ, zero(T), one(T)), ρ) + T(1) / 2)

# 化学ポテンシャル `μ_φ = 4β φ(φ - 1)(φ - 1/2) - κ ∇²φ`。
@inline twophase_chemical_potential(prm::TwoPhaseParameters{D,T}, φ::T, Δφ::T) where {D,T} =
    prm.β4 * φ * (φ - 1) * (φ - T(1) / 2) - prm.κ * Δφ

"""
    pressure_equilibrium(p, u, lattice)

圧力・速度ベースの平衡分布 `w_q [p* + c_q·u/c_s² + (c_q·u)²/(2c_s⁴) - u²/(2c_s²)]`。
`p` は密度で割った圧力 `p* = p / (ρ c_s²)`。0次のモーメントは `p*`、1次は `u`、2次は
`p* c_s² I + u u`。
"""
@inline function pressure_equilibrium(p::T, u::SVector{D,T}, lat::AbstractLattice{D,Q}) where {D,Q,T}
    c = velocities(lat)
    w = weights(lat, T)
    uu = sdot(u, u)
    return ntuple(Val(Q)) do q
        @inline
        cu = sdot(c[q], u)
        w[q] * (p + 3 * cu + T(9) / 2 * cu * cu - T(3) / 2 * uu)
    end
end

"""
    twophase_moments(gl, φ, ∇φ, Δφ, Gμ, Gp, lattice, prm)

集めた分布 `gl` と、その節点の `φ`、`∇φ`、`∇²φ`、密度の勾配を密度で割ったもの(粘性の補正用 `Gμ`、
圧力の補正用 `Gp`)から、密度で割った圧力 `p*`、速度 `u`、せん断の緩和率 `ω`、力を密度で割ったもの
(加速度)`a = F/ρ`、非平衡の応力 `Π^neq = Σ c_q c_q g_q - p* c_s² I - u u` を返す。

速度は `u = Σ c_q g_q + a/2`。加速度のうち粘性の補正 `-(1 - ω/2) Π^neq·∇ρ/ρ`(トレースを別の
緩和率 `ωb` で緩和する衝突では、トレースの部分の係数を `1 - ωb/2` にする)は `u` に
(`Π^neq` の中の `u u` を通じて)依存するので、粘性の補正を除いた加速度で求めた速度で評価する
(反復1回。残る誤差は `|u| |Π^neq| |∇ρ/ρ|²` の大きさ)。返す `Π^neq` は最終の `u` で評価し直す。
"""
@inline function twophase_moments(gl::NTuple{Q,T}, φ::T, ∇φ::SVector{D,T}, Δφ::T, Gμ::SVector{D,T},
                                  Gp::SVector{D,T}, lat::AbstractLattice{D,Q},
                                  prm::TwoPhaseParameters{D,T}) where {D,Q,T}
    c = velocities(lat)
    ρ = twophase_density(prm, φ)
    ω = twophase_relaxation(prm, φ, ρ)
    p = tuplesum(gl)
    j = tuplesum(ntuple(q -> gl[q] * c[q], Val(Q)))
    ## 表面張力、重力、一様な体積力、圧力の補正
    a0 = (twophase_chemical_potential(prm, φ, Δφ) / ρ) * ∇φ + prm.gravity + prm.force / ρ - (p / 3) * Gp
    u0 = j + a0 / 2
    ## 2次のモーメントから等方的な部分を引いたもの(行の組)。力の項 `w_q c_q·F` の2次のモーメントはゼロ
    S = ntuple(Val(D)) do a
        @inline
        SVector{D,T}(ntuple(Val(D)) do b
            @inline
            tuplesum(ntuple(q -> (c[q][a] * c[q][b]) * gl[q], Val(Q))) - ifelse(a == b, p / 3, zero(T))
        end)
    end
    S0 = ntuple(a -> S[a] - u0[a] * u0, Val(D))
    ## トレースを別の緩和率 `ωb` で緩和するときは、トレースの部分の係数を `1 - ωb/2` にする
    tb = bulk_stress(prm.collision, S0, ω)
    ## `(1 - ω/2) S0_dev + (1 - ωb/2) (tr S0/D) I = (1 - ω/2) S0 + tb/2`
    aμ = -SVector{D,T}(ntuple(a -> sdot((1 - ω / 2) * S0[a] + tb[a] / 2, Gμ), Val(D)))
    acc = a0 + aμ
    u = j + acc / 2
    Π = ntuple(a -> S[a] - u[a] * u, Val(D))
    return p, u, ω, acc, Π
end

"""
    twophase_collide(collision, gl, p, u, ω, a, Π, lattice)

圧力・速度ベースの分布の衝突。`p` は密度で割った圧力 `p*`、`ω` はせん断の緩和率、`a = F/ρ` は加速度、
`Π` は非平衡の応力(`:regularized` だけが使う)。平衡分布は [`pressure_equilibrium`](@ref)、力は
`F_q = w_q c_q·a / c_s²` を台形則で入れる(緩和の前に半分、後に半分)。`p*` を変えず、
1次のモーメントを `a` だけ増やす。

衝突演算子が `ωb` を持つ(`nothing` でない)ときは、`Π` のトレースの部分 `(tr Π/D) I` だけを `ωb` で
緩和する(体積粘性)。0次と1次のモーメントは変わらない。
"""
function twophase_collide end

@inline function twophase_collide(op::TwoPhaseBGK, gl::NTuple{Q,T}, p::T, u::SVector{D,T}, ω::T,
                                  acc::SVector{D,T}, Π, lat::AbstractLattice{D,Q}) where {D,Q,T}
    c = velocities(lat)
    w = weights(lat, T)
    geq = pressure_equilibrium(p, u, lat)
    a = 3 * acc
    Πb = bulk_stress(op, Π, ω)
    return ntuple(q -> gl[q] - ω * (gl[q] - geq[q]) + (1 - ω / 2) * w[q] * sdot(c[q], a) +
                       stress_projection(Πb, lat, q), Val(Q))
end

# BGK と TRT でトレースを `ωb` で緩和するために足す応力: `(ω - ωb) (tr Π / D) I`(せん断と同じ `ω` で
# 緩和したトレースを、`ωb` で緩和した値に直す)。`ωb = nothing` ならゼロ。
@inline bulk_stress(::Union{TwoPhaseBGK{Nothing},TwoPhaseTRT{<:Any,Nothing},TwoPhaseRegularized{Nothing}},
                    Π::NTuple{D,SVector{D,T}}, ω::T) where {D,T} = ntuple(_ -> zero(SVector{D,T}), Val(D))
@inline function bulk_stress(op, Π::NTuple{D,SVector{D,T}}, ω::T) where {D,T}
    s = (ω - op.ωb) * tuplesum(ntuple(a -> Π[a][a], Val(D))) / D
    return ntuple(a -> s * SVector{D,T}(ntuple(b -> ifelse(a == b, one(T), zero(T)), Val(D))), Val(D))
end

# 反対称成分の緩和率。Λ = (1/ω - 1/2)(1/ωm - 1/2)
@inline trt_antisymmetric_rate(op::TwoPhaseTRT{T}, ω::T) where {T} =
    1 / (op.Λ / (1 / ω - T(1) / 2) + T(1) / 2)

@inline function twophase_collide(op::TwoPhaseTRT{T}, gl::NTuple{Q,T}, p::T, u::SVector{D,T},
                                  ω::T, acc::SVector{D,T}, Π, lat::AbstractLattice{D,Q}) where {D,Q,T}
    c = velocities(lat)
    w = weights(lat, T)
    ωm = trt_antisymmetric_rate(op, ω)
    a = 3 * acc
    uu = sdot(u, u)
    Πb = bulk_stress(op, Π, ω)
    return ntuple(Val(Q)) do q
        @inline
        qb = opposite(q)
        cu = sdot(c[q], u)
        ns = (gl[q] + gl[qb]) / 2 - w[q] * (p + T(9) / 2 * cu * cu - T(3) / 2 * uu)
        na = (gl[q] - gl[qb]) / 2 - w[q] * (3 * cu)
        gl[q] - ω * ns - ωm * na + (1 - ωm / 2) * w[q] * sdot(c[q], a) + stress_projection(Πb, lat, q)
    end
end

@inline function twophase_collide(op::TwoPhaseRegularized, gl::NTuple{Q,T}, p::T, u::SVector{D,T},
                                  ω::T, acc::SVector{D,T}, Π, lat::AbstractLattice{D,Q}) where {D,Q,T}
    c = velocities(lat)
    w = weights(lat, T)
    geq = pressure_equilibrium(p, u, lat)
    a = (T(3) / 2) * acc
    ## 衝突前の分布は `g^eq - F_q/2 + g^neq`。`g^neq` を応力への射影で置き換えて緩和する
    ## トレースを別の緩和率 `ωb` で緩和するときは
    ## `(1 - ω) Π_dev + (1 - ωb) (tr Π / D) I = (1 - ω) Π + (ω - ωb) (tr Π / D) I`
    Πb = bulk_stress(op, Π, ω)
    Πr = ntuple(a -> (1 - ω) * Π[a] + Πb[a], Val(D))
    return ntuple(q -> geq[q] + w[q] * sdot(c[q], a) + stress_projection(Πr, lat, q), Val(Q))
end

"""
    twophase_pull(coupling, g, p, ρ, ρn, φ, flags, ρnew, lattice, stencil, I, prm)

節点 `I` に入ってくる分布を集める(halfway bounce-back は [`pull`](@ref) と同じ)。`p` は前のステップの
`P = p/c_s² = p* ρ`、`φ` は新しい時刻の値、`ρnew` は `I` の新しい密度、`ρn` は
[`twophase_derivatives`](@ref) が差分に使った隣の節点の新しい密度。

届いた分布の圧力の部分を置き換える扱い(`InvariantPressure`、`SenderPressure`、`TransportedPressure`)
では、`g` は圧力の部分を除いた分布。方向 `q` の分布の送り手を `J`(上流が固体なら `I` 自身)、
`ρ_J'` を `J` の新しい時刻の密度として、圧力の部分

    w_q [P_I/ρnew + κ (P_J - P_I)]

を足す。`κ` は `InvariantPressure` で `2/(ρnew + ρ_J')`、`SenderPressure` で `1/ρ_J'`、
`TransportedPressure` で `1/ρnew`(このとき `w_q P_J/ρnew`)。`ρ` は使わない。

`P` に一様な定数を足すと各方向に `w_q P₀/ρnew` が足されるだけで、これは平衡分布の圧力の部分
そのもの(1次のモーメントも、2次の非平衡のモーメントもゼロ)。上流が固体の方向(`J = I`)と、
節点の密度が変わったとき(`ρnew ≠ ρ_I`)の直しも同じ式に含まれる(`P_I/ρnew`)。

`PressureForce` と `ReciprocalPressureForce` では `g` は圧力の部分を含む分布で、`I` の密度の変化だけを
直す(`ρ` は前のステップの `I` の密度。全方向に同じ比 `ρ_I / ρnew` を掛けた圧力の部分を足す)。
"""
@inline function twophase_pull(pc::Union{InvariantPressure,SenderPressure,TransportedPressure}, g, p, ρ, ρn,
                               φ, flags, ρnew::T, lat::AbstractLattice{D,Q}, st::AbstractLattice,
                               I::CartesianIndex{D}, prm::TwoPhaseParameters{D,T}) where {T,D,Q}
    c = velocities(lat)
    w = weights(lat, T)
    sz = size(flags)
    PI = @inbounds p[I]
    base = PI / ρnew
    return ntuple(Val(Q)) do q
        @inline
        J = upstream(I, c[q], sz)
        fluid = @inbounds flags[J] != SOLID
        K = ifelse(fluid, J, I)
        hq = @inbounds ifelse(fluid, g[J, q], g[I, opposite(q)])
        PK = @inbounds p[K]
        ρK = ifelse(fluid, upstream_density(ρn, φ, K, q, lat, st, prm), ρnew)
        hq + w[q] * (base + pressure_weight(pc, ρK, ρnew) * (PK - PI))
    end
end

# 上流の節点 `K` の新しい密度。差分の格子が流体の格子と同じなら、`twophase_derivatives` が求めた
# 隣の密度(方向 `q` の上流は差分の方向 `opposite(q)`)を使い、`φ` を読み直さない。
@inline upstream_density(ρn, φ, K, q, ::L, ::L, prm) where {L<:AbstractLattice} = @inbounds ρn[opposite(q)]
@inline upstream_density(ρn, φ, K, q, lat, st, prm) = twophase_density(prm, @inbounds(φ[K]))

# 圧力の差 `P_K - P_I` に掛ける `κ`(密度の逆数)。基準によらないことは `κ` の値によらないので、
# 正確な割り算(GPU では遅い。Metal の D3Q19 で全体が約 4 割遅くなった)の代わりに `newton_inv` を使う。
# GPU の速い割り算(`div_fast`)は CPU と最後の桁が違い、それが単精度の圧力で 0.5% の差に育った
# (scripts/26_two_phase_pressure_gauge.jl の6節)。`newton_inv` は整数演算と `fma` だけなので、
# CPU と GPU で同じ値になる。
@inline pressure_weight(::InvariantPressure, ρK::T, ρnew::T) where {T} = 2 * newton_inv(ρnew + ρK)
@inline pressure_weight(::SenderPressure, ρK::T, ρnew::T) where {T} = newton_inv(ρK)
@inline pressure_weight(::TransportedPressure, ρK::T, ρnew::T) where {T} = newton_inv(ρnew)

# 正の数 `x` の逆数。ビット演算の初期値(相対誤差 5% 以下)に Newton 反復 `y ← y + y(1 - xy)` を
# 単精度で3回、倍精度で4回かける(誤差は 1 ulp 以下。密度の 0.5〜4000 で確かめた)。
@inline _newton_step(x, y) = fma(y, fma(-x, y, one(x)), y)
@inline function newton_inv(x::Float32)
    y = reinterpret(Float32, 0x7ef311c7 - reinterpret(UInt32, x))
    return _newton_step(x, _newton_step(x, _newton_step(x, y)))
end
@inline function newton_inv(x::Float64)
    y = reinterpret(Float64, 0x7fde623822835eea - reinterpret(UInt64, x))
    return _newton_step(x, _newton_step(x, _newton_step(x, _newton_step(x, y))))
end
@inline newton_inv(x) = inv(x)

@inline function twophase_pull(::Union{PressureForce,ReciprocalPressureForce}, g, p, ρ, ρn, φ, flags, ρnew::T,
                               lat::AbstractLattice{D,Q}, st, I::CartesianIndex{D}, prm) where {T,D,Q}
    w = weights(lat, T)
    gs = pull(g, flags, lat, I)
    δ = tuplesum(gs) * (@inbounds(ρ[I]) / ρnew - 1)
    return ntuple(q -> gs[q] + w[q] * δ, Val(Q))
end

# 分布に圧力の部分を含めずに持つか(届いた分布の圧力の部分を置き換える扱い)
stores_pressure_free(::Union{InvariantPressure,SenderPressure,TransportedPressure}) = true
stores_pressure_free(::Union{PressureForce,ReciprocalPressureForce}) = false

# 書き込む分布: 圧力の部分を含めずに持つ扱いでは `w_q p*` を引く
@inline function stored_distribution(pc, go::NTuple{Q,T}, p::T, lat::AbstractLattice{D,Q}) where {D,Q,T}
    stores_pressure_free(pc) || return go
    w = weights(lat, T)
    return ntuple(q -> go[q] - w[q] * p, Val(Q))
end
# 前のステップの密度(`:force` だけが使う)。各節点が自分の値だけを読み書きする
@inline store_density!(::Union{PressureForce,ReciprocalPressureForce}, ρ, I, ρI) = (@inbounds ρ[I] = ρI; nothing)
@inline store_density!(pc, ρ, I, ρI) = nothing

# 節点 `I` の1ステップ(pullと衝突)。`φ` には新しい時刻の値、`p` には前のステップの `P = p* ρ`、
# `ρ` には(`:force` のとき)前のステップの密度が入っていること。新しい時刻の速度と `P`(`pnew`)を書き、
# `:force` のときは `ρ` を新しい密度に書き直す。全節点で無条件に計算し、固体節点の分布、速度、`P` には
# ゼロを書く。
@inline function twophase_stream_collide!(gnew, pnew, u, g, p, ρ, φ::AbstractArray{T}, flags,
                                          lat::AbstractLattice{D,Q}, st::AbstractLattice{D}, walls,
                                          prm::TwoPhaseParameters{D,T}, I::CartesianIndex{D}) where {D,Q,T}
    ∇φ, Δφ, Gμ, Gp, ρn = twophase_derivatives(φ, flags, st, I, walls, prm)
    φI = @inbounds φ[I]
    ρI = twophase_density(prm, φI)
    gl = twophase_pull(prm.coupling, g, p, ρ, ρn, φ, flags, ρI, lat, st, I, prm)
    pI, v, ω, acc, Π = twophase_moments(gl, φI, ∇φ, Δφ, Gμ, Gp, lat, prm)
    go = stored_distribution(prm.coupling, twophase_collide(prm.collision, gl, pI, v, ω, acc, Π, lat), pI, lat)
    fluid = @inbounds(flags[I]) != SOLID
    store!(gnew, I, ntuple(q -> ifelse(fluid, go[q], zero(T)), Val(Q)))
    store_velocity!(u, I, ifelse(fluid, v, zero(v)))
    @inbounds pnew[I] = ifelse(fluid, pI * ρI, zero(T))
    store_density!(prm.coupling, ρ, I, ρI)
    return nothing
end

@kernel inbounds = true function twophase_stream_collide_kernel!(gnew, pnew, u, @Const(g), @Const(p), ρ,
                                                                 @Const(φ), @Const(flags), lat, st, walls, prm)
    I = @index(Global, Cartesian)
    twophase_stream_collide!(gnew, pnew, u, g, p, ρ, φ, flags, lat, st, walls, prm, I)
end

# ---- 時間発展 ----

"""
    step!(tp::TwoPhase, n = 1)

界面と流体を `n` ステップ進める。1ステップは、phase field の streaming(新しい `φ`)、流体
(新しい `φ` から求めた密度・粘性・力で衝突。新しい速度)、phase field の衝突(新しい `φ` と速度)の順。
"""
function step!(tp::TwoPhase, n::Integer = 1)
    _check_scalar_steps(n)
    _twophase_step!(tp, tp.phase, Int(n))
    return tp
end

function _twophase_step!(tp::TwoPhase, field::PhaseField, n::Int)
    pullsum! = phase_pull_sum_kernel!(tp.backend)
    sharpen! = phase_stream_collide_kernel!(tp.backend)
    fluid! = twophase_stream_collide_kernel!(tp.backend)
    nd = size(field.flags)
    for _ in 1:n
        ## 界面の streaming: `field.φ` に φⁿ⁺¹ を書く
        pullsum!(field.φ, field.g, field.flags, field.lattice; ndrange = nd)
        ## 流体: n → n+1。φⁿ⁺¹ を読み、`field.u` に uⁿ⁺¹ を書く
        fluid!(tp.gtmp, tp.ptmp, field.u, tp.g, tp.p, tp.ρ, field.φ, field.flags, tp.lattice,
               field.stencil, field.walls, tp.parameters; ndrange = nd)
        tp.g, tp.gtmp = tp.gtmp, tp.g
        tp.p, tp.ptmp = tp.ptmp, tp.p
        ## 界面の衝突: 同じ時刻の φⁿ⁺¹ と uⁿ⁺¹ で
        sharpen!(field.gtmp, field.g, field.φ, field.flags, field.u, field.lattice, field.stencil,
                 field.walls, field.ωs, field.ωa, field.sharpening; ndrange = nd)
        field.g, field.gtmp = field.gtmp, field.g
    end
    KA.synchronize(tp.backend)
    field.nsteps += n
    tp.nsteps += n
    return nothing
end

# ---- 結果の取り出し ----

"""
    scalar(tp::TwoPhase)

現在の `φ` をホストの `Array` で返す。固体節点には 0 が入る。
"""
scalar(tp::TwoPhase) = Array(tp.phase.φ)

"""
    velocity(tp::TwoPhase)

現在の速度場をホストの `Array` で返す。形は `(格子寸法..., D)`。固体節点はゼロ。
"""
velocity(tp::TwoPhase) = Array(tp.phase.u)

"""
    density(tp::TwoPhase)

現在の密度場 `ρ = ρ₀ + φ (ρ₁ - ρ₀)` をホストの `Array` で返す(`φ` のはみ出しは切り詰める)。
固体節点には `φ = 0` の相の密度が入る。
"""
density(tp::TwoPhase) = (prm = tp.parameters; map(φ -> twophase_density(prm, φ), scalar(tp)))

"""
    pressure(tp::TwoPhase)

現在の圧力場 `p = P c_s² = p* ρ c_s²` をホストの `Array` で返す。物理的に意味があるのは差だけで、基準は
初期値で決まる(既定の設定では基準を変えても結果は変わらない。[`TwoPhase`](@ref) の「圧力の基準」)。
固体節点はゼロ。
"""
pressure(tp::TwoPhase) = Array(tp.p) ./ 3
