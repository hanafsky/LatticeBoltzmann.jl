# Brinkman 多孔度モデルとトポロジー最適化

数値と結果は notebooks/20_topology_optimization.md(Apple M2、倍精度、D2Q9、TRT)にあるもの。
少数のパラメータで決まる物体の形(SDF から多孔度、または補間 bounce-back)の最適化は
references/shape-optimization.md。

## Brinkman 多孔度モデル(`brinkman`)

`Simulation(...; brinkman = α)` で、節点ごとの逆透過率 `α` による抵抗力 `-α ρ u` を掛ける。
`α = 0` はただの流体、大きい `α` は流れを通しにくい多孔質(固体の近似)。

- `α` は数、格子と同じ寸法の配列、添字を受ける関数のどれか。範囲は `0 ≤ α < 2`(格子単位の上限。
  外れると `ArgumentError`)。開境界の節点では 0 にする(0 でなければ `ArgumentError`)。
- あとから `set_inverse_permeability!(sim, α)` で入れ直せる(分布はそのまま)。そのためには
  構築時に `brinkman` を指定しておく(はじめが流体だけなら `brinkman = 0`)。現在の値は
  `inverse_permeability(sim)`。
- `Smagorinsky` とは併用できる(随伴も)。`WALE` とは併用できない(`ArgumentError`)。
- `α = 0` を指定した計算は、指定しない計算と同じ分布になる(notebooks/20)。
- 精度(notebooks/20、34 節点の流路と Brinkman 方程式の解析解): 相対誤差は TRT で 2.4e-4(`α = 0.002`)から
  2.2e-2(`α = 1.9`)、BGK で 1.4e-3 から 7.5e-2。`α` が大きいほど境界層が格子幅より薄くなり誤差が増える。
- `α` が 2 未満なので固体の中にも弱い流れが残る(`α = 0.2` で流量は流体だけの 6e-3 倍)。
  壁をはっきり置きたいなら `solid` を使う。

## トポロジー最適化

設計変数 `γ`(格子と同じ寸法、1 が流体、0 が固体)から逆透過率を作り、定常流れの目的関数を
体積率の制約のもとで小さくする。実行できる最小の例は scripts/topology_pipe_bend.jl。

1. `brinkman = 0`、`T = Float64`、CPU、`TwoGrid` で `Simulation` を作る(随伴の条件。
   references/adjoint.md)。流入は `velocity_bc`、流出は `density_bc`。
2. `design = TopologyDesign(sim; radius, αmax, q = 0.1, β = 1, η = 0.5, fluid, solid)`。
   写像は 円錐の密度フィルタ(`radius`)→ tanh の Heaviside 射影(`β`、`η`)→ 補間
   `α = αmax q (1 - γ̄) / (q + γ̄)`。`αmax < 2`。流入・流出のすぐ内側は `fluid` で流体に固定する。
3. 目的関数を選ぶ。圧力損失は `pressure_objective(sim, region)`(流入のすぐ内側の列を `region` に。
   開境界の節点そのものは数えない)。ほかに `BrinkmanDissipation()`、`FlowRate`、`KineticEnergy`。
4. `topology_optimize!(γ, sim, objective, design; volume, iterations = 50, steady, adjoint, callback)`。
   1回の反復は、`α` を入れる → `steady_state!` → `steady_adjoint`(前の随伴変数から)→
   `design_gradient` → `mma_update!`(制約1本の MMA)。戻り値は反復ごとの `value`(更新前の値)、
   `volume`、`change`、`converged`。
5. 最後の設計は `steady_state!(sim)` で定常まで進めてから `objective_value(sim, objective)` で評価する。

部品だけを使うこともできる: `physical_density`、`inverse_permeability(design, γ)`、
`design_gradient(design, γ, r.brinkman_field)`、`volume_fraction`、`volume_gradient`、
`MMA(n; move = 0.2)` と `mma_update!`。

### continuation と局所解(notebooks/20)

- `design.q` と `design.β` は反復の途中で書き換えられる(`callback` の中で)。notebooks/20 は
  `q = 0.01` で始めて 25 回目に `0.1`、`β` を 1 → 2 → 4 → 8 と上げた。切り替えた直後は目的関数が跳ねる
  (切り替えの前後の値は比べられない)。
- 横長(150×100)の double pipe は、`q = 0.01 → 0.1` で始めたときだけ中央で1本に合流した。はじめから
  `q = 0.1` だと2本の管のままで、圧力損失が 41% 大きい局所解になった。
- 最適化ループの反復には順方向・随伴の反復数の上限を付けるので、はじめのうち感度は近似になる
  (80 回のうち、両方が収束した反復は 11〜50 回)。

### 結果の記録と限界(notebooks/20)

- 最適化ループ全体の勾配は、定常まで計算し直した差分と 5.5e-8(50×50)、2.9e-8(100×100)で一致。
- pipe bend(100×100、体積率 0.25): Re ≈ 2.7 でも Re ≈ 33 でも、流入と流出を斜めに結ぶまっすぐな管に
  なった。円弧にはならなかった。80 回の反復で 1〜1.5 分。
- double pipe(体積率 1/3): 正方形(100×100)では2本のまっすぐな管、横長(150×100)では合流する管。
- Borrvall & Petersson (2003) との比較は形を見比べただけで、目的関数の値は論文と比べていない
  (目的関数の定義と、流出の境界条件が違う。論文は流出でも速度を与える)。原論文は見ていない。
  補間式、体積率、横長(1.5 × 1)の double pipe で合流する形が最小になることは二次資料で確認した
  (docs/references.md)。慣性が効くと pipe bend が曲がることは Alexandersen (2023) で確認した。その Re の目安
  (流入の最大流速と幅で 10 ならほぼまっすぐ、100 で曲がる)は、ここでの Re ≈ 33(同じ定義で約 50)と矛盾しない。
- `αmax`(0.25 だけ)や `q` を変えたときの形の違い、3次元、GPU は試していない。
