# 検証に使う文献の参照値と照合の状態

`scripts/`、`notebooks/`、`test/`、`skills/` で検証に使っている文献の値と、その出典、照合の状態をまとめる。
照合は 2026-12-13 に行った。論文の表は転載せず、検証に使う数値と出典の場所だけを書く。

照合の状態は次の4つで書く。

- **原典で確認**: 論文そのもの(出版版、著者最終稿、著者が配布するプレプリント)の表・式で確かめた。
- **公式データで確認**: ベンチマークの主催者が配布するページやデータファイルで確かめた。主催者の
  データファイルから自分で読み取った値は「公式データから算出」、主催者の配布先から取得できず第三者の
  写しで確かめたものは「公式データの写しで確認」と書き分ける。
- **二次資料で確認**: 原典に届かず、転載や引用で確かめた。転載がいくつ一致したかを書く。
- **未照合**: 確かめられなかった。推測で埋めていない。

## 一覧

| 値 | 出典 | 状態 | 使っている場所 |
|---|---|---|---|
| lid-driven cavity の中心線の速度(Re = 100、400、1000) | Ghia, Ghia & Shin, J. Comput. Phys. 48, 387 (1982), Table I、II | 二次資料で確認(Table I は2つ、Table II は3つの転載が一致) | `test/validation.jl`、`scripts/02_taylor_green_cavity.jl` |
| 円柱 2D-1: C_D = 5.57953523384、C_L = 0.010618948146 | FEATFLOW のベンチマークのページ(Nabh 1998 のスペクトル法による値として掲載) | 公式データで確認(Nabh の報告は見ていない) | `scripts/07_cylinder_drag.jl`、`skills/latticeboltzmann-simulation-setup/scripts/cylinder_open_boundary.jl` |
| 円柱 2D-1 の範囲: C_D 5.57〜5.59、C_L 0.0104〜0.0110 | Schäfer & Turek (1996), Table 3 | 原典で確認 | `scripts/07_cylinder_drag.jl` |
| 円柱 2D-2 の計算例: C_Dmax 3.2200、C_Lmax 0.9859、St 0.30188 | FEATFLOW のページの Exemplary Results(Q2/P1disc、レベル6、時間刻み 1/200) | 公式データで確認 | `scripts/08_cylinder_vortex_shedding.jl` |
| 円柱 2D-2 の高精度の値: C_Dmax 3.2274、C_Lmax 0.9866(C_Lmin −1.0213)、St 0.3018 | FEATFLOW の New reference results(2014)のデータ `bdforces_q2_lv6_dt4` | 公式データから算出(ページに数値は無い) | `scripts/08_cylinder_vortex_shedding.jl` |
| 円柱 2D-2 の範囲: C_Dmax 3.22〜3.24、C_Lmax 0.99〜1.01、St 0.295〜0.305 | Schäfer & Turek (1996), Table 4 | 原典で確認 | `scripts/08_cylinder_vortex_shedding.jl` |
| 単純立方格子の球の抗力 K(φ = 0.027、0.064、0.125、0.216 で 2.008、2.810、4.292、7.442) | Zick & Homsy, J. Fluid Mech. 115, 13 (1982), Table 2 | 二次資料で確認(転載は1系統。Sangani & Acrivos の展開と 0.8% 以内で整合) | `scripts/10_sphere_drag.jl` |
| 希薄な球の配列の展開の係数(1.7601、1.5593、3.9799、3.0734) | Hasimoto (1959)、Sangani & Acrivos (1982) | 二次資料で確認(1つ) | `scripts/10_sphere_drag.jl` |
| 3次元 Taylor-Green 渦 Re = 1600 の散逸率(最大 0.01286、t = 8.97 など) | 高次精度 CFD ワークショップ(HiOCFD)の参照データ `spectral_Re1600_512.gdiag` | 公式データの写しで確認(元の配布先は取得できず、第三者の写し3つが一致) | `scripts/19_turbulence_models.jl`、`scripts/15_cumulant_collision.jl` |
| 上昇気泡ケース1・2の設定と参照値 | Hysing ら, Int. J. Numer. Meth. Fluids 60, 1259 (2009), Table I、XII、XVI | 原典で確認(FEATFLOW の配布データとも一致) | `scripts/18_two_phase_flow.jl`、`skills/latticeboltzmann-simulation-setup/references/two-phase.md` |
| Rayleigh-Taylor の設定(At = 0.5、Re = 3000、Pe = 1000、Ca = 0.26) | Fakhari, Mitchell, Leonardi & Bolster, Phys. Rev. E 96, 053301 (2017), Sec. III B | 原典で確認(著者最終稿) | `scripts/18_two_phase_flow.jl` |
| Rayleigh-Taylor の He らの設定(表面張力なしの計算) | He, Chen & Zhang, J. Comput. Phys. 152, 642 (1999) | 未照合 | `scripts/18_two_phase_flow.jl` |
| Borrvall & Petersson の補間式 `α = ᾱ q (1 − γ)/(q + γ)` | Borrvall & Petersson, Int. J. Numer. Meth. Fluids 41, 77 (2003) | 二次資料で確認(2つ) | `src/topology.jl`、`scripts/20_topology_optimization.jl` |
| pipe bend の体積率 0.25、double pipe の体積率 1/3 と流入・流出の位置 | 同上 | 二次資料で確認(2〜3つ) | `scripts/20_topology_optimization.jl` |
| double pipe: 領域 1.5 × 1 で合流する形が最小、2本のまっすぐな管は局所解 | 同上 | 二次資料で確認(2つ) | `scripts/20_topology_optimization.jl`、`skills/latticeboltzmann-simulation-setup/references/topology.md` |
| double pipe: 正方形の領域で2本の管になる | 同上 | 未照合(二次資料の図の説明からの推定) | 同上 |
| `q = 0.01` から `q = 0.1` への切り替え | 同上 | 二次資料で確認(1つ) | `scripts/20_topology_optimization.jl` |
| pipe bend が慣性で曲がる | Gersborg-Hansen, Sigmund & Haber (2005)、Alexandersen (2023) | 二次資料で確認(Alexandersen で確認。Gersborg-Hansen らは見ていない) | 同上 |
| Stokes 流れの最小抗力形状(3次元): 先端が頂角 120° の円錐に接する | Pironneau, J. Fluid Mech. 59, 117 (1973) | 原典で確認 | `scripts/22_shape_optimization.jl`、`skills/latticeboltzmann-simulation-setup/references/shape-optimization.md` |
| 同(2次元): 先端の内角 102.5° | Richardson, Proc. R. Soc. Lond. A 450, 603 (1995) | 二次資料で確認(1つ) | 同上 |
| Navier-Stokes 流れの2次元の物体の前端: 90° の楔 | Pironneau, J. Fluid Mech. 64, 97 (1974) | 原典で確認 | `scripts/22_shape_optimization.jl` |
| double shear layer の初期条件(κ = 80、δ = 0.05、擾乱 δ sin 2π(x + 1/4))と Re = 10000 | Minion & Brown, J. Comput. Phys. 138, 734 (1997) | 二次資料で確認(1つ。このリポジトリは同じ初期条件で Re = 30000) | `scripts/11_regularized_collision.jl`、`scripts/15_cumulant_collision.jl`、`scripts/19_turbulence_models.jl` |
| WALE の定数(`C² ≈ 10.6 C_s²`、`C_s = 0.18` に対して 0.55〜0.6) | Nicoud & Ducros (1999) | 未照合(`src/turbulence.jl` の docstring。`C = 0.325` が OpenFOAM の既定値であることだけ確認) | `src/turbulence.jl` |
| 3次元の変形流れ(半径 0.15 の球を (0.35, 0.35, 0.35) に置く) | LeVeque (1996) | 未照合 | `scripts/16_phase_field.jl` |

## 個別の記録

### Ghia, Ghia & Shin (1982)

- 原論文の表には届いていない(出版社のページは有料、DTIC の報告書は取得できなかった)。
- 次の転載で、Re = 100、400、1000 の列が1点を除いて一致した(Table I は gist と OpenCMISS の2つ、Table II は
  gist、musubi、roomate の3つ)。musubi のファイルには OCR 由来と思われる誤記(`O.12317`、`~0.36214`)があり、
  ほかとは別に入力されたものとみているが、転載どうしが独立かどうかは確かめていない。
  - ivan-pi の gist: Table I <https://gist.github.com/ivan-pi/3e9326d18a366ffe6a8e5bfda6353219>、
    Table II <https://gist.github.com/ivan-pi/caa6c6737d36a9140fbcf2ea59c78b3c>
  - OpenCMISS の例題 `OpenCMISS/examples` の `FluidMechanics/NavierStokes/LidDrivenCavity/doc/ghia.txt`(Table I)
  - musubi(APES)`apes-suite/musubi-source` の
    `examples/fluid_incompressible/benchmark/LidDrivenCavity/LDC_Simple/referenceDatas/velocityY_GeometryCenter.txt`(Table II)、
    `roomate/Lattice-Boltzmann-Method` の `csv/Ghia82data_uy.csv`(Table II)
- 一致しない点・疑わしい点(比較から外している):
  - Table II、Re = 1000、x = 0.9063: gist は −0.51500、musubi と roomate は −0.51550。
  - Table II、Re = 400、x = 0.9063(−0.23827): gist の注記に「おそらく誤り」。前後の点(−0.22847、−0.44993)と比べても不自然。
  - Table I、Re = 3200、y = 0.4531: gist は −0.86636(前後の点と合わない)、OpenCMISS は −0.086636(ほかの値と桁数が違う)。
    原典の値は確かめていない(このリポジトリでは使っていない)。
- 測定値(`scripts/02_taylor_green_cavity.jl`、U = 0.05、TRT): 最大の差は Re = 100 で N = 64、128 とも
  lid の速度の 0.4〜0.6%、Re = 400 で N = 64 が 2%、N = 128 が 0.8%、Re = 1000 で N = 64 が 4%、N = 128 が 1.4%。

### Schäfer & Turek (1996)

- 原典: M. Schäfer, S. Turek, "Benchmark computations of laminar flow around a cylinder", Flow Simulation with High-Performance Computers II (1996)
  所収(書誌は FEATFLOW のページの記載による)。
  プレプリント版の PDF(<https://www2.karlin.mff.cuni.cz/~hron/NMMO403/dfg_benchmark_results.pdf>、講義のページに置かれた写し)の
  Table 3(2D-1)と Table 4(2D-2)の lower bound / upper bound の行で確認した。
- FEATFLOW のページ:
  - 2D-1 <https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark1_re20.html>
  - 2D-2 <https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark2_re100.html>。
    「New reference results」の `20141124_dfg_bench2_official.zip` の `bdforces_q2_lv6_dt4`(t = 9〜10、
    時間刻み 1/1600、列は時刻・抗力係数・揚力係数)の最大・最小と、揚力が負から正に変わる時刻の間隔から求めた。
    レベル5・時間刻み 1/1600 では 3.2266、0.9862、0.3019、レベル6・時間刻み 1/400 では 3.2274、0.9863、0.3018。
- 高精度の C_Lmax(0.9866)は 1996 年の範囲(0.99〜1.01)の外にある。範囲は当時の参加グループの結果から
  決めたもので、後の高精度の計算とは少しずれている。
- 揚力の符号: 2D-1 で FEATFLOW(+0.0106)と `scripts/07_cylinder_drag.jl`(+0.0107〜0.0109)の符号が一致し、
  2D-2 でも |C_Lmin| > C_Lmax の関係が一致するので、最大どうしを比べている。

### Zick & Homsy (1982) と希薄な展開

- 原論文(J. Fluid Mech. 115, 13–26)は見ていない。
- 転載: Basilisk のテスト <http://basilisk.fr/src/test/spheres.c>(Table 2 から引いたとコメントがある)と、
  それを写した <https://basilisk.fr/sandbox/ghigo/src/test-stokes/spheres.c>。同じ系統なので転載としては1つ。
- 独立の確認: Sangani & Acrivos (1982) の展開
  `1/K = 1 − 1.7601 φ^(1/3) + φ − 1.5593 φ² + 3.9799 φ^(8/3) − 3.0734 φ^(10/3)` は
  K = 2.008、2.810、4.289、7.383 を与え、φ = 0.125 までは表と 0.1% 以内、φ = 0.216 で 0.8% 違う。
  係数は Gas-solid flow の DNS の報告書(OSTI 1183009、式 (21)、(22))からの引用で、Sangani & Acrivos の原論文は見ていない。
  同じ報告書は、Zick & Homsy の誤差を最大 2% 程度としている。

### 3次元 Taylor-Green 渦 Re = 1600

- 参照データ `spectral_Re1600_512.gdiag`(列: 時刻、運動エネルギー、散逸率 −dE/dt、エンストロフィー。
  U = L = 1、E(0) = 0.125)。元の配布先 <https://cfd.ku.edu/hiocfd/spectral_Re1600_512.gdiag> は現在 HTML を返す。
  次の写しを取得し、2000 行の散逸率が3つとも一致することを確かめた:
  `Pele-Suite/PeleC` の `Exec/RegTests/TG/refdata/`、`NVIDIA/cuDecomp` の `examples/cc/taylor_green/data/`、
  `slitvinov/dns` の `data/ref/`。
- 散逸率の最大は 0.012858(t = 8.97)。t = 4、6、8、9、10、12、16 で 0.0021、0.0055、0.0104、0.0129、0.0113、
  0.0084、0.0036。E(10)/E(0) = 0.596。
- van Rees ら (J. Comput. Phys. 230, 2794 (2011)) は同じ問題の擬似スペクトル法 512³ の計算を報告しているが、
  上のファイルとの関係(同じ計算かどうか)は確かめていない。数値は上のファイルから取る。

### Hysing ら (2009)

- 原典: Int. J. Numer. Meth. Fluids 60, 1259–1288。出版版の PDF(<https://www.karlin.mff.cuni.cz/~hron/NMMO403/1934_ftp.pdf>、
  講義のページに置かれた写し)の Table I(設定)、Table XII(ケース1)、Table XVI(ケース2)で確認した。
- 設定: 領域 1 × 2、半径 0.25 の気泡を (0.5, 0.5) に置く、上下は滑りなし、左右は滑りあり(Sec. 2.2)。
  ケース1: ρ₁ = 1000、ρ₂ = 100、μ₁ = 10、μ₂ = 1、g = 0.98、σ = 24.5(Re = 35、Eo = 10)。
  ケース2: ρ₂ = 1、μ₂ = 0.1、σ = 1.96(Re = 35、Eo = 125)。Re = ρ₁ √(gL) L / μ₁、Eo = ρ₁ g L² / σ、L = 2r₀。
- ケース1(3グループ): 円形度の最小 0.9011〜0.9013(t = 1.875〜1.904)、上昇速度の最大 0.2417〜0.2421
  (t = 0.921〜0.931)、y_c(3) = 1.0799〜1.0817。
- ケース2(3グループ): 円形度の最小 0.4647〜0.5869(TP2D は t = 2.40、ほかの2つは t = 3.0)、
  上昇速度の1つ目の極大 0.2502〜0.2524(t = 0.728〜0.733)、2つ目の極大 0.2393〜0.2440(t = 1.98〜2.07)、
  y_c(3) = 1.1249〜1.1380。
- FEATFLOW の配布データ <https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/bubble/bubble_reference.html>
  (`c1g1l7.txt` など、各グループの最も細かい格子)から読み取った値も上と一致した。

### Rayleigh-Taylor 不安定

- Fakhari ら (2017) の著者最終稿 <https://link.aps.org/accepted/10.1103/PhysRevE.96.053301> の Sec. III B:
  領域 [0, L] × [−2L, 2L]、上下は壁、左右は周期、界面 0.1 L cos(2πx/L)(式 (39))、At = 0.5、
  Re = ρ_H √(gL) L / μ_H = 3000、μ* = 1(粘性の比)、Ca = μ_H √(gL) / σ = 0.26、Pe = √(gL) L / M = 1000、
  ξ = 5、L = 256、時間の単位 √(L/(g At))。このリポジトリは動粘性係数を等しくしていて(μ の比は 3)、
  界面の幅は W = 4。泡とスパイクの位置は図だけで、表は無い。表面張力なしの計算は Fakhari らには無い。
- Ren ら, Phys. Rev. E 94, 023311 (2016) の著者最終稿も同じ領域・初期の界面・Re・Pe を使っている。
- He, Chen & Zhang (1999) の原論文は見ていない。

### Borrvall & Petersson (2003)

- 原論文は見ていない。次の二次資料で確かめた。
  - Papadopoulos, Farrell & Surowiec, "Computing multiple solutions of topology optimization problems"
    (arXiv:2004.11797): 補間式 `α(ρ) = ᾱ (1 − ρ(q+1)/(ρ+q))`(式 (2.1))、
    double pipe の設定(γ = 1/3、ᾱ = 2.5 × 10⁴、q = 1/10、流入・流出の中心 y = 1/4、3/4、幅 1/6)、
    局所解と大域解の2つが存在すること。§4.2 で、流出を自然境界条件にすると別の最小解が現れることを示している。
  - Papadopoulos & Süli, arXiv:2102.10408: double pipe の領域が (0, 3/2) × (0, 1)(Borrvall & Petersson の Sec. 4.5)、
    局所解が「まっすぐな2本の管」、大域解が「両口スパナ形」(合流する形)。
  - Alexandersen, "A detailed introduction to density-based topology optimisation of fluid flow problems with
    implementation in MATLAB"(arXiv:2207.13695): pipe bend の体積率 0.25、
    double pipe の体積率 1/3、領域 1.5 で合流すること、Borrvall & Petersson の補間は RAMP と q の逆数の関係にあること、
    Navier-Stokes 流れで pipe bend が Re とともに曲がること(流入の最大流速と幅による Re = 10、100、500。
    この論文は Gersborg-Hansen ら (2005) も同じ問題を扱ったと書いているが、そちらは見ていない)。
    この論文は Borrvall & Petersson の目的関数の値として 25.67(領域 1)、27.64(領域 1.5)を挙げているが、
    このリポジトリでは使っていない(pipe bend の段落には double pipe の値がそのまま写っているように見える)。
  - Olesen, Okkels & Bruus(arXiv:physics/0410086): q = 0.01 で解いてから
    q = 0.1 で解き直す手順を Borrvall & Petersson が勧めていると書いている。

### Pironneau と Richardson

- Pironneau, J. Fluid Mech. 59, 117–128 (1973)(doi:10.1017/S002211207300145X): 3次元の一様流で、体積を
  固定した最小抗力の物体は前後の先端が角度 120° の円錐になる(要旨)。Montenegro-Johnson & Lauga
  (arXiv:1411.4783)も半頂角 60° としている。
- Pironneau, J. Fluid Mech. 64, 97–110 (1974)(doi:10.1017/S0022112074002023): 層流(Navier-Stokes)に拡張し、
  面積を固定した2次元の最小抗力の物体の前端が 90° の楔になることを境界層の議論で示す(要旨、§4)。
- Richardson, Proc. R. Soc. Lond. A 450, 603 (1995): 2次元の Stokes 流れの最適形を解析的に求めた。
  先端の内角 102.5° は Hinton & Dalwadi, J. Fluid Mech. 1029, A45 (2026)(doi:10.1017/jfm.2026.11194)の
  記述による。Richardson の原論文は見ていない。

### Minion & Brown (1997)

- 原論文は見ていない。Asinari ら, "Link-wise artificial compressibility method"(arXiv:1111.2142)の式 (13) と
  本文: u = tanh(k(y − 1/4))(y ≤ 1/2)、tanh(k(3/4 − y))(y > 1/2)、v = δ sin(2π(x + 1/4))、k = 80、δ = 0.05、
  Re = 1/ν = 10000(領域 [0, 1]²、速度の単位 1)。このリポジトリは同じ初期条件で Re を3倍の 30000 にしている。
