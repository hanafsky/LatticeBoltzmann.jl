# LBM の過去10年(2016〜2026年)の技術的な進展

第1部は衝突演算子・乱流と圧縮性・境界条件、第2部は多相流・GPU と HPC・随伴法と自動微分・機械学習・代表的なコード。

# 第1部

deep-research ワークフロー(2026-12-14)の結果。5 つの観点で検索し、26 の一次資料を取得、127 件の主張を抽出した。そのうち 25 件を 3 票の反証的検証にかけ、24 件が確認、1 件が反証された。検証まで届いたのは (1) 衝突演算子、(2) 乱流と圧縮性、(5) 境界条件だけで、その他の分野は「未検証」である(進展が無いという意味ではない)。

## 要約

この10年(2016〜2026)のLBM研究でまず確立したのは、衝突演算子の理論的な整理と安定性の評価である。raw / central / cumulant / regularized の各モーメント空間は、2019年に一つの数学的枠組みで記述された。D2Q9の線形安定性解析と数値比較では、再帰正則化(RR)と、その正則化版である central-Hermite / cumulant が低粘性・有限Mach数で最も安定と分かった。ただし安定化の代償として、劣解像時に異方的で過大な散逸が生じる。また、D2Q9多項式平衡では Ma≈0.73 という上限を衝突演算子だけで越えることはできない。乱流LESでは cumulant・HRR・MRT+SGS が実用水準に達し、商用・研究コード(ProLB、Musubi など)で高揚力翼の壁モデルLESや空力騒音の直接計算に使われている。一方、乱流の壁境界条件には合意がなく、全抵抗の予測にも課題が残る。圧縮性流れには、LBMと有限体積法を組み合わせたハイブリッド法でD2Q9のまま超音速(Ma 1.5)まで届いた例がある。なお、今回の検証を通った根拠は(1)衝突演算子・(2)乱流と圧縮性・(5)境界条件に限られる。多相流、GPU/HPC実装、随伴法・自動微分、機械学習との融合、主要コード(FluidX3D、waLBerla、XLB など)は、検証済みの根拠がなく本報告では評価できていない。

## 確認された主張

### 1. (信頼度 medium、票 3-0 (2件を統合))

衝突演算子の統一理論: Coreixas, Chopard & Latt (Phys. Rev. E 100, 033305, 2019) は、SRT/MRT 衝突モデルを raw moment / central moment / cumulant / regularized の各形式で一つの数学的枠組みに定式化した。多項式基底(非直交・直交・Hermite)と格子(D1Q3, D2Q9, D3Q19, D3Q27)をまたいで、衝突後分布の陽な表式を直接比較できるようになった。

根拠: アブストラクトに 'proposes a formalism that describes all these methods within a common mathematical framework' とあり、対象として 'raw moment, central moment, cumulant or regularized form' と 'several bases (non orthogonal, orthogonal, Hermite)' が挙げられている(3-0)。等温LBMに限った理論比較で、数値的な安定性ベンチマークは含まない。entropic/KBC と HRR は明示的には対象外。

出典: https://arxiv.org/abs/1904.12948

### 2. (信頼度 high、票 3-0 ×4 (4件を統合))

正則化系の安定性とその代償: D2Q9・静的緩和パラメータの比較では、SRT-RR(再帰正則化)と REG-CHM、REG-K(正則化 central-Hermite / cumulant)が、低粘性・有限Mach数の等温流で最も安定かつ高精度だった。線形安定性解析でも RR が最も安定で、特に零粘性極限での改善が大きい。部分4次平衡の RR4* が最も広い安定Mach数範囲を示した。一方、元の射影正則化(PR, Latt & Chopard型)は、最大安定Mach数で見ると BGK より線形的に不安定だった。実用上安定に見えるのは成長率が小さいためと説明されている(N=4, τ=1e-5, Ma=0.2 で max(ωi)/τ が PR≈150、BGK≈2000)。すべての正則化モデルに共通する性質は二つある。(1) モードフィルタリング。これが安定化の主因である。(2) 劣解像時に物理モード(せん断・音響)の散逸が誤り、強く異方的になる。場合によっては目標粘性の数桁大きい。高次モーメントを平衡に固定する衝突モデル一般で同じことが起こると予想されており、安定性と精度のトレードオフは未解決である。

根拠: Coreixas, Wissocq, Chopard & Latt (Phil. Trans. R. Soc. A 378, 2020) の結論は 'SRT-RR, REG-CHM and REG-K ... are the best candidates'。Wissocq, Coreixas & Boussuge (PRE 102, 053305, 2020) は 'recursive regularization turns out to be the most stable model'、'PR models are overall linearly less stable than the standard BGK model'、'Two major properties shared by every regularized model' と述べている。2本の一次・査読論文で、いずれも 3-0。精度比較は上位3モデルについて渦移流1ケースのみで、著者は 'first results' としている。2D のみで、3D 格子はさらに頑健性が落ちると予想されている。後続の Wissocq & Sagaut (2022) は高次 Knudsen 効果による過散逸として、このメカニズムを説明している。

出典: https://arxiv.org/abs/2002.05265, https://arxiv.org/pdf/2006.07353

### 3. (信頼度 high、票 3-0)

D2Q9 の Mach 数上限: 多項式平衡を使う D2Q9-LBM では、どの衝突モデルも離散速度ボルツマン方程式の臨界 Mach 数 Ma_c = √3−1 ≈ 0.73 を越えられない。この上限の原因は衝突演算子ではなく、格子(速度離散化、O(Ma^3) 誤差)と平衡分布にある。回避するには、D2V17 のような大きな格子、補正項、エントロピック平衡、shifted lattice や PonD、ハイブリッド法など、格子か平衡の側を変える必要がある。

根拠: 2002.05265 に 'none of them can help D2Q9-LBMs (based on polynomial equilibria) exceeding the Mach number upper limit (Mac ≈ 0.73)' とある。2006.07353 も独立に 'whatever the adopted collision model, a ceiling cannot be exceeded at Ma = 0.73' と述べている(3-0)。検証対象は raw / Hermite / central / central-Hermite / cumulant / RR の SRT・REG 版。KBC などの動的演算子は十分には検討されていない。

出典: https://arxiv.org/abs/2002.05265, https://arxiv.org/pdf/2006.07353

### 4. (信頼度 medium、票 3-0, 3-0, 3-0, 2-1, 3-0 (5件を統合))

エントロピック/KBC 法をめぐる論争(2015年の背景で、期間の起点にあたる): Bösch, Chikatamarla & Karlin (PRE 92, 043309, 2015) は KBC 多緩和エントロピック法を3次元化し、高Re乱流で 'outstanding numerical stability' を示すと主張した。ただし Re の上限や解像度は数値で示されていない。Mattila ら (PRE 91, 063010, 2015) の検証結果は次のとおり。L=128、Re=3×10^4 では BGK が t*≈0.3 で、γ=1/β 固定の central-moment 法が t*≈2.5 で発散した。エントロピック安定化法と2種の正則化法は安定だった。二重周期せん断層(L=256、Re=8×10^4)では、エントロピック安定化を使う3スキームは安定だったが、渦度場が歪み、偽の渦が現れた。高次非平衡モーメントをフィルタする正則化法には乱れが出なかった。さらに、局所的に決まる無制約の γ が主要誤差項に入るため、精度の次数が落ちうる(max|γ|∝1/格子間隔 から1次精度を示唆)。KBC 原論文が報告した BGK 比4桁の安定性向上(L=128 で Re~10^7)は、Mattila らが二次的に引用しているもので、'warrants further investigation' と付記されている。

根拠: KBC の安定性は著者自身の評価で、3-0。Mattila らの数値結果は 3-0。精度低下の主張は 2-1 の分割票で、1次精度という主張はヒューリスティックな推論にとどまる。KBC 側は別のテスト(減衰一様等方乱流)で2次収束を報告しており、劣解像での問題と見るのが妥当。どちらの論文も2015年で、対象期間の直前にあたる。

出典: https://arxiv.org/abs/1507.02518, https://jyx.jyu.fi/bitstream/123456789/48561/1/mattilakketalphysreve.91.063010.pdf

### 5. (信頼度 medium、票 3-0 ×3 (3件を統合))

乱流 LES における衝突演算子の比較: 円柱周り流れ Re=3900 の LES (Spinelli ら, DLR, Computers & Fluids 255, 2023, ソルバ Musubi) では、パラメトライズド cumulant + 暗黙的LES(ILES)が実験(PIV)と最もよく一致した。次点は MRT+WALE と HRR+Vreman で、どれも良好な範囲にある。射影再帰正則化(PRR, σ=0)は2次非平衡 Hermite 係数を有限差分で再構成するため散逸が強く、Reynolds 応力を大きく過小評価した。性能面(AMD EPYC 7601 ノード)では、D3Q27 の cumulant が D3Q19 の他モデルより MLUPs/node で速かった。全モデルが最大 16,384 コアで強スケーリング効率60%超を保ち、cumulant は256ノードで約70%に達した。

根拠: アブストラクトに 'The Cumulant scheme uses an ILES ... shows the best agreement ... followed by MRT with WALE, and HRR with Vreman'、結論に 'PRR fails to reproduce the trend of the Reynolds stresses' とある(3件とも 3-0)。注意点は三つ。MRT は D3Q27 で安定化できず、D3Q19 のみの結果である。cumulant の速さは、ILES(局所データのみ)と Vreman SGS・有限差分勾配の違い、およびデータ局所性と交絡しており、衝突カーネル単体の優位を示すものではない。1ソルバ・1ケース・CPU のみの結果である。

出典: https://elib.dlr.de/194583/2/1-s2.0-S0045793023000580-main.pdf

### 6. (信頼度 medium、票 3-0 ×2 (2件を統合))

産業的な壁モデルLES・空力騒音での LBM: DLR は商用 LBM ソルバ ProLB v2.6.3 (D3Q19) を使い、LEISA2/BANC Category 6 の DLR/ONERA F16 三要素高揚力翼(M=0.18、Re_c≈1.23×10^6、AoA 6.15°)で壁モデルLESと遠方場音響の直接計算(DNC)を行った。スパン長 5% / 10% / 20%c に対し、格子は 48 / 75 / 95 百万点、細分化レベルは 7 / 8 / 9。ProLB は HRR-BGK 衝突(σ_HRR=0.98 で LB と有限差分の非平衡部をブレンド)によって高Reを安定化し、細粗格子界面での偽ノイズを抑える。SGS は Shear-Improved Smagorinsky (Cs=0.18)、壁は逆圧力勾配・曲率・近壁減衰の補正付き対数則壁関数である。

根拠: Soni, Ewert, Delfs & Masilamani, AIAA 2022-2918。'ProLB version 2.6.3 was used'、'Hybrid Recursive Regularized BGK (HRR-BGK) ... σHRR = 0.98'、Table 1 の格子数(2件とも 3-0)。HRR(Jacob ら 2018)が格子細分化界面のノイズ対策として産業コードに入っていることを示す。σ=0.98 はこの研究での設定値で、既定値とは限らない。論文自体が 'towards WMLES-LBM' という探索的な研究と位置づけている。

出典: https://elib.dlr.de/189198/1/AIAA22-Malav_Soni.pdf

### 7. (信頼度 medium、票 3-0 ×2 (2件を統合))

埋め込み境界法と補間 bounce-back の比較: 乱流(円管 Re_τ=180、多数の解像球粒子を含む減衰一様等方乱流)の LBM 計算で比べると、拡散界面型の埋め込み境界法(IBM)は界面内の局所速度勾配を正しく計算できない。そのため壁面・粒子表面近くの散逸率と粘性拡散を大きく過小評価し、壁に近づくと非物理的に減少することもある。補間 bounce-back(IBB)は鋭い界面を保つので、この問題がない。近壁の勾配量を除けば、十分な格子解像度があれば、両手法とも連続相・分散相の大半の乱流統計を正確に再現する。

根拠: Peng, Ayala, Brändle de Motta & Wang, Computers & Fluids (2019), Part II。'its inaccuracy in computing the local velocity gradients inside the diffused surface ... significantly underestimated local dissipation rate'(2件とも 3-0)。対象は標準的な拡散型 IBM(IBM-U/IBM-B)のみで、鋭界面型や補正型 IBM には当てはまらない可能性がある。IBB にも解像度由来の誤差はある。IBM は拡散界面が音響ノイズを減衰させるため、数値的に安定しやすいという利点も指摘されている。

出典: https://arxiv.org/pdf/1906.05448

### 8. (信頼度 medium、票 2-1, 3-0, 3-0 (3件を統合))

LBM-RANS と乱流壁境界条件(未解決課題): INTA(スペイン)の2次元 LBM-RANS ソルバ (Ponsin & Lozano, Physics of Fluids 38, 015169, 2026) は、曲面壁の VN(Virtual Node)スリップ速度 bounce-back、解析的な平衡壁関数、有限差分の SA-neg モデルを多レベル適応直交格子上で組み合わせる。NACA0012(Re=6×10^6、M=0.15)では、摩擦抗力の粗格子から超細格子への変化が3%未満だった。α=0° で Fluent との差は1%未満、α=10° で CFL3D との差は約9%。MD-30P30N 多要素翼(M=0.2、Re=9×10^6、α=8.1°)では、超細格子で揚力が NASA FUN3D と約2.2%差で一致した。ただし実験値とは約9%の過大で、全抵抗は実験・FUN3D の両方より大きく過大評価された。全抵抗は圧力抵抗の微妙なバランスで決まり、前縁の直交格子解像度の不足が効いている。平衡壁モデルの限界でフラップ後縁の剥離も再現できていない。著者らは、LBM で頑健な乱流壁境界条件を作ることは未解決で、最良の手法について文献上の合意はないと述べている。

根拠: 'the skin-friction drag varies by less than 3%'(2-1 の分割票)、'the total drag remains significantly overpredicted'(3-0)、'the development of robust wall-boundary conditions for LBM remains an open challenge ... no clear consensus'(3-0)。iMEM(Gehrke)や Pasquali の手法が cumulant 演算子に依存し移植性が低いことにも触れている。結果は2D に限られる。

出典: https://arxiv.org/pdf/2601.18443

### 9. (信頼度 medium、票 3-0 ×2 (2件を統合))

圧縮性への拡張(ハイブリッド LBM): Renard, Feng, Boussuge & Sagaut (Computers & Fluids 219, 104867, 2021) は、標準の D2Q9 格子で質量・運動量を LBM、エントロピー型エネルギー式を有限体積法で解くハイブリッド LBM を提案した。著者らは、理想気体の Navier-Stokes-Fourier 方程式を亜音速から超音速まで再現できると主張している。前身の Feng らのモデルは HRR 衝突(自由パラメータ1つ)で高亜音速まで計算できたが、Ma≥1 で発散した。改良版(格子閉包補正項の新しい離散化、多原子気体の粘性応力の補正、粘性発熱項の新しい離散化)は、せん断波テストの Ma=1.0 と 1.5 で安定だった。粘性の相対誤差は ν=0.1 で約7×10^-4 %、ν=0.05 で約1.6×10^-3 %。

根拠: アブストラクトに 'resolves the mass and momentum equations with an LBM algorithm, and resolves the entropy-based energy equation with a finite volume method ... valid from subsonic to supersonic regimes' とあり、Table 1 で原モデルが Ma 1.0/1.5 で発散(∅)している(2件とも 3-0)。この方法は Ma≈0.73 の上限を衝突演算子ではなく方程式系のハイブリッド化で回避している。超音速の実証は中程度の Mach 数のテストケースにとどまり、ロバスト性の限界は別論文(arXiv:2006.08477)で扱われている。

出典: https://arxiv.org/pdf/2002.03644

## 注意点

1. 対象範囲の大きな欠落: 検証を通った24件は、(1)衝突演算子、(2)乱流・圧縮性、(5)境界条件にしか対応していない。(3)多相流(保存型 Allen-Cahn、高密度比、自由表面、pseudopotential)、(4)GPU/HPC実装(esoteric pull/AA pattern、FP16 保存、マルチGPU、格子細分化)、(6)随伴LBM・自動微分・トポロジー最適化、(7)機械学習との融合、(8)主要コード(FluidX3D、waLBerla/lbmpy、XLB、Lettuce、OpenLB、Palabos、PowerFLOW/XFlow)には、検証済みの根拠が1件もない。本報告はこれらの分野の進展を評価しておらず、空白は「進展がない」という意味ではない。
2. 時期: KBC/エントロピック法の根拠(Bösch ら、Mattila ら)はどちらも2015年で、対象期間の直前にあたる。論争の出発点として扱うべきで、その後の KBC 改良や cumulant との直接比較は今回の根拠に含まれていない。
3. 適用範囲: 衝突演算子の安定性解析(2019〜2020)は、ほとんどが2D・D2Q9・等温・線形解析である。3D 格子や HRR への一般化は著者自身が未検討としている。LES の比較(Musubi)は1ソルバ・1ケース(Re=3900 円柱)・CPU のみで、cumulant の速度優位は SGS モデルやデータ局所性と交絡している。
4. 信頼度の付け方: 複数の一次・査読論文で全会一致なら high、単一の査読論文で全会一致なら medium、分割票(claim 13 と 19 は 2-1)を含む場合はその旨を明記した。KBC の安定性や INTA の「合意なし」など、著者の自己評価・序論での問題設定にあたる主張は、著者の見解として扱っている。
5. 反証された主張は1件あり、除外した。「平衡状態の正確な表現はモーメント空間の選択より重要」(0-3)。
6. 産業応用の根拠は ProLB を使った DLR の研究1件だけで、PowerFLOW/XFlow などの商用コードの実績や精度は検証できていない。

## 未解決の問い

- 3次元格子(D3Q19/D3Q27)や HRR でも、正則化系に共通する異方的過散逸は D2Q9 と同じように現れるのか。2006.07353 は HRR を 'under study' としていた。cumulant と KBC の安定性・精度を同じ条件で直接比較した決定的な研究はあるか。
- LBM の乱流壁境界条件(壁関数 + 補間 bounce-back、iMEM、ニューラル壁モデル、非平衡壁モデルなど)のうち、剥離を伴う高Re流れで全抵抗まで正しく予測できる手法はどれか。合意は形成されつつあるのか。
- 今回検証できなかった分野の定量的な到達点はどうか。保存型 Allen-Cahn 位相場による高密度比(~1000)多相流、FP16/混合精度保存と esoteric pull による GPU メモリ効率(FluidX3D など)、マルチGPU スケーリング、微分可能 LBM(XLB、Lettuce)による随伴最適化や学習型衝突演算子の精度・汎化性能。
- ハイブリッド LBM や PonD のような格子・平衡側の拡張は、高Mach数(衝撃波を伴う流れ)や3D 産業問題で、純粋な有限体積法に対して計算コストと頑健性の面で優位を保てるか。

## 反証された主張

- A key conclusion is that an accurate representation of the equilibrium state matters more than which moment space (raw, central, cumulant, etc.) the collision model is built in.(0-3、https://arxiv.org/abs/1904.12948)

## 取得した出典(検証の対象外を含む)

- [Collision operators and stability (academic state of the art)] https://arxiv.org/abs/2002.05265
- [Collision operators and stability (academic state of the art)] https://arxiv.org/abs/1904.12948
- [Collision operators and stability (academic state of the art)] https://elib.dlr.de/194583/2/1-s2.0-S0045793023000580-main.pdf
- [Collision operators and stability (academic state of the art)] https://arxiv.org/abs/1507.02518
- [Collision operators and stability (academic state of the art)] https://arxiv.org/pdf/2006.07353
- [Collision operators and stability (academic state of the art)] https://jyx.jyu.fi/bitstream/123456789/48561/1/mattilakketalphysreve.91.063010.pdf
- [Turbulence, compressible/thermal flows and boundary conditions] https://elib.dlr.de/189198/1/AIAA22-Malav_Soni.pdf
- [Turbulence, compressible/thermal flows and boundary conditions] https://arxiv.org/pdf/1906.05448
- [Turbulence, compressible/thermal flows and boundary conditions] https://arxiv.org/pdf/2601.18443
- [Turbulence, compressible/thermal flows and boundary conditions] https://arxiv.org/pdf/2002.03644
- [Turbulence, compressible/thermal flows and boundary conditions] https://arxiv.org/html/2504.20169v1
- [Multiphase and free surface] https://link.aps.org/accepted/10.1103/PhysRevE.96.053301
- [Multiphase and free surface] https://arxiv.org/pdf/2012.06144
- [Multiphase and free surface] https://discovery.ucl.ac.uk/10174536/1/1-s2.0-S0301932223002021-main.pdf
- [Multiphase and free surface] https://arxiv.org/html/2403.11167v2
- [GPU/HPC implementation and representative codes] https://arxiv.org/pdf/2112.08926
- [GPU/HPC implementation and representative codes] https://mdpi.com/2079-3197/10/6/92
- [GPU/HPC implementation and representative codes] https://arxiv.org/pdf/2408.06880
- [GPU/HPC implementation and representative codes] https://www.openlb.net/performance/
- [GPU/HPC implementation and representative codes] https://arxiv.org/abs/2506.09242
- [Adjoint, differentiable LBM and machine learning] https://arxiv.org/abs/2311.16080v3
- [Adjoint, differentiable LBM and machine learning] https://arxiv.org/pdf/2106.12929
- [Adjoint, differentiable LBM and machine learning] https://link.springer.com/article/10.1140/epje/s10189-023-00267-w
- [Adjoint, differentiable LBM and machine learning] https://arxiv.org/pdf/1501.04741
- [Adjoint, differentiable LBM and machine learning] https://arxiv.org/html/2403.18466v2
- [Adjoint, differentiable LBM and machine learning] https://arxiv.org/abs/2405.13850

# 第2部(多相流、GPU と HPC、随伴法と自動微分、機械学習、代表的なコード)

deep-research ワークフローの2回目(2026-12-14)。検証の枠が観点に偏らないよう、観点ごとに重要度順に並べて交互に選ぶ形に直した。28 の資料を取得し、138 件の主張を抽出、60 件を 3 票の反証的検証にかけ、54 件が確認、6 件が反証された。

注意: 資料の取得を担当したエージェントのうち1つ(discovery-pp.ucl.ac.uk の PDF、Li らのレビュー)に、安全性の検査で理由の示されない警告が出た。その資料を根拠の一部にしているのは多相流の pseudopotential の項(第2部の3)だけで、同じ項の主な根拠は arXiv の Czelusniak ら(2403.11167)である。

## 要約

5分野それぞれで、確立したと言えることと未解決のことを分けて整理した。(B) GPU実装が最も成熟している。in-place streaming(Esoteric Pull や AA pattern)と FP16 での DDF 保存(計算は FP32)を組み合わせると、D3Q19 のメモリは 169→55 B/cell に減る。帯域律速なので FP16S では約1.75〜1.8倍速くなる。NVIDIA GPU では帯域ルーフラインのほぼ上限まで出る一方、AMD MI250X は約50〜60%にとどまる。大規模並列は OpenLB の約21 TLUPS(Aurora、2026年)まで来ている。(C) 随伴法では、LBM の局所性を使って衝突演算子だけを AD で微分する離散随伴が主流になった(TCLB、OpenLB のコード生成、JAX ベースの XLB)。開放系では連続随伴より厳密で安定だという報告がある(Luo ら 2025、Re で約10倍)。(D) 機械学習では、物理制約(対称性と保存則)をネットワーク構造に組み込むことと、ソルバーを含めた a-posteriori 学習が必須だという点で各研究が一致している。ただし汎化を示した例は、学習したものと別の流れ1例や HIT(一様等方乱流)に限られ、示し方も定性的である。(A) 多相流では、conservative Allen-Cahn が3次元で最も信頼できる選択肢とされる。また pseudopotential は熱力学的整合性が不完全で、free-energy LBM はより正確だが低温で安定性に劣るという構図が見えている。一方、乱流中で液滴体積が失われる問題、3次元乱流で密度比1000を出す問題、相変化と沸騰は、未解決か今回検証できなかった。

## 確認された主張

### 1. (信頼度 low、票 3-0)

(A) 3次元での phase-field LBM の比較(Li ら 2025 プレプリント)。8モデルを比べている:conservative AC(Fakhari2017、Liang2018)、nonlocal AC(Chai2018)、hybrid AC(Hu2019、Liu2023)、Cahn-Hilliard(Liang2014、Yang2016、Bao2024)。界面が大きく変形する液滴分散乱流では、conservative AC が安定性・精度・効率のバランスで最も信頼できると結論している。

根拠: Summary 節に『conservative AC models represent the most reliable choice for three-dimensional droplet-laden turbulence simulations』とある。ただし次の留保が付く。(1) 単純な層流なら、ほとんどのモデルで十分な結果が出る。(2) 効率の差は小さい。2000ステップの所要時間は Fakhari2017 が 139 s、Liang2014(CH)が 133 s で、著者自身も『not decisive』と書いている。(3) conservative AC でも、高 We の乱流では液滴体積がかなり失われる。小さな液滴が消えてしまう問題は未解決とされる。(4) 密度比を上げるとどのモデルも破綻する(CH は密度比10、Liu2023 は100で不安定)。査読前の v1 プレプリントで、出典は1本だけである。

出典: https://arxiv.org/html/2511.11360v1

### 2. (信頼度 low、票 3-0)

(A) 高密度比:Hosseini, Safari, Thévenin(Entropy 2021)は、conservative Allen-Cahn(分離型の phase-field)とキュムラント衝突演算子を、低マッハ数の pressure-based LBM 流れソルバー上で組み合わせた。これで3次元の液膜への液滴スプラッシュを、水/空気条件(密度比1000、動粘性比15)、We=8000、Re=1000 で計算している。

根拠: アブストラクトに『droplet splashing on a thin liquid sheet in 3-D with a density ratio of 1000 and kinematic viscosity ratio of 15 ... at We=8000 and Re=1000』とある。示されているのは、このパラメータで計算が回ったことと、先行研究とクラウン形状が定性的に一致したことである。実験との定量比較はない。上の Li ら 2025 では3次元乱流でずっと低い密度比で各モデルが破綻しており、密度比1000が乱流を含めて一般に解決済みとは言えない。velocity-based と pressure-based を直接比べた検証済みの資料は得られなかった。

出典: https://arxiv.org/abs/2101.06769

### 3. (信頼度 medium、票 3-0 / 2-1(液滴41%誤差のみ2-1))

(A) pseudopotential(Shan-Chen)と free-energy LBM の比較。標準の pseudopotential は、力学的安定条件で決まる共存密度が Maxwell の等面積則と一致せず、熱力学的に整合しない。Li ら(2012)の forcing 調整による補正は、フィッティングが必要な近似にすぎない。Czelusniak ら(2024、Physica A 2025)は、界面幅を EOS と独立に決める改良版 pseudopotential を作り、Carnahan-Starling EOS と well-balanced free-energy LBM で条件を揃えて比較した。結果は、free-energy LBM の方が正確で、事前の試計算も不要だった。曲率のある界面(液滴)では、σ 調整をしても pseudopotential は整合しない。例として R=20Δx、Tr=0.6、γ=0.0046 で蒸気密度が 0.0355(理論値 0.0251、誤差41%)になった。一方、低温(つまり高密度比)での安定性は pseudopotential が上回る。free-energy LBM の安定限界が Tr=0.6〜0.65(Zhou & Huang 2023 では0.55)だったのに対し、pseudopotential は Tr=0.5 でも安定だった。

根拠: Li らのレビュー(PECS 2016)には『adjusting the mechanical stability condition is an approximate approach ... because a fitting procedure is required』とある。Czelusniak らの結論は『FE-LBM is more practicable and accurate than the P-LBM in the temperature range where it converged』と、収束した温度範囲に限定している。41%という誤差は表面張力を変えた場合の値で、パラメータを揃えると Tr=0.8 で約2%に下がる。検証対象は Li 型の補正を入れた pseudopotential だけで、Peng ら 2020 などの厳密整合スキームは扱っていない。歴史的な基準点として、2015年時点で動的流れが改良 pseudopotential で計算されていた(MRT forcing で密度比750・Re=1000 の液滴スプラッシュ、cascaded 型で密度比1000・Re=6200・We=440 の液滴衝突)。静的問題では密度比1000超えの例もあったが、スプリアス流が非常に大きかった。

出典: https://discovery-pp.ucl.ac.uk/id/eprint/1495195/1/Li%20et%20al%20Lattice%20Boltzmann%20methods%20for%20multiphase%20flow%20and%20phase%20change%20heat%20transfer%20AAM.pdf, https://ar5iv.labs.arxiv.org/html/2403.11167

### 4. (信頼度 low、票 3-0 / 2-1)

(A) free-energy LBM の well-balanced 化(Guo 2021、Phys. Fluids)。スプリアス速度は2つの離散化の打切り誤差が食い違うことで生じる。1つは LBE の時間発展が暗に作る圧力勾配、もう1つは相互作用力の中の ∇(c_s²ρ) 項である。等方中心差分の場合、残る正味の力は ≈(Δx²/12)∂³ρ になる。力のステンシルを高次にするだけでは釣り合いは回復しない。WB-LBE は標準のアルゴリズム構造を保ったまま、平衡分布(ρ を静止成分に寄せる)、ポテンシャル形の力 F=−ρ∇μ、forcing 項の3点を変える。その上で、u=0 かつ μ 一定が離散方程式の厳密解になることを示した。

根拠: 1次元の平坦界面では、運動エネルギーが標準 LBE の約1e-12 から約1e-30 まで下がった。2次元液滴の最大スプリアス速度は 4.78e-4 から 8.63e-15 になった。厳密な証明は1次元の平坦界面に限られ、2次元は数値実験による裏付けである。後続研究(Ju ら 2025 など)も同じ原因診断の上に立っている。出典は1本で、原因診断の部分は 2-1 票だった。

出典: https://arxiv.org/pdf/2012.11075

### 5. (信頼度 medium、票 3-0)

(A) 自由表面 LBM(FluidX3D 型):FluidX3D には VoF の自由表面 LBM があり、曲率計算に解析的な PLIC を使っている。プロファイリングでは PLIC が計算時間の主なボトルネックだった。反復型(入れ子区間法)を解析解に置き換えたことで、VoF 計算が大幅に速くなった。

根拠: PLIC 単体のマイクロベンチマーク(Titan Xp)では、入れ子区間法 106.4 ps に対し、最適化した Scardovelli-Zaleski 解は 12.8 ps、著者の解析解は 19.0 ps で、約5.6〜8.3倍速い。シミュレーション全体での高速化率は示されていない。2つの出典はどちらも同じ著者(Lehmann)のものである。

出典: https://arxiv.org/pdf/2006.12838v2, https://github.com/ProjectPhysX/FluidX3D/blob/master/README.md

### 6. (信頼度 high、票 3-0)

(B) メモリと精度。Esoteric Pull/Push(や AA pattern、Esoteric Twist)の in-place streaming を使うと DDF のコピーは1つで済む。D3Q19 の1ノードあたりのメモリは 169 B(2コピー)→93 B(FP32)→55 B(FP32演算/FP16保存)と下がり、元の1/3未満になる。従来の FP64 LBM は約344 B/cell で、FluidX3D は1 GB あたり約1900万セルを載せられる。性能面では、A100 40GB 上で Esoteric Pull が 8522 MLUPs/s と One-Step Pull(8816)の97%、AA pattern(8269)よりわずかに速い。FP32/FP16S 混合精度は A100 40GB で 15455 MLUPs/s に達し、多くの GPU で理論上の約80%の高速化と約45%のメモリ削減を実現した。FP16C(1|4|11 ビット、IEEE FP16 より打切り誤差が半分)は多くのケースで実用になる。16ビット Posit は条件によっては FP16C に勝つが、DDF が得意な数値範囲を外れると誤差が大きく増える。

根拠: 出典は PRE 106, 015308 (2022)、Computation 10(6):92 (2022)、FluidX3D の README で、表の数値は算術で検算できた。README では A100 80GB が FP32 で 10228、FP16S で 18448 MLUPs/s(1.80倍)である。注意点が3つある。(1) 約2倍になるのは FP16S の場合で、FP16C は演算強度が高いため A100 では約1.09倍(11197)にとどまる。(2) README の精度保証は『for most setups』という限定付きで、16ビット保存はどんな場合にも安全というわけではない。(3) メモリ削減は Esoteric Pull/Push に固有のものではなく、AA pattern や Esoteric Twist でも同じだけ減る。すべて FluidX3D の作者自身による評価で、ベンチマーク問題は周期立方体である。

出典: https://arxiv.org/pdf/2112.08926, https://mdpi.com/2079-3197/10/6/92, https://github.com/ProjectPhysX/FluidX3D/blob/master/README.md

### 7. (信頼度 high、票 3-0)

(B) ルーフラインに対する到達率とベンダー差。LBM は帯域律速である。FluidX3D の自己申告値では、B300 SXM6 AC が FP32 で 42519 MLUPs/s(帯域の81%)、FP16S で 57279(55%)、Instinct MI355X が FP16S で 54494(52%)である。lbmpy/pystencils のコード生成による疎格子(間接アドレス)カーネルは、CPU、NVIDIA GPU、AMD GPU のどれ向けにも生成できる。単一の A100 では、STREAM で実測した帯域の最大99%に達する。一方、単一の AMD MI250X では、LBM コード一般(waLBerla、HARVEY、FluidX3D など)で帯域の約50〜60%を大きく超えられない。

根拠: README の到達率は、セルあたりのトラフィック(FP32 153 B、FP16 77 B)から検算すると一致する。『99%』は STREAM 実測値(1361〜1367 GB/s)を基準にしたもので、カタログ上の理論ピーク(1555 GB/s)に対しては約87〜88%になる。MI250X については『it seems not to be possible to achieve significantly better performance than equivalent to approximately 50% of memory bandwidth』と書かれている。MI300 シリーズについての検証済みデータはない。Apple Silicon は、FluidX3D の表に掲載があることを確認できた程度である。

出典: https://github.com/ProjectPhysX/FluidX3D/blob/master/README.md, https://arxiv.org/pdf/2408.06880

### 8. (信頼度 medium、票 3-0 / 2-1(waLBerla AMD の項))

(B) マルチ GPU と大規模スケーリングの到達点は次のとおり。
・waLBerla:JUQUEEN 全458,752コアで1.033兆セル・1937 GLUPS(2013年の結果)と、非一様格子で8860億セル・890 GLUPS(2016年)。Piz Daint の P100 2048基で340億セル・2978 GLUPS。
・waLBerla の疎格子版:A100 1024基での weak scaling 効率が、通信隠蔽なしの63%から、ありで83%に上がった。LUMI(MI250X)では1 GCD から8192 GCD(4096 GPU)までで60%にとどまる。82%というのは1ノードを基準にした値である。
・OpenLB:HoreKa の A100 512基で約1.33 TLUPS(2022年、OpenLB 1.5、Periodic Shift streaming)。Aurora では SYCL バックエンドで Intel GPU を使い、1000ノード(全体の約10%)で4兆セル・21,120 GLUPS(2026年)。
・XLB(JAX):A100 512基で 4096³(670億セル超)・220,332 MLUPS。weak scaling 効率は64基で約70%、512基で約30%に落ちる。

根拠: waLBerla の表1、OpenLB 公式ページの記述、XLB の表1(GPU あたり 1431→430 MLUPS)から確認した。Aurora の値はメモリ量(4e12×19×4 B≈304 TB、搭載768 TB)と GPU あたり約3.5 GLUPS という点で物理的に妥当である。どれも開発者の自己申告である。waLBerla の AMD での効率は基準の取り方で変わるとした主張は 2-1 票だった。XLB の効率低下はノード間通信によるもので、論文自身が低水準言語の最適化コードには及ばないと認めている。数千 GPU 規模で通信を隠蔽しても、AMD では効果が出なかった。

出典: https://arxiv.org/pdf/1909.13772, https://arxiv.org/pdf/2408.06880, https://www.openlb.net/performance/, https://arxiv.org/pdf/2311.16080v1, https://arxiv.org/html/2311.16080v3

### 9. (信頼度 low、票 3-0)

(B) GPU での格子細分化:Mahmoud, Salehipour, Meneghin(IPDPS 2024)の GPU 最適化マルチレベル細分化は、単一 A100(倍精度、D3Q19 BGK、lid-driven cavity)で 2250 MLUPS 超を出した。比較対象は、GPU に移植されたばかりの waLBerla の細分化(O(10) MLUPS)と、マルチコア CPU 上の Palabos(1反復 2.3 s に対し 0.015 s)である。著者自身が waLBerla 側は最適化が進んでいないと認めており、100倍超という数字は同条件の比較ではない。

根拠: 本文に『waLBerla performs O(10) MLUPS while our implementation is more than 2250 MLUPS ... not well-optimized』とある。アブストラクトでは控えめに『an order of magnitude speedup』と書いている。ベースラインに対する1.3〜2倍という具体値は検証で棄却されたので使わない。八分木型の細分化と GPU については、検証済みの資料が得られなかった。

出典: https://escholarship.org/content/qt0x86w4w1/qt0x86w4w1.pdf?t=sbb1os

### 10. (信頼度 low、票 3-0)

(C) TCLB(前身は CLB)の離散随伴(Łaniewski-Wołłk & Rokicki、arXiv 2015/CAMWA 2016)。局所的な衝突と可逆な streaming を持つ『Local LB Schemes』では、衝突演算子だけを TAPENADE の逆モードで微分する。こうすると随伴も局所的・陽的なまま、MPI でマルチ GPU 並列化できる。随伴1ステップのコストは順問題の約2.65倍で、理論見積もりの2〜3倍と合う。weak scaling はほぼ線形だった(M2090、1〜48 GPU)。strong scaling は 10〜15 GPU で飽和した。

根拠: 『In most cases AD tools are incapable of handling MPI directives ... we apply AD only to small local procedures』、『speed ratio between adjoint and primal is consistently around 2.65』とある。2015年の論文で調査期間の直前にあたり、ハードウェアも Fermi 世代の M2090 と古い。2.65倍は定常またはワンショット型の1ステップあたりのコストで、非定常随伴の checkpointing やメモリのコストは含まない。

出典: https://arxiv.org/pdf/1501.04741

### 11. (信頼度 low、票 3-0)

(C) 連続随伴と離散随伴の比較:Luo, Chen, Yaji, Tao(IJHMT 251, 127315, 2025)。開放系(流入・流出のある系)のトポロジー最適化では、既存の連続随伴 LBM の随伴境界条件が不整合または特異で、理論的にも数値的にも不安定だと指摘した。離散随伴から導いた整合的な境界条件を使うと、感度は厳密になり、安定性が上がる。2次元・3次元の管ベンド問題で約10倍高い Re(連続随伴は Re≈20 で発散)まで最適化でき、計算コストは増えない。3次元のマイクロチャネル・ヒートシンクも設計している。

根拠: アブストラクトに『theoretical inconsistency and poor numerical stability for open flow systems』、『10 times higher Reynolds number ... without any increase of computational cost』とある。ここでの『厳密』は離散化した問題に対して厳密という意味である。比較した連続随伴は著者らが自分で導出したものなので、OpenLB など他の実装すべてに当てはまるとは限らない。閉じた系ではどちらでも問題ないとされている。単一グループの結果で、独立した再現はない。

出典: https://scholar.xjtu.edu.cn/zh/publications/improved-adjoint-lattice-boltzmann-method-for-topology-optimizati/

### 12. (信頼度 medium、票 3-0 / 2-1(コード生成詳細))

(C) 自動微分によって随伴を自動生成する流れ。
・OpenLB:Ito, Kummerländer ら(SSRN 2026)は、随伴系のヤコビアンを局所的に AD で評価し、離散随伴の衝突カーネルを自動生成する枠組みを作った。逆モード AD はコード生成のときに、物理モデルを持つダミーセルに対してだけ実行する。共通部分式の除去を組み合わせるので、実行時に AD テープのオーバーヘッドがない。
・XLB(JAX):jax.grad で LBM ステップの入力に関する勾配を計算できる。デモとして、300×300 の周期領域で200ステップ後に『XLB』の密度パターンが出るよう初期密度を最適化する逆問題を解いている。

根拠: SSRN 本体は取得できなかった(403)。内容は、引用論文 arXiv:2609.31347 と CFC 2025 のアブストラクトで裏付けた。『最大7倍高速』という数値は棄却されたので使わない。XLB の例では、初期密度を直接最適化するのではなく、小さな MLP で摂動を加えている。Brinkman 型トポロジー最適化の3次元事例、レベルセットや形状最適化、checkpointing のコストの定量値は、今回検証できなかった。

出典: https://papers.ssrn.com/abstract=6505987, https://arxiv.org/html/2311.16080v3

### 13. (信頼度 low、票 3-0)

(D) 学習型の衝突演算子と物理制約:Corbetta ら(EPJE 2023)は、D2Q9 の衝突演算子を小さな全結合ネットワーク(ReLU の50ニューロン×2層、バイアスなし、softmax 出力)で学習した。学習データは BGK が生成した合成データである。この研究は BGK を再現できるかの概念実証で、新しい物理を学習したものではない。D8 対称性(8変換で平均)と質量・運動量保存(代数的な補正)を構造として組み込むと、静的な精度が1〜2桁上がり、保存誤差は機械精度で0になった。ハード制約はソフトな損失ペナルティより一貫して優れていた。32×32 の Taylor-Green 渦(τ=1)では、制約なしのネットワークは20〜40ステップで運動エネルギーが増え始めた。一方、対称性と保存則を組み込んだネットワークは機械精度まで減衰を追えた。

根拠: 『hard constraints via algebraic reconstruction systematically outperforms the soft-constraint based approach』、『able of correctly follow the flow decay for only 20-40 iterations』とある。限界もある。2次元だけで、境界ノードは扱わず、計算効率も評価していない。最も精度の高い Sym+Cons モデルが学習範囲外への外挿では誤差が最大になり、理由は不明とされる。ソフト制約との比較も付録の1つの試験だけである。

出典: https://link.springer.com/article/10.1140/epje/s10189-023-00267-w

### 14. (信頼度 high、票 3-0)

(D) 高次の緩和率だけを学習する方式(Bedrunka ら、Lettuce/NCO)。Lettuce(2021)の D2Q9 MRT 型モデルでは、せん断の緩和率を粘性で固定し、1隠れ層・530パラメータの浅いネットワークが高次の τ6〜τ8 だけを予測する。出力は τ=exp(τ̃)+0.5>0.5 に制約される。Re=5000 のせん断層で学習したモデルを Re=30000 の2次元減衰乱流に適用すると、BGK(不安定)、KBC や正則化モデル(散逸しすぎ)より参照解に近かった。NCO(2024、PRE 2025)は D3Q27 で、等変な衝突演算子の上に不変ネットワーク(20ノード×2層、1064パラメータ)を載せ、非物理的なモーメントの緩和率を学習する。解像度不足の3次元 Taylor-Green 渦(Re 400〜1600)では、BGK(乱流化すると不安定)や KBC(高 Re で散逸率がずれる)より精度が高く、安定性も保った。

根拠: Lettuce には『A neural network provides the relaxation rates τn, n=6,7,8 ... 530 parameters』とあり、NCO のアブストラクトには『NCO exhibits superior accuracy while maintaining stability』とある。ただし評価は主に図による定性的なもので、誤差指標は示されていない。汎化試験は Lettuce の1例だけである。NCO もピークの散逸を少し過小評価しており、他の学習設定のバリアントは不安定だった。どちらも同じ研究グループの成果である。

出典: https://arxiv.org/abs/2106.12929, https://arxiv.org/abs/2412.08229

### 15. (信頼度 low、票 3-0)

(D) neural closure としての学習型衝突演算子:Ortali ら(Phys. Rev. Research 2025)は、完全解像の DNS から D3Q19 の衝突演算子(NLBM)を学習し、粗い格子でサブグリッド閉包として使った。3次元 HIT(Re≈6000)では、Smagorinsky より散逸が少なく、高次の速度相関の間欠性をよく再現した。構造関数の異常スケーリングは、フィルタした DNS と誤差の範囲内で一致した。エネルギースペクトルは Smagorinsky と同程度で、粗視化率4では少し良かった。

根拠: アブストラクトに『less dissipative and, therefore, being able to more closely capture the intermittency』とある。試したのは HIT だけで、比較相手は C²=0.2 の Smagorinsky だけ(動的モデルや WALE はない)。粗視化率を変えると新しいモデルを一から学習し直す必要がある。非等方流や壁乱流は今後の課題とされている。

出典: https://arxiv.org/abs/2403.18466

### 16. (信頼度 high、票 3-0)

(D) 学習法について各研究が一致していること:1ステップの教師あり学習(a-priori)では、ソルバーに組み込むと数ステップで数値的に不安定になる。安定させるには、ソルバーを展開した軌道を通して勾配を逆伝播する a-posteriori 学習(solver-in-the-loop、unrolled)が必要である。具体例は次のとおり。
・Ortali ら:展開長 24ステップ(粗視化率2)と12ステップ(粗視化率4)。展開が短すぎると不安定になる。
・NCO:256³ の DNS を 32³ に粗視化した強制乱流で、波数4〜10のスペクトル誤差に高波数の散逸項を加えた損失を使い、展開長を200ステップから段階的に延ばした。
・Lettuce:64² の格子で100ステップ展開し、エネルギー・渦度・速度の MSE を最小化した。

根拠: Ortali らには『typically leads to numerical instabilities after just few iterations; backpropagating the gradients through some or all such timesteps』とある。NCO も、1回の学習ステップが多くのシミュレーションステップにまたがるため勾配の保存に大量のメモリが要ると明記している。この学習コストが実用化の制約になる。

出典: https://arxiv.org/abs/2403.18466, https://arxiv.org/abs/2412.08229, https://arxiv.org/abs/2106.12929

### 17. (信頼度 low、票 3-0)

(D) XLB の学習済み補正:Flax の ResNet(残差ブロック4つ)が、粗格子シミュレーションを補正する体積力を予測する。学習は Re=950、1000、1100 の3点で、gradient checkpointing を使った。テストは Re=1050 で行った。誤差がどれだけ減ったかの数値は示されておらず、論文自身が汎化への懸念を書いている。

根拠: 『Deep learning corrector ... learns a body force to correct a coarse simulation』とあり、結果は『mean error is notably lower』と定性的に書かれているだけである。ライブラリに部品として組み込まれた機能ではなく、論文中のデモである。PINN や neural operator と LBM を直接比べた検証済み資料は得られなかった。

出典: https://arxiv.org/html/2311.16080v3

### 18. (信頼度 high、票 3-0)

(E) オープンソースや公開コードの機能とライセンス。
・FluidX3D:OpenCL で書かれ、NVIDIA、AMD、Intel、Apple の GPU と CPU で動く(macOS は限定サポート)。VoF と解析 PLIC の自由表面を持つ。衝突演算子は SRT/BGK と TRT だけ。ライセンスは source-available の非商用で、商用と軍事利用は禁止なのでオープンソースではない。
・XLB(Autodesk Research):JAX ベースの微分可能 LBM で、Apache-2.0。論文は、Palabos や OpenLB などの GPL 系ライセンスと対比して寛容なライセンスを打ち出している。
・waLBerla/lbmpy:疎格子カーネルを CPU、NVIDIA、AMD 向けに生成する。
・OpenLB:SYCL バックエンドで Intel GPU に対応し、AD による随伴生成を持つ。
・TCLB:局所 AD による離散随伴を持つ。
・Lettuce:PyTorch ベースで、学習型の衝突演算子を持つ。

根拠: README の FAQ には『source-available no-cost non-commercial』とある。XLB 論文には『permissive Apache License, in contrast to the more restrictive GPL-based licenses of other LBM libraries』とある。性能の到達点は上の B の各項目を参照。Palabos(AGPL とされる)の機能や性能の詳細は、今回検証できなかった。

出典: https://github.com/ProjectPhysX/FluidX3D/blob/master/README.md, https://arxiv.org/pdf/2311.16080v1, https://arxiv.org/pdf/2408.06880, https://www.openlb.net/performance/, https://arxiv.org/abs/2106.12929

### 19. (信頼度 low、票 3-0 / 2-1(PowerFLOW))

(E) 商用コード。Simcenter M-Star(Siemens)は、GPU ネイティブの LBM ソルバーで、撹拌槽やバイオリアクターの非定常混合向けとされる。Siemens は『有限体積法 CFD より最大200倍速い』と書いているが、ページ上に根拠は示されていない。この数字は Haringa 2022 の1つのバイオリアクター事例から来ている。RTX3090 1枚と、デスクトップ CPU 上の Fluent LES を比べて約197倍、Fluent RANS と比べると約10倍である。PowerFLOW(Dassault)は、ベンダーのブログで、1〜8基の NVIDIA GPU で GPU 数を倍にすると時間がほぼ半分になると定性的に述べているだけで、具体的な数値はない。

根拠: どちらもベンダーのマーケティング資料で、MLUPS、格子規模、GPU の機種は示されていない。PowerFLOW の項は 2-1 票だった。『PowerFLOW は2025年版からマルチ GPU 対応』という主張は棄却されたので使わない。XFlow と ProLB の機能、性能、ライセンスについては、検証済みの資料が得られなかった。

出典: https://www.siemens.com/en-us/products/simcenter/fluids-thermal-simulation/m-star/, https://blog.3ds.com/brands/simulia/high-performance-cfd-simulation-powerflow-gpu/

## 注意点

1) 信頼度の付け方:基準どおり、独立した一次資料が複数あり投票が全会一致なら high、票が割れたら medium、出典が1本なら low とした。多くの所見は、査読済みで全会一致でも論文1本だけに頼っているので low になっている。low は出典の数が少ないことを表すもので、検証に失敗したという意味ではない。ただし、性能値の大半は開発者自身の自己申告である(FluidX3D README、OpenLB、waLBerla、XLB)。独立した再現はない。
2) 時期:今日は2026-12-14。Aurora での OpenLB、B300 や MI355X の値、OpenLB の AD コード生成(SSRN 2026)、Li ら 2025 の多相流比較(arXiv v1)は、新しいか査読前の資料である。逆に TCLB/CLB(2015)と waLBerla の JUQUEEN での動脈樹計算(2013)は調査期間より前で、歴史的な基準点としてだけ扱った。
3) 質問で求められていたが検証済みの資料が残らなかった項目:velocity-based と pressure-based の直接比較、相変化と沸騰、八分木型の細分化と GPU、Apple Silicon の詳細性能、Brinkman 型トポロジー最適化の3次元事例、レベルセットや形状最適化、checkpointing コストの定量値、PINN や neural operator と LBM の比較、Palabos、XFlow、ProLB の機能・性能・ライセンス、PowerFLOW の独立したベンチマーク。これらは本報告では空白のままである。
4) 棄却されて使わなかった主張:乱流中で液滴体積が約60%になるという具体値、FP16 がどのケースでも FP64 と一致するという主張、GPU 細分化のベースラインに対する1.3〜2倍、OpenLB の随伴カーネルが7倍速いという主張、PowerFLOW が2025年からマルチ GPU 対応という主張、pystencils の出力言語リスト。
5) 比較の前提:ルーフライン到達率は、何を基準帯域にするか(STREAM の実測値かカタログの理論値か)で変わる。スケーリング効率も、何を基準にするか(1 GCD か1ノードか)と、weak か strong かで大きく変わる。ML の汎化評価は、ほとんどが定性的な図による比較である。

## 未解決の問い

- conservative Allen-Cahn 系で、高 We 乱流中の小液滴が消えたり体積を失ったりする問題を、3次元で密度比1000を保ったまま解決できるのか。velocity-based と pressure-based のどちらが有利なのか。
- 学習型の衝突演算子や neural closure は、学習した流れ・粗視化率・Re の外(壁乱流、非等方流、境界ノード)に汎化できるのか。PINN や neural operator と比べて、精度とコストの面でどこが優位なのか。
- LBM が AMD MI250X(さらに MI300 系)で帯域の約50〜60%しか出せない原因は何か(コンパイラ、メモリ階層、カーネル構造のどれか)。最新の MI355X では52%(FP16S)という値が出ているが、これでこの差は縮まったのか。
- 非定常の随伴 LBM や3次元 Brinkman トポロジー最適化で、checkpointing を含めた実際の計算コストとメモリコストはどれくらいか。離散随伴が連続随伴より約10倍高い Re まで安定するという結果は、他の実装でも再現されるのか。

## 反証された主張(使っていない)

- All tested phase-field LBM models, AC included, lose a lot of droplet volume in homogeneous isotropic turbulence at high Weber number, falling to about 60% of the initial volume after 10,000 time steps. Mass/volume preservation of small droplets in turbulence is therefore still an open problem.(1-2、https://arxiv.org/html/2511.11360v1)
- FP32 matched FP64 accuracy in every test case (Poiseuille, Taylor-Green, Karman vortex street, lid-driven cavity, an IBM microcapsule, and a VoF raindrop) for most parameters, but only when DDF shifting (storing f_i - w_i) is used. Without shifting, the 16-bit formats become very inaccurate.(1-2、https://arxiv.org/pdf/2112.08926)
- The authors say this is the first GPU-optimized implementation of nonuniform (multi-level, block-structured) grid refinement for LBM. It uses kernel fusion and a new Accumulate step, and gets 1.3-2x over the baseline algorithm. The baseline was designed for distributed CPU systems and was re-implemented on GPU by the authors with two of their own changes. On the flow-over-sphere benchmark (3 refinement levels, D3Q27, KBC collision, A100-40GB), the gain shrinks as the domain grows: 482.63 to 1081.67 MLUPS (2.20x) at 272x192x272, 1115.80 to 1646.37 (1.40x) at 544x384x544, and 1299.7 to 1805.03 (1.30x) at 816x576x816, all measured on the finest level.(1-2、https://escholarship.org/content/qt0x86w4w1/qt0x86w4w1.pdf?t=sbb1os)
- In double precision on GPUs, the generated adjoint collision kernels are up to 7x faster than the baseline the paper compares against. The baseline is not stated in the indexed text; it is presumably a conventional AD or hand-written adjoint implementation.(1-2、https://papers.ssrn.com/abstract=6505987)
- Multi-GPU support in the commercial LBM solver PowerFLOW arrived with the PowerFLOW 2025 release, and it covers sliding-mesh problems with near-linear scaling. The scaling figure in the post uses PowerFLOW 6-2026-R2.(0-3、https://blog.3ds.com/brands/simulia/high-performance-cfd-simulation-powerflow-gpu/)
- waLBerla generates code with pystencils (built on SymPy). It derives kernels symbolically from the PDE or the LBM collision operator, then emits C/C++, CUDA, OpenCL or LLVM IR. The pystencils_walberla package hooks this into the C++ framework through CMake.(0-3、https://arxiv.org/pdf/1909.13772)

## 取得した出典

- [(A) Multiphase LBM: phase-field, pseudopotential, free surface, phase change] https://arxiv.org/html/2511.11360v1
- [(A) Multiphase LBM: phase-field, pseudopotential, free surface, phase change] https://arxiv.org/abs/2101.06769
- [(A) Multiphase LBM: phase-field, pseudopotential, free surface, phase change] https://ar5iv.labs.arxiv.org/html/2403.11167
- [(A) Multiphase LBM: phase-field, pseudopotential, free surface, phase change] https://arxiv.org/pdf/2012.11075
- [(A) Multiphase LBM: phase-field, pseudopotential, free surface, phase change] https://arxiv.org/pdf/2006.12838v2
- [(A) Multiphase LBM: phase-field, pseudopotential, free surface, phase change] https://discovery-pp.ucl.ac.uk/id/eprint/1495195/1/Li%20et%20al%20Lattice%20Boltzmann%20methods%20for%20multiphase%20flow%20and%20phase%20change%20heat%20transfer%20AAM.pdf
- [(B) GPU/HPC: in-place streaming, FP16, scaling, grid refinement] https://arxiv.org/pdf/2112.08926
- [(B) GPU/HPC: in-place streaming, FP16, scaling, grid refinement] https://mdpi.com/2079-3197/10/6/92
- [(B) GPU/HPC: in-place streaming, FP16, scaling, grid refinement] https://arxiv.org/pdf/2408.06880
- [(B) GPU/HPC: in-place streaming, FP16, scaling, grid refinement] https://escholarship.org/content/qt0x86w4w1/qt0x86w4w1.pdf?t=sbb1os
- [(B) GPU/HPC: in-place streaming, FP16, scaling, grid refinement] https://arxiv.org/pdf/1909.13772
- [(B) GPU/HPC: in-place streaming, FP16, scaling, grid refinement] https://arxiv.org/html/2512.01251v1
- [(C) Adjoint LBM, automatic differentiation, topology optimization] https://arxiv.org/pdf/1501.04741
- [(C) Adjoint LBM, automatic differentiation, topology optimization] https://scholar.xjtu.edu.cn/zh/publications/improved-adjoint-lattice-boltzmann-method-for-topology-optimizati/
- [(C) Adjoint LBM, automatic differentiation, topology optimization] https://papers.ssrn.com/abstract=6505987
- [(C) Adjoint LBM, automatic differentiation, topology optimization] https://arxiv.org/html/2311.16080v3
- [(C) Adjoint LBM, automatic differentiation, topology optimization] https://arxiv.org/html/2411.03090v1
- [(D) Machine learning: learned collision operators and their limits] https://link.springer.com/article/10.1140/epje/s10189-023-00267-w
- [(D) Machine learning: learned collision operators and their limits] https://arxiv.org/abs/2412.08229
- [(D) Machine learning: learned collision operators and their limits] https://arxiv.org/abs/2106.12929
- [(D) Machine learning: learned collision operators and their limits] https://arxiv.org/abs/2403.18466
- [(D) Machine learning: learned collision operators and their limits] https://arxiv.org/abs/2311.16080
- [(D) Machine learning: learned collision operators and their limits] https://arxiv.org/abs/2509.22411
- [(E) Main codes: performance, features, licenses] https://github.com/ProjectPhysX/FluidX3D/blob/master/README.md
- [(E) Main codes: performance, features, licenses] https://www.openlb.net/performance/
- [(E) Main codes: performance, features, licenses] https://arxiv.org/pdf/2311.16080v1
- [(E) Main codes: performance, features, licenses] https://blog.3ds.com/brands/simulia/high-performance-cfd-simulation-powerflow-gpu/
- [(E) Main codes: performance, features, licenses] https://www.siemens.com/en-us/products/simcenter/fluids-thermal-simulation/m-star/
