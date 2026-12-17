```@meta
EditURL = "../scripts/62_storage16.jl"
```

# 62. 分布の 16 ビット保存(issue #120)

分布(重みを引いた形、DDF shifting)を 16 ビットで保存し、計算は Float32 のまま行う
(`Simulation(...; storage = FP16C)` など)。GPU の流れのカーネルは帯域で頭打ち(#121、
`scripts/61_gpu_tuning.jl`)なので、1 節点あたりの転送量を減らすと速くなる。代わりに丸めの誤差が増える。
このスクリプトは、形式ごとの精度(Float32 保存との比較)と速さを表にする。

形式(Lehmann, Krause, Amati, Sega, Harting & Gekle, Phys. Rev. E 106, 015308 (2022), III 節。
論文の本文の説明から実装した。論文の付録のコードと FluidX3D のコードは見ていない):

- `Float16`: IEEE の半精度(符号 1、指数 5、仮数 10 ビット)。変換はハードウェア。
- `FP16S`: `Float16` を 2^-15 倍した形式(範囲 ±2、小さい数の側に広い)。変換はハードウェアと掛け算 1 回。
- `FP16C`: 符号 1、指数 4(バイアス 15)、仮数 11 ビット。範囲 ±1.9995、丸めの誤差は `Float16` の半分。
  無限大と NaN は無く、範囲を超えた値は最大値に張り付く。変換は整数と浮動小数点の演算(GPU でも同じ)。

## 結論

- **使える**: 境界や初期条件で駆動される非定常流(渦の減衰、後流、遷移・乱流)。Float32 保存との差は、
  2 次元の Taylor–Green 渦の速度場で L2 の相対差 1e-3 程度、抵抗係数で 0.3% 以下(FP16C は 0.1% 以下)、
  3 次元の Taylor–Green 渦の E(10) で 3e-4 以下。散逸率は時刻ごとに見ると Float16・FP16S で最大 2.3%、
  FP16C で 0.5% 違う(参照解との誤差 12% に比べれば小さい)。せん断層のように軌道が不安定な流れでは、
  速度場そのものの差は Re とともに大きくなる(Re = 10³ で 1% 以下、10⁴ で 1〜11%、10⁵ で 6〜27%)が、
  エネルギーの減衰は 1% 以内で保たれる。3 形式の中では FP16C がほとんどの場合で最も Float32 保存に近い。
- **使えない**: 弱い体積力で駆動される遅い流れと、細かい格子の定常流。1 ステップに分布が変わる量
  (Poiseuille 流では `8 ν u_max / H²`)が保存の刻みより小さくなると、その増分が失われ、誤差が格子とともに
  増える(2 次収束が n ≈ 18 から崩れ、n = 66 で 16〜31%)。論文の Poiseuille 流で、半径とともに誤差が
  増えるのと同じ傾向。厳しい定常収束の判定も、丸めの揺らぎで満たせないことがある。
- **安定性**: BGK と Cumulant では、発散する Re は Float32 保存と同じだった。TRT の Re = 10⁴ は
  Float32 保存が安定する境目で、16 ビットでは発散した(Metal では FP16C だけ安定、CUDA では 3 形式とも
  発散)。境目では FMA などのわずかな違いで結果が入れ替わるとみられる。
- **速さ**: RTX 4090 では、キャッシュに載らない大きさで Float16・FP16S が 1.92〜1.99 倍。FP16C は D2Q9 では
  1.98〜1.99 倍(変換が帯域に隠れるとみられる)、D3Q19 TwoGrid では 1.55〜1.60 倍(コピー比 80〜83%、
  隠れきらない)。Apple M2 では 1.13〜1.63 倍にとどまり、16 ビットのカーネルはコピー帯域の 55〜80% しか
  出ない(帯域に対して演算の速さが小さく、変換と演算が表に出るとみられる)。

機械は Apple M2(Metal、コピー帯域 90 GB/s)と、クラウドで借りた RTX 4090(CUDA、879 GB/s)。
計算はどちらも Float32。出どころ: Metal の精度は `benchmark/results/storage16-Metal-20261217-195157.json`、
Metal の速さは `storage16-Metal-20261217-200928.json`(他の作業が動いていて負荷平均 4〜6。倍率で比べる)、
CUDA は `storage16-CUDA-20261217-205226.json`(コミット b9c3b3d、精度と速さの両方)。

### 精度(Float32 保存との比較)

| テスト | 機械 | Float32 保存 | Float16 | FP16S | FP16C |
|---|---|---:|---:|---:|---:|
| Poiseuille D2Q9 BGK、誤差 / u_max、n = 10 | Metal | 8.1e-3 | 1.7e-2 | 1.7e-2 | 1.2e-2 |
| 同、n = 66 | Metal | 2.9e-4 | 0.26 | 0.30 | 0.19 |
| 同、n = 10 | CUDA | 8.1e-3 | 1.6e-2 | 1.7e-2 | 1.3e-2 |
| 同、n = 66 | CUDA | 1.2e-4 | 0.30 | 0.31 | 0.16 |
| TGV2D N = 128 U = 0.05、Float32 保存との速度の差 | Metal | – | 1.3e-3 | 2.1e-3 | 9.3e-4 |
| 同 | CUDA | – | 1.7e-3 | 3.1e-3 | 9.4e-4 |
| Schäfer–Turek 2D-1 の C_D、Float32 保存との差、N = 40 | Metal | – | +0.02% | −0.14% | −0.10% |
| 同 | CUDA | – | +0.15% | −0.30% | −0.015% |
| TGV3D Re = 1600 D3Q27 Cumulant 128³、E(10)/E(0) | Metal | 0.5968 | 0.5965 | 0.5966 | 0.5969 |
| 同 | CUDA | 0.5968 | 0.5967 | 0.5966 | 0.5969 |
| せん断層 128²、TRT で安定な最大の Re | Metal | 10⁴ | 3 × 10³ | 3 × 10³ | 10⁴ |
| 同 | CUDA | 10⁴ | 3 × 10³ | 3 × 10³ | 3 × 10³ |
| 同、BGK / Cumulant | 両方 | 10⁴ / ≥ 10⁵ | 同じ | 同じ | 同じ |

- Float32 保存の Poiseuille の n = 66 は Metal で 2.9e-4(n = 34 からの比 1.76)、CUDA では 1.2e-4
  (比 4.14)。原因は調べていない。
- Schäfer–Turek で、流れ 1 回分の C_D の変化が 1e-4 を下回らなかった(40 回で打ち切り)のは
  Metal の N = 10 の Float16 と FP16C、CUDA の N = 20 の Float16。
- CPU と GPU の一致(48²、1 ステップ後に違う保存値): Metal は全形式で 0。CUDA は Float32 で 11920 / 20736、
  Float16 で 0、FP16S で 12、FP16C で 6。Float32 の違いは FMA によるとみられ、16 ビットに丸めると
  ほとんど消える(違いの大きさは記録していない)。
- 時刻ごとの散逸率(t = 4, 6, 8, 9, 10, 12, 16)の Float32 保存との差は、Float16・FP16S で最大 2.3%
  (t = 4)、FP16C で最大 0.5%(t = 16)。Metal と CUDA でほぼ同じ。

### 速さ(MLUPS の中央値、括弧は Float32 保存との比)

| ケース | 機械 | Float32 | Float16 | FP16S | FP16C |
|---|---|---:|---:|---:|---:|
| D2Q9 BGK 4096² TwoGrid | Metal | 1192 | 1948 (1.63) | 1906 (1.60) | 1510 (1.27) |
| 同 | CUDA | 12404 | 24626 (1.99) | 24617 (1.98) | 24713 (1.99) |
| D2Q9 BGK 4096² EsotericPull | Metal | 1179 | 1759 (1.49) | 1737 (1.47) | 1386 (1.18) |
| 同 | CUDA | 12381 | 24392 (1.97) | 24339 (1.97) | 24526 (1.98) |
| D3Q19 BGK 128³ TwoGrid | Metal | 566 | 883 (1.56) | 860 (1.52) | 690 (1.22) |
| 同 | CUDA | 5893 | 11403 (1.93) | 11454 (1.94) | 9455 (1.60) |
| D3Q19 BGK 128³ EsotericPull | Metal | 566 | 828 (1.46) | 804 (1.42) | 637 (1.13) |
| 同 | CUDA | 5854 | 12988 (2.22) | 12992 (2.22) | 12992 (2.22) |
| D3Q19 TRT 128³ TwoGrid | Metal | 563 | 819 (1.46) | 788 (1.40) | 647 (1.15) |
| 同 | CUDA | 5888 | 11424 (1.94) | 11309 (1.92) | 9148 (1.55) |

- CUDA の D2Q9 4096² は 3 形式ともコピー帯域の 102〜104%、Float32 保存も 103%。FP16C の変換は帯域に
  隠れている。D3Q19 TwoGrid では Float16・FP16S が 99〜100%、FP16C は 80〜83% で、変換(節点あたり 19 個)
  が隠れきらないとみられる(命令数やレジスタの使用量は測っていないので、原因の内訳は分けられない)。
- CUDA の D3Q19 EsotericPull が 2 倍を超えるのは、16 ビットの配列 1 つ(80 MB)の一部が L2(72 MB)に
  載るためとみられる(コピー比 114%)。
- D2Q9 1024² は RTX 4090 では L2 に載る(Float32 保存でコピー比 195%)ので、JSON には残すが比較には
  使わない。
- Metal の 16 ビットのカーネルはコピー帯域の 68〜80%(FP16C は 55〜62%)。Float32 保存は 96〜97%。
  M2 では帯域に対して演算の速さが小さく、変換と演算が表に出るとみられる。論文も、FP16C は帯域に比べて
  演算の速さが小さい GPU で遅くなると報告している。

## 使い方

バックエンドは環境変数 `LBM_STORAGE_BACKEND`(`Metal`、`CUDA`、`CPU`。既定は macOS で Metal、
他で CUDA)で選ぶ。環境には LatticeBoltzmann(この checkout)、KernelAbstractions、JSON と GPU の
パッケージが要る。リポジトリの根から

    julia --project=scripts scripts/62_storage16.jl                                  # Mac(Metal)
    LBM_STORAGE_BACKEND=CUDA julia --project=<CUDA の環境> scripts/62_storage16.jl  # NVIDIA GPU
    LBM_STORAGE_BACKEND=CPU julia --project=scripts -t auto scripts/62_storage16.jl  # CPU

とすると、1 形式の性質、2 CPU と GPU の一致、3 精度、4 速さを順に表にし、結果を
`benchmark/results/storage16-<backend>-<時刻>.json` に書く。`LBM_STORAGE_QUICK=1` で小さく短い
試し運転、`LBM_STORAGE_NO_AUTORUN=1` で関数の定義だけを読み込む。`LBM_STORAGE_SKIP` に
`accuracy` や `speed` をカンマ区切りで書くと、その部分を飛ばす。`LBM_STORAGE_NO_JSON=1` で JSON を
書かない(この notebook を作るときに使った)。1 つのケースが失敗しても警告を出して
次に進み、失敗は JSON に残る。速さの計測は `benchmark/PROTOCOL.md` の約束(静かな機械、
3 回 × 5 サンプルを交互に、中央値と最良値)に従う。

下の 1〜4 節の出力は、この notebook を作ったときの Metal での実行(Apple M2)。上の結論の表は、
記録した JSON から写した。

````julia
using LatticeBoltzmann, KernelAbstractions
using LatticeBoltzmann: encode_storage, decode_storage, storage_floatmax
using Printf

const BACKEND_NAME = get(ENV, "LBM_STORAGE_BACKEND", Sys.isapple() ? "Metal" : "CUDA")
BACKEND_NAME in ("Metal", "CUDA", "CPU") ||
    error("LBM_STORAGE_BACKEND must be Metal, CUDA or CPU, got $(repr(BACKEND_NAME))")
BACKEND_NAME == "CPU" || @eval using $(Symbol(BACKEND_NAME))
const BACKEND = BACKEND_NAME == "CPU" ? CPU() : getfield(@__MODULE__, Symbol(BACKEND_NAME, "Backend"))()
const QUICK = get(ENV, "LBM_STORAGE_QUICK", "0") == "1"
const RUN = get(ENV, "LBM_STORAGE_NO_AUTORUN", "0") != "1"
const SKIP = split(get(ENV, "LBM_STORAGE_SKIP", ""), ',')
const DO_ACCURACY = RUN && !("accuracy" in SKIP)
const DO_SPEED = RUN && !("speed" in SKIP)
const WRITE_JSON = get(ENV, "LBM_STORAGE_NO_JSON", "0") != "1"

MLUPS_NO_AUTORUN = true
ACCURACY_NO_AUTORUN = true
include(joinpath(@__DIR__, "..", "benchmark", "mlups.jl"))
include(joinpath(@__DIR__, "..", "benchmark", "accuracy.jl"))
````

比べる保存の形式。`nothing` は既定(Float32 で保存)

````julia
const FORMATS = (nothing, Float16, FP16S, FP16C)
label(S) = S === nothing ? "Float32" : string(nameof(S))
````

````
label (generic function with 1 method)
````

1 つのケースを実行する。失敗したら警告を出して `(; error = ...)` を返す(CUDA で Mac では試せない
分岐が失敗しても、残りを測れるように)

````julia
function safely(f, what)
    try
        return f()
    catch err
        msg = sprint(showerror, err)
        @warn "$what failed" exception = first(msg, 500)
        return (; error = first(msg, 2000))
    end
end
failed(r) = hasproperty(r, :error)
````

````
failed (generic function with 1 method)
````

結果の行(JSON に書く)。各節が行を足していくので、notebook で節を実行し直すと行が重複する
(JSON を書くときは全体を 1 回で実行する)

````julia
const ROWS = Dict{String,Any}[]
record!(test; kwargs...) = push!(ROWS, Dict{String,Any}("test" => test, "backend" => BACKEND_NAME,
                                                       (string(k) => v for (k, v) in kwargs)...))
````

````
record! (generic function with 1 method)
````

機械とソフトウェアの記録(JSON にも入る)

````julia
const ENVIRONMENT = RUN ? environment() : nothing
if RUN
    print_environment(stdout, ENVIRONMENT)
    println("backend: ", BACKEND_NAME, QUICK ? " (quick)" : "")
end
````

````
Julia 1.12.5 / Apple M2 / arm64-apple-darwin24.0.0
Julia threads: 1 (default) + 1 (interactive); KA CPU backend POCLBackend with 1 workers
commit b9c3b3de5ae77bd9a0853f612af3069c59f74f4b (dirty); load average 2.88 3.11 3.26
metal: Apple M2
backend: Metal

````

## 1. 形式の性質

範囲、最小の正規化数、最小の非正規化数、1 付近の相対的な刻み。論文の表 II と同じ値になる
(`FP16S` の非正規化数は `Float16` の 2^-15 倍)。

````julia
function format_table(io = stdout)
    println(io, "\n## 1. 形式の性質\n")
    println(io, "| 形式 | ビット(符号・指数・仮数) | 最大 | 最小の正規化数 | 最小の非正規化数 | 1 付近の刻み |")
    println(io, "|---|---|---:|---:|---:|---:|")
    @printf(io, "| Float32 | 1・8・23 | %.4g | %.4g | %.4g | %.2g |\n", floatmax(Float32), floatmin(Float32),
            nextfloat(0.0f0), eps(1.0f0))
    for (S, bits) in ((Float16, "1・5・10"), (FP16S, "1・5・10(×2^-15)"), (FP16C, "1・4・11"))
        raw(x) = encode_storage(S, x)
        one_ = raw(1.0f0)
        next1 = decode_storage(S, S === FP16C ? one_ + 0x0001 : nextfloat(one_))
        tiny = S === FP16C ? decode_storage(S, 0x0001) : decode_storage(S, nextfloat(zero(Float16)))
        smallnorm = S === FP16C ? decode_storage(S, 0x0800) : decode_storage(S, floatmin(Float16))
        @printf(io, "| %s | %s | %.6g | %.4g | %.4g | %.2g |\n", label(S), bits, storage_floatmax(S), smallnorm,
                tiny, next1 - 1)
    end
end

RUN && format_table();
````

````

## 1. 形式の性質

| 形式 | ビット(符号・指数・仮数) | 最大 | 最小の正規化数 | 最小の非正規化数 | 1 付近の刻み |
|---|---|---:|---:|---:|---:|
| Float32 | 1・8・23 | 3.403e+38 | 1.175e-38 | 1.401e-45 | 1.2e-07 |
| Float16 | 1・5・10 | 65504 | 6.104e-05 | 5.96e-08 | 0.00098 |
| FP16S | 1・5・10(×2^-15) | 1.99902 | 1.863e-09 | 1.819e-12 | 0.00098 |
| FP16C | 1・4・11 | 1.99951 | 6.104e-05 | 2.98e-08 | 0.00049 |

````

## 2. CPU と GPU の一致

同じ丸めなら、CPU と GPU の 16 ビットの値は一致するはず。FMA の有無で Float32 の結果が 1 ulp 違うと、
16 ビットへの丸めが変わることがある(その差は 16 ビットの刻みの大きさ)。1 ステップ後に違う保存値の数と、
200 ステップ後の速度の差(最大の速さに対する比)を見る。

````julia
function agreement_case(backend, S)
    N = 48
    U = 0.05
    k = 2π / N
    u0(i, j) = (U * sin(k * (i - 0.5)) * cos(k * (j - 0.5)), -U * cos(k * (i - 0.5)) * sin(k * (j - 0.5)))
    return Simulation(D2Q9(), (N, N); collision = TRT(ν = 0.02), velocity = u0, storage = S, backend,
                      solid = (i, j) -> j == 1 || j == N)
end
stored_values(sim) = sim.f isa LatticeBoltzmann.StoredArray ? Array(sim.f.data) : Array(sim.f)

function agreement(io = stdout)
    BACKEND isa CPU && return
    println(io, "\n## 2. CPU と GPU の一致(D2Q9 TRT、48²、壁あり)\n")
    println(io, "| 形式 | 1 ステップ後に違う保存値 | 200 ステップ後の max|Δu|/U |")
    println(io, "|---|---:|---:|")
    for S in FORMATS
        r = safely("agreement $(label(S))") do
            c, g = step!(agreement_case(CPU(), S), 1), step!(agreement_case(BACKEND, S), 1)
            ndiff = count(stored_values(c) .!= stored_values(g))
            step!(c, 199)
            step!(g, 199)
            (; ndiff, nvalues = length(stored_values(c)), du = maximum(abs, velocity(c) .- velocity(g)) / 0.05)
        end
        failed(r) && (println(io, "| ", label(S), " | failed | |"); continue)
        @printf(io, "| %s | %d / %d | %.2g |\n", label(S), r.ndiff, r.nvalues, r.du)
        record!("agreement"; storage = label(S), r...)
    end
end

RUN && agreement();
````

````

## 2. CPU と GPU の一致(D2Q9 TRT、48²、壁あり)

| 形式 | 1 ステップ後に違う保存値 | 200 ステップ後の max|Δu|/U |
|---|---:|---:|
| Float32 | 0 / 20736 | 0 |
| Float16 | 0 / 20736 | 0 |
| FP16S | 0 / 20736 | 0 |
| FP16C | 0 / 20736 | 0 |

````

## 3. 精度

### 3.1 Poiseuille 流の 2 次収束

力で駆動した D2Q9 の流路(BGK、τ = 0.8、中心の速さ 0.05)。τ = 0.8 では壁の位置がずれ、Float32 では誤差が
格子間隔の 2 乗で減る(`test/runtests.jl` と同じ設定)。16 ビットでは、1 ステップに力が分布を変える量
(`g` の大きさ、`H` の 2 乗に反比例)が保存の刻みより小さくなると、定常状態に丸めの誤差が残る。

````julia
function poiseuille(n, storage; umax = 0.05, op = BGK(τ = 0.8), backend = BACKEND)
    H = n - 2
    ν = viscosity(op)
    g = 8ν * umax / H^2
    sim = Simulation(D2Q9(), (4, n); collision = op, force = (g, 0), storage, backend,
                     solid = (i, j) -> j == 1 || j == n)
    M0 = sum(Float64, density(sim)[.!issolid(sim)])
    step!(sim, 60 * H^2)
    u, ρ = velocity(sim), density(sim)
    y = (2:n-1) .- 1.5
    err = maximum(abs, u[1, 2:n-1, 1] .- @. g / (2ν) * y * (H - y)) / umax
    return (; err, mass_drift = sum(Float64, ρ[.!issolid(sim)]) / M0 - 1)
end

function accuracy_poiseuille(io = stdout)
    ns = QUICK ? (10, 18) : (10, 18, 34, 66)
    println(io, "\n### 3.1 Poiseuille(D2Q9 BGK τ = 0.8、u_max = 0.05、最大誤差 / u_max)\n")
    println(io, "| 形式 | ", join(("n = $n" for n in ns), " | "), " | 比(前の n / この n) | 質量のずれ(最大の n) |")
    println(io, "|---|", repeat("---:|", length(ns) + 2))
    for S in FORMATS
        rs = [safely(() -> poiseuille(n, S), "Poiseuille n = $n $(label(S))") for n in ns]
        errs = [failed(r) ? NaN : r.err for r in rs]
        ratios = errs[1:end-1] ./ errs[2:end]
        @printf(io, "| %s | %s | %s | %.1e |\n", label(S), join((@sprintf("%.2e", e) for e in errs), " | "),
                join((@sprintf("%.2f", r) for r in ratios), ", "), failed(rs[end]) ? NaN : rs[end].mass_drift)
        record!("poiseuille"; storage = label(S), n = collect(ns), error = errs,
                mass_drift = [failed(r) ? NaN : r.mass_drift for r in rs])
    end
end

DO_ACCURACY && (println("\n## 3. 精度"); accuracy_poiseuille());
````

````

## 3. 精度

### 3.1 Poiseuille(D2Q9 BGK τ = 0.8、u_max = 0.05、最大誤差 / u_max)

| 形式 | n = 10 | n = 18 | n = 34 | n = 66 | 比(前の n / この n) | 質量のずれ(最大の n) |
|---|---:|---:|---:|---:|---:|---:|
| Float32 | 8.13e-03 | 2.05e-03 | 5.17e-04 | 2.93e-04 | 3.97, 3.96, 1.76 | 1.2e-07 |
| Float16 | 1.69e-02 | 3.47e-02 | 1.01e-01 | 2.56e-01 | 0.49, 0.34, 0.39 | 7.2e-05 |
| FP16S | 1.69e-02 | 2.74e-02 | 9.80e-02 | 2.98e-01 | 0.62, 0.28, 0.33 | -6.8e-05 |
| FP16C | 1.22e-02 | 1.73e-02 | 5.45e-02 | 1.94e-01 | 0.71, 0.32, 0.28 | -6.0e-05 |

````

### 3.2 2 次元の Taylor–Green 渦

周期的な正方形(D2Q9 BGK、ν = 0.01)。振幅が `1/e` になるまで(`t = 1/(2νk²)`)進め、解析解との
速度の L2 相対誤差と、Float32 保存との差、全質量のずれを見る。速さ `U` が小さいほど、分布の中の速度の
情報が小さな数になり、16 ビットの刻みが効く。

````julia
function tgv2d(N, U, storage; ν = 0.01, backend = BACKEND)
    k = 2π / N
    x(i) = i - 0.5
    u0(i, j) = (U * sin(k * x(i)) * cos(k * x(j)), -U * cos(k * x(i)) * sin(k * x(j)))
    ρ0(i, j) = 1 - 3U^2 / 4 * (cos(2k * x(i)) + cos(2k * x(j)))
    sim = Simulation(D2Q9(), (N, N); collision = BGK(; ν), velocity = u0, density = ρ0, storage, backend)
    M0 = sum(Float64, density(sim))
    n = round(Int, 1 / (2ν * k^2))
    step!(sim, n)
    u = Float64.(velocity(sim))
    a = exp(-2ν * k^2 * n)
    ex = [d == 1 ? a * U * sin(k * x(i)) * cos(k * x(j)) : -a * U * cos(k * x(i)) * sin(k * x(j))
          for i in 1:N, j in 1:N, d in 1:2]
    return (; err = sqrt(sum(abs2, u .- ex) / sum(abs2, ex)), u, mass_drift = sum(Float64, density(sim)) / M0 - 1,
            steps = n)
end

l2diff(a, b) = sqrt(sum(abs2, a .- b) / sum(abs2, b))

function accuracy_tgv2d(io = stdout)
    cases = QUICK ? ((64, 0.05),) : ((64, 0.05), (128, 0.05), (128, 0.005))
    println(io, "\n### 3.2 2 次元の Taylor–Green 渦(D2Q9 BGK ν = 0.01、振幅が 1/e になるまで)\n")
    println(io, "| N | U | 形式 | 解析解との L2 誤差 | Float32 保存との差 | 質量のずれ |")
    println(io, "|---:|---:|---|---:|---:|---:|")
    for (N, U) in cases
        ref = nothing
        for S in FORMATS
            r = safely(() -> tgv2d(N, U, S), "TGV 2D N = $N U = $U $(label(S))")
            failed(r) && (println(io, "| $N | $U | ", label(S), " | failed | | |"); continue)
            S === nothing && (ref = r)
            d = ref === nothing ? NaN : l2diff(r.u, ref.u)
            @printf(io, "| %d | %g | %s | %.2e | %.1e | %.1e |\n", N, U, label(S), r.err, d, r.mass_drift)
            record!("tgv2d"; storage = label(S), N, U, nu = 0.01, steps = r.steps, error = r.err,
                    diff_float32 = d, mass_drift = r.mass_drift)
        end
    end
end

DO_ACCURACY && accuracy_tgv2d();
````

````

### 3.2 2 次元の Taylor–Green 渦(D2Q9 BGK ν = 0.01、振幅が 1/e になるまで)

| N | U | 形式 | 解析解との L2 誤差 | Float32 保存との差 | 質量のずれ |
|---:|---:|---|---:|---:|---:|
| 64 | 0.05 | Float32 | 1.49e-03 | 0.0e+00 | 2.7e-09 |
| 64 | 0.05 | Float16 | 2.43e-03 | 1.1e-03 | 8.4e-06 |
| 64 | 0.05 | FP16S | 1.52e-03 | 8.4e-04 | 1.3e-06 |
| 64 | 0.05 | FP16C | 1.42e-03 | 4.0e-04 | 2.3e-06 |
| 128 | 0.05 | Float32 | 1.72e-02 | 0.0e+00 | 3.3e-09 |
| 128 | 0.05 | Float16 | 1.74e-02 | 1.3e-03 | 1.2e-05 |
| 128 | 0.05 | FP16S | 1.74e-02 | 2.1e-03 | -1.8e-06 |
| 128 | 0.05 | FP16C | 1.72e-02 | 9.3e-04 | -3.5e-07 |
| 128 | 0.005 | Float32 | 1.83e-03 | 0.0e+00 | 7.3e-10 |
| 128 | 0.005 | Float16 | 1.87e-03 | 1.1e-03 | -1.8e-06 |
| 128 | 0.005 | FP16S | 1.89e-03 | 1.1e-03 | -5.1e-07 |
| 128 | 0.005 | FP16C | 2.16e-03 | 7.4e-04 | -1.0e-07 |

````

### 3.3 低い粘性での安定性(二重周期の薄いせん断層)

Minion & Brown の薄いせん断層(厚さのパラメータ κ = 80、横の揺らぎ 5%)を N = 128 の D2Q9 で、
`t = N/U` まで進める(U = 0.04)。層は格子 1.6 個ぶんしかなく、Re = U N/ν が大きいと発散する。
16 ビット保存で発散しやすくなるかを、Float32 保存と同じ Re で比べる。発散は、値が有限でないか、
最大の速さが 0.5 を超えたか、運動エネルギーが初めの値の 1% 以上増えたこと(FP16C は飽和するので
NaN にならない)で判定する。

````julia
function shear_layer(N, Re, storage, op; U = 0.04, κ = 80, δ = 0.05, backend = BACKEND)
    ν = U * N / Re
    y(j) = (j - 0.5) / N
    x(i) = (i - 0.5) / N
    u0(i, j) = (U * (y(j) <= 0.5 ? tanh(κ * (y(j) - 0.25)) : tanh(κ * (0.75 - y(j)))),
                U * δ * sin(2π * (x(i) + 0.25)))
    sim = Simulation(D2Q9(), (N, N); collision = op(ν), velocity = u0, storage, backend)
    M0 = sum(Float64, density(sim))
    E0 = sum(abs2, Float64.(velocity(sim)))
    nsteps = round(Int, N / U)
    chunk = cld(nsteps, 20)
    while sim.nsteps < nsteps
        step!(sim, min(chunk, nsteps - sim.nsteps))
        u = velocity(sim)
        (all(isfinite, u) && maximum(abs, u) < 0.5 && sum(abs2, Float64.(u)) <= 1.01 * E0) ||
            return (; diverged = true, t = sim.nsteps * U / N, E = NaN, u = nothing, mass_drift = NaN)
    end
    u = Float64.(velocity(sim))
    return (; diverged = false, t = 1.0, E = sum(abs2, u) / E0, u, mass_drift = sum(Float64, density(sim)) / M0 - 1)
end

function accuracy_shear(io = stdout)
    N = QUICK ? 64 : 128
    Res = QUICK ? (1e4,) : (1e3, 3e3, 1e4, 3e4, 1e5)
    ops = (("BGK", ν -> BGK(; ν)), ("TRT", ν -> TRT(; ν)), ("Cumulant", ν -> Cumulant(; ν)))
    println(io, "\n### 3.3 薄いせん断層(D2Q9、N = $(N)、κ = 80、t = N/U まで)\n")
    println(io, "| 衝突 | Re | 形式 | 結果 | E(t)/E(0) | Float32 保存との速度の差 | 質量のずれ |")
    println(io, "|---|---:|---|---|---:|---:|---:|")
    for (name, op) in ops, Re in Res
        ref = nothing
        for S in FORMATS
            r = safely(() -> shear_layer(N, Re, S, op), "shear layer $name Re = $Re $(label(S))")
            failed(r) && (println(io, "| $name | $Re | ", label(S), " | failed | | | |"); continue)
            S === nothing && (ref = r)
            d = (r.diverged || ref === nothing || ref.diverged) ? NaN : l2diff(r.u, ref.u)
            status = r.diverged ? @sprintf("発散(t = %.2f)", r.t) : "安定"
            @printf(io, "| %s | %.0e | %s | %s | %.4f | %.1e | %.1e |\n", name, Re, label(S), status, r.E, d,
                    r.mass_drift)
            record!("shear_layer"; storage = label(S), collision = name, N, Re, diverged = r.diverged, t = r.t,
                    energy_ratio = r.E, diff_float32 = d, mass_drift = r.mass_drift)
        end
    end
end

DO_ACCURACY && accuracy_shear();
````

````

### 3.3 薄いせん断層(D2Q9、N = 128、κ = 80、t = N/U まで)

| 衝突 | Re | 形式 | 結果 | E(t)/E(0) | Float32 保存との速度の差 | 質量のずれ |
|---|---:|---|---|---:|---:|---:|
| BGK | 1e+03 | Float32 | 安定 | 0.8333 | 0.0e+00 | -4.7e-08 |
| BGK | 1e+03 | Float16 | 安定 | 0.8332 | 1.7e-03 | 2.2e-06 |
| BGK | 1e+03 | FP16S | 安定 | 0.8333 | 1.3e-03 | -3.6e-06 |
| BGK | 1e+03 | FP16C | 安定 | 0.8335 | 7.1e-04 | 7.2e-07 |
| BGK | 3e+03 | Float32 | 安定 | 0.9189 | 0.0e+00 | -4.8e-08 |
| BGK | 3e+03 | Float16 | 安定 | 0.9191 | 7.1e-03 | -7.2e-06 |
| BGK | 3e+03 | FP16S | 安定 | 0.9188 | 7.7e-03 | -4.4e-06 |
| BGK | 3e+03 | FP16C | 安定 | 0.9191 | 1.9e-03 | 4.8e-07 |
| BGK | 1e+04 | Float32 | 安定 | 0.9667 | 0.0e+00 | -4.4e-08 |
| BGK | 1e+04 | Float16 | 安定 | 0.9668 | 2.9e-02 | -3.0e-06 |
| BGK | 1e+04 | FP16S | 安定 | 0.9666 | 3.0e-02 | -1.8e-06 |
| BGK | 1e+04 | FP16C | 安定 | 0.9669 | 2.7e-02 | 1.7e-07 |
| BGK | 3e+04 | Float32 | 発散(t = 0.60) | NaN | NaN | NaN |
| BGK | 3e+04 | Float16 | 発散(t = 0.60) | NaN | NaN | NaN |
| BGK | 3e+04 | FP16S | 発散(t = 0.60) | NaN | NaN | NaN |
| BGK | 3e+04 | FP16C | 発散(t = 0.60) | NaN | NaN | NaN |
| BGK | 1e+05 | Float32 | 発散(t = 0.45) | NaN | NaN | NaN |
| BGK | 1e+05 | Float16 | 発散(t = 0.45) | NaN | NaN | NaN |
| BGK | 1e+05 | FP16S | 発散(t = 0.45) | NaN | NaN | NaN |
| BGK | 1e+05 | FP16C | 発散(t = 0.45) | NaN | NaN | NaN |
| TRT | 1e+03 | Float32 | 安定 | 0.8334 | 0.0e+00 | -4.4e-08 |
| TRT | 1e+03 | Float16 | 安定 | 0.8332 | 1.2e-03 | 7.1e-06 |
| TRT | 1e+03 | FP16S | 安定 | 0.8332 | 8.1e-04 | 2.3e-06 |
| TRT | 1e+03 | FP16C | 安定 | 0.8336 | 6.1e-04 | -6.4e-07 |
| TRT | 3e+03 | Float32 | 安定 | 0.9188 | 0.0e+00 | -4.2e-08 |
| TRT | 3e+03 | Float16 | 安定 | 0.9185 | 4.4e-03 | 5.0e-06 |
| TRT | 3e+03 | FP16S | 安定 | 0.9186 | 2.4e-03 | 9.8e-06 |
| TRT | 3e+03 | FP16C | 安定 | 0.9189 | 1.8e-03 | 1.7e-06 |
| TRT | 1e+04 | Float32 | 安定 | 0.9780 | 0.0e+00 | -4.5e-08 |
| TRT | 1e+04 | Float16 | 発散(t = 0.95) | NaN | NaN | NaN |
| TRT | 1e+04 | FP16S | 発散(t = 1.00) | NaN | NaN | NaN |
| TRT | 1e+04 | FP16C | 安定 | 0.9696 | 1.1e-01 | 9.8e-07 |
| TRT | 3e+04 | Float32 | 発散(t = 0.65) | NaN | NaN | NaN |
| TRT | 3e+04 | Float16 | 発散(t = 0.55) | NaN | NaN | NaN |
| TRT | 3e+04 | FP16S | 発散(t = 0.65) | NaN | NaN | NaN |
| TRT | 3e+04 | FP16C | 発散(t = 0.60) | NaN | NaN | NaN |
| TRT | 1e+05 | Float32 | 発散(t = 0.60) | NaN | NaN | NaN |
| TRT | 1e+05 | Float16 | 発散(t = 0.45) | NaN | NaN | NaN |
| TRT | 1e+05 | FP16S | 発散(t = 0.40) | NaN | NaN | NaN |
| TRT | 1e+05 | FP16C | 発散(t = 0.45) | NaN | NaN | NaN |
| Cumulant | 1e+03 | Float32 | 安定 | 0.8332 | 0.0e+00 | 1.6e-09 |
| Cumulant | 1e+03 | Float16 | 安定 | 0.8319 | 7.8e-03 | -4.7e-05 |
| Cumulant | 1e+03 | FP16S | 安定 | 0.8321 | 8.7e-03 | -3.7e-05 |
| Cumulant | 1e+03 | FP16C | 安定 | 0.8339 | 1.9e-03 | -3.6e-06 |
| Cumulant | 3e+03 | Float32 | 安定 | 0.9188 | 0.0e+00 | 2.4e-09 |
| Cumulant | 3e+03 | Float16 | 安定 | 0.9197 | 8.8e-03 | -2.5e-05 |
| Cumulant | 3e+03 | FP16S | 安定 | 0.9192 | 6.9e-03 | -2.6e-05 |
| Cumulant | 3e+03 | FP16C | 安定 | 0.9192 | 7.3e-03 | 2.6e-07 |
| Cumulant | 1e+04 | Float32 | 安定 | 0.9662 | 0.0e+00 | 1.5e-09 |
| Cumulant | 1e+04 | Float16 | 安定 | 0.9654 | 1.3e-02 | -1.7e-05 |
| Cumulant | 1e+04 | FP16S | 安定 | 0.9658 | 2.8e-02 | -2.2e-05 |
| Cumulant | 1e+04 | FP16C | 安定 | 0.9666 | 2.3e-02 | -3.8e-06 |
| Cumulant | 3e+04 | Float32 | 安定 | 0.9849 | 0.0e+00 | 2.7e-09 |
| Cumulant | 3e+04 | Float16 | 安定 | 0.9855 | 6.7e-02 | -1.5e-05 |
| Cumulant | 3e+04 | FP16S | 安定 | 0.9876 | 2.1e-01 | -3.3e-06 |
| Cumulant | 3e+04 | FP16C | 安定 | 0.9851 | 8.5e-02 | 1.0e-06 |
| Cumulant | 1e+05 | Float32 | 安定 | 0.9926 | 0.0e+00 | 1.2e-09 |
| Cumulant | 1e+05 | Float16 | 安定 | 0.9936 | 1.4e-01 | -8.6e-06 |
| Cumulant | 1e+05 | FP16S | 安定 | 0.9949 | 2.7e-01 | -1.3e-05 |
| Cumulant | 1e+05 | FP16C | 安定 | 0.9929 | 6.2e-02 | -3.0e-06 |

````

### 3.4 Schäfer–Turek 2D-1 の抵抗係数

`benchmark/accuracy.jl` の `measure_cylinder`(流入、圧力の流出、円柱の補間バウンスバック、TRT、Re = 20)を
Float32 の計算で、保存の形式だけ変えて回す。C_D が流れ 1 回分で 1e-4 しか変わらなくなるまで
(少なくとも 3 回、多くても 40 回)。

````julia
function accuracy_cylinder(io = stdout)
    Ns = QUICK ? (10,) : (10, 20, 40)
    println(io, "\n### 3.4 Schäfer–Turek 2D-1(参照 C_D = $(CYLINDER_CD))\n")
    println(io, "| N | 形式 | C_D | C_D の誤差 | Float32 保存との差 | 流れの回数 | 収束 | MLUPS |")
    println(io, "|---:|---|---:|---:|---:|---:|---|---:|")
    for N in Ns
        ref = nothing
        for S in FORMATS
            r = safely(() -> measure_cylinder(N; T = Float32, backend = BACKEND, storage = S,
                                              max_flowthroughs = QUICK ? 4 : 40), "cylinder N = $N $(label(S))")
            failed(r) && (println(io, "| $N | ", label(S), " | failed | | | | | |"); continue)
            S === nothing && (ref = r)
            d = ref === nothing ? NaN : (r.cd - ref.cd) / ref.cd
            @printf(io, "| %d | %s | %.5f | %+.3f%% | %+.3f%% | %d | %s | %.0f |\n", N, label(S), r.cd, 100r.cd_error,
                    100d, r.flowthroughs, r.converged ? "yes" : "no", r.mlups)
            record!("cylinder2d1"; storage = label(S), N, cd = r.cd, cl = r.cl, cd_error = r.cd_error,
                    cd_diff_float32 = d, steps = r.steps, flowthroughs = r.flowthroughs, converged = r.converged,
                    last_change = r.last_change, mlups = r.mlups)
        end
    end
end

DO_ACCURACY && accuracy_cylinder();
````

````

### 3.4 Schäfer–Turek 2D-1(参照 C_D = 5.57953523384)

| N | 形式 | C_D | C_D の誤差 | Float32 保存との差 | 流れの回数 | 収束 | MLUPS |
|---:|---|---:|---:|---:|---:|---|---:|
| 10 | Float32 | 5.68488 | +1.888% | +0.000% | 6 | yes | 530 |
| 10 | Float16 | 5.68726 | +1.931% | +0.042% | 40 | no | 523 |
| 10 | FP16S | 5.69300 | +2.034% | +0.143% | 6 | yes | 521 |
| 10 | FP16C | 5.68533 | +1.896% | +0.008% | 40 | no | 469 |
| 20 | Float32 | 5.66042 | +1.450% | +0.000% | 6 | yes | 856 |
| 20 | Float16 | 5.65779 | +1.402% | -0.047% | 4 | yes | 843 |
| 20 | FP16S | 5.65736 | +1.395% | -0.054% | 4 | yes | 836 |
| 20 | FP16C | 5.66084 | +1.457% | +0.007% | 4 | yes | 727 |
| 40 | Float32 | 5.65233 | +1.305% | +0.000% | 6 | yes | 1044 |
| 40 | Float16 | 5.65337 | +1.323% | +0.019% | 9 | yes | 1077 |
| 40 | FP16S | 5.64440 | +1.162% | -0.140% | 13 | yes | 1067 |
| 40 | FP16C | 5.64685 | +1.206% | -0.097% | 7 | yes | 913 |

````

### 3.5 3 次元の Taylor–Green 渦(Re = 1600)

`benchmark/accuracy.jl` の `measure_tgv`(D3Q27 Cumulant、U = 0.05、t = 20 まで)。参照の散逸率との
最大誤差(散逸率の最大値に対する比)、E(10)/E(0)、完走したか。ν = U L/1600 は小さく
(N = 64 で τ = 0.5010)、低い粘性の 3 次元の例にもなる。

````julia
function accuracy_tgv3d(io = stdout)
    Ns = QUICK ? (32,) : (BACKEND isa CPU ? (64,) : (64, 128))
    println(io, "\n### 3.5 3 次元の Taylor–Green 渦、Re = 1600(D3Q27 Cumulant)\n")
    println(io, "| N | 形式 | 完走 | 散逸率の最大誤差 / 最大値 | E(10)/E(0) | E(10) の Float32 保存との差 |")
    println(io, "|---:|---|---|---:|---:|---:|")
    for N in Ns
        ref = nothing
        for S in FORMATS
            r = safely(() -> measure_tgv(N; collision = ν -> Cumulant(; ν), lattice = D3Q27(), T = Float32,
                                         backend = BACKEND, storage = S, tmax = QUICK ? 4 : 20),
                       "TGV 3D N = $N $(label(S))")
            failed(r) && (println(io, "| $N | ", label(S), " | failed | | | |"); continue)
            S === nothing && (ref = r)
            d = ref === nothing ? NaN : r.E10 - ref.E10
            @printf(io, "| %d | %s | %s | %.4f | %.4f | %+.1e |\n", N, label(S), r.completed ? "yes" : "no",
                    r.max_abs_error_rel_peak, r.E10, d)
            record!("tgv3d_re1600"; storage = label(S), N, completed = r.completed, t_reached = r.t_reached,
                    max_abs_error_rel_peak = r.max_abs_error_rel_peak, E10 = r.E10, E10_diff_float32 = d,
                    epsilon_at_marks = r.epsilon_at_marks, steps = r.steps)
        end
    end
end

DO_ACCURACY && accuracy_tgv3d();
````

````

### 3.5 3 次元の Taylor–Green 渦、Re = 1600(D3Q27 Cumulant)

| N | 形式 | 完走 | 散逸率の最大誤差 / 最大値 | E(10)/E(0) | E(10) の Float32 保存との差 |
|---:|---|---|---:|---:|---:|
| 64 | Float32 | yes | 0.1464 | 0.5444 | +0.0e+00 |
| 64 | Float16 | yes | 0.1470 | 0.5441 | -2.6e-04 |
| 64 | FP16S | yes | 0.1465 | 0.5442 | -1.6e-04 |
| 64 | FP16C | yes | 0.1463 | 0.5444 | +2.5e-05 |
| 128 | Float32 | yes | 0.1221 | 0.5968 | +0.0e+00 |
| 128 | Float16 | yes | 0.1211 | 0.5965 | -2.8e-04 |
| 128 | FP16S | yes | 0.1200 | 0.5966 | -2.0e-04 |
| 128 | FP16C | yes | 0.1227 | 0.5969 | +7.3e-05 |

````

## 4. 速さ

`benchmark/mlups.jl` の `measure_mlups` で、保存の形式だけを変えて測る(BGK、周期境界の箱、
小さなせん断波から始める)。D2Q9 は 1024² と、キャッシュに収まらない 4096² も測る(RTX 4090 の L2 は
72 MB で、1024² の Float32 の配列 1 つ、38 MB が収まる)。1 サンプルが約 0.3 秒になるように、
Float32 保存で測ったステップ数を形式によらず使う。3 回 × 5 サンプルを交互に(偶数回目は逆順)測る。
公称の転送量は `2 Q s + 1` バイト(s は保存の 1 値のバイト数)、コピー帯域に対する比も出す。

````julia
function speed_cases()
    sizes = QUICK ? ((D2Q9(), (512, 512)), (D3Q19(), (64, 64, 64))) :
            ((D2Q9(), (1024, 1024)), (D2Q9(), (4096, 4096)), (D3Q19(), (128, 128, 128)))
    cases = [(; lat, dims, op = BGK(ν = 0.05), streaming) for (lat, dims) in sizes
             for streaming in (TwoGrid(), EsotericPull())]
    QUICK || push!(cases, (; lat = D3Q19(), dims = (128, 128, 128), op = TRT(ν = 0.05), streaming = TwoGrid()))
    return cases
end
````

````
speed_cases (generic function with 1 method)
````

1 サンプルが `target` 秒になるステップ数(Float32 保存で見積もる)

````julia
function calibrate_steps(c; target = 0.3)
    sim = benchmark_simulation(c.lat, c.dims; collision = c.op, backend = BACKEND, streaming = c.streaming)
    step!(sim, 10)
    t = minimum(time_steps!(sim, 10, 3)) / 10
    return max(10, round(Int, target / t))
end

function speed(io = stdout)
    rounds, samples = QUICK ? (1, 3) : (3, 5)
    bw = copy_bandwidth(BACKEND)
    ceiling = max(bw.kernel.best, bw.copyto.best)
    println(io, "\n## 4. 速さ($(BACKEND_NAME)、コピー帯域 $(round(ceiling, digits = 1)) GB/s)\n")
    configs = [(; c..., storage = S) for c in speed_cases() for S in FORMATS]
    steps = Dict((c.lat, c.dims, c.op, c.streaming) => calibrate_steps(c) for c in speed_cases())
    times = [Float64[] for _ in configs]
    loads = [Float64[] for _ in configs]
    extra = Vector{Any}(nothing, length(configs))
    for round in 1:rounds
        order = isodd(round) ? eachindex(configs) : reverse(eachindex(configs))
        for k in order
            c = configs[k]
            push!(loads[k], Sys.loadavg()[1])
            m = safely(() -> measure_mlups(c.lat, c.dims; collision = c.op, backend = BACKEND, streaming = c.streaming,
                                           steps = steps[(c.lat, c.dims, c.op, c.streaming)], samples,
                                           storage = c.storage),
                       "speed $(nameof(typeof(c.lat))) $(c.dims) $(label(c.storage))")
            failed(m) || (append!(times[k], m.times); extra[k] = m)
            GC.gc()
        end
    end
    println(io, "| 格子 | 大きさ | 衝突 | streaming | 形式 | MLUPS 中央値 | 最良 | 広がり | Float32 保存比 | 公称 B/節点 | コピー比 |")
    println(io, "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|")
    base = Dict{Any,Float64}()
    for (k, c) in enumerate(configs)
        key = (c.lat, c.dims, c.op, c.streaming)
        name = "$(nameof(typeof(c.lat))) | $(join(c.dims, "×")) | $(nameof(typeof(c.op))) | $(nameof(typeof(c.streaming)))"
        if extra[k] === nothing || isempty(times[k])
            println(io, "| ", name, " | ", label(c.storage), " | failed | | | | | |")
            record!("speed"; lattice = string(nameof(typeof(c.lat))), dims = collect(c.dims),
                    collision = string(nameof(typeof(c.op))), streaming = string(nameof(typeof(c.streaming))),
                    storage = label(c.storage), error = "failed")
            continue
        end
        s = sample_stats(times[k], prod(c.dims) * steps[key])
        c.storage === nothing && (base[key] = s.median)
        traffic = extra[k].traffic_per_update
        frac = s.median * 1e6 * traffic / 1e9 / ceiling
        @printf(io, "| %s | %s | %.0f | %.0f | %.1f%% | %.2f | %d | %.0f%% |\n", name, label(c.storage), s.median,
                s.best, 100s.spread, s.median / get(base, key, NaN), traffic, 100frac)
        record!("speed"; lattice = string(nameof(typeof(c.lat))), dims = collect(c.dims),
                collision = string(nameof(typeof(c.op))), streaming = string(nameof(typeof(c.streaming))),
                storage = label(c.storage), steps_per_sample = steps[key], rounds, samples_per_round = samples,
                mlups = Dict("median" => s.median, "best" => s.best, "q1" => s.q1, "q3" => s.q3,
                             "spread" => s.spread, "nsamples" => s.nsamples),
                speedup_vs_float32 = s.median / get(base, key, NaN), sample_times_s = s.times,
                traffic_bytes_per_update = traffic, fraction_of_copy_median = frac,
                allocated_bytes_per_node = extra[k].bytes_per_node, loadavg_1min_per_round = loads[k])
    end
    return (; copy_bandwidth_GBps = Dict("kernel" => Dict(pairs(bw.kernel)), "copyto" => Dict(pairs(bw.copyto))))
end

const SPEED = DO_SPEED ? speed() : nothing;
````

````

## 4. 速さ(Metal、コピー帯域 86.6 GB/s)

| 格子 | 大きさ | 衝突 | streaming | 形式 | MLUPS 中央値 | 最良 | 広がり | Float32 保存比 | 公称 B/節点 | コピー比 |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| D2Q9 | 1024×1024 | BGK | TwoGrid | Float32 | 1234 | 1240 | 0.5% | 1.00 | 73 | 104% |
| D2Q9 | 1024×1024 | BGK | TwoGrid | Float16 | 1995 | 2003 | 0.3% | 1.62 | 37 | 85% |
| D2Q9 | 1024×1024 | BGK | TwoGrid | FP16S | 1941 | 1948 | 0.4% | 1.57 | 37 | 83% |
| D2Q9 | 1024×1024 | BGK | TwoGrid | FP16C | 1529 | 1533 | 0.3% | 1.24 | 37 | 65% |
| D2Q9 | 1024×1024 | BGK | EsotericPull | Float32 | 1214 | 1219 | 1.0% | 1.00 | 73 | 102% |
| D2Q9 | 1024×1024 | BGK | EsotericPull | Float16 | 1779 | 1786 | 0.4% | 1.47 | 37 | 76% |
| D2Q9 | 1024×1024 | BGK | EsotericPull | FP16S | 1757 | 1764 | 0.4% | 1.45 | 37 | 75% |
| D2Q9 | 1024×1024 | BGK | EsotericPull | FP16C | 1405 | 1406 | 0.2% | 1.16 | 37 | 60% |
| D2Q9 | 4096×4096 | BGK | TwoGrid | Float32 | 1232 | 1241 | 0.7% | 1.00 | 73 | 104% |
| D2Q9 | 4096×4096 | BGK | TwoGrid | Float16 | 2024 | 2030 | 0.4% | 1.64 | 37 | 86% |
| D2Q9 | 4096×4096 | BGK | TwoGrid | FP16S | 1969 | 1973 | 0.2% | 1.60 | 37 | 84% |
| D2Q9 | 4096×4096 | BGK | TwoGrid | FP16C | 1548 | 1550 | 0.1% | 1.26 | 37 | 66% |
| D2Q9 | 4096×4096 | BGK | EsotericPull | Float32 | 1204 | 1217 | 2.0% | 1.00 | 73 | 102% |
| D2Q9 | 4096×4096 | BGK | EsotericPull | Float16 | 1801 | 1808 | 0.2% | 1.50 | 37 | 77% |
| D2Q9 | 4096×4096 | BGK | EsotericPull | FP16S | 1780 | 1785 | 0.2% | 1.48 | 37 | 76% |
| D2Q9 | 4096×4096 | BGK | EsotericPull | FP16C | 1421 | 1423 | 0.1% | 1.18 | 37 | 61% |
| D3Q19 | 128×128×128 | BGK | TwoGrid | Float32 | 591 | 593 | 0.3% | 1.00 | 153 | 104% |
| D3Q19 | 128×128×128 | BGK | TwoGrid | Float16 | 916 | 920 | 0.7% | 1.55 | 77 | 81% |
| D3Q19 | 128×128×128 | BGK | TwoGrid | FP16S | 889 | 898 | 0.8% | 1.50 | 77 | 79% |
| D3Q19 | 128×128×128 | BGK | TwoGrid | FP16C | 707 | 708 | 0.2% | 1.20 | 77 | 63% |
| D3Q19 | 128×128×128 | BGK | EsotericPull | Float32 | 582 | 588 | 1.3% | 1.00 | 153 | 103% |
| D3Q19 | 128×128×128 | BGK | EsotericPull | Float16 | 847 | 850 | 0.4% | 1.45 | 77 | 75% |
| D3Q19 | 128×128×128 | BGK | EsotericPull | FP16S | 823 | 825 | 0.2% | 1.41 | 77 | 73% |
| D3Q19 | 128×128×128 | BGK | EsotericPull | FP16C | 652 | 654 | 0.1% | 1.12 | 77 | 58% |
| D3Q19 | 128×128×128 | TRT | TwoGrid | Float32 | 591 | 592 | 0.4% | 1.00 | 153 | 104% |
| D3Q19 | 128×128×128 | TRT | TwoGrid | Float16 | 841 | 845 | 0.4% | 1.42 | 77 | 75% |
| D3Q19 | 128×128×128 | TRT | TwoGrid | FP16S | 807 | 809 | 0.3% | 1.37 | 77 | 72% |
| D3Q19 | 128×128×128 | TRT | TwoGrid | FP16C | 664 | 665 | 0.2% | 1.12 | 77 | 59% |

````

## 結果の保存

表にした行を `benchmark/results/` の JSON に書く(`LBM_STORAGE_NO_JSON=1` のときは書かない)。

````julia
function save_results(io = stdout)
    settings = Dict{String,Any}("quick" => QUICK, "formats" => [label(S) for S in FORMATS])
    SPEED === nothing || (settings["copy_bandwidth_GBps"] = SPEED.copy_bandwidth_GBps)
    path = default_result_path("storage16"; tag = BACKEND_NAME * (QUICK ? "-quick" : ""))
    write_results(path, "storage16", ENVIRONMENT, ROWS; settings)
    println(io, "\nwrote ", path)
    return path
end

RUN && WRITE_JSON && save_results();
````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

