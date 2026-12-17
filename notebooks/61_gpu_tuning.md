```@meta
EditURL = "../scripts/61_gpu_tuning.jl"
```

# 61. GPU の細かい調整(issue #121)

流れのカーネル(`step!` が起動するもの)について、次の 4 つを試した。1〜3 は結果をビット単位で変えない
(分布・密度・速度が `isequal` で一致する)ことを CPU と GPU の両方で確かめてから速さを測った
(4 は速さの上限を見るための試作で、周期境界の箱でしか使えない)。

1. **流体の節点での読み込みを減らす(gather)**: 上流が固体のときに使う「自分の逆向きの値」
   `f[I, opposite(q)]` を、`ifelse` で毎回読む(select、今まで)か、分岐で必要なときだけ読むか(branch)。
2. **添字の 32 ビット化**: 配列の中の位置(オフセット)と周期境界の折り返しを `Int32` で計算する。
3. **ワークグループの大きさ**: KernelAbstractions(KA)の自動の選び方と、固定の大きさ。
4. **フラグを読まない版**: 全節点が流体のときに、フラグも自分の逆向きの値も読まない(試作)。

入れたのは 1 だけで、GPU では branch、CPU では select を使う(`step!` がバックエンドの型で選ぶ。
設定は無い)。2〜4 は入れなかった。その計測の数字を下の「試して入れなかったもの」に残す。

機械は Apple M2(Metal、デバイス内のコピーは約 89 GB/s)と、クラウドで借りた RTX 4090(CUDA、
コピーは約 779 GB/s)。どちらも Float32。

## 結論: 入れたもの(gather)

select の形は、上流が流体でも自分の逆向きの値を読むので、節点あたり最大 `Q` 回読み込みが多い。
CPU では分岐の形にすると節点のループがベクトル化されなくなる(kernels.jl のコメント)ので select のまま、
GPU では branch にした。同じ値を読むだけなので結果は変わらない。

同じ `Simulation` の上で 2 つの形を交互に測った値(TwoGrid、128³、MLUPS の中央値。下の 2 節と同じ
測り方で、Metal は作業中の実行、CUDA は 15f1c8e での実行の出力。どちらも JSON には入っていない):

| case | Metal select | Metal branch | CUDA select | CUDA branch |
|---|---:|---:|---:|---:|
| D3Q19 BGK | 555 | 572 (+3%) | 4923 | 4954 (+0.6%) |
| D3Q19 TRT | 552 | 571 (+3%) | 4899 | 4957 (+1.2%) |
| D3Q27 BGK | 264 | 398 (+51%) | 3439 | 3444 (+0.2%) |
| D3Q27 Cumulant | 286 | 310 (+8%) | 3435 | 3443 (+0.2%) |

- Metal の D3Q27 BGK の select は、128³ では配列を確保するたびに約 376 MLUPS か約 190〜265 MLUPS の
  どちらかになる(下の 3 節)。120³ では揺れず、branch が +5%(380 → 399)。128³ の +51% は遅い方の
  値との比で、branch はどちらのときも 370〜401 MLUPS に収まる。
- Metal の値は実行ごとに動く(主に select の形が揺れる)。ほかの実行では D3Q19 が +4〜10%、
  D3Q27 Cumulant が +13〜17% だった。下の 2 節の出力は、この notebook を作ったときの実行。
- D3Q19 の branch は Metal でコピーの 97%、CUDA でも 97% に届く。CUDA の D3Q27 はどちらの形でも
  コピーの 96% で、帯域で頭打ちなので差がほとんど無い。
- D2Q9 1024² は Metal で +0.3〜0.8%、CUDA では −0.5%(19668 → 19574)。CUDA の D2Q9 は分布の配列
  (1 つ約 38 MB)が L2 キャッシュ(72 MB)と同じくらいの大きさで、コピーの 184% の速さが出ている
  (キャッシュから読んでいる)ので、読み込みの回数が効かない。

## 試して入れなかったもの

2 と 3 のコードはライブラリから消した(4 の試作は下の 4 節にだけ残す)。数字はこのブランチの
コミットで測ったもの: CUDA は 15f1c8e、Metal は d2f9e07〜fbd984d(その後の 15f1c8e までに変わったのは
`Int32` の添字の境界検査と関数の型の書き方だけ)。測り直すときは 15f1c8e を checkout して
同じスクリプト(`scripts/61_gpu_tuning.jl`)を動かす。設定ごとに `Simulation` を作り直して測った
生の値は `benchmark/results/gpu-tuning-Metal-20261217-134212.json` と
`gpu-tuning-CUDA-20261217-171030.json`。

**添字の 32 ビット化**: KA は GPU では `@index` をもともと `Int32` で計算する。残る配列のオフセットと
周期境界の折り返しも `Int32` にすると、LLVM IR の 64 ビット整数演算は D3Q19 BGK で 84 個から 0 個に
なり、カーネルが起動できる最大のワークグループ(レジスタの使用量の目安)は Metal で 512 → 768、
CUDA で 896 → 1024 に増えた。速さ(`Int32` / `Int`、ワークグループは既定):

| case | Metal | CUDA |
|---|---:|---:|
| D2Q9 1024² BGK・TRT TwoGrid | −2%〜+0.4% | −1.5%〜−0.6% |
| D2Q9 1024² BGK・TRT EsotericPull | −2%〜+0.8% | +4%〜+6% |
| D3Q19 128³ BGK・TRT TwoGrid(branch) | −1%〜−0.2% | −3% |
| D3Q19 128³ BGK・TRT EsotericPull | −0.5%〜+0.3% | −1.7%〜−0.8% |
| D3Q27 128³ BGK(branch) | −11%〜0% | −0.3% |
| D3Q27 128³ Cumulant(branch) | +12%〜+16% | +0.1% |

Metal の D3Q19・D3Q27 は同じ `Simulation` で交互に測った値(D3Q27 BGK は測るたびに違った)。
設定ごとに `Simulation` を作り直した Metal の JSON では、確保ごとの揺れ(下の 3 節)が乗り、
D3Q27 BGK が −20%、Cumulant が +2% だった。
一様に速くはならず、CUDA ではむしろ遅い。CUDA の D2Q9 EsotericPull の +4〜6% はキャッシュに収まる
大きさのときだけ。要素数が `typemax(Int32)` 以上の配列(D3Q19 で 484³ 以上)では使えない制限も付く。

**ワークグループの大きさ**: KA の既定は、Metal ではカーネルが許す最大(D2Q9 で 1024、D3Q19 で
512〜704)を x 方向から埋める。固定の (32, 4)、(128, 1)、(256, 1)(3 次元は末尾に 1)は既定に比べて:

| case | Metal | CUDA |
|---|---:|---:|
| D2Q9 1024² TwoGrid | −6%〜−5% | −3%〜−1% |
| D2Q9 1024² EsotericPull | −6%〜−4% | −1%〜+2.5% |
| D3Q19 128³ TwoGrid(branch) | −0.7%〜−0.1% | −2%〜−0.1% |
| D3Q19 128³ EsotericPull | +0.5%〜+1.1% | −3%〜−0.6% |

目立って速いのは CUDA の D2Q9 EsotericPull の (256, 1)(BGK +2.5%、TRT +1.7%)だけで、これもキャッシュに
収まる大きさ(Metal の D3Q19 EsotericPull の +0.5〜1.1% は計測の揺れと同じくらい)。既定(KA に任せる)の
ままにした。

**フラグを読まない版**: 周期境界の箱で branch の形と比べて、Metal で D2Q9 +2%、D3Q19 +0.5%、
D3Q27 −11%、CUDA で D2Q9 +4%、D3Q19 −1.7%、D3Q27 −0.3%。固体の無い計算にしか使えず、
速くなるのはキャッシュに収まる D2Q9 だけなので入れない。試作のカーネルは下の 4 節にある。

## 使い方

バックエンドは環境変数 `LBM_TUNE_BACKEND`(`Metal` か `CUDA`、既定は macOS で Metal、他で CUDA)で
選ぶ。環境には LatticeBoltzmann(この checkout)、GPU のパッケージ、KernelAbstractions が要る。
Mac では `scripts`、NVIDIA GPU の機械では `benchmark/README.md`(How to run on an NVIDIA GPU machine)の
`test/gpu` を使う。リポジトリの根から

    julia --project=scripts scripts/61_gpu_tuning.jl                              # Mac(Metal)
    LBM_TUNE_BACKEND=CUDA julia --project=test/gpu scripts/61_gpu_tuning.jl      # NVIDIA GPU

とすると、ビット一致の確認、2 つの形の MLUPS、確保し直したときの揺れ、フラグを読まない版、
生成コードを順に表にする。`LBM_TUNE_NO_AUTORUN=1` で関数の定義だけを読み込む。

2 つの形は内部の関数 `LatticeBoltzmann._step_gather!(sim, Val(branch), n)` で選んで起動する
(`step!` は `Val(branch)` をバックエンドの型から決めて、これを呼ぶ)。

````julia
using LatticeBoltzmann, KernelAbstractions
using Printf
const LBM = LatticeBoltzmann

const BACKEND_NAME = get(ENV, "LBM_TUNE_BACKEND", Sys.isapple() ? "Metal" : "CUDA")
BACKEND_NAME in ("Metal", "CUDA") || error("LBM_TUNE_BACKEND must be Metal or CUDA, got $(repr(BACKEND_NAME))")
@eval using $(Symbol(BACKEND_NAME))
const GPUPKG = getfield(@__MODULE__, Symbol(BACKEND_NAME))
const GPU = getfield(@__MODULE__, Symbol(BACKEND_NAME, "Backend"))()   # as test/gpu/runtests.jl
const RUN = get(ENV, "LBM_TUNE_NO_AUTORUN", "0") != "1"
````

````
true
````

計測の部品は `benchmark/mlups.jl` から使う(`benchmark_simulation`、`sample_stats`、`copy_bandwidth`)。

````julia
MLUPS_NO_AUTORUN = true
include(joinpath(@__DIR__, "..", "benchmark", "mlups.jl"))
````

`n` ステップを select(`false`)か branch(`true`)の形で進める

````julia
steps!(sim, branch::Bool, n) = LBM._step_gather!(sim, Val(branch), n)

if RUN
    bw = copy_bandwidth(GPU)
    @printf("%s copy bandwidth (GB/s, best): kernel %.1f, copyto! %.1f\n", BACKEND_NAME, bw.kernel.best,
            bw.copyto.best)
end
````

````
Metal copy bandwidth (GB/s, best): kernel 88.5, copyto! 89.3

````

## 1. ビット一致

2 つの形と `step!` で、分布・密度・速度がビット単位で一致することを確かめる(`isequal` は `==` と
違って +0.0 と -0.0 を区別する)。静止壁・動く壁・開境界・補間バウンスバック・開口部、TwoGrid と
EsotericPull、BGK・TRT・Cumulant。形が効くのは TwoGrid の静止壁と動く壁だけで、他は同じ計算に
なる(EsotericPull の静止壁はもともと 1 か所しか読まない)。

````julia
function bit_channel(lat, op, streaming, backend; moving = false)
    D = spacedim(lat)
    dims = ntuple(d -> d == D ? 18 : (d == 1 ? 20 : 12), D)
    lid(I...) = I[D] == dims[D] ? ntuple(d -> d == 1 ? 0.05 : 0.0, D) : nothing
    return Simulation(lat, dims; T = Float32, backend, collision = op, streaming,
                      force = ntuple(d -> d == 1 ? 1e-5 : 0, D), solid = (I...) -> I[D] == 1 || I[D] == dims[D],
                      wall_velocity = moving ? lid : nothing,
                      velocity = (I...) -> ntuple(d -> d == 1 ? 0.01 * sinpi(2 * I[D] / dims[D]) : 0.0, D))
end

function bit_open(lat, op, backend; shape = true, openings = nothing)
    D = spacedim(lat)
    nx, n = 32, 14
    dims = ntuple(d -> d == 1 ? nx : d == D ? n : 8, D)
    wall(I...) = I[D] == 1 || I[D] == n
    y(I) = (I[D] - 1.5) / (n - 2)
    inflow(I...) = ntuple(d -> d == 1 ? 0.08 * y(I) * (1 - y(I)) : 0.0, D)
    return Simulation(lat, dims; T = Float32, backend, collision = op, solid = wall,
                      shape = shape ? Sphere(ntuple(d -> d == 1 ? 9.3 : d == D ? n / 2 + 0.2 : 4.2, D), 2.6) : nothing,
                      velocity_bc = (I...) -> I[1] == 1 && !wall(I...) ? inflow(I...) : nothing,
                      density_bc = (I...) -> I[1] == nx && !wall(I...) ? 1.0 : nothing, openings)
end

bit_cases() = [
    "D2Q9 BGK TwoGrid" => b -> bit_channel(D2Q9(), BGK(ν = 0.05), TwoGrid(), b),
    "D2Q9 TRT EsotericPull" => b -> bit_channel(D2Q9(), TRT(ν = 0.05), EsotericPull(), b),
    "D3Q19 BGK TwoGrid" => b -> bit_channel(D3Q19(), BGK(ν = 0.05), TwoGrid(), b),
    "D3Q19 TRT TwoGrid" => b -> bit_channel(D3Q19(), TRT(ν = 0.05), TwoGrid(), b),
    "D3Q19 BGK EsotericPull" => b -> bit_channel(D3Q19(), BGK(ν = 0.05), EsotericPull(), b),
    "D3Q27 BGK TwoGrid" => b -> bit_channel(D3Q27(), BGK(ν = 0.05), TwoGrid(), b),
    "D3Q27 Cumulant TwoGrid" => b -> bit_channel(D3Q27(), Cumulant(ν = 0.05), TwoGrid(), b),
    "D2Q9 TRT TwoGrid moving wall" => b -> bit_channel(D2Q9(), TRT(ν = 0.05), TwoGrid(), b; moving = true),
    "D3Q19 BGK TwoGrid moving wall" => b -> bit_channel(D3Q19(), BGK(ν = 0.05), TwoGrid(), b; moving = true),
    "D3Q19 BGK EsotericPull moving wall" => b -> bit_channel(D3Q19(), BGK(ν = 0.05), EsotericPull(), b; moving = true),
    "D2Q9 TRT open" => b -> bit_open(D2Q9(), TRT(ν = 0.05), b; shape = false),
    "D3Q19 TRT open + interpolated" => b -> bit_open(D3Q19(), TRT(ν = 0.05), b),
    "D2Q9 TRT open + openings" => b -> bit_open(D2Q9(), TRT(ν = 0.05), b;
                                                openings = ((x -> x[1] < 9.3) => VelocityOpening((-0.01, 0.0)),)),
]

state(sim) = (Array(sim.f), density(sim), velocity(sim))

function bit_report(io = stdout; steps = 40)
    println(io, "## ビット一致(select の形との `isequal`、$(steps) ステップ)\n")
    println(io, "| case | backend | branch | step! |")
    println(io, "|---|---|---|---|")
    allok = true
    for (name, make) in bit_cases(), (bname, backend) in (("CPU", CPU()), (BACKEND_NAME, GPU))
        ref = state(steps!(make(backend), false, steps))
        marks = map((s -> steps!(s, true, steps), s -> step!(s, steps))) do run!
            ok = isequal(state(run!(make(backend))), ref)
            allok &= ok
            ok ? "yes" : "**NO**"
        end
        println(io, "| $name | $bname | ", join(marks, " | "), " |")
    end
    println(io, "\nall equal: ", allok)
    allok || error("the two forms gave different results")
    return nothing
end

RUN && bit_report();
````

````
## ビット一致(select の形との `isequal`、40 ステップ)

| case | backend | branch | step! |
|---|---|---|---|
| D2Q9 BGK TwoGrid | CPU | yes | yes |
| D2Q9 BGK TwoGrid | Metal | yes | yes |
| D2Q9 TRT EsotericPull | CPU | yes | yes |
| D2Q9 TRT EsotericPull | Metal | yes | yes |
| D3Q19 BGK TwoGrid | CPU | yes | yes |
| D3Q19 BGK TwoGrid | Metal | yes | yes |
| D3Q19 TRT TwoGrid | CPU | yes | yes |
| D3Q19 TRT TwoGrid | Metal | yes | yes |
| D3Q19 BGK EsotericPull | CPU | yes | yes |
| D3Q19 BGK EsotericPull | Metal | yes | yes |
| D3Q27 BGK TwoGrid | CPU | yes | yes |
| D3Q27 BGK TwoGrid | Metal | yes | yes |
| D3Q27 Cumulant TwoGrid | CPU | yes | yes |
| D3Q27 Cumulant TwoGrid | Metal | yes | yes |
| D2Q9 TRT TwoGrid moving wall | CPU | yes | yes |
| D2Q9 TRT TwoGrid moving wall | Metal | yes | yes |
| D3Q19 BGK TwoGrid moving wall | CPU | yes | yes |
| D3Q19 BGK TwoGrid moving wall | Metal | yes | yes |
| D3Q19 BGK EsotericPull moving wall | CPU | yes | yes |
| D3Q19 BGK EsotericPull moving wall | Metal | yes | yes |
| D2Q9 TRT open | CPU | yes | yes |
| D2Q9 TRT open | Metal | yes | yes |
| D3Q19 TRT open + interpolated | CPU | yes | yes |
| D3Q19 TRT open + interpolated | Metal | yes | yes |
| D2Q9 TRT open + openings | CPU | yes | yes |
| D2Q9 TRT open + openings | Metal | yes | yes |

all equal: true

````

## 2. 同じ `Simulation` で 2 つの形を交互に測る

#111 の条件(`benchmark/PROTOCOL.md`)の周期境界の箱、TwoGrid。M2 では他のアプリ(ブラウザ、画面の
描画)も GPU を使い、`Simulation` を作り直すと速さが 1〜2 割揺れることがあるので、1 つの `Simulation`
の上で 2 つの形を、周回ごとに順番を入れ替えながら交互に測る。1 回の計測の長さは約 0.25 秒にする。

予備の計測: 20 ステップを測り(2 回目)、`target` 秒になるステップ数を返す

````julia
function probe_steps(sim; target = 0.25)
    step!(sim, 20)
    t = @elapsed step!(sim, 20)
    return clamp(round(Int, target / (t / 20)), 20, 20_000)
end

function gather_report(io = stdout; rounds = 4, reps = 3)
    println(io, "## select と branch($(BACKEND_NAME)、TwoGrid、MLUPS の中央値(最小–最大))\n")
    println(io, "| case | select | branch | branch / select |")
    println(io, "|---|---:|---:|---:|")
    for (lat, dims, op) in ((D2Q9(), (1024, 1024), BGK(ν = 0.05)), (D3Q19(), (128, 128, 128), BGK(ν = 0.05)),
                            (D3Q19(), (128, 128, 128), TRT(ν = 0.05)), (D3Q27(), (128, 128, 128), BGK(ν = 0.05)),
                            (D3Q27(), (128, 128, 128), Cumulant(ν = 0.05)))
        sim = benchmark_simulation(lat, dims; collision = op, T = Float32, backend = GPU)
        steps = probe_steps(sim)
        foreach(b -> steps!(sim, b, 10), (false, true))
        r = Dict(b => Float64[] for b in (false, true))
        for k in 1:rounds, b in (isodd(k) ? (false, true) : (true, false)), _ in 1:reps
            push!(r[b], prod(dims) * steps / @elapsed(steps!(sim, b, steps)) / 1e6)
        end
        med(x) = (y = sort(x); n = length(y); isodd(n) ? y[(n + 1) ÷ 2] : (y[n ÷ 2] + y[n ÷ 2 + 1]) / 2)
        cell(x) = @sprintf("%.1f (%.1f–%.1f)", med(x), minimum(x), maximum(x))
        @printf(io, "| %s %s %s | %s | %s | %.3f |\n", nameof(typeof(lat)), join(dims, "x"), nameof(typeof(op)),
                cell(r[false]), cell(r[true]), med(r[true]) / med(r[false]))
        sim = nothing
        GC.gc()
    end
end

RUN && gather_report();
````

````
## select と branch(Metal、TwoGrid、MLUPS の中央値(最小–最大))

| case | select | branch | branch / select |
|---|---:|---:|---:|
| D2Q9 1024x1024 BGK | 1187.1 (1180.3–1195.9) | 1195.3 (1186.8–1198.0) | 1.007 |
| D3Q19 128x128x128 BGK | 553.9 (516.1–558.2) | 571.9 (529.3–574.4) | 1.033 |
| D3Q19 128x128x128 TRT | 534.6 (511.2–549.5) | 571.6 (568.6–574.8) | 1.069 |
| D3Q27 128x128x128 BGK | 227.1 (207.6–241.7) | 390.0 (386.7–395.0) | 1.717 |
| D3Q27 128x128x128 Cumulant | 275.1 (256.8–276.1) | 308.2 (306.6–308.8) | 1.121 |

````

## 3. 配列を確保し直したときの揺れ(寸法が 2 の冪)

Metal の D3Q27 BGK の select は、計測の回ごとに値が大きく違った(約 260 と約 376)。同じ形のまま
`Simulation` を作り直して測ると、128³ では確保のたびに 2 つの値のどちらかになり、120³ では揺れない。
GPU の配列には CPU のような余白(`_storage_padding`)を付けていないので、方向ごとの面(128³ × 4 B =
8 MiB 間隔)がキャッシュの同じ場所に重なるかどうかが、確保された場所で変わるのかもしれない
(確かめていない)。select は読み込みの流れの数が 2 倍なので影響を受けやすい。CUDA(RTX 4090)では
揺れなかった(select 3438〜3440、branch 3442〜3445 MLUPS)。

````julia
function realloc_report(io = stdout; allocations = 5)
    println(io, "## 確保し直したときの揺れ($(BACKEND_NAME)、D3Q27 BGK、TwoGrid、確保ごとの MLUPS)\n")
    println(io, "| dims | form | MLUPS per allocation |")
    println(io, "|---|---|---|")
    for dims in ((128, 128, 128), (120, 120, 120)), b in (false, true)
        r = map(1:allocations) do _
            sim = benchmark_simulation(D3Q27(), dims; collision = BGK(ν = 0.05), T = Float32, backend = GPU)
            steps = probe_steps(sim)
            steps!(sim, b, 10)
            x = sort([prod(dims) * steps / @elapsed(steps!(sim, b, steps)) / 1e6 for _ in 1:3])[2]
            sim = nothing
            GC.gc()
            x
        end
        println(io, "| ", join(dims, "x"), " | ", b ? "branch" : "select", " | ",
                join((@sprintf("%.0f", x) for x in r), " "), " |")
    end
end

RUN && realloc_report();
````

````
## 確保し直したときの揺れ(Metal、D3Q27 BGK、TwoGrid、確保ごとの MLUPS)

| dims | form | MLUPS per allocation |
|---|---|---|
| 128x128x128 | select | 214 194 197 200 198 |
| 128x128x128 | branch | 369 383 373 373 399 |
| 120x120x120 | select | 379 380 381 381 378 |
| 120x120x120 | branch | 401 400 398 400 396 |

````

## 4. フラグを一切読まない版(試作、ライブラリには入れない)

全節点が流体だと分かっていれば、`pull` はフラグも自分の逆向きの値も読まずに済む。その上限を、
ライブラリの関数を組み合わせたカーネルで測り、2 つの形と比べる。周期境界の箱だけ。

````julia
@inline function pull_all_fluid(f, lat::LBM.AbstractLattice{D,Q}, I, sz) where {D,Q}
    c = LBM.velocities(lat)
    return ntuple(Val(Q)) do q
        @inline
        @inbounds f[LBM.upstream(I, c[q], sz), q]
    end
end

@inline function step_all_fluid!(fnew, f, flags, lat::LBM.AbstractLattice{D,Q}, op, F, I) where {D,Q}
    fl = pull_all_fluid(f, lat, I, size(flags))
    FI = LBM.node_force(F, I)
    δρ, v = LBM.moments(fl, lat, FI)
    LBM.store!(fnew, I, LBM.collide(LBM.local_collision(op, I), fl, δρ, v, lat, FI))
    return nothing
end

@kernel inbounds = true function all_fluid_kernel!(fnew, @Const(f), @Const(flags), lat, op, F)
    I = @index(Global, Cartesian)
    step_all_fluid!(fnew, f, flags, lat, op, F, I)
end

function steps_all_fluid!(sim, n)
    kernel! = all_fluid_kernel!(sim.backend)
    for _ in 1:n
        kernel!(sim.ftmp, sim.f, sim.flags, sim.lattice, sim.collision, sim.force; ndrange = size(sim.flags))
        sim.f, sim.ftmp = sim.ftmp, sim.f
    end
    KernelAbstractions.synchronize(sim.backend)
    return sim
end

function all_fluid_report(io = stdout; rounds = 3, samples = 5)
    println(io, "## フラグを読まない版($(BACKEND_NAME)、周期境界、TwoGrid、MLUPS の中央値)\n")
    println(io, "| case | select | branch | no flags | no flags / branch |")
    println(io, "|---|---:|---:|---:|---:|")
    for (lat, dims) in ((D2Q9(), (1024, 1024)), (D3Q19(), (128, 128, 128)), (D3Q27(), (128, 128, 128)))
        sim = benchmark_simulation(lat, dims; collision = BGK(ν = 0.05), T = Float32, backend = GPU)
        steps = probe_steps(sim)
        runs = (() -> steps!(sim, false, steps), () -> steps!(sim, true, steps), () -> steps_all_fluid!(sim, steps))
        foreach(r -> r(), runs)                    # compile and warm up
        times = [Float64[] for _ in runs]
        for _ in 1:rounds, (k, r) in enumerate(runs), _ in 1:samples
            push!(times[k], @elapsed r())
        end
        m = [sample_stats(t, prod(dims) * steps).median for t in times]
        @printf(io, "| %s %s BGK | %.1f | %.1f | %.1f | %.3f |\n", nameof(typeof(lat)), join(dims, "x"), m..., m[3] / m[2])
        sim = nothing
        GC.gc()
    end
end

RUN && all_fluid_report();
````

````
## フラグを読まない版(Metal、周期境界、TwoGrid、MLUPS の中央値)

| case | select | branch | no flags | no flags / branch |
|---|---:|---:|---:|---:|
| D2Q9 1024x1024 BGK | 1191.0 | 1193.5 | 1215.3 | 1.018 |
| D3Q19 128x128x128 BGK | 554.5 | 572.1 | 574.2 | 1.004 |
| D3Q27 128x128x128 BGK | 265.2 | 399.0 | 353.9 | 0.887 |

````

## 5. 生成コード

静止壁の流れのカーネル(TwoGrid)の LLVM IR で、読み込みと書き込みの数を 2 つの形で数える。
`@device_code_llvm` は Metal と CUDA の両方にある(CUDA では PTX の前の段階)。マクロは実行時に
組み立てる(CUDA.jl の版によって名前の置き場所が違っても、読み込みは止めない)。失敗しても
(Mac で試せない CUDA の経路)警告だけにする。

````julia
function count_memory_ops(ir::AbstractString)
    c(pat) = count(_ -> true, eachmatch(pat, ir))
    return (; loads = c(r"= load "), stores = c(r"store "))
end

function kernel_ir(sim, branch::Bool)
    return sprint() do io
        ex = Expr(:macrocall, GlobalRef(GPUPKG, Symbol("@device_code_llvm")), LineNumberNode(@__LINE__),
                  :(io = $io), :(steps!($sim, $branch, 1)))
        Core.eval(@__MODULE__, ex)
    end
end

function code_report(io = stdout)
    println(io, "## 生成コード($(BACKEND_NAME)、TwoGrid、静止壁の流れのカーネル)\n")
    println(io, "| case | form | loads | stores |")
    println(io, "|---|---|---:|---:|")
    for (lat, op) in ((D2Q9(), BGK(ν = 0.05)), (D3Q19(), BGK(ν = 0.05)), (D3Q27(), Cumulant(ν = 0.05)))
        sim = Simulation(lat, ntuple(_ -> 16, spacedim(lat)); collision = op, T = Float32, backend = GPU)
        for b in (false, true)
            n = count_memory_ops(kernel_ir(sim, b))
            @printf(io, "| %s %s | %s | %d | %d |\n", nameof(typeof(lat)), nameof(typeof(op)), b ? "branch" : "select",
                    n.loads, n.stores)
        end
    end
end

if RUN
    try
        code_report()
    catch err
        @warn "the generated-code report failed" exception = (err, catch_backtrace())
    end
end
````

````
## 生成コード(Metal、TwoGrid、静止壁の流れのカーネル)

| case | form | loads | stores |
|---|---|---:|---:|
| D2Q9 BGK | select | 46 | 9 |
| D2Q9 BGK | branch | 37 | 9 |
| D3Q19 BGK | select | 83 | 19 |
| D3Q19 BGK | branch | 64 | 19 |
| D3Q27 Cumulant | select | 109 | 27 |
| D3Q27 Cumulant | branch | 82 | 27 |

````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

