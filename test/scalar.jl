# スカラーの移流拡散(ScalarField)。解析解との比較。探索と表は scripts/12_advection_diffusion.jl。

using LatticeBoltzmann
using LatticeBoltzmann: scalar_equilibrium, scalar_collide, inv_cs2, SVector
using Test

const SCALAR_LATTICES = (D2Q5(), D3Q7())

# 最初の軸方向の波数 k の Fourier 係数。
sc_fourier(φ, k) = sum(φ[I] * cis(-k * (I[1] - 1)) for I in CartesianIndices(φ)) / length(φ)

# 正弦波 1 + 0.1 sin(kx) の減衰から求めた実効的な拡散係数。時間は N² に比例させる。
function sc_sine_decay(lattice, N; κ, Λ, u = 0.0, T = Float64)
    D = spacedim(lattice)
    k = 2π / N
    field = ScalarField(lattice, (N, ntuple(_ -> 4, D - 1)...); κ, Λ, T,
                        velocity = (u, ntuple(_ -> 0.0, D - 1)...),
                        initial = (I...) -> 1 + 0.1 * sin(k * (I[1] - 1)))
    a0 = sc_fourier(scalar(field), k)
    nsteps = round(Int, 0.05 * N^2 / κ)
    step!(field, nsteps)
    a1 = sc_fourier(scalar(field), k)
    ## 位相は何周もするので、速度 u で動いた場合の位相からのずれを速度の誤差に直す
    return -log(abs(a1) / abs(a0)) / (k^2 * nsteps), -angle(a1 / a0 * cis(k * u * nsteps)) / (k * nsteps)
end

# 周期領域の Gauss 分布(像の和)。
sc_gauss(x, x0, σ2, L) = sum(exp(-(x - x0 + m * L)^2 / (2σ2)) for m in -3:3)

# 拡散係数 κ は軸ごとに与えられる(数なら全軸で同じ)。
function sc_gauss_solution(dims, x0, σ0, u, κ, t)
    σ2 = ntuple(d -> σ0^2 + 2 * (κ isa Number ? κ : κ[d]) * t, length(dims))
    return [prod(sqrt(σ0^2 / σ2[d]) * sc_gauss(I[d], x0[d] + u[d] * t, σ2[d], dims[d]) for d in eachindex(dims))
            for I in CartesianIndices(dims)]
end

# 一様流中の Gauss 分布を進めて、解析解との相対L2誤差と場を返す。
function sc_gauss_run(lattice, N; κ, Λ = nothing, u, σ0, nsteps, T = Float64)
    D = spacedim(lattice)
    dims = ntuple(_ -> N, D)
    x0 = ntuple(_ -> (N + 1) / 2, D)
    field = ScalarField(lattice, dims; κ, Λ, T, velocity = u,
                        initial = (I...) -> prod(sc_gauss(I[d], x0[d], σ0^2, N) for d in 1:D))
    step!(field, nsteps)
    φ = scalar(field)
    exact = sc_gauss_solution(dims, x0, σ0, u, κ, nsteps)
    return sc_l2(φ, exact), φ, exact
end

sc_l2(φ, exact) = sqrt(sum(abs2, φ .- exact) / sum(abs2, exact))

# 軸 d 方向の重心と分散。周期の折り返しは考えないので、同じ式で求めた解析解の値と比べる。
function sc_moments(φ, d)
    m = sum(φ)
    mean = sum(φ[I] * I[d] for I in CartesianIndices(φ)) / m
    return mean, sum(φ[I] * (I[d] - mean)^2 for I in CartesianIndices(φ)) / m
end

@testset "スカラーの移流拡散" begin
    @testset "格子 $(nameof(typeof(lat)))" for lat in SCALAR_LATTICES
        D, Q = spacedim(lat), nq(lat)
        c, w = velocities(lat), weights(lat, Float64)
        @test Q == 2D + 1
        @test length(c) == length(w) == Q
        @test sum(w) ≈ 1
        @test all(iszero, c[1])
        @test all(c[opposite(q)] == -c[q] for q in 1:Q)
        @test allunique(c)
        @test all(w[q] == w[opposite(q)] for q in 1:Q)
        @test all(abs(sum(w[q] * c[q][a] for q in 1:Q)) < 1e-15 for a in 1:D)
        ## 2次のモーメントは等方的で、音速の2乗は D2Q5 で 1/3、D3Q7 で 1/4
        cs2 = lat isa D3Q7 ? 1 / 4 : 1 / 3
        @test inv_cs2(lat, Float64) ≈ 1 / cs2
        @test all(sum(w[q] * c[q][a] * c[q][b] for q in 1:Q) ≈ (a == b) * cs2 for a in 1:D, b in 1:D)
        @test weights(lat, Float32) isa NTuple{Q,Float32}
        @test inv_cs2(lat, Float32) isa Float32
    end

    @testset "流体用の格子の音速は変わらない" begin
        @test all(inv_cs2(lat, Float64) == 3 for lat in (D2Q5(), D2Q9(), D3Q19(), D3Q27()))
    end

    @testset "平衡分布と衝突 $(nameof(typeof(lat))) $T" for lat in (SCALAR_LATTICES..., D2Q9()),
        T in (Float32, Float64)

        D, Q = spacedim(lat), nq(lat)
        c = velocities(lat)
        φ, φ₀ = T(1.3), T(1)
        u = SVector{D,T}(ntuple(d -> T(0.03) * d, D))
        geq = scalar_equilibrium(φ - φ₀, φ, u, lat)
        @test geq isa NTuple{Q,T}
        ## 0次のモーメントは φ - φ₀、1次のモーメントは流束 φu
        @test sum(geq) ≈ φ - φ₀
        @test sum(geq[q] * c[q] for q in 1:Q) ≈ φ * u
        ## 平衡分布は衝突の不動点
        for (ωs, ωa) in ((T(1.3), T(1.3)), (T(0.7), T(1.6)))
            out = scalar_collide(geq, φ - φ₀, φ, u, lat, ωs, ωa)
            @test out isa NTuple{Q,T}
            @test all(isapprox.(out, geq; atol = 10 * eps(T)))
        end
        ## 衝突は φ を変えない。ωs == ωa はBGKに一致する
        gl = ntuple(q -> geq[q] + T(0.01) * sin(T(q)), Val(Q))
        δφ = sum(gl)
        g2 = scalar_equilibrium(δφ, φ₀ + δφ, u, lat)
        ω = T(1.4)
        out = scalar_collide(gl, δφ, φ₀ + δφ, u, lat, ω, ω)
        @test all(isapprox.(out, gl .- ω .* (gl .- g2); atol = 10 * eps(T)))
        @test sum(scalar_collide(gl, δφ, φ₀ + δφ, u, lat, T(0.7), T(1.6))) ≈ δφ
    end

    @testset "総量の保存 $(nameof(typeof(lat))) $T Λ = $Λ" for lat in SCALAR_LATTICES,
        T in (Float32, Float64), Λ in (nothing, 1 / 4)

        ## 障害物と壁のある領域に、発散のある速度場を与える
        D = spacedim(lat)
        dims = ntuple(_ -> 16, D)
        solid = (I...) -> sum(abs2, I .- 8.5) < 3.2^2 || I[end] == 1
        velocity = (I...) -> ntuple(d -> 0.05 * sin(2π * I[mod1(d + 1, D)] / 16) + 0.03 * sin(2π * I[d] / 16), D)
        field = ScalarField(lat, dims; κ = 0.08, Λ, T, solid, reference = 1, velocity,
                            initial = (I...) -> 1 + 0.5 * sin(2π * I[1] / 16))
        fluid = .!issolid(field)
        @test issolid(field) == [solid(Tuple(I)...) for I in CartesianIndices(dims)]
        φ0 = scalar(field)
        total0 = sum(Float64, φ0[fluid])
        step!(field, 300)
        φ = scalar(field)
        @test φ isa Array{T,D}
        @test all(isfinite, φ)
        @test abs(sum(Float64, φ[fluid]) / total0 - 1) < (T == Float64 ? 1e-13 : 1e-6)
        ## 場は実際に変化している。固体節点には基準値が入る
        @test maximum(abs, φ[fluid] .- φ0[fluid]) > 0.1
        @test all(==(1), φ[.!fluid])

        ## 一様な場から始めると、速度の発散だけで濃淡ができる(保存形の移流 ∇·(φu))。総量は変わらない
        uniform = ScalarField(lat, dims; κ = 0.08, Λ, T, solid, velocity, initial = 1)
        step!(uniform, 30)
        φ = scalar(uniform)
        @test maximum(abs, φ[fluid] .- 1) > 0.05
        ## 基準値を使わない単精度では、和の丸め誤差がその分大きい
        @test abs(sum(Float64, φ[fluid]) / sum(fluid) - 1) < (T == Float64 ? 1e-13 : 1e-5)
    end

    @testset "周期領域の保存と一様な場 $(nameof(typeof(lat)))" for lat in SCALAR_LATTICES
        D = spacedim(lat)
        ## 一様な場は一様流の中で変わらない
        field = ScalarField(lat, ntuple(_ -> 8, D); κ = 0.1, T = Float64, initial = 0.7,
                            velocity = ntuple(d -> 0.05 / d, D))
        step!(field, 50)
        @test all(x -> abs(x - 0.7) < 1e-14, scalar(field))
    end

    @testset "純拡散: 正弦波の減衰 $(nameof(typeof(lat))) Λ = $Λ" for lat in SCALAR_LATTICES,
        Λ in (nothing, 1 / 4, 3 / 16)

        κ = 0.1
        κ16, κ32 = first(sc_sine_decay(lat, 16; κ, Λ)), first(sc_sine_decay(lat, 32; κ, Λ))
        ## 減衰率は κ k² に合い、格子を2倍にすると誤差は1/4になる
        @test abs(κ32 / κ - 1) < 4e-3
        @test 1.9 < log2(abs(κ16 - κ) / abs(κ32 - κ)) < 2.1
    end

    @testset "純拡散: 小さい κ と大きい κ $(nameof(typeof(lat)))" for lat in SCALAR_LATTICES
        for κ in (0.01, 0.3)
            @test abs(first(sc_sine_decay(lat, 32; κ, Λ = nothing)) / κ - 1) < 4e-2
            @test abs(first(sc_sine_decay(lat, 32; κ, Λ = 3 / 16)) / κ - 1) < 2e-2
        end
    end

    @testset "純拡散: Gauss 分布の広がり $(nameof(typeof(lat)))" for lat in SCALAR_LATTICES
        D = spacedim(lat)
        N, κ, σ0, nsteps = D == 2 ? (64, 0.1, 3.0, 200) : (48, 0.05, 2.5, 80)
        err, φ, exact = sc_gauss_run(lat, N; κ, u = ntuple(_ -> 0.0, D), σ0, nsteps)
        @test err < 1e-2
        for d in 1:D
            mean, var = sc_moments(φ, d)
            mean_exact, var_exact = sc_moments(exact, d)
            @test abs(mean - (N + 1) / 2) < 1e-10
            @test var_exact ≈ σ0^2 + 2κ * nsteps rtol = 1e-4
            ## 分散は σ₀² + 2κt。初期の分布に非平衡部分を入れているので最初のステップから合う
            @test abs(var / var_exact - 1) < 1e-4
        end
        ## 軸の入れ替えに対して対称
        @test φ ≈ permutedims(φ, D:-1:1)
    end

    @testset "初期の非平衡部分" begin
        ## 平衡分布だけで始めると、分散が 2τ(1-τ)c_s² だけずれる
        κ, σ0, nsteps = 0.1, 3.0, 100
        τ = 3κ + 0.5
        field = ScalarField(D2Q5(), (64, 64); κ, T = Float64, nonequilibrium = false,
                            initial = (i, j) -> sc_gauss(i, 32.5, σ0^2, 64) * sc_gauss(j, 32.5, σ0^2, 64))
        var = sc_moments(scalar(step!(field, nsteps)), 1)[2]
        @test var - (σ0^2 + 2κ * nsteps) ≈ 2τ * (1 - τ) / 3 rtol = 1e-3
    end

    @testset "分散は最初のステップから 2κ ずつ増える $(nameof(typeof(lat))) Λ = $Λ" for
        lat in SCALAR_LATTICES, Λ in (nothing, 1 / 4)

        ## 初期の分布に入れた非平衡部分の符号と係数を確かめる
        D = spacedim(lat)
        N, κ, σ0 = 48, 0.07, 3.0
        field = ScalarField(lat, ntuple(_ -> N, D); κ, Λ, T = Float64,
                            initial = (I...) -> prod(sc_gauss(I[d], (N + 1) / 2, σ0^2, N) for d in 1:D))
        vars = [sc_moments(scalar(step!(field, n)), 1)[2] for n in (0, 1, 1, 1)]
        @test all(isapprox.(diff(vars), 2κ; rtol = 1e-4))
    end

    @testset "一様流中の Gauss 分布 $(nameof(typeof(lat))) Λ = $Λ" for lat in SCALAR_LATTICES,
        Λ in (nothing, 1 / 4)

        D = spacedim(lat)
        N, σ0, nsteps = D == 2 ? (96, 4.0, 200) : (48, 2.5, 80)
        κ = 0.05
        u = ntuple(d -> (0.08, 0.04, -0.06)[d], D)
        err, φ, exact = sc_gauss_run(lat, N; κ, Λ, u, σ0, nsteps)
        @test err < (Λ === nothing ? 1.5e-2 : 4e-2)
        ## 塊は速度 u で動く
        for d in 1:D
            mean, var = sc_moments(φ, d)
            mean_exact, var_exact = sc_moments(exact, d)
            @test abs(mean_exact - ((N + 1) / 2 + u[d] * nsteps)) < 1e-4
            @test abs(mean - mean_exact) < 1e-3
            @test abs(var / var_exact - 1) < 2e-2
        end
        ## 線形の平衡分布では、軸 d 方向の拡散係数が κ (1 - u_d²/c_s²) になる。
        ## これを入れた解析解とは、さらによく合う
        κd = ntuple(d -> κ * (1 - u[d]^2 * inv_cs2(lat, Float64)), D)
        corrected = sc_gauss_solution(size(φ), ntuple(_ -> (N + 1) / 2, D), σ0, u, κd, nsteps)
        @test sc_l2(φ, corrected) < err
        for d in 1:D
            @test abs(sc_moments(φ, d)[2] / sc_moments(corrected, d)[2] - 1) < 5e-4
        end
        ## 総量
        @test sum(φ) ≈ sum(exact) rtol = 1e-10
    end

    @testset "一様流中の Gauss 分布: 2次収束" begin
        ## 拡散スケーリング: σ₀ ∝ N、u ∝ 1/N、t ∝ N²
        errs = map((1, 2)) do s
            first(sc_gauss_run(D2Q5(), 64s; κ = 0.05, u = (0.08 / s, 0.04 / s), σ0 = 4.0s, nsteps = 200 * s^2))
        end
        @test errs[1] < 6e-3
        @test 1.9 < log2(errs[1] / errs[2]) < 2.1
    end

    @testset "一様流中の正弦波: 位相速度と拡散係数の誤差" begin
        κ, u = 0.1, 0.1
        κeff, dspeed = sc_sine_decay(D2Q5(), 64; κ, Λ = nothing, u)
        @test abs(dspeed / u) < 2e-3
        ## 線形の平衡分布では κ_eff = κ (1 - u²/c_s²)
        @test abs(κeff / (κ * (1 - 3u^2)) - 1) < 2e-3
    end

    @testset "流束ゼロの壁の間の拡散 $(nameof(typeof(lat))) Λ = $Λ" for lat in SCALAR_LATTICES,
        Λ in (nothing, 1 / 4)

        ## 壁は固体節点と流体節点の中間。cos(π y / H) が exp(-κ (π/H)² t) で減衰する
        D = spacedim(lat)
        H, κ = 16, 0.1
        n = H + 2
        k = π / H
        wall = (I...) -> I[end] == 1 || I[end] == n
        field = ScalarField(lat, (ntuple(_ -> 4, D - 1)..., n); κ, Λ, T = Float64, solid = wall,
                            initial = (I...) -> 1 + 0.1 * cos(k * (I[end] - 1.5)))
        amplitude(φ) = sum((φ[I] - 1) * cos(k * (I[D] - 1.5)) for I in CartesianIndices(φ) if 1 < I[D] < n)
        a0 = amplitude(scalar(field))
        nsteps = round(Int, 0.05 * (2H)^2 / κ)
        step!(field, nsteps)
        φ = scalar(field)
        @test abs(-log(amplitude(φ) / a0) / (k^2 * nsteps) / κ - 1) < 4e-3
        ## 形は余弦のまま
        profile = [φ[ntuple(_ -> 1, D - 1)..., j] - 1 for j in 2:n-1]
        shape = [cos(k * (j - 1.5)) for j in 2:n-1]
        @test maximum(abs, profile ./ profile[1] .- shape ./ shape[1]) < 2e-3
    end

    @testset "流体との連成: Taylor 分散 Λ = $Λ" for Λ in (nothing, 1 / 4)
        ## 平行平板間の Poiseuille 流れ。断面平均の濃度は平均流速 U で流れ、
        ## K = κ (1 + Pe²/210)、Pe = UH/κ で広がる。正弦波の減衰率と位相速度で測る。
        H, L, κ, U, ν = 16, 512, 0.05, 0.05, 1 / 6
        n = H + 2
        wall = (i, j) -> j == 1 || j == n
        gforce = 12ν * U / H^2
        sim = Simulation(D2Q9(), (L, n); collision = TRT(ν = ν), T = Float64, force = (gforce, 0),
                         solid = wall,
                         velocity = (i, j) -> (gforce / (2ν) * (j - 1.5) * (H - (j - 1.5)), 0.0))
        k = 2π / L
        field = ScalarField(sim; κ, Λ, initial = (i, j) -> 1 + 0.1 * sin(k * (i - 1)))
        @test field.lattice === D2Q5()
        @test field.flags === sim.flags
        @test size(field) == size(sim) && eltype(field) == Float64
        fluid = .!issolid(sim)
        @test issolid(field) == issolid(sim)
        total0 = sum(scalar(field)[fluid])
        coefficient() = (φ = scalar(field); sum(φ[i, j] * cis(-k * (i - 1)) for i in 1:L, j in 2:n-1))
        advance!(nsteps) = for _ in 1:nsteps
            step!(sim)
            step!(field, sim)
        end
        ## 断面方向の緩和(時間 H²/(4π²κ) ≈ 130)を待ってから測る
        advance!(520)
        a0 = coefficient()
        nsteps = 2000
        advance!(nsteps)
        a1 = coefficient()
        @test sim.nsteps == field.nsteps == 2520
        u = velocity(sim)
        Umean = sum(u[1, j, 1] for j in 2:n-1) / H
        @test Umean ≈ U rtol = 1e-2
        Pe = Umean * H / κ
        K = -log(abs(a1) / abs(a0)) / (k^2 * nsteps)
        speed = -angle(a1 / a0) / (k * nsteps)
        ## この粗さ(H = 16)では、TRT(Λ = 1/4)の誤差は1%未満、BGKは3%程度
        @test abs(K / (κ * (1 + Pe^2 / 210)) - 1) < (Λ === nothing ? 4e-2 : 1e-2)
        @test K > 2κ
        @test abs(speed / Umean - 1) < 1e-3
        @test abs(sum(scalar(field)[fluid]) / total0 - 1) < 1e-12
        ## 流れは壁の間で対称なので、スカラー場も対称
        φ = scalar(field)
        @test maximum(abs, φ[:, 2:n-1] .- φ[:, n-1:-1:2]) < 1e-12
    end

    @testset "流体との連成: EsotericPull の流体でも同じ $(nameof(typeof(lat)))" for lat in (D2Q9(), D3Q19())
        ## 流体のstreamingの方式によらず同じ速度場が渡る。偶数ステップ後と奇数ステップ後の両方で比べる
        D, n = spacedim(lat), 12
        dims = (16, ntuple(_ -> 4, D - 2)..., n)
        make(streaming) = begin
            sim = Simulation(lat, dims; collision = TRT(ν = 0.1), T = Float64, streaming,
                             force = ntuple(d -> d == 1 ? 1e-4 : 0, D),
                             solid = (I...) -> I[end] == 1 || I[end] == n)
            sim, ScalarField(sim; κ = 0.05, initial = (I...) -> exp(-(I[1] - 5)^2 / 6))
        end
        a, b = make(TwoGrid()), make(EsotericPull())
        still = ScalarField(D == 2 ? D2Q5() : D3Q7(), dims; κ = 0.05, T = Float64,
                            solid = (I...) -> I[end] == 1 || I[end] == n,
                            initial = (I...) -> exp(-(I[1] - 5)^2 / 6))
        for nsteps in (200, 1)
            for (sim, field) in (a, b), _ in 1:nsteps
                step!(sim)
                step!(field, sim)
            end
            step!(still, nsteps)
            @test maximum(abs, scalar(a[2]) .- scalar(b[2])) < 1e-12
        end
        ## 流れに運ばれている: 静止した流体の中の場と比べて、塊が下流へずれる(位相は負の向きに進む)
        φ, φstill = scalar(a[2]), scalar(still)
        shift(φ) = angle(sum(φ[I] * cis(-2π * (I[1] - 5) / 16) for I in CartesianIndices(φ)))
        @test shift(φ) < shift(φstill) - 0.05
    end

    @testset "流体との連成: 3次元の障害物まわり" begin
        ## 解析解は無い。保存と対称性だけを確かめる
        dims = (24, 16, 16)
        sphere = (i, j, k) -> (i - 8)^2 + (j - 8.5)^2 + (k - 8.5)^2 < 3.2^2
        sim = Simulation(D3Q19(), dims; collision = TRT(ν = 0.1), T = Float64, force = (2e-5, 0, 0),
                         solid = sphere)
        step!(sim, 200)
        field = ScalarField(sim; κ = 0.05, Λ = 1 / 4,
                            initial = (i, j, k) -> exp(-((i - 18)^2 + (j - 8.5)^2 + (k - 8.5)^2) / 8))
        @test field.lattice === D3Q7()
        fluid = .!issolid(sim)
        total0 = sum(scalar(field)[fluid])
        for _ in 1:300
            step!(sim)
            step!(field, sim)
        end
        φ = scalar(field)
        @test abs(sum(φ[fluid]) / total0 - 1) < 1e-12
        @test all(iszero, φ[.!fluid])
        ## 流れの方向へ運ばれ、障害物の中心を通る面について対称
        @test maximum(abs, φ .- reverse(φ; dims = 2)) < 1e-12
        @test maximum(abs, φ .- permutedims(φ, (1, 3, 2))) < 1e-12
        @test sum(φ[1:6, :, :]) > sum(φ[13:18, :, :]) / 10
    end

    @testset "基準値 reference" begin
        ## 基準値のまわりの小さな変動。結果は基準値によらず、単精度では桁落ちが減る
        run(T, reference) = scalar(step!(ScalarField(D2Q5(), (32, 4); κ = 0.1, T, reference,
                                                     velocity = (0.05, 0.0),
                                                     initial = (i, j) -> 1 + 1e-4 * sin(2π * (i - 1) / 32)), 200))
        exact = run(Float64, 0)
        @test run(Float64, 1) ≈ exact rtol = 1e-13
        err0 = maximum(abs, run(Float32, 0) .- exact)
        err1 = maximum(abs, run(Float32, 1) .- exact)
        @test err1 < 1e-7
        @test err1 < err0 / 50
    end

    @testset "速度場の与え方" begin
        dims = (12, 10)
        v(i, j) = (0.05 * sin(2π * j / 10), 0.02)
        uarr = [v(i, j)[d] for i in 1:12, j in 1:10, d in 1:2]
        init = (i, j) -> exp(-((i - 6)^2 + (j - 5)^2) / 6)
        make(velocity) = ScalarField(D2Q5(), dims; κ = 0.1, T = Float64, velocity, initial = init)
        ref = scalar(step!(make(v), 40))
        @test scalar(step!(make(uarr), 40)) == ref
        ## 構築時の速度は初期の分布にも使われるので、初期値が一様でなければ結果は変わる。
        ## 速度を後から渡す形は、同じ速度で作ったものに渡して比べる
        @test scalar(step!(make(v), uarr, 40)) == ref
        @test scalar(step!(step!(make(v), 15), 25)) == ref
        ## 配列の初期値、一様な速度
        a = ScalarField(D2Q5(), dims; κ = 0.1, T = Float64, velocity = (0.05, 0.02), initial = init)
        b = ScalarField(D2Q5(), dims; κ = 0.1, T = Float64, velocity = SVector(0.05, 0.02),
                        initial = [init(i, j) for i in 1:12, j in 1:10])
        @test scalar(step!(a, 10)) == scalar(step!(b, 10))
        @test step!(a, 0) === a && a.nsteps == 10
    end

    @testset "流体用の格子でも解ける" begin
        @test abs(first(sc_sine_decay(D2Q9(), 32; κ = 0.1, Λ = nothing)) / 0.1 - 1) < 4e-3
    end

    @testset "緩い型の入力と表示" begin
        field = ScalarField(D2Q5(), [8, 8]; κ = 1 // 10, initial = 1, velocity = (0, 0.05f0))
        @test field isa ScalarField{2,5,Float32}
        @test eltype(field) == Float32 && size(field) == (8, 8)
        @test diffusivity(field) ≈ 0.1f0
        @test scalar(field) == ones(Float32, 8, 8)
        @test occursin("ScalarField(D2Q5, 8×8, Float32", sprint(show, field))
        @test occursin("BGK", sprint(show, field))
        @test occursin("TRT", sprint(show, ScalarField(D3Q7(), (4, 4, 4); κ = 0.1, Λ = 1 / 4)))
        for lat in SCALAR_LATTICES, Λ in (nothing, 1 / 4), T in (Float32, Float64)
            f = ScalarField(lat, ntuple(_ -> 4, spacedim(lat)); κ = 0.07, Λ, T)
            @test diffusivity(f) isa T
            @test diffusivity(f) ≈ T(0.07)
        end
    end

    @testset "引数の検査" begin
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0)
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = -0.1)
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = Inf)
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0.1, Λ = 0)
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8, 8); κ = 0.1)
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0.1, solid = falses(8, 4))
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0.1, velocity = (0.1, 0.0, 0.0))
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0.1, velocity = zeros(8, 8, 3))
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0.1, velocity = (NaN, 0.0))
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0.1, initial = zeros(4, 4))
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0.1, initial = NaN)
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0.1, reference = Inf)
        field = ScalarField(D2Q5(), (8, 8); κ = 0.1, T = Float64)
        @test_throws ArgumentError step!(field, -1)
        @test_throws ArgumentError step!(field, zeros(8, 8, 3))
        @test_throws ArgumentError step!(field, zeros(Float32, 8, 8, 2))
        ## 配列の型が違うもの(添字の始点や境界検査の前提が違いうる)は受け付けない
        @test_throws ArgumentError step!(field, view(zeros(8, 8, 3), :, :, 1:2))
        @test step!(field, zeros(8, 8, 2), 2).nsteps == 2
        @test_throws ArgumentError ScalarField(D2Q5(), (0, 8); κ = 0.1)
        ## 単精度で表せない緩和率
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 1e-10)
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0.1, Λ = 1e60)
        @test ScalarField(D2Q5(), (8, 8); κ = 1e-10, T = Float64) isa ScalarField
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0.1, reference = 1e100)
        @test_throws ArgumentError ScalarField(D2Q5(), (8, 8); κ = 0.1, initial = 1e100)
        ## 符号なし整数の初期値と基準値
        @test scalar(ScalarField(D2Q5(), (4, 4); κ = 0.1, initial = 0x00, reference = 0x01)) == zeros(Float32, 4, 4)
        ## スカラー用の格子では流体の計算を組めない
        @test_throws ArgumentError Simulation(D2Q5(), (8, 8); collision = BGK(ν = 0.1))
        @test_throws ArgumentError Simulation(D3Q7(), (8, 8, 8); collision = BGK(ν = 0.1))
        sim = Simulation(D2Q9(), (8, 6); collision = BGK(ν = 0.1), T = Float64)
        @test_throws ArgumentError step!(field, sim)
        ## Simulation から作ったものは速度場を持たない
        coupled = ScalarField(sim; κ = 0.1)
        @test_throws ArgumentError step!(coupled)
        @test step!(coupled, sim, 3).nsteps == 3
        ## 別の Simulation とは組めない(固体のフラグを共有していない)
        other = Simulation(D2Q9(), (8, 6); collision = BGK(ν = 0.1), T = Float64, solid = (i, j) -> j == 1)
        @test_throws ArgumentError step!(coupled, other)
        ## 自分で速度場を持つものは、大きさが合えばどの Simulation の速度でも進められる
        own = ScalarField(D2Q5(), (8, 6); κ = 0.1, T = Float64)
        @test step!(own, other).nsteps == 1
        @test_throws ArgumentError ScalarField(sim; κ = 0.1, lattice = D3Q7())
    end
end
