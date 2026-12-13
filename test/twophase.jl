# 気液二相流(TwoPhase)。探索と表は scripts/18_two_phase_flow.jl。

using LatticeBoltzmann
using LatticeBoltzmann: pressure_equilibrium, twophase_moments, twophase_collide, twophase_derivatives,
                        twophase_density, twophase_relaxation, twophase_chemical_potential, log_ratio,
                        TwoPhaseBGK, TwoPhaseTRT, TwoPhaseRegularized, stress_projection, SVector
using Test

# 静止した円(球)の液滴。中心は領域の中央。
function tp_droplet(lat, N, R; W = 4, T = Float64, kwargs...)
    D = spacedim(lat)
    x0 = ntuple(_ -> N / 2 + 0.5, D)
    return TwoPhase(lat, ntuple(_ -> N, D); surface_tension = 1e-3, width = W, mobility = 0.02, T,
                    phase = (I...) -> interface_profile(R - sqrt(sum(abs2, I .- x0)), W), kwargs...)
end

tp_speed(tp) = (u = velocity(tp); sqrt.(dropdims(sum(abs2, u; dims = ndims(u)); dims = ndims(u))))

# 鋭い界面の層状 Poiseuille 流れの解析解。壁は y = ±h、界面は y = 0、下が μ1、上が μ0。
function tp_layered_exact(y, h, G, μ1, μ0)
    μ = y < 0 ? μ1 : μ0
    return G * h^2 / (2μ) * (-(y / h)^2 - (y / h) * (μ0 - μ1) / (μ0 + μ1) + 2μ / (μ0 + μ1))
end

@testset "二相流" begin
    @testset "平衡分布と衝突 $(nameof(typeof(lat))) $T" for lat in (D2Q9(), D3Q19(), D3Q27()),
        T in (Float32, Float64)

        D, Q = spacedim(lat), nq(lat)
        c, w = velocities(lat), weights(lat, T)
        p = T(0.02)
        u = SVector{D,T}(ntuple(d -> T(0.03) * d, D))
        geq = pressure_equilibrium(p, u, lat)
        @test geq isa NTuple{Q,T}
        ## 0次のモーメントは p*、1次は u、2次は p* c_s² δ + u u
        @test sum(geq) ≈ p
        @test sum(geq[q] * c[q] for q in 1:Q) ≈ u
        for a in 1:D, b in 1:D
            @test sum(geq[q] * c[q][a] * c[q][b] for q in 1:Q) ≈ (a == b) * p / 3 + u[a] * u[b] atol = 10 * eps(T)
        end
        ## 静止・圧力ゼロで分布はゼロ
        @test all(iszero, pressure_equilibrium(zero(T), zero(u), lat))

        ω = T(1.3)
        acc = SVector{D,T}(ntuple(d -> T(1e-3) * (d - 2.5), D))
        zeroΠ = ntuple(_ -> zero(SVector{D,T}), Val(D))
        ops = (TwoPhaseBGK(), TwoPhaseTRT{T}(T(3) / 16), TwoPhaseRegularized())
        for op in ops
            ## 力が無ければ、平衡分布は衝突の不動点
            out = twophase_collide(op, geq, p, u, ω, zero(acc), zeroΠ, lat)
            @test out isa NTuple{Q,T}
            @test all(isapprox.(out, geq; atol = 10 * eps(T)))
            ## 衝突は p* を変えず、1次のモーメントを加速度の分だけ増やす(u = j + a/2)
            gl = ntuple(q -> geq[q] + T(0.01) * w[q] * sin(T(q)), Val(Q))
            pl = sum(gl)
            j = sum(gl[q] * c[q] for q in 1:Q)
            v = j + acc / 2
            Π = ntuple(a -> SVector{D,T}(ntuple(b -> sum(gl[q] * c[q][a] * c[q][b] for q in 1:Q) -
                                                     (a == b) * pl / 3 - v[a] * v[b], Val(D))), Val(D))
            out = twophase_collide(op, gl, pl, v, ω, acc, Π, lat)
            @test sum(out) ≈ pl atol = 20 * eps(T)
            @test all(isapprox.(sum(out[q] * c[q] for q in 1:Q), j + acc; atol = 20 * eps(T)))
            ## 応力の非平衡部分は 1 - ω 倍になる
            Πo = [sum(out[q] * c[q][a] * c[q][b] for q in 1:Q) - (a == b) * pl / 3 - v[a] * v[b]
                  for a in 1:D, b in 1:D]
            @test all(isapprox.(Πo, [(1 - ω) * Π[a][b] for a in 1:D, b in 1:D]; atol = 50 * eps(T)))
        end
        ## モーメントと衝突をつないだ経路(節点更新と同じ順)。密度勾配のある節点で、粘性の補正を含む
        ## 加速度の分だけ1次のモーメントが増え、応力の非平衡部分(最終の速度で評価)が 1 - ω 倍になる
        for op in ops, dg in (:log, :linear)
            prm = TwoPhase(D == 2 ? D2Q9() : D3Q19(), ntuple(_ -> 4, D); density = (100, 1),
                           viscosity = (0.02, 0.2), surface_tension = 0.01, width = 4, mobility = 0.02, T,
                           gravity = ntuple(d -> 1e-4 * d, D), density_gradient = dg).parameters
            gl = ntuple(q -> geq[q] + T(0.01) * w[q] * sin(T(2q)), Val(Q))
            φ, Δφ = T(0.4), T(0.03)
            ∇φ = SVector{D,T}(ntuple(d -> T(0.1) / d, D))
            Gμ = SVector{D,T}(ntuple(d -> T(0.5) / d, D))
            Gp = SVector{D,T}(ntuple(d -> T(0.6) / d, D))
            pl, v, ωl, a, Π = twophase_moments(gl, φ, ∇φ, Δφ, Gμ, Gp, lat, prm)
            j = sum(gl[q] * c[q] for q in 1:Q)
            ρ = twophase_density(prm, φ)
            @test pl ≈ sum(gl)
            @test ωl == twophase_relaxation(prm, φ, ρ)
            @test all(isapprox.(v, j + a / 2; atol = 20 * eps(T)))
            S = [sum(gl[q] * c[q][a] * c[q][b] for q in 1:Q) - (a == b) * pl / 3 for a in 1:D, b in 1:D]
            @test all(isapprox.([Π[a][b] for a in 1:D, b in 1:D], S .- v * v'; atol = 20 * eps(T)))
            ## 加速度: 表面張力 + 重力 + 圧力の補正 + 粘性の補正(補正を除いた速度 u0 で評価)
            a0 = (twophase_chemical_potential(prm, φ, Δφ) / ρ) * ∇φ + prm.gravity - (pl / 3) * Gp
            u0 = j + a0 / 2
            ## The default regularized relaxes the trace with ωb = 1, so the trace factor is 1 - 1/2
            S0 = S .- u0 * u0'
            trS0 = sum(S0[d, d] for d in 1:D) / D
            Id = [T(a == b) for a in 1:D, b in 1:D]
            Sμ = (1 - ωl / 2) * (S0 - trS0 * Id) + (1 - T(1) / 2) * trS0 * Id
            @test all(isapprox.(a, a0 - Sμ * Gμ; rtol = 1e3 * eps(T)))
            out = twophase_collide(prm.collision, gl, pl, v, ωl, a, Π, lat)
            @test sum(out) ≈ pl atol = 20 * eps(T)
            @test all(isapprox.(sum(out[q] * c[q] for q in 1:Q), j + a; atol = 20 * eps(T)))
            Πo = [sum(out[q] * c[q][a] * c[q][b] for q in 1:Q) - (a == b) * pl / 3 - v[a] * v[b]
                  for a in 1:D, b in 1:D]
            ## regularized (default) relaxes the trace with bulk_relaxation (default 1)
            ωb = T(1)
            tr = sum(Π[a][a] for a in 1:D) / D
            @test all(isapprox.(Πo, [(1 - ωl) * (Π[a][b] - (a == b) * tr) + (1 - ωb) * (a == b) * tr
                                     for a in 1:D, b in 1:D]; atol = 50 * eps(T)))
        end
        ## regularized without a separate trace rate (bulk_relaxation = nothing) scales the whole stress by 1 - ω
        let prm = TwoPhase(D == 2 ? D2Q9() : D3Q19(), ntuple(_ -> 4, D); density = (100, 1), viscosity = (0.02, 0.2),
                           surface_tension = 0.01, width = 4, mobility = 0.02, T, bulk_relaxation = nothing).parameters
            @test prm.collision === TwoPhaseRegularized()
            gl = ntuple(q -> geq[q] + T(0.01) * w[q] * sin(T(3q)), Val(Q))
            pl = sum(gl)
            v = sum(gl[q] * c[q] for q in 1:Q)
            Π = ntuple(a -> SVector{D,T}(ntuple(b -> sum(gl[q] * c[q][a] * c[q][b] for q in 1:Q) -
                                                     (a == b) * pl / 3 - v[a] * v[b], Val(D))), Val(D))
            out = twophase_collide(prm.collision, gl, pl, v, ω, zero(acc), Π, lat)
            Πo = [sum(out[q] * c[q][a] * c[q][b] for q in 1:Q) - (a == b) * pl / 3 - v[a] * v[b]
                  for a in 1:D, b in 1:D]
            @test all(isapprox.(Πo, [(1 - ω) * Π[a][b] for a in 1:D, b in 1:D]; atol = 50 * eps(T)))
            ## A traceless stress does not depend on bulk_relaxation
            Πd = ntuple(a -> SVector{D,T}(ntuple(b -> a == b ? T(0) : T(1e-3) * (a + b), Val(D))), Val(D))
            @test all(isapprox.(twophase_collide(TwoPhaseRegularized(T(1)), gl, pl, v, ω, acc, Πd, lat),
                                twophase_collide(TwoPhaseRegularized(), gl, pl, v, ω, acc, Πd, lat); atol = 20 * eps(T)))
            ## BGK and TRT also relax only the trace with ωb; zeroth and first moments are unchanged
            ωb = T(0.8)
            tr = sum(Π[a][a] for a in 1:D) / D
            for (opb, op0) in ((TwoPhaseBGK(ωb), TwoPhaseBGK()),
                               (TwoPhaseTRT{T,T}(T(3) / 16, ωb), TwoPhaseTRT{T}(T(3) / 16)))
                ob = twophase_collide(opb, gl, pl, v, ω, acc, Π, lat)
                o0 = twophase_collide(op0, gl, pl, v, ω, acc, Π, lat)
                @test sum(ob) ≈ sum(o0) atol = 20 * eps(T)
                @test all(isapprox.(sum(ob[q] * c[q] for q in 1:Q), sum(o0[q] * c[q] for q in 1:Q); atol = 20 * eps(T)))
                dΠ = [sum((ob[q] - o0[q]) * c[q][a] * c[q][b] for q in 1:Q) for a in 1:D, b in 1:D]
                @test all(isapprox.(dΠ, [(a == b) * (ω - ωb) * tr for a in 1:D, b in 1:D]; atol = 50 * eps(T)))
            end
        end
        ## Λ = (1/ω - 1/2)² の TRT は BGK と同じ
        gl = ntuple(q -> geq[q] + T(0.01) * w[q] * cos(T(q)), Val(Q))
        trt = TwoPhaseTRT{T}((1 / ω - T(1) / 2)^2)
        @test all(isapprox.(twophase_collide(trt, gl, p, u, ω, acc, zeroΠ, lat),
                            twophase_collide(TwoPhaseBGK(), gl, p, u, ω, acc, zeroΠ, lat); atol = 20 * eps(T)))
        ## 非平衡部分が応力だけの分布では、regularized は BGK と同じ
        Π = ntuple(a -> SVector{D,T}(ntuple(b -> T(1e-3) * (a + b), Val(D))), Val(D))
        gl = ntuple(q -> geq[q] - w[q] * 3 * sum(c[q] .* acc) / 2 + stress_projection(Π, lat, q), Val(Q))
        @test all(isapprox.(twophase_collide(TwoPhaseRegularized(), gl, p, u, ω, acc, Π, lat),
                            twophase_collide(TwoPhaseBGK(), gl, p, u, ω, acc, Π, lat); atol = 20 * eps(T)))
    end

    @testset "差分 $(nameof(typeof(st))) $T" for st in (D2Q9(), D3Q19(), D3Q27()), T in (Float32, Float64)
        D = spacedim(st)
        dims = ntuple(_ -> 6, D)
        flags = zeros(UInt8, dims)
        I = CartesianIndex(ntuple(_ -> 3, D))
        make(dg; pc = :force) = TwoPhase(D == 2 ? D2Q9() : D3Q19(), dims; density = (50, 1), viscosity = (0.1, 0.1),
                                         surface_tension = 1e-3, width = 4, mobility = 0.02, T, density_gradient = dg,
                                         pressure_coupling = pc).parameters
        ## Only :force uses the pressure-correction gradient `Gp`; it is zero for the default (:invariant)
        prm, prmlin = make(:log), make(:linear)
        @test all(iszero, twophase_derivatives(T[T(0.3) + T(0.02) * J[1] for J in CartesianIndices(dims)], flags, st,
                                               I, Val(true), make(:log; pc = :invariant))[4])
        ## 1次式: 勾配は厳密、∇² はゼロ
        a = ntuple(d -> T(0.02) * d, D)
        linear = T[T(0.3) + sum(a .* (Tuple(J) .- 3)) for J in CartesianIndices(dims)]
        ∇φ, Δφ, ∇lnρ, Gp = twophase_derivatives(linear, flags, st, I, Val(true), prm)
        @test ∇φ isa SVector{D,T} && Δφ isa T && ∇lnρ isa SVector{D,T} && Gp isa SVector{D,T}
        @test all(isapprox.(∇φ, a; rtol = 50 * eps(T)))
        @test abs(Δφ) < 50 * eps(T)
        ## PhaseField の勾配と同じ値
        @test all(isapprox.(∇φ, LatticeBoltzmann.phase_gradient(linear, flags, st, I); rtol = 50 * eps(T)))
        ## 固体節点の無い領域用の形は同じ値を返す
        @test all(isapprox.(twophase_derivatives(linear, flags, st, I, Val(false), prm)[1], ∇φ; rtol = 50 * eps(T)))
        ## 2次式 |x|²: ∇² = 2D
        quad = T[sum(abs2, Tuple(J) .- 3) for J in CartesianIndices(dims)]
        @test twophase_derivatives(quad, flags, st, I, Val(true), prm)[2] ≈ 2D
        ## ∇ln ρ: 2通りの求め方は、ゆるやかな変化では近い
        ρ = twophase_density(prm, linear[I])
        lin = twophase_derivatives(linear, flags, st, I, Val(true), prmlin)[3]
        @test all(isapprox.(lin, ((prm.ρ1 - prm.ρ0) / ρ) .* a; rtol = 200 * eps(T)))
        @test all(isapprox.(∇lnρ, lin; rtol = 0.1))
        ## 圧力の補正用は、求め方の指定によらず密度の差分を密度で割る形
        @test Gp == twophase_derivatives(linear, flags, st, I, Val(true), prmlin)[4] == lin
        ## はみ出した φ(密度は切り詰める)では、密度の勾配はゼロ。∇φ はゼロではない
        over = linear .+ T(2)
        ∇o, _, Go, Gpo = twophase_derivatives(over, flags, st, I, Val(true), prm)
        @test all(isapprox.(∇o, a; rtol = 200 * eps(T)))
        @test all(iszero, Go) && all(iszero, Gpo)
        ## 密度が指数関数 ρ = ρ₀ e^(k x₁) なら、ln ρ の差分は厳密(級数の誤差の範囲)
        k = T(0.8)
        expo = T[(exp(k * (J[1] - 3)) * 5 - 1) / 49 for J in CartesianIndices(dims)]
        e1 = twophase_derivatives(expo, flags, st, I, Val(true), prm)[3]
        @test e1[1] ≈ k rtol = 1e-3
        @test all(x -> abs(x) < 50 * eps(T), e1[2:end])
        @test twophase_derivatives(expo, flags, st, I, Val(true), prmlin)[3][1] ≈ sinh(k) rtol = 1e-4
        ## 壁: +x 側が固体なら、x 方向の勾配は片側の差の半分で、固体節点の値は読まない
        flags[4, ntuple(_ -> :, D - 1)...] .= 0x01
        g1 = twophase_derivatives(linear, flags, st, I, Val(true), prm)
        @test g1[1][1] ≈ a[1] / 2
        garbage = copy(linear)
        garbage[4, ntuple(_ -> :, D - 1)...] .= T(1e6)
        @test twophase_derivatives(garbage, flags, st, I, Val(true), prm) == g1
    end

    @testset "密度・粘性・化学ポテンシャル" begin
        @test log_ratio(4.0, 1.0) ≈ log(4.0) rtol = 1e-3
        @test log_ratio(1.0, 7.0) ≈ -log(7.0) rtol = 5e-3
        @test log_ratio(1.01f0, 1.0f0) ≈ log(1.01f0)
        @test log_ratio(2.0, 2.0) == 0
        ## 比が大きいと過小になる(級数を z¹¹ で打ち切っている)
        @test 0.7 * log(100.0) < log_ratio(100.0, 1.0) < 0.8 * log(100.0)
        for T in (Float32, Float64), ip in (:harmonic, :dynamic, :kinematic, :kinematic_harmonic)
            prm = TwoPhase(D2Q9(), (4, 4); density = (800, 2), viscosity = (0.01, 0.15), surface_tension = 0.02,
                           width = 5, mobility = 0.02, T, interpolation = ip).parameters
            @test isbits(prm)
            ## 両端で各相の値。はみ出した φ は切り詰める
            @test twophase_density(prm, T(1)) ≈ 800
            @test twophase_density(prm, T(0)) ≈ 2
            @test twophase_density(prm, T(-0.01)) ≈ 2
            @test twophase_density(prm, T(1.01)) ≈ 800
            @test twophase_density(prm, T(0.25)) ≈ 2 + 0.25 * 798
            @test twophase_relaxation(prm, T(1), T(800)) ≈ 1 / (3 * 0.01 + 0.5)
            @test twophase_relaxation(prm, T(0), T(2)) ≈ 1 / (3 * 0.15 + 0.5)
            @test twophase_relaxation(prm, T(-0.5), T(2)) ≈ 1 / (3 * 0.15 + 0.5)
            ## 界面の中の動粘性係数
            ν = (1 / twophase_relaxation(prm, T(0.5), T(401)) - 0.5) / 3
            expected = ip === :kinematic ? 0.08 : ip === :kinematic_harmonic ? 1 / (0.5 / 0.01 + 0.5 / 0.15) :
                       ip === :dynamic ? (8 + 0.3) / 2 / 401 : 1 / ((1 / 8 + 1 / 0.3) / 2 * 401)
            @test ν ≈ expected rtol = 1e-5
            ## 化学ポテンシャル: 4β φ(φ-1)(φ-1/2) - κ ∇²φ、β = 12σ/W、κ = 3σW/2。両相と界面の中央でゼロ
            @test twophase_chemical_potential(prm, T(0.3), T(0.01)) ≈
                  4 * (12 * 0.02 / 5) * 0.3 * (0.3 - 1) * (0.3 - 0.5) - 1.5 * 0.02 * 5 * 0.01
            @test all(φ -> twophase_chemical_potential(prm, T(φ), T(0)) == 0, (0, 0.5, 1))
        end
        ## 平らな tanh 形の界面で積分 ∫ κ (dφ/dx)² dx が σ になる(係数の確認)
        W, σ = 6.0, 0.01
        @test sum(1.5σ * W * ((interface_profile(x + 1e-4, W) - interface_profile(x - 1e-4, W)) / 2e-4)^2 * 0.01
                  for x in -40:0.01:40) ≈ σ rtol = 1e-6
    end

    @testset "構築と引数の検査" begin
        kw = (; density = (10, 1), viscosity = (0.1, 0.1), surface_tension = 1e-3, width = 4, mobility = 0.02)
        tp = TwoPhase(D2Q9(), (8, 6); kw..., solid = (i, j) -> j == 1)
        @test size(tp) == (8, 6)
        @test eltype(tp) == Float32
        @test tp.phase isa PhaseField
        @test surface_tension(tp) == 1.0f-3
        @test interface_width(tp) == 4
        @test mobility(tp) ≈ 0.02
        @test issolid(tp) == [j == 1 for i in 1:8, j in 1:6]
        @test occursin("TwoPhase(D2Q9, 8×6, Float32", sprint(show, tp))
        @test scalar(tp) isa Matrix{Float32} && velocity(tp) isa Array{Float32,3}
        @test pressure(tp) isa Matrix{Float32} && density(tp) isa Matrix{Float32}
        @test all(density(tp) .== 1)
        step!(tp, 3)
        @test tp.nsteps == tp.phase.nsteps == 3
        step!(tp, 0)
        @test tp.nsteps == 3
        @test_throws ArgumentError step!(tp, -1)
        ## 対応していない組み合わせ
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., streaming = EsotericPull())
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., velocity_bc = (i, j) -> nothing)
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., density_bc = (i, j) -> nothing)
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., interpolated = true)
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., wall_velocity = (i, j) -> (0, 0))
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., sponge = 2)
        @test_throws ArgumentError TwoPhase(D2Q5(), (8, 6); kw...)
        @test_throws ArgumentError TwoPhase(D3Q7(), (8, 6, 4); kw...)
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6, 4); kw...)
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., gravity = (0, 0, 1))
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., force = (1,))
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., density = (1, 0))
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., density = 1)
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., viscosity = (0.1, -0.1))
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., surface_tension = -1)
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., width = 0)
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., mobility = 0)
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., interpolation = :linear)
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., collision = :mrt)
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., Λ = 0)
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., density_gradient = :exact)
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., pressure_coupling = :exact)
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., bulk_relaxation = 2)
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., bulk_relaxation = 0)
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., bulk_relaxation = prevfloat(2.0))   ## 2 in Float32
        @test TwoPhase(D2Q9(), (8, 6); kw..., bulk_relaxation = nothing).parameters.collision === TwoPhaseRegularized()
        @test tp.parameters.coupling === LatticeBoltzmann.InvariantPressure()
        ## bulk_relaxation = :auto (default): 1 only for replacing couplings with different densities
        @test tp.parameters.collision === (kw.density[1] != kw.density[2] ? TwoPhaseRegularized(1.0f0) :
                                           TwoPhaseRegularized())
        @test TwoPhase(D2Q9(), (8, 6); kw..., density = (10, 1)).parameters.collision === TwoPhaseRegularized(1.0f0)
        @test TwoPhase(D2Q9(), (8, 6); kw..., density = (2, 2)).parameters.collision === TwoPhaseRegularized()
        @test TwoPhase(D2Q9(), (8, 6); kw..., density = (10, 1), pressure_coupling = :force).parameters.collision ===
              TwoPhaseRegularized()
        @test TwoPhase(D2Q9(), (8, 6); kw..., density = (10, 1), collision = :trt, bulk_relaxation = 0.7).parameters.collision ===
              TwoPhaseTRT{Float32,Float32}(3.0f0 / 16, 0.7f0)
        for pc in (:invariant, :sender, :transport, :force, :force_reciprocal)
            @test TwoPhase(D2Q9(), (8, 6); kw..., pressure_coupling = pc) isa TwoPhase
        end
        ## 緩和率は界面の中でも (0, 2) に入ること。`:harmonic` は界面の中で動粘性係数が両相より小さくなり、
        ## 単精度では緩和率が 2 に丸まる組がある
        thin = (; kw..., density = (1000, 1), viscosity = (1e-7, 1e-7))
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); thin..., interpolation = :harmonic)
        @test TwoPhase(D2Q9(), (8, 6); thin..., interpolation = :dynamic) isa TwoPhase
        @test TwoPhase(D2Q9(), (8, 6); thin..., interpolation = :harmonic, T = Float64) isa TwoPhase
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., collision = :trt, Λ = 1e-60)
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., pressure = zeros(3, 3))
        @test_throws ArgumentError TwoPhase(D2Q9(), (8, 6); kw..., phase_lattice = D3Q19())
    end

    @testset "一様な相: 自由落下と単相の Poiseuille 流れ $col" for col in (:bgk, :trt, :regularized)
        ## 周期領域の一様な流体は、重力で u = g t、体積力で u = F t / ρ になる(厳密)
        g, F = (1e-5, -2e-5), (3e-5, 0)
        for φ in (0, 1)
            tp = TwoPhase(D2Q9(), (6, 5); density = (4, 2), viscosity = (0.1, 0.05), surface_tension = 1e-3,
                          width = 4, mobility = 0.02, T = Float64, phase = φ, gravity = g, force = F,
                          velocity = (0.01, 0.02), collision = col)
            @test velocity(tp)[2, 3, :] ≈ [0.01, 0.02]
            step!(tp, 50)
            ρ = φ == 1 ? 4 : 2
            u = velocity(tp)
            @test all(isapprox.(u[:, :, 1], 0.01 + 50 * (g[1] + F[1] / ρ); rtol = 1e-12))
            @test all(isapprox.(u[:, :, 2], 0.02 + 50 * g[2]; rtol = 1e-12))
            @test maximum(abs, pressure(tp)) < 1e-14
            @test all(isapprox.(density(tp), ρ; rtol = 1e-13))
        end
        ## 壁のある流路。一様な相なら単相の Poiseuille 流れ(壁は節点の中間。TRT の Λ = 3/16 で厳密)
        n, ν, G, ρ = 18, 0.1, 1e-6, 3.0
        tp = TwoPhase(D2Q9(), (4, n); density = (ρ, 1), viscosity = (ν, 0.3), surface_tension = 1e-3, width = 4,
                      mobility = 0.02, T = Float64, phase = 1, force = (G, 0), collision = col,
                      solid = (i, j) -> j == 1 || j == n)
        step!(tp, 12000)
        H = n - 2
        exact = [G / (2ρ * ν) * (j - 1.5) * (H - (j - 1.5)) for j in 2:n-1]
        u = velocity(tp)[1, 2:n-1, 1]
        @test maximum(abs, u .- exact) / maximum(exact) < (col === :trt ? 1e-9 : 2e-2)
        @test all(iszero, velocity(tp)[:, [1, n], :])
        @test all(iszero, pressure(tp)[:, [1, n]])
    end

    @testset "静止した液滴: Laplace 則 密度比 $(ρ[1])" for ρ in ((1, 1), (10, 1), (1000, 1))
        N, R = 64, 16
        tp = tp_droplet(D2Q9(), N, R; density = ρ, viscosity = (0.1, 0.1))
        φ0 = scalar(tp)
        step!(tp, 6000)
        φ, p, u = scalar(tp), pressure(tp), tp_speed(tp)
        @test all(isfinite, u)
        ## Pressure jump σ/R; with W = 4 it is 1.5-9% smaller because of the difference error
        Δp = p[N÷2, N÷2] - p[1, 1]
        @test -0.12 < Δp / (1e-3 / R) - 1 < -0.01
        ## 圧力は各相の中で一様
        @test maximum(p[φ .> 0.999]) - minimum(p[φ .> 0.999]) < 0.02 * Δp
        @test maximum(p[φ .< 0.001]) - minimum(p[φ .< 0.001]) < 0.02 * Δp
        ## spurious current は小さく、形と質量は変わらない
        @test maximum(u) < 1e-5
        @test maximum(abs, φ .- φ0) < 1e-2
        @test abs(sum(φ) / sum(φ0) - 1) < 1e-12
        @test abs(sum(density(tp)) / sum(ρ[2] .+ (ρ[1] - ρ[2]) .* φ0) - 1) < 1e-6
    end

    @testset "静止した液滴: 表面張力に比例、半径に反比例" begin
        Δp(R, σ) = begin
            tp = TwoPhase(D2Q9(), (64, 64); density = (10, 1), viscosity = (0.1, 0.1), surface_tension = σ,
                          width = 4, mobility = 0.02, T = Float64,
                          phase = (i, j) -> interface_profile(R - hypot(i - 32.5, j - 32.5), 4))
            step!(tp, 5000)
            p = pressure(tp)
            p[32, 32] - p[1, 1]
        end
        a, b, c = Δp(16, 1e-3), Δp(16, 4e-3), Δp(10, 1e-3)
        @test b / a ≈ 4 rtol = 0.02
        @test c / a ≈ 1.6 rtol = 0.05
        ## 表面張力がゼロなら圧力差も流れも無い
        @test abs(Δp(16, 0)) < 1e-12
    end

    @testset "3次元の静止した液滴 $(nameof(typeof(lat)))" for lat in (D3Q19(), D3Q27())
        N, R = 32, 9
        tp = tp_droplet(lat, N, R; density = (100, 1), viscosity = (0.1, 0.1), T = Float32)
        φ0 = scalar(tp)
        step!(tp, 1500)
        p, u = pressure(tp), tp_speed(tp)
        @test all(isfinite, u)
        ## 球では 2σ/R
        @test (p[N÷2, N÷2, N÷2] - p[1, 1, 1]) / (2 * 1e-3 / R) ≈ 1 atol = 0.15
        @test maximum(u) < 2e-5
        @test abs(sum(Float64, scalar(tp)) / sum(Float64, φ0) - 1) < 1e-5
    end

    @testset "層状の二相 Poiseuille 流れ" begin
        H = 32
        n, h = H + 2, H / 2
        y(j) = j - 1.5 - h
        run(ρ, ν, interpolation) = begin
            μ1, μ0 = ρ[1] * ν[1], ρ[2] * ν[2]
            G = 1e-3 * (μ0 + μ1) / h^2
            tp = TwoPhase(D2Q9(), (4, n); density = ρ, viscosity = ν, surface_tension = 1e-3, width = 4,
                          mobility = 0.02, T = Float64, force = (G, 0), interpolation,
                          solid = (i, j) -> j == 1 || j == n, phase = (i, j) -> interface_profile(-y(j), 4))
            step!(tp, 30000)
            u = velocity(tp)[1, 2:n-1, 1]
            exact = [tp_layered_exact(y(j), h, G, μ1, μ0) for j in 2:n-1]
            ## 流れは x 方向だけ(界面を横切る速度は、界面での流速 1e-3 の 1e-4 以下)
            @test maximum(abs, velocity(tp)[:, :, 2]) < 1e-7
            sqrt(sum(abs2, u .- exact) / sum(abs2, exact))
        end
        ## 粘性の逆数を補間する形は、粘性比・密度比が大きくても鋭い界面の解に近い
        @test run((1, 1), (0.1, 0.01), :harmonic) < 0.06
        @test run((100, 1), (0.1, 0.1), :harmonic) < 0.1
        @test run((1000, 1), (0.1, 0.1), :harmonic) < 0.1
        ## 既定の補間(粘性係数を線形)は、界面の幅のぶん粘性の大きい層が厚くなる
        @test 0.05 < run((1, 1), (0.1, 0.01), :dynamic) < 0.2
        @test run((1, 1), (0.1, 0.05), :dynamic) < 0.03
    end

    @testset "液滴の対角方向の並進 密度比 $(ρ[1])" for ρ in ((1, 1), (1000, 1))
        N, R, U, W = 48, 12, 0.05, 4
        tp = TwoPhase(D2Q9(), (N, N); density = ρ, viscosity = (0.1, 0.1), surface_tension = 1e-3, width = W,
                      mobility = 0.02, T = Float64, velocity = (U, U),
                      phase = (i, j) -> interface_profile(R - hypot(i - 24.5, j - 24.5), W))
        φ0 = scalar(tp)
        step!(tp, round(Int, N / U))
        φ, u = scalar(tp), velocity(tp)
        @test all(isfinite, u)
        ## 一様な速度のまま1周して元の位置に戻る
        @test maximum(abs, u .- U) / U < 5e-3
        @test sqrt(sum(abs2, φ .- φ0) / sum(abs2, φ0)) < 0.03
        @test abs(sum(φ) / sum(φ0) - 1) < 1e-12
        @test -1e-3 < minimum(φ) && maximum(φ) < 1 + 1e-3
    end

    @testset "静水圧の釣り合いと浮力" begin
        ## 重い流体が下の成層。静水圧から始めれば静止したまま
        n, g, W = 34, 1e-5, 4
        ρ(j) = 1 + 9 * interface_profile(17.5 - j, W)
        hydro = zeros(n)
        for j in n-1:-1:1
            hydro[j] = hydro[j+1] + g * (ρ(j) + ρ(j + 1)) / 2
        end
        tp = TwoPhase(D2Q9(), (8, n); density = (10, 1), viscosity = (0.1, 0.1), surface_tension = 1e-3,
                      width = W, mobility = 0.02, T = Float64, gravity = (0, -g),
                      solid = (i, j) -> j == 1 || j == n, phase = (i, j) -> interface_profile(17.5 - j, W),
                      pressure = (i, j) -> hydro[j])
        @test pressure(tp)[1, 2:n-1] ≈ hydro[2:n-1]
        step!(tp, 2000)
        @test maximum(tp_speed(tp)) < 1e-6
        p = pressure(tp)
        ## 底と上端の圧力差は、流体の重さ(壁は節点の中間)
        @test p[1, 2] - p[1, n-1] ≈ g * (sum(ρ, 2:n-1) - (ρ(2) + ρ(n - 1)) / 2) rtol = 1e-2
        ## 軽い滴は浮き、重い滴は沈む
        rise(ρdrop) = begin
            tp = TwoPhase(D2Q9(), (32, 50); density = (ρdrop, 2), viscosity = (0.1, 0.1), surface_tension = 1e-3,
                          width = W, mobility = 0.02, T = Float64, gravity = (0, -g),
                          solid = (i, j) -> j == 1 || j == 50,
                          phase = (i, j) -> interface_profile(8 - hypot(i - 16.5, j - 25.5), W))
            step!(tp, 1500)
            φ = scalar(tp)
            sum(φ .* velocity(tp)[:, :, 2]) / sum(φ)
        end
        @test rise(1) > 1e-5
        @test rise(4) < -1e-5
    end

    @testset "replacing the pressure part of arriving populations" begin
        ## twophase_pull: add w_q [P_I/ρ_I' + κ (P_K - P_I)] to the pressure-free population (sender K; the
        ## opposite direction of the node itself if upstream is solid). P = p* ρ from the previous step,
        ## densities ρ' at the new time
        lat = D2Q9()
        c, w = velocities(lat), weights(lat, Float64)
        for (pc, κf) in ((:invariant, (ρI, ρK) -> 2 / (ρI + ρK)), (:sender, (ρI, ρK) -> 1 / ρK),
                         (:transport, (ρI, ρK) -> 1 / ρI))
            tp = TwoPhase(lat, (5, 6); density = (50, 2), viscosity = (0.1, 0.1), surface_tension = 1e-3, width = 4,
                          mobility = 0.02, T = Float64, solid = (i, j) -> j == 1, pressure_coupling = pc)
            prm, flags = tp.parameters, tp.phase.flags
            g = [sin(1.0 * k) for k in 1:length(tp.g)]
            g = reshape(g, size(tp.g))
            P = reshape([0.01 * cos(0.7 * k) for k in 1:30], 5, 6)
            ρold = fill(NaN, 5, 6)   ## replacing couplings do not use the previous density
            φnew = reshape([abs(cos(0.45 * k)) for k in 1:30], 5, 6)
            for I in (CartesianIndex(3, 4), CartesianIndex(2, 2))   ## interior node and a node next to the wall
                ρI = twophase_density(prm, φnew[I])
                ## Neighbour densities come from the derivative stencil (same lattice); compare with values from φ
                ρn = twophase_derivatives(φnew, flags, lat, I, Val(true), prm)[5]
                gl = LatticeBoltzmann.twophase_pull(prm.coupling, g, P, ρold, ρn, φnew, flags, ρI, lat, lat, I, prm)
                ## With a different stencil (D2Q5) the densities are read from φ
                gl5 = LatticeBoltzmann.twophase_pull(prm.coupling, g, P, ρold, ntuple(_ -> NaN, 5), φnew, flags, ρI,
                                                     lat, D2Q5(), I, prm)
                PI = P[I]
                for q in 1:9
                    J = CartesianIndex(mod1(I[1] - c[q][1], 5), mod1(I[2] - c[q][2], 6))
                    solidJ = flags[J] == LatticeBoltzmann.SOLID
                    K = solidJ ? I : J
                    hq = solidJ ? g[I, LatticeBoltzmann.opposite(q)] : g[J, q]
                    π = PI / ρI + κf(ρI, twophase_density(prm, φnew[K])) * (P[K] - PI)
                    @test gl[q] ≈ hq + w[q] * π rtol = 1e-10 atol = 1e-13
                    @test gl5[q] ≈ hq + w[q] * π rtol = 1e-10 atol = 1e-13
                end
            end
        end
    end

    @testset "pressure gauge (issue #76)" begin
        ## Adding a uniform constant p₀ to the pressure changes velocity and interface only by roundoff (default :invariant)
        W = 4
        flat(p0; ρ = (1000, 1), kw...) = TwoPhase(D2Q9(), (48, 4); density = ρ, viscosity = (0.1, 0.1),
                                                  surface_tension = 1e-3, width = W, mobility = 0.02, T = Float64,
                                                  pressure = p0, phase = (i, j) -> interface_profile(12 - abs(i - 24.5), W),
                                                  kw...)
        a, b = flat(0.0), flat(1e-2)
        @test all(pressure(b) .- pressure(a) .≈ 1e-2)
        step!(a, 3000)
        step!(b, 3000)
        @test maximum(abs, velocity(a) .- velocity(b)) < 1e-15
        @test maximum(abs, scalar(a) .- scalar(b)) < 1e-12
        ## The added constant stays in both phases (the same in the heavy and the light phase)
        Δp = pressure(b) .- pressure(a)
        @test all(x -> isapprox(x, 1e-2; rtol = 1e-10), Δp)
        ## Populations exclude the pressure part: a uniform gauge difference does not show up in them
        @test maximum(abs, Array(a.g) .- Array(b.g)) < 1e-15
        ## The paper's form (:force) depends on the gauge: the heavy-phase pressure settles to a multiple of the light-phase one
        c, d = flat(0.0; pressure_coupling = :force), flat(1e-2; pressure_coupling = :force)
        step!(c, 3000)
        step!(d, 3000)
        Δf = pressure(d) .- pressure(c)
        @test Δf[24, 2] / Δf[1, 2] < 0.5
        @test maximum(abs, velocity(c) .- velocity(d)) > 1e-9
        ## Moving interface: a translating density-ratio-1000 droplet (node densities change), with walls and
        ## gravity; changing the hydrostatic gauge gives the same result
        drop(p0; kw...) = TwoPhase(D2Q9(), (32, 34); density = (1000, 1), viscosity = (0.02, 0.1),
                                   surface_tension = 1e-3, width = 4, mobility = 0.02, T = Float64,
                                   velocity = (0.04, 0), gravity = (0, -1e-6), solid = (i, j) -> j == 1 || j == 34,
                                   pressure = (i, j) -> 1e-3 * (34 - j) + p0,
                                   phase = (i, j) -> interface_profile(8 - hypot(i - 16.5, j - 17.5), 4), kw...)
        for coll in (:regularized, :trt, :bgk)
            e, f = drop(0.0; collision = coll), drop(0.05; collision = coll)
            step!(e, 800)
            step!(f, 800)
            @test all(isfinite, velocity(e))
            @test maximum(abs, velocity(e) .- velocity(f)) < 1e-13
            ## Far away, where φ is almost zero, the sharpening term (∇φ/|∇φ|) amplifies roundoff in φ
            @test maximum(abs, scalar(e) .- scalar(f)) < 1e-7
        end
        ## 3D. D3Q27 differs from its stencil (D3Q19), so neighbour densities are recomputed from φ
        drop3(lat, p0; kw...) = TwoPhase(lat, (14, 14, 16); density = (1000, 1), viscosity = (0.02, 0.1),
                                         surface_tension = 1e-3, width = 4, mobility = 0.02, T = Float64,
                                         velocity = (0.03, 0, 0), gravity = (0, 0, -1e-6),
                                         solid = (i, j, k) -> k == 1 || k == 16,
                                         pressure = (i, j, k) -> 1e-3 * (16 - k) + p0,
                                         phase = (i, j, k) -> interface_profile(4 - sqrt((i - 7.5)^2 + (j - 7.5)^2 + (k - 8.5)^2), 4),
                                         kw...)
        for (lat, coll) in ((D3Q19(), :regularized), (D3Q27(), :bgk))
            e, f = drop3(lat, 0.0; collision = coll), drop3(lat, 0.05; collision = coll)
            step!(e, 200)
            step!(f, 200)
            @test all(isfinite, velocity(e))
            @test maximum(abs, velocity(e)) > 0.01
            @test maximum(abs, velocity(e) .- velocity(f)) < 1e-13
            @test maximum(abs, scalar(e) .- scalar(f)) < 1e-7
        end
        ## In single precision the difference is of single-precision roundoff size
        g32, h32 = drop(0.0; T = Float32), drop(0.05; T = Float32)
        step!(g32, 800)
        step!(h32, 800)
        @test maximum(abs, velocity(g32) .- velocity(h32)) < 1e-6
    end

    @testset "壁に乗った滴(接触角 90°)" begin
        ## 半円の滴が壁に乗った状態は釣り合い。動かない
        N, R, W = 48, 14, 4
        tp = TwoPhase(D2Q9(), (N, 26); density = (100, 1), viscosity = (0.1, 0.1), surface_tension = 1e-3,
                      width = W, mobility = 0.02, T = Float64, solid = (i, j) -> j == 1 || j == 26,
                      phase = (i, j) -> interface_profile(R - hypot(i - 24.5, j - 1.5), W))
        φ0 = scalar(tp)
        step!(tp, 4000)
        @test maximum(tp_speed(tp)) < 2e-5
        @test maximum(abs, scalar(tp) .- φ0) < 2e-2
        p = pressure(tp)
        @test (p[24, 2] - p[24, 25]) / (1e-3 / R) ≈ 1 atol = 0.15
        @test abs(sum(scalar(tp)) / sum(φ0) - 1) < 1e-12
    end

    @testset "精度: Float32 と Float64" begin
        make(T) = TwoPhase(D2Q9(), (40, 40); density = (1000, 1), viscosity = (0.05, 0.1), surface_tension = 2e-3,
                           width = 4, mobility = 0.02, T, velocity = (0.02, -0.01), gravity = (0, -1e-6),
                           force = (0, 1e-3),
                           phase = (i, j) -> interface_profile(10 - hypot(i - 20.5, j - 20.5), 4))
        a, b = make(Float32), make(Float64)
        @test a.g isa Array{Float32,3} && a.p isa Matrix{Float32} && a.parameters.ρ0 isa Float32
        step!(a, 500)
        step!(b, 500)
        @test maximum(abs, scalar(a) .- scalar(b)) < 1e-3
        @test maximum(abs, velocity(a) .- velocity(b)) < 2e-5
        @test abs(sum(Float64, scalar(a)) / sum(scalar(b)) - 1) < 1e-5
    end
end
