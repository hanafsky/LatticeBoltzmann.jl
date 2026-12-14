```@meta
EditURL = "../scripts/47_pluggable_poisson.jl"
```

# 47. ポアソンのソルバーの差し替え(#150): 変更の前後で NPP の結果がビット単位で同じか

`NernstPlanckPoisson` の型の制約を `PoissonSolver` から `AbstractPoissonSolver` に広げ、
NPP の内部で `poisson.x`(配列の型)と `poisson.flags`(固体の印)を使っていたところを、
イオンの配列から取るように変えた。この変更で結果が1ビットも変わらないことを確かめる。

使い方: 変更の前(origin/main)の状態でこのスクリプトを `include` すると、いくつかの NPP の
計算の結果を `data/47_npp_reference.jls`(git では無視される)に保存する。変更の後でもう一度
`include` すると、保存した結果と `==`(NaN もないので、ビット単位の一致と同じ)で比べる。
置き場所は環境変数 `LBM47_REFERENCE` で変えられる。

````@example 47_pluggable_poisson
using LatticeBoltzmann
using Serialization

const REFERENCE = get(ENV, "LBM47_REFERENCE", joinpath(@__DIR__, "..", "data", "47_npp_reference.jls"))
````

## 比べる計算

流れのある場合とない場合、`poisson_interval` と `tol` を与えた場合、壁の表面電荷(特異な問題で
`background` が出る)、Float32、3次元の球(壁の距離つき)を含める。

````@example 47_pluggable_poisson
function snapshot(sys)
    d = Dict{String,Any}(
        "ψ" => potential(sys), "E" => electric_field(sys), "ρe" => charge_density(sys),
        "stats" => sys.poisson_stats, "max_speed" => sys.max_speed, "nsteps" => sys.nsteps)
    for (k, f) in enumerate(sys.ions)
        d["c$k"] = scalar(f)
    end
    sys.flow === nothing || (d["u"] = velocity(sys.flow))
    return d
end

# (a) 帯電した平板の間の電気浸透流(Float64、流れあり)
function case_eof()
    nx, ny, c₀, λ = 4, 26, 1e-4, 3.0
    wall(i, j) = j == 1 || j == ny
    sim = Simulation(D2Q9(), (nx, ny); T = Float64, collision = TRT(ν = 1 / 6), solid = wall,
                     force = zeros(nx, ny, 2))
    a = ScalarField(sim; κ = 0.05, reference = c₀, initial = (i, j) -> c₀ * (1 + 0.1 * sin(2π * i / nx)))
    b = ScalarField(sim; κ = 0.04, reference = c₀, initial = c₀)
    p = PoissonSolver(sim; ε = 2λ^2 * c₀, wall_value = 1.0)
    sys = NernstPlanckPoisson(sim, (a => 1, b => -1), p; applied_field = (0.05, 0.0))
    step!(sys, 300)
    return snapshot(sys)
end

# (b) 流れなし、poisson_interval = 3、tol を与える
function case_interval()
    n = 18
    wall(i, j) = j == 1 || j == n
    ion() = ScalarField(D2Q5(), (1, n); κ = 0.05, T = Float64, solid = wall, initial = 1e-3)
    a, b = ion(), ion()
    p = PoissonSolver(a; ε = 0.02, wall_value = (i, j) -> j == 1 ? 1.0 : 0.0)
    sys = NernstPlanckPoisson((a => 1, b => -1), p; poisson_interval = 3, tol = 1e-12)
    step!(sys, 100)
    return snapshot(sys)
end

# (c) 表面電荷の壁(壁の値なし: 特異な問題)、Float32、流れあり
function case_flux()
    nx, ny, c₀, σ = 8, 18, 1e-3, 2e-5
    wall(i, j) = j == 1 || j == ny
    sim = Simulation(D2Q9(), (nx, ny); T = Float32, collision = TRT(ν = 0.1), solid = wall,
                     force = zeros(Float32, nx, ny, 2))
    a = ScalarField(sim; κ = 0.1, reference = c₀, initial = (i, j) -> c₀ * (1 + 0.1 * sin(2π * i / nx)))
    b = ScalarField(sim; κ = 0.08, Λ = 1 / 4, reference = c₀,
                    initial = (i, j) -> c₀ * (1 + 0.1 * sin(2π * i / nx)) + 2σ / (ny - 2))
    p = PoissonSolver(sim; ε = 0.05, wall_flux = σ)
    sys = NernstPlanckPoisson(sim, (a => 1, b => -1), p; applied_field = (0.02, 0.0))
    step!(sys, 200)
    return snapshot(sys)
end

# (d) 3次元: 帯電した球のまわり(壁の距離つき)、Float32、流れあり
function case_sphere()
    n, c₀ = 12, 1e-3
    sim = Simulation(D3Q19(), (n, n, n); T = Float32, collision = TRT(ν = 0.1),
                     shape = Sphere((n / 2 + 0.3, n / 2 + 0.1, n / 2 - 0.2), n / 5),
                     force = zeros(Float32, n, n, n, 3))
    a = ScalarField(sim; κ = 0.05, reference = c₀, initial = c₀)
    b = ScalarField(sim; κ = 0.05, reference = c₀, initial = c₀)
    p = PoissonSolver(sim; ε = 0.03, wall_value = 0.5)
    sys = NernstPlanckPoisson(sim, (a => 1, b => -1), p; applied_field = (0.01, 0.0, 0.0))
    step!(sys, 60)
    return snapshot(sys)
end

results = Dict("eof" => case_eof(), "interval" => case_interval(), "flux" => case_flux(),
               "sphere" => case_sphere())
````

## 保存、または比較

````@example 47_pluggable_poisson
if isfile(REFERENCE)
    ref = deserialize(REFERENCE)
    for (name, r) in sort(collect(results); by = first)
        for (key, v) in sort(collect(r); by = first)
            same = isequal(v, ref[name][key])
            println(rpad(name, 9), rpad(key, 10), same ? "identical" : "DIFFERENT")
        end
    end
    identical = all(isequal(results[name][key], ref[name][key]) for name in keys(results) for key in keys(results[name]))
    println("all identical: ", identical)
else
    mkpath(dirname(REFERENCE))
    serialize(REFERENCE, results)
    println("saved the reference to ", basename(REFERENCE))
end
````

## PoissonSolver を使わない自作のソルバーとの比較

docs の Poisson のページの例(`PlatesPoisson`: 2枚の平板の間の電位を、`PoissonSolver` と同じ
離散化の三重対角の連立方程式として直接解く)で NPP を動かし、`PoissonSolver`(tol = 1e-13)で
動かした同じ系と比べる。定義はテスト(test/electrokinetics.jl)と同じ。

````@example 47_pluggable_poisson
struct PlatesPoisson{T} <: AbstractPoissonSolver{2,T}
    n::Int
    ε::Float64
    ψlo::Float64
    ψhi::Float64
end
PlatesPoisson(n; T = Float64, ε = 1.0, ψlo = 0.0, ψhi = 0.0) = PlatesPoisson{T}(n, ε, ψlo, ψhi)
Base.size(s::PlatesPoisson) = (1, s.n)
LatticeBoltzmann.issolid(s::PlatesPoisson) = [j == 1 || j == s.n for i in 1:1, j in 1:s.n]
function LatticeBoltzmann.solve_poisson!(s::PlatesPoisson, ψ, f)
    n = s.n
    b = Float64.(Array(f)[1, 2:n-1]) ./ s.ε        # the fluid nodes 2:n-1
    b[1] += 2s.ψlo                                   # halfway walls: ψ_w / (1/2)
    b[end] += 2s.ψhi
    d = fill(2.0, n - 2); d[1] = d[end] = 3.0        # -ψ[j-1] + d[j] ψ[j] - ψ[j+1] = b[j]
    for j in 2:n-2                                   # Thomas algorithm (off-diagonals -1)
        w = 1 / d[j-1]
        d[j] -= w
        b[j] += w * b[j-1]
    end
    x = similar(b)
    x[end] = b[end] / d[end]
    for j in n-3:-1:1
        x[j] = (b[j] + x[j+1]) / d[j]
    end
    copyto!(ψ, reshape(eltype(ψ).([s.ψlo; x; s.ψhi]), 1, n))
    return (; converged = true, residual = 0.0)
end
function LatticeBoltzmann.electric_field!(E, s::PlatesPoisson, ψ)
    p, n = Array(ψ)[1, :], s.n
    Eh = zeros(eltype(E), 1, n, 2)                   # E_x = 0, and zero on the walls
    for j in 2:n-1
        Eh[1, j, 2] = j == 2     ? (3p[2] - 4p[3] + p[4]) / 2 :          # one-sided next to the walls
                      j == n - 1 ? -(3p[n-1] - 4p[n-2] + p[n-3]) / 2 :
                                   -(p[j+1] - p[j-1]) / 2
    end
    return copyto!(E, Eh)
end

function plates_case(solver; kwargs...)
    n, c₀ = 26, 1e-3
    plates(i, j) = j == 1 || j == n
    ion() = ScalarField(D2Q5(), (1, n); κ = 0.05, T = Float64, solid = plates, initial = c₀)
    a, b = ion(), ion()
    sys = NernstPlanckPoisson((a => 1, b => -1), solver(a, n); kwargs...)
    step!(sys, 500)
    return sys
end
ε_plates = 2 * 3.0^2 * 1e-3
ref_plates = plates_case((a, n) -> PoissonSolver(a; ε = ε_plates, wall_value = (i, j) -> j == 1 ? 1.0 : 0.0);
                         tol = 1e-13)
own_plates = plates_case((a, n) -> PlatesPoisson(n; ε = ε_plates, ψlo = 1.0))
relmax(x, y) = maximum(abs, x .- y) / maximum(abs, y)
println("ψ: ", relmax(potential(own_plates), potential(ref_plates)),
        "  E: ", relmax(electric_field(own_plates), electric_field(ref_plates)),
        "  c₊: ", relmax(scalar(own_plates.ions[1]), scalar(ref_plates.ions[1])),
        "  c₋: ", relmax(scalar(own_plates.ions[2]), scalar(ref_plates.ions[2])))
````

## 結果(Apple M2、2026-12-14)

- 変更の前(origin/main、7bc817f)で保存した結果と、変更の後の結果を比べると、4つの計算
  (eof、interval、flux、sphere)のすべての配列と統計(ψ、E、ρe、濃度、流速、`poisson_stats`、
  `max_speed`)が `isequal` で一致した(`all identical: true`)。Float32 と 3次元の球を含む。
- `PlatesPoisson`(PoissonSolver を使わない)と `PoissonSolver`(tol = 1e-13)の差は、500 ステップの後で
  相対的に ψ 4.4e-15、E 1.2e-14、c₊ 1.9e-15、c₋ 2.7e-15。丸めの大きさで、自作のソルバーの経路
  (ホストの配列への写し、`tol` を受け取らない、統計に `iterations` と `background` がない)で NPP が動く。

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

