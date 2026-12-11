using LatticeBoltzmann
using Test

# 旧実装のテストはタグ v0.1.0 にある。新しいテストは src/ への移行に合わせて追加する。
@testset "LatticeBoltzmann.jl" begin
    @test LatticeBoltzmann isa Module
end
