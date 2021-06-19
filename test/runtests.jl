using LatticeBoltzmann
using Test

@testset "LatticeBoltzmann.jl" begin
    s = Status1D(1,2)
    @test get_ρ(s) == 1
    @test get_u(s) == 2
    s2 = Status2D(1,2,3)
    @test get_ρ(s2) == 1
    @test get_u(s2) == 2
    @test get_v(s2) == 3
    s3 = Status3D(1,2,3,4)
    @test get_ρ(s3) == 1
    @test get_u(s3) == 2
    @test get_v(s3) == 3
    @test get_w(s3) == 4
end
