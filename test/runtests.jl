using LatticeBoltzmann
using Test

@testset "LatticeBoltzmann.jl" begin
    # @info Status test
    # s = Status1D(1,2)
    # @test get_ρ(s) == 1
    # @test get_u(s) == 2
    # s2 = Status2D(1,2,3)
    # @test get_ρ(s2) == 1
    # @test get_u(s2) == 2
    # @test get_v(s2) == 3
    # s3 = Status3D(1,2,3,4)
    # @test get_ρ(s3) == 1
    # @test get_u(s3) == 2
    # @test get_v(s3) == 3
    # @test get_w(s3) == 4
    @info "Velocities set test"
    vset1d = D1Q3()
    @test sum(vset1d.weight) ≈ 1.0
    vset2d = D2Q9()
    @test sum(vset2d.weight) ≈ 1.0
    vset3d1 = D3Q15()
    @test sum(vset3d1.weight) ≈ 1.0
    vset3d2 = D3Q19()
    @test sum(vset3d2.weight) ≈ 1.0
    @info "test of update! function"
    S1 = [Status1D(0,0),Status1D(0,0),Status1D(0,0)]
    # @info S1
    F1 = [1/6 1/6 1/6;
          1/6 1/6 1/6;
          2/3 2/3 2/3]
    update!(S1,F1,vset1d)
    # @info S1
    @test S1 == [Status1D(1.0,0.0),Status1D(1.0,0.0),Status1D(1.0,0.0)]
    # S2 = 
    


    
end
