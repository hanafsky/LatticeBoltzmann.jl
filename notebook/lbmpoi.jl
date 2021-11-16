using LatticeBoltzmann

S0 = fill(Status2D(1,0,0),21,21)
vset = D2Q9()
F = equilirium(S0,vset)
