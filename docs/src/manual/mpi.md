```@meta
CurrentModule = LatticeBoltzmann
```

# MPI

Loading [MPI.jl](https://github.com/JuliaParallel/MPI.jl) enables a package extension.
[`DistributedSimulation`](@ref) takes the same arguments as [`Simulation`](@ref), splits
the global lattice into rectangular blocks, and exchanges only the distributions that
cross a block face. The functions that define the setup are called with global indices.

```julia
# poiseuille_mpi.jl
using MPI, LatticeBoltzmann
MPI.Init()

nx, ny = 64, 18
sim = DistributedSimulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.1), force = (1e-5, 0),
                            solid = (i, j) -> j == 1 || j == ny)
step!(sim, 10_000)
u = gather(velocity, sim)   # the global array on rank 0, `nothing` on the other ranks
```

Run it with the `mpiexec` that MPI.jl provides (`MPI.mpiexec()`):

```
mpiexec -n 4 julia -t 1 --project poiseuille_mpi.jl
```

The distributed flow fields match those of a single `Simulation` bit for bit; the force
on a body (`wall_force`) is summed over the ranks and can differ by rounding errors.
Open boundaries, sponge layers, porosity, Smagorinsky, per-node body forces (given with
global indices) and interpolated bounce-back on signed-distance shapes are supported. Not supported yet: GPU backends, WALE, and
triangle-mesh or CAD shapes.

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["distributed.jl"]
Private = false
```
