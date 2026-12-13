```@meta
CurrentModule = LatticeBoltzmann
```

# Boundaries and geometry

The edges of the domain are periodic unless something else is set. Walls are made of
solid nodes with halfway bounce-back, and a wall can move. Curved walls are placed at
their true position by interpolated bounce-back, using a signed distance function or a
triangle mesh (STL, or a CAD export from [build123d](https://github.com/gumyr/build123d)).
Open boundaries prescribe a velocity (inlet) or a density (outlet), and a sponge layer
damps waves near an outlet. A porous medium is modelled by a Brinkman drag term.

## Grid

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["geometry/grid.jl"]
Private = false
```

## Shapes from signed distance functions

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["geometry/sdf.jl", "geometry/links.jl"]
Private = false
```

## Triangle meshes (STL)

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["geometry/stl.jl"]
Private = false
```

## CAD geometry

The exchange format written by `python/lbm_export.py` is specified in `docs/geom_json.md`
in the repository (in Japanese).

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["geometry/cad.jl"]
Private = false
```

## Sponge layers

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["sponge.jl"]
Private = false
```

## Porous media (Brinkman)

```@autodocs
Modules = [LatticeBoltzmann]
Pages = ["porosity.jl"]
Private = false
```
