using LatticeBoltzmann
using Documenter

DocMeta.setdocmeta!(LatticeBoltzmann, :DocTestSetup, :(using LatticeBoltzmann); recursive = true)

makedocs(;
    modules = [LatticeBoltzmann],
    authors = "hanafsky and contributors",
    repo = Remotes.GitHub("hanafsky", "LatticeBoltzmann.jl"),
    sitename = "LatticeBoltzmann.jl",
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://hanafsky.com/LatticeBoltzmann.jl",
        edit_link = "main",
        # assets/logo.svg and assets/logo-dark.svg are picked up by Documenter itself
        assets = ["assets/favicon.ico"],
    ),
    pages = [
        "Home" => "index.md",
        "Getting started" => "getting_started.md",
        "Tutorials" => [
            "From build123d to a flow simulation" => "tutorials/cad_to_flow.md",
            "From build123d to heat transfer" => "tutorials/cad_to_heat.md",
            "A heat sink on a chip" => "tutorials/heat_sink.md",
            "A branching pipe: pulsating inflow and forces" => "tutorials/branching_pipe.md",
            "From an optimized design back to CAD" => "tutorials/optimization_to_cad.md",
            "Cylinder in a channel" => "tutorials/cylinder_benchmark.md",
            "Three dimensions and GPUs" => "tutorials/three_d_gpu.md",
            "Permeability of a porous medium" => "tutorials/permeability.md",
            "Complex geometries: troubleshooting" => "tutorials/complex_geometry.md",
        ],
        "Manual" => [
            "Lattices and collision operators" => "manual/lattices_collision.md",
            "Choosing a collision operator" => "manual/choosing_collision.md",
            "Boundaries and geometry" => "manual/boundaries_geometry.md",
            "Local grid refinement" => "manual/refinement.md",
            "Visualization with Makie" => "manual/visualization.md",
            "Visualization with Plots.jl" => "manual/visualization_plots.md",
            "GPU backends" => "manual/gpu.md",
            "MPI" => "manual/mpi.md",
            "Performance" => "manual/performance.md",
            "Two-phase flow" => "manual/twophase.md",
            "Heat transfer" => "manual/heat_transfer.md",
            "Adjoint and optimization" => "manual/adjoint_optimization.md",
            "Learned closures" => "manual/learned_closure.md",
            "Physical units" => "manual/units.md",
            "Poisson equation" => "manual/poisson.md",
            "Electrokinetics (Nernst–Planck–Poisson)" => "manual/electrokinetics.md",
            "Troubleshooting" => "manual/troubleshooting.md",
        ],
        # Three pages: together they are over the HTML size threshold of Documenter (200 KiB per page).
        "API reference" => "api.md",
        "API reference: Poisson equation and electrokinetics" => "api_electrokinetics.md",
        "Internals" => "internals.md",
    ],
    # Report docstrings of exported names that are not included on any page, but do
    # not fail the build on them yet: most docstrings are still being translated (#93).
    # (Exported names without any docstring are not reported by `checkdocs`.)
    # The existing docstrings also contain `@ref` links that may not resolve yet.
    checkdocs = :exports,
    warnonly = [:missing_docs, :cross_references],
)

deploydocs(;
    repo = "github.com/hanafsky/LatticeBoltzmann.jl",
    devbranch = "main",
    push_preview = false,
)
