using LatticeBoltzmann
using Documenter

DocMeta.setdocmeta!(LatticeBoltzmann, :DocTestSetup, :(using LatticeBoltzmann); recursive=true)

makedocs(;
    modules=[LatticeBoltzmann],
    authors="hanafsky <kei.hanafusa@gmail.com> and contributors",
    repo="https://github.com/hanafsky/LatticeBoltzmann.jl/blob/{commit}{path}#{line}",
    sitename="LatticeBoltzmann.jl",
    format=Documenter.HTML(;
        prettyurls=get(ENV, "CI", "false") == "true",
        canonical="https://hanafsky.github.io/LatticeBoltzmann.jl",
        assets=String[],
    ),
    pages=[
        "Home" => "index.md",
    ],
)

deploydocs(;
    repo="github.com/hanafsky/LatticeBoltzmann.jl",
)
