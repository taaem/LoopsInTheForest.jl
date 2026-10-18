using LoopsInTheForest
using Documenter

DocMeta.setdocmeta!(LoopsInTheForest, :DocTestSetup, :(using LoopsInTheForest); recursive = true)


makedocs(;
    modules = [LoopsInTheForest],
    authors = "Tim-Leon Klocke <t.l.klocke@fys.uio.no>",
    sitename = "LoopsInTheForest.jl",
    repo = Remotes.URL(
        "https://codeberg.org/taaem/LoopsInTheForest.jl/src/branch/{commit}/{path}",
        "https://codeberg.org/taaem/LoopsInTheForest.jl",
    ),
    format = Documenter.HTML(;
        canonical = "https://klocke.science/projects/LoopsInTheForest.jl",
        edit_link = "main",
        assets = ["assets/favicon.ico"],
    ),
    pages = [
        "Home" => "index.md",
        "Getting Started" => "getting-started.md",
        "API" => "api.md",
    ],
    checkdocs = :exports,
)
