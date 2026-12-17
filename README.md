# LoopsInTheForest.jl
![Research Software](https://img.shields.io/badge/Research_Software-green?style=for-the-badge&logo=julia&label=Julia)
[![Documentation](https://img.shields.io/badge/Documentation-blue?style=for-the-badge)](https://klocke.science/projects/LoopsInTheForest.jl/)
[![code style: runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black?style=for-the-badge)](https://github.com/fredrikekre/Runic.jl)
[![Citation File Format](https://img.shields.io/badge/Citation_File_Format-CFF-blue?style=for-the-badge)](CITATION.cff)

Package for computing the matter power spectrum at 1-loop level, as well as code to compute the 1D Lyman-α flux power spectrum in an EFT approach.

- 1-loop SPT matter power spectrum
- Projection onto the 1D Lyman-α flux power spectrum with EFT bias/contaminant modeling
- Bayesian inference (Turing/DynamicPPL) and parameter scanning utilities

Requires Julia ≥ 1.13. This package is provided as-is with no guarantee that it will be maintained in the long term.

## Installation
Since this is not a registered Julia Package, please install manually using
```julia
using Pkg
Pkg.add(url="https://codeberg.org/taaem/LoopsInTheForest.jl")
```

## Usage
The documentation can be found on the authors website under https://klocke.science/projects/LoopsInTheForest.jl

## Citation
If you use this package in your research, please cite:
```bibtex
@article{Klocke:2026euo,
    author = "Klocke, Tim-Leon and Bringmann, Torsten and Garny, Mathias",
    title = "{What would it take to robustly identify deviations from cold dark matter in the Lyman-$\alpha$ forest?}",
    eprint = "2612.02564",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.CO",
    reportNumber = "TUM-HEP-1623/26",
    month = "12",
    year = "2026"
}
```
See [`CITATION.cff`](CITATION.cff) for machine-readable citation metadata.

## License
MIT
