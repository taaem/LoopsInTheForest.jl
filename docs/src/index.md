```@meta
CurrentModule = LoopsInTheForest
```

# LoopsInTheForest

_Easily compute the 1D Lyman-α flux power spectrum at 1-loop in SPT._

!!! danger
    This software comes as-is, with no guarantee that it will work in the future or be maintained long term.

## Package Features
- 1-loop SPT matter power spectrum
- Projection onto the 1D Lyman-α flux power spectrum with EFT bias/contaminant modeling
- Bayesian inference (Turing/DynamicPPL) and parameter scanning utilities

!!! compat
    This has only been tested for Julia ≥ 1.13.
  
## Citation
If you use this package in your research, please cite [Klocke:2026euo](@citet):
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

## License
MIT

## Contents
```@contents
Pages = [
  "getting-started.md",
  "api.md"
]
Depth = 1
```
