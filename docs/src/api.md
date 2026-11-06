# Public API

```@contents
Pages = ["api.md"]
Depth = 2:3
```

## List of Functions

```@index
```

```@meta
CurrentModule = LoopsInTheForest
```

## 1-Loop SPT Calculations

```@docs
OneLoopIntegration
OneLoopProblem
OneLoopBatchProblem
OneLoopSolution
CombinedIRSafeDiag
CombinedDiag
P13Diag
P13μDiag
P22μDiag
solve(::OneLoopProblem{T}) where {T <: Real}
solve(::OneLoopBatchProblem{T}) where {T}
```

## 1D Projection of 3D Power Spectrum

```@docs
OneDimProjProblem
OneDimProjBatchProblem
OneDimProjSolution
solve(::OneDimProjProblem)
solve(::OneDimProjBatchProblem)
```

## EFT and Contaminants of the 1D Flux Power Spectrum

```@docs
LymanBiasParameters
MetalContaminants
HCDContaminants
flux𝐏_model
flux𝐏
```

## Probabilistic Models and More

```@docs
LymanOneLoopProjectionSettings
LymanRedshiftMapping
LymanDataModel
LymanFluxInput
default_prior
generate_model_params
model_bias
model_metals
model_metals_off
model_hcds
model_hcds_off
model_lin𝐏
model_1D𝐏
model_flux𝐏
```

## WDM Constraints

```@docs
HalfModeConstraint
δAConstraint
calibrate
constraint
```

## Scanning Utilities

```@docs
ScanPoint
LymanWDMExclusion
GridScan
LineScan
WDMConstraintGridScan
extract
```

## Various Other Things

```@docs
LogLogInterpolation
fishermatrix
AbstractFisher
HessianFisher
GaussNewtonFisher
gaussian_forward
latex
lin𝐏_σ²
lin𝐏_σ²d
```
