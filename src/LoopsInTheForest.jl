module LoopsInTheForest

# General packages
using ArraysOfArrays
using CommonSolve
using ComponentArrays
using CurveFit
using FastInterpolations
using ForwardDiff
using HCubature
using Integrals
using LinearAlgebra
using SciMLBase
using Reexport
using Roots
# Turing and probabilistic programming
using DynamicPPL
using Distributions
using Turing
using OptimizationOptimJL: LBFGS
# Helper and utility packages
using LaTeXStrings
using ProgressMeter

@reexport using SciMLBase

include("Globals.jl")
export CombinedD, CombinedDiag, CombinedIRSafeD, CombinedIRSafeDiag, P13, P13Diag, P13µDiag,
    P13μ, P22µDiag, P22μ, SPTδδ, SPTδθ, SPTθθ, δδ, δθ, θθ

include("OneLoopSPT.jl")
export OneLoopBatchProblem, OneLoopIntegration, OneLoopProblem, OneLoopSolution

include("OneDimProjection.jl")
export OneDimProjBatchProblem, OneDimProjProblem, OneDimProjSolution

# Interpolation of batch solutions
include("Interpolation.jl")
export LogLogInterpolation

# Lyman-α Forest EFT
include("LymanEFT.jl")
export HCDContaminants, LymanBiasParameters, MetalContaminants, flux𝐏, flux𝐏_model

# DynamicPPL models, priors and likelihood evaluations
include("LymanForestModels.jl")
export LymanDataModel, LymanFluxInput, LymanOneLoopProjectionSettings, LymanRedshiftMapping,
    default_prior, generate_model_params, model_1D𝐏, model_bias, model_flux𝐏, model_hcds,
    model_hcds_off, model_lin𝐏, model_metals, model_metals_off

# Lyman-α constraints from WDM bounds
include("LymanWDMConstraints.jl")
export HalfModeConstraint, LymanWDMConstraintType, LymanWDMExclusion, calibrate, constraint,
    δAConstraint

# Scanning of parameter space
include("ParameterScan.jl")
export GridScan, LineScan, ScanPoint, WDMConstraintGridScan, extract

# Utility functions: variance, rescaling, domains
include("Utilities.jl")
export AbstractFisher, HessianFisher, GaussNewtonFisher, fishermatrix, latex, lin𝐏_σ², lin𝐏_σ²d

end # module LoopsInTheForest
