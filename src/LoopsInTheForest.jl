module LoopsInTheForest

using ArraysOfArrays
using CommonSolve
using ComponentArrays
using ForwardDiff
using HCubature
using DataInterpolations
using Integrals
using SciMLBase
using StatsBase: mad, median
using Reexport
using DynamicPPL
using Distributions
using Turing
using OptimizationOptimJL: LBFGS
using Roots
using LaTeXStrings
using ProgressMeter

@reexport using SciMLBase

include("Globals.jl")
export AbstractCorrelation, AbstractDiagram, AbstractModel, CombinedD, D₊_EdS, P13, P13μ,
    P22μ, PowerSpectrum, SPTδδ, SPTδθ, SPTθθ, δδ, δθ, θθ

include("OneLoopSPT.jl")
export OneLoopBatchProblem, OneLoopIntegration, OneLoopProblem, OneLoopSolution

include("OneDimProjection.jl")
export OneDimProjBatchProblem, OneDimProjProblem, OneDimProjSolution

# Utility functions: variance, rescaling, domains
include("Utilities.jl")
export latex, σ2, σ2_d, fishermatrix

# Interpolation of batch solutions
include("Interpolation.jl")
export LogSpline

# Lyman-α Forest EFT
include("LymanEFT.jl")
export HCDContaminants, LymanBiasParameters, MetalContaminants, flux𝐏, flux𝐏_model

# DynamicPPL models, priors and likelihood evaluations
include("LymanForestModels.jl")
export LymanDataModel, LymanFluxInput, default_prior, generate_model_params,
    model_1D𝐏, model_bias, model_flux𝐏, model_hcds, model_hcds_off, model_lin𝐏,
    model_metals, model_metals_off, prior_bias, prior_hcds, prior_metals

# Lyman-α constraints from WDM bounds
include("LymanWDMConstraints.jl")

# Scanning of parameter space
include("ParameterScan.jl")
export GridScan, ScanPoint, LineScan, extract

end # module LoopsInTheForest
