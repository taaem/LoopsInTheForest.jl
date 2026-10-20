# ============================================================================ #
# Integration Settings
# ============================================================================ #

"""Default minimum wave number for integration (h/Mpc)."""
const DEFAULT_Q_MIN = 1.0e-4

"""Default maximum wave number for integration (h/Mpc)."""
const DEFAULT_Q_MAX = 100

"""Default relative tolerance for numerical integration."""
const DEFAULT_ϵ_REL = 1.0e-5

"""Default absolute tolerance for numerical integration."""
const DEFAULT_ϵ_ABS = 1.0e-10

# ============================================================================ #
# Diagram Type Hierarchy
# ============================================================================ #

"""Abstract base type for perturbation theory diagrams."""
abstract type AbstractDiagram end

"""
    P13µDiag

One-loop P13 diagram (angle-dependent, not μ-integrated).
"""
struct P13µDiag <: AbstractDiagram end

"""
    P13Diag

One-loop P13 diagram (μ-integrated, IR-safe).
"""
struct P13Diag <: AbstractDiagram end

"""
    P22µDiag

One-loop P22 diagram (angle-dependent, not μ-integrated).

Note: Results for non-standard cosmologies may be inaccurate due to numerical issues.
"""
struct P22µDiag <: AbstractDiagram end

"""
    CombinedDiag

Combined P13 + P22 (angle-dependent, not μ-integrated) diagram for full one-loop calculation.

Note: Results for non-standard cosmologies may be inaccurate due to numerical issues.
"""
struct CombinedDiag <: AbstractDiagram end

"""
    CombinedIRSafeDiag

IR-Safe Combined P13 + P22 (angle-dependent, not μ-integrated) diagram for full one-loop calculation.
The default and (probably) safe choice for most applications.
"""
struct CombinedIRSafeDiag <: AbstractDiagram end

# Diagram instances
const P13μ = P13µDiag()
const P13 = P13Diag()
const P22μ = P22µDiag()
const CombinedD = CombinedDiag()
const CombinedIRSafeD = CombinedIRSafeDiag()

# Pretty printing for diagrams
Base.show(io::IO, ::P13µDiag) = print(io, "P13μ")
Base.show(io::IO, ::P13Diag) = print(io, "P13")
Base.show(io::IO, ::P22µDiag) = print(io, "P22μ")
Base.show(io::IO, ::CombinedDiag) = print(io, "CombinedDiagram")
Base.show(io::IO, ::CombinedIRSafeDiag) = print(io, "CombinedIRSafeDiagram")

# ============================================================================ #
# Correlation Type Hierarchy
# ============================================================================ #

"""Abstract base type for correlation functions."""
abstract type AbstractCorrelation end

"""Density-density correlation ⟨δδ⟩ power spectrum."""
struct δδCorr <: AbstractCorrelation end

"""Density-velocity correlation ⟨δθ⟩ power spectrum."""
struct δθCorr <: AbstractCorrelation end

"""Velocity-velocity correlation ⟨θθ⟩ power spectrum."""
struct θθCorr <: AbstractCorrelation end

# Correlation instances
const δδ = δδCorr()
const δθ = δθCorr()
const θθ = θθCorr()

# Pretty printing for correlations
Base.show(io::IO, ::δδCorr) = print(io, "δδ")
Base.show(io::IO, ::δθCorr) = print(io, "δθ")
Base.show(io::IO, ::θθCorr) = print(io, "θθ")

# ============================================================================ #
# Model Type Hierarchy
# ============================================================================ #
abstract type AbstractModel end

"""Pure SPT: δ, θ correlations, no bias."""
struct SPTModel{C <: AbstractCorrelation} <: AbstractModel end
const SPTδδ = SPTModel{δδCorr}()
const SPTδθ = SPTModel{δθCorr}()
const SPTθθ = SPTModel{θθCorr}()

# Pretty printing for models
Base.show(io::IO, ::SPTModel{δδCorr}) = print(io, "SPT(δδ)")
Base.show(io::IO, ::SPTModel{δθCorr}) = print(io, "SPT(δθ)")
Base.show(io::IO, ::SPTModel{θθCorr}) = print(io, "SPT(θθ)")

# ============================================================================ #
# EFT Parameter Supertype
# ============================================================================ #

abstract type ModelParameters end

# ============================================================================ #
# LymanWDM Parameter Supertype
# ============================================================================ #

abstract type LymanWDMConstraintType end

# ============================================================================ #
# Parameter Scan Supertype
# ============================================================================ #

abstract type ScanType end

# ============================================================================ #
# EFT Constants
# ============================================================================ #

# Pivot redshift for the EFT expansion
const Z_PIVOT = 3.0

# Pivot redshift for the HCD evolution
const HCD_Z_PIVOT = 2.0

# ============================================================================ #
# Utility Functions
# ============================================================================ #

"""
    _vec(x)

Ensure input is a vector (internal utility).

# Performance Note
Type-stable for both scalar and vector inputs.
"""
_vec(x::AbstractVector) = x
_vec(x) = [x]

"""
    _tuple(x)

Ensure input is a tuple (internal utility).
"""
_tuple(x::Tuple) = x
_tuple(x::AbstractArray) = tuple(x...)
_tuple(x) = (x,)
