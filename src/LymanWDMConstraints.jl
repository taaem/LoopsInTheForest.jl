calibrate(T::Type{<:LymanWDMConstraintType}) = error("Constraint calibration not implemented for $T")
constraint(T::LymanWDMConstraintType) = error("Constraint calculation not implemented for $T")

"""
    LymanWDMExclusion{T, C}

A struct that represents the exclusion of a WDM model based on a given constraint.

# Fields
- `constraint::C`: The WDM constraint type.
- `isexcluded::Bool`: A boolean indicating whether the WDM model is excluded by the constraint.
- `m::T`: The corresponding WDM mass in keV (see arXiv:2112.09105 [astro-ph.CO]).
"""
struct LymanWDMExclusion{T <: Real, C <: LymanWDMConstraintType}
    constraint::C
    isexcluded::Bool
    m::T # [keV]
end

Base.show(io::IO, e::LymanWDMExclusion{T, C}) where {T, C} = print(io, "LymanWDMExclusion{", T, "}(constraint = ", nameof(C), ", isexcluded = ", e.isexcluded, ", m = ", e.m, " keV)")

"""
    HalfModeConstraint{T <: Real}

A struct that represents a WDM constraint based on the half-mode analysis.
"""
struct HalfModeConstraint{T <: Real} <: LymanWDMConstraintType
    m::T # [keV]
    α::T # [Mpc / h]
    Ω::T # [dimensionless]
    h::T # [dimensionless]
end
HalfModeConstraint(m, Ω, h) = HalfModeConstraint(m, αWDM(m, Ω, h), Ω, h)

# Helper functions

T²WDM(k, α, ν = 1.12) = (1 + (α * k)^(2 * ν))^(-10 / ν)
kWDMHalfMode(α, ν = 1.12) = 1 / α * (2^(ν / 10) - 1)^(1 / (2ν))
αWDM(m, Ω, h) = 0.049 * m^(-1.11) * (Ω / 0.25)^0.11 * (h / 0.7)^1.22
mWDM(α, Ω, h) = (0.049 * (Ω / 0.25)^0.11 * (h / 0.7)^1.22 / α)^(1 / 1.11)

@doc raw"""
    constraint(constraint::HalfModeConstraint, T²;
        m_min = 1.0e-3, m_max = 1.0e3,
        nₖ = 100, k_min = kWDMHalfMode(αWDM(m_min, constraint.Ω, constraint.h))
    )

Find if a T² violates the WDM constraint using the half-mode analysis, that returns `LymanWDMExclusion(true, m_WDM)` if the corresponding $m_\mathrm{WDM} \leq m^\mathrm{bound}_\mathrm{WDM}$
```math
m_\mathrm{WDM}: T^2_\mathrm{WDM}(k) \leq T² ∀ k <= k_{1/2}\text{ with } k_{1/2} = \frac{1}{α} * \left(2^{ν / 10} - 1\right)^{1/2ν}
```
"""
function constraint(
        c::HalfModeConstraint; T²,
        m_min = 1.0e-3, m_max = 1.0e3,
        nₖ = 100, k_min = kWDMHalfMode(αWDM(m_min, c.Ω, c.h)), k_max = Inf
    )
    @assert k_min <= kWDMHalfMode(αWDM(m_min, c.Ω, c.h)) "m_min is too small for the given k_min"

    # Define a function to compute the slack for a given WDM mass
    function violation(m)
        α = αWDM(m, c.Ω, c.h)

        k = min(kWDMHalfMode(α), k_max)
        k < k_min && return -Inf

        ks = logrange(k_min, k; length = nₖ)
        return minimum(@. T²(ks) - T²WDM(ks, α))
    end

    # Early exit if the constraint is trivially satisfied or violated
    violation(m_min) < 0 && return LymanWDMExclusion(c, true, 0.0)   # excluded even for the weakest suppression
    violation(m_max) >= 0 && return LymanWDMExclusion(c, false, Inf)   # not excluded even for the strongest

    # Bisect to find m such that slack(m) = 0, i.e., the boundary of exclusion
    m⭐ = find_zero(violation, [m_min, m_max], Bisection())

    # Return the exclusion result
    return LymanWDMExclusion(c, m⭐ <= c.m, m⭐)
end

"""
    δAConstraint{T, C}

A struct that represents a WDM constraint based on the δA analysis.
"""
struct δAConstraint{T, C} <: LymanWDMConstraintType
    m::T
    calibration::C
end

δAConstraint(m, lin𝐏, Ω, h; ks = δA_ks()) = δAConstraint(m, calibrate(δAConstraint, lin𝐏, Ω, h; ks = ks))

# Helper functions

δA_ks(nₖ = 100, k_min = 0.5, k_max = 20) = range(k_min, k_max; length = nₖ)
function δA_lin1D𝐏(ks, 𝐏; q_max = DEFAULT_Q_MAX)
    prob = OneDimProjBatchProblem(ks, [𝐏]; models = (SPTδδ,), qmax = q_max, filterscale = Inf)
    sol = solve(prob)
    return sol.u[1]
end
δAWDM(m, a = 0.11, b = 1.59, c = -1.49) = (1 + a * m^b)^c
mδA(δA, a = 0.11, b = 1.59, c = -1.49) = (((δA)^(1 / c) - 1) / a)^(1 / b)
δA(ks, 𝐏, 𝐏_ref_vals::AbstractVector) = 1 - mean(@. 𝐏(ks) / 𝐏_ref_vals)

"""
    calibrate(::Type{δAConstraint}, lin𝐏, Ω, h; ks = δA_ks())

Calibrate the δA constraint for a given linear power spectrum `lin𝐏`, cosmological parameters `Ω` and `h`, and a range of wave numbers `ks`.
Returns a calibration object containing the linear power spectrum, the 1D linear power spectrum, the wave numbers, the δA values, and the conversion parameters for the δA to WDM mass relation.
"""
function calibrate(::Type{δAConstraint}, lin𝐏, Ω, h; ks = δA_ks())
    lin1D𝐏 = δA_lin1D𝐏(ks, lin𝐏)
    mrange = logrange(1.0e-2, 1.0e3, length = 20)
    αrange = αWDM.(mrange, Ω, h)

    lin𝐏s = [LogLogInterpolation(lin𝐏.x, T²WDM.(lin𝐏.x, α) .* lin𝐏.y) for α in αrange]
    δAs = [δA(ks, δA_lin1D𝐏(ks, _lin𝐏), lin1D𝐏.(ks)) for _lin𝐏 in lin𝐏s]

    # Recalibrate the m -> δA relation to the given lin1D𝐏
    prob = NonlinearCurveFitProblem(
        (p, m) -> δAWDM.(m, exp(p[1]), p[2], p[3]), [log(0.11), 1.6, -1.5],
        mrange, δAs
    )
    sol = solve(prob)

    return (; lin𝐏, lin1D𝐏 = lin1D𝐏.(ks), ks, mrange, δAs, conversion = (exp(sol.u[1]), sol.u[2], sol.u[3]))
end

@doc raw"""
    constraint(c::δAConstraint; T²)

Find if a T² violates the WDM constraint using the δA analysis, that returns `LymanWDMExclusion(true, m_WDM)` if the corresponding $m_\mathrm{WDM} \leq m^\mathrm{bound}_\mathrm{WDM}$
```math
m_\mathrm{WDM}: \delta A(T^2) \leq \delta A_\mathrm{WDM}(m_\mathrm{WDM}) \text{ with } \delta A(T^2) = 1 - \left\langle \frac{P^\mathrm{lin}_\mathrm{1D}(k_i)}{P^\mathrm{lin}_\mathrm{1D, \mathrm{ref}}(k_i)} \right\rangle
```
"""
function constraint(c::δAConstraint; T²)
    # Construct the linear power spectrum from the provided transfer function
    𝐏 = LogLogInterpolation(c.calibration.ks, c.calibration.lin𝐏.(c.calibration.ks) .* T².(c.calibration.ks); extrap = Extrap(:extend))

    # Project the linear power spectrum to 1D
    lin1D𝐏 = δA_lin1D𝐏(c.calibration.ks, 𝐏)

    # Find the δA value for the given T²
    δA⭐ = δA(c.calibration.ks, lin1D𝐏, c.calibration.lin1D𝐏)

    # Convert to a mass constraint using the calibrated δA -> m relation
    m⭐ = δA⭐ <= 0 ? Inf : δA⭐ >= 1 ? 0.0 : mδA(δA⭐, c.calibration.conversion...)

    # Return the exclusion result
    return LymanWDMExclusion(c, m⭐ <= c.m, m⭐)
end
