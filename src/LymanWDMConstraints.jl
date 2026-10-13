abstract type LymanWDMConstraintType end
isexcluded(T::LymanWDMConstraintType) = error("Exclusion not implemented for $T")

struct HalfModeConstraint{T <: Real} <: LymanWDMConstraintType
    m::T # [keV]
    α::T # [Mpc / h]
end
HalfModeConstraint(m, Ω, h) = HalfModeConstraint(m, αWDM(m, Ω, h))


T²WDM(k, α, ν = 1.12) = (1 + (α * k)^(2 * ν))^(-10 / ν)
kWDMHalfMode(α, ν = 1.12) = 1 / α * (2^(ν / 10) - 1)^(1 / (2ν))
αWDM(m, Ω, h) = 0.049 * m^(-1.11) * (Ω / 0.25)^0.11 * (h / 0.7)^1.22

@doc raw"""
    isexcluded(constraint::HalfModeConstraint, T²; nₖ = 100, k_min = 1.0e-2, α_min = 1.0e-3, α_max = 20)

Find if a T² violates the WDM constraint using the half-mode analysis, that evaluates if the corresponding $m_\mathrm{WDM} \geq m^\mathrm{bound}_\mathrm{WDM}$
```math
m_\mathrm{WDM}: T^2_\mathrm{WDM}(k) >= T² ∀ k <= k_{1/2}\text{ with } k_{1/2} = \frac{1}{α} * \left(2^{ν / 10} - 1\right)^{1/2ν}
```
"""
function isexcluded(constraint::HalfModeConstraint, T²; nₖ = 100, k_min = 1.0e-2, α_min = 1.0e-3, α_max = 20)
    function slack(α)
        k = kWDMHalfMode(α)
        ks = logrange(k_min, k; length = nₖ)
        return minimum(@. T²WDM(ks, α) - T²(ks))
    end

    lo, hi = slack(α_min), slack(α_max)
    lo < 0 && return true    # excluded even for the weakest suppression
    hi > 0 && return false   # not excluded even for the strongest

    # Bisect to find α
    α = find_zero(slack, [α_min, α_max], Bisection())

    return α <= constraint.α
end

struct δAConstraint{T, I} <: LymanWDMConstraintType
    δA::T
    lin1D𝐏::I
end

function isexcluded(constraint::δAConstraint, 𝐏; nₖ = 100, k_min = 0.5, k_max = 20, q_max = DEFAULT_Q_MAX)
    ks = logrange(k_min, k_max; length = nₖ)

    prob = OneDimProjBatchProblem(ks, 𝐏; models = (SPTδδ), qmax = q_max, filterscale = Inf)

    sol = solve(prob)
    lin1D𝐏 = sol.u[1]

    δA = 1 - mean(@. lin1D𝐏(ks) / constraint.lin1D𝐏(ks))

    return δA <= constraint.δA
end
