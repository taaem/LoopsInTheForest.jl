# ============================================================================ #
# Power Spectrum Variance
# ============================================================================ #

"""
    σ2_kernel(q, ps)

Integrand for power spectrum variance σ².

# Arguments
- `q`: Wave number
- `ps::PowerSpectrum`: Linear power spectrum

# Returns
1/(2π²) q² P_L(q)
"""
function _σ2_kernel(q, ps)
    return 1 / (2π^2) * q^2 * ps(q)
end

@doc raw"""
    lin𝐏_σ²(ps; q_min, q_max, integrator)

Compute variance of density field $σ^2_\mathrm{d} = \int \frac{dq}{2\pi^2} q^2\, P(q)$.

# Arguments
- `ps::PowerSpectrum`: Linear power spectrum

# Keyword Arguments
- `q_max`: Maximum wave number (default: `DEFAULT_Q_MAX`)
- `q_min`: Minimum wave number (default: `DEFAULT_Q_MIN`)
- `integrator`: Integration method (default: `GaussLegendre()`)

# Returns
Variance σ².
"""
function lin𝐏_σ²(
        ps;
        q_max::Real = DEFAULT_Q_MAX,
        q_min::Real = DEFAULT_Q_MIN,
        integrator = GaussLegendre(),
    )
    domain = (q_min, q_max)
    prob = IntegralProblem((u, p) -> _σ2_kernel(u..., p), domain, ps)
    return solve(prob, integrator).u
end

# ============================================================================ #
# Displacement Variance
# ============================================================================ #

"""
    _σ²d_kernel(logq, ps)

Integrand for displacement variance σ²d in log-space.

# Arguments
- `logq`: Log₁₀ of wave number
- `ps`: Linear power spectrum

# Returns
1/(6π²) ln(10) q P_L(q)
"""
function _σ²d_kernel(logq, ps)
    q = exp10(logq)
    return 1 / (6π^2) * log(10) * q * ps(q)
end

@doc raw"""
    lin𝐏_σ²d(ps; q_min, q_max, integrator)

Compute displacement variance $σ^2_\mathrm{d} = \int \frac{dq}{6\pi^2} P(q)$.

Used for IR-safe one-loop calculations.

# Arguments
- `ps`: Linear power spectrum

# Keyword Arguments
- `q_max`: Cutoff wave number (default: `DEFAULT_Q_MAX`)
- `q_min`: Minimum wave number (default: `DEFAULT_Q_MIN`)
- `integrator`: Integration method (default: `GaussLegendre()`)

# Returns
Displacement variance σ²d.
"""
function lin𝐏_σ²d(
        ps;
        q_max::Real = DEFAULT_Q_MAX,
        q_min::Real = DEFAULT_Q_MIN,
        integrator = GaussLegendre(),
    )
    domain = (log10(q_min), log10(q_max))
    prob = IntegralProblem((u, p) -> _σ²d_kernel(u..., p), domain, ps)
    return solve(prob, integrator).u
end

# ============================================================================ #
# Integration Domain Setup
# ============================================================================ #

"""
    integration_domains(k, μ_integration, int)

Determine integration domains for one-loop SPT integrals.

Optionally splits domains around q=k singularity for IR-safe calculations.

# Arguments
- `k`: External wave number
- `μ_integration`: Include angular integration in domains
- `int::OneLoopSPTIntegration`: Integration settings

# Returns
Tuple of domain bounds: `((lower_bounds, upper_bounds), ...)`.
Domains are in log10(q) space. When split, returns two domains.
"""
function integration_domains(
        k::T, μ_integration::Bool, int::OneLoopIntegration{T}; μ_pos::Bool = false
    ) where {T <: Real}
    qmin, qmax = int.qrange

    μ_lo = μ_pos ? zero(T) : -one(T)

    # Single domain: full q-range in log10-space
    if !int.splitdomains || (k <= qmin || k >= qmax)
        domain = if μ_integration
            ([log10(qmin), μ_lo], [log10(qmax), one(T)])
        else
            ([log10(qmin)], [log10(qmax)])
        end
        return (domain,)
    else
        # Split domains around q=k singularity with relative exclusion window
        ϵ = DEFAULT_ϵ_REL * k

        if μ_integration
            return (
                ([log10(qmin), μ_lo], [log10(k - ϵ), one(T)]),
                ([log10(k + ϵ), μ_lo], [log10(qmax), one(T)]),
            )
        else
            return (([log10(qmin)], [log10(k - ϵ)]), ([log10(k + ϵ)], [log10(qmax)]))
        end
    end
end

"""
    MvNormalFast(μ, Σ)

Wrapper around `Distributions.MvNormal(μ, Σ)`, which has improved performance due to type stability if `μ` and `Σ` have different types,
e.g., `μ`s elements being `ForwardDiff.Dual` while `Σ`s elements are plain `Float64`.

Note: Taken from https://github.com/JuliaStats/Distributions.jl/issues/196
"""
function MvNormalFast(μ::AbstractVector{<:Real}, Σ::AbstractMatrix{<:Real})
    R = Base.promote_eltype(μ, Σ)
    return MvNormal{R, typeof(Σ), typeof(μ)}(μ, Σ)
end

"""
    AbstractFisher

Abstract supertype for the algorithms used by [`fishermatrix`](@ref) to compute the Fisher information
matrix. The available methods are [`GaussNewtonFisher`](@ref) (default) and [`HessianFisher`](@ref).
"""
abstract type AbstractFisher end

"""
    HessianFisher(; hessian = ForwardDiff.hessian)

Observed information: negative Hessian of the log-likelihood at the data stored in the model.
Equals the Fisher matrix only for noiseless (Asimov) data generated at the evaluation point.
"""
@kwdef struct HessianFisher{H} <: AbstractFisher
    hessian::H = ForwardDiff.hessian
end

"""
    GaussNewtonFisher(; jacobian = ForwardDiff.jacobian)

Gauss-Newton / expected Fisher `Jᵀ Σ⁻¹ J` for a Gaussian likelihood with fixed covariance `Σ`, where `J` is the
Jacobian of the model mean. Needs only first derivatives and does not depend on the data realization.
The mean and `Σ` are obtained from the model via [`gaussian_forward`](@ref).
"""
@kwdef struct GaussNewtonFisher{J} <: AbstractFisher
    jacobian::J = ForwardDiff.jacobian
end

"""
    fishermatrix(model::DynamicPPL.Model, params::NamedTuple; method::AbstractFisher = GaussNewtonFisher())

Compute the Fisher information matrix of the Turing `model` at the parameters `params`, using the algorithm
given by `method`. Only the likelihood contributes, priors must be added separately.

Returns a `ComponentMatrix` indexed by the parameter names in `params`.
"""
function fishermatrix(model::M, params::NamedTuple; method::AbstractFisher = GaussNewtonFisher()) where {M <: DynamicPPL.Model}
    # Convert NamedTuple parameters to a flat vector for ForwardDiff
    θ₀ = ComponentVector(params)
    ax = first(ComponentArrays.getaxes(θ₀))

    # Compute the Fisher Information Matrix using the negative Hessian of the log-likelihood
    F = _fisher(method, model, θ₀)

    # Wrap the matrix in a ComponentMatrix to retain the parameter names
    FIM = ComponentMatrix(Symmetric(F), ax, ax)

    return FIM
end

# Observed information: negative Hessian of the log-likelihood at the data in the model
_fisher(m::HessianFisher, model, θ₀) = -m.hessian(θ -> loglikelihood(model, NamedTuple(θ)), θ₀)

# Expected Fisher: F = Jᵀ Σ⁻¹ J, with J the Jacobian of the model mean
function _fisher(m::GaussNewtonFisher, model, θ₀)
    μ, Σ = gaussian_forward(model)
    J = m.jacobian(μ, θ₀)
    return J' * (Σ \ J)
end

"""
    gaussian_forward(model::DynamicPPL.Model) -> (μ, Σ)

Extract the Gaussian likelihood used by [`GaussNewtonFisher`](@ref): the mean function `μ(θ)` (returning a
`Vector`) and the parameter-independent covariance `Σ`. Dispatches on the model's `data` argument via
`gaussian_forward(model, data)`; extend that method for new data types.
"""
function gaussian_forward(model::M) where {M <: DynamicPPL.Model}
    hasproperty(model.args, :data) ||
        throw(ArgumentError("Model has no `data` argument; define `gaussian_forward(model)` or use `method = HessianFisher()`."))
    return gaussian_forward(model, model.args.data)
end

gaussian_forward(model, data) =
    throw(ArgumentError("No `gaussian_forward(model, ::$(typeof(data)))` method; define one or use `method = HessianFisher()`."))

# LymanDataModel: mean from `predict` on the latent state returned by the model, covariance `data.Σ`
function gaussian_forward(model::M, data::LymanDataModel) where {M <: DynamicPPL.Model}
    μ(θ) = collect(predict(data, DynamicPPL.returned(model, NamedTuple(θ))))
    return μ, data.Σ
end

"""
    latex(s::Symbol)

Return the `LaTeXString` representation of a model parameter symbol `s`, via `Val` dispatch.
Throws an error if no representation is defined. Add new symbols with `latex(::Val{:name}) = L"..."`.
"""
latex(s::Symbol) = latex(Val(s))
latex(::Val{S}) where {S} = error("latex not implemented for :$S")

# %% Bias parameters
latex(::Val{:α_β}) = L"\alpha_\beta"
latex(::Val{:γ_β}) = L"\gamma_\beta"
latex(::Val{:α_F}) = L"\alpha_F"
latex(::Val{:γ_F}) = L"\gamma_F"
latex(::Val{:α_ct}) = L"\alpha_{\text{ct}}"
latex(::Val{:γ_ct}) = L"\gamma_{\text{ct}}"

# %% Metal contaminants
latex(::Val{:f_SiIII}) = L"f_{\text{SiIII}}"
latex(::Val{:log_f_SiIII}) = L"\ln f_{\text{SiIII}}"
latex(::Val{:f_SiII}) = L"f_{\text{SiII}}"
latex(::Val{:log_f_SiII}) = L"\ln f_{\text{SiII}}"
latex(::Val{:f_SiII_SiII}) = L"f_{\text{SiII‐SiII}}"
latex(::Val{:log_f_SiII_SiII}) = L"\ln f_{\text{SiII‐SiII}}"

latex(::Val{:r_SiIIa}) = L"r_{\text{SiIIa}}"
latex(::Val{:log_r_SiIIa}) = L"\ln r_{\text{SiIIa}}"
latex(::Val{:r_SiII_SiIII}) = L"r_{\text{SiII‐SiIII}}"
latex(::Val{:log_r_SiII_SiIII}) = L"\ln r_{\text{SiII‐SiIII}}"

latex(::Val{:k_SiIII}) = L"k_{\text{SiIII}}"
latex(::Val{:log_k_SiIII}) = L"\ln k_{\text{SiIII}}"
latex(::Val{:k_SiII}) = L"k_{\text{SiII}}"
latex(::Val{:log_k_SiII}) = L"\ln k_{\text{SiII}}"
latex(::Val{:k_SiII_SiII}) = L"k_{\text{SiII‐SiII}}"
latex(::Val{:log_k_SiII_SiII}) = L"\ln k_{\text{SiII‐SiII}}"

latex(::Val{:R_SiII_SiIII}) = L"R_{\text{SiII‐SiIII}}"
latex(::Val{:c_SiII_SiII}) = L"c_{\text{SiII‐SiII}}"

# %% HCD contaminants
latex(::Val{:f_HCD_LLS}) = L"f^{\text{HCD}}_{\text{LLS}}"
latex(::Val{:log_f_HCD_LLS}) = L"\ln f^{\text{HCD}}_{\text{LLS}}"
latex(::Val{:f_HCD_subDLA}) = L"f^{\text{HCD}}_{\text{subDLA}}"
latex(::Val{:log_f_HCD_subDLA}) = L"\ln f^{\text{HCD}}_{\text{subDLA}}"
latex(::Val{:f_HCD_smallDLA}) = L"f^{\text{HCD}}_{\text{smallDLA}}"
latex(::Val{:log_f_HCD_smallDLA}) = L"\ln f^{\text{HCD}}_{\text{smallDLA}}"
latex(::Val{:f_HCD_largeDLA}) = L"f^{\text{HCD}}_{\text{largeDLA}}"
latex(::Val{:log_f_HCD_largeDLA}) = L"\ln f^{\text{HCD}}_{\text{largeDLA}}"
