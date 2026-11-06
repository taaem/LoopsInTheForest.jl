"""
    LymanOneLoopProjectionSettings{K, O, NT1, NT2}

Data structure to hold settings for one-loop calculation and projection calculations in Lyman-alpha forest modeling.

# Fields
- `k1dmax::K`: Maximum wavenumber for 1D projection (default: 40.0)
- `kfilter::K`: Gaussian filter scale (default: 18.0)
- `ks3d::Vector{K}`: 3D wavenumber grid, these are the wavenumbers in for which the loops are solved (default: log-spaced from 0.1 to 40.0 with 200 points)
- `ks1d::Vector{K}`: 1D wavenumber grid, this is just to provide a fine interpolation for the 1D projection (default: log-spaced from 0.1 to 40.0 with 1000 points)
- `models`: Tuple of model types to compute (default: `(SPTδδ, SPTδθ, SPTθθ)`)
- `settings_1loop::O`: Settings for one-loop integration (default: `OneLoopIntegration{Float64}()`)
- `kwargs_1loop::NT1`: Keyword arguments for one-loop integration (default: `(; reltol = 1.0e-5)`)
- `kwargs_1dproj::NT2`: Keyword arguments for 1D projection (default: `(; reltol = 1.0e-4)`)
"""
Base.@kwdef struct LymanOneLoopProjectionSettings{K <: Real, O, NT1, NT2}
    k1dmax::K = 40.0
    kfilter::K = 18.0
    ks3d::Vector{K} = collect(logrange(1.0e-1, 40.0, 200))
    ks1d::Vector{K} = collect(logrange(1.0e-1, 40.0, 1000))
    models = (SPTδδ, SPTδθ, SPTθθ)
    settings_1loop::O = OneLoopIntegration{Float64}()
    kwargs_1loop::NT1 = (; reltol = 1.0e-5)
    kwargs_1dproj::NT2 = (; reltol = 1.0e-4)
end

Base.show(io::IO, settings::LymanOneLoopProjectionSettings) = print(io, "LymanOneLoopProjectionSettings(k1dmax=$(settings.k1dmax), kfilter=$(settings.kfilter), ks3d=$(length(settings.ks3d)) points, ks1d=$(length(settings.ks1d)) points, models=$(settings.models), settings_1loop=$(settings.settings_1loop), kwargs_1loop=$(settings.kwargs_1loop), kwargs_1dproj=$(settings.kwargs_1dproj))")


"""
    LymanRedshiftMapping

Data structure to hold redshift-dependent quantities for Lyman-alpha forest modeling.
This enables shifting the matter power spectrum to higher redshifts and converting between comoving and velocity units.

# Fields:
- `zs::Vector{T}`: Redshift grid
- `velocity_conversions::Vector{T}`: Conversion factors from comoving to velocity units
- `growth_factors::Vector{T}`: Growth factors at each redshift
"""
struct LymanRedshiftMapping{T}
    zs::Vector{T}
    velocity_conversions::Vector{T}
    growth_factors::Vector{T}
end

"""
    LymanRedshiftMapping(zs, Hs, growth_factors, h; unit_h = true)

Construct a `LymanRedshiftMapping` from redshifts, Hubble parameters, and growth factors.
The `velocity_conversions` are computed from the Hubble parameters and redshifts, optionally scaled by the dimensionless Hubble parameter `h`.
"""
function LymanRedshiftMapping(zs::AbstractVector, Hs::AbstractVector, growth_factors::AbstractVector, h::Real; unit_h::Bool = true)
    if length(zs) != length(Hs) || length(zs) != length(growth_factors)
        throw(ArgumentError("Input vectors zs, Hs, and growth_factors must have the same length."))
    end

    velocity_conversions = if unit_h
        # vector of conversion factors for each redshift, in units of km/s per (h/Mpc)
        Hs ./ (1 .+ zs) / h  # in km/s
    else
        # vector of conversion factors for each redshift, in units of km/s per (1/Mpc)
        Hs ./ (1 .+ zs)  # in km/s
    end

    return LymanRedshiftMapping(zs, velocity_conversions, growth_factors)
end

Base.show(io::IO, lrm::LymanRedshiftMapping) = print(io, "LymanRedshiftMapping(zs=$(length(lrm.zs)))")

"""
    default_prior()

Return the default `NamedTuple` prior for all model parameters (bias, metals, and HCDs combined).
"""
default_prior() = merge(default_prior(LymanBiasParameters), default_prior(MetalContaminants), default_prior(HCDContaminants))

"""
    default_prior(::Type{<:ModelParameters})

Return the default `NamedTuple` prior for a given `ModelParameters` subtype
(`LymanBiasParameters`, `MetalContaminants`, or `HCDContaminants`).
"""
default_prior(T::Type{<:ModelParameters}) = @error "Default priors not implemented for $T"
default_prior(::Type{<:LymanBiasParameters}) = (;
    α_β = Uniform(-10.0, 10.0),
    γ_β = Uniform(-10.0, 10.0),
    α_F = Uniform(1.0e-3, 1.0e3),
    γ_F = Uniform(-10.0, 10.0),
    α_ct = Uniform(-500.0, 500.0),
    γ_ct = Uniform(-100.0, 100.0),
)
default_prior(::Type{<:MetalContaminants}) = (;
    # log f_LyaSiIII, log f_LyaSiII in [-11, -2]
    log_f_SiIII = Uniform(-11.0, -2.0),
    log_f_SiII = Uniform(-11.0, -2.0),
    # log f_SiII_SiII in [-3, 3]
    log_f_SiII_SiII = Uniform(-3.0, 3.0),
    # Damping scales: paper gives log(k [km/s]); k [s/km] = exp(-log k [km/s]).
    # log k_LyaSiIII, log k_LyaSiII in [2, 7] (km/s) -> k in [e^-7, e^-2] s/km
    log_k_SiIII = Uniform(log(exp(-7.0)), log(exp(-2.0))),
    log_k_SiII = Uniform(log(exp(-7.0)), log(exp(-2.0))),
    # log k_SiII_SiII in [0, 7] (km/s) -> k in [e^-7, e^0] s/km
    log_k_SiII_SiII = Uniform(log(exp(-7.0)), log(exp(0.0))),
    # log r_SiIIa, log r_SiII_SiIII in [-1, 3]
    log_r_SiIIa = Uniform(-1.0, 3.0),
    log_r_SiII_SiIII = Uniform(-1.0, 3.0),
)
default_prior(::Type{<:HCDContaminants}) = (;
    # log f_HCD_* in [-11, -0.03] (arXiv:2601.21432, tab:parameters)
    log_f_HCD_LLS = Uniform(-11.0, -0.03),
    log_f_HCD_subDLA = Uniform(-11.0, -0.03),
    log_f_HCD_smallDLA = Uniform(-11.0, -0.03),
    log_f_HCD_largeDLA = Uniform(-11.0, -0.03),
)

"""
    generate_model_params(params::ModelParameters)

Convert a `ModelParameters` instance (e.g. `LymanBiasParameters`) into the flat `NamedTuple`
of Turing model parameters used by the corresponding `model_*` function (applying any log-transforms).
"""
generate_model_params(::M) where {M <: ModelParameters} = @error "generate_model_params not implemented for $M"

"""
    model_bias(prior = default_prior(LymanBiasParameters))

Turing model for the bias parameters. Returns a `LymanBiasParameters`.
"""
@model function model_bias(prior = default_prior(LymanBiasParameters))
    α_β ~ prior.α_β
    γ_β ~ prior.γ_β
    α_F ~ prior.α_F
    γ_F ~ prior.γ_F
    α_ct ~ prior.α_ct
    γ_ct ~ prior.γ_ct

    return LymanBiasParameters(; α_β, γ_β, α_F, γ_F, α_ct, γ_ct)
end

generate_model_params(bias::LymanBiasParameters) = (
    α_β = bias.β.α,
    γ_β = bias.β.γ,
    α_F = bias.F.α,
    γ_F = bias.F.γ,
    α_ct = bias.ct.α,
    γ_ct = bias.ct.γ,
)

"""
    model_metals_off()

Turing model with all metal contaminant amplitudes fixed to zero (no contamination).
"""
@model model_metals_off() = MetalContaminants()

"""
    model_metals(prior = default_prior(MetalContaminants))

Turing model for the metal contaminant parameters. Returns a `MetalContaminants`.
"""
@model function model_metals(prior = default_prior(MetalContaminants))
    log_f_SiIII ~ prior.log_f_SiIII
    log_k_SiIII ~ prior.log_k_SiIII
    log_f_SiII ~ prior.log_f_SiII
    log_k_SiII ~ prior.log_k_SiII
    log_r_SiIIa ~ prior.log_r_SiIIa
    log_r_SiII_SiIII ~ prior.log_r_SiII_SiIII
    log_f_SiII_SiII ~ prior.log_f_SiII_SiII
    log_k_SiII_SiII ~ prior.log_k_SiII_SiII

    f_SiIII := exp(log_f_SiIII)
    k_SiIII := exp(log_k_SiIII)
    f_SiII := exp(log_f_SiII)
    k_SiII := exp(log_k_SiII)
    r_SiIIa := exp(log_r_SiIIa)
    r_SiII_SiIII := exp(log_r_SiII_SiIII)
    f_SiII_SiII := exp(log_f_SiII_SiII)
    k_SiII_SiII := exp(log_k_SiII_SiII)

    return MetalContaminants(; f_SiIII, f_SiII, f_SiII_SiII, r_SiIIa, r_SiII_SiIII, k_SiIII, k_SiII, k_SiII_SiII)
end

function generate_model_params(metals::MetalContaminants)
    return (
        log_f_SiIII = log(metals.f_SiIII),
        log_k_SiIII = log(metals.k_SiIII),
        log_f_SiII = log(metals.f_SiII),
        log_k_SiII = log(metals.k_SiII),
        log_r_SiIIa = log(metals.r_SiIIa),
        log_r_SiII_SiIII = log(metals.r_SiII_SiIII),
        log_f_SiII_SiII = log(metals.f_SiII_SiII),
        log_k_SiII_SiII = log(metals.k_SiII_SiII),
    )
end

"""
    model_hcds_off()

Turing model with all HCD contaminant amplitudes fixed to zero (no contamination).
"""
@model model_hcds_off() = HCDContaminants()

"""
    model_hcds(prior = default_prior(HCDContaminants))

Turing model for the HCD contaminant parameters. Returns an `HCDContaminants`.
"""
@model function model_hcds(prior = default_prior(HCDContaminants))
    log_f_HCD_LLS ~ prior.log_f_HCD_LLS
    log_f_HCD_subDLA ~ prior.log_f_HCD_subDLA
    log_f_HCD_smallDLA ~ prior.log_f_HCD_smallDLA
    log_f_HCD_largeDLA ~ prior.log_f_HCD_largeDLA

    f_HCD_LLS := exp(log_f_HCD_LLS)
    f_HCD_subDLA := exp(log_f_HCD_subDLA)
    f_HCD_smallDLA := exp(log_f_HCD_smallDLA)
    f_HCD_largeDLA := exp(log_f_HCD_largeDLA)

    return HCDContaminants(; LLS = f_HCD_LLS, subDLA = f_HCD_subDLA, smallDLA = f_HCD_smallDLA, largeDLA = f_HCD_largeDLA)
end

function generate_model_params(hcds::HCDContaminants)
    return (
        log_f_HCD_LLS = log(hcds.LLS),
        log_f_HCD_subDLA = log(hcds.subDLA),
        log_f_HCD_smallDLA = log(hcds.smallDLA),
        log_f_HCD_largeDLA = log(hcds.largeDLA),
    )
end

"""
    LymanDataModel(zs, qs, flux𝐏, σ, Σ, F̄s)

Observed data for the Lyman-α forest model.

# Fields
- `zs`: Redshifts
- `qs`: Wave numbers (velocity units) per redshift
- `flux𝐏`: Observed flux power spectrum
- `σ`: Per-point uncertainties
- `Σ`: Full covariance matrix (flattened over `zs`/`qs`)
- `F̄s`: Mean transmitted flux per redshift
"""
struct LymanDataModel{Z, Q, P, O, S, F}
    zs::Z
    qs::Q
    flux𝐏::P
    σ::O
    Σ::S
    F̄s::F
end

LymanDataModel(old::LymanDataModel; zs = old.zs, qs = old.qs, flux𝐏 = old.flux𝐏, σ = old.σ, Σ = old.Σ, F̄s = old.F̄s) = LymanDataModel(zs, qs, flux𝐏, σ, Σ, F̄s)
Base.show(io::IO, data::LymanDataModel) = print(io, "LymanDataModel(zs = ", data.zs, ", length = ", size(data.Σ, 1), ")")


# Helper functions for the oneloop and projection calculations
function _stage_solve3D(pslin, settings::LymanOneLoopProjectionSettings)
    sol = solve(OneLoopBatchProblem(settings.ks3d, settings.models, pslin; settings = settings.settings_1loop); settings.kwargs_1loop...)
    return sol.u
end

function _stage_to_velocity_at_redshift(pslin, qs1d, ps3d, lrm::LymanRedshiftMapping, settings::LymanOneLoopProjectionSettings)
    return [
        cubic_interp(
            qs1d[:, i], (lrm.growth_factors[i]^2 * pslin.(settings.ks1d) + lrm.growth_factors[i]^4 * ps3d[1, j].(settings.ks1d)) * lrm.velocity_conversions[i]^3
        )
            for j in eachindex(settings.models), i in eachindex(lrm.zs)
    ]
end

function _stage_project1d(qs1d, ps3dvel, lrm::LymanRedshiftMapping, settings::LymanOneLoopProjectionSettings)
    return map(eachindex(lrm.zs)) do i
        prob = OneDimProjBatchProblem(
            qs1d[:, i],
            ps3dvel[:, i];
            filterscale = settings.kfilter / lrm.velocity_conversions[i],
            qmax = settings.k1dmax / lrm.velocity_conversions[i],
        )

        solve(prob; settings.kwargs_1dproj...)
    end
end

# Combined 1-loop + projection function
function solve_oneloop_and_project(pslin, lrm::LymanRedshiftMapping; settings = LymanOneLoopProjectionSettings())

    # Step 2: Compute the 1-loop spectrum from the linear power spectrum
    ps3d = _stage_solve3D(pslin, settings)

    # Step 3: Convert to velocity units
    qs1d = settings.ks1d ./ lrm.velocity_conversions'
    ps3dvel = _stage_to_velocity_at_redshift(pslin, qs1d, ps3d, lrm, settings)

    # Step 4: Project to 1D
    return _stage_project1d(qs1d, ps3dvel, lrm, settings)
end

"""
    model_lin𝐏(lin𝐏)

Trivial Turing model that just returns the given linear power spectrum `lin𝐏` (no free parameters).
"""
@model model_lin𝐏(lin𝐏) = lin𝐏
"""
    model_1D𝐏(𝐏s)

Trivial Turing model that just returns the given, precomputed 1D power spectrum solutions `𝐏s`.
"""
@model model_1D𝐏(𝐏s::AbstractVector{<:OneDimProjSolution}) = 𝐏s
"""
    model_1D𝐏(model_lin𝐏, lrm::LymanRedshiftMapping, settings::LymanOneLoopProjectionSettings = LymanOneLoopProjectionSettings())

Turing model computing the 1D flux power spectrum from a linear power spectrum model `model_lin𝐏`,
via one-loop SPT and projection using the settings in `settings`. The velocity-redshift mapping is provided by `lrm`. Returns the sampled 1D power spectrum solutions.
"""
@model function model_1D𝐏(model_lin𝐏, lrm::LymanRedshiftMapping, settings::LymanOneLoopProjectionSettings = LymanOneLoopProjectionSettings())
    lin𝐏 ~ to_submodel(model_lin𝐏, false)

    return solve_oneloop_and_project(lin𝐏, lrm; settings)
end

"""
    LymanFluxInput(𝐏s, bias, metals, hcds)

Convenience bundle of the full parameter set for the Lyman-α forest flux model: 1D power spectrum
components `𝐏s`, bias parameters, and metal/HCD contaminant parameters.
"""
struct LymanFluxInput{P, B, M, H}
    𝐏s::P
    bias::B
    metals::M
    hcds::H
end
Base.show(io::IO, m::LymanFluxInput) = print(io, "LymanFluxInput(𝐏s = ", typeof(m.𝐏s), ", bias = ", m.bias, ", metals = ", m.metals, ", hcds = ", m.hcds, ")")

generate_model_params(input::LymanFluxInput) = merge(generate_model_params(input.bias), generate_model_params(input.metals), generate_model_params(input.hcds))
flux𝐏(qs, zs, F̄s, m::LymanFluxInput) = flux𝐏(qs, zs, F̄s, m.𝐏s, m.bias, m.metals, m.hcds)
flux𝐏(data::LymanDataModel, m::LymanFluxInput; qs = data.qs) = flux𝐏(qs, data.zs, data.F̄s, m)

predict(data::LymanDataModel, m::LymanFluxInput) = vecflattened(flux𝐏(data, m))

"""
    model_flux𝐏(data::LymanDataModel, y, model_𝐏, model_bias, model_metals, model_hcds)

Turing model for the 1D flux power spectrum given a data model, observed flux power spectrum `y`
(flattened to a vector), and submodels for the 1D power spectrum, bias, and contaminant parameters.
Returns the sampled `LymanFluxInput`.
"""
@model function model_flux𝐏(data::LymanDataModel, y, model_𝐏, model_bias, model_metals, model_hcds)
    𝐏s ~ to_submodel(model_𝐏, false)
    bias ~ to_submodel(model_bias, false)
    metals ~ to_submodel(model_metals, false)
    hcds ~ to_submodel(model_hcds, false)

    m = LymanFluxInput(𝐏s, bias, metals, hcds)

    y ~ MvNormalFast(predict(data, m), data.Σ)

    return m
end

"""
    model_flux𝐏(data::LymanDataModel; model_1D𝐏, model_bias = model_bias(), model_metals = model_metals(), model_hcds = model_hcds())

Convenience wrapper around `model_flux𝐏(data, y, model_1D𝐏, model_bias, model_metals, model_hcds)` that
extracts and flattens the observed flux power spectrum from `data` automatically.
"""
function model_flux𝐏(
        data::LymanDataModel; model_1D𝐏, model_bias = model_bias(), model_metals = model_metals(), model_hcds = model_hcds()
    )
    return model_flux𝐏(data, vecflattened(data.flux𝐏), model_1D𝐏, model_bias, model_metals, model_hcds)
end
