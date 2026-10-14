"""
    default_prior()

Return a NamedTuple of default priors for all model parameters, including bias, metal and hcd parameters
"""
default_prior() = merge(default_prior(LymanBiasParameters), default_prior(MetalContaminants), default_prior(HCDContaminants))

"""
    default_prior(::Type{<:ModelParameters})

Return a NamedTuple of default priors for the given model parameters type.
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
    generate_model_params(::M) where {M <: ModelParameters}

Generate a NamedTuple of model parameters from the given model parameters.
This takes care of converting the parameters to the correct form for the model, e.g., taking logs of parameters that are modeled in log-space.
"""
generate_model_params(::M) where {M <: ModelParameters} = @error "generate_model_params not implemented for $M"

"""
    model_bias(prior = default_prior(LymanBiasParameters))

Generate a Turing model for the bias parameters, with an optional prior.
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

Generate a Turing model for the metal parameters, with all parameters fixed to their off values.
"""
@model model_metals_off() = MetalContaminants()

"""
    model_metals(prior = default_prior(LymanBiasParameters))

Generate a Turing model for the metal parameters, with an optional prior.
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

Generate a Turing model for the metal parameters, with all parameters fixed to their off values.
"""
@model model_hcds_off() = HCDContaminants()

"""
    model_hcds(prior = default_prior(HCDContaminants))

Generate a Turing model for the HCD parameters, with an optional prior.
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

Struct to hold the data for the Lyman-α forest model, including redshifts, wavenumbers, flux power spectrum, covariance matrix, and mean flux.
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


# Helper for the 1D projection
function project(ps3dvel, qs1d, velocity_conversion, zs; k1dmax = 20, kfilter = 18, reltol = 1.0e-4, initdiv = 12)
    return [
        let
                prob = OneDimProjBatchProblem(
                    qs1d[:, i],
                    ps3dvel[:, i];
                    filterscale = kfilter / velocity_conversion[i],
                    qmax = k1dmax / velocity_conversion[i],
                )
                solve(prob; reltol)
        end for (i, z) in enumerate(zs)
    ]
end

# Helper for the oneloop and projection calculations, right now the settings are for high precision (maybe this should be changed again)
function solve_oneloop_and_project(pslin, D₊s, velocity_conversion, zs; k1dmax = 20, kfilter = 18, reltol = 1.0e-5, initdiv = 20)
    # Step 1: Define everything we need
    ks3d = collect(logrange(1.0e-1, 2 * k1dmax, 200))
    ks1d = collect(logrange(1.0e-1, 2 * k1dmax, 1000))
    qs1d = ks1d ./ velocity_conversion'
    models = (SPTδδ, SPTδθ, SPTθθ)

    # Step 2: Compute the 1-loop spectrum from the linear power spectrum
    sol = solve(
        OneLoopBatchProblem(
            ks3d, models, pslin;
            settings = OneLoopIntegration{eltype(ks3d)}(; integrator = HCubatureJL(; initdiv), batchmode = false)
        );
        reltol
    )

    ps3d = sol.u

    # Step 3: Convert to velocity units
    ps3dvel = [
        CubicSpline(
                (
                    D₊s[i]^2 * pslin.(ks1d) +
                    D₊s[i]^4 * ps3d[1, j].(ks1d)
                ) * velocity_conversion[i]^3, qs1d[:, i]
            )
            for j in eachindex(models), (i, z) in enumerate(zs)
    ]

    # Step 4: Project onto the 1D power spectrum
    return project(ps3dvel, qs1d, velocity_conversion, zs; k1dmax, kfilter, reltol, initdiv)
end

"""
    model_lin𝐏(lin𝐏)

Generate a trivial Turing model for the linear power spectrum, with the given linear power spectrum as input.
"""
@model model_lin𝐏(lin𝐏) = lin𝐏
"""
    model_1D𝐏(𝐏s)

Generate a trivial Turing model for the 1D power spectrum, with the given 1D power spectrum as input.
"""
@model model_1D𝐏(𝐏s::AbstractVector{<:OneDimProjSolution}) = 𝐏s
"""
    model_1D𝐏(model_lin𝐏, D₊s, velocity_conversion, zs)

Generate a Turing model for the 1D power spectrum, given a linear power spectrum model, growth factors, velocity conversion factors, and redshifts.
This model computes the 1D power spectrum from the linear power spectrum using one-loop SPT and projection.
"""
@model function model_1D𝐏(model_lin𝐏, D₊s, velocity_conversion, zs)
    lin𝐏 ~ to_submodel(model_lin𝐏, false)

    return solve_oneloop_and_project(lin𝐏, D₊s, velocity_conversion, zs)
end

"""
    LymanFluxInput(𝐏s, bias, metals, hcds)

Struct to hold the full set of parameters for the Lyman-α forest model, including the linear power spectrum, bias parameters, and nuissance parameters for contaminants.
Mostly for convenience to pass around the model parameters as a single object.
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

"""
    model_flux𝐏(data::LymanDataModel, y, model_𝐏, model_bias, model_metals, model_hcds)

Generate a Turing model for the 1D flux power spectrum, given a data model, observed flux power spectrum (in vectorial form),
and models for the linear power spectrum, bias parameters, and nuissance parameters for contaminants.
"""
@model function model_flux𝐏(data::LymanDataModel, y, model_𝐏, model_bias, model_metals, model_hcds)
    𝐏s ~ to_submodel(model_𝐏, false)
    bias ~ to_submodel(model_bias, false)
    metals ~ to_submodel(model_metals, false)
    hcds ~ to_submodel(model_hcds, false)

    m = LymanFluxInput(𝐏s, bias, metals, hcds)

    flux = flux𝐏(data, m)

    y ~ MvNormalFast(vecflattened(flux), data.Σ)

    return m
end

"""
    model_flux𝐏(data::LymanDataModel; model_1D𝐏, model_bias = model_bias(), model_metals = model_metals(), model_hcds = model_hcds())

Generate a Turing model for the 1D flux power spectrum, given a data model and models for the linear power spectrum, bias parameters, and nuissance parameters for contaminants.
This is a convenience wrapper around `model_flux𝐏(data, y, model_𝐏, model_bias, model_metals, model_hcds)`, which automatically extracts the observed flux power spectrum from the data model and flattens it into a vector.
"""
function model_flux𝐏(
        data::LymanDataModel; model_1D𝐏, model_bias = model_bias(), model_metals = model_metals(), model_hcds = model_hcds()
    )
    return model_flux𝐏(data, vecflattened(data.flux𝐏), model_1D𝐏, model_bias, model_metals, model_hcds)
end
