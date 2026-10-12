struct PowerLawEvolution{T <: Real, P <: Real}
    α::T
    γ::T
    zₚ::P
end

function PowerLawEvolution(α, γ; zₚ = Z_PIVOT)
    T = promote_type(typeof(α), typeof(γ))
    return PowerLawEvolution(convert(T, α), convert(T, γ), zₚ)
end

(p::PowerLawEvolution)(z) = p.α * ((1 + z) / (1 + p.zₚ))^p.γ

function Base.show(io::IO, p::PowerLawEvolution{T}) where {T}
    return print(io, "PowerLawEvolution{", T, "}(α = ", p.α, ", γ = ", p.γ, "; zₚ = ", p.zₚ, ")")
end

struct LymanBiasParameters{B <: PowerLawEvolution, A <: PowerLawEvolution, C <: PowerLawEvolution} <: ModelParameters
    # velocity gradient bias
    β::B
    # flux amplitude
    F::A
    # counterterm
    ct::C
end

LymanBiasParameters(; α_β = 1.0, γ_β = 0.0, α_F = 1.0, γ_F = 0.0, α_ct = 0.0, γ_ct = 0.0) = LymanBiasParameters(
    PowerLawEvolution(α_β, γ_β),
    PowerLawEvolution(α_F, γ_F),
    PowerLawEvolution(α_ct, γ_ct),
)

LymanBiasParameters(u::AbstractVector) =
    LymanBiasParameters(; α_β = u[1], γ_β = u[2], α_F = u[3], γ_F = u[4], α_ct = u[5], γ_ct = u[6])

function Base.show(io::IO, params::LymanBiasParameters)
    println(io, "LymanBiasParameters")
    println(io, "  β: ", params.β)
    println(io, "  F: ", params.F)
    return print(io, "  ct: ", params.ct)
end

"""
    LymanContaminants

Struct to hold nuisance parameters for the contaminants of the Lyman-α forest model.

# Fields
## Metals
- `f_SiIII`: Amplitude of the Lyα–SiIII correlated metal contamination (default: 6.0e-3)
- `f_SiII`: Amplitude of the Lyα–SiII metal contamination (default: 0.0)
- `f_SiII_SiII`: Amplitude of the SiII–SiII additive contamination term (default: 0.0)
- `r_SiIIa`: Line-strength ratio modifier for the SiIIa/SiIIb transition (default: 0.0)
- `r_SiII_SiIII`: Cross-correlation amplitude modifier between SiII and SiIII (default: 0.0)
- `k_SiIII`: Scale controlling decorrelation for SiIII features (default: 0.0)
- `k_SiII`: Scale controlling decorrelation for SiII features (default: 0.0)
- `k_SiII_SiII`: Damping/width scale for the SiII–SiII additive term (default: 0.0)

## HCD (high-column-density absorber) parameters:
- `f_HCD_LLS`: Fractional amplitude for the Lyman-limit systems (LLS) contribution (default: 0.0)
- `f_HCD_subDLA`: Fractional amplitude for sub-DLA systems (default: 0.0)
- `f_HCD_smallDLA`: Fractional amplitude for small DLA systems (default: 0.0)
- `f_HCD_largeDLA`: Fractional amplitude for large DLA systems (default: 0.0)
"""
struct MetalContaminants{T <: Real} <: ModelParameters
    f_SiIII::T; f_SiII::T; f_SiII_SiII::T; r_SiIIa::T
    r_SiII_SiIII::T; k_SiIII::T; k_SiII::T; k_SiII_SiII::T
end

MetalContaminants(;
    f_SiIII = 0.0, f_SiII = 0.0, f_SiII_SiII = 0.0, r_SiIIa = 0.0,
    r_SiII_SiIII = 0.0, k_SiIII = 0.0, k_SiII = 0.0, k_SiII_SiII = 0.0
) =
    MetalContaminants(
    promote(
        f_SiIII, f_SiII, f_SiII_SiII, r_SiIIa,
        r_SiII_SiIII, k_SiIII, k_SiII, k_SiII_SiII
    )...
)

MetalContaminants(u::AbstractVector) = MetalContaminants(u[1], u[2], u[3], u[4], u[5], u[6], u[7], u[8])

function Base.show(io::IO, params::MetalContaminants)
    println(io, "MetalContaminants:")
    println(io, "  f_SiIII: ", params.f_SiIII)
    println(io, "  f_SiII: ", params.f_SiII)
    println(io, "  f_SiII_SiII: ", params.f_SiII_SiII)
    println(io, "  r_SiIIa: ", params.r_SiIIa)
    println(io, "  r_SiII_SiIII: ", params.r_SiII_SiIII)
    println(io, "  k_SiIII: ", params.k_SiIII)
    println(io, "  k_SiII: ", params.k_SiII)
    return print(io, "  k_SiII_SiII: ", params.k_SiII_SiII)
end

# Calculate the metal correction from the nuissance parameters comments are referring to Chaves-Montero, J. et al. (2026)
# “Cosmological analysis of the DESI DR1 Lyman alpha 1D power spectrum.” arXiv. Available at: https://doi.org/10.48550/arXiv.2601.21432.
function (params::MetalContaminants)(
        k,
        F_bar;
        # Velocity separations from Table 2 [km / s]
        ΔV_LyaSiIII = 2264.99,
        ΔV_LyaSiIIb = 5573.01,
        ΔV_LyaSiIIa = 6292.4,
        ΔV_SiIIb_SiIII = 3308.02,
        ΔV_SiIIa_SiIII = 4027.41,
        ΔV_SiII_SiII = 719.39,
        # Oscillator strength ratio r = (f_SiIIa * λ_SiIIa) / (f_SiIIb * λ_SiIIb)
        r_ab = (0.277 * 1190.42) / (0.575 * 1193.28),
        r_ac = (0.277 * 1190.42) / (1.22 * 1260.42),
        r_bc = (0.575 * 1193.28) / (1.22 * 1260.42),
        r_a3 = (0.277 * 1190.42) / (1.67 * 1206.51),
        r_b3 = (0.575 * 1193.28) / (1.67 * 1206.51),
    )

    # Amplitude scalings A_x = f_x / (1 - F_bar)  (eq. 4.1)
    A_SiIII = params.f_SiIII / (1 - F_bar)
    A_SiII = r_b3 * params.f_SiII / (1 - F_bar) # Note the factor of r_b3 as in github.com/igmhub/cup1d/blob/main/cup1d/contaminants/si_add.py#L186

    # Scale-dependent decorrelation factors D_x = 2 - 2/(1 + exp(-k / k_x))
    D_SiIII = 2 - 2 / (1 + exp(-k / params.k_SiIII))
    D_SiII = 2 - 2 / (1 + exp(-k / params.k_SiII))

    # C_Lyα-SiIII  (eq. 4.3, with decorrelation on cross term)
    C_LyaSiIII = A_SiIII^2 + D_SiIII * 2 * A_SiIII * cos(k * ΔV_LyaSiIII)

    r = r_ab * params.r_SiIIa  # effective Siiia/Siiib ratio (eq. 4, deviations from optically thin)

    # C_Lyα-SiII  (eq. 4.4, with decorrelation on cross terms)
    C_LyaSiII = A_SiII^2 * (1 + r^2) +
        D_SiII * 2 * A_SiII * (
        cos(k * ΔV_LyaSiIIb) +
            r * cos(k * ΔV_LyaSiIIa)
    )

    # C_SiII-SiIII  (eq. 4.5, with rSiII_SiIII deviation from optically thin)
    C_SiII_SiIII = 2 * A_SiIII * A_SiII * params.r_SiII_SiIII * (
        cos(k * ΔV_SiIIb_SiIII) +
            r * cos(k * ΔV_SiIIa_SiIII)
    )

    # total multiplicative correction
    multiplicative = 1 + C_LyaSiIII + C_LyaSiII + C_SiII_SiIII

    # C_SiIIa-SiIIb  (eq. 4.6, additive) Note that this was taken from: github.com/igmhub/cup1d/blob/main/cup1d/contaminants/si_add.py#L186
    C_SiII_SiII = params.f_SiII_SiII^2 * r_bc^2 * (
        1 + r_ab^2 +
            2 * r_ab * cos(k * ΔV_SiII_SiII)
    ) * exp(-k^2 / params.k_SiII_SiII^2)

    # total additive correction
    additive = C_SiII_SiII

    return multiplicative, additive
end

const HCD_TEMPLATES = (;
    LLS = (a = PowerLawEvolution(2.2001, 0.0134; zₚ = HCD_Z_PIVOT), b = PowerLawEvolution(36.449, -0.0674; zₚ = HCD_Z_PIVOT)),
    subDLA = (a = PowerLawEvolution(1.5083, 0.0994; zₚ = HCD_Z_PIVOT), b = PowerLawEvolution(81.388, -0.2287; zₚ = HCD_Z_PIVOT)),
    smallDLA = (a = PowerLawEvolution(1.1415, 0.0937; zₚ = HCD_Z_PIVOT), b = PowerLawEvolution(162.95, 0.0126; zₚ = HCD_Z_PIVOT)),
    largeDLA = (a = PowerLawEvolution(0.8633, 0.2943; zₚ = HCD_Z_PIVOT), b = PowerLawEvolution(429.58, -0.4964; zₚ = HCD_Z_PIVOT)),
)

struct HCDContaminants{T <: Real} <: ModelParameters
    LLS::T; subDLA::T; smallDLA::T; largeDLA::T
end

HCDContaminants(; LLS = 0.0, subDLA = 0.0, smallDLA = 0.0, largeDLA = 0.0) = HCDContaminants(promote(LLS, subDLA, smallDLA, largeDLA)...)
HCDContaminants(u::AbstractVector) = HCDContaminants(u[1], u[2], u[3], u[4])

Base.values(h::HCDContaminants) = (h.LLS, h.subDLA, h.smallDLA, h.largeDLA)

@assert propertynames(HCD_TEMPLATES) == fieldnames(HCDContaminants)

struct HCDAbsorber{F <: Real, A <: Real, B <: Real}
    f::F; a::A; b::B
end
(h::HCDAbsorber)(k) = h.f * (h.a * exp(h.b * k) - 1)^(-2)

function hcd_absorbers(z, hcd::HCDContaminants)
    return map(values(HCD_TEMPLATES), values(hcd)) do t, f
        HCDAbsorber(f, t.a(z), t.b(z))
    end
end

@inline function thermal_broadening(k; kₛ = 0.11)
    return exp(-(k / kₛ)^2)
end

function flux𝐏_model(z, F̄, 𝐏, bias::LymanBiasParameters, metals::MetalContaminants, hcds::HCDContaminants)
    β = bias.β(z)
    A = bias.F(z)
    ct = bias.ct(z)
    absorbers = hcd_absorbers(z, hcds)
    𝐏δδ, 𝐏δθ, 𝐏θθ = 𝐏.u

    return function (k)
        metals_mult, metals_add = metals(k, F̄)
        hcd_factor = 1 + sum(a -> a(k), absorbers)
        thermal_factor = thermal_broadening(k)

        return A * metals_mult * hcd_factor * thermal_factor *
            (𝐏δδ(k) + ct + 2β * 𝐏δθ(k) + β^2 * 𝐏θθ(k)) + metals_add
    end
end

"""
    ps1d_eft!(out, ks, zs, integrals; bias_params)

Compute the Lyα forest 1D power spectrum model for given wave numbers, redshifts, and 1D power spectrum components.

# Arguments
- `out::AbstractVector{<:AbstractVector}`: Pre-allocated output array to store the model predictions (size: length(zs) x length(ks))
- `ks::AbstractVector{<:AbstractVector{T}}`: 2D array of wave numbers (size: length(zs) x length(ks))
- `zs::AbstractVector`: Vector of redshifts (size: length(zs))
- `integrals::AbstractVector`: Pre-computed 1D power spectrum components from the model
- `bias_params::BiasParameters`: Bias parameters for the model (optional, default: BiasParameters with default values)
- `nuissance_params::NuissanceParameters`: Nuissance parameters for the model (optional, default: NuissanceParameters with default values)
"""
function flux𝐏(
        ks::AbstractVector{<:AbstractVector},
        zs::AbstractVector,
        F̄s::AbstractVector,
        𝐏s::AbstractVector,
        bias::LymanBiasParameters = LymanBiasParameters(),
        metals::MetalContaminants = MetalContaminants(),
        hcds::HCDContaminants = HCDContaminants()
    )
    return broadcast(ks, zs, F̄s, 𝐏s) do ks_per_z, z, F̄, 𝐏
        flux𝐏_model(z, F̄, 𝐏, bias, metals, hcds).(ks_per_z)
    end
end
