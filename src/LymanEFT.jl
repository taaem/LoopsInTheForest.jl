"""
    PowerLawEvolution(α, γ; zₚ = Z_PIVOT)

Power-law evolution of a parameter with redshift: `value(z) = α * ((1+z)/(1+zₚ))^γ`.
Used internally to model the redshift dependence of bias and HCD parameters.
"""
struct PowerLawEvolution{T <: Real, P <: Real}
    α::T
    γ::T
    zₚ::P
end

function PowerLawEvolution(α, γ; zₚ = Z_PIVOT)
    T = promote_type(typeof(α), typeof(γ))
    return PowerLawEvolution(convert(T, α), convert(T, γ), zₚ)
end

Base.show(io::IO, p::PowerLawEvolution{T}) where {T} = print(io, "PowerLawEvolution{", T, "}(α = ", p.α, ", γ = ", p.γ, "; zₚ = ", p.zₚ, ")")

"""
    (p::PowerLawEvolution)(z)

Evaluate the power-law evolution at redshift `z`.
"""
(p::PowerLawEvolution)(z) = p.α * ((1 + z) / (1 + p.zₚ))^p.γ

"""
    LymanBiasParameters(; α_β = 1.0, γ_β = 0.0, α_F = 1.0, γ_F = 0.0, α_ct = 0.0, γ_ct = 0.0)

Bias parameters for the Lyman-α forest model, each a `PowerLawEvolution` in redshift:
- `β`: velocity gradient bias
- `F`: overall flux amplitude
- `ct`: EFT counterterm
"""
struct LymanBiasParameters{B <: PowerLawEvolution, A <: PowerLawEvolution, C <: PowerLawEvolution} <: ModelParameters
    # velocity gradient bias
    β::B
    # flux amplitude
    F::A
    # counterterm
    ct::C
end

LymanBiasParameters(; α_β = 1.0, γ_β = 0.0, α_F = 1.0, γ_F = 0.0, α_ct = 0.0, γ_ct = 0.0) = LymanBiasParameters(PowerLawEvolution(α_β, γ_β), PowerLawEvolution(α_F, γ_F), PowerLawEvolution(α_ct, γ_ct))
Base.show(io::IO, params::LymanBiasParameters) = print(io, "LymanBiasParameters(β = ", params.β, ", F = ", params.F, ", ct = ", params.ct, ")")

"""
    MetalContaminants(; f_SiIII = 0.0, f_SiII = 0.0, f_SiII_SiII = 0.0, r_SiIIa = 0.0, r_SiII_SiIII = 0.0, k_SiIII = 0.0, k_SiII = 0.0, k_SiII_SiII = 0.0)

Metal-line contaminant parameters for the Lyman-α forest model: `f_*` are amplitude scalings, `r_*` are
optically-thin deviation ratios, and `k_*` are scale-dependent decorrelation scales. Used by the
callable `(metals::MetalContaminants)(k, F̄; ...)` correction (Chaves-Montero et al. 2026, arXiv:2601.21432).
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

function Base.show(io::IO, params::MetalContaminants)
    return print(
        io,
        "MetalContaminants(f_SiIII = ", params.f_SiIII,
        ", f_SiII = ", params.f_SiII,
        ", f_SiII_SiII = ", params.f_SiII_SiII,
        ", r_SiIIa = ", params.r_SiIIa,
        ", r_SiII_SiIII = ", params.r_SiII_SiIII,
        ", k_SiIII = ", params.k_SiIII,
        ", k_SiII = ", params.k_SiII,
        ", k_SiII_SiII = ", params.k_SiII_SiII, ")"
    )
end

"""
    (metals::MetalContaminants)(k, F̄; ΔV_LyaSiIII, ΔV_LyaSiIIb, ΔV_LyaSiIIa, ΔV_SiIIb_SiIII, ΔV_SiIIa_SiIII, ΔV_SiII_SiII, r_ab, r_ac, r_bc, r_a3, r_b3)

Calculate the metal correction, the model matches Chaves-Montero, J. et al. (2026): “Cosmological analysis of the DESI DR1 Lyman alpha 1D power spectrum.” arXiv. Available at: https://doi.org/10.48550/arXiv.2601.21432
"""
function (metals::MetalContaminants)(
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
    A_SiIII = metals.f_SiIII / (1 - F_bar)
    A_SiII = r_b3 * metals.f_SiII / (1 - F_bar) # Note the factor of r_b3 as in github.com/igmhub/cup1d/blob/main/cup1d/contaminants/si_add.py#L186

    # Scale-dependent decorrelation factors D_x = 2 - 2/(1 + exp(-k / k_x))
    D_SiIII = 2 - 2 / (1 + exp(-k / metals.k_SiIII))
    D_SiII = 2 - 2 / (1 + exp(-k / metals.k_SiII))

    # C_Lyα-SiIII  (eq. 4.3, with decorrelation on cross term)
    C_LyaSiIII = A_SiIII^2 + D_SiIII * 2 * A_SiIII * cos(k * ΔV_LyaSiIII)

    r = r_ab * metals.r_SiIIa  # effective Siiia/Siiib ratio (eq. 4, deviations from optically thin)

    # C_Lyα-SiII  (eq. 4.4, with decorrelation on cross terms)
    C_LyaSiII = A_SiII^2 * (1 + r^2) +
        D_SiII * 2 * A_SiII * (
        cos(k * ΔV_LyaSiIIb) +
            r * cos(k * ΔV_LyaSiIIa)
    )

    # C_SiII-SiIII  (eq. 4.5, with rSiII_SiIII deviation from optically thin)
    C_SiII_SiIII = 2 * A_SiIII * A_SiII * metals.r_SiII_SiIII * (
        cos(k * ΔV_SiIIb_SiIII) +
            r * cos(k * ΔV_SiIIa_SiIII)
    )

    # total multiplicative correction
    multiplicative = 1 + C_LyaSiIII + C_LyaSiII + C_SiII_SiIII

    # C_SiIIa-SiIIb  (eq. 4.6, additive) Note that this was taken from: github.com/igmhub/cup1d/blob/main/cup1d/contaminants/si_add.py#L186
    C_SiII_SiII = metals.f_SiII_SiII^2 * r_bc^2 * (
        1 + r_ab^2 +
            2 * r_ab * cos(k * ΔV_SiII_SiII)
    ) * exp(-k^2 / metals.k_SiII_SiII^2)

    # total additive correction
    additive = C_SiII_SiII

    return multiplicative, additive
end

# HCD Template fitting formulas matching:
# Rogers, K.K. et al. (2018) “Simulating the effect of high column density absorbers on the one-dimensional Lyman-alpha forest flux power spectrum,”
# Monthly Notices of the Royal Astronomical Society, 474(3), pp. 3032–3042. Available at: https://doi.org/10.1093/mnras/stx2942.
const HCD_TEMPLATES = (;
    LLS = (a = PowerLawEvolution(2.2001, 0.0134; zₚ = HCD_Z_PIVOT), b = PowerLawEvolution(36.449, -0.0674; zₚ = HCD_Z_PIVOT)),
    subDLA = (a = PowerLawEvolution(1.5083, 0.0994; zₚ = HCD_Z_PIVOT), b = PowerLawEvolution(81.388, -0.2287; zₚ = HCD_Z_PIVOT)),
    smallDLA = (a = PowerLawEvolution(1.1415, 0.0937; zₚ = HCD_Z_PIVOT), b = PowerLawEvolution(162.95, 0.0126; zₚ = HCD_Z_PIVOT)),
    largeDLA = (a = PowerLawEvolution(0.8633, 0.2943; zₚ = HCD_Z_PIVOT), b = PowerLawEvolution(429.58, -0.4964; zₚ = HCD_Z_PIVOT)),
)

"""
    HCDContaminants(; LLS = 0.0, subDLA = 0.0, smallDLA = 0.0, largeDLA = 0.0)

High column density (HCD) contaminant amplitudes for the Lyman-α forest model, one per absorber class
(Lyman limit systems, sub-/small-/large damped Lyα systems), following the templates of Rogers et al. (2018).
"""
struct HCDContaminants{T <: Real} <: ModelParameters
    LLS::T; subDLA::T; smallDLA::T; largeDLA::T
end

HCDContaminants(; LLS = 0.0, subDLA = 0.0, smallDLA = 0.0, largeDLA = 0.0) = HCDContaminants(promote(LLS, subDLA, smallDLA, largeDLA)...)
Base.show(io::IO, params::HCDContaminants) = print(io, "HCDContaminants(LLS = ", params.LLS, ", subDLA = ", params.subDLA, ", smallDLA = ", params.smallDLA, ", largeDLA = ", params.largeDLA, ")")
Base.values(h::HCDContaminants) = (h.LLS, h.subDLA, h.smallDLA, h.largeDLA)

# Catch any mismatch between the HCD_TEMPLATES and HCDContaminants fields
@assert propertynames(HCD_TEMPLATES) == fieldnames(HCDContaminants)

"""
    HCDAbsorber(f, a, b)

Struct to represent a single HCD absorber with its parameters at a given redshift `z`.
"""
struct HCDAbsorber{F <: Real, A <: Real, B <: Real}
    f::F; a::A; b::B
end
Base.show(io::IO, h::HCDAbsorber) = print(io, "HCDAbsorber(f = ", h.f, ", a = ", h.a, ", b = ", h.b, ")")
(h::HCDAbsorber)(k) = h.f * (h.a * exp(h.b * k) - 1)^(-2)

"""
    hcd_absorbers(z, hcd::HCDContaminants)

Generate a collection of HCDAbsorber instances for each type of HCD contaminant at redshift `z`.
"""
function hcd_absorbers(z, hcd::HCDContaminants)
    return map(values(HCD_TEMPLATES), values(hcd)) do t, f
        HCDAbsorber(f, t.a(z), t.b(z))
    end
end

"""
    thermal_broadening(k; kₛ = 0.11)

Compute the thermal broadening factor for a given wave number `k` and thermal scale `kₛ`.
"""
@inline function thermal_broadening(k; kₛ = 0.11)
    return exp(-(k / kₛ)^2)
end

"""
    flux𝐏_model(z, F̄, 𝐏, bias::LymanBiasParameters, metals::MetalContaminants, hcds::HCDContaminants)

Build the Lyα forest 1D flux power spectrum model at redshift `z`, given mean flux `F̄`, 1D power
spectrum components `𝐏`, bias parameters, metal contaminants, and HCD contaminants.

Returns a function `k -> flux power spectrum value at k`.
"""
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
    flux𝐏(ks, zs, F̄s, 𝐏s, bias = LymanBiasParameters(), metals = MetalContaminants(), hcds = HCDContaminants())

Compute the Lyα forest 1D power spectrum for a collection of wave numbers `ks`, redshifts `zs`, mean fluxes `F̄s`, and 1D power spectrum components `𝐏s`, with optional bias parameters,
metal contaminants, and HCD contaminants.

Note that `ks` should be a vector of vectors, where each inner vector corresponds to the wave numbers for a specific redshift in `zs`. Moreover, `F̄s` and `𝐏s` should be vectors of the same length as `zs`,
containing the mean flux and 1D power spectrum components for each redshift, respectively.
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
