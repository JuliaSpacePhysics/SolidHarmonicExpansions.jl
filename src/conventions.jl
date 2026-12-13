abstract type SolidHarmonicKind end
struct _Irregular <: SolidHarmonicKind end
struct _Regular <: SolidHarmonicKind end

"""Normalization of the associated Legendre functions `P̄ₙᵐ`"""
abstract type Normalization end

struct _Schmidt <: Normalization end

"""
Schmidt semi-normalization multiplies `Pₙᵐ` by `√((2 - δₘ₀) (n - m)! / (n + m)!)`.
"""
const Schmidt = _Schmidt()
Base.show(io::IO, ::_Schmidt) = print(io, "Schmidt")

# Fixed-order recurrence  P̄ₙᵐ = α u P̄ₙ₋₁ᵐ - γ P̄ₙ₋₂ᵐ  (n > m, u = cos θ), returned as (α, γ).
function recurrence(::_Schmidt, ::Type{T}, n, m) where {T}
    d = sqrt(T((n - m) * (n + m)))
    return T(2n - 1) / d, sqrt(T((n - 1 - m) * (n - 1 + m))) / d
end

# Sectoral ratio σₘ = Āₘᵐ / Āₘ₋₁ᵐ⁻¹ (m ≥ 1), where P̄ₘᵐ = Āₘᵐ sinᵐθ and Ā₀⁰ = 1.
sectoral(::_Schmidt, ::Type{T}, m) where {T} = m == 1 ? one(T) : sqrt(T(2m - 1) / T(2m))

struct _FullyNormalized <: Normalization end

"""
Geodetic full normalization multiplies `Pₙᵐ` by `√((2 - δₘ₀) (2n + 1) (n - m)! / (n + m)!)`.
"""
const FullyNormalized = _FullyNormalized()
Base.show(io::IO, ::_FullyNormalized) = print(io, "FullyNormalized")

function recurrence(::_FullyNormalized, ::Type{T}, n, m) where {T}
    d = T((n - m) * (n + m))
    α = sqrt(T((2n - 1) * (2n + 1)) / d)
    γ = n == m + 1 ? zero(T) : sqrt(T((2n + 1) * (n - 1 - m) * (n - 1 + m)) / (T(2n - 3) * d))
    return α, γ
end

sectoral(::_FullyNormalized, ::Type{T}, m) where {T} = m == 1 ? sqrt(T(3)) : sqrt(T(2m + 1) / T(2m))
