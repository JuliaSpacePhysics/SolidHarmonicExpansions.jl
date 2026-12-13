abstract type SolidHarmonicKind end
struct _Irregular <: SolidHarmonicKind end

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
