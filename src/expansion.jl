"""
    SolidHarmonicExpansion

Construct an expansion with [`Irregular`](@ref). Call `e(x)` to evaluate the scalar potential

    V(x) = scale * Σₙ₌₀ᴺ Σₘ₌₀^min(n, M) fₙ(r / radius) P̄ₙᵐ(cos θ) (Cₙₘ cos mφ + Sₙₘ sin mφ)

with `N = degree`, `M = order` and normalization [`Schmidt`](@ref).

`C` and `S` are either matrices indexed `[n + 1, m + 1]` (relative to their first index) or
vectors packed `n (n + 1) / 2 + m + 1`.
The default degree and order cover `C`, with order capped at the degree.
See [`gradient`](@ref) and [`value_and_gradient`](@ref) for derivatives.
"""
struct SolidHarmonicExpansion{K <: SolidHarmonicKind, N <: Normalization, CA, SA, R, A}
    normalization::N
    C::CA
    S::SA
    radius::R
    scale::A
    degree::Int
    order::Int

    function SolidHarmonicExpansion{K}(
            normalization::Normalization, C::AbstractArray, S::AbstractArray;
            radius = 1, scale = 1, degree::Integer = _max_degree(C),
            order::Integer = C isa AbstractMatrix ? size(C, 2) - 1 : degree
        ) where {K <: SolidHarmonicKind}
        degree >= 0 || throw(ArgumentError("degree must be non-negative, got $degree"))
        order >= 0 || throw(ArgumentError("order must be non-negative, got $order"))
        radius > zero(radius) || throw(ArgumentError("radius must be positive, got $radius"))
        order = min(order, degree)
        _check_coefficients(C, degree, order)
        order > 0 && _check_coefficients(S, degree, order)
        return new{K, typeof(normalization), typeof(C), typeof(S), typeof(radius), typeof(scale)}(
            normalization, C, S, radius, scale, degree, order
        )
    end
end

"""
    Irregular(normalization, C, S; radius = 1, scale = 1, degree, order)

Irregular solid harmonics `(a/r)^(n+1) Pₙᵐ(cos θ) {cos, sin}(mφ)`: potentials of internal
sources (planetary main and crustal fields, gravity), valid outside a sphere centered
at the origin enclosing all sources. Singular at the origin.
"""
const Irregular = SolidHarmonicExpansion{_Irregular}

_max_degree(C::AbstractMatrix) = size(C, 1) - 1
_max_degree(C::AbstractVector) = (isqrt(8 * length(C) + 1) - 3) ÷ 2
_max_degree(C::AbstractArray) = throw(ArgumentError("coefficients must be a matrix or a packed vector"))

_check_coefficients(C::AbstractMatrix, N, M) =
    checkbounds(Bool, C, firstindex(C, 1) + N, firstindex(C, 2) + M) ||
    throw(DimensionMismatch("coefficient matrix of size $(size(C)) is too small for degree $N, order $M"))
_check_coefficients(C::AbstractVector, N, M) =
    checkbounds(Bool, C, firstindex(C) + _tri(N, M) - 1) ||
    throw(DimensionMismatch("packed coefficient vector of length $(length(C)) is too small for degree $N, order $M"))
_check_coefficients(C::AbstractArray, N, M) = _max_degree(C)

# Bounds are validated at construction.
Base.@propagate_inbounds _coef(C::AbstractMatrix, n, m) = C[firstindex(C, 1) + n, firstindex(C, 2) + m]
Base.@propagate_inbounds _coef(C::AbstractVector, n, m) = C[firstindex(C) + _tri(n, m) - 1]

Base.summary(io::IO, e::SolidHarmonicExpansion) = show(io, e)

function Base.show(io::IO, e::SolidHarmonicExpansion)
    print(io, "Irregular", "(", e.normalization, "; degree = ", e.degree, ", order = ", e.order)
    isone(e.radius) || print(io, ", radius = ", e.radius)
    isone(e.scale) || print(io, ", scale = ", e.scale)
    return print(io, ")")
end
