# Promote machine integers and narrower floats so defaults and literals share one specialization.
_promote_parameter(x::Union{Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, Float16, Float32}) = Float64(x)
_promote_parameter(x) = x

abstract type SolidHarmonicExpansion{K <: SolidHarmonicKind} end

struct DirectExpansion{K <: SolidHarmonicKind, N <: Normalization, CA, SA, R, A} <: SolidHarmonicExpansion{K}
    normalization::N
    C::CA
    S::SA
    radius::R
    scale::A
    degree::Int
    order::Int

    function SolidHarmonicExpansion{K}(
            normalization::Normalization, C::AbstractMatrix, S::AbstractMatrix;
            radius = 1.0, scale = 1.0, degree::Integer = size(C, 1) - 1,
            order::Integer = size(C, 2) - 1
        ) where {K <: SolidHarmonicKind}
        degree >= 0 || throw(ArgumentError("degree must be non-negative, got $degree"))
        order >= 0 || throw(ArgumentError("order must be non-negative, got $order"))
        radius > zero(radius) || throw(ArgumentError("radius must be positive, got $radius"))
        order = min(order, degree)
        eltype(C) <: Number && eltype(S) <: Number ||
            throw(ArgumentError("coefficient element types must be numbers, got $(eltype(C)) and $(eltype(S))"))
        _check_coefficients(C, degree, order)
        order > 0 && _check_coefficients(S, degree, order)
        r = _promote_parameter(radius)
        a = _promote_parameter(scale)
        return new{K, typeof(normalization), typeof(C), typeof(S), typeof(r), typeof(a)}(
            normalization, C, S, r, a, degree, order
        )
    end
end

function SolidHarmonicExpansion{K}(
        normalization::Normalization, C::AbstractVector;
        radius = 1.0, scale = 1.0, degree::Integer = length(C) - 1
    ) where {K <: SolidHarmonicKind}
    return SolidHarmonicExpansion{K}(
        normalization, reshape(C, :, 1), similar(C, 0, 0);
        radius, scale, degree, order = 0
    )
end

const Irregular = SolidHarmonicExpansion{_Irregular}
const Regular = SolidHarmonicExpansion{_Regular}

"""
    Irregular(normalization, C, S; radius = 1, scale = 1, degree, order)
    Regular(normalization, C, S; radius = 1, scale = 1, degree, order)
    Irregular(normalization, C::AbstractVector; radius = 1, scale = 1, degree)
    Regular(normalization, C::AbstractVector; radius = 1, scale = 1, degree)

Real solid harmonic expansion (`SolidHarmonicExpansion`) with radial factor `(radius/r)^(n+1)`
(`Irregular`) or `(r/radius)^n` (`Regular`), multiplied by `scale`. Evaluate with `e(x)`,
[`gradient`](@ref), [`value_and_gradient`](@ref), [`hessian`](@ref), or
[`value_gradient_and_hessian`](@ref); see [`pack`](@ref) for a faster low-degree form.

`C` and `S` are stored by reference, with rows starting at degree 0 and columns at order 0
(order-0 sine terms are ignored); pass a vector `C` for a zonal (`order = 0`) expansion.
By default, `degree` and `order` span `C`, with `order` capped at `degree`.
"""
(SolidHarmonicExpansion, Irregular, Regular)

_check_coefficients(C::AbstractMatrix, N, M) =
    checkbounds(Bool, C, firstindex(C, 1) + N, firstindex(C, 2) + M) ||
    throw(DimensionMismatch("coefficient matrix of size $(size(C)) is too small for degree $N, order $M"))

# Bounds are validated at construction.
Base.@propagate_inbounds _coef(C::AbstractMatrix, n, m) = C[firstindex(C, 1) + n, firstindex(C, 2) + m]

Base.summary(io::IO, e::SolidHarmonicExpansion) = show(io, e)

function Base.show(io::IO, e::DirectExpansion)
    print(io, e isa Irregular ? "Irregular" : "Regular", "(", e.normalization, "; degree = ", e.degree, ", order = ", e.order)
    isone(e.radius) || print(io, ", radius = ", e.radius)
    isone(e.scale) || print(io, ", scale = ", e.scale)
    return print(io, ")")
end

_check_radius(r) = r < zero(r) && throw(ArgumentError("radius must be non-negative, got $r"))

"""
    SphericalPoint(r, θ, φ)

Radius `r` (non-negative), colatitude `θ` and east longitude `φ` (angles in radians).
Gradient components are ordered outward, south, east. At either pole,
`φ` sets the orientation of the tangent basis.
"""
struct SphericalPoint{R, Θ, Φ}
    r::R
    θ::Θ
    φ::Φ
    function SphericalPoint(r, θ, φ)
        _check_radius(r)
        return new{typeof(r), typeof(θ), typeof(φ)}(r, θ, φ)
    end
end

Base.broadcastable(p::SphericalPoint) = Ref(p)
Base.show(io::IO, p::SphericalPoint) = print(io, "SphericalPoint(", p.r, ", ", p.θ, ", ", p.φ, ")")
