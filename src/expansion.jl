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
        eltype(C) <: Number && eltype(S) <: Number ||
            throw(ArgumentError("coefficient element types must be numbers, got $(eltype(C)) and $(eltype(S))"))
        _check_coefficients(C, degree, order)
        order > 0 && _check_coefficients(S, degree, order)
        return new{K, typeof(normalization), typeof(C), typeof(S), typeof(radius), typeof(scale)}(
            normalization, C, S, radius, scale, degree, order
        )
    end
end

const Irregular = SolidHarmonicExpansion{_Irregular}
const Regular = SolidHarmonicExpansion{_Regular}

"""
    Irregular(normalization, C, S; radius = 1, scale = 1, degree, order)
    Regular(normalization, C, S; radius = 1, scale = 1, degree, order)

The expansion uses `C` and `S` by reference. By default, `degree` and `order`
span `C`, with `order` capped at `degree`.

Pack coefficient vectors in `(n, m)` order `(0,0), (1,0), (1,1), (2,0), …`.
Specify `degree` if the length of `C` is not triangular.
"""
(Irregular, Regular)

_packed_offset(n, m) = ((n * (n + 1)) >> 1) + m

_max_degree(C::AbstractMatrix) = size(C, 1) - 1
function _max_degree(C::AbstractVector)
    N = (isqrt(8 * length(C) + 1) - 3) ÷ 2
    _packed_offset(N, N) + 1 == length(C) || throw(ArgumentError("packed coefficient vector of length $(length(C)) is not triangular; pass `degree`"))
    return N
end
_max_degree(C::AbstractArray) = throw(ArgumentError("coefficients must be a matrix or a packed vector"))

_check_coefficients(C::AbstractMatrix, N, M) =
    checkbounds(Bool, C, firstindex(C, 1) + N, firstindex(C, 2) + M) ||
    throw(DimensionMismatch("coefficient matrix of size $(size(C)) is too small for degree $N, order $M"))
_check_coefficients(C::AbstractVector, N, M) =
    checkbounds(Bool, C, firstindex(C) + _packed_offset(N, M)) ||
    throw(DimensionMismatch("packed coefficient vector of length $(length(C)) is too small for degree $N, order $M"))
_check_coefficients(C::AbstractArray, N, M) = _max_degree(C)

# Bounds are validated at construction.
Base.@propagate_inbounds _coef(C::AbstractMatrix, n, m) = C[firstindex(C, 1) + n, firstindex(C, 2) + m]
Base.@propagate_inbounds _coef(C::AbstractVector, n, m) = C[firstindex(C) + _packed_offset(n, m)]

Base.summary(io::IO, e::SolidHarmonicExpansion) = show(io, e)

function Base.show(io::IO, e::SolidHarmonicExpansion)
    print(io, e isa Irregular ? "Irregular" : "Regular", "(", e.normalization, "; degree = ", e.degree, ", order = ", e.order)
    isone(e.radius) || print(io, ", radius = ", e.radius)
    isone(e.scale) || print(io, ", scale = ", e.scale)
    return print(io, ")")
end
