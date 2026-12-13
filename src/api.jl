"""
    value_and_gradient(e::SolidHarmonicExpansion, x) -> (V, ∇V)

Potential and its gradient at position `x`, in one pass. `x` is Cartesian (any
3-component indexable, in the units of `e.radius`), with Cartesian gradient.
"""
@inline function value_and_gradient(e::SolidHarmonicExpansion, x)
    ξ₁, ξ₂, ξ₃ = map(Base.Fix2(/, e.radius), _xyz(x))
    V, ∇V = _evaluate(e, ξ₁, ξ₂, ξ₃)
    return e.scale * V, e.scale * (∇V / e.radius)
end

@inline (e::SolidHarmonicExpansion)(x) = first(value_and_gradient(e, x))
Base.broadcastable(e::SolidHarmonicExpansion) = Ref(e)

"""
    gradient(e::SolidHarmonicExpansion, x) -> SVector{3}

Spatial gradient of `e(x)`, in Cartesian components.
"""
@inline gradient(e::SolidHarmonicExpansion, x) = last(value_and_gradient(e, x))

@inline function _xyz(x)
    length(x) == 3 || throw(DimensionMismatch("position must have 3 components, got $(length(x))"))
    i = firstindex(x)
    return @inbounds float(x[i]), float(x[i + 1]), float(x[i + 2])
end
