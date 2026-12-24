"""
    value_and_gradient(e, x) -> (V, ∇V)

Compute the potential and its [`gradient`](@ref) at `x` in one pass.
"""
@inline value_and_gradient(e::SolidHarmonicExpansion, x) = _evaluate(e, x, Val(1))

"""
    value_gradient_and_hessian(e, x) -> (V, ∇V, ∇∇V)

Compute the potential, its gradient and its Hessian in one pass.
"""
@inline value_gradient_and_hessian(e::SolidHarmonicExpansion, x) = _evaluate(e, x, Val(2))

@inline (e::SolidHarmonicExpansion)(x) = _evaluate(e, x, Val(0))
Base.broadcastable(e::SolidHarmonicExpansion) = Ref(e)

"""
    gradient(e, x)

Pass `x` as three Cartesian coordinates or a [`SphericalPoint`](@ref), using
the same length units as the reference radius. The gradient uses the
corresponding Cartesian or local basis.
"""
@inline gradient(e::SolidHarmonicExpansion, x) = last(value_and_gradient(e, x))

"""
    hessian(e, x)

Second derivatives of the potential as a symmetric, traceless 3×3 matrix. For a
[`SphericalPoint`](@ref), the components are those of the same tensor in the local
basis (outward, south, east).
"""
@inline hessian(e::SolidHarmonicExpansion, x) = last(value_gradient_and_hessian(e, x))
