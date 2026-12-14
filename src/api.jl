"""
    value_and_gradient(e, x) -> (V, ∇V)

Compute the potential and its [`gradient`](@ref) at `x` in one pass.
"""
@inline function value_and_gradient(e::SolidHarmonicExpansion, x)
    V, ∇V = _evaluate(e, map(Base.Fix2(/, e.radius), _xyz(x)), identity)
    return e.scale * V, e.scale * (∇V / e.radius)
end

"""
    value_gradient_and_hessian(e, x) -> (V, ∇V, ∇∇V)

Compute the potential, its gradient and its Hessian in one pass.
"""
@inline function value_gradient_and_hessian(e::SolidHarmonicExpansion, x)
    V, ∇V, H = _evaluate(e, map(Base.Fix2(/, e.radius), _xyz(x)), _Hessian)
    return e.scale * V, e.scale * (∇V / e.radius), e.scale * (H / e.radius^2)
end

@inline (e::SolidHarmonicExpansion)(x) = first(value_and_gradient(e, x))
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

"""
    SphericalPoint(r, θ, φ)

Radius `r`, colatitude `θ` and east longitude `φ` (angles in radians).
Gradient components are ordered outward, south, east. At either pole,
`φ` sets the orientation of the tangent basis.
"""
struct SphericalPoint{R, T <: Real}
    r::R
    θ::T
    φ::T
end
SphericalPoint(r, θ::Real, φ::Real) = SphericalPoint(r, promote(float(θ), float(φ))...)

@inline function value_and_gradient(e::SolidHarmonicExpansion, p::SphericalPoint)
    sinθ, cosθ = sincos(p.θ)
    sinφ, cosφ = sincos(p.φ)
    r̂ = SVector(sinθ * cosφ, sinθ * sinφ, cosθ)
    V, g = value_and_gradient(e, p.r * r̂)
    gθ = muladd(cosθ, muladd(cosφ, g[1], sinφ * g[2]), -sinθ * g[3])
    gφ = muladd(-sinφ, g[1], cosφ * g[2])
    return V, SVector(r̂' * g, gθ, gφ)
end

@inline function value_gradient_and_hessian(e::SolidHarmonicExpansion, p::SphericalPoint)
    sinθ, cosθ = sincos(p.θ)
    sinφ, cosφ = sincos(p.φ)
    r̂ = SVector(sinθ * cosφ, sinθ * sinφ, cosθ)
    Q = SMatrix{3, 3}(r̂[1], cosθ * cosφ, -sinφ, r̂[2], cosθ * sinφ, cosφ, r̂[3], -sinθ, zero(sinθ))
    V, g, H = value_gradient_and_hessian(e, p.r * r̂)
    return V, Q * g, Q * H * Q'
end

function _xyz(x)
    length(x) == 3 || throw(DimensionMismatch("position must have 3 components, got $(length(x))"))
    i = firstindex(x)
    return @inbounds float(x[i]), float(x[i + 1]), float(x[i + 2])
end
