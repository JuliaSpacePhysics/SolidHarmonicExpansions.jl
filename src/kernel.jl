# Evaluation at a point ξ = x / radius, returning V and ∇V in units of `scale` and `scale / radius`.
#
# Every kernel is Cartesian and division-free on the polar axis: the sinᵐθ factor of P̄ₙᵐ is
# absorbed into ζᵐ, ζ = (x + iy) / r (Pines 1973), so P̄ₙᵐ sinᵐθ {cos, sin}(mφ) = Āₙᵐ(u) {Re, Im} ζᵐ
# with the polynomial Āₙᵐ(u), u = z / r. The recurrence in n runs at fixed m and is fused
# with the coefficient sums, so no basis is stored and the cost is O(N M) per point.

# Precision of recurrence constants: that of the position and coefficients. Non-float
# position types (e.g. dual numbers) take Float64 constants.
_constant_type(::Type{T}) where {T <: AbstractFloat} = T
_constant_type(::Type) = Float64
_constant_type(T, C, S) = promote_type(_constant_type(T), float(eltype(C)), float(eltype(S)))

@inline function _evaluate(e::SolidHarmonicExpansion, x, y, z)
    (; normalization, C, S, degree, order) = e
    K = _constant_type(typeof(x), C, S)
    tab = _table(normalization, K, degree)
    return _evaluate(e, normalization, tab, K, C, S, x, y, z, degree, order)
end

# Irregular: with w = 1/r, Bₙ = wⁿ⁺¹ Āₙᵐ(u) and its u-derivative Dₙ obey
#   Bₙ = α u w Bₙ₋₁ - γ w² Bₙ₋₂,  Dₙ = α (w Bₙ₋₁ + u w Dₙ₋₁) - γ w² Dₙ₋₂.
# With V = V(r, s, t, u), s, t, u = x/r, y/r, z/r, the chain rule gives
#   ∇V = w [(V_s, V_t, V_u) - r̂ (s V_s + t V_t + u V_u - r V_r)],
# where s V_s + t V_t = m V (ζᵐ is homogeneous of degree m) and r V_r = -(n + 1) V termwise.
@inline function _evaluate(::Irregular, norm, tab, ::Type{K}, C, S, x, y, z, N, M) where {K}
    w = inv(sqrt(muladd(x, x, muladd(y, y, z * z))))
    s, t, u = x * w, y * w, z * w
    uw, w² = u * w, w * w
    g, _, l, _, d, _ = _irregular_column(norm, tab, K, C, S, 0, N, w, w, uw, w²)
    V, S₀, Sᵤ = g, l, d
    Sₓ = Sᵧ = zero(V)
    E, F = one(s), zero(s)  # Re ζᵐ, Im ζᵐ
    Bmm = w
    for m in 1:M
        E₋, F₋ = E, F
        E, F = muladd(E₋, s, -F₋ * t), muladd(F₋, s, E₋ * t)
        Bmm *= _sectoral(tab, norm, K, m) * w
        gc, gs, lc, ls, dc, ds = _irregular_column(norm, tab, K, C, S, m, N, Bmm, w, uw, w²)
        V = muladd(E, gc, muladd(F, gs, V))
        S₀ = muladd(E, muladd(m, gc, lc), muladd(F, muladd(m, gs, ls), S₀))
        Sᵤ = muladd(E, dc, muladd(F, ds, Sᵤ))
        Sₓ = muladd(m, muladd(E₋, gc, F₋ * gs), Sₓ)
        Sᵧ = muladd(m, muladd(E₋, gs, -F₋ * gc), Sᵧ)
    end
    P = muladd(u, Sᵤ, S₀)
    return V, SVector(w * muladd(-P, s, Sₓ), w * muladd(-P, t, Sᵧ), w * muladd(-P, u, Sᵤ))
end

# Column sums over n at fixed m of (C, S) × (B, (n + 1) B, D).
@inline function _irregular_column(norm, tab, ::Type{K}, C, S, m, N, Bmm, w, uw, w²) where {K}
    B₋, B, D₋, D = zero(Bmm), Bmm, zero(Bmm), zero(Bmm)
    c, d = @inbounds _coef(C, m, m), _sine(S, m, m)
    gc, gs = c * B, d * B
    lc, ls = (m + 1) * gc, (m + 1) * gs
    dc = ds = zero(gc)
    @inbounds for n in (m + 1):N
        α, γ = _recurrence(tab, norm, K, n, m)
        αuw, γw² = α * uw, γ * w²
        B, B₋, D, D₋ = muladd(αuw, B, -γw² * B₋), B, muladd(α * w, B, muladd(αuw, D, -γw² * D₋)), D
        c, d = _coef(C, n, m), _sine(S, n, m)
        gc, gs = muladd(c, B, gc), muladd(d, B, gs)
        lc, ls = muladd((n + 1) * c, B, lc), muladd((n + 1) * d, B, ls)
        dc, ds = muladd(c, D, dc), muladd(d, D, ds)
    end
    return gc, gs, lc, ls, dc, ds
end

# Regular: everything is a polynomial in x, y, z. Rₙ = rⁿ⁻ᵐ Āₙᵐ(z / r) is a polynomial in
# z and q = r², and (x + iy)ᵐ carries the order, so with Rᶻ = ∂R/∂z, Rᵠ = ∂R/∂q,
#   Rₙ = α z Rₙ₋₁ - γ q Rₙ₋₂,
#   Rᶻₙ = α (Rₙ₋₁ + z Rᶻₙ₋₁) - γ q Rᶻₙ₋₂,
#   Rᵠₙ = α z Rᵠₙ₋₁ - γ (Rₙ₋₂ + q Rᵠₙ₋₂),
# and ∇(R Y) = (2 Rᵠ x, 2 Rᵠ y, 2 Rᵠ z + Rᶻ) Y + R ∇Y. No division, so the origin is regular too.
@inline function _evaluate(::Regular, norm, tab, ::Type{K}, C, S, x, y, z, N, M) where {K}
    q = muladd(x, x, muladd(y, y, z * z))
    Amm = one(q)
    V, _, P, _, Z, _ = _regular_column(norm, tab, K, C, S, 0, N, Amm, z, q)
    Sₓ = Sᵧ = zero(V)
    E, F = one(x), zero(x)  # Re, Im of (x + iy)ᵐ
    for m in 1:M
        E₋, F₋ = E, F
        E, F = muladd(E₋, x, -F₋ * y), muladd(F₋, x, E₋ * y)
        Amm *= _sectoral(tab, norm, K, m)
        gc, gs, pc, ps, zc, zs = _regular_column(norm, tab, K, C, S, m, N, Amm, z, q)
        V = muladd(E, gc, muladd(F, gs, V))
        P = muladd(E, pc, muladd(F, ps, P))
        Z = muladd(E, zc, muladd(F, zs, Z))
        Sₓ = muladd(m, muladd(E₋, gc, F₋ * gs), Sₓ)
        Sᵧ = muladd(m, muladd(E₋, gs, -F₋ * gc), Sᵧ)
    end
    P2 = 2P
    return V, SVector(muladd(P2, x, Sₓ), muladd(P2, y, Sᵧ), muladd(P2, z, Z))
end

# Column sums over n at fixed m of (C, S) × (R, Rᵠ, Rᶻ).
@inline function _regular_column(norm, tab, ::Type{K}, C, S, m, N, Amm, z, q) where {K}
    R₋, R = zero(Amm), Amm
    Z₋ = Z = Q₋ = Q = zero(Amm)
    c, d = @inbounds _coef(C, m, m), _sine(S, m, m)
    gc, gs = c * R, d * R
    pc = ps = zc = zs = zero(gc)
    @inbounds for n in (m + 1):N
        α, γ = _recurrence(tab, norm, K, n, m)
        αz, γq = α * z, γ * q
        R, R₋, Z, Z₋, Q, Q₋ = muladd(αz, R, -γq * R₋), R,
            muladd(α, R, muladd(αz, Z, -γq * Z₋)), Z,
            muladd(αz, Q, -γ * muladd(q, Q₋, R₋)), Q
        c, d = _coef(C, n, m), _sine(S, n, m)
        gc, gs = muladd(c, R, gc), muladd(d, R, gs)
        pc, ps = muladd(c, Q, pc), muladd(d, Q, ps)
        zc, zs = muladd(c, Z, zc), muladd(d, Z, zs)
    end
    return gc, gs, pc, ps, zc, zs
end

# Sₙ₀ is never read: zonal columns may hold anything there.
Base.@propagate_inbounds _sine(S, n, m) = m == 0 ? zero(eltype(S)) : _coef(S, n, m)
