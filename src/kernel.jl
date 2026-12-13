# Evaluation at a point ξ = x / radius, returning V and ∇V in units of `scale` and `scale / radius`.
#
# Both kernels are Cartesian and division-free on the polar axis: the sinᵐθ factor of P̄ₙᵐ is
# absorbed into the order factor (Pines 1973), P̄ₙᵐ(cos θ) sinᵐθ-free part Āₙᵐ times
# {Re, Im} ζᵐ, so the recurrence in n runs on polynomials. At fixed m it is fused with the
# coefficient sums ("column sums"), so no basis is stored and the cost is O(N M) per point.
# Each column is one serial recurrence, so columns are processed in pairs to overlap latency.

# Precision of recurrence constants: that of the position and coefficients, without units
# (`one` strips them). Other number types (e.g. dual numbers) take Float64 constants.
_constant_type(::Type{T}) where {T <: AbstractFloat} = T
_constant_type(::Type) = Float64
_constant_type(T, C, S) = promote_type(
    _constant_type(T), _constant_type(typeof(float(one(eltype(C))))), _constant_type(typeof(float(one(eltype(S)))))
)

@inline function _evaluate(e::SolidHarmonicExpansion, x, y, z)
    (; normalization, C, S, degree, order) = e
    K = _constant_type(typeof(x), C, S)
    tab = _table(normalization, K, degree)
    return _evaluate(_geometry(e, x, y, z), normalization, tab, K, C, S, degree, order)
end

# Irregular: with w = 1/r and s, t, u = x/r, y/r, z/r, ζ = s + it,
#   Bₙ = wⁿ⁺¹ Āₙᵐ(u):  Bₙ = α u w Bₙ₋₁ - γ w² Bₙ₋₂,
#   Dₙ = ∂Bₙ/∂u:       Dₙ = α (w Bₙ₋₁ + u w Dₙ₋₁) - γ w² Dₙ₋₂.
# Treating V as V(r, s, t, u), the chain rule gives
#   ∇V = w [(V_s, V_t, V_u) - r̂ (s V_s + t V_t + u V_u - r V_r)],
# where s V_s + t V_t = m V (ζᵐ is homogeneous of degree m) and r V_r = -(n + 1) V termwise;
# the column sums carry the (n + 1 + m) weight directly.
#
# Regular: everything is a polynomial in x, y, z, with ζ = x + iy. Rₙ = rⁿ⁻ᵐ Āₙᵐ(z / r) is a
# polynomial in z and q = r², so with Rᶻ = ∂R/∂z, Rᵠ = ∂R/∂q,
#   Rₙ = α z Rₙ₋₁ - γ q Rₙ₋₂,
#   Rᶻₙ = α (Rₙ₋₁ + z Rᶻₙ₋₁) - γ q Rᶻₙ₋₂,
#   Rᵠₙ = α z Rᵠₙ₋₁ - γ (Rₙ₋₂ + q Rᵠₙ₋₂),
# and ∇(R Y) = (2 Rᵠ x, 2 Rᵠ y, 2 Rᵠ z + Rᶻ) Y + R ∇Y. No division, so the origin is regular.
#
# Either way a column yields sums (G, A, Z) of (C, S) times (radial factor, radial-gradient
# weight, z-derivative), combined over m with ζᵐ and ζᵐ⁻¹ into V, Σ A ζᵐ, Σ Z ζᵐ and the
# in-plane derivative of ζᵐ.

struct _IrregularGeometry{T}
    s::T
    t::T
    u::T
    w::T
    uw::T
    w²::T
end
struct _RegularGeometry{T}
    x::T
    y::T
    z::T
    q::T
end

@inline function _geometry(::Irregular, x, y, z)
    w = inv(sqrt(muladd(x, x, muladd(y, y, z * z))))
    u = z * w
    return _IrregularGeometry(x * w, y * w, u, w, u * w, w * w)
end
@inline _geometry(::Regular, x, y, z) = _RegularGeometry(x, y, z, muladd(x, x, muladd(y, y, z * z)))

@inline _ζ(g::_IrregularGeometry) = (g.s, g.t)
@inline _ζ(g::_RegularGeometry) = (g.x, g.y)
# Factor taking the sectoral radial term from order m - 1 to m, besides σₘ
@inline _sectoral_step(g::_IrregularGeometry) = g.w
@inline _sectoral_step(g::_RegularGeometry) = one(g.q)
@inline _seed(g::_IrregularGeometry) = g.w
@inline _seed(g::_RegularGeometry) = one(g.q)

# Column state: radial recurrence values at n and n - 1, then sums (Gc, Gs, Ac, As, Zc, Zs).
@inline function _column_init(::_IrregularGeometry, C, S, m, Bmm)
    c, d = @inbounds _coef(C, m, m), _sine(S, m, m)
    gc, gs = c * Bmm, d * Bmm
    o = zero(Bmm)
    return (Bmm, o, o, o, gc, gs, (2m + 1) * gc, (2m + 1) * gs, zero(gc), zero(gc))
end
@inline function _column_step(g::_IrregularGeometry, st, (α, γ), c, d, n, m)
    B, B₋, D, D₋, gc, gs, ac, as, zc, zs = st
    αuw, γw² = α * g.uw, γ * g.w²
    B, B₋, D, D₋ = muladd(αuw, B, -γw² * B₋), B, muladd(α * g.w, B, muladd(αuw, D, -γw² * D₋)), D
    k = n + 1 + m
    return (
        B, B₋, D, D₋, muladd(c, B, gc), muladd(d, B, gs),
        muladd(k * c, B, ac), muladd(k * d, B, as), muladd(c, D, zc), muladd(d, D, zs),
    )
end

@inline function _column_init(::_RegularGeometry, C, S, m, Amm)
    c, d = @inbounds _coef(C, m, m), _sine(S, m, m)
    gc, gs = c * Amm, d * Amm
    o = zero(Amm)
    return (Amm, o, o, o, o, o, gc, gs, zero(gc), zero(gc), zero(gc), zero(gc))
end
@inline function _column_step(g::_RegularGeometry, st, (α, γ), c, d, n, m)
    R, R₋, Z, Z₋, Q, Q₋, gc, gs, ac, as, zc, zs = st
    αz, γq = α * g.z, γ * g.q
    R, R₋, Z, Z₋, Q, Q₋ = muladd(αz, R, -γq * R₋), R,
        muladd(α, R, muladd(αz, Z, -γq * Z₋)), Z,
        muladd(αz, Q, -γ * muladd(g.q, Q₋, R₋)), Q
    return (
        R, R₋, Z, Z₋, Q, Q₋, muladd(c, R, gc), muladd(d, R, gs),
        muladd(c, Q, ac), muladd(d, Q, as), muladd(c, Z, zc), muladd(d, Z, zs),
    )
end

@inline _column_sums(st::Tuple) = ntuple(i -> st[length(st) - 6 + i], Val(6))

Base.@propagate_inbounds _step(g, st, tab, norm, K, C, S, n, m) =
    _column_step(g, st, _recurrence(tab, norm, K, n, m), _coef(C, n, m), _sine(S, n, m), n, m)

@inline function _column(g, norm, tab, K, C, S, m, N, seed)
    st = _column_init(g, C, S, m, seed)
    @inbounds for n in (m + 1):N
        st = _step(g, st, tab, norm, K, C, S, n, m)
    end
    return _column_sums(st)
end

# Orders m and m + 1 (≤ N) as two interleaved, independent recurrences.
@inline function _column_pair(g, norm, tab, K, C, S, m, N, seed₀, seed₁)
    @inbounds begin
        st₀ = _step(g, _column_init(g, C, S, m, seed₀), tab, norm, K, C, S, m + 1, m)
        st₁ = _column_init(g, C, S, m + 1, seed₁)
        for n in (m + 2):N
            st₀ = _step(g, st₀, tab, norm, K, C, S, n, m)
            st₁ = _step(g, st₁, tab, norm, K, C, S, n, m + 1)
        end
    end
    return _column_sums(st₀), _column_sums(st₁)
end

# Accumulators (V, A, Z, Sₓ, Sᵧ) += column m with ζᵐ = E + iF, ζᵐ⁻¹ = E₋ + iF₋.
@inline function _accumulate((V, A, Z, Sₓ, Sᵧ), (gc, gs, ac, as, zc, zs), m, E, F, E₋, F₋)
    return (
        muladd(E, gc, muladd(F, gs, V)),
        muladd(E, ac, muladd(F, as, A)),
        muladd(E, zc, muladd(F, zs, Z)),
        muladd(m, muladd(E₋, gc, F₋ * gs), Sₓ),
        muladd(m, muladd(E₋, gs, -F₋ * gc), Sᵧ),
    )
end

@inline _next_power(E, F, s, t) = (muladd(E, s, -F * t), muladd(F, s, E * t))

@inline function _evaluate(g, norm, tab, ::Type{K}, C, S, N, M) where {K}
    s, t = _ζ(g)
    h = _sectoral_step(g)
    seed = _seed(g)
    E, F, E₋, F₋ = one(s), zero(s), zero(s), zero(s)
    o = seed * (zero(eltype(C)) + zero(eltype(S)))
    acc = (o, o, o, o, o)
    m = 0
    while m < M
        seed₁ = seed * (_sectoral(tab, norm, K, m + 1) * h)
        sums₀, sums₁ = _column_pair(g, norm, tab, K, C, S, m, N, seed, seed₁)
        acc = _accumulate(acc, sums₀, m, E, F, E₋, F₋)
        E₋, F₋, (E, F) = E, F, _next_power(E, F, s, t)
        acc = _accumulate(acc, sums₁, m + 1, E, F, E₋, F₋)
        E₋, F₋, (E, F) = E, F, _next_power(E, F, s, t)
        m += 2
        m <= M && (seed = seed₁ * (_sectoral(tab, norm, K, m) * h))
    end
    if m == M
        acc = _accumulate(acc, _column(g, norm, tab, K, C, S, m, N, seed), m, E, F, E₋, F₋)
    end
    return _finish(g, acc)
end

@inline function _finish(g::_IrregularGeometry, (V, A, Z, Sₓ, Sᵧ))
    P = muladd(g.u, Z, A)
    return V, SVector(g.w * muladd(-P, g.s, Sₓ), g.w * muladd(-P, g.t, Sᵧ), g.w * muladd(-P, g.u, Z))
end
@inline function _finish(g::_RegularGeometry, (V, A, Z, Sₓ, Sᵧ))
    A2 = 2A
    return V, SVector(muladd(A2, g.x, Sₓ), muladd(A2, g.y, Sᵧ), muladd(A2, g.z, Z))
end

# Sₙ₀ is never read: zonal columns may hold anything there.
Base.@propagate_inbounds _sine(S, n, m) = m == 0 ? zero(eltype(S)) : _coef(S, n, m)
