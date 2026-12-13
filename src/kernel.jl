# Evaluation at a point ξ = x / radius, returning V and ∇V in units of `scale` and `scale / radius`.
#
# Neither kernel divides by sin θ (Pines 1973). With
# P̄ₙᵐ(cos θ) = Āₙᵐ(cos θ) sinᵐθ, the factor sinᵐθ {cos, sin}(mφ) = {Re, Im} ζᵐ is a polynomial in
# x/r, y/r, and so is Āₙᵐ in z/r. The recurrence in n at fixed m runs on Āₙᵐ and is fused with
# the coefficient sums ("column sums"), so no basis is stored and the cost is O(N M) per point.
# Each column is one serial recurrence, so columns are processed in pairs to overlap latency;
# column loops stay out of line, which keeps the driver from crowding their registers.

# Working arithmetic: the promoted unitless type of positions and coefficients (`one` strips
# units), except that narrow IEEE floats run and return in Float64 (their exponent range
# cannot hold high-degree terms and scalar Float64 is no slower). Recurrence constants
# use the working precision; other number types (e.g. dual numbers) take Float64 constants.
_working(::Type{T}) where {T <: Union{Float16, Float32}} = Float64
_working(::Type{T}) where {T} = T
_constant_type(::Type{T}) where {T <: AbstractFloat} = T
_constant_type(::Type) = Float64

@inline function _evaluate(e::SolidHarmonicExpansion, ξ₁, ξ₂, ξ₃)
    (; normalization, C, S, degree, order) = e
    W = _working(promote_type(map(x -> typeof(float(one(x))), (ξ₁, ξ₂, ξ₃, zero(eltype(C)), zero(eltype(S))))...))
    K = _constant_type(W)
    tab = _table(normalization, K, degree)
    x, y, z = convert(W, ξ₁), convert(W, ξ₂), convert(W, ξ₃)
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
# The radial factor for n = m is wᵐ⁺¹ (irregular) or 1 (regular).
@inline _sectoral_step(g::_IrregularGeometry) = g.w
@inline _sectoral_step(g::_RegularGeometry) = one(g.q)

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

@noinline function _column(g, norm, tab, ::Type{K}, C, S, m, N, seed) where {K}
    st = _column_init(g, C, S, m, seed)
    @inbounds for n in (m + 1):N
        st = _step(g, st, tab, norm, K, C, S, n, m)
    end
    return _column_sums(st)
end

# Orders m and m + 1 (≤ N) as two interleaved, independent recurrences.
@noinline function _column_pair(g, norm, tab, ::Type{K}, C, S, m, N, seed₀, seed₁) where {K}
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
@inline function _accumulate((V, A, Z, Sₓ, Sᵧ), (gc, gs, ac, as, zc, zs), m, (E, F, E₋, F₋, _))
    return (
        muladd(E, gc, muladd(F, gs, V)),
        muladd(E, ac, muladd(F, as, A)),
        muladd(E, zc, muladd(F, zs, Z)),
        muladd(m, muladd(E₋, gc, F₋ * gs), Sₓ),
        muladd(m, muladd(E₋, gs, -F₋ * gc), Sᵧ),
    )
end

@inline _next_power(E, F, s, t) = (muladd(E, s, -F * t), muladd(F, s, E * t))

# Extended range. Āₙᵐ (sin-free) overflows near the poles at high order while ζᵐ ~ sinᵐθ
# underflows, although their product P̄ₙᵐ is moderate. So ζᵐ is carried as a mantissa
# (E, F) times 2ᵏ, renormalized when small, and each column's seed carries the 2ᵏ: column
# values then track P̄ₙᵐ rather than Āₙᵐ. A fixed boost 2ᵀ keeps seeds of columns that
# only become significant at high degree from underflowing; it is removed at the end.
# All factors are powers of two, so no rounding is introduced.
#
# The boost matters only when the smallest significant sectoral term nears the bottom of the
# exponent range. Order m first matters at sin θ ≈ m / N, where sinᵐθ ≈ (m / N)ᵐ: over m ≤ M
# that is 2^-b with b = M log₂(N / M), or N / (e ln 2) once M ≥ N / e. Low orders (and zonal
# models) get no boost, keeping the full range for deep downward continuation or large r.
# Column values reach 2ᵀ / τ times P̄ₙᵐ (D values n² more), so T stays well below floatmax.
@inline function _range(::Type{K}, N, M) where {K <: Base.IEEEFloat}
    e = exponent(floatmax(K))
    τ = ldexp(one(K), -(e ÷ 16))
    N <= (e - 32) * ℯ * log(2) && return one(K), one(K), τ  # b ≤ N / (e ln 2): no boost
    b = M == 0 ? 0.0 : 3M >= N ? N / (ℯ * log(2)) : M * log2(N / M)
    T = clamp(ceil(Int, b) - e + 32, 0, 3e ÷ 4)
    return ldexp(one(K), T), ldexp(one(K), -T), τ
end
@inline _range(::Type, N, M) = (true, true, false)  # wide exponent range: never rescale

# Column frame: ζᵐ and ζᵐ⁻¹ as mantissas sharing one exponent, and the scaled seed.
@inline function _advance((E, F, _, _, seed), s, t, factor)
    E′, F′ = _next_power(E, F, s, t)
    return (E′, F′, E, F, seed * factor)
end

# Moves a factor τ from the mantissas to the seed when ζᵐ is small, at most once per pair.
# Decided from the previous frame so the test is off the seeds' critical path. Where ζ
# shrinks faster than that (sin²θ < τ, within ~1e-9 rad of the axis), the orders it drops
# are negligible and the seeds still shrink faster than Āₙᵐ grows.
@inline function _rescale((E, F, E₋, F₋, seed), small, τ)
    a, b = ifelse(small, inv(τ), one(τ)), ifelse(small, τ, one(τ))
    return (E * a, F * a, E₋ * a, F₋ * a, seed * b)
end
@inline _is_small((E, F, _, _, _), τ) = (abs(E) < τ) & (abs(F) < τ)
@inline _is_small(_, ::Bool) = false
@inline _rescale(f, _, ::Bool) = f

@inline function _evaluate(g, norm, tab, ::Type{K}, C, S, N, M) where {K}
    s, t = _ζ(g)
    h = _sectoral_step(g)
    up, down, τ = _range(K, N, M)
    f₀ = (one(s), zero(s), zero(s), zero(s), h * up)
    o = f₀[5] * (zero(eltype(C)) + zero(eltype(S)))
    acc = (o, o, o, o, o)
    m = 0
    while m < M
        f₁ = _advance(f₀, s, t, _sectoral(tab, norm, K, m + 1) * h)
        small = _is_small(f₁, τ)
        sums₀, sums₁ = _column_pair(g, norm, tab, K, C, S, m, N, f₀[5], f₁[5])
        acc = _accumulate(_accumulate(acc, sums₀, m, f₀), sums₁, m + 1, f₁)
        m += 2
        m <= M && (f₀ = _rescale(_advance(f₁, s, t, _sectoral(tab, norm, K, m) * h), small, τ))
    end
    if m == M
        acc = _accumulate(acc, _column(g, norm, tab, K, C, S, m, N, f₀[5]), m, f₀)
    end
    return _finish(g, map(a -> a * down, acc))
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
