# Coordinates arrive in units of the reference radius; the caller applies `scale`.
#
# With P̄ₙᵐ(cos θ) = Āₙᵐ(cos θ) sinᵐθ, each term factors as
#   (radial factor · Āₙᵐ) · Re[(Cₙᵐ - i Sₙᵐ) ζᵐ],   ζ = sin θ e^{iφ} (times r if regular).
# Āₙᵐ is a polynomial in cos θ, so nothing divides by sin θ at the poles (Pines 1973).
#
# Per order m:
#   _column      runs the degree recurrence n = m:N for radial weights (G, A, Z)ₙ and
#                returns Σₙ (Cₙᵐ G, Sₙᵐ G, Cₙᵐ A, Sₙᵐ A, Cₙᵐ Z, Sₙᵐ Z)ₙ
#   _accumulate  combines these with ζᵐ into (V, A, Z) and with ∂ζᵐ into (Sₓ, Sᵧ)
#   _finish      maps (V, A, Z, Sₓ, Sᵧ) to ∇V
# Orders m and m + 1 are independent and run as a pair: inlined as two SIMD lanes for
# Float64 tables, otherwise as two scalar columns kept out of line to limit register pressure.

# Strip units with one(x) before promotion. Float16 and Float32 lack the exponent range
# for high degrees, so run and return in Float64. Non-float types (e.g. Dual)
# use Float64 recurrence constants.

_working(::Type{T}) where {T <: Union{Float16, Float32}} = Float64
_working(::Type{T}) where {T} = T
_constant_type(::Type{T}) where {T <: AbstractFloat} = T
_constant_type(::Type) = Float64

@inline function _evaluate(e::SolidHarmonicExpansion, ξ₁, ξ₂, ξ₃)
    (; normalization, C, S, degree, order) = e
    W = _working(promote_type(map(x -> typeof(float(one(x))), (ξ₁, ξ₂, ξ₃, zero(eltype(C)), zero(eltype(S))))...))
    K = _constant_type(W)
    recurrences = _recurrences(normalization, K, degree)
    x, y, z = convert(W, ξ₁), convert(W, ξ₂), convert(W, ξ₃)
    return _evaluate(_geometry(e, x, y, z), recurrences, K, C, S, degree, order)
end

# Radial weights. Each recurrence below differentiates P̄ₙᵐ = α cos θ P̄ₙ₋₁ᵐ - γ P̄ₙ₋₂ᵐ.
#
# Irregular, with w = 1/r, (s, t, u) = r̂, ζ = s + it: Bₙ = wⁿ⁺¹ Āₙᵐ(u), Dₙ = w⁻¹ ∂Bₙ/∂u, and
# (G, A, Z) = (B, kB, D) with k = n + 1 + m. Writing V = V(r, s, t, u),
#   ∇V = w [(V_s, V_t, V_u) - r̂ (s V_s + t V_t + u V_u - r V_r)],
# where s V_s + t V_t = m V (ζᵐ is homogeneous) and r V_r = -(n + 1) V termwise, so the
# bracket is A + u V_u. D omits a factor w to save a multiply per degree; _finish restores it.
#
# Regular, with ζ = x + iy, q = r²: Rₙ = rⁿ⁻ᵐ Āₙᵐ(z / r) is a polynomial in z and q, and
# (G, A, Z) = (R, ∂R/∂q, ∂R/∂z), so ∇(R ζᵐ) = (2x A, 2y A, 2z A + Z) ζᵐ + R ∇ζᵐ.
# No division anywhere, so the origin needs no special case.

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

_radius_squared(x, y, z) = muladd(x, x, muladd(y, y, z * z))

function _geometry(::Irregular, x, y, z)
    w = inv(sqrt(_radius_squared(x, y, z)))
    u = z * w
    return _IrregularGeometry(x * w, y * w, u, w, u * w, w * w)
end
_geometry(::Regular, x, y, z) = _RegularGeometry(x, y, z, _radius_squared(x, y, z))

_ζ(g::_IrregularGeometry) = (g.s, g.t)
_ζ(g::_RegularGeometry) = (g.x, g.y)
# Radial factor gained per order: Bₘ carries wᵐ⁺¹, Rₘ carries none.
_sectoral_step(g::_IrregularGeometry) = g.w
_sectoral_step(g::_RegularGeometry) = one(g.q)

# Column state: (history, sums), the last two degrees of each recurrence and the six sums.
# At n = m, k = 2m + 1. Zeros are written, not multiplied: IEEE c * 0 does not fold.
@inline function _column_init(g, C, S, m, seed)
    c, d = @inbounds _coef(C, m, m), _sine(S, m, m)
    gc, gs = c * seed, d * seed
    o = zero(seed)
    if g isa _IrregularGeometry
        history = (seed, o, o, o)
        ac, as = (2m + 1) * gc, (2m + 1) * gs
    else
        history = (seed, o, o, o, o, o)
        ac, as = zero(gc), zero(gc)
    end
    return history, (gc, gs, ac, as, zero(gc), zero(gc))
end

@inline function _column_step(g, (history, sums), αγ, c, d, k)
    history, weights = _radial_step(g, history, αγ, k)
    return history, _add_terms(sums, c, d, weights)
end

@inline _add_terms((gc, gs, ac, as, zc, zs), c, d, (G, A, Z)) = (
    muladd(c, G, gc), muladd(d, G, gs),
    muladd(c, A, ac), muladd(d, A, as),
    muladd(c, Z, zc), muladd(d, Z, zs),
)

@inline function _radial_step(g::_IrregularGeometry, (B, B₋, D, D₋), (α, γ), k)
    αuw, γw² = α * g.uw, γ * g.w²
    B′ = muladd(αuw, B, -γw² * B₋)
    D′ = muladd(αuw, D, muladd(α, B, -γw² * D₋))
    return (B′, B, D′, D), (B′, k * B′, D′)
end

@inline function _radial_step(g::_RegularGeometry, (R, R₋, Z, Z₋, Q, Q₋), (α, γ), k)
    αz, γq = α * g.z, γ * g.q
    R′ = muladd(αz, R, -γq * R₋)
    Z′ = muladd(α, R, muladd(αz, Z, -γq * Z₋))  # ∂/∂z
    Q′ = muladd(αz, Q, -γ * muladd(g.q, Q₋, R₋))  # ∂/∂q
    return (R′, R, Z′, Z, Q′, Q), (R′, Q′, Z′)
end

Base.@propagate_inbounds _step(g, st, recurrences, C, S, n, m) =
    _column_step(g, st, _recurrence(recurrences, n, m), _coef(C, n, m), _sine(S, n, m), n + 1 + m)

@noinline function _column(g, recurrences, C, S, m, N, seed)
    st = _column_init(g, C, S, m, seed)
    @inbounds for n in (m + 1):N
        st = _step(g, st, recurrences, C, S, n, m)
    end
    return last(st)
end

# Step order m alone to degree m + 1, where order m + 1 starts, so both share the loop.
@inline function _pair_init(g, recurrences, C, S, m, seed₀, seed₁)
    st₀ = _column_init(g, C, S, m, seed₀)
    st₀ = @inbounds _step(g, st₀, recurrences, C, S, m + 1, m)
    return st₀, _column_init(g, C, S, m + 1, seed₁)
end

@noinline function _column_pair(g, recurrences, C, S, m, N, seed₀, seed₁)
    st₀, st₁ = _pair_init(g, recurrences, C, S, m, seed₀, seed₁)
    @inbounds for n in (m + 2):N
        st₀ = _step(g, st₀, recurrences, C, S, n, m)
        st₁ = _step(g, st₁, recurrences, C, S, n, m + 1)
    end
    return last(st₀), last(st₁)
end

@inline function _column_pair(
        g, tab::RecurrenceTable,
        C::AbstractArray{<:Union{Float32, Float64}}, S::AbstractArray{<:Union{Float32, Float64}},
        m, N, seed₀::Float64, seed₁::Float64
    )
    st₀, st₁ = _pair_init(g, tab, C, S, m, seed₀, seed₁)
    st = map((a, b) -> map(_Lanes, a, b), st₀, st₁)
    k = _Lanes(2m + 3, 2m + 4)  # n + 1 + m at n = m + 2
    @inbounds for n in (m + 2):N
        αγ = map(p -> _Lanes(p...), _recurrence_pair(tab, n, m))
        c = _Lanes(_coef(C, n, m), _coef(C, n, m + 1))
        d = _Lanes(_sine(S, n, m), _coef(S, n, m + 1))
        st = _column_step(g, st, αγ, c, d, k)
        k += _Lanes(1.0)
    end
    sums = last(st)
    return map(x -> _lane(x, 1), sums), map(x -> _lane(x, 2), sums)
end

# Add column m: V, A, Z += Re[(c - i d) ζᵐ] for each sum pair (c, d); (Sₓ, Sᵧ) += ∂/∂(s, t)
# of the V term, using ∂ζᵐ/∂s = m ζᵐ⁻¹ and ∂ζᵐ/∂t = i m ζᵐ⁻¹.
function _accumulate((V, A, Z, Sₓ, Sᵧ), (gc, gs, ac, as, zc, zs), m, (; E, F, E₋, F₋))
    return (
        muladd(E, gc, muladd(F, gs, V)),
        muladd(E, ac, muladd(F, as, A)),
        muladd(E, zc, muladd(F, zs, Z)),
        muladd(m, muladd(E₋, gc, F₋ * gs), Sₓ),
        muladd(m, muladd(E₋, gs, -F₋ * gc), Sᵧ),
    )
end

_next_power(E, F, s, t) = (muladd(E, s, -F * t), muladd(F, s, E * t))

# Extended range. Near the poles at high order, Āₙᵐ overflows while ζᵐ ~ sinᵐθ underflows,
# though their product P̄ₙᵐ is moderate. So ζᵐ is kept as a mantissa whose powers of two move
# into the column seeds; column values then track P̄ₙᵐ rather than Āₙᵐ. Powers of two are exact.
#
# _range returns (up, down, τ): a boost 2ᵀ on every seed, removed at the end, and the rescale
# threshold τ. The boost keeps seeds of orders that matter only at high degree from
# underflowing: order m first matters near sin θ ≈ m / N, at size (m / N)ᵐ = 2⁻ᵇ with
# b ≈ max over m ≤ M of m log₂(N / m) (N / (e ln 2) at m = N / e). T lifts only that far, so
# low-order and zonal models keep the full range for deep downward continuation or large r.
# Column values reach 2ᵀ / τ · P̄ₙᵐ (D a further n² r), so T stays well below floatmax.
@inline function _range(::Type{K}, N, M) where {K <: Base.IEEEFloat}
    e = exponent(floatmax(K))
    τ = ldexp(one(K), -(e ÷ 16))
    N <= (e - 32) * ℯ * log(2) && return one(K), one(K), τ  # b ≤ N / (e ln 2): no boost
    b = M == 0 ? 0.0 : 3M >= N ? N / (ℯ * log(2)) : M * log2(N / M)
    T = clamp(ceil(Int, b) - e + 32, 0, 3e ÷ 4)
    return ldexp(one(K), T), ldexp(one(K), -T), τ
end
_range(::Type, N, M) = (true, true, nothing)  # wide exponent range: never rescale

# Frame for order m: ζᵐ = E + iF and ζᵐ⁻¹ = E₋ + iF₋ as mantissas, and the seed: Bₘ or Rₘ
# times the boost and the powers of two taken from the mantissas.
_frame(E, F, E₋, F₋, seed) = (; E, F, E₋, F₋, seed)

# Frame for order m from that of m - 1.
function _advance(f, g, recurrences, m)
    E′, F′ = _next_power(f.E, f.F, _ζ(g)...)
    return _frame(E′, F′, f.E, f.F, f.seed * (_sectoral(recurrences, m) * _sectoral_step(g)))
end

# When ζᵐ is small, move τ from the mantissas to the seed, at most once per pair. Testing the
# previous frame keeps the test off the seeds' critical path. Within ~1e-9 rad of the axis
# (sin²θ < τ) ζᵐ shrinks faster than that, but the orders lost are negligible and seeds still
# shrink faster than Āₙᵐ grows.
function _rescale(f, small, τ)
    a, b = ifelse(small, inv(τ), one(τ)), ifelse(small, τ, one(τ))
    return _frame(f.E * a, f.F * a, f.E₋ * a, f.F₋ * a, f.seed * b)
end
_is_small(f, τ) = (abs(f.E) < τ) & (abs(f.F) < τ)
_is_small(_, ::Nothing) = false
_rescale(f, _, ::Nothing) = f

@inline function _evaluate(g, recurrences, ::Type{K}, C, S, N, M) where {K}
    up, down, τ = _range(K, N, M)
    h = _sectoral_step(g)
    f₀ = _frame(one(h), zero(h), zero(h), zero(h), h * up)
    o = f₀.seed * (zero(eltype(C)) + zero(eltype(S)))
    acc = (o, o, o, o, o)
    m = 0
    while m < M  # orders m, m + 1 per pass; f₀ and f₁ are their frames
        f₁ = _advance(f₀, g, recurrences, m + 1)
        small = _is_small(f₁, τ)
        sums₀, sums₁ = _column_pair(g, recurrences, C, S, m, N, f₀.seed, f₁.seed)
        acc = _accumulate(_accumulate(acc, sums₀, m, f₀), sums₁, m + 1, f₁)
        m += 2
        m <= M && (f₀ = _rescale(_advance(f₁, g, recurrences, m), small, τ))
    end
    if m == M
        acc = _accumulate(acc, _column(g, recurrences, C, S, m, N, f₀.seed), m, f₀)
    end
    return _finish(g, map(a -> a * down, acc))
end

function _finish(g::_IrregularGeometry, (V, A, Z, Sₓ, Sᵧ))
    V_u = g.w * Z
    P = muladd(g.u, V_u, A)
    return V, SVector(g.w * muladd(-P, g.s, Sₓ), g.w * muladd(-P, g.t, Sᵧ), g.w * muladd(-P, g.u, V_u))
end
function _finish(g::_RegularGeometry, (V, A, Z, Sₓ, Sᵧ))
    A2 = 2A
    return V, SVector(muladd(A2, g.x, Sₓ), muladd(A2, g.y, Sᵧ), muladd(A2, g.z, Z))
end

# Sₙ₀ is never read: zonal columns may hold anything there.
Base.@propagate_inbounds _sine(S, n, m) = m == 0 ? zero(eltype(S)) : _coef(S, n, m)
