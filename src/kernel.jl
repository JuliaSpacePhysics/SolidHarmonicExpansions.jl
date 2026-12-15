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
# A _Hessian geometry carries five radial weights instead of three (the sixth is
# eliminated via ∇²V = 0 in _finish), and _finish then also returns ∇∇V.
# Orders m and m + 1 are independent and run as a pair: inlined as two SIMD lanes for
# Float64 tables, otherwise as two scalar columns kept out of line to limit register pressure.

# Strip units with one(x) before promotion. Float16 and Float32 lack the exponent range
# for high degrees, so run and return in Float64. Non-float types (e.g. Dual)
# use Float64 recurrence constants.

_unitless(::Type{T}) where {T <: AbstractFloat} = T
_unitless(::Type{T}) where {T} = typeof(one(T))
_working_type(Ts::Type...) = promote_type(Float64, map(_unitless, Ts)...)
_constant_type(::Type{T}) where {T <: AbstractFloat} = T
_constant_type(::Type) = Float64

# Keep the scalar fallback out of line so both cached paths can inline without pulling in its loop.
@noinline function _evaluate_ondemand(g, normalization, ::Type{K}, C, S, N, M) where {K}
    recurrences = _OnDemandRecurrences{K, typeof(normalization)}(normalization)
    return _sum_orders(g, recurrences, C, S, N, M, _range(K, N, M)...)
end

_wrap_geometry(g, ::Val) = g
_wrap_geometry(g, ::Val{2}) = _Hessian(g)
_extract(::Val{0}, r) = first(r)
_extract(::Val, r) = r

# Keep the extended-range and cache-growth path out of line so low-degree calls stay compact.
# Specializing on `d::Val` lets Val(0) calls still dead-code-eliminate gradients across @noinline.
@noinline function _evaluate_general(g, normalization, ::Type{K}, cache, C, S, degree, order, d::Val) where {K}
    tab = _cached_table(cache, degree, order)
    tab === nothing && return _extract(d, _evaluate_ondemand(g, normalization, K, C, S, degree, order))
    return _extract(d, _sum_orders(g, tab, C, S, degree, order, _range(K, degree, order)...))
end

# Keep the Pines fallback out of line when the packed low-degree kernel can handle the call.
@noinline function _evaluate_pines_cold(e::SolidHarmonicExpansion, xyz, d::Val)
    return _evaluate_pines(e, xyz, d)
end

@inline function _evaluate_pines(e::SolidHarmonicExpansion, (ξ₁, ξ₂, ξ₃), d::Val)
    (; normalization, C, S, degree, order) = e
    W = _working_type(typeof(ξ₁), typeof(ξ₂), typeof(ξ₃), eltype(C), eltype(S))
    K = _constant_type(W)
    g = _wrap_geometry(_geometry(e, convert(W, ξ₁), convert(W, ξ₂), convert(W, ξ₃)), d)
    # Using the base table avoids an atomic load, GC frame, and rescaling (Āₙᵐ ≤ 10⁶).
    cache = K === Float64 ? recurrence_cache(normalization) : nothing
    if cache !== nothing && degree <= _BASE_DEGREE
        return _extract(d, _sum_orders(g, cache.base, C, S, degree, order, true, true, nothing))
    end
    return _evaluate_general(g, normalization, K, cache, C, S, degree, order, d)
end

@inline function _evaluate_packed(::Regular, p::_PackedCheb, ξ₁::Float64, ξ₂::Float64, ξ₃::Float64, d::Val)
    return _extract(d, _eval_cheb(p, ξ₁, ξ₂, ξ₃))
end

# Kelvin inversion: V_irr(x) = w V_reg(w² x) with w = 1/|x|.
# Guard r² ∈ (1e-14, 1e14) so |w² x|^32 stays well within Float64 range; fall back outside.
@inline function _evaluate_packed(e::Irregular, p::_PackedCheb, ξ₁::Float64, ξ₂::Float64, ξ₃::Float64, d::Val)
    r² = _radius_squared(ξ₁, ξ₂, ξ₃)
    if (r² > 1.0e-14) & (r² < 1.0e14)
        w² = inv(r²)
        w = sqrt(w²)
        y₁, y₂, y₃ = w² * ξ₁, w² * ξ₂, w² * ξ₃
        d === Val(0) && return w * first(_eval_cheb(p, y₁, y₂, y₃))
        vr, gr = _eval_cheb(p, y₁, y₂, y₃)
        α = muladd(2.0, muladd(y₁, gr[1], muladd(y₂, gr[2], y₃ * gr[3])), vr)
        w³ = w * w²
        wα = w * α
        return w * vr, SVector(
            muladd(w³, gr[1], -wα * y₁),
            muladd(w³, gr[2], -wα * y₂),
            muladd(w³, gr[3], -wα * y₃),
        )
    end
    return _evaluate_pines_cold(e, (ξ₁, ξ₂, ξ₃), d)
end

# `d` is Val(0) for V, Val(1) for (V, ∇V), or Val(2) for (V, ∇V, ∇∇V).
@inline function _evaluate_unit(e::SolidHarmonicExpansion, (ξ₁, ξ₂, ξ₃), d::Val)
    if d !== Val(2)
        W = _working_type(typeof(ξ₁), typeof(ξ₂), typeof(ξ₃), eltype(e.C), eltype(e.S))
        if W === Float64 && ξ₁ isa Float64 && ξ₂ isa Float64 && ξ₃ isa Float64
            packed = e.packed
            if packed !== nothing && !(d === Val(0) && packed.degree > 24)
                return _evaluate_packed(e, packed, ξ₁, ξ₂, ξ₃, d)
            end
            return _evaluate_pines_cold(e, (ξ₁, ξ₂, ξ₃), d)
        end
    end
    return _evaluate_pines(e, (ξ₁, ξ₂, ξ₃), d)
end

@inline _scale_result(V, scale, radius) = scale * V
@inline _scale_result((V, ∇V)::Tuple{Any, Any}, scale, radius) =
    scale * V, scale * (∇V / radius)
@inline _scale_result((V, ∇V, H)::Tuple{Any, Any, Any}, scale, radius) =
    scale * V, scale * (∇V / radius), scale * (H / radius^2)

@inline _scale_result_fast(V, scale, ::Float64) = scale * V
@inline function _scale_result_fast((V, ∇V)::Tuple{Any, Any}, scale, inv_r::Float64)
    scale isa _FastReal && V isa Float64 && return Float64(scale) * V, (Float64(scale) * inv_r) * ∇V
    return scale * V, scale * (inv_r * ∇V)
end
@inline function _scale_result_fast((V, ∇V, H)::Tuple{Any, Any, Any}, scale, inv_r::Float64)
    if scale isa _FastReal && V isa Float64
        s = Float64(scale)
        sr = s * inv_r
        return s * V, sr * ∇V, (sr * inv_r) * H
    end
    return scale * V, scale * (inv_r * ∇V), scale * ((inv_r * inv_r) * H)
end

# Keep the generic `/` scaling path out of line when a plain Float64 radius is extreme.
@noinline _evaluate_scaled(e, xyz, d::Val) =
    _scale_result(_evaluate_unit(e, map(Base.Fix2(/, e.radius), xyz), d), e.scale, e.radius)

@inline function _evaluate(e::SolidHarmonicExpansion, xyz, d::Val)
    W = _working_type(typeof(xyz[1]), typeof(xyz[2]), typeof(xyz[3]), eltype(e.C), eltype(e.S))
    if W === Float64 && xyz isa Tuple{_FastReal, _FastReal, _FastReal} && e.radius isa _FastReal
        inv_r = e.inv_radius
        inv_r > 0.0 || return _evaluate_scaled(e, xyz, d)
        scaled = (Float64(xyz[1]) * inv_r, Float64(xyz[2]) * inv_r, Float64(xyz[3]) * inv_r)
        return _scale_result_fast(_evaluate_unit(e, scaled, d), e.scale, inv_r)
    end
    return _scale_result(_evaluate_unit(e, map(Base.Fix2(/, e.radius), xyz), d), e.scale, e.radius)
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
# (G, A, Z) = (R, Q, ∂R/∂z|_{x,y}) with Q = ∂R/∂q. By degree lowering of regular solid
# harmonics, ∂Rₙ/∂z|_{x,y} = βₙᵐ Rₙ₋₁ with βₙᵐ = αₙᵐ (n² - m²) / (2n - 1) for any
# normalization, so ∇(R ζᵐ) = (2x Q, 2y Q, Z) ζᵐ + R ∇ζᵐ (avoiding 2z Q + ∂R/∂z|_q
# cancellation near the axis). No division anywhere, so the origin needs no special case.
#
# Hessian. Both kinds are F(q, z) Ψ(x, y) with Ψ = Re[(c - i d)(x + iy)ᵐ]; Ψ is harmonic in (x, y)
# and F is (q, z)-dependent, so
#   ∂ᵢ∂ⱼ(FΨ) = (2δᵢⱼ F_q + 4xᵢxⱼ F_qq + 2(xᵢδⱼ₃ + xⱼδᵢ₃) F_qz + δᵢ₃δⱼ₃ F_zz) Ψ
#             + (2xᵢ F_q + δᵢ₃ F_z) ∂ⱼΨ + (i ↔ j) + F ∂ᵢ∂ⱼΨ.
# Regular carries (R, Q, β R₋, Q_q, β Q₋) — since [∂/∂q, ∂/∂z|_{x,y}] = 0, ∂Q/∂z|_{x,y} =
# 2z Q_q + Q_z = β Q₋ — and drops Hzz via tr(H) = 0.
# Irregular has F = wᵏ Āₙᵐ(u) times w⁻ᵐ from ζ; it adds Eₙ = w⁻¹ ∂Dₙ/∂u and weight kD
# (dropping k²B via tr(H) = 0 in _finish), from which
#   F_q ∝ kB + uwD,  F_qq ∝ k(k + 2)B + (2k + 3)uwD + u²w²E,  F_qz ∝ (k + 1)D + uwE.
# The factors of w regroup so that ∇∇V = w² (same form in r̂); see _finish.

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

struct _Hessian{G}
    g::G
end
_ζ(h::_Hessian) = _ζ(h.g)
_sectoral_step(h::_Hessian) = _sectoral_step(h.g)

# Column state: (history, sums), the last two degrees of each recurrence and a (cosine, sine)
# sum per radial weight. At n = m, k = 2m + 1 and every derivative in u (or of R) vanishes.
# Zeros are written, not multiplied: IEEE c * 0 does not fold.
@inline function _column_init(g, C, S, m, seed)
    c, d = @inbounds _coef(C, m, m), _sine(S, m, m)
    return _initial_history(g, seed), _initial_sums(g, c * seed, d * seed, 2m + 1)
end

_initial_history(_, s) = (s, ntuple(_ -> zero(s), Val(3))...)
_initial_history(::_Hessian, s) = (s, ntuple(_ -> zero(s), Val(5))...)

_initial_sums(::_IrregularGeometry, gc, gs, k) = (gc, gs, k * gc, k * gs, zero(gc), zero(gc))
_initial_sums(::_RegularGeometry, gc, gs, k) = (gc, gs, ntuple(_ -> zero(gc), Val(4))...)
_initial_sums(h::_Hessian, gc, gs, k) = (_initial_sums(h.g, gc, gs, k)..., ntuple(_ -> zero(gc), Val(4))...)

@inline function _column_step(g, (history, sums), αγ, c, d, k)
    history, weights = _radial_step(g, history, αγ, k)
    return history, _add_terms(sums, c, d, weights)
end

@inline _add_terms(sums, c, d, weights) = (
    muladd(c, first(weights), sums[1]), muladd(d, first(weights), sums[2]),
    _add_terms(Base.tail(Base.tail(sums)), c, d, Base.tail(weights))...,
)
_add_terms(::Tuple{}, c, d, ::Tuple{}) = ()

@inline function _radial_step(g::_IrregularGeometry, (B, B₋, D, D₋), (α, γ), k)
    αuw, γw² = α * g.uw, γ * g.w²
    B′ = muladd(αuw, B, -γw² * B₋)
    D′ = muladd(αuw, D, muladd(α, B, -γw² * D₋))
    return (B′, B, D′, D), (B′, k * B′, D′)
end

@inline function _radial_step(g::_RegularGeometry, (R, R₋, Q, Q₋), (α, γ), k)
    αz = α * g.z
    R′ = muladd(αz, R, -(γ * g.q) * R₋)
    Q′ = muladd(αz, Q, -γ * muladd(g.q, Q₋, R₋))  # ∂R/∂q
    return (R′, R, Q′, Q), (R′, Q′, (α * k) * R)
end

# Weights (B, kB, D, kD, E); k²B is omitted via tr(H) = 0, E = w⁻¹ ∂D/∂u.
@inline function _radial_step(h::_Hessian{<:_IrregularGeometry}, (B, B₋, D, D₋, E, E₋), (α, γ), k)
    history′, (B′, kB, D′) = _radial_step(h.g, (B, B₋, D, D₋), (α, γ), k)
    g = h.g
    E′ = muladd(α * g.uw, E, muladd(α, D + D, -(γ * g.w²) * E₋))
    return (history′..., E′, E), (B′, kB, D′, k * D′, E′)
end

# Weights (R, Q, β R₋, Q_q, β Q₋); Hzz is omitted via tr(H) = 0.
@inline function _radial_step(h::_Hessian{<:_RegularGeometry}, (R, R₋, Q, Q₋, Qq, Qq₋), (α, γ), k)
    history′, (R′, Q′, βR) = _radial_step(h.g, (R, R₋, Q, Q₋), (α, γ), k)
    g = h.g
    Qq′ = muladd(α * g.z, Qq, -γ * muladd(g.q, Qq₋, Q₋ + Q₋))
    return (history′..., Qq′, Qq), (R′, Q′, βR, Qq′, (α * k) * Q)
end

# Per-step scalar factor `k`: n + 1 + m for Irregular; (n² - m²) / (2n - 1) for Regular.
_scalar_k(::_IrregularGeometry, recurrences, n, m) = n + 1 + m
_scalar_k(::_RegularGeometry, tab::RecurrenceTable, n, m) =
    (float(n - m) * float(n + m)) * _inv2n1(tab, n)
_scalar_k(::_RegularGeometry, recurrences::_OnDemandRecurrences{T}, n, m) where {T} =
    (T(n - m) * T(n + m)) * _inv2n1(recurrences, n)
_scalar_k(h::_Hessian, recurrences, n, m) = _scalar_k(h.g, recurrences, n, m)

_pair_k_init(::_IrregularGeometry, m) = _Lanes(2m + 3, 2m + 4)  # n + 1 + m at n = m + 2
_pair_k_init(::_RegularGeometry, m) = _Lanes(4m + 4, 2m + 3)    # n² - m² at n = m + 2
_pair_k_init(h::_Hessian, m) = _pair_k_init(h.g, m)

_pair_k_val(::_IrregularGeometry, tab, k, n) = k
_pair_k_val(::_RegularGeometry, tab, k, n) = k * _inv2n1(tab, n)
_pair_k_val(h::_Hessian, tab, k, n) = _pair_k_val(h.g, tab, k, n)

_pair_k_next(::_IrregularGeometry, k, n) = k + _Lanes(1.0)
_pair_k_next(::_RegularGeometry, k, n) = k + _Lanes(2n + 1)
_pair_k_next(h::_Hessian, k, n) = _pair_k_next(h.g, k, n)

Base.@propagate_inbounds _step(g, st, recurrences, C, S, n, m) =
    _column_step(g, st, _recurrence(recurrences, n, m), _coef(C, n, m), _sine(S, n, m), _scalar_k(g, recurrences, n, m))

@noinline function _column(g, recurrences, C, S, m, N, seed)
    st = _column_init(g, C, S, m, seed)
    @inbounds for n in (m + 1):N
        st = _step(g, st, recurrences, C, S, n, m)
    end
    return last(st)
end

# Closed-form step from n = m to n = m + 1 where γ = 0 and prior derivative history vanishes.
# Avoiding c * 0 prevents IEEE non-folding on the zero radial weights.
@inline function _first_step(g::_RegularGeometry, (gc, gs, _, _, _, _), αs, c, d, m, seed)
    R′ = αs * g.z
    o = zero(R′)
    return (R′, seed, o, o), (muladd(c, R′, gc), muladd(d, R′, gs), zero(gc), zero(gs), c * αs, d * αs)
end
@inline function _first_step(h::_Hessian{<:_RegularGeometry}, sums, αs, c, d, m, seed)
    (R′, s, o, _), (gc, gs, ac, as, zc, zs) = _first_step(h.g, sums, αs, c, d, m, seed)
    z = zero(gc)
    return (R′, s, o, o, o, o), (gc, gs, ac, as, zc, zs, z, z, z, z)
end
@inline function _first_step(g::_IrregularGeometry, (gc, gs, ac, as, _, _), αs, c, d, m, seed)
    B′ = αs * g.uw
    kB = (2m + 2) * B′
    return (B′, seed, αs, zero(B′)), (
        muladd(c, B′, gc), muladd(d, B′, gs),
        muladd(c, kB, ac), muladd(d, kB, as),
        c * αs, d * αs,
    )
end
@inline function _first_step(h::_Hessian{<:_IrregularGeometry}, sums, αs, c, d, m, seed)
    (B′, s, D′, o), (gc, gs, ac, as, zc, zs) = _first_step(h.g, sums, αs, c, d, m, seed)
    kD = (2m + 2) * D′
    z = zero(gc)
    return (B′, s, D′, o, o, o), (gc, gs, ac, as, zc, zs, c * kD, d * kD, z, z)
end

# Step order m alone to degree m + 1, where order m + 1 starts, so both share the loop.
@inline function _pair_init(g, recurrences, C, S, m, seed₀, seed₁)
    _, sums₀ = _column_init(g, C, S, m, seed₀)
    @inbounds begin
        αs = _alpha(recurrences, m + 1, m) * seed₀
        st₀ = _first_step(g, sums₀, αs, _coef(C, m + 1, m), _sine(S, m + 1, m), m, seed₀)
    end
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
    k = _pair_k_init(g, m)
    @inbounds for n in (m + 2):N
        αγ = map(p -> _Lanes(p...), _recurrence_pair(tab, n, m))
        c = _Lanes(_coef(C, n, m), _coef(C, n, m + 1))
        d = _Lanes(_sine(S, n, m), _coef(S, n, m + 1))
        st = _column_step(g, st, αγ, c, d, _pair_k_val(g, tab, k, n))
        k = _pair_k_next(g, k, n)
    end
    sums = last(st)
    return map(x -> _lane(x, 1), sums), map(x -> _lane(x, 2), sums)
end

# Add column m: V, A, Z += Re[(c - i d) ζᵐ] for each sum pair (c, d); (Sₓ, Sᵧ) += ∂/∂(s, t)
# of the V term, using ∂ζᵐ/∂s = m ζᵐ⁻¹ and ∂ζᵐ/∂t = i m ζᵐ⁻¹.
_initial_accumulators(_, o) = ntuple(_ -> o, Val(5))
_initial_accumulators(::_Hessian, o) = ntuple(_ -> o, Val(13))

_re(E, F, c, d) = muladd(E, c, F * d)                  # Re[(c - i d)(E + i F)]
_im(E, F, c, d) = muladd(E, d, -F * c)                 # Re[i (c - i d)(E + i F)]
_re(E, F, c, d, acc) = muladd(E, c, muladd(F, d, acc)) # acc + Re[(c - i d)(E + i F)]

function _accumulate((V, A, Z, Sₓ, Sᵧ)::NTuple{5, Any}, (gc, gs, ac, as, zc, zs), m, f)
    E, F, E₋, F₋ = f.ζ
    return (
        _re(E, F, gc, gs, V), _re(E, F, ac, as, A), _re(E, F, zc, zs, Z),
        muladd(m, _re(E₋, F₋, gc, gs), Sₓ), muladd(m, _im(E₋, F₋, gc, gs), Sᵧ),
    )
end

# Also W₄, W₅ (weights 4-5 against ζᵐ), ∂/∂(s, t) of weights 2 and 3, and the second
# derivatives (∂ₛ², ∂ₛ∂ₜ) of the V term via ∂²ζᵐ/∂s² = m (m - 1) ζᵐ⁻² (∂ₜ² = -∂ₛ²).
@inline function _accumulate(
        (V, A, Z, Sₓ, Sᵧ, W₄, W₅, Aₓ, Aᵧ, Zₓ, Zᵧ, Sₛₛ, Sₛₜ)::NTuple{13, Any},
        (gc, gs, ac, as, zc, zs, w₄c, w₄s, w₅c, w₅s), m, f
    )
    E, F, E₋, F₋, E₂, F₂ = f.ζ
    m₂ = m * (m - 1)
    return (
        _accumulate((V, A, Z, Sₓ, Sᵧ), (gc, gs, ac, as, zc, zs), m, f)...,
        _re(E, F, w₄c, w₄s, W₄), _re(E, F, w₅c, w₅s, W₅),
        muladd(m, _re(E₋, F₋, ac, as), Aₓ), muladd(m, _im(E₋, F₋, ac, as), Aᵧ),
        muladd(m, _re(E₋, F₋, zc, zs), Zₓ), muladd(m, _im(E₋, F₋, zc, zs), Zᵧ),
        muladd(m₂, _re(E₂, F₂, gc, gs), Sₛₛ), muladd(m₂, _im(E₂, F₂, gc, gs), Sₛₜ),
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

# Frame for order m: mantissas ζ = (E, F, E₋, F₋[, E₂, F₂]) of ζᵐ, ζᵐ⁻¹ and, for the Hessian,
# ζᵐ⁻², and the seed: Bₘ or Rₘ times the boost and the powers of two taken from the mantissas.
_frame(ζ, seed) = (; ζ, seed)
_initial_frame(_, h, up) = _frame((one(h), zero(h), zero(h), zero(h)), h * up)
_initial_frame(::_Hessian, h, up) = _frame((one(h), ntuple(_ -> zero(h), Val(5))...), h * up)

# Frame for order m from that of m - 1.
function _advance(f, g, recurrences, m)
    E′, F′ = _next_power(f.ζ[1], f.ζ[2], _ζ(g)...)
    return _frame((E′, F′, Base.front(Base.front(f.ζ))...), f.seed * (_sectoral(recurrences, m) * _sectoral_step(g)))
end

# When ζᵐ is small, move τ from the mantissas to the seed, at most once per pair. Testing the
# previous frame keeps the test off the seeds' critical path. Within ~1e-9 rad of the axis
# (sin²θ < τ) ζᵐ shrinks faster than that, but the orders lost are negligible and seeds still
# shrink faster than Āₙᵐ grows.
function _rescale(f, small, τ)
    a, b = ifelse(small, inv(τ), one(τ)), ifelse(small, τ, one(τ))
    return _frame(map(x -> x * a, f.ζ), f.seed * b)
end
_is_small(f, τ) = (abs(f.ζ[1]) < τ) & (abs(f.ζ[2]) < τ)
_is_small(_, ::Nothing) = false
_rescale(f, _, ::Nothing) = f

@inline function _sum_orders(g, recurrences, C, S, N, M, up, down, τ)
    h = _sectoral_step(g)
    f₀ = _initial_frame(g, h, up)
    o = f₀.seed * (zero(eltype(C)) + zero(eltype(S)))
    acc = _initial_accumulators(g, o)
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
        sums = m == N ? last(_column_init(g, C, S, m, f₀.seed)) : _column(g, recurrences, C, S, m, N, f₀.seed)
        acc = _accumulate(acc, sums, m, f₀)
    end
    return _finish(g, map(a -> a * down, acc))
end

function _finish(g::_IrregularGeometry, (V, A, Z, Sₓ, Sᵧ))
    V_u = g.w * Z
    P = muladd(g.u, V_u, A)
    return V, SVector(g.w * muladd(-P, g.s, Sₓ), g.w * muladd(-P, g.t, Sᵧ), g.w * muladd(-P, g.u, V_u))
end
function _finish(g::_RegularGeometry, (V, A, Vz, Sₓ, Sᵧ))
    A2 = 2A
    return V, SVector(muladd(A2, g.x, Sₓ), muladd(A2, g.y, Sᵧ), Vz)
end

# The Hessian expansion in the header comment, grouped by tensor structure:
#   Hᵢⱼ = a₀ δᵢⱼ + a₁ rᵢrⱼ + a₂ (rᵢδⱼ₃ + rⱼδᵢ₃) + rᵢbⱼ + rⱼbᵢ + δᵢ₃cⱼ + δⱼ₃cᵢ + dᵢⱼ,
# with b, c in the (x, y) plane, d = [dₛₛ dₛₜ; dₛₜ -dₛₛ] there, and Hzz = -(Hxx + Hyy) by ∇²V = 0.
function _symmetric_hessian((x, y, z), a₀, a₁, a₂, (bₓ, bᵧ), (cₓ, cᵧ), dₛₛ, dₛₜ)
    Hxx = a₀ + x * (x * a₁ + 2bₓ) + dₛₛ
    Hyy = a₀ + y * (y * a₁ + 2bᵧ) - dₛₛ
    Hzz = -(Hxx + Hyy)
    Hxy = x * (y * a₁ + bᵧ) + y * bₓ + dₛₜ
    Hxz = x * (z * a₁ + a₂) + z * bₓ + cₓ
    Hyz = y * (z * a₁ + a₂) + z * bᵧ + cᵧ
    return SMatrix{3, 3}(Hxx, Hxy, Hxz, Hxy, Hyy, Hyz, Hxz, Hyz, Hzz)
end

function _finish(h::_Hessian{<:_IrregularGeometry}, (V, A, Z, Sₓ, Sᵧ, KD, E, Aₓ, Aᵧ, Zₓ, Zᵧ, Sₛₛ, Sₛₜ))
    g = h.g
    V, ∇V = _finish(g, (V, A, Z, Sₓ, Sᵧ))
    (; s, t, u, w, w²) = g
    Ẑ, K̂D, Ê, Ẑₓ, Ẑᵧ = w * Z, w * KD, w² * E, w * Zₓ, w * Zᵧ
    a₀ = -muladd(u, Ẑ, A)
    bₓ, bᵧ = -muladd(u, Ẑₓ, Aₓ), -muladd(u, Ẑᵧ, Aᵧ)
    # K² = A + 2u Ẑ - 2(s bₓ + t bᵧ) - (1 - u²) Ê from tr(H) = 0.
    a₁ = muladd(u, 2K̂D + 5Ẑ, 3A) - 2 * muladd(s, bₓ, t * bᵧ) + muladd(2u, u, -one(u)) * Ê
    a₂ = -muladd(u, Ê, K̂D + Ẑ)
    H = _symmetric_hessian((s, t, u), a₀, a₁, a₂, (bₓ, bᵧ), (Ẑₓ, Ẑᵧ), Sₛₛ, Sₛₜ)
    return V, ∇V, w² * H
end

function _finish(h::_Hessian{<:_RegularGeometry}, (V, A, Vz, Sₓ, Sᵧ, W₄, W₅, Aₓ, Aᵧ, Zₓ, Zᵧ, Sₛₛ, Sₛₜ))
    g = h.g
    V, ∇V = _finish(g, (V, A, Vz, Sₓ, Sᵧ))
    # W₅ = ∑ (∂Q/∂z|_{x,y}) Ψ and (Zₓ, Zᵧ) = ∑ (∂R/∂z|_{x,y}) ∂/∂(x, y) Ψ already include the z terms.
    H = _symmetric_hessian((g.x, g.y, zero(g.z)), 2A, 4W₄, 2W₅, (2Aₓ, 2Aᵧ), (Zₓ, Zᵧ), Sₛₛ, Sₛₜ)
    return V, ∇V, H
end

# Sₙ₀ is never read: zonal columns may hold anything there.
Base.@propagate_inbounds _sine(S, n, m) = m == 0 ? zero(eltype(S)) : _coef(S, n, m)
