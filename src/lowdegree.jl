# Low-degree fast path: 4-output (V, ∂ₓV, ∂ᵧV, ∂_zV) coefficients in a Chebyshev-scaled
# regular basis R̃ₘᵐ = 1, R̃ₘ₊₁ᵐ = 2z, R̃ₙᵐ = 2z R̃ₙ₋₁ᵐ - γ̃ₙᵐ q R̃ₙ₋₂ᵐ (q = r²).
# Derivatives of regular harmonics are regular harmonics of degree n - 1, so all four
# outputs share one recurrence. Irregular uses Kelvin inversion: V_irr(x) = w V_reg(w² x).

_cheb_neg_gamma(n, m) = -4 * (n - 1 - m) * (n - 1 + m) / ((2n - 3) * (2n - 1))

# Mutable so calls pass a pointer rather than copying `snapshot`'s fields.
mutable struct PackedExpansion{K <: SolidHarmonicKind, E <: DirectExpansion{K}} <: SolidHarmonicExpansion{K}
    const snapshot::E
    const terms::Vector{Float64}
    const nγ::Vector{Float64}
    const table_order::Int
end

_model(e::DirectExpansion) = e
_model(p::PackedExpansion) = p.snapshot
Base.show(io::IO, p::PackedExpansion) = print(io, "pack(", p.snapshot, ")")

# With a = C + iS, the m = 0 source contributes twice to m = 1 (no negative-order partner).
Base.@propagate_inbounds function _grad_coeffs_cheb(a, n, m)
    lo, hi = n + 1 - m, n + 1 + m
    d = inv(2n + 1)
    left = m == 0 ? 0.0im : -((m == 1 ? 4.0 : 2.0) * lo * (lo + 1) * d) * _coef(a, n + 1, m - 1)
    right = (0.5 * hi * (hi + 1) * d) * _coef(a, n + 1, m + 1)
    z = (2 * lo * hi * d) * _coef(a, n + 1, m)
    return left + right, im * (left - right), z
end

function _copy_lower(C, N, M)
    A = zeros(eltype(C), N + 1, M + 1)
    @inbounds for m in 0:M, n in m:N
        A[n + 1, m + 1] = _coef(C, n, m)
    end
    return A
end

_term_count(N, M) = (M + 1) * (2N + 2 - M) ÷ 2

"""
    pack(e::SolidHarmonicExpansion)

Snapshot `e` into precomputed tables for faster low-degree `gradient` and
`value_and_gradient` at `Float64` positions (roughly `degree ≲ 50`); other calls
fall back to the snapshot. Coefficients must convert to `Float64`.
"""
pack(p::PackedExpansion) = p
function pack(e::DirectExpansion{K}) where {K}
    (; normalization, C, S, radius, scale) = e
    N, M = e.degree, e.order
    # Copy the active block so later edits to C, S cannot desynchronize the snapshot.
    c = _copy_lower(C, N, M)
    s = M == 0 ? zeros(eltype(S), 0, 0) : _copy_lower(S, N, M)
    snapshot = SolidHarmonicExpansion{K}(normalization, c, s; radius, scale)

    # Differentiation can raise order by 1 while lowering degree by 1.
    M_eval = M < N - 1 ? M + 1 : M
    a = _scaled_coefficients(normalization, c, s, N, M, M_eval)
    terms, nγ = _cheb_terms(a, N, M_eval)
    return PackedExpansion(snapshot, terms, nγ, M_eval)
end

# Share the packing loops across input layouts, radial kinds and scale types.
@noinline function _scaled_coefficients(normalization, c, s, N, M, M_eval)
    # Zero padding covers the neighboring orders and degree read by differentiation.
    a = zeros(ComplexF64, N + 2, M_eval + 2)
    seed = 1.0
    @inbounds for m in 0:M
        m > 0 && (seed *= sectoral(normalization, Float64, m))
        sc = seed
        for n in m:N
            n > m && (sc *= 0.5 * first(recurrence(normalization, Float64, n, m)))
            sv = m == 0 ? 0.0 : Float64(_coef(s, n, m))
            a[n + 1, m + 1] = sc * complex(Float64(_coef(c, n, m)), sv)
        end
    end

    return a
end

@noinline function _cheb_terms(a, N, M_eval)
    nterms = _term_count(N, M_eval)
    terms = Vector{Float64}(undef, 8nterms)
    nγ = zeros(nterms)
    i = 1
    @inbounds for m in 0:M_eval
        for n in m:N
            n >= m + 2 && (nγ[i] = _cheb_neg_gamma(n, m))
            coeffs = (_coef(a, n, m), _grad_coeffs_cheb(a, n, m)...)
            k = 8i - 8
            for j in 1:4
                terms[k + j] = real(coeffs[j])
                terms[k + 4 + j] = imag(coeffs[j])
            end
            i += 1
        end
    end
    return terms, nγ
end

@inline function _get_term(terms::Vector{Float64}, i::Int)
    k = 8i - 8
    return @inbounds (
        _Lanes(terms[k + 1], terms[k + 2], terms[k + 3], terms[k + 4]),
        _Lanes(terms[k + 5], terms[k + 6], terms[k + 7], terms[k + 8]),
    )
end

@inline _add_cheb_term(R, term, sums) = map((a, b) -> muladd(R, a, b), term, sums)

@inline function _cheb_column(terms, nγ, i, len, z2, q)
    sums = _get_term(terms, i)
    len == 1 && return sums
    sums = _add_cheb_term(z2, _get_term(terms, i + 1), sums)
    prev, R = 1.0, z2
    @inbounds for d in 2:(len - 1)
        prev, R = R, muladd(z2, R, (nγ[i + d] * q) * prev)
        sums = _add_cheb_term(R, _get_term(terms, i + d), sums)
    end
    return sums
end

# Order m = 0 has no sine part; LLVM drops the unused imaginary sums after inlining.
# Out of line so every caller chain (function × position type × model) shares one compiled body.
@noinline function _cheb_sum(terms, nγ, N, M, x, y, z, q)
    z2 = 2z
    acc, _ = _cheb_column(terms, nγ, 1, N + 1, z2, q)
    i = N + 2
    E, F = x, y
    for m in 1:M
        len = N + 1 - m
        c, s = _cheb_column(terms, nγ, i, len, z2, q)
        i += len
        acc = muladd(E, c, muladd(F, s, acc))
        E, F = _next_power(E, F, x, y)
    end
    return acc.v
end

@inline function _eval_cheb(p::PackedExpansion, x, y, z, q)
    acc = _Lanes{4}(_cheb_sum(p.terms, p.nγ, p.snapshot.degree, p.table_order, x, y, z, q))
    return _lane(acc, 1), SVector(_lane(acc, 2), _lane(acc, 3), _lane(acc, 4))
end

@inline _evaluate_kernel(p::PackedExpansion, g, d::Val) = _evaluate_kernel(p.snapshot, g, d)
# No extended-range rescaling: finite through N ≤ 1000 near |x| ~ radius.
@inline _evaluate_kernel(p::PackedExpansion, g::_RegularGeometry{Float64}, ::Val{1}) =
    _eval_cheb(p, g.x, g.y, g.z, g.q)
@inline _evaluate_kernel(p::PackedExpansion, g::_IrregularGeometry{Float64}, ::Val{1}) =
    _kelvin_gradient(p, g.w * SVector(g.s, g.t, g.u), g.w², g.w)

# Kelvin point y = w² x (w = 1/|x|): ∇(w V_reg(y)) = w (w² ∇V_reg - (2 y⋅∇V_reg + V_reg) y).
@inline function _kelvin_gradient(p, y, w², w)
    v, grad = _eval_cheb(p, y[1], y[2], y[3], w²)
    α = muladd(2, muladd(y[1], grad[1], muladd(y[2], grad[2], y[3] * grad[3])), v)
    return w * v, w * (w² * grad - α * y)
end

# Bypass `_geometry` so `sqrt(w²)` overlaps with evaluation.
@inline function _evaluate_cartesian(p::PackedExpansion{_Irregular}, position, d::Val{1})
    m = p.snapshot
    x, y, z = _xyz(position)
    W, inv_a = _working_scale(m, x, y, z)
    W === Float64 || return _evaluate_cartesian(m, position, d)
    ρ = SVector(convert(W, x * inv_a), convert(W, y * inv_a), convert(W, z * inv_a))
    w² = inv(_radius_squared(ρ...))
    return _rescale(m, inv_a, _kelvin_gradient(p, w² * ρ, w², sqrt(w²)), d)
end
