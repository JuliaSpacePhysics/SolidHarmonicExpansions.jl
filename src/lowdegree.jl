# Low-degree fast path: pre-differentiated 4-output (V, ∂ₓV, ∂ᵧV, ∂_zV) harmonic
# coefficients in a Chebyshev-scaled, normalization-independent radial basis:
#
#   R̃ₘᵐ = 1,   R̃ₘ₊₁ᵐ = z,   R̃ₙᵐ = (2z) R̃ₙ₋₁ᵐ - γ̃ₙᵐ q R̃ₙ₋₂ᵐ   (n ≥ m + 2, q = r²),
#
# with γ̃ₘ₊₂ᵐ = 2 / (2m + 3) and γ̃ₙᵐ = 4 (n - 1 - m)(n - 1 + m) / ((2n - 3)(2n - 1)).
#
# Because every Cartesian derivative of a regular solid harmonic is a regular solid
# harmonic of degree n - 1, all four outputs share one scalar recurrence R̃ₙᵐ, with
# degree N contributing only to V. Irregular expansions reuse the exact same kernel
# via Kelvin inversion: V_irr(x) = w V_reg(w² x), w = 1/|x|.

const _PACK_MAX_DEGREE = 32

# Precomputed -γ̃ₙᵐ indexed by [d, m + 1] where d = n - m ∈ 2:(N - m), column-major in d.
const _CHEB_NGAMMA = let M = zeros(Float64, _PACK_MAX_DEGREE + 1, _PACK_MAX_DEGREE + 1)
    for m in 0:_PACK_MAX_DEGREE, d in 2:(_PACK_MAX_DEGREE - m)
        n = m + d
        g = d == 2 ? 2.0 / Float64(2m + 3) :
            4.0 * Float64((n - 1 - m) * (n - 1 + m)) / Float64((2n - 3) * (2n - 1))
        M[d, m + 1] = -g
    end
    M
end

const _EMPTY_LANES = _Lanes[]

# Flat buffer layout for degree N ≥ 1 and effective order M = max(order, min(order + 1, N - 1)):
#   buf[1 : 2N]                 zonal (m = 0), n = 0:N-1, 2 lanes each: (Cv, Cx), (Cy, Cz)
#   buf[2N + 1 : top_off - 1]   orders m = 1:min(M, N-1), n = m:N-1, 4 lanes each:
#                               (Cv, Cx), (Cy, Cz), (Sv, Sx), (Sy, Sz)
#   buf[top_off : end]          degree n = N (V only), m = 1:M, 1 lane each: (Cv, Sv)
struct _PackedCheb
    buf::Vector{_Lanes}
    zonal_N::Float64
    degree::Int
    order::Int
    top_off::Int
end

# Gradient coefficients (Cx, Cy, Cz, Sx, Sy, Sz) at target (n, m) from degree n + 1 via
# regular solid-harmonic ladder operators (∂_z, ∂_+, ∂_-), for Schmidt and FullyNormalized.
@inline function _grad_coeffs_at(norm, C, S, n, m, M)
    p = norm === FullyNormalized ? Float64(2n + 3) / Float64(2n + 1) : 1.0
    cx = 0.0; cy = 0.0; cz = 0.0
    sx = 0.0; sy = 0.0; sz = 0.0
    @inbounds begin
        # ∂_z from (n + 1, m)
        if m <= M
            rz = sqrt(p * Float64(n + 1 - m) * Float64(n + 1 + m))
            cz = rz * Float64(_coef(C, n + 1, m))
            m > 0 && (sz = rz * Float64(_coef(S, n + 1, m)))
        end
        # ∂_+ from (n + 1, m - 1)
        if m >= 1 && m - 1 <= M
            if m == 1
                rp = sqrt(p * (0.5 * Float64(n) * Float64(n + 1)))
                c = Float64(_coef(C, n + 1, 0))
                cx -= rp * c
                sy -= rp * c
            else
                rp = 0.5 * sqrt(p * Float64(n - m + 2) * Float64(n - m + 1))
                c = Float64(_coef(C, n + 1, m - 1))
                s = Float64(_coef(S, n + 1, m - 1))
                cx -= rp * c; sx -= rp * s
                cy += rp * s; sy -= rp * c
            end
        end
        # ∂_- from (n + 1, m + 1)
        if m + 1 <= M
            c = Float64(_coef(C, n + 1, m + 1))
            s = Float64(_coef(S, n + 1, m + 1))
            if m == 0
                rm = sqrt(p * (0.5 * Float64(n + 2) * Float64(n + 1)))
                cx += rm * c
                cy += rm * s
            else
                rm = 0.5 * sqrt(p * Float64(n + m + 2) * Float64(n + m + 1))
                cx += rm * c; sx += rm * s
                cy += rm * s; sy -= rm * c
            end
        end
    end
    return cx, cy, cz, sx, sy, sz
end

@inline function _pack_alpha(norm, tab, n, m)
    return n <= tab.degree ? _alpha(tab, n, m) : first(recurrence(norm, Float64, n, m))
end
@inline function _pack_sectoral(norm, tab, m)
    return m <= tab.degree ? _sectoral(tab, m) : sectoral(norm, Float64, m)
end

function _pack_cheb(norm::Union{_Schmidt, _FullyNormalized}, C, S, N::Int, M::Int)
    N == 0 && return _PackedCheb(_EMPTY_LANES, @inbounds(Float64(_coef(C, 0, 0))), 0, 0, 1)

    tab = recurrence_cache(norm).base
    Mg = min(M + 1, N - 1)
    M_eval = max(M, Mg)
    n_cs = 0
    for m in 1:min(M_eval, N - 1)
        n_cs += 4 * (N - m)
    end
    top_off = 2N + n_cs + 1
    buf = Vector{_Lanes}(undef, 2N + n_cs + M_eval)

    # Order m = 0 (zonal)
    @inbounds begin
        sc = 1.0
        for n in 0:(N - 1)
            if n == 1
                sc *= _pack_alpha(norm, tab, 1, 0)
            elseif n >= 2
                sc *= 0.5 * _pack_alpha(norm, tab, n, 0)
            end
            cx, cy, cz, _, _, _ = _grad_coeffs_at(norm, C, S, n, 0, M)
            buf[2n + 1] = _Lanes(Float64(_coef(C, n, 0)), cx) * sc
            buf[2n + 2] = _Lanes(cy, cz) * sc
        end
        aN = _pack_alpha(norm, tab, N, 0)
        sc *= (N == 1 ? aN : 0.5 * aN)
        zonal_N = Float64(_coef(C, N, 0)) * sc

        # Orders m = 1:M_eval
        seed = 1.0
        cs_i = 2N + 1
        for m in 1:M_eval
            seed *= _pack_sectoral(norm, tab, m)
            sc = seed
            has_v = m <= M
            if m == N
                buf[top_off + m - 1] = has_v ?
                    _Lanes(Float64(_coef(C, N, m)), Float64(_coef(S, N, m))) * sc :
                    _Lanes(0.0, 0.0)
            else
                has_g = m <= Mg
                for n in m:(N - 1)
                    if n == m + 1
                        sc *= _pack_alpha(norm, tab, n, m)
                    elseif n >= m + 2
                        sc *= 0.5 * _pack_alpha(norm, tab, n, m)
                    end
                    cv = has_v ? Float64(_coef(C, n, m)) : 0.0
                    sv = has_v ? Float64(_coef(S, n, m)) : 0.0
                    if has_g
                        cx, cy, cz, sx, sy, sz = _grad_coeffs_at(norm, C, S, n, m, M)
                    else
                        cx = 0.0; cy = 0.0; cz = 0.0; sx = 0.0; sy = 0.0; sz = 0.0
                    end
                    buf[cs_i]     = _Lanes(cv, cx) * sc
                    buf[cs_i + 1] = _Lanes(cy, cz) * sc
                    buf[cs_i + 2] = _Lanes(sv, sx) * sc
                    buf[cs_i + 3] = _Lanes(sy, sz) * sc
                    cs_i += 4
                end
                aN = _pack_alpha(norm, tab, N, m)
                sc *= (N == m + 1 ? aN : 0.5 * aN)
                buf[top_off + m - 1] = has_v ?
                    _Lanes(Float64(_coef(C, N, m)), Float64(_coef(S, N, m))) * sc :
                    _Lanes(0.0, 0.0)
            end
        end
    end
    return _PackedCheb(buf, zonal_N, N, M_eval, top_off)
end

function _maybe_pack(norm::Normalization, C::AbstractMatrix, S::AbstractMatrix, N::Int, M::Int)
    if norm isa Union{_Schmidt, _FullyNormalized} &&
            N <= _PACK_MAX_DEGREE &&
            eltype(C) <: Union{Float32, Float64} &&
            eltype(S) <: Union{Float32, Float64}
        return _pack_cheb(norm, C, S, N, M)
    end
    return nothing
end

@inline function _eval_cheb(p::_PackedCheb, x::Float64, y::Float64, z::Float64)
    N = p.degree
    M = p.order
    buf = p.buf
    @inbounds begin
        N == 0 && return p.zonal_N, SVector(0.0, 0.0, 0.0)
        if N == 1
            acc01 = buf[1]
            acc23 = buf[2]
            v = muladd(z, p.zonal_N, _lane(acc01, 1))
            if M == 1
                t1 = buf[p.top_off]
                v = muladd(x, _lane(t1, 1), muladd(y, _lane(t1, 2), v))
            end
            return v, SVector(_lane(acc01, 2), _lane(acc23, 1), _lane(acc23, 2))
        end

        q = muladd(x, x, muladd(y, y, z * z))
        z2 = z + z
        ng = _CHEB_NGAMMA

        # Order m = 0 (N ≥ 2)
        R₋ = 1.0
        R = z
        acc01 = muladd(z, buf[3], buf[1])
        acc23 = muladd(z, buf[4], buf[2])
        for d in 2:(N - 1)
            R′ = muladd(z2, R, (ng[d, 1] * q) * R₋)
            R₋ = R
            R = R′
            acc01 = muladd(R, buf[2d + 1], acc01)
            acc23 = muladd(R, buf[2d + 2], acc23)
        end
        v_top = muladd(z2, R, (ng[N, 1] * q) * R₋) * p.zonal_N

        # Orders m = 1:min(M, N - 2) — every column here has length N - m ≥ 2.
        cs_idx = 2N + 1
        top_off = p.top_off
        E, F = x, y
        for m in 1:min(M, N - 2)
            len = N - m
            R₋ = 1.0
            R = z
            sc01 = muladd(z, buf[cs_idx + 4], buf[cs_idx])
            sc23 = muladd(z, buf[cs_idx + 5], buf[cs_idx + 1])
            ss01 = muladd(z, buf[cs_idx + 6], buf[cs_idx + 2])
            ss23 = muladd(z, buf[cs_idx + 7], buf[cs_idx + 3])
            for d in 2:(len - 1)
                R′ = muladd(z2, R, (ng[d, m + 1] * q) * R₋)
                R₋ = R
                R = R′
                j = cs_idx + 4d
                sc01 = muladd(R, buf[j], sc01)
                sc23 = muladd(R, buf[j + 1], sc23)
                ss01 = muladd(R, buf[j + 2], ss01)
                ss23 = muladd(R, buf[j + 3], ss23)
            end
            R_N = muladd(z2, R, (ng[len, m + 1] * q) * R₋)
            cs_idx += 4 * len
            t = buf[top_off + m - 1]
            v_top = muladd(R_N, muladd(E, _lane(t, 1), F * _lane(t, 2)), v_top)
            acc01 = muladd(E, sc01, muladd(F, ss01, acc01))
            acc23 = muladd(E, sc23, muladd(F, ss23, acc23))
            E, F = _next_power(E, F, x, y)
        end

        # Trailing orders m = N - 1 (length 1) and m = N (length 0, V only).
        if M >= N - 1
            t_m1 = buf[top_off + N - 2]
            v_top = muladd(z, muladd(E, _lane(t_m1, 1), F * _lane(t_m1, 2)), v_top)
            acc01 = muladd(E, buf[cs_idx], muladd(F, buf[cs_idx + 2], acc01))
            acc23 = muladd(E, buf[cs_idx + 1], muladd(F, buf[cs_idx + 3], acc23))
            if M == N
                E, F = _next_power(E, F, x, y)
                t_N = buf[top_off + N - 1]
                v_top = muladd(E, _lane(t_N, 1), muladd(F, _lane(t_N, 2), v_top))
            end
        end
    end
    return _lane(acc01, 1) + v_top, SVector(_lane(acc01, 2), _lane(acc23, 1), _lane(acc23, 2))
end
