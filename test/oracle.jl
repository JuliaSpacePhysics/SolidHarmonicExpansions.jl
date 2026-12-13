# Independent reference: closed-form associated Legendre functions in BigFloat, spherical
# angles from atan, no recurrences. Valid away from the polar axis.
@testmodule Oracle begin
    using SolidHarmonicExpansions: Irregular, Regular, Schmidt, FullyNormalized

    # Pₙᵐ(x) without Condon–Shortley phase, from Rodrigues' formula expanded in powers of x.
    function legendre(n, m, x)
        p = zero(x)
        for k in 0:(n ÷ 2)
            j = n - 2k
            j < m && break
            p += (-1)^k * binomial(big(n), k) * binomial(big(2n - 2k), n) *
                factorial(big(j)) / factorial(big(j - m)) * x^(j - m)
        end
        return p / big(2)^n * sqrt(1 - x^2)^m
    end

    normalization(::typeof(Schmidt), n, m) = m == 0 ? big(1) : sqrt(2 * factorial(big(n - m)) / factorial(big(n + m)))
    normalization(::typeof(FullyNormalized), n, m) = sqrt(big(2n + 1)) * normalization(Schmidt, n, m)
    radial(::Type{Irregular}, ρ, n) = ρ^-(n + 1)
    radial(::Type{Regular}, ρ, n) = ρ^n

    function potential(kind, norm, C, S, x; radius = 1, scale = 1, degree = size(C, 1) - 1, order = degree)
        r = sqrt(sum(abs2, x))
        u, φ = x[3] / r, atan(x[2], x[1])
        V = zero(r)
        for n in 0:degree, m in 0:min(n, order)
            iszero(C[n + 1, m + 1]) && (m == 0 || iszero(S[n + 1, m + 1])) && continue
            Y = C[n + 1, m + 1] * cos(m * φ) + (m == 0 ? 0 : S[n + 1, m + 1] * sin(m * φ))
            V += radial(kind, r / radius, n) * normalization(norm, n, m) * legendre(n, m, u) * Y
        end
        return scale * V
    end

    function random_coefficients(N; rng_seed = 1)
        C = [cos(0.7n + 0.3m + rng_seed) / (n + 1) for n in 0:N, m in 0:N]
        S = [sin(0.5n - 0.9m + rng_seed) / (n + 1) for n in 0:N, m in 0:N]
        return C, S
    end
end
