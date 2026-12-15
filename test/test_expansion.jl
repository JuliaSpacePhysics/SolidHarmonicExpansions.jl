@testitem "Potential, gradient and Hessian against closed form" setup = [Oracle] begin
    using ForwardDiff
    C, S = Oracle.random_coefficients(10)
    for (kind, normalization, x, options) in (
            (Irregular, Schmidt, [0.05, 0.02, 1.1], (;)),
            (Irregular, Schmidt, 6371.2 .* [-0.2, 0.9, -1.7], (; radius = 6371.2, scale = 6371.2)),
            (Irregular, Schmidt, [0.6, 0.7, -0.9], (; degree = 5, order = 2)),
            (Irregular, FullyNormalized, [0.7, -1.1, 0.4], (;)),
            (Regular, Schmidt, [0.6, -0.8, 1.0], (; radius = 2.0, scale = 3.0)),
            (Regular, FullyNormalized, [-0.2, 0.1, -1.8], (; radius = 2.0, scale = 3.0)),
        )
        e = kind(normalization, C, S; options...)
        f(y) = Oracle.potential(kind, normalization, C, S, y; options...)
        V, ∇V = value_and_gradient(e, x)
        @test V ≈ f(big.(x)) rtol = 1.0e-13
        @test ∇V ≈ ForwardDiff.gradient(f, big.(x)) rtol = 1.0e-13
        V₂, ∇V₂, H = value_gradient_and_hessian(e, x)
        @test V₂ ≈ V && ∇V₂ ≈ ∇V
        @test H ≈ ForwardDiff.hessian(f, big.(x)) rtol = 1.0e-13
    end
end

@testitem "Regular: uniform field and smooth origin" setup = [Oracle] begin
    using ForwardDiff
    C, S = Oracle.random_coefficients(9)
    # degree 1 is a uniform field: ∇V = (C₁₁, S₁₁, C₁₀), also at the origin
    e = Regular(Schmidt, C, S; degree = 1)
    for x in ([0.0, 0.0, 0.0], [0.4, -2.0, 7.0])
        @test gradient(e, x) ≈ [C[2, 2], S[2, 2], C[2, 1]] rtol = 1.0e-15
    end
    e = Regular(Schmidt, C, S)
    @test all(isfinite, ForwardDiff.jacobian(y -> gradient(e, y), zeros(3)))
end

@testitem "Irregular: dipole and monopole" begin
    using LinearAlgebra
    # g₁⁰ = 1: V = cos θ / r² = m⋅x / r³ with m = ẑ, so -∇V = (3 (m⋅r̂) r̂ - m) / r³
    g = zeros(2, 2); g[2, 1] = 1.0
    e = Irregular(Schmidt, g, zeros(2, 2))
    m = [0.0, 0.0, 1.0]
    for x in ([0.3, -1.2, 0.7], [0.0, 0.0, 2.0], [0.0, 0.0, -1.5])
        r = norm(x)
        @test -gradient(e, x) ≈ (3 * dot(m, x) * x / r^2 - m) / r^3 rtol = 1.0e-14
    end
    xs = [[0.0, 0.0, 2.0], [1.0, 0.0, 0.0]]
    @test e.(xs) == [0.25, 0.0]
    @test gradient.(e, xs) == [[0, 0, -0.25], [0, 0, 1]]
    # monopole, C₀₀ = 1 with scale GM / a: V = GM / r, ∇V = -GM x / r³
    GM, a = 3.986e14, 6.378e6
    e = Irregular(Schmidt, ones(1, 1), zeros(1, 1); radius = a, scale = GM / a)
    x = [7.0e6, -1.0e6, 2.0e6]
    @test e(x) ≈ GM / norm(x) rtol = 1.0e-14
    @test gradient(e, x) ≈ -GM * x / norm(x)^3 rtol = 1.0e-14
end

@testitem "Harmonic and curl-free through the poles" setup = [Oracle] begin
    using ForwardDiff, LinearAlgebra
    C, S = Oracle.random_coefficients(13)
    for (e, points) in (
            (Irregular(Schmidt, C, S), ([1.3, -0.4, 0.8], [0.0, 0.0, 1.2], [0.0, 0.0, -2.0])),
            (Regular(FullyNormalized, C, S), ([0.3, -0.4, 0.5], [0.0, 0.0, 0.7])),
        )
        for x in points
            H = hessian(e, x)
            @test tr(H) ≈ 0 atol = 1.0e-12 * norm(H)
            ∇∇V = ForwardDiff.jacobian(y -> gradient(e, y), x)
            @test ∇∇V ≈ ∇∇V' rtol = 1.0e-13
            @test H ≈ ∇∇V rtol = 1.0e-13
            if iszero(x[1])
                @test H ≈ hessian(e, [1.0e-8, -1.0e-8, x[3]]) rtol = 1.0e-6
                @test ForwardDiff.jacobian(y -> vec(hessian(e, y)), [1.0e-16, 0.0, x[3]]) ≈
                    ForwardDiff.jacobian(y -> vec(hessian(e, y)), x) rtol = 1.0e-12
            end
        end
    end
    q = Irregular(Schmidt, [0.0, 0.0, 1.0])
    @test ForwardDiff.hessian(y -> hessian(q, y)[1, 1], [0.0, 0.0, 1.0])[1, 1] ≈ 135.0 rtol = 1.0e-13
end

@testitem "Spherical coordinates" setup = [Oracle] begin
    using StaticArrays
    # dipole g₁⁰: B = -∇V = (2 cos θ, sin θ, 0) g₁⁰ / r³, including the poles
    g = zeros(2, 2); g[2, 1] = 1.0
    e = Irregular(Schmidt, g, zeros(2, 2))
    for (r, θ, φ) in ((2.0, 0.7, 1.3), (1.5, 0.0, 0.4), (1.5, π, -2.0))
        V, ∇V = value_and_gradient(e, SphericalPoint(r, θ, φ))
        @test V ≈ cos(θ) / r^2
        @test -∇V ≈ [2cos(θ), sin(θ), 0] / r^3 atol = 1.0e-15
    end
    # general field: components are projections of the Cartesian gradient
    C, S = Oracle.random_coefficients(8)
    e = Irregular(Schmidt, C, S; radius = 2)
    r, θ, φ = 3.1, 1.2, -0.4
    x = r * SA[sin(θ) * cos(φ), sin(θ) * sin(φ), cos(θ)]
    g = gradient(e, x)
    basis = SA[sin(θ)*cos(φ) sin(θ)*sin(φ) cos(θ); cos(θ)*cos(φ) cos(θ)*sin(φ) -sin(θ); -sin(φ) cos(φ) 0]
    p = SphericalPoint(r, θ, φ)
    @test gradient(e, p) ≈ basis * g rtol = 1.0e-14
    @test e(p) ≈ e(x) rtol = 1.0e-14
    @test hessian(e, p) ≈ basis * hessian(e, x) * basis' rtol = 1.0e-14
    @test (@allocated gradient(e, p)) == 0
    @test (@allocated hessian(e, p)) == 0
end

@testitem "Coefficient layouts and element types" setup = [Oracle] begin
    using ForwardDiff, StaticArrays
    C, S = Oracle.random_coefficients(6)
    e = Irregular(Schmidt, C, S)
    x = SA[0.4, -1.1, 0.5]
    @test value_and_gradient(e, (0.4, -1.1, 0.5)) == value_and_gradient(e, x)

    # Rectangular coefficients as supplied by low-order planetary models.
    narrow = Irregular(Schmidt, C[:, 1:2], S[:, 1:2])
    truncated = Irregular(Schmidt, C, S; order = 1)
    @test value_and_gradient(narrow, x) == value_and_gradient(truncated, x)

    # Zonal models from vectors.
    zonal = Irregular(Schmidt, C[:, 1])
    @test value_and_gradient(zonal, x) == value_and_gradient(Irregular(Schmidt, C, S; order = 0), x)

    # Sₙ₀ is never read
    S′ = copy(S); S′[:, 1] .= NaN
    @test gradient(Irregular(Schmidt, C, S′), x) == gradient(e, x)

    # BigFloat coefficients reach beyond Float64 precision, also from a narrower position
    x32 = Float32.(x)
    for normalization in (Schmidt, FullyNormalized)
        eb = Irregular(normalization, big.(C), big.(S))
        V, ∇V = @inferred value_and_gradient(eb, x32)
        f(y) = Oracle.potential(Irregular, normalization, C, S, y)
        @test V ≈ f(big.(x32)) rtol = 1.0e-60
        @test ∇V ≈ ForwardDiff.gradient(f, big.(x32)) rtol = 1.0e-60
    end
end

@testitem "Units" setup = [Oracle] begin
    using Unitful
    C, S = Oracle.random_coefficients(5)
    e = Irregular(Schmidt, C, S; radius = 6371.2, scale = 6371.2)
    eu = Irregular(Schmidt, C .* u"nT", S .* u"nT"; radius = 6371.2u"km", scale = 6371.2u"km")
    x = [7000.0, -2000.0, 3000.0]
    V, ∇V = value_and_gradient(eu, (1000 .* x) .* u"m")
    @test V ≈ e(x) * u"nT*km"
    @test ∇V ≈ gradient(e, x) .* u"nT"
    @test hessian(eu, x .* u"km") ≈ hessian(e, x) .* u"nT/km"
    r = sqrt(sum(abs2, x))
    @test gradient(eu, SphericalPoint(r * u"km", acos(x[3] / r), atan(x[2], x[1]))) ≈
        gradient(e, SphericalPoint(r, acos(x[3] / r), atan(x[2], x[1]))) .* u"nT"
    @test gradient(Irregular(Schmidt, C[:, 1] .* u"nT"; radius = 6371.2u"km", scale = 6371.2u"km"), x .* u"km") ≈
        gradient(Irregular(Schmidt, C[:, 1]; radius = 6371.2, scale = 6371.2), x) .* u"nT"
    @test_throws MethodError SphericalPoint(1.0, 1.0u"rad", 0.0u"rad")
end

@testitem "Mixed number types" begin
    using ForwardDiff
    for kind in (Irregular, Regular)
        e = kind(Schmidt, [0.0 0.0; 1.0 0.0], [0.0 0.0; 0.0 2.0])  # C₁₀ = 1, S₁₁ = 2
        @test ForwardDiff.derivative(t -> e((0.0, t, 1.0)), 0.0) ≈ 2
        @test ForwardDiff.derivative(t -> e((0.0, 0.0, t)), 1.0) ≈ (kind === Regular ? 1 : -2)
        @test e((1.0f0, 0.0, 1.0)) ≈ (kind === Regular ? 1 : 1 / sqrt(2)^3)
    end
    # Fit a dipole coefficient from a field sample.
    field(c) = -gradient(Irregular(Schmidt, [0, c]), (0.0, 0.0, 2.0))[3]
    @test ForwardDiff.derivative(field, 1.0) ≈ 0.25
end

@testitem "Constructor validation" begin
    C = zeros(4, 4)
    @test Irregular(Schmidt, C, C; order = 9).order == 3
    @test_throws DimensionMismatch Irregular(Schmidt, C, C; degree = 4)
    @test_throws DimensionMismatch Irregular(Schmidt, C, zeros(4, 2))
    @test_throws MethodError Irregular(Schmidt, C)
    @test_throws ArgumentError Irregular(Schmidt, C, C; radius = 0)
    @test_throws ArgumentError Irregular(Schmidt, Any[1.0])
    @test_throws DimensionMismatch gradient(Irregular(Schmidt, C, C), [1.0, 2.0])
end

@testitem "Allocation-free, type-stable and thread-safe" setup = [Oracle] begin
    using JET, StaticArrays
    using Random: shuffle
    x = SA[1.1, -0.3, 0.7]
    for N in (13, 33)
        C, S = Oracle.random_coefficients(N)
        for kind in (Irregular, Regular), normalization in (Schmidt, FullyNormalized)
            e = @inferred kind(normalization, C, S)
            e(x)
            gradient(e, x)
            hessian(e, x)
            @test (@allocated e(x)) == 0
            @test (@allocated gradient(e, x)) == 0
            @test (@allocated hessian(e, x)) == 0
            @test_opt target_modules = (SolidHarmonicExpansions,) e(x)
            @test_opt target_modules = (SolidHarmonicExpansions,) value_and_gradient(e, x)
            @test_opt target_modules = (SolidHarmonicExpansions,) value_and_gradient(e, [1.0, 2.0, 3.0])
            @test_opt target_modules = (SolidHarmonicExpansions,) value_gradient_and_hessian(e, x)
        end
    end

    # Compare concurrent growth with serial reads from a separate, settled table. Keep the normalization
    # type identical for bitwise comparison because muladd contraction can differ.
    struct Racing <: SolidHarmonicExpansions.Normalization end
    const builds = Threads.Atomic{Int}(0)
    function SolidHarmonicExpansions.recurrence(::Racing, T, n, m)
        if n == 1
            Threads.atomic_add!(builds, 1)
            yield()  # let other callers encounter the cold cache even on one thread
        end
        return SolidHarmonicExpansions.recurrence(FullyNormalized, T, n, m)
    end
    SolidHarmonicExpansions.sectoral(::Racing, T, m) = SolidHarmonicExpansions.sectoral(FullyNormalized, T, m)
    SolidHarmonicExpansions.recurrence_cache(::Racing) = RACING_CACHE
    Ce, Se = Oracle.random_coefficients(300)
    degrees = shuffle(20:300)
    evaluate(n) = gradient(Irregular(Racing(), Ce, Se; degree = n), x)
    RACING_CACHE = SolidHarmonicExpansions.RecurrenceCache(Racing())
    evaluate(maximum(degrees))
    reference = evaluate.(degrees)

    RACING_CACHE = SolidHarmonicExpansions.RecurrenceCache(Racing())
    builds[] = 0
    res = fetch.([Threads.@spawn evaluate(n) for n in degrees])
    @test res == reference
    # each build at least doubles the degree from 16, so duplicate builds would exceed 16 → 32 → … → 512
    @test builds[] <= 5
end

@testitem "Extended range near the poles and at extreme radii" setup = [Oracle] begin
    using ForwardDiff
    # Āₙᵐ overflows and sinᵐθ underflows here without extended range; BigFloat has neither problem
    N = 1500
    C = [n >= 2 ? cos(0.7n + 0.3m) * 1.0e-6 / n^2 : Float64(n == 0) for n in 0:N, m in 0:N]
    S = [n >= 2 ? sin(0.5n - 0.9m) * 1.0e-6 / n^2 : 0.0 for n in 0:N, m in 0:N]
    polar = Irregular(FullyNormalized, C, S)
    # Only m ≤ 1 contributes to the gradient on axis. At θ = 0.05 the
    # significant orders extend to N sin θ ≈ 75; retain a margin in the reference.
    for (θ, order) in ((0.0, 1), (0.05, 160))
        x = [sin(θ) * cos(0.4), sin(θ) * sin(0.4), cos(θ)]
        ref = Irregular(FullyNormalized, C, S; order)
        @test gradient(polar, x) ≈ gradient(ref, big.(x)) rtol = 1.0e-14
    end
    # an isolated harmonic where it first becomes significant, m ≈ N sin θ
    θ = 0.4
    x = [sin(θ), 0.0, cos(θ)]
    C = zeros(N + 1, N + 1)
    S = zero(C)
    C[end, round(Int, N * sin(θ)) + 1] = 1
    # Rodrigues' alternating sum loses many bits at high degree.
    function reference(kind, C, S, x)
        setprecision(4096) do
            ForwardDiff.gradient(y -> Oracle.potential(kind, FullyNormalized, C, S, y), big.(x))
        end
    end
    for kind in (Irregular, Regular)
        e = kind(FullyNormalized, C, S)
        @test gradient(e, x) ≈ reference(kind, C, S, x) rtol = 2N * eps()  # ~N eps: recurrence rounding
        @test hessian(e, x) ≈ ForwardDiff.jacobian(y -> gradient(e, y), x) rtol = 2N * eps()
        # Float32 runs in Float64
        x32 = Float32.(x)
        e32 = kind(FullyNormalized, Float32.(C), Float32.(S))
        @test gradient(e32, x32) ≈ reference(kind, C, S, x32) rtol = 1.0e-6
    end
    # zonal regular derivative on axis avoids 2z Q + Z cancellation at high degree
    C_pole = zeros(N + 1); C_pole[end] = 1
    @test gradient(Regular(Schmidt, C_pole), [0.0, 0.0, 1.0]) ≈ [0, 0, N] rtol = 1.0e-11
    # zonal models keep the full radial range: (1/0.945)³⁰⁰¹ and 1.06³⁰⁰⁰ ≈ 2²⁴⁵
    C = zeros(3001); C[1] = 1
    deg_before = (@atomic SolidHarmonicExpansions.FULLY_NORMALIZED_CACHE.table).degree
    @test value_and_gradient(Regular(FullyNormalized, C), [0.0, 0.0, 1.06]) == (1.0, zeros(3))
    @test gradient(Irregular(FullyNormalized, C), [0.0, 0.0, 0.945]) ≈ [0, 0, -1 / 0.945^2]
    C3 = zeros(3001, 3); C3[1, 1] = 1
    @test gradient(Irregular(FullyNormalized, C3, zero(C3)), [0.0, 0.0, 0.945]) ≈ [0, 0, -1 / 0.945^2]
    @test (@atomic SolidHarmonicExpansions.FULLY_NORMALIZED_CACHE.table).degree == deg_before
    # low degree keeps the full exponent range: deep downward continuation, regular far out
    C, S = Oracle.random_coefficients(100; rng_seed = 0)
    for (kind, x) in ((Irregular, [0.05, 0.1, -0.08]), (Regular, [4.0, -6.0, 3.0]))
        e = kind(FullyNormalized, C, S)
        @test gradient(e, x) ≈ gradient(e, big.(x)) rtol = 1.0e-13
    end
end

@testitem "Low-degree packed evaluator boundaries and fallbacks" setup = [Oracle] begin
    using StaticArrays
    C33, S33 = Oracle.random_coefficients(33; rng_seed = 3)
    S33[:, 1] .= NaN
    x = SA[0.55, -0.15, 0.35]

    for normalization in (Schmidt, FullyNormalized), kind in (Regular, Irregular)
        for degree in (0, 1, 2, 3, 16, 32, 33)
            for order in unique((0, min(1, degree), max(0, degree - 1), degree))
                e = order == 0 ? kind(normalization, C33[1:(degree + 1), 1]) :
                    kind(normalization, C33, S33; degree, order)
                V, g = value_and_gradient(e, x)
                V_ref, g_ref = value_and_gradient(e, big.(x))
                @test V ≈ Float64(V_ref) rtol = 1.0e-12
                @test g ≈ Float64.(g_ref) rtol = 1.0e-12
                @test e(x) ≈ Float64(V_ref) rtol = 1.0e-12
            end
        end
    end

    # Float32 coefficients pack and evaluate in Float64
    C16, S16 = Oracle.random_coefficients(16)
    e32 = Irregular(FullyNormalized, Float32.(C16), Float32.(S16))
    V32, g32 = value_and_gradient(e32, Float32.(x))
    Vref, gref = value_and_gradient(Irregular(FullyNormalized, C16, S16), big.(Float32.(x)))
    @test V32 ≈ Float64(Vref) rtol = 1.0e-6
    @test g32 ≈ Float64.(gref) rtol = 1.0e-6

    # Kelvin safe-radius fallback for Irregular (r² outside (1e-14, 1e14))
    e16 = Irregular(Schmidt, C16, S16)
    for pt in (SA[1.0e-10, 2.0e-10, -3.0e-10], SA[1.0e10, -2.0e10, 3.0e10])
        V, g = value_and_gradient(e16, pt)
        V_ref, g_ref = value_and_gradient(e16, big.(pt))
        @test V ≈ Float64(V_ref) rtol = 1.0e-12
        @test g ≈ Float64.(g_ref) rtol = 1.0e-12
        @test e16(pt) ≈ Float64(V_ref) rtol = 1.0e-12
    end

    # Extreme radius fallback in reciprocal scaling
    e_big_r = Irregular(Schmidt, [1.0, 0.0, 0.2]; radius = 1.0e308)
    x_big = SA[1.5e308, 0.0, 0.0]
    @test e_big_r(x_big) ≈ 1.0 / 1.5 + 0.2 * (-0.5) / 1.5^3 rtol = 1.0e-13
end
