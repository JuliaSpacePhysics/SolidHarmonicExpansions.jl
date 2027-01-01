@testitem "Potential, gradient and Hessian" setup = [Oracle] begin
    using ForwardDiff, LinearAlgebra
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
        Vref = f(big.(x))
        gref = ForwardDiff.gradient(f, big.(x))
        for model in (e, pack(e))
            V, g = value_and_gradient(model, x)
            @test V ≈ Vref rtol = 1.0e-13
            @test g ≈ gref rtol = 1.0e-13
        end
        V, g, H = value_gradient_and_hessian(e, x)
        @test V ≈ Vref && g ≈ gref
        @test H ≈ ForwardDiff.hessian(f, big.(x)) rtol = 1.0e-13
    end

    # Regular: degree 1 is a uniform field ∇V = (C₁₁, S₁₁, C₁₀), smooth at the origin
    e = Regular(Schmidt, C, S; degree = 1)
    for x in ([0.0, 0.0, 0.0], [0.4, -2.0, 7.0])
        @test gradient(e, x) ≈ [C[2, 2], S[2, 2], C[2, 1]] rtol = 1.0e-15
    end

    # Irregular: dipole g₁⁰ = 1 and monopole C₀₀ = 1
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
    GM, a = 3.986e14, 6.378e6
    e = Irregular(Schmidt, ones(1, 1), zeros(1, 1); radius = a, scale = GM / a)
    x = [7.0e6, -1.0e6, 2.0e6]
    @test e(x) ≈ GM / norm(x) rtol = 1.0e-14
    for model in (e, pack(e))
        @test gradient(model, x) ≈ -GM * x / norm(x)^3 rtol = 1.0e-14
    end

    # Harmonic and curl-free through the poles and the origin
    C13, S13 = Oracle.random_coefficients(13)
    for (e, points) in (
            (Irregular(Schmidt, C13, S13), ([1.3, -0.4, 0.8], [0.0, 0.0, 1.2], [0.0, 0.0, -2.0])),
            (Regular(FullyNormalized, C13, S13), ([0.3, -0.4, 0.5], [0.0, 0.0, 0.7], zeros(3))),
        )
        for x in points
            H = hessian(e, x)
            @test tr(H) ≈ 0 atol = 1.0e-12 * norm(H)
            ∇∇V = ForwardDiff.jacobian(y -> gradient(e, y), x)
            @test ∇∇V ≈ ∇∇V' rtol = 1.0e-13
            @test H ≈ ∇∇V rtol = 1.0e-13
            iszero(x[1]) && @test H ≈ hessian(e, [1.0e-8, -1.0e-8, x[3]]) rtol = 1.0e-6
        end
    end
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
    θ32 = 0.0002f0
    @test e(SphericalPoint(1, θ32, 0f0)) ≈ cos(Float64(θ32)) rtol = 1.0e-14

    # V = x has a fixed Cartesian gradient even at the origin and on the axis.
    linear = Regular(Schmidt, [0.0 0.0; 0.0 1.0], zeros(2, 2))
    for (r, θ, φ) in ((0.0, 0.7, 1.3), (1.0, 0.0, 0.4), (1.0, π, -2.0))
        @test gradient(linear, SphericalPoint(r, θ, φ)) ≈
            SA[sin(θ) * cos(φ), cos(θ) * cos(φ), -sin(φ)] atol = 1.0e-15
    end

    # Project the Cartesian gradient and Hessian into the local basis.
    C, S = Oracle.random_coefficients(8)
    r, θ, φ = 3.1, 1.2, -0.4
    x = r * SA[sin(θ) * cos(φ), sin(θ) * sin(φ), cos(θ)]
    basis = SA[sin(θ)*cos(φ) sin(θ)*sin(φ) cos(θ); cos(θ)*cos(φ) cos(θ)*sin(φ) -sin(θ); -sin(φ) cos(φ) 0]
    p = SphericalPoint(r, θ, φ)
    for kind in (Irregular, Regular)
        ek = kind(Schmidt, C, S; radius = 2)
        V, g_local, H_local = value_gradient_and_hessian(ek, p)
        @test V ≈ ek(x) rtol = 1.0e-14
        @test g_local ≈ basis * gradient(ek, x) rtol = 1.0e-14
        @test H_local ≈ basis * hessian(ek, x) * basis' rtol = 1.0e-14
        @test ek(p) ≈ V rtol = 1.0e-14
        @test gradient(ek, p) ≈ g_local rtol = 1.0e-14
    end

    @test gradient.([e, linear], p) == [gradient(e, p), gradient(linear, p)]
end

@testitem "Coefficient layouts, element types and validation" setup = [Oracle] begin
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
    @test gradient(pack(zonal), x) ≈ gradient(zonal, x) rtol = 1.0e-13
    @test value_and_gradient(zonal, x) == value_and_gradient(Irregular(Schmidt, C, S; order = 0), x)

    # Triangular coefficient storage (upper triangle never read).
    struct LowerOnly <: AbstractMatrix{Float64}
        data::Matrix{Float64}
    end
    Base.size(A::LowerOnly) = size(A.data)
    Base.getindex(A::LowerOnly, i::Int, j::Int) = j <= i ? A.data[i, j] : throw(BoundsError(A, (i, j)))
    tri = Irregular(Schmidt, LowerOnly(C), LowerOnly(S))
    @test gradient(tri, x) ≈ gradient(e, x)
    @test gradient(pack(tri), x) ≈ gradient(e, x)

    # Sₙ₀ is never read
    S′ = copy(S); S′[:, 1] .= NaN
    @test gradient(Irregular(Schmidt, C, S′), x) == gradient(e, x)

    # BigFloat coefficients reach beyond Float64 precision, also from a narrower position
    x32 = Float32.(x)
    eb = Irregular(Schmidt, big.(C), big.(S); radius = 3)
    V, ∇V = @inferred value_and_gradient(eb, x32)
    f(y) = Oracle.potential(Irregular, Schmidt, C, S, y; radius = 3)
    @test V ≈ f(big.(x32)) rtol = 1.0e-60
    @test ∇V ≈ ForwardDiff.gradient(f, big.(x32)) rtol = 1.0e-60

    # Mixed number types and ForwardDiff through coordinates and coefficients
    for kind in (Irregular, Regular)
        ed = kind(Schmidt, [0.0 0.0; 1.0 0.0], [0.0 0.0; 0.0 2.0])  # C₁₀ = 1, S₁₁ = 2
        @test ForwardDiff.derivative(t -> ed((0.0, t, 1.0)), 0.0) ≈ 2
        @test ForwardDiff.derivative(t -> ed((0.0, 0.0, t)), 1.0) ≈ (kind === Regular ? 1 : -2)
        @test ed((1.0f0, 0.0, 1.0)) ≈ (kind === Regular ? 1 : 1 / sqrt(2)^3)
    end
    field(c) = -gradient(Irregular(Schmidt, [0, c]), (0.0, 0.0, 2.0))[3]
    @test ForwardDiff.derivative(field, 1.0) ≈ 0.25

    # Constructor validation
    Z = zeros(4, 4)
    @test Irregular(Schmidt, Z, Z; order = 9).order == 3
    @test_throws DimensionMismatch Irregular(Schmidt, Z, Z; degree = 4)
    @test_throws DimensionMismatch Irregular(Schmidt, Z, zeros(4, 2))
    @test_throws MethodError Irregular(Schmidt, Z)
    @test_throws ArgumentError Irregular(Schmidt, Z, Z; radius = 0)
    @test_throws ArgumentError Irregular(Schmidt, Any[1.0])
    @test isconcretetype(eltype([Irregular(Schmidt, Z, Z), Irregular(Schmidt, Z, Z; radius = 6371.2, scale = -1)]))
    @test_throws DimensionMismatch gradient(Irregular(Schmidt, Z, Z), [1.0, 2.0])
end

@testitem "Units" setup = [Oracle] begin
    using Unitful
    C, S = Oracle.random_coefficients(5)
    e = Irregular(Schmidt, C, S; radius = 6371.2, scale = 6371.2)
    eu = Irregular(Schmidt, C .* u"nT", S .* u"nT"; radius = 6371.2u"km", scale = 6371.2u"km")
    x = [7000.0, -2000.0, 3000.0]
    V, g, H = value_gradient_and_hessian(e, x)
    Vu, gu, Hu = value_gradient_and_hessian(eu, (1000 .* x) .* u"m")
    @test Vu ≈ V * u"nT*km" && gu ≈ g .* u"nT" && Hu ≈ H .* u"nT/km"
    θs, φs = [20.0, 70.0], [0.0, 90.0]
    grid = SphericalGrid(7000.0, deg2rad.(θs), deg2rad.(φs))
    grid_u = SphericalGrid(7000.0u"km", θs .* u"°", φs .* u"°")
    # elementwise: before Julia 1.14, ≈ throws on nested arrays with units
    @test all(gradient(eu, grid_u) .≈ gradient.(eu, grid_u) .≈ gradient(e, grid) .* u"nT")
    # packed form converts units, and rejects a unitless position
    p = pack(Irregular(Schmidt, C, S; radius = 6371.2u"km", scale = 6371.2))
    @test gradient(p, (1000 .* x) .* u"m") ≈ g ./ u"km"
    @test_throws Unitful.DimensionError gradient(p, x)
end

@testitem "Allocation-free, type-stable and thread-safe" setup = [Oracle] begin
    using JET, StaticArrays
    using Random: shuffle
    # Julia 1.10's @allocated has no function barrier (added in 1.12), so
    # non-const globals and heterogeneous loop variables box the return value.
    function allocated_bytes(f::F, e, x) where {F}
        @noinline f(e, x)
        return @allocated f(e, x)
    end
    C, S = Oracle.random_coefficients(13)
    x = SA[1.1, -0.3, 0.7]
    p = SphericalPoint(3.1, 1.2, -0.4)
    for kind in (Irregular, Regular), normalization in (Schmidt, FullyNormalized)
        e = @inferred kind(normalization, C, S)
        for model in (e, @inferred(pack(e)))
            @test model isa kind
            @test allocated_bytes(gradient, model, x) == 0
            @test_opt target_modules = (SolidHarmonicExpansions,) value_and_gradient(model, x)
        end
        @test allocated_bytes(hessian, e, x) == 0
        if normalization === Schmidt
            @test allocated_bytes(gradient, e, p) == 0
            @test allocated_bytes(hessian, e, p) == 0
        end
        @test_opt target_modules = (SolidHarmonicExpansions,) value_and_gradient(e, [1.0, 2.0, 3.0])
        @test_opt target_modules = (SolidHarmonicExpansions,) value_gradient_and_hessian(e, x)
        @test_opt target_modules = (SolidHarmonicExpansions,) value_gradient_and_hessian(e, SphericalGrid(1.4, [0.5, 1.0], [0.0, 1.0]))
        @test_opt target_modules = (SolidHarmonicExpansions,) SphericalGrid(1.4, [0.5, 1.0], [0.0, 1.0])[1, 2]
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
    grid = SphericalGrid(1.0, [0.0, 0.05], [0.4])
    @test gradient(polar, grid) ≈ gradient.(polar, grid) rtol = 1.0e-13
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
    # zonal and low-order models keep the full radial range, (1/0.945)³⁰⁰¹ ≈ 2²⁴⁵, without growing the table
    deg_before = (@atomic SolidHarmonicExpansions.FULLY_NORMALIZED_CACHE.table).degree
    C3 = zeros(3001, 3); C3[1, 1] = 1
    low_order = Irregular(FullyNormalized, C3, zero(C3))
    for e in (Irregular(FullyNormalized, C3[:, 1]), low_order)
        @test gradient(e, [0.0, 0.0, 0.945]) ≈ [0, 0, -1 / 0.945^2]
    end
    @test only(gradient(low_order, SphericalGrid(0.945, [0.7], [0.4]))) ≈ [-1 / 0.945^2, 0, 0]
    @test (@atomic SolidHarmonicExpansions.FULLY_NORMALIZED_CACHE.table).degree == deg_before
end

@testitem "Packing and snapshot semantics" setup = [Oracle] begin
    using ForwardDiff
    C, S = map(x -> Float32.(x), Oracle.random_coefficients(33))
    e = Irregular(Schmidt, C, S)
    p = pack(e)
    @test pack(p) === p
    @test startswith(summary(p), "pack(Irregular(")

    x = SphericalPoint(1.1, 0.8, 0.4)
    V, g, H = value_gradient_and_hessian(e, x)
    y = [0.4, -1.1, 0.5]
    Hy = hessian(e, y)
    C .= S .= 0
    @test p(x) ≈ V
    @test gradient(p, x) ≈ g rtol = 1.0e-12
    @test hessian(p, x) ≈ H
    @test ForwardDiff.jacobian(y -> gradient(p, y), y) ≈ Hy rtol = 1.0e-12
end

@testitem "Spherical grid" setup = [Oracle] begin
    C, S = Oracle.random_coefficients(9)
    rs, θs, φs = [1.1, 1.3, 1.5], [0.0, 0.7, 2.0, π], range(-π, π, 7)
    e = Irregular(Schmidt, C, S; radius = 1.3, scale = 2.0)
    for (e, args) in (
            (e, (1.4, θs, φs)),       # map
            (e, (rs, θs, φs)),        # volume
            (e, (rs, π / 2, φs)),     # equatorial plane
            (e, (rs, θs, 0.3)),       # meridional slice
            (e, (1.4, 0.7, φs)),      # circle of latitude
            (Regular(Schmidt, C, S; order = 4), ([0.0, 1.4], θs, φs)),  # through the origin
            (Irregular(Schmidt, C[:, 1]), (1.4, θs, φs)),               # zonal
            (Irregular(Schmidt, Float32.(C), Float32.(S)), (1.4f0, Float32.(θs), Float32.(φs))),
        )
        grid = SphericalGrid(args...)
        @test grid == [SphericalPoint(r, θ, φ) for r in args[1], θ in args[2], φ in args[3]]
        V, g, H = value_gradient_and_hessian(e, grid)
        for (on_grid, pointwise) in (
                (V, e.(grid)), (g, gradient.(e, grid)), (H, hessian.(e, grid)),
                (e(grid), V), (gradient(e, grid), g), (hessian(e, grid), H),
            )
            @test on_grid ≈ pointwise rtol = 1.0e-13
            @test typeof(on_grid) == typeof(pointwise)
        end
    end

    # a surface of varying radius, such as an ellipsoid
    surface = SphericalGrid([(1.4 + 0.1 * sin(θ)^2, θ) for θ in θs], φs)
    @test surface == [SphericalPoint(1.4 + 0.1 * sin(θ)^2, θ, φ) for θ in θs, φ in φs]
    @test value_and_gradient(pack(e), surface) == value_and_gradient(e, surface)
    @test gradient(e, surface) ≈ gradient.(e, surface) rtol = 1.0e-13
end

@testitem "Lanes fallback" begin
    using SolidHarmonicExpansions: _Lanes, _lanewise
    for (a, b, c) in (
            (_Lanes(1.5, -2.25), _Lanes(-0.5, 3.0), _Lanes(0.25, 1.75)),
            (_Lanes(1.5, -2.25, 0.5, 4.0), _Lanes(-0.5, 3.0, 2.0, -1.5), _Lanes(0.25, 1.75, -0.5, 0.125)),
        )
        @test _lanewise(+, a, b) == a + b
        @test _lanewise(*, a, b) == a * b
        @test _lanewise(-, a) == -a
        @test _lanewise(muladd, a, b, c) == muladd(a, b, c)
    end
end
