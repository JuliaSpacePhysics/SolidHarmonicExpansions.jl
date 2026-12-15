# Reproducible single-point performance comparison across general-purpose
# Julia solid/spherical harmonic packages.
#
# Run from the repository root:
#   julia --project=benchmark/compare benchmark/compare/run.jl

using Pkg; Pkg.instantiate()
using CairoMakie: Figure, Axis, lines!, text!, scatterlines!, xlims!, ylims!, axislegend, save
using Chairmarks: @b
using LinearAlgebra: norm
using StaticArrays: SA, SVector
using StaticPolynomials: evaluate_and_gradient
using SolidHarmonicExpansions: Regular, Schmidt, value_and_gradient, pack
using SpheriCart: SolidHarmonics, compute_with_gradients, compute_with_gradients!
using SphericalHarmonicExpansions: SphericalHarmonicCoefficients, @polyvar, sphericalHarmonicsExpansion, fastfunc
using SphericalHarmonics: SphericalHarmonics, computePlmcostheta!, computeYlm!

function coefficients(N)
    C = [cos(0.7n + 0.3m) / (n + 1) for n in 0:N, m in 0:N]
    S = [sin(0.5n - 0.9m) / (n + 1) for n in 0:N, m in 0:N]
    C[1, 1] = 1.0
    S[:, 1] .= 0.0
    return C, S
end

# SpheriCart returns the basis and gradients; contract with coefficients.
function sphericart_weights(C, S, L)
    w = zeros((L + 1)^2)
    for n in 0:L
        w[n^2 + n + 1] = C[n + 1, 1]
        for m in 1:n
            w[n^2 + n + m + 1] = C[n + 1, m + 1]
            w[n^2 + n - m + 1] = S[n + 1, m + 1]
        end
    end
    return w
end

function sphericart_static(basis, x, w)
    Z, dZ = compute_with_gradients(basis, x)
    v = zero(eltype(w))
    g = zero(x)
    @inbounds for i in eachindex(w)
        wi = w[i]
        v += wi * Z[i]
        g += wi * dZ[i]
    end
    return v, g
end

function sphericart_dynamic!(Z, dZ, basis, Rs, w)
    compute_with_gradients!(Z, dZ, basis, Rs)
    v = zero(eltype(w))
    g = zero(eltype(dZ))
    @inbounds @simd for i in eachindex(w)
        wi = w[i]
        v += wi * Z[1, i]
        g += wi * dZ[1, i]
    end
    return v, g
end

# SphericalHarmonics returns Y_l^m(θ, φ) only; convert from Cartesian and sum radial powers.
function spherical_harmonics_eval!(cache, C, S, N, x)
    r = norm(x)
    θ = acos(x[3] / r)
    φ = atan(x[2], x[1])
    computePlmcostheta!(cache, θ, N)
    Y = computeYlm!(cache, θ, φ, N)
    v = 0.0
    rn = 1.0
    idx = 1
    @inbounds for n in 0:N
        s = 0.0
        for m in 0:n
            s += C[n + 1, m + 1] * Y[idx]
            idx += 1
            if m > 0
                s += S[n + 1, m + 1] * Y[idx]
                idx += 1
            end
        end
        v += rn * s
        rn *= r
    end
    return v
end

# SphericalHarmonicExpansions builds a symbolic polynomial; compile via fastfunc (StaticPolynomials).
const NS_POLY = [2, 4, 6, 8, 12, 16, 32]

function pkg_version(name)
    for (_, dep) in Pkg.dependencies()
        dep.name == name && return dep.version
    end
    return nothing
end

const X = SA[0.55, -0.15, 0.35]

const NS_FULL = [2, 4, 6, 8, 12, 16, 32, 64, 128, 256, 512, 1024, 2190]
# pack(e) is opt-in for low degree; beyond N ≈ 64 it no longer beats the plain expansion.
const NS_PACK = [2, 4, 6, 8, 12, 16, 32, 64]
const NS_SC_STATIC = [2, 4, 6, 8, 12]
const NS_SC_DYNAMIC = [12, 16, 32, 64]

t_she = Float64[]
t_she_pack = Float64[]
t_sh = Float64[]
t_sc_static = Float64[]
t_sc_dynamic = Float64[]
t_poly = Float64[]

for N in NS_FULL
    C, S = coefficients(N)
    e = Regular(Schmidt, C, S)
    push!(t_she, (@b value_and_gradient($e, $X)).time)
    N in NS_PACK && push!(t_she_pack, (@b value_and_gradient($(pack(e)), $X)).time)

    cache = SphericalHarmonics.cache(N, SphericalHarmonics.RealHarmonics())
    push!(t_sh, (@b spherical_harmonics_eval!($cache, $C, $S, $N, $X)).time)
end

for L in NS_SC_STATIC
    C, S = coefficients(L)
    e = pack(Regular(Schmidt, C, S))
    basis = SolidHarmonics(L; normalisation = :racah, static = true)
    w = SVector{(L + 1)^2}(sphericart_weights(C, S, L))
    v1, g1 = value_and_gradient(e, X)
    v2, g2 = sphericart_static(basis, X, w)
    @assert abs(v1 - v2) / abs(v1) < 1e-13 && norm(g1 - g2) / norm(g1) < 1e-13
    push!(t_sc_static, (@b sphericart_static($basis, $X, $w)).time)
end

for L in NS_SC_DYNAMIC
    C, S = coefficients(L)
    basis = SolidHarmonics(L; normalisation = :racah, static = false)
    w = sphericart_weights(C, S, L)
    Z = zeros(1, (L + 1)^2)
    dZ = zeros(SVector{3, Float64}, 1, (L + 1)^2)
    Rs = SA[X]
    push!(t_sc_dynamic, (@b sphericart_dynamic!($Z, $dZ, $basis, $Rs, $w)).time)
end

for N in NS_POLY
    coeffs = SphericalHarmonicCoefficients(randn((N + 1)^2), 1.0, true)
    @polyvar x y z
    f = fastfunc(sphericalHarmonicsExpansion(coeffs, x, y, z))
    push!(t_poly, (@b evaluate_and_gradient($f, $X)).time)
end

# Print concise summary
cpu = strip(Sys.cpu_info()[1].model)
println("Julia $(VERSION) on $(cpu)")
for pkg in ("SphericalHarmonics", "SpheriCart", "SphericalHarmonicExpansions")
    println("  $(pkg) v$(pkg_version(pkg))")
end

# Plot: single log-log figure of evaluation time vs degree N
fig = Figure(size = (720, 420), fontsize = 12, backgroundcolor = :white)

ax = Axis(
    fig[1, 1];
    xscale = log10,
    yscale = log10,
    xlabel = "Maximum degree N",
    ylabel = "Time per evaluation",
    title = "Single-point solid harmonic evaluation (Float64)",
    subtitle = "$(cpu) · Julia $(VERSION.major).$(VERSION.minor) · minimum time",
    xticks = ([2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2190], string.([2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2190])),
    yticks = (
        [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2],
        ["1 ns", "10 ns", "100 ns", "1 µs", "10 µs", "100 µs", "1 ms", "10 ms"],
    ),
    xgridcolor = (:gray, 0.18),
    ygridcolor = (:gray, 0.18),
    topspinevisible = false,
    rightspinevisible = false,
    titlealign = :left,
    subtitlecolor = (:black, 0.6),
)

# Subtle O(N^2) reference slope in bottom-right
n_ref = [64.0, 1024.0]
t_ref = 1.6e-10 .* n_ref .^ 2
lines!(ax, n_ref, t_ref; color = (:gray, 0.45), linestyle = :dot, linewidth = 1.2)
text!(ax, 380.0, 9.5e-6; text = "O(N²)", color = (:gray, 0.7), fontsize = 11)

c_she = "#0072B2"
c_sh = "#D55E00"
c_sc = "#009E73"
c_poly = "#CC79A7"

p_sh = scatterlines!(
    ax, NS_FULL, t_sh;
    color = c_sh, linewidth = 1.8, marker = :rect, markersize = 7,
)
p_sc_dyn = scatterlines!(
    ax, NS_SC_DYNAMIC, t_sc_dynamic;
    color = c_sc, linewidth = 1.8, linestyle = :dash, marker = :utriangle, markersize = 7,
)
p_sc_stat = scatterlines!(
    ax, NS_SC_STATIC, t_sc_static;
    color = c_sc, linewidth = 1.8, marker = :utriangle, markersize = 7,
)
p_poly = scatterlines!(
    ax, NS_POLY, t_poly;
    color = c_poly, linewidth = 1.8, marker = :diamond, markersize = 7,
)
p_she = scatterlines!(
    ax, NS_FULL, t_she;
    color = c_she, linewidth = 2.6, marker = :circle, markersize = 7,
)
p_she_pack = scatterlines!(
    ax, NS_PACK, t_she_pack;
    color = c_she, linewidth = 2.6, linestyle = :dash, marker = :circle, markersize = 7,
)

xlims!(ax, 1.7, 2900)
ylims!(ax, 1.5e-9, 1.8e-2)

axislegend(
    ax,
    [p_she, p_she_pack, p_sh, p_sc_stat, p_sc_dyn, p_poly],
    [
        "SolidHarmonicExpansions.jl (V, ∇V)",
        "SolidHarmonicExpansions.jl (V, ∇V; pack)",
        "SphericalHarmonics.jl (V only, cached)",
        "SpheriCart.jl (V, ∇V; static = true)",
        "SpheriCart.jl (V, ∇V; static = false)",
        "SphericalHarmonicExpansions.jl (V, ∇V; fastfunc)",
    ];
    position = :lt,
    framevisible = true,
    framecolor = (:gray, 0.25),
    backgroundcolor = (:white, 0.9),
    padding = (8, 8, 6, 6),
    rowgap = 2,
    labelsize = 11,
)

out_svg = joinpath(@__DIR__, "benchmark.svg")
save(out_svg, fig)
println("Saved ", out_svg)

# Optional PNG export when requested (e.g. for visual inspection)
if length(ARGS) >= 1
    save(ARGS[1], fig; px_per_unit = 2)
    println("Saved ", ARGS[1])
end
