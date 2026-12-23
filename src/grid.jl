# Separation of variables. At fixed (r, θ), order m contributes aₘ cos mφ + bₘ sin mφ to V and to every
# local component of its derivatives, so values on rings of constant (r, θ) factor as
# B[ring, φ] = Σₖ F[ring, k] Φ[k, φ] with Φ[:, φ] = (1, cos φ, sin φ, …). The O(N²) degree sums enter F only, once per ring.
#
# For m ≥ 1, aₘ is the contribution at φ = 0 and bₘ that at φ = π / 2m; rotating the expansion by that angle
# maps (Cₙₘ, Sₙₘ) to (Sₙₘ, -Cₙₘ), so both come from the pointwise code at φ = 0.

"""
    SphericalGrid(r, θ, φ)
    SphericalGrid(rings, φ)

Every combination of the radii `r`, colatitudes `θ` and east longitudes `φ` (radians), or of `φ` with
the `(r, θ)` pairs in the array `rings` (e.g. `tuple.(rs, θs)`). As for [`SphericalPoint`](@ref),
derivatives use the local (outward, south, east) basis.

`SphericalGrid` is a lazy `AbstractArray` of [`SphericalPoint`](@ref)s with the dimensions of the
arguments in order, scalars adding none. Each quantity evaluated on a grid has the same shape;
functions that return several quantities return one array for each. With only a few longitudes,
broadcasting over the grid is faster.
"""
struct SphericalGrid{S, N, P, Φ} <: AbstractArray{S, N}
    rings::P
    φ::Φ
    function SphericalGrid(rings::AbstractArray{<:Tuple{Any, Any}}, φ)
        Base.require_one_based_indexing(rings, φ)
        foreach(_check_radius ∘ first, rings)
        S = _point_type(typeof(rings), typeof(φ))
        N = ndims(rings) + ndims(φ)
        return new{S, N, typeof(rings), typeof(φ)}(rings, φ)
    end
end
SphericalGrid(r, θ, φ) = SphericalGrid([(r, θ) for r in r, θ in θ], φ)

function _point_type(::Type{P}, ::Type{Φ}) where {P, Φ}
    E, Φe = eltype(P), eltype(Φ)
    E isa DataType && isconcretetype(E) && isconcretetype(Φe) &&
        return SphericalPoint{fieldtype(E, 1), fieldtype(E, 2), Φe}
    return SphericalPoint
end

Base.size(g::SphericalGrid) = (size(g.rings)..., size(g.φ)...)
Base.showarg(io::IO, ::SphericalGrid, toplevel) = print(io, "SphericalGrid")

@inline function Base.getindex(g::SphericalGrid{S, N, P, Φ}, I::Vararg{Int, N}) where {S, N, P, Φ}
    @boundscheck checkbounds(g, I...)
    r, θ = @inbounds g.rings[ntuple(k -> @inbounds(I[k]), ndims(P))...]
    φ = @inbounds g.φ[ntuple(k -> @inbounds(I[ndims(P) + k]), ndims(Φ))...]
    return SphericalPoint(r, θ, φ)
end

_evaluate(e, grid::SphericalGrid, ::Val{0}) = only(_evaluate_grid(tuple, _model(e), grid, Val(0)))
_evaluate(e, grid::SphericalGrid, d::Val) = _evaluate_grid(identity, _model(e), grid, d)

_zero_output(z, ::Val{0}) = z
_zero_output(z, ::Val{1}) = (z, zero(SVector{3, typeof(z)}))
_zero_output(z, ::Val{2}) = (z, zero(SVector{3, typeof(z)}), zero(SMatrix{3, 3, typeof(z)}))

# `select` picks the tuple of quantities to tabulate from the result at a point.
function _evaluate_grid(select, e::DirectExpansion, grid::SphericalGrid, d::Val)
    (; rings, φ) = grid
    W, inv_r = _working_scale(e, fieldtypes(eltype(rings))..., eltype(φ))
    z = zero(W) * (zero(eltype(e.C)) + zero(eltype(e.S)))
    Xs = map(typeof, select(_rescale(e, inv_r, _zero_output(z, d), d)))
    Fs = map(X -> Matrix{X}(undef, length(rings), 2 * e.order + 1), Xs)
    recurrences = _recurrences(e, W)
    range = _range(_constant_type(W), e.degree, e.order)
    for (i, (r, θ)) in enumerate(rings)
        _fourier_coefficients!(select, Fs, i, e, recurrences, convert(W, r * inv_r), convert(W, θ), inv_r, range, d)
    end
    Φ = _fourier_basis(W, e.order, φ)
    return map(F -> reshape(_multiply(F, Φ), size(grid)...), Fs)
end

function _recurrences(e, ::Type{W}) where {W}
    K = _constant_type(W)
    table = _cached_table(K === Float64 ? recurrence_cache(e.normalization) : nothing, e.degree, e.order)
    return table === nothing ? _OnDemandRecurrences{K, typeof(e.normalization)}(e.normalization) : table
end

function _fourier_coefficients!(select, Fs, i, e, recurrences, ρ, θ, inv_r, (up, down, τ), d::Val)
    s, u = sincos(θ)
    g = _wrap_geometry(_spherical_geometry(e, ρ, s, zero(s), u), d)
    Q = _local_basis(s, u, zero(s), one(s))
    zeros = _initial_accumulators(g, _zero_sum(g, e.C, e.S))
    function store!(k, sums, m, f)
        res = _extract(d, _finish(g, map(a -> a * down, _accumulate(zeros, sums, m, f))))
        return map((F, x) -> F[i, k] = x, Fs, select(_to_local(Q, _rescale(e, inv_r, res, d), d)))
    end
    _fold_orders(nothing, g, recurrences, e.C, e.S, e.degree, e.order, up, τ) do _, sums, m, f
        if m == 0
            store!(1, sums, m, f)
        else
            store!(2m, sums, m, f)
            store!(2m + 1, _quarter_turn(sums), m, f)
        end
        nothing
    end
    return nothing
end

# Requires column sums to alternate (cosine, sine), as `_initial_sums` lays them out.
_quarter_turn((c, s, rest...)) = (s, -c, _quarter_turn(rest)...)
_quarter_turn(::Tuple{}) = ()

function _fourier_basis(::Type{W}, M, φs) where {W}
    Φ = Matrix{W}(undef, 2M + 1, length(φs))
    for (j, φ) in enumerate(φs)
        Φ[1, j] = one(W)
        φw = convert(W, φ)
        for m in 1:M
            Φ[2m + 1, j], Φ[2m, j] = sincos(m * φw)
        end
    end
    return Φ
end

_multiply(F, Φ) = F * Φ
# View vector and tensor elements as extra rows, which BLAS can multiply.
function _multiply(F::Matrix{X}, Φ::Matrix{Float64}) where {X <: StaticArray{<:Tuple, Float64}}
    B = Matrix{X}(undef, size(F, 1), size(Φ, 2))
    mul!(reinterpret(Float64, B), reinterpret(Float64, F), Φ)
    return B
end
