# Expansions with the same normalization share a table. Growth publishes a
# fresh table atomically so readers can keep using the previous one.

# Pair j stores orders 2j and 2j+1 interleaved for n = 2j+1:N.
_pair_offset(N, j) = 2j * (N + 1 - j)
function _recurrence_index(N, n, m)
    j = m >> 1
    return _pair_offset(N, j) + 2 * (n - 2j) - 1 + (m & 1)
end

# Mutable so the `@atomic` field holds a reference rather than an inline (locked) struct.
mutable struct RecurrenceTable
    const α::Vector{Float64}
    const γ::Vector{Float64}
    const σ::Vector{Float64}
    const inv2n1::Vector{Float64}
    const degree::Int
end

function RecurrenceTable(norm::Normalization, degree)
    α = Vector{Float64}(undef, _pair_offset(degree, cld(degree, 2)))
    γ = similar(α)
    for m in 0:(degree - 1), n in (m + 1):degree
        i = _recurrence_index(degree, n, m)
        α[i], γ[i] = recurrence(norm, Float64, n, m)
    end
    σ = [sectoral(norm, Float64, m) for m in 1:degree]
    inv2n1 = [inv(Float64(2n - 1)) for n in 1:degree]
    return RecurrenceTable(α, γ, σ, inv2n1, degree)
end

# The kernel skips rescaling through this degree. Recheck the bound on Āₙᵐ before raising it.
const _BASE_DEGREE = 16

mutable struct RecurrenceCache{N <: Normalization}
    const normalization::N
    const growth_lock::ReentrantLock
    const base::RecurrenceTable
    @atomic table::RecurrenceTable
end
function RecurrenceCache(norm::Normalization)
    base = RecurrenceTable(norm, _BASE_DEGREE)
    return RecurrenceCache(norm, ReentrantLock(), base, base)
end

recurrence_cache(::Normalization) = nothing
const SCHMIDT_CACHE = RecurrenceCache(Schmidt)
recurrence_cache(::_Schmidt) = SCHMIDT_CACHE
const FULLY_NORMALIZED_CACHE = RecurrenceCache(FullyNormalized)
recurrence_cache(::_FullyNormalized) = FULLY_NORMALIZED_CACHE

@noinline function _grow!(cache, degree)
    # Serialize construction so concurrent first calls share one quadratic allocation.
    Base.@lock cache.growth_lock begin
        old = @atomic cache.table
        old.degree >= degree && return old
        new = RecurrenceTable(cache.normalization, max(degree, 2 * old.degree))
        @atomic cache.table = new
        return new
    end
end

struct _OnDemandRecurrences{T, N}
    normalization::N
end

# Don't grow the O(N²) table when only a narrow band of orders is needed.
_should_cache(degree, order) = degree <= 64 || 8 * order >= degree

_cached_table(::Nothing, degree, order) = nothing
@inline function _cached_table(cache::RecurrenceCache, degree, order)
    table = @atomic cache.table
    table.degree >= degree && return table
    return _should_cache(degree, order) ? _grow!(cache, degree) : nothing
end

function _recurrence(tab::RecurrenceTable, n, m)
    i = _recurrence_index(tab.degree, n, m)
    return @inbounds tab.α[i], tab.γ[i]
end
_alpha(tab::RecurrenceTable, n, m) = @inbounds tab.α[_recurrence_index(tab.degree, n, m)]
# ((αₙᵐ, αₙᵐ⁺¹), (γₙᵐ, γₙᵐ⁺¹)) for even m, adjacent in the pair layout.
function _recurrence_pair(tab::RecurrenceTable, n, m)
    i = _recurrence_index(tab.degree, n, m)
    return @inbounds (tab.α[i], tab.α[i + 1]), (tab.γ[i], tab.γ[i + 1])
end
_sectoral(tab::RecurrenceTable, m) = @inbounds tab.σ[m]
_inv2n1(tab::RecurrenceTable, n) = @inbounds tab.inv2n1[n]

_recurrence(t::_OnDemandRecurrences{T}, n, m) where {T} = recurrence(t.normalization, T, n, m)
_alpha(t::_OnDemandRecurrences{T}, n, m) where {T} = first(recurrence(t.normalization, T, n, m))
_sectoral(t::_OnDemandRecurrences{T}, m) where {T} = sectoral(t.normalization, T, m)
_inv2n1(::_OnDemandRecurrences{T}, n) where {T} = inv(T(2n - 1))
