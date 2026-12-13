# Recurrence constants depend only on (n, m), so one table per normalization serves every
# expansion. Tables only grow, and are swapped atomically: readers never lock.

# Triangular index of (n, m), shared with the packed coefficient layout.
@inline _tri(n, m) = (n * (n + 1)) >> 1 + m + 1

# Mutable so the `@atomic` field holds a reference rather than an inline (locked) struct.
mutable struct RecurrenceTable
    const α::Vector{Float64}
    const γ::Vector{Float64}
    const σ::Vector{Float64}
    const degree::Int
end

function RecurrenceTable(norm::Normalization, degree)
    α = zeros(_tri(degree, degree))
    γ = zeros(_tri(degree, degree))
    for n in 1:degree, m in 0:(n - 1)
        α[_tri(n, m)], γ[_tri(n, m)] = recurrence(norm, Float64, n, m)
    end
    σ = [sectoral(norm, Float64, m) for m in 1:degree]
    return RecurrenceTable(α, γ, σ, degree)
end

mutable struct RecurrenceCache{N <: Normalization}
    const normalization::N
    const growth_lock::ReentrantLock
    @atomic table::RecurrenceTable
end
RecurrenceCache(norm::Normalization) = RecurrenceCache(norm, ReentrantLock(), RecurrenceTable(norm, 16))

recurrence_cache(::Normalization) = nothing
const SCHMIDT_CACHE = RecurrenceCache(Schmidt)
recurrence_cache(::_Schmidt) = SCHMIDT_CACHE
const FULLY_NORMALIZED_CACHE = RecurrenceCache(FullyNormalized)
recurrence_cache(::_FullyNormalized) = FULLY_NORMALIZED_CACHE

@inline function recurrence_table(cache::RecurrenceCache, degree)
    table = @atomic cache.table
    return table.degree >= degree ? table : _grow!(cache, degree)
end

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

# Float64 tables are exact enough for IEEE floats; wider types compute constants on the fly.
@inline _table(norm, ::Type{K}, degree) where {K} = _table(recurrence_cache(norm), K, degree)
@inline _table(::Nothing, ::Type, degree) = nothing
@inline _table(cache::RecurrenceCache, ::Type{K}, degree) where {K} =
    K <: Base.IEEEFloat ? recurrence_table(cache, degree) : nothing

@inline function _recurrence(tab::RecurrenceTable, norm, ::Type{K}, n, m) where {K}
    k = _tri(n, m)
    return @inbounds K(tab.α[k]), K(tab.γ[k])
end
@inline _recurrence(::Nothing, norm, ::Type{K}, n, m) where {K} = recurrence(norm, K, n, m)

@inline _sectoral(tab::RecurrenceTable, norm, ::Type{K}, m) where {K} = @inbounds K(tab.σ[m])
@inline _sectoral(::Nothing, norm, ::Type{K}, m) where {K} = sectoral(norm, K, m)
