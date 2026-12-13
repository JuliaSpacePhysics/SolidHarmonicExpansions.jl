module SolidHarmonicExpansions

using StaticArrays: SVector

export SolidHarmonicExpansion, Irregular, Schmidt
export gradient, value_and_gradient

include("conventions.jl")
include("recurrence.jl")
include("expansion.jl")
include("kernel.jl")
include("api.jl")

end
