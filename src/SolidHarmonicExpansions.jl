module SolidHarmonicExpansions

using StaticArrays: SVector

export SolidHarmonicExpansion, Irregular, Regular, Schmidt, FullyNormalized
export gradient, value_and_gradient, SphericalPoint

include("conventions.jl")
include("recurrence.jl")
include("expansion.jl")
include("lanes.jl")
include("kernel.jl")
include("api.jl")

end
