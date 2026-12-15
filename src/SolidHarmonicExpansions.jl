module SolidHarmonicExpansions

using StaticArrays: SVector, SMatrix

export SolidHarmonicExpansion, Irregular, Regular, Schmidt, FullyNormalized
export gradient, value_and_gradient, hessian, value_gradient_and_hessian, SphericalPoint

include("conventions.jl")
include("recurrence.jl")
include("lanes.jl")
include("lowdegree.jl")
include("expansion.jl")
include("kernel.jl")
include("api.jl")

end
