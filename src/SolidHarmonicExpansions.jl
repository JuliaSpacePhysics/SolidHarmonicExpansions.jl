module SolidHarmonicExpansions

using LinearAlgebra: mul!
using StaticArrays: SVector, SMatrix, StaticArray

export SolidHarmonicExpansion, Irregular, Regular, pack, Schmidt, FullyNormalized
export gradient, value_and_gradient, hessian, value_gradient_and_hessian, SphericalPoint, SphericalGrid

include("conventions.jl")
include("recurrence.jl")
include("expansion.jl")
include("lanes.jl")
include("kernel.jl")
include("lowdegree.jl")
include("grid.jl")
include("api.jl")

end
