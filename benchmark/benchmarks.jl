using BenchmarkTools
using SolidHarmonicExpansions
using StaticArrays

const SUITE = BenchmarkGroup()

coefficients(N) = ([cos(0.7n + 0.3m) / (n + 1) for n in 0:N, m in 0:N], [sin(0.5n - 0.9m) / (n + 1) for n in 0:N, m in 0:N])
const X = SA[1.1, -0.3, 0.7]

# IGRF, crustal / lunar gravity, EGM2008-class degrees
for N in (13, 120, 2190)
    C, S = coefficients(N)
    e = Irregular(Schmidt, C, S)
    SUITE["irregular"]["degree $N"] = @benchmarkable gradient($e, $X)
    SUITE["irregular hessian"]["degree $N"] = @benchmarkable hessian($e, $X)
end
let (C, S) = coefficients(13)
    e = Irregular(Schmidt, C, S)
    SUITE["irregular"]["spherical"] = @benchmarkable gradient($e, $(SphericalPoint(1.3, 0.8, 0.4)))
    SUITE["regular"]["degree 13"] = @benchmarkable gradient($(Regular(Schmidt, C, S)), $(X / 2))
    SUITE["regular hessian"]["degree 13"] = @benchmarkable hessian($(Regular(Schmidt, C, S)), $(X / 2))
end
