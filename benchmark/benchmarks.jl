using BenchmarkTools
using SolidHarmonicExpansions
using StaticArrays

const SUITE = BenchmarkGroup()

coefficients(N) = ([cos(0.7n + 0.3m) / (n + 1) for n in 0:N, m in 0:N], [sin(0.5n - 0.9m) / (n + 1) for n in 0:N, m in 0:N])
const X = SA[1.1, -0.3, 0.7]

# IGRF, crustal / lunar gravity, EGM2008-class degrees
for N in (13, 120, 2190)
    C, S = coefficients(N)
    ei = Irregular(Schmidt, C, S)
    er = Regular(Schmidt, C, S)
    SUITE["irregular"]["degree $N"] = @benchmarkable gradient($ei, $X)
    SUITE["irregular hessian"]["degree $N"] = @benchmarkable hessian($ei, $X)
    SUITE["regular"]["degree $N"] = @benchmarkable gradient($er, $(X / 2))
    SUITE["regular hessian"]["degree $N"] = @benchmarkable hessian($er, $(X / 2))
end
for N in (13, 134)
    e = Irregular(Schmidt, coefficients(N)...)
    SUITE["grid gradient"]["degree $N"] = @benchmarkable gradient($e, $(SphericalGrid(1.3, range(0, π, 181), range(-π, π, 361))))
end
let (C, S) = coefficients(13)
    e = Irregular(Schmidt, C, S)
    p = pack(e)
    SUITE["packed gradient"]["degree 13"] = @benchmarkable gradient($p, $X)
    SUITE["packing"]["degree 13"] = @benchmarkable pack($e)
    SUITE["irregular"]["spherical"] = @benchmarkable gradient($e, $(SphericalPoint(1.3, 0.8, 0.4)))
end
