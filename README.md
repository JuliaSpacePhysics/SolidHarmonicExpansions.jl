# SolidHarmonicExpansions.jl

Evaluate real [solid harmonic](https://en.wikipedia.org/wiki/Solid_harmonics) expansions, their gradients and Hessians for gravity, magnetic fields, and other multipole models.

```math
V(r,\theta,\phi) = A \sum_{n=0}^{N} \sum_{m=0}^{\min(n,M)}
f_n(r/a)\,\bar P_n^m(\cos\theta)\,
\bigl(C_{nm}\cos m\phi + S_{nm}\sin m\phi\bigr)
```

The reference radius $a$ (`radius`) and overall factor $A$ (`scale`) both default to 1.
The choice of expansion sets the radial dependence.

| Expansion | $f_n(r/a)$ | Where to evaluate |
|---|---|---|
| `Irregular` | $(a/r)^{n+1}$ | Outside a sphere enclosing all sources |
| `Regular` | $(r/a)^n$ | Inside a source-free sphere |

## Evaluating a potential and its gradient

Compute Earth's gravitational potential and acceleration in the equatorial plane,
7000 km from the center, using the monopole and the $J_2$ correction for oblateness.

```julia
using SolidHarmonicExpansions

a = 6378136.3        # reference radius in m
GM = 3.986004415e14  # m³/s²
J₂ = 1.08263e-3

earth = Irregular(Schmidt, [1.0, 0.0, -J₂]; radius = a, scale = GM / a)

x = [7.0e6, 0.0, 0.0]  # m
V, acceleration = value_and_gradient(earth, x)  # m²/s², m/s²
```

Use `earth(x)` for the potential alone or `gradient(earth, x)` for acceleration.
Broadcast for a series of positions.

```julia
positions = [x, [0.0, 7.0e6, 0.0], [-7.0e6, 0.0, 0.0]]
accelerations = gradient.(earth, positions)
```

For local gradient components, see `?SphericalPoint` in the Julia REPL.

For maps, pass a `SphericalGrid` instead of broadcasting. The degree sums then run once per colatitude.
Radii can also be a vector, for volumes.

```julia
θs, φs = range(0, π, 181), range(-π, π, 361)
g = gradient(earth, SphericalGrid(a, θs, φs))  # g[i, j] is (outward, south, east) at (θs[i], φs[j])
```

For second derivatives, such as the gravity gradient tensor or $\nabla\mathbf{B} = -\nabla\nabla V$, use `hessian(earth, x)`
or `value_gradient_and_hessian(earth, x)`.

## Using your own coefficients

Match the normalization of your coefficients (`Schmidt` or `FullyNormalized`).
Both conventions omit the Condon–Shortley phase.
In the cosine and sine matrices `C` and `S`, store degree `n` and order `m` at
`[n + 1, m + 1]`. Include the degree-zero row; its term `C[1, 1]` is always evaluated, so set it to zero for models without one.

For IGRF, the magnetic field is $\mathbf{B} = -\nabla V$. With Schmidt semi-normalized
Gauss coefficients `g` and `h` in nT, set both `radius` and `scale` to the reference radius.

```julia
a = 6371.2  # km
igrf = Irregular(Schmidt, g, h; radius = a, scale = a)
field = pack(igrf)
B = -gradient(field, [7000.0, 0.0, 1000.0])  # nT
```

`pack(e)` snapshots `e` into precomputed tables for faster low-degree `gradient`
and `value_and_gradient` at `Float64` positions; other calls behave as with `e`.

## Performance

![Single-point solid harmonic evaluation benchmark](https://raw.githubusercontent.com/JuliaSpacePhysics/SolidHarmonicExpansions.jl/assets/benchmark.svg)

`SolidHarmonicExpansions.jl` and `SphericalHarmonics.jl` compile independently of degree. The comparison shows `SolidHarmonicExpansions.jl` with and without `pack`. Reproduce with [`benchmark/compare/run.jl`](benchmark/compare/run.jl).

## Used by

- [SatelliteToolboxGravityModels.jl](https://github.com/JuliaSpace/SatelliteToolboxGravityModels.jl) reads and evaluates ICGEM gravity models.
- [SatelliteToolboxGeomagneticField.jl](https://github.com/JuliaSpace/SatelliteToolboxGeomagneticField.jl) evaluates IGRF geomagnetic models.
- [GeoCotrans.jl](https://github.com/JuliaSpacePhysics/GeoCotrans.jl) evaluates IGRF alongside geocentric coordinate transformations and field-line tracing.

## Related tools

- [SpheriCart.jl](https://github.com/lab-cosmo/sphericart/tree/main/julia) evaluates the regular solid-harmonic basis and gradients (batched CPU/GPU) without coefficient contraction; low degree only, no irregular expansions or Hessians.
- [SphericalHarmonicExpansions.jl](https://github.com/hofmannmartin/SphericalHarmonicExpansions.jl) represents low-degree regular expansions as symbolic Cartesian polynomials ($O(N^3)$ monomials; `fastfunc` compiles per expansion); no irregular expansions or fused derivative kernels.
- [SphericalHarmonics.jl](https://github.com/jishnub/SphericalHarmonics.jl) evaluates spherical harmonics $Y_l^m(\theta, \phi)$ via a per-thread cache; no radial factors, derivatives, or Cartesian input.
- [SHTOOLS](https://shtools.github.io/SHTOOLS/) supports spherical harmonic analysis and synthesis.
- [GeographicLib `SphericalHarmonic`](https://github.com/geographiclib/geographiclib/blob/main/include/GeographicLib/SphericalHarmonic.hpp) evaluates solid harmonic expansions in C++ using Clenshaw summation.
