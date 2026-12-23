# Design notes

Two kernels, deliberately not merged:

- `src/kernel.jl`: Pines-style recurrences with extended-range rescaling (~32 B/term);
  stable past N > 2000; serves every call type.
- `src/lowdegree.jl` (`pack`): pre-differentiated 4-output basis plus Kelvin inversion
  (64 B/term). Wins while tables fit in L1: up to N ≈ 50 (`Irregular`) / N ≈ 100 (`Regular`) on Apple M-series.

## Rejected low-degree alternatives

- Canonical (Cunningham–Dehnen) solid harmonics (16 B/term): complex degree-outer form
  doubles recurrence work and scratch traffic; real column-outer form doubles latency or
  adds a table and reads three non-contiguous columns.
- Chebyshev-packed Pines `(B, D)` / `(R, Q)` (24 B/term): overtakes 4-output packing only
  around N ≳ 36, where `kernel.jl` already competes.
- Clenshaw backward summation: ~2× vector FMAs and register state for 4 shared outputs; no
  faster even for potential-only.
- Even–odd two-step recurrence or two-column pairing: helps only at N ≳ 36; at N ≤ 13
  evaluation is load-bound.
- Cartesian monomials: O(N³) terms, competitive only for N ≤ 3.
- Skipping degree N (feeds only V) in Regular `gradient`: 5–14% faster at N ≤ 13, but needs
  its own caller chain, costing either ~10 ms first-call latency (inlined core) or ~1 ns on
  `value_and_gradient` (core shared out of line).

Both kernels use explicit SIMD via `_Lanes{W}` (`src/lanes.jl`): W = 2 for column pairs, W = 4 for `(V, ∂ₓV, ∂ᵧV, ∂_zV)`. 
Plain `NTuple` relies on SLP vectorization, which regresses under minor inlining changes.

Single-point packed evaluation is near the load-port floor; 
for scattered points, larger gains require batching across SIMD lanes.

## Grids

`src/grid.jl` factors values on rings of constant (r, θ) into one matrix product over longitude, reusing the pointwise column sums.

- FFT in longitude: needs uniform longitudes and a dependency, and pays off only at high degree.
- Sharing Legendre functions between radii: needs a second kernel; the column sums dominate only at high degree.
