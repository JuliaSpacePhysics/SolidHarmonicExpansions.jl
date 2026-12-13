# SolidHarmonicExpansions.jl

Fast pointwise evaluation of real solid harmonic expansions — potential fields of the form

$$V(\mathbf{x}) = A \sum_{n=0}^{N} \sum_{m=0}^{\min(n, M)} f_n(r/a)\, \bar P_n^m(\cos\theta)\,(C_{nm}\cos m\phi + S_{nm}\sin m\phi)$$

and their gradients, as used for planetary magnetic fields (IGRF, planetary main and crustal fields), gravity fields and multipole potentials.
