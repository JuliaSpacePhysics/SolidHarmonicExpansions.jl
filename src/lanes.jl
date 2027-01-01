# W Float64 lanes in one SIMD register: width 2 for column pairs, width 4 for (V, ∇V).
# Uses `llvmcall` because LLVM's SLP vectorizer scalarizes `VecElement` ops in `kernel.jl` loops.
const _Vec{W} = NTuple{W, VecElement{Float64}}
struct _Lanes{W}
    v::_Vec{W}
end
_Lanes(xs::Vararg{Real, W}) where {W} = _Lanes{W}(map(x -> VecElement(Float64(x)), xs))
_Lanes{W}(a::Real) where {W} = _Lanes{W}(ntuple(_ -> VecElement(Float64(a)), Val(W)))
_lane(x::_Lanes, i) = x.v[i].value

# Pure-Julia fallback for non-LLVM targets (overlaid in `SolidHarmonicExpansionsWasmTargetExt`).
@inline _lanewise(f, x::_Lanes{W}, ys::_Lanes{W}...) where {W} =
    _Lanes{W}(map((es...) -> VecElement(f(map(e -> e.value, es)...)), x.v, map(y -> y.v, ys)...))

Base.:*(x::_Lanes{W}, y::Float64) where {W} = x * _Lanes{W}(y)
Base.muladd(x::Float64, y::_Lanes{W}, z::_Lanes{W}) where {W} = muladd(_Lanes{W}(x), y, z)

for W in (2, 4)
    VT = _Vec{W}
    for (f, op) in ((:+, "fadd"), (:*, "fmul"))
        @eval Base.$f(x::_Lanes{$W}, y::_Lanes{$W}) = _Lanes{$W}(
            Base.llvmcall($("%3 = $op <$W x double> %0, %1\nret <$W x double> %3"), $VT, Tuple{$VT, $VT}, x.v, y.v)
        )
    end
    @eval Base.:-(x::_Lanes{$W}) = _Lanes{$W}(
        Base.llvmcall($("%2 = fneg <$W x double> %0\nret <$W x double> %2"), $VT, Tuple{$VT}, x.v)
    )
    @eval Base.muladd(x::_Lanes{$W}, y::_Lanes{$W}, z::_Lanes{$W}) = _Lanes{$W}(
        Base.llvmcall(
            (
                $(
                    """
                    declare <$W x double> @llvm.fmuladd.v$(W)f64(<$W x double>, <$W x double>, <$W x double>)
                    define <$W x double> @entry(<$W x double> %0, <$W x double> %1, <$W x double> %2) alwaysinline {
                      %4 = call <$W x double> @llvm.fmuladd.v$(W)f64(<$W x double> %0, <$W x double> %1, <$W x double> %2)
                      ret <$W x double> %4
                    }
                    """
                ), "entry",
            ), $VT, Tuple{$VT, $VT, $VT}, x.v, y.v, z.v
        )
    )
end
