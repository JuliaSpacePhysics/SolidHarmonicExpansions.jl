# Two Float64 lanes in one SIMD register: orders m and m + 1 of a column pair.
const _V2 = NTuple{2, VecElement{Float64}}
struct _Lanes
    v::_V2
end
_Lanes(a::Real, b::Real) = _Lanes((VecElement(Float64(a)), VecElement(Float64(b))))
_Lanes(a::Real) = _Lanes(a, a)
_lane(x::_Lanes, i) = x.v[i].value
Base.:*(x::_Lanes, y::Float64) = x * _Lanes(y)
Base.muladd(x::Float64, y::_Lanes, z::_Lanes) = muladd(_Lanes(x), y, z)

for (f, op) in ((:+, "fadd"), (:*, "fmul"))
    @eval Base.$f(x::_Lanes, y::_Lanes) = _Lanes(Base.llvmcall($("%3 = $op <2 x double> %0, %1\nret <2 x double> %3"), _V2, Tuple{_V2, _V2}, x.v, y.v))
end
Base.:-(x::_Lanes) = _Lanes(Base.llvmcall("%2 = fneg <2 x double> %0\nret <2 x double> %2", _V2, Tuple{_V2}, x.v))
Base.muladd(x::_Lanes, y::_Lanes, z::_Lanes) = _Lanes(
    Base.llvmcall(
        (
            """
            declare <2 x double> @llvm.fmuladd.v2f64(<2 x double>, <2 x double>, <2 x double>)
            define <2 x double> @entry(<2 x double> %0, <2 x double> %1, <2 x double> %2) alwaysinline {
              %4 = call <2 x double> @llvm.fmuladd.v2f64(<2 x double> %0, <2 x double> %1, <2 x double> %2)
              ret <2 x double> %4
            }
            """, "entry",
        ), _V2, Tuple{_V2, _V2, _V2}, x.v, y.v, z.v
    )
)
