module SolidHarmonicExpansionsWasmTargetExt

using SolidHarmonicExpansions: _Lanes, _lanewise
using WasmTarget: @wasm_overlay

# WasmTarget lowers Julia IR without LLVM; overlay the `llvmcall` ops with `_lanewise`.
for W in (2, 4)
    @eval @wasm_overlay Base.:+(x::_Lanes{$W}, y::_Lanes{$W}) = _lanewise(+, x, y)
    @eval @wasm_overlay Base.:*(x::_Lanes{$W}, y::_Lanes{$W}) = _lanewise(*, x, y)
    @eval @wasm_overlay Base.:-(x::_Lanes{$W}) = _lanewise(-, x)
    @eval @wasm_overlay Base.muladd(x::_Lanes{$W}, y::_Lanes{$W}, z::_Lanes{$W}) = _lanewise((a, b, c) -> a * b + c, x, y, z)
end

end
