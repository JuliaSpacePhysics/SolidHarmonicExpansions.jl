using Test
using StaticArrays
using SolidHarmonicExpansions
using WasmTarget

const WASM_MAGIC = UInt8[0x00, 0x61, 0x73, 0x6d]

function eval_all(x::Float64, y::Float64, z::Float64)
    C = [1.0 0.0 0.0; 0.5 -0.3 0.0; 0.2 0.1 -0.4]
    S = [0.0 0.0 0.0; 0.0 0.7 0.0; 0.0 -0.2 0.3]
    ei = Irregular(Schmidt, C, S)
    er = Regular(Schmidt, C, S)
    pt = SA[x, y, z]
    return sum(gradient(ei, pt)) + sum(hessian(ei, pt)) + sum(gradient(er, pt)) +
           sum(gradient(pack(ei), pt)) + sum(gradient(pack(er), pt))
end

@testset "SolidHarmonicExpansionsWasmTargetExt" begin
    @test Base.get_extension(SolidHarmonicExpansions, :SolidHarmonicExpansionsWasmTargetExt) !== nothing

    bytes = WasmTarget.compile(eval_all, (Float64, Float64, Float64); optimize = false)
    @test bytes isa Vector{UInt8}
    @test length(bytes) > 8 && bytes[1:4] == WASM_MAGIC
end
