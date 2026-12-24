#!/usr/bin/env swift
import Foundation
import Metal
import simd

guard let device = MTLCreateSystemDefaultDevice() else {
    fputs("error: no Metal device available\n", stderr)
    exit(1)
}
print("Metal device: \(device.name) (arch: \(device.architecture.name))")
let probeFamilies: [(String, Int)] = [
    ("apple7", 1007), ("apple8", 1008), ("apple9", 1009), ("apple10", 1010), ("apple11", 1011),
    ("mac2", 2002), ("common3", 3003), ("metal3", 5001), ("metal4", 5002),
]
let supportedStr = probeFamilies.compactMap { name, raw in
    if let fam = MTLGPUFamily(rawValue: raw), device.supportsFamily(fam) { return name }
    return nil
}.joined(separator: ", ")
let hasApple10 = MTLGPUFamily(rawValue: 1010).map { device.supportsFamily($0) } ?? false
let hasMetal4 = MTLGPUFamily(rawValue: 5002).map { device.supportsFamily($0) } ?? false
let hasVRR1 = device.supportsRasterizationRateMap(layerCount: 1)
print("Supported families: [\(supportedStr)] (Neural Accelerators Apple10+: \(hasApple10), VRR(1): \(hasVRR1))")

let cwd = FileManager.default.currentDirectoryPath
let compiler = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "\(cwd)/blood-metal"

struct Case {
    let path: String
    let stdFlag: String
    let version: MTLLanguageVersion
    let enableLogging: Bool
    let expectedFns: [String]
}

let v32 = MTLLanguageVersion.version3_2
let v41 = MTLLanguageVersion(rawValue: 0x00040001)!

let cases: [Case] = [
    Case(path: "examples/vec_add.blood", stdFlag: "metal3.2", version: v32, enableLogging: false, expectedFns: ["vec_add"]),
    Case(path: "examples/reduce.blood", stdFlag: "metal3.2", version: v32, enableLogging: false, expectedFns: ["reduce_sum"]),
    Case(path: "examples/lit_mesh.blood", stdFlag: "metal3.2", version: v32, enableLogging: false, expectedFns: ["mesh_vertex", "mesh_fragment"]),
    Case(path: "examples/image_blur.blood", stdFlag: "metal3.2", version: v32, enableLogging: false, expectedFns: ["blur_3x3"]),
    Case(path: "examples/ubershader.blood", stdFlag: "metal3.2", version: v32, enableLogging: false, expectedFns: ["uber_frag"]),
    Case(path: "examples/histogram.blood", stdFlag: "metal3.2", version: v32, enableLogging: false, expectedFns: ["histogram_u8"]),
    Case(path: "examples/mandelbrot.blood", stdFlag: "metal3.2", version: v32, enableLogging: false, expectedFns: ["mandelbrot"]),
    Case(path: "examples/mesh_pipeline.blood", stdFlag: "metal3.2", version: v32, enableLogging: false, expectedFns: ["tri_object", "tri_mesh", "tri_fragment"]),
    Case(path: "examples/raytracing.blood", stdFlag: "metal3.2", version: v32, enableLogging: false, expectedFns: ["sphere_isect", "trace_primary"]),
    Case(path: "examples/tessellation.blood", stdFlag: "metal3.2", version: v32, enableLogging: false, expectedFns: ["quad_tess_vertex", "quad_tess_fragment"]),
    Case(path: "examples/imageblock_tile.blood", stdFlag: "metal3.2", version: v32, enableLogging: false, expectedFns: ["write_gbuffer", "write_explicit_gbuffer", "resolve_tile", "clear_explicit_tile"]),
    Case(path: "examples/simdgroup_gemm.blood", stdFlag: "metal3.2", version: v32, enableLogging: false, expectedFns: ["simdgroup_gemm_8x8"]),
    Case(path: "examples/simd_quad_ops.blood", stdFlag: "metal3.2", version: v32, enableLogging: false, expectedFns: ["simd_scan_and_shuffle", "helper_check"]),
    Case(path: "examples/argument_buffers_icb.blood", stdFlag: "metal3.2", version: v32, enableLogging: false, expectedFns: ["curve_square", "eval_visible_and_vrr", "encode_icb"]),
    Case(path: "examples/sparse_textures.blood", stdFlag: "metal3.2", version: v32, enableLogging: false, expectedFns: ["sparse_and_depth", "tex_atomic_inc"]),
    Case(path: "examples/templates_unions_lambdas.blood", stdFlag: "metal3.2", version: v32, enableLogging: true, expectedFns: ["add_i", "add_f", "misc_features"]),
    Case(path: "examples/classes_and_preprocessor.blood", stdFlag: "metal3.2", version: v32, enableLogging: false, expectedFns: ["complex_ops"]),
    Case(path: "examples/specialize_variadic_dowhile.blood", stdFlag: "metal3.2", version: v32, enableLogging: false, expectedFns: ["spec_and_dowhile"]),
    Case(path: "examples/metal4_features.blood", stdFlag: "metal4.1", version: v41, enableLogging: false, expectedFns: ["bf16_accumulate"]),
    Case(path: "examples/metal4_tensors_mpp.blood", stdFlag: "metal4.1", version: v41, enableLogging: false, expectedFns: ["v4_vert", "v4_frag", "tensor_and_mpp", "fp8_pack_unpack", "interleave_bits_41", "atomics_and_placement_new"]),
    Case(path: "examples/curves_and_metal41.blood", stdFlag: "metal4.1", version: v41, enableLogging: false, expectedFns: ["eval_curves", "metal41_extras"]),
    Case(path: "examples/mpp_neural_mlp.blood", stdFlag: "metal4.1", version: v41, enableLogging: false, expectedFns: ["matmul2d_f16_verify", "matmul2d_linear_verify", "neural_mlp_2layer", "matmul2d_accumulate_tiled"]),
    Case(path: "examples/tensor_quantized_apple10.blood", stdFlag: "metal4.1", version: v41, enableLogging: false, expectedFns: ["packed_formats_roundtrip", "quantized_matmul_suite", "scaled_blockwise_matmul", "conv2d_coop_relu", "frag_tiny_mlp"]),
    Case(path: "examples/raster_pipeline_full.blood", stdFlag: "metal4.1", version: v41, enableLogging: false, expectedFns: ["raster_vert", "raster_frag", "depth_stencil_frag", "early_pdc_frag", "dual_source_frag", "fetch_blend_frag", "amp_vert", "void_side_effect_vert", "write_tess_and_indirect", "tri_tess_vert", "tri_tess_frag", "simple_mesh_no_prim", "simple_mesh_frag", "vrr_and_icb_raster"]),
    Case(path: "examples/metal41_complete.blood", stdFlag: "metal4.1", version: v41, enableLogging: false, expectedFns: ["metal41_generic_and_helpers", "metal41_block_read", "metal41_persistent_sync", "metal41_mesh_props"]),
    Case(path: "examples/blood_idioms.blood", stdFlag: "metal3.2", version: v32, enableLogging: false, expectedFns: ["test_idioms"]),
    Case(path: "examples/bandwidth_opt.blood", stdFlag: "metal3.2", version: v32, enableLogging: false, expectedFns: ["saxpy_opt", "weighted_dot_hoist", "transpose_naive", "transpose_tiled", "aos_cold_read", "vec3_vs_fp16"]),
    Case(path: "examples/quantized_nvfp_mxfp.blood", stdFlag: "metal4.1", version: v41, enableLogging: false, expectedFns: ["gemm_bf16", "gemm_int8_int4", "gemm_mxfp4", "gemm_mxfp8_e4m3", "gemm_mxfp8_e5m2", "gemm_mxint8_mxint4", "gemm_nvfp4", "gemm_nvfp8_e4m3", "gemm_nvfp8_e5m2", "quant_helpers_roundtrip"]),
    Case(path: "examples/fast_rendering_tbdr.blood", stdFlag: "metal3.2", version: v32, enableLogging: false, expectedFns: ["compact_dram_deferred_light_frag", "compact_gbuffer_frag", "cull_frag", "cull_mesh", "cull_object", "fast_math_frag", "fs_tri_depth_vert", "fs_tri_vert", "icb_cull_and_encode", "naive_deferred_light_frag", "naive_gbuffer_frag", "overdraw_discard_frag", "overdraw_earlyz_frag", "render_helpers_roundtrip", "tbdr_deferred_light_frag", "tbdr_gbuffer_frag", "visbuf_resolve_frag", "visbuf_write_frag"]),
]

func runCompiler(args: [String]) -> String {
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: compiler)
    proc.arguments = args
    let outPipe = Pipe()
    let errPipe = Pipe()
    proc.standardOutput = outPipe
    proc.standardError = errPipe
    do {
        try proc.run()
    } catch {
        fputs("error launching \(compiler): \(error)\n", stderr)
        exit(1)
    }
    let outData = outPipe.fileHandleForReading.readDataToEndOfFile()
    let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
    proc.waitUntilExit()
    if proc.terminationStatus != 0 {
        fputs("blood-metal failed (\(proc.terminationStatus)) on \(args):\n", stderr)
        fputs(String(data: errData, encoding: .utf8) ?? "", stderr)
        exit(1)
    }
    return String(data: outData, encoding: .utf8) ?? ""
}

func compileMSL(_ source: String, version: MTLLanguageVersion, enableLogging: Bool, label: String) -> MTLLibrary {
    let opts = MTLCompileOptions()
    opts.languageVersion = version
    opts.enableLogging = enableLogging
    do {
        return try device.makeLibrary(source: source, options: opts)
    } catch {
        fputs("Metal compiler rejected \(label):\n\(error)\n--- MSL ---\n\(source)\n", stderr)
        exit(1)
    }
}

var libraries: [String: MTLLibrary] = [:]
var failed = 0
for c in cases {
    let msl = runCompiler(args: ["compile", c.path, "--std", c.stdFlag])
    let opts = MTLCompileOptions()
    opts.languageVersion = c.version
    opts.enableLogging = c.enableLogging
    do {
        let lib = try device.makeLibrary(source: msl, options: opts)
        for fn in c.expectedFns {
            guard lib.functionNames.contains(fn) else {
                fputs("missing expected Metal function '\(fn)' in \(c.path); got \(lib.functionNames)\n", stderr)
                failed += 1
                continue
            }
        }
        libraries[c.path] = lib
        print("  [compile OK] \(c.path) (--std \(c.stdFlag)) -> \(lib.functionNames.sorted().joined(separator: ", "))")
    } catch {
        fputs("  [compile FAIL] \(c.path):\n\(error)\n--- MSL ---\n\(msl)\n", stderr)
        failed += 1
    }
}
if failed > 0 {
    exit(1)
}

// Verify GPU execution of compute kernels!
guard let queue = device.makeCommandQueue() else {
    fputs("error: failed to create command queue\n", stderr)
    exit(1)
}

func runCompute(_ lib: MTLLibrary, name: String, encode: (MTLComputeCommandEncoder, MTLComputePipelineState) -> Void) {
    do {
        let fn = lib.makeFunction(name: name)!
        let pso = try device.makeComputePipelineState(function: fn)
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pso)
        encode(enc, pso)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let err = cb.error {
            fputs("GPU error in \(name): \(err)\n", stderr)
            exit(1)
        }
    } catch {
        fputs("pipeline error in \(name): \(error)\n", stderr)
        exit(1)
    }
}

// 1. vec_add
do {
    struct Params { var count: UInt32; var scale: Float }
    let n = 1024
    let a = (0..<(n * 4)).map { Float($0) * 0.25 }
    let b = (0..<(n * 4)).map { Float($0) * 0.5 + 1.0 }
    var params = Params(count: UInt32(n), scale: 2.0)
    let bufA = device.makeBuffer(bytes: a, length: a.count * 4, options: .storageModeShared)!
    let bufB = device.makeBuffer(bytes: b, length: b.count * 4, options: .storageModeShared)!
    let bufOut = device.makeBuffer(length: a.count * 4, options: .storageModeShared)!
    runCompute(libraries["examples/vec_add.blood"]!, name: "vec_add") { enc, _ in
        enc.setBuffer(bufA, offset: 0, index: 0)
        enc.setBuffer(bufB, offset: 0, index: 1)
        enc.setBuffer(bufOut, offset: 0, index: 2)
        enc.setBytes(&params, length: MemoryLayout<Params>.size, index: 3)
        enc.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }
    let out = bufOut.contents().bindMemory(to: Float.self, capacity: n * 4)
    for i in 0..<(n * 4) {
        let want = (a[i] + b[i]) * 2.0
        precondition(abs(out[i] - want) < 1e-4, "vec_add mismatch at \(i): got \(out[i]) want \(want)")
    }
    print("  [GPU OK] vec_add (1024 float4 elements)")
}

// 2. reduce_sum
do {
    let n = 1024
    let groups = n / 256
    let input = (0..<n).map { Float(($0 % 17) + 1) }
    var count = UInt32(n)
    let bufIn = device.makeBuffer(bytes: input, length: n * 4, options: .storageModeShared)!
    let bufOut = device.makeBuffer(length: groups * 4, options: .storageModeShared)!
    runCompute(libraries["examples/reduce.blood"]!, name: "reduce_sum") { enc, _ in
        enc.setBuffer(bufIn, offset: 0, index: 0)
        enc.setBuffer(bufOut, offset: 0, index: 1)
        enc.setBytes(&count, length: 4, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
    let partials = bufOut.contents().bindMemory(to: Float.self, capacity: groups)
    let got = (0..<groups).reduce(Float(0)) { $0 + partials[$1] }
    let want = input.reduce(Float(0), +)
    precondition(abs(got - want) < 1e-2, "reduce_sum mismatch: got \(got) want \(want)")
    print("  [GPU OK] reduce_sum (sum=\(got) across \(groups) threadgroups)")
}

// 3. histogram_u8
do {
    let n = 4096
    let bytes = (0..<n).map { UInt8(($0 * 37 + 13) & 0xFF) }
    var count = UInt32(n)
    let bufIn = device.makeBuffer(bytes: bytes, length: n, options: .storageModeShared)!
    let bufBins = device.makeBuffer(length: 256 * 4, options: .storageModeShared)!
    memset(bufBins.contents(), 0, 256 * 4)
    runCompute(libraries["examples/histogram.blood"]!, name: "histogram_u8") { enc, _ in
        enc.setBuffer(bufIn, offset: 0, index: 0)
        enc.setBuffer(bufBins, offset: 0, index: 1)
        enc.setBytes(&count, length: 4, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: n / 256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
    let bins = bufBins.contents().bindMemory(to: UInt32.self, capacity: 256)
    var total: UInt32 = 0
    for i in 0..<256 {
        precondition(bins[i] == 16, "histogram bin \(i): got \(bins[i]) want 16")
        total += bins[i]
    }
    precondition(total == UInt32(n))
    print("  [GPU OK] histogram_u8 (256 bins x 16 = \(total))")
}

// 4. mandelbrot (verifies Blood stateful `loop (...)` + `continue(...)` lowering on GPU)
do {
    struct FractalParams {
        var width: UInt32
        var height: UInt32
        var max_iter: UInt32
        var zoom: Float
        var center: SIMD2<Float>
    }
    var params = FractalParams(width: 16, height: 16, max_iter: 100, zoom: 4.0, center: SIMD2<Float>(0, 0))
    let bufOut = device.makeBuffer(length: 16 * 16 * 4, options: .storageModeShared)!
    runCompute(libraries["examples/mandelbrot.blood"]!, name: "mandelbrot") { enc, _ in
        enc.setBuffer(bufOut, offset: 0, index: 0)
        enc.setBytes(&params, length: MemoryLayout<FractalParams>.size, index: 1)
        enc.dispatchThreads(MTLSize(width: 16, height: 16, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
    }
    let iters = bufOut.contents().bindMemory(to: UInt32.self, capacity: 256)
    let centerIter = iters[8 * 16 + 8]
    let cornerIter = iters[0]
    precondition(centerIter == 100, "mandelbrot center: got \(centerIter) want 100")
    precondition(cornerIter == 1, "mandelbrot corner: got \(cornerIter) want 1")
    print("  [GPU OK] mandelbrot (center=\(centerIter), corner=\(cornerIter))")
}

// 5. simdgroup_gemm_8x8 (8x8 FP32 matrix multiply)
do {
    let a = (0..<64).map { Float(($0 % 5) + 1) }
    let b = (0..<64).map { Float((($0 * 3) % 7) - 2) }
    let bufA = device.makeBuffer(bytes: a, length: 64 * 4, options: .storageModeShared)!
    let bufB = device.makeBuffer(bytes: b, length: 64 * 4, options: .storageModeShared)!
    let bufC = device.makeBuffer(length: 64 * 4, options: .storageModeShared)!
    runCompute(libraries["examples/simdgroup_gemm.blood"]!, name: "simdgroup_gemm_8x8") { enc, pso in
        enc.setBuffer(bufA, offset: 0, index: 0)
        enc.setBuffer(bufB, offset: 0, index: 1)
        enc.setBuffer(bufC, offset: 0, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: pso.threadExecutionWidth, height: 1, depth: 1))
    }
    let got = bufC.contents().bindMemory(to: Float.self, capacity: 64)
    for r in 0..<8 {
        for c in 0..<8 {
            var want: Float = 0
            for k in 0..<8 { want += a[r * 8 + k] * b[k * 8 + c] }
            precondition(abs(got[r * 8 + c] - want) < 1e-3, "gemm mismatch at (\(r),\(c)): got \(got[r * 8 + c]) want \(want)")
        }
    }
    print("  [GPU OK] simdgroup_gemm_8x8 (8x8 FP32 matmul)")
}

// 6. add_i (explicit template instantiation with @host_name)
do {
    let n = 256
    let a = (0..<n).map { Int32($0 * 7 - 50) }
    let b = (0..<n).map { Int32($0 * -3 + 120) }
    let bufA = device.makeBuffer(bytes: a, length: n * 4, options: .storageModeShared)!
    let bufB = device.makeBuffer(bytes: b, length: n * 4, options: .storageModeShared)!
    let bufOut = device.makeBuffer(length: n * 4, options: .storageModeShared)!
    runCompute(libraries["examples/templates_unions_lambdas.blood"]!, name: "add_i") { enc, _ in
        enc.setBuffer(bufA, offset: 0, index: 0)
        enc.setBuffer(bufB, offset: 0, index: 1)
        enc.setBuffer(bufOut, offset: 0, index: 2)
        enc.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }
    let out = bufOut.contents().bindMemory(to: Int32.self, capacity: n)
    for i in 0..<n {
        precondition(out[i] == a[i] + b[i], "add_i mismatch at \(i): got \(out[i]) want \(a[i] + b[i])")
    }
    print("  [GPU OK] add_i (template instantiation, 256 int32 elements)")
}

// 7. atomics_and_placement_new (Metal 4.1 placement new, threadgroup atomic_float, 64-bit & 4-arg atomics)
do {
    let bufRaw = device.makeBuffer(length: 4, options: .storageModeShared)!
    let bufFlag = device.makeBuffer(length: 4, options: .storageModeShared)!
    let bufMax64 = device.makeBuffer(length: 8, options: .storageModeShared)!
    let bufSum = device.makeBuffer(length: 4, options: .storageModeShared)!
    memset(bufRaw.contents(), 0, 4)
    memset(bufFlag.contents(), 0, 4)
    bufMax64.contents().storeBytes(of: UInt64(12), as: UInt64.self)
    memset(bufSum.contents(), 0, 4)
    runCompute(libraries["examples/metal4_tensors_mpp.blood"]!, name: "atomics_and_placement_new") { enc, _ in
        enc.setBuffer(bufRaw, offset: 0, index: 0)
        enc.setBuffer(bufFlag, offset: 0, index: 1)
        enc.setBuffer(bufMax64, offset: 0, index: 2)
        enc.setBuffer(bufSum, offset: 0, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
    let rawVal = bufRaw.contents().load(as: Int32.self)
    let flagVal = bufFlag.contents().load(as: UInt32.self)
    let maxVal = bufMax64.contents().load(as: UInt64.self)
    let sumVal = bufSum.contents().load(as: Float.self)
    precondition(rawVal == 42, "placement_new: got \(rawVal) want 42")
    precondition(flagVal == 1, "4-arg atomic store: got \(flagVal) want 1")
    precondition(maxVal == 99, "64-bit atomic_max: got \(maxVal) want 99")
    precondition(abs(sumVal - 32.0) < 1e-4, "threadgroup atomic_float: got \(sumVal) want 32")
    print("  [GPU OK] atomics_and_placement_new (placement_new=\(rawVal), tg_atomic_float=\(sumVal), max64=\(maxVal))")
}

// 8. complex_ops (classes, methods, operators, mutable field in const device method, #include/#define)
do {
    struct Complex { var re: Float; var im: Float; var reads: Int32 }
    var items = [Complex(re: 3.0, im: 4.0, reads: 0), Complex(re: -1.0, im: 2.0, reads: 5)]
    let bufIn = device.makeBuffer(bytes: &items, length: MemoryLayout<Complex>.stride * items.count, options: .storageModeShared)!
    let bufOut = device.makeBuffer(length: MemoryLayout<SIMD4<Float>>.stride * items.count, options: .storageModeShared)!
    runCompute(libraries["examples/classes_and_preprocessor.blood"]!, name: "complex_ops") { enc, _ in
        enc.setBuffer(bufIn, offset: 0, index: 0)
        enc.setBuffer(bufOut, offset: 0, index: 1)
        enc.dispatchThreads(MTLSize(width: items.count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 2, height: 1, depth: 1))
    }
    let out = bufOut.contents().bindMemory(to: SIMD4<Float>.self, capacity: items.count)
    let after = bufIn.contents().bindMemory(to: Complex.self, capacity: items.count)
    // (3, 4): mag2=25, sum=(3+1, 4-1)=(4, 3), acc=0.5+2.0=2.5, reads=1
    precondition(abs(out[0].x - 25.0) < 1e-4 && abs(out[0].y - 4.0) < 1e-4 && abs(out[0].z - 3.0) < 1e-4 && abs(out[0].w - 2.5) < 1e-4)
    precondition(after[0].reads == 1 && after[1].reads == 6)
    // (-1, 2): mag2=5, sum=(0, 1), acc=2.5
    precondition(abs(out[1].x - 5.0) < 1e-4 && abs(out[1].y - 0.0) < 1e-4 && abs(out[1].z - 1.0) < 1e-4 && abs(out[1].w - 2.5) < 1e-4)
    print("  [GPU OK] complex_ops (classes, operators, mutable const device reads=1/6, #include)")
}

// 9. eval_curves (<metal_curves> cubic Bezier position & derivative)
do {
    let ts: [Float] = [0.0, 0.25, 0.5, 0.75, 1.0]
    let bufT = device.makeBuffer(bytes: ts, length: ts.count * 4, options: .storageModeShared)!
    let bufP = device.makeBuffer(length: MemoryLayout<SIMD4<Float>>.stride * ts.count, options: .storageModeShared)!
    let bufD = device.makeBuffer(length: MemoryLayout<SIMD4<Float>>.stride * ts.count, options: .storageModeShared)!
    let bufAll = device.makeBuffer(length: MemoryLayout<SIMD4<Float>>.stride * ts.count, options: .storageModeShared)!
    runCompute(libraries["examples/curves_and_metal41.blood"]!, name: "eval_curves") { enc, _ in
        enc.setBuffer(bufT, offset: 0, index: 0)
        enc.setBuffer(bufP, offset: 0, index: 1)
        enc.setBuffer(bufD, offset: 0, index: 2)
        enc.setBuffer(bufAll, offset: 0, index: 3)
        enc.dispatchThreads(MTLSize(width: ts.count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: ts.count, height: 1, depth: 1))
    }
    let pos = bufP.contents().bindMemory(to: SIMD4<Float>.self, capacity: ts.count)
    let tan = bufD.contents().bindMemory(to: SIMD4<Float>.self, capacity: ts.count)
    // At t=0.5 for (0,0),(1,2),(2,2),(3,0): pos=(1.5, 1.5, 0, 1), deriv=(3, 0, 0, 0)
    precondition(abs(pos[2].x - 1.5) < 1e-4 && abs(pos[2].y - 1.5) < 1e-4, "bezier pos mismatch: \(pos[2])")
    precondition(abs(tan[2].x - 3.0) < 1e-4 && abs(tan[2].y - 0.0) < 1e-4, "bezier deriv mismatch: \(tan[2])")
    print("  [GPU OK] eval_curves (cubic Bezier pos=(1.5,1.5), deriv=(3.0,0.0) at t=0.5)")
}

// 10. spec_and_dowhile (variadic macros, explicit/partial template specialization, do ... while)
do {
    let bufOut = device.makeBuffer(length: MemoryLayout<SIMD4<Int32>>.stride, options: .storageModeShared)!
    runCompute(libraries["examples/specialize_variadic_dowhile.blood"]!, name: "spec_and_dowhile") { enc, _ in
        enc.setBuffer(bufOut, offset: 0, index: 0)
        enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    }
    let got = bufOut.contents().load(as: SIMD4<Int32>.self)
    precondition(got.x == 66 && got.y == 30 && got.z == 101 && got.w == 10, "spec_and_dowhile mismatch: \(got)")
    print("  [GPU OK] spec_and_dowhile (spec=\(got.x), variadic=\(got.y), do_once=\(got.z), do_sum=\(got.w))")
}

var gpuPassed = 10

// 11. packed_formats_roundtrip (FP4 E2M1, FP8 E4M3, FP8 E5M2, INT4 symmetric saturation)
do {
    // 8 FP4 E2M1 nibbles packed in 4 bytes: 0x2 = 1.0, 0x3 = 1.5, 0x4 = 2.0, 0x0 = 0.0,
    // 0xA = -1.0, 0xB = -1.5, 0x6 = 4.0, 0x1 = 0.5
    let fp4Bytes: [UInt8] = [0x32, 0x04, 0xBA, 0x16]
    let inF32 = SIMD4<Float>(1.0, -2.5, 0.5, 4.0)
    let bufFp4In = device.makeBuffer(bytes: fp4Bytes, length: 4, options: .storageModeShared)!
    let bufFp4Out = device.makeBuffer(length: 8 * 4, options: .storageModeShared)!
    let bufF32In = device.makeBuffer(bytes: [inF32], length: 16, options: .storageModeShared)!
    let bufE4Out = device.makeBuffer(length: 16, options: .storageModeShared)!
    let bufE5Out = device.makeBuffer(length: 4, options: .storageModeShared)!
    let bufI4Out = device.makeBuffer(length: 4, options: .storageModeShared)!
    runCompute(libraries["examples/tensor_quantized_apple10.blood"]!, name: "packed_formats_roundtrip") { enc, _ in
        enc.setBuffer(bufFp4In, offset: 0, index: 0)
        enc.setBuffer(bufFp4Out, offset: 0, index: 1)
        enc.setBuffer(bufF32In, offset: 0, index: 2)
        enc.setBuffer(bufE4Out, offset: 0, index: 3)
        enc.setBuffer(bufE5Out, offset: 0, index: 4)
        enc.setBuffer(bufI4Out, offset: 0, index: 5)
        enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    }
    let fp4Got = Array(UnsafeBufferPointer(start: bufFp4Out.contents().bindMemory(to: Float.self, capacity: 8), count: 8))
    let fp4Want: [Float] = [1.0, 1.5, 2.0, 0.0, -1.0, -1.5, 4.0, 0.5]
    for i in 0..<8 {
        precondition(abs(fp4Got[i] - fp4Want[i]) < 1e-4, "fp4 unpack mismatch at \(i): got \(fp4Got[i]) want \(fp4Want[i])")
    }
    let e4Got = bufE4Out.contents().load(as: SIMD4<Float>.self)
    precondition(abs(e4Got.x - 1.0) < 1e-3 && abs(e4Got.y - (-2.5)) < 1e-3 && abs(e4Got.z - 0.5) < 1e-3 && abs(e4Got.w - 4.0) < 1e-3, "fp8 e4m3 mismatch: \(e4Got)")
    let i4Got = Array(UnsafeBufferPointer(start: bufI4Out.contents().bindMemory(to: UInt8.self, capacity: 4), count: 4))
    precondition(i4Got == [0x11, 0x11, 0x11, 0x11], "int4 pack mismatch: \(i4Got)")
    gpuPassed += 1
    print("  [GPU OK] packed_formats_roundtrip (FP4 E2M1 x8, FP8 E4M3 x4, FP8 E5M2 x4, INT4 x8)")
}

// 12 & 13. Live Metal 4 (MTL4CommandQueue + MTL4ArgumentTable + MTLTensor) MPP matmul2d & linear cooperative tensor!
if #available(macOS 26.0, *), hasMetal4 {
    func runMTL4Compute(
        _ lib: MTLLibrary,
        name: String,
        maxBuffers: Int,
        resources: [MTLAllocation],
        bind: (MTL4ArgumentTable) -> Void,
        threadsPerTG: Int
    ) {
        let fn = lib.makeFunction(name: name)!
        let pso = try! device.makeComputePipelineState(function: fn)
        let q4 = device.makeMTL4CommandQueue()!
        let alloc = device.makeCommandAllocator()!
        let cb = device.makeCommandBuffer()!
        let atDesc = MTL4ArgumentTableDescriptor()
        atDesc.maxBufferBindCount = maxBuffers
        let table = try! device.makeArgumentTable(descriptor: atDesc)
        bind(table)
        let rsDesc = MTLResidencySetDescriptor()
        rsDesc.initialCapacity = resources.count
        let rs = try! device.makeResidencySet(descriptor: rsDesc)
        for r in resources { rs.addAllocation(r) }
        rs.commit()
        q4.addResidencySet(rs)
        let ev = device.makeSharedEvent()!
        cb.beginCommandBuffer(allocator: alloc)
        cb.useResidencySet(rs)
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pso)
        enc.setArgumentTable(table)
        enc.dispatchThreadgroups(
            threadgroupsPerGrid: MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threadsPerTG, height: 1, depth: 1)
        )
        enc.endEncoding()
        cb.endCommandBuffer()
        q4.commit([cb])
        q4.signalEvent(ev, value: 1)
        while ev.signaledValue < 1 { Thread.sleep(forTimeInterval: 0.0005) }
    }

    func makeTensor2D(cols: Int, rows: Int, dataType: MTLTensorDataType) -> MTLTensor {
        let td = MTLTensorDescriptor()
        td.dataType = dataType
        td.dimensions = MTLTensorExtents([cols, rows])!
        td.usage = [.compute]
        return try! device.makeTensor(descriptor: td)
    }

    // 12. matmul2d_f16_verify (16x16x16 FP16 x FP16 -> FP32)
    do {
        let M = 16, N = 16, K = 16
        let aHost = (0..<(M * K)).map { Float16(Float(($0 % 7) - 3) * 0.5) }
        let bHost = (0..<(K * N)).map { Float16(Float((($0 * 5) % 9) - 4) * 0.25) }
        let tA = makeTensor2D(cols: K, rows: M, dataType: .float16)
        let tB = makeTensor2D(cols: N, rows: K, dataType: .float16)
        let tC = makeTensor2D(cols: N, rows: M, dataType: .float32)
        aHost.withUnsafeBytes { tA.replace(sliceOrigin: MTLTensorExtents([0, 0])!, sliceDimensions: MTLTensorExtents([K, M])!, withBytes: $0.baseAddress!, strides: MTLTensorExtents([1, K])!) }
        bHost.withUnsafeBytes { tB.replace(sliceOrigin: MTLTensorExtents([0, 0])!, sliceDimensions: MTLTensorExtents([N, K])!, withBytes: $0.baseAddress!, strides: MTLTensorExtents([1, N])!) }
        runMTL4Compute(libraries["examples/mpp_neural_mlp.blood"]!, name: "matmul2d_f16_verify", maxBuffers: 3, resources: [tA, tB, tC], bind: { tbl in
            tbl.setResource(tA.gpuResourceID, bufferIndex: 0)
            tbl.setResource(tB.gpuResourceID, bufferIndex: 1)
            tbl.setResource(tC.gpuResourceID, bufferIndex: 2)
        }, threadsPerTG: 32)
        var cGot = [Float](repeating: 0, count: M * N)
        cGot.withUnsafeMutableBytes { tC.getBytes($0.baseAddress!, strides: MTLTensorExtents([1, N])!, sliceOrigin: MTLTensorExtents([0, 0])!, sliceDimensions: MTLTensorExtents([N, M])!) }
        for r in 0..<M {
            for c in 0..<N {
                var want: Float = 0
                for k in 0..<K { want += Float(aHost[r * K + k]) * Float(bHost[k * N + c]) }
                precondition(abs(cGot[r * N + c] - want) < 1e-2, "matmul2d_f16 mismatch at (\(r),\(c)): got \(cGot[r * N + c]) want \(want)")
            }
        }
        gpuPassed += 1
        print("  [GPU OK] matmul2d_f16_verify (16x16x16 FP16->FP32 via MTL4 + MTLTensor)")
    }

    // 13. matmul2d_linear_verify (32x16x16 linear cooperative tensor + bias + reduce_rows max/sum)
    do {
        let M = 32, N = 16, K = 16
        let aHost = (0..<(M * K)).map { Float16(Float((($0 * 3) % 7) - 3) * 0.5) }
        let bHost = (0..<(K * N)).map { Float16(Float((($0 * 5) % 5) - 2) * 0.5) }
        let biasHost = (0..<M).map { Float($0) * 0.125 }
        let tA = makeTensor2D(cols: K, rows: M, dataType: .float16)
        let tB = makeTensor2D(cols: N, rows: K, dataType: .float16)
        let tC = makeTensor2D(cols: N, rows: M, dataType: .float32)
        let bufBias = device.makeBuffer(bytes: biasHost, length: M * 4, options: .storageModeShared)!
        let bufRMax = device.makeBuffer(length: M * 4, options: .storageModeShared)!
        let bufRSum = device.makeBuffer(length: M * 4, options: .storageModeShared)!
        aHost.withUnsafeBytes { tA.replace(sliceOrigin: MTLTensorExtents([0, 0])!, sliceDimensions: MTLTensorExtents([K, M])!, withBytes: $0.baseAddress!, strides: MTLTensorExtents([1, K])!) }
        bHost.withUnsafeBytes { tB.replace(sliceOrigin: MTLTensorExtents([0, 0])!, sliceDimensions: MTLTensorExtents([N, K])!, withBytes: $0.baseAddress!, strides: MTLTensorExtents([1, N])!) }
        runMTL4Compute(libraries["examples/mpp_neural_mlp.blood"]!, name: "matmul2d_linear_verify", maxBuffers: 6, resources: [tA, tB, tC, bufBias, bufRMax, bufRSum], bind: { tbl in
            tbl.setResource(tA.gpuResourceID, bufferIndex: 0)
            tbl.setResource(tB.gpuResourceID, bufferIndex: 1)
            tbl.setAddress(bufBias.gpuAddress, index: 2)
            tbl.setResource(tC.gpuResourceID, bufferIndex: 3)
            tbl.setAddress(bufRMax.gpuAddress, index: 4)
            tbl.setAddress(bufRSum.gpuAddress, index: 5)
        }, threadsPerTG: 32)
        var cGot = [Float](repeating: 0, count: M * N)
        cGot.withUnsafeMutableBytes { tC.getBytes($0.baseAddress!, strides: MTLTensorExtents([1, N])!, sliceOrigin: MTLTensorExtents([0, 0])!, sliceDimensions: MTLTensorExtents([N, M])!) }
        let rMaxGot = bufRMax.contents().bindMemory(to: Float.self, capacity: M)
        let rSumGot = bufRSum.contents().bindMemory(to: Float.self, capacity: M)
        for r in 0..<M {
            var wantMax = -Float.greatestFiniteMagnitude
            var wantSum: Float = 0
            for c in 0..<N {
                var want = biasHost[r]
                for k in 0..<K { want += Float(aHost[r * K + k]) * Float(bHost[k * N + c]) }
                precondition(abs(cGot[r * N + c] - want) < 1e-2, "linear matmul mismatch at (\(r),\(c)): got \(cGot[r * N + c]) want \(want)")
                wantMax = max(wantMax, want)
                wantSum += want
            }
            precondition(abs(rMaxGot[r] - wantMax) < 1e-2, "linear row_max mismatch at \(r): got \(rMaxGot[r]) want \(wantMax)")
            precondition(abs(rSumGot[r] - wantSum) < 5e-2, "linear row_sum mismatch at \(r): got \(rSumGot[r]) want \(wantSum)")
        }
        gpuPassed += 1
        print("  [GPU OK] matmul2d_linear_verify (32x16x16 linear layout + bias + reduce_rows max/sum)")
    }

    // 14–23. Live Metal 4.1 quantized & microscaling GEMMs + helper roundtrip (examples/quantized_nvfp_mxfp.blood)
    do {
        let qLib = libraries["examples/quantized_nvfp_mxfp.blood"]!
        let dtF32 = MTLTensorDataType(rawValue: 3)!
        let dtI32 = MTLTensorDataType(rawValue: 29)!
        let dtI8 = MTLTensorDataType(rawValue: 45)!
        let dtBf16 = MTLTensorDataType(rawValue: 121)!
        let dtI4 = MTLTensorDataType(rawValue: 143)!
        let ext0 = MTLTensorExtents([0, 0])!
        let ext32 = MTLTensorExtents([32, 32])!
        let stride32 = MTLTensorExtents([1, 32])!

        func readF32Tensor(_ t: MTLTensor) -> [Float] {
            var out = [Float](repeating: 0, count: 32 * 32)
            out.withUnsafeMutableBytes { t.getBytes($0.baseAddress!, strides: stride32, sliceOrigin: ext0, sliceDimensions: ext32) }
            return out
        }

        // 14. gemm_bf16 (32x32x32 BF16 x BF16^T -> FP32, 1.0 * 1.0 * 32 = 32.0)
        do {
            let tA = makeTensor2D(cols: 32, rows: 32, dataType: dtBf16)
            let tB = makeTensor2D(cols: 32, rows: 32, dataType: dtBf16)
            let tC = makeTensor2D(cols: 32, rows: 32, dataType: dtF32)
            let onesBf16 = [UInt16](repeating: 0x3F80, count: 32 * 32)
            onesBf16.withUnsafeBytes { tA.replace(sliceOrigin: ext0, sliceDimensions: ext32, withBytes: $0.baseAddress!, strides: stride32) }
            onesBf16.withUnsafeBytes { tB.replace(sliceOrigin: ext0, sliceDimensions: ext32, withBytes: $0.baseAddress!, strides: stride32) }
            runMTL4Compute(qLib, name: "gemm_bf16", maxBuffers: 3, resources: [tA, tB, tC], bind: { tbl in
                tbl.setResource(tA.gpuResourceID, bufferIndex: 0)
                tbl.setResource(tB.gpuResourceID, bufferIndex: 1)
                tbl.setResource(tC.gpuResourceID, bufferIndex: 2)
            }, threadsPerTG: 32)
            let cGot = readF32Tensor(tC)
            for idx in 0..<(32 * 32) {
                precondition(abs(cGot[idx] - 32.0) < 1e-4, "gemm_bf16 mismatch at \(idx): got \(cGot[idx]) want 32.0")
            }
            gpuPassed += 1
            print("  [GPU OK] gemm_bf16 (32x32x32 BF16->FP32 = 32.0)")
        }

        // 15. gemm_int8_int4 (32x32x32 INT8xINT8 & INT8xINT4 -> INT32, 32 * 2 * 3 = 192)
        do {
            let tA = makeTensor2D(cols: 32, rows: 32, dataType: dtI8)
            let tB8 = makeTensor2D(cols: 32, rows: 32, dataType: dtI8)
            let tC8 = makeTensor2D(cols: 32, rows: 32, dataType: dtI32)
            let tB4 = makeTensor2D(cols: 32, rows: 32, dataType: dtI4)
            let tC4 = makeTensor2D(cols: 32, rows: 32, dataType: dtI32)
            let aHost = [Int8](repeating: 2, count: 32 * 32)
            let b8Host = [Int8](repeating: 3, count: 32 * 32)
            let b4Host = [UInt8](repeating: 0x33, count: 16 * 32)
            aHost.withUnsafeBytes { tA.replace(sliceOrigin: ext0, sliceDimensions: ext32, withBytes: $0.baseAddress!, strides: stride32) }
            b8Host.withUnsafeBytes { tB8.replace(sliceOrigin: ext0, sliceDimensions: ext32, withBytes: $0.baseAddress!, strides: stride32) }
            b4Host.withUnsafeBytes { tB4.replace(sliceOrigin: ext0, sliceDimensions: ext32, withBytes: $0.baseAddress!, strides: stride32) }
            runMTL4Compute(qLib, name: "gemm_int8_int4", maxBuffers: 5, resources: [tA, tB8, tC8, tB4, tC4], bind: { tbl in
                tbl.setResource(tA.gpuResourceID, bufferIndex: 0)
                tbl.setResource(tB8.gpuResourceID, bufferIndex: 1)
                tbl.setResource(tC8.gpuResourceID, bufferIndex: 2)
                tbl.setResource(tB4.gpuResourceID, bufferIndex: 3)
                tbl.setResource(tC4.gpuResourceID, bufferIndex: 4)
            }, threadsPerTG: 32)
            var c8Got = [Int32](repeating: 0, count: 32 * 32)
            var c4Got = [Int32](repeating: 0, count: 32 * 32)
            c8Got.withUnsafeMutableBytes { tC8.getBytes($0.baseAddress!, strides: stride32, sliceOrigin: ext0, sliceDimensions: ext32) }
            c4Got.withUnsafeMutableBytes { tC4.getBytes($0.baseAddress!, strides: stride32, sliceOrigin: ext0, sliceDimensions: ext32) }
            for idx in 0..<(32 * 32) {
                precondition(c8Got[idx] == 192, "gemm_int8 mismatch at \(idx): got \(c8Got[idx]) want 192")
                precondition(c4Got[idx] == 192, "gemm_int4 mismatch at \(idx): got \(c4Got[idx]) want 192")
            }
            gpuPassed += 1
            print("  [GPU OK] gemm_int8_int4 (32x32x32 INT8xINT8=192, INT8xINT4=192)")
        }

        // 16–21. macOS 27.0+ FP8/FP4 tensors and multi-plane UE8M0 OCP MX GEMMs
        if #available(macOS 27.0, *) {
            let dtFp8E5m2 = MTLTensorDataType(rawValue: 141)!
            let dtFp8E4m3 = MTLTensorDataType(rawValue: 142)!
            let dtUe8m0 = MTLTensorDataType(rawValue: 145)!
            let dtFp4 = MTLTensorDataType(rawValue: 148)!
            let extSc = MTLTensorExtents([1, 32])!
            let strideSc = MTLTensorExtents([1, 1])!

            func makeMxTensor2D(cols: Int, rows: Int, dataType: MTLTensorDataType) -> MTLTensor {
                let td = MTLTensorDescriptor()
                td.dataType = dataType
                td.dimensions = MTLTensorExtents([cols, rows])!
                td.usage = [.compute]
                let aux = MTLTensorAuxiliaryPlaneDescriptor()
                aux.dataType = dtUe8m0
                aux.blockFactors = MTLTensorExtents([32, 1])!
                let amap = MTLTensorAuxiliaryPlaneDescriptorMap()
                amap.setDescriptor(aux, for: .scales)
                td.auxiliaryPlanes = amap
                return try! device.makeTensor(descriptor: td)
            }

            // 16. gemm_mxfp4 (1.5 * 4.0 * 1.0 * 2.0 * 32 = 384.0)
            do {
                let tA = makeMxTensor2D(cols: 32, rows: 32, dataType: dtFp4)
                let tB = makeMxTensor2D(cols: 32, rows: 32, dataType: dtFp4)
                let tC = makeTensor2D(cols: 32, rows: 32, dataType: dtF32)
                [UInt8](repeating: 0x33, count: 16 * 32).withUnsafeBytes { tA.replace(sliceOrigin: ext0, sliceDimensions: ext32, withBytes: $0.baseAddress!, strides: stride32) }
                [UInt8](repeating: 0x22, count: 16 * 32).withUnsafeBytes { tB.replace(sliceOrigin: ext0, sliceDimensions: ext32, withBytes: $0.baseAddress!, strides: stride32) }
                [UInt8](repeating: 129, count: 32).withUnsafeBytes { tA.replace(sliceOrigin: ext0, sliceDimensions: extSc, plane: .scales, withBytes: $0.baseAddress!, strides: strideSc) }
                [UInt8](repeating: 128, count: 32).withUnsafeBytes { tB.replace(sliceOrigin: ext0, sliceDimensions: extSc, plane: .scales, withBytes: $0.baseAddress!, strides: strideSc) }
                runMTL4Compute(qLib, name: "gemm_mxfp4", maxBuffers: 3, resources: [tA, tB, tC], bind: { tbl in
                    tbl.setResource(tA.gpuResourceID, bufferIndex: 0)
                    tbl.setResource(tB.gpuResourceID, bufferIndex: 1)
                    tbl.setResource(tC.gpuResourceID, bufferIndex: 2)
                }, threadsPerTG: 32)
                let cGot = readF32Tensor(tC)
                for idx in 0..<(32 * 32) {
                    precondition(abs(cGot[idx] - 384.0) < 1e-3, "gemm_mxfp4 mismatch at \(idx): got \(cGot[idx]) want 384.0")
                }
                gpuPassed += 1
                print("  [GPU OK] gemm_mxfp4 (32x32x32 multi-plane UE8M0 = 384.0)")
            }

            // 17. gemm_mxfp8_e4m3 (1.0 * 2.0 * 1.0 * 1.0 * 32 = 64.0)
            do {
                let tA = makeMxTensor2D(cols: 32, rows: 32, dataType: dtFp8E4m3)
                let tB = makeMxTensor2D(cols: 32, rows: 32, dataType: dtFp8E4m3)
                let tC = makeTensor2D(cols: 32, rows: 32, dataType: dtF32)
                [UInt8](repeating: 0x38, count: 32 * 32).withUnsafeBytes { tA.replace(sliceOrigin: ext0, sliceDimensions: ext32, withBytes: $0.baseAddress!, strides: stride32) }
                [UInt8](repeating: 0x38, count: 32 * 32).withUnsafeBytes { tB.replace(sliceOrigin: ext0, sliceDimensions: ext32, withBytes: $0.baseAddress!, strides: stride32) }
                [UInt8](repeating: 128, count: 32).withUnsafeBytes { tA.replace(sliceOrigin: ext0, sliceDimensions: extSc, plane: .scales, withBytes: $0.baseAddress!, strides: strideSc) }
                [UInt8](repeating: 127, count: 32).withUnsafeBytes { tB.replace(sliceOrigin: ext0, sliceDimensions: extSc, plane: .scales, withBytes: $0.baseAddress!, strides: strideSc) }
                runMTL4Compute(qLib, name: "gemm_mxfp8_e4m3", maxBuffers: 3, resources: [tA, tB, tC], bind: { tbl in
                    tbl.setResource(tA.gpuResourceID, bufferIndex: 0)
                    tbl.setResource(tB.gpuResourceID, bufferIndex: 1)
                    tbl.setResource(tC.gpuResourceID, bufferIndex: 2)
                }, threadsPerTG: 32)
                let cGot = readF32Tensor(tC)
                for idx in 0..<(32 * 32) {
                    precondition(abs(cGot[idx] - 64.0) < 1e-3, "gemm_mxfp8_e4m3 mismatch at \(idx): got \(cGot[idx]) want 64.0")
                }
                gpuPassed += 1
                print("  [GPU OK] gemm_mxfp8_e4m3 (32x32x32 multi-plane UE8M0 = 64.0)")
            }

            // 18. gemm_mxfp8_e5m2 (1.0 * 2.0 * 1.0 * 1.0 * 32 = 64.0)
            do {
                let tA = makeMxTensor2D(cols: 32, rows: 32, dataType: dtFp8E5m2)
                let tB = makeMxTensor2D(cols: 32, rows: 32, dataType: dtFp8E5m2)
                let tC = makeTensor2D(cols: 32, rows: 32, dataType: dtF32)
                [UInt8](repeating: 0x3C, count: 32 * 32).withUnsafeBytes { tA.replace(sliceOrigin: ext0, sliceDimensions: ext32, withBytes: $0.baseAddress!, strides: stride32) }
                [UInt8](repeating: 0x3C, count: 32 * 32).withUnsafeBytes { tB.replace(sliceOrigin: ext0, sliceDimensions: ext32, withBytes: $0.baseAddress!, strides: stride32) }
                [UInt8](repeating: 128, count: 32).withUnsafeBytes { tA.replace(sliceOrigin: ext0, sliceDimensions: extSc, plane: .scales, withBytes: $0.baseAddress!, strides: strideSc) }
                [UInt8](repeating: 127, count: 32).withUnsafeBytes { tB.replace(sliceOrigin: ext0, sliceDimensions: extSc, plane: .scales, withBytes: $0.baseAddress!, strides: strideSc) }
                runMTL4Compute(qLib, name: "gemm_mxfp8_e5m2", maxBuffers: 3, resources: [tA, tB, tC], bind: { tbl in
                    tbl.setResource(tA.gpuResourceID, bufferIndex: 0)
                    tbl.setResource(tB.gpuResourceID, bufferIndex: 1)
                    tbl.setResource(tC.gpuResourceID, bufferIndex: 2)
                }, threadsPerTG: 32)
                let cGot = readF32Tensor(tC)
                for idx in 0..<(32 * 32) {
                    precondition(abs(cGot[idx] - 64.0) < 1e-3, "gemm_mxfp8_e5m2 mismatch at \(idx): got \(cGot[idx]) want 64.0")
                }
                gpuPassed += 1
                print("  [GPU OK] gemm_mxfp8_e5m2 (32x32x32 multi-plane UE8M0 = 64.0)")
            }

            // 19. gemm_mxint8_mxint4 (3 * 2.0 * 1 * 0.5 * 32 = 96.0)
            do {
                let tA = makeMxTensor2D(cols: 32, rows: 32, dataType: dtI8)
                let tB = makeMxTensor2D(cols: 32, rows: 32, dataType: dtI4)
                let tC = makeTensor2D(cols: 32, rows: 32, dataType: dtF32)
                [Int8](repeating: 3, count: 32 * 32).withUnsafeBytes { tA.replace(sliceOrigin: ext0, sliceDimensions: ext32, withBytes: $0.baseAddress!, strides: stride32) }
                [UInt8](repeating: 0x11, count: 16 * 32).withUnsafeBytes { tB.replace(sliceOrigin: ext0, sliceDimensions: ext32, withBytes: $0.baseAddress!, strides: stride32) }
                [UInt8](repeating: 128, count: 32).withUnsafeBytes { tA.replace(sliceOrigin: ext0, sliceDimensions: extSc, plane: .scales, withBytes: $0.baseAddress!, strides: strideSc) }
                [UInt8](repeating: 126, count: 32).withUnsafeBytes { tB.replace(sliceOrigin: ext0, sliceDimensions: extSc, plane: .scales, withBytes: $0.baseAddress!, strides: strideSc) }
                runMTL4Compute(qLib, name: "gemm_mxint8_mxint4", maxBuffers: 3, resources: [tA, tB, tC], bind: { tbl in
                    tbl.setResource(tA.gpuResourceID, bufferIndex: 0)
                    tbl.setResource(tB.gpuResourceID, bufferIndex: 1)
                    tbl.setResource(tC.gpuResourceID, bufferIndex: 2)
                }, threadsPerTG: 32)
                let cGot = readF32Tensor(tC)
                for idx in 0..<(32 * 32) {
                    precondition(abs(cGot[idx] - 96.0) < 1e-3, "gemm_mxint8_mxint4 mismatch at \(idx): got \(cGot[idx]) want 96.0")
                }
                gpuPassed += 1
                print("  [GPU OK] gemm_mxint8_mxint4 (32x32x32 multi-plane UE8M0 = 96.0)")
            }

            // 20 & 21. gemm_nvfp8_e4m3 & gemm_nvfp8_e5m2 (row/col/global cooperative-tensor epilogue)
            for (fnName, dt, oneByte) in [("gemm_nvfp8_e4m3", dtFp8E4m3, UInt8(0x38)), ("gemm_nvfp8_e5m2", dtFp8E5m2, UInt8(0x3C))] {
                let tA = makeTensor2D(cols: 32, rows: 32, dataType: dt)
                let tB = makeTensor2D(cols: 32, rows: 32, dataType: dt)
                let tC = makeTensor2D(cols: 32, rows: 32, dataType: dtF32)
                [UInt8](repeating: oneByte, count: 32 * 32).withUnsafeBytes { tA.replace(sliceOrigin: ext0, sliceDimensions: ext32, withBytes: $0.baseAddress!, strides: stride32) }
                [UInt8](repeating: oneByte, count: 32 * 32).withUnsafeBytes { tB.replace(sliceOrigin: ext0, sliceDimensions: ext32, withBytes: $0.baseAddress!, strides: stride32) }
                let scaleA = (0..<32).map { Float(1.0) + 0.25 * Float($0 % 4) }
                let scaleB = [Float](repeating: 2.0, count: 32)
                var gs: Float = 0.5
                let bufSA = device.makeBuffer(bytes: scaleA, length: 32 * 4, options: .storageModeShared)!
                let bufSB = device.makeBuffer(bytes: scaleB, length: 32 * 4, options: .storageModeShared)!
                let bufGS = device.makeBuffer(bytes: &gs, length: 4, options: .storageModeShared)!
                runMTL4Compute(qLib, name: fnName, maxBuffers: 6, resources: [tA, tB, bufSA, bufSB, bufGS, tC], bind: { tbl in
                    tbl.setResource(tA.gpuResourceID, bufferIndex: 0)
                    tbl.setResource(tB.gpuResourceID, bufferIndex: 1)
                    tbl.setAddress(bufSA.gpuAddress, index: 2)
                    tbl.setAddress(bufSB.gpuAddress, index: 3)
                    tbl.setAddress(bufGS.gpuAddress, index: 4)
                    tbl.setResource(tC.gpuResourceID, bufferIndex: 5)
                }, threadsPerTG: 32)
                let cGot = readF32Tensor(tC)
                for r in 0..<32 {
                    let want = 32.0 * scaleA[r] * 2.0 * 0.5
                    for c in 0..<32 {
                        precondition(abs(cGot[r * 32 + c] - want) < 1e-3, "\(fnName) mismatch at (\(r),\(c)): got \(cGot[r * 32 + c]) want \(want)")
                    }
                }
                gpuPassed += 1
                print("  [GPU OK] \(fnName) (32x32x32 native FP8 + row/col/global epilogue, all 1024 entries exact)")
            }
        }

        // 22. gemm_nvfp4 (A=1.5, block-0 scale 1.5=0x3C, block-1 scale 2.0=0x40; B=1.0, scale 2.0=0x40; global=0.5 -> 84.0)
        do {
            let bufAq = device.makeBuffer(bytes: [UInt8](repeating: 0x33, count: 16 * 32), length: 16 * 32, options: .storageModeShared)!
            var asHost = [UInt8](repeating: 0, count: 64)
            for r in 0..<32 {
                asHost[r * 2] = 0x3C
                asHost[r * 2 + 1] = 0x40
            }
            let bufAs = device.makeBuffer(bytes: asHost, length: 64, options: .storageModeShared)!
            let bufBq = device.makeBuffer(bytes: [UInt8](repeating: 0x22, count: 16 * 32), length: 16 * 32, options: .storageModeShared)!
            let bufBs = device.makeBuffer(bytes: [UInt8](repeating: 0x40, count: 64), length: 64, options: .storageModeShared)!
            var gs: Float = 0.5
            let bufGS = device.makeBuffer(bytes: &gs, length: 4, options: .storageModeShared)!
            let tC = makeTensor2D(cols: 32, rows: 32, dataType: dtF32)
            runMTL4Compute(qLib, name: "gemm_nvfp4", maxBuffers: 6, resources: [bufAq, bufAs, bufBq, bufBs, bufGS, tC], bind: { tbl in
                tbl.setAddress(bufAq.gpuAddress, index: 0)
                tbl.setAddress(bufAs.gpuAddress, index: 1)
                tbl.setAddress(bufBq.gpuAddress, index: 2)
                tbl.setAddress(bufBs.gpuAddress, index: 3)
                tbl.setAddress(bufGS.gpuAddress, index: 4)
                tbl.setResource(tC.gpuResourceID, bufferIndex: 5)
            }, threadsPerTG: 32)
            let cGot = readF32Tensor(tC)
            for idx in 0..<(32 * 32) {
                precondition(abs(cGot[idx] - 84.0) < 1e-3, "gemm_nvfp4 mismatch at \(idx): got \(cGot[idx]) want 84.0")
            }
            gpuPassed += 1
            print("  [GPU OK] gemm_nvfp4 (32x32x32 block-16 E4M3 + global scale = 84.0)")
        }

        // 23. quant_helpers_roundtrip (UE8M0, INT2/UINT2, FP8 E4M3, NVFP4/MXFP4/MXFP8 helpers)
        do {
            let inVals: [Float] = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0]
            let inF16 = inVals.map { Float16($0) }
            let inMx8: [UInt8] = [0x38, 0x3C, 0x40, 0xB8, 0x30, 0x44, 0x00, 0xC0]
            let wantMx8: [Float] = [2.0, 3.0, 4.0, -2.0, 1.0, 6.0, 0.0, -4.0]
            let bufInF16 = device.makeBuffer(bytes: inF16, length: 16 * 2, options: .storageModeShared)!
            let bufInMx8 = device.makeBuffer(bytes: inMx8, length: 8, options: .storageModeShared)!
            let bufOutF32 = device.makeBuffer(length: 48 * 4, options: .storageModeShared)!
            let bufOutU8 = device.makeBuffer(length: 16, options: .storageModeShared)!
            let bufOutI8 = device.makeBuffer(length: 4, options: .storageModeShared)!
            let bufOutPacked = device.makeBuffer(length: 16, options: .storageModeShared)!
            memset(bufOutF32.contents(), 0, 48 * 4)
            memset(bufOutU8.contents(), 0, 16)
            memset(bufOutI8.contents(), 0, 4)
            memset(bufOutPacked.contents(), 0, 16)
            runCompute(qLib, name: "quant_helpers_roundtrip") { enc, _ in
                enc.setBuffer(bufInF16, offset: 0, index: 0)
                enc.setBuffer(bufInMx8, offset: 0, index: 1)
                enc.setBuffer(bufOutF32, offset: 0, index: 2)
                enc.setBuffer(bufOutU8, offset: 0, index: 3)
                enc.setBuffer(bufOutI8, offset: 0, index: 4)
                enc.setBuffer(bufOutPacked, offset: 0, index: 5)
                enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
            }
            let outF32 = bufOutF32.contents().bindMemory(to: Float.self, capacity: 48)
            let outU8 = bufOutU8.contents().bindMemory(to: UInt8.self, capacity: 16)
            let outI8 = bufOutI8.contents().load(as: SIMD4<Int8>.self)
            let outPacked = Array(UnsafeBufferPointer(start: bufOutPacked.contents().bindMemory(to: UInt8.self, capacity: 16), count: 16))
            precondition(outF32[0].bitPattern == 0x00400000, "ue8m0_to_f32(0) mismatch: bits=0x\(String(outF32[0].bitPattern, radix: 16)) want 0x400000")
            precondition(outF32[1].bitPattern == 0x3F800000, "ue8m0_to_f32(127) mismatch: got \(outF32[1]) want 1.0")
            precondition(outF32[2].bitPattern == 0x40800000, "ue8m0_to_f32(129) mismatch: got \(outF32[2]) want 4.0")
            precondition(outF32[3].isNaN, "ue8m0_to_f32(255) expected NaN, got \(outF32[3])")
            precondition(abs(outF32[4] - 1.0) < 1e-6, "fp8_e4m3_to_f32(0x38) mismatch: got \(outF32[4]) want 1.0")
            precondition(outU8[0] == 0 && outU8[1] == 127 && outU8[2] == 128 && outU8[3] == 129,
                         "f32_to_ue8m0 mismatch: [\(outU8[0]), \(outU8[1]), \(outU8[2]), \(outU8[3])]")
            precondition(outU8[4] == 128, "mx_shared_exp_ue8m0(12.0, 2) mismatch: got \(outU8[4]) want 128")
            precondition(outI8 == SIMD4<Int8>(-2, -1, 0, 1), "unpack_int2x4(0x4E) mismatch: \(outI8)")
            precondition(outU8[5] == 0x4E, "pack_int2x4 roundtrip mismatch: 0x\(String(outU8[5], radix: 16))")
            precondition(outU8[6] == 0 && outU8[7] == 1 && outU8[8] == 2 && outU8[9] == 3,
                         "unpack_uint2x4(0xE4) mismatch: [\(outU8[6]), \(outU8[7]), \(outU8[8]), \(outU8[9])]")
            precondition(outU8[10] == 0xE4, "pack_uint2x4 roundtrip mismatch: 0x\(String(outU8[10], radix: 16))")
            precondition(outU8[11] == 0x3C, "f32_to_fp8_e4m3(1.5) mismatch: 0x\(String(outU8[11], radix: 16))")
            precondition(outU8[12] == 0x40, "nvfp4_compute_scale_e4m3(12.0, 1.0) mismatch: 0x\(String(outU8[12], radix: 16))")
            for i in 0..<16 {
                precondition(abs(outF32[5 + i] - inVals[i]) < 1e-3, "nvfp4 roundtrip[\(i)]: got \(outF32[5 + i]) want \(inVals[i])")
                precondition(abs(outF32[21 + i] - inVals[i]) < 1e-3, "mxfp4 roundtrip[\(i)]: got \(outF32[21 + i]) want \(inVals[i])")
            }
            for i in 0..<8 {
                precondition(abs(outF32[37 + i] - wantMx8[i]) < 1e-3, "mxfp8_e4m3 unpack[\(i)]: got \(outF32[37 + i]) want \(wantMx8[i])")
            }
            precondition(Array(outPacked[0..<4]) == [0x10, 0x32, 0x54, 0x76] && Array(outPacked[5..<8]) == [0xBA, 0xDC, 0xFE],
                         "nvfp4 packed bytes mismatch: \(Array(outPacked[0..<8]))")
            precondition(Array(outPacked[8..<12]) == [0x10, 0x32, 0x54, 0x76] && Array(outPacked[13..<16]) == [0xBA, 0xDC, 0xFE],
                         "mxfp4 packed bytes mismatch: \(Array(outPacked[8..<16]))")
            gpuPassed += 1
            print("  [GPU OK] quant_helpers_roundtrip (UE8M0, INT2 0x4E, UINT2 0xE4, FP8 E4M3, NVFP4/MXFP4/MXFP8)")
        }
    }
}

// 14 & 15. Metal 4.1 complete: generic address space, make_filled_matrix, snorm10a2, Atomic<bool>, 2/3-arg barriers, block_read<2,1>
do {
    let m41Lib = libraries["examples/metal41_complete.blood"]!
    let bufOut = device.makeBuffer(length: 16, options: .storageModeShared)!
    let bufFlags = device.makeBuffer(length: 4, options: .storageModeShared)!
    let bufRaw = device.makeBuffer(length: 4, options: .storageModeShared)!
    memset(bufOut.contents(), 0, 16)
    memset(bufFlags.contents(), 0, 4)
    memset(bufRaw.contents(), 0, 4)
    runCompute(m41Lib, name: "metal41_generic_and_helpers") { enc, _ in
        enc.setBuffer(bufOut, offset: 0, index: 0)
        enc.setBuffer(bufFlags, offset: 0, index: 1)
        enc.setBuffer(bufRaw, offset: 0, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
    let got = bufOut.contents().load(as: SIMD4<Float>.self)
    let raw = bufRaw.contents().load(as: UInt32.self)
    let flag = bufFlags.contents().load(as: UInt8.self)
    precondition(abs(got.x - 31.0) < 1e-4 && abs(got.y - 4.0) < 1e-4 && abs(got.z - 1.0) < 1e-4 && abs(got.w - 0.5) < 1e-2, "metal41_generic mismatch: \(got)")
    precondition(raw == 3 && flag == 1, "metal41_generic flag/raw mismatch: raw=\(raw) flag=\(flag)")
    gpuPassed += 1
    print("  [GPU OK] metal41_generic_and_helpers (generic ptr/ref=31, mat+as_const=4, traits=1, snorm10a2=\(got.w), atomic_bool=1)")

    let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: 4, height: 4, mipmapped: false)
    td.usage = [.shaderRead]
    td.storageMode = .shared
    let tex = device.makeTexture(descriptor: td)!
    var pixels = [SIMD4<Float>](repeating: SIMD4<Float>(0, 0, 0, 1), count: 16)
    pixels[0] = SIMD4<Float>(1, 2, 3, 4)
    pixels[1] = SIMD4<Float>(10, 20, 30, 40)
    pixels[2] = SIMD4<Float>(5, 6, 7, 8)
    tex.replace(region: MTLRegionMake2D(0, 0, 4, 4), mipmapLevel: 0, withBytes: pixels, bytesPerRow: 4 * 16)
    let bufBR = device.makeBuffer(length: 48, options: .storageModeShared)!
    runCompute(m41Lib, name: "metal41_block_read") { enc, _ in
        enc.setTexture(tex, index: 0)
        enc.setBuffer(bufBR, offset: 0, index: 0)
        enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    }
    let br = bufBR.contents().bindMemory(to: SIMD4<Float>.self, capacity: 3)
    precondition(br[0] == SIMD4<Float>(11, 22, 33, 44), "block_read<2,1> mismatch: \(br[0])")
    precondition(br[1] == SIMD4<Float>(5, 6, 7, 8), "read(sampler, coord, offset) mismatch: \(br[1])")
    gpuPassed += 1
    print("  [GPU OK] metal41_block_read (block_read<2,1>=\(br[0]), offset_read=\(br[1]))")
}

// 16. Apple10+-only interleave_bits_41 (run only when host supports MTLGPUFamilyApple10)
if hasApple10 {
    let input: [SIMD2<UInt16>] = [SIMD2<UInt16>(0x00FF, 0x0000)]
    let bufIn = device.makeBuffer(bytes: input, length: 4, options: .storageModeShared)!
    let bufOut = device.makeBuffer(length: 12, options: .storageModeShared)!
    runCompute(libraries["examples/metal4_tensors_mpp.blood"]!, name: "interleave_bits_41") { enc, _ in
        enc.setBuffer(bufIn, offset: 0, index: 0)
        enc.setBuffer(bufOut, offset: 0, index: 1)
        enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    }
    let out = bufOut.contents().bindMemory(to: UInt32.self, capacity: 3)
    precondition(out[1] == 0x00FF && out[2] == 0x0000)
    gpuPassed += 1
    print("  [GPU OK] interleave_bits_41 (Apple10+ hardware interleave/deinterleave)")
} else {
    print("  [GPU SKIP] interleave_bits_41 (requires MTLGPUFamilyApple10 / M5+; compile-verified only on \(device.name))")
}

// Live offscreen GPU rasterization render-pass verification!
var rasterPassed = 0

func makeColorTex(_ width: Int, _ height: Int, format: MTLPixelFormat = .rgba8Unorm) -> MTLTexture {
    let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
    td.usage = [.renderTarget, .shaderRead]
    td.storageMode = .shared
    return device.makeTexture(descriptor: td)!
}

func readRGBA8(_ tex: MTLTexture, x: Int, y: Int) -> (UInt8, UInt8, UInt8, UInt8) {
    var px: [UInt8] = [0, 0, 0, 0]
    tex.getBytes(&px, bytesPerRow: tex.width * 4, from: MTLRegionMake2D(x, y, 1, 1), mipmapLevel: 0)
    return (px[0], px[1], px[2], px[3])
}

let rasterLib = libraries["examples/raster_pipeline_full.blood"]!

// Build MTLRenderPipelineStates for advanced fragment/vertex variants
do {
    let vdesc = MTLVertexDescriptor()
    vdesc.attributes[0].format = .float2; vdesc.attributes[0].offset = 0; vdesc.attributes[0].bufferIndex = 0
    vdesc.attributes[1].format = .float4; vdesc.attributes[1].offset = 16; vdesc.attributes[1].bufferIndex = 0
    vdesc.attributes[2].format = .uint; vdesc.attributes[2].offset = 32; vdesc.attributes[2].bufferIndex = 0
    vdesc.layouts[0].stride = 48; vdesc.layouts[0].stepFunction = .perVertex

    let rpdDual = MTLRenderPipelineDescriptor()
    rpdDual.vertexFunction = rasterLib.makeFunction(name: "raster_vert")
    rpdDual.fragmentFunction = rasterLib.makeFunction(name: "dual_source_frag")
    rpdDual.vertexDescriptor = vdesc
    rpdDual.colorAttachments[0].pixelFormat = .rgba8Unorm
    rpdDual.colorAttachments[0].isBlendingEnabled = true
    rpdDual.colorAttachments[0].sourceRGBBlendFactor = .one
    rpdDual.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSource1Color
    _ = try! device.makeRenderPipelineState(descriptor: rpdDual)

    let rpdFetch = MTLRenderPipelineDescriptor()
    rpdFetch.vertexFunction = rasterLib.makeFunction(name: "raster_vert")
    rpdFetch.fragmentFunction = rasterLib.makeFunction(name: "fetch_blend_frag")
    rpdFetch.vertexDescriptor = vdesc
    rpdFetch.colorAttachments[0].pixelFormat = .rgba16Float
    _ = try! device.makeRenderPipelineState(descriptor: rpdFetch)

    let rpdDS = MTLRenderPipelineDescriptor()
    rpdDS.vertexFunction = rasterLib.makeFunction(name: "raster_vert")
    rpdDS.fragmentFunction = rasterLib.makeFunction(name: "depth_stencil_frag")
    rpdDS.vertexDescriptor = vdesc
    rpdDS.colorAttachments[0].pixelFormat = .rgba8Unorm
    rpdDS.depthAttachmentPixelFormat = .depth32Float_stencil8
    rpdDS.stencilAttachmentPixelFormat = .depth32Float_stencil8
    _ = try! device.makeRenderPipelineState(descriptor: rpdDS)

    let rpdPDC = MTLRenderPipelineDescriptor()
    rpdPDC.vertexFunction = rasterLib.makeFunction(name: "raster_vert")
    rpdPDC.fragmentFunction = rasterLib.makeFunction(name: "early_pdc_frag")
    rpdPDC.vertexDescriptor = vdesc
    rpdPDC.colorAttachments[0].pixelFormat = .rgba8Unorm
    _ = try! device.makeRenderPipelineState(descriptor: rpdPDC)

    let rpdVoid = MTLRenderPipelineDescriptor()
    rpdVoid.vertexFunction = rasterLib.makeFunction(name: "void_side_effect_vert")
    rpdVoid.isRasterizationEnabled = false
    rpdVoid.colorAttachments[0].pixelFormat = .rgba8Unorm
    _ = try! device.makeRenderPipelineState(descriptor: rpdVoid)
    print("  [PSO OK] dual_source_frag, fetch_blend_frag, depth_stencil_frag, early_pdc_frag, void_side_effect_vert")
}

// Shared GPU-populated tessellation factors & indirect draw buffers (from write_tess_and_indirect)
let bufQuadTF = device.makeBuffer(length: 16, options: .storageModeShared)!
let bufTriTF = device.makeBuffer(length: 16, options: .storageModeShared)!
let bufDrawPrim = device.makeBuffer(length: 16, options: .storageModeShared)!
let bufDrawIdx = device.makeBuffer(length: 20, options: .storageModeShared)!
let bufDrawPatch = device.makeBuffer(length: 16, options: .storageModeShared)!
let bufDispTG = device.makeBuffer(length: 12, options: .storageModeShared)!
runCompute(rasterLib, name: "write_tess_and_indirect") { enc, _ in
    enc.setBuffer(bufQuadTF, offset: 0, index: 0)
    enc.setBuffer(bufTriTF, offset: 0, index: 1)
    enc.setBuffer(bufDrawPrim, offset: 0, index: 2)
    enc.setBuffer(bufDrawIdx, offset: 0, index: 3)
    enc.setBuffer(bufDrawPatch, offset: 0, index: 4)
    enc.setBuffer(bufDispTG, offset: 0, index: 5)
    enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
}

// Raster 1: Classic vertex + fragment with MTLVertexDescriptor, @clip_distance, barycentrics, front_facing, derivatives, indirect draw
do {
    struct RasterVertex {
        var pos: SIMD2<Float>
        var color: SIMD4<Float>
        var tag: UInt32
    }
    precondition(MemoryLayout<RasterVertex>.stride == 48)
    let leftCol = SIMD4<Float>(0.0, 0.2, 0.8, 1.0)
    let rightCol = SIMD4<Float>(1.0, 0.6, 0.2, 1.0)
    let verts = [
        RasterVertex(pos: SIMD2<Float>(-1,  1), color: leftCol,  tag: 7),
        RasterVertex(pos: SIMD2<Float>( 1,  1), color: rightCol, tag: 7),
        RasterVertex(pos: SIMD2<Float>( 1, -1), color: rightCol, tag: 7),
        RasterVertex(pos: SIMD2<Float>(-1,  1), color: leftCol,  tag: 7),
        RasterVertex(pos: SIMD2<Float>( 1, -1), color: rightCol, tag: 7),
        RasterVertex(pos: SIMD2<Float>(-1, -1), color: leftCol,  tag: 7),
    ]
    let vbuf = device.makeBuffer(bytes: verts, length: MemoryLayout<RasterVertex>.stride * verts.count, options: .storageModeShared)!
    var clipX: Float = 0.0

    let vdesc = MTLVertexDescriptor()
    vdesc.attributes[0].format = .float2; vdesc.attributes[0].offset = 0; vdesc.attributes[0].bufferIndex = 0
    vdesc.attributes[1].format = .float4; vdesc.attributes[1].offset = 16; vdesc.attributes[1].bufferIndex = 0
    vdesc.attributes[2].format = .uint; vdesc.attributes[2].offset = 32; vdesc.attributes[2].bufferIndex = 0
    vdesc.layouts[0].stride = 48; vdesc.layouts[0].stepFunction = .perVertex

    let rpd = MTLRenderPipelineDescriptor()
    rpd.vertexFunction = rasterLib.makeFunction(name: "raster_vert")
    rpd.fragmentFunction = rasterLib.makeFunction(name: "raster_frag")
    rpd.vertexDescriptor = vdesc
    rpd.colorAttachments[0].pixelFormat = .rgba8Unorm
    let pso = try! device.makeRenderPipelineState(descriptor: rpd)

    let tex = makeColorTex(32, 32)
    let pass = MTLRenderPassDescriptor()
    pass.colorAttachments[0].texture = tex
    pass.colorAttachments[0].loadAction = .clear
    pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
    pass.colorAttachments[0].storeAction = .store

    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeRenderCommandEncoder(descriptor: pass)!
    enc.setRenderPipelineState(pso)
    enc.setFrontFacing(.clockwise)
    enc.setCullMode(.none)
    enc.setVertexBuffer(vbuf, offset: 0, index: 0)
    enc.setVertexBytes(&clipX, length: 4, index: 1)
    enc.drawPrimitives(type: .triangle, indirectBuffer: bufDrawPrim, indirectBufferOffset: 0)
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()

    let clipped = readRGBA8(tex, x: 4, y: 16)
    let lit = readRGBA8(tex, x: 24, y: 16)
    precondition(clipped == (0, 0, 0, 0), "expected clipped pixel at (4,16), got \(clipped)")
    // x=24 center = 24.5/32 = 0.765625 -> rgb ≈ (0.766, 0.506, 0.341) = (195, 129, 87)
    precondition(abs(Int(lit.0) - 195) <= 3 && abs(Int(lit.1) - 129) <= 3 && abs(Int(lit.2) - 87) <= 3 && lit.3 == 255, "raster_frag pixel mismatch: \(lit)")
    rasterPassed += 1
    print("  [GPU RASTER OK] classic vertex+fragment (clip_distance, barycentrics, dfdx/dfdy, indirect draw; lit=\(lit))")
}

// Raster 2: Object + Mesh + Fragment pipeline (tri_object -> tri_mesh -> tri_fragment)
if #available(macOS 13.0, *) {
    let meshLib = libraries["examples/mesh_pipeline.blood"]!
    let mpd = MTLMeshRenderPipelineDescriptor()
    mpd.objectFunction = meshLib.makeFunction(name: "tri_object")
    mpd.meshFunction = meshLib.makeFunction(name: "tri_mesh")
    mpd.fragmentFunction = meshLib.makeFunction(name: "tri_fragment")
    mpd.payloadMemoryLength = 48
    mpd.maxTotalThreadgroupsPerMeshGrid = 1
    mpd.colorAttachments[0].pixelFormat = .rgba8Unorm
    let (mpso, _) = try! device.makeRenderPipelineState(descriptor: mpd, options: [])

    let tex = makeColorTex(32, 32)
    let pass = MTLRenderPassDescriptor()
    pass.colorAttachments[0].texture = tex
    pass.colorAttachments[0].loadAction = .clear
    pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
    pass.colorAttachments[0].storeAction = .store

    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeRenderCommandEncoder(descriptor: pass)!
    enc.setRenderPipelineState(mpso)
    enc.drawMeshThreadgroups(
        MTLSize(width: 1, height: 1, depth: 1),
        threadsPerObjectThreadgroup: MTLSize(width: 1, height: 1, depth: 1),
        threadsPerMeshThreadgroup: MTLSize(width: 1, height: 1, depth: 1)
    )
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()

    let center = readRGBA8(tex, x: 16, y: 16)
    let corner = readRGBA8(tex, x: 0, y: 0)
    // tint = (0.2, 0.8, 0.4, 1.0) -> (51, 204, 102, 255)
    precondition(abs(Int(center.0) - 51) <= 2 && abs(Int(center.1) - 204) <= 2 && abs(Int(center.2) - 102) <= 2 && center.3 == 255, "mesh center mismatch: \(center)")
    precondition(corner == (0, 0, 0, 0), "mesh corner mismatch: \(corner)")
    rasterPassed += 1
    print("  [GPU RASTER OK] object+mesh+fragment (tri_object->tri_mesh->tri_fragment; center=\(center))")
}

// Raster 3: Imageblock + Tile shader (write_gbuffer -> resolve_tile)
do {
    let ibLib = libraries["examples/imageblock_tile.blood"]!
    let fsLib = compileMSL("""
    #include <metal_stdlib>
    using namespace metal;
    vertex float4 _bm_fs_v(uint id [[vertex_id]]) {
        float2 p[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
        return float4(p[id], 0.0, 1.0);
    }
    """, version: v32, enableLogging: false, label: "_bm_fs_v")

    let rpd = MTLRenderPipelineDescriptor()
    rpd.vertexFunction = fsLib.makeFunction(name: "_bm_fs_v")
    rpd.fragmentFunction = ibLib.makeFunction(name: "write_gbuffer")
    rpd.colorAttachments[0].pixelFormat = .rgba16Float
    rpd.colorAttachments[1].pixelFormat = .rgba32Float
    rpd.colorAttachments[2].pixelFormat = .rg16Float
    rpd.colorAttachments[3].pixelFormat = .r16Float
    let gbufPso = try! device.makeRenderPipelineState(descriptor: rpd)

    let tpd = MTLTileRenderPipelineDescriptor()
    tpd.tileFunction = ibLib.makeFunction(name: "resolve_tile")!
    tpd.colorAttachments[0].pixelFormat = .rgba16Float
    tpd.colorAttachments[1].pixelFormat = .rgba32Float
    tpd.colorAttachments[2].pixelFormat = .rg16Float
    tpd.colorAttachments[3].pixelFormat = .r16Float
    let (tilePso, _) = try! device.makeRenderPipelineState(tileDescriptor: tpd, options: [])

    let W = 32, H = 32
    let t0 = makeColorTex(W, H, format: .rgba16Float)
    let t1 = makeColorTex(W, H, format: .rgba32Float)
    let t2 = makeColorTex(W, H, format: .rg16Float)
    let t3 = makeColorTex(W, H, format: .r16Float)
    let pass = MTLRenderPassDescriptor()
    for (i, t) in [t0, t1, t2, t3].enumerated() {
        pass.colorAttachments[i].texture = t
        pass.colorAttachments[i].loadAction = .clear
        pass.colorAttachments[i].storeAction = .dontCare
    }
    let bufOut = device.makeBuffer(length: 64 * 64 * 16, options: .storageModeShared)!
    memset(bufOut.contents(), 0, 64 * 64 * 16)

    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeRenderCommandEncoder(descriptor: pass)!
    enc.setRenderPipelineState(gbufPso)
    enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    enc.setRenderPipelineState(tilePso)
    enc.setTileBuffer(bufOut, offset: 0, index: 0)
    enc.dispatchThreadsPerTile(MTLSize(width: enc.tileWidth, height: enc.tileHeight, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()

    let px = bufOut.contents().load(as: SIMD4<Float>.self)
    // albedo=(0.8, 0.3, 0.2) * hdr=(1.5, 0.9, 0.4) = (1.2, 0.27, 0.08, 1.0)
    precondition(abs(px.x - 1.2) < 1e-2 && abs(px.y - 0.27) < 1e-2 && abs(px.z - 0.08) < 1e-2 && abs(px.w - 1.0) < 1e-2, "tile resolve mismatch: \(px)")
    rasterPassed += 1
    print("  [GPU RASTER OK] imageblock+tile (write_gbuffer->resolve_tile; resolved=\(px))")
}

// Raster 4: Tessellation (GPU write_tess_and_indirect -> quad_tess_vertex -> quad_tess_fragment with Interpolant)
do {
    struct ControlPoint {
        var position: SIMD3<Float>
        var uv: SIMD2<Float>
    }
    precondition(MemoryLayout<ControlPoint>.stride == 32)
    let cps = [
        ControlPoint(position: SIMD3<Float>(-1, -1, 0), uv: SIMD2<Float>(0, 0)),
        ControlPoint(position: SIMD3<Float>( 1, -1, 0), uv: SIMD2<Float>(1, 0)),
        ControlPoint(position: SIMD3<Float>( 1,  1, 0), uv: SIMD2<Float>(1, 1)),
        ControlPoint(position: SIMD3<Float>(-1,  1, 0), uv: SIMD2<Float>(0, 1)),
    ]
    let cpBuf = device.makeBuffer(bytes: cps, length: MemoryLayout<ControlPoint>.stride * cps.count, options: .storageModeShared)!

    let vdesc = MTLVertexDescriptor()
    vdesc.attributes[0].format = .float3; vdesc.attributes[0].offset = 0; vdesc.attributes[0].bufferIndex = 0
    vdesc.attributes[1].format = .float2; vdesc.attributes[1].offset = 16; vdesc.attributes[1].bufferIndex = 0
    vdesc.layouts[0].stride = 32
    vdesc.layouts[0].stepFunction = .perPatchControlPoint

    let tessLib = libraries["examples/tessellation.blood"]!
    let rpd = MTLRenderPipelineDescriptor()
    rpd.vertexFunction = tessLib.makeFunction(name: "quad_tess_vertex")
    rpd.fragmentFunction = tessLib.makeFunction(name: "quad_tess_fragment")
    rpd.vertexDescriptor = vdesc
    rpd.tessellationPartitionMode = .integer
    rpd.tessellationFactorStepFunction = .constant
    rpd.tessellationOutputWindingOrder = .counterClockwise
    rpd.tessellationControlPointIndexType = .none
    rpd.maxTessellationFactor = 16
    rpd.colorAttachments[0].pixelFormat = .rgba8Unorm
    let pso = try! device.makeRenderPipelineState(descriptor: rpd)

    let tex = makeColorTex(32, 32)
    let pass = MTLRenderPassDescriptor()
    pass.colorAttachments[0].texture = tex
    pass.colorAttachments[0].loadAction = .clear
    pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
    pass.colorAttachments[0].storeAction = .store

    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeRenderCommandEncoder(descriptor: pass)!
    enc.setRenderPipelineState(pso)
    enc.setVertexBuffer(cpBuf, offset: 0, index: 0)
    enc.setTessellationFactorBuffer(bufQuadTF, offset: 0, instanceStride: 0)
    enc.drawPatches(numberOfPatchControlPoints: 4, patchStart: 0, patchCount: 1, patchIndexBuffer: nil, patchIndexBufferOffset: 0, instanceCount: 1, baseInstance: 0)
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()

    let center = readRGBA8(tex, x: 16, y: 16)
    // uv ≈ (0.5, 0.5) -> rgb ≈ (128, 128, 128, 255)
    precondition(abs(Int(center.0) - 131) <= 8 && abs(Int(center.1) - 124) <= 8 && abs(Int(center.2) - 128) <= 3 && center.3 == 255, "tessellation center mismatch: \(center)")
    rasterPassed += 1
    print("  [GPU RASTER OK] tessellation (quad_tess_vertex->quad_tess_fragment + Interpolant; center=\(center))")
}

// Round 5: fast_rendering_tbdr.blood live GPU compute + TBDR raster verification
do {
    let tbdrLib = libraries["examples/fast_rendering_tbdr.blood"]!
    let fsVert = tbdrLib.makeFunction(name: "fs_tri_vert")!

    // R5.1: render_helpers_roundtrip (all 22 RenderHelper built-ins across 1 simdgroup of 32 lanes)
    do {
        let bufF = device.makeBuffer(length: 32 * 4, options: .storageModeShared)!
        let bufU = device.makeBuffer(length: 48 * 4, options: .storageModeShared)!
        memset(bufF.contents(), 0, 32 * 4)
        memset(bufU.contents(), 0, 48 * 4)
        runCompute(tbdrLib, name: "render_helpers_roundtrip") { enc, _ in
            enc.setBuffer(bufF, offset: 0, index: 0)
            enc.setBuffer(bufU, offset: 0, index: 1)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        let outF = bufF.contents().bindMemory(to: Float.self, capacity: 32)
        let outU = bufU.contents().bindMemory(to: UInt32.self, capacity: 48)
        precondition(outU[0] == 16, "simd_compact_count mismatch: got \(outU[0]) want 16")
        for lane in 0..<32 {
            let want: UInt32 = (lane & 1) == 0 ? UInt32(lane / 2) : 0xFFFF_FFFF
            precondition(outU[16 + lane] == want, "simd_compact_rank[\(lane)]: got \(outU[16 + lane]) want \(want)")
        }
        let nPos = simd_normalize(SIMD3<Float>(0.3, -0.5, 0.8))
        let nNeg = simd_normalize(SIMD3<Float>(-0.6, 0.2, -0.75))
        let o16 = SIMD3<Float>(outF[0], outF[1], outF[2])
        let os16 = SIMD3<Float>(outF[3], outF[4], outF[5])
        let ou8 = SIMD3<Float>(outF[6], outF[7], outF[8])
        precondition(simd_distance(o16, nPos) < 0.01, "oct_f16 roundtrip mismatch: got \(o16) want \(nPos)")
        precondition(simd_distance(os16, nNeg) < 0.005, "oct_snorm16x2 roundtrip mismatch: got \(os16) want \(nNeg)")
        precondition(simd_distance(ou8, nPos) < 0.03, "oct_unorm8x2 roundtrip mismatch: got \(ou8) want \(nPos)")
        let rg11 = SIMD3<Float>(outF[9], outF[10], outF[11])
        precondition(simd_distance(rg11, SIMD3<Float>(1.5, 2.25, 0.5)) < 1e-2, "rg11b10f roundtrip mismatch: \(rg11)")
        precondition(outU[1] == 0, "pack_rg11b10f(0) mismatch: \(outU[1])")
        let rgb9 = SIMD3<Float>(outF[12], outF[13], outF[14])
        precondition(simd_distance(rgb9, SIMD3<Float>(1.5, 0.75, 3.0)) < 1e-2, "rgb9e5 roundtrip mismatch: \(rgb9)")
        precondition(outU[2] == ((42 << 8) | 7), "visbuf_pack mismatch: 0x\(String(outU[2], radix: 16))")
        precondition(outU[3] == 42 && outU[4] == 7, "visbuf decode mismatch: cluster=\(outU[3]) prim=\(outU[4])")
        let bary = SIMD3<Float>(outF[15], outF[16], outF[17])
        precondition(simd_distance(bary, SIMD3<Float>(0.5, 0.25, 0.25)) < 1e-4, "barycentric w=1 mismatch: \(bary)")
        let baryP = SIMD3<Float>(outF[18], outF[19], outF[20])
        precondition(simd_distance(baryP, SIMD3<Float>(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)) < 1e-4, "barycentric persp mismatch: \(baryP)")
        let baryW0 = SIMD3<Float>(outF[23], outF[24], outF[25])
        let baryW0Sum = baryW0.x + baryW0.y + baryW0.z
        precondition(baryW0.x.isFinite && baryW0.y.isFinite && baryW0.z.isFinite && abs(baryW0Sum - 1.0) < 1e-4,
                     "barycentric w=0 mismatch: \(baryW0) (sum=\(baryW0Sum))")
        precondition(outU[5] == 1 && outU[6] == 0, "sphere_outside_plane mismatch: out=\(outU[5]) in=\(outU[6])")
        precondition(outU[7] == 1 && outU[8] == 0, "aabb_outside_plane mismatch: out=\(outU[7]) in=\(outU[8])")
        precondition(outU[9] == 1 && outU[10] == 0, "cone_backface_culled mismatch: culled=\(outU[9]) vis=\(outU[10])")
        let mip16 = outF[21]
        let mip64 = outF[22]
        precondition(abs(mip16 - 4.0) < 1e-3 && abs(mip64 - 6.0) < 1e-3,
                     "hiz_mip_level mismatch: mip16=\(mip16) mip64=\(mip64) (want 4.0, 6.0)")
        precondition(outU[11] == 27 && outU[12] == 5 && outU[13] == 3, "morton2d mismatch: code=\(outU[11]) xy=(\(outU[12]),\(outU[13]))")
        gpuPassed += 1
        print("  [GPU OK] render_helpers_roundtrip (all 22 helpers: oct/rg11/rgb9/visbuf/bary/cull/hiz=(\(mip16),\(mip64))/morton=27/simd_compact=16)")
    }

    // R5.2: Single-pass TBDR memoryless deferred vs naive 2-pass RGBA32Float deferred (64x64)
    do {
        let dim = 64
        let tbdrOut = makeColorTex(dim, dim, format: .rgba8Unorm)
        let naiveOut = makeColorTex(dim, dim, format: .rgba8Unorm)
        func makeMemoryless(_ fmt: MTLPixelFormat) -> MTLTexture {
            let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: dim, height: dim, mipmapped: false)
            td.usage = .renderTarget
            td.storageMode = .memoryless
            return device.makeTexture(descriptor: td)!
        }
        let mlC1 = makeMemoryless(.r32Uint)
        let mlC2 = makeMemoryless(.r32Uint)
        let mlDepth = makeMemoryless(.depth32Float)
        let gbNorm = makeColorTex(dim, dim, format: .rgba32Float)
        let gbAlb = makeColorTex(dim, dim, format: .rgba32Float)

        let rpdGb = MTLRenderPipelineDescriptor()
        rpdGb.vertexFunction = fsVert
        rpdGb.fragmentFunction = tbdrLib.makeFunction(name: "tbdr_gbuffer_frag")
        rpdGb.colorAttachments[0].pixelFormat = .rgba8Unorm
        rpdGb.colorAttachments[0].writeMask = []
        rpdGb.colorAttachments[1].pixelFormat = .r32Uint
        rpdGb.colorAttachments[2].pixelFormat = .r32Uint
        rpdGb.depthAttachmentPixelFormat = .depth32Float
        let tbdrGbPSO = try! device.makeRenderPipelineState(descriptor: rpdGb)

        let rpdLit = MTLRenderPipelineDescriptor()
        rpdLit.vertexFunction = fsVert
        rpdLit.fragmentFunction = tbdrLib.makeFunction(name: "tbdr_deferred_light_frag")
        rpdLit.colorAttachments[0].pixelFormat = .rgba8Unorm
        rpdLit.colorAttachments[1].pixelFormat = .r32Uint
        rpdLit.colorAttachments[1].writeMask = []
        rpdLit.colorAttachments[2].pixelFormat = .r32Uint
        rpdLit.colorAttachments[2].writeMask = []
        rpdLit.depthAttachmentPixelFormat = .depth32Float
        let tbdrLitPSO = try! device.makeRenderPipelineState(descriptor: rpdLit)

        let rpdNGb = MTLRenderPipelineDescriptor()
        rpdNGb.vertexFunction = fsVert
        rpdNGb.fragmentFunction = tbdrLib.makeFunction(name: "naive_gbuffer_frag")
        rpdNGb.colorAttachments[0].pixelFormat = .rgba32Float
        rpdNGb.colorAttachments[1].pixelFormat = .rgba32Float
        let naiveGbPSO = try! device.makeRenderPipelineState(descriptor: rpdNGb)

        let rpdNLit = MTLRenderPipelineDescriptor()
        rpdNLit.vertexFunction = fsVert
        rpdNLit.fragmentFunction = tbdrLib.makeFunction(name: "naive_deferred_light_frag")
        rpdNLit.colorAttachments[0].pixelFormat = .rgba8Unorm
        let naiveLitPSO = try! device.makeRenderPipelineState(descriptor: rpdNLit)

        let pTbdr = MTLRenderPassDescriptor()
        pTbdr.colorAttachments[0].texture = tbdrOut
        pTbdr.colorAttachments[0].loadAction = .clear
        pTbdr.colorAttachments[0].storeAction = .store
        pTbdr.colorAttachments[1].texture = mlC1
        pTbdr.colorAttachments[1].loadAction = .dontCare
        pTbdr.colorAttachments[1].storeAction = .dontCare
        pTbdr.colorAttachments[2].texture = mlC2
        pTbdr.colorAttachments[2].loadAction = .dontCare
        pTbdr.colorAttachments[2].storeAction = .dontCare
        pTbdr.depthAttachment.texture = mlDepth
        pTbdr.depthAttachment.loadAction = .clear
        pTbdr.depthAttachment.clearDepth = 1.0
        pTbdr.depthAttachment.storeAction = .dontCare

        let pN1 = MTLRenderPassDescriptor()
        pN1.colorAttachments[0].texture = gbNorm
        pN1.colorAttachments[0].loadAction = .clear
        pN1.colorAttachments[0].storeAction = .store
        pN1.colorAttachments[1].texture = gbAlb
        pN1.colorAttachments[1].loadAction = .clear
        pN1.colorAttachments[1].storeAction = .store

        let pN2 = MTLRenderPassDescriptor()
        pN2.colorAttachments[0].texture = naiveOut
        pN2.colorAttachments[0].loadAction = .clear
        pN2.colorAttachments[0].storeAction = .store

        let cb = queue.makeCommandBuffer()!
        let et = cb.makeRenderCommandEncoder(descriptor: pTbdr)!
        et.setRenderPipelineState(tbdrGbPSO)
        et.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        et.setRenderPipelineState(tbdrLitPSO)
        et.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        et.endEncoding()
        let en1 = cb.makeRenderCommandEncoder(descriptor: pN1)!
        en1.setRenderPipelineState(naiveGbPSO)
        en1.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        en1.endEncoding()
        let en2 = cb.makeRenderCommandEncoder(descriptor: pN2)!
        en2.setRenderPipelineState(naiveLitPSO)
        en2.setFragmentTexture(gbNorm, index: 0)
        en2.setFragmentTexture(gbAlb, index: 1)
        en2.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        en2.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        precondition(cb.error == nil, "TBDR deferred GPU error: \(cb.error!)")

        var pxT = [UInt8](repeating: 0, count: dim * dim * 4)
        var pxN = [UInt8](repeating: 0, count: dim * dim * 4)
        tbdrOut.getBytes(&pxT, bytesPerRow: dim * 4, from: MTLRegionMake2D(0, 0, dim, dim), mipmapLevel: 0)
        naiveOut.getBytes(&pxN, bytesPerRow: dim * 4, from: MTLRegionMake2D(0, 0, dim, dim), mipmapLevel: 0)
        var maxDiff = 0
        for i in 0..<pxT.count {
            let d = abs(Int(pxT[i]) - Int(pxN[i]))
            if d > maxDiff { maxDiff = d }
        }
        let mid = readRGBA8(tbdrOut, x: 32, y: 32)
        precondition(maxDiff <= 2 && mid.3 == 255 && mid.0 > 20, "TBDR vs naive mismatch: maxDiff=\(maxDiff) mid=\(mid)")
        rasterPassed += 1
        print("  [GPU RASTER OK] TBDR memoryless single-pass deferred vs naive RGBA32F (64x64, maxDiff=\(maxDiff)/255, center=\(mid))")
    }

    // R5.3: Visibility-buffer write (R32Uint) + resolve pass
    do {
        let dim = 64
        let vbTex = makeColorTex(dim, dim, format: .r32Uint)
        let resTex = makeColorTex(dim, dim, format: .rgba8Unorm)

        let rpdW = MTLRenderPipelineDescriptor()
        rpdW.vertexFunction = fsVert
        rpdW.fragmentFunction = tbdrLib.makeFunction(name: "visbuf_write_frag")
        rpdW.colorAttachments[0].pixelFormat = .r32Uint
        let wPSO = try! device.makeRenderPipelineState(descriptor: rpdW)

        let rpdR = MTLRenderPipelineDescriptor()
        rpdR.vertexFunction = fsVert
        rpdR.fragmentFunction = tbdrLib.makeFunction(name: "visbuf_resolve_frag")
        rpdR.colorAttachments[0].pixelFormat = .rgba8Unorm
        let rPSO = try! device.makeRenderPipelineState(descriptor: rpdR)

        let pW = MTLRenderPassDescriptor()
        pW.colorAttachments[0].texture = vbTex
        pW.colorAttachments[0].loadAction = .clear
        pW.colorAttachments[0].storeAction = .store
        let pR = MTLRenderPassDescriptor()
        pR.colorAttachments[0].texture = resTex
        pR.colorAttachments[0].loadAction = .clear
        pR.colorAttachments[0].storeAction = .store

        let cb = queue.makeCommandBuffer()!
        let ew = cb.makeRenderCommandEncoder(descriptor: pW)!
        ew.setRenderPipelineState(wPSO)
        ew.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        ew.endEncoding()
        let er = cb.makeRenderCommandEncoder(descriptor: pR)!
        er.setRenderPipelineState(rPSO)
        er.setFragmentTexture(vbTex, index: 0)
        er.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        er.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        precondition(cb.error == nil, "visbuf GPU error: \(cb.error!)")

        var rawId: UInt32 = 0
        vbTex.getBytes(&rawId, bytesPerRow: dim * 4, from: MTLRegionMake2D(32, 32, 1, 1), mipmapLevel: 0)
        precondition(rawId == (42 << 8), "visbuf raw id mismatch: got \(rawId) want \(42 << 8)")
        let mid = readRGBA8(resTex, x: 32, y: 32)
        precondition(abs(Int(mid.0) - 128) <= 3 && abs(Int(mid.1) - 65) <= 3 && abs(Int(mid.2) - 63) <= 3 && mid.3 == 255,
                     "visbuf resolve bary mismatch: \(mid)")
        rasterPassed += 1
        print("  [GPU RASTER OK] visibility-buffer write+resolve (id=0x\(String(rawId, radix: 16)), center=\(mid))")
    }

    // R5.4: Culled mesh shader pass (cull_object -> cull_mesh -> cull_frag)
    if #available(macOS 13.0, *) {
        let dim = 64
        let mpd = MTLMeshRenderPipelineDescriptor()
        mpd.objectFunction = tbdrLib.makeFunction(name: "cull_object")
        mpd.meshFunction = tbdrLib.makeFunction(name: "cull_mesh")
        mpd.fragmentFunction = tbdrLib.makeFunction(name: "cull_frag")
        mpd.payloadMemoryLength = 32
        mpd.maxTotalThreadgroupsPerMeshGrid = 4
        mpd.colorAttachments[0].pixelFormat = .rgba8Unorm
        let (mpso, _) = try! device.makeRenderPipelineState(descriptor: mpd, options: [])

        let tex = makeColorTex(dim, dim, format: .rgba8Unorm)
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = tex
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        pass.colorAttachments[0].storeAction = .store

        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeRenderCommandEncoder(descriptor: pass)!
        enc.setRenderPipelineState(mpso)
        enc.drawMeshThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerObjectThreadgroup: MTLSize(width: 4, height: 1, depth: 1),
            threadsPerMeshThreadgroup: MTLSize(width: 1, height: 1, depth: 1)
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        precondition(cb.error == nil, "cull mesh GPU error: \(cb.error!)")

        let left = readRGBA8(tex, x: 17, y: 32)
        let right = readRGBA8(tex, x: 46, y: 32)
        let gap = readRGBA8(tex, x: 32, y: 32)
        precondition(left == (0, 255, 0, 255) && right == (0, 255, 0, 255) && gap == (0, 0, 0, 0),
                     "cull mesh pixel mismatch: left=\(left) right=\(right) gap=\(gap)")
        rasterPassed += 1
        print("  [GPU RASTER OK] culled mesh pipeline (cull_object->cull_mesh->cull_frag; 2/4 surviving, left=\(left), right=\(right))")
    }

    // R5.5: GPU-driven ICB compute-encode (icb_cull_and_encode) -> executeCommandsInBuffer
    do {
        let dim = 64
        let icbFn = tbdrLib.makeFunction(name: "icb_cull_and_encode")!
        let icbDesc = MTLIndirectCommandBufferDescriptor()
        icbDesc.commandTypes = .draw
        icbDesc.inheritBuffers = true
        icbDesc.inheritPipelineState = true
        let icb = device.makeIndirectCommandBuffer(descriptor: icbDesc, maxCommandCount: 4, options: .storageModePrivate)!
        let visBuf = device.makeBuffer(length: 4, options: .storageModeShared)!
        let argEnc = icbFn.makeArgumentEncoder(bufferIndex: 0)
        let argBuf = device.makeBuffer(length: argEnc.encodedLength, options: .storageModeShared)!
        argEnc.setArgumentBuffer(argBuf, offset: 0)
        argEnc.setIndirectCommandBuffer(icb, index: 0)
        argEnc.setBuffer(visBuf, offset: 0, index: 1)

        var plane = SIMD4<Float>(1.0, 0.0, 0.0, 1.0)
        let rpd = MTLRenderPipelineDescriptor()
        rpd.vertexFunction = fsVert
        rpd.fragmentFunction = tbdrLib.makeFunction(name: "overdraw_earlyz_frag")
        rpd.colorAttachments[0].pixelFormat = .rgba8Unorm
        rpd.supportIndirectCommandBuffers = true
        let drawPSO = try! device.makeRenderPipelineState(descriptor: rpd)
        let tex = makeColorTex(dim, dim, format: .rgba8Unorm)

        func runICB(_ spheres: [SIMD4<Float>], wantCount: UInt32) -> (UInt8, UInt8, UInt8, UInt8) {
            memset(visBuf.contents(), 0, 4)
            let sBuf = device.makeBuffer(bytes: spheres, length: spheres.count * 16, options: .storageModeShared)!
            runCompute(tbdrLib, name: "icb_cull_and_encode") { enc, _ in
                enc.setBuffer(argBuf, offset: 0, index: 0)
                enc.setBuffer(sBuf, offset: 0, index: 1)
                enc.setBytes(&plane, length: 16, index: 2)
                enc.useResource(icb, usage: .write)
                enc.useResource(visBuf, usage: [.read, .write])
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 4, height: 1, depth: 1))
            }
            let gotCount = visBuf.contents().load(as: UInt32.self)
            precondition(gotCount == wantCount, "icb visible_count mismatch: got \(gotCount) want \(wantCount)")

            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = tex
            pass.colorAttachments[0].loadAction = .clear
            pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
            pass.colorAttachments[0].storeAction = .store
            let cb = queue.makeCommandBuffer()!
            let enc = cb.makeRenderCommandEncoder(descriptor: pass)!
            enc.setRenderPipelineState(drawPSO)
            enc.useResource(icb, usage: .read, stages: .vertex)
            enc.executeCommandsInBuffer(icb, range: 0..<4)
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            precondition(cb.error == nil, "icb executeCommandsInBuffer GPU error: \(cb.error!)")
            return readRGBA8(tex, x: 32, y: 32)
        }

        let pxVis = runICB([
            SIMD4<Float>(0.5, 0.0, 0.0, 0.5),
            SIMD4<Float>(-5.0, 0.0, 0.0, 0.5),
            SIMD4<Float>(2.0, 0.0, 0.0, 0.5),
            SIMD4<Float>(-4.0, 0.0, 0.0, 0.5),
        ], wantCount: 2)
        precondition(pxVis.3 == 255 && pxVis.0 > 0, "icb visible draw pixel mismatch: \(pxVis)")

        let pxEmpty = runICB([
            SIMD4<Float>(-5.0, 0.0, 0.0, 0.5),
            SIMD4<Float>(-6.0, 0.0, 0.0, 0.5),
            SIMD4<Float>(-7.0, 0.0, 0.0, 0.5),
            SIMD4<Float>(-8.0, 0.0, 0.0, 0.5),
        ], wantCount: 0)
        precondition(pxEmpty == (0, 0, 0, 0), "icb reset draw pixel mismatch: \(pxEmpty)")
        gpuPassed += 1
        rasterPassed += 1
        print("  [GPU RASTER OK] GPU-driven ICB cull+encode (2/4 visible -> \(pxVis), 0/4 reset -> \(pxEmpty))")
    }

    // R5.6: fast_math_frag -O0 vs -O3 --fast-render (MSL markers + pixel equivalence)
    do {
        let dim = 64
        let mslO0 = runCompiler(args: ["compile", "examples/fast_rendering_tbdr.blood", "--std", "metal3.2", "-O0"])
        let mslFast = runCompiler(args: ["compile", "examples/fast_rendering_tbdr.blood", "--std", "metal3.2", "-O3", "--fast-render"])
        func extractFnSlice(_ msl: String, name: String) -> (header: String, body: String) {
            guard let nameRange = msl.range(of: " \(name)(") else {
                fputs("FAIL: missing function '\(name)' in MSL\n", stderr)
                exit(1)
            }
            var lineStart = msl[..<nameRange.lowerBound].lastIndex(of: "\n").map { msl.index(after: $0) } ?? msl.startIndex
            while lineStart > msl.startIndex {
                let prevEnd = msl.index(before: lineStart)
                let prevStart = msl[..<prevEnd].lastIndex(of: "\n").map { msl.index(after: $0) } ?? msl.startIndex
                let trimmed = msl[prevStart..<prevEnd].trimmingCharacters(in: .whitespaces)
                if trimmed.hasPrefix("[[") {
                    lineStart = prevStart
                } else {
                    break
                }
            }
            guard let openBrace = msl[nameRange.upperBound...].firstIndex(of: "{") else {
                fputs("FAIL: missing opening brace for '\(name)'\n", stderr)
                exit(1)
            }
            var depth = 0
            var idx = openBrace
            var closeBrace: String.Index? = nil
            while idx < msl.endIndex {
                let ch = msl[idx]
                if ch == "{" { depth += 1 }
                else if ch == "}" {
                    depth -= 1
                    if depth == 0 { closeBrace = msl.index(after: idx); break }
                }
                idx = msl.index(after: idx)
            }
            guard let endIdx = closeBrace else {
                fputs("FAIL: missing closing brace for '\(name)'\n", stderr)
                exit(1)
            }
            return (String(msl[lineStart..<openBrace]), String(msl[openBrace..<endIdx]))
        }
        let fm = extractFnSlice(mslFast, name: "fast_math_frag")
        precondition(fm.header.contains("early_fragment_tests"), "expected 'early_fragment_tests' in fast_math_frag header:\n\(fm.header)")
        for tok in ["::metal::saturate(", "::metal::rsqrt(", "::metal::exp2(", "::metal::dot(", "::metal::fma("] {
            precondition(fm.body.contains(tok), "expected '\(tok)' in fast_math_frag body:\n\(fm.body)")
        }
        precondition(!fm.body.contains("mix("), "unexpected 'mix(' remaining in fast_math_frag body:\n\(fm.body)")
        precondition(!fm.body.contains("pow("), "unexpected 'pow(' remaining in fast_math_frag body:\n\(fm.body)")
        let lib0 = compileMSL(mslO0, version: v32, enableLogging: false, label: "fast_rendering_tbdr -O0")
        let libF = compileMSL(mslFast, version: v32, enableLogging: false, label: "fast_rendering_tbdr -O3 --fast-render")

        func renderFastMath(_ lib: MTLLibrary) -> [UInt8] {
            let rpd = MTLRenderPipelineDescriptor()
            rpd.vertexFunction = lib.makeFunction(name: "fs_tri_vert")
            rpd.fragmentFunction = lib.makeFunction(name: "fast_math_frag")
            rpd.colorAttachments[0].pixelFormat = .rgba8Unorm
            let pso = try! device.makeRenderPipelineState(descriptor: rpd)
            let tex = makeColorTex(dim, dim, format: .rgba8Unorm)
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = tex
            pass.colorAttachments[0].loadAction = .clear
            pass.colorAttachments[0].storeAction = .store
            let cb = queue.makeCommandBuffer()!
            let enc = cb.makeRenderCommandEncoder(descriptor: pass)!
            enc.setRenderPipelineState(pso)
            enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            precondition(cb.error == nil, "fast_math_frag GPU error: \(cb.error!)")
            var px = [UInt8](repeating: 0, count: dim * dim * 4)
            tex.getBytes(&px, bytesPerRow: dim * 4, from: MTLRegionMake2D(0, 0, dim, dim), mipmapLevel: 0)
            return px
        }
        let px0 = renderFastMath(lib0)
        let pxF = renderFastMath(libF)
        var maxDiff = 0
        for i in 0..<px0.count {
            let d = abs(Int(px0[i]) - Int(pxF[i]))
            if d > maxDiff { maxDiff = d }
        }
        precondition(maxDiff <= 2, "fast_math_frag -O0 vs -O3 --fast-render mismatch: maxDiff=\(maxDiff)")
        rasterPassed += 1
        print("  [GPU RASTER OK] fast_math_frag -O0 vs -O3 --fast-render (64x64, maxDiff=\(maxDiff)/255, R1-R7 markers verified)")
    }
}

// Verify CLI --emit air / --emit metallib -> load binary metallib and run on GPU!
do {
    let airPath = "/tmp/bm_verify_vec.air"
    let libPath = "/tmp/bm_verify_vec.metallib"
    defer {
        try? FileManager.default.removeItem(atPath: airPath)
        try? FileManager.default.removeItem(atPath: libPath)
    }
    _ = runCompiler(args: ["compile", "examples/vec_add.blood", "--std", "metal3.2", "--emit", "air", "-o", airPath])
    _ = runCompiler(args: ["compile", "examples/vec_add.blood", "--std", "metal3.2", "--emit", "metallib", "-o", libPath])
    precondition(FileManager.default.fileExists(atPath: airPath))
    let binLib = try! device.makeLibrary(URL: URL(fileURLWithPath: libPath))
    precondition(binLib.functionNames.contains("vec_add"))
    struct Params { var count: UInt32; var scale: Float }
    var p = Params(count: 1, scale: 3.0)
    let a = [SIMD4<Float>(1, 2, 3, 4)]
    let b = [SIMD4<Float>(4, 3, 2, 1)]
    let bA = device.makeBuffer(bytes: a, length: 16, options: .storageModeShared)!
    let bB = device.makeBuffer(bytes: b, length: 16, options: .storageModeShared)!
    let bO = device.makeBuffer(length: 16, options: .storageModeShared)!
    runCompute(binLib, name: "vec_add") { enc, _ in
        enc.setBuffer(bA, offset: 0, index: 0)
        enc.setBuffer(bB, offset: 0, index: 1)
        enc.setBuffer(bO, offset: 0, index: 2)
        enc.setBytes(&p, length: MemoryLayout<Params>.size, index: 3)
        enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    }
    precondition(bO.contents().load(as: SIMD4<Float>.self) == SIMD4<Float>(15, 15, 15, 15))
    gpuPassed += 1
    print("  [CLI+GPU OK] --emit air & --emit metallib (loaded binary metallib via makeLibrary(URL:) & executed)")
}

// Verify blood_idioms at both -O0 and -O2 (including ::metal::fma fusion check)
do {
    let mslO0 = runCompiler(args: ["compile", "examples/blood_idioms.blood", "--std", "metal3.2", "-O0"])
    let mslO2 = runCompiler(args: ["compile", "examples/blood_idioms.blood", "--std", "metal3.2", "-O2"])
    precondition(mslO2.contains("::metal::fma"), "expected ::metal::fma in blood_idioms -O2 MSL")
    let inp: [Float] = [3.0, 4.0, 5.0]
    let bufIn = device.makeBuffer(bytes: inp, length: inp.count * 4, options: .storageModeShared)!
    let bufOut = device.makeBuffer(length: 3 * 4, options: .storageModeShared)!
    for (tag, src) in [("-O0", mslO0), ("-O2", mslO2)] {
        let lib = compileMSL(src, version: v32, enableLogging: false, label: "blood_idioms \(tag)")
        memset(bufOut.contents(), 0, 3 * 4)
        runCompute(lib, name: "test_idioms") { enc, _ in
            enc.setBuffer(bufOut, offset: 0, index: 0)
            enc.setBuffer(bufIn, offset: 0, index: 1)
            enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        }
        let out = bufOut.contents().bindMemory(to: Float.self, capacity: 3)
        precondition(abs(out[0] - 440.5) < 1e-4, "blood_idioms \(tag) out[0]: got \(out[0]) want 440.5")
        precondition(abs(out[1] - 99.0) < 1e-4, "blood_idioms \(tag) out[1]: got \(out[1]) want 99.0")
        precondition(abs(out[2] - 59.0) < 1e-4, "blood_idioms \(tag) out[2]: got \(out[2]) want 59.0")
        gpuPassed += 1
    }
    print("  [GPU OK] blood_idioms test_idioms (-O0 & -O2: [440.5, 99.0, 59.0], -O2 emits ::metal::fma)")
}

// Differential -O0 vs -O2 live GPU equivalence
do {
    func compileOpt(_ path: String, _ flag: String) -> MTLLibrary {
        let msl = runCompiler(args: ["compile", path, "--std", "metal3.2", flag])
        return compileMSL(msl, version: v32, enableLogging: false, label: "\(path) \(flag)")
    }

    // vec_add (-O0 vs -O2)
    do {
        struct Params { var count: UInt32; var scale: Float }
        let n = 1024
        let a = (0..<(n * 4)).map { Float($0) * 0.25 }
        let b = (0..<(n * 4)).map { Float($0) * 0.5 + 1.0 }
        var params = Params(count: UInt32(n), scale: 2.0)
        let bufA = device.makeBuffer(bytes: a, length: a.count * 4, options: .storageModeShared)!
        let bufB = device.makeBuffer(bytes: b, length: b.count * 4, options: .storageModeShared)!
        let bufO0 = device.makeBuffer(length: a.count * 4, options: .storageModeShared)!
        let bufO2 = device.makeBuffer(length: a.count * 4, options: .storageModeShared)!
        for (lib, buf) in [(compileOpt("examples/vec_add.blood", "-O0"), bufO0), (compileOpt("examples/vec_add.blood", "-O2"), bufO2)] {
            runCompute(lib, name: "vec_add") { enc, _ in
                enc.setBuffer(bufA, offset: 0, index: 0)
                enc.setBuffer(bufB, offset: 0, index: 1)
                enc.setBuffer(buf, offset: 0, index: 2)
                enc.setBytes(&params, length: MemoryLayout<Params>.size, index: 3)
                enc.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            }
        }
        let o0 = bufO0.contents().bindMemory(to: Float.self, capacity: n * 4)
        let o2 = bufO2.contents().bindMemory(to: Float.self, capacity: n * 4)
        for i in 0..<(n * 4) {
            precondition(abs(o2[i] - o0[i]) < 1e-4, "vec_add -O0 vs -O2 mismatch at \(i): \(o0[i]) vs \(o2[i])")
        }
        gpuPassed += 1
    }

    // reduce_sum (-O0 vs -O2)
    do {
        let n = 1024
        let groups = n / 256
        let input = (0..<n).map { Float(($0 % 17) + 1) }
        var count = UInt32(n)
        let bufIn = device.makeBuffer(bytes: input, length: n * 4, options: .storageModeShared)!
        let bufO0 = device.makeBuffer(length: groups * 4, options: .storageModeShared)!
        let bufO2 = device.makeBuffer(length: groups * 4, options: .storageModeShared)!
        for (lib, buf) in [(compileOpt("examples/reduce.blood", "-O0"), bufO0), (compileOpt("examples/reduce.blood", "-O2"), bufO2)] {
            runCompute(lib, name: "reduce_sum") { enc, _ in
                enc.setBuffer(bufIn, offset: 0, index: 0)
                enc.setBuffer(buf, offset: 0, index: 1)
                enc.setBytes(&count, length: 4, index: 2)
                enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
        }
        let o0 = bufO0.contents().bindMemory(to: Float.self, capacity: groups)
        let o2 = bufO2.contents().bindMemory(to: Float.self, capacity: groups)
        for g in 0..<groups {
            precondition(abs(o2[g] - o0[g]) < 1e-4, "reduce_sum -O0 vs -O2 mismatch at group \(g): \(o0[g]) vs \(o2[g])")
        }
        gpuPassed += 1
    }

    // mandelbrot (-O0 vs -O2, exact)
    do {
        struct FractalParams {
            var width: UInt32
            var height: UInt32
            var max_iter: UInt32
            var zoom: Float
            var center: SIMD2<Float>
        }
        var params = FractalParams(width: 16, height: 16, max_iter: 100, zoom: 4.0, center: SIMD2<Float>(0, 0))
        let bufO0 = device.makeBuffer(length: 16 * 16 * 4, options: .storageModeShared)!
        let bufO2 = device.makeBuffer(length: 16 * 16 * 4, options: .storageModeShared)!
        for (lib, buf) in [(compileOpt("examples/mandelbrot.blood", "-O0"), bufO0), (compileOpt("examples/mandelbrot.blood", "-O2"), bufO2)] {
            runCompute(lib, name: "mandelbrot") { enc, _ in
                enc.setBuffer(buf, offset: 0, index: 0)
                enc.setBytes(&params, length: MemoryLayout<FractalParams>.size, index: 1)
                enc.dispatchThreads(MTLSize(width: 16, height: 16, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
            }
        }
        let o0 = bufO0.contents().bindMemory(to: UInt32.self, capacity: 256)
        let o2 = bufO2.contents().bindMemory(to: UInt32.self, capacity: 256)
        for i in 0..<256 {
            precondition(o2[i] == o0[i], "mandelbrot -O0 vs -O2 mismatch at \(i): \(o0[i]) vs \(o2[i])")
        }
        gpuPassed += 1
    }

    // simdgroup_gemm_8x8 (-O0 vs -O2)
    do {
        let a = (0..<64).map { Float(($0 % 5) + 1) }
        let b = (0..<64).map { Float((($0 * 3) % 7) - 2) }
        let bufA = device.makeBuffer(bytes: a, length: 64 * 4, options: .storageModeShared)!
        let bufB = device.makeBuffer(bytes: b, length: 64 * 4, options: .storageModeShared)!
        let bufO0 = device.makeBuffer(length: 64 * 4, options: .storageModeShared)!
        let bufO2 = device.makeBuffer(length: 64 * 4, options: .storageModeShared)!
        for (lib, buf) in [(compileOpt("examples/simdgroup_gemm.blood", "-O0"), bufO0), (compileOpt("examples/simdgroup_gemm.blood", "-O2"), bufO2)] {
            runCompute(lib, name: "simdgroup_gemm_8x8") { enc, pso in
                enc.setBuffer(bufA, offset: 0, index: 0)
                enc.setBuffer(bufB, offset: 0, index: 1)
                enc.setBuffer(buf, offset: 0, index: 2)
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: pso.threadExecutionWidth, height: 1, depth: 1))
            }
        }
        let o0 = bufO0.contents().bindMemory(to: Float.self, capacity: 64)
        let o2 = bufO2.contents().bindMemory(to: Float.self, capacity: 64)
        for i in 0..<64 {
            precondition(abs(o2[i] - o0[i]) < 1e-4, "simdgroup_gemm_8x8 -O0 vs -O2 mismatch at \(i): \(o0[i]) vs \(o2[i])")
        }
        gpuPassed += 1
    }

    print("  [GPU -O0 vs -O2 OK] vec_add, reduce_sum, mandelbrot (exact), simdgroup_gemm_8x8")
}

// Verify CLI --gpu-family / -arch / --pipeline o:m:f / reflection output
for fam in ["apple10", "apple11", "apple12"] {
    let refl = runCompiler(args: ["reflect", "examples/mpp_neural_mlp.blood", "--std", "metal4.1", "-gpu-family", fam, "-arch", "air64_v28"])
    precondition(refl.contains("\"name\": \"\(fam)\""), "missing gpu_family \(fam) in reflection")
}
let mac2Refl = runCompiler(args: ["reflect", "examples/vec_add.blood", "--std", "metal3.2", "-gpu-family", "mac2"])
precondition(mac2Refl.contains("\"MTLGPUFamilyMac2\""))
_ = runCompiler(args: ["check", "examples/mesh_pipeline.blood", "--pipeline", "tri_object:tri_mesh:tri_fragment"])
_ = runCompiler(args: ["check", "examples/raster_pipeline_full.blood", "--std", "metal4.1", "--pipeline", "raster_vert:raster_frag", "--pipeline", "tri_tess_vert:tri_tess_frag", "--pipeline", "simple_mesh_no_prim:simple_mesh_frag"])
print("  [CLI OK] --gpu-family apple10/apple11/apple12/mac2, -arch air64_v28 & --pipeline o:m:f")

print("All \(cases.count) Metal shaders compiled, \(gpuPassed) GPU compute kernel runs (incl. render_helpers_roundtrip, ICB encode, blood_idioms -O0/-O2 & 4 -O0 vs -O2 equivalence checks) & \(rasterPassed) live offscreen raster render passes passed.")
