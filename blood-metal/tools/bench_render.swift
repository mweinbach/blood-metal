#!/usr/bin/env swift
import Foundation
import Metal

guard let device = MTLCreateSystemDefaultDevice() else {
    fputs("error: no Metal device available\n", stderr)
    exit(1)
}
guard let queue = device.makeCommandQueue() else {
    fputs("error: failed to create command queue\n", stderr)
    exit(1)
}

let compiler = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "./blood-metal"
let shaderPath = "examples/fast_rendering_tbdr.blood"
let hasMetal4 = MTLGPUFamily(rawValue: 5002).map { device.supportsFamily($0) } ?? false

let W = 2560
let H = 1440
let warmupIters = 5
let benchIters = 15

struct ProcResult {
    let status: Int32
    let stdout: String
    let stderr: String
}

func runTool(_ args: [String]) -> ProcResult {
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
    var outData = Data()
    var errData = Data()
    let group = DispatchGroup()
    group.enter()
    DispatchQueue.global().async {
        outData = outPipe.fileHandleForReading.readDataToEndOfFile()
        group.leave()
    }
    group.enter()
    DispatchQueue.global().async {
        errData = errPipe.fileHandleForReading.readDataToEndOfFile()
        group.leave()
    }
    group.wait()
    proc.waitUntilExit()
    return ProcResult(
        status: proc.terminationStatus,
        stdout: String(data: outData, encoding: .utf8) ?? "",
        stderr: String(data: errData, encoding: .utf8) ?? ""
    )
}

func mustRun(_ args: [String]) -> String {
    let r = runTool(args)
    if r.status != 0 {
        fputs("blood-metal failed (\(r.status)) on \(args.joined(separator: " ")):\n\(r.stderr)\n", stderr)
        exit(1)
    }
    return r.stdout
}

func compileMSL(_ source: String, label: String, safeMath: Bool = false) -> MTLLibrary {
    let opts = MTLCompileOptions()
    opts.languageVersion = .version3_2
    if #available(macOS 15.0, *) {
        opts.mathMode = safeMath ? .safe : .fast
    } else {
        opts.fastMathEnabled = !safeMath
    }
    do {
        return try device.makeLibrary(source: source, options: opts)
    } catch {
        fputs("Metal compiler rejected \(label):\n\(error)\n--- MSL ---\n\(source)\n", stderr)
        exit(1)
    }
}

func makeRenderPSO(_ label: String, configure: (MTLRenderPipelineDescriptor) -> Void) -> MTLRenderPipelineState {
    let rpd = MTLRenderPipelineDescriptor()
    configure(rpd)
    do {
        return try device.makeRenderPipelineState(descriptor: rpd)
    } catch {
        fputs("failed to create render PSO '\(label)': \(error)\n", stderr)
        exit(1)
    }
}

func makeTex2D(
    _ width: Int,
    _ height: Int,
    format: MTLPixelFormat,
    usage: MTLTextureUsage,
    storage: MTLStorageMode,
    compression: MTLTextureCompressionType = .lossless
) -> MTLTexture {
    let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
    td.usage = usage
    td.storageMode = storage
    if #available(macOS 12.5, *), storage == .private {
        td.compressionType = compression
    }
    guard let tex = device.makeTexture(descriptor: td) else {
        fputs("failed to allocate \(width)x\(height) texture (format=\(format.rawValue))\n", stderr)
        exit(1)
    }
    return tex
}

func readbackRGBA8(_ src: MTLTexture) -> [UInt8] {
    let bpr = src.width * 4
    let len = bpr * src.height
    guard let staging = device.makeBuffer(length: len, options: .storageModeShared) else {
        fputs("failed to allocate readback staging buffer\n", stderr)
        exit(1)
    }
    let cb = queue.makeCommandBuffer()!
    let blit = cb.makeBlitCommandEncoder()!
    blit.copy(
        from: src,
        sourceSlice: 0,
        sourceLevel: 0,
        sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
        sourceSize: MTLSize(width: src.width, height: src.height, depth: 1),
        to: staging,
        destinationOffset: 0,
        destinationBytesPerRow: bpr,
        destinationBytesPerImage: len
    )
    blit.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    if let err = cb.error {
        fputs("blit readback failed: \(err)\n", stderr)
        exit(1)
    }
    let ptr = staging.contents().bindMemory(to: UInt8.self, capacity: len)
    return Array(UnsafeBufferPointer(start: ptr, count: len))
}

func maxChannelDiff(_ a: [UInt8], _ b: [UInt8]) -> Int {
    precondition(a.count == b.count)
    var best = 0
    for i in 0..<a.count {
        let d = abs(Int(a[i]) - Int(b[i]))
        if d > best { best = d }
    }
    return best
}

struct TimingStats {
    let bestSec: Double
    let medianSec: Double
    let usedWallClock: Bool
}

func summarize(_ samples: [Double], usedWall: Bool) -> TimingStats {
    let sorted = samples.sorted()
    let best = sorted[0]
    let mid = sorted.count / 2
    let med = sorted.count % 2 == 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid])
    return TimingStats(bestSec: best, medianSec: med, usedWallClock: usedWall)
}

func benchCB(warmup: Int = warmupIters, iters: Int = benchIters, encode: (MTLCommandBuffer) -> Void) -> TimingStats {
    for _ in 0..<warmup {
        let cb = queue.makeCommandBuffer()!
        encode(cb)
        cb.commit()
        cb.waitUntilCompleted()
        if let err = cb.error {
            fputs("GPU warmup error: \(err)\n", stderr)
            exit(1)
        }
    }
    var gpuSamples: [Double] = []
    var wallSamples: [Double] = []
    gpuSamples.reserveCapacity(iters)
    wallSamples.reserveCapacity(iters)
    for _ in 0..<iters {
        let t0 = CFAbsoluteTimeGetCurrent()
        let cb = queue.makeCommandBuffer()!
        encode(cb)
        cb.commit()
        cb.waitUntilCompleted()
        let t1 = CFAbsoluteTimeGetCurrent()
        if let err = cb.error {
            fputs("GPU timed error: \(err)\n", stderr)
            exit(1)
        }
        let gpuDt = cb.gpuEndTime - cb.gpuStartTime
        if gpuDt > 0.0 {
            gpuSamples.append(gpuDt)
        } else {
            wallSamples.append(max(t1 - t0, 1e-9))
        }
    }
    if !gpuSamples.isEmpty {
        return summarize(gpuSamples, usedWall: false)
    }
    return summarize(wallSamples, usedWall: true)
}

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

final class FeedbackBox: @unchecked Sendable {
    var gpuDt: Double = 0.0
    var error: Error? = nil
}

func fmt(_ v: Double, _ digits: Int = 3) -> String {
    String(format: "%.\(digits)f", v)
}

print("Metal device: \(device.name) (arch: \(device.architecture.name), resolution: \(W)x\(H), warmup=\(warmupIters), iters=\(benchIters))")

// Compile examples/fast_rendering_tbdr.blood at -O0 and -O3 --fast-render --chip m3-ultra
let mslO0 = mustRun(["compile", shaderPath, "--std", "metal3.2", "-O0"])
let mslFast = mustRun(["compile", shaderPath, "--std", "metal3.2", "-O3", "--fast-render", "--chip", "m3-ultra"])

let fmSlice = extractFnSlice(mslFast, name: "fast_math_frag")
guard fmSlice.header.contains("early_fragment_tests") else {
    fputs("FAIL: expected 'early_fragment_tests' in fast_math_frag header:\n\(fmSlice.header)\n", stderr)
    exit(1)
}
let requiredTokens = ["::metal::saturate(", "::metal::rsqrt(", "::metal::exp2(", "::metal::dot(", "::metal::fma("]
for tok in requiredTokens {
    guard fmSlice.body.contains(tok) else {
        fputs("FAIL: expected '\(tok)' in fast_math_frag body:\n\(fmSlice.body)\n", stderr)
        exit(1)
    }
}
guard !fmSlice.body.contains("mix(") && !fmSlice.body.contains("pow(") else {
    fputs("FAIL: unexpected 'mix(' or 'pow(' in fast_math_frag body:\n\(fmSlice.body)\n", stderr)
    exit(1)
}
print("[MSL OK] fast_math_frag has early_fragment_tests, \(requiredTokens.joined(separator: ", ")), and no mix(/pow(")

let libO0 = compileMSL(mslO0, label: "\(shaderPath) -O0 (fast)", safeMath: false)
let libO0Safe = compileMSL(mslO0, label: "\(shaderPath) -O0 (safe)", safeMath: true)
let libFast = compileMSL(mslFast, label: "\(shaderPath) -O3 --fast-render", safeMath: false)
let fsVert = libFast.makeFunction(name: "fs_tri_vert")!
let fsDepthVert = libFast.makeFunction(name: "fs_tri_depth_vert")!

// High-entropy RGBA16Float write/read helper for Benchmark 4 (Lossless vs Lossy).
let bwHelperLib = compileMSL("""
#include <metal_stdlib>
using namespace metal;
struct VOut { float4 pos [[position]]; float2 uv; };
[[early_fragment_tests]]
fragment half4 fill_rgba16_frag(VOut in [[stage_in]]) {
    uint2 p = uint2(in.pos.xy);
    uint h = p.x * 0x9E3779B9u ^ p.y * 0x85EBCA6Bu;
    h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15;
    float r = 0.25f + float(h & 0x3FFu) * (1.0f / 1024.0f);
    float g = 0.25f + float((h >> 10) & 0x3FFu) * (1.0f / 1024.0f);
    float b = 0.25f + float((h >> 20) & 0x3FFu) * (1.0f / 1024.0f);
    return half4(half(r), half(g), half(b), 1.0h);
}
[[early_fragment_tests]]
fragment half4 copy_rgba16_frag(float4 pos [[position]], texture2d<half> src [[texture(0)]]) {
    half4 c = src.read(uint2(pos.xy));
    return half4(c.rgb * 0.5h, 1.0h);
}
""", label: "bw_helper")

// 1. Deferred (2560x1440): naive RGBA32F DRAM vs compact R32Uint DRAM vs TBDR memoryless (no depth attachment)
do {
    let outNaive = makeTex2D(W, H, format: .rgba8Unorm, usage: [.renderTarget], storage: .private)
    let outCompact = makeTex2D(W, H, format: .rgba8Unorm, usage: [.renderTarget], storage: .private)
    let outTbdr = makeTex2D(W, H, format: .rgba8Unorm, usage: [.renderTarget], storage: .private)
    let gbNorm = makeTex2D(W, H, format: .rgba32Float, usage: [.renderTarget, .shaderRead], storage: .private)
    let gbAlb = makeTex2D(W, H, format: .rgba32Float, usage: [.renderTarget, .shaderRead], storage: .private)
    let cmpNorm = makeTex2D(W, H, format: .r32Uint, usage: [.renderTarget, .shaderRead], storage: .private)
    let cmpAlb = makeTex2D(W, H, format: .r32Uint, usage: [.renderTarget, .shaderRead], storage: .private)
    let mlC1 = makeTex2D(W, H, format: .r32Uint, usage: [.renderTarget], storage: .memoryless)
    let mlC2 = makeTex2D(W, H, format: .r32Uint, usage: [.renderTarget], storage: .memoryless)

    let naiveGbPSO = makeRenderPSO("naive_gbuffer") { rpd in
        rpd.vertexFunction = fsVert
        rpd.fragmentFunction = libFast.makeFunction(name: "naive_gbuffer_frag")
        rpd.colorAttachments[0].pixelFormat = .rgba32Float
        rpd.colorAttachments[1].pixelFormat = .rgba32Float
    }
    let naiveLitPSO = makeRenderPSO("naive_light") { rpd in
        rpd.vertexFunction = fsVert
        rpd.fragmentFunction = libFast.makeFunction(name: "naive_deferred_light_frag")
        rpd.colorAttachments[0].pixelFormat = .rgba8Unorm
    }
    let compactGbPSO = makeRenderPSO("compact_gbuffer") { rpd in
        rpd.vertexFunction = fsVert
        rpd.fragmentFunction = libFast.makeFunction(name: "compact_gbuffer_frag")
        rpd.colorAttachments[0].pixelFormat = .r32Uint
        rpd.colorAttachments[1].pixelFormat = .r32Uint
    }
    let compactLitPSO = makeRenderPSO("compact_light") { rpd in
        rpd.vertexFunction = fsVert
        rpd.fragmentFunction = libFast.makeFunction(name: "compact_dram_deferred_light_frag")
        rpd.colorAttachments[0].pixelFormat = .rgba8Unorm
    }
    let tbdrGbPSO = makeRenderPSO("tbdr_gbuffer") { rpd in
        rpd.vertexFunction = fsVert
        rpd.fragmentFunction = libFast.makeFunction(name: "tbdr_gbuffer_frag")
        rpd.colorAttachments[0].pixelFormat = .rgba8Unorm
        rpd.colorAttachments[0].writeMask = []
        rpd.colorAttachments[1].pixelFormat = .r32Uint
        rpd.colorAttachments[2].pixelFormat = .r32Uint
    }
    let tbdrLitPSO = makeRenderPSO("tbdr_light") { rpd in
        rpd.vertexFunction = fsVert
        rpd.fragmentFunction = libFast.makeFunction(name: "tbdr_deferred_light_frag")
        rpd.colorAttachments[0].pixelFormat = .rgba8Unorm
        rpd.colorAttachments[1].pixelFormat = .r32Uint
        rpd.colorAttachments[1].writeMask = []
        rpd.colorAttachments[2].pixelFormat = .r32Uint
        rpd.colorAttachments[2].writeMask = []
    }

    let pNaive1 = MTLRenderPassDescriptor()
    pNaive1.colorAttachments[0].texture = gbNorm
    pNaive1.colorAttachments[0].loadAction = .dontCare
    pNaive1.colorAttachments[0].storeAction = .store
    pNaive1.colorAttachments[1].texture = gbAlb
    pNaive1.colorAttachments[1].loadAction = .dontCare
    pNaive1.colorAttachments[1].storeAction = .store

    let pNaive2 = MTLRenderPassDescriptor()
    pNaive2.colorAttachments[0].texture = outNaive
    pNaive2.colorAttachments[0].loadAction = .dontCare
    pNaive2.colorAttachments[0].storeAction = .store

    let pCompact1 = MTLRenderPassDescriptor()
    pCompact1.colorAttachments[0].texture = cmpNorm
    pCompact1.colorAttachments[0].loadAction = .dontCare
    pCompact1.colorAttachments[0].storeAction = .store
    pCompact1.colorAttachments[1].texture = cmpAlb
    pCompact1.colorAttachments[1].loadAction = .dontCare
    pCompact1.colorAttachments[1].storeAction = .store

    let pCompact2 = MTLRenderPassDescriptor()
    pCompact2.colorAttachments[0].texture = outCompact
    pCompact2.colorAttachments[0].loadAction = .dontCare
    pCompact2.colorAttachments[0].storeAction = .store

    let pTbdr = MTLRenderPassDescriptor()
    pTbdr.colorAttachments[0].texture = outTbdr
    pTbdr.colorAttachments[0].loadAction = .dontCare
    pTbdr.colorAttachments[0].storeAction = .store
    pTbdr.colorAttachments[1].texture = mlC1
    pTbdr.colorAttachments[1].loadAction = .dontCare
    pTbdr.colorAttachments[1].storeAction = .dontCare
    pTbdr.colorAttachments[2].texture = mlC2
    pTbdr.colorAttachments[2].loadAction = .dontCare
    pTbdr.colorAttachments[2].storeAction = .dontCare

    let tNaive = benchCB { cb in
        let e1 = cb.makeRenderCommandEncoder(descriptor: pNaive1)!
        e1.setRenderPipelineState(naiveGbPSO)
        e1.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        e1.endEncoding()
        let e2 = cb.makeRenderCommandEncoder(descriptor: pNaive2)!
        e2.setRenderPipelineState(naiveLitPSO)
        e2.setFragmentTexture(gbNorm, index: 0)
        e2.setFragmentTexture(gbAlb, index: 1)
        e2.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        e2.endEncoding()
    }
    let tCompact = benchCB { cb in
        let e1 = cb.makeRenderCommandEncoder(descriptor: pCompact1)!
        e1.setRenderPipelineState(compactGbPSO)
        e1.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        e1.endEncoding()
        let e2 = cb.makeRenderCommandEncoder(descriptor: pCompact2)!
        e2.setRenderPipelineState(compactLitPSO)
        e2.setFragmentTexture(cmpNorm, index: 0)
        e2.setFragmentTexture(cmpAlb, index: 1)
        e2.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        e2.endEncoding()
    }
    let tTbdr = benchCB { cb in
        let e = cb.makeRenderCommandEncoder(descriptor: pTbdr)!
        e.setRenderPipelineState(tbdrGbPSO)
        e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        e.setRenderPipelineState(tbdrLitPSO)
        e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        e.endEncoding()
    }

    let pxNaive = readbackRGBA8(outNaive)
    let diffCompact = maxChannelDiff(pxNaive, readbackRGBA8(outCompact))
    let diffTbdr = maxChannelDiff(pxNaive, readbackRGBA8(outTbdr))
    guard diffCompact <= 2 && diffTbdr <= 2 else {
        fputs("FAIL: deferred max pixel diff vs naive: compact=\(diffCompact) tbdr=\(diffTbdr) (> 2/255)\n", stderr)
        exit(1)
    }
    let tag = (tNaive.usedWallClock || tCompact.usedWallClock || tTbdr.usedWallClock) ? "wall" : "gpu"
    print("[BENCH 1: Deferred \(W)x\(H)] (\(tag), identical depth-less setup, maxDiff compact=\(diffCompact)/255 tbdr=\(diffTbdr)/255)")
    print("  1) naive 2-pass RGBA32F DRAM (32 B/px):    best=\(fmt(tNaive.bestSec * 1e3)) ms  median=\(fmt(tNaive.medianSec * 1e3)) ms")
    print("  2) compact 2-pass R32U x2 DRAM (8 B/px):   best=\(fmt(tCompact.bestSec * 1e3)) ms  median=\(fmt(tCompact.medianSec * 1e3)) ms  [vs naive: best=\(fmt(tNaive.bestSec / tCompact.bestSec, 2))x, med=\(fmt(tNaive.medianSec / tCompact.medianSec, 2))x]")
    print("  3) TBDR 1-pass R32U x2 memoryless (0 B/px): best=\(fmt(tTbdr.bestSec * 1e3)) ms  median=\(fmt(tTbdr.medianSec * 1e3)) ms  [vs naive: \(fmt(tNaive.medianSec / tTbdr.medianSec, 2))x med; vs compact: \(fmt(tCompact.medianSec / tTbdr.medianSec, 2))x med]")
}

// 2. 8x fullscreen overdraw: discard_fragment (f32) vs early_fragment_tests (f16), front-to-back
do {
    let outDiscard = makeTex2D(W, H, format: .rgba8Unorm, usage: [.renderTarget], storage: .private)
    let outEarlyZ = makeTex2D(W, H, format: .rgba8Unorm, usage: [.renderTarget], storage: .private)
    let mlDepth = makeTex2D(W, H, format: .depth32Float, usage: [.renderTarget], storage: .memoryless)

    let dsd = MTLDepthStencilDescriptor()
    dsd.depthCompareFunction = .lessEqual
    dsd.isDepthWriteEnabled = true
    let dss = device.makeDepthStencilState(descriptor: dsd)!

    let discardPSO = makeRenderPSO("overdraw_discard") { rpd in
        rpd.vertexFunction = fsDepthVert
        rpd.fragmentFunction = libFast.makeFunction(name: "overdraw_discard_frag")
        rpd.colorAttachments[0].pixelFormat = .rgba8Unorm
        rpd.depthAttachmentPixelFormat = .depth32Float
    }
    let earlyPSO = makeRenderPSO("overdraw_earlyz") { rpd in
        rpd.vertexFunction = fsDepthVert
        rpd.fragmentFunction = libFast.makeFunction(name: "overdraw_earlyz_frag")
        rpd.colorAttachments[0].pixelFormat = .rgba8Unorm
        rpd.depthAttachmentPixelFormat = .depth32Float
    }

    func makePass(_ target: MTLTexture) -> MTLRenderPassDescriptor {
        let p = MTLRenderPassDescriptor()
        p.colorAttachments[0].texture = target
        p.colorAttachments[0].loadAction = .clear
        p.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        p.colorAttachments[0].storeAction = .store
        p.depthAttachment.texture = mlDepth
        p.depthAttachment.loadAction = .clear
        p.depthAttachment.clearDepth = 1.0
        p.depthAttachment.storeAction = .dontCare
        return p
    }
    let pDiscard = makePass(outDiscard)
    let pEarly = makePass(outEarlyZ)
    var thresh: Float = 1.0

    let tDiscard = benchCB { cb in
        let e = cb.makeRenderCommandEncoder(descriptor: pDiscard)!
        e.setRenderPipelineState(discardPSO)
        e.setDepthStencilState(dss)
        e.setFragmentBytes(&thresh, length: 4, index: 0)
        for layer in 0..<8 {
            var z = 0.1 + Float(layer) * 0.1
            e.setVertexBytes(&z, length: 4, index: 0)
            e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        }
        e.endEncoding()
    }
    let tEarly = benchCB { cb in
        let e = cb.makeRenderCommandEncoder(descriptor: pEarly)!
        e.setRenderPipelineState(earlyPSO)
        e.setDepthStencilState(dss)
        for layer in 0..<8 {
            var z = 0.1 + Float(layer) * 0.1
            e.setVertexBytes(&z, length: 4, index: 0)
            e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        }
        e.endEncoding()
    }

    let diff = maxChannelDiff(readbackRGBA8(outDiscard), readbackRGBA8(outEarlyZ))
    guard diff <= 6 else {
        fputs("FAIL: overdraw discard vs earlyz max pixel diff = \(diff) (> 6/255)\n", stderr)
        exit(1)
    }
    let tag = (tDiscard.usedWallClock || tEarly.usedWallClock) ? "wall" : "gpu"
    print("[BENCH 2: 8x Overdraw \(W)x\(H)] (\(tag), combined f32+discard (0% actual discards, HSR disabled) vs f16+earlyZ, front-to-back .lessEqual, maxDiff=\(diff)/255; note: constant-coefficient affine loop may be folded by Apple's backend)")
    print("  overdraw_discard (f32+discard, 0% drop): best=\(fmt(tDiscard.bestSec * 1e3)) ms  median=\(fmt(tDiscard.medianSec * 1e3)) ms")
    print("  overdraw_earlyz  (f16+earlyZ):           best=\(fmt(tEarly.bestSec * 1e3)) ms  median=\(fmt(tEarly.medianSec * 1e3)) ms  [speedup best=\(fmt(tDiscard.bestSec / tEarly.bestSec, 2))x, med=\(fmt(tDiscard.medianSec / tEarly.medianSec, 2))x]")
}

// 3. fast_math_frag -O0 (safe), -O0 (fast), and -O3 --fast-render (fast) (16-iter loop, 2560x1440)
do {
    let outO0Safe = makeTex2D(W, H, format: .rgba8Unorm, usage: [.renderTarget], storage: .private)
    let outO0 = makeTex2D(W, H, format: .rgba8Unorm, usage: [.renderTarget], storage: .private)
    let outFast = makeTex2D(W, H, format: .rgba8Unorm, usage: [.renderTarget], storage: .private)

    let psoO0Safe = makeRenderPSO("fast_math_O0_safe") { rpd in
        rpd.vertexFunction = libO0Safe.makeFunction(name: "fs_tri_vert")
        rpd.fragmentFunction = libO0Safe.makeFunction(name: "fast_math_frag")
        rpd.colorAttachments[0].pixelFormat = .rgba8Unorm
    }
    let psoO0 = makeRenderPSO("fast_math_O0") { rpd in
        rpd.vertexFunction = libO0.makeFunction(name: "fs_tri_vert")
        rpd.fragmentFunction = libO0.makeFunction(name: "fast_math_frag")
        rpd.colorAttachments[0].pixelFormat = .rgba8Unorm
    }
    let psoFast = makeRenderPSO("fast_math_fast") { rpd in
        rpd.vertexFunction = fsVert
        rpd.fragmentFunction = libFast.makeFunction(name: "fast_math_frag")
        rpd.colorAttachments[0].pixelFormat = .rgba8Unorm
    }

    func makePass(_ target: MTLTexture) -> MTLRenderPassDescriptor {
        let p = MTLRenderPassDescriptor()
        p.colorAttachments[0].texture = target
        p.colorAttachments[0].loadAction = .dontCare
        p.colorAttachments[0].storeAction = .store
        return p
    }
    let pO0Safe = makePass(outO0Safe)
    let pO0 = makePass(outO0)
    let pFast = makePass(outFast)

    let tO0Safe = benchCB { cb in
        let e = cb.makeRenderCommandEncoder(descriptor: pO0Safe)!
        e.setRenderPipelineState(psoO0Safe)
        e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        e.endEncoding()
    }
    let tO0 = benchCB { cb in
        let e = cb.makeRenderCommandEncoder(descriptor: pO0)!
        e.setRenderPipelineState(psoO0)
        e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        e.endEncoding()
    }
    let tFast = benchCB { cb in
        let e = cb.makeRenderCommandEncoder(descriptor: pFast)!
        e.setRenderPipelineState(psoFast)
        e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        e.endEncoding()
    }

    let pxFast = readbackRGBA8(outFast)
    let diffSafe = maxChannelDiff(readbackRGBA8(outO0Safe), pxFast)
    let diffFast = maxChannelDiff(readbackRGBA8(outO0), pxFast)
    guard diffSafe <= 2 && diffFast <= 2 else {
        fputs("FAIL: fast_math max pixel diff vs -O3 --fast-render: O0(safe)=\(diffSafe) O0(fast)=\(diffFast) (> 2/255)\n", stderr)
        exit(1)
    }
    let tag = (tO0Safe.usedWallClock || tO0.usedWallClock || tFast.usedWallClock) ? "wall" : "gpu"
    print("[BENCH 3: fast_math_frag \(W)x\(H)] (\(tag), MTLCompileOptions.mathMode=.fast on both -O0 and -O3 --fast-render plus -O0 .safe baseline; maxDiff safe=\(diffSafe)/255 fast=\(diffFast)/255)")
    print("  -O0 (mathMode=.safe):                    best=\(fmt(tO0Safe.bestSec * 1e3)) ms  median=\(fmt(tO0Safe.medianSec * 1e3)) ms")
    print("  -O0 (mathMode=.fast):                    best=\(fmt(tO0.bestSec * 1e3)) ms  median=\(fmt(tO0.medianSec * 1e3)) ms  [vs safe: \(fmt(tO0Safe.medianSec / tO0.medianSec, 2))x med]")
    print("  -O3 --fast-render (mathMode=.fast):      best=\(fmt(tFast.bestSec * 1e3)) ms  median=\(fmt(tFast.medianSec * 1e3)) ms  [vs O0(fast): \(fmt(tO0.medianSec / tFast.medianSec, 2))x med; vs safe: \(fmt(tO0Safe.medianSec / tFast.medianSec, 2))x med]")
}

// 4. RGBA16Float Lossless vs Lossy compression bandwidth at 5120x2880 (exceeds M3 Ultra's 96 MB SLC)
do {
    let bwW = 5120
    let bwH = 2880
    let midLossless = makeTex2D(bwW, bwH, format: .rgba16Float, usage: [.renderTarget, .shaderRead], storage: .private, compression: .lossless)
    let midLossy = makeTex2D(bwW, bwH, format: .rgba16Float, usage: [.renderTarget, .shaderRead], storage: .private, compression: .lossy)
    let dstLossless = makeTex2D(bwW, bwH, format: .rgba8Unorm, usage: [.renderTarget], storage: .private)
    let dstLossy = makeTex2D(bwW, bwH, format: .rgba8Unorm, usage: [.renderTarget], storage: .private)

    let fillPSO = makeRenderPSO("fill_rgba16") { rpd in
        rpd.vertexFunction = fsVert
        rpd.fragmentFunction = bwHelperLib.makeFunction(name: "fill_rgba16_frag")
        rpd.colorAttachments[0].pixelFormat = .rgba16Float
    }
    let copyPSO = makeRenderPSO("copy_rgba16") { rpd in
        rpd.vertexFunction = fsVert
        rpd.fragmentFunction = bwHelperLib.makeFunction(name: "copy_rgba16_frag")
        rpd.colorAttachments[0].pixelFormat = .rgba8Unorm
    }

    func runCompression(_ mid: MTLTexture, _ dst: MTLTexture) -> TimingStats {
        let p1 = MTLRenderPassDescriptor()
        p1.colorAttachments[0].texture = mid
        p1.colorAttachments[0].loadAction = .dontCare
        p1.colorAttachments[0].storeAction = .store
        let p2 = MTLRenderPassDescriptor()
        p2.colorAttachments[0].texture = dst
        p2.colorAttachments[0].loadAction = .dontCare
        p2.colorAttachments[0].storeAction = .store
        return benchCB { cb in
            let e1 = cb.makeRenderCommandEncoder(descriptor: p1)!
            e1.setRenderPipelineState(fillPSO)
            e1.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            e1.endEncoding()
            let e2 = cb.makeRenderCommandEncoder(descriptor: p2)!
            e2.setRenderPipelineState(copyPSO)
            e2.setFragmentTexture(mid, index: 0)
            e2.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
            e2.endEncoding()
        }
    }

    let tLL = runCompression(midLossless, dstLossless)
    let tLY = runCompression(midLossy, dstLossy)
    let pxLL = readbackRGBA8(dstLossless)
    let pxLY = readbackRGBA8(dstLossy)
    let diff = maxChannelDiff(pxLL, pxLY)
    // Logical uncompressed bytes: write RGBA16F (8B) + read RGBA16F (8B) + write RGBA8 (4B) = 20B/px
    let logicalBytes = Double(bwW * bwH * 20)
    let bwLL = logicalBytes / 1e9 / tLL.bestSec
    let bwLY = logicalBytes / 1e9 / tLY.bestSec
    var lossyActive = false
    if #available(macOS 12.5, *) {
        lossyActive = (midLossy.compressionType == .lossy)
    }
    let tag = (tLL.usedWallClock || tLY.usedWallClock) ? "wall" : "gpu"
    print("[BENCH 4: RGBA16F Compression \(bwW)x\(bwH) (exceeds 96 MB SLC)] (\(tag), workingSet=177 MB, lossyActive=\(lossyActive), maxDiff=\(diff)/255)")
    print("  Lossless (write+read):                   best=\(fmt(tLL.bestSec * 1e3)) ms  median=\(fmt(tLL.medianSec * 1e3)) ms  (\(fmt(bwLL, 1)) eff GB/s)")
    print("  Lossy    (write+read):                   best=\(fmt(tLY.bestSec * 1e3)) ms  median=\(fmt(tLY.medianSec * 1e3)) ms  (\(fmt(bwLY, 1)) eff GB/s)  [speedup best=\(fmt(tLL.bestSec / tLY.bestSec, 2))x, med=\(fmt(tLL.medianSec / tLY.medianSec, 2))x]")
}

// 5. Classic MTLCommandBuffer vs Metal 4 MTL4CommandQueue (32-draw render pass)
do {
    let outClassic = makeTex2D(W, H, format: .rgba8Unorm, usage: [.renderTarget], storage: .private)
    let drawPSO = makeRenderPSO("draw32") { rpd in
        rpd.vertexFunction = fsVert
        rpd.fragmentFunction = libFast.makeFunction(name: "overdraw_earlyz_frag")
        rpd.colorAttachments[0].pixelFormat = .rgba8Unorm
    }
    let pClassic = MTLRenderPassDescriptor()
    pClassic.colorAttachments[0].texture = outClassic
    pClassic.colorAttachments[0].loadAction = .clear
    pClassic.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
    pClassic.colorAttachments[0].storeAction = .store

    func runOnceClassic() -> (cpuSec: Double, gpuSec: Double, wallSec: Double) {
        let t0 = CFAbsoluteTimeGetCurrent()
        let cb = queue.makeCommandBuffer()!
        let e = cb.makeRenderCommandEncoder(descriptor: pClassic)!
        e.setRenderPipelineState(drawPSO)
        for _ in 0..<32 {
            e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        }
        e.endEncoding()
        cb.commit()
        let tEnc = CFAbsoluteTimeGetCurrent()
        cb.waitUntilCompleted()
        let t1 = CFAbsoluteTimeGetCurrent()
        if let err = cb.error {
            fputs("Classic 32-draw GPU error: \(err)\n", stderr)
            exit(1)
        }
        return (max(tEnc - t0, 1e-9), cb.gpuEndTime - cb.gpuStartTime, max(t1 - t0, 1e-9))
    }
    for _ in 0..<warmupIters { _ = runOnceClassic() }
    var cCpu: [Double] = [], cGpu: [Double] = [], cWall: [Double] = []
    for _ in 0..<benchIters {
        let r = runOnceClassic()
        cCpu.append(r.cpuSec)
        if r.gpuSec > 0.0 { cGpu.append(r.gpuSec) } else { cWall.append(r.wallSec) }
    }
    let tClassicCpu = summarize(cCpu, usedWall: true)
    let tClassicGpu = !cGpu.isEmpty ? summarize(cGpu, usedWall: false) : summarize(cWall, usedWall: true)

    let hsrNote = "32 opaque fullscreen triangles with no depth trigger TBDR HSR on 31/32 draws (measures queue/command overhead)"
    if #available(macOS 26.0, *), hasMetal4 {
        let outM4 = makeTex2D(W, H, format: .rgba8Unorm, usage: [.renderTarget], storage: .private)
        let q4 = device.makeMTL4CommandQueue()!
        let alloc = device.makeCommandAllocator()!
        let cb4 = device.makeCommandBuffer()!
        let rsDesc = MTLResidencySetDescriptor()
        rsDesc.initialCapacity = 2
        let rs = try! device.makeResidencySet(descriptor: rsDesc)
        rs.addAllocation(outM4)
        rs.commit()

        let p4 = MTL4RenderPassDescriptor()
        p4.colorAttachments[0].texture = outM4
        p4.colorAttachments[0].loadAction = .clear
        p4.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        p4.colorAttachments[0].storeAction = .store

        func runOnceM4() -> (cpuSec: Double, gpuSec: Double, wallSec: Double) {
            let box = FeedbackBox()
            let sem = DispatchSemaphore(value: 0)
            let opts = MTL4CommitOptions()
            opts.addFeedbackHandler { fb in
                box.error = fb.error
                box.gpuDt = fb.gpuEndTime - fb.gpuStartTime
                sem.signal()
            }
            let t0 = CFAbsoluteTimeGetCurrent()
            alloc.reset()
            cb4.beginCommandBuffer(allocator: alloc)
            cb4.useResidencySet(rs)
            let e = cb4.makeRenderCommandEncoder(descriptor: p4)!
            e.setRenderPipelineState(drawPSO)
            for _ in 0..<32 {
                e.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: 3)
            }
            e.endEncoding()
            cb4.endCommandBuffer()
            q4.commit([cb4], options: opts)
            let tEnc = CFAbsoluteTimeGetCurrent()
            sem.wait()
            let t1 = CFAbsoluteTimeGetCurrent()
            if let err = box.error {
                fputs("Metal 4 commit error: \(err)\n", stderr)
                exit(1)
            }
            return (max(tEnc - t0, 1e-9), box.gpuDt, max(t1 - t0, 1e-9))
        }

        for _ in 0..<warmupIters { _ = runOnceM4() }
        var mCpu: [Double] = [], mGpu: [Double] = [], mWall: [Double] = []
        for _ in 0..<benchIters {
            let r = runOnceM4()
            mCpu.append(r.cpuSec)
            if r.gpuSec > 0.0 { mGpu.append(r.gpuSec) } else { mWall.append(r.wallSec) }
        }
        let tM4Cpu = summarize(mCpu, usedWall: true)
        let tM4Gpu = !mGpu.isEmpty ? summarize(mGpu, usedWall: false) : summarize(mWall, usedWall: true)
        let diff = maxChannelDiff(readbackRGBA8(outClassic), readbackRGBA8(outM4))
        guard diff == 0 else {
            fputs("FAIL: Classic vs Metal 4 32-draw render diff = \(diff)\n", stderr)
            exit(1)
        }
        let tag = (tClassicGpu.usedWallClock || tM4Gpu.usedWallClock) ? "wall" : "gpu"
        print("[BENCH 5: 32-Draw Pass \(W)x\(H)] (\(tag), exact match diff=0; \(hsrNote))")
        print("  Classic MTLCommandBuffer CPU encode:     best=\(fmt(tClassicCpu.bestSec * 1e6, 1)) us  median=\(fmt(tClassicCpu.medianSec * 1e6, 1)) us")
        print("  Metal 4 MTL4CommandQueue CPU encode:     best=\(fmt(tM4Cpu.bestSec * 1e6, 1)) us  median=\(fmt(tM4Cpu.medianSec * 1e6, 1)) us  [speedup med=\(fmt(tClassicCpu.medianSec / tM4Cpu.medianSec, 2))x]")
        print("  Classic MTLCommandBuffer GPU (\(tag)):      best=\(fmt(tClassicGpu.bestSec * 1e3)) ms  median=\(fmt(tClassicGpu.medianSec * 1e3)) ms")
        print("  Metal 4 MTL4CommandQueue GPU (\(tag)):      best=\(fmt(tM4Gpu.bestSec * 1e3)) ms  median=\(fmt(tM4Gpu.medianSec * 1e3)) ms  [speedup med=\(fmt(tClassicGpu.medianSec / tM4Gpu.medianSec, 2))x]")
    } else {
        let tag = tClassicGpu.usedWallClock ? "wall" : "gpu"
        print("[BENCH 5: 32-Draw Pass \(W)x\(H)] (Classic only; Metal 4 requires macOS 26.0+ & MTLGPUFamilyMetal4; \(hsrNote))")
        print("  Classic MTLCommandBuffer CPU encode:     best=\(fmt(tClassicCpu.bestSec * 1e6, 1)) us  median=\(fmt(tClassicCpu.medianSec * 1e6, 1)) us")
        print("  Classic MTLCommandBuffer GPU (\(tag)):      best=\(fmt(tClassicGpu.bestSec * 1e3)) ms  median=\(fmt(tClassicGpu.medianSec * 1e3)) ms")
    }
}

print("All fast_rendering_tbdr benchmark correctness checks passed.")
