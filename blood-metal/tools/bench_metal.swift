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
let shaderPath = "examples/bandwidth_opt.blood"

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

func compileMSL(_ source: String, label: String) -> MTLLibrary {
    let opts = MTLCompileOptions()
    opts.languageVersion = .version3_2
    do {
        return try device.makeLibrary(source: source, options: opts)
    } catch {
        fputs("Metal compiler rejected \(label):\n\(error)\n--- MSL ---\n\(source)\n", stderr)
        exit(1)
    }
}

func makePSO(_ lib: MTLLibrary, _ name: String) -> MTLComputePipelineState {
    guard let fn = lib.makeFunction(name: name) else {
        fputs("missing Metal kernel '\(name)'\n", stderr)
        exit(1)
    }
    do {
        return try device.makeComputePipelineState(function: fn)
    } catch {
        fputs("failed to build pipeline for '\(name)': \(error)\n", stderr)
        exit(1)
    }
}

// High-entropy deterministic GPU RNG (SplitMix32-style finalizer) filling private
// buffers with strictly positive floats in [0.25, 1.25) so DRAM cannot zero-page
// compress them and sums stay well-conditioned against FMA rounding differences.
let rngSource = """
#include <metal_stdlib>
using namespace metal;

kernel void fill_rng_f32(device float* dst [[buffer(0)]],
                         constant uint& count [[buffer(1)]],
                         constant uint& seed [[buffer(2)]],
                         uint tid [[thread_position_in_grid]]) {
    if (tid >= count) return;
    uint x = tid * 0x9E3779B9u + seed * 0x85EBCA6Bu + 0x243F6A88u;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    dst[tid] = 0.25f + float(x & 0xFFFFFFu) * (1.0f / 16777216.0f);
}
"""
let rngLib = compileMSL(rngSource, label: "fill_rng_f32")
let rngPSO = makePSO(rngLib, "fill_rng_f32")

func makePrivateFilledBuffer(floatCount: Int, seed: UInt32) -> MTLBuffer {
    let bytes = floatCount * MemoryLayout<Float>.stride
    guard let buf = device.makeBuffer(length: bytes, options: .storageModePrivate) else {
        fputs("failed to allocate \(bytes)-byte private buffer\n", stderr)
        exit(1)
    }
    var countU32 = UInt32(floatCount)
    var seedU32 = seed
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(rngPSO)
    enc.setBuffer(buf, offset: 0, index: 0)
    enc.setBytes(&countU32, length: 4, index: 1)
    enc.setBytes(&seedU32, length: 4, index: 2)
    let tg = min(256, rngPSO.maxTotalThreadsPerThreadgroup)
    let groups = (floatCount + tg - 1) / tg
    enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    if let err = cb.error {
        fputs("GPU RNG fill failed: \(err)\n", stderr)
        exit(1)
    }
    return buf
}

func makePrivateBuffer(bytes: Int) -> MTLBuffer {
    guard let buf = device.makeBuffer(length: bytes, options: .storageModePrivate) else {
        fputs("failed to allocate \(bytes)-byte private buffer\n", stderr)
        exit(1)
    }
    return buf
}

func readbackBuffer(_ src: MTLBuffer, offset: Int = 0, bytes: Int? = nil) -> MTLBuffer {
    let len = bytes ?? (src.length - offset)
    guard let dst = device.makeBuffer(length: len, options: .storageModeShared) else {
        fputs("failed to allocate \(len)-byte readback buffer\n", stderr)
        exit(1)
    }
    let cb = queue.makeCommandBuffer()!
    let blit = cb.makeBlitCommandEncoder()!
    blit.copy(from: src, sourceOffset: offset, to: dst, destinationOffset: 0, size: len)
    blit.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    if let err = cb.error {
        fputs("GPU blit readback failed: \(err)\n", stderr)
        exit(1)
    }
    return dst
}

struct TimingResult {
    let bestSec: Double
    let usedWallClock: Bool
}

func benchKernel(warmup: Int = 3, iters: Int = 10, encode: (MTLComputeCommandEncoder) -> Void) -> TimingResult {
    for _ in 0..<warmup {
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        encode(enc)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let err = cb.error {
            fputs("GPU warmup error: \(err)\n", stderr)
            exit(1)
        }
    }
    var best = Double.greatestFiniteMagnitude
    var usedWall = false
    for _ in 0..<iters {
        let t0 = CFAbsoluteTimeGetCurrent()
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        encode(enc)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        let t1 = CFAbsoluteTimeGetCurrent()
        if let err = cb.error {
            fputs("GPU timed error: \(err)\n", stderr)
            exit(1)
        }
        let gpuDt = cb.gpuEndTime - cb.gpuStartTime
        if gpuDt > 0.0 {
            if gpuDt < best { best = gpuDt }
        } else {
            usedWall = true
            let wallDt = max(t1 - t0, 1e-9)
            if wallDt < best { best = wallDt }
        }
    }
    return TimingResult(bestSec: best, usedWallClock: usedWall)
}

func fmt(_ v: Double, _ digits: Int = 3) -> String {
    String(format: "%.\(digits)f", v)
}

print("Metal device: \(device.name) (arch: \(device.architecture.name))")

// 1. Compile examples/bandwidth_opt.blood at -O0, -O2 --chip m3-ultra, -O3 --chip m3-ultra
let mslO0 = mustRun(["compile", shaderPath, "--std", "metal3.2", "-O0"])
let mslO2 = mustRun(["compile", shaderPath, "--std", "metal3.2", "-O2", "--chip", "m3-ultra"])
let mslO3 = mustRun(["compile", shaderPath, "--std", "metal3.2", "-O3", "--chip", "m3-ultra"])

let requiredO3Tokens = ["__restrict", "#pragma clang loop", "_bm_li_", "::metal::fma"]
for tok in requiredO3Tokens {
    guard mslO3.contains(tok) else {
        fputs("FAIL: expected '\(tok)' in -O3 MSL for \(shaderPath)\n", stderr)
        exit(1)
    }
}
guard !mslO3.contains("dead_k") else {
    fputs("FAIL: expected 'dead_k' to be pruned from -O3 MSL for \(shaderPath)\n", stderr)
    exit(1)
}
print("[MSL OK] -O3 contains \(requiredO3Tokens.joined(separator: ", ")) and prunes dead_k")

let libO0 = compileMSL(mslO0, label: "\(shaderPath) -O0")
let libO2 = compileMSL(mslO2, label: "\(shaderPath) -O2")
let libO3 = compileMSL(mslO3, label: "\(shaderPath) -O3")

// 2. Verify `blood-metal analyze`
let analyzeOut = mustRun(["analyze", shaderPath, "--chip", "m3-ultra"])
let analyzeLines = analyzeOut.split(separator: "\n", omittingEmptySubsequences: false)
let nonEmptyAnalyze = analyzeLines.filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
guard !nonEmptyAnalyze.isEmpty else {
    fputs("FAIL: `blood-metal analyze` returned empty output\n", stderr)
    exit(1)
}
print("[ANALYZE OK] \(shaderPath) --chip m3-ultra (\(nonEmptyAnalyze.count) lines):")
for line in nonEmptyAnalyze.prefix(12) {
    print("  \(line)")
}
if nonEmptyAnalyze.count > 12 {
    print("  ... (\(nonEmptyAnalyze.count - 12) more lines)")
}

// 3. Benchmark 1: weighted_dot_hoist (n = 131072 float4 output threads, 64 float4 reads each)
do {
    let n = 131_072
    let kLen = 64
    let aBuf = makePrivateFilledBuffer(floatCount: n * kLen * 4, seed: 101)
    let wBuf = makePrivateFilledBuffer(floatCount: kLen * 4, seed: 202)
    let biasBuf = makePrivateFilledBuffer(floatCount: 4, seed: 303)
    let outBytes = n * 4 * MemoryLayout<Float>.stride
    let outO0 = makePrivateBuffer(bytes: outBytes)
    let outO2 = makePrivateBuffer(bytes: outBytes)
    let outO3 = makePrivateBuffer(bytes: outBytes)

    let psoO0 = makePSO(libO0, "weighted_dot_hoist")
    let psoO2 = makePSO(libO2, "weighted_dot_hoist")
    let psoO3 = makePSO(libO3, "weighted_dot_hoist")

    func runDot(_ pso: MTLComputePipelineState, _ out: MTLBuffer) -> TimingResult {
        let tg = min(256, pso.maxTotalThreadsPerThreadgroup)
        let groups = n / tg
        return benchKernel { enc in
            enc.setComputePipelineState(pso)
            enc.setBuffer(aBuf, offset: 0, index: 0)
            enc.setBuffer(wBuf, offset: 0, index: 1)
            enc.setBuffer(biasBuf, offset: 0, index: 2)
            enc.setBuffer(out, offset: 0, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
        }
    }

    let t0 = runDot(psoO0, outO0)
    let t2 = runDot(psoO2, outO2)
    let t3 = runDot(psoO3, outO3)

    let r0 = readbackBuffer(outO0)
    let r2 = readbackBuffer(outO2)
    let r3 = readbackBuffer(outO3)
    let p0 = r0.contents().bindMemory(to: Float.self, capacity: n * 4)
    let p2 = r2.contents().bindMemory(to: Float.self, capacity: n * 4)
    let p3 = r3.contents().bindMemory(to: Float.self, capacity: n * 4)
    var maxRelO2: Float = 0
    var maxRelO3: Float = 0
    for i in 0..<(n * 4) {
        let ref = p0[i]
        let denom = max(abs(ref), 1e-6)
        let rel2 = abs(p2[i] - ref) / denom
        let rel3 = abs(p3[i] - ref) / denom
        if rel2 > maxRelO2 { maxRelO2 = rel2 }
        if rel3 > maxRelO3 { maxRelO3 = rel3 }
        if rel2 > 1e-2 || rel2.isNaN {
            fputs("FAIL: weighted_dot_hoist -O2 mismatch at \(i): -O0=\(ref) -O2=\(p2[i]) rel=\(rel2)\n", stderr)
            exit(1)
        }
        if rel3 > 1e-2 || rel3.isNaN {
            fputs("FAIL: weighted_dot_hoist -O3 mismatch at \(i): -O0=\(ref) -O3=\(p3[i]) rel=\(rel3)\n", stderr)
            exit(1)
        }
    }

    // Bytes streamed from/to DRAM: a (134.2 MB) + out (2.1 MB)
    let totalBytes = Double(n * kLen * 4 * 4 + outBytes)
    let bw0 = totalBytes / 1e9 / t0.bestSec
    let bw2 = totalBytes / 1e9 / t2.bestSec
    let bw3 = totalBytes / 1e9 / t3.bestSec
    let speedup = t0.bestSec / t3.bestSec
    let tag = (t0.usedWallClock || t2.usedWallClock || t3.usedWallClock) ? "wall" : "gpu"
    print("[BENCH weighted_dot_hoist] (\(tag), \(fmt(totalBytes / 1e6, 1)) MB, best-of-10, maxRel O2=\(String(format: "%.2e", maxRelO2)) O3=\(String(format: "%.2e", maxRelO3)))")
    print("  -O0: \(fmt(t0.bestSec * 1e3)) ms (\(fmt(bw0, 1)) GB/s)")
    print("  -O2: \(fmt(t2.bestSec * 1e3)) ms (\(fmt(bw2, 1)) GB/s)")
    print("  -O3: \(fmt(t3.bestSec * 1e3)) ms (\(fmt(bw3, 1)) GB/s)  [speedup vs -O0: \(fmt(speedup, 2))x]")
}

// 4. Benchmark 2: saxpy_opt (n = 262144 threads, 1,048,576 floats)
do {
    let n = 262_144
    let count = n * 4
    let bytes = count * MemoryLayout<Float>.stride
    let xBuf = makePrivateFilledBuffer(floatCount: count, seed: 404)
    let yBuf = makePrivateFilledBuffer(floatCount: count, seed: 505)
    let wBuf = makePrivateFilledBuffer(floatCount: 16, seed: 606)
    var scale: Float = 1.75
    let outO0 = makePrivateBuffer(bytes: bytes)
    let outO2 = makePrivateBuffer(bytes: bytes)
    let outO3 = makePrivateBuffer(bytes: bytes)

    let psoO0 = makePSO(libO0, "saxpy_opt")
    let psoO2 = makePSO(libO2, "saxpy_opt")
    let psoO3 = makePSO(libO3, "saxpy_opt")

    func runSaxpy(_ pso: MTLComputePipelineState, _ out: MTLBuffer) -> TimingResult {
        let tg = min(256, pso.maxTotalThreadsPerThreadgroup)
        let groups = n / tg
        return benchKernel { enc in
            enc.setComputePipelineState(pso)
            enc.setBuffer(xBuf, offset: 0, index: 0)
            enc.setBuffer(yBuf, offset: 0, index: 1)
            enc.setBytes(&scale, length: 4, index: 2)
            enc.setBuffer(wBuf, offset: 0, index: 3)
            enc.setBuffer(out, offset: 0, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
        }
    }

    let t0 = runSaxpy(psoO0, outO0)
    let t2 = runSaxpy(psoO2, outO2)
    let t3 = runSaxpy(psoO3, outO3)

    let r0 = readbackBuffer(outO0)
    let r2 = readbackBuffer(outO2)
    let r3 = readbackBuffer(outO3)
    let p0 = r0.contents().bindMemory(to: Float.self, capacity: count)
    let p2 = r2.contents().bindMemory(to: Float.self, capacity: count)
    let p3 = r3.contents().bindMemory(to: Float.self, capacity: count)
    var maxDiffO2: Float = 0
    var maxDiffO3: Float = 0
    for i in 0..<count {
        let ref = p0[i]
        let d2 = abs(p2[i] - ref)
        let d3 = abs(p3[i] - ref)
        if d2 > maxDiffO2 { maxDiffO2 = d2 }
        if d3 > maxDiffO3 { maxDiffO3 = d3 }
        if d2 > 1e-3 || d2.isNaN {
            fputs("FAIL: saxpy_opt -O2 mismatch at \(i): -O0=\(ref) -O2=\(p2[i])\n", stderr)
            exit(1)
        }
        if d3 > 1e-3 || d3.isNaN {
            fputs("FAIL: saxpy_opt -O3 mismatch at \(i): -O0=\(ref) -O3=\(p3[i])\n", stderr)
            exit(1)
        }
    }

    let totalBytes = Double(bytes * 3)
    let tag = (t0.usedWallClock || t2.usedWallClock || t3.usedWallClock) ? "wall" : "gpu"
    print("[BENCH saxpy_opt] (\(tag), \(count) floats, best-of-10, maxDiff O2=\(String(format: "%.2e", maxDiffO2)) O3=\(String(format: "%.2e", maxDiffO3)))")
    print("  -O0: \(fmt(t0.bestSec * 1e3)) ms (\(fmt(totalBytes / 1e9 / t0.bestSec, 1)) GB/s)")
    print("  -O2: \(fmt(t2.bestSec * 1e3)) ms (\(fmt(totalBytes / 1e9 / t2.bestSec, 1)) GB/s)")
    print("  -O3: \(fmt(t3.bestSec * 1e3)) ms (\(fmt(totalBytes / 1e9 / t3.bestSec, 1)) GB/s)")
}

// 5. Benchmark 3: transpose_naive vs transpose_tiled (4096x4096 float = 64 MiB each, 16x16 TG)
do {
    let dim = 4096
    var dimU32 = UInt32(dim)
    let count = dim * dim
    let bytes = count * MemoryLayout<Float>.stride
    let srcBuf = makePrivateFilledBuffer(floatCount: count, seed: 707)
    let dstNaive = makePrivateBuffer(bytes: bytes)
    let dstTiled = makePrivateBuffer(bytes: bytes)

    let psoNaive = makePSO(libO3, "transpose_naive")
    let psoTiled = makePSO(libO3, "transpose_tiled")
    let grid = MTLSize(width: dim / 16, height: dim / 16, depth: 1)
    let tg = MTLSize(width: 16, height: 16, depth: 1)

    let tNaive = benchKernel { enc in
        enc.setComputePipelineState(psoNaive)
        enc.setBuffer(srcBuf, offset: 0, index: 0)
        enc.setBuffer(dstNaive, offset: 0, index: 1)
        enc.setBytes(&dimU32, length: 4, index: 2)
        enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
    }
    let tTiled = benchKernel { enc in
        enc.setComputePipelineState(psoTiled)
        enc.setBuffer(srcBuf, offset: 0, index: 0)
        enc.setBuffer(dstTiled, offset: 0, index: 1)
        enc.setBytes(&dimU32, length: 4, index: 2)
        enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
    }

    // Verify exact bitwise equality across a full readback plus spot-check transpose mapping.
    let rNaive = readbackBuffer(dstNaive)
    let rTiled = readbackBuffer(dstTiled)
    if memcmp(rNaive.contents(), rTiled.contents(), bytes) != 0 {
        let pn = rNaive.contents().bindMemory(to: Float.self, capacity: count)
        let pt = rTiled.contents().bindMemory(to: Float.self, capacity: count)
        for i in 0..<count {
            if pn[i].bitPattern != pt[i].bitPattern {
                fputs("FAIL: transpose_naive vs transpose_tiled bitwise mismatch at \(i) (r=\(i / dim), c=\(i % dim)): \(pn[i].bitPattern) vs \(pt[i].bitPattern)\n", stderr)
                exit(1)
            }
        }
        exit(1)
    }
    // Spot-check transpose coordinates against src to guard against trivial zero buffers.
    let rSrc = readbackBuffer(srcBuf)
    let ps = rSrc.contents().bindMemory(to: Float.self, capacity: count)
    let pt = rTiled.contents().bindMemory(to: Float.self, capacity: count)
    let coords = [(0, 0), (0, 1), (1, 0), (17, 42), (42, 17), (1023, 2048), (4095, 4094), (4095, 4095)]
    for (r, c) in coords {
        let expected = ps[c * dim + r].bitPattern
        let actual = pt[r * dim + c].bitPattern
        guard expected == actual && expected != 0 else {
            fputs("FAIL: transpose spot-check (\(r), \(c)) mismatch: expected \(expected), got \(actual)\n", stderr)
            exit(1)
        }
    }

    let totalBytes = Double(bytes * 2)
    let bwNaive = totalBytes / 1e9 / tNaive.bestSec
    let bwTiled = totalBytes / 1e9 / tTiled.bestSec
    let tag = (tNaive.usedWallClock || tTiled.usedWallClock) ? "wall" : "gpu"
    print("[BENCH transpose 4096x4096] (\(tag), \(fmt(totalBytes / 1e6, 1)) MB moved, best-of-10, exact bitwise match)")
    print("  transpose_naive: \(fmt(tNaive.bestSec * 1e3)) ms (\(fmt(bwNaive, 1)) GB/s)")
    print("  transpose_tiled: \(fmt(tTiled.bestSec * 1e3)) ms (\(fmt(bwTiled, 1)) GB/s)  [speedup: \(fmt(tNaive.bestSec / tTiled.bestSec, 2))x]")
}

print("All bandwidth_opt benchmark correctness checks passed.")
