#!/usr/bin/env swift
import Foundation
import Metal
import simd

// Phase 0 Apple Silicon hardware microbenchmarks for blood-metal-graph cost calibration.
// Run with: xcrun swift blood-metal/tools/bench_graph_probes.swift [--probe 1|2|3|all]
//   [--skip-atomic-wait]

guard let device = MTLCreateSystemDefaultDevice() else {
    fputs("error: no Metal device available\n", stderr)
    exit(1)
}
guard let classicQueue = device.makeCommandQueue() else {
    fputs("error: failed to create classic MTLCommandQueue\n", stderr)
    exit(1)
}

var selectedProbe = "all"
var skipAtomicWait = false
do {
    var i = 1
    while i < CommandLine.arguments.count {
        let arg = CommandLine.arguments[i]
        if arg == "--probe", i + 1 < CommandLine.arguments.count {
            selectedProbe = CommandLine.arguments[i + 1]
            i += 2
        } else if arg == "--skip-atomic-wait" {
            skipAtomicWait = true
            i += 1
        } else {
            fputs("usage: xcrun swift bench_graph_probes.swift [--probe 1|2|3|all] [--skip-atomic-wait]\n", stderr)
            exit(1)
        }
    }
}

func fmt(_ v: Double, _ digits: Int = 2) -> String {
    String(format: "%.\(digits)f", v)
}

func padL(_ s: String, _ w: Int) -> String {
    s.count >= w ? s : String(repeating: " ", count: w - s.count) + s
}

func padR(_ s: String, _ w: Int) -> String {
    s.count >= w ? s : s + String(repeating: " ", count: w - s.count)
}

struct TimingStats {
    let bestSec: Double
    let medianSec: Double
    let minUs: Double
    let medianUs: Double
}

func summarize(_ samples: [Double]) -> TimingStats? {
    guard !samples.isEmpty else { return nil }
    let sorted = samples.sorted()
    let best = sorted[0]
    let mid = sorted.count / 2
    let med = sorted.count % 2 == 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid])
    return TimingStats(bestSec: best, medianSec: med, minUs: best * 1e6, medianUs: med * 1e6)
}

final class FeedbackBox: @unchecked Sendable {
    var error: Error?
    var gpuDt: Double = 0
}

func runProcess(_ exe: String, _ args: [String]) -> (status: Int32, stdout: String, stderr: String) {
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: exe)
    proc.arguments = args
    let outPipe = Pipe()
    let errPipe = Pipe()
    proc.standardOutput = outPipe
    proc.standardError = errPipe
    do {
        try proc.run()
    } catch {
        return (-1, "", "\(error)")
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
    return (
        proc.terminationStatus,
        String(data: outData, encoding: .utf8) ?? "",
        String(data: errData, encoding: .utf8) ?? ""
    )
}

func compileMSL41(_ source: String, label: String, fastMath: Bool = true) -> MTLLibrary {
    let opts = MTLCompileOptions()
    if #available(macOS 27.0, *) {
        opts.languageVersion = .version4_1
    } else if let v41 = MTLLanguageVersion(rawValue: 0x00040001) {
        opts.languageVersion = v41
    } else {
        fputs("error: MTLLanguageVersion 4.1 unavailable\n", stderr)
        exit(1)
    }
    if #available(macOS 15.0, *) {
        opts.mathMode = fastMath ? .fast : .safe
    } else {
        opts.fastMathEnabled = fastMath
    }
    do {
        return try device.makeLibrary(source: source, options: opts)
    } catch let inlineErr {
        // Fallback to offline xcrun metal -std=macos-metal4.1 -> .metallib
        let stem = "/tmp/bench_graph_probes_\(ProcessInfo.processInfo.processIdentifier)_\(label)"
        let metalPath = stem + ".metal"
        let airPath = stem + ".air"
        let libPath = stem + ".metallib"
        defer {
            try? FileManager.default.removeItem(atPath: metalPath)
            try? FileManager.default.removeItem(atPath: airPath)
            try? FileManager.default.removeItem(atPath: libPath)
        }
        do {
            try source.write(toFile: metalPath, atomically: true, encoding: .utf8)
        } catch {
            fputs("error writing fallback MSL '\(label)': \(error)\ninline error: \(inlineErr)\n", stderr)
            exit(1)
        }
        let cRes = runProcess("/usr/bin/xcrun", ["metal", "-std=metal4.1", "-O2", "-c", metalPath, "-o", airPath])
        if cRes.status != 0 {
            fputs("error compiling '\(label)':\ninline: \(inlineErr)\nxcrun metal (\(cRes.status)):\n\(cRes.stderr)\n", stderr)
            exit(1)
        }
        let lRes = runProcess("/usr/bin/xcrun", ["metallib", airPath, "-o", libPath])
        if lRes.status != 0 {
            fputs("error linking '\(label)' metallib (\(lRes.status)):\n\(lRes.stderr)\n", stderr)
            exit(1)
        }
        do {
            fputs("note: compiled '\(label)' via offline xcrun metal fallback\n", stderr)
            return try device.makeLibrary(URL: URL(fileURLWithPath: libPath))
        } catch {
            fputs("error loading '\(label)' metallib: \(error)\n", stderr)
            exit(1)
        }
    }
}

func compileMSL32(_ source: String, label: String, fastMath: Bool = true) -> MTLLibrary {
    let opts = MTLCompileOptions()
    opts.languageVersion = .version3_2
    if #available(macOS 15.0, *) {
        opts.mathMode = fastMath ? .fast : .safe
    } else {
        opts.fastMathEnabled = fastMath
    }
    do {
        return try device.makeLibrary(source: source, options: opts)
    } catch {
        fputs("error compiling MSL 3.2 '\(label)': \(error)\n", stderr)
        exit(1)
    }
}

func makePSO(_ lib: MTLLibrary, _ name: String) -> MTLComputePipelineState {
    guard let fn = lib.makeFunction(name: name) else {
        fputs("error: missing kernel function '\(name)'\n", stderr)
        exit(1)
    }
    do {
        return try device.makeComputePipelineState(function: fn)
    } catch {
        fputs("error: failed to build PSO '\(name)': \(error)\n", stderr)
        exit(1)
    }
}

func makePrivateBuffer(_ bytes: Int, label: String) -> MTLBuffer {
    guard let buf = device.makeBuffer(length: max(bytes, 4), options: .storageModePrivate) else {
        fputs("error: failed to allocate \(bytes)-byte private buffer '\(label)'\n", stderr)
        exit(1)
    }
    return buf
}

func makeSharedBuffer(_ bytes: Int, label: String) -> MTLBuffer {
    guard let buf = device.makeBuffer(length: max(bytes, 4), options: .storageModeShared) else {
        fputs("error: failed to allocate \(bytes)-byte shared buffer '\(label)'\n", stderr)
        exit(1)
    }
    return buf
}

func blitCopy(src: MTLBuffer, dst: MTLBuffer, bytes: Int) {
    let cb = classicQueue.makeCommandBuffer()!
    let enc = cb.makeBlitCommandEncoder()!
    enc.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: bytes)
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    if let err = cb.error {
        fputs("error: blit copy failed: \(err)\n", stderr)
        exit(1)
    }
}

// MARK: - Metal 4 Runner

@available(macOS 26.0, *)
struct MTL4Timing {
    let counter: TimingStats?
    let feedback: TimingStats?
    let wall: TimingStats?
}

@available(macOS 26.0, *)
final class MTL4Runner {
    let device: MTLDevice
    let queue: MTL4CommandQueue
    let allocator: MTL4CommandAllocator
    let cmdBuf: MTL4CommandBuffer
    let counterHeap: MTL4CounterHeap?
    let event: MTLSharedEvent
    let tsFreq: UInt64
    private var eventValue: UInt64 = 0

    init(_ device: MTLDevice) {
        self.device = device
        guard let q = device.makeMTL4CommandQueue() else {
            fputs("error: makeMTL4CommandQueue() returned nil\n", stderr)
            exit(1)
        }
        guard let a = device.makeCommandAllocator() else {
            fputs("error: makeCommandAllocator() returned nil\n", stderr)
            exit(1)
        }
        guard let cb = device.makeCommandBuffer() else {
            fputs("error: makeCommandBuffer() (MTL4) returned nil\n", stderr)
            exit(1)
        }
        guard let ev = device.makeSharedEvent() else {
            fputs("error: makeSharedEvent() returned nil\n", stderr)
            exit(1)
        }
        self.queue = q
        self.allocator = a
        self.cmdBuf = cb
        self.event = ev
        self.tsFreq = device.queryTimestampFrequency()

        let chDesc = MTL4CounterHeapDescriptor()
        chDesc.type = .timestamp
        chDesc.count = 4
        do {
            self.counterHeap = try device.makeCounterHeap(descriptor: chDesc)
        } catch {
            fputs("warning: makeCounterHeap failed: \(error)\n", stderr)
            self.counterHeap = nil
        }
    }

    func makeResidencySet(_ allocations: [MTLAllocation]) -> MTLResidencySet {
        let desc = MTLResidencySetDescriptor()
        desc.initialCapacity = max(allocations.count, 1)
        let rs = try! device.makeResidencySet(descriptor: desc)
        for a in allocations { rs.addAllocation(a) }
        rs.commit()
        return rs
    }

    func makeArgTable(maxBuffers: Int) -> MTL4ArgumentTable {
        let desc = MTL4ArgumentTableDescriptor()
        desc.maxBufferBindCount = maxBuffers
        return try! device.makeArgumentTable(descriptor: desc)
    }

    func runOnce(
        label: String,
        residencySets: [MTLResidencySet],
        useCounterHeap: Bool = true,
        encode: (MTL4ComputeCommandEncoder) -> Void
    ) -> (counterSec: Double?, feedbackSec: Double?, wallSec: Double) {
        if useCounterHeap, let heap = counterHeap {
            heap.invalidateCounterRange(0..<2)
        }
        for rs in residencySets { queue.addResidencySet(rs) }
        defer { for rs in residencySets { queue.removeResidencySet(rs) } }

        let box = FeedbackBox()
        let sem = DispatchSemaphore(value: 0)
        let opts = MTL4CommitOptions()
        opts.addFeedbackHandler { fb in
            box.error = fb.error
            box.gpuDt = fb.gpuEndTime - fb.gpuStartTime
            sem.signal()
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        allocator.reset()
        cmdBuf.beginCommandBuffer(allocator: allocator)
        for rs in residencySets { cmdBuf.useResidencySet(rs) }
        let enc = cmdBuf.makeComputeCommandEncoder()!
        if useCounterHeap, let heap = counterHeap {
            enc.writeTimestamp(granularity: .precise, counterHeap: heap, index: 0)
        }
        encode(enc)
        if useCounterHeap, let heap = counterHeap {
            enc.writeTimestamp(granularity: .precise, counterHeap: heap, index: 1)
        }
        enc.endEncoding()
        cmdBuf.endCommandBuffer()

        eventValue += 1
        let targetVal = eventValue
        queue.commit([cmdBuf], options: opts)
        queue.signalEvent(event, value: targetVal)

        if sem.wait(timeout: .now() + .seconds(5)) == .timedOut {
            fputs("FATAL: MTL4 timeout (>5s) in '\(label)'\n", stderr)
            exit(2)
        }
        let deadline = CFAbsoluteTimeGetCurrent() + 5.0
        while event.signaledValue < targetVal {
            if CFAbsoluteTimeGetCurrent() > deadline {
                fputs("FATAL: MTLSharedEvent timeout (>5s) in '\(label)'\n", stderr)
                exit(2)
            }
            sched_yield()
        }
        let t1 = CFAbsoluteTimeGetCurrent()

        if let err = box.error {
            fputs("FATAL: MTL4 GPU error in '\(label)': \(err)\n", stderr)
            exit(1)
        }

        var counterSec: Double? = nil
        if useCounterHeap, let heap = counterHeap, tsFreq > 0 {
            if let data = try? heap.resolveCounterRange(0..<2),
               data.count >= 2 * MemoryLayout<MTL4TimestampHeapEntry>.stride {
                let (c0, c1): (UInt64, UInt64) = data.withUnsafeBytes { raw in
                    let p = raw.bindMemory(to: MTL4TimestampHeapEntry.self)
                    return (p[0].timestamp, p[1].timestamp)
                }
                if c1 > c0 {
                    counterSec = Double(c1 - c0) / Double(tsFreq)
                }
            }
        }
        let fbSec: Double? = box.gpuDt > 0 ? box.gpuDt : nil
        return (counterSec, fbSec, max(t1 - t0, 1e-9))
    }

    func bench(
        label: String,
        warmup: Int,
        iters: Int,
        residencySets: [MTLResidencySet],
        beforeEach: (() -> Void)? = nil,
        afterEach: (() -> Void)? = nil,
        encode: (MTL4ComputeCommandEncoder) -> Void
    ) -> MTL4Timing {
        for rs in residencySets { queue.addResidencySet(rs) }
        defer { for rs in residencySets { queue.removeResidencySet(rs) } }

        var cSamples: [Double] = []
        var fSamples: [Double] = []
        var wSamples: [Double] = []
        cSamples.reserveCapacity(iters)
        fSamples.reserveCapacity(iters)
        wSamples.reserveCapacity(iters)

        for iter in 0..<(warmup + iters) {
            beforeEach?()
            if let heap = counterHeap {
                heap.invalidateCounterRange(0..<2)
            }
            let box = FeedbackBox()
            let sem = DispatchSemaphore(value: 0)
            let opts = MTL4CommitOptions()
            opts.addFeedbackHandler { fb in
                box.error = fb.error
                box.gpuDt = fb.gpuEndTime - fb.gpuStartTime
                sem.signal()
            }

            let t0 = CFAbsoluteTimeGetCurrent()
            allocator.reset()
            cmdBuf.beginCommandBuffer(allocator: allocator)
            for rs in residencySets { cmdBuf.useResidencySet(rs) }
            let enc = cmdBuf.makeComputeCommandEncoder()!
            if let heap = counterHeap {
                enc.writeTimestamp(granularity: .precise, counterHeap: heap, index: 0)
            }
            encode(enc)
            if let heap = counterHeap {
                enc.writeTimestamp(granularity: .precise, counterHeap: heap, index: 1)
            }
            enc.endEncoding()
            cmdBuf.endCommandBuffer()

            eventValue += 1
            let targetVal = eventValue
            queue.commit([cmdBuf], options: opts)
            queue.signalEvent(event, value: targetVal)

            if sem.wait(timeout: .now() + .seconds(5)) == .timedOut {
                fputs("FATAL: MTL4 timeout (>5s) in '\(label)' iter=\(iter)\n", stderr)
                exit(2)
            }
            let deadline = CFAbsoluteTimeGetCurrent() + 5.0
            while event.signaledValue < targetVal {
                if CFAbsoluteTimeGetCurrent() > deadline {
                    fputs("FATAL: MTLSharedEvent timeout (>5s) in '\(label)' iter=\(iter)\n", stderr)
                    exit(2)
                }
                sched_yield()
            }
            let t1 = CFAbsoluteTimeGetCurrent()

            if let err = box.error {
                fputs("FATAL: MTL4 GPU error in '\(label)' iter=\(iter): \(err)\n", stderr)
                exit(1)
            }

            afterEach?()

            if iter >= warmup {
                var chSample: Double? = nil
                if let heap = counterHeap, tsFreq > 0,
                   let data = try? heap.resolveCounterRange(0..<2),
                   data.count >= 2 * MemoryLayout<MTL4TimestampHeapEntry>.stride {
                    let (ts0, ts1): (UInt64, UInt64) = data.withUnsafeBytes { raw in
                        let p = raw.bindMemory(to: MTL4TimestampHeapEntry.self)
                        return (p[0].timestamp, p[1].timestamp)
                    }
                    if ts1 > ts0 {
                        let s = Double(ts1 - ts0) / Double(tsFreq)
                        chSample = s
                        cSamples.append(s)
                    }
                }
                if box.gpuDt > 0 {
                    fSamples.append(box.gpuDt)
                }
                if let cs = chSample, box.gpuDt > 0, abs(cs - box.gpuDt) / box.gpuDt > 0.25 {
                    fputs("note: [\(label)] iter=\(iter) ch=\(fmt(cs * 1e6, 1))us vs fb=\(fmt(box.gpuDt * 1e6, 1))us\n", stderr)
                }
                wSamples.append(max(t1 - t0, 1e-9))
            }
        }
        return MTL4Timing(counter: summarize(cSamples), feedback: summarize(fSamples), wall: summarize(wSamples))
    }
}

func benchClassic(
    label: String,
    warmup: Int,
    iters: Int,
    encode: (MTLCommandBuffer) -> Void
) -> (gpu: TimingStats?, wall: TimingStats?) {
    var gSamples: [Double] = []
    var wSamples: [Double] = []
    gSamples.reserveCapacity(iters)
    wSamples.reserveCapacity(iters)
    for iter in 0..<(warmup + iters) {
        let t0 = CFAbsoluteTimeGetCurrent()
        let cb = classicQueue.makeCommandBuffer()!
        encode(cb)
        cb.commit()
        cb.waitUntilCompleted()
        let t1 = CFAbsoluteTimeGetCurrent()
        if let err = cb.error {
            fputs("FATAL: Classic GPU error in '\(label)' iter=\(iter): \(err)\n", stderr)
            exit(1)
        }
        if iter >= warmup {
            let dt = cb.gpuEndTime - cb.gpuStartTime
            if dt > 0 { gSamples.append(dt) }
            wSamples.append(max(t1 - t0, 1e-9))
        }
    }
    return (summarize(gSamples), summarize(wSamples))
}

@available(macOS 27.0, *)
func fpUsageName(_ u: MTLForwardProgressUsage) -> String {
    switch u {
    case .automatic: return "automatic(0)"
    case .weak: return "weak(1)"
    case .simdGroupParallel: return "simdGroupParallel(2)"
    @unknown default: return "unknown(\(u.rawValue))"
    }
}

@available(macOS 27.0, *)
func tryMakePersistentPSO(
    _ lib: MTLLibrary,
    _ name: String,
    optimizeForPersistent: Bool = true,
    fpUsage: MTLForwardProgressUsage? = nil
) -> Result<MTLComputePipelineState, Error> {
    guard let fn = lib.makeFunction(name: name) else {
        return .failure(NSError(domain: "bench_graph_probes", code: 1, userInfo: [NSLocalizedDescriptionKey: "missing kernel '\(name)'"]))
    }
    let desc = MTLComputePipelineDescriptor()
    desc.computeFunction = fn
    desc.optimizeForPersistentKernel = optimizeForPersistent
    if let fp = fpUsage {
        desc.forwardProgressUsage = fp
    }
    do {
        return .success(try device.makeComputePipelineState(descriptor: desc, options: [], reflection: nil))
    } catch {
        return .failure(error)
    }
}

func warmGPUClocks() {
    let msl = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void dvfs_burn(device float* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
        float x = float(gid & 255u) * 0.001f + 1.0f;
        float y = 1.00001f;
        for (uint i = 0u; i < 4096u; ++i) {
            x = fma(x, y, -0.000009f);
        }
        out[gid & 1023u] = x;
    }
    """
    let lib = compileMSL32(msl, label: "dvfs_burn")
    let pso = makePSO(lib, "dvfs_burn")
    let buf = makePrivateBuffer(4096, label: "dvfs_out")
    for _ in 0..<40 {
        let cb = classicQueue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pso)
        enc.setBuffer(buf, offset: 0, index: 0)
        enc.dispatchThreadgroups(MTLSize(width: 640, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
    }
}

// MARK: - Probe 1: Device & Persistent Kernel Occupancy

func runProbe1() {
    print("================================================================================")
    print("PROBE 1: Device & Persistent Kernel Occupancy (MSL 4.1)")
    print("================================================================================")
    let hasApple9 = device.supportsFamily(.apple9)
    let hasApple10 = MTLGPUFamily(rawValue: 1010).map { device.supportsFamily($0) } ?? false
    let hasApple11 = MTLGPUFamily(rawValue: 1011).map { device.supportsFamily($0) } ?? false
    let hasMetal4 = MTLGPUFamily(rawValue: 5002).map { device.supportsFamily($0) } ?? false
    let wsGiB = Double(device.recommendedMaxWorkingSetSize) / Double(1 << 30)
    let maxBufGiB = Double(device.maxBufferLength) / Double(1 << 30)
    let maxTgKiB = Double(device.maxThreadgroupMemoryLength) / 1024.0

    print("device.name                   = \(device.name)")
    print("device.architecture.name      = \(device.architecture.name)")
    print("device ObjC class             = \(NSStringFromClass(type(of: device)))")
    print("recommendedMaxWorkingSetSize  = \(device.recommendedMaxWorkingSetSize) bytes (\(fmt(wsGiB, 2)) GiB)")
    print("maxBufferLength               = \(device.maxBufferLength) bytes (\(fmt(maxBufGiB, 2)) GiB)")
    print("maxThreadgroupMemoryLength    = \(device.maxThreadgroupMemoryLength) bytes (\(fmt(maxTgKiB, 1)) KiB)")
    if #available(macOS 26.0, *) {
        let freq = device.queryTimestampFrequency()
        print("queryTimestampFrequency()     = \(freq) Hz (\(fmt(Double(freq) / 1e6, 3)) MHz, \(fmt(1e9 / Double(max(freq, 1)), 3)) ns/tick)")
    } else {
        print("queryTimestampFrequency()     = unavailable (< macOS 26.0)")
    }
    print("supportsFamily(.apple9)       = \(hasApple9)")
    print("supportsFamily(.apple10)      = \(hasApple10)")
    print("supportsFamily(.apple11)      = \(hasApple11)")
    print("supportsFamily(.metal4)       = \(hasMetal4)")

    let msl = """
    #include <metal_stdlib>
    using namespace metal;

    [[kernel, persistent, forward_progress_usage(simdgroup_parallel)]]
    void persistent_min(
        device uint* out [[buffer(0)]],
        uint gid [[thread_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]])
    {
        if (tid == 0u) {
            out[gid] = gid + 1u;
        }
    }

    [[kernel, persistent, forward_progress_usage(simdgroup_parallel)]]
    void persistent_tg16k(
        device uint* out [[buffer(0)]],
        constant uint& seed [[buffer(1)]],
        uint gid [[thread_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint tgs [[threads_per_threadgroup]])
    {
        threadgroup uint scratch[4096];
        for (uint i = tid; i < 4096u; i += tgs) {
            scratch[i] = i ^ seed;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint acc = 0u;
        for (uint i = tid; i < 4096u; i += tgs) {
            acc += scratch[(i + 17u) & 4095u];
        }
        if (tid == 0u) {
            out[gid] = acc;
        }
    }

    [[kernel, persistent]]
    void persistent_auto(
        device uint* out [[buffer(0)]],
        uint gid [[thread_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]])
    {
        if (tid == 0u) {
            out[gid] = gid + 2u;
        }
    }

    [[kernel, persistent, forward_progress_usage(simdgroup_parallel)]]
    void persistent_yield(
        device atomic_uint* a [[buffer(0)]],
        uint gid [[thread_position_in_grid]])
    {
        yield_simdgroup(1u);
        atomic_fetch_add_explicit(a, 1u, memory_order_acq_rel, mem_flags::mem_device);
    }

    [[kernel, persistent, forward_progress_usage(simdgroup_parallel)]]
    void persistent_atomic_wait(
        device atomic_uint* a [[buffer(0)]],
        uint gid [[thread_position_in_grid]])
    {
        atomic_wait_explicit_simdgroup(a, 0u, memory_order_acquire, mem_flags::mem_device);
        atomic_notify_all_simdgroup(a);
    }
    """

    let lib = compileMSL41(msl, label: "probe1_persistent")
    guard #available(macOS 27.0, *) else {
        print("Persistent kernel API requires macOS 27.0+; skipping.")
        return
    }

    let rMin = tryMakePersistentPSO(lib, "persistent_min", optimizeForPersistent: true)
    let rMinExp = tryMakePersistentPSO(lib, "persistent_min", optimizeForPersistent: true, fpUsage: .simdGroupParallel)
    let rTg16 = tryMakePersistentPSO(lib, "persistent_tg16k", optimizeForPersistent: true)
    let rAuto = tryMakePersistentPSO(lib, "persistent_auto", optimizeForPersistent: true)
    let rNoOpt = tryMakePersistentPSO(lib, "persistent_min", optimizeForPersistent: false)
    let rYield = tryMakePersistentPSO(lib, "persistent_yield", optimizeForPersistent: true)
    let rWait = tryMakePersistentPSO(lib, "persistent_atomic_wait", optimizeForPersistent: true)

    // Also test MTL4Compiler parity for persistent_min.
    var rMtl4: Result<MTLComputePipelineState, Error>? = nil
    if hasMetal4 {
        do {
            let compiler = try device.makeCompiler(descriptor: MTL4CompilerDescriptor())
            let lfn = MTL4LibraryFunctionDescriptor()
            lfn.library = lib
            lfn.name = "persistent_min"
            let p4d = MTL4ComputePipelineDescriptor()
            p4d.computeFunctionDescriptor = lfn
            p4d.optimizeForPersistentKernel = true
            p4d.forwardProgressUsage = .simdGroupParallel
            rMtl4 = .success(try compiler.makeComputePipelineState(descriptor: p4d, compilerTaskOptions: nil))
        } catch {
            rMtl4 = .failure(error)
        }
    }

    print("")
    print("Pipeline metadata (MSL 4.1 inline compilation):")
    var entries: [(String, Result<MTLComputePipelineState, Error>)] = [
        ("persistent_min (opt=T)     ", rMin),
        ("persistent_min (opt=T,exp) ", rMinExp),
        ("persistent_tg16k (opt=T)   ", rTg16),
        ("persistent_auto (opt=T)    ", rAuto),
        ("persistent_min (opt=F)     ", rNoOpt),
        ("persistent_yield (opt=T)   ", rYield),
        ("persistent_wait (opt=T)    ", rWait),
    ]
    if let r4 = rMtl4 {
        entries.append(("persistent_min (MTL4Comp)  ", r4))
    }
    for (tag, res) in entries {
        switch res {
        case .success(let pso):
            print("  \(tag): OK   class=\(NSStringFromClass(type(of: pso))) maxTG=\(pso.maxTotalThreadsPerThreadgroup), simdW=\(pso.threadExecutionWidth), staticTGMem=\(pso.staticThreadgroupMemoryLength) B, fpUsage=\(fpUsageName(pso.forwardProgressUsage))")
        case .failure(let err):
            let ns = err as NSError
            print("  \(tag): FAIL \(ns.domain) code=\(ns.code) \"\(ns.localizedDescription)\"")
        }
    }

    print("")
    print("\(padL("tg", 6)) | \(padL("rec_0B", 8)) | \(padL("thr_0B", 8)) | \(padL("rec_16KB", 8)) | \(padL("thr_16KB", 8)) | \(padL("rec_auto", 8)) | \(padL("rec_noOpt", 9)) | \(padL("rec_mtl4", 8)) | \(padR("fpUsage(0B)", 20))")
    print(String(repeating: "-", count: 107))
    let psoMin = try? rMin.get()
    let psoTg16 = try? rTg16.get()
    let psoAuto = try? rAuto.get()
    let psoNoOpt = try? rNoOpt.get()
    let psoMtl4 = rMtl4.flatMap { try? $0.get() }
    for tg in [32, 64, 128, 256, 512, 1024] {
        let sz = MTLSize(width: tg, height: 1, depth: 1)
        func q(_ pso: MTLComputePipelineState?) -> Int? {
            guard let pso = pso, tg <= pso.maxTotalThreadsPerThreadgroup else { return nil }
            return pso.recommendedPersistentThreadgroupsPerGrid(forThreadsPerThreadgroup: sz)
        }
        let r0 = q(psoMin)
        let r16 = q(psoTg16)
        let ra = q(psoAuto)
        let rn = q(psoNoOpt)
        let rm = q(psoMtl4)
        let s0 = r0.map { "\($0)" } ?? "N/A"
        let t0 = r0.map { "\($0 * tg)" } ?? "N/A"
        let s16 = r16.map { "\($0)" } ?? "N/A"
        let t16 = r16.map { "\($0 * tg)" } ?? "N/A"
        let sa = ra.map { "\($0)" } ?? "N/A"
        let sn = rn.map { "\($0)" } ?? "N/A"
        let sm = rm.map { "\($0)" } ?? "N/A"
        let fpStr = psoMin.map { fpUsageName($0.forwardProgressUsage) } ?? "N/A"
        print("\(padL("\(tg)", 6)) | \(padL(s0, 8)) | \(padL(t0, 8)) | \(padL(s16, 8)) | \(padL(t16, 8)) | \(padL(sa, 8)) | \(padL(sn, 9)) | \(padL(sm, 8)) | \(padR(fpStr, 20))")
    }
    print("")
}

// MARK: - Probe 2: Barrier Latency (Metal 4 intra-encoder vs Classic vs MSL 4.1 [[persistent]])

@available(macOS 26.0, *)
func runProbe2(_ runner: MTL4Runner) {
    print("================================================================================")
    print("PROBE 2: Barrier Latency (Metal 4 intra-encoder vs Classic vs [[persistent]])")
    print("================================================================================")

    let msl = """
    #include <metal_stdlib>
    using namespace metal;

    kernel void touch_pingpong(
        const device uint* src [[buffer(0)]],
        device uint* dst [[buffer(1)]],
        constant uint& n [[buffer(2)]],
        uint gid [[thread_position_in_grid]])
    {
        if (gid < n) {
            uint next_idx = (gid + 1u == n) ? 0u : (gid + 1u);
            dst[gid] = src[next_idx] + 1u;
        }
    }

    // 128-byte aligned cache-line separation (Apple Silicon L1/L2 line size)
    struct BarrierState {
        atomic_uint count;
        uint pad0[31];
        atomic_uint sense;
        uint pad1[31];
        atomic_uint timeouts;
        atomic_uint max_spin;
        uint pad2[30];
    };

    struct PersistentParams {
        uint num_tgs;
        uint steps;
    };

    // mode 0 = yield_simdgroup, mode 1 = atomic_wait_value_explicit_simdgroup + notify_all, mode 2 = plain atomic_load spin
    template <int MODE>
    [[kernel, persistent, forward_progress_usage(simdgroup_parallel)]]
    void persistent_barrier_kernel(
        device BarrierState* b [[buffer(0)]],
        device coherent(device) uint* payload [[buffer(1)]],
        device uint* out_checksum [[buffer(2)]],
        constant PersistentParams& p [[buffer(3)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgid [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]])
    {
        uint local_sense = 0u;
        uint checksum = 0u;
        uint local_max_spin = 0u;
        const uint num_tgs = p.num_tgs;
        const uint steps = p.steps;
        const uint nb = (tgid + 1u == num_tgs) ? 0u : (tgid + 1u);

        for (uint s = 0u; s < steps; ++s) {
            const uint slot = (s & 1u) * num_tgs;
            if (tid == 0u) {
                payload[slot + tgid] = (s + 1u) ^ (tgid * 0x9E3779B9u);
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

            const uint old_sense = local_sense;
            local_sense ^= 1u;

            if (num_tgs > 1u) {
                if (sgid == 0u) {
                    uint is_last = 0u;
                    if (lane == 0u) {
                        uint arrived = atomic_fetch_add_explicit(
                            &b->count, 1u, memory_order_acq_rel, mem_flags::mem_device) + 1u;
                        if (arrived == num_tgs) {
                            atomic_store_explicit(&b->count, 0u, memory_order_relaxed, mem_flags::mem_device);
                            atomic_store_explicit(&b->sense, local_sense, memory_order_release, mem_flags::mem_device);
                            is_last = 1u;
                        }
                    }
                    is_last = simd_broadcast_first(is_last);
                    if (is_last != 0u) {
                        if (MODE == 1) {
                            atomic_notify_all_simdgroup(&b->sense);
                        }
                    } else {
                        uint spin = 0u;
                        uint cur = atomic_load_explicit(&b->sense, memory_order_acquire, mem_flags::mem_device);
                        while (simd_broadcast_first(cur) != local_sense) {
                            if (++spin >= 10000000u) {
                                if (lane == 0u) {
                                    atomic_fetch_add_explicit(&b->timeouts, 1u, memory_order_relaxed, mem_flags::mem_device);
                                }
                                break;
                            }
                            if (MODE == 0) {
                                yield_simdgroup(1u);
                                cur = atomic_load_explicit(&b->sense, memory_order_acquire, mem_flags::mem_device);
                            } else if (MODE == 1) {
                                cur = atomic_wait_value_explicit_simdgroup(
                                    &b->sense, old_sense, memory_order_acquire, mem_flags::mem_device);
                            } else {
                                cur = atomic_load_explicit(&b->sense, memory_order_acquire, mem_flags::mem_device);
                            }
                        }
                        if (lane == 0u && spin > local_max_spin) {
                            local_max_spin = spin;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            }

            if (tid == 0u) {
                checksum += payload[slot + nb];
            }
        }

        if (tid == 0u) {
            out_checksum[tgid] = checksum;
            if (local_max_spin > 0u) {
                atomic_fetch_max_explicit(&b->max_spin, local_max_spin, memory_order_relaxed);
            }
        }
    }

    template [[host_name("persistent_barrier_yield")]]
    kernel void persistent_barrier_kernel<0>(
        device BarrierState*, device coherent(device) uint*, device uint*,
        constant PersistentParams&, uint, uint, uint, uint);

    template [[host_name("persistent_barrier_wait")]]
    kernel void persistent_barrier_kernel<1>(
        device BarrierState*, device coherent(device) uint*, device uint*,
        constant PersistentParams&, uint, uint, uint, uint);

    template [[host_name("persistent_barrier_spin")]]
    kernel void persistent_barrier_kernel<2>(
        device BarrierState*, device coherent(device) uint*, device uint*,
        constant PersistentParams&, uint, uint, uint, uint);
    """

    let lib = compileMSL41(msl, label: "probe2_barrier")
    let touchPSO = makePSO(lib, "touch_pingpong")

    // --- Part 2A: Intra-encoder Metal 4 vs Classic ---
    warmGPUClocks()
    print("2A. Single-encoder dispatch + barrier latency (DVFS-warmed, warmup=5, K=10, tg=32):")
    print("\(padL("grid", 5)) | \(padR("mode", 30)) | \(padL("S", 4)) | \(padL("ch_med_us", 10)) | \(padL("ch_us/S", 8)) | \(padL("gpu_med_us", 10)) | \(padL("gpu_us/S", 8)) | \(padL("check", 5))")
    print(String(repeating: "-", count: 102))

    let stepCounts = [16, 64, 256]
    let warmup = 5
    let iters = 10

    for grid in [1, 80] {
        let tg = 32
        let n = grid * tg
        let bytes = n * MemoryLayout<UInt32>.stride
        let bufA = makeSharedBuffer(bytes, label: "ppA")
        let bufB = makeSharedBuffer(bytes, label: "ppB")
        let bufN = makeSharedBuffer(4, label: "ppN")
        bufN.contents().storeBytes(of: UInt32(n), as: UInt32.self)

        func resetBuffers() {
            let pA = bufA.contents().bindMemory(to: UInt32.self, capacity: n)
            let pB = bufB.contents().bindMemory(to: UInt32.self, capacity: n)
            for i in 0..<n {
                pA[i] = UInt32(i * 3 + 7)
                pB[i] = 0
            }
        }
        func verifyPingPong(_ S: Int) -> Bool {
            precondition(S % 2 == 0)
            let pA = bufA.contents().bindMemory(to: UInt32.self, capacity: n)
            for i in 0..<n {
                let srcIdx = (i + S) % n
                let want = UInt32(srcIdx * 3 + 7 + S)
                if pA[i] != want { return false }
            }
            return true
        }

        let rs = runner.makeResidencySet([bufA, bufB, bufN])
        let tblAB = runner.makeArgTable(maxBuffers: 3)
        tblAB.setAddress(bufA.gpuAddress, index: 0)
        tblAB.setAddress(bufB.gpuAddress, index: 1)
        tblAB.setAddress(bufN.gpuAddress, index: 2)
        let tblBA = runner.makeArgTable(maxBuffers: 3)
        tblBA.setAddress(bufB.gpuAddress, index: 0)
        tblBA.setAddress(bufA.gpuAddress, index: 1)
        tblBA.setAddress(bufN.gpuAddress, index: 2)

        let gridSz = MTLSize(width: grid, height: 1, depth: 1)
        let tgSz = MTLSize(width: tg, height: 1, depth: 1)

        var slopeCH: [String: [Int: Double]] = [:]
        var slopeGPU: [String: [Int: Double]] = [:]

        for (modeName, useBarrier, visOpts) in [
            ("MTL4 barrier(.device)", true, MTL4VisibilityOptions.device),
            ("MTL4 barrier(none)", true, MTL4VisibilityOptions([])),
            ("MTL4 no-barrier", false, MTL4VisibilityOptions([])),
        ] {
            for S in stepCounts {
                let res = runner.bench(
                    label: "\(modeName)_g\(grid)_S\(S)",
                    warmup: warmup,
                    iters: iters,
                    residencySets: [rs],
                    beforeEach: useBarrier ? resetBuffers : nil
                ) { enc in
                    enc.setComputePipelineState(touchPSO)
                    for s in 0..<S {
                        enc.setArgumentTable((s & 1) == 0 ? tblAB : tblBA)
                        enc.dispatchThreadgroups(threadgroupsPerGrid: gridSz, threadsPerThreadgroup: tgSz)
                        if useBarrier && s + 1 < S {
                            enc.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: visOpts)
                        }
                    }
                }
                let ok = useBarrier ? (verifyPingPong(S) ? "OK" : "FAIL") : "-"
                let chMed = res.counter.map { $0.medianUs }
                let fbMed = res.feedback.map { $0.medianUs }
                if let v = chMed { slopeCH[modeName, default: [:]][S] = v }
                if let v = fbMed { slopeGPU[modeName, default: [:]][S] = v }
                let chStr = chMed.map { fmt($0, 2) } ?? "N/A"
                let chPer = chMed.map { fmt($0 / Double(S), 3) } ?? "N/A"
                let fbStr = fbMed.map { fmt($0, 2) } ?? "N/A"
                let fbPer = fbMed.map { fmt($0 / Double(S), 3) } ?? "N/A"
                print("\(padL("\(grid)", 5)) | \(padR(modeName, 30)) | \(padL("\(S)", 4)) | \(padL(chStr, 10)) | \(padL(chPer, 8)) | \(padL(fbStr, 10)) | \(padL(fbPer, 8)) | \(padL(ok, 5))")
            }
        }

        for (modeName, dispatchType, useBarrier) in [
            ("Classic conc memBarrier(.buf)", MTLDispatchType.concurrent, true),
            ("Classic conc no-barrier", MTLDispatchType.concurrent, false),
            ("Classic serial (implicit)", MTLDispatchType.serial, false),
        ] {
            for S in stepCounts {
                let res = benchClassic(label: "\(modeName)_g\(grid)_S\(S)", warmup: warmup, iters: iters) { cb in
                    if useBarrier || dispatchType == .serial { resetBuffers() }
                    let enc = cb.makeComputeCommandEncoder(dispatchType: dispatchType)!
                    enc.setComputePipelineState(touchPSO)
                    enc.setBuffer(bufN, offset: 0, index: 2)
                    for s in 0..<S {
                        if (s & 1) == 0 {
                            enc.setBuffer(bufA, offset: 0, index: 0)
                            enc.setBuffer(bufB, offset: 0, index: 1)
                        } else {
                            enc.setBuffer(bufB, offset: 0, index: 0)
                            enc.setBuffer(bufA, offset: 0, index: 1)
                        }
                        enc.dispatchThreadgroups(gridSz, threadsPerThreadgroup: tgSz)
                        if useBarrier && s + 1 < S {
                            enc.memoryBarrier(scope: .buffers)
                        }
                    }
                    enc.endEncoding()
                }
                let ok = (useBarrier || dispatchType == .serial) ? (verifyPingPong(S) ? "OK" : "FAIL") : "-"
                let gMed = res.gpu.map { $0.medianUs }
                if let v = gMed { slopeGPU[modeName, default: [:]][S] = v }
                let gStr = gMed.map { fmt($0, 2) } ?? "N/A"
                let gPer = gMed.map { fmt($0 / Double(S), 3) } ?? "N/A"
                print("\(padL("\(grid)", 5)) | \(padR(modeName, 30)) | \(padL("\(S)", 4)) | \(padL("-", 10)) | \(padL("-", 8)) | \(padL(gStr, 10)) | \(padL(gPer, 8)) | \(padL(ok, 5))")
            }
        }

        print("  Marginal slope (S=256 minus S=16) / 240 [grid=\(grid)]:")
        for m in [
            "MTL4 barrier(.device)",
            "MTL4 barrier(none)",
            "MTL4 no-barrier",
            "Classic conc memBarrier(.buf)",
            "Classic conc no-barrier",
            "Classic serial (implicit)",
        ] {
            var parts: [String] = []
            if let a = slopeCH[m]?[16], let b = slopeCH[m]?[256] {
                parts.append("ch=\(fmt((b - a) / 240.0, 3)) us/step")
            }
            if let a = slopeGPU[m]?[16], let b = slopeGPU[m]?[256] {
                parts.append("gpu=\(fmt((b - a) / 240.0, 3)) us/step")
            }
            print("    \(padR(m, 30)): \(parts.joined(separator: ", "))")
        }
        print("")
    }

    // --- Part 2B: MSL 4.1 [[persistent]] sense-reversing barrier ---
    guard #available(macOS 27.0, *) else {
        print("2B. Persistent barrier skipped (requires macOS 27.0+).")
        return
    }

    print("2B. MSL 4.1 [[persistent]] sense-reversing barrier (spin limit = 10_000_000, warmup=3, K=10):")
    var candidates: [(String, String)] = [
        ("yield_simdgroup(1)", "persistent_barrier_yield"),
    ]
    if !skipAtomicWait {
        candidates.append(("atomic_wait_simdgroup", "persistent_barrier_wait"))
    }
    candidates.append(("plain_atomic_spin", "persistent_barrier_spin"))

    var variants: [(String, MTLComputePipelineState)] = []
    for (vName, fnName) in candidates {
        switch tryMakePersistentPSO(lib, fnName, optimizeForPersistent: true) {
        case .success(let pso):
            variants.append((vName, pso))
        case .failure(let err):
            let ns = err as NSError
            print("  [UNSUPPORTED] \(vName): \(ns.domain) code=\(ns.code) \"\(ns.localizedDescription)\"")
        }
    }

    let stateBytes = 3 * 128
    let stateBuf = makeSharedBuffer(stateBytes, label: "barrierState")
    let paramBuf = makeSharedBuffer(8, label: "persistentParams")

    if !variants.isEmpty {
        print("\(padR("variant", 22)) | \(padL("tg", 4)) | \(padL("rec", 5)) | \(padL("grid", 5)) | \(padL("S", 4)) | \(padL("ch_med_us", 10)) | \(padL("ch_us/S", 8)) | \(padL("fb_med_us", 10)) | \(padL("fb_us/S", 8)) | \(padL("maxSpin", 7)) | \(padL("to", 3)) | \(padL("chk", 4))")
        print(String(repeating: "-", count: 124))
    }

    for (vName, pso) in variants {
        for tg in [32, 128] {
            let rec = pso.recommendedPersistentThreadgroupsPerGrid(
                forThreadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
            if rec == 0 {
                print("  [SKIP] \(vName) tg=\(tg): recommendedPersistentThreadgroupsPerGrid == 0; skipping all grids [1, 8, 40, 80] (grid > rec)")
                continue
            }
            var rawGrids = [1, 8, 40, min(80, rec)]
            if rec > 80 { rawGrids.append(rec) }
            var grids: [Int] = []
            for g in rawGrids where g >= 1 && g <= rec {
                if !grids.contains(g) { grids.append(g) }
            }
            grids.sort()
            if rec < 40 {
                print("  note: \(vName) tg=\(tg) rec=\(rec) < 40; skipping grids > \(rec)")
            } else if rec < 80 {
                print("  note: \(vName) tg=\(tg) rec=\(rec) < 80; clamping 80 -> \(rec)")
            }

            var med64CH: [Int: Double] = [:]
            var med64FB: [Int: Double] = [:]
            var slopeCH: [Int: Double] = [:]

            for grid in grids {
                let payloadBuf = makeSharedBuffer(2 * grid * 4, label: "pPayload")
                let chkBuf = makeSharedBuffer(grid * 4, label: "pChk")
                let rs = runner.makeResidencySet([stateBuf, payloadBuf, chkBuf, paramBuf])
                let tbl = runner.makeArgTable(maxBuffers: 4)
                tbl.setAddress(stateBuf.gpuAddress, index: 0)
                tbl.setAddress(payloadBuf.gpuAddress, index: 1)
                tbl.setAddress(chkBuf.gpuAddress, index: 2)
                tbl.setAddress(paramBuf.gpuAddress, index: 3)

                var medByS: [Int: Double] = [:]
                for S in [64, 256] {
                    paramBuf.contents().storeBytes(of: UInt32(grid), toByteOffset: 0, as: UInt32.self)
                    paramBuf.contents().storeBytes(of: UInt32(S), toByteOffset: 4, as: UInt32.self)

                    var totalTimeouts: UInt32 = 0
                    var peakSpin: UInt32 = 0
                    var allChkOK = true

                    let res = runner.bench(
                        label: "\(vName)_tg\(tg)_g\(grid)_S\(S)",
                        warmup: 3,
                        iters: 10,
                        residencySets: [rs],
                        beforeEach: {
                            memset(stateBuf.contents(), 0, stateBytes)
                            memset(payloadBuf.contents(), 0, 2 * grid * 4)
                            memset(chkBuf.contents(), 0, grid * 4)
                        },
                        afterEach: {
                            let sp = stateBuf.contents().bindMemory(to: UInt32.self, capacity: stateBytes / 4)
                            let to = sp[64]
                            let ms = sp[65]
                            totalTimeouts &+= to
                            if ms > peakSpin { peakSpin = ms }
                            if to == 0 && allChkOK {
                                let cp = chkBuf.contents().bindMemory(to: UInt32.self, capacity: grid)
                                for t in 0..<grid {
                                    let nb = UInt32((t + 1) % grid)
                                    let tag = nb &* 0x9E3779B9
                                    var want: UInt32 = 0
                                    for s in 0..<UInt32(S) {
                                        want &+= (s + 1) ^ tag
                                    }
                                    if cp[t] != want {
                                        allChkOK = false
                                        break
                                    }
                                }
                            } else if to > 0 {
                                allChkOK = false
                            }
                        }
                    ) { enc in
                        enc.setComputePipelineState(pso)
                        enc.setArgumentTable(tbl)
                        enc.dispatchThreadgroups(
                            threadgroupsPerGrid: MTLSize(width: grid, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
                    }

                    let chMed = res.counter?.medianUs
                    let fbMed = res.feedback?.medianUs
                    if let v = chMed {
                        medByS[S] = v
                        if S == 64 { med64CH[grid] = v / 64.0 }
                    }
                    if let v = fbMed, S == 64 { med64FB[grid] = v / 64.0 }

                    let chStr = chMed.map { fmt($0, 2) } ?? "N/A"
                    let chPer = chMed.map { fmt($0 / Double(S), 3) } ?? "N/A"
                    let fbStr = fbMed.map { fmt($0, 2) } ?? "N/A"
                    let fbPer = fbMed.map { fmt($0 / Double(S), 3) } ?? "N/A"
                    print("\(padR(vName, 22)) | \(padL("\(tg)", 4)) | \(padL("\(rec)", 5)) | \(padL("\(grid)", 5)) | \(padL("\(S)", 4)) | \(padL(chStr, 10)) | \(padL(chPer, 8)) | \(padL(fbStr, 10)) | \(padL(fbPer, 8)) | \(padL("\(peakSpin)", 7)) | \(padL("\(totalTimeouts)", 3)) | \(padL(allChkOK ? "OK" : "FAIL", 4))")
                    fflush(stdout)
                }
                if let a = medByS[64], let b = medByS[256] {
                    slopeCH[grid] = (b - a) / 192.0
                }
            }

            if !slopeCH.isEmpty {
                let sLine = grids.compactMap { g in slopeCH[g].map { "g\(g)=\(fmt($0, 3))" } }.joined(separator: ", ")
                print("  Marginal slope (S=256 minus S=64)/192 us/barrier [\(vName), tg=\(tg)]: \(sLine)")
            }
            if let v40 = med64CH[40], let v80 = med64CH[80] {
                let s40 = slopeCH[40] ?? v40
                let s80 = slopeCH[80] ?? v80
                print("  Die-crossing step-up (40 -> 80 TGs) [\(vName), tg=\(tg)]: S=64 \(fmt(v40, 3)) -> \(fmt(v80, 3)) us (+\(fmt(v80 - v40, 3)) us, \(fmt(v80 / max(v40, 1e-6), 2))x); slope \(fmt(s40, 3)) -> \(fmt(s80, 3)) us (+\(fmt(s80 - s40, 3)) us, \(fmt(s80 / max(s40, 1e-6), 2))x)")
            } else if let v40 = med64FB[40], let v80 = med64FB[80] {
                print("  Die-crossing step-up (40 -> 80 TGs, fb) [\(vName), tg=\(tg)]: \(fmt(v40, 3)) -> \(fmt(v80, 3)) us (+\(fmt(v80 - v40, 3)) us, \(fmt(v80 / max(v40, 1e-6), 2))x)")
            }
        }
    }
    print("")
}

// MARK: - Probe 3: MatMul M = 1..64 Crossover (C = A @ B^T, FP16 -> FP32)

@available(macOS 26.0, *)
func makeTensorFromBuffer(
    _ buf: MTLBuffer,
    cols: Int,
    rows: Int,
    dataType: MTLTensorDataType
) -> MTLTensor {
    let td = MTLTensorDescriptor()
    td.dataType = dataType
    td.dimensions = MTLTensorExtents([cols, rows])!
    td.strides = MTLTensorExtents([1, cols])!
    td.storageMode = buf.storageMode
    td.usage = [.compute]
    do {
        // Keep data_offset == 0 (AGXG15X clips trailing rows when data_offset > 0 on macOS 27.3 beta).
        return try buf.makeTensor(descriptor: td, offset: 0)
    } catch {
        fputs("error: makeTensor(cols=\(cols), rows=\(rows), dt=\(dataType.rawValue)) failed: \(error)\n", stderr)
        exit(1)
    }
}

@available(macOS 26.0, *)
func runProbe3(_ runner: MTL4Runner) {
    print("================================================================================")
    print("PROBE 3: MatMul M = 1..64 Crossover (C[M,N] = A[M,K] @ B[N,K]^T, FP16 -> FP32)")
    print("================================================================================")
    print("Layout: row-major NT (standard nn.Linear), storageModePrivate, MTLTensor offset=0.")
    print("Effective GB/s = (2*M*K + 2*N*K + 4*M*N) / median_s / 1e9; warmup=5, K=10.")
    print("")

    let msl = """
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    #include <metal_tensor>
    #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    using namespace metal;
    using namespace mpp::tensor_ops;

    struct GemmDims {
        uint M;
        uint N;
        uint K;
        uint pad;
    };

    kernel void fill_rng_f16(
        device half* dst [[buffer(0)]],
        constant uint& count [[buffer(1)]],
        constant uint& seed [[buffer(2)]],
        uint gid [[thread_position_in_grid]])
    {
        if (gid >= count) return;
        uint x = gid * 0x9E3779B9u + seed * 0x85EBCA6Bu + 0x243F6A88u;
        x ^= x >> 16;
        x *= 0x7FEB352Du;
        x ^= x >> 15;
        x *= 0x846CA68Bu;
        x ^= x >> 16;
        // High-entropy values in [-0.25, 0.25) so DRAM cannot zero-compress and dots stay small.
        float v = (float(x & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f) * 0.5f;
        dst[gid] = half(v);
    }

    kernel void fill_const_f32(
        device float* dst [[buffer(0)]],
        constant uint& count [[buffer(1)]],
        constant float& val [[buffer(2)]],
        uint gid [[thread_position_in_grid]])
    {
        if (gid < count) dst[gid] = val;
    }

    // 3a. SIMD-group GEMV: 4 simdgroups/TG (128 threads), 1 output col n per simdgroup,
    //     BM rows of A share each vectorized half4 load of B[n, k..k+3].
    template <uint BM>
    kernel void gemv_nt_bm(
        const device half* __restrict A [[buffer(0)]],
        const device half* __restrict B [[buffer(1)]],
        device float* __restrict C [[buffer(2)]],
        constant GemmDims& d [[buffer(3)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint sgid [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]])
    {
        const uint n = tgid.x * 4u + sgid;
        const uint m0 = tgid.y * BM;
        if (n >= d.N || m0 >= d.M) return;

        const uint K4 = d.K >> 2;
        const device half4* brow = reinterpret_cast<const device half4*>(B + size_t(n) * d.K);

        float4 acc[BM];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < BM; ++r) acc[r] = float4(0.0f);

        for (uint k4 = lane; k4 < K4; k4 += 32u) {
            float4 bv = float4(brow[k4]);
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < BM; ++r) {
                uint m = m0 + r;
                if (m < d.M) {
                    const device half4* arow = reinterpret_cast<const device half4*>(A + size_t(m) * d.K);
                    acc[r] = fma(float4(arow[k4]), bv, acc[r]);
                }
            }
        }

        #pragma clang loop unroll(full)
        for (uint r = 0u; r < BM; ++r) {
            float s = simd_sum(acc[r].x + acc[r].y + acc[r].z + acc[r].w);
            uint m = m0 + r;
            if (lane == 0u && m < d.M) {
                C[size_t(m) * d.N + n] = s;
            }
        }
    }

    template [[host_name("gemv_bm1")]] kernel void gemv_nt_bm<1>(const device half* __restrict, const device half* __restrict, device float* __restrict, constant GemmDims&, uint2, uint, uint);
    template [[host_name("gemv_bm2")]] kernel void gemv_nt_bm<2>(const device half* __restrict, const device half* __restrict, device float* __restrict, constant GemmDims&, uint2, uint, uint);
    template [[host_name("gemv_bm4")]] kernel void gemv_nt_bm<4>(const device half* __restrict, const device half* __restrict, device float* __restrict, constant GemmDims&, uint2, uint, uint);
    template [[host_name("gemv_bm8")]] kernel void gemv_nt_bm<8>(const device half* __restrict, const device half* __restrict, device float* __restrict, constant GemmDims&, uint2, uint, uint);

    // 3b. simdgroup_matrix tiled GEMM: BM=32, BN in {32, 64}, BK=32, 4 simdgroups (2x2),
    //     TG staging with +8 half padding (bank-conflict-free) and FP32 accumulation.
    template <uint BN>
    kernel void sg_gemm_32xBNx32(
        const device half* __restrict A [[buffer(0)]],
        const device half* __restrict B [[buffer(1)]],
        device float* __restrict C [[buffer(2)]],
        constant GemmDims& d [[buffer(3)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgid [[simdgroup_index_in_threadgroup]])
    {
        constexpr uint BM = 32u;
        constexpr uint BK = 32u;
        constexpr uint PAD = 8u;
        constexpr uint STRIDE = BK + PAD;
        constexpr uint SG_N_TILES = (BN / 2u) / 8u; // 2 for BN=32, 4 for BN=64

        union Smem {
            struct {
                half a[BM][STRIDE];
                half b[BN][STRIDE];
            } ab;
            float c[BM][BN];
        };
        threadgroup Smem smem;

        const uint m0 = tgid.y * BM;
        const uint n0 = tgid.x * BN;
        const uint sg_m = sgid >> 1; // 0..1
        const uint sg_n = sgid & 1u; // 0..1

        simdgroup_matrix<float, 8, 8> mc[2][SG_N_TILES];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < SG_N_TILES; ++j) {
                mc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }

        const bool fullM = (m0 + BM <= d.M);

        for (uint k0 = 0u; k0 < d.K; k0 += BK) {
            // Load As [32][32] = 256 half4s using 128 threads (2 iters)
            #pragma clang loop unroll(full)
            for (uint it = 0u; it < 2u; ++it) {
                uint idx = tid + it * 128u;
                uint r = idx >> 3;         // 0..31
                uint c = (idx & 7u) << 2;  // 0,4..28
                uint gm = m0 + r;
                half4 v = (fullM || gm < d.M)
                    ? *reinterpret_cast<const device half4*>(A + size_t(gm) * d.K + k0 + c)
                    : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&smem.ab.a[r][c]) = v;
            }
            // Load Bs [BN][32] = (BN*8) half4s using 128 threads
            constexpr uint B_ITERS = (BN * 8u) / 128u;
            #pragma clang loop unroll(full)
            for (uint it = 0u; it < B_ITERS; ++it) {
                uint idx = tid + it * 128u;
                uint r = idx >> 3;
                uint c = (idx & 7u) << 2;
                uint gn = n0 + r;
                half4 v = (gn < d.N)
                    ? *reinterpret_cast<const device half4*>(B + size_t(gn) * d.K + k0 + c)
                    : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&smem.ab.b[r][c]) = v;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_matrix<half, 8, 8> ma[2];
                simdgroup_matrix<half, 8, 8> mb[SG_N_TILES];
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i) {
                    simdgroup_load(ma[i], &smem.ab.a[sg_m * 16u + i * 8u][kk], STRIDE, ulong2(0), false);
                }
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < SG_N_TILES; ++j) {
                    simdgroup_load(mb[j], &smem.ab.b[sg_n * (BN / 2u) + j * 8u][kk], STRIDE, ulong2(0), true);
                }
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i) {
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < SG_N_TILES; ++j) {
                        simdgroup_multiply_accumulate(mc[i][j], ma[i], mb[j], mc[i][j]);
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (fullM && n0 + BN <= d.N) {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < SG_N_TILES; ++j) {
                    uint gm = m0 + sg_m * 16u + i * 8u;
                    uint gn = n0 + sg_n * (BN / 2u) + j * 8u;
                    simdgroup_store(mc[i][j], C + size_t(gm) * d.N + gn, d.N);
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 2u; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < SG_N_TILES; ++j) {
                    simdgroup_store(mc[i][j], &smem.c[sg_m * 16u + i * 8u][sg_n * (BN / 2u) + j * 8u], BN);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            constexpr uint TOTAL = BM * BN;
            for (uint idx = tid; idx < TOTAL; idx += 128u) {
                uint r = idx / BN;
                uint c = idx % BN;
                uint gm = m0 + r;
                uint gn = n0 + c;
                if (gm < d.M && gn < d.N) {
                    C[size_t(gm) * d.N + gn] = smem.c[r][c];
                }
            }
        }
    }

    template [[host_name("sg_32x32x32")]] kernel void sg_gemm_32xBNx32<32>(const device half* __restrict, const device half* __restrict, device float* __restrict, constant GemmDims&, uint2, uint, uint);
    template [[host_name("sg_32x64x32")]] kernel void sg_gemm_32xBNx32<64>(const device half* __restrict, const device half* __restrict, device float* __restrict, constant GemmDims&, uint2, uint, uint);

    // 3c. mpp::tensor_ops::matmul2d (NT: transpose_right = true)
    //     A has extents [K, M], B has extents [K, N], C has extents [N, M].
    template <int BM, int BN>
    kernel void mpp_gemm_dynk(
        tensor<device half, dextents<int32_t, 2>> A [[buffer(0)]],
        tensor<device half, dextents<int32_t, 2>> B [[buffer(1)]],
        tensor<device float, dextents<int32_t, 2>> C [[buffer(2)]],
        uint2 tgid [[threadgroup_position_in_grid]])
    {
        constexpr auto desc = matmul2d_descriptor(
            BM, BN, static_cast<int>(dynamic_extent),
            false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto mA = A.slice(0, int32_t(tgid.y) * BM);
        auto mB = B.slice(0, int32_t(tgid.x) * BN);
        auto mC = C.slice(int32_t(tgid.x) * BN, int32_t(tgid.y) * BM);
        auto acc = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
        op.run(mA, mB, acc);
        acc.store(mC);
    }

    template <int BM, int BN, int BK>
    kernel void mpp_gemm_tiled(
        tensor<device half, dextents<int32_t, 2>> A [[buffer(0)]],
        tensor<device half, dextents<int32_t, 2>> B [[buffer(1)]],
        tensor<device float, dextents<int32_t, 2>> C [[buffer(2)]],
        constant GemmDims& d [[buffer(3)]],
        uint2 tgid [[threadgroup_position_in_grid]])
    {
        constexpr auto desc = matmul2d_descriptor(
            BM, BN, BK,
            false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto acc = op.template get_destination_cooperative_tensor<decltype(A), decltype(B), float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }
        const int32_t K = int32_t(d.K);
        for (int32_t k = 0; k < K; k += BK) {
            auto mA = A.slice(k, int32_t(tgid.y) * BM);
            auto mB = B.slice(k, int32_t(tgid.x) * BN);
            op.run(mA, mB, acc);
        }
        auto mC = C.slice(int32_t(tgid.x) * BN, int32_t(tgid.y) * BM);
        acc.store(mC);
    }

    template [[host_name("mpp_32x32x32")]] kernel void mpp_gemm_tiled<32, 32, 32>(tensor<device half, dextents<int32_t, 2>>, tensor<device half, dextents<int32_t, 2>>, tensor<device float, dextents<int32_t, 2>>, constant GemmDims&, uint2);
    template [[host_name("mpp_64x64x32")]] kernel void mpp_gemm_tiled<64, 64, 32>(tensor<device half, dextents<int32_t, 2>>, tensor<device half, dextents<int32_t, 2>>, tensor<device float, dextents<int32_t, 2>>, constant GemmDims&, uint2);
    template [[host_name("mpp_32x32xK")]]  kernel void mpp_gemm_dynk<32, 32>(tensor<device half, dextents<int32_t, 2>>, tensor<device half, dextents<int32_t, 2>>, tensor<device float, dextents<int32_t, 2>>, uint2);
    template [[host_name("mpp_32x64xK")]]  kernel void mpp_gemm_dynk<32, 64>(tensor<device half, dextents<int32_t, 2>>, tensor<device half, dextents<int32_t, 2>>, tensor<device float, dextents<int32_t, 2>>, uint2);
    template [[host_name("mpp_64x64xK")]]  kernel void mpp_gemm_dynk<64, 64>(tensor<device half, dextents<int32_t, 2>>, tensor<device half, dextents<int32_t, 2>>, tensor<device float, dextents<int32_t, 2>>, uint2);
    """

    let lib = compileMSL41(msl, label: "probe3_matmul", fastMath: true)
    let fillF16PSO = makePSO(lib, "fill_rng_f16")
    let fillF32PSO = makePSO(lib, "fill_const_f32")

    let gemvPSOs: [Int: MTLComputePipelineState] = [
        1: makePSO(lib, "gemv_bm1"),
        2: makePSO(lib, "gemv_bm2"),
        4: makePSO(lib, "gemv_bm4"),
        8: makePSO(lib, "gemv_bm8"),
    ]
    let sg32PSO = makePSO(lib, "sg_32x32x32")
    let sg64PSO = makePSO(lib, "sg_32x64x32")
    let mpp32TiledPSO = makePSO(lib, "mpp_32x32x32")
    let mpp64TiledPSO = makePSO(lib, "mpp_64x64x32")
    let mpp32DynPSO = makePSO(lib, "mpp_32x32xK")
    let mpp32x64DynPSO = makePSO(lib, "mpp_32x64xK")
    let mpp64DynPSO = makePSO(lib, "mpp_64x64xK")

    func fillRngF16(_ buf: MTLBuffer, count: Int, seed: UInt32) {
        var c = UInt32(count)
        var s = seed
        let cb = classicQueue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(fillF16PSO)
        enc.setBuffer(buf, offset: 0, index: 0)
        enc.setBytes(&c, length: 4, index: 1)
        enc.setBytes(&s, length: 4, index: 2)
        let tg = 256
        enc.dispatchThreadgroups(MTLSize(width: (count + tg - 1) / tg, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let err = cb.error { fputs("fillRngF16 error: \(err)\n", stderr); exit(1) }
    }

    func fillConstF32(_ buf: MTLBuffer, count: Int, val: Float) {
        var c = UInt32(count)
        var v = val
        let cb = classicQueue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(fillF32PSO)
        enc.setBuffer(buf, offset: 0, index: 0)
        enc.setBytes(&c, length: 4, index: 1)
        enc.setBytes(&v, length: 4, index: 2)
        let tg = 256
        enc.dispatchThreadgroups(MTLSize(width: (count + tg - 1) / tg, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let err = cb.error { fputs("fillConstF32 error: \(err)\n", stderr); exit(1) }
    }

    struct KernelSpec {
        let name: String
        let isMPP: Bool
        let pso: (Int) -> MTLComputePipelineState
        let grid: (Int, Int) -> MTLSize
        let tg: MTLSize
    }

    let specs: [KernelSpec] = [
        KernelSpec(
            name: "gemv_1row",
            isMPP: false,
            pso: { _ in gemvPSOs[1]! },
            grid: { M, N in MTLSize(width: (N + 3) / 4, height: M, depth: 1) },
            tg: MTLSize(width: 128, height: 1, depth: 1)),
        KernelSpec(
            name: "gemv_bm",
            isMPP: false,
            pso: { M in
                let bm = M <= 1 ? 1 : (M <= 2 ? 2 : (M <= 4 ? 4 : 8))
                return gemvPSOs[bm]!
            },
            grid: { M, N in
                let bm = M <= 1 ? 1 : (M <= 2 ? 2 : (M <= 4 ? 4 : 8))
                return MTLSize(width: (N + 3) / 4, height: (M + bm - 1) / bm, depth: 1)
            },
            tg: MTLSize(width: 128, height: 1, depth: 1)),
        KernelSpec(
            name: "sg_32x32x32",
            isMPP: false,
            pso: { _ in sg32PSO },
            grid: { M, N in MTLSize(width: (N + 31) / 32, height: (M + 31) / 32, depth: 1) },
            tg: MTLSize(width: 128, height: 1, depth: 1)),
        KernelSpec(
            name: "sg_32x64x32",
            isMPP: false,
            pso: { _ in sg64PSO },
            grid: { M, N in MTLSize(width: (N + 63) / 64, height: (M + 31) / 32, depth: 1) },
            tg: MTLSize(width: 128, height: 1, depth: 1)),
        KernelSpec(
            name: "mpp_32x32x32",
            isMPP: true,
            pso: { _ in mpp32TiledPSO },
            grid: { M, N in MTLSize(width: (N + 31) / 32, height: (M + 31) / 32, depth: 1) },
            tg: MTLSize(width: 128, height: 1, depth: 1)),
        KernelSpec(
            name: "mpp_64x64x32",
            isMPP: true,
            pso: { _ in mpp64TiledPSO },
            grid: { M, N in MTLSize(width: (N + 63) / 64, height: (M + 63) / 64, depth: 1) },
            tg: MTLSize(width: 128, height: 1, depth: 1)),
        KernelSpec(
            name: "mpp_32x32xK",
            isMPP: true,
            pso: { _ in mpp32DynPSO },
            grid: { M, N in MTLSize(width: (N + 31) / 32, height: (M + 31) / 32, depth: 1) },
            tg: MTLSize(width: 128, height: 1, depth: 1)),
        KernelSpec(
            name: "mpp_32x64xK",
            isMPP: true,
            pso: { _ in mpp32x64DynPSO },
            grid: { M, N in MTLSize(width: (N + 63) / 64, height: (M + 31) / 32, depth: 1) },
            tg: MTLSize(width: 128, height: 1, depth: 1)),
        KernelSpec(
            name: "mpp_64x64xK",
            isMPP: true,
            pso: { _ in mpp64DynPSO },
            grid: { M, N in MTLSize(width: (N + 63) / 64, height: (M + 63) / 64, depth: 1) },
            tg: MTLSize(width: 128, height: 1, depth: 1)),
    ]

    let dimsBuf = makeSharedBuffer(16, label: "gemmDims")

    // --- Correctness verification on (4,64,64) and (64,64,64) ---
    for (vM, vN, vK) in [(4, 64, 64), (1, 64, 64), (64, 64, 64)] {
        let aShared = makeSharedBuffer(vM * vK * 2, label: "vA_s")
        let bShared = makeSharedBuffer(vN * vK * 2, label: "vB_s")
        let cShared = makeSharedBuffer(vM * vN * 4, label: "vC_s")
        let aPriv = makePrivateBuffer(vM * vK * 2, label: "vA_p")
        let bPriv = makePrivateBuffer(vN * vK * 2, label: "vB_p")
        let cPriv = makePrivateBuffer(vM * vN * 4, label: "vC_p")
        let aPtr = aShared.contents().bindMemory(to: Float16.self, capacity: vM * vK)
        let bPtr = bShared.contents().bindMemory(to: Float16.self, capacity: vN * vK)
        for i in 0..<(vM * vK) { aPtr[i] = Float16(Float(((i * 7 + 3) % 13) - 6) * 0.125) }
        for i in 0..<(vN * vK) { bPtr[i] = Float16(Float(((i * 5 + 1) % 11) - 5) * 0.125) }
        blitCopy(src: aShared, dst: aPriv, bytes: vM * vK * 2)
        blitCopy(src: bShared, dst: bPriv, bytes: vN * vK * 2)

        var ref = [Float](repeating: 0, count: vM * vN)
        for m in 0..<vM {
            for n in 0..<vN {
                var s: Double = 0
                for k in 0..<vK {
                    s += Double(aPtr[m * vK + k]) * Double(bPtr[n * vK + k])
                }
                ref[m * vN + n] = Float(s)
            }
        }

        dimsBuf.contents().storeBytes(of: SIMD4<UInt32>(UInt32(vM), UInt32(vN), UInt32(vK), 0), as: SIMD4<UInt32>.self)
        let tA = makeTensorFromBuffer(aPriv, cols: vK, rows: vM, dataType: .float16)
        let tB = makeTensorFromBuffer(bPriv, cols: vK, rows: vN, dataType: .float16)
        let tC = makeTensorFromBuffer(cPriv, cols: vN, rows: vM, dataType: .float32)

        let tblBuf = runner.makeArgTable(maxBuffers: 4)
        tblBuf.setAddress(aPriv.gpuAddress, index: 0)
        tblBuf.setAddress(bPriv.gpuAddress, index: 1)
        tblBuf.setAddress(cPriv.gpuAddress, index: 2)
        tblBuf.setAddress(dimsBuf.gpuAddress, index: 3)

        let tblMPP = runner.makeArgTable(maxBuffers: 4)
        tblMPP.setResource(tA.gpuResourceID, bufferIndex: 0)
        tblMPP.setResource(tB.gpuResourceID, bufferIndex: 1)
        tblMPP.setResource(tC.gpuResourceID, bufferIndex: 2)
        tblMPP.setAddress(dimsBuf.gpuAddress, index: 3)

        let rsBuf = runner.makeResidencySet([aPriv, bPriv, cPriv, dimsBuf])
        let rsMPP = runner.makeResidencySet([aPriv, bPriv, cPriv, tA, tB, tC, dimsBuf])

        var maxErrSummary: [String] = []
        for sp in specs {
            // Poison C with 99.0f to verify mode::multiply overwrites rather than accumulates.
            fillConstF32(cPriv, count: vM * vN, val: 99.0)
            let pso = sp.pso(vM)
            let g = sp.grid(vM, vN)
            _ = runner.runOnce(
                label: "verify_\(sp.name)_\(vM)x\(vN)x\(vK)",
                residencySets: [sp.isMPP ? rsMPP : rsBuf],
                useCounterHeap: false
            ) { enc in
                enc.setComputePipelineState(pso)
                enc.setArgumentTable(sp.isMPP ? tblMPP : tblBuf)
                enc.dispatchThreadgroups(threadgroupsPerGrid: g, threadsPerThreadgroup: sp.tg)
            }
            blitCopy(src: cPriv, dst: cShared, bytes: vM * vN * 4)
            let got = cShared.contents().bindMemory(to: Float.self, capacity: vM * vN)
            var maxErr: Float = 0
            for idx in 0..<(vM * vN) {
                let e = abs(got[idx] - ref[idx])
                if e > maxErr { maxErr = e }
            }
            if maxErr > 1e-2 || maxErr.isNaN {
                fputs("FAIL: verify \(sp.name) on (\(vM),\(vN),\(vK)) maxErr=\(maxErr) (got[0]=\(got[0]) want[0]=\(ref[0]))\n", stderr)
                exit(1)
            }
            maxErrSummary.append("\(sp.name)=\(String(format: "%.1e", maxErr))")
        }
        print("  [VERIFY OK] (\(vM),\(vN),\(vK)): \(maxErrSummary.joined(separator: ", "))")
    }
    print("")

    // --- Benchmark ---
    warmGPUClocks()
    let shapes: [(label: String, N: Int, K: Int)] = [
        ("4096x4096", 4096, 4096),
        ("19968x6656", 19968, 6656),
    ]
    let mValues = [1, 2, 4, 8, 16, 32, 64]

    for shape in shapes {
        let N = shape.N
        let K = shape.K
        let bBytes = N * K * 2
        let bPriv = makePrivateBuffer(bBytes, label: "B_\(shape.label)")
        fillRngF16(bPriv, count: N * K, seed: 101)
        let tB = makeTensorFromBuffer(bPriv, cols: K, rows: N, dataType: .float16)
        warmGPUClocks()

        print("--- Shape N=\(N), K=\(K) (B = \(fmt(Double(bBytes) / 1e6, 1)) MB FP16) ---")
        print("\(padL("M", 3)) | \(padR("kernel", 14)) | \(padL("ch_med_us", 10)) | \(padL("ch_min_us", 10)) | \(padL("fb_med_us", 10)) | \(padL("TFLOP/s", 8)) | \(padL("GB/s", 8)) | \(padL("best?", 5))")
        print(String(repeating: "-", count: 88))

        var winners: [(M: Int, best: String, us: Double, tflops: Double, gbps: Double)] = []
        var bestByFamily: [Int: (gemv: Double, sg: Double, mpp: Double)] = [:]

        for M in mValues {
            let aPriv = makePrivateBuffer(M * K * 2, label: "A_\(M)")
            let cPriv = makePrivateBuffer(M * N * 4, label: "C_\(M)")
            fillRngF16(aPriv, count: M * K, seed: UInt32(200 + M))
            dimsBuf.contents().storeBytes(of: SIMD4<UInt32>(UInt32(M), UInt32(N), UInt32(K), 0), as: SIMD4<UInt32>.self)

            let tA = makeTensorFromBuffer(aPriv, cols: K, rows: M, dataType: .float16)
            let tC = makeTensorFromBuffer(cPriv, cols: N, rows: M, dataType: .float32)

            let tblBuf = runner.makeArgTable(maxBuffers: 4)
            tblBuf.setAddress(aPriv.gpuAddress, index: 0)
            tblBuf.setAddress(bPriv.gpuAddress, index: 1)
            tblBuf.setAddress(cPriv.gpuAddress, index: 2)
            tblBuf.setAddress(dimsBuf.gpuAddress, index: 3)

            let tblMPP = runner.makeArgTable(maxBuffers: 4)
            tblMPP.setResource(tA.gpuResourceID, bufferIndex: 0)
            tblMPP.setResource(tB.gpuResourceID, bufferIndex: 1)
            tblMPP.setResource(tC.gpuResourceID, bufferIndex: 2)
            tblMPP.setAddress(dimsBuf.gpuAddress, index: 3)

            let rsBuf = runner.makeResidencySet([aPriv, bPriv, cPriv, dimsBuf])
            let rsMPP = runner.makeResidencySet([aPriv, bPriv, cPriv, tA, tB, tC, dimsBuf])

            let flops = 2.0 * Double(M) * Double(N) * Double(K)
            let bytes = Double(2 * M * K + 2 * N * K + 4 * M * N)

            struct Row {
                let name: String
                let chMedUs: Double?
                let chMinUs: Double?
                let fbMedUs: Double?
                let primarySec: Double
            }
            var rows: [Row] = []
            for sp in specs {
                let pso = sp.pso(M)
                let g = sp.grid(M, N)
                let t = runner.bench(
                    label: "\(shape.label)_M\(M)_\(sp.name)",
                    warmup: 5,
                    iters: 10,
                    residencySets: [sp.isMPP ? rsMPP : rsBuf]
                ) { enc in
                    enc.setComputePipelineState(pso)
                    enc.setArgumentTable(sp.isMPP ? tblMPP : tblBuf)
                    enc.dispatchThreadgroups(threadgroupsPerGrid: g, threadsPerThreadgroup: sp.tg)
                }
                let primary = t.counter?.medianSec ?? t.feedback?.medianSec ?? t.wall!.medianSec
                rows.append(Row(
                    name: sp.name,
                    chMedUs: t.counter?.medianUs,
                    chMinUs: t.counter?.minUs,
                    fbMedUs: t.feedback?.medianUs,
                    primarySec: primary))
            }

            let bestRow = rows.min(by: { $0.primarySec < $1.primarySec })!
            var bGemv = Double.infinity, bSG = Double.infinity, bMPP = Double.infinity
            for r in rows {
                let us = r.primarySec * 1e6
                if r.name.hasPrefix("gemv") { bGemv = min(bGemv, us) }
                else if r.name.hasPrefix("sg_") { bSG = min(bSG, us) }
                else if r.name.hasPrefix("mpp_") { bMPP = min(bMPP, us) }
                let tf = flops / r.primarySec / 1e12
                let bw = bytes / r.primarySec / 1e9
                let chMedS = r.chMedUs.map { fmt($0, 2) } ?? "N/A"
                let chMinS = r.chMinUs.map { fmt($0, 2) } ?? "N/A"
                let fbMedS = r.fbMedUs.map { fmt($0, 2) } ?? "N/A"
                let mark = (r.name == bestRow.name) ? "<==" : ""
                print("\(padL("\(M)", 3)) | \(padR(r.name, 14)) | \(padL(chMedS, 10)) | \(padL(chMinS, 10)) | \(padL(fbMedS, 10)) | \(padL(fmt(tf, 2), 8)) | \(padL(fmt(bw, 1), 8)) | \(padL(mark, 5))")
            }
            bestByFamily[M] = (bGemv, bSG, bMPP)
            winners.append((M, bestRow.name, bestRow.primarySec * 1e6, flops / bestRow.primarySec / 1e12, bytes / bestRow.primarySec / 1e9))
            print(String(repeating: "-", count: 88))
            fflush(stdout)
        }

        print("Crossover summary (\(shape.label)) — best kernel per M (us):")
        for w in winners {
            let f = bestByFamily[w.M]!
            print("  M=\(padL("\(w.M)", 2)): winner=\(padR(w.best, 13)) \(padL(fmt(w.us, 2), 8)) us (\(fmt(w.tflops, 2)) TF/s, \(fmt(w.gbps, 1)) GB/s)  [best gemv=\(fmt(f.gemv, 2)), sg=\(fmt(f.sg, 2)), mpp=\(fmt(f.mpp, 2))]")
        }
        let sgBeatsGemv = mValues.first { let f = bestByFamily[$0]!; return f.sg < f.gemv }
        let mppBeatsGemv = mValues.first { let f = bestByFamily[$0]!; return f.mpp < f.gemv }
        let mppBeatsSG = mValues.first { let f = bestByFamily[$0]!; return f.mpp < f.sg }
        print("  First M where sg < gemv:  \(sgBeatsGemv.map { "\($0)" } ?? "never in [1..64]")")
        print("  First M where mpp < gemv: \(mppBeatsGemv.map { "\($0)" } ?? "never in [1..64]")")
        print("  First M where mpp < sg:   \(mppBeatsSG.map { "\($0)" } ?? "never in [1..64]")")
        print("")
    }
}

// MARK: - Main

if selectedProbe == "all" || selectedProbe == "1" {
    runProbe1()
}

if selectedProbe == "all" || selectedProbe == "2" || selectedProbe == "3" {
    let hasMetal4 = MTLGPUFamily(rawValue: 5002).map { device.supportsFamily($0) } ?? false
    guard #available(macOS 26.0, *), hasMetal4 else {
        fputs("error: Metal 4 unavailable on this device/OS\n", stderr)
        exit(1)
    }
    let runner = MTL4Runner(device)
    if selectedProbe == "all" || selectedProbe == "2" {
        runProbe2(runner)
    }
    if selectedProbe == "all" || selectedProbe == "3" {
        runProbe3(runner)
    }
}
