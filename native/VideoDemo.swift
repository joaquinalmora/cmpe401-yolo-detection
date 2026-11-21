import AppKit
import CoreML
import ImageIO

let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue

func imageFrom(_ buffer: CVPixelBuffer) throws -> CGImage {
    CVPixelBufferLockBaseAddress(buffer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
    let bytes = CVPixelBufferGetBytesPerRow(buffer) * CVPixelBufferGetHeight(buffer)
    let data = Data(bytes: CVPixelBufferGetBaseAddress(buffer)!, count: bytes)
    let provider = CGDataProvider(data: data as CFData)!
    guard let image = CGImage(width: CVPixelBufferGetWidth(buffer), height: CVPixelBufferGetHeight(buffer),
                             bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
                             space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGBitmapInfo(rawValue: bitmapInfo),
                             provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent) else {
        throw DemoError.message("Could not construct the decoded frame image")
    }
    return image
}

struct Detection {
    let classID: Int
    let confidence: Double
    let box: CGRect
    var json: [String: Any] {
        ["class_id": classID, "confidence": confidence,
         "box": [box.minX, box.minY, box.maxX, box.maxY]]
    }
}

let names = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]

func overlap(_ a: CGRect, _ b: CGRect) -> Double {
    let intersection = a.intersection(b)
    let area = intersection.isNull ? 0 : intersection.width * intersection.height
    return area / (a.width * a.height + b.width * b.height - area)
}

struct Letterbox {
    let scale: Double
    let left: Double
    let top: Double
    let width: Int
    let height: Int
    init(width: Int, height: Int, inputSize: Int) {
        self.width = width; self.height = height
        scale = min(Double(inputSize) / Double(width), Double(inputSize) / Double(height))
        left = ((Double(inputSize) - (Double(width) * scale).rounded(.toNearestOrEven)) / 2 - 0.1).rounded()
        top = ((Double(inputSize) - (Double(height) * scale).rounded(.toNearestOrEven)) / 2 - 0.1).rounded()
    }
    func restore(_ values: [Double]) -> CGRect {
        let x1 = (values[0] - values[2] / 2 - left) / scale
        let y1 = (values[1] - values[3] / 2 - top) / scale
        let x2 = (values[0] + values[2] / 2 - left) / scale
        let y2 = (values[1] + values[3] / 2 - top) / scale
        return CGRect(x: x1, y: y1, width: x2 - x1, height: y2 - y1)
    }
}

func decode(_ rows: [[Double]], letterbox: Letterbox, confidence: Double) -> [Detection] {
    var candidates: [Detection] = []
    for row in rows {
        let scores = Array(row[4...])
        let classID = scores.firstIndex(of: scores.max()!)!
        if scores[classID] >= confidence {
            candidates.append(Detection(classID: classID, confidence: scores[classID], box: letterbox.restore(row)))
        }
    }
    candidates.sort { $0.confidence > $1.confidence }
    var kept: [Detection] = []
    for candidate in candidates {
        if !kept.contains(where: { $0.classID == candidate.classID && overlap($0.box, candidate.box) > 0.7 }) {
            kept.append(candidate)
            if kept.count == 300 { break }
        }
    }
    let bounds = CGRect(x: 0, y: 0, width: letterbox.width, height: letterbox.height)
    return kept.map { detection in
        let x1 = min(max(detection.box.minX, 0), bounds.width)
        let y1 = min(max(detection.box.minY, 0), bounds.height)
        let x2 = min(max(detection.box.maxX, 0), bounds.width)
        let y2 = min(max(detection.box.maxY, 0), bounds.height)
        return Detection(classID: detection.classID, confidence: detection.confidence,
                         box: CGRect(x: x1, y: y1, width: x2 - x1, height: y2 - y1))
    }
}

final class Predictor {
    let model: MLModel?
    let fixture: Bool
    let inputSize: Int
    let anchorCount: Int
    
    init(path: String?, fixture: Bool, fixtureInputSize: Int) throws {
        self.fixture = fixture
        if let path {
            let configuration = MLModelConfiguration()
            configuration.computeUnits = .cpuAndNeuralEngine
            let url = URL(fileURLWithPath: path)
            let compiled = url.pathExtension == "mlmodelc" ? url : try MLModel.compileModel(at: url)
            model = try MLModel(contentsOf: compiled, configuration: configuration)
            let description = model!.modelDescription
            guard let image = description.inputDescriptionsByName["image"]?.imageConstraint,
                  [640, 960].contains(image.pixelsWide), image.pixelsHigh == image.pixelsWide else {
                throw DemoError.message("Expected a square RGB 640 or 960 raw-output model")
            }
            inputSize = image.pixelsWide
        } else { model = nil; inputSize = fixtureInputSize }
        let size = inputSize
        anchorCount = [8, 16, 32].reduce(0) { $0 + (size / $1) * (size / $1) }
        if let model {
            let outputs = model.modelDescription.outputDescriptionsByName.values
            guard outputs.count == 1, let raw = outputs.first?.multiArrayConstraint,
                  raw.shape.map({ $0.intValue }) == [1, 14, anchorCount], raw.dataType == .float32 else {
                throw DemoError.message("Expected one ten-class raw Float32 YOLO output with matching anchor geometry")
            }
        }
    }

    func predict(_ pixelBuffer: CVPixelBuffer, confidence: Double) throws -> [Detection] {
        let width = CVPixelBufferGetWidth(pixelBuffer), height = CVPixelBufferGetHeight(pixelBuffer)
        let letterbox = Letterbox(width: width, height: height, inputSize: inputSize)
        if fixture {
            let factor = Double(inputSize) / 640
            var a = [320.0, 320, 320, 180].map { $0 * factor } + Array(repeating: 0.0, count: 10)
            a[7] = 0.9
            var b = a; b[7] = 0.8
            var c = a; c[7] = 0; c[8] = 0.7
            var rows = [a, b, c]
            if inputSize == 960 {
                var edge = [-80.0, 320, 320, 180].map { $0 * factor } + Array(repeating: 0.0, count: 10)
                edge[10] = 0.6
                var suppressed = edge; suppressed[0] = -128 * factor; suppressed[10] = 0.5
                rows += [edge, suppressed]
            }
            return decode(rows, letterbox: letterbox, confidence: confidence)
        }
        var destination: CVPixelBuffer?
        let status = CVPixelBufferCreate(kCFAllocatorDefault, inputSize, inputSize, kCVPixelFormatType_32BGRA,
                                         [kCVPixelBufferCGImageCompatibilityKey: true,
                                          kCVPixelBufferCGBitmapContextCompatibilityKey: true] as CFDictionary, &destination)
        guard status == kCVReturnSuccess, let destination else { throw DemoError.message("Pixel buffer allocation failed") }
        CVPixelBufferLockBaseAddress(destination, [])
        let graphics = CGContext(data: CVPixelBufferGetBaseAddress(destination), width: inputSize, height: inputSize,
                                 bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(destination),
                                 space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: bitmapInfo)!
        graphics.setFillColor(CGColor(gray: 114.0 / 255, alpha: 1))
        graphics.fill(CGRect(x: 0, y: 0, width: inputSize, height: inputSize))
        graphics.interpolationQuality = .low
        let resizedWidth = (Double(width) * letterbox.scale).rounded(.toNearestOrEven)
        let resizedHeight = (Double(height) * letterbox.scale).rounded(.toNearestOrEven)
        graphics.draw(try imageFrom(pixelBuffer), in: CGRect(x: letterbox.left, y: Double(inputSize) - resizedHeight - letterbox.top,
                                                           width: resizedWidth, height: resizedHeight))
        CVPixelBufferUnlockBaseAddress(destination, [])
        let input = try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: destination)])
        let prediction = try model!.prediction(from: input)
        let arrays = prediction.featureNames.compactMap { prediction.featureValue(for: $0)?.multiArrayValue }
        guard let raw = arrays.first, raw.shape.map({ $0.intValue }) == [1, 14, anchorCount], raw.dataType == .float32 else {
            throw DemoError.message("Expected raw output matching the ten-class YOLO11n input geometry")
        }
        let values = raw.dataPointer.assumingMemoryBound(to: Float.self)
        let strides = raw.strides.map { $0.intValue }
        var rows: [[Double]] = []
        for anchor in 0..<anchorCount {
            let offset = anchor * strides[2]
            var best = Float(0)
            for channel in 4..<14 { best = max(best, values[offset + channel * strides[1]]) }
            if Double(best) < confidence { continue }
            rows.append((0..<14).map { Double(values[offset + $0 * strides[1]]) })
        }
        return decode(rows, letterbox: letterbox, confidence: confidence)
    }
}

enum DemoError: Error { case message(String) }

final class Canvas: NSView {
    var image: CGImage?
    var detections: [Detection] = []
    var caption = ""
    override var isFlipped: Bool { true }
    override func draw(_ dirtyRect: NSRect) {
        NSColor.black.setFill(); bounds.fill()
        guard let image, let graphics = NSGraphicsContext.current?.cgContext else { return }
        let scale = min(bounds.width / Double(image.width), (bounds.height - 44) / Double(image.height))
        let rect = CGRect(x: (bounds.width - Double(image.width) * scale) / 2, y: 44,
                          width: Double(image.width) * scale, height: Double(image.height) * scale)
        graphics.saveGState()
        graphics.translateBy(x: rect.minX, y: rect.maxY)
        graphics.scaleBy(x: scale, y: -scale)
        graphics.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        graphics.restoreGState()
        for detection in detections {
            let b = detection.box
            let frame = CGRect(x: rect.minX + b.minX * scale, y: rect.minY + b.minY * scale,
                               width: b.width * scale, height: b.height * scale)
            NSColor.systemGreen.setStroke()
            let path = NSBezierPath(rect: frame); path.lineWidth = 2; path.stroke()
            let text = "\(names[detection.classID]) \(Int(detection.confidence * 100))%"
            (text as NSString).draw(at: frame.origin, withAttributes: [.foregroundColor: NSColor.white,
                                                                     .backgroundColor: NSColor.black])
        }
        (caption as NSString).draw(at: NSPoint(x: 16, y: 14), withAttributes: [.foregroundColor: NSColor.white,
                                                                                     .font: NSFont.monospacedSystemFont(ofSize: 13, weight: .regular)])
    }
}

struct Options {
    var video = "", report = "", model: String?, capture: String?
    var fixture = false, headless = false
    var fixtureInputSize = 640
    var seconds = 30.0, confidence = 0.25, fps = 30.0, fixtureDelayMS = 0.0
    init() throws {
        var arguments = Array(CommandLine.arguments.dropFirst())
        while !arguments.isEmpty {
            let flag = arguments.removeFirst()
            if flag == "--fixture" { fixture = true; continue }
            if flag == "--headless" { headless = true; continue }
            guard !arguments.isEmpty else { throw DemoError.message("Missing value for \(flag)") }
            let value = arguments.removeFirst()
            switch flag {
            case "--video": video = value
            case "--report": report = value
            case "--model": model = value
            case "--capture": capture = value
            case "--seconds": seconds = Double(value) ?? -1
            case "--confidence": confidence = Double(value) ?? -1
            case "--fps": fps = Double(value) ?? -1
            case "--fixture-delay-ms": fixtureDelayMS = Double(value) ?? -1
            case "--fixture-input-size": fixtureInputSize = Int(value) ?? -1
            default: throw DemoError.message("Unknown option \(flag)")
            }
        }
        guard !video.isEmpty, !report.isEmpty, fixture != (model != nil), seconds > 0, seconds <= 120,
              confidence >= 0, confidence <= 1, fps > 0, fps <= 60, fixtureDelayMS >= 0, fixtureDelayMS <= 1000, (fixture || fixtureDelayMS == 0), [640, 960].contains(fixtureInputSize) else {
            throw DemoError.message("Usage: yolo-video --video FILE --report NEW.json (--model FILE | --fixture) [--headless] [--seconds 1..120] [--confidence 0..1] [--fps 1..60]")
        }
        guard !FileManager.default.fileExists(atPath: report), capture.map({ !FileManager.default.fileExists(atPath: $0) }) ?? true else { throw DemoError.message("Output exists; choose a fresh path") }
    }
}

final class Decoder {
    let process = Process()
    let pipe = Pipe()
    let width: Int
    let height: Int
    let fps: Double
    var index = 0
    init(path: String, seconds: Double, fps: Double) throws {
        self.fps = fps
        let probe = Process(), result = Pipe()
        probe.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        probe.arguments = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:stream_side_data=rotation", "-of", "json", path]
        probe.standardOutput = result
        try probe.run()
        let metadata = try JSONSerialization.jsonObject(with: result.fileHandleForReading.readDataToEndOfFile()) as! [String: Any]
        probe.waitUntilExit()
        guard probe.terminationStatus == 0, let stream = (metadata["streams"] as? [[String: Any]])?.first else { throw DemoError.message("Video has no readable video track") }
        width = stream["width"] as! Int; height = stream["height"] as! Int
        let rotations = stream["side_data_list"] as? [[String: Any]] ?? []
        guard !rotations.contains(where: { ($0["rotation"] as? Int ?? 0) != 0 }) else { throw DemoError.message("Rotate clip pixels upright before playback") }
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = ["ffmpeg", "-v", "error", "-threads", "2", "-i", path, "-t", String(seconds), "-an", "-vf", "fps=\(fps)", "-threads", "2", "-pix_fmt", "bgra", "-f", "rawvideo", "pipe:1"]
        process.standardOutput = pipe
        try process.run()
    }
    func next() throws -> CVPixelBuffer? {
        let count = width * height * 4
        var data = Data()
        while data.count < count {
            let part = try pipe.fileHandleForReading.read(upToCount: count - data.count) ?? Data()
            if part.isEmpty { break }
            data.append(part)
        }
        if data.isEmpty {
            process.waitUntilExit()
            guard process.terminationStatus == 0 else { throw DemoError.message("ffmpeg decode failed") }
            return nil
        }
        guard data.count == count else { throw DemoError.message("Incomplete raw frame") }
        var buffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA, nil, &buffer)
        guard status == kCVReturnSuccess, let buffer else { throw DemoError.message("Frame allocation failed") }
        CVPixelBufferLockBaseAddress(buffer, [])
        data.withUnsafeBytes { bytes in
            for row in 0..<height {
                memcpy(CVPixelBufferGetBaseAddress(buffer)!.advanced(by: row * CVPixelBufferGetBytesPerRow(buffer)), bytes.baseAddress!.advanced(by: row * width * 4), width * 4)
            }
        }
        CVPixelBufferUnlockBaseAddress(buffer, [])
        index += 1
        return buffer
    }
    func stop() {
        pipe.fileHandleForReading.closeFile()
        if process.isRunning { process.terminate(); process.waitUntilExit() }
    }
}

final class Playback: NSObject, NSWindowDelegate {
    let options: Options
    let predictor: Predictor
    let decoder: Decoder
    let start = ProcessInfo.processInfo.systemUptime
    var decoded = 0, inferred = 0, rendered = 0, dropped = 0
    var inferTimes: [Double] = [], ages: [Double] = []
    var firstDetection: Double?, firstDetections: [[String: Any]] = []
    var inferredFrameIDs: [Int] = [], playbackAges: [Double] = []
    var frameResults: [[String: Any]] = []
    var firstPrediction: Double?
    var timer: Timer?, window: NSWindow?, canvas: Canvas?
    var pending: (CVPixelBuffer, Double, Int)?, busy = false, doneDecoding = false, finished = false
    var nextSample: CVPixelBuffer?
    init(options: Options) throws {
        self.options = options
        predictor = try Predictor(path: options.model, fixture: options.fixture, fixtureInputSize: options.fixtureInputSize)
        decoder = try Decoder(path: options.video, seconds: options.seconds, fps: options.fps)
        super.init()
    }

    func run() throws {
        if options.headless {
            while let sample = try decoder.next() {
                if ProcessInfo.processInfo.systemUptime - start > options.seconds { break }
                decoded += 1
                try infer(sample, decodedAt: ProcessInfo.processInfo.systemUptime, frameID: decoded)
            }
            try finish()
        } else {
            let app = NSApplication.shared
            app.setActivationPolicy(.regular)
            let view = Canvas(frame: CGRect(x: 0, y: 0, width: 960, height: 600))
            let window = NSWindow(contentRect: view.frame, styleMask: [.titled, .closable, .resizable], backing: .buffered, defer: false)
            window.title = options.fixture ? "YOLO playback · synthetic predictions" : "YOLO playback · Core ML"
            window.contentView = view; window.delegate = self; window.center(); window.makeKeyAndOrderFront(nil)
            self.window = window; canvas = view
            app.activate(ignoringOtherApps: true)
            timer = Timer.scheduledTimer(withTimeInterval: 1.0 / 60, repeats: true) { [self] _ in tick() }
            app.run()
        }
    }
    func tick() {
        if finished { return }
        let elapsed = ProcessInfo.processInfo.systemUptime - start
        if elapsed >= options.seconds { doneDecoding = true; nextSample = nil }
        while !doneDecoding {
            if nextSample == nil {
                do { nextSample = try decoder.next() } catch { fail(error); return }
            }
            guard let sample = nextSample else { doneDecoding = true; break }
            if Double(decoder.index - 1) / options.fps > elapsed { break }
            decoded += 1
            if pending != nil { dropped += 1 }
            pending = (sample, ProcessInfo.processInfo.systemUptime, decoded); nextSample = nil
        }
        if !busy, let sample = pending {
            pending = nil; busy = true
            let decodedAt = sample.1
            DispatchQueue.global(qos: .userInitiated).async { [self] in
                do {
                    try infer(sample.0, decodedAt: decodedAt, frameID: sample.2)
                    DispatchQueue.main.async { [self] in busy = false; tick() }
                } catch {
                    DispatchQueue.main.async { [self] in fail(error) }
                }
            }
        } else if doneDecoding && !busy {
            do { try finish() } catch { fail(error) }
        }
    }
    func infer(_ buffer: CVPixelBuffer, decodedAt: Double, frameID: Int) throws {
        let began = ProcessInfo.processInfo.systemUptime
        if options.fixtureDelayMS > 0 { Thread.sleep(forTimeInterval: options.fixtureDelayMS / 1000) }
        let detections = try predictor.predict(buffer, confidence: options.confidence)
        let duration = (ProcessInfo.processInfo.systemUptime - began) * 1000
        let image = try imageFrom(buffer)
        let record = {
            self.inferred += 1
            self.inferTimes.append(duration)
            self.inferredFrameIDs.append(frameID)
            if self.firstPrediction == nil { self.firstPrediction = ProcessInfo.processInfo.systemUptime - self.start }
            var frameResult: [String: Any] = ["frame_id": frameID,
                "source_timestamp_seconds": Double(frameID - 1) / self.options.fps,
                "decoded_at_elapsed_seconds": decodedAt - self.start,
                "prediction_ms": duration, "detections": detections.map { $0.json },
                "enqueue_to_draw_ms": NSNull(), "playback_timestamp_to_draw_ms": NSNull()]
            if self.inferred == 1 { self.firstDetections = detections.map { $0.json } }
            if !detections.isEmpty && self.firstDetection == nil { self.firstDetection = ProcessInfo.processInfo.systemUptime - self.start }
            if let canvas = self.canvas {
                canvas.image = image; canvas.detections = detections
                canvas.caption = "\(self.options.fixture ? "SYNTHETIC" : "CORE ML") · frame \(frameID) · \(detections.count) boxes · \(Int(duration)) ms · confidence \(self.options.confidence)"
                canvas.display()
                self.rendered += 1
                self.ages.append((ProcessInfo.processInfo.systemUptime - decodedAt) * 1000)
                self.playbackAges.append((ProcessInfo.processInfo.systemUptime - self.start - Double(frameID - 1) / self.options.fps) * 1000)
                frameResult["enqueue_to_draw_ms"] = self.ages.last!
                frameResult["playback_timestamp_to_draw_ms"] = self.playbackAges.last!
            }
            self.frameResults.append(frameResult)
        }
        if options.headless { record() } else { DispatchQueue.main.sync(execute: record) }
    }
    func finish() throws {
        if finished { return }
        finished = true; timer?.invalidate(); decoder.stop()
        let elapsed = ProcessInfo.processInfo.systemUptime - start
        let sorted = ages.sorted()
        let p95: Any = sorted.isEmpty ? NSNull() : sorted[Int(ceil(Double(sorted.count) * 0.95)) - 1]
        let result: [String: Any] = ["status": "complete", "prediction_mode": options.fixture ? "synthetic_fixture" : "coreml_cpu_and_neural_engine",
            "video": options.video, "model": options.model as Any? ?? NSNull(), "decoded_frames": decoded,
            "inferred_frames": inferred, "rendered_frames": rendered, "dropped_before_inference": dropped,
            "elapsed_seconds": elapsed, "inference_frames_per_second": Double(inferred) / elapsed,
            "start_to_first_prediction_seconds": firstPrediction as Any? ?? NSNull(), "start_to_first_detection_seconds": firstDetection as Any? ?? NSNull(), "frame_to_overlay_p95_ms": p95,
            "display_timing_verified": false, "appkit_draw_timing_verified": !options.headless && rendered > 0, "first_detections": firstDetections,
            "frame_results": frameResults, "inference_ms": inferTimes, "frame_to_overlay_ms": ages, "inferred_frame_ids": inferredFrameIDs,
            "playback_timestamp_to_draw_ms": playbackAges, "playback_timestamp_to_draw_p95_ms": playbackAges.isEmpty ? NSNull() : playbackAges.sorted()[Int(ceil(Double(playbackAges.count) * 0.95)) - 1],
            "timing_definition": "Host monotonic time from decoded frame becoming eligible for playback to synchronous AppKit draw completion; includes pending-slot wait, excludes decoder prefetch and physical display scanout.",
            "model_input_size": predictor.inputSize, "raw_anchor_count": predictor.anchorCount, "fixture_delay_ms": options.fixtureDelayMS, "source_seconds_limit": options.seconds, "decode_fps": options.fps, "confidence": options.confidence, "nms_iou": 0.7, "max_detections": 300]
        let data = try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: URL(fileURLWithPath: options.report), options: .withoutOverwriting)
        if let capture = options.capture, let canvas {
            if canvas.bounds.isEmpty { canvas.setFrameSize(NSSize(width: 960, height: 600)) }
            let width = Int(canvas.bounds.width), height = Int(canvas.bounds.height)
            let graphics = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                                     bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: bitmapInfo)!
            graphics.translateBy(x: 0, y: Double(height)); graphics.scaleBy(x: 1, y: -1)
            NSGraphicsContext.saveGraphicsState()
            NSGraphicsContext.current = NSGraphicsContext(cgContext: graphics, flipped: true)
            canvas.draw(canvas.bounds)
            NSGraphicsContext.restoreGraphicsState()
            let destination = CGImageDestinationCreateWithURL(URL(fileURLWithPath: capture) as CFURL, "public.png" as CFString, 1, nil)!
            CGImageDestinationAddImage(destination, graphics.makeImage()!, nil)
            guard CGImageDestinationFinalize(destination) else { throw DemoError.message("Could not save canvas PNG") }
        }
        print("Saved \(options.report)")
        if !options.headless { exit(0) }
    }
    func fail(_ error: Error) {
        fputs("\(error)\n", stderr); exit(1)
    }
    func windowWillClose(_ notification: Notification) {
        doneDecoding = true
        if pending != nil { dropped += 1; pending = nil }
        if !busy { do { try finish() } catch { fail(error) } }
    }
}

do { let options = try Options(); try Playback(options: options).run() }
catch { fputs("\(error)\n", stderr); exit(1) }
