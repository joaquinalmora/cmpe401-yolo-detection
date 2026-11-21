// Native two-pane compositor. Input and output are BGRA video pipes; diagnostics go to JSON.
import AppKit
import CoreText

struct Box: Codable {
    let class_id: Int
    let confidence: Double
    let box: [Double]
    var rect: CGRect { CGRect(x: box[0], y: box[1], width: box[2]-box[0], height: box[3]-box[1]) }
    func replacing(_ r: CGRect) -> Box {
        Box(class_id: class_id, confidence: confidence, box: [r.minX,r.minY,r.maxX,r.maxY])
    }
}
struct Row: Decodable {
    let frame_id: Int
    let source_timestamp_seconds, playback_timestamp_to_draw_ms: Double
    let detections: [Box]
}
struct Trace: Decodable { let frame_results: [Row] }
struct Entry { let id: Int; let pts, ready: Double; let boxes: [Box] }
struct Tick: Encodable {
    let pts: Double
    let source_id: Int?
    let held, projected: [Box]
}
struct Spec: Decodable { let width, height: Int; let pts: [Double]; let delay: Double }
enum Failure: Error { case endOfVideo, invalidImage }

func clip(_ b: Box, to bounds: CGRect) -> Box? {
    let r = b.rect.intersection(bounds)
    return r.isNull || r.isEmpty ? nil : b.replacing(r)
}
func iou(_ first: CGRect, _ second: CGRect) -> Double {
    let common = first.intersection(second)
    let area = common.isNull ? 0 : common.width * common.height
    return area / (first.width*first.height + second.width*second.height - area)
}
struct Replay {
    let events: [Entry]
    let bounds: CGRect
    var cursor = 0
    var latest: Entry?
    var velocities: [Int: CGVector] = [:]
    init(_ trace: Trace, _ spec: Spec) {
        let bounds = CGRect(x: 0, y: 0, width: spec.width, height: spec.height)
        self.bounds = bounds
        events = trace.frame_results.map { row in
            Entry(id: row.frame_id, pts: row.source_timestamp_seconds,
                  ready: row.source_timestamp_seconds + row.playback_timestamp_to_draw_ms/1000 + spec.delay/1000,
                  boxes: row.detections.filter { [3,4].contains($0.class_id) }.compactMap { clip($0, to: bounds) })
        }.sorted { ($0.ready,$0.pts) < ($1.ready,$1.pts) }
    }
    func velocity(_ current: Entry, using history: ArraySlice<Entry>) -> [Int:CGVector] {
        let eligible = history.filter { (0.25...0.75).contains(current.pts - $0.pts) }
        guard let past = eligible.min(by: {
            (abs(current.pts - $0.pts - 0.5), -$0.pts) < (abs(current.pts - $1.pts - 0.5), -$1.pts)
        }) else { return [:] }
        var used = Set<Int>(), result: [Int:CGVector] = [:]
        let order = current.boxes.indices.sorted {
            (-current.boxes[$0].confidence,$0) < (-current.boxes[$1].confidence,$1)
        }
        for i in order {
            let rect = current.boxes[i].rect
            var best: Int?, overlap = 0.0
            for j in past.boxes.indices where !used.contains(j) {
                let score = iou(rect,past.boxes[j].rect)
                if score > overlap { overlap = score; best = j }
            }
            if let j = best, overlap >= 0.1 {
                used.insert(j)
                let old = past.boxes[j].rect, dt = current.pts - past.pts
                result[i] = CGVector(dx: (rect.midX-old.midX)/dt, dy: (rect.midY-old.midY)/dt)
            }
        }
        return result
    }
    mutating func tick(_ pts: Double) -> Tick {
        while cursor < events.count, events[cursor].ready <= pts {
            let next = events[cursor]
            if latest == nil || next.pts > latest!.pts {
                velocities = velocity(next, using: events[..<cursor])
                latest = next
            }
            cursor += 1
        }
        guard let result = latest else { return Tick(pts: pts, source_id: nil, held: [], projected: []) }
        let age = min(pts-result.pts, 1.25)
        let projected = result.boxes.enumerated().compactMap { i, box -> Box? in
            guard let v = velocities[i] else { return box }
            return clip(box.replacing(box.rect.offsetBy(dx: v.dx*age, dy: v.dy*age)), to: bounds)
        }
        return Tick(pts: pts, source_id: result.id, held: result.boxes, projected: projected)
    }
}

let pixelFormat = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
let colorSpace = CGColorSpaceCreateDeviceRGB()
let heldColor = CGColor(red: 1, green: 0.68, blue: 0.1, alpha: 1)
let motionColor = CGColor(red: 0.1, green: 0.91, blue: 0.92, alpha: 1)

func label(_ text: String, _ x: CGFloat, _ y: CGFloat, _ size: CGFloat, _ color: CGColor, _ c: CGContext) {
    let font = CTFontCreateWithName("HelveticaNeue-Medium" as CFString, size, nil)
    let attributes: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: color]
    let line = CTLineCreateWithAttributedString(NSAttributedString(string: text, attributes: attributes))
    c.textPosition = CGPoint(x: x, y: y)
    CTLineDraw(line, c)
}
func paint(_ input: Data, _ tick: Tick, _ spec: Spec, _ c: CGContext, _ sourcePTS: Double?) throws {
    guard let provider = CGDataProvider(data: input as CFData),
          let image = CGImage(width: spec.width, height: spec.height, bitsPerComponent: 8, bitsPerPixel: 32,
                              bytesPerRow: spec.width*4, space: colorSpace,
                              bitmapInfo: CGBitmapInfo(rawValue: pixelFormat), provider: provider, decode: nil,
                              shouldInterpolate: true, intent: .defaultIntent) else { throw Failure.invalidImage }
    c.setFillColor(CGColor(gray: 0.075, alpha: 1)); c.fill(CGRect(x: 0,y: 0,width: 1280,height: 420))
    let scale = min(640 / Double(spec.width), 360 / Double(spec.height))
    let width = Double(spec.width)*scale, height = Double(spec.height)*scale
    let timing = sourcePTS.map { String(format: "Source %.3f s    Age %.0f ms", $0,(tick.pts-$0)*1000) } ?? "Waiting for first result"
    for side in 0...1 {
        let left = CGFloat(side*640), x0 = left+(640-width)/2, y0 = (360-height)/2
        let color = side == 0 ? heldColor : motionColor
        c.draw(image, in: CGRect(x:x0, y:y0, width:width, height:height))
        c.setStrokeColor(color); c.setLineWidth(2)
        for b in side == 0 ? tick.held : tick.projected {
            let r = b.rect
            c.stroke(CGRect(x:x0+r.minX*scale, y:y0+height-r.maxY*scale, width:r.width*scale, height:r.height*scale))
        }
        label(side == 0 ? "Held detection" : "Motion projection", left+16, 393, 20, color, c)
        label(String(format: "Video %.3f s    %@    Added delay %.0f ms", tick.pts,timing,spec.delay),
              left+16, 370, 13, CGColor(gray:0.91,alpha:1), c)
    }
}

func readFrame(_ size: Int) throws -> Data {
    var data = Data()
    while data.count < size {
        guard let part = try FileHandle.standardInput.read(upToCount: size-data.count), !part.isEmpty
        else { throw Failure.endOfVideo }
        data.append(part)
    }
    return data
}
func run() throws {
    let arguments = CommandLine.arguments
    let decoder = JSONDecoder()
    let spec = try decoder.decode(Spec.self, from: Data(contentsOf: URL(fileURLWithPath: arguments[2])))
    let trace = try decoder.decode(Trace.self, from: Data(contentsOf: URL(fileURLWithPath: arguments[1])))
    let preview = arguments.contains("--preview")
    var window: NSWindow?, view: NSImageView?
    if preview {
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        let windowRect = NSRect(x:0,y:0,width:1152,height:378)
        let w = NSWindow(contentRect:windowRect,styleMask:[.titled,.closable,.resizable],backing:.buffered,defer:false)
        w.title = "Recorded native detections · Held and projected"
        let v = NSImageView(frame:windowRect); v.imageScaling = .scaleProportionallyUpOrDown
        w.contentView = v; w.center(); w.makeKeyAndOrderFront(nil); app.activate(ignoringOtherApps:true)
        window = w; view = v
    }
    var replay = Replay(trace,spec), ticks: [Tick] = []
    guard let canvas = CGContext(data: nil,width:1280,height:420,bitsPerComponent:8,bytesPerRow:1280*4,
                                  space:colorSpace,bitmapInfo:pixelFormat) else { throw Failure.invalidImage }
    var start: TimeInterval?
    for pts in spec.pts {
        let input = try readFrame(spec.width*spec.height*4)
        let tick = replay.tick(pts)
        try paint(input,tick,spec,canvas,replay.latest?.pts)
        ticks.append(tick)
        if preview, let w = window, let v = view {
            if start == nil { start = ProcessInfo.processInfo.systemUptime }
            let until = start! + pts
            while ProcessInfo.processInfo.systemUptime < until {
                let remaining = until - ProcessInfo.processInfo.systemUptime
                if let event = NSApp.nextEvent(matching:.any,until:Date(timeIntervalSinceNow: min(remaining,0.01)),
                                               inMode:.default,dequeue:true) { NSApp.sendEvent(event) }
            }
            if !w.isVisible { break }
            if let image = canvas.makeImage() {
                v.image = NSImage(cgImage:image,size:NSSize(width:1280,height:420)); v.display()
            }
        } else {
            try FileHandle.standardOutput.write(contentsOf: Data(bytes:canvas.data!, count:1280*420*4))
        }
    }
    let receipt = try JSONEncoder().encode(ticks)
    try receipt.write(to:URL(fileURLWithPath:arguments[3]),options:.atomic)
}
do { try run() } catch {
    FileHandle.standardError.write(Data("Native replay failed: \(error)\n".utf8)); exit(1)
}
