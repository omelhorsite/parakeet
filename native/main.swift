import CoreML
import Foundation

struct Request: Decodable {
  let id: String
  let path: String
  var language: String?
  var vocals: Bool?
}
struct Problem: Encodable {
  let id: String
  let error: String
}

final class Languages {
  let detector: OpaquePointer
  init(_ dir: URL) throws {
    guard let d = open_detector(dir.path) else {
      throw Failure("Could not load lid.176.ftz")
    }
    detector = d
  }
  deinit { close_detector(detector) }
  func classify(_ text: String, _ hint: String) -> String {
    var confidence: Float = 0
    let code =
      identify(detector, text.lowercased(), &confidence).map { String(cString: $0) } ?? "und"
    let preferred = String(hint.prefix(while: { $0 != "-" && $0 != "_" }))
    if preferred != "auto", (2...3).contains(preferred.count),
      preferred.allSatisfy({ $0.isLetter }), confidence < 0.6
    {
      return preferred
    }
    return code
  }
}
private let minWordSeconds = 0.01

func stitch(_ raw: [[Word]], duration: Double) -> [Word] {
  // A word that straddles the cut can be claimed by both windows.
  // Reconcile only the two edge hypotheses of that specific overlap.
  var flat = [Word]()
  for group in raw {
    guard let left = flat.last, let right = group.first,
      abs(left.start - right.start) <= 0.24,
      left.word.lowercased() == right.word.lowercased()
    else {
      flat += group
      continue
    }
    if right.confidence > left.confidence {
      flat.removeLast()
      flat += group
    } else {
      flat += group.dropFirst()
    }
  }
  var words = [Word]()
  for (i, var w) in flat.enumerated() {
    // TDT allows multiple symbols at one frame. Reserve a small interval for
    // each word before clipping the last token to the decoded audio.
    let minLength = min(minWordSeconds, duration / Double(flat.count + 1))
    let limit = duration - Double(flat.count - i - 1) * minLength
    w.start = min(duration - Double(flat.count - i) * minLength, max(w.start, words.last?.end ?? 0))
    w.end = min(limit, max(w.end, w.start + minLength))
    words.append(w)
  }
  return words
}

func makeAnswer(_ recognizer: Languages, _ req: Request, _ duration: Double, _ raw: [[Word]])
  -> Answer
{

  var words = [Word]()
  var segments = [Segment]()
  var totals = [String: Double]()
  let hint = (req.language ?? "auto").lowercased()
  func emit(_ slice: ArraySlice<Word>) {
    guard let first = slice.first, let last = slice.last else { return }
    let text = slice.map(\.word).joined(separator: " ")
    let language = recognizer.classify(text, hint)
    totals[language, default: 0] += last.end - first.start
    segments.append(Segment(text: text, language: language, start: first.start, end: last.end))
  }
  var index = 0
  for (i, w) in stitch(raw, duration: duration).enumerated() {
    if let prev = words.last,
      prev.end + 0.8 < w.start || prev.word.last.map({ ".!?".contains($0) }) == true
        || i - index >= 45
    {
      emit(words[index...])
      index = i
    }
    words.append(w)
  }
  emit(words[index...])
  let main =
    totals.sorted { $0.value == $1.value ? $0.key < $1.key : $0.value > $1.value }.first?.key
    ?? "und"
  return Answer(
    id: req.id, text: segments.map(\.text).joined(separator: " "), language: main,
    duration: duration, words: words, segments: segments)
}

final class ResultBox: @unchecked Sendable {
  var words = [[Word]]()
  var decodeSeconds = 0.0
  var windows = 0
  var padding = 0
}

// Pro and Max chips have different profiles. Require the exact name.
private func isChip(_ chip: String) -> Bool {
  var name = [CChar](repeating: 0, count: 128)
  var size = name.count
  guard sysctlbyname("machdep.cpu.brand_string", &name, &size, nil, 0) == 0 else { return false }
  return name.withUnsafeBufferPointer { String(cString: $0.baseAddress!) == chip }
}

final class Engine {
  let languages: Languages
  let enc: Encoder
  let slots: [PredictionSlot]
  let primarySlots: [PredictionSlot]
  let pred: Predictor
  let queue = DispatchQueue(label: "tdt", qos: .userInitiated)
  let hasBlocks: Bool
  let aneSlots: [PredictionSlot]
  init(_ dir: URL) throws {
    languages = try Languages(dir)
    var blocks = [MLModel]()
    let root = dir.deletingLastPathComponent().appendingPathComponent("blocks4")
    if FileManager.default.fileExists(atPath: root.path) {
      let config = MLModelConfiguration()
      config.computeUnits = .cpuAndNeuralEngine
      do {
        // Compile sequentially. Core ML can spill several GiB during preparation.
        for first in stride(from: 0, to: 24, by: 4) {
          let disk = try FileManager.default.attributesOfFileSystem(forPath: root.path)
          guard let free = disk[.systemFreeSize] as? NSNumber, free.doubleValue >= 5 * 1_073_741_824
          else { throw Failure("Not enough free disk space to prepare the Neural Engine") }
          let url = root.appendingPathComponent("\(first).mlmodelc")
          let started = Date()
          blocks.append(try autoreleasepool { try MLModel(contentsOf: url, configuration: config) })
          // A slow load means Core ML compiled the block: give it time to
          // release its temporary files before the next one.
          if first < 20 && Date().timeIntervalSince(started) > 2 {
            Thread.sleep(forTimeInterval: 5)
          }
        }
      } catch {
        // Without the blocks the GPU encoder alone serves, slower but whole.
        FileHandle.standardError.write(
          Data("blocks4 unavailable, using the GPU encoder: \(error)\n".utf8))
        blocks = []
      }
    }
    hasBlocks = !blocks.isEmpty
    enc = try Encoder(dir)
    let gpu = enc.model
    // Keep device assignment deterministic. GPU and ANE round differently.
    slots = try (0..<(hasBlocks ? 6 : 4)).map { index in
      if let first = blocks.first, index.isMultiple(of: 3) {
        return PredictionSlot(try Encoder(sharing: first), tail: Array(blocks.dropFirst()))
      }
      return PredictionSlot(try Encoder(sharing: gpu))
    }
    aneSlots = isChip("Apple M4") ? slots.filter { $0.capacity == 4 } : []
    primarySlots =
      try blocks.isEmpty
      ? slots
      : (0..<4).map { _ in
        PredictionSlot(try Encoder(sharing: gpu))
      }
    if !blocks.isEmpty {
      let silence = Chunk(start: 0, samples: [Float](repeating: 0, count: rate))
      slots[0].submitGroup([(silence, .full)])
      try slots[0].drain(into: Batch(capacity: 1), start: 0, keep: 0..<rate)
      slots[0].wait()
    }
    pred = try Predictor(dir)
    let warm = Batch(capacity: 1)
    try warm.append(Chunk(start: 0, samples: [Float](repeating: 0, count: 16000)), encoder: enc)
    _ = pred.predict(warm)
  }
  func run(_ req: Request) throws -> Answer {
    let start = now()
    let audio = try Audio(req.path)
    let ranges = req.vocals == true ? try audio.vocalRegions() : [0..<audio.size]
    let result = ResultBox()
    let allowANE = !aneSlots.isEmpty && req.vocals != true
    try transcribe(req, audio, ranges, result, allowANE: allowANE)
    let answer = makeAnswer(languages, req, Double(audio.size) / Double(rate), result.words)
    if env["ASR_STATS"] != nil {
      logLine(
        "windows=\(result.windows) padding=\(result.padding) regions=\(ranges.count) elapsed=\(now()-start) decode=\(result.decodeSeconds)"
      )
    }
    return answer
  }

  private func transcribe(
    _ req: Request, _ audio: Audio, _ ranges: [Range<Int>], _ result: ResultBox, allowANE: Bool
  ) throws {
    var b = Batch(capacity: audio.size <= window && req.vocals != true ? 1 : batchSize)
    defer { queue.sync {} }
    func submit(_ batch: Batch) {
      queue.sync {}
      let run = DispatchWorkItem { [pred] in
        let t = now()
        result.words += pred.predict(batch)
        result.decodeSeconds += now() - t
      }
      queue.async(execute: run)
    }
    let preferred = (req.language ?? "auto").lowercased().prefix(while: { $0 != "-" && $0 != "_" })
    let long = audio.size > 6 * window
    let hybrid = hasBlocks && long && req.vocals != true && (preferred == "pt" || preferred == "fr")
    // Only switch routes that passed the M4 coverage and WER checks.
    let shortPT = allowANE && preferred == "pt" && !long && audio.size > window
    let dedicated = shortPT || (allowANE && long && (preferred == "fr" || preferred == "it"))
    let pool = dedicated ? aneSlots : (hybrid ? slots : primarySlots)
    var pending = [(slot: PredictionSlot, items: [(Chunk, Context)])]()
    var staging = [(Chunk, Context)]()
    var next = 0
    defer { for item in pending { item.slot.wait() } }
    func drain() throws {
      let item = pending.removeFirst()
      defer { item.slot.wait() }
      for (row, entry) in item.items.enumerated() {
        try item.slot.drain(into: b, start: entry.0.start, keep: entry.0.keep, row: row)
        if b.sizes.count == batchSize {
          submit(b)
          b = Batch()
        }
      }
    }
    func launch() throws {
      if pending.count == pool.count { try drain() }
      let slot = pool[next]
      result.padding += slot.capacity - staging.count
      slot.submitGroup(staging)
      pending.append((slot, staging))
      staging = []
      next = (next + 1) % pool.count
    }
    func append(_ chunk: Chunk, _ mode: Context) throws {
      staging.append((chunk, mode))
      result.windows += 1
      if staging.count == pool[next].capacity { try launch() }
    }
    func finishDecode() {
      if !b.sizes.isEmpty {
        submit(b)
        b = Batch(capacity: audio.size <= window ? 1 : batchSize)
      }
      queue.sync {}
    }
    func flush() throws {
      if !staging.isEmpty { try launch() }
      while !pending.isEmpty { try drain() }
      finishDecode()
    }
    let local = ["pt", "es", "fr"].contains(String(preferred))
    let automatic = preferred == "auto" || preferred.isEmpty
    let multi =
      req.vocals != true
      && (((local || preferred == "en") && audio.size > window)
        || (automatic && audio.size >= 2 * window))
    if multi {
      var cuts = [Range<Int>]()
      let preferLastPause = hybrid && preferred == "pt" && isChip("Apple M6")
      try audio.chunks(0..<audio.size, preferLastPause: preferLastPause) { chunk in
        cuts.append(chunk.keep)
        try append(chunk, preferred == "en" ? .full : .local)
      }
      let duration = Double(audio.size) / Double(rate)
      let merged: [Word]
      // For very short requests a second pass often costs as much as the
      // first. Use the same gap and language checks after the primary view.
      // Fusion decisions depend on the audio grid, never on the TDT batch size.
      if cuts.count <= 3 {
        try flush()
        merged = stitch(result.words, duration: duration)
      } else {
        // The adaptive grid only rereads intervals that are already decoded.
        let adaptive = cuts.count >= 12
        var primary = [Word]()
        // The first PT grid uses .local and the second uses .narrow.
        var previewEnd = 0
        if adaptive {
          if preferLastPause && cuts.count > batchSize {
            // Close the physical batch without waiting for the encoder tail.
            // Earlier results become available to the second grid.
            if !staging.isEmpty { try launch() }
            let prefix = queue.sync { result.words }
            let remaining = cuts.count - prefix.count
            let maxWords = prefix.reduce(0) { $0 + $1.count } + remaining * maxPiecesPerWindow
            // stitch may replace the last word and reserves up to 10 ms per
            // word at the end. Only use the part neither adjustment can touch.
            let safe = min(
              (prefix.last?.last?.start ?? 0) - 1, duration - Double(maxWords + 1) * minWordSeconds)
            if safe > 0 {
              primary = stitch(prefix, duration: duration)
              previewEnd = Int(safe * Double(rate))
            }
          }
          if previewEnd == 0 {
            try flush()
            primary = stitch(result.words, duration: duration)
          }
        }
        func finishPrimary() throws {
          guard previewEnd > 0 else { return }
          while pending.first?.items.first?.1 == .local { try drain() }
          finishDecode()
          primary = stitch(result.words, duration: duration)
          previewEnd = 0
        }
        var pass = [[Word]]()
        var reread = [Int]()
        var cursor = 0
        try audio.chunks(0..<audio.size, alternate: true) { chunk in
          // Before draining the first prediction of the second grid,
          // close the first grid's TDT batch with its usual rows.
          if previewEnd > 0
            && (chunk.keep.upperBound > previewEnd || pending.first?.items.first?.1 != .local)
          {
            try finishPrimary()
          }
          let first = cursor
          while cursor < primary.count
            && Int((primary[cursor].start + primary[cursor].end) * 8000) < chunk.keep.upperBound
          { cursor += 1 }
          let current = primary[first..<cursor]
          if adaptive
            && trusted(
              current, in: chunk.keep, checkLanguage: local, threshold: 0.965)
          {
            pass.append(Array(current))
          } else {
            reread.append(pass.count)
            pass.append([])
            try append(chunk, preferred == "es" ? .middle : .narrow)
          }
        }
        try finishPrimary()
        try flush()
        if !adaptive {
          primary = stitch(Array(result.words.prefix(cuts.count)), duration: duration)
        }
        for (k, words) in zip(reread, result.words.dropFirst(cuts.count)) { pass[k] = words }
        let secondary = stitch(pass, duration: duration)
        merged = combine(primary, secondary, preferLocal: local)
      }
      let flagged = suspectWindows(
        merged, cuts: cuts, duration: Double(audio.size) / Double(rate), preferLocal: local,
        gapLimit: 2.4)
      // A gap or unexpected language can originate on either grid. Rebuild
      // both on the original device before attempting short-clip repairs.
      result.words = []
      if shortPT && !flagged.isEmpty {
        return try transcribe(req, audio, ranges, result, allowANE: false)
      }
      if !flagged.isEmpty {
        // Recreate only the small amount of overlapped PCM needed for repair.
        for k in flagged.sorted() {
          let cut = cuts[k]
          let start = max(0, cut.lowerBound - 12800)
          let end = min(audio.size, cut.upperBound + 12800)
          let pcm = try audio.read(start, end - start)
          try append(Chunk(start: start, keep: cut, samples: pcm), .recovery)
        }
        try flush()
        var groups = [[Word]](repeating: [], count: cuts.count)
        var k = 0
        for word in merged {
          let middle = Int((word.start + word.end) * 8000)
          while k + 1 < cuts.count && cuts[k].upperBound <= middle { k += 1 }
          groups[k].append(word)
        }
        for (index, recovered) in zip(flagged.sorted(), result.words) {
          groups[index] = combine(groups[index], recovered, preferLocal: local, filling: true)
        }
        result.words = groups
      } else {
        result.words = [merged]
      }
      if local {
        var current = stitch(result.words, duration: duration)
        let check = isolated(current)
        if !check.isEmpty {
          result.words = []
          for i in check {
            let at = max(
              0, min(audio.size - 4 * rate, Int(current[i].start * Double(rate)) - 2 * rate))
            try append(Chunk(start: at, samples: try audio.read(at, 4 * rate)), .full)
          }
          try flush()
          for (i, retry) in zip(check, result.words) {
            checkParticle(&current, at: i, against: retry)
          }
          result.words = [current]
        }
      }
    } else {
      for r in ranges {
        try audio.chunks(r) { chunk in try append(chunk, .full) }
      }
      try flush()
    }
    // A short, uncertain speech window has no overlap to provide a
    // second estimate. Try another frame phase, or extra trailing context
    // if the whole phrase is uncertain. Reject shorter, lossy rewrites.
    if req.vocals != true, audio.size <= 10 * rate, let first = result.words.first {
      func score(_ words: [Word]) -> Float {
        words.isEmpty ? 0 : words.reduce(Float(0)) { $0 + $1.confidence } / Float(words.count)
      }
      let weak = score(first) < 0.8
      let pair = zip(first, first.dropFirst()).contains {
        ($0.confidence + $1.confidence) * 0.5 < 0.8
      }
      if weak || pair {
        let retry = Batch(capacity: 1)
        let shift = weak ? 0 : 640
        let samples = try audio.read(0, audio.size)
        let chunk = Chunk(start: -shift, samples: Array(repeating: 0, count: shift) + samples)
        try retry.append(chunk, encoder: enc, padding: weak ? 6400 : 1280)
        result.windows += 1
        if let alternative = pred.predict(retry).first, alternative.count * 5 >= first.count * 4,
          score(alternative) > score(first) + 0.01
        {
          result.words = [alternative]
        }
      }
    }
  }
}
func writeJSON<T: Encodable>(_ result: T) throws {
  var data = try JSONEncoder().encode(result)
  data.append(10)
  try FileHandle.standardOutput.write(contentsOf: data)
}
func serve(_ engine: Engine, _ line: String) throws {
  var id = ""
  do {
    let data = Data(line.utf8)
    id = (try? JSONSerialization.jsonObject(with: data) as? [String: Any])?["id"] as? String ?? ""
    let req = try JSONDecoder().decode(Request.self, from: data)
    guard req.path.hasPrefix("/") else { throw Failure("The path must be absolute.") }
    try writeJSON(engine.run(req))
  } catch { try writeJSON(Problem(id: id, error: error.localizedDescription)) }
}

let start = now()
do {
  let args = Array(CommandLine.arguments.dropFirst())
  guard args.count == 1 || args.count == 2 && args[0] == "--vocals" else {
    throw Failure("Usage: parakeet [--vocals] file.wav | parakeet --serve")
  }
  let executable = Bundle.main.executableURL ?? URL(fileURLWithPath: CommandLine.arguments[0])
  let dir = executable.resolvingSymlinksInPath().deletingLastPathComponent().appendingPathComponent(
    "models")
  let engine = try Engine(dir)
  logLine("ready \(now()-start)")
  if args == ["--serve"] {
    while let line = readLine() { try autoreleasepool { try serve(engine, line) } }
  } else {
    var answer = try engine.run(Request(id: "", path: args.last!, vocals: args.count == 2))
    answer.id = nil
    try writeJSON(answer)
  }
} catch {
  logLine(error.localizedDescription)
  exit(1)
}
