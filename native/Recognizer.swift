import AVFoundation
import Accelerate
import CoreML
import CryptoKit
import Foundation
import NaturalLanguage

func now() -> Double { ProcessInfo.processInfo.systemUptime }
func logLine(_ s: String) { FileHandle.standardError.write(Data((s + "\n").utf8)) }

struct Failure: LocalizedError {
  let message: String
  init(_ message: String) { self.message = message }
  var errorDescription: String? { message }
}

let env = ProcessInfo.processInfo.environment
let rate = 16000
let window = 240000
let frames = 188
let maxPiecesPerWindow = frames * 10
let width = 1024
let strideSize = 188 * 1024
let batchSize = 32

struct Word: Codable {
  var word: String
  var start, end: Double
  var confidence: Float
}
struct Segment: Codable {
  let text, language: String
  let start, end: Double
}
struct Answer: Encodable {
  var id: String?
  let text, language: String
  let duration: Double
  let words: [Word]
  let segments: [Segment]
}

struct Chunk {
  let start: Int
  var keep: Range<Int> = Int.min..<Int.max
  let samples: [Float]
}

// These indices are encoded in mel_length by the graph in patch-model.swift.
enum Context: Int {
  case full = 0
  case local, recovery, middle, narrow
}
final class Encoder {
  let model: MLModel
  let mel, length: MLMultiArray
  let inputs: MLDictionaryFeatureProvider
  convenience init(_ dir: URL) throws {
    let c = MLModelConfiguration()
    c.computeUnits = .cpuAndGPU
    let folder = dir.appendingPathComponent("Encoder_v2.mlmodelc")
    let graph = try Data(contentsOf: folder.appendingPathComponent("model.mil"))
    let digest = SHA256.hash(data: graph).map { String(format: "%02x", $0) }.joined()
    guard digest == "12ec6a39eddadfaffaf481ff4765329ccc0bd0876dc64db5883fe4e9c6fa3e23" else {
      throw Failure("Incompatible encoder. Install the model.mil that matches this executable.")
    }
    try self.init(sharing: MLModel(contentsOf: folder, configuration: c))
  }
  init(sharing model: MLModel) throws {
    self.model = model
    mel = try MLMultiArray(shape: [1, 128, 1501], dataType: .float32)
    length = try MLMultiArray(shape: [1], dataType: .int32)
    inputs = try MLDictionaryFeatureProvider(dictionary: ["mel": mel, "mel_length": length])
  }
  func prepare(_ pcm: [Float], padding tailPad: Int, context: Context) {
    let padded = pcm + Array(repeating: Float(0), count: min(tailPad, window - pcm.count))
    let count = padded.count / 160 + 1
    mel_features(
      padded, Int32(padded.count), mel.dataPointer.assumingMemoryBound(to: Float.self),
      context == .middle || context == .narrow ? 1 : 0)
    length[0] = NSNumber(value: count + 2048 * context.rawValue)
  }

  func copyOutput(
    _ result: MLFeatureProvider, into out: UnsafeMutablePointer<Float>, row: Int = 0, count: Int = 1
  ) throws
    -> Int32
  {
    guard let f = result.featureValue(for: "encoder")?.multiArrayValue,
      let lengths = result.featureValue(for: "encoder_length")?.multiArrayValue,
      lengths.count == count
    else { throw Failure("Invalid encoder lengths") }
    let n = lengths[row].int32Value
    guard
      n > 0, n <= Int32(frames), f.shape == [NSNumber(value: count), 1024, 188],
      f.dataType == .float32
    else { throw Failure("Invalid encoder output") }
    let s = f.strides[1].intValue
    let t = f.strides[2].intValue
    let ptr = f.dataPointer.assumingMemoryBound(to: Float.self) + row * f.strides[0].intValue
    if s == frames && t == 1 {
      vDSP_mtrans(ptr, 1, out, 1, vDSP_Length(frames), vDSP_Length(width))
    } else {
      for j in 0..<width {
        for k in 0..<frames { out[k * width + j] = ptr[j * s + k * t] }
      }
    }
    return n
  }

  func encode(
    _ pcm: [Float], padding tailPad: Int, context: Context, into out: UnsafeMutablePointer<Float>
  ) throws -> Int32 {
    try autoreleasepool {
      prepare(pcm, padding: tailPad, context: context)
      return try copyOutput(model.prediction(from: inputs), into: out)
    }
  }
}

// Each slot has private input tensors and a single outstanding prediction.
// Drain in submission order so the decoder always sees the original grid.
final class PredictionSlot {
  private let encoder: Encoder
  private let ready = DispatchGroup()
  private var result: Result<MLFeatureProvider, Error>?
  private let tail: [MLModel]

  init(_ encoder: Encoder, tail: [MLModel] = []) {
    self.encoder = encoder
    self.tail = tail
  }

  var capacity: Int { tail.isEmpty ? 1 : 4 }

  // The graph has a static batch dimension. Repeat the last input for
  // padding, then drain only the original rows in audio order.
  func submitGroup(_ items: [(Chunk, Context)]) {
    if capacity == 1 {
      submit(items[0].0, context: items[0].1)
      return
    }
    ready.enter()
    DispatchQueue.global(qos: .userInitiated).async { [self] in
      defer { ready.leave() }
      result = Result {
        try autoreleasepool {
          let mel = try MLMultiArray(shape: [4, 128, 1501], dataType: .float32)
          let lengths = try MLMultiArray(shape: [4], dataType: .int32)
          for row in 0..<4 {
            let (chunk, context) = items[min(row, items.count - 1)]
            encoder.prepare(chunk.samples, padding: 1280, context: context)
            lengths[row] = encoder.length[0]
            let bytes = encoder.mel.count * MemoryLayout<Float>.stride
            memcpy(mel.dataPointer.advanced(by: row * bytes), encoder.mel.dataPointer, bytes)
          }
          var output = try encoder.model.prediction(
            from: MLDictionaryFeatureProvider(dictionary: ["mel": mel, "mel_length": lengths]))
          for block in tail {
            guard let state = output.featureValue(for: "encoder")?.multiArrayValue,
              state.dataType == .float16, state.shape == [4, 1024, 188]
            else { throw Failure("Invalid intermediate activations") }
            output = try block.prediction(
              from: MLDictionaryFeatureProvider(dictionary: ["mel": state, "mel_length": lengths]))
          }
          return output
        }
      }
    }
  }

  private func submit(_ chunk: Chunk, context: Context) {
    ready.enter()
    Task {
      defer { ready.leave() }
      encoder.prepare(chunk.samples, padding: 1280, context: context)
      do {
        var output = try await encoder.model.prediction(from: encoder.inputs)
        for block in tail {
          guard let state = output.featureValue(for: "encoder")?.multiArrayValue,
            state.dataType == .float16, state.shape == [1, 1024, 188]
          else { throw Failure("Invalid intermediate activations") }
          let input = try MLDictionaryFeatureProvider(dictionary: [
            "mel": state, "mel_length": encoder.length,
          ])
          output = try await block.prediction(from: input)
        }
        result = .success(output)
      } catch {
        result = .failure(error)
      }
    }
  }

  func wait() {
    ready.wait()
    result = nil
  }

  func drain(into batch: Batch, start: Int, keep: Range<Int>, row: Int = 0) throws {
    ready.wait()

    guard let result else { throw Failure("Missing prediction") }
    let index = batch.sizes.count * strideSize
    let size = try batch.features.withUnsafeMutableBufferPointer {
      try encoder.copyOutput(result.get(), into: $0.baseAddress! + index, row: row, count: capacity)
    }
    batch.offsets.append(start)
    batch.keeps.append(keep)
    batch.sizes.append(size)
  }
}

final class Batch {
  var features: [Float]
  init(capacity: Int = batchSize) {
    features = Array(repeating: 0, count: strideSize * capacity)
  }
  var offsets = [Int](), sizes = [Int32](), keeps = [Range<Int>]()
  func append(_ chunk: Chunk, encoder: Encoder, padding: Int = 1280, context: Context = .full)
    throws
  {
    let index = sizes.count
    precondition((index + 1) * strideSize <= features.count)
    let n = try features.withUnsafeMutableBufferPointer {
      try encoder.encode(
        chunk.samples, padding: padding, context: context,
        into: $0.baseAddress! + index * strideSize)
    }
    offsets.append(chunk.start)
    keeps.append(chunk.keep)
    sizes.append(n)
  }
}

final class Predictor {
  let decoder: OpaquePointer
  let vocab: [String]
  init(_ dir: URL) throws {
    let data = try Data(contentsOf: dir.appendingPathComponent("parakeet_v3_vocab.json"))
    let table = try JSONDecoder().decode([String: String].self, from: data)
    guard table.count == 8192, (0..<8192).allSatisfy({ table[String($0)] != nil }) else {
      throw Failure("Invalid vocabulary")
    }
    vocab = (0..<8192).map { table[String($0)] ?? "" }
    guard let decoder = create_decoder(dir.path) else {
      throw Failure("Invalid TDT weights")
    }
    self.decoder = decoder
  }
  deinit { release_decoder(decoder) }
  func predict(_ b: Batch) -> [[Word]] {
    let n = b.sizes.count
    let capacity = maxPiecesPerWindow
    var tokens = [Piece](repeating: Piece(), count: n * capacity)
    var counts = [Int32](repeating: 0, count: n)
    decode(decoder, Int32(n), b.features, b.sizes, &tokens, &counts)
    return (0..<n).map { i in
      var words = [Word]()
      var sum: Float = 0
      var nt: Float = 0
      let offset = Double(b.offsets[i]) / 16000
      // IDs 234 through 243 are digits inside the special-token range.
      for p in tokens[(i * capacity)..<(i * capacity + Int(counts[i]))]
      where (234...243).contains(p.id) || p.id >= 274 {
        let piece = vocab[Int(p.id)]
        if words.isEmpty || piece.hasPrefix(" ") {
          sum = 0
          nt = 0
          words.append(
            Word(word: "", start: offset + Double(p.frame) * 0.08, end: 0, confidence: 0))
        }
        let k = words.count - 1
        sum += p.confidence
        nt += 1
        words[k].word += piece.trimmingCharacters(in: .whitespacesAndNewlines)
        words[k].end = offset + Double(p.frame + p.duration) * 0.08
        words[k].confidence = sum / nt
      }
      return words.filter {
        !$0.word.isEmpty && b.keeps[i].contains(Int(($0.start + $0.end) * 8000))
      }
    }
  }
}
