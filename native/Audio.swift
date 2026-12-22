import AVFoundation
import Accelerate
import Foundation

// Only PCM is accepted here. No shell, external command or network input.
final class Audio {
  let source: AVAudioFile
  let size: Int
  var position = 0
  init(_ path: String) throws {
    guard
      (try FileManager.default.attributesOfItem(atPath: path)[.type] as? FileAttributeType)
        == .typeRegular
    else {
      throw Failure("A local file is required.")
    }
    source = try AVAudioFile(forReading: URL(fileURLWithPath: path))
    guard source.fileFormat.sampleRate == 16000, source.fileFormat.channelCount == 1,
      source.fileFormat.streamDescription.pointee.mFormatID == kAudioFormatLinearPCM,
      source.length >= 160
    else { throw Failure("Use 16 kHz mono PCM WAV, at least 10 ms long.") }
    size = Int(source.length)
  }
  func read(_ start: Int, _ count: Int) throws -> [Float] {
    try autoreleasepool {
      guard count > 0, count <= 480000, start >= 0, start + count <= size,
        let b = AVAudioPCMBuffer(
          pcmFormat: source.processingFormat, frameCapacity: AVAudioFrameCount(count))
      else { throw Failure("Invalid read range.") }
      if position != start { source.framePosition = AVAudioFramePosition(start) }
      try source.read(into: b)
      guard Int(b.frameLength) == count, let p = b.floatChannelData?[0] else {
        throw Failure("Truncated audio.")
      }
      position = start + count
      let samples = Array(UnsafeBufferPointer(start: p, count: count))
      guard samples.allSatisfy({ $0.isFinite && abs($0) <= 256 }) else {
        throw Failure("Invalid audio sample.")
      }
      return samples
    }
  }
  // Place a cut in a low-energy interval and avoid a tiny final window.
  func chunks(
    _ region: Range<Int>, alternate: Bool = false, preferLastPause: Bool = false,
    visit: (Chunk) throws -> Void
  ) throws {
    let margin = alternate ? 7360 : 12800
    var offset = region.lowerBound
    var keepFrom = region.lowerBound
    while offset < region.upperBound {
      let remaining = region.upperBound - offset
      let n = min(window, remaining)
      var pcm = try read(offset, n)
      var cut = n
      if n < remaining {
        let hi = min(n - max(800, margin), max(remaining / 2 + 16000, remaining - 80000))
        let lo = max(hi - (alternate ? 51520 : 32000), 64000)
        var best = Float.infinity
        for i in stride(from: lo, through: hi, by: 160) {
          var energy: Float = 0
          pcm.withUnsafeBufferPointer { vDSP_svesq($0.baseAddress! + i - 800, 1, &energy, 1600) }
          // Over 1,600 samples, a sum of squares of 0.016 equals −50 dBFS
          // RMS. Without a pause, keep the original energy minimum.
          if energy <= best || (preferLastPause && energy <= 0.016) {
            best = energy
            cut = i
          }
        }
        pcm.removeLast(n - min(n, cut + margin))
      }
      let until = n == remaining ? region.upperBound + 1280 : offset + cut
      if pcm.count >= 160 { try visit(Chunk(start: offset, keep: keepFrom..<until, samples: pcm)) }
      if n == remaining { break }
      keepFrom = until
      offset = max(offset + 1, until - margin)
    }
  }
}
