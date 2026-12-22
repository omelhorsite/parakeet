import Accelerate
import Foundation

// RMS on a centred 2048-sample frame every 512 samples. Keep one scalar
// per hop, with zeros at each end. Equivalent to librosa's constant padding.
extension Audio {
  func vocalRegions() throws -> [Range<Int>] {
    let hop = 512
    let pad = 3200
    let maxSpeech = 480000 - hop - 2 * pad
    var energy: [Float] = [0, 0]
    for offset in stride(from: 0, to: size, by: hop * 800) {
      let buffer = try read(offset, min(hop * 800, size - offset))
      buffer.withUnsafeBufferPointer { p in
        for index in stride(from: 0, to: p.count, by: hop) {
          var x: Float = 0
          vDSP_svesq(p.baseAddress! + index, 1, &x, vDSP_Length(min(hop, p.count - index)))
          energy.append(x)
        }
      }
    }
    energy += [0, 0, 0]
    let levels = (0...size / hop).map { i in
      sqrtf((energy[i] + energy[i + 1] + energy[i + 2] + energy[i + 3]) / 2048)
    }
    guard let peak = levels.max(), peak > 0 else { return [] }
    var runs = [Range<Int>]()
    var start: Int?
    var quiet = 0
    var lastPause = 0
    var restart = 0
    for (i, level) in levels.enumerated() {
      let s = i * hop
      let active = level >= peak * 0.1
      if active && quiet > 0 {
        quiet = 0
        if restart < lastPause { restart = s }
      }
      if active && start == nil {
        start = s
        continue
      }
      if let from = start, s - from > maxSpeech {
        if lastPause > 0 {
          runs.append(from..<lastPause)
          start = restart < lastPause ? nil : restart
          lastPause = 0
          restart = 0
          quiet = 0
        } else {
          let mid = from / hop + (i - from / hop + 1) / 2
          var k = mid
          for j in mid...i where levels[j] <= levels[k] { k = j }
          runs.append(from..<(k * hop))
          start = k * hop
          lastPause = 0
          restart = 0
          quiet = 0
          continue
        }
      }
      if !active, let from = start {
        if quiet == 0 { quiet = s }
        if s - quiet > 1568 { lastPause = quiet }
        if s - quiet >= 16000 {
          if quiet > from { runs.append(from..<quiet) }
          start = nil
          lastPause = 0
          restart = 0
          quiet = 0
        }
      }
    }
    if let from = start, from < size { runs.append(from..<size) }
    var regions = [Range<Int>]()
    for (i, r) in runs.enumerated() {
      let left = i == 0 ? pad : min(pad, (r.lowerBound - runs[i - 1].upperBound) / 2)
      let right = i == runs.count - 1 ? pad : min(pad, (runs[i + 1].lowerBound - r.upperBound) / 2)
      let lo = max(0, r.lowerBound - left)
      let hi = min(size, r.upperBound + right)
      if let prev = regions.last, hi - prev.lowerBound <= 480000 {
        regions[regions.count - 1] = prev.lowerBound..<hi
      } else if hi > lo {
        regions.append(lo..<hi)
      }
    }
    if env["ASR_STATS"] != nil { logLine("vad=\(regions)") }
    return regions
  }
}
