import Foundation

// An English word is evidence against an alternative in another language,
// applied only to disagreements. A quote present in both views survives.
private let functionWords = Set(
  """
  the this that they you when because which to she and who will would from his of my has was in been
  but than with what not have were be for are should here we he is can all there its our it your does
  make how did more have very just some first going then about also out their like other last over know
  could good want too work these now really only next think well
  """.split(whereSeparator: { $0.isWhitespace }).map(String.init))

private func key(_ w: Word) -> String {
  w.word.lowercased().filter { $0.isLetter || $0.isNumber }
}

// Keep contiguous alternatives between time-aligned word anchors. One side
// can be completely empty in a speech interval. A sum of confidence margins
// rewards coverage without favouring a long series of uncertain emissions.
func combine(_ a: [Word], _ b: [Word], preferLocal: Bool, filling: Bool = false) -> [Word] {
  if a.isEmpty { return b }
  if b.isEmpty { return a }
  let x = a.map(key)
  let y = b.map(key)
  let bias = filling ? 0.045 : 0.015
  var output = [Word]()
  output.reserveCapacity(max(a.count, b.count))
  func score(_ words: [Word], _ keys: [String], _ range: Range<Int>, _ prior: Double) -> Double {
    var total = 0.0
    for i in range {
      let penalty = preferLocal && functionWords.contains(keys[i]) ? 0.5 : 0
      total +=
        (Double(words[i].confidence) - 0.75 + prior) * sqrt(Double(max(1, keys[i].count))) - penalty
    }
    return total
  }
  var ax = 0
  var by = 0
  var j = 0
  func emit(_ endA: Int, _ endB: Int) {
    if ax == endA && by == endB { return }
    let left = ax..<endA
    let right = by..<endB
    let s = score(a, x, left, bias)
    let t = score(b, y, right, 0)
    if t > s && !(filling && right.isEmpty) {
      output.append(contentsOf: b[right])
    } else {
      output.append(contentsOf: a[left])
    }
  }
  for i in a.indices {
    while j < b.count && b[j].start < a[i].start - 0.5 { j += 1 }
    var k = j
    var best: Int?
    var distance = Double.infinity
    while k < b.count && b[k].start <= a[i].start + 0.5 {
      let d = abs(b[k].start - a[i].start)
      if d < distance && x[i] == y[k] && !x[i].isEmpty {
        best = k
        distance = d
      }
      k += 1
    }
    if let match = best {
      emit(i, match)
      output.append(Double(a[i].confidence) + bias >= Double(b[match].confidence) ? a[i] : b[match])
      ax = i + 1
      by = match + 1
      j = by
    }
  }
  emit(a.count, b.count)
  return output
}

// Mark only the windows touching a long gap or a possible language switch.
// A third view has a wider set of layers with local attention. Only gaps
// *inside* the recording count, including at the first and last sample.
func suspectWindows(
  _ words: [Word], cuts: [Range<Int>], duration: Double, preferLocal: Bool, gapLimit: Double = 2.4
)
  -> Set<Int>
{
  var selected = Set<Int>()
  var cursor = 0
  var last = 0.0
  for i in 0...words.count {
    let time = i < words.count ? words[i].start : duration
    let gap = time - last >= gapLimit
    let foreign = preferLocal && i < words.count && functionWords.contains(key(words[i]))
    if gap || foreign {
      let lo = Int((gap ? last : time) * Double(rate))
      let hi = Int(time * Double(rate))
      while cursor < cuts.count && cuts[cursor].upperBound <= lo { cursor += 1 }
      var k = cursor
      while k < cuts.count && cuts[k].lowerBound <= hi {
        selected.insert(k)
        k += 1
      }
    }
    if i < words.count { last = max(last, words[i].end) }
  }
  return selected
}

// The extra view contributes little on dense, certain speech. Inspect coverage
// on the *second* grid, using the original word midpoints at its boundaries.
func trusted(
  _ words: ArraySlice<Word>, in cut: Range<Int>, checkLanguage: Bool, threshold: Double = 0.965
) -> Bool {
  let lo = Double(cut.lowerBound) / Double(rate)
  let hi = Double(cut.upperBound) / Double(rate)
  guard Double(words.count) >= 1.3 * (hi - lo) else { return false }
  var confidence: Double = 0
  var last = lo
  for w in words {
    if w.start - last > 1.6 || (checkLanguage && functionWords.contains(key(w))) { return false }
    confidence += Double(w.confidence)
    last = w.end
  }
  return hi - last < 1.6 && confidence > threshold * Double(words.count)
}

// Recheck isolated particles between otherwise local words. Skip strings of
// English speech and homographs such as PT "for" and ES "he"/"has".
func isolated(_ words: [Word]) -> [Int] {
  let indices = words.indices.filter { functionWords.contains(key(words[$0])) }
  return indices.enumerated().compactMap { j, i in
    if i == 0 || i + 1 == words.count || ["for", "he", "has"].contains(key(words[i])) {
      return nil
    }
    if j > 0 && words[i].start - words[indices[j - 1]].start < 2.5 { return nil }
    if j + 1 < indices.count && words[indices[j + 1]].start - words[i].start < 2.5 { return nil }
    return i
  }
}

func checkParticle(_ words: inout [Word], at i: Int, against retry: [Word]) {
  // Substitution requires acoustic agreement in time and at least one
  // adjacent word. Never synthesize a translation or remove a token.
  for j in retry.indices {
    let candidate = retry[j]
    guard abs(candidate.start - words[i].start) <= 0.16, !functionWords.contains(key(candidate)),
      candidate.confidence >= 0.65, !key(candidate).isEmpty
    else { continue }
    let left = j > 0 && key(retry[j - 1]) == key(words[i - 1])
    let right = j + 1 < retry.count && key(retry[j + 1]) == key(words[i + 1])
    if left || right {
      words[i] = candidate
      return
    }
  }
}
