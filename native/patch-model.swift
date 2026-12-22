// Build-time graph patch for the pinned FluidInference conversion.
// Usage: swift patch-model.swift input.mil output.mil
import CryptoKit
import Foundation

let input = try Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]))
let digest = SHA256.hash(data: input).map { String(format: "%02x", $0) }.joined()
guard digest == "abc621390840dd064e6833dc098101706621e47e17119ead904f8c383211dd1d" else {
  fatalError("Unexpected Core ML encoder version.")
}
let original = String(decoding: input, as: UTF8.self)
var output = [String]()

func emit(_ id: String, _ type: String, _ op: String, _ val: String = "") {
  let name = "name = tensor<string, []>(\"\(id)\")"
  let value = val.isEmpty ? "" : ", val = tensor<\(type)>(\(val))"
  output.append("            tensor<\(type)> \(id) = \(op)[\(name)\(value)];")
}
let scalar = "int32, []"
let vector = "int32, [1]"
let mask = "bool, [1, 1, 188, 188]"
var layer = -1
for source in original.components(separatedBy: "\n") {
  var line = source
  if line.contains(" mel_length_to_fp16 = cast(") {
    // The exported model has two inputs. Use bits above the maximum mel
    // length (1501) for the context selector. Unpack it before any fp16 cast.
    emit("context_stride", scalar, "const()", "2048")
    emit("context_mode", vector, "floor_div(x = mel_length, y = context_stride)")
    emit("context_offset", vector, "mul(x = context_mode, y = context_stride)")
    emit("true_length", vector, "sub(x = mel_length, y = context_offset)")
    line = line.replacingOccurrences(of: "x = mel_length)", with: "x = true_length)")
  }
  if line.contains(" = select(") && line.contains("cond = mask_3)") {
    if line.contains(" scores_") { layer += 1 }
    if layer >= 18 {
      let name = (19...20).contains(layer) ? "core" : layer <= 21 ? "middle" : "outer"
      line = line.replacingOccurrences(of: "cond = mask_3)", with: "cond = context_\(name))")
    }
  }
  output.append(line)
  if line.contains(" mask_3 = expand_dims(") {
    let offsets = (0..<188).map { i in (0..<188).map { j in abs(i - j) } }
    emit("dist", "int32, [1, 1, 188, 188]", "const()", String(describing: [[offsets]]))
    // Each group extends the previous mask. Preserve the padding mask in both
    // selects (before and after softmax). Mode zero is exactly full attention.
    let groups = [("outer", [(2, 4)]), ("middle", [(3, 2)]), ("core", [(1, 3), (4, 1)])]
    var previous = "mask_3"
    for (name, settings) in groups {
      for (mode, radius) in settings {
        let id = "m\(mode)"
        emit(id, scalar, "const()", String(mode))
        emit("radius_\(id)", scalar, "const()", String(radius))
        emit("active_\(id)", "bool, [1]", "equal(x = context_mode, y = \(id))")
        emit("outside_\(id)", mask, "greater(x = dist, y = radius_\(id))")
        emit("extra_\(id)", mask, "logical_and(x = outside_\(id), y = active_\(id))")
        let current = mode == settings.last!.0 ? "context_\(name)" : "partial_\(id)"
        emit(current, mask, "logical_or(x = \(previous), y = extra_\(id))")
        previous = current
      }
    }
  }
}
precondition(layer == 23)
try output.joined(separator: "\n").write(
  toFile: CommandLine.arguments[2], atomically: true, encoding: .utf8)
