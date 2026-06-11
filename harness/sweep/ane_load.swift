// RIGEL ANE load generator (Swift/CoreML) — the H-1 ANE-rail SENSITIVITY CONTROL (and H-10 start).
// Loads a CoreML model with computeUnits = .cpuAndNeuralEngine (forces the Apple Neural Engine, EXCLUDES
// the GPU) and loops inference for a duration, so powermetrics can confirm the ANE rail reads NONZERO
// when the ANE is busy. If it does, then the flat 0 W ANE rail measured under MPP matmul2d
// (phase1-h1-power-001) genuinely means "ANE unused", not "dead sensor" — closing the H-1a loop.
//
// Inputs are auto-zero-filled from the model's input descriptions (values don't matter — the ANE still
// executes the full forward). Heartbeat to stderr every ~1s (progress visibility).
//
// Build: swiftc -O harness/sweep/ane_load.swift -o build/ane_load
// Run:   build/ane_load <model.mlmodelc> <duration_s>
import CoreML
import Foundation

let args = CommandLine.arguments
guard args.count >= 2 else { FileHandle.standardError.write(Data("usage: ane_load <model> [dur]\n".utf8)); exit(2) }
let modelPath = args[1]
let duration = args.count > 2 ? (Double(args[2]) ?? 15.0) : 15.0

func err(_ s: String) { FileHandle.standardError.write(Data(s.utf8)) }

let config = MLModelConfiguration()
config.computeUnits = .cpuAndNeuralEngine   // ANE (+CPU); GPU excluded so any ANE-rail rise is the ANE

guard let model = try? MLModel(contentsOf: URL(fileURLWithPath: modelPath), configuration: config) else {
  err("RIGEL: failed to load \(modelPath)\n"); exit(1)
}

// Build zero-filled inputs from the model's input descriptions.
var feats: [String: MLFeatureValue] = [:]
for (name, desc) in model.modelDescription.inputDescriptionsByName {
  guard let c = desc.multiArrayConstraint else {
    err("RIGEL: input \(name) is not a multiArray (type \(desc.type.rawValue)) — unsupported\n"); exit(1)
  }
  guard let arr = try? MLMultiArray(shape: c.shape, dataType: c.dataType) else {
    err("RIGEL: cannot allocate input \(name)\n"); exit(1)
  }
  for i in 0..<arr.count { arr[i] = 0 }   // values are irrelevant; the ANE executes regardless
  feats[name] = MLFeatureValue(multiArray: arr)
}
guard let provider = try? MLDictionaryFeatureProvider(dictionary: feats) else {
  err("RIGEL: cannot build feature provider\n"); exit(1)
}

// Stateful CoreML LLMs (e.g. the Gemma decode chunk's kv_cache_0) need an MLState; stateless models
// (e.g. the vision tower) must NOT call makeState().
let isStateful = !model.modelDescription.stateDescriptionsByName.isEmpty
func predictOnce(_ state: MLState?) -> Bool {
  do {
    if let st = state { _ = try model.prediction(from: provider, using: st) }
    else { _ = try model.prediction(from: provider) }
    return true
  } catch { err("RIGEL: prediction failed: \(error.localizedDescription)\n"); return false }
}

err("RIGEL ANE load: \(modelPath) (\(isStateful ? "stateful, " : "")cpuAndNeuralEngine) for \(duration)s — sample powermetrics now\n")
var state: MLState? = isStateful ? model.makeState() : nil
if !predictOnce(state) { exit(3) }   // warmup (triggers ANE model load/compile)

let t0 = Date()
var n = 0
var beat = 1
while Date().timeIntervalSince(t0) < duration {
  // Fresh state every 256 preds so the KV cache never overflows on a long run.
  if isStateful && n % 256 == 0 { state = model.makeState() }
  if !predictOnce(state) { exit(3) }
  n += 1
  let e = Date().timeIntervalSince(t0)
  if Int(e) >= beat { err(String(format: "  t=%5.1fs  preds=%d  (%.0f/s)\n", e, n, Double(n) / e)); beat = Int(e) + 1 }
}
err(String(format: "RIGEL ANE load done: %d preds in %.1fs (%.0f/s)\n", n, Date().timeIntervalSince(t0), Double(n) / duration))
