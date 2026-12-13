// Runs the int8 ONNX model with transformers.js (local files only, wasm on CPU).
import { env, pipeline } from "./lib/transformers.min.js";

env.allowRemoteModels = false;
env.allowLocalModels = true;  // off by default in browsers
env.localModelPath = chrome.runtime.getURL("models/");
env.useBrowserCache = false;
env.useWasmCache = false;
env.backends.onnx.wasm.wasmPaths = {
  mjs: chrome.runtime.getURL("lib/ort-wasm-simd-threaded.asyncify.mjs"),
  wasm: chrome.runtime.getURL("lib/ort-wasm-simd-threaded.asyncify.wasm"),
};
env.backends.onnx.wasm.numThreads = 1;  // offscreen pages are not cross-origin isolated

let status = "모델 불러오는 중…";
const clf = pipeline("text-classification", "hate", { dtype: "q8", device: "wasm" })
  .then((c) => { status = "모델 준비됨 (브라우저 내장)"; return c; })
  .catch((e) => { status = `모델 로드 실패: ${e.message}`; throw e; });

chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
  if (msg.target !== "offscreen") return;
  if (msg.type === "status") { reply(status); return; }
  clf.then((c) => c(msg.texts, { top_k: null }))
    .then((out) => reply(out.map((labels) => labels.find((l) => l.label === "True").score)))
    .catch((e) => { console.error(e); reply(null); });
  return true;
});
