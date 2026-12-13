// In-browser version: runs the model in an offscreen document (wasm) and relays classify/status to it.
let creating;
async function ensureOffscreen() {
  if (await chrome.offscreen.hasDocument()) return;
  creating ??= chrome.offscreen.createDocument({ url: "offscreen.html", reasons: ["WORKERS"], justification: "run the hate classifier (ONNX, wasm)" });
  await creating;
  creating = null;
}

async function ask(msg) {
  await ensureOffscreen();
  for (let i = 0; ; i++) {  // a just-created offscreen page may not be listening yet
    try { return await chrome.runtime.sendMessage({ ...msg, target: "offscreen" }); }
    catch (e) { if (i >= 20) throw e; await new Promise((r) => setTimeout(r, 100)); }
  }
}

chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
  if (msg.target === "offscreen" || (msg.type !== "classify" && msg.type !== "status")) return;
  ask(msg).then(reply).catch((e) => { console.error(e); reply(msg.type === "status" ? `오류: ${e.message}` : null); });
  return true;
});
