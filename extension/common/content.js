// Blurs sentences the hate classifier scores at or above the threshold. Click a blurred sentence to reveal it.
// Scoring goes through chrome.runtime.sendMessage({type: "classify", texts}) -> [p_hate] | null (background differs per version).
const MIN_P = 0.05;         // sentences below this are never wrapped (slider minimum)
const CHUNK = 32;
let budget = 3000;          // max sentences classified per page
const cache = new Map();    // sentence -> p_hate
const checked = new WeakSet();
let settings = { enabled: true, threshold: 0.5 };
const SKIP = "script,style,noscript,textarea,input,select,code,pre,.hate-s";

const split = (text) => text.match(/[^.!?…\n]+[.!?…]*\s*|[.!?…\n]+\s*/g) || [];
const isSentence = (s) => (s.match(/[\p{L}\p{N}]/gu) || []).length >= 2;

function textNodes(root) {
  const out = [];
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode: (n) => !checked.has(n) && /\S/.test(n.data) && n.parentElement &&
      !n.parentElement.closest(SKIP) && !n.parentElement.isContentEditable
      ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT,
  });
  while (walker.nextNode()) out.push(walker.currentNode);
  return out;
}

async function classify(texts) {
  for (let i = 0; i < texts.length; i += CHUNK) {
    const chunk = texts.slice(i, i + CHUNK);
    let p = null;
    try { p = await chrome.runtime.sendMessage({ type: "classify", texts: chunk }); } catch {}
    if (!Array.isArray(p)) return false;  // backend down: leave the rest for the next scan
    chunk.forEach((t, j) => cache.set(t, p[j]));
    budget -= chunk.length;
  }
  return true;
}

function wrap(node) {
  if (!node.parentNode) return;
  const pieces = split(node.data);
  if (pieces.join("") !== node.data || !pieces.some((s) => cache.get(s.trim()) >= MIN_P)) return;
  const frag = document.createDocumentFragment();
  for (const s of pieces) {
    const p = cache.get(s.trim());
    if (p >= MIN_P) {
      const span = document.createElement("span");
      span.className = "hate-s";
      span.dataset.p = p.toFixed(3);
      span.textContent = s;
      span.classList.toggle("hate-blur", settings.enabled && p >= settings.threshold);
      frag.append(span);
    } else {
      const t = document.createTextNode(s);
      checked.add(t);
      frag.append(t);
    }
  }
  node.replaceWith(frag);
}

async function scan() {
  if (!settings.enabled || !document.body) return;
  const nodes = textNodes(document.body);
  const todo = new Set();
  for (const n of nodes) {
    for (const s of split(n.data)) {
      const t = s.trim();
      if (isSentence(t) && !cache.has(t)) todo.add(t);
    }
  }
  const ok = await classify([...todo].slice(0, Math.max(budget, 0)));
  for (const n of nodes) {
    if (split(n.data).every((s) => !isSentence(s.trim()) || cache.has(s.trim()))) {
      checked.add(n);
      wrap(n);
    }
  }
  return ok;
}

let queue = Promise.resolve();
const enqueue = () => (queue = queue.then(scan).catch(console.error));

function refresh() {
  for (const s of document.querySelectorAll(".hate-s"))
    s.classList.toggle("hate-blur", settings.enabled && +s.dataset.p >= settings.threshold);
}

document.addEventListener("click", (e) => {
  const s = e.target.closest?.(".hate-blur:not(.revealed)");
  if (!s) return;
  e.preventDefault();
  e.stopPropagation();
  s.classList.add("revealed");
}, true);

let timer;
new MutationObserver(() => { clearTimeout(timer); timer = setTimeout(enqueue, 500); })
  .observe(document.documentElement, { childList: true, subtree: true });

chrome.storage.onChanged.addListener((changes) => {
  for (const k in changes) settings[k] = changes[k].newValue;
  refresh();
  if (settings.enabled) enqueue();
});

chrome.storage.sync.get(settings).then((s) => { settings = s; enqueue(); });
