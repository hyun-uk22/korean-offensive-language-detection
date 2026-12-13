const $ = (id) => document.getElementById(id);

chrome.storage.sync.get({ enabled: true, threshold: 0.5 }).then((s) => {
  $("enabled").checked = s.enabled;
  $("threshold").value = s.threshold;
  $("tv").textContent = (+s.threshold).toFixed(2);
});
$("enabled").onchange = (e) => chrome.storage.sync.set({ enabled: e.target.checked });
$("threshold").oninput = (e) => {
  $("tv").textContent = (+e.target.value).toFixed(2);
  chrome.storage.sync.set({ threshold: +e.target.value });
};
chrome.runtime.sendMessage({ type: "status" }).then((s) => { $("status").textContent = s; });
