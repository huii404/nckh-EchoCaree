const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const elements = new Map();
const element = id => {
  if (!elements.has(id)) elements.set(id, { hidden: false, getContext() {}, className: "" });
  return elements.get(id);
};
let starts = 0;
let played = [];
let fail = false;
class Audio {
  constructor(url) { this.url = url; this.handlers = {}; }
  addEventListener(event, fn) { this.handlers[event] = fn; }
  pause() {} load() {} removeAttribute() {}
  play() {
    played.push(decodeURIComponent(this.url.split("text=")[1]));
    if (fail) { this.handlers.error(); return Promise.resolve(); }
    this.handlers.playing(); this.handlers.ended(); return Promise.resolve();
  }
}
class Recognition { start() { starts++; this.onstart(); } }
const context = vm.createContext({
  document: { getElementById: element, createElement: () => ({getContext() {}}), addEventListener() {}, hidden: false },
  window: { SpeechRecognition: Recognition }, Audio, setTimeout, clearTimeout,
  fetch: async path => ({ok: true, text: async () => JSON.stringify(path.endsWith("playback") ? {recorded: true} : {end_of_news: true, speech_text: "Hết tin"})}),
});
vm.runInContext(fs.readFileSync("web/app.js", "utf8").replace(/\binitialize\(\);\s*$/, ""), context);

async function main() {
  vm.runInContext("initializeVoice()", context);
  const input = "Nội dung bài báo dài. ".repeat(180);
  context.input = input;
  assert.equal(await vm.runInContext("playSpeech(input)", context), true);
  assert.equal(played.join(" "), input.trim());
  assert.ok(played.length > 3 && played.every(part => part.length <= 1000));
  assert.equal(starts, 1, "mic restarts once after all chunks");
  played = []; starts = 0;
  await vm.runInContext("playNewsQueue({article:{title:'Tin',tts_text:'Bản tin'},speech_text:'Bản tin',playback_token:'abc'}, ++state.newsPlaybackSequence)", context);
  assert.deepEqual(played, ["Bản tin", "Hết tin"]);
  assert.equal(starts, 1, "mic remains paused between news items");
  fail = true;
  assert.equal(await vm.runInContext("playSpeech('Không phát được')", context), false);
  assert.match(element("searchStatus").textContent, /Không phát được/);
  console.log("PASS: chunked speech, news queue and visible playback failure");
}
main().catch(error => { console.error(error); process.exitCode = 1; });
