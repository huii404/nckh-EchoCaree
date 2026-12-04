const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const elements = new Map();
function element(id) {
  if (!elements.has(id)) {
    elements.set(id, {
      children: [], getContext() {}, setAttribute() {},
      replaceChildren(...children) { this.children = children; },
    });
  }
  return elements.get(id);
}

const requests = [];
let recognition;
let micStarts = 0;
let emailRequests = 0;
class Recognition {
  constructor() { recognition = this; }
  start() { micStarts += 1; this.onstart(); }
  abort() {}
}
class Audio {
  constructor() { this.handlers = {}; }
  addEventListener(name, handler) { this.handlers[name] = handler; }
  async play() {
    this.handlers.playing?.();
    this.handlers.ended?.();
  }
}
const context = vm.createContext({
  document: {
    getElementById: element,
    createElement: () => ({ getContext() {} }),
    addEventListener() {},
  },
  window: { SpeechRecognition: Recognition },
  Audio,
  clearTimeout,
  setTimeout,
  async fetch(path, options) {
    if (path === "/api/v1/voice/command") {
      const payload = JSON.parse(options.body);
      requests.push(payload);
      return { ok: true, json: async () => ({
        intent: "reminder", confirm_reminder: requests.length === 1, speech_text: "Lịch nhắc",
      }) };
    }
    if (path === "/api/v1/care/alerts/acceleration") {
      emailRequests += 1;
      assert.deepEqual(JSON.parse(options.body), { simulated: true });
      return { ok: true, json: async () => ({ email_sent: true }) };
    }
    assert.equal(path, "/api/v1/care/reminders");
    const states = ["pending", "delivered", "snoozed", "done", "cancelled"];
    return { ok: true, json: async () => ({
      items: states.map((status, index) => ({
        status, id: index + 1, due_at: 1800000000, title: "Lịch mẫu",
      })),
    }) };
  },
});

async function main() {
  const source = fs.readFileSync("web/app.js", "utf8").replace(/\binitialize\(\);\s*$/, "");
  vm.runInContext(source, context);
  vm.runInContext("initializeVoice(); state.stream = {}; startVoiceRecognition();", context);
  assert.match(element("searchStatus").textContent, /Đang nghe/);

  for (const transcript of ["Hẹn giờ 10 phút", "xac nhan", "Hoãn 5 phút", "Hủy lời nhắc số 1"]) {
    recognition.onresult({ results: [[{ transcript }]] });
    await new Promise(setImmediate);
  }
  assert.equal(requests.length, 4);
  assert.equal(micStarts, 5, "Mic restarts after each spoken response");
  await vm.runInContext("Promise.all([sendSimulatedAlert(), sendSimulatedAlert()])", context);
  assert.equal(emailRequests, 1, "Only one simulated email request while the button is locked");
  assert.equal(element("sensorAlertStatus").textContent, "Đã gửi email thử nghiệm.");
  assert.equal(requests[1].text, "Hẹn giờ 10 phút");
  assert.equal(requests[1].confirm_reminder, true);
  assert.equal(requests[2].text, "Hoãn 5 phút");
  assert.equal(requests[3].text, "Hủy lời nhắc số 1");
  const rows = element("habitReminders").children.map(({ textContent }) => textContent).join("\n");
  for (const label of ["Đã bắt đầu phát", "Đã hoãn", "Đã xác nhận xong", "Đã hủy"]) {
    assert.ok(rows.includes(label), label);
  }
  assert.doesNotMatch(fs.readFileSync("web/index.html", "utf8"), /id="reminderMicButton"/);
  console.log("PASS: Camera AI mic, confirmation, transcript routing, status rendering");
}
main().catch((error) => { console.error(error); process.exitCode = 1; });
