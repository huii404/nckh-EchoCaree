"""R3 bug reproduction & contract tests for web_caregiver frontend JS/HTML.

Executes the actual JS/HTML source from `web_caregiver/phone_feed.js`,
`web_caregiver/phone_client.html`, and `web_caregiver/app.js` inside isolated
Node.js `vm` sandboxes (fast, offline, no mocked JS replacements).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web_caregiver"
PHONE_FEED_JS = WEB_DIR / "phone_feed.js"
PHONE_CLIENT_HTML = WEB_DIR / "phone_client.html"
APP_JS = WEB_DIR / "app.js"
INDEX_HTML = WEB_DIR / "index.html"
SERVER_PY = ROOT / "code" / "api" / "server.py"


def _resolve_node_executable() -> str:
    """Resolve Node.js binary from PATH or standard Windows install path."""
    node = shutil.which("node")
    if node:
        return node
    fallback = Path(r"C:\Program Files\nodejs\node.exe")
    if fallback.is_file():
        return str(fallback)
    raise RuntimeError(
        "Node.js executable not found via shutil.which('node') or "
        r"C:\Program Files\nodejs\node.exe."
    )


def _extract_phone_client_script() -> str:
    html = PHONE_CLIENT_HTML.read_text(encoding="utf-8")
    match = re.search(r"<script>([\s\S]*?)</script>", html)
    if not match:
        raise AssertionError(f"Could not find inline <script> in {PHONE_CLIENT_HTML}")
    return match.group(1)


def _extract_app_js_tts_dispatcher() -> str:
    app_src = APP_JS.read_text(encoding="utf-8")
    first_line = app_src.splitlines()[0]
    if "API_BASE" not in first_line:
        raise AssertionError(f"Expected API_BASE on first line of {APP_JS}, got: {first_line!r}")
    start_marker = "class SmartSpeechDispatcher"
    end_marker = "const ttsDispatcher = new SmartSpeechDispatcher();"
    start_idx = app_src.index(start_marker)
    end_idx = app_src.index(end_marker) + len(end_marker)
    return first_line + "\n" + app_src[start_idx:end_idx]


def _run_node_vm(node_exe: str, js_harness: str) -> dict:
    """Run a Node.js script via stdin and parse its final JSON output line."""
    proc = subprocess.run(
        [node_exe, "-"],
        input=js_harness,
        text=True,
        capture_output=True,
        encoding="utf-8",
        timeout=10,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Node.js execution failed (rc={proc.returncode}):\n"
            f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        )
    stdout = proc.stdout.strip()
    if not stdout:
        raise AssertionError("Node.js execution produced empty stdout.")
    return json.loads(stdout.splitlines()[-1])


class TestFrontendContractBugs(unittest.TestCase):
    """Reproduce confirmed frontend bugs F1-F5 against actual JS/HTML code."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.node_exe = _resolve_node_executable()
        cls.phone_feed_code = PHONE_FEED_JS.read_text(encoding="utf-8")
        cls.phone_client_code = _extract_phone_client_script()
        cls.app_tts_code = _extract_app_js_tts_dispatcher()

    def test_f1_draw_phone_ai_hud_hardcodes_480x360_misaligns_portrait_and_object_fit_cover(self):
        """F1: drawPhoneAiHud() hardcodes 480x360 scaling on 270x480 portrait frames."""
        index_html = INDEX_HTML.read_text(encoding="utf-8")
        live_feed_match = re.search(r'<img\s+id="liveFeed"[^>]*>', index_html)
        self.assertIsNotNone(live_feed_match, "Expected <img id='liveFeed'> in index.html")
        self.assertIn(
            "object-fit:cover",
            live_feed_match.group(0).replace(" ", ""),
            "index.html #liveFeed uses object-fit: cover while hudCanvas overlays uncropped 100%x100%.",
        )

        harness = r"""
const vm = require("vm");
let mockNow = 10000;
class MockDate extends Date {
  constructor(...args) { super(...(args.length ? args : [mockNow])); }
  static now() { return mockNow; }
}
const strokeRects = [];
const fillRects = [];
const liveFeed = {
  clientWidth: 270,
  clientHeight: 480,
  naturalWidth: 270,
  naturalHeight: 480,
  dataset: {},
};
const hudCanvas = {
  width: 0,
  height: 0,
  getContext() {
    return {
      clearRect() {},
      strokeRect(x, y, w, h) { strokeRects.push([x, y, w, h]); },
      fillRect(x, y, w, h) { fillRects.push([x, y, w, h]); },
      measureText(t) { return { width: String(t).length * 7 }; },
      fillText() {},
    };
  },
};
const els = { liveFeed, hudCanvas };
const sandbox = {
  Math, Number, JSON, Array, Object, String, Boolean, Error,
  Date: MockDate,
  performance: { now: () => mockNow },
  setInterval: () => 0,
  clearInterval: () => {},
  setTimeout: () => 0,
  clearTimeout: () => {},
  WebSocket: class { constructor() { this.readyState = 1; } },
  Audio: class { pause() {} async play() {} },
  document: { getElementById(id) { return els[id] || null; } },
  window: { location: { protocol: "http:", host: "127.0.0.1:8000" } },
  console: { warn() {}, log() {} },
};
vm.createContext(sandbox);
vm.runInContext(PHONE_FEED_JS, sandbox);
vm.runInContext(
  "currentPhoneAiData = { boxes: [{ bbox: [0, 0, 270, 480], label: 'person' }] }; " +
  "lastPhoneAiAt = Date.now(); " +
  "drawPhoneAiHud();",
  sandbox
);
console.log(JSON.stringify({
  canvasWidth: hudCanvas.width,
  canvasHeight: hudCanvas.height,
  strokeRects,
}));
""".replace("PHONE_FEED_JS", json.dumps(self.phone_feed_code))

        result = _run_node_vm(self.node_exe, harness)
        self.assertEqual(result["canvasWidth"], 270)
        self.assertEqual(result["canvasHeight"], 480)
        self.assertEqual(len(result["strokeRects"]), 1)

        actual_rect = result["strokeRects"][0]
        expected_rect = [0, 0, 270, 480]
        # Actual (buggy): scaleX = 270/480 = 0.5625, scaleY = 480/360 = 1.333333...
        self.assertNotEqual(
            actual_rect,
            expected_rect,
            f"Expected buggy distortion, but got aligned rect {actual_rect}",
        )
        self.assertAlmostEqual(actual_rect[0], 0.0, places=6)
        self.assertAlmostEqual(actual_rect[1], 0.0, places=6)
        self.assertAlmostEqual(
            actual_rect[2],
            151.875,
            places=6,
            msg=f"Actual (buggy) width {actual_rect[2]} != expected {expected_rect[2]} (270 * 270/480)",
        )
        self.assertAlmostEqual(
            actual_rect[3],
            640.0,
            places=6,
            msg=f"Actual (buggy) height {actual_rect[3]} != expected {expected_rect[3]} (480 * 480/360)",
        )

    def test_f2_speak_voice_vi_missing_api_base_and_overlaps_tts_dispatcher(self):
        """F2: speakVoiceVi() omits API_BASE and plays _dashTtsAudio without cancelling ttsDispatcher."""
        harness = r"""
const vm = require("vm");
(async () => {
  let mockNow = 5000;
  class MockDate extends Date {
    constructor(...args) { super(...(args.length ? args : [mockNow])); }
    static now() { return mockNow; }
  }
  const fetchCalls = [];
  const audioInstances = [];
  class SpyAudio {
    constructor(src = "") {
      this.src = src;
      this.playCalls = 0;
      this.pauseCalls = 0;
      this.currentTime = 0;
      audioInstances.push(this);
    }
    pause() { this.pauseCalls++; }
    async play() { this.playCalls++; }
  }
  const sandbox = {
    Math, Number, JSON, Array, Object, String, Boolean, Error,
    Date: MockDate,
    encodeURIComponent,
    performance: { now: () => mockNow },
    setInterval: () => 0,
    clearInterval: () => {},
    setTimeout: () => 0,
    clearTimeout: () => {},
    WebSocket: class { constructor() { this.readyState = 1; } },
    Audio: SpyAudio,
    URL: { createObjectURL: () => "blob:dash-tts", revokeObjectURL: () => {} },
    fetch: async (url) => {
      fetchCalls.push(url);
      return { ok: true, status: 200, async blob() { return { size: 8 }; } };
    },
    document: { getElementById: () => null },
    window: { location: { protocol: "file:", host: "" } },
    console: { warn() {}, log() {} },
  };
  vm.createContext(sandbox);
  vm.runInContext(APP_TTS_CODE, sandbox);
  vm.runInContext(PHONE_FEED_JS, sandbox);

  // Spy on real ttsDispatcher.cancel() from app.js while preserving its behavior.
  vm.runInContext(
    "ttsDispatcher._cancelSpyCount = 0; " +
    "const _origCancel = ttsDispatcher.cancel.bind(ttsDispatcher); " +
    "ttsDispatcher.cancel = function() { ttsDispatcher._cancelSpyCount++; return _origCancel(); };",
    sandbox
  );

  // 1) app.js SmartSpeechDispatcher speaks using API_BASE.
  await vm.runInContext("ttsDispatcher.speak('Cảnh báo từ app.js', 'info')", sandbox);
  // 2) phone_feed.js speakVoiceVi speaks while ttsDispatcher is actively speaking.
  await vm.runInContext("speakVoiceVi('Cảnh báo vật cản')", sandbox);

  console.log(JSON.stringify({
    apiBase: vm.runInContext("API_BASE", sandbox),
    dispatcherSpeaking: vm.runInContext("ttsDispatcher.isSpeaking", sandbox),
    dispatcherAudioSrc: vm.runInContext("ttsDispatcher.activeAudio ? ttsDispatcher.activeAudio.src : null", sandbox),
    dispatcherAudioPauseCalls: vm.runInContext("ttsDispatcher.activeAudio ? ttsDispatcher.activeAudio.pauseCalls : -1", sandbox),
    dispatcherCancelCalls: vm.runInContext("ttsDispatcher._cancelSpyCount", sandbox),
    fetchCalls,
    dashAudioPlayCalls: vm.runInContext("_dashTtsAudio.playCalls", sandbox),
    dashAudioSrc: vm.runInContext("_dashTtsAudio.src", sandbox),
  }));
})();
""".replace("APP_TTS_CODE", json.dumps(self.app_tts_code)).replace(
            "PHONE_FEED_JS", json.dumps(self.phone_feed_code)
        )

        result = _run_node_vm(self.node_exe, harness)
        self.assertEqual(result["apiBase"], "http://127.0.0.1:8000")
        self.assertTrue(
            result["dispatcherAudioSrc"].startswith("http://127.0.0.1:8000/api/v1/tts?text="),
            "app.js SmartSpeechDispatcher prefixes API_BASE.",
        )

        # Actual (buggy): relative fetch without API_BASE, expected http://127.0.0.1:8000/api/v1/tts?...
        self.assertEqual(len(result["fetchCalls"]), 1)
        actual_url = result["fetchCalls"][0]
        self.assertTrue(
            actual_url.startswith("/api/v1/tts?"),
            f"Expected relative /api/v1/tts?... URL (missing API_BASE), got {actual_url!r}",
        )
        self.assertFalse(
            actual_url.startswith(result["apiBase"]),
            f"Bug check: speakVoiceVi URL {actual_url!r} omits API_BASE {result['apiBase']!r}.",
        )

        # Actual (buggy): overlapping playback without cancelling app.js ttsDispatcher (expected cancel >= 1).
        self.assertEqual(
            result["dispatcherCancelCalls"],
            0,
            "Actual (buggy): speakVoiceVi() never calls ttsDispatcher.cancel() (expected >= 1).",
        )
        self.assertEqual(result["dispatcherAudioPauseCalls"], 0)
        self.assertTrue(result["dispatcherSpeaking"])
        self.assertEqual(result["dashAudioPlayCalls"], 1)

    def test_f3_phone_client_unthrottled_fall_alert_flood_at_60hz(self):
        """F3: FALL_ALERT gates on (now - lastStepTime) > 1000 and never updates lastFallAlertTime."""
        harness = r"""
const vm = require("vm");
let mockNow = 500;
class MockDate extends Date {
  constructor(...args) { super(...(args.length ? args : [mockNow])); }
  static now() { return mockNow; }
}
function runScenario(preTriggerStepAt500) {
  mockNow = preTriggerStepAt500 ? 500 : 2000;
  const listeners = {};
  const wsSent = [];
  const spoken = [];
  class FakeWS {
    constructor() { this.readyState = 1; FakeWS.last = this; }
    send(d) { if (typeof d === "string") wsSent.push(JSON.parse(d)); }
  }
  FakeWS.OPEN = 1;
  const els = {};
  const mkEl = (id) => ({
    id, textContent: "", innerHTML: "", className: "", style: {},
    addEventListener() {},
    getContext() { return { drawImage() {} }; },
  });
  const doc = { getElementById(id) { return els[id] || (els[id] = mkEl(id)); } };
  const win = {
    ondevicemotion: null,
    addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
    speechSynthesis: { cancel() {}, speak(u) { spoken.push(u.text); } },
    AudioContext: class {
      constructor() { this.currentTime = 0; this.destination = {}; }
      createOscillator() { return { type: "", frequency: { setValueAtTime() {} }, connect() {}, start() {}, stop() {} }; }
      createGain() { return { gain: { setValueAtTime() {}, exponentialRampToValueAtTime() {} }, connect() {} }; }
    },
  };
  const sb = {
    Date: MockDate,
    Math, Number, JSON, Array, Object, String, Boolean, Error,
    performance: { now: () => mockNow },
    setInterval: () => 0,
    clearInterval: () => {},
    setTimeout: () => 0,
    clearTimeout: () => {},
    WebSocket: FakeWS,
    SpeechSynthesisUtterance: class { constructor(t) { this.text = t; } },
    navigator: {},
    location: { protocol: "http:", host: "127.0.0.1:8000" },
    document: doc,
    window: win,
    console: { warn() {}, log() {} },
  };
  sb.window.window = sb.window;
  vm.createContext(sb);
  vm.runInContext(PHONE_CLIENT_JS, sb);

  const dm = listeners["devicemotion"][0];
  if (preTriggerStepAt500) {
    // Prior step peak at t=500 sets stepState="PEAK" and lastStepTime=500.
    mockNow = 500;
    dm({ accelerationIncludingGravity: { x: 0, y: 11.0, z: 0 } });
  }
  // Dispatch 5 consecutive 60Hz impact samples (curMag > 25.0).
  for (let i = 0; i < 5; i++) {
    mockNow = 2000 + i * 16;
    dm({ accelerationIncludingGravity: { x: 30, y: 0, z: 0 } });
  }
  return {
    fallAlerts: wsSent.filter((m) => m.type === "FALL_ALERT").length,
    spokenCount: spoken.length,
    lastStepTime: vm.runInContext("lastStepTime", sb),
    stepState: vm.runInContext("stepState", sb),
  };
}
console.log(JSON.stringify({
  floodAfterPriorStep: runScenario(true),
  suppressedFromStandstill: runScenario(false),
}));
""".replace("PHONE_CLIENT_JS", json.dumps(self.phone_client_code))

        result = _run_node_vm(self.node_exe, harness)

        # Scenario A (step peak 1.5s earlier): repeated impacts should be rate-limited to one alert and one prompt.
        flood = result["floodAfterPriorStep"]
        self.assertEqual(
            flood["fallAlerts"],
            1,
            f"Repeated fall samples should produce one throttled alert. Got: {flood}",
        )
        self.assertEqual(
            flood["spokenCount"],
            1,
            f"Repeated fall samples should produce one spoken alert. Got: {flood}",
        )
        self.assertEqual(flood["lastStepTime"], 500)

        # Scenario B (impact from ARMED standstill) should also emit the fall event.
        suppressed = result["suppressedFromStandstill"]
        self.assertEqual(
            suppressed["fallAlerts"],
            1,
            f"A standstill impact should emit a fall alert. Got: {suppressed}",
        )

    def test_f4_phone_client_dual_step_counting_payload_and_portrait_aspect_output(self):
        """F4: Client counts totalSteps++ AND sends raw accel in TELEMETRY; portrait 360x640 -> 270x480."""
        server_src = SERVER_PY.read_text(encoding="utf-8")
        self.assertIn("count_steps=client_steps is None", server_src)

        harness = r"""
const vm = require("vm");
(async () => {
  let mockNow = 0;
  class MockDate extends Date {
    constructor(...args) { super(...(args.length ? args : [mockNow])); }
    static now() { return mockNow; }
  }
  const listeners = {};
  const wsSent = [];
  class FakeWS {
    constructor() { this.readyState = 1; FakeWS.last = this; }
    send(d) { if (typeof d === "string") wsSent.push(JSON.parse(d)); }
  }
  FakeWS.OPEN = 1;
  const els = {};
  const mkEl = (id) => ({
    id, textContent: "", innerHTML: "", className: "", style: {},
    videoWidth: 360, videoHeight: 640, width: 0, height: 0, srcObject: null,
    _clicks: [],
    addEventListener(ev, fn) { if (ev === "click") this._clicks.push(fn); },
    getContext() { return { drawImage() {} }; },
    toBlob(cb) { cb({ size: 10 }); },
  });
  const doc = { getElementById(id) { return els[id] || (els[id] = mkEl(id)); } };
  const win = {
    ondevicemotion: null,
    addEventListener(ev, fn) { (listeners[ev] = listeners[ev] || []).push(fn); },
    speechSynthesis: { cancel() {}, speak() {} },
    AudioContext: class {
      constructor() { this.currentTime = 0; this.destination = {}; }
      createOscillator() { return { type: "", frequency: { setValueAtTime() {} }, connect() {}, start() {}, stop() {} }; }
      createGain() { return { gain: { setValueAtTime() {}, exponentialRampToValueAtTime() {} }, connect() {} }; }
    },
  };
  const sb = {
    Date: MockDate,
    Math, Number, JSON, Array, Object, String, Boolean, Error, Promise,
    performance: { now: () => mockNow },
    setInterval: () => 0,
    clearInterval: () => {},
    setTimeout: () => 0,
    clearTimeout: () => {},
    WebSocket: FakeWS,
    SpeechSynthesisUtterance: class { constructor(t) { this.text = t; } },
    navigator: {
      mediaDevices: {
        async getUserMedia() { return { getTracks() { return []; } }; },
      },
    },
    location: { protocol: "http:", host: "127.0.0.1:8000" },
    document: doc,
    window: win,
    alert() {},
    console: { warn() {}, log() {} },
  };
  sb.window.window = sb.window;
  vm.createContext(sb);
  vm.runInContext(PHONE_CLIENT_JS, sb);

  // Trigger camera portrait scaling for 360x640 video.
  await els["btnToggleCam"]._clicks[0]();

  // Drive 1 step: baseline mag=9.8 at t=0, peak mag=12.5 at t=350 (>280ms, impulse >0.35).
  const dm = listeners["devicemotion"][0];
  mockNow = 0;
  dm({ accelerationIncludingGravity: { x: 0, y: 9.8, z: 0 } });
  mockNow = 350;
  dm({ accelerationIncludingGravity: { x: 0, y: 12.5, z: 0 } });

  console.log(JSON.stringify({
    canvasWidth: els["captureCanvas"].width,
    canvasHeight: els["captureCanvas"].height,
    totalSteps: vm.runInContext("totalSteps", sb),
    telemetryPayloads: wsSent.filter((m) => m.type === "TELEMETRY"),
  }));
})();
""".replace("PHONE_CLIENT_JS", json.dumps(self.phone_client_code))

        result = _run_node_vm(self.node_exe, harness)

        # Aspect-preserving portrait frame sizing (360x640 -> 270x480).
        self.assertEqual((result["canvasWidth"], result["canvasHeight"]), (270, 480))

        # Client counts step locally AND sends both `steps` and raw `accel` in TELEMETRY,
        # enabling dual step counting on server.py:1694-1703.
        self.assertEqual(result["totalSteps"], 1)
        self.assertEqual(len(result["telemetryPayloads"]), 1)
        payload = result["telemetryPayloads"][0]
        self.assertEqual(payload["steps"], 1)
        self.assertIn("accel", payload)
        self.assertEqual(payload["accel"]["x"], 0)
        self.assertEqual(payload["accel"]["y"], 12.5)
        self.assertEqual(payload["accel"]["z"], 0)
        self.assertAlmostEqual(payload["accel"]["mag"], 12.5, places=6)

    def test_f5_phone_client_ignores_med_reminder_websocket_event(self):
        """F5: phone_client.html ws.onmessage has no handler for MED_REMINDER (msg.event or msg.type)."""
        server_src = SERVER_PY.read_text(encoding="utf-8")
        self.assertIn(
            '"event": "MED_REMINDER"',
            server_src,
            "server.py:346 emits MED_REMINDER via `event` key.",
        )

        harness = r"""
const vm = require("vm");
let mockNow = 1000;
class MockDate extends Date {
  constructor(...args) { super(...(args.length ? args : [mockNow])); }
  static now() { return mockNow; }
}
const spoken = [];
class FakeWS {
  constructor() { this.readyState = 1; FakeWS.last = this; }
  send() {}
}
FakeWS.OPEN = 1;
const els = {};
const mkEl = (id) => ({
  id, textContent: "", innerHTML: "", className: "", style: {},
  addEventListener() {},
  getContext() { return { drawImage() {} }; },
});
const doc = { getElementById(id) { return els[id] || (els[id] = mkEl(id)); } };
const win = {
  addEventListener() {},
  speechSynthesis: { cancel() {}, speak(u) { spoken.push(u.text); } },
  AudioContext: class {
    constructor() { this.currentTime = 0; this.destination = {}; }
    createOscillator() { return { type: "", frequency: { setValueAtTime() {} }, connect() {}, start() {}, stop() {} }; }
    createGain() { return { gain: { setValueAtTime() {}, exponentialRampToValueAtTime() {} }, connect() {} }; }
  },
};
const sb = {
  Date: MockDate,
  Math, Number, JSON, Array, Object, String, Boolean, Error,
  performance: { now: () => mockNow },
  setInterval: () => 0,
  clearInterval: () => {},
  setTimeout: () => 0,
  clearTimeout: () => {},
  WebSocket: FakeWS,
  SpeechSynthesisUtterance: class { constructor(t) { this.text = t; } },
  navigator: {},
  location: { protocol: "http:", host: "127.0.0.1:8000" },
  document: doc,
  window: win,
  console: { warn() {}, log() {} },
};
sb.window.window = sb.window;
vm.createContext(sb);
vm.runInContext(PHONE_CLIENT_JS, sb);

const spokenBefore = spoken.length;
const logBefore = els["logBox"].innerHTML;

// Send payload carrying both `event` (server.py:346) and `type` keys.
FakeWS.last.onmessage({
  data: JSON.stringify({
    event: "MED_REMINDER",
    type: "MED_REMINDER",
    medicine_name: "Amlodipine",
    voice_prompt: "Đến giờ uống thuốc",
  }),
});

console.log(JSON.stringify({
  spokenDelta: spoken.length - spokenBefore,
  logChanged: els["logBox"].innerHTML !== logBefore,
  spoken,
  logAfter: els["logBox"].innerHTML,
}));
""".replace("PHONE_CLIENT_JS", json.dumps(self.phone_client_code))

        result = _run_node_vm(self.node_exe, harness)
        self.assertEqual(
            result["spokenDelta"],
            1,
            f"MED_REMINDER should speak a prompt. Got: {result}",
        )
        self.assertTrue(
            result["logChanged"],
            f"MED_REMINDER should update the reminder log. Got: {result}",
        )

    def test_f6_camera_tab_has_phone_qr_and_current_host_url(self):
        html = INDEX_HTML.read_text(encoding="utf-8")
        app_js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
        css = (WEB_DIR / "styles.css").read_text(encoding="utf-8")
        self.assertIn('id="phoneClientQr"', html)
        self.assertIn('id="phoneClientLink"', html)
        self.assertIn('new URL("/phone", window.location.href)', app_js)
        self.assertIn("https://quickchart.io/qr", app_js)
        self.assertIn("phone-connect-card", css)

    def test_f7_phone_camera_handles_missing_media_devices(self):
        phone_src = PHONE_CLIENT_HTML.read_text(encoding="utf-8")
        self.assertIn('id="cameraAccessNotice"', phone_src)
        self.assertIn('if (!mediaDevices || typeof mediaDevices.getUserMedia !== "function")', phone_src)
        self.assertIn("Mở bằng HTTPS hoặc localhost trên cùng thiết bị.", phone_src)
        self.assertIn("const initialCameraIssue = getCameraAccessIssue();", phone_src)
        self.assertIn('role="status" aria-live="polite"', phone_src)

    def test_f8_phone_ui_defaults_auto_and_tracks_gps_without_button(self):
        phone_src = PHONE_CLIENT_HTML.read_text(encoding="utf-8")
        self.assertNotIn('id="tabModeCurrency"', phone_src)
        self.assertNotIn('id="tabModeMedicine"', phone_src)
        self.assertNotIn("function setAiMode(", phone_src)
        self.assertIn('ws.send(JSON.stringify({ type: "SET_MODE", mode: "auto" }));', phone_src)
        self.assertNotIn('id="btnForceGps"', phone_src)
        self.assertIn("navigator.geolocation.watchPosition(", phone_src)
        self.assertIn("startRealGpsTracking();", phone_src)
        self.assertIn("latestGpsPayload = { type: \"GPS\", lat, lng, accuracy: acc };", phone_src)
        self.assertIn("window.isSecureContext === false", phone_src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
