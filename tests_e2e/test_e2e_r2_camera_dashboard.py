"""Opaque-box E2E tests for R2 Vision REST APIs & Caregiver Dashboard Camera Tab.

25 tests total:
- F12 Backend Vision REST APIs & Pipeline Wiring: 5 T1 + 5 T2 (10 tests)
- F13 Dashboard Camera Tab UI (Headless Edge CDP): 5 T1 + 5 T2 (10 tests)
- Tier 3 Cross-Feature Pairwise Interactions: 3 tests
- Tier 4 Real-World Caregiver Browser Journeys: 2 tests
"""

from __future__ import annotations

import base64
import glob
import json
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

from tests_e2e import CONFIGS_DIR, MODELS_DIR, ensure_code_on_path
from tests_e2e.harness import (
    EdgeCDPBrowser,
    LiveServerContext,
    MockWebhookServer,
    backup_and_restore_logs,
    make_composite_person_frame,
    make_synthetic_bgr_frame,
    make_synthetic_jpeg_bytes,
    make_synthetic_vnd_note,
)

ensure_code_on_path()

from main_pipeline import BlindAssistPipeline

MEDICAL_PROFILE = CONFIGS_DIR / "medical_profile_sample.json"
INDOOR_MAP = CONFIGS_DIR / "indoor_map_sample.json"


def _resolve_vision_endpoint(openapi: Dict[str, Any], candidates: List[str]) -> str:
    paths = openapi.get("paths") or {}
    for cand in candidates:
        if cand in paths:
            return cand
    return candidates[0]


def _endpoint_supports_multipart(openapi: Dict[str, Any], path: str) -> bool:
    post_spec = ((openapi.get("paths") or {}).get(path) or {}).get("post") or {}
    content = (post_spec.get("requestBody") or {}).get("content") or {}
    return "multipart/form-data" in content


def _post_vision_image(
    client: Any,
    openapi: Dict[str, Any],
    candidates: List[str],
    jpeg_bytes: bytes,
    filename: str = "test.jpg",
) -> Any:
    path = _resolve_vision_endpoint(openapi, candidates)
    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    # Try JSON {image_base64} if OpenAPI advertises JSON, else multipart; fallback if 415/422
    post_spec = ((openapi.get("paths") or {}).get(path) or {}).get("post") or {}
    content = (post_spec.get("requestBody") or {}).get("content") or {}
    if "application/json" in content or not _endpoint_supports_multipart(openapi, path):
        resp = client.post(path, json={"image_base64": b64})
        if resp.status_code not in (415, 422):
            return resp
    if _endpoint_supports_multipart(openapi, path):
        return client.post(path, files={"file": (filename, jpeg_bytes, "image/jpeg")})
    return client.post(path, json={"image_base64": b64})


# JS helper for semantic discovery inside #tab-camera without brittle fixed IDs
_CAMERA_DOM_JS = r"""
(() => {
  const tab = document.querySelector('#tab-camera');
  if (!tab) return { exists: false };
  const fileInput = tab.querySelector('input[type="file"]');
  const video = tab.querySelector('video');
  const buttons = Array.from(tab.querySelectorAll('button')).map((b) => ({
    id: b.id || '',
    text: (b.innerText || b.textContent || '').trim().toLowerCase(),
    dataMode: b.dataset ? (b.dataset.mode || b.dataset.task || '') : '',
    disabled: Boolean(b.disabled),
  }));
  const select = tab.querySelector('select');
  const radios = Array.from(tab.querySelectorAll('input[type="radio"]')).map((r) => ({
    value: r.value || '',
    name: r.name || '',
  }));
  return {
    exists: true,
    active: tab.classList.contains('active'),
    hasFileInput: Boolean(fileInput),
    hasVideo: Boolean(video),
    buttons,
    selectOptions: select ? Array.from(select.options).map((o) => o.value) : [],
    radios,
  };
})()
"""


def _select_camera_mode_js(mode_keywords: List[str]) -> str:
    kw_json = json.dumps([k.lower() for k in mode_keywords])
    return f"""(() => {{
        const tab = document.querySelector('#tab-camera');
        if (!tab) return false;
        const kws = {kw_json};
        const matchKw = (s) => kws.some((k) => (s || '').toLowerCase().includes(k));
        const sel = tab.querySelector('select');
        if (sel) {{
            for (const opt of sel.options) {{
                if (matchKw(opt.value) || matchKw(opt.text)) {{
                    sel.value = opt.value;
                    sel.dispatchEvent(new Event('change', {{ bubbles: true }}));
                    return true;
                }}
            }}
        }}
        for (const r of tab.querySelectorAll('input[type="radio"]')) {{
            const lbl = (r.closest('label')?.innerText || '') + ' ' + r.value;
            if (matchKw(lbl)) {{
                r.click();
                return true;
            }}
        }}
        for (const b of tab.querySelectorAll('button')) {{
            const txt = (b.innerText || '') + ' ' + (b.dataset?.mode || '') + ' ' + (b.dataset?.task || '');
            if (matchKw(txt)) {{
                b.click();
                return true;
            }}
        }}
        return false;
    }})()"""


def _click_camera_button_js(keywords: List[str]) -> str:
    kw_json = json.dumps([k.lower() for k in keywords])
    return f"""(() => {{
        const tab = document.querySelector('#tab-camera');
        if (!tab) return false;
        const kws = {kw_json};
        for (const b of tab.querySelectorAll('button')) {{
            const txt = ((b.innerText || b.textContent || '') + ' ' + (b.id || '')).toLowerCase();
            if (kws.some((k) => txt.includes(k)) && !b.disabled) {{
                b.click();
                return true;
            }}
        }}
        return false;
    }})()"""


class _R2LiveServerMixin(unittest.TestCase):
    _logs_cm: Any = None
    webhook: MockWebhookServer
    server: LiveServerContext
    openapi: Dict[str, Any]

    @classmethod
    def setUpClass(cls):
        cls._logs_cm = backup_and_restore_logs()
        cls._logs_cm.__enter__()
        cls.webhook = MockWebhookServer(status_code=200)
        cls.webhook.start()
        cls.server = LiveServerContext(
            env_overrides={
                "CAREGIVER_WEBHOOK_URL": cls.webhook.url,
                "VISION_FALLBACK_ENABLED": "false",
                "SOS_VERIFY_TIMEOUT_SEC": "15",
            },
            startup_timeout=60.0,
        )
        cls.server.__enter__()
        with cls.server.http_client() as client:
            resp = client.get("/openapi.json")
            cls.openapi = resp.json() if resp.status_code == 200 else {"paths": {}}

    @classmethod
    def tearDownClass(cls):
        try:
            cls.server.__exit__(None, None, None)
        finally:
            try:
                cls.webhook.stop()
            finally:
                if cls._logs_cm is not None:
                    cls._logs_cm.__exit__(None, None, None)

    def setUp(self):
        self.webhook.clear()
        self.server.reset_demo()


# =============================================================================
# F12: Backend Vision REST APIs & Pipeline Wiring (5 T1 + 5 T2)
# =============================================================================
class TestR2F12BackendVisionRESTAndWS(_R2LiveServerMixin):
    """F12: REST vision endpoints, /ws/camera distance_m enrichment, PyOD auto_load."""

    MED_PATHS = ["/api/v1/vision/medicine", "/api/v1/medicine/scan-image"]
    OBS_PATHS = ["/api/v1/vision/obstacles"]
    CUR_PATHS = ["/api/v1/vision/currency"]

    # --- Tier 1 ---
    def test_f12_t1_01_vision_medicine_endpoint_valid_image(self):
        med_img = make_synthetic_bgr_frame(text_lines=["Amlodipine 5mg", "HSD: 12/2028"])
        jpeg = make_synthetic_jpeg_bytes(frame_bgr=med_img)
        with self.server.http_client(timeout=30.0) as client:
            resp = _post_vision_image(client, self.openapi, self.MED_PATHS, jpeg, "medicine.jpg")
        self.assertEqual(resp.status_code, 200, f"Expected 200 from medicine vision endpoint: {resp.text}")
        body = resp.json()
        for k in ("status", "medicine_name", "voice_prompt", "source"):
            self.assertIn(k, body)

    def test_f12_t1_02_vision_obstacles_endpoint_with_depth(self):
        frame = make_composite_person_frame("center", width=640, height=480)
        jpeg = make_synthetic_jpeg_bytes(frame_bgr=frame)
        with self.server.http_client(timeout=30.0) as client:
            resp = _post_vision_image(client, self.openapi, self.OBS_PATHS, jpeg, "obstacles.jpg")
        self.assertEqual(resp.status_code, 200, f"Expected 200 from obstacles endpoint: {resp.text}")
        body = resp.json()
        self.assertIn("objects", body)
        self.assertIn("min_distance_m", body)
        self.assertGreater(body["min_distance_m"], 0.0)
        self.assertIn("voice_prompt", body)
        self.assertGreaterEqual(len(body["objects"]), 1)
        for obj in body["objects"]:
            self.assertIn("distance_m", obj)
            self.assertGreater(obj["distance_m"], 0.0)

    def test_f12_t1_03_vision_currency_endpoint_vnd(self):
        note = make_synthetic_vnd_note(100000)
        jpeg = make_synthetic_jpeg_bytes(frame_bgr=note)
        with self.server.http_client(timeout=30.0) as client:
            resp = _post_vision_image(client, self.openapi, self.CUR_PATHS, jpeg, "vnd_100k.jpg")
        self.assertEqual(resp.status_code, 200, f"Expected 200 from currency endpoint: {resp.text}")
        body = resp.json()
        for k in ("denomination_vnd", "confidence", "voice_prompt"):
            self.assertIn(k, body)

    def test_f12_t1_04_ws_camera_enriches_objects_with_distance_m(self):
        frame = make_composite_person_frame("center", width=640, height=480)
        jpeg = make_synthetic_jpeg_bytes(frame_bgr=frame)
        with self.server.ws_connect("/ws/camera") as ws:
            ws.send(jpeg)
            msg = json.loads(ws.recv(timeout=20.0))
        self.assertEqual(msg.get("event"), "VISION_GUIDANCE")
        self.assertGreater(msg.get("min_distance_m", 0.0), 0.0)
        self.assertGreaterEqual(len(msg.get("objects", [])), 1)
        for obj in msg["objects"]:
            self.assertIn("distance_m", obj, f"/ws/camera object missing `distance_m`: {obj}")
            self.assertIsNotNone(obj["distance_m"])
            self.assertGreater(float(obj["distance_m"]), 0.0)

    def test_f12_t1_05_pipeline_pyod_autoload_and_webhook_default_hygiene(self):
        pipeline = BlindAssistPipeline(str(MEDICAL_PROFILE), str(INDOOR_MAP), self.webhook.url)
        if (MODELS_DIR / "lifestyle_pyod.pkl").exists():
            self.assertIsNotNone(
                pipeline.lifestyle.pyod_model,
                "PROJECT.md F12: BlindAssistPipeline should initialize LifestyleMonitor with auto_load=True",
            )
        self.assertNotIn("api.example.com", pipeline.notifier.endpoint)

    # --- Tier 2 ---
    def test_f12_t2_01_vision_medicine_malformed_inputs_never_5xx(self):
        path = _resolve_vision_endpoint(self.openapi, self.MED_PATHS)
        with self.server.http_client() as client:
            for payload in ({}, {"image_base64": ""}, {"image_base64": "not-valid-base64!!!"}):
                resp = client.post(path, json=payload)
                self.assertNotEqual(resp.status_code, 404, f"Missing endpoint {path}")
                self.assertLess(resp.status_code, 500, f"Unexpected 5xx on {path}: {resp.text}")

    def test_f12_t2_02_vision_obstacles_malformed_inputs_never_5xx(self):
        path = _resolve_vision_endpoint(self.openapi, self.OBS_PATHS)
        with self.server.http_client() as client:
            for payload in ({}, {"image_base64": ""}, {"image_base64": "bad_b64@@@"}):
                resp = client.post(path, json=payload)
                self.assertNotEqual(resp.status_code, 404, f"Missing endpoint {path}")
                self.assertLess(resp.status_code, 500, f"Unexpected 5xx on {path}: {resp.text}")

    def test_f12_t2_03_vision_currency_malformed_inputs_never_5xx(self):
        path = _resolve_vision_endpoint(self.openapi, self.CUR_PATHS)
        with self.server.http_client() as client:
            for payload in ({}, {"image_base64": ""}, {"image_base64": "%%%corrupt%%%"}):
                resp = client.post(path, json=payload)
                self.assertNotEqual(resp.status_code, 404, f"Missing endpoint {path}")
                self.assertLess(resp.status_code, 500, f"Unexpected 5xx on {path}: {resp.text}")

    def test_f12_t2_04_blank_and_large_images_never_5xx_or_false_positive(self):
        blank_jpeg = make_synthetic_jpeg_bytes(width=64, height=64, bg_color=(255, 255, 255))
        large_jpeg = make_synthetic_jpeg_bytes(width=2000, height=1500, bg_color=(230, 230, 230))
        with self.server.http_client(timeout=30.0) as client:
            med_blank = _post_vision_image(client, self.openapi, self.MED_PATHS, blank_jpeg)
            self.assertEqual(med_blank.status_code, 200)
            self.assertNotEqual(med_blank.json().get("status"), "SAFE")

            cur_blank = _post_vision_image(client, self.openapi, self.CUR_PATHS, blank_jpeg)
            self.assertEqual(cur_blank.status_code, 200)
            self.assertIsNone(cur_blank.json().get("denomination_vnd"))

            obs_large = _post_vision_image(client, self.openapi, self.OBS_PATHS, large_jpeg)
            self.assertLess(obs_large.status_code, 500)

    def test_f12_t2_05_ws_camera_corrupt_bytes_recovers_cleanly(self):
        valid_jpeg = make_synthetic_jpeg_bytes(frame_bgr=make_composite_person_frame("center"))
        with self.server.ws_connect("/ws/camera") as ws:
            ws.send(b"")
            err1 = json.loads(ws.recv(timeout=5.0))
            self.assertEqual(err1.get("event"), "INVALID_FRAME")
            ws.send(b"corrupt-non-jpeg-payload")
            err2 = json.loads(ws.recv(timeout=5.0))
            self.assertEqual(err2.get("event"), "INVALID_FRAME")
            ws.send(valid_jpeg)
            ok = json.loads(ws.recv(timeout=20.0))
            self.assertEqual(ok.get("event"), "VISION_GUIDANCE")


# =============================================================================
# F13: Dashboard Camera Tab UI via Headless EdgeCDPBrowser (5 T1 + 5 T2)
# =============================================================================
class TestR2F13DashboardCameraTabUI(_R2LiveServerMixin):
    """F13: web_caregiver/ 5th Camera tab with fake getUserMedia & DOM file upload."""

    # --- Tier 1 ---
    def test_f13_t1_01_camera_tab_visible_and_switchable(self):
        with EdgeCDPBrowser() as browser:
            browser.goto(self.server.base_url + "/")
            has_tab_btn = browser.evaluate("Boolean(document.querySelector('.tab-btn[data-tab=\"camera\"]'))")
            self.assertTrue(has_tab_btn, "Expected `.tab-btn[data-tab=\"camera\"]` in web_caregiver/index.html")
            browser.click('.tab-btn[data-tab="camera"]')
            dom = browser.evaluate(_CAMERA_DOM_JS)
            self.assertTrue(dom.get("exists"), "Expected `#tab-camera` panel")
            self.assertTrue(dom.get("active"), "Expected `#tab-camera` to become active on click")
            self.assertTrue(dom.get("hasFileInput"), "Expected file upload input inside `#tab-camera`")
            self.assertTrue(dom.get("hasVideo"), "Expected `<video>` preview element inside `#tab-camera`")
            browser.assert_no_errors()

    def test_f13_t1_02_camera_tab_mode_switcher_supports_all_three_modes(self):
        with EdgeCDPBrowser() as browser:
            browser.goto(self.server.base_url + "/")
            browser.click('.tab-btn[data-tab="camera"]')
            self.assertTrue(browser.evaluate(_select_camera_mode_js(["medicine", "thuốc"])))
            self.assertTrue(browser.evaluate(_select_camera_mode_js(["obstacle", "vật cản", "depth"])))
            self.assertTrue(browser.evaluate(_select_camera_mode_js(["currency", "tiền", "vnd"])))
            browser.assert_no_errors()

    def test_f13_t1_03_live_webcam_getusermedia_start_and_capture(self):
        obs_jpeg = make_synthetic_jpeg_bytes(frame_bgr=make_composite_person_frame("center"))
        with EdgeCDPBrowser() as browser:
            browser.set_fake_webcam_jpeg(obs_jpeg)
            browser.goto(self.server.base_url + "/")
            browser.click('.tab-btn[data-tab="camera"]')
            browser.evaluate(_select_camera_mode_js(["obstacle", "vật cản", "depth"]))
            started = browser.evaluate(_click_camera_button_js(["bật camera", "start", "mở camera", "webcam"]))
            self.assertTrue(started, "Expected Start Camera button inside `#tab-camera`")
            browser.wait_for(
                "(() => { const v = document.querySelector('#tab-camera video'); "
                "return v && v.srcObject && v.srcObject.getVideoTracks().length >= 1 && v.videoWidth > 0; })()",
                timeout=10.0,
            )
            browser.clear_telemetry()
            captured = browser.evaluate(_click_camera_button_js(["chụp", "capture", "phân tích", "kiểm tra", "scan"]))
            self.assertTrue(captured, "Expected Capture / Analyze button inside `#tab-camera`")
            browser.wait_for(
                "window.performance.getEntriesByType('resource').some(r => r.name.includes('/api/v1/'))",
                timeout=12.0,
            )
            browser.pump_events(0.6)
            api_calls = [r for r in browser.network_responses if "/api/v1/" in r["url"]]
            self.assertTrue(any(r["status"] == 200 for r in api_calls), f"Expected HTTP 200 vision API call: {api_calls}")
            browser.assert_no_errors()

    def test_f13_t1_04_file_upload_medicine_and_currency_render_results(self):
        med_jpeg = make_synthetic_jpeg_bytes(
            frame_bgr=make_synthetic_bgr_frame(text_lines=["Amlodipine 5mg", "HSD: 12/2028"])
        )
        cur_jpeg = make_synthetic_jpeg_bytes(frame_bgr=make_synthetic_vnd_note(100000))
        with tempfile.TemporaryDirectory() as tmp:
            med_path = Path(tmp) / "med_box.jpg"
            cur_path = Path(tmp) / "vnd_100k.jpg"
            med_path.write_bytes(med_jpeg)
            cur_path.write_bytes(cur_jpeg)

            with EdgeCDPBrowser() as browser:
                browser.goto(self.server.base_url + "/")
                browser.click('.tab-btn[data-tab="camera"]')

                browser.evaluate(_select_camera_mode_js(["medicine", "thuốc"]))
                browser.clear_telemetry()
                browser.upload_file('#tab-camera input[type="file"]', med_path)
                browser.evaluate(_click_camera_button_js(["phân tích", "kiểm tra", "gửi", "upload", "scan"]))
                browser.pump_events(1.0)
                med_calls = [r for r in browser.network_responses if "/api/v1/" in r["url"] and r["status"] == 200]
                self.assertGreaterEqual(len(med_calls), 1, "Expected 200 OK medicine API call after file upload")

                browser.evaluate(_select_camera_mode_js(["currency", "tiền", "vnd"]))
                browser.clear_telemetry()
                browser.upload_file('#tab-camera input[type="file"]', cur_path)
                browser.evaluate(_click_camera_button_js(["phân tích", "kiểm tra", "gửi", "upload", "scan"]))
                browser.pump_events(1.0)
                cur_calls = [r for r in browser.network_responses if "/api/v1/" in r["url"] and r["status"] == 200]
                self.assertGreaterEqual(len(cur_calls), 1, "Expected 200 OK currency API call after file upload")
                tab_text = browser.evaluate("document.querySelector('#tab-camera').innerText")
                self.assertGreater(len(str(tab_text).strip()), 20)
                browser.assert_no_errors()

    def test_f13_t1_05_file_upload_obstacles_mode_renders_distance_info(self):
        obs_jpeg = make_synthetic_jpeg_bytes(frame_bgr=make_composite_person_frame("center"))
        with tempfile.TemporaryDirectory() as tmp:
            obs_path = Path(tmp) / "obs.jpg"
            obs_path.write_bytes(obs_jpeg)
            with EdgeCDPBrowser() as browser:
                browser.goto(self.server.base_url + "/")
                browser.click('.tab-btn[data-tab="camera"]')
                browser.evaluate(_select_camera_mode_js(["obstacle", "vật cản", "depth"]))
                browser.clear_telemetry()
                browser.upload_file('#tab-camera input[type="file"]', obs_path)
                browser.evaluate(_click_camera_button_js(["phân tích", "kiểm tra", "gửi", "upload", "scan"]))
                browser.pump_events(1.2)
                obs_calls = [r for r in browser.network_responses if "/api/v1/" in r["url"] and r["status"] == 200]
                self.assertGreaterEqual(len(obs_calls), 1)
                browser.assert_no_errors()

    # --- Tier 2 ---
    def test_f13_t2_01_corrupt_file_upload_graceful_ui_no_5xx_or_exception(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_file = Path(tmp) / "corrupt.jpg"
            bad_file.write_bytes(b"THIS_IS_NOT_A_VALID_JPEG_IMAGE")
            with EdgeCDPBrowser() as browser:
                browser.goto(self.server.base_url + "/")
                browser.click('.tab-btn[data-tab="camera"]')
                browser.evaluate(_select_camera_mode_js(["medicine", "thuốc"]))
                browser.upload_file('#tab-camera input[type="file"]', bad_file)
                browser.evaluate(_click_camera_button_js(["phân tích", "kiểm tra", "gửi", "upload", "scan"]))
                browser.pump_events(0.8)
                self.assertEqual(browser.exceptions, [])
                self.assertEqual(browser.http_5xx_responses, [])

    def test_f13_t2_02_capture_before_camera_start_no_crash_or_5xx(self):
        with EdgeCDPBrowser() as browser:
            browser.goto(self.server.base_url + "/")
            browser.click('.tab-btn[data-tab="camera"]')
            browser.evaluate(_click_camera_button_js(["chụp", "capture", "phân tích", "kiểm tra", "scan"]))
            browser.pump_events(0.4)
            self.assertEqual(browser.exceptions, [])
            self.assertEqual(browser.http_5xx_responses, [])

    def test_f13_t2_03_stop_camera_releases_media_tracks(self):
        with EdgeCDPBrowser() as browser:
            browser.goto(self.server.base_url + "/")
            browser.click('.tab-btn[data-tab="camera"]')
            self.assertTrue(browser.evaluate(_click_camera_button_js(["bật camera", "start", "mở camera", "webcam"])))
            browser.wait_for(
                "(() => { const v = document.querySelector('#tab-camera video'); "
                "return v && v.srcObject && v.srcObject.getVideoTracks().length >= 1; })()",
                timeout=8.0,
            )
            stopped = browser.evaluate(_click_camera_button_js(["tắt", "dừng", "stop"]))
            self.assertTrue(stopped, "Expected Stop Camera button inside `#tab-camera`")
            browser.pump_events(0.3)
            released = browser.evaluate(
                "(() => { const v = document.querySelector('#tab-camera video'); "
                "if (!v || !v.srcObject) return true; "
                "return v.srcObject.getVideoTracks().every(t => t.readyState === 'ended'); })()"
            )
            self.assertTrue(released)
            browser.assert_no_errors()

    def test_f13_t2_04_mobile_viewport_camera_tab_accessible_no_errors(self):
        with EdgeCDPBrowser(viewport=(390, 844)) as browser:
            browser.goto(self.server.base_url + "/")
            browser.click('.tab-btn[data-tab="camera"]')
            dom = browser.evaluate(_CAMERA_DOM_JS)
            self.assertTrue(dom.get("exists") and dom.get("active"))
            browser.assert_no_errors()

    def test_f13_t2_05_edge_cdp_browser_fake_webcam_and_temp_cleanup_self_check(self):
        before = set(glob.glob(str(Path(tempfile.gettempdir()) / "echocaree_edge_cdp_*")))
        with EdgeCDPBrowser() as browser:
            browser.set_fake_webcam_jpeg(make_synthetic_jpeg_bytes(width=320, height=240))
            browser.goto(self.server.base_url + "/")
            gum_info = browser.evaluate(
                """(async () => {
                    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
                    const v = document.createElement('video');
                    v.muted = true;
                    v.srcObject = stream;
                    await v.play();
                    return { tracks: stream.getVideoTracks().length, w: v.videoWidth, h: v.videoHeight };
                })()""",
                await_promise=True,
            )
            self.assertEqual(gum_info["tracks"], 1)
            self.assertGreater(gum_info["w"], 0)
            browser.assert_no_errors()
        after = set(glob.glob(str(Path(tempfile.gettempdir()) / "echocaree_edge_cdp_*")))
        self.assertEqual(after - before, set(), f"Stray Edge temp dirs leaked: {after - before}")


# =============================================================================
# Tier 3: 3 Cross-Feature Pairwise Tests for R2 (F12 + F13 + Core)
# =============================================================================
class TestR2Tier3PairwiseInteractions(_R2LiveServerMixin):
    """Tier 3: 3 Pairwise interactions for R2 Vision API & Camera Tab."""

    def test_r2_t3_01_camera_medicine_scan_syncs_dashboard_logs(self):
        med_jpeg = make_synthetic_jpeg_bytes(
            frame_bgr=make_synthetic_bgr_frame(text_lines=["Amlodipine 5mg", "HSD: 12/2028"])
        )
        with tempfile.TemporaryDirectory() as tmp:
            med_path = Path(tmp) / "med.jpg"
            med_path.write_bytes(med_jpeg)
            with EdgeCDPBrowser() as browser:
                browser.goto(self.server.base_url + "/")
                browser.click('.tab-btn[data-tab="camera"]')
                browser.evaluate(_select_camera_mode_js(["medicine", "thuốc"]))
                browser.upload_file('#tab-camera input[type="file"]', med_path)
                browser.evaluate(_click_camera_button_js(["phân tích", "kiểm tra", "gửi", "upload", "scan"]))
                browser.pump_events(1.2)
                browser.assert_no_errors()

        with self.server.http_client() as client:
            dash = client.get("/api/v1/caregiver/dashboard").json()
        self.assertGreaterEqual(len(dash.get("medicine_logs", [])), 1)

    def test_r2_t3_02_camera_tab_active_while_ws_caregiver_shows_sos_banner(self):
        with EdgeCDPBrowser() as browser:
            browser.goto(self.server.base_url + "/")
            browser.wait_for(
                "document.querySelector('#connectionBadge')?.innerText?.includes('Live')",
                timeout=8.0,
            )
            browser.click('.tab-btn[data-tab="camera"]')
            with self.server.http_client() as client:
                client.post("/api/v1/sos/trigger", json={"reason": "R2 Camera SOS test", "lat": 21.0285, "lng": 105.8542})
            browser.wait_for("!document.querySelector('#sosBanner').classList.contains('hidden')", timeout=6.0)
            browser.click("#btnSosCancel")
            browser.wait_for("document.querySelector('#sosBanner').classList.contains('hidden')", timeout=6.0)
            browser.assert_no_errors()

    def test_r2_t3_03_rest_json_base64_and_multipart_parity(self):
        jpeg = make_synthetic_jpeg_bytes(frame_bgr=make_synthetic_vnd_note(200000))
        path = _resolve_vision_endpoint(self.openapi, ["/api/v1/vision/currency"])
        b64 = base64.b64encode(jpeg).decode("ascii")
        with self.server.http_client(timeout=30.0) as client:
            r_json = client.post(path, json={"image_base64": b64})
            self.assertEqual(r_json.status_code, 200)
            if _endpoint_supports_multipart(self.openapi, path):
                r_mp = client.post(path, files={"file": ("note.jpg", jpeg, "image/jpeg")})
                self.assertEqual(r_mp.status_code, 200)
                self.assertEqual(r_json.json().get("denomination_vnd"), r_mp.json().get("denomination_vnd"))


# =============================================================================
# Tier 4: 2 Real-World Caregiver Browser Journeys
# =============================================================================
class TestR2Tier4CaregiverJourneys(_R2LiveServerMixin):
    """Tier 4: 2 Realistic Vietnamese Caregiver Dashboard Camera Journeys."""

    def test_r2_t4_01_full_caregiver_camera_dashboard_journey(self):
        obs_jpeg = make_synthetic_jpeg_bytes(frame_bgr=make_composite_person_frame("center"))
        vnd_jpeg = make_synthetic_jpeg_bytes(frame_bgr=make_synthetic_vnd_note(500000))
        med_jpeg = make_synthetic_jpeg_bytes(
            frame_bgr=make_synthetic_bgr_frame(text_lines=["Amlodipine 5mg", "HSD: 12/2028"])
        )
        with tempfile.TemporaryDirectory() as tmp:
            vnd_path = Path(tmp) / "500k.jpg"
            med_path = Path(tmp) / "med.jpg"
            vnd_path.write_bytes(vnd_jpeg)
            med_path.write_bytes(med_jpeg)

            with EdgeCDPBrowser() as browser:
                browser.set_fake_webcam_jpeg(obs_jpeg)
                browser.goto(self.server.base_url + "/")
                browser.wait_for("document.querySelector('#connectionBadge')?.innerText?.includes('Live')", timeout=8.0)

                # Switch to Camera tab -> Webcam Obstacle Capture
                browser.click('.tab-btn[data-tab="camera"]')
                browser.evaluate(_select_camera_mode_js(["obstacle", "vật cản", "depth"]))
                browser.evaluate(_click_camera_button_js(["bật camera", "start", "mở camera", "webcam"]))
                browser.wait_for(
                    "(() => { const v = document.querySelector('#tab-camera video'); "
                    "return v && v.srcObject && v.videoWidth > 0; })()",
                    timeout=8.0,
                )
                browser.evaluate(_click_camera_button_js(["chụp", "capture", "phân tích", "kiểm tra", "scan"]))
                browser.pump_events(1.0)
                browser.evaluate(_click_camera_button_js(["tắt", "dừng", "stop"]))

                # Upload VND note & medicine box
                browser.evaluate(_select_camera_mode_js(["currency", "tiền", "vnd"]))
                browser.upload_file('#tab-camera input[type="file"]', vnd_path)
                browser.evaluate(_click_camera_button_js(["phân tích", "kiểm tra", "gửi", "upload", "scan"]))
                browser.pump_events(1.0)

                browser.evaluate(_select_camera_mode_js(["medicine", "thuốc"]))
                browser.upload_file('#tab-camera input[type="file"]', med_path)
                browser.evaluate(_click_camera_button_js(["phân tích", "kiểm tra", "gửi", "upload", "scan"]))
                browser.pump_events(1.0)

                # Switch back to Overview & Medicine tabs
                browser.click('.tab-btn[data-tab="medicine"]')
                browser.click('.tab-btn[data-tab="overview"]')
                browser.pump_events(0.4)
                browser.assert_no_errors()

    def test_r2_t4_02_corrupt_upload_recovery_journey(self):
        good_med = make_synthetic_jpeg_bytes(
            frame_bgr=make_synthetic_bgr_frame(text_lines=["Amlodipine 5mg", "HSD: 12/2028"])
        )
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "bad.txt"
            good_path = Path(tmp) / "good.jpg"
            bad_path.write_text("not an image", encoding="utf-8")
            good_path.write_bytes(good_med)

            with EdgeCDPBrowser() as browser:
                browser.goto(self.server.base_url + "/")
                browser.click('.tab-btn[data-tab="camera"]')
                browser.evaluate(_select_camera_mode_js(["medicine", "thuốc"]))
                browser.upload_file('#tab-camera input[type="file"]', bad_path)
                browser.evaluate(_click_camera_button_js(["phân tích", "kiểm tra", "gửi", "upload", "scan"]))
                browser.pump_events(0.7)
                self.assertEqual(browser.exceptions, [])
                self.assertEqual(browser.http_5xx_responses, [])

                browser.clear_telemetry()
                browser.upload_file('#tab-camera input[type="file"]', good_path)
                browser.evaluate(_click_camera_button_js(["phân tích", "kiểm tra", "gửi", "upload", "scan"]))
                browser.pump_events(1.0)
                ok_calls = [r for r in browser.network_responses if "/api/v1/" in r["url"] and r["status"] == 200]
                self.assertGreaterEqual(len(ok_calls), 1)
                browser.assert_no_errors()
