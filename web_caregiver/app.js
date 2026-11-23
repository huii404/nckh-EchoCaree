const API_BASE = window.location.protocol.startsWith("http") ? "" : "http://127.0.0.1:8000";

let currentState = null;
let recentWsLogs = [];
let isBackendConnected = false;
let sosPollInterval = null;
let caregiverSocket = null;

function updateConnectionBadge(connected, isDemoData = true, source = "API") {
  const badge = document.getElementById("connectionBadge");
  if (!badge) return;
  if (!connected) {
    badge.textContent = "Mất kết nối FastAPI";
    badge.className = "badge badge-danger";
    return;
  }
  badge.textContent = isDemoData ? `Kết nối • Dữ liệu mô phỏng (${source})` : `Kết nối • Đang nhận dữ liệu (${source})`;
  badge.className = isDemoData ? "badge badge-warn" : "badge badge-safe";
}

// Điều hướng Tab gọn gàng
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    const target = document.getElementById(`tab-${btn.dataset.tab}`);
    if (target) target.classList.add("active");
    if (btn.dataset.tab === "logs") fetchRecentLogs();
    if (btn.dataset.tab === "camera" && window.performance && typeof window.performance.clearResourceTimings === "function") {
      window.performance.clearResourceTimings();
    }
  });
});

async function fetchDashboard() {
  try {
    const res = await fetch(`${API_BASE}/api/v1/caregiver/dashboard`);
    if (!res.ok) throw new Error("API error");
    currentState = await res.json();
    isBackendConnected = true;
    updateConnectionBadge(true, currentState.is_demo_data, "API");
  } catch {
    isBackendConnected = false;
    updateConnectionBadge(false);
  }
  syncSosPolling();
  renderAll();
}

async function fetchRecentLogs() {
  if (!isBackendConnected) return;
  try {
    const res = await fetch(`${API_BASE}/api/v1/logs/recent?limit=30`);
    if (!res.ok) return;
    const data = await res.json();
    recentWsLogs = data.logs || [];
    renderWsLogs();
  } catch {
    // Bỏ qua nếu offline
  }
}

function connectCaregiverWebSocket() {
  if (!window.location.protocol.startsWith("http")) return;
  const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${wsProto}//${window.location.host}/ws/caregiver`;

  try {
    caregiverSocket = new WebSocket(wsUrl);
    caregiverSocket.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        if (msg.event === "DASHBOARD_UPDATE" && msg.data) {
          currentState = msg.data;
          isBackendConnected = true;
          updateConnectionBadge(true, currentState.is_demo_data, "WebSocket");
          syncSosPolling();
          renderAll();
          if (document.getElementById("tab-logs").classList.contains("active")) {
            fetchRecentLogs();
          }
        }
      } catch {
        // Bỏ qua frame lỗi
      }
    };
    caregiverSocket.onclose = () => {
      caregiverSocket = null;
      setTimeout(connectCaregiverWebSocket, 3000);
    };
  } catch {
    caregiverSocket = null;
  }
}

function syncSosPolling() {
  const isVerifying = currentState?.sos_state?.status === "VERIFYING";
  if (isVerifying && !sosPollInterval) {
    sosPollInterval = setInterval(fetchDashboard, 1000);
  } else if (!isVerifying && sosPollInterval) {
    clearInterval(sosPollInterval);
    sosPollInterval = null;
  }
}

function renderAll() {
  if (!currentState) {
    document.getElementById("kpiStatus").textContent = "Chưa kết nối";
    document.getElementById("kpiStatus").className = "kpi-value status-danger";
    document.getElementById("kpiStatusSub").textContent = "Hãy bật uvicorn server để nạp dữ liệu động từ JSON.";
    return;
  }
  renderKPIs();
  renderLifestyleChart();
  renderProfileAndGPS();
  renderMedicineSection();
  renderAlerts();
  renderSosBanner();
}

function renderKPIs() {
  const life = currentState.latest_lifestyle || {};
  const steps = currentState.step_counter?.total_steps ?? 0;
  const dist = Number(life.distance_km ?? 0).toFixed(2);
  const medRate = Math.round((life.medication_adherence_rate ?? 1.0) * 100);

  const kpiStatus = document.getElementById("kpiStatus");
  const hasSos = Boolean(currentState.sos_state);
  if (!isBackendConnected) {
    kpiStatus.textContent = "Mất kết nối";
    kpiStatus.className = "kpi-value status-danger";
  } else if (hasSos) {
    kpiStatus.textContent = currentState.sos_state.status === "ESCALATED" ? "KHẨN CẤP SOS" : "Đang xác minh";
    kpiStatus.className = "kpi-value status-danger";
  } else if (life.has_anomaly) {
    kpiStatus.textContent = "Cần hỏi thăm";
    kpiStatus.className = "kpi-value status-warn";
  } else if (life.severity === "REMINDER") {
    kpiStatus.textContent = "Nhắc nhở";
    kpiStatus.className = "kpi-value status-warn";
  } else {
    kpiStatus.textContent = "Bình thường";
    kpiStatus.className = "kpi-value status-safe";
  }

  const timeText = life.timestamp ? new Date(life.timestamp).toLocaleTimeString("vi-VN") : "--:--";
  document.getElementById("kpiStatusSub").textContent = `Cập nhật ${timeText}`;

  const mapEl = document.getElementById("kpiMapStatus");
  const mapSubEl = document.getElementById("kpiMapSub");
  const mapStatus = currentState.map_status;
  if (mapEl && mapSubEl) {
    if (!mapStatus) {
      mapEl.textContent = "--";
      mapEl.className = "kpi-value";
      mapSubEl.textContent = "Chưa có thông tin map";
    } else if (mapStatus.valid) {
      mapEl.textContent = "Hợp lệ";
      mapEl.className = "kpi-value status-safe";
      const bounds = mapStatus.room_bounds ? `${mapStatus.room_bounds[0]}×${mapStatus.room_bounds[1]}m` : "--";
      mapSubEl.textContent = `Phòng ${bounds} • ${mapStatus.landmark_count ?? 0} mốc cố định`;
    } else {
      mapEl.textContent = "Lỗi Map";
      mapEl.className = "kpi-value status-danger";
      mapSubEl.textContent = (mapStatus.errors && mapStatus.errors[0]) || "Schema JSON không hợp lệ";
    }
  }

  const freshEl = document.getElementById("kpiFreshness");
  const freshSubEl = document.getElementById("kpiFreshnessSub");
  const freshness = currentState.device_freshness || {};
  if (freshEl && freshSubEl) {
    const lastCam = freshness.last_camera_frame_at;
    if (!lastCam) {
      freshEl.textContent = currentState.is_demo_data ? "Chế độ Demo" : "Chưa có stream";
      freshEl.className = "kpi-value status-warn";
      freshSubEl.textContent = "Chưa nhận khung hình camera";
    } else {
      const ageSec = Math.max(0, Math.round((Date.now() - new Date(lastCam).getTime()) / 1000));
      if (ageSec > 30) {
        freshEl.textContent = "Dữ liệu cũ";
        freshEl.className = "kpi-value status-warn";
        freshSubEl.textContent = `Khung hình cuối: ${ageSec}s trước`;
      } else {
        freshEl.textContent = "Đang nhận";
        freshEl.className = "kpi-value status-safe";
        freshSubEl.textContent = `Camera vừa gửi (${ageSec}s trước)`;
      }
    }
  }

  document.getElementById("kpiMedRate").textContent = `${medRate}%`;
  const dangerMeds = (currentState.recent_medicine_logs || []).filter(
    (m) => m.status === "DANGER_ALLERGY" || m.status === "EXPIRED" || m.status === "NEEDS_VERIFICATION"
  ).length;
  document.getElementById("kpiMedSub").textContent = `${dangerMeds} cần lưu ý`;
}

function renderLifestyleChart() {
  const container = document.getElementById("lifestyleChart");
  if (!container) return;
  const history = currentState.lifestyle_history_7d || [];
  if (!history.length) {
    container.innerHTML = "<p class='card-desc'>Chưa có dữ liệu lịch sử 7 ngày.</p>";
    return;
  }
  const maxVal = Math.max(3.0, ...history.map((d) => d.distance_km));
  const width = 560;
  const height = 200;
  const padBottom = 28;
  const chartH = height - padBottom - 16;
  const barW = 42;
  const gap = (width - history.length * barW) / (history.length + 1);
  const goalY = 16 + chartH - (2.0 / maxVal) * chartH;

  let barsSvg = "";
  history.forEach((item, idx) => {
    const barH = Math.max(4, (item.distance_km / maxVal) * chartH);
    const x = gap + idx * (barW + gap);
    const y = 16 + chartH - barH;
    const fill = item.anomaly ? "#d97706" : "#2563eb";
    barsSvg += `
      <g>
        <rect x="${x}" y="${y}" width="${barW}" height="${barH}" rx="6" fill="${fill}" />
        <text x="${x + barW / 2}" y="${y - 5}" text-anchor="middle" font-size="11" fill="#334155" font-weight="600">${item.distance_km.toFixed(1)}</text>
        <text x="${x + barW / 2}" y="${height - 8}" text-anchor="middle" font-size="12" fill="#64748b">${item.day}</text>
      </g>
    `;
  });

  container.innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" width="100%" height="210" role="img">
      <line x1="0" y1="${goalY}" x2="${width}" y2="${goalY}" stroke="#16a34a" stroke-width="2" stroke-dasharray="6 4" />
      ${barsSvg}
    </svg>
  `;
}

function renderProfileAndGPS() {
  const user = currentState.user_profile || {};
  const conditions = (user.chronic_conditions || []).join(", ") || "Không";
  const allergies = (user.allergies || []).join(", ") || "Không";

  document.getElementById("medicalProfileBox").innerHTML = `
    <div><strong>Họ tên:</strong> ${user.full_name || "N/A"}</div>
    <div><strong>Tuổi / Nhóm máu:</strong> ${user.age || "--"} / <span class="badge badge-danger">${user.blood_type || "?"}</span></div>
    <div><strong>Bệnh nền:</strong> ${conditions}</div>
    <div><strong>Dị ứng:</strong> <strong style="color: var(--danger)">${allergies}</strong></div>
  `;

  const loc = currentState.latest_location;
  const gpsCoordsEl = document.getElementById("gpsCoords");
  const gpsLinkEl = document.getElementById("gpsMapLink");
  if (loc && typeof loc.lat === "number" && typeof loc.lng === "number") {
    gpsCoordsEl.textContent = `${loc.lat.toFixed(5)}, ${loc.lng.toFixed(5)}`;
    gpsLinkEl.href = `https://maps.google.com/?q=${loc.lat},${loc.lng}`;
    gpsLinkEl.classList.remove("hidden");
  } else {
    gpsCoordsEl.textContent = "Chưa có tín hiệu GPS từ thiết bị";
    gpsLinkEl.classList.add("hidden");
  }

  const contacts = currentState.emergency_contacts_priority || [];
  document.getElementById("contactsList").innerHTML = contacts
    .map(
      (c) => `
      <div class="list-item">
        <div class="list-item-main">
          <strong>Ưu tiên ${c.priority}: ${c.name}</strong>
          <span class="list-item-sub">${c.phone}</span>
        </div>
        <span class="badge badge-neutral">Sẵn sàng</span>
      </div>
    `
    )
    .join("");
}

function renderMedicineSection() {
  const meds = currentState.user_profile?.current_medications || [];
  document.getElementById("medScheduleList").innerHTML = meds
    .map(
      (m) => `
      <div class="list-item">
        <div class="list-item-main">
          <strong>${m.name}</strong>
          <span class="list-item-sub">${m.dosage} • Giờ: ${(m.schedule || []).join(", ")}</span>
        </div>
        <span class="badge badge-safe">Theo đơn</span>
      </div>
    `
    )
    .join("");

  const logs = [...(currentState.recent_medicine_logs || [])].reverse();
  const statusMap = {
    SAFE: { label: "An toàn", cls: "badge-safe" },
    DANGER_ALLERGY: { label: "DỊ ỨNG!", cls: "badge-danger" },
    EXPIRED: { label: "Hết hạn", cls: "badge-danger" },
    NEEDS_VERIFICATION: { label: "Cần xác minh", cls: "badge-warn" },
    UNLISTED: { label: "Ngoài đơn", cls: "badge-warn" },
  };

  document.getElementById("medLogsList").innerHTML =
    logs
      .map((log) => {
        const badge = statusMap[log.status] || { label: log.status, cls: "badge-neutral" };
        return `
        <div class="list-item">
          <div class="list-item-main">
            <strong>${log.medicine_name}</strong>
            <span class="list-item-sub">${log.voice_prompt || ""}</span>
          </div>
          <span class="badge ${badge.cls}">${badge.label}</span>
        </div>
      `;
      })
      .join("") || `<div class="list-item">Chưa có lượt quét thuốc nào.</div>`;
}

async function acknowledgeAlert(eventId) {
  if (!eventId) return;
  await sendAction(`/api/v1/alerts/${encodeURIComponent(eventId)}/ack`, { actor: "Caregiver" });
}
window.acknowledgeAlert = acknowledgeAlert;

function renderAlerts() {
  const alerts = [...(currentState.recent_alerts || [])].reverse();
  const html =
    alerts
      .map((a) => {
        const isStr = typeof a === "string";
        const text = isStr ? a : a.message;
        const level = isStr ? "warn" : a.level || "neutral";
        const severityLabel = isStr ? "WARNING" : (a.severity || level.toUpperCase());
        const cls =
          level === "danger"
            ? "badge-danger"
            : level === "warn"
            ? "badge-warn"
            : level === "safe"
            ? "badge-safe"
            : "badge-neutral";
        const demoTag = !isStr && a.is_demo ? `<span class="badge badge-neutral">DEMO</span> ` : "";
        const sourceTag = !isStr && a.source ? ` • Nguồn: ${a.source}` : "";
        const ackBlock =
          !isStr && a.event_id
            ? a.acknowledged
              ? `<span class="badge badge-safe">Đã xác nhận</span>`
              : `<button class="btn btn-secondary btn-sm" type="button" onclick="acknowledgeAlert('${a.event_id}')">Xác nhận</button>`
            : "";
        return `
        <div class="list-item">
          <div class="list-item-main">
            <span>${demoTag}${text}</span>
            <span class="list-item-sub">${(isStr ? "" : a.time) || "Vừa xong"}${sourceTag}</span>
          </div>
          <div style="display:flex;align-items:center;gap:6px;">
            ${ackBlock}
            <span class="badge ${cls}">${severityLabel}</span>
          </div>
        </div>
      `;
      })
      .join("") || `<div class="list-item">Chưa có cảnh báo nào được ghi nhận.</div>`;

  document.getElementById("alertsList").innerHTML = html;
  document.getElementById("overviewAlertsList").innerHTML =
    alerts.length > 0 ? html : `<div class="list-item">Hệ thống chưa ghi nhận cảnh báo bất thường.</div>`;
}

function renderWsLogs() {
  const box = document.getElementById("wsLogsList");
  const list = [...recentWsLogs].reverse();
  box.innerHTML =
    list
      .map((item) => {
        const ev = item.response?.event || "LOG";
        const cls = ev === "SOS_VERIFY" ? "badge-danger" : ev === "INVALID_PAYLOAD" ? "badge-warn" : "badge-safe";
        const time = item.logged_at ? new Date(item.logged_at).toLocaleTimeString("vi-VN") : "";
        return `
        <div class="list-item">
          <div class="list-item-main">
            <strong>${item.channel} • ${ev}</strong>
            <span class="list-item-sub">${time} • ${JSON.stringify(item.payload)}</span>
          </div>
          <span class="badge ${cls}">${ev}</span>
        </div>
      `;
      })
      .join("") || `<div class="list-item">Chưa có log WebSocket nào được lưu hôm nay.</div>`;
}

function renderSosBanner() {
  const banner = document.getElementById("sosBanner");
  const sos = currentState.sos_state;
  if (!sos) {
    banner.classList.add("hidden");
    return;
  }
  banner.classList.remove("hidden");
  const startedAt = sos.started_at ? new Date(sos.started_at).toLocaleTimeString("vi-VN") : null;
  const statusText = sos.status === "ESCALATED" ? "Đã leo thang" : "Đang chờ xác nhận an toàn";
  document.getElementById("sosBannerTitle").textContent =
    sos.status === "ESCALATED"
      ? `ĐÃ LEO THANG KHẨN CẤP: ${sos.trigger_reason}`
      : `CHỜ XÁC MINH SOS: ${sos.trigger_reason}`;
  document.getElementById("sosBannerDesc").textContent =
    sos.status === "ESCALATED"
      ? `${statusText}${startedAt ? ` • Bắt đầu lúc ${startedAt}` : ""}. Đã ghi nhận tại Backend; kiểm tra trạng thái gửi cảnh báo trong nhật ký.`
      : `${sos.prompt || "Đang đếm ngược xác minh..."}${startedAt ? ` Bắt đầu lúc ${startedAt}.` : ""}`;
  document.getElementById("sosTimer").textContent =
    sos.status === "ESCALATED" ? "SOS!" : `${sos.remaining_sec ?? sos.timeout_sec ?? 20}s`;
  document.getElementById("btnSosEscalate").classList.toggle("hidden", sos.status === "ESCALATED");
  document.getElementById("btnSosCancel").classList.toggle("hidden", sos.status === "ESCALATED");
}

async function sendAction(path, payload = {}) {
  try {
    const res = await fetch(`${API_BASE}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error("Request failed");
    await fetchDashboard();
    if (document.getElementById("tab-logs").classList.contains("active")) {
      await fetchRecentLogs();
    }
  } catch {
    alert("Không kết nối được tới Backend FastAPI! Hãy chạy uvicorn trước khi thao tác.");
  }
}

// Event Listeners
document.getElementById("refreshBtn").addEventListener("click", () => {
  fetchDashboard();
  fetchRecentLogs();
});
document.getElementById("btnReloadLogs").addEventListener("click", fetchRecentLogs);
document.getElementById("btnResetDemo").addEventListener("click", () => sendAction("/api/v1/demo/reset"));
document.getElementById("btnSosCancel").addEventListener("click", () => {
  ttsDispatcher.cancel();
  sendAction("/api/v1/sos/cancel");
});
document.getElementById("btnSosEscalate").addEventListener("click", () => sendAction("/api/v1/sos/escalate", { force: true }));
document.getElementById("btnRemindMed").addEventListener("click", () =>
  sendAction("/api/v1/medicine/remind", { medicine_name: "Amlodipine 5mg" })
);

document.getElementById("simAllergyMed")?.addEventListener("click", () => {
  sendAction("/api/v1/medicine/scan", {
    ocr_lines: ["Penicillin V 500mg", "HSD: 10/2027"],
    ocr_confidence: 0.95,
  });
});

document.getElementById("simFallSos")?.addEventListener("click", () => {
  ttsDispatcher.speak("Cảnh báo khẩn cấp! Đang xác minh trợ giúp SOS.", "critical");
  sendAction("/api/v1/sos/trigger", {
    reason: "Diễn tập kích hoạt SOS khẩn cấp (Demo)",
    lat: 21.0285,
    lng: 105.8542,
  });
});

// --- Smart Speech Dispatcher (Chống xung đột, ngắt lời khẩn cấp & khử lặp TTS) ---
class SmartSpeechDispatcher {
  constructor() {
    this.lastSpokenText = "";
    this.lastSpokenTime = 0;
    this.cooldownMs = 3500;
    this.activeUtterance = null;
  }

  speak(text, priority = "info") {
    if (!text || typeof window === "undefined" || !("speechSynthesis" in window)) return;
    const clean = String(text).trim();
    if (!clean) return;

    const now = Date.now();
    const isCritical = priority === "critical" || priority === "danger";

    if (!isCritical && clean === this.lastSpokenText && (now - this.lastSpokenTime) < this.cooldownMs) {
      return;
    }

    if (isCritical) {
      try {
        window.speechSynthesis.cancel();
      } catch {}
    } else if (window.speechSynthesis.speaking) {
      return;
    }

    this.lastSpokenText = clean;
    this.lastSpokenTime = now;

    try {
      const utt = new SpeechSynthesisUtterance(clean);
      utt.lang = "vi-VN";
      utt.rate = 1.05;
      this.activeUtterance = utt;
      window._activeSpeechUtterance = utt;

      utt.onend = () => {
        this.activeUtterance = null;
        window._activeSpeechUtterance = null;
      };
      utt.onerror = () => {
        this.activeUtterance = null;
        window._activeSpeechUtterance = null;
      };

      window.speechSynthesis.speak(utt);
    } catch {}
  }

  cancel() {
    try {
      if (window.speechSynthesis) window.speechSynthesis.cancel();
    } catch {}
    this.lastSpokenText = "";
    this.lastSpokenTime = 0;
    this.activeUtterance = null;
  }
}

const ttsDispatcher = new SmartSpeechDispatcher();

// --- Camera AI & Vision Test Handler ---
let cameraStream = null;
let autoPerceptionTimer = null;
let isAnalyzingFrame = false;

const videoEl = document.getElementById("cameraVideo");
const canvasEl = document.getElementById("cameraCanvas");
const overlayCanvasEl = document.getElementById("cameraOverlayCanvas");
const taskSelectEl = document.getElementById("cameraTaskSelect");
const statusBadgeEl = document.getElementById("cameraStatusBadge");
const resultBoxEl = document.getElementById("cameraResultBox");

function getVisionEndpoint(mode) {
  const m = (mode || taskSelectEl?.value || "auto").toLowerCase();
  if (m === "auto" || m.includes("tự động")) {
    return `${API_BASE}/api/v1/brain/process_frame?mode=auto`;
  }
  if (m.includes("obstacle") || m.includes("vật cản") || m.includes("depth")) {
    return `${API_BASE}/api/v1/vision/obstacles`;
  }
  if (m.includes("currency") || m.includes("tiền") || m.includes("vnd")) {
    return `${API_BASE}/api/v1/vision/currency`;
  }
  return `${API_BASE}/api/v1/vision/medicine`;
}

function updateTelemetryHud(telemetry, brainState) {
  if (telemetry) {
    const fpsEl = document.getElementById("telemetryFps");
    if (fpsEl) fpsEl.textContent = `${Number(telemetry.fps || 0).toFixed(1)} FPS`;

    const b = telemetry.breakdown || {};
    const gEl = document.getElementById("latGate");
    if (gEl) gEl.textContent = b.gatekeeper_ms ?? "--";
    const vEl = document.getElementById("latVis");
    if (vEl) vEl.textContent = b.vision_ms ?? "--";
    const dEl = document.getElementById("latDep");
    if (dEl) dEl.textContent = b.depth_ms ?? "--";
    const oEl = document.getElementById("latOcr");
    if (oEl) oEl.textContent = b.ocr_ms ?? "--";
    const tEl = document.getElementById("latTot");
    if (tEl) tEl.textContent = b.total_ms ?? telemetry.latency_ms ?? "--";
  }
  const stateEl = document.getElementById("telemetryBrainState");
  if (stateEl && brainState) {
    stateEl.textContent = brainState;
    if (brainState.includes("EMERGENCY") || brainState.includes("SOS")) {
      stateEl.className = "badge badge-danger";
    } else if (brainState.includes("MEDICINE")) {
      stateEl.className = "badge badge-safe";
    } else if (brainState.includes("CURRENCY")) {
      stateEl.className = "badge badge-warn";
    } else {
      stateEl.className = "badge badge-safe";
    }
  }
}

function drawOverlayBoxes(boxes) {
  if (!overlayCanvasEl) return;
  const ctx = overlayCanvasEl.getContext("2d");
  const cw = overlayCanvasEl.clientWidth || 320;
  const ch = overlayCanvasEl.clientHeight || 240;
  overlayCanvasEl.width = cw;
  overlayCanvasEl.height = ch;
  ctx.clearRect(0, 0, cw, ch);

  if (!boxes || !boxes.length) return;

  boxes.forEach((box) => {
    const bx = (box.x ?? 0.2) * cw;
    const by = (box.y ?? 0.2) * ch;
    const bw = (box.w ?? 0.6) * cw;
    const bh = (box.h ?? 0.6) * ch;
    const col = box.color || "#10b981";

    ctx.strokeStyle = col;
    ctx.lineWidth = 3;
    ctx.strokeRect(bx, by, bw, bh);

    if (box.label) {
      ctx.font = "bold 13px sans-serif";
      const text = box.label;
      const textWidth = ctx.measureText(text).width;
      ctx.fillStyle = col;
      ctx.fillRect(bx, Math.max(0, by - 22), textWidth + 8, 20);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(text, bx + 4, Math.max(14, by - 7));
    }
  });
}

function startAutoPerceptionLoop() {
  if (autoPerceptionTimer) clearInterval(autoPerceptionTimer);
  autoPerceptionTimer = setInterval(async () => {
    const chk = document.getElementById("chkAutoPerception");
    if (!chk || !chk.checked || !cameraStream || !videoEl || isAnalyzingFrame) return;
    if (!videoEl.videoWidth || !videoEl.videoHeight) return;

    isAnalyzingFrame = true;
    try {
      const w = Math.min(640, videoEl.videoWidth || 640);
      const h = Math.min(480, videoEl.videoHeight || 480);
      canvasEl.width = w;
      canvasEl.height = h;
      const ctx = canvasEl.getContext("2d");
      ctx.drawImage(videoEl, 0, 0, w, h);

      canvasEl.toBlob(async (blob) => {
        if (blob) {
          try {
            await sendVisionImage(blob, true);
          } finally {
            isAnalyzingFrame = false;
          }
        } else {
          isAnalyzingFrame = false;
        }
      }, "image/jpeg", 0.85);
    } catch {
      isAnalyzingFrame = false;
    }
  }, 1200);
}

function stopAutoPerceptionLoop() {
  if (autoPerceptionTimer) {
    clearInterval(autoPerceptionTimer);
    autoPerceptionTimer = null;
  }
  isAnalyzingFrame = false;
  if (overlayCanvasEl) {
    const ctx = overlayCanvasEl.getContext("2d");
    ctx.clearRect(0, 0, overlayCanvasEl.width, overlayCanvasEl.height);
  }
}

async function startCamera() {
  try {
    if (cameraStream) {
      cameraStream.getVideoTracks().forEach((t) => t.stop());
    }
    cameraStream = await navigator.mediaDevices.getUserMedia({ video: true });
    if (videoEl) {
      videoEl.style.display = "block";
      videoEl.srcObject = cameraStream;
      await videoEl.play().catch(() => {});
    }
    if (statusBadgeEl) {
      statusBadgeEl.textContent = "Camera đang bật";
      statusBadgeEl.className = "badge badge-safe";
    }
    startAutoPerceptionLoop();
  } catch (err) {
    if (statusBadgeEl) {
      statusBadgeEl.textContent = "Không thể mở camera";
      statusBadgeEl.className = "badge badge-danger";
    }
    if (resultBoxEl) {
      resultBoxEl.textContent = "Lỗi truy cập camera: " + (err.message || err);
    }
  }
}

function stopCamera() {
  stopAutoPerceptionLoop();
  if (cameraStream) {
    cameraStream.getVideoTracks().forEach((t) => t.stop());
    cameraStream = null;
  }
  if (videoEl) {
    videoEl.srcObject = null;
  }
  if (statusBadgeEl) {
    statusBadgeEl.textContent = "Camera đã tắt";
    statusBadgeEl.className = "badge badge-neutral";
  }
}

async function sendVisionImage(fileOrBlob, isAuto = false) {
  if (!fileOrBlob) {
    if (resultBoxEl) resultBoxEl.textContent = "Vui lòng chọn ảnh hoặc bật camera để chụp.";
    return;
  }
  const mode = taskSelectEl?.value || "auto";
  const url = getVisionEndpoint(mode);

  if (!isAuto && statusBadgeEl) {
    statusBadgeEl.textContent = "Đang phân tích...";
    statusBadgeEl.className = "badge badge-neutral";
  }

  const formData = new FormData();
  formData.append("file", fileOrBlob, fileOrBlob.name || "capture.jpg");

  try {
    const res = await fetch(url, {
      method: "POST",
      body: formData,
    });
    if (!res.ok) {
      const errText = await res.text().catch(() => "");
      if (statusBadgeEl) {
        statusBadgeEl.textContent = `Lỗi HTTP ${res.status}`;
        statusBadgeEl.className = "badge badge-danger";
      }
      if (resultBoxEl) {
        resultBoxEl.textContent = `Không thể xử lý ảnh (Mã lỗi ${res.status}): ${errText}`;
      }
      return;
    }
    const data = await res.json();
    renderVisionResult(data, mode);

    // Cập nhật Realtime Telemetry HUD & Bounding Boxes
    if (data.telemetry) {
      updateTelemetryHud(data.telemetry, data.brain_state);
    } else {
      const fallbackState = mode === "currency" ? "CURRENCY_SCAN" : (mode === "medicine" ? "MEDICINE_SCAN" : "NAV_OBSTACLES");
      updateTelemetryHud({
        fps: 0,
        latency_ms: data.latency_ms ?? "--",
        breakdown: { gatekeeper_ms: 0, vision_ms: data.latency_ms ?? "--", depth_ms: 0, ocr_ms: 0, total_ms: data.latency_ms ?? "--" },
      }, data.brain_state || fallbackState);
    }
    if (data.overlay?.boxes) {
      drawOverlayBoxes(data.overlay.boxes);
    } else if (data.objects) {
      const mapped = data.objects.map((o) => {
        const bbox = o.bbox || [0.2, 0.2, 0.5, 0.5];
        return {
          x: bbox[1],
          y: bbox[0],
          w: bbox[3] - bbox[1],
          h: bbox[2] - bbox[0],
          label: `${o.label_vi || o.label || 'Vật thể'}: ${Number(o.distance_m || 2).toFixed(1)}m`,
          color: (o.distance_m && o.distance_m < 1.0) ? "#ef4444" : "#10b981",
        };
      });
      drawOverlayBoxes(mapped);
    } else {
      drawOverlayBoxes([]);
    }

    // Đọc giọng nói trợ lý tự động qua SmartSpeechDispatcher
    if (data.voice_prompt) {
      const isDanger = (data.status === "DANGER_ALLERGY" || data.status === "EXPIRED" || (data.min_distance_m && data.min_distance_m < 0.8));
      ttsDispatcher.speak(data.voice_prompt, isDanger ? "danger" : "info");
    }

    if (mode === "medicine" || data.brain_state === "MEDICINE_SCAN") {
      fetchDashboard().catch(() => {});
    }
  } catch (err) {
    if (!isAuto && statusBadgeEl) {
      statusBadgeEl.textContent = "Lỗi kết nối";
      statusBadgeEl.className = "badge badge-danger";
    }
    if (!isAuto && resultBoxEl) {
      resultBoxEl.textContent = "Lỗi kết nối server: " + (err.message || err);
    }
  }
}

function renderVisionResult(data, mode) {
  if (!resultBoxEl) return;

  const isMed = data.brain_state === "MEDICINE_SCAN" || mode === "medicine";
  const isCur = data.brain_state === "CURRENCY_SCAN" || mode === "currency";
  const lines = [];

  if (isMed) {
    const d = data.details && Object.keys(data.details).length ? data.details : data;
    const medName = d.medicine_name || data.target_detected || "Chưa xác định rõ";
    const st = d.status || data.status || "NEEDS_VERIFICATION";
    const stMap = {
      SAFE: "AN TOÀN (Khớp hồ sơ)",
      DANGER_ALLERGY: "NGUY HIỂM — CẢNH BÁO DỊ ỨNG!",
      EXPIRED: "NGUY HIỂM — THUỐC ĐÃ HẾT HẠN!",
      NEEDS_VERIFICATION: "CẦN XÁC MINH LẠI (Ảnh mờ / thiếu thông tin)",
    };
    lines.push(`Thuốc nhận diện: ${medName}`);
    lines.push(`Trạng thái: ${stMap[st] || st}`);
    if (d.dosage) lines.push(`Hàm lượng: ${d.dosage}`);
    if (d.expiry_date) lines.push(`Hạn dùng: ${d.expiry_date}`);
    if (data.voice_prompt || d.voice_prompt) {
      lines.push("");
      lines.push(`Trợ lý ảo: ${data.voice_prompt || d.voice_prompt}`);
    }
  } else if (isCur) {
    const d = data.details && Object.keys(data.details).length ? data.details : data;
    const denom = d.denomination_vnd;
    if (denom) {
      const confPct = Math.round(Number(d.confidence || 0) * 100);
      lines.push(`Mệnh giá tiền: ${Number(denom).toLocaleString("vi-VN")} VNĐ (Độ tin cậy: ${confPct}%)`);
      if (d.ocr_digits) {
        lines.push(`Kiểm chứng chữ số OCR: ${d.agreement ? "Khớp" : "Không khớp"} (${Number(d.ocr_digits).toLocaleString("vi-VN")} đ)`);
      } else {
        lines.push("Kiểm chứng chữ số OCR: Chưa đọc được số mệnh giá rõ");
      }
    } else {
      lines.push("Kết quả nhận diện tiền: Chưa nhận diện được tờ tiền hợp lệ");
    }
    if (data.voice_prompt || d.voice_prompt) {
      lines.push("");
      lines.push(`Trợ lý ảo: ${data.voice_prompt || d.voice_prompt}`);
    }
  } else {
    const objs = data.objects || data.details?.objects || [];
    const dist = data.min_distance_m ?? data.details?.min_distance_m;
    const personCount = objs.filter((o) => String(o.label || "").toLowerCase() === "person").length;

    if (objs.length === 0) {
      lines.push("Lối đi thông thoáng, chưa phát hiện vật cản phía trước.");
    } else {
      let summary = `Phát hiện: ${objs.length} vật thể`;
      if (personCount > 0) summary += ` (trong đó có ${personCount} người)`;
      if (dist != null) summary += ` — Gần nhất: ${Number(dist).toFixed(2)} m`;
      lines.push(summary);
      lines.push("");
      objs.forEach((o, idx) => {
        const name = o.label_vi || o.label || "Vật thể";
        const dir = o.direction || "Giữa";
        const dVal = Number(o.distance_m ?? 2.0).toFixed(1);
        const warn = Number(dVal) < 1.0 ? " [NGUY HIỂM]" : (Number(dVal) < 1.8 ? " [Chú ý]" : "");
        lines.push(`${idx + 1}. ${name} — Vị trí: ${dir} | Khoảng cách: ${dVal} m${warn}`);
      });
    }
    if (data.voice_prompt) {
      lines.push("");
      lines.push(`Trợ lý ảo: ${data.voice_prompt}`);
    }
  }

  resultBoxEl.textContent = lines.join("\n");

  if (statusBadgeEl) {
    if (isMed) {
      const medName = data.medicine_name || data.target_detected || data.details?.medicine_name;
      const st = data.status || data.details?.status;
      if (st === "SAFE") {
        statusBadgeEl.textContent = `An toàn: ${medName || ""}`;
        statusBadgeEl.className = "badge badge-safe";
      } else if (st === "DANGER_ALLERGY" || st === "EXPIRED") {
        statusBadgeEl.textContent = `Nguy hiểm: ${st}`;
        statusBadgeEl.className = "badge badge-danger";
      } else {
        statusBadgeEl.textContent = `Phát hiện thuốc: ${medName || st || "Cần quét kỹ"}`;
        statusBadgeEl.className = "badge badge-warning";
      }
    } else if (isCur) {
      const denom = data.denomination_vnd || data.details?.denomination_vnd;
      if (denom) {
        statusBadgeEl.textContent = `Tiền VNĐ: ${Number(denom).toLocaleString("vi-VN")} đ`;
        statusBadgeEl.className = "badge badge-safe";
      } else {
        statusBadgeEl.textContent = "Không nhận diện được tờ tiền";
        statusBadgeEl.className = "badge badge-warning";
      }
    } else {
      const objs = data.objects || data.details?.objects || [];
      const dist = data.min_distance_m ?? data.details?.min_distance_m;
      statusBadgeEl.textContent = `Phát hiện ${objs.length} vật thể (Gần nhất: ${dist ?? "--"}m)`;
      statusBadgeEl.className = (dist && dist < 1.0) ? "badge badge-danger" : "badge badge-safe";
    }
  }
}

document.getElementById("btnStartCamera")?.addEventListener("click", startCamera);
document.getElementById("btnStopCamera")?.addEventListener("click", stopCamera);

fetchDashboard();
connectCaregiverWebSocket();
