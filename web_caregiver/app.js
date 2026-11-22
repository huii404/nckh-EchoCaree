const API_BASE = window.location.protocol.startsWith("http") ? "" : "http://127.0.0.1:8000";

let currentState = null;
let recentWsLogs = [];
let isBackendConnected = false;
let sosPollInterval = null;
let caregiverSocket = null;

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
  const badge = document.getElementById("connectionBadge");
  try {
    const res = await fetch(`${API_BASE}/api/v1/caregiver/dashboard`);
    if (!res.ok) throw new Error("API error");
    currentState = await res.json();
    isBackendConnected = true;
    badge.textContent = currentState.is_demo_data ? "Live Demo (FastAPI)" : "Live Data (JSON/WS)";
    badge.className = "badge badge-safe";
  } catch {
    isBackendConnected = false;
    badge.textContent = "Mất kết nối FastAPI";
    badge.className = "badge badge-danger";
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
          const badge = document.getElementById("connectionBadge");
          badge.textContent = currentState.is_demo_data ? "Live WS (FastAPI Mẫu)" : "Live WS (Cảm biến thật)";
          badge.className = "badge badge-safe";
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
  document.getElementById("kpiDistance").textContent = `${dist} km`;
  document.getElementById("kpiStepsSub").textContent = `${steps.toLocaleString("vi-VN")} bước`;

  const delay = life.wakeup_delay_min ?? 0;
  document.getElementById("kpiWakeup").textContent = life.actual_wakeup_time || "--:--";
  document.getElementById("kpiWakeupSub").textContent =
    delay > 45 ? `Trễ ${delay} phút` : `Lệch ${delay >= 0 ? "+" : ""}${delay} phút`;

  document.getElementById("kpiMedRate").textContent = `${medRate}%`;
  const dangerMeds = (currentState.recent_medicine_logs || []).filter(
    (m) => m.status === "DANGER_ALLERGY" || m.status === "EXPIRED" || m.status === "NEEDS_VERIFICATION"
  ).length;
  document.getElementById("kpiMedSub").textContent = `${dangerMeds} cần lưu ý`;

  const pyodBadge = document.getElementById("pyodBadge");
  const pyodStatus = life.pyod_status || "not_loaded";
  pyodBadge.textContent =
    pyodStatus === "not_loaded" ? "PyOD: Chưa nạp" : pyodStatus === "anomaly" ? "PyOD: Bất thường" : "PyOD: Bình thường";
  pyodBadge.className =
    pyodStatus === "not_loaded" ? "badge badge-neutral" : pyodStatus === "anomaly" ? "badge badge-warn" : "badge badge-safe";
}

function renderLifestyleChart() {
  const container = document.getElementById("lifestyleChart");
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

function renderAlerts() {
  const alerts = [...(currentState.recent_alerts || [])].reverse();
  const html =
    alerts
      .map((a) => {
        const text = typeof a === "string" ? a : a.message;
        const level = typeof a === "string" ? "warn" : a.level || "neutral";
        const cls =
          level === "danger"
            ? "badge-danger"
            : level === "warn"
            ? "badge-warn"
            : level === "safe"
            ? "badge-safe"
            : "badge-neutral";
        return `
        <div class="list-item">
          <div class="list-item-main">
            <span>${text}</span>
            <span class="list-item-sub">${a.time || "Vừa xong"}</span>
          </div>
          <span class="badge ${cls}">${level.toUpperCase()}</span>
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
  document.getElementById("sosBannerTitle").textContent =
    sos.status === "ESCALATED"
      ? `ĐÃ LEO THANG KHẨN CẤP: ${sos.trigger_reason}`
      : `CHỜ XÁC MINH SOS: ${sos.trigger_reason}`;
  document.getElementById("sosBannerDesc").textContent =
    sos.status === "ESCALATED"
      ? "Đã phát cảnh báo và ghi nhận leo thang SOS ở Backend."
      : sos.prompt || "Đang đếm ngược xác minh...";
  document.getElementById("sosTimer").textContent =
    sos.status === "ESCALATED" ? "SOS!" : `${sos.remaining_sec ?? sos.timeout_sec ?? 20}s`;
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
document.getElementById("btnSosCancel").addEventListener("click", () => sendAction("/api/v1/sos/cancel"));
document.getElementById("btnSosEscalate").addEventListener("click", () => sendAction("/api/v1/sos/escalate", { force: true }));
document.getElementById("btnRemindMed").addEventListener("click", () =>
  sendAction("/api/v1/medicine/remind", { medicine_name: "Amlodipine 5mg" })
);

document.getElementById("simWalk").addEventListener("click", () => {
  const newSteps = (currentState?.step_counter?.total_steps ?? 0) + 500;
  const newDist = Number(((newSteps * 0.65) / 1000).toFixed(2));
  sendAction("/api/v1/lifestyle/log", {
    distance_km: newDist,
    inactive_minutes: 5,
    actual_wakeup_time: "06:45",
    steps_override: newSteps,
  });
});

document.getElementById("simInactivity").addEventListener("click", () => {
  sendAction("/api/v1/lifestyle/log", {
    distance_km: currentState?.latest_lifestyle?.distance_km ?? 0,
    inactive_minutes: 190,
    actual_wakeup_time: "06:45",
  });
});

document.getElementById("simAllergyMed").addEventListener("click", () => {
  sendAction("/api/v1/medicine/scan", {
    ocr_lines: ["Penicillin V 500mg", "HSD: 10/2027"],
    ocr_confidence: 0.95,
  });
});

document.getElementById("simFallSos").addEventListener("click", () => {
  sendAction("/api/v1/sos/trigger", {
    reason: "Cảm biến gia tốc phát hiện va đập nghi té ngã (28.4 m/s²)",
    lat: 21.0285,
    lng: 105.8542,
  });
});

// --- Camera AI & Vision Test Handler ---
let cameraStream = null;

const videoEl = document.getElementById("cameraVideo");
const canvasEl = document.getElementById("cameraCanvas");
const fileInputEl = document.getElementById("cameraFileInput");
const taskSelectEl = document.getElementById("cameraTaskSelect");
const statusBadgeEl = document.getElementById("cameraStatusBadge");
const resultBoxEl = document.getElementById("cameraResultBox");

function getVisionEndpoint(mode) {
  const m = (mode || taskSelectEl?.value || "medicine").toLowerCase();
  if (m.includes("obstacle") || m.includes("vật cản") || m.includes("depth")) {
    return `${API_BASE}/api/v1/vision/obstacles`;
  }
  if (m.includes("currency") || m.includes("tiền") || m.includes("vnd")) {
    return `${API_BASE}/api/v1/vision/currency`;
  }
  return `${API_BASE}/api/v1/vision/medicine`;
}

async function startCamera() {
  try {
    if (cameraStream) {
      cameraStream.getVideoTracks().forEach((t) => t.stop());
    }
    cameraStream = await navigator.mediaDevices.getUserMedia({ video: true });
    if (videoEl) {
      videoEl.srcObject = cameraStream;
      await videoEl.play().catch(() => {});
    }
    if (statusBadgeEl) {
      statusBadgeEl.textContent = "Camera đang bật";
      statusBadgeEl.className = "badge badge-safe";
    }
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

async function sendVisionImage(fileOrBlob) {
  if (!fileOrBlob) {
    if (resultBoxEl) resultBoxEl.textContent = "Vui lòng chọn ảnh hoặc bật camera để chụp.";
    return;
  }
  const mode = taskSelectEl?.value || "medicine";
  const url = getVisionEndpoint(mode);

  if (statusBadgeEl) {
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
    // Đồng bộ dashboard logs nếu vừa quét thuốc
    if (mode === "medicine") {
      fetchDashboard().catch(() => {});
    }
  } catch (err) {
    if (statusBadgeEl) {
      statusBadgeEl.textContent = "Lỗi kết nối";
      statusBadgeEl.className = "badge badge-danger";
    }
    if (resultBoxEl) {
      resultBoxEl.textContent = "Lỗi kết nối server: " + (err.message || err);
    }
  }
}

function renderVisionResult(data, mode) {
  if (!resultBoxEl) return;
  const pretty = JSON.stringify(data, null, 2);
  resultBoxEl.textContent = pretty;

  if (statusBadgeEl) {
    if (mode === "medicine") {
      if (data.status === "SAFE") {
        statusBadgeEl.textContent = `An toàn: ${data.medicine_name || ""}`;
        statusBadgeEl.className = "badge badge-safe";
      } else if (data.status === "DANGER_ALLERGY" || data.status === "EXPIRED") {
        statusBadgeEl.textContent = `Nguy hiểm: ${data.status}`;
        statusBadgeEl.className = "badge badge-danger";
      } else {
        statusBadgeEl.textContent = `Cần xác minh (${data.status})`;
        statusBadgeEl.className = "badge badge-warning";
      }
    } else if (mode === "currency") {
      if (data.denomination_vnd) {
        statusBadgeEl.textContent = `Tiền VNĐ: ${data.denomination_vnd.toLocaleString("vi-VN")} đ (${Math.round((data.confidence || 0) * 100)}%)`;
        statusBadgeEl.className = "badge badge-safe";
      } else {
        statusBadgeEl.textContent = "Không nhận diện được tờ tiền";
        statusBadgeEl.className = "badge badge-warning";
      }
    } else {
      const cnt = (data.objects || []).length;
      statusBadgeEl.textContent = `Phát hiện ${cnt} vật thể (Gần nhất: ${data.min_distance_m || "--"}m)`;
      statusBadgeEl.className = (data.min_distance_m && data.min_distance_m < 1.0) ? "badge badge-danger" : "badge badge-safe";
    }
  }
}

document.getElementById("btnStartCamera")?.addEventListener("click", startCamera);
document.getElementById("btnStopCamera")?.addEventListener("click", stopCamera);

document.getElementById("btnCaptureAnalyze")?.addEventListener("click", () => {
  if (window.performance && typeof window.performance.clearResourceTimings === "function") {
    window.performance.clearResourceTimings();
  }
  if (!videoEl || !videoEl.videoWidth || !cameraStream) {
    const file = fileInputEl?.files?.[0];
    if (file) {
      sendVisionImage(file);
      return;
    }
    if (resultBoxEl) resultBoxEl.textContent = "Chưa bật camera hoặc camera chưa sẵn sàng.";
    return;
  }
  const w = videoEl.videoWidth || 640;
  const h = videoEl.videoHeight || 480;
  canvasEl.width = w;
  canvasEl.height = h;
  const ctx = canvasEl.getContext("2d");
  ctx.drawImage(videoEl, 0, 0, w, h);
  canvasEl.toBlob((blob) => {
    if (blob) sendVisionImage(blob);
  }, "image/jpeg", 0.90);
});

document.getElementById("btnUploadAnalyze")?.addEventListener("click", () => {
  if (window.performance && typeof window.performance.clearResourceTimings === "function") {
    window.performance.clearResourceTimings();
  }
  const file = fileInputEl?.files?.[0];
  if (!file) {
    if (resultBoxEl) resultBoxEl.textContent = "Vui lòng chọn 1 tệp ảnh để tải lên.";
    return;
  }
  sendVisionImage(file);
});

fetchDashboard();
connectCaregiverWebSocket();
