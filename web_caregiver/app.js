const API_BASE = window.location.protocol.startsWith("http") ? "" : "http://127.0.0.1:8000";

let currentState = null;
let currentUser = null;
let recentWsLogs = [];
let isBackendConnected = false;
let sosPollInterval = null;
let caregiverSocket = null;
let wsReconnectTimer = null;
let toastTimer = null;
let profileFormDirty = false;
let geoWatchId = null;
let lastAutoGeoSentAt = 0;
let lastAutoGeoCoords = null;

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function showToast(message, type = "info") {
  const box = document.getElementById("toastBox");
  if (!box) return;
  box.textContent = message;
  box.className = `toast ${type === "error" ? "toast-error" : type === "safe" ? "toast-safe" : ""}`;
  box.classList.remove("hidden");
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => box.classList.add("hidden"), 3500);
}

function updateConnectionBadge(connected, isDemoData = true, source = "API") {
  const badge = document.getElementById("connectionBadge");
  if (!badge) return;
  if (!connected) {
    badge.textContent = "Mất kết nối FastAPI";
    badge.className = "badge badge-danger";
    return;
  }
  badge.textContent = isDemoData
    ? `Kết nối • Dữ liệu mô phỏng (${source})`
    : `Kết nối • Đang nhận dữ liệu (${source})`;
  badge.className = isDemoData ? "badge badge-warn" : "badge badge-safe";
}

function updateAuthUI() {
  const overlay = document.getElementById("authOverlay");
  const userBadge = document.getElementById("userAuthBadge");
  const btnLogout = document.getElementById("btnLogout");
  const btnOpenAuth = document.getElementById("btnOpenAuth");

  if (currentUser) {
    overlay?.classList.add("hidden");
    if (userBadge) {
      userBadge.textContent = `${currentUser.full_name} (@${currentUser.username})`;
      userBadge.classList.remove("hidden");
    }
    btnLogout?.classList.remove("hidden");
    btnOpenAuth?.classList.add("hidden");
  } else {
    overlay?.classList.remove("hidden");
    userBadge?.classList.add("hidden");
    btnLogout?.classList.add("hidden");
    btnOpenAuth?.classList.remove("hidden");
  }
}

function showAuthError(msg) {
  const box = document.getElementById("authErrorBox");
  if (!box) return;
  if (!msg) {
    box.classList.add("hidden");
    box.textContent = "";
    return;
  }
  box.textContent = msg;
  box.classList.remove("hidden");
}

function switchAuthMode(mode) {
  const isReg = mode === "register";
  document.getElementById("tabBtnLogin")?.classList.toggle("active", !isReg);
  document.getElementById("tabBtnRegister")?.classList.toggle("active", isReg);
  document.getElementById("loginForm")?.classList.toggle("hidden", isReg);
  document.getElementById("registerForm")?.classList.toggle("hidden", !isReg);
  showAuthError("");
}

document.querySelectorAll(".auth-tab").forEach((btn) => {
  btn.addEventListener("click", () => switchAuthMode(btn.dataset.authMode));
});
document.getElementById("btnOpenAuth")?.addEventListener("click", () => {
  document.getElementById("authOverlay")?.classList.remove("hidden");
});

async function checkAuthSession() {
  try {
    const res = await fetch(`${API_BASE}/api/v1/auth/me`, { credentials: "include" });
    if (res.ok) {
      const data = await res.json();
      currentUser = data.user || null;
    } else {
      currentUser = null;
    }
  } catch {
    currentUser = null;
  }
  updateAuthUI();
  if (currentUser) {
    await fetchDashboard();
    connectCaregiverWebSocket();
    startAutoBrowserLocation();
  }
}

document.getElementById("loginForm")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  showAuthError("");
  const username = document.getElementById("loginUsername").value.trim();
  const password = document.getElementById("loginPassword").value;
  try {
    const res = await fetch(`${API_BASE}/api/v1/auth/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      credentials: "include",
      body: JSON.stringify({ username, password }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      showAuthError(data.detail || "Đăng nhập thất bại.");
      return;
    }
    currentUser = data.user;
    profileFormDirty = false;
    updateAuthUI();
    showToast(`Chào mừng ${currentUser.full_name}!`, "safe");
    await fetchDashboard();
    connectCaregiverWebSocket();
    startAutoBrowserLocation();
  } catch {
    showAuthError("Không kết nối được tới máy chủ FastAPI.");
  }
});

document.getElementById("registerForm")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  showAuthError("");
  const password = document.getElementById("regPassword").value;
  const confirm = document.getElementById("regPasswordConfirm").value;
  if (password !== confirm) {
    showAuthError("Mật khẩu xác nhận không khớp.");
    return;
  }
  const payload = {
    username: document.getElementById("regUsername").value.trim(),
    full_name: document.getElementById("regFullName").value.trim(),
    phone: document.getElementById("regPhone").value.trim(),
    email: document.getElementById("regEmail").value.trim() || null,
    relationship: document.getElementById("regRelationship").value,
    patient_name: document.getElementById("regPatientName").value.trim() || null,
    password,
  };
  try {
    const res = await fetch(`${API_BASE}/api/v1/auth/register`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      credentials: "include",
      body: JSON.stringify(payload),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      showAuthError(data.detail || "Không thể tạo tài khoản.");
      return;
    }
    currentUser = data.user;
    profileFormDirty = false;
    updateAuthUI();
    showToast("Tạo tài khoản thành công! Đã liên kết thông tin người thân.", "safe");
    await fetchDashboard();
    connectCaregiverWebSocket();
    startAutoBrowserLocation();
  } catch {
    showAuthError("Không kết nối được tới máy chủ FastAPI.");
  }
});

document.getElementById("btnLogout")?.addEventListener("click", async () => {
  try {
    await fetch(`${API_BASE}/api/v1/auth/logout`, { method: "POST", credentials: "include" });
  } catch {
    // Ignore network error on logout
  }
  currentUser = null;
  currentState = null;
  profileFormDirty = false;
  stopCamera();
  stopAutoBrowserLocation();
  if (wsReconnectTimer) {
    clearTimeout(wsReconnectTimer);
    wsReconnectTimer = null;
  }
  if (caregiverSocket) {
    caregiverSocket.onclose = null;
    caregiverSocket.close();
    caregiverSocket = null;
  }
  if (sosPollInterval) {
    clearInterval(sosPollInterval);
    sosPollInterval = null;
  }
  updateAuthUI();
  renderAll();
  showToast("Đã đăng xuất an toàn.", "info");
});

// Điều hướng Tab
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    const target = document.getElementById(`tab-${btn.dataset.tab}`);
    if (target) target.classList.add("active");
    if (btn.dataset.tab === "logs") fetchRecentLogs();
    if (btn.dataset.tab === "camera" && window.performance?.clearResourceTimings) {
      window.performance.clearResourceTimings();
    }
  });
});

async function fetchDashboard() {
  try {
    const res = await fetch(`${API_BASE}/api/v1/caregiver/dashboard`, { credentials: "include" });
    if (!res.ok) throw new Error("API error");
    currentState = await res.json();
    if (currentState.current_user) {
      currentUser = currentState.current_user;
      updateAuthUI();
    }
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
    const res = await fetch(`${API_BASE}/api/v1/logs/recent?limit=30`, { credentials: "include" });
    if (!res.ok) return;
    const data = await res.json();
    recentWsLogs = data.logs || [];
    renderWsLogs();
  } catch {
    // Bỏ qua nếu offline
  }
}

function connectCaregiverWebSocket() {
  if (!currentUser || !window.location.protocol.startsWith("http")) return;
  if (caregiverSocket && caregiverSocket.readyState <= WebSocket.OPEN) return;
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
          if (document.getElementById("tab-logs")?.classList.contains("active")) {
            fetchRecentLogs();
          }
        }
      } catch {
        // Bỏ qua frame lỗi
      }
    };
    caregiverSocket.onclose = () => {
      caregiverSocket = null;
      if (currentUser && !wsReconnectTimer) {
        wsReconnectTimer = setTimeout(() => {
          wsReconnectTimer = null;
          connectCaregiverWebSocket();
        }, 3000);
      }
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
    const kpiEl = document.getElementById("kpiStatus");
    if (kpiEl) {
      kpiEl.textContent = "Chưa kết nối";
      kpiEl.className = "kpi-value status-danger";
    }
    const subEl = document.getElementById("kpiStatusSub");
    if (subEl) subEl.textContent = "Hãy đăng nhập hoặc bật uvicorn server.";
    return;
  }
  renderKPIs();
  renderProfileAndGPS();
  renderMedicineSection();
  renderAlerts();
  renderSosBanner();
}

function renderKPIs() {
  const life = currentState.latest_lifestyle || {};
  const medRate = Math.round((life.medication_adherence_rate ?? 1.0) * 100);

  const kpiStatus = document.getElementById("kpiStatus");
  const hasSos = Boolean(currentState.sos_state && currentState.sos_state.status);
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

function populateProfileForm(user) {
  if (profileFormDirty) return;
  const nameEl = document.getElementById("profFullName");
  const ageEl = document.getElementById("profAge");
  const bloodEl = document.getElementById("profBloodType");
  const condEl = document.getElementById("profConditions");
  const allergyEl = document.getElementById("profAllergies");
  if (nameEl) nameEl.value = user.full_name || "";
  if (ageEl) ageEl.value = user.age || "";
  if (bloodEl && user.blood_type) bloodEl.value = user.blood_type;
  if (condEl) condEl.value = (user.chronic_conditions || []).join(", ");
  if (allergyEl) allergyEl.value = (user.allergies || []).join(", ");
}

function renderProfileAndGPS() {
  const user = currentState.user_profile || {};
  const conditions = (user.chronic_conditions || []).join(", ") || "Không";
  const allergies = (user.allergies || []).join(", ") || "Không";

  document.getElementById("medicalProfileBox").innerHTML = `
    <div><strong>Họ tên:</strong> ${escapeHtml(user.full_name || "N/A")}</div>
    <div><strong>Tuổi / Nhóm máu:</strong> ${escapeHtml(user.age || "--")} / <span class="badge badge-danger">${escapeHtml(user.blood_type || "?")}</span></div>
    <div><strong>Bệnh nền:</strong> ${escapeHtml(conditions)}</div>
    <div><strong>Dị ứng:</strong> <strong style="color: var(--danger)">${escapeHtml(allergies)}</strong></div>
  `;
  populateProfileForm(user);

  const loc = currentState.latest_location;
  const gpsCoordsEl = document.getElementById("gpsCoords");
  const gpsAddrEl = document.getElementById("gpsAddress");
  const gpsLinkEl = document.getElementById("gpsMapLink");
  const gpsMetaEl = document.getElementById("gpsMeta");
  if (loc && typeof loc.lat === "number" && typeof loc.lng === "number") {
    gpsCoordsEl.textContent = `${loc.lat.toFixed(5)}, ${loc.lng.toFixed(5)}`;
    if (gpsAddrEl) {
      gpsAddrEl.textContent = loc.address ? `Địa chỉ: ${loc.address}` : "";
    }
    gpsLinkEl.href = `https://maps.google.com/?q=${encodeURIComponent(loc.lat)},${encodeURIComponent(loc.lng)}`;
    gpsLinkEl.classList.remove("hidden");
    if (gpsMetaEl) {
      const parts = [];
      if (typeof loc.accuracy_m === "number") parts.push(`Sai số ±${Math.round(loc.accuracy_m)}m`);
      if (loc.source) parts.push(`Nguồn: ${loc.source}`);
      if (loc.updated_at) {
        const dt = new Date(loc.updated_at);
        parts.push(`Lúc: ${Number.isNaN(dt.getTime()) ? loc.updated_at : dt.toLocaleTimeString("vi-VN")}`);
      }
      gpsMetaEl.textContent = parts.length ? parts.join(" · ") : "Đã nhận tọa độ";
    }
  } else {
    gpsCoordsEl.textContent = "Chưa có tín hiệu GPS từ thiết bị";
    gpsLinkEl.classList.add("hidden");
    if (gpsMetaEl) gpsMetaEl.textContent = "Đang chờ trình duyệt cấp quyền & lấy vị trí tự động...";
  }

  const contacts = currentState.emergency_contacts_priority || [];
  document.getElementById("contactsList").innerHTML =
    contacts
      .map(
        (c) => `
      <div class="list-item">
        <div class="list-item-main">
          <strong>Ưu tiên ${escapeHtml(c.priority)}: ${escapeHtml(c.name)}${c.relationship ? ` (${escapeHtml(c.relationship)})` : ""}</strong>
          <span class="list-item-sub">SĐT: ${escapeHtml(c.phone)}${c.email ? ` • Email: ${escapeHtml(c.email)}` : ""}</span>
        </div>
        <div class="list-item-actions">
          <span class="badge badge-neutral">Sẵn sàng</span>
          ${c.id ? `<button class="btn btn-danger-outline btn-sm btn-del-contact" type="button" data-contact-id="${escapeHtml(c.id)}">Xóa</button>` : ""}
        </div>
      </div>
    `
      )
      .join("") || `<div class="list-item">Chưa có liên hệ khẩn cấp nào.</div>`;
}

function renderMedicineSection() {
  const meds = currentState.user_profile?.current_medications || [];
  document.getElementById("medScheduleList").innerHTML =
    meds
      .map(
        (m, idx) => `
      <div class="list-item">
        <div class="list-item-main">
          <strong>${escapeHtml(m.name)}</strong>
          <span class="list-item-sub">${escapeHtml(m.dosage)} • Giờ: ${escapeHtml((m.schedule || []).join(", ") || "Chưa đặt")}</span>
        </div>
        <div class="list-item-actions">
          <span class="badge badge-safe">Theo đơn</span>
          <button class="btn btn-primary btn-sm btn-remind-med-item" type="button" data-med-name="${escapeHtml(m.name)}">Nhắc uống</button>
          <button class="btn btn-danger-outline btn-sm btn-del-med" type="button" data-med-index="${idx}">Xóa</button>
        </div>
      </div>
    `
      )
      .join("") || `<div class="list-item">Chưa có thuốc nào trong đơn. Hãy thêm ở form phía trên.</div>`;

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
        const badge = statusMap[log.status] || { label: log.status || "?", cls: "badge-neutral" };
        return `
        <div class="list-item">
          <div class="list-item-main">
            <strong>${escapeHtml(log.medicine_name)}</strong>
            <span class="list-item-sub">${escapeHtml(log.voice_prompt || "")}</span>
          </div>
          <span class="badge ${badge.cls}">${escapeHtml(badge.label)}</span>
        </div>
      `;
      })
      .join("") || `<div class="list-item">Chưa có lượt quét thuốc nào.</div>`;
}

async function acknowledgeAlert(eventId) {
  if (!eventId) return;
  await sendAction(`/api/v1/alerts/${encodeURIComponent(eventId)}/ack`, { actor: currentUser?.full_name || "Caregiver" });
}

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
        const sourceTag = !isStr && a.source ? ` • Nguồn: ${escapeHtml(a.source)}` : "";
        const ackBlock =
          !isStr && a.event_id
            ? a.acknowledged
              ? `<span class="badge badge-safe">Đã xác nhận</span>`
              : `<button class="btn btn-secondary btn-sm btn-ack-alert" type="button" data-event-id="${escapeHtml(a.event_id)}">Xác nhận</button>`
            : "";
        return `
        <div class="list-item">
          <div class="list-item-main">
            <span>${demoTag}${escapeHtml(text)}</span>
            <span class="list-item-sub">${escapeHtml((isStr ? "" : a.time) || "Vừa xong")}${sourceTag}</span>
          </div>
          <div class="list-item-actions">
            ${ackBlock}
            <span class="badge ${cls}">${escapeHtml(severityLabel)}</span>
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
            <strong>${escapeHtml(item.channel)} • ${escapeHtml(ev)}</strong>
            <span class="list-item-sub">${escapeHtml(time)} • ${escapeHtml(JSON.stringify(item.payload))}</span>
          </div>
          <span class="badge ${cls}">${escapeHtml(ev)}</span>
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

async function sendAction(path, payload = {}, method = "POST") {
  try {
    const opts = {
      method,
      credentials: "include",
      headers: { "Content-Type": "application/json" },
    };
    if (method !== "GET" && method !== "DELETE") {
      opts.body = JSON.stringify(payload);
    }
    const res = await fetch(`${API_BASE}${path}`, opts);
    if (res.status === 401) {
      currentUser = null;
      updateAuthUI();
      showToast("Vui lòng đăng nhập để thực hiện thao tác này.", "error");
      return null;
    }
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      showToast(errData.detail || "Thao tác thất bại.", "error");
      return null;
    }
    const data = await res.json().catch(() => ({}));
    await fetchDashboard();
    if (document.getElementById("tab-logs")?.classList.contains("active")) {
      await fetchRecentLogs();
    }
    return data;
  } catch {
    showToast("Không kết nối được tới Backend FastAPI!", "error");
    return null;
  }
}

// --- Interactive Medical Profile & Contacts Forms ---
function appendPresetValue(inputId, value) {
  if (!value) return;
  const input = document.getElementById(inputId);
  if (!input) return;
  const parts = input.value
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  if (!parts.includes(value)) parts.push(value);
  input.value = parts.join(", ");
  profileFormDirty = true;
}

document.getElementById("profConditionPreset")?.addEventListener("change", (e) => {
  appendPresetValue("profConditions", e.target.value);
  e.target.value = "";
});

document.getElementById("profAllergyPreset")?.addEventListener("change", (e) => {
  appendPresetValue("profAllergies", e.target.value);
  e.target.value = "";
});

["profFullName", "profAge", "profBloodType", "profConditions", "profAllergies"].forEach((id) => {
  document.getElementById(id)?.addEventListener("input", () => {
    profileFormDirty = true;
  });
});

async function saveMedicalProfile(medicationsOverride = null) {
  const user = currentState?.user_profile || {};
  const payload = {
    full_name: document.getElementById("profFullName")?.value.trim() || user.full_name || "Người dùng",
    age: Number(document.getElementById("profAge")?.value) || user.age || 65,
    blood_type: document.getElementById("profBloodType")?.value || user.blood_type || "Chưa rõ",
    chronic_conditions: (document.getElementById("profConditions")?.value || "")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean),
    allergies: (document.getElementById("profAllergies")?.value || "")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean),
    current_medications: medicationsOverride !== null ? medicationsOverride : (user.current_medications || []),
  };
  const res = await sendAction("/api/v1/profile/medical", payload);
  if (res) {
    profileFormDirty = false;
    showToast("Đã lưu hồ sơ y tế vào Database.", "safe");
  }
}

document.getElementById("medicalProfileForm")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  await saveMedicalProfile();
});

document.getElementById("medAddForm")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  const name = document.getElementById("medInputName").value.trim();
  if (!name) return;
  const dosage = document.getElementById("medInputDosage").value.trim() || "Theo chỉ định";
  const schedule = document
    .getElementById("medInputSchedule")
    .value.split(",")
    .map((s) => s.trim())
    .filter(Boolean);

  const currentMeds = [...(currentState?.user_profile?.current_medications || [])];
  currentMeds.push({ name, dosage, schedule });
  await saveMedicalProfile(currentMeds);
  e.target.reset();
});

document.getElementById("medScheduleList")?.addEventListener("click", async (e) => {
  const remindBtn = e.target.closest(".btn-remind-med-item");
  if (remindBtn) {
    const medName = remindBtn.dataset.medName || "thuốc theo đơn";
    const res = await sendAction("/api/v1/medicine/remind", { medicine_name: medName });
    if (res) {
      ttsDispatcher.speak(res.voice_prompt || `Đến giờ uống thuốc ${medName} rồi.`, 1);
      showToast(`Đã phát lệnh nhắc uống ${medName}`, "safe");
    }
    return;
  }
  const btn = e.target.closest(".btn-del-med");
  if (!btn) return;
  const idx = Number(btn.dataset.medIndex);
  const currentMeds = [...(currentState?.user_profile?.current_medications || [])];
  if (Number.isNaN(idx) || idx < 0 || idx >= currentMeds.length) return;
  currentMeds.splice(idx, 1);
  await saveMedicalProfile(currentMeds);
});

async function fetchNearbyMedical(radiusKm) {
  const listEl = document.getElementById("nearbyMedicalList");
  if (!listEl) return;
  const rad = Number(radiusKm || document.getElementById("nearbyRadiusSelect")?.value || 3);
  listEl.innerHTML = `<div class="list-item">Đang dò cơ sở y tế trong bán kính ${rad} km...</div>`;
  try {
    const loc = currentState?.latest_location;
    const qs = new URLSearchParams({ radius_km: String(rad) });
    if (loc && typeof loc.lat === "number" && typeof loc.lng === "number") {
      qs.set("lat", String(loc.lat));
      qs.set("lng", String(loc.lng));
    }
    const res = await fetch(`${API_BASE}/api/v1/medical/nearby?${qs.toString()}`, {
      credentials: "include",
    });
    const data = await res.json();
    if (data.center_address) {
      const gpsAddrEl = document.getElementById("gpsAddress");
      if (gpsAddrEl) gpsAddrEl.textContent = `Địa chỉ: ${data.center_address}`;
    }
    const items = data.facilities || [];
    if (!items.length) {
      listEl.innerHTML = `<div class="list-item">${escapeHtml(data.message || "Không tìm thấy cơ sở y tế phù hợp.")}</div>`;
      return;
    }
    listEl.innerHTML = items
      .slice(0, 8)
      .map(
        (f) => `
      <div class="list-item">
        <div class="list-item-main">
          <a href="${escapeHtml(f.maps_url)}" target="_blank" rel="noopener" style="color:inherit; text-decoration:none;">
            <strong>${escapeHtml(f.name)}</strong> <span class="badge badge-neutral">${escapeHtml(f.type_vi || f.type)}</span>
          </a>
          <span class="list-item-sub">📍 ${escapeHtml(f.address || "Đang cập nhật địa chỉ")} • Cách ${escapeHtml(f.distance_km)} km (${escapeHtml(f.distance_m)}m)</span>
        </div>
        <div class="list-item-actions">
          <a class="btn btn-primary btn-sm" href="${escapeHtml(f.maps_url)}" target="_blank" rel="noopener">Chỉ đường</a>
        </div>
      </div>`
      )
      .join("");
  } catch (err) {
    listEl.innerHTML = `<div class="list-item">Lỗi dò cơ sở y tế: ${escapeHtml(err.message || err)}</div>`;
  }
}

document.getElementById("btnFindNearbyMed")?.addEventListener("click", () => fetchNearbyMedical());
document.getElementById("nearbyRadiusSelect")?.addEventListener("change", () => fetchNearbyMedical());

document.getElementById("contactAddForm")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  const payload = {
    name: document.getElementById("contactName").value.trim(),
    relationship: document.getElementById("contactRelation").value,
    phone: document.getElementById("contactPhone").value.trim(),
    email: document.getElementById("contactEmail").value.trim(),
    priority: Number(document.getElementById("contactPriority").value) || 1,
  };
  const res = await sendAction("/api/v1/profile/contacts", payload);
  if (res) {
    showToast("Đã thêm liên hệ người thân.", "safe");
    e.target.reset();
  }
});

document.getElementById("contactsList")?.addEventListener("click", async (e) => {
  const btn = e.target.closest(".btn-del-contact");
  if (!btn) return;
  const contactId = btn.dataset.contactId;
  if (!contactId) return;
  const res = await sendAction(`/api/v1/profile/contacts/${encodeURIComponent(contactId)}`, {}, "DELETE");
  if (res) showToast("Đã xóa liên hệ khẩn cấp.", "info");
});

// Delegated event listener cho nút Xác nhận cảnh báo (chống XSS inline onclick)
["alertsList", "overviewAlertsList"].forEach((id) => {
  document.getElementById(id)?.addEventListener("click", (e) => {
    const btn = e.target.closest(".btn-ack-alert");
    if (btn && btn.dataset.eventId) {
      acknowledgeAlert(btn.dataset.eventId);
    }
  });
});

// General Event Listeners
document.getElementById("refreshBtn")?.addEventListener("click", () => {
  fetchDashboard();
  fetchRecentLogs();
});
document.getElementById("btnReloadLogs")?.addEventListener("click", fetchRecentLogs);
document.getElementById("btnResetDemo")?.addEventListener("click", () => sendAction("/api/v1/demo/reset"));
document.getElementById("btnSosCancel")?.addEventListener("click", () => {
  ttsDispatcher.cancel();
  sendAction("/api/v1/sos/cancel");
});
document.getElementById("btnSosEscalate")?.addEventListener("click", () =>
  sendAction("/api/v1/sos/escalate", { force: true })
);
document.getElementById("btnRemindMed")?.addEventListener("click", () => {
  const firstMed = currentState?.user_profile?.current_medications?.[0]?.name || "Amlodipine 5mg";
  sendAction("/api/v1/medicine/remind", { medicine_name: firstMed });
});

function stopAutoBrowserLocation() {
  if (geoWatchId !== null && navigator.geolocation) {
    navigator.geolocation.clearWatch(geoWatchId);
    geoWatchId = null;
  }
}

function startAutoBrowserLocation() {
  const gpsMetaEl = document.getElementById("gpsMeta");
  if (!navigator.geolocation) {
    if (gpsMetaEl) gpsMetaEl.textContent = "Trình duyệt không hỗ trợ định vị Geolocation.";
    return;
  }
  if (geoWatchId !== null) return;

  if (gpsMetaEl && !currentState?.latest_location) {
    gpsMetaEl.textContent = "Đang tự động lấy vị trí từ trình duyệt...";
  }

  geoWatchId = navigator.geolocation.watchPosition(
    async (pos) => {
      const now = Date.now();
      const lat = pos.coords.latitude;
      const lng = pos.coords.longitude;
      const movedEnough =
        !lastAutoGeoCoords ||
        Math.abs(lat - lastAutoGeoCoords.lat) > 0.0001 ||
        Math.abs(lng - lastAutoGeoCoords.lng) > 0.0001;

      if (lastAutoGeoSentAt && now - lastAutoGeoSentAt < 10000 && !movedEnough) {
        return;
      }

      lastAutoGeoSentAt = now;
      lastAutoGeoCoords = { lat, lng };
      try {
        await sendAction("/api/v1/location", {
          lat,
          lng,
          accuracy_m: pos.coords.accuracy,
          source: "dashboard_browser_auto",
          timestamp: new Date(pos.timestamp || now).toISOString(),
        });
      } catch {
        // Ignore transient network errors during background GPS sync
      }
    },
    (err) => {
      const msgMap = {
        1: "Trình duyệt từ chối quyền truy cập vị trí.",
        2: "Không xác định được vị trí thiết bị.",
        3: "Hết thời gian chờ lấy vị trí GPS tự động.",
      };
      if (gpsMetaEl && !currentState?.latest_location) {
        gpsMetaEl.textContent = msgMap[err.code] || "Không thể tự động lấy vị trí.";
      }
    },
    { enableHighAccuracy: true, timeout: 10000, maximumAge: 5000 }
  );
}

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

// --- Smart Speech Dispatcher ---
class SmartSpeechDispatcher {
  constructor() {
    this.lastSpokenText = "";
    this.lastSpokenTime = 0;
    this.cooldownMs = 3500;
    this.activeAudio = null;
    this.isSpeaking = false;
  }

  async speak(text, priority = "info") {
    if (!text || typeof window === "undefined") return;
    const clean = String(text).trim();
    if (!clean) return;

    const now = Date.now();
    const isCritical = priority === "critical" || priority === "danger";

    if (!isCritical && clean === this.lastSpokenText && now - this.lastSpokenTime < this.cooldownMs) {
      return;
    }

    if (isCritical) {
      this.cancel();
    } else if (this.isSpeaking) {
      return;
    }

    this.lastSpokenText = clean;
    this.lastSpokenTime = now;
    this.isSpeaking = true;

    try {
      const ttsUrl = `${API_BASE}/api/v1/tts?text=${encodeURIComponent(clean)}`;
      const audio = new Audio(ttsUrl);
      this.activeAudio = audio;
      audio.onended = () => {
        this.isSpeaking = false;
        if (this.activeAudio === audio) this.activeAudio = null;
      };
      audio.onerror = () => {
        this.isSpeaking = false;
        if (this.activeAudio === audio) this.activeAudio = null;
        this._fallbackBrowserSpeech(clean, isCritical);
      };
      await audio.play();
    } catch {
      this.isSpeaking = false;
      this._fallbackBrowserSpeech(clean, isCritical);
    }
  }

  _fallbackBrowserSpeech(clean, isCritical) {
    if (!("speechSynthesis" in window)) return;
    try {
      const voices = window.speechSynthesis.getVoices ? window.speechSynthesis.getVoices() : [];
      const viVoice = voices.find((v) => String(v.lang || "").toLowerCase().startsWith("vi"));
      if (!viVoice) return;
      if (isCritical) window.speechSynthesis.cancel();
      const utt = new SpeechSynthesisUtterance(clean);
      utt.voice = viVoice;
      utt.lang = "vi-VN";
      utt.rate = 1.05;
      window._activeSpeechUtterance = utt;
      utt.onend = () => {
        window._activeSpeechUtterance = null;
      };
      window.speechSynthesis.speak(utt);
    } catch {
      // Ignore speechSynthesis errors
    }
  }

  cancel() {
    try {
      if (this.activeAudio) {
        this.activeAudio.pause();
        this.activeAudio.currentTime = 0;
        this.activeAudio = null;
      }
      if (window.speechSynthesis) window.speechSynthesis.cancel();
    } catch {
      // Ignore cleanup errors
    }
    this.isSpeaking = false;
    this.lastSpokenText = "";
    this.lastSpokenTime = 0;
  }
}

const ttsDispatcher = new SmartSpeechDispatcher();

// --- Camera AI & Vision Test Handler ---
let cameraStream = null;
let autoPerceptionTimer = null;
let sceneMonitorTimer = null;
let isAnalyzingFrame = false;
let visionRequestSeq = 0;
let activeVisionAbortController = null;
let lastSentThumb = null;
let lastVisionResultAt = 0;
const _miniThumbCanvas = document.createElement("canvas");
_miniThumbCanvas.width = 32;
_miniThumbCanvas.height = 24;
const _miniThumbCtx = _miniThumbCanvas.getContext("2d", { willReadFrequently: true });

function _captureMiniThumb() {
  if (!videoEl || !videoEl.videoWidth || !videoEl.videoHeight || !_miniThumbCtx) return null;
  _miniThumbCtx.drawImage(videoEl, 0, 0, 32, 24);
  const rgba = _miniThumbCtx.getImageData(0, 0, 32, 24).data;
  const gray = new Uint8Array(32 * 24);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j++) {
    gray[j] = (rgba[i] * 77 + rgba[i + 1] * 150 + rgba[i + 2] * 29) >> 8;
  }
  return gray;
}

function _frameDiffMad(a, b) {
  if (!a || !b || a.length !== b.length) return 255;
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += Math.abs(a[i] - b[i]);
  return sum / a.length;
}

function clearVisionOverlayImmediate() {
  _prevOverlayBoxes = [];
  if (overlayCanvasEl) {
    const ctx = overlayCanvasEl.getContext("2d");
    ctx.clearRect(0, 0, overlayCanvasEl.width, overlayCanvasEl.height);
  }
}

function cancelInFlightVision(reasonClear = true) {
  visionRequestSeq += 1;
  if (activeVisionAbortController) {
    try {
      activeVisionAbortController.abort();
    } catch {
      // Ignore abort errors
    }
    activeVisionAbortController = null;
  }
  isAnalyzingFrame = false;
  if (reasonClear) clearVisionOverlayImmediate();
}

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
    return `${API_BASE}/api/v1/brain/process_frame?mode=obstacles`;
  }
  if (m.includes("currency") || m.includes("tiền") || m.includes("vnd")) {
    return `${API_BASE}/api/v1/brain/process_frame?mode=currency`;
  }
  return `${API_BASE}/api/v1/brain/process_frame?mode=medicine`;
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
    } else if (brainState.includes("CURRENCY")) {
      stateEl.className = "badge badge-warn";
    } else {
      stateEl.className = "badge badge-safe";
    }
  }
}

let _prevOverlayBoxes = [];

function _getVideoContentRect(stageW, stageH) {
  const vw = videoEl?.videoWidth || 0;
  const vh = videoEl?.videoHeight || 0;
  if (!vw || !vh || !stageW || !stageH) {
    return { ox: 0, oy: 0, rw: stageW, rh: stageH };
  }
  const videoRatio = vw / vh;
  const stageRatio = stageW / stageH;
  if (videoRatio > stageRatio) {
    const rw = stageW;
    const rh = stageW / videoRatio;
    return { ox: 0, oy: (stageH - rh) / 2, rw, rh };
  }
  const rh = stageH;
  const rw = stageH * videoRatio;
  return { ox: (stageW - rw) / 2, oy: 0, rw, rh };
}

function _smoothBoxes(boxes) {
  if (!boxes || !boxes.length) {
    _prevOverlayBoxes = [];
    return [];
  }
  const alpha = 0.65;
  const smoothed = boxes.map((box) => {
    const baseLabel = String(box.label || "").split(":")[0].trim();
    const prev = _prevOverlayBoxes.find((p) => String(p.label || "").split(":")[0].trim() === baseLabel);
    if (!prev) return box;
    return {
      ...box,
      x: prev.x * (1 - alpha) + (box.x ?? 0.2) * alpha,
      y: prev.y * (1 - alpha) + (box.y ?? 0.2) * alpha,
      w: prev.w * (1 - alpha) + (box.w ?? 0.6) * alpha,
      h: prev.h * (1 - alpha) + (box.h ?? 0.6) * alpha,
    };
  });
  _prevOverlayBoxes = smoothed;
  return smoothed;
}

function drawOverlayBoxes(boxes) {
  if (!overlayCanvasEl) return;
  const ctx = overlayCanvasEl.getContext("2d");
  const cw = overlayCanvasEl.clientWidth || 320;
  const ch = overlayCanvasEl.clientHeight || 240;
  if (overlayCanvasEl.width !== cw) overlayCanvasEl.width = cw;
  if (overlayCanvasEl.height !== ch) overlayCanvasEl.height = ch;
  ctx.clearRect(0, 0, cw, ch);

  const smoothList = _smoothBoxes(boxes);
  if (!smoothList.length) return;

  const { ox, oy, rw, rh } = _getVideoContentRect(cw, ch);

  smoothList.forEach((box) => {
    const bx = ox + (box.x ?? 0.2) * rw;
    const by = oy + (box.y ?? 0.2) * rh;
    const bw = (box.w ?? 0.6) * rw;
    const bh = (box.h ?? 0.6) * rh;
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
  if (sceneMonitorTimer) clearInterval(sceneMonitorTimer);

  // Giám sát đổi cảnh nhanh (~220ms): nếu vật thể/cảnh thay đổi đột ngột, lập tức xóa khung cũ & hủy phiên trễ
  sceneMonitorTimer = setInterval(() => {
    if (!cameraStream || !videoEl || !videoEl.videoWidth || !lastSentThumb) return;
    const nowThumb = _captureMiniThumb();
    const mad = _frameDiffMad(nowThumb, lastSentThumb);
    if (mad >= 18) {
      lastSentThumb = null;
      lastVisionResultAt = 0;
      cancelInFlightVision(true);
    }
  }, 220);

  autoPerceptionTimer = setInterval(async () => {
    const chk = document.getElementById("chkAutoPerception");
    if (!chk || !chk.checked || !cameraStream || !videoEl || isAnalyzingFrame) return;
    if (!videoEl.videoWidth || !videoEl.videoHeight) return;

    const curThumb = _captureMiniThumb();
    // Giảm render/gửi thừa khi khung hình tĩnh chưa đổi (< 2.2) và vừa có kết quả < 3.5s
    if (lastSentThumb && curThumb && _frameDiffMad(curThumb, lastSentThumb) < 2.2 && Date.now() - lastVisionResultAt < 3500) {
      return;
    }

    isAnalyzingFrame = true;
    lastSentThumb = curThumb;
    try {
      const vw = videoEl.videoWidth || 640;
      const vh = videoEl.videoHeight || 480;
      const scale = Math.min(1, 640 / vw, 640 / vh);
      const w = Math.max(1, Math.round(vw * scale));
      const h = Math.max(1, Math.round(vh * scale));
      canvasEl.width = w;
      canvasEl.height = h;
      const ctx = canvasEl.getContext("2d");
      ctx.drawImage(videoEl, 0, 0, w, h);

      canvasEl.toBlob(
        async (blob) => {
          if (blob) {
            try {
              await sendVisionImage(blob, true);
            } finally {
              isAnalyzingFrame = false;
            }
          } else {
            isAnalyzingFrame = false;
          }
        },
        "image/jpeg",
        0.8
      );
    } catch {
      isAnalyzingFrame = false;
    }
  }, 900);
}

function stopAutoPerceptionLoop() {
  if (autoPerceptionTimer) {
    clearInterval(autoPerceptionTimer);
    autoPerceptionTimer = null;
  }
  if (sceneMonitorTimer) {
    clearInterval(sceneMonitorTimer);
    sceneMonitorTimer = null;
  }
  lastSentThumb = null;
  lastVisionResultAt = 0;
  cancelInFlightVision(true);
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
  const reqSeq = ++visionRequestSeq;
  if (activeVisionAbortController) {
    try {
      activeVisionAbortController.abort();
    } catch {
      // Ignore abort errors
    }
  }
  const controller = new AbortController();
  activeVisionAbortController = controller;

  if (!isAuto && statusBadgeEl) {
    statusBadgeEl.textContent = "Đang phân tích...";
    statusBadgeEl.className = "badge badge-neutral";
  }

  const formData = new FormData();
  formData.append("file", fileOrBlob, fileOrBlob.name || "capture.jpg");

  try {
    const res = await fetch(url, {
      method: "POST",
      credentials: "include",
      body: formData,
      signal: controller.signal,
    });
    if (reqSeq !== visionRequestSeq) return;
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
    if (reqSeq !== visionRequestSeq) return;
    lastVisionResultAt = Date.now();
    renderVisionResult(data, mode);

    if (data.telemetry) {
      updateTelemetryHud(data.telemetry, data.brain_state);
    } else {
      const fallbackState =
        mode === "currency" ? "CURRENCY_SCAN" : mode === "medicine" ? "MEDICINE_SCAN" : "NAV_OBSTACLES";
      updateTelemetryHud(
        {
          fps: 0,
          latency_ms: data.latency_ms ?? "--",
          breakdown: {
            gatekeeper_ms: 0,
            vision_ms: data.latency_ms ?? "--",
            depth_ms: 0,
            ocr_ms: 0,
            total_ms: data.latency_ms ?? "--",
          },
        },
        data.brain_state || fallbackState
      );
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
          label: `${o.label_vi || o.label || "Vật thể"}: ${Number(o.distance_m || 2).toFixed(1)}m`,
          color: o.distance_m && o.distance_m < 1.0 ? "#ef4444" : "#10b981",
        };
      });
      drawOverlayBoxes(mapped);
    } else {
      drawOverlayBoxes([]);
    }

    if (data.voice_prompt) {
      const isDanger =
        data.status === "DANGER_ALLERGY" ||
        data.status === "EXPIRED" ||
        (data.min_distance_m && data.min_distance_m < 0.8);
      ttsDispatcher.speak(data.voice_prompt, isDanger ? "danger" : "info");
    }

    if (mode === "medicine" || data.brain_state === "MEDICINE_SCAN") {
      fetchDashboard().catch(() => {});
    }
  } catch (err) {
    if (err?.name === "AbortError" || reqSeq !== visionRequestSeq) return;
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
        lines.push(
          `Kiểm chứng chữ số OCR: ${d.agreement ? "Khớp" : "Không khớp"} (${Number(d.ocr_digits).toLocaleString("vi-VN")} đ)`
        );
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
        const warn = Number(dVal) < 1.0 ? " [NGUY HIỂM]" : Number(dVal) < 1.8 ? " [Chú ý]" : "";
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
        statusBadgeEl.className = "badge badge-warn";
      }
    } else if (isCur) {
      const denom = data.denomination_vnd || data.details?.denomination_vnd;
      if (denom) {
        statusBadgeEl.textContent = `Tiền VNĐ: ${Number(denom).toLocaleString("vi-VN")} đ`;
        statusBadgeEl.className = "badge badge-safe";
      } else {
        statusBadgeEl.textContent = "Không nhận diện được tờ tiền";
        statusBadgeEl.className = "badge badge-warn";
      }
    } else {
      const objs = data.objects || data.details?.objects || [];
      const dist = data.min_distance_m ?? data.details?.min_distance_m;
      statusBadgeEl.textContent = `Phát hiện ${objs.length} vật thể (Gần nhất: ${dist ?? "--"}m)`;
      statusBadgeEl.className = dist && dist < 1.0 ? "badge badge-danger" : "badge badge-safe";
    }
  }
}

document.getElementById("btnStartCamera")?.addEventListener("click", startCamera);
document.getElementById("btnStopCamera")?.addEventListener("click", stopCamera);
taskSelectEl?.addEventListener("change", () => {
  lastSentThumb = null;
  lastVisionResultAt = 0;
  cancelInFlightVision(true);
});

checkAuthSession();
