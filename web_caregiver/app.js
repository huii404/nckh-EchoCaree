const API_BASE = window.location.protocol.startsWith("http") ? "" : "http://127.0.0.1:8000";

function initializePhoneClientQr() {
  const qr = document.getElementById("phoneClientQr");
  const address = document.getElementById("phoneClientAddress");
  if (!qr || !address) return;

  const phoneUrl = new URL("/phone", window.location.href);
  address.textContent = phoneUrl.href;
  const qrUrl = new URL("https://quickchart.io/qr");
  qrUrl.searchParams.set("text", phoneUrl.href);
  qrUrl.searchParams.set("size", "176");
  qrUrl.searchParams.set("margin", "2");
  qr.src = qrUrl.href;
  qr.onerror = () => {
    address.textContent = `Không tải được mã QR. Mở thủ công: ${phoneUrl.href}`;
  };
}

let currentState = null;
let lastNearbyLookupKey = "";
let lastNearbyLookupAt = 0;
const NEARBY_LOOKUP_MIN_INTERVAL_MS = 60_000;
let currentUser = null;
let recentWsLogs = [];
let isBackendConnected = false;
let sosPollInterval = null;
let caregiverSocket = null;
let wsReconnectTimer = null;
let toastTimer = null;
let profileFormDirty = false;

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function parseMedicationSchedule(value) {
  const rawSlots = String(value || "").split(",").map((slot) => slot.trim()).filter(Boolean);
  const validSlot = /^(?:[01]\d|2[0-3]):[0-5]\d$/;
  if (rawSlots.some((slot) => !validSlot.test(slot))) {
    showToast("Giờ nhắc phải theo định dạng 24 giờ HH:MM (ví dụ 07:30, 20:00).", "warn");
    return null;
  }
  if (new Set(rawSlots).size !== rawSlots.length) {
    showToast("Mỗi giờ nhắc chỉ nhập một lần cho một thuốc.", "warn");
    return null;
  }
  return rawSlots;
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
    badge.textContent = "● Offline";
    badge.className = "badge badge-danger";
    badge.title = "Mất kết nối FastAPI";
    badge.setAttribute("aria-label", badge.title);
    return;
  }
  badge.textContent = isDemoData ? "◌ Demo" : source === "WebSocket" ? "● WS" : "● Live";
  badge.className = isDemoData ? "badge badge-warn" : "badge badge-safe";
  badge.title = isDemoData
    ? `Đang kết nối · Dữ liệu mô phỏng (${source})`
    : `Đang nhận dữ liệu (${source})`;
  badge.setAttribute("aria-label", badge.title);
}

function updateAuthUI() {
  const overlay = document.getElementById("authOverlay");
  const userBadge = document.getElementById("userAuthBadge");
  const btnLogout = document.getElementById("btnLogout");
  const btnOpenAuth = document.getElementById("btnOpenAuth");

  if (currentUser) {
    overlay?.classList.add("hidden");
    if (userBadge) {
      userBadge.textContent = `👤 ${currentUser.full_name} (@${currentUser.username})`;
      userBadge.title = `@${currentUser.username}${currentUser.email ? ` · ${currentUser.email}` : ""}`;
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
    connectPhoneDashboardFeed();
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
    connectPhoneDashboardFeed();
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
    connectPhoneDashboardFeed();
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
  disconnectPhoneDashboardFeed();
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
  renderCaregiverProfile();
  renderMedicineSection();
  renderAlerts();
  renderSosBanner();
}

function renderKPIs() {
  const life = currentState.latest_lifestyle || {};
  const medRate = life.source && typeof life.medication_adherence_rate === "number" && Number.isFinite(life.medication_adherence_rate)
    ? Math.round(Number(life.medication_adherence_rate) * 100)
    : null;

  const kpiStatus = document.getElementById("kpiStatus");
  const hasSos = Boolean(currentState.sos_state && currentState.sos_state.status);
  if (!isBackendConnected) {
    kpiStatus.textContent = "Mất kết nối";
    kpiStatus.className = "kpi-value status-danger";
  } else if (hasSos) {
    kpiStatus.textContent = currentState.sos_state.status === "ESCALATED" ? "KHẨN CẤP SOS" : "Đang xác minh";
    kpiStatus.className = "kpi-value status-danger";
  } else if (life.has_anomaly === true) {
    kpiStatus.textContent = "Cần hỏi thăm";
    kpiStatus.className = "kpi-value status-warn";
  } else if (life.severity === "REMINDER") {
    kpiStatus.textContent = "Nhắc nhở";
    kpiStatus.className = "kpi-value status-warn";
  } else if (!life.timestamp || life.severity === "UNKNOWN") {
    kpiStatus.textContent = "Chưa có dữ liệu";
    kpiStatus.className = "kpi-value";
  } else if (life.severity === "NORMAL") {
    kpiStatus.textContent = "Đang theo dõi";
    kpiStatus.className = "kpi-value status-safe";
  } else {
    kpiStatus.textContent = "Bình thường";
    kpiStatus.className = "kpi-value status-safe";
  }

  const timeText = life.timestamp ? new Date(life.timestamp).toLocaleTimeString("vi-VN") : "--:--";
  document.getElementById("kpiStatusSub").textContent = life.timestamp ? `Cập nhật ${timeText}` : "Chưa nhận dữ liệu theo dõi";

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
      const mapError = (mapStatus.errors && mapStatus.errors[0]) || "Schema JSON không hợp lệ";
      const missingMap = mapError.includes("Không tìm thấy file bản đồ");
      mapEl.textContent = missingMap ? "Chưa cấu hình" : "Lỗi Map";
      mapEl.className = missingMap ? "kpi-value" : "kpi-value status-danger";
      mapSubEl.textContent = missingMap ? "Cấu hình ECHOCARE_INDOOR_MAP bằng bản đồ đo thực" : mapError;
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

  document.getElementById("kpiMedRate").textContent = medRate === null ? "—" : `${medRate}%`;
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
    maybeFetchNearbyMedical(loc);
  } else {
    gpsCoordsEl.textContent = "Chưa có tín hiệu GPS từ thiết bị";
    gpsLinkEl.classList.add("hidden");
    if (gpsMetaEl) gpsMetaEl.textContent = "Đang chờ trình duyệt cấp quyền & lấy vị trí tự động...";
  }

}

function renderCaregiverProfile() {
  const guardian = currentUser || currentState.current_user || {};
  const contacts = currentState.emergency_contacts_priority || [];
  const isGuardianContact = (c) => c.name === guardian.full_name && (!guardian.phone || c.phone === guardian.phone);
  const ownContact = contacts.find(isGuardianContact);
  const extraContacts = contacts.filter((c) => !isGuardianContact(c));
  const recipient = currentState.user_profile || {};
  const accountBox = document.getElementById("caregiverAccountBox");
  const recipientBox = document.getElementById("careRecipientBox");
  const contactsList = document.getElementById("contactsList");

  if (accountBox) {
    accountBox.innerHTML = `
      <div><strong>Họ tên:</strong> ${escapeHtml(guardian.full_name || "Chưa cập nhật")}</div>
      <div><strong>Tài khoản:</strong> @${escapeHtml(guardian.username || "")}</div>
      <div><strong>Điện thoại:</strong> ${escapeHtml(guardian.phone || "Chưa cập nhật")}</div>
      <div><strong>Email:</strong> ${escapeHtml(guardian.email || "Chưa cập nhật")}</div>
      <div><strong>Mối quan hệ:</strong> ${escapeHtml(ownContact?.relationship || "Chưa cập nhật")}</div>
    `;
  }
  if (recipientBox) {
    recipientBox.innerHTML = `
      <div><strong>Người được hỗ trợ:</strong> ${escapeHtml(recipient.full_name || "Chưa cập nhật")}</div>
      <div><strong>Người giám hộ phụ trách:</strong> ${escapeHtml(guardian.full_name || "Chưa cập nhật")}</div>
      <div><strong>Điện thoại hỗ trợ:</strong> ${escapeHtml(guardian.phone || "Chưa cập nhật")}</div>
    `;
  }
  if (contactsList) {
    contactsList.innerHTML = extraContacts.map((c) => `
      <div class="list-item">
        <div class="list-item-main">
          <strong>Ưu tiên ${escapeHtml(c.priority)}: ${escapeHtml(c.name)}${c.relationship ? ` (${escapeHtml(c.relationship)})` : ""}</strong>
          <span class="list-item-sub">SĐT: ${escapeHtml(c.phone)}${c.email ? ` · Email: ${escapeHtml(c.email)}` : ""}</span>
        </div>
        <div class="list-item-actions">
          ${Number(c.priority) === 1 ? '<span class="badge badge-safe">Ưu tiên cao</span>' : ""}
          ${c.id ? `<button class="btn btn-danger-outline btn-sm btn-del-contact" type="button" data-contact-id="${escapeHtml(c.id)}">Xóa</button>` : ""}
        </div>
      </div>
    `).join("") || `<div class="list-item">Chưa có người thân bổ sung. ${ownContact ? "Thông tin giám hộ phía trên đã được liên kết với SOS." : "Thêm người thân để bổ sung đầu mối hỗ trợ."}</div>`;
  }
}

function renderMedicineSection() {
  const meds = currentState.user_profile?.current_medications || [];
  document.getElementById("medScheduleList").innerHTML =
    meds
      .map((m, idx) => {
        const slots = Array.isArray(m.schedule) ? m.schedule : [];
        const validSlots = slots.filter((slot) => /^(?:[01]\d|2[0-3]):[0-5]\d$/.test(String(slot).trim()));
        const invalidCount = slots.length - validSlots.length;
        const scheduleStatus = !slots.length ? "Chưa đặt giờ" : invalidCount ? "Giờ không hợp lệ" : "Theo lịch";
        const badgeClass = !slots.length || invalidCount ? "badge-warn" : "badge-safe";
        return `
      <div class="list-item">
        <div class="list-item-main">
          <strong>${escapeHtml(m.name)}</strong>
          <span class="list-item-sub">${escapeHtml(m.dosage)} • Giờ nhắc: ${escapeHtml(validSlots.join(", ") || "Chưa đặt giờ")}${invalidCount ? ` • Có ${invalidCount} giờ sai định dạng, cần sửa` : ""}</span>
        </div>
        <div class="list-item-actions">
          <span class="badge ${badgeClass}">${scheduleStatus}</span>
          <button class="btn btn-danger-outline btn-sm btn-del-med" type="button" data-med-index="${idx}">Xóa</button>
        </div>
      </div>
    `;
      })
      .join("") || `<div class="list-item">Chưa có thuốc nào trong đơn. Hãy thêm ở form phía trên.</div>`;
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
        const payload = item.payload ?? {};
        const payloadKeys = payload && typeof payload === "object" ? Object.keys(payload).length : 0;
        return `
        <div class="list-item">
          <div class="list-item-main">
            <strong>${escapeHtml(item.channel)} • ${escapeHtml(ev)}</strong>
            <span class="list-item-sub">${escapeHtml(time)} • ${payloadKeys} trường dữ liệu</span>
            <details class="ws-log-payload">
              <summary>Xem dữ liệu sự kiện</summary>
              <pre>${escapeHtml(JSON.stringify(payload, null, 2))}</pre>
            </details>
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
    age: Number(document.getElementById("profAge")?.value) || user.age || null,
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
  const schedule = parseMedicationSchedule(document.getElementById("medInputSchedule").value);
  if (schedule === null) return;

  const currentMeds = [...(currentState?.user_profile?.current_medications || [])];
  currentMeds.push({ name, dosage, schedule });
  await saveMedicalProfile(currentMeds);
  e.target.reset();
});

document.getElementById("medScheduleList")?.addEventListener("click", async (e) => {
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
  const loc = currentState?.latest_location;
  const lookupKey = loc && typeof loc.lat === "number" && typeof loc.lng === "number"
    ? `${loc.lat.toFixed(4)},${loc.lng.toFixed(4)},${rad}`
    : `no-location,${rad}`;
  lastNearbyLookupAt = Date.now();
  lastNearbyLookupKey = lookupKey;
  listEl.innerHTML = `<div class="list-item">Đang dò cơ sở y tế trong bán kính ${rad} km...</div>`;
  try {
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

function maybeFetchNearbyMedical(loc) {
  const sosStatus = currentState?.sos_state?.status;
  if (!isBackendConnected || !currentUser || !loc || !["VERIFYING", "ESCALATED"].includes(sosStatus)) return;
  const radius = Number(document.getElementById("nearbyRadiusSelect")?.value || 5);
  const key = `${loc.lat.toFixed(4)},${loc.lng.toFixed(4)},${radius}`;
  if (key === lastNearbyLookupKey) return;
  if (Date.now() - lastNearbyLookupAt < NEARBY_LOOKUP_MIN_INTERVAL_MS) return;
  fetchNearbyMedical(radius);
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
document.getElementById("btnSosCancel")?.addEventListener("click", () => {
  ttsDispatcher.cancel();
  sendAction("/api/v1/sos/cancel");
});
document.getElementById("btnSosEscalate")?.addEventListener("click", () =>
  sendAction("/api/v1/sos/escalate", { force: true })
);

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


initializePhoneClientQr();
checkAuthSession();
