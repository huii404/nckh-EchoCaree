// Bản đồ minh họa trong tab Camera AI. Không dùng để định vị hay cảnh báo va chạm.
(() => {
  const STORAGE_KEY = "echocaree.houseMapMockup.v2";
  const defaults = {
    name: "Nhà mẫu ít vật cản (giả lập)", width: 8, length: 8, measured: false,
    rooms: [
      { name: "Khu vực mở", x: 0, y: 0, w: 8, h: 8 },
      { name: "Vách thử", x: 5.7, y: 0, w: 0.12, h: 3.2 },
      { name: "Vách thử", x: 2.2, y: 5.4, w: 2.4, h: 0.12 },
    ],
  };
  const $ = (id) => document.getElementById(id);
  let state = load();
  let cameraTimer = null;
  let gpsOrigin = null;
  let latestCameraFix = null;
  let mapGeometry = null;

  function load() {
    try {
      const parsed = JSON.parse(localStorage.getItem(STORAGE_KEY));
      if (parsed && Number(parsed.width) > 0 && Number(parsed.length) > 0) {
        return { ...defaults, ...parsed, measured: false };
      }
    } catch { /* use initial mockup */ }
    return structuredClone(defaults);
  }

  function persist() {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); } catch { /* private mode */ }
  }

  function safeText(value) {
    return String(value).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  }

  function render() {
    const host = $("houseMapCanvas");
    if (!host) return;
    const w = Number(state.width), h = Number(state.length);
    const pad = 55, viewW = 900, viewH = 480;
    const scale = Math.min((viewW - pad * 2) / w, (viewH - pad * 2) / h);
    const x0 = (viewW - w * scale) / 2, y0 = (viewH - h * scale) / 2;
    const x = (v) => x0 + v * scale, y = (v) => y0 + (h - v) * scale;
    const colors = ["#24445b", "#64748b", "#64748b"];
    mapGeometry = { viewW, viewH, x0, y0, w, h, scale, x, y };
    let svg = `<svg viewBox="0 0 ${viewW} ${viewH}" role="img" aria-label="Map giả lập ${safeText(state.name)}" xmlns="http://www.w3.org/2000/svg">`;
    svg += `<rect x="${x0}" y="${y0}" width="${w * scale}" height="${h * scale}" rx="4" fill="#101d2b" stroke="#8298aa" stroke-width="4"/>`;
    state.rooms.forEach((r, i) => {
      const rxm = r.x / defaults.width * w, rym = r.y / defaults.length * h;
      const rwm = r.w / defaults.width * w, rhm = r.h / defaults.length * h;
      const rx = x(rxm), ry = y(rym + rhm), rw = rwm * scale, rh = rhm * scale;
      svg += `<rect x="${rx}" y="${ry}" width="${rw}" height="${rh}" fill="${colors[i % colors.length]}" fill-opacity=".56" stroke="#9eb1bf" stroke-width="2" stroke-dasharray="7 5"/>`;
      svg += `<text x="${rx + rw / 2}" y="${ry + rh / 2}" text-anchor="middle" dominant-baseline="middle" fill="#e4edf5" font-size="${Math.min(16, Math.max(10, scale * .22))}">${safeText(r.name)}</text>`;
    });
    svg += `<g id="phoneCameraMarker" visibility="hidden"><circle id="phoneCameraAccuracy" cx="0" cy="0" r="0" fill="#ef4444" fill-opacity=".16" stroke="#fca5a5" stroke-width="2"/><circle cx="0" cy="0" r="10" fill="#ef4444" stroke="#fff" stroke-width="3"/><text x="14" y="-12" fill="#fff" stroke="#101d2b" stroke-width="3" paint-order="stroke" font-size="16" font-weight="700">CAM</text></g>`;
    svg += `<text x="${viewW / 2}" y="${y0 - 15}" text-anchor="middle" fill="#e3edf6" font-size="14">${w.toFixed(2)} m · kích thước mẫu</text>`;
    svg += `<text x="${x0 + w * scale + 14}" y="${viewH / 2}" transform="rotate(90 ${x0 + w * scale + 14} ${viewH / 2})" text-anchor="middle" fill="#e3edf6" font-size="14">${h.toFixed(2)} m · mẫu</text>`;
    svg += `</svg>`;
    host.innerHTML = svg;
    updateCameraMarker();
    $("houseMapState").textContent = "Bố cục mẫu để hình dung · số đo thực cần tự xác minh";
  }

  function setPhoneCameraGps(lat, lng, accuracy = 5) {
    lat = Number(lat); lng = Number(lng); accuracy = Number(accuracy);
    if (!Number.isFinite(lat) || !Number.isFinite(lng)) return;
    if (!gpsOrigin) gpsOrigin = { lat, lng };
    latestCameraFix = { lat, lng, accuracy: Number.isFinite(accuracy) ? accuracy : 5, at: Date.now() };
    updateCameraMarker();
  }

  function updateCameraMarker() {
    const marker = $("phoneCameraMarker"), accuracyCircle = $("phoneCameraAccuracy");
    const status = $("houseMapCameraState");
    if (!marker || !mapGeometry) return;
    if (!latestCameraFix || !gpsOrigin) {
      marker.setAttribute("visibility", "hidden");
      if (status) status.textContent = "Chờ GPS thật từ điện thoại";
      return;
    }
    const g = mapGeometry;
    const north = (latestCameraFix.lat - gpsOrigin.lat) * 111320;
    const east = (latestCameraFix.lng - gpsOrigin.lng) * 111320 * Math.cos(gpsOrigin.lat * Math.PI / 180);
    const rawX = g.w / 2 + east, rawY = g.h / 2 + north;
    const mapX = Math.max(0.15, Math.min(g.w - 0.15, rawX));
    const mapY = Math.max(0.15, Math.min(g.h - 0.15, rawY));
    marker.setAttribute("transform", `translate(${g.x(mapX)} ${g.y(mapY)})`);
    marker.setAttribute("visibility", "visible");
    if (accuracyCircle) accuracyCircle.setAttribute("r", String(Math.max(8, Math.min(75, latestCameraFix.accuracy * g.scale))));
    const clipped = rawX !== mapX || rawY !== mapY;
    if (status) status.textContent = `GPS điện thoại thật · ±${latestCameraFix.accuracy.toFixed(0)} m${clipped ? " · ngoài vùng mẫu (ghim mép)" : ""}`;
  }

  window.setHouseMapPhoneCameraGps = setPhoneCameraGps;

  function updateCameraStatus() {
    const img = $("liveFeed"), fresh = img?.complete && img.naturalWidth > 0 && !img.src.startsWith("data:image/svg+xml");
    const badge = $("houseMapCameraState");
    if (!badge) return;
    if (latestCameraFix) {
      const ageSeconds = Math.max(0, Math.round((Date.now() - latestCameraFix.at) / 1000));
      badge.textContent = `${fresh ? "Có hình" : "Chưa có hình"} · GPS điện thoại ±${latestCameraFix.accuracy.toFixed(0)} m${ageSeconds > 15 ? ` · GPS cũ ${ageSeconds}s` : ""}`;
    } else {
      badge.textContent = fresh ? "Đang nhận hình · chờ GPS điện thoại" : "Chờ GPS thật từ điện thoại";
    }
  }

  function exportJson() {
    const payload = {
      schema_version: 1,
      room_name: state.name,
      room_size_m: { width: Number(state.width), length: Number(state.length) },
      map_status: "mockup_needs_real_measurement",
      dimensions_source: "mockup_only",
      static_landmarks: [], movable_objects: [],
      map_features: state.rooms.map((r, i) => ({
        id: `mock-room-${i + 1}`, type: "polygon", name: r.name,
        points: (() => {
          const x = r.x / defaults.width * Number(state.width), y = r.y / defaults.length * Number(state.length);
          const w = r.w / defaults.width * Number(state.width), h = r.h / defaults.length * Number(state.length);
          return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]];
        })(),
        stroke: "#9eb1bf", fill: "#00000000", width_m: 0.08,
        source: "mockup_template", dimensions_verified: false,
      })),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob), a = document.createElement("a");
    a.href = url; a.download = "echocaree_house_map_mockup.json"; a.click(); URL.revokeObjectURL(url);
  }

  $("houseMapReset")?.addEventListener("click", () => {
    state = structuredClone(defaults); persist(); render();
  });
  $("houseMapExport")?.addEventListener("click", exportJson);
  $("liveFeed")?.addEventListener("load", updateCameraStatus);
  render(); updateCameraStatus();
  cameraTimer = setInterval(updateCameraStatus, 1200);
  window.addEventListener("beforeunload", () => clearInterval(cameraTimer), { once: true });
})();
