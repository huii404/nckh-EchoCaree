// --- Luồng Camera, Telemetry & GPS trực tiếp từ Điện thoại (/ws/dashboard_feed) ---
let phoneFeedSocket = null;
let phoneFeedReconnectTimer = null;
let currentPhoneAiData = null;
let lastPhoneAiAt = 0;
let lastPhoneBlobUrl = null;
const _dashboardMiniMapCenter = 120;
const _dashboardMiniMapNs = "http://www.w3.org/2000/svg";
let dashboardIndoorMap = null;
let dashboardIndoorPosition = null;
let dashboardIndoorPositionAt = 0;
let dashboardMiniMapRaf = null;
let dashboardPhoneCameraActive = false;
let dashboardIndoorHeading = null;

function createMiniMapSvgElement(name, attrs = {}) {
  const node = document.createElementNS(_dashboardMiniMapNs, name);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
  return node;
}
document.getElementById("indoorMapFile")?.addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (!file) return;
  const status = document.getElementById("indoorMapUploadStatus");
  try {
    if (file.size > 256 * 1024) throw new Error("File vượt quá 256 KB.");
    const body = await file.text();
    const isCsv = file.name.toLowerCase().endsWith(".csv");
    if (!isCsv) JSON.parse(body);
    const response = await fetch("/api/v1/map/upload", { method: "POST", headers: { "Content-Type": isCsv ? "text/csv; charset=utf-8" : "application/json" }, body });
    const result = await response.json();
    if (!response.ok) throw new Error(Array.isArray(result.detail) ? result.detail.join("; ") : result.detail || "Không nạp được sơ đồ.");
    renderDashboardIndoorMap(result);
    if (status) status.textContent = `Đã nạp: ${result.room_name}`;
  } catch (error) {
    if (status) status.textContent = `Lỗi sơ đồ: ${error.message}`;
  } finally {
    event.target.value = "";
  }
});

function setDashboardMiniMapStatus(text) {
  const status = document.getElementById("dashboardIndoorMiniMapStatus");
  const map = document.getElementById("dashboardIndoorMiniMap");
  const detail = document.getElementById("indoorMapUploadStatus");
  if (status) status.textContent = text;
  if (map) map.setAttribute("aria-label", `Bản đồ trong nhà: ${text}`);
  if (detail) detail.textContent = text;
}

function renderDashboardIndoorMap(data) {
  if (dashboardMiniMapRaf !== null) cancelAnimationFrame(dashboardMiniMapRaf);
  dashboardMiniMapRaf = null;
  const layer = document.getElementById("dashboardIndoorMiniMapLayer");
  dashboardIndoorMap = data?.available && data.bounds_m ? data : null;
  dashboardIndoorPosition = null;
  dashboardIndoorPositionAt = 0;
  dashboardIndoorHeading = null;
  if (layer) layer.replaceChildren();
  if (!dashboardIndoorMap) {
    const title = document.getElementById("dashboardIndoorMiniMapTitle");
    if (title) title.textContent = "BẢN ĐỒ NHÀ";
    setDashboardMiniMapStatus(data?.available === false ? "CẦN MAP ĐO THỰC" : "ĐANG CHỜ MAP");
    return;
  }

  const width = Number(data.bounds_m.width);
  const length = Number(data.bounds_m.length);
  if (!(Number.isFinite(width) && width > 0 && Number.isFinite(length) && length > 0)) {
    dashboardIndoorMap = null;
    setDashboardMiniMapStatus("Kích thước bản đồ không hợp lệ");
    return;
  }
  const room = createMiniMapSvgElement("rect", {
    fill: "rgba(56, 189, 248, 0.08)", stroke: "rgba(186, 230, 253, 0.9)", "stroke-width": 1.8,
  });
  const grid = createMiniMapSvgElement("g", { stroke: "rgba(148, 163, 184, 0.22)", "stroke-width": 0.7, fill: "none" });
  const gridScale = 208 / Math.max(0.1, Math.min(Math.max(width, length), 6));
  const gridStep = Math.max(1, Math.ceil(Math.max(width, length) / 120));
  for (let x = 0; x <= width; x += gridStep) {
    grid.append(createMiniMapSvgElement("line", { x1: x * gridScale, y1: 0, x2: x * gridScale, y2: -length * gridScale }));
  }
  for (let y = 0; y <= length; y += gridStep) {
    grid.append(createMiniMapSvgElement("line", { x1: 0, y1: -y * gridScale, x2: width * gridScale, y2: -y * gridScale }));
  }
  layer.append(room, grid);
  for (const [index, landmark] of (data.landmarks || []).entries()) {
    const marker = createMiniMapSvgElement("circle", {
      r: 3.2, fill: "#bae6fd", stroke: "#0c4a6e", "stroke-width": 1,
    });
    marker.dataset.index = String(index);
    const markerTitle = createMiniMapSvgElement("title");
    markerTitle.textContent = String(landmark.label || "Mốc cố định");
    marker.append(markerTitle);
    layer.append(marker);
  }
  for (const [index, object] of (data.objects || []).entries()) {
    const marker = createMiniMapSvgElement("path", {
      d: "M 0 -4.5 L 4.5 0 L 0 4.5 L -4.5 0 Z",
      fill: "#fbbf24", stroke: "#78350f", "stroke-width": 1.2,
    });
    marker.dataset.mapObjectIndex = String(index);
    marker.append(createMiniMapSvgElement("title"));
    marker.querySelector("title").textContent = String(object.label || "Vật thể");
    layer.append(marker);
  }
  for (const [index, fixture] of (data.fixtures || []).entries()) {
    const shape = fixture.shape === "circle" ? "circle" : "rect";
    const node = createMiniMapSvgElement(shape, {
      fill: "rgba(251, 191, 36, 0.42)", stroke: "#fbbf24", "stroke-width": 1.5,
      "data-fixture-index": index,
    });
    const title = createMiniMapSvgElement("title");
    title.textContent = String(fixture.label || "Đồ nội thất");
    node.append(title);
    layer.append(node);
  }
  for (const [index, wall] of (data.walls || []).entries()) {
    const line = createMiniMapSvgElement("line", {
      stroke: wall.style === "dashed" ? "#7dd3fc" : "#f8fafc",
      "stroke-width": Math.max(2, Number(wall.thickness_m || 0.12) * 12),
      "stroke-dasharray": wall.style === "dashed" ? "5 4" : "none",
      "data-wall-index": index,
    });
    layer.append(line);
  }
  const player = createMiniMapSvgElement("g", { id: "dashboardIndoorMiniMapPlayer", display: "none" });
  player.append(createMiniMapSvgElement("circle", { r: 11, fill: "#0f172a", stroke: "#7dd3fc", "stroke-width": 2 }));
  player.append(createMiniMapSvgElement("path", { d: "M 0 -9 L -5 3 L 0 1 L 5 3 Z", fill: "#fbbf24", "data-heading-arrow": "" }));
  player.append(createMiniMapSvgElement("circle", { cy: 2, r: 3.5, fill: "#f8fafc" }));
  layer.append(player);
  const orientationNote = document.getElementById("dashboardIndoorMiniMapTitle");
  if (orientationNote) {
    orientationNote.textContent = "SƠ ĐỒ NHÀ · ĐẦU MŨI TÊN = HƯỚNG ĐIỆN THOẠI";
    orientationNote.title = "Mũi tên chỉ hướng la bàn của điện thoại; chấm biểu thị vị trí ước lượng từ số bước.";
  }
  const title = document.getElementById("dashboardIndoorMiniMapTitle");
  if (title) {
    title.textContent = "SƠ ĐỒ NHÀ · HƯỚNG ĐIỆN THOẠI";
    title.title = `${data.room_name || "Bản đồ trong nhà"}. Mũi tên là hướng la bàn của điện thoại; chấm di chuyển theo bước chân.`;
  }
  setDashboardMiniMapStatus(data.message || "Đang chờ định vị từ camera");
  const initial = data.initial_position_m;
  if (Array.isArray(initial) && initial.length === 2) {
    updateDashboardIndoorPosition({ position: { x_m: Number(initial[0]), y_m: Number(initial[1]), confidence: "approximate" }, message: "Vị trí khởi đầu ước lượng" });
  }
  drawDashboardIndoorMap();
}

function drawDashboardIndoorMap() {
  if (!dashboardIndoorMap) return;
  const layer = document.getElementById("dashboardIndoorMiniMapLayer");
  if (!layer) return;
  const width = Number(dashboardIndoorMap.bounds_m.width);
  const length = Number(dashboardIndoorMap.bounds_m.length);
  const viewSpan = Math.min(Math.max(width, length), 6);
  const pos = dashboardIndoorPosition;
  const centerX = pos ? (width <= viewSpan ? width / 2 : Math.max(viewSpan / 2, Math.min(width - viewSpan / 2, pos.x_m))) : width / 2;
  const centerY = pos ? (length <= viewSpan ? length / 2 : Math.max(viewSpan / 2, Math.min(length - viewSpan / 2, pos.y_m))) : length / 2;
  const scale = 208 / Math.max(0.1, viewSpan);
  const px = (x) => _dashboardMiniMapCenter + (x - centerX) * scale;
  const py = (y) => _dashboardMiniMapCenter - (y - centerY) * scale;

  const room = layer.querySelector("rect");
  if (room) {
    room.setAttribute("x", String(px(0)));
    room.setAttribute("y", String(py(length)));
    room.setAttribute("width", String(width * scale));
    room.setAttribute("height", String(length * scale));
  }
  const grid = layer.querySelector("g");
  if (grid) {
    grid.setAttribute("transform", `translate(${px(0)} ${py(0)})`);
  }
  for (const marker of layer.querySelectorAll("circle[data-index]")) {
    const landmark = dashboardIndoorMap.landmarks?.[Number(marker.dataset.index)];
    if (!landmark) continue;
    marker.setAttribute("cx", String(px(Number(landmark.x_m))));
    marker.setAttribute("cy", String(py(Number(landmark.y_m))));
  }
  for (const marker of layer.querySelectorAll("[data-map-object-index]")) {
    const object = dashboardIndoorMap.objects?.[Number(marker.dataset.mapObjectIndex)];
    if (!object) continue;
    marker.setAttribute("transform", `translate(${px(Number(object.x_m))} ${py(Number(object.y_m))})`);
  }
  for (const line of layer.querySelectorAll("[data-wall-index]")) {
    const wall = dashboardIndoorMap.walls?.[Number(line.dataset.wallIndex)];
    if (!wall) continue;
    line.setAttribute("x1", String(px(Number(wall.from_m[0]))));
    line.setAttribute("y1", String(py(Number(wall.from_m[1]))));
    line.setAttribute("x2", String(px(Number(wall.to_m[0]))));
    line.setAttribute("y2", String(py(Number(wall.to_m[1]))));
    line.setAttribute("stroke-width", String(Math.max(2, Number(wall.thickness_m || 0.12) * scale)));
  }
  for (const node of layer.querySelectorAll("[data-fixture-index]")) {
    const fixture = dashboardIndoorMap.fixtures?.[Number(node.dataset.fixtureIndex)];
    if (!fixture) continue;
    const [fx, fy] = fixture.position_m.map(Number);
    if (fixture.shape === "circle") {
      node.setAttribute("cx", String(px(fx)));
      node.setAttribute("cy", String(py(fy)));
      node.setAttribute("r", String(Number(fixture.radius_m) * scale));
    } else {
      const w = Number(fixture.width_m) * scale;
      const h = Number(fixture.length_m) * scale;
      node.setAttribute("x", String(px(fx) - w / 2));
      node.setAttribute("y", String(py(fy) - h / 2));
      node.setAttribute("width", String(w));
      node.setAttribute("height", String(h));
    }
  }
  const player = layer.querySelector("#dashboardIndoorMiniMapPlayer");
  if (player) {
    if (pos) {
      player.setAttribute("transform", `translate(${px(pos.x_m)} ${py(pos.y_m)})`);
      const arrow = player.querySelector("[data-heading-arrow]");
      arrow?.setAttribute("transform", `rotate(${dashboardIndoorHeading ?? 0})`);
      arrow?.setAttribute("visibility", dashboardIndoorHeading === null ? "hidden" : "visible");
      player.setAttribute("display", "inline");
    } else {
      player.setAttribute("display", "none");
    }
  }
}

function updateDashboardIndoorPosition(data) {
  if (!dashboardIndoorMap || !data) return;
  const pos = data.position;
  if (!pos || !["high", "medium", "approximate"].includes(String(pos.confidence || "").toLowerCase())) {
    const message = data.message || "Chưa đủ mốc để định vị";
    const explicitlyInactive = /camera.*(tắt|ngắt kết nối|mất kết nối)/i.test(message);
    if (
      dashboardIndoorPosition
      && !explicitlyInactive
      && performance.now() - dashboardIndoorPositionAt < 3500
    ) {
      setDashboardMiniMapStatus(`${message} · giữ vị trí gần nhất`);
      return;
    }
    if (dashboardMiniMapRaf) cancelAnimationFrame(dashboardMiniMapRaf);
    dashboardMiniMapRaf = null;
    const initial = dashboardIndoorMap.initial_position_m;
    const width = Number(dashboardIndoorMap.bounds_m.width);
    const length = Number(dashboardIndoorMap.bounds_m.length);
    dashboardIndoorPosition = Array.isArray(initial) && initial.length === 2
      && initial.every(Number.isFinite) && initial[0] >= 0 && initial[0] <= width
      && initial[1] >= 0 && initial[1] <= length
      ? { x_m: initial[0], y_m: initial[1] } : null;
    dashboardIndoorHeading = null;
    dashboardIndoorPositionAt = 0;
    drawDashboardIndoorMap();
    setDashboardMiniMapStatus(dashboardIndoorPosition ? "Mốc khởi đầu · chưa có vị trí trực tiếp" : message);
    return;
  }
  const x = Number(pos.x_m);
  const y = Number(pos.y_m);
  const width = Number(dashboardIndoorMap.bounds_m.width);
  const length = Number(dashboardIndoorMap.bounds_m.length);
  if (![x, y].every(Number.isFinite) || x < 0 || y < 0 || x > width || y > length) {
    updateDashboardIndoorPosition({ message: "Vị trí ngoài phạm vi bản đồ" });
    return;
  }
  const target = { x_m: x, y_m: y };
  dashboardIndoorHeading = Number.isFinite(pos.heading_deg) ? pos.heading_deg : null;
  dashboardIndoorPositionAt = performance.now();
  if (dashboardMiniMapRaf) cancelAnimationFrame(dashboardMiniMapRaf);
  if (!dashboardIndoorPosition || (Math.abs(dashboardIndoorPosition.x_m - x) < 0.001 && Math.abs(dashboardIndoorPosition.y_m - y) < 0.001)) {
    dashboardIndoorPosition = target;
    drawDashboardIndoorMap();
  } else {
    const start = { ...dashboardIndoorPosition };
    const startedAt = performance.now();
    const animate = (now) => {
      const t = Math.min(1, (now - startedAt) / 450);
      const eased = t * (2 - t);
      dashboardIndoorPosition = {
        x_m: start.x_m + (target.x_m - start.x_m) * eased,
        y_m: start.y_m + (target.y_m - start.y_m) * eased,
      };
      drawDashboardIndoorMap();
      if (t < 1) dashboardMiniMapRaf = requestAnimationFrame(animate);
      else dashboardMiniMapRaf = null;
    };
    dashboardMiniMapRaf = requestAnimationFrame(animate);
  }
  setDashboardMiniMapStatus(data.message || "Vị trí ước lượng từ bước chân");
}

function disconnectPhoneDashboardFeed() {
  if (phoneFeedReconnectTimer) {
    clearTimeout(phoneFeedReconnectTimer);
    phoneFeedReconnectTimer = null;
  }
  if (phoneFeedSocket) {
    phoneFeedSocket.onclose = null;
    phoneFeedSocket.close();
    phoneFeedSocket = null;
  }
  if (lastPhoneBlobUrl) URL.revokeObjectURL(lastPhoneBlobUrl);
  lastPhoneBlobUrl = null;
}

function connectPhoneDashboardFeed() {
  if (!window.location.protocol.startsWith("http")) return;
  if (phoneFeedSocket && phoneFeedSocket.readyState <= WebSocket.OPEN) return;
  const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${wsProto}//${window.location.host}/ws/dashboard_feed`;
  phoneFeedSocket = new WebSocket(wsUrl);
  phoneFeedSocket.binaryType = "blob";

  const phoneBadge = document.getElementById("phoneStatusBadge");
  const liveFeed = document.getElementById("liveFeed");
  if (liveFeed && !liveFeed.dataset.hudBound) {
    liveFeed.dataset.hudBound = "1";
    liveFeed.onload = () => drawPhoneAiHud();
  }

  phoneFeedSocket.onopen = () => {
    if (phoneBadge) {
      phoneBadge.textContent = "Đang chờ điện thoại (/phone)";
      phoneBadge.className = "badge badge-neutral";
    }
  };

  phoneFeedSocket.onclose = () => {
    dashboardPhoneCameraActive = false;
    currentPhoneAiData = null;
    lastPhoneAiAt = 0;
    const aiBadge = document.getElementById("cameraStatusBadge");
    if (aiBadge) {
      aiBadge.textContent = "Mất kết nối camera";
      aiBadge.className = "badge badge-warn";
    }
    const fpsBadge = document.getElementById("telemetryFps");
    if (fpsBadge) fpsBadge.textContent = "0 FPS";
    drawPhoneAiHud();
    updateDashboardIndoorPosition({ position: null, message: "Mất kết nối luồng camera." });
    if (phoneBadge) {
      phoneBadge.textContent = "Mất kết nối luồng điện thoại";
      phoneBadge.className = "badge badge-warn";
    }
    if (currentUser && !phoneFeedReconnectTimer) {
      phoneFeedReconnectTimer = setTimeout(() => {
        phoneFeedReconnectTimer = null;
        connectPhoneDashboardFeed();
      }, 2500);
    }
  };

  phoneFeedSocket.onmessage = async (event) => {
    if (event.data instanceof Blob) {
      if (!dashboardPhoneCameraActive) return;
      const phoneBadge = document.getElementById("phoneStatusBadge");
      if (phoneBadge) {
        phoneBadge.textContent = "Camera điện thoại đang phát";
        phoneBadge.className = "badge badge-safe";
      }
      if (lastPhoneBlobUrl) URL.revokeObjectURL(lastPhoneBlobUrl);
      lastPhoneBlobUrl = URL.createObjectURL(event.data);
      if (liveFeed) liveFeed.src = lastPhoneBlobUrl;
      return;
    }

    try {
      const msg = JSON.parse(event.data);
      if (msg.type === "TELEMETRY") {
        handlePhoneTelemetry(msg);
      } else if (msg.type === "AI_DETECTION") {
        currentPhoneAiData = msg.data;
        lastPhoneAiAt = Date.now();
        renderPhoneAiResult(currentPhoneAiData);
        drawPhoneAiHud();
      } else if (msg.type === "INDOOR_MAP") {
        renderDashboardIndoorMap(msg.data);
      } else if (msg.type === "INDOOR_POSITION") {
        updateDashboardIndoorPosition(msg.data);
      } else if (msg.type === "PHONE_STATUS") {
        if (phoneBadge) {
          if (msg.connected) {
            phoneBadge.textContent = `Đã kết nối điện thoại (${msg.count || 1})`;
            phoneBadge.className = "badge badge-safe";
          } else {
            phoneBadge.textContent = "Đang chờ điện thoại kết nối...";
            phoneBadge.className = "badge badge-neutral";
          }
        }
      } else if (msg.type === "CAMERA_STATUS") {
        dashboardPhoneCameraActive = Boolean(msg.active);
        if (phoneBadge) {
          phoneBadge.textContent = msg.active
            ? "Camera bật · đang nối hình ảnh"
            : "Điện thoại kết nối · camera đã tắt";
          phoneBadge.className = "badge badge-neutral";
        }
        if (!msg.active) {
          if (liveFeed) liveFeed.removeAttribute("src");
          if (lastPhoneBlobUrl) URL.revokeObjectURL(lastPhoneBlobUrl);
          lastPhoneBlobUrl = null;
          currentPhoneAiData = null;
          drawPhoneAiHud();
        }
      } else if (msg.type === "MAP_COLLISION") {
        setDashboardMiniMapStatus(`Cảnh báo va chạm: ${msg.label || "vật cản"}`);
      } else if (msg.type === "GPS" || msg.type === "REAL_ADDRESS") {
        if (msg.lat != null && msg.lng != null) {
          const latVal = Number(msg.lat);
          const lngVal = Number(msg.lng);
          const accuracyVal = Number(msg.accuracy || 5);
          if (!Number.isFinite(latVal) || !Number.isFinite(lngVal)) return;
          if (currentState) {
            currentState.latest_location = {
              lat: latVal,
              lng: lngVal,
              accuracy_m: accuracyVal,
              address: msg.address || currentState.latest_location?.address,
              source: "phone_hardware_gps",
            };
          }
          const coordsEl = document.getElementById("gpsCoords");
          const addrEl = document.getElementById("gpsAddress");
          const metaEl = document.getElementById("gpsMeta");
          const linkEl = document.getElementById("gpsMapLink");
          if (coordsEl) coordsEl.textContent = `${latVal.toFixed(5)}, ${lngVal.toFixed(5)}`;
          if (addrEl && msg.address) addrEl.textContent = `Địa chỉ: ${msg.address}`;
          if (metaEl) metaEl.textContent = `GPS Điện thoại thật (±${msg.accuracy || 5}m)`;
          if (linkEl) {
            linkEl.href = `https://maps.google.com/?q=${encodeURIComponent(latVal)},${encodeURIComponent(lngVal)}`;
            linkEl.classList.remove("hidden");
          }
        }
      } else if (msg.type === "FALL_ALERT") {
        const fallEl = document.getElementById("dispFallState");
        if (fallEl) {
          fallEl.textContent = "CẢNH BÁO TÉ NGÃ KHẨN CẤP!";
          fallEl.style.color = "#ef4444";
        }
        setCameraSafetyCard(true, "Phát hiện sự kiện té ngã từ điện thoại");
        fetchNearbyMedical(5);
      }
    } catch {
      // Ignore malformed WS message
    }
  };
}

function handlePhoneTelemetry(t) {
  const stepsEl = document.getElementById("dispSteps");
  const cadEl = document.getElementById("dispCadence");
  const accelEl = document.getElementById("dispAccel");
  const fallEl = document.getElementById("dispFallState");
  const pitchEl = document.getElementById("dispPitch");
  const orientEl = document.getElementById("dispOrientation");

  // The threshold matches phone-side fall detection; each fresh sample can clear a past warning.
  const acceleration = Number(t.accel?.mag);
  const fallDetected = Number.isFinite(acceleration) && acceleration > 24.0;
  setCameraSafetyCard(fallDetected, fallDetected
    ? `Gia tốc ${acceleration.toFixed(2)} m/s² vượt ngưỡng 24 m/s²`
    : "Chưa phát hiện gia tốc bất thường");

  if (t.steps !== undefined && stepsEl) {
    stepsEl.textContent = t.steps;
    if (cadEl) cadEl.textContent = t.simMode === "walk" ? "Nhịp: ~105 bước/phút" : "Nhịp: Bình thường";
  }
  if (t.accel && accelEl) {
    accelEl.textContent = `${(Number.isFinite(acceleration) ? acceleration : 9.81).toFixed(2)} m/s²`;
    if (fallEl) {
      fallEl.textContent = fallDetected ? "CẢNH BÁO TÉ NGÃ!" : "An toàn";
      fallEl.style.color = fallDetected ? "#ef4444" : "";
    }
  }
  if (t.orientation && pitchEl) {
    const p = Number(t.orientation.pitch ?? 0);
    const r = Number(t.orientation.roll ?? 0);
    const h = Number(t.orientation.heading ?? 0);
    if (![p, r, h].every(Number.isFinite)) return;
    let posture = "Thẳng đứng";
    if (p > 25) posture = "Cúi về trước";
    else if (p < -15) posture = "Ngửa ra sau";
    else if (r > 20) posture = "Nghiêng phải";
    else if (r < -20) posture = "Nghiêng trái";
    pitchEl.textContent = `${posture} (${p.toFixed(1)}°)`;
    if (orientEl) orientEl.textContent = `Roll: ${r.toFixed(1)}° · Hướng: ${h.toFixed(1)}°`;
  }
}

function setCameraSafetyCard(isDanger, detail) {
  const card = document.getElementById("sensorSafetyCard");
  const value = document.getElementById("sensorSafetyValue");
  const description = document.getElementById("sensorSafetyDetail");
  if (!card || !value || !description) return;
  // SOS state comes from the dashboard API and must not be overwritten by a normal sensor sample.
  if (card.classList.contains("is-sos")) return;
  card.classList.toggle("is-danger", isDanger);
  card.classList.toggle("is-safe", !isDanger);
  value.textContent = isDanger ? "CẢNH BÁO TÉ NGÃ" : "AN TOÀN";
  description.textContent = detail;
}

function renderPhoneAiResult(aiData) {
  if (!aiData) return;
  const statusBadge = document.getElementById("cameraStatusBadge");
  const fpsBadge = document.getElementById("telemetryFps");

  const latMs = Number(aiData.latency_ms || 0);
  if (fpsBadge && latMs > 0) {
    fpsBadge.textContent = `${(1000 / Math.max(1, latMs)).toFixed(1)} FPS`;
  }
  if (statusBadge) {
    const cnt = (aiData.boxes || []).length;
    statusBadge.textContent = aiData.danger_proximity
      ? "CẢNH BÁO VẬT CẢN GẦN"
      : cnt ? `Phát hiện ${cnt} đối tượng` : "Không phát hiện vật thể";
    statusBadge.className = aiData.danger_proximity ? "badge badge-danger" : cnt ? "badge badge-safe" : "badge badge-neutral";
  }
}

function mapPhoneBoxToCanvas(box, imageEl, canvasWidth, canvasHeight) {
  const bbox = box && box.bbox;
  const sourceWidth = imageEl.naturalWidth;
  const sourceHeight = imageEl.naturalHeight;
  if (!Array.isArray(bbox) || bbox.length < 4 || !sourceWidth || !sourceHeight) return null;

  const fit = window.getComputedStyle(imageEl).objectFit || "fill";
  let scaleX = canvasWidth / sourceWidth;
  let scaleY = canvasHeight / sourceHeight;
  let offsetX = 0;
  let offsetY = 0;

  if (fit === "cover" || fit === "contain" || fit === "scale-down") {
    const containScale = Math.min(scaleX, scaleY);
    const coverScale = Math.max(scaleX, scaleY);
    const scale = fit === "cover" ? coverScale : (fit === "scale-down" ? Math.min(1, containScale) : containScale);
    scaleX = scale;
    scaleY = scale;
    offsetX = (canvasWidth - sourceWidth * scale) / 2;
    offsetY = (canvasHeight - sourceHeight * scale) / 2;
  } else if (fit === "none") {
    scaleX = 1;
    scaleY = 1;
    offsetX = (canvasWidth - sourceWidth) / 2;
    offsetY = (canvasHeight - sourceHeight) / 2;
  }

  return {
    x: Number(bbox[0]) * scaleX + offsetX,
    y: Number(bbox[1]) * scaleY + offsetY,
    width: (Number(bbox[2]) - Number(bbox[0])) * scaleX,
    height: (Number(bbox[3]) - Number(bbox[1])) * scaleY,
  };
}

function drawPhoneAiHud() {
  const liveFeed = document.getElementById("liveFeed");
  const hudCanvas = document.getElementById("hudCanvas");
  if (!liveFeed || !hudCanvas || !liveFeed.naturalWidth || !liveFeed.naturalHeight) return;
  const hudCtx = hudCanvas.getContext("2d");
  const targetWidth = liveFeed.clientWidth || 480;
  const targetHeight = liveFeed.clientHeight || 360;
  if (hudCanvas.width !== targetWidth) hudCanvas.width = targetWidth;
  if (hudCanvas.height !== targetHeight) hudCanvas.height = targetHeight;
  const w = hudCanvas.width;
  const h = hudCanvas.height;
  hudCtx.clearRect(0, 0, w, h);

  const isFresh =
    currentPhoneAiData &&
    currentPhoneAiData.boxes &&
    currentPhoneAiData.boxes.length > 0 &&
    (!currentPhoneAiData.frame_width || currentPhoneAiData.frame_width === liveFeed.naturalWidth) &&
    (!currentPhoneAiData.frame_height || currentPhoneAiData.frame_height === liveFeed.naturalHeight) &&
    Date.now() - lastPhoneAiAt < 1400;

  if (!isFresh) {
    if (lastPhoneAiAt && Date.now() - lastPhoneAiAt >= 1400) {
      currentPhoneAiData = null;
      const statusBadge = document.getElementById("cameraStatusBadge");
      if (statusBadge) {
        statusBadge.textContent = "Đang chờ kết quả mới";
        statusBadge.className = "badge badge-neutral";
      }
      const fpsBadge = document.getElementById("telemetryFps");
      if (fpsBadge) fpsBadge.textContent = "0 FPS";
    }
    return;
  }

  currentPhoneAiData.boxes.forEach((box) => {
    const mapped = mapPhoneBoxToCanvas(box, liveFeed, w, h);
    if (!mapped) return;
    const { x: bx1, y: by1, width: bw, height: bh } = mapped;
    const color = box.color || "#38bdf8";

    hudCtx.strokeStyle = color;
    hudCtx.lineWidth = 3;
    hudCtx.strokeRect(bx1, by1, bw, bh);
    hudCtx.fillStyle = color + "26";
    hudCtx.fillRect(bx1, by1, bw, bh);

    const tagTitle = box.label_vi || box.text_vi || box.label || "Vật thể";
    const confStr = box.confidence ? ` (${Math.round(box.confidence * 100)}%)` : "";
    const fullLabel = `${tagTitle}${confStr}`;
    hudCtx.font = "bold 12px sans-serif";
    const tw = hudCtx.measureText(fullLabel).width;
    const tagY = Math.max(18, by1);
    hudCtx.fillStyle = color;
    hudCtx.fillRect(bx1, tagY - 18, tw + 10, 18);
    hudCtx.fillStyle = "#ffffff";
    hudCtx.fillText(fullLabel, bx1 + 5, tagY - 4);
  });
}
