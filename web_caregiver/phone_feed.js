// --- Kết quả AI và trạng thái camera trên Dashboard (/ws/dashboard_feed) ---
let dashboardFeedSocket = null;
let dashboardFeedReconnectTimer = null;
let currentDashboardAiData = null;
let lastDashboardAiAt = 0;
function disconnectDashboardFeed() {
  if (dashboardFeedReconnectTimer) {
    clearTimeout(dashboardFeedReconnectTimer);
    dashboardFeedReconnectTimer = null;
  }
  if (dashboardFeedSocket) {
    dashboardFeedSocket.onclose = null;
    dashboardFeedSocket.close();
    dashboardFeedSocket = null;
  }
}

function connectDashboardFeed() {
  if (!window.location.protocol.startsWith("http")) return;
  if (dashboardFeedSocket && dashboardFeedSocket.readyState <= WebSocket.OPEN) return;
  const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${wsProto}//${window.location.host}/ws/dashboard_feed`;
  dashboardFeedSocket = new WebSocket(wsUrl);

  const cameraBadge = document.getElementById("cameraClientStatusBadge");
  const liveFeed = document.getElementById("liveFeed");
  if (liveFeed && !liveFeed.dataset.hudBound) {
    liveFeed.dataset.hudBound = "1";
    liveFeed.onloadedmetadata = () => drawDashboardAiHud();
    liveFeed.onload = () => drawDashboardAiHud();
  }

  dashboardFeedSocket.onopen = () => {
    if (cameraBadge) {
      cameraBadge.textContent = "Đang chờ camera máy tính";
      cameraBadge.className = "badge badge-neutral";
    }
  };

  dashboardFeedSocket.onclose = () => {
    currentDashboardAiData = null;
    lastDashboardAiAt = 0;
    const resultBadge = document.getElementById("cameraStatusBadge");
    if (resultBadge) {
      resultBadge.textContent = "Mất kết nối AI";
      resultBadge.className = "badge badge-warn";
    }
    const fpsBadge = document.getElementById("telemetryFps");
    if (fpsBadge) fpsBadge.textContent = "0 FPS";
    drawDashboardAiHud();
    if (cameraBadge) {
      cameraBadge.textContent = "Mất kết nối dashboard feed";
      cameraBadge.className = "badge badge-warn";
    }
    if (currentUser && !dashboardFeedReconnectTimer) {
      dashboardFeedReconnectTimer = setTimeout(() => {
        dashboardFeedReconnectTimer = null;
        connectDashboardFeed();
      }, 2500);
    }
  };

  dashboardFeedSocket.onmessage = async (event) => {
    try {
      const msg = JSON.parse(event.data);
      if (msg.type === "AI_DETECTION") {
        currentDashboardAiData = msg.data;
        lastDashboardAiAt = Date.now();
        renderDashboardAiResult(currentDashboardAiData);
        drawDashboardAiHud();
      } else if (msg.type === "CAMERA_CONNECTION") {
        if (cameraBadge) {
          if (msg.connected) {
            cameraBadge.textContent = "Camera dashboard đang kết nối";
            cameraBadge.className = "badge badge-safe";
          } else {
            cameraBadge.textContent = "Camera chưa kết nối";
            cameraBadge.className = "badge badge-neutral";
          }
        }
      } else if (msg.type === "CAMERA_STATUS") {
        if (cameraBadge) {
          cameraBadge.textContent = msg.active
            ? "Camera máy tính đang gửi hình ảnh"
            : "Camera máy tính đã tắt";
          cameraBadge.className = "badge badge-neutral";
        }
        if (!msg.active) {
          if (liveFeed) liveFeed.removeAttribute("src");
          currentDashboardAiData = null;
          drawDashboardAiHud();
        }
      }
    } catch {
      // Ignore malformed WS message
    }
  };
}

window.sendDashboardSearchCommand = (type, target = null) => {
  if (!dashboardFeedSocket || dashboardFeedSocket.readyState !== WebSocket.OPEN) {
    const searchStatus = document.getElementById("dashboardSearchStatus");
    if (searchStatus) searchStatus.textContent = "Dashboard chưa kết nối backend.";
    return false;
  }
  dashboardFeedSocket.send(JSON.stringify({ type, target }));
  return true;
};

function renderDashboardAiResult(aiData) {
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

window.disconnectDashboardFeed = disconnectDashboardFeed;
window.connectDashboardFeed = connectDashboardFeed;

function mapDashboardBoxToCanvas(box, imageEl, canvasWidth, canvasHeight) {
  const bbox = box && box.bbox;
  const sourceWidth = imageEl.videoWidth || imageEl.naturalWidth;
  const sourceHeight = imageEl.videoHeight || imageEl.naturalHeight;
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

function drawDashboardAiHud() {
  const liveFeed = document.getElementById("liveFeed");
  const hudCanvas = document.getElementById("hudCanvas");
  const sourceWidth = liveFeed?.videoWidth || liveFeed?.naturalWidth || 0;
  const sourceHeight = liveFeed?.videoHeight || liveFeed?.naturalHeight || 0;
  if (!liveFeed || !hudCanvas || !sourceWidth || !sourceHeight) return;
  const hudCtx = hudCanvas.getContext("2d");
  const targetWidth = liveFeed.clientWidth || 480;
  const targetHeight = liveFeed.clientHeight || 360;
  if (hudCanvas.width !== targetWidth) hudCanvas.width = targetWidth;
  if (hudCanvas.height !== targetHeight) hudCanvas.height = targetHeight;
  const w = hudCanvas.width;
  const h = hudCanvas.height;
  hudCtx.clearRect(0, 0, w, h);

  const isFresh =
    currentDashboardAiData &&
    currentDashboardAiData.boxes &&
    currentDashboardAiData.boxes.length > 0 &&
    (!currentDashboardAiData.frame_width || currentDashboardAiData.frame_width === sourceWidth) &&
    (!currentDashboardAiData.frame_height || currentDashboardAiData.frame_height === sourceHeight) &&
    Date.now() - lastDashboardAiAt < 1400;

  if (!isFresh) {
    if (lastDashboardAiAt && Date.now() - lastDashboardAiAt >= 1400) {
      currentDashboardAiData = null;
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

  currentDashboardAiData.boxes.forEach((box) => {
    const mapped = mapDashboardBoxToCanvas(box, liveFeed, w, h);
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
