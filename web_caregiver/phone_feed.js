// --- Luồng Camera, Telemetry & GPS trực tiếp từ Điện thoại (/ws/dashboard_feed) ---
let phoneFeedSocket = null;
let phoneFeedReconnectTimer = null;
let currentPhoneAiData = null;
let lastPhoneAiAt = 0;
let lastPhoneBlobUrl = null;
let _audioCtx = null;
let _lastVoiceSpeakAt = 0;
const _dashTtsAudio = new Audio();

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
      if (lastPhoneBlobUrl) URL.revokeObjectURL(lastPhoneBlobUrl);
      lastPhoneBlobUrl = URL.createObjectURL(event.data);
      if (liveFeed) liveFeed.src = lastPhoneBlobUrl;
      drawPhoneAiHud();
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
      } else if (msg.type === "GPS" || msg.type === "REAL_ADDRESS") {
        if (msg.lat != null && msg.lng != null) {
          const latVal = Number(msg.lat);
          const lngVal = Number(msg.lng);
          const accuracyVal = Number(msg.accuracy || 5);
          if (!Number.isFinite(latVal) || !Number.isFinite(lngVal)) return;
          window.setHouseMapPhoneCameraGps?.(latVal, lngVal, accuracyVal);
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

  if (t.steps !== undefined && stepsEl) {
    stepsEl.textContent = t.steps;
    if (cadEl) cadEl.textContent = t.simMode === "walk" ? "Nhịp: ~105 bước/phút" : "Nhịp: Bình thường";
  }
  if (t.accel && accelEl) {
    accelEl.textContent = `${Number(t.accel.mag || 9.81).toFixed(2)} m/s²`;
    if (Number(t.accel.mag) > 24.0 && fallEl) {
      fallEl.textContent = "CẢNH BÁO TÉ NGÃ!";
      fallEl.style.color = "#ef4444";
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
  if (aiData.danger_proximity) {
    playProximityBeep();
    speakVoiceVi(aiData.primary_announcement);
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
  hudCanvas.width = liveFeed.clientWidth || 480;
  hudCanvas.height = liveFeed.clientHeight || 360;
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

function playProximityBeep() {
  try {
    if (!_audioCtx) _audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (_audioCtx.state === "suspended") _audioCtx.resume();
    const osc = _audioCtx.createOscillator();
    const gain = _audioCtx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(920, _audioCtx.currentTime);
    gain.gain.setValueAtTime(0.35, _audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.01, _audioCtx.currentTime + 0.16);
    osc.connect(gain);
    gain.connect(_audioCtx.destination);
    osc.start();
    osc.stop(_audioCtx.currentTime + 0.16);
  } catch {}
}

async function speakVoiceVi(text) {
  if (!text) return;
  const now = performance.now();
  if (now - _lastVoiceSpeakAt < 2800) return;
  _lastVoiceSpeakAt = now;
  try {
    const res = await fetch(`/api/v1/tts?text=${encodeURIComponent(text)}`);
    if (res.ok && res.status === 200) {
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      _dashTtsAudio.pause();
      _dashTtsAudio.src = url;
      _dashTtsAudio.onended = () => URL.revokeObjectURL(url);
      await _dashTtsAudio.play();
    }
  } catch {}
}
