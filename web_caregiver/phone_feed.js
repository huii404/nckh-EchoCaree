// --- Luồng Camera, Telemetry & GPS trực tiếp từ Điện thoại (/ws/dashboard_feed) ---
let phoneFeedSocket = null;
let phoneFeedReconnectTimer = null;
let currentPhoneAiData = null;
let lastPhoneAiAt = 0;
let lastPhoneBlobUrl = null;
let isDashSearching = false;
let activeDashSearchId = 0;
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
      } else if (msg.type === "VOICE_SEARCH_OBJECT" || msg.type === "SEARCH_STARTED") {
        if (msg.search_id) activeDashSearchId = msg.search_id;
        if (msg.target) showDashSearchGuide(msg.target);
      } else if (msg.type === "CANCEL_SEARCH" || msg.type === "SEARCH_CANCELLED") {
        if (msg.search_id) activeDashSearchId = msg.search_id;
        resetDashSearchUI();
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
          if (currentState) {
            currentState.latest_location = {
              lat: latVal,
              lng: lngVal,
              accuracy_m: msg.accuracy || 5,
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
    const p = t.orientation.pitch ?? 0;
    const r = t.orientation.roll ?? 0;
    const h = t.orientation.heading ?? 0;
    let posture = "Thẳng đứng";
    if (p > 25) posture = "Cúi về trước";
    else if (p < -15) posture = "Ngửa ra sau";
    else if (r > 20) posture = "Nghiêng phải";
    else if (r < -20) posture = "Nghiêng trái";
    pitchEl.textContent = `${posture} (${p}°)`;
    if (orientEl) orientEl.textContent = `Roll: ${r}° | Hướng: ${h}°`;
  }
}

function renderPhoneAiResult(aiData) {
  if (!aiData) return;
  const statusBadge = document.getElementById("cameraStatusBadge");
  const fpsBadge = document.getElementById("telemetryFps");
  const resultBox = document.getElementById("cameraResultBox");

  const latMs = Number(aiData.latency_ms || 0);
  if (fpsBadge && latMs > 0) {
    fpsBadge.textContent = `${(1000 / Math.max(1, latMs)).toFixed(1)} FPS`;
  }
  if (statusBadge) {
    const cnt = (aiData.boxes || []).length;
    statusBadge.textContent = aiData.danger_proximity
      ? "CẢNH BÁO VẬT CẢN GẦN"
      : `Phát hiện ${cnt} đối tượng`;
    statusBadge.className = aiData.danger_proximity ? "badge badge-danger" : "badge badge-safe";
  }
  if (resultBox) {
    const lines = [aiData.primary_announcement || "Lối đi thông thoáng"];
    (aiData.boxes || []).forEach((b, i) => {
      const lbl = b.label_vi || b.text_vi || b.label || "Vật thể";
      const dist = b.distance_m != null ? ` (${b.distance_m}m)` : "";
      lines.push(`${i + 1}. ${lbl}${dist}`);
    });
    resultBox.textContent = lines.join("\n");
  }

  const sr = aiData.search_result;
  if (sr && isDashSearching && (sr.search_id === undefined || sr.search_id >= activeDashSearchId)) {
    updateDashSearchGuide(sr);
  }

  if (aiData.danger_proximity) {
    playProximityBeep();
    speakVoiceVi(aiData.primary_announcement);
  }
}

function drawPhoneAiHud() {
  const liveFeed = document.getElementById("liveFeed");
  const hudCanvas = document.getElementById("hudCanvas");
  if (!liveFeed || !hudCanvas) return;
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
    Date.now() - lastPhoneAiAt < 1400;

  if (!isFresh) return;

  const scaleX = w / 480.0;
  const scaleY = h / 360.0;
  currentPhoneAiData.boxes.forEach((box) => {
    const b = box.bbox || [0, 0, 0, 0];
    const bx1 = b[0] * scaleX;
    const by1 = b[1] * scaleY;
    const bw = (b[2] - b[0]) * scaleX;
    const bh = (b[3] - b[1]) * scaleY;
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

function showDashSearchGuide(target) {
  isDashSearching = true;
  const inp = document.getElementById("dashSearchInput");
  if (inp) inp.value = target;
  const badge = document.getElementById("dashSearchBadge");
  if (badge) {
    badge.textContent = "Đang tìm: " + target;
    badge.className = "badge badge-safe";
  }
  const guide = document.getElementById("dashSearchGuide");
  if (guide) guide.style.display = "block";
  const titleEl = document.getElementById("dashTargetTitle");
  if (titleEl) titleEl.textContent = "MỤC TIÊU: " + target.toUpperCase();
}

function updateDashSearchGuide(sr) {
  const gBox = document.getElementById("dashSearchGuide");
  const titleEl = document.getElementById("dashTargetTitle");
  const arrowEl = document.getElementById("dashDirectionArrow");
  const distEl = document.getElementById("dashGuideDist");
  const subEl = document.getElementById("dashGuideSub");
  if (gBox) gBox.style.display = "block";
  if (titleEl && sr.target_query) titleEl.textContent = "MỤC TIÊU: " + sr.target_query.toUpperCase();
  if (sr.status === "FOUND") {
    if (arrowEl) {
      if (sr.arrived) arrowEl.textContent = "🎯 ĐÃ ĐẾN NƠI (NGAY TRƯỚC TAY)";
      else if (sr.direction === "left") arrowEl.textContent = "⬅️ QUAY SANG TRÁI";
      else if (sr.direction === "right") arrowEl.textContent = "➡️ QUAY SANG PHẢI";
      else arrowEl.textContent = "⬆️ ĐI THẲNG PHÍA TRƯỚC";
    }
    if (distEl) {
      distEl.textContent = sr.distance_m != null ? `Khoảng cách: ${sr.distance_m} mét` : "Đang định vị...";
    }
  } else {
    if (arrowEl) arrowEl.textContent = "🔄 ĐANG DÒ TÌM... LIA CAMERA";
    if (distEl) distEl.textContent = "Lia nhẹ camera để định vị";
  }
  if (subEl && sr.speech_text) subEl.textContent = sr.speech_text;
}

function resetDashSearchUI() {
  isDashSearching = false;
  const inp = document.getElementById("dashSearchInput");
  if (inp) inp.value = "";
  const badge = document.getElementById("dashSearchBadge");
  if (badge) {
    badge.textContent = "Sẵn sàng";
    badge.className = "badge badge-neutral";
  }
  const guide = document.getElementById("dashSearchGuide");
  if (guide) guide.style.display = "none";
  if (currentPhoneAiData) currentPhoneAiData.search_result = null;
  drawPhoneAiHud();
}

function dashSearch(target) {
  if (!target) return;
  showDashSearchGuide(target);
  if (phoneFeedSocket && phoneFeedSocket.readyState === WebSocket.OPEN) {
    phoneFeedSocket.send(JSON.stringify({ type: "VOICE_SEARCH_OBJECT", target }));
  }
}

document.getElementById("btnDashSearchGo")?.addEventListener("click", () => {
  const val = document.getElementById("dashSearchInput")?.value.trim();
  if (val) dashSearch(val);
});

document.getElementById("btnDashSearchCancel")?.addEventListener("click", () => {
  resetDashSearchUI();
  if (phoneFeedSocket && phoneFeedSocket.readyState === WebSocket.OPEN) {
    phoneFeedSocket.send(JSON.stringify({ type: "CANCEL_SEARCH" }));
  }
});

document.getElementById("btnDashSearchMic")?.addEventListener("click", () => {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (SpeechRecognition) {
    const rec = new SpeechRecognition();
    rec.lang = "vi-VN";
    rec.start();
    rec.onresult = (e) => {
      const txt = e.results[0][0].transcript;
      dashSearch(txt);
    };
  } else {
    const val = prompt("Nhập đồ vật muốn tìm (laptop, chuột, thuốc, tiền...):", "laptop");
    if (val) dashSearch(val);
  }
});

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