(() => {
  const video = document.getElementById("liveFeed");
  const cameraButton = document.getElementById("btnStopCamera");
  const microphoneButton = document.getElementById("btnToggleMicrophone");
  const badge = document.getElementById("cameraClientStatusBadge");
  const status = document.getElementById("cameraClientStatus");
  const searchStatus = document.getElementById("dashboardSearchStatus");
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d", { alpha: false });
  const recentSpeech = new Map();
  let media = null;
  let socket = null;
  let timer = null;
  let sending = false;
  let recognition = null;
  let microphoneEnabled = false;
  let speechActive = false;
  let currentUtterance = null;
  let searchActive = false;
  let recognitionRestartTimer = null;

  function setCameraState(active, message) {
    if (badge) {
      badge.textContent = active ? "Camera máy tính đang chạy" : "Camera chưa bật";
      badge.className = `badge ${active ? "badge-safe" : "badge-neutral"}`;
    }
    if (status) status.textContent = message;
    if (cameraButton) {
      cameraButton.disabled = false;
      cameraButton.textContent = active ? "Tắt camera" : "Bật camera";
    }
  }

  function setMicrophoneState(enabled, message) {
    microphoneEnabled = enabled;
    if (microphoneButton) {
      microphoneButton.textContent = enabled ? "Tắt micro" : "Bật micro";
      microphoneButton.setAttribute("aria-pressed", String(enabled));
    }
    if (message && searchStatus) searchStatus.textContent = message;
  }

  async function sendNextFrame() {
    if (!media || !video.videoWidth || !socket || socket.readyState !== WebSocket.OPEN || sending || socket.bufferedAmount > 1_000_000) return;
    sending = true;
    canvas.width = Math.min(video.videoWidth, 960);
    canvas.height = Math.round(video.videoHeight * canvas.width / video.videoWidth);
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((blob) => {
      if (blob && socket?.readyState === WebSocket.OPEN && socket.bufferedAmount < 1_000_000) socket.send(blob);
      sending = false;
    }, "image/jpeg", 0.68);
  }

  function cancelSearch(message = "Đã dừng tìm vật.") {
    if (searchActive) window.sendDashboardSearchCommand?.("CANCEL_SEARCH");
    searchActive = false;
    if (searchStatus) searchStatus.textContent = message;
  }

  function closeCamera() {
    cancelSearch("Camera đã tắt.");
    if (timer) clearInterval(timer);
    timer = null;
    if (socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: "CAMERA_STATUS", active: false }));
      socket.close();
    }
    socket = null;
    media?.getTracks().forEach((track) => track.stop());
    media = null;
    if (video) video.srcObject = null;
    setCameraState(false, "Camera máy tính đã tắt.");
  }

  function handleCameraSocketClosed(closedSocket) {
    if (socket !== closedSocket) return;
    socket = null;
    if (timer) clearInterval(timer);
    timer = null;
    media?.getTracks().forEach((track) => track.stop());
    media = null;
    if (video) video.srcObject = null;
    cancelSearch("Mất kết nối camera tới backend.");
    setCameraState(false, "Kết nối camera tới backend đã đóng. Hãy bật lại camera để thử lại.");
  }

  async function openCamera() {
    if (media) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraState(false, "Trình duyệt không hỗ trợ camera. Dùng HTTPS hoặc localhost.");
      return;
    }
    if (cameraButton) cameraButton.disabled = true;
    try {
      media = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 960 }, height: { ideal: 720 } }, audio: false });
      video.srcObject = media;
      await video.play();
      const wsProto = location.protocol === "https:" ? "wss:" : "ws:";
      socket = new WebSocket(`${wsProto}//${location.host}/ws/dashboard_camera`);
      const cameraSocket = socket;
      cameraSocket.onopen = () => {
        if (socket !== cameraSocket) return;
        cameraSocket.send(JSON.stringify({ type: "SET_MODE", mode: "auto" }));
        cameraSocket.send(JSON.stringify({ type: "CAMERA_STATUS", active: true }));
        timer = setInterval(sendNextFrame, 250);
        setCameraState(true, "Đang gửi hình ảnh camera máy tính tới AI backend.");
      };
      cameraSocket.onmessage = (event) => {
        let msg;
        try { msg = JSON.parse(event.data); } catch { return; }
        if (msg.type === "CAMERA_REJECTED") {
          setCameraState(false, "Một camera khác đang giữ phiên AI. Đóng phiên đó rồi thử lại.");
          closeCamera();
        } else if (msg.type === "SEARCH_CANCELLED") {
          searchActive = false;
          if (searchStatus) searchStatus.textContent = "Đã dừng tìm vật.";
        } else if (msg.type === "OBJECT_FOUND" || msg.type === "SEARCH_STATUS") {
          const searchMessage = buildSearchMessage(msg);
          if (searchMessage && searchStatus) searchStatus.textContent = searchMessage;
          if (searchMessage) speakVietnamese(searchMessage, `search:${msg.status}:${msg.target}`, 8000);
        } else if (["CURRENCY_ALERT", "PROXIMITY_ALERT", "VOICE_PROMPT", "MED_REMINDER"].includes(msg.type)) {
          if (searchActive && ["CURRENCY_ALERT", "PROXIMITY_ALERT"].includes(msg.type)) return;
          const spokenText = msg.text || msg.voice_prompt;
          const key = msg.type === "CURRENCY_ALERT" ? `currency:${msg.denomination || spokenText}`
            : msg.type === "PROXIMITY_ALERT" ? `proximity:${msg.label || spokenText}` : `${msg.type}:${spokenText}`;
          if (spokenText) speakVietnamese(spokenText, key, msg.type === "MED_REMINDER" ? 3000 : 12000);
        } else if (msg.type === "HAPTIC_VIBRATE" && navigator.vibrate) {
          navigator.vibrate(msg.pattern || [200, 100, 200]);
        }
      };
      cameraSocket.onerror = () => { if (status) status.textContent = "Lỗi kết nối luồng camera tới backend."; };
      cameraSocket.onclose = () => handleCameraSocketClosed(cameraSocket);
    } catch (error) {
      media?.getTracks().forEach((track) => track.stop());
      media = null;
      setCameraState(false, `Không mở được camera: ${error.message || "hãy kiểm tra quyền camera"}`);
    }
  }

  function normalizeSearchTarget(value) {
    const query = String(value || "").trim();
    const aliases = [
      [/\b(person|people|human|man|woman)\b|người/i, "người"],
      [/\b(mobile phone|cell phone|phone|telephone)\b|điện thoại/i, "điện thoại"],
      [/\b(water bottle|bottle)\b|chai nước|bình nước/i, "chai nước"],
      [/\b(chair|couch|sofa)\b|ghế/i, "ghế"],
      [/\b(cup|mug)\b|cốc|ly/i, "cốc"],
      [/\b(laptop|computer)\b|máy tính/i, "máy tính"],
      [/\b(money|currency|banknote|vnd)\b|tiền/i, "tiền"],
      [/\b(medicine|medication|pill)\b|thuốc/i, "thuốc"],
    ];
    return aliases.find(([pattern]) => pattern.test(query))?.[1] || query;
  }

  function handleRecognizedPhrase(phrase) {
    const normalized = String(phrase || "").replace(/^\s*(?:echo\s*ơi[,:]?\s*)/i, "").trim();
    if (/^(?:dừng|hủy|huỷ|thôi)(?:\s+tìm)?$/i.test(normalized)) {
      cancelSearch("Đã dừng tìm vật bằng giọng nói.");
      return;
    }
    const command = normalized.match(/^(?:hãy\s+)?(?:tìm(?:\s+giúp(?:\s+tôi)?)?|tìm\s+cho\s+tôi)\s+(.+)$/i);
    if (!command) return;
    const target = command[1].trim();
    if (!target) {
      if (searchStatus) searchStatus.textContent = "Tôi chưa nghe tên vật. Hãy nói: tìm người, tìm điện thoại…";
      return;
    }
    if (!media || !socket || socket.readyState !== WebSocket.OPEN) {
      if (searchStatus) searchStatus.textContent = "Camera chưa sẵn sàng; chưa gửi được yêu cầu tìm.";
      return;
    }
    const searchTarget = normalizeSearchTarget(target);
    if (window.sendDashboardSearchCommand?.("VOICE_SEARCH_OBJECT", searchTarget)) {
      searchActive = true;
      if (searchStatus) searchStatus.textContent = `Đang tìm: ${searchTarget}`;
    } else if (searchStatus) {
      searchStatus.textContent = "Chưa kết nối luồng lệnh tìm kiếm. Hãy đợi dashboard kết nối rồi nói lại.";
    }
  }

  function startMicrophone() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      setMicrophoneState(false, "Trình duyệt chưa hỗ trợ nhận dạng giọng nói tiếng Việt.");
      return;
    }
    if (!microphoneEnabled || recognition || speechActive) return;
    const instance = new SpeechRecognition();
    recognition = instance;
    instance.lang = "vi-VN";
    instance.continuous = true;
    instance.interimResults = false;
    instance.maxAlternatives = 1;
    instance.onresult = (event) => {
      for (let i = event.resultIndex || 0; i < event.results.length; i += 1) {
        if (event.results[i].isFinal) handleRecognizedPhrase(event.results[i][0]?.transcript);
      }
    };
    instance.onerror = (event) => {
      if (event.error === "not-allowed" || event.error === "service-not-allowed") {
        setMicrophoneState(false, "Chưa được cấp quyền micro. Bật lại micro và cho phép trình duyệt sử dụng.");
      } else if (event.error !== "no-speech" && searchStatus) {
        searchStatus.textContent = "Micro gặp lỗi nhận dạng. Đang thử kết nối lại…";
      }
    };
    instance.onend = () => {
      if (recognition === instance) recognition = null;
      if (microphoneEnabled && !speechActive) {
        clearTimeout(recognitionRestartTimer);
        recognitionRestartTimer = setTimeout(startMicrophone, 350);
      }
    };
    try { instance.start(); } catch { if (recognition === instance) recognition = null; }
  }

  function stopMicrophone() {
    microphoneEnabled = false;
    clearTimeout(recognitionRestartTimer);
    recognition?.abort();
    recognition = null;
    speechActive = false;
    currentUtterance = null;
    if ("speechSynthesis" in window) speechSynthesis.cancel();
    setMicrophoneState(false, "Micro đã tắt.");
  }

  function speakVietnamese(text, key, cooldownMs) {
    if (!("speechSynthesis" in window) || !text) return;
    const now = Date.now();
    const previous = recentSpeech.get(key);
    if (previous && now - previous < cooldownMs) return;
    recentSpeech.set(key, now);
    for (const [oldKey, timestamp] of recentSpeech) if (now - timestamp > 60000) recentSpeech.delete(oldKey);
    recognition?.abort();
    recognition = null;
    speechActive = true;
    speechSynthesis.cancel();
    const vietnameseText = text
      .replace(/\boutside the frame\b/gi, "ngoài khung hình")
      .replace(/\bleft side\b/gi, "bên trái")
      .replace(/\bright side\b/gi, "bên phải")
      .replace(/\bstraight ahead\b/gi, "ngay phía trước")
      .replace(/\bleft\b/gi, "trái")
      .replace(/\bright\b/gi, "phải");
    const utterance = new SpeechSynthesisUtterance(vietnameseText);
    currentUtterance = utterance;
    utterance.lang = "vi-VN";
    const vietnameseVoice = speechSynthesis.getVoices().find((voice) => voice.lang?.toLowerCase().startsWith("vi"));
    if (vietnameseVoice) utterance.voice = vietnameseVoice;
    const resume = () => {
      if (currentUtterance !== utterance) return;
      currentUtterance = null;
      speechActive = false;
      if (microphoneEnabled) startMicrophone();
    };
    utterance.onend = resume;
    utterance.onerror = resume;
    speechSynthesis.speak(utterance);
  }

  function buildSearchMessage(msg) {
    const target = normalizeSearchTarget(msg.target || "vật");
    const direction = msg.direction_vi && msg.direction_vi !== "chưa thấy" ? ` ${msg.direction_vi}` : "";
    if (msg.status === "FOUND") return `Đã tìm thấy ${target}${direction ? ` ở${direction}` : ""}. Hãy kiểm tra khi an toàn.`;
    if (msg.status === "NOT_FOUND") return `Chưa tìm thấy ${target}. Hãy lia camera chậm quanh khu vực.`;
    if (msg.status === "UNCERTAIN") return `Có thể thấy ${target}, chưa chắc chắn. Hãy giữ camera yên để kiểm tra.`;
    return `Đang tìm ${target}. Hãy lia camera chậm sang hai bên.`;
  }

  cameraButton?.addEventListener("click", () => media ? closeCamera() : openCamera());
  microphoneButton?.addEventListener("click", () => microphoneEnabled ? stopMicrophone() : setMicrophoneState(true, "Đang bật micro…"));
  microphoneButton?.addEventListener("click", () => { if (microphoneEnabled) startMicrophone(); });
  setMicrophoneState(false, "Micro đã tắt.");
  window.startDashboardCamera = () => {
    if (!media) openCamera();
    if (!microphoneEnabled) setMicrophoneState(true, "Đang bật micro…");
    startMicrophone();
  };
  window.stopDashboardMicrophone = stopMicrophone;
  window.stopDashboardCamera = closeCamera;
  window.addEventListener("pagehide", () => { closeCamera(); stopMicrophone(); });
})();
